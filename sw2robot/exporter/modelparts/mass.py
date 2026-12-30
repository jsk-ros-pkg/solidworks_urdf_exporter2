"""Mass and appearance: SolidWorks mass properties, materials and the
hidden / carried / overridden mass.
"""

from __future__ import annotations

import numpy as np
from skrobot.utils.inertia import validate_inertia

from .. import read_failures
from .. import report as _report
from ..inertia import solidworks_solid_volume
from ..mass_model import (
    AGREE_TOL,
    combine,
    in_frame,
    record_inertial,
    scale_mass,
    share_in_frame,
    shifted_mass,
    spread_record,
)
from ..mate_relation import (
    _COUPLING_MATES,
    _ORIENTATION_ONLY_MATES,
    RIGID,
    mate_relation,
)
from ..pbr import is_color_appearance as pbr_is_color
from ..swcom import as_iface, raise_if_dead, safe_prop


def _sw_mass_props(mp):
    """(mass, com3, inertia6) of a part from its SolidWorks ``IMassProperty``.

    The inertia tensor is taken ABOUT THE CENTRE OF MASS, in the part's own
    coordinate axes (the frame the mesh is exported in), in SI units (kg, m,
    kg.m^2).  We reconstruct it from the principal moments + principal axes,
    both of which the classic ``IMassProperty`` exposes::

        I_part = R^T @ diag(Px, Py, Pz) @ R

    where ``R``'s rows are the three principal-axis unit vectors expressed in
    the part frame (SolidWorks returns them as three consecutive triples).
    Returns ``(mass, com, None)`` when a valid mass/COM exist but no inertia
    tensor can be marshalled (mass/COM are kept -- the mass editor uses them --
    and the inertia falls back to the mesh estimate downstream), and
    ``(None, None, None)`` only when even mass/COM are unavailable/degenerate."""
    # Force SI output if this build's interface exposes the toggle
    # (IMassProperty2); the classic IMassProperty is already SI, so the
    # attribute is simply absent and this is a no-op.
    try:
        mp.UseSystemUnits = True
    except Exception as e:
        # absent on the classic IMassProperty, which is SI already: an
        # ordinary answer.  Which exception that is has not been checked on
        # a real SolidWorks, so only a dead one stops here.
        raise_if_dead(e, "reading mass properties")

    def _arr(names, n):
        # SolidWorks' typelib spells these "Principle*" (sic); some builds
        # expose only that name and some the corrected "Principal*" -- try
        # each, as a property first, then as a no/one-arg method (the getter
        # marshals as a method on certain pywin32/typelib combinations).
        for name in names if isinstance(names, tuple) else (names,):
            v = safe_prop(mp, name)
            if v is None:
                for args in ((), (0,)):
                    try:
                        v = getattr(mp, name)(*args)
                        break
                    except Exception as e:
                        # this build spells or marshals it otherwise: try
                        # the next form (a dead SolidWorks stops the run)
                        raise_if_dead(e, "reading mass properties")
                        v = None
            try:
                vals = [float(x) for x in v]
            except (TypeError, ValueError):
                continue
            if len(vals) == n:
                return vals
        return None

    def _axis(k):
        for name in ("PrincipalAxesOfInertia", "PrincipleAxesOfInertia"):
            try:
                vals = [float(x) for x in getattr(mp, name)(k)]
            except Exception as e:
                # the other spelling, or no per-axis getter on this build
                raise_if_dead(e, "reading mass properties")
                continue
            if len(vals) == 3:
                return vals
        return None

    try:
        mass = safe_prop(mp, "Mass")
        mass = float(mass) if mass is not None else None
    except (TypeError, ValueError):
        mass = None
    com = _arr("CenterOfMass", 3)
    if not (mass and mass > 0 and com and np.all(np.isfinite(com))):
        return None, None, None
    com = [float(x) for x in com]
    pm = _arr(("PrincipalMomentsOfInertia", "PrincipleMomentsOfInertia"), 3)
    pax = _arr(("PrincipalAxesOfInertia", "PrincipleAxesOfInertia",
                "IGetPrincipleAxesOfInertia"), 9)
    if pax is None:
        # SolidWorks 2024's late binding gives one axis per call
        # (PrincipleAxesOfInertia(k), k = 0..2), not all nine at once
        rows = [_axis(k) for k in range(3)]
        if all(r is not None for r in rows):
            pax = [x for r in rows for x in r]
    if pm and pax and np.all(np.isfinite(pm)) and np.all(np.isfinite(pax)):
        R = np.asarray(pax, float).reshape(3, 3)  # rows = principal axes (part frame)
        I = R.T @ np.diag(pm) @ R                   # tensor about COM, part axes
        inertia6 = (float(I[0, 0]), float(I[0, 1]), float(I[0, 2]),
                    float(I[1, 1]), float(I[1, 2]), float(I[2, 2]))
        return mass, com, inertia6
    # 9-element tensor about the COM, straight from the API -- some builds
    # give this where the principal decomposition is not marshallable
    t9 = _arr(("MomentOfInertia", "GetMomentOfInertia"), 9)
    if t9 and np.all(np.isfinite(t9)):
        I = np.asarray(t9, float).reshape(3, 3)
        # SolidWorks' products are +int xy dm, URDF's (and the tensor the
        # principal path builds) -int xy dm: off the diagonal it is negated
        inertia6 = (float(I[0, 0]), -float(I[0, 1]), -float(I[0, 2]),
                    float(I[1, 1]), -float(I[1, 2]), float(I[2, 2]))
        return mass, com, inertia6
    # no usable tensor: keep mass + COM (the mass editor / rescale still use
    # them); the inertia falls back to the mesh estimate downstream
    return mass, com, None


def _sw_mass_overridden(mp):
    """Did the user manually override mass properties on this part in the
    SolidWorks "Override Mass Properties" dialog?

    When true, the reported ``Mass`` is a deliberate user value rather than the
    material/geometry default, so the mass editor must not flag it as unset.
    The override booleans live on different interface versions under different
    names, so probe each defensively (``safe_prop`` returns None on a missing
    attribute); any one being set counts as an override."""
    return any(bool(safe_prop(mp, a)) for a in (
        "OverrideMass", "OverrideCenterOfMass", "OverrideMomentsOfInertia"))


def _read_part_props(md, is_assembly=False):
    """``(material, density, sw_dict|None)`` read straight from a component's doc.

    ``md`` is an ``IModelDoc2`` of the component -- a ``.SLDPRT``, or a
    ``.SLDASM`` when the link is a sub-assembly (``is_assembly``).  ``sw_dict``
    is ``{"mass","com","inertia"}`` in that document's own frame (SI, the frame
    its mesh is exported in) or None when the SolidWorks-native mass properties
    are unavailable.  All lookups are best-effort: any failure just leaves that
    field None."""
    material = density = appearance = None
    if not is_assembly:
        material, density = _part_material(md)
        appearance = _part_appearance(md)
    return material, density, _sw_props_of(md), appearance


def _part_appearance(md):
    """The SolidWorks APPEARANCE of a part (its ``.p2m``), as the path under
    the ``materials`` library folder (``metal/aluminum/satin finish
    aluminum``), or None.

    Read with ``IModelDocExtension.GetRenderMaterials2(swThisDisplayState)``.
    SolidWorks gives that list in a different order each time the file is
    opened, so the entry is chosen by :func:`_appearance_rank`, never by its
    place in the list.  The appearance is the one thing that tells a PBR
    renderer chrome from ABS -- see :mod:`sw2robot.exporter.pbr`.
    Best-effort: a COM failure is recorded (``read_failures.APPEARANCE``)."""
    try:
        ext = as_iface(md, "IModelDoc2").Extension
        ext = as_iface(ext, "IModelDocExtension")
        mats = ext.GetRenderMaterials2(1, None)        # swThisDisplayState
    except Exception as e:
        read_failures.record(read_failures.APPEARANCE, _doc_path(md), e)
        return None
    if not mats:
        return None
    ranked = []
    for mat in mats:
        try:
            name = getattr(mat, "FileName", None)
        except Exception as e:
            read_failures.record(read_failures.APPEARANCE, _doc_path(md), e)
            name = None
        if not name:
            continue
        name = _appearance_path(name)
        ranked.append((_appearance_rank(md, mat, name), name))
    return min(ranked)[1] if ranked else None


def _appearance_path(name):
    """``name`` (a ``.p2m`` file) as its path under ``materials``."""
    name = str(name).replace("\\", "/")
    marker = "/materials/"
    i = name.lower().rfind(marker)
    if i >= 0:
        name = name[i + len(marker):]
    if name.lower().endswith(".p2m"):
        name = name[:-4]
    return name


def _appearance_rank(md, mat, name):
    """Sort key of one appearance entry of the part ``md``; the smallest wins.

    The appearance stands for the finish of the WHOLE part (see
    :mod:`sw2robot.exporter.pbr`), so, in this order:

    1. an entry attached to the part itself, before one on a body, feature
       or face;
    2. the entry attached to the most entities;
    3. an entry that names a finish before ``color``, which tells nothing
       about it (``pbr`` would then fall back to the material);
    4. the path, case-folded, then as is -- a fixed order of what the part
       holds, independent of the list.

    ``IRenderMaterial.GetEntitiesCount`` / ``GetEntities`` are documented to
    give the number of / the entities the appearance is applied to; that a
    part-level entry lists the part document itself as its one entity is
    assumed.  Two COM calls at most per entry, nothing per face.  A
    SolidWorks without these members ranks by 3-4 only; a call that raises
    is recorded and counts as nothing attached."""
    count = _render_material_call(md, mat, "GetEntitiesCount")
    try:
        count = int(count or 0)
    except (TypeError, ValueError):
        count = 0
    on_part = False
    if count == 1:
        ents = _render_material_call(md, mat, "GetEntities")
        on_part = any(e is md or e == md for e in (ents or ()))
    is_color = pbr_is_color(name)
    return (not on_part, -count, is_color, name.casefold(), name)


def _render_material_call(md, mat, member):
    """``mat.member()``, or None when this SolidWorks lacks it (silently: the
    rank falls back to the fixed order) or it fails (recorded)."""
    try:
        fn = getattr(mat, member)
    except AttributeError:
        return None
    except Exception as e:
        read_failures.record(read_failures.APPEARANCE, _doc_path(md), e)
        return None
    try:
        return fn() if callable(fn) else fn
    except Exception as e:
        read_failures.record(read_failures.APPEARANCE, _doc_path(md), e)
        return None


def _part_material(md):
    """``(material name, density)`` of a PART, or ``(None, None)``.

    Assemblies are deliberately excluded: an assembly's ``Density`` is just its
    total mass over its total volume -- 123 kg/m3 for one real torso, because a
    zero-density envelope body inflates the volume -- which is meaningless as a
    material and actively harmful if it ever reached the mesh-estimate fallback.
    The MASS of an assembly is read all the same; only this is part-only."""
    material = density = None
    try:
        pd = as_iface(md, "IPartDoc")
        res = pd.GetMaterialPropertyName2("", "")
        if isinstance(res, (tuple, list)):
            res = next((x for x in res if x), None)
        material = str(res) if res else None
    except Exception as e:
        read_failures.record(read_failures.MATERIAL, _doc_path(md), e)
    try:
        mp = _mass_property(md)
        d = getattr(mp, "Density", None)
        if d and d > 1.0:               # kg/m^3
            density = float(d)
    except Exception as e:
        read_failures.record(read_failures.MATERIAL, _doc_path(md), e)
    return material, density


def _doc_path(md):
    """The file of the document ``md``, to name it in a failed read."""
    return safe_prop(md, "GetPathName")


def _mass_property(md):
    """``IMassProperty`` of a document (part OR assembly)."""
    mdoc = as_iface(md, "IModelDoc2")
    ext = as_iface(mdoc.Extension, "IModelDocExtension")
    mp = ext.CreateMassProperty
    return mp() if callable(mp) else mp


def _sw_props_of(md):
    """``{"mass","com","inertia"[, "overridden"]}`` in the DOCUMENT's own frame,
    or None.

    ``CreateMassProperty`` works the same on an assembly document as on a part,
    and returns the assembly's totals in ITS own coordinate system -- which is
    the frame that sub-assembly's mesh is exported in, exactly as for a part.
    That matters because a link is very often a sub-assembly: on one humanoid
    every one of its 21 links was, so skipping them left every link with no
    SolidWorks mass at all and the whole robot fell back to convex-hull
    estimates (one 12.36 kg torso came out as 37.51 kg, and drifted between runs
    with the meshes it was derived from)."""
    try:
        mp = _mass_property(md)
        mass, com, inertia6 = _sw_mass_props(mp)
        sw = None
        if mass is not None:
            sw = {"mass": mass, "com": com, "inertia": inertia6}
        # a manual SW mass-properties override means the mass is a deliberate
        # value, not the material/geometry default -- the mass editor must not
        # flag it (see _sw_mass_overridden)
        if _sw_mass_overridden(mp):
            sw = (sw or {})
            sw["overridden"] = True
        return sw
    except Exception as e:
        read_failures.record(read_failures.MASS, _doc_path(md), e)
        return None


def _keep_overridden_mass(inst, children, document=None,
                          opposite_hand=False, beyond=False):
    """Give an expanded sub-assembly's parts its overridden mass properties.

    A sub-assembly whose parts carry no real material (a bought servo) is
    weighed by typing its catalogue mass into SolidWorks' "Override Mass
    Properties" on the sub-assembly, and the extract records that as the
    instance's ``sw_mass`` with ``sw_mass_overridden``.  Expanding the
    instance replaces it with its parts, each with its own SolidWorks mass,
    so the typed value would be lost.  Instead every part that carries an
    inertial is scaled by one factor so they sum to the override: the mass
    and the inertia tensor about the centre of mass scale together.  The proportions between the parts are SolidWorks'
    own.

    * A part with zero mass stays zero; the others carry the override.
    * A frame-only joint anchor (a hidden part kept for its frame) has no
      inertial, so it takes no share.  Hidden parts weigh on the parts that
      carry them (see :func:`_carry_hidden_mass`), and that carried weight
      is counted and scaled with its carrier's own.
    * A nested sub-assembly is scaled like a part and marked overridden, so
      when it is expanded in turn its parts share the scaled value: an
      override on the outer instance wins, and one inside it keeps its
      proportion of the outer total.  Only the outer instance gets a note.
    * The solid's volume is taken before scaling, so a ``densities:``
      override on a scaled part still uses the real solid.  A ``masses:`` or
      ``densities:`` override in the joint config is applied later and
      replaces the scaled value of that part, as it replaces any SolidWorks
      mass.
    * When a part has no SolidWorks mass at all, or the parts weigh nothing,
      no factor reproduces the override: the parts are left as they are and
      the build report says the override is not kept.

    The override may also state a centre of mass (and tensor) apart from
    the parts'.  Whether it does is :class:`~..mass_model.MassModel`'s
    decision (``beyond``, see
    :meth:`~..mass_model.MassModel.holds_beyond`), the same one that
    weighs the instance kept whole: a record whose centre of mass agrees
    with an arrangement of its parts within
    :data:`~..mass_model.AGREE_TOL` (a flexible instance posed otherwise
    in the robot, or in its document, is no override) builds what it
    always built.  Otherwise the record, taken in the sub-assembly's own
    document, is compared with the scaled parts where that document puts
    them (``document``) and the difference is shared out by
    :func:`~..mass_model.spread_record`: the smallest moves of the parts'
    centres of mass, each measured by the part's own spread of mass, and
    each part's share of the tensor difference left, by its size.  So:

    * parts that end up in one link (a rigid instance, a variant folding
      the instance) give exactly the instance's mass, centre of mass and
      tensor;
    * parts in several links that move keep the instance's total mass and
      centre of mass at the zero pose; how the difference is split between
      them is a choice the CAD does not make, the smallest that keeps both;
    * when a part's tensor would be no body's, the centre of mass is kept
      but each part keeps its own tensor, and the build report says so;
    * when a part's centre of mass would have to leave its own mass (one
      standard deviation of it), the parts keep the scaled values only
      and the build report says by how much the centre of mass is off and
      what to write in the joint config;
    * an opposite-hand configuration (its record is its parts' arrangement
      mirrored, see :meth:`~..mass_model.MassModel.opposite_hand`) keeps
      the scaled values: its record is no difference to share.

    The moves are kept on each part (``mass_shift``, in its own frame), so
    an instance kept whole inside and weighed again from its parts keeps
    them (see ``expand._set_whole_inertial``), and an instance expanded
    inside shares its own out over its parts in turn, whether or not its
    record says more than its parts.

    Parameters
    ----------
    inst : Component
        The sub-assembly instance being expanded.
    children : list of Component
        The parts that replace it; changed in place.
    document : dict, optional
        Child component name -> its 4x4 pose in the sub-assembly document.
        Without it the centre of mass is not compared.
    opposite_hand : bool
        The instance is an opposite-hand configuration.
    beyond : bool
        Its record says more than its parts (see
        :meth:`~..mass_model.MassModel.holds_beyond`).
    """
    if not inst.sw_mass_overridden or inst.sw_mass is None:
        return
    override = float(inst.sw_mass)
    carrying = [c for c in children if not (c.frame_only or c.bodiless)]
    if not carrying:
        return
    unknown = [c.name for c in carrying if c.sw_mass is None]
    total = sum(float(c.sw_mass) for c in carrying if c.sw_mass is not None)
    total += sum(float(c.carried_mass["mass"]) for c in carrying
                 if c.carried_mass)
    if unknown or not total > 0:
        why = (f"{len(unknown)} of its parts have no SolidWorks mass "
               f"({', '.join(repr(n) for n in unknown)})" if unknown
               else "its parts weigh nothing in SolidWorks")
        _report.note(
            "cad",
            f"sub-assembly '{inst.name}' is set to {override:.6g} kg in "
            f"SolidWorks (Override Mass Properties), but {why}, so its "
            f"expanded parts cannot keep that mass -- set the parts' "
            f"`masses:` in the joint config, or keep it whole with "
            f"`no_expand:`",
            subject=inst.link_name)
        return
    factor = override / total
    origin = inst.mass_scaled_to or inst.name
    for c in carrying:
        if c.sw_volume is None:
            c.sw_volume = solidworks_solid_volume(c)
        c.sw_mass, c.sw_inertia = scale_mass(c.sw_mass, c.sw_inertia, factor)
        if c.carried_mass:
            mass, inertia = scale_mass(c.carried_mass["mass"],
                                       c.carried_mass["inertia"], factor)
            c.carried_mass = dict(c.carried_mass, mass=mass,
                                  inertia=tuple(inertia))
        pieces = []
        for piece, owners in c.carried_pieces or ():
            mass, inertia = scale_mass(piece["mass"], piece["inertia"],
                                       factor)
            pieces.append((dict(piece, mass=mass, inertia=tuple(inertia)),
                           owners))
        c.carried_pieces = pieces or c.carried_pieces
        c.sw_mass_overridden = True
        c.mass_scaled_to = origin
        c.mass_scale *= factor
    if inst.mass_scaled_to is None and abs(factor - 1.0) > 1e-9:
        _report.note(
            "corrected",
            f"sub-assembly '{inst.name}' is set to {override:.6g} kg in "
            f"SolidWorks (Override Mass Properties); its "
            f"{len(carrying)} expanded parts weigh {total:.6g} kg, so each "
            f"part's mass and inertia are scaled by {factor:.6g} to keep "
            f"the override",
            subject=inst.link_name)
    if document is None or opposite_hand:
        return
    if beyond or inst.mass_shift is not None:
        _keep_overridden_com(inst, carrying, document, beyond)


def _bodies(c):
    """The inertials a component carries in its own frame: its own, the
    hidden parts' total and each hidden piece."""
    own = record_inertial(c)
    out = [own] if own is not None and own["mass"] > 0 else []
    if c.carried_mass:
        out.append(c.carried_mass)
    out += [piece for piece, _owners in c.carried_pieces or ()]
    return out


def _keep_overridden_com(inst, carrying, document, beyond):
    """The centre-of-mass and tensor part of :func:`_keep_overridden_mass`,
    after the parts were scaled to the record's mass.

    The parts are to weigh the record when it says more than they do
    (``beyond``), else themselves moved as the instance was moved inside
    an expanded one (``inst.mass_shift``)."""
    record = record_inertial(inst)
    if record is None or not record["mass"] > 0:
        return
    weighing = [c for c in carrying if c.sw_mass]
    unknown = [c.name for c in weighing
               if record_inertial(c) is None or c.name not in document]
    if unknown:
        _report.note(
            "cad",
            f"sub-assembly '{inst.name}' has Override Mass Properties in "
            f"SolidWorks, but {len(unknown)} of its parts have no "
            f"SolidWorks centre of mass ({', '.join(map(repr, unknown))}), "
            f"so its overridden centre of mass cannot be kept: its "
            f"expanded parts keep their own -- set the links' "
            f"`inertial:` in the joint config, or keep it whole with "
            f"`no_expand:`", subject=inst.link_name)
        return
    T_inv = np.linalg.inv(inst.world)
    parts = []
    for c in weighing:
        here = in_frame(record_inertial(c), document[c.name])
        if c.carried_mass:
            here = combine(here, in_frame(c.carried_mass, document[c.name]))
        parts.append(here)
    if not beyond:
        record = shifted_mass(combine(*parts), *inst.mass_shift)
    gap, shares = spread_record(record, parts)
    if gap <= AGREE_TOL:
        return
    moved = shares is not None and _move_parts(weighing, shares, T_inv)
    tensor_kept = moved
    if shares is not None and not moved:
        # the tensor share would give a part a tensor no body has: keep
        # the total and the centre of mass, each part its own tensor
        moved = _move_parts(weighing, [(d, (0.0,) * 6) for d, _ in shares],
                            T_inv)
    if not moved:
        _report.note(
            "cad",
            f"sub-assembly '{inst.name}' has its centre of mass set in "
            f"SolidWorks (Override Mass Properties) {gap * 1000:.3g} mm "
            f"from its parts', more than its expanded parts can take "
            f"with each one's centre of mass within its own mass and a "
            f"tensor a body can have, so the expanded parts keep their own "
            f"and the robot's "
            f"centre of mass misses the override by that much -- set the "
            f"links' `inertial:` in the joint config, or keep it whole "
            f"with `no_expand:`", subject=inst.link_name)
        return
    if inst.mass_scaled_to is None:
        _report.note(
            "corrected",
            f"sub-assembly '{inst.name}' has its centre of mass set in "
            f"SolidWorks (Override Mass Properties) {gap * 1000:.3g} mm "
            f"from its parts'; each expanded part's centre of mass moves "
            f"within its own mass, along the way its mass spreads"
            + (", and its inertia takes its share of the difference, to "
               "keep the override" if tensor_kept else
               " to keep it, but the override's inertia would give a part "
               "an inertia no body has, so the parts keep their own -- set "
               "the links' `inertial:` in the joint config to change it"),
            subject=inst.link_name)
    elif not tensor_kept:
        _report.note(
            "cad",
            f"sub-assembly '{inst.name}': its overridden inertia would give "
            f"an expanded part an inertia no body has, so the parts keep "
            f"their own -- set the links' `inertial:` in the joint config "
            f"to change it", subject=inst.link_name)


def _move_parts(parts, shares, T_inv):
    """Apply :func:`~..mass_model.spread_record`'s shares (instance frame)
    to each part's bodies in its own frame, posed as the robot poses it.
    False, and nothing changed, when a body would get a tensor no body
    has."""
    plans = []
    for c, (shift, per_kg) in zip(parts, shares):
        shift, per_kg = share_in_frame(
            shift, per_kg, (T_inv @ np.asarray(c.world, float))[:3, :3])
        for body in _bodies(c):
            after = shifted_mass(body, shift, per_kg)
            if (not validate_inertia(body["mass"], body["inertia"])
                    and validate_inertia(after["mass"], after["inertia"])):
                return False
        plans.append((c, shift, per_kg))
    for c, shift, per_kg in plans:
        own = record_inertial(c)
        if own is not None and own["mass"] > 0:
            own = shifted_mass(own, shift, per_kg)
            c.sw_com, c.sw_inertia = own["com"], list(own["inertia"])
        if c.carried_mass:
            c.carried_mass = shifted_mass(c.carried_mass, shift, per_kg)
        if c.carried_pieces:
            c.carried_pieces = [(shifted_mass(piece, shift, per_kg), owners)
                                for piece, owners in c.carried_pieces]
        c.mass_shift = ([float(v) for v in shift],
                        [float(v) for v in per_kg])
    return True



def _weight_carriers(view, child_of):
    """The kept children of an expanded instance that can carry weight.

    Parameters
    ----------
    view : InstanceView
        The instance in the graph's instance tree.
    child_of : dict
        Child name within the sub-graph -> the component replacing it.

    Returns
    -------
    tuple
        ``(names, held)``: the names of the kept children that are not
        frame-only, in the sub-graph's order, and the first of them holding
        the unit (else the first of them; None when there is none).
    """
    names = [cs.name for cs in view.components
             if cs.name in child_of and not child_of[cs.name].frame_only]
    held = next((n for n in names if child_of[n].sub_anchor),
                names[0] if names else None)
    return names, held


def _holds_rigidly(edge, relation):
    """Whether a mate edge holds its two parts on each other.

    It does when the build makes it fixed and its mates pin a position and
    fix the pair (:data:`~.mate_relation.RIGID`) without the
    orientation-only mates (PARALLEL, PERPENDICULAR, ANGLE), or it is a
    fastener the build welds or a joint the config forces fixed.

    Parameters
    ----------
    edge : MateEdge
        One of a sub-graph's edges.
    relation : callable
        ``relation(edge)``: the :class:`MateRelation` the build gives it
        (see :func:`_edge_relation`).

    Returns
    -------
    bool
        The edge holds its parts together.
    """
    # a coupling mate (gear, rack) relates two motions, it holds nothing
    if edge.types and all(t in _COUPLING_MATES for t in edge.types):
        return False
    rel = relation(edge)
    if rel.jtype != "fixed" or not rel.positional:
        return False
    # "fixed" is also what the build falls back to for mates it does not
    # see moving (PARALLEL only, a face on a face); only mates that fix
    # the pair, or a fastener the build welds, hold one part on the other
    if rel.rec.get("fastener") or rel.rec.get("force_fixed"):
        return True
    return _pins_rigidly(rel.rec.get("mates") or [])


def _pins_rigidly(mates):
    """Whether mates hold one part on the other without the orientation-only
    mates (PARALLEL, PERPENDICULAR, ANGLE): PARALLEL or ANGLE posing a hinge
    (the links of a drag chain) holds nothing.

    Parameters
    ----------
    mates : list of dict
        Mate records of one pair (see :func:`~.mate_relation.mate_records`).

    Returns
    -------
    bool
        What is left of them fixes the pair (:data:`~.mate_relation.RIGID`).
    """
    pinning = [m for m in mates
               if m.get("type") not in _ORIENTATION_ONLY_MATES]
    return mate_relation({
        "types": [m.get("type") for m in pinning],
        "mates": pinning}).dof == RIGID


def _weight_holder(view, name, carriers, relation):
    """The kept child carrying the weight of child ``name``, and its mates.

    ``name`` itself when it is kept to carry weight; else the first kept
    child (in the sub-graph's edge order) it is mated to; else the first
    kept child holding it rigidly through hidden children (see
    :meth:`~.instance_tree.InstanceView.rigid_holder` and
    :func:`_holds_rigidly`).

    Parameters
    ----------
    view : InstanceView
        The expanded instance in the graph's instance tree.
    name : str
        A child's name within the sub-graph.
    carriers : collection of str
        The kept children that can carry weight.
    relation : callable
        As for :func:`_holds_rigidly`.

    Returns
    -------
    tuple
        ``(holder, edges)``: the carrying child and the edges it holds
        ``name`` (or the last hidden child on the way) by; ``(None, [])``
        when nothing holds it.
    """
    if name in carriers:
        return name, []
    edges = list(getattr(view.subgraph, "edges", None) or [])
    mated = [e.b if e.a == name else e.a for e in edges
             if name in (e.a, e.b)]
    holder = next((n for n in mated if n in carriers), None)
    if holder is not None:
        return holder, [e for e in edges if {e.a, e.b} == {name, holder}]
    holder, edge = view.rigid_holder(
        name, carriers, lambda e: _holds_rigidly(e, relation))
    return holder, [] if edge is None else [edge]


def _owners_inside(edges, holder, prefix, relation):
    """The instance paths inside ``holder`` that mates of ``edges`` land on.

    Only edges that hold the part in place say where it is fastened: when
    any of them is one the build reads as moving (a housing on a bore,
    turning or sliding), its mates do not tell which side holds it and no
    owner is given.  Orientation-only mates (PARALLEL, PERPENDICULAR,
    ANGLE) align faces of any part and are not read, so the place does not
    depend on their order among the mates.

    Parameters
    ----------
    edges : list of MateEdge
        Edges of one sub-graph.
    holder : str
        A child's name within that sub-graph.
    prefix : str
        The expanded instance's name and ``'/'``: makes the owners, which
        a sub-graph records relative to itself, full instance paths.
    relation : callable
        ``relation(edge)``: the :class:`MateRelation` the build gives one
        of the sub-graph's edges (see :func:`_edge_relation`).

    Returns
    -------
    tuple of str
        The positional mates' owners below ``holder``, in mate order, each
        once; () when an edge moves or there is no edge.
    """
    if not edges or any(relation(e).jtype != "fixed" for e in edges):
        return ()
    inside = holder + "/"
    return tuple(dict.fromkeys(
        prefix + owner for e in edges for g in e.mates or ()
        if g.type not in _ORIENTATION_ONLY_MATES
        for owner in g.owners or () if owner.startswith(inside)))


def _pass_carried_mass(inst, view, child_of, relation):
    """Hand the weight an expanded instance carried on to its parts.

    A kept sub-assembly can carry hidden parts of the sub-assembly around it
    (see :func:`_carry_hidden_mass`); expanding it in turn passes each
    piece of that weight, unchanged and at the same place, to the part its
    mates land on (``Component.carried_pieces``): that part when it is
    kept, else the part carrying it as :func:`_weight_holder` finds one.
    A piece whose mates name no part of it, or a part nothing holds, goes
    to the part holding the unit, as all of it did before the pieces were
    kept apart.

    Parameters
    ----------
    inst : Component
        The sub-assembly instance being expanded, with ``carried_mass``.
    view : InstanceView
        The instance in the graph's instance tree.
    child_of : dict
        Child name within the sub-graph -> the component replacing it.
    relation : callable
        ``relation(edge)``: the :class:`MateRelation` the build gives one
        of the sub-graph's edges (see :func:`_edge_relation`).
    """
    carriers, held = _weight_carriers(view, child_of)
    if held is None:
        print(f"        {inst.carried_mass['mass']:.6g} kg of hidden parts "
              f"carried by '{inst.name}' left without weight: no part of it "
              "is kept to carry it")
        return
    prefix = inst.name + "/"
    pieces = inst.carried_pieces or [(inst.carried_mass, ())]
    groups = {}
    for piece, owners in pieces:
        target, passed = held, ()
        for owner in owners:
            if not owner.startswith(prefix):
                continue
            child = owner[len(prefix):].split("/")[0]
            holder, edges = _weight_holder(view, child, carriers, relation)
            if holder is None:
                continue
            target = holder
            passed = (owners if holder == child
                      else _owners_inside(edges, holder, prefix, relation))
            break
        groups.setdefault(target, []).append((piece, passed))
    for target, items in groups.items():
        carrier = child_of[target]
        to_carrier = np.linalg.inv(carrier.world) @ inst.world
        # all of it on one part: the lumped weight, as it always was
        whole = (inst.carried_mass if len(groups) == 1
                 else combine(*(piece for piece, _owners in items)))
        carrier.carried_mass = combine(carrier.carried_mass,
                                       in_frame(whole, to_carrier))
        carrier.carried_pieces = [
            *(carrier.carried_pieces or ()),
            *((in_frame(piece, to_carrier), owners)
              for piece, owners in items)]


def _carry_hidden_mass(inst, view, mass, child_of, dropped, relation,
                       own=None):
    """Put the weight of an expanded sub-assembly's hidden parts on its parts.

    SolidWorks' mass properties of a sub-assembly count its hidden parts, so
    the instance kept whole weighs them.  Expanded, a hidden part is left
    out, or kept as a frame without geometry or weight when visible parts
    hang on it (see :func:`_hidden_anchors`); either way its weight would be
    lost.  Each hidden part's weight is carried instead by one part the
    expansion keeps, at the hidden part's own pose: the total mass and the
    centre of mass stay those of the whole sub-assembly, and nothing hidden
    is drawn or collides.

    The carrier is the first kept part (in the sub-assembly's edge order)
    the hidden part is mated to.  A hidden part mated to no kept part rides
    the first kept part that holds it rigidly through other hidden parts
    (see :meth:`~.instance_tree.InstanceView.rigid_holder`): a lid screwed
    to a hidden shell on a turning horn moves with the horn.  An edge holds
    rigidly when the build makes it fixed and its mates pin a position and
    fix the pair (:data:`~.mate_relation.RIGID`) without the
    orientation-only mates (PARALLEL, PERPENDICULAR, ANGLE), or it is a
    fastener the build welds or a joint the config forces fixed; mates that
    only align faces or leave a swing (PARALLEL, TANGENT, a face on a face,
    a hinge an ANGLE mate poses) do not (see :func:`_holds_rigidly`).  When
    nothing holds it rigidly, the part holding the unit carries it, else the
    first kept part.  A carrier that is a sub-assembly kept for now also
    records which of its parts the mates land on, so expanding it later
    puts the weight there (see :func:`_pass_carried_mass`).  A hidden
    sub-assembly weighs what its record says, or its parts' total (see
    :class:`~.mass_model.MassModel`).  A hidden part with no SolidWorks mass
    is not counted, as it is not in the kept-whole mass either.

    Parameters
    ----------
    inst : Component
        The sub-assembly instance being expanded.
    view : InstanceView
        The instance in the graph's instance tree.
    mass : MassModel
        Mass properties of that tree.
    child_of : dict
        Child name within the sub-graph -> the component replacing it; a
        carrier's ``carried_mass`` and ``carried_pieces`` change in place.
    dropped : list of ComponentState
        The hidden children the expansion leaves out.
    relation : callable
        ``relation(edge)``: the :class:`MateRelation` the build gives one
        of the sub-graph's edges (see :func:`_edge_relation`).
    own : dict, optional
        ``{child name: signs}``: the plane of its own frame each child of
        an opposite-hand instance is reflected through
        (:meth:`~..mass_model.MassModel.own_reflection`).
    """
    from ..limb_mirror import _reflection

    own = own or {}
    hidden = [(cs, view.child_world(cs.name, cs.world_matrix(), inst.world))
              for cs in dropped]
    hidden += [(cs, child_of[cs.name].world) for cs in view.components
               if cs.name in child_of and child_of[cs.name].hidden_support]
    # the part the record weighs sits reflected in its own frame
    hidden = [(cs, world @ _reflection(own.get(cs.name, (1, 1, 1))))
              for cs, world in hidden]
    if not hidden:
        return
    carriers, held = _weight_carriers(view, child_of)
    if held is None:
        print(f"        {len(hidden)} hidden part(s) left without weight: "
              "no part of the sub-assembly is kept to carry it")
        return
    nodes = {node.name: node for node in view.node.children}
    total, count = 0.0, 0
    for cs, world in hidden:
        node = nodes.get(cs.name)
        info = (mass.inertial(node) if node is not None
                else record_inertial(cs))
        if info is None or not info["mass"] > 0:
            continue
        name, held_by = _weight_holder(view, cs.name, carriers, relation)
        carrier = child_of[name if name is not None else held]
        moved = in_frame(dict(info, method="hidden"),
                         np.linalg.inv(carrier.world) @ world)
        carrier.carried_mass = combine(carrier.carried_mass, moved)
        # which part inside the carrier holds it, for when the carrier is
        # a sub-assembly expanded in turn (see _pass_carried_mass)
        owners = (_owners_inside(held_by, name, inst.name + "/", relation)
                  if name is not None else ())
        carrier.carried_pieces = [*(carrier.carried_pieces or ()),
                                  (moved, owners)]
        total += info["mass"]
        count += 1
    if count:
        print(f"        {count} hidden part(s), {total:.6g} kg, weigh on the "
              "parts they are mated to")
