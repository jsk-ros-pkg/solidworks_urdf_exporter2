"""Reading from SolidWorks (COM): components, coordinate systems, the mate
graph, limit / hinge / width mates and extract_graph.
"""

from __future__ import annotations

import functools
import os
import re

import numpy as np
from skrobot.coordinates.math import matrix_relative

from .. import read_failures
from .. import report as _report
from ..geometry import matrix_to_xyz_rpy, transform_to_matrix
from ..instance_tree import InstanceTree
from ..joint_types import is_movable
from ..mate_relation import _ET_CIRCLE, _ET_CYL, _ET_LINE
from ..name_index import ExcludeList, below
from ..state import (
    ORIGIN,
    CoordinateSystemState,
    ReferenceAxisState,
    edge_ends,
)
from ..swcom import (
    as_iface,
    component_identity,
    per_document,
    raise_if_dead,
    read_prop,
    safe_call,
    safe_prop,
)
from . import cad_record
from .mass import _read_part_props
from .mateless import note_mate_less
from .records import (
    CONCENTRIC,
    MATE_TYPES,
    Component,
    Port,
    _config_error,
    safe_name,
    unique_name,
)
from .ties import clearly_below


def _top_level(full_name):
    return full_name.split("/")[0] if full_name else full_name


# ------------------------------------------------------------------ CAD frames
# A named SolidWorks coordinate system is the designer's own statement of "this
# spot, in this orientation, matters" -- a sensor mount, a tool point, a mating
# face.  Emit each one as a frame-only link (no visual/collision/inertial): the
# same empty ``dummy_link`` on a fixed joint the editor's end-coords tool and
# the SW2URDF component-less links already produce.

def _instances(graph, tree=None):
    """``(sub-assemblies, nested parts)``: both ``{path: [(name, world)]}``,
    the first keyed as the graph's ``subassemblies`` (a file's other
    configurations apart, see :func:`~.instance_tree.subgraph_key_of`), the
    second the parts INSIDE sub-assemblies at every depth
    (``a-1/b-1/c-1``), posed the same way.  Hidden components are listed
    too: a frame authored in one still has a place.  A frame authored in a
    sub-assembly document belongs to every instance of that sub-assembly, so
    each instance gets its own copy of the frame.  Poses use the as-posed
    ``deep_worlds`` transform when the extract captured one (a flexible
    instance poses its internals its own way), else compose the instance
    chain.  ``tree`` is the graph's :class:`InstanceTree` when the caller
    already walked it."""
    out, parts = {}, {}
    tree = tree if tree is not None else InstanceTree(graph)
    for node in tree:
        if not node.instanced_file:
            if node.parent is not None and node.part_path:
                parts.setdefault(node.part_path, []).append(
                    (node.path, node.world))
            continue
        out.setdefault(tree.subgraph_key(node) or node.part_path, []).append(
            (node.path, node.world))
    return out, parts


def _document_world_posed_by(tree, inst_path, inst_world, owner):
    """The root pose of a sub-assembly document as its owner part sits.

    A frame drawn in a sub-assembly document on one of its parts belongs to
    that part.  A flexible instance can pose the part away from where the
    sub-assembly's own file has it, so the frame follows the part's posed
    world, not the instance's: the document is placed where the part's
    posed world puts it, given the part's pose in the file.

    Parameters
    ----------
    tree : InstanceTree
        The graph's instance tree.
    inst_path : str
        The sub-assembly instance's full nested path.
    inst_world : numpy.ndarray
        4x4 root pose of the instance.
    owner : str or None
        The frame's ``owner_component``, a path within the sub-assembly
        document; None when the frame was built on the document's own
        origin or planes.

    Returns
    -------
    numpy.ndarray
        4x4 root pose of the document frame: ``inst_world`` when the frame
        has no owner, or no node of the tree is that owner, else the owner's
        posed world composed with the inverse of its pose in the file (equal
        to ``inst_world`` when the part sits at its file pose).
    """
    if not owner:
        return inst_world
    inst = tree.find(inst_path)
    node = tree.find(f"{inst_path}/{owner}")
    if inst is None or node is None:
        return inst_world
    in_file = np.eye(4)
    cur = node
    while cur is not inst:
        in_file = cur.local @ in_file
        cur = cur.parent
    return node.world @ np.linalg.inv(in_file)


def _frame_link_name(cad_name):
    """A URDF link name for a coordinate system named in CAD.

    Preserve the coordinate-system convention for labels without ASCII
    letters. For example, the Japanese label '座標系1' becomes 'coord1'."""
    raw = str(cad_name or "")
    if not re.search(r"[A-Za-z]", raw):
        digits = re.sub(r"[^0-9]", "", raw)
        return f"coord{digits}" if digits else "coord"
    return safe_name(raw)


def _link_depths(joints, base_link):
    """``{link name: moving joints between it and the base}``.

    Fixed joints do not count: which part of a rigid body the others are
    fixed to is a convention, not a distance."""
    parent_of = {j.child: j.parent for j in joints}
    moves = {j.child: is_movable(j.jtype) for j in joints}
    depth = {base_link: 0}

    def depth_of(link):
        chain = []
        cur = link
        guard = 0
        while cur not in depth and cur in parent_of and guard < 10000:
            chain.append(cur)
            cur = parent_of[cur]
            guard += 1
        d = depth.get(cur, 0)
        for name in reversed(chain):
            d += moves[name]
            depth[name] = d
        return depth.get(link, d)

    for j in joints:
        depth_of(j.child)
    return depth


def coordinate_system_ports(graph, comps, joints, anchors, base,
                            mode="auto", consumed=(), carried=None):
    """Named CAD coordinate systems -> ``Port`` (frame-only ``dummy_link``).

    Three sources, each with an unambiguous owner:

    * a frame in a PART document travels with that part -- every instance of
      the part gets one, on that instance's link (a part inside a sub-assembly
      kept as one rigid link puts it on that sub-assembly's link);
    * a frame in a SUB-ASSEMBLY document travels with that sub-assembly -- one
      per instance -- or, when built on one of its parts (``owner_component``),
      with that part as the instance poses it (a flexible instance may turn the
      part away from the sub-assembly file's pose);
    * a frame in the TOP-LEVEL assembly hangs off the component its origin
      selection was built on (``owner_component``), falling back to the base
      link when it was built on the assembly's own origin/planes.

    When the owning component was expanded into its children (so its own link
    no longer exists), the frame lands on the child with the fewest moving
    joints between it and the base.

    ``mode``: ``'auto'`` (default, every frame except those an SW2URDF config
    already consumed as a link anchor), ``'all'``, ``'off'``, or an explicit
    list of coordinate-system names (a listed name the assembly has no frame
    of is reported, as a misspelt mode is).  ``consumed`` is that SW2URDF anchor-name
    set.  ``anchors`` maps component name -> the 4x4 frame its URDF origins are
    expressed in (see :func:`_finalize_tree`).  ``carried`` maps a component
    fixed to another one where it sits to that one: its frames hang off that
    one's link (:func:`_sw2urdf_frame_carriers`).

    A frame keeps its own name when no other frame has it; frames sharing a
    name are prefixed with the link of the component that owns them.  For an
    expanded sub-assembly that is the link name the instance has when it is
    kept whole (``clip_1_grip``), so the name says whose frame it is and does
    not change with the part that happens to carry it."""
    wanted = None
    if isinstance(mode, (list, tuple, set)):
        wanted = {str(m) for m in mode}
        mode = "select"
    else:
        mode = str(mode).strip().lower()
        # YAML reads a bare `off:` as False and `on:`/`yes:` as True
        mode = {"false": "off", "true": "auto", "": "auto"}.get(mode, mode)
        if mode == "select":
            # `select` is what a list of names means; the word alone names no
            # frame, and guessing `auto` or `off` would make frames the config
            # did not ask for, or drop the ones it meant to keep
            raise _config_error(
                "coordinate_system_links: 'select' needs the names of the "
                "coordinate systems to keep -- write them as a list "
                "(coordinate_system_links: [<CoordSys name>, ...]), or use "
                "auto, all or off")
        if mode not in ("auto", "all", "off"):
            raise _config_error(
                f"coordinate_system_links: {mode!r} is not one of auto, "
                "all, off or a list of coordinate system names")
    if mode == "off":
        return []
    consumed = {str(c) for c in (consumed or ())}

    def selected(name):
        if mode == "select":
            return name in wanted
        if mode == "auto":
            return name not in consumed
        return True

    by_name = {c.name: c for c in comps}
    depth = _link_depths(joints, base.link_name)

    def owner_link(owner):
        """``(component, name prefix)`` of the surviving link an owning
        component maps to: the owner itself, else the child closest to the
        base when it was expanded, else the same for its parent, and so on
        up the path; ``(None, None)`` when nothing of the path is built.
        The prefix is None for a component that has its own link, whose name
        it is, and the link name of the instance for an expanded one."""
        steps = owner.split("/")
        for k in range(len(steps), 0, -1):
            name = "/".join(steps[:k])
            if name in by_name:
                return name, None
            kids = [c.name for c in comps if below(c.name, name)]
            if kids:
                node = tree.find(name)
                carrier = min(kids, key=lambda n: (
                    depth.get(by_name[n].link_name, 10 ** 6), n))
                return carrier, node.link_name or node.link_stem
        return None, None

    # (owner component name, frame, world 4x4 of the owning DOCUMENT)
    todo = []
    for cs in getattr(graph, "coordinate_systems", None) or []:
        todo.append((cs.owner_component or base.name, cs, np.eye(4)))
    tree = InstanceTree(graph)
    sub_instances, nested_parts = _instances(graph, tree)
    for path, frames in sorted(
            (getattr(graph, "part_coordinate_systems", None) or {}).items()):
        for c in comps:
            if c.part_path == path:
                for cs in frames:
                    todo.append((c.name, cs, c.world))
        # a part inside a sub-assembly that was NOT expanded is no component of
        # its own: its frames ride on the link of its nearest enclosing
        # sub-assembly that is one, posed through the instance chain
        for inst_name, inst_world in nested_parts.get(path, []):
            if inst_name in by_name:
                continue
            for cs in frames:
                todo.append((inst_name, cs, inst_world))
    for path, sub in sorted(
            (getattr(graph, "subassemblies", None) or {}).items()):
        frames = getattr(sub, "coordinate_systems", None) or []
        for inst_name, inst_world in sub_instances.get(path, []):
            for cs in frames:
                owner = (f"{inst_name}/{cs.owner_component}"
                         if cs.owner_component else inst_name)
                todo.append((owner, cs, _document_world_posed_by(
                    tree, inst_name, inst_world, cs.owner_component)))

    out = []
    skipped = []
    for owner, cs, doc_world in todo:
        if not selected(cs.name):
            continue
        link_owner, prefix = owner_link(owner)
        link_owner = (carried or {}).get(link_owner, link_owner)
        if link_owner is None or link_owner not in anchors:
            skipped.append(cs.name)
            continue
        world = np.asarray(doc_world, float) @ cs.document_from_frame_matrix()
        xyz, rpy = matrix_to_xyz_rpy(matrix_relative(anchors[link_owner],
                                                     world))
        link = by_name[link_owner].link_name
        out.append((prefix or link, _frame_link_name(cs.name), link,
                    list(xyz), list(rpy), owner))
    if skipped:
        _report.note("cad", f"{len(skipped)} coordinate system(s) hang off a "
              f"component that is not in the model; skipped: "
              + ", ".join(sorted(set(skipped))))
    if mode == "select":
        unknown = sorted(wanted - {cs.name for _owner, cs, _w in todo})
        if unknown:
            known = sorted({cs.name for _owner, cs, _w in todo})
            raise _config_error(
                f"coordinate_system_links names {len(unknown)} coordinate "
                f"system(s) the assembly does not have: "
                + ", ".join(repr(n) for n in unknown)
                + f" (it has {known}) -- fix the name in the joint config")

    # a frame name repeated across instances (or documents) is disambiguated by
    # its owner's link, so every dummy_link has a name that says whose it is.
    # Frames sharing a prefix and a name are numbered in the order they were
    # collected above -- by part document, then the graph's component order
    # -- which ``carried`` leaves alone: it moves a frame to another link,
    # never ahead of or behind another frame.
    order = {id(row): i for i, row in enumerate(out)}
    out.sort(key=lambda r: (r[0], r[1], order[id(r)]))
    counts = {}
    for _prefix, name, *_rest in out:
        counts[name] = counts.get(name, 0) + 1
    ports, used = [], set()
    for prefix, name, link, xyz, rpy, owner in out:
        final = name if counts[name] == 1 else safe_name(f"{prefix}_{name}")
        stem, i = final, 1
        while final in used:
            i += 1
            final = f"{stem}_{i}"
        used.add(final)
        ports.append(Port(name=final, parent_link=link, xyz=xyz, rpy=rpy,
                          cad_frame=(owner, name)))
    return ports


def _props_key(path, config):
    """What a document's mass properties belong to.  The CONFIGURATION is in
    it: mass, centre of mass and inertia are per-configuration."""
    return (path.lower(), config or None)


def _props_of(comp):
    """A component's record as :func:`_read_part_props` gives it."""
    sw = None if comp.sw_mass is None else {
        "mass": comp.sw_mass, "com": comp.sw_com, "inertia": comp.sw_inertia,
        "overridden": comp.sw_mass_overridden}
    return comp.material, comp.density, sw, comp.appearance


_SW_THIS_CONFIGURATION = 1      # swInConfigurationOpts_e.swThisConfiguration


def component_appearance_color(ct):
    """RGBA (0..1) of an appearance set ON the component ``ct`` in its parent
    assembly, or None when the component shows its part's own appearance.

    A component-level appearance lives in the parent assembly's display state,
    not in the part document, so neither the part's ``GetRenderMaterials2``
    nor the per-part mesh sees it.  It is read from the component itself: ``HasMaterialPropertyValues`` says whether there is one,
    and ``GetMaterialPropertyValues2(swThisConfiguration)`` (falling back to
    the ``MaterialPropertyValues`` property) gives ``[R, G, B, ambient,
    diffuse, specular, shininess, transparency, emission]``, colours 0..1 and
    -1 for "not set".  Best-effort: any COM failure leaves it None."""
    if ct is None:
        return None
    if safe_call(ct, "HasMaterialPropertyValues") is False:
        return None
    vals = safe_call(ct, "GetMaterialPropertyValues2",
                     _SW_THIS_CONFIGURATION, None)
    if not _material_values_set(vals):
        vals = safe_prop(ct, "MaterialPropertyValues")
    if not _material_values_set(vals):
        return None
    rgb = [float(v) for v in list(vals)[:3]]
    alpha = 1.0
    try:
        transparency = float(list(vals)[7])
        if 0.0 <= transparency <= 1.0:
            alpha = 1.0 - transparency
    except (IndexError, TypeError, ValueError):
        pass
    return [*rgb, alpha]


def _material_values_set(vals):
    """Do ``vals`` (a MaterialPropertyValues array) carry a real colour?"""
    try:
        rgb = [float(v) for v in list(vals)[:3]]
    except (TypeError, ValueError):
        return False
    return len(rgb) == 3 and all(0.0 <= v <= 1.0 for v in rgb)


def extract_components(doc, exclude=None, progress=None,
                       part_coordinate_systems_out=None,
                       part_frames_scanned=None, known_props=None,
                       owner_path=None, part_reference_axes_out=None):
    """``progress(link_name)`` -- if given -- is called as each component is
    about to be read (its material/mass-property lookup is the per-part cost),
    so a UI can show WHICH part the (multi-minute) load is on, not just a stage.

    ``part_coordinate_systems_out`` -- if given -- is filled with
    ``{part_path: [CoordinateSystemState, ...]}`` for the parts that define a
    coordinate system.  It rides along with the mass-property read, which
    already opens each unique part document once, so it costs one extra feature
    walk per part file and no extra document loads.

    ``part_frames_scanned`` -- if given -- maps ``lower-cased part path -> the
    path as SolidWorks reported it`` for every part whose feature tree has
    already been walked, SHARED across every document of one extraction (the
    caller may also pre-seed it from a disk cache).  Pass it whenever
    ``part_coordinate_systems_out`` is passed: without it the already-done test
    falls back to ``path in part_coordinate_systems_out``, which only records
    parts that HAVE a coordinate system, so every part without one -- almost all
    of them -- is re-walked in each document and each referenced configuration
    it appears in.

    ``part_reference_axes_out`` -- if given, alongside
    ``part_coordinate_systems_out`` -- is filled with ``{part_path:
    [ReferenceAxisState, ...]}`` for the parts that define a reference axis,
    read in the same feature walk.

    ``known_props`` -- ``{_props_key(path, configuration): _props_of(...)}`` of
    documents read before: they are not shown in that configuration and read
    again.

    ``owner_path`` -- the identity of ``doc`` (default its ``GetPathName``):
    each component's ``part_path`` is its
    :func:`~sw2robot.exporter.swcom.component_identity` under it."""
    owner_path = owner_path or safe_prop(doc, "GetPathName")
    raw = list(safe_call(doc, "GetComponents", True) or [])
    # an entry naming a top-level instance exactly is that instance only
    exclude = ExcludeList.of(exclude, {
        str(n).lower() for n in (
            safe_prop(as_iface(c, "IComponent2"), "Name2")
            for c in (raw if exclude else ())) if n})
    comps = []
    used = set()
    n_skipped = 0
    n_excluded = 0
    # (part_path, configuration) -> (material name, density kg/m^3, mass props).
    # The CONFIGURATION belongs in the key: mass, centre of mass and inertia are
    # per-configuration (a part saved on 'variant_b' weighs 18.7 g where the
    # 'Default' the assembly references weighs 10.2 g), and the shared document
    # opens on the file's saved-active config, not this instance's.
    matcache = dict(known_props or {})

    def _material_of(ct, path, config, is_asm=False):
        from ..mesh import _show_config  # lazy: mesh imports model back

        key = _props_key(path, config)
        if key in matcache:
            return matcache[key]
        props = (None, None, None, None)
        md = None
        try:
            md = safe_call(ct, "GetModelDoc2")
            if md is not None:
                # read on the config this INSTANCE references, not on whatever
                # the shared doc happens to show
                _show_config(md, config)
                props = _read_part_props(md, is_assembly=is_asm)
        except Exception as e:
            read_failures.record(read_failures.MASS, path, e)
        # Walking a part's feature tree is by far the most expensive thing in an
        # extraction: measured 121 s of a 410 s run on a 62-part assembly (4514
        # features, ~1.25 s per FeatureManager.GetFeatures plus ~10 ms per
        # GetTypeName2), and it found zero coordinate systems.  So do it at most
        # once per part FILE -- see part_frames_scanned on why the results dict
        # is not a sufficient already-done marker.
        if (md is not None and not is_asm
                and part_coordinate_systems_out is not None):
            scan_key = (path or "").lower()
            done = (scan_key in part_frames_scanned
                    if part_frames_scanned is not None
                    else path in part_coordinate_systems_out)
            if not done:
                if part_frames_scanned is not None:
                    part_frames_scanned[scan_key] = path
                try:
                    frames, axes = extract_frames_and_axes(md)
                except Exception as e:
                    read_failures.record(read_failures.FRAMES, path, e)
                    frames, axes = [], []
                if frames:
                    part_coordinate_systems_out[path] = frames
                if axes and part_reference_axes_out is not None:
                    part_reference_axes_out[path] = axes
        matcache[key] = props
        return props
    for c in raw:
        ct = as_iface(c, "IComponent2")
        name = safe_prop(ct, "Name2")
        state = safe_call(ct, "GetSuppression")
        if not name or state == 0:
            n_skipped += 1
            # name a dropped part so a missing link (e.g. a suppressed finger)
            # is diagnosable instead of silently vanishing from the tree
            print(f"      skip component: name={name!r} "
                  f"suppression={state} (0=suppressed)")
            continue
        if exclude.names(name):
            n_excluded += 1
            continue
        path = component_identity(safe_prop(ct, "GetPathName"), owner_path)
        is_asm = bool(path and path.lower().endswith(".sldasm"))
        world = read_failures.component_world(ct, name)
        if world is None:       # recorded; placed at the origin as before
            world = np.eye(4)
        fixed = bool(safe_call(ct, "IsFixed"))
        dofs = dofs_error = None
        try:
            dofs = ct.GetRemainingDOFs()
            dof = dofs[0]
        except Exception as e:
            # informational only (nothing is built from it); a dead
            # SolidWorks stops the run; the CAD record reports it
            raise_if_dead(e, "reading remaining DOFs", name)
            dof = None
            dofs_error = e
        ln = unique_name(safe_name(name), used)
        if progress:
            progress(ln)
        cfg = safe_prop(ct, "ReferencedConfiguration") or None
        material = density = appearance = None
        sw = None
        # A LINK IS OFTEN A SUB-ASSEMBLY, so read its mass too -- see
        # _sw_props_of.  Only the material/density lookup stays part-only.
        if path:
            material, density, sw, appearance = _material_of(ct, path, cfg, is_asm)
        sw = sw or {}
        comps.append(Component(name=name, link_name=ln, part_path=path,
                               is_subassembly=is_asm, world=world,
                               fixed=fixed, dof=dof,
                               material=material, density=density,
                               appearance=appearance,
                               sw_mass=sw.get("mass"), sw_com=sw.get("com"),
                               sw_inertia=sw.get("inertia"),
                               sw_mass_overridden=sw.get("overridden", False),
                               configuration=cfg,
                               color=component_appearance_color(ct),
                               solving=(_component_solving(ct) if is_asm
                                        else None)))
        cad_record.read_component(comps[-1], ct, dofs, dofs_error)
    if n_skipped or n_excluded:
        print(f"      (skipped {n_skipped} suppressed/unnamed, "
              f"excluded {n_excluded} components)")
    # Deterministic order so the spanning tree / base choice are reproducible
    # regardless of the order SolidWorks happens to return components in.
    comps.sort(key=lambda c: c.name)
    return comps


def _entity_axis_world(me):
    """World (point, unit-dir) of a concentric mate entity's axis, or None.

    ``IMateEntity2.EntityParams`` returns ``[px,py,pz, dx,dy,dz, radius, ...]``
    ALREADY IN ASSEMBLY (world) COORDINATES -- do NOT apply the component's
    Transform2 (that double-transforms it; verified by the fact that the two
    entities of a concentric mate are only co-axial in world when used raw)."""
    ep = safe_prop(me, "EntityParams")
    if not ep or not hasattr(ep, "__iter__"):
        return None
    vals = list(ep)
    if len(vals) < 6:
        return None
    p = np.asarray(vals[0:3], float)
    d = np.asarray(vals[3:6], float)
    n = np.linalg.norm(d)
    if n < 1e-9:
        return None
    return (p, d / n)


# swComponentSolvingOption_e
_SOLVING_MODES = {0: "rigid", 1: "flexible"}


def _component_solving(component):
    """A sub-assembly occurrence's Solve as mode, or None.

    Parameters
    ----------
    component : IComponent2
        The occurrence.

    Returns
    -------
    str or None
        ``"rigid"`` or ``"flexible"``; None when SolidWorks does not say.
    """
    return _SOLVING_MODES.get(_com_int(safe_prop(component, "Solving")))


def _mate_key(owners, etypes, points, dirs):
    """A mate's identity within one document: its entities' components,
    kinds and world geometry, rounded, in a fixed order.  The same mate read
    through a component's ``GetMates`` and through its feature gets the same
    key; a face mate and an edge mate at the same place do not."""
    return tuple(sorted(
        (owner or "", etype if etype is not None else -1,
         tuple(round(float(v), 7) for v in point),
         tuple(round(float(v), 7) for v in direction))
        for owner, etype, point, direction
        in zip(owners, etypes, points, dirs)))


def _concentric_lock_rotations(doc, suppression=None):
    """The Lock rotation option of every concentric mate of ``doc``.

    The ``IMate2`` that ``IComponent2.GetMates`` returns has no feature to
    read the option from, so the mate features are walked instead and
    matched to those mates by :func:`_mate_key`.

    Parameters
    ----------
    doc : IModelDoc2
        An assembly.
    suppression : MateSuppression, optional
        Its :func:`mate_suppression`, when the caller has it already.

    Returns
    -------
    dict
        :func:`_mate_key` -> bool, for each concentric mate that is not
        suppressed and whose option could be read.
    """
    out = {}
    suppression = suppression or mate_suppression(doc)
    for mf in mate_features(doc):
        if mf.type_name != "MateConcentric" or suppression.leaves_out(mf):
            continue
        data = as_iface(safe_call(mf.feature, "GetDefinition"),
                        "IConcentricMateFeatureData")
        locked = _com_int(safe_prop(data, "LockRotation"))
        if locked is None or mf.mate is None:
            continue
        out[mf.key] = bool(locked)
    return out


class MateFeature:
    """One feature of a document's MateGroup, read once.

    ``feature`` is the ``IFeature``, wrapped where it was obtained;
    ``type_name`` its ``GetTypeName2``.  ``name``, ``mate`` (the wrapped
    ``IMate2`` of ``GetSpecificFeature2``), ``mate_type`` and ``entities``
    are read the first time a user asks and kept for the next one, so the
    number of COM calls does not grow with the number of users."""

    def __init__(self, feature, type_name):
        self.feature = feature
        self.type_name = type_name

    @functools.cached_property
    def name(self):
        return safe_prop(self.feature, "Name") or ""

    @functools.cached_property
    def mate(self):
        """The ``IMate2``; None for an in-place mate, which is no
        ``IMate2`` (see :attr:`in_place`)."""
        if self.type_name == IN_PLACE_MATE:
            return None
        return as_iface(safe_call(self.feature, "GetSpecificFeature2"),
                        "IMate2")

    @functools.cached_property
    def in_place(self):
        """The ``IMateInPlace`` of an in-place mate (type name
        :data:`IN_PLACE_MATE`), else None."""
        if self.type_name != IN_PLACE_MATE:
            return None
        return as_iface(safe_call(self.feature, "GetSpecificFeature2"),
                        "IMateInPlace")

    @functools.cached_property
    def mate_type(self):
        return (_com_int(safe_prop(self.mate, "Type"))
                if self.mate is not None else None)

    @functools.cached_property
    def read_errors(self):
        """``{member: repr(exception)}`` of the members read through
        :meth:`read` whose reading raised; the CAD record
        (:mod:`.cad_record`) reports them."""
        return {}

    def read(self, obj, member, label=None):
        """``obj.member`` (property or no-argument method), None when the
        read raised: noted in :attr:`read_errors` under ``label`` or
        ``member``.

        It goes on with None as the ``safe_prop`` it took over did: the
        build reads these values as before (a mate entity it cannot read is
        left out), and the failure is kept for the CAD record, which
        reports it in ``read_failures``."""
        try:
            return read_prop(obj, member)
        except Exception as e:
            raise_if_dead(e, f"reading {label or member} of a mate", self.name)
            self.read_errors[label or member] = repr(e)
            if isinstance(e, AttributeError):
                self.absent.add(label or member)
            return None

    @functools.cached_property
    def absent(self):
        """The members of :attr:`read_errors` that the object has not (an
        ``AttributeError``), as opposed to a read SolidWorks refused."""
        return set()

    @functools.cached_property
    def suppressed(self):
        """``IFeature.IsSuppressed`` in the configuration shown: True,
        False, or None when it could not be read (see :attr:`read_errors`).
        The one read of a mate's suppression."""
        value = _com_int(self.read(self.feature, "IsSuppressed"))
        return bool(value) if value is not None else None

    @functools.cached_property
    def raw_entities(self):
        """Each mate entity as SolidWorks answered, read once for the build
        (:attr:`entities`) and the CAD record: a dict with ``owner``
        (:func:`_reference_owner`), ``reference_type``, ``params``
        (``EntityParams`` whole) and ``entity``, the ``IMateEntity2`` (None
        when SolidWorks gave none).  A member whose reading raised is None
        and noted in :attr:`read_errors` as ``entity <i> <member>``."""
        out = []
        for i in range(safe_call(self.mate, "GetMateEntityCount") or 0):
            me = as_iface(safe_call(self.mate, "MateEntity", i),
                          "IMateEntity2")
            ent = {"owner": None, "reference_type": None, "params": None,
                   "entity": me}
            if me is None:
                self.read_errors[f"entity {i}"] = "SolidWorks gave no entity"
            else:
                def read(obj, member, i=i):
                    return self.read(obj, member, f"entity {i} {member}")
                ent["reference_type"] = read(me, "ReferenceType")
                ent["params"] = read(me, "EntityParams")
                ent["owner"] = _reference_owner(
                    as_iface(read(me, "ReferenceComponent"), "IComponent2"),
                    read)
            out.append(ent)
        return out

    @functools.cached_property
    def entities(self):
        """``[(owner, _entity_geo or None)]`` per mate entity, ``owner`` as
        :func:`_entity_owner` gives it."""
        return [(e["owner"],
                 _entity_geo_of(e["reference_type"], e["params"])
                 if e["entity"] is not None else None)
                for e in self.raw_entities]

    @functools.cached_property
    def key(self):
        """:func:`_mate_key` of this mate, from the entities whose geometry
        could be read: the key the same mate gets in
        :func:`build_mate_graph`."""
        owners, etypes, points, dirs = [], [], [], []
        for owner, eg in self.entities:
            if eg is not None:
                owners.append(owner)
                etypes.append(eg[0])
                points.append(eg[1])
                dirs.append(eg[2])
        return _mate_key(owners, etypes, points, dirs)


#: ``GetTypeName2`` of the mate a part made in the context of an assembly
#: gets: its ``GetSpecificFeature2`` is an ``IMateInPlace``, not an ``IMate2``
IN_PLACE_MATE = "MateInPlace"


class MateSuppression:
    """Which mates of one document are suppressed in the configuration
    shown: the one place that decides it for every reader of the build
    (edges, ground, origin, limit joints, lock rotation, dof folder).

    A mate FEATURE knows whether it is suppressed (``IsSuppressed``, read
    once in :attr:`MateFeature.suppressed`); the ``IMate2`` that
    ``IComponent2.GetMates`` returns does not, and is matched to its
    feature by :func:`_mate_key`.  A key that a suppressed feature and a
    live one share is kept.  A mate whose suppression could not be read is
    kept, as before, and the failed read recorded (``read_failures``).

    Parameters
    ----------
    features : list of MateFeature
        :func:`mate_features` of the document.
    """

    def __init__(self, features):
        self._suppressed, self._live = set(), set()
        self.unread = []           # names of the mates it could not read
        for mf in features:
            if mf.type_name == "FtrFolder" or mf.mate is None:
                continue
            state = mf.suppressed
            if state is None and "IsSuppressed" not in mf.absent:
                # a feature without the member (no SolidWorks one) is no
                # failed read; either way the mate is kept, as before
                self.unread.append(mf.name)
                read_failures.record(
                    read_failures.MATE_SUPPRESSION, mf.name,
                    detail=mf.read_errors.get("IsSuppressed"))
            (self._suppressed if state else self._live).add(mf.key)

    def leaves_out(self, mf):
        """Whether the build leaves out the mate feature ``mf``."""
        return mf.suppressed is True

    def leaves_out_key(self, key):
        """Whether the build leaves out a mate ``GetMates`` returned, by its
        :func:`_mate_key`: every feature with that key is suppressed."""
        return key in self._suppressed and key not in self._live


def mate_suppression(doc):
    """The :class:`MateSuppression` of ``doc`` in the configuration shown,
    read once per document and configuration like :func:`mate_features`."""
    return per_document(doc, "mate_suppression",
                        lambda d: MateSuppression(mate_features(d)))


def _entity_owner(me):
    """Name2 of the component a mate entity belongs to, or None when the
    entity is the assembly's own origin, plane or axis.

    The assembly's own geometry has no reference component, or the
    assembly's root component (``IComponent2.IsRoot``).  A reference
    component with any other name is a component: one of the assembly's,
    or one the caller does not know (the source of a mirrored
    sub-assembly, a part inside a sub-assembly, a component left out) --
    never the origin.

    Parameters
    ----------
    me : IMateEntity2 or None
        The entity.

    Returns
    -------
    str or None
    """
    return _reference_owner(
        as_iface(safe_prop(me, "ReferenceComponent"), "IComponent2"))


def _reference_owner(rc, read=safe_prop):
    """The owner :func:`_entity_owner` gives a mate entity whose
    ``ReferenceComponent`` is ``rc``: None for no component or the root
    component, else its Name2 (None when empty).  ``read(obj, member)``
    reads a member (None when it could not)."""
    if rc is None or _com_int(read(rc, "IsRoot")) == 1:
        return None
    return read(rc, "Name2") or None


def _walk_mate_features(doc):
    out = []
    feat = safe_call(doc, "FirstFeature")
    guard = 0
    while feat is not None and guard < 100000:
        guard += 1
        fi = as_iface(feat, "IFeature")
        if safe_call(fi, "GetTypeName2") == "MateGroup":
            sub = safe_call(fi, "GetFirstSubFeature")
            while sub is not None:
                sfi = as_iface(sub, "IFeature")
                out.append(MateFeature(sfi, safe_call(sfi, "GetTypeName2")))
                sub = safe_call(sfi, "GetNextSubFeature")
            break                     # an assembly has one MateGroup
        feat = safe_call(fi, "GetNextFeature")
    return out


def mate_features(doc):
    """The features of ``doc``'s MateGroup, in order, as :class:`MateFeature`.

    The one walk of a document's mate features: the concentric lock options,
    the dof folder and the limit / hinge / width mates all read this list.
    Inside :func:`~sw2robot.exporter.swcom.extraction_scope` it is walked
    once per document and shown configuration (see
    :func:`~sw2robot.exporter.swcom.per_document`)."""
    return per_document(doc, "mate_features", _walk_mate_features)


def _com_int(v):
    """Coerce a SolidWorks enum property to ``int`` (or None).

    A typed interface returns these as plain ints, but when ``as_iface`` could
    not wrap the object (some entities marshal late-bound) the same property
    comes back as a win32com ``VARIANT`` -- ``int(VARIANT)`` then raises and
    aborts the whole extract.  Pull the value out of the VARIANT instead."""
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        inner = getattr(v, "value", None)
        try:
            return int(inner) if inner is not None else None
        except (TypeError, ValueError):
            return None


def _entity_geo(me):
    """(etype, point, dir, radius) of one mate entity in WORLD coords.

    Same EntityParams layout as :func:`_entity_axis_world` but keeps the
    entity even when the direction is degenerate (e.g. point entities), so
    the geometric classifier sees every constraint.  Returns None only when
    EntityParams itself is unavailable."""
    return _entity_geo_of(safe_prop(me, "ReferenceType"),
                          safe_prop(me, "EntityParams"))


def _entity_geo_of(etype, ep):
    """:func:`_entity_geo` of a mate entity's ``ReferenceType`` (an
    swMateEntityType_e) and ``EntityParams``, read already."""
    if not ep or not hasattr(ep, "__iter__"):
        return None
    vals = list(ep)
    if len(vals) < 3:
        return None
    p = [float(x) for x in vals[0:3]]
    d = [0.0, 0.0, 0.0]
    if len(vals) >= 6:
        dv = np.asarray(vals[3:6], float)
        n = np.linalg.norm(dv)
        if n > 1e-9:
            d = [float(x) for x in dv / n]
    radius = float(vals[6]) if len(vals) >= 7 else None
    return (_com_int(etype), p, d, radius)


# --- DOF-folder mode ---------------------------------------------------------
# When the assembly organizes its mates into a FeatureManager folder named
# DOF_FOLDER_NAME (default "dof"), ONLY the mates inside that folder are treated
# as actuated joints; every other mate is welded fixed.  This lets the CAD author
# mark the real degrees of freedom explicitly instead of the exporter guessing
# (which over-detects bearings / covers / linkage internals and, worse, picks a
# spanning tree that breaks how parts move).  Folder name is configurable so the
# convention can change later without code edits.
DOF_FOLDER_NAME = os.environ.get("SW2URDF_DOF_FOLDER", "dof")
_DOF_ACTIVE = False        # set by extract_graph when the top assembly has one


def _mate_edge(mf, name_set):
    """``(edge, mate_type_name)`` a :class:`MateFeature` connects, or
    ``(None, None)``."""
    if mf.mate is None:
        return None, None
    mname = MATE_TYPES.get(mf.mate_type, str(mf.mate_type))
    tops = []
    for rn, _geo in mf.entities:
        top = _top_level(rn) if rn else None
        if top in name_set:
            tops.append(top)
    real = list(dict.fromkeys(tops))
    return (frozenset((real[0], real[1])), mname) if len(real) >= 2 else (None, None)


def mate_folders(features):
    """``(feature, folders)`` for each of ``features`` (:func:`mate_features`):
    the names of the mate folders it sits in, outermost first.

    Folders are flat markers in the feature list -- a folder START feature
    (its Name is the folder's name) and a separate '...EndTag___' FtrFolder
    that closes the most-recently-opened folder -- so a stack is kept.  A
    folder START is given with itself as the innermost folder; an end tag
    with the folders still open after it."""
    stack = []
    for mf in features:
        if mf.type_name == "FtrFolder":
            if "EndTag" in mf.name:               # closes the innermost open folder
                if stack:
                    stack.pop()
            else:                                 # a folder START
                stack.append(mf.name)
        yield mf, tuple(stack)


def read_dof_edges(doc, name_set, folder_name=None):
    """``(found, edges)``: whether a mate folder named ``folder_name`` exists in
    this doc's MateGroup, and the set of top-level component-pair edges the mates
    inside it connect (folders as :func:`mate_folders` reads them)."""
    folder_name = folder_name or DOF_FOLDER_NAME
    found = False
    edges = {}                                    # frozenset(edge) -> set(mate types)
    suppression = mate_suppression(doc)
    for mf, stack in mate_folders(mate_features(doc)):
        if mf.type_name == "FtrFolder":
            if stack and stack[-1] == folder_name and mf.name == folder_name:
                found = True
        elif folder_name in stack and not suppression.leaves_out(mf):
            # a mate inside the dof folder
            e, mt = _mate_edge(mf, name_set)
            if e is not None:
                edges.setdefault(e, set()).add(mt)
    return found, edges


def _apply_dof_filter(doc, comps, adjacency):
    """DOF-folder mode (armed when the TOP assembly has a 'dof' mate folder): weld
    every edge that is NOT a dof-folder joint.  A sub-assembly with no dof folder
    of its own becomes fully rigid (all edges fixed) -- its internals are not robot
    DOFs -- while one that HAS a dof folder keeps only those mates as joints."""
    if not _DOF_ACTIVE:
        return
    name_set = {c.name for c in comps}
    _found, dof_e = read_dof_edges(doc, name_set)
    n = 0
    for key, rec in adjacency.items():
        if key in dof_e:
            # This edge IS a marked DOF.  The dof-folder mate is the LOCK that
            # pins the joint at its assembled angle (suppress it in SolidWorks and
            # the joint swings free).  Keep ONLY the CONCENTRIC mate (which gives
            # the free-rotation axis); dropping the parallel/coincident/symmetric
            # mates is essential -- when this edge is expanded they would otherwise
            # become FIXED cross-links that bridge the two rigid halves and let the
            # tree pull the distal parts back onto the proximal side.
            rec["mates"] = [g for g in rec.get("mates", []) if g.get("type") == "CONCENTRIC"]
            rec["types"] = [t for t in rec.get("types", []) if t == "CONCENTRIC"]
            rec.pop("force_fixed", None)
        else:
            rec["force_fixed"] = True
            n += 1
    if adjacency:
        print(f"      DOF-folder '{DOF_FOLDER_NAME}': {len(dof_e)} joint edge(s) kept, "
              f"{n} other edge(s) welded fixed")


def _add_mate(rec, mname, geo, axis):
    """Add one mate to an adjacency record: its type, its geometry and,
    for the first concentric mate with an axis, the record's axis."""
    rec["types"].append(mname)
    rec.setdefault("mates", []).append(geo)
    if mname == MATE_TYPES[CONCENTRIC] and axis is not None \
            and rec["axis"] is None:
        rec["axis"] = axis


def build_mate_graph(doc, comps, origin_out=None, unresolved_out=None,
                     suppressed_out=None):
    """Adjacency over top-level component names.

    Returns ``(adjacency, ground)`` where ``adjacency[frozenset({a,b})]`` is a
    dict ``{types: [...], axis: (point,dir) | None}`` and ``ground`` is the set
    of components mated to the assembly itself.  ``origin_out``, a dict,
    receives those mates themselves: ``{component: record}``, each record
    shaped as an adjacency record, holding the component's mates to the
    assembly's own origin, planes and axes (see
    :class:`~sw2robot.exporter.state.OriginMates`).  ``unresolved_out``, a
    set, receives the components with a mate to a component this assembly
    does not list.

    A mate is to the origin when exactly one of the assembly's components
    takes part, every other entity is the assembly's own (see
    :func:`_entity_owner`), no component's ``GetMates`` returns the same
    mate (by :func:`_mate_key`) as one between two components, and exactly
    one component's ``GetMates`` returns it at all, counting the
    components ``comps`` does not list.  SolidWorks names the assembly's
    root as the owner of an entity on a component it does not list
    (suppressed, hidden, a missing file) just as it does for the
    assembly's own planes; such a mate is returned by both components, a
    mate to the origin by its one component only.  A mate to a component
    not listed is in ``ground`` as before, but is no mate to the origin: it
    is named in a warning, and its components are in ``unresolved_out``.

    A mate suppressed in the configuration shown (:func:`mate_suppression`)
    takes part in nothing: no edge, no ground, no origin.  How many were
    left out is said once; ``suppressed_out``, a dict, receives
    ``{component: number of its suppressed mates}``."""
    name_set = {c.name for c in comps}
    adjacency = {}
    ground = set()
    raw = list(safe_call(doc, "GetComponents", True) or [])
    suppression = mate_suppression(doc)
    locks = _concentric_lock_rotations(doc, suppression)
    suppressed = {}        # own_name -> number of its mates left out so
    suppressed_keys = set()
    mate_count = {}        # own_name -> number of mates GetMates returned
    unresolved = {}        # own_name -> {entity refs that are not known comps}
    to_origin = []         # (key, component, type, geo, axis) candidates
    pair_keys = set()      # keys of the mates read as between two components
    to_unknown = []        # (key, components, unknown refs) candidates
    returned_by = {}       # mate key -> {(index, Name2) of the components
    #                        whose GetMates returned it}, listed or not
    # No mate de-duplication: each mate is returned by GetMates of BOTH its
    # components, so it is processed ~twice -- harmless for presence-based
    # classification, and far safer than de-duping by COM pointer address
    # (which is not a stable identity and was dropping concentric mates,
    # flipping hinges to fixed between runs).
    for index, c in enumerate(raw):
        ct = as_iface(c, "IComponent2")
        own_name = safe_prop(ct, "Name2")
        _mates = list(safe_call(ct, "GetMates") or [])
        mate_count[own_name] = mate_count.get(own_name, 0) + len(_mates)
        for m in _mates:
            # One mate SolidWorks answers oddly for is left out with a
            # warning naming it: the rest of the robot is still read, and
            # the warning says which joint may come out wrong.
            try:
                mate = as_iface(m, "IMate2")
                mtype = _com_int(safe_prop(mate, "Type"))
                mname = MATE_TYPES.get(mtype, str(mtype))
                ne = safe_call(mate, "GetMateEntityCount") or 0
                tops = []
                axis = None
                unknown = []
                geo = {"type": mname, "etypes": [], "points": [], "dirs": [],
                       "radii": [], "owners": []}
                for i in range(ne):
                    me = as_iface(safe_call(mate, "MateEntity", i), "IMateEntity2")
                    rn = _entity_owner(me)
                    top = _top_level(rn) if rn else None
                    if top in name_set:
                        tops.append(top)
                    else:
                        tops.append("__ground__")
                        if rn:        # record what this entity resolved to
                            unknown.append(rn)
                    if mtype == CONCENTRIC and axis is None:
                        axis = _entity_axis_world(me)
                    eg = _entity_geo(me)
                    if eg is not None:
                        et, p, d, r = eg
                        geo["etypes"].append(et)
                        geo["points"].append(p)
                        geo["dirs"].append(d)
                        geo["radii"].append(r)
                        geo["owners"].append(rn or "")
                # the mate's identity, before an owner is substituted below:
                # its other component's GetMates reads it the same way
                mkey = _mate_key(geo["owners"], geo["etypes"],
                                 geo["points"], geo["dirs"])
                if suppression.leaves_out_key(mkey):
                    suppressed[own_name] = suppressed.get(own_name, 0) + 1
                    suppressed_keys.add(mkey)
                    continue
                if unknown:
                    unresolved.setdefault(own_name, set()).update(unknown)
                returned_by.setdefault(mkey, set()).add((index, own_name))
                if mtype == CONCENTRIC:
                    locked = locks.get(mkey)
                    if locked is not None:
                        geo["lock_rotation"] = locked
                real = list(dict.fromkeys(t for t in tops if t != "__ground__"))
                # An entity's ReferenceComponent can resolve to the ASSEMBLY
                # itself even though the geometry belongs to the component whose
                # GetMates returned this mate (seen on screw_body: connectors
                # mated onto servo outputs reported 'screw_body_module' as the
                # owner and the whole mate was silently dropped).  GetMates
                # guarantees own_name participates -- substitute it.
                if "__ground__" in tops and own_name in name_set \
                        and own_name not in real:
                    real.append(own_name)
                    k = tops.index("__ground__")
                    tops[k] = own_name
                    if len(geo["owners"]) > k:
                        geo["owners"][k] = own_name
                if "__ground__" in tops:
                    ground.update(real)
                    if unknown:
                        to_unknown.append((mkey, real, unknown))
                    elif len(real) == 1:
                        to_origin.append((mkey, real[0], mname, geo, axis))
                if len(real) >= 2:
                    pair_keys.add(mkey)
                for i in range(len(real)):
                    for j in range(i + 1, len(real)):
                        key = frozenset((real[i], real[j]))
                        _add_mate(adjacency.setdefault(
                            key, {"types": [], "axis": None, "mates": []}),
                            mname, geo, axis)
            except (TypeError, ValueError, IndexError) as e:
                print(f"      WARN: a mate of '{own_name}' could not be "
                      f"read and is left out: {e!r}")

    # Diagnostics: a top-level component with no mate edge attaches as FIXED and
    # cannot become a joint.  The usual cause is a MIRRORED sub-assembly instance
    # whose mate entities resolve to the mirror SOURCE (or internal parts) rather
    # than the instance, so every mate drops to ground.  Surface it so a
    # re-extraction shows whether GetMates returned nothing (mirror feature
    # carries no mates -> mirror the sibling) or returned mates that resolved to
    # unknown components (an extraction name-resolution gap we can fix).
    incident = set()
    for key in adjacency:
        incident.update(key)
    for c in comps:
        if c.name in incident or c.name in ground:
            continue
        seen = mate_count.get(c.name, 0)
        off = suppressed.get(c.name, 0)
        refs = sorted(unresolved.get(c.name, ()))[:4]
        print(f"      WARN: '{c.name}' has NO mate edge "
              f"({seen} mates from GetMates"
              + (", all of them suppressed" if off and off == seen else
                 f", {off} of them suppressed" if off else "")
              + (f"; entities resolved to {refs}" if refs else "")
              + ") -> attaches FIXED")
    if suppressed_keys:
        print(f"      {len(suppressed_keys)} suppressed mate(s) left out")
    if suppressed_out is not None:
        suppressed_out.update(suppressed)
    # decided once every component is read: a mate another component
    # returns as one between two components is that, even where one of its
    # entities resolved to the assembly or to a component it does not list
    # (see above)
    unknown_refs = {}      # component -> {unknown components it is mated to}
    for mkey, names, refs in to_unknown:
        if mkey not in pair_keys:
            for name in names:
                unknown_refs.setdefault(name, set()).update(refs)
    # a mate with an entity the assembly's root owns that two or more
    # components return is between two of them, one this assembly does not
    # list (where both were listed, it is in ``pair_keys``)
    origin_keys = set()
    untold = {}            # component -> {the others that return the mate}
    for mkey, name, _mname, _geo, _axis in to_origin:
        if mkey in pair_keys:
            continue
        if len(returned_by[mkey]) == 1:
            origin_keys.add(mkey)
        else:
            others = {n or "?" for _i, n in returned_by[mkey]} - {name}
            untold.setdefault(name, set()).update(others or {name})
    for name in sorted(unknown_refs):
        refs = sorted(unknown_refs[name])[:4]
        print(f"      WARN: '{name}' has a mate to a component this "
              f"assembly does not list (entities resolved to {refs}): it "
              f"counts as mated to the assembly itself, as before, but "
              f"that mate is not read as one to the assembly's origin")
    for name in sorted(untold):
        refs = sorted(untold[name])[:4]
        if all(r not in name_set and r not in (name, "?")
               for r in untold[name]):
            # every other component that returns it is one this level
            # does not list: that is what was found
            print(f"      WARN: '{name}' has a mate to a component this "
                  f"assembly does not list ({refs} return it too): it "
                  f"counts as mated to the assembly itself, as before, but "
                  f"that mate is not read as one to the assembly's origin")
        else:
            print(f"      WARN: '{name}' has a mate whose other entities "
                  f"SolidWorks names as the assembly's own, but more than "
                  f"one component returns it (also {refs}): which component "
                  f"owns its other side could not be told.  It counts as "
                  f"mated to the assembly itself, as before, but is not "
                  f"read as a mate to the assembly's origin")
        unknown_refs.setdefault(name, set()).update(untold[name])
    if origin_out is not None:
        for mkey, name, mname, geo, axis in to_origin:
            if mkey in origin_keys:
                _add_mate(origin_out.setdefault(
                    name, {"types": [], "axis": None, "mates": []}),
                    mname, geo, axis)
    if unresolved_out is not None:
        unresolved_out.update(unknown_refs)
    _apply_dof_filter(doc, comps, adjacency)
    return adjacency, ground


def _limit_joint_from_feature(mf, name_set):
    """A LimitDistance/LimitAngle mate FEATURE -> a joint spec, or None.

    A SolidWorks *limit* mate (a DISTANCE/ANGLE mate with min != max) is a real
    slider / hinge -- it lets the part travel between min..max.  Our geometric
    classifier only sees a plain DISTANCE/ANGLE constraint and over-fixes it, so
    we read the feature data: which two components, the axis, and the min/max
    travel (which become the URDF joint limits, relative to the assembled pose).
    ``mf`` is a :class:`MateFeature`."""
    mtype = mf.mate_type
    if mtype not in (5, 6):                       # 5=DISTANCE, 6=ANGLE
        return None
    defn = safe_call(mf.feature, "GetDefinition")
    if defn is None:
        return None
    if mtype == 5:
        d = as_iface(defn, "IDistanceMateFeatureData")
        lo = safe_prop(d, "MinimumDistance")
        hi = safe_prop(d, "MaximumDistance")
        cur = safe_prop(d, "Distance")
        jtype = "prismatic"
    else:
        d = as_iface(defn, "IAngleMateFeatureData")
        lo = safe_prop(d, "MinimumAngle")
        hi = safe_prop(d, "MaximumAngle")
        cur = safe_prop(d, "Angle")
        jtype = "revolute"
    try:
        lo, hi, cur = float(lo), float(hi), float(cur)
    except (TypeError, ValueError):
        return None
    if not (hi - lo) > 1e-9:                       # min==max -> a fixed mate
        return None

    ents = [(_top_level(rn) if rn else None, rn, geo)  # [(top, full, geo)]
            for rn, geo in mf.entities]
    pair = list(dict.fromkeys(t for t, _, _ in ents if t in name_set))
    unknown = sorted({rn for t, rn, _ in ents
                      if rn is not None and t not in name_set})
    if len(pair) == 1 and unknown:
        print(f"      WARN: limit mate {mf.name!a}: its other side is a "
              f"component this assembly does not list ({unknown[:4]}); "
              "it is left out")
        return None
    if len(pair) == 1 and any(rn is None for _, rn, _ in ents):
        # a limit mate to the assembly's own origin, planes or axes (see
        # _entity_owner): the origin is the other side, in the order
        # SolidWorks lists them
        ents = [(t if rn is not None else ORIGIN, rn, geo)
                for t, rn, geo in ents]
        pair = list(dict.fromkeys(t for t, _, _ in ents))
    if len(pair) != 2:
        return None
    geo_of, owner_of = {}, {}              # top component -> its entity geo / part
    for top, rn, geo in ents:
        if top in pair and geo is not None:
            geo_of.setdefault(top, geo)
            owner_of.setdefault(top, rn)
    ga, gb = geo_of.get(pair[0]), geo_of.get(pair[1])
    if ga is None or gb is None:
        return None
    pa, pb = np.asarray(ga[1], float), np.asarray(gb[1], float)
    na, nb = np.asarray(ga[2], float), np.asarray(gb[2], float)
    pt = pa
    if jtype == "prismatic":
        # face normal = slide axis, ORIENTED so component `a` (=pair[0]) moving
        # +axis grows the mate distance -- the build flips it when `a` is the
        # tree CHILD's parent.  Without this the travel reads the wrong way.
        axis = na.copy()
        if float((pa - pb) @ na) < 0:
            axis = -axis
    else:
        # a hinge rotates about the intersection line of the two faces,
        # ORIENTED so component `a` turning +axis grows the mate angle.
        axis = _angle_opening_turn(na, nb, cur)
        if axis is None:
            # parallel faces have no intersection line and do not tell which
            # way the angle opens: the face normal is kept, and the build
            # (limits._attach_limit_joint) sees it is not along the pair's
            # pin, turns the joint about the pin and leaves the range out.
            # The mate is still kept: it says the pair is a hinge.
            axis = na.copy()
    n = float(np.linalg.norm(axis))
    if n < 1e-9:
        return None
    axis = axis / n
    # URDF joint position 0 == the assembled pose (current distance/angle)
    if jtype == "prismatic":
        lower, upper = _limit_distance_travel(lo, hi, cur)
    else:
        lower, upper = lo - cur, hi - cur
    return {"a": pair[0], "b": pair[1], "type": jtype,
            "axis_point": [float(x) for x in pt],
            "axis_dir": [float(x) for x in axis],
            "lower": lower, "upper": upper,
            "a_owner": owner_of.get(pair[0]), "b_owner": owner_of.get(pair[1])}


def _angle_opening_turn(na, nb, cur):
    """The direction about which turning face normal ``na`` grows the angle
    mate's angle (saved as ``cur`` rad) to face normal ``nb``, or None when
    the faces are parallel and the saved pose does not tell the sense.

    Turning na about cross(na, nb) moves it toward nb: that closes an angle
    saved below 180 deg and opens one saved past it (there the unsigned
    angle between the normals is 360 deg - angle).  Not normalised."""
    turn = np.cross(na, nb)
    if float(np.linalg.norm(turn)) < 1e-9:
        return None
    return -turn if cur < np.pi else turn


def _limit_distance_travel(lo, hi, cur):
    """``(lower, upper)`` joint travel of a limit DISTANCE mate, from the
    assembled pose.

    The mate bounds the UNSIGNED distance: ``min <= |d| <= max``, ``d`` the
    signed offset along the extracted axis, which points the way ``d`` grows
    from its assembled value ``cur`` (>= 0).  With ``min > 0`` the part cannot
    pass through ``d = 0``, so it stays on its side: ``d`` in ``[min, max]``.
    With ``min == 0`` nothing stops it crossing, and ``d`` spans ``[-max, max]``
    -- reading that as ``[0, max]`` would forbid half the travel."""
    d_lo = -hi if lo <= 1e-9 else lo
    return d_lo - cur, hi - cur


SW_MATE_HINGE = 22            # swMateType_e.swMateHINGE
SW_HINGE_ANGLE_ENTITIES = 2   # swHingeMateEntityType_e: the angle faces


def _face_normal_world(face):
    """``(top-level Name2, full Name2, world unit normal)`` of a planar face
    selected in a mate, or None.

    ``IFace2.Normal`` is in the part's own frame; the owning component's
    ``Transform2`` takes it to the assembly."""
    comp = as_iface(safe_call(as_iface(face, "IEntity"), "GetComponent"),
                    "IComponent2")
    name = safe_prop(comp, "Name2") if comp is not None else None
    normal = safe_prop(as_iface(face, "IFace2"), "Normal")
    tdata = safe_prop(comp, "Transform2") if comp is not None else None
    if not name or normal is None or tdata is None:
        return None
    try:
        n = transform_to_matrix(tdata.ArrayData)[:3, :3] @ np.asarray(
            list(normal)[:3], float)
    except Exception as e:
        # the caller warns that the hinge's angle faces could not be read
        raise_if_dead(e, "reading a hinge mate face", name)
        return None
    norm = float(np.linalg.norm(n))
    if norm < 1e-9:
        return None
    return _top_level(name), name, n / norm


def _hinge_joint_from_feature(mf, name_set):
    """A Hinge mate FEATURE with angle limits -> a revolute joint spec, or None.

    A Hinge's pin already makes a revolute joint; with *Specify angle limits*
    on, its own angle, maximum and minimum bound it the way a LimitAngle
    between the same two faces does.  ``IHingeMateFeatureData`` holds the
    saved ``Angle`` and the limits ``MaxVal`` / ``MinVal`` as offsets from it,
    ``AngleSelection`` says whether the limits are on, and
    ``EntitiesToMate(2)`` gives the two angle faces.  The axis is the pin's,
    ORIENTED as :func:`_limit_joint_from_feature` orients a LimitAngle's, so
    component ``a`` (the first face's) turning +axis grows the mate angle.
    A hinge without limits gives None and stays free; one whose limits cannot
    be read gives None with a warning."""
    if mf.mate_type != SW_MATE_HINGE:
        return None
    label = mf.name or "Hinge"
    d = as_iface(safe_call(mf.feature, "GetDefinition"),
                 "IHingeMateFeatureData")
    on = safe_prop(d, "AngleSelection") if d is not None else None
    if on is None:
        print(f"      WARN: hinge mate {label!a}: its definition could "
              "not be read; its angle limits are not applied")
        return None
    if not on:
        return None
    try:
        cur = float(safe_prop(d, "Angle"))
        lo = cur + float(safe_prop(d, "MaxVal"))
        hi = cur + float(safe_prop(d, "MinVal"))
    except (TypeError, ValueError):
        print(f"      WARN: hinge mate {label!a}: its angle limits could "
              "not be read; they are not applied")
        return None
    if not (hi - lo) > 1e-9:
        print(f"      WARN: hinge mate {label!a}: its angle limits give "
              f"an empty range [{lo:.4f}, {hi:.4f}] rad; they are not applied")
        return None
    faces = [_face_normal_world(f) for f in
             (safe_call(d, "EntitiesToMate", SW_HINGE_ANGLE_ENTITIES) or ())]
    pins = []
    for _rn, geo in mf.entities:
        if geo is not None and geo[0] in _AXIS_ENTITY_TYPES:
            pins.append(geo)
    if (len(faces) != 2 or any(f is None for f in faces)
            or faces[0][0] == faces[1][0]
            or not {faces[0][0], faces[1][0]} <= name_set or not pins):
        print(f"      WARN: hinge mate {label!a}: its angle faces or pin "
              "could not be read; its angle limits are not applied")
        return None
    (a, a_owner, na), (b, b_owner, nb) = faces
    # the LimitAngle orientation (see _limit_joint_from_feature) gives the
    # sense; the pin gives the line.  Faces parallel at the saved pose leave
    # the sense open.
    turn = _angle_opening_turn(na, nb, cur)
    axis = np.asarray(pins[0][2], float)
    s = 0.0 if turn is None else float(turn @ axis)
    if abs(s) < 1e-6:
        print(f"      WARN: hinge mate {label!a}: its angle faces are "
              "parallel at the saved pose, so the sense of its angle is "
              "unknown; its angle limits are not applied")
        return None
    axis = axis if s > 0 else -axis
    return {"a": a, "b": b, "type": "revolute",
            "axis_point": [float(x) for x in pins[0][1]],
            "axis_dir": [float(x) for x in axis],
            "lower": lo - cur, "upper": hi - cur,
            "a_owner": a_owner, "b_owner": b_owner}


SW_MATE_WIDTH = 11            # swMateType_e.swMateWIDTH
SW_MATE_WIDTH_FREE = 1        # swMateWidthOptions_e.swMateWidth_Free


def _width_joint_from_feature(mf, name_set):
    """A free WIDTH mate FEATURE -> a prismatic joint spec, or None.

    A free width mate keeps a tab (two parallel faces on one component)
    between two parallel faces on another, and leaves it free to slide
    between them: those faces are the joint's end stops.  Along the face
    normal, with the outer faces at ``a0 < a1`` and the tab faces at
    ``b0 < b1``, the tab can move ``[a0 - b0, a1 - b1]`` from the assembled
    pose.  The outer pair is the one with the wider span, so the reading does
    not depend on the order the API lists the width/tab selections in.
    ``a`` is the tab's component (its +axis motion is the joint value), ``b``
    the outer one.  Centred / dimensioned / percent width mates hold the tab
    in place and give no joint."""
    if mf.mate_type != SW_MATE_WIDTH:
        return None
    data = as_iface(safe_call(mf.feature, "GetDefinition"),
                    "IWidthMateFeatureData")
    if _com_int(safe_prop(data, "ConstraintType")) != SW_MATE_WIDTH_FREE:
        return None
    if len(mf.entities) != 4:
        return None
    sides = {}                             # top component -> [(full name, geo)]
    for rn, geo in mf.entities:
        top = _top_level(rn) if rn else None
        if top not in name_set or geo is None:
            return None
        sides.setdefault(top, []).append((rn, geo))
    if len(sides) != 2 or any(len(v) != 2 for v in sides.values()):
        return None
    axis = np.asarray(next(iter(sides.values()))[0][1][2], float)
    n = float(np.linalg.norm(axis))
    if n < 1e-9:
        return None
    axis = axis / n
    for ents in sides.values():
        for _rn, geo in ents:
            if abs(float(np.asarray(geo[2], float) @ axis)) < 1.0 - 1e-6:
                return None                # faces not parallel: not a slide

    def span(top):
        return sorted(float(np.asarray(g[1], float) @ axis)
                      for _rn, g in sides[top])
    outer, tab = sorted(sides, key=lambda t: span(t)[1] - span(t)[0],
                        reverse=True)
    (a0, a1), (b0, b1) = span(outer), span(tab)
    lower, upper = a0 - b0, a1 - b1
    if not (upper - lower) > 1e-9:
        return None
    return {"a": tab, "b": outer, "type": "prismatic",
            "axis_point": [float(x) for x in sides[tab][0][1][1]],
            "axis_dir": [float(x) for x in axis],
            "lower": lower, "upper": upper,
            "a_owner": sides[tab][0][0], "b_owner": sides[outer][0][0]}


def _merge_width_travel(specs, widths):
    """Fold free width mate joints into the limit joints on the same pair.

    A limit DISTANCE mate on the same pair and axis bounds the same motion,
    so the joint travel is the intersection of the two ranges (a 0..100 m
    position helper then no longer hides the width mate's real end stops).
    Each width joint replaces the prismatic specs it merged with."""
    out = list(specs)
    for w in widths:
        wd = np.asarray(w["axis_dir"], float)
        lo, hi = w["lower"], w["upper"]
        keep = []
        for s in out:
            if s["type"] == "prismatic" and {s["a"], s["b"]} == {w["a"], w["b"]}:
                c = float(np.asarray(s["axis_dir"], float) @ wd)
                if abs(c) > 1.0 - 1e-6:
                    sign = (1.0 if c > 0 else -1.0) * (1.0 if s["a"] == w["a"]
                                                       else -1.0)
                    s_lo, s_hi = sorted((sign * s["lower"], sign * s["upper"]))
                    n_lo, n_hi = max(lo, s_lo), min(hi, s_hi)
                    if n_hi - n_lo > 1e-9:
                        lo, hi = n_lo, n_hi
                    else:
                        _report.note("corrected", f"limit mate {s['a']!r} <-> "
                              f"{s['b']!r} [{s_lo:.3f}, {s_hi:.3f}] does not "
                              f"overlap the width mate travel [{lo:.3f}, "
                              f"{hi:.3f}]; using the width mate")
                    continue
            keep.append(s)
        out = [*keep, dict(w, lower=lo, upper=hi)]
    return out


# A limit bound closer to zero than this (metres or radians) is floating-point
# noise from subtracting face positions, not a real travel (#86).
_LIMIT_ZERO_TOL = 1e-12


def _snap_limit_noise(spec):
    """Set a limit spec's ``lower``/``upper`` within ``_LIMIT_ZERO_TOL`` of zero
    to exactly 0, so identical slides store identical limits."""
    for key in ("lower", "upper"):
        v = spec.get(key)
        if v is not None and abs(v) < _LIMIT_ZERO_TOL:
            spec[key] = 0.0
    return spec


def extract_limit_joints(doc, comps, origin_out=None, origin=None):
    """Walk the assembly's mate features -> explicit limit-mate joints.

    These ARE the assembly's real DOFs (SolidWorks LimitDistance/LimitAngle
    mates, and free width mates whose faces are a slide's end stops).
    Returned as ``[{a,b,type,axis_point,axis_dir,lower,upper}]`` with
    ``a``/``b`` top-level component Name2; the build uses them to override the
    over-constrained geometric classification on those edges.
    ``origin_out``, a list, receives the limit mates to the assembly's own
    origin, one side :data:`~sw2robot.exporter.state.ORIGIN`; they are
    left out of the result either way.  ``origin`` is the ``origin_out``
    of :func:`build_mate_graph` for the same document: a limit mate is one
    to the origin only where that recorded the same mate (by
    :func:`_mate_key`) as one to the origin, so one rule decides both."""
    name_set = {c.name for c in comps}
    to_origin_keys = {
        (name, _mate_key(g["owners"], g["etypes"], g["points"], g["dirs"]))
        for name, rec in (origin or {}).items() for g in rec["mates"]}
    out, widths = [], []
    suppression = mate_suppression(doc)
    for mf in mate_features(doc):
        if suppression.leaves_out(mf):
            continue
        try:
            spec = (_limit_joint_from_feature(mf, name_set)
                    or _hinge_joint_from_feature(mf, name_set))
            width = (None if spec else
                     _width_joint_from_feature(mf, name_set))
        except Exception as e:
            spec = width = None
            print(f"      WARN: limit-mate read failed: {e!r}")
        if spec and ORIGIN in (spec["a"], spec["b"]) \
                and origin_out is not None:
            part = spec["b"] if spec["a"] == ORIGIN else spec["a"]
            if (part, mf.key) not in to_origin_keys:
                print(f"      WARN: limit mate {mf.name!a}: {part!a} is "
                      "not read as mated to the assembly's origin by it "
                      "(another component returns it as a mate between "
                      "two components, or its mates were not read); it "
                      "is left out")
                continue
        if spec:
            out.append(spec)
        if width:
            widths.append(width)
    out = _merge_width_travel(out, widths)
    to_origin = [spec for spec in out if ORIGIN in (spec["a"], spec["b"])]
    out = [spec for spec in out if spec not in to_origin]
    if origin_out is not None:
        origin_out.extend(to_origin)
    for spec in out + (to_origin if origin_out is not None else []):
        _snap_limit_noise(spec)
        print("      limit joint: {} {} <-> {} [{:.3f}, {:.3f}]"
              .format(spec["type"], ascii(spec["a"]),
                      ascii(spec["b"]), spec["lower"], spec["upper"]))
    return out


# Mate entities that carry an axis line: a line, a circle, a cylinder.
_AXIS_ENTITY_TYPES = (_ET_LINE, _ET_CIRCLE, _ET_CYL)


# ====================================================================
# Extraction (SolidWorks, slow) <-> serializable GraphState
# ====================================================================

def extract_graph(doc, robot_name, source_assembly, progress=None,
                  part_coordinate_systems_out=None,
                  part_frames_scanned=None, origin_out=None,
                  unresolved_out=None, part_reference_axes_out=None):
    """SolidWorks -> internal (comps, adjacency, ground).

    Extracts ALL (non-suppressed) components and their mate graph.  Exclusion
    of parts is a BUILD-time decision, so nothing is excluded here.  Mesh files
    are filled in later (by mesh.export_meshes) before serializing.
    ``progress(link_name)`` is forwarded per component (see
    :func:`extract_components`), as are ``part_coordinate_systems_out``,
    ``part_frames_scanned`` and ``part_reference_axes_out``; ``origin_out``
    and ``unresolved_out`` to :func:`build_mate_graph`."""
    comps = extract_components(
        doc, progress=progress, owner_path=source_assembly,
        part_coordinate_systems_out=part_coordinate_systems_out,
        part_frames_scanned=part_frames_scanned,
        part_reference_axes_out=part_reference_axes_out)
    # DOF-folder mode: if the top assembly marks its real joints in a 'dof' mate
    # folder, switch on the whitelist for this whole extraction (top + subgraphs).
    global _DOF_ACTIVE
    _DOF_ACTIVE, _ = read_dof_edges(doc, {c.name for c in comps})
    if _DOF_ACTIVE:
        print(f"      DOF-folder mode ON (mate folder '{DOF_FOLDER_NAME}'): only "
              f"its mates become joints; everything else is welded fixed")
    suppressed = {}
    adjacency, ground = build_mate_graph(doc, comps, origin_out,
                                         unresolved_out, suppressed)
    mated = set()
    for key in adjacency:
        mated.update(key)
    for c in comps:
        if c.name not in mated and c.name not in ground:
            fix = (f" ({suppressed[c.name]} of its mates are suppressed and "
                   f"left out)" if suppressed.get(c.name) else
                   " (check for lightweight mates)")
            note_mate_less(
                [c.name], "the top-level assembly", "the base",
                why=" unless it is a mirror/pattern copy of a mated part",
                fix=fix, subject=c.name)
    _warn_unsolved_mates(comps, adjacency)
    return comps, adjacency, ground


def _document_features(doc):
    """Return every feature owned by ``doc``, with a legacy fallback.

    ``FeatureManager.GetFeatures(False)`` is also what the official
    SolidWorks URDF Exporter uses to populate its reference-geometry lists.  A
    few test doubles and older COM wrappers do not expose FeatureManager, so
    retain the top-level linked-list traversal as a fallback.
    """
    manager = as_iface(safe_prop(doc, "FeatureManager"), "IFeatureManager")
    features = safe_call(manager, "GetFeatures", False) if manager else None
    if features is not None:
        return [as_iface(feature, "IFeature") for feature in list(features)]

    out = []
    feat = safe_call(doc, "FirstFeature")
    guard = 0
    while feat is not None and guard < 100000:
        guard += 1
        fi = as_iface(feat, "IFeature")
        out.append(fi)
        feat = safe_call(fi, "GetNextFeature")
    return out


def _coordsys_owner_component(data, doc):
    """Name2 of the component the coordinate system's ORIGIN selection belongs
    to, or None.

    In an assembly a coordinate system is normally built on a component's
    vertex/edge, and ``IEntity.GetComponent`` names that component -- which is
    the link the frame is meant to travel with.  A frame built on the
    assembly's own origin/planes has no owning component (returns None), and so
    does every frame in a part document (the part itself is the owner).
    Requires ``AccessSelections`` to have been called on ``data`` already.
    """
    try:
        entity = safe_prop(data, "OriginEntity")
        if entity is None:
            return None
        comp = safe_call(as_iface(entity, "IEntity"), "GetComponent")
        if comp is None:
            return None
        name = safe_prop(as_iface(comp, "IComponent2"), "Name2")
        return str(name) if name else None
    except Exception as e:
        print(f"      WARN: coordinate system owner lookup failed: {e!r}")
        return None


def extract_coordinate_systems(doc, owners=False):
    """Return named ``CoordSys`` features in the owning document frame.

    Use the same ``GetCoordinateSystemTransformByName`` result as the official
    SolidWorks URDF Exporter and store it in the same column-vector convention
    as ``ComponentState.world``.  Keeping both sources in one CAD-frame
    convention lets the existing root-relative transform path handle them.

    ``ICoordinateSystemFeatureData.Transform`` is retained as a fallback for
    COM wrappers that do not expose ``IModelDocExtension``.

    ``owners=True`` (ASSEMBLY documents only) additionally records WHICH
    component each frame's origin was built on -- the link an assembly-level
    frame belongs to (see :func:`_coordsys_owner_component`).  It costs an
    ``AccessSelections`` round trip per frame, so the transform-only fast path
    stays the default: in a PART document the part itself is the owner, and
    there is nothing to look up.
    """
    out = []
    extension = as_iface(
        safe_prop(doc, "Extension"), "IModelDocExtension")
    for fi in _document_features(doc):
        if safe_call(fi, "GetTypeName2") == "CoordSys":
            frame = _coordinate_system_state(fi, doc, extension, owners)
            if frame is not None:
                out.append(frame)
    if out:
        print("      coordinate systems: " +
              ", ".join(repr(c.name) for c in out))
    return out


def _coordinate_system_state(fi, doc, extension, owners=False):
    """One ``CoordSys`` feature -> :class:`CoordinateSystemState`, or None
    (with a warning) when it cannot be read.  See
    :func:`extract_coordinate_systems`."""
    name = safe_prop(fi, "Name") or ""
    data = None
    accessed = False
    try:
        transform = safe_call(
            extension, "GetCoordinateSystemTransformByName", name)
        if transform is None or owners:
            data = as_iface(safe_call(fi, "GetDefinition"),
                            "ICoordinateSystemFeatureData")
            # SolidWorks' examples access the feature selections before
            # reading Transform (and OriginEntity needs them too).  Some
            # releases return the transform without this call, but use
            # the documented path here.
            accessed = bool(safe_call(
                data, "AccessSelections", doc, None))
        if transform is None and data is not None:
            transform = safe_prop(data, "Transform")
        if transform is None:
            raise ValueError("coordinate system has no Transform")
        document_from_frame = transform_to_matrix(transform.ArrayData)
        return CoordinateSystemState(
            name=str(name),
            document_from_frame=[
                float(x) for x in document_from_frame.flatten()
            ],
            owner_component=(_coordsys_owner_component(data, doc)
                             if accessed else None))
    except Exception as e:
        print(f"      WARN: coordinate system {name!r} could not be "
              f"read: {e!r}")
        return None
    finally:
        if accessed:
            safe_call(data, "ReleaseSelectionAccess")


def _reference_axis_state(fi):
    """One ``RefAxis`` feature -> :class:`ReferenceAxisState`, or None (with
    a warning) when it cannot be read.  See :func:`extract_reference_axes`."""
    name = str(safe_prop(fi, "Name") or "")
    try:
        axis = as_iface(safe_call(fi, "GetSpecificFeature2"), "IRefAxis")
        params = np.asarray(
            list(safe_call(axis, "GetRefAxisParams") or []), float)
        if params.size < 6:
            raise ValueError("reference axis has no start/end points")
        start = params[:3]
        end = params[3:6]
        direction = start - end
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-12:
            raise ValueError("reference axis direction is degenerate")
        return ReferenceAxisState(
            name=name,
            document_point=[float(x) for x in start],
            document_direction=[float(x) for x in direction / norm],
        )
    except Exception as e:
        print(f"      WARN: reference axis {name!r} could not be "
              f"read: {e!r}")
        return None


def extract_frames_and_axes(doc, owners=False, features=None):
    """``(coordinate_systems, reference_axes)`` of one document, in its frame.

    Both come from ONE feature walk: walking a part's feature tree is the
    most expensive step of an extraction (see :func:`extract_components`),
    so reading the axes must not add a second walk.  Same conventions as
    :func:`extract_coordinate_systems` (``owners`` included) and
    :func:`extract_reference_axes`.  ``features`` are the document's, when
    the caller has walked them already.
    """
    frames, axes = [], []
    extension = as_iface(
        safe_prop(doc, "Extension"), "IModelDocExtension")
    for fi in _document_features(doc) if features is None else features:
        kind = safe_call(fi, "GetTypeName2")
        if kind == "CoordSys":
            frame = _coordinate_system_state(fi, doc, extension, owners)
            if frame is not None:
                frames.append(frame)
        elif kind == "RefAxis":
            axis = _reference_axis_state(fi)
            if axis is not None:
                axes.append(axis)
    if frames:
        print("      coordinate systems: " +
              ", ".join(repr(c.name) for c in frames))
    if axes:
        print("      reference axes: " +
              ", ".join(repr(axis.name) for axis in axes))
    return frames, axes


def _axis_meets_own_part(comp, point, direction, radius, pkg_dir, cache):
    """Whether a mate axis passes through ``comp``'s own mesh in its saved pose.

    A CONCENTRIC entity is a cylinder face of its owner part, so wherever the
    part really sits, the mate's axis runs through the part.  If, in the saved
    pose, the axis crosses the part's mesh bounds (padded by the hole
    radius), some feature of the part is on the axis: the pose is consistent
    with the mate.

    Parameters
    ----------
    comp : Component
        The mate's owner instance.
    point, direction : array_like
        The mate axis in world coordinates.
    radius : float | None
        The entity's cylinder radius (m).
    pkg_dir : str | None
        The package directory ``comp.mesh_file`` is relative to.
    cache : dict
        Loaded meshes by ``mesh_file``, shared between calls.

    Returns
    -------
    bool | None
        None when the part has no readable mesh.
    """
    if pkg_dir is None or not comp.mesh_file:
        return None
    from ..screws import _load_mesh

    try:
        mesh = _load_mesh(pkg_dir, comp.mesh_file, cache)
    except Exception as e:
        print(f"      WARN: could not read {comp.mesh_file!r} to check "
              f"'{comp.name}' against its mate axis ({e!r})")
        cache[comp.mesh_file] = None
        return None
    if mesh is None or not len(getattr(mesh, "vertices", ())):
        return None
    inv = np.linalg.inv(np.asarray(comp.world, float))
    p = inv[:3, :3] @ np.asarray(point, float) + inv[:3, 3]
    d = inv[:3, :3] @ np.asarray(direction, float)
    pad = max(float(radius or 0.0), _OWN_PART_PAD)
    lo = np.asarray(mesh.bounds[0], float) - pad
    hi = np.asarray(mesh.bounds[1], float) + pad
    # the infinite line p + t d against the box, one slab per axis
    t_in, t_out = -np.inf, np.inf
    for k in range(3):
        if abs(d[k]) < 1e-12:
            if p[k] < lo[k] or p[k] > hi[k]:
                return False
            continue
        t1, t2 = sorted(((lo[k] - p[k]) / d[k], (hi[k] - p[k]) / d[k]))
        t_in, t_out = max(t_in, t1), min(t_out, t2)
    return bool(t_in <= t_out)


# how far outside its mesh bounds a mate axis may pass and still count as
# going through the part (m): tessellation, and a hole at the very edge
_OWN_PART_PAD = 0.001


def _warn_unsolved_mates(comps, adjacency, pkg_dir=None):
    """Flag components whose saved pose ignores a CONCENTRIC mate.

    SolidWorks keeps the mate's entity axis at the SOLVED location even when
    the mate is suppressed/erroring, while the component transform stays at
    the last-dragged position.  Distance from a part's origin to a mate axis
    is meaningless in absolute terms (a long arm is mated at its tip), so
    compare INSTANCES of the same part in the same mate pattern: when some
    sit on their axis and a sibling sits decimetres off, the sibling's mate
    is not being solved.

    Instances of one part can also be mated through DIFFERENT features (two
    levers pinned one through each end), which looks the same.  With
    ``pkg_dir`` the outlier's own mesh decides: when the mate axis passes
    through the part in its saved pose (see :func:`_axis_meets_own_part`),
    a feature of the part sits on the axis and the instance is not flagged.

    Only a mate a component owns itself is judged.  A mate owned by a part
    inside a sub-assembly instance measures that part, which sits anywhere
    in the instance: the instance origin's distance to the axis says
    nothing about whether the mate is solved, and moving the instance would
    move every part in it."""
    pos = {c.name: c.world[:3, 3] for c in comps}
    by_name = {c.name: c for c in comps}
    meshes = {}
    path_of = {c.name: c.part_path for c in comps}
    # (owner part_path, partner part_path) -> [(owner instance, offset)]
    pattern = {}
    for key, rec in adjacency.items():
        a, b = edge_ends(key)
        for g in rec.get("mates", []):
            if g.get("type") != "CONCENTRIC":
                continue
            radii = list(g.get("radii") or [])
            for i, (owner, p, d) in enumerate(zip(g.get("owners", []),
                                                  g.get("points", []),
                                                  g.get("dirs", []))):
                radius = radii[i] if i < len(radii) else None
                top = _top_level(owner) if owner else None
                if top not in pos or owner != top:
                    continue
                dvec = np.asarray(d, float)
                if np.linalg.norm(dvec) < 1e-9:
                    continue
                off = float(np.linalg.norm(np.cross(
                    pos[top] - np.asarray(p, float), dvec)))
                partner = b if top == a else a
                sig = (path_of.get(top), path_of.get(partner))
                per = pattern.setdefault(sig, {})
                # ONE representative value per owner INSTANCE: its smallest
                # offset.  A single instance legitimately carries several
                # mates at different distances (a cover bolted to two
                # boards) -- comparing those against each other mis-fires.
                if top not in per or off < per[top][0]:
                    per[top] = (off, p, d, radius)
    flagged = {}
    for _sig, per in pattern.items():
        if len(per) < 2:               # needs at least two DISTINCT instances
            continue
        best = min(off for off, _, _, _ in per.values())
        for top, (off, p, d, radius) in per.items():
            if top in flagged:
                continue
            if (clearly_below(max(10 * best, 0.02), off)
                    and clearly_below(0.02, off - best)):
                if _axis_meets_own_part(by_name[top], p, d, radius, pkg_dir,
                                        meshes):
                    print(f"      note: '{top}' sits {off*1000:.0f} mm off "
                          f"its CONCENTRIC mate axis while a sibling "
                          f"instance sits at {best*1000:.0f} mm, but the "
                          f"axis runs through its own part -- mated through "
                          f"another feature; keeping its pose")
                    continue
                flagged[top] = (off, best, p, d)
                print(f"      WARN: '{top}' sits {off*1000:.0f} mm off its "
                      f"CONCENTRIC mate axis while a sibling instance sits "
                      f"at {best*1000:.0f} mm -- this mate is likely "
                      f"SUPPRESSED or erroring in SolidWorks; the exported "
                      f"pose is the dragged position")
    return flagged
