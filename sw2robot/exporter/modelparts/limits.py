"""Limits attached to joints: limit mates held by the base and carried to
the joints they bound.
"""

from __future__ import annotations

import numpy as np

from .. import report as _report
from ..mate_relation import _ET_PLANE, _dedup_geo, _mate_entities, mate_relation
from ..name_index import NameIndex, within


def _contact_point_on_axis(rec, pt, d):
    """``pt`` slid along the axis ``d`` onto the edge's contact plane.

    SolidWorks reports a concentric mate's point wherever the cylinder
    SURFACE has its origin -- for two hip axles extruded from one sketch, the
    same end of the line for the left and the right leg -- so used verbatim
    it can put a joint frame on the far side of the robot.  A COINCIDENT mate
    between two planes perpendicular to the axis marks where the parts
    actually meet; the point is moved there (the nearest such plane, if
    several).  Kinematics are unchanged: the point only moves along the axis.
    Without such a plane ``pt`` is returned as is.
    """
    d = np.asarray(d, float)
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        return pt
    d = d / n
    pt = np.asarray(pt, float)
    best = None
    for m in _dedup_geo(rec.get("mates") or []):
        if m.get("type") != "COINCIDENT":
            continue
        ents = _mate_entities(m)
        if len(ents) != 2 or any(et != _ET_PLANE or nd is None
                                 for et, _p, nd in ents):
            continue
        if any(abs(float(nd @ d)) < 1.0 - 1e-6 for _et, _p, nd in ents):
            continue
        t = float((ents[0][1] - pt) @ d)
        if best is None or abs(t) < abs(best):
            best = t
    return pt if best is None else pt + best * d


def _attach_limit_joint(adjacency, a, b, jtype, ax_pt, ax_dir, lower, upper):
    """Mark the ``a``--``b`` edge as a limit-mate joint (see
    :func:`extract_limit_joints`); ``a`` is the mate's reference component,
    the one whose motion along +axis grows the mate distance/angle.

    A revolute limit turns about the pin (the concentric mate) of the same
    pair.  When the pair has a pin and the limit's axis is not along it, the
    limit's faces were parallel at the saved pose (the extract holds a face
    normal for its axis, see :func:`com_parts._limit_joint_from_feature`), so
    it does not say which way its angle opens about the pin: the joint turns
    about the pin with its range left out (``lower``/``upper`` None), and a
    warning says so.  Returns the edge record.
    """
    rec = adjacency.setdefault(frozenset((a, b)),
                               {"types": [], "axis": None, "mates": []})
    if jtype == "revolute":
        # a LimitAngle mate fixes the travel but its plane point is NOT on the
        # rotation axis -- the hinge is the line the pair's own mates leave
        # free to turn about (MateRelation.turn_line), whatever mates give
        # it.  Pivoting about the angle-plane point swings the part around
        # an offset centre.  Keep the limit's direction SIGN (lower/upper +
        # ref are relative to it).
        cax = mate_relation(rec).turn_line
        if cax is None:
            _report.note(
                "cad", f"limit angle mate {a!r} <-> {b!r}: the mates of the "
                "same two parts leave no single line to turn about, so the "
                "hinge turns about the limit mate's own axis",
                subject=f"{a}--{b}", once=True)
        else:
            cp, cd = cax
            if not _limit_along(ax_dir, cd):
                print(f"      WARN: limit angle mate {a!r} <-> {b!r}: its "
                      "axis is not along the pin of the same two parts -- "
                      "its faces were parallel at the saved pose, so the "
                      "sense of its angle is unknown; it turns about the pin, its angle limits "
                      "are not applied -- for its range write "
                      f"`lower: {float(lower):.4g}` and "
                      f"`upper: {float(upper):.4g}` (radians; "
                      f"`lower: {-float(upper):.4g}`, "
                      f"`upper: {-float(lower):.4g}` if it opens the other "
                      "way) on that joint in joints.yaml")
                lower = upper = None
            ax_pt = cp
            ax_dir = cd if float(cd @ ax_dir) >= 0 else -cd
    rec["limit_joint"] = {
        "type": jtype, "ref": a,
        "axis": (ax_pt, ax_dir),
        "lower": None if lower is None else float(lower),
        "upper": None if upper is None else float(upper)}
    return rec


def _rigid_host(name, avoid, names, dropped, adjacency, skip=()):
    """The kept component an excluded part ``name`` is rigidly held by.

    Walks rigid mate edges (``dropped`` holds the edges removed with the
    excluded parts) from ``name`` through other excluded parts until a kept
    component is reached.  ``avoid`` -- the limit mate's other side -- is
    never a host: that edge is the joint itself.  Edges in ``skip`` (every
    limit mate's pair) are never walked: before its limit is attached such
    an edge can read as fixed.  None when nothing holds it.
    """
    seen = {name}
    frontier = [name]
    edges = list(dropped.items()) + list(adjacency.items())
    while frontier:
        nxt = []
        for cur in frontier:
            hosts = []
            for key, rec in edges:
                if cur not in key or len(key) != 2 or key in skip:
                    continue
                (other,) = key - {cur}
                if other in seen or other == avoid:
                    continue
                if mate_relation(rec).jtype != "fixed":
                    continue
                seen.add(other)
                if other in names:
                    hosts.append(other)
                else:
                    nxt.append(other)
            if hosts:
                return sorted(hosts)[0]
        frontier = nxt
    return None


def _held_by_nothing(name, names, dropped, adjacency, skip=()):
    """True when no mate at all links excluded part ``name`` -- through other
    excluded parts -- to a kept component (a mate-less pattern copy, say).
    Such a part stays where it was placed, so it is held with the base."""
    seen = {name}
    frontier = [name]
    edges = list(dropped.items()) + list(adjacency.items())
    while frontier:
        nxt = []
        for cur in frontier:
            for key, _rec in edges:
                if cur not in key or len(key) != 2 or key in skip:
                    continue
                (other,) = key - {cur}
                if other in names:
                    return False
                if other not in seen:
                    seen.add(other)
                    nxt.append(other)
        frontier = nxt
    return True


def _axis_cos(u, v):
    """The cosine between two directions; 0 when either is zero.

    Parameters
    ----------
    u, v : array_like
        Directions (any length).

    Returns
    -------
    float
    """
    u, v = np.asarray(u, float), np.asarray(v, float)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return float(u @ v) / (nu * nv) if nu and nv else 0.0


def _carried_limit_misfit(spec_type, spec_dir, jtype, axis):
    """Why a carried limit mate does not fit a joint, or None when it does.

    Parameters
    ----------
    spec_type : str
        The limit mate's joint type.
    spec_dir : array_like
        The limit mate's axis direction.
    jtype : str
        The joint's type.
    axis : tuple or None
        The joint's ``(point, direction)``.

    Returns
    -------
    str or None
        The mismatch, for a note; None when the types agree and the axes are
        parallel (either sense).
    """
    if jtype != spec_type:
        return f"is {spec_type}, the joint is {jtype}"
    if axis is None or not _limit_along(spec_dir, axis[1]):
        return "axis is not parallel to the joint axis"
    return None


def _limit_along(limit_dir, joint_dir):
    """True when a limit mate's axis runs along a joint's axis (either sense).

    The one test of whether a limit mate's travel can be read on a joint:
    the pin of its own pair (:func:`_attach_limit_joint`) or the joint it is
    carried to (:func:`_carried_limit_misfit`).

    Parameters
    ----------
    limit_dir, joint_dir : array_like
        The two directions.

    Returns
    -------
    bool
    """
    return abs(_axis_cos(limit_dir, joint_dir)) >= _CARRY_PARALLEL_COS


def _auto_carry_misfit(adjacency, a, b, spec):
    """Why the automatic tree must not take limit ``spec`` on ``a``--``b``.

    Without a joints config nothing but the pair's own mates says which joint
    replaces the excluded part, so a carried limit only gives its travel to a
    joint those mates already make, of its type and on a parallel axis (the
    check :func:`_carry_limits` makes against a configured joint).

    Parameters
    ----------
    adjacency : dict
        The mate graph.
    a, b : str
        The pair the limit would be carried to.
    spec : dict
        The limit mate (see :func:`_limit_spec`).

    Returns
    -------
    str or None
        The reason, for a note; None when the limit fits.
    """
    rec = adjacency.get(frozenset((a, b)))
    if rec is None:
        return "no mate of their own joins them"
    jtype, axis, _note = mate_relation(rec).joint
    return _carried_limit_misfit(spec["type"], spec["axis_dir"], jtype, axis)


def attach_base_held_limits(adjacency, base, pending, check=False):
    """Attach the limit mates whose excluded side nothing holds (see
    :func:`_attach_limit_joints`) to the pair of their kept side and the
    ``base``, once the base is known.

    Parameters
    ----------
    adjacency : dict
        The mate graph.
    base : Component
        The tree's base.
    pending : list of tuple
        ``(spec, kept side, excluded side)``.
    check : bool
        The tree is automatic: attach a limit only where it fits the pair's
        own joint (:func:`_auto_carry_misfit`).  Otherwise it is marked
        ``carried`` and the configured tree checks type and axis before using
        it (:func:`_carry_limits`).

    Returns
    -------
    int
        How many were attached.
    """
    n = 0
    for s, kept, gone in pending:
        if kept == base.name:
            continue
        if adjacency.get(frozenset((kept, base.name)), {}).get("limit_joint"):
            print(f"      WARN: limit mate {s['a']!r} <-> {s['b']!r} not "
                  f"carried to {kept!r} <-> {base.name!r}: that pair has "
                  "its own limit")
            continue
        why = _auto_carry_misfit(adjacency, kept, base.name, s) \
            if check else None
        if why:
            print(f"      note: limit mate {s['a']!r} <-> {s['b']!r} not "
                  f"carried to {kept!r} <-> {base.name!r}: {why}")
            continue
        # the mate's reference side keeps its role: the base stands in for
        # the excluded side
        rec = _attach_limit_joint(adjacency, kept, base.name, s["type"],
                                  np.asarray(s["axis_point"], float),
                                  np.asarray(s["axis_dir"], float),
                                  s["lower"], s["upper"])
        lj = rec["limit_joint"]
        if s["a"] == gone:
            lj["ref"] = base.name
        lj["mate"] = f"{s['a']} <-> {s['b']}"
        lj["carried"] = f"{gone} is excluded and held by no mate, so by the base"
        n += 1
    return n


def _attach_limit_joints(comps, adjacency, specs, dropped=None,
                         base_held_out=None, fixed=(), check_carried=False):
    """Attach limit-mate ``specs`` (see :func:`from_graph`) to the edges
    between the components they land on, AFTER every expansion: a side whose
    instance was expanded moves to the child that owns its mated face.

    A side that was excluded moves to the kept component it is rigidly held
    by (``dropped`` holds the mate edges removed with the excluded parts), and
    the limit is marked ``carried`` so the configured tree checks its type and
    axis before using it (#72); with ``check_carried`` (an automatic tree) it
    is carried only where it fits the pair's own joint
    (:func:`_auto_carry_misfit`).  An excluded part that no mate links to a
    kept part at all and that ``fixed`` lists (fixed in the CAD, so it stays
    where the base holds it) goes to ``base_held_out`` as ``(spec, kept side,
    excluded side)``, for :func:`attach_base_held_limits` once the base is
    chosen.  A mate-less part that is not fixed is held by nothing known, and
    its limit is not applied.

    Returns how many were attached; a mate that cannot be placed is reported,
    never dropped silently."""
    index = NameIndex(comps)
    names = index.names
    dropped = dropped or {}
    limit_pairs = {frozenset((s["a"], s["b"])) for s in specs}
    n = 0
    for s in specs:
        # a side lands on its component while the build still has it, else
        # on the deepest component its owner (full Name2) lies in
        a = index.holder(s.get("a_owner"), top=s["a"])
        b = index.holder(s.get("b_owner"), top=s["b"])
        carried = None
        if (a is None) != (b is None):
            gone, kept = (s["a"], b) if a is None else (s["b"], a)
            if not any(within(m, gone) for m in names):
                host = _rigid_host(gone, kept, names, dropped, adjacency,
                                   skip=limit_pairs)
                if host is None and base_held_out is not None \
                        and gone in fixed \
                        and _held_by_nothing(gone, names, dropped, adjacency,
                                             skip=limit_pairs):
                    base_held_out.append((s, kept, gone))
                    continue
                if host is None or host == kept:
                    print(f"      WARN: limit mate {s['a']!r} <-> {s['b']!r} "
                          f"not applied: {gone!r} is excluded and no kept "
                          f"part holds it rigidly")
                    continue
                carried = f"{gone} is excluded, held by {host}"
                a, b = (host, b) if a is None else (a, host)
                why = _auto_carry_misfit(adjacency, a, b, s) \
                    if check_carried else None
                if why:
                    print(f"      note: limit mate {s['a']!r} <-> {s['b']!r} "
                          f"not carried to {a!r} <-> {b!r}: {why}")
                    continue
        if a is None or b is None or a == b:
            gone = [x for x, got in ((s["a"], a), (s["b"], b)) if got is None]
            if gone and all(any(within(m, x) for m in names) for x in gone):
                _report.note("cad", f"limit mate {s['a']!r} <-> {s['b']!r} not "
                      f"applied: {', '.join(map(repr, gone))} was expanded "
                      f"and this graph.json does not record which part the "
                      f"mate holds -- re-extract to apply it")
            continue
        if carried and adjacency.get(frozenset((a, b)), {}).get("limit_joint"):
            print(f"      WARN: limit mate {s['a']!r} <-> {s['b']!r} not "
                  f"carried to {a!r} <-> {b!r} ({carried}): that pair has "
                  f"its own limit")
            continue
        rec = _attach_limit_joint(adjacency, a, b, s["type"],
                                  np.asarray(s["axis_point"], float),
                                  np.asarray(s["axis_dir"], float),
                                  s["lower"], s["upper"])
        rec["limit_joint"]["mate"] = f"{s['a']} <-> {s['b']}"
        if carried:
            rec["limit_joint"]["carried"] = carried
        n += 1
    return n


def _limit_spec(lj, prefix="", T=None):
    """A LimitJoint as a :func:`_attach_limit_joints` spec, its names under
    ``prefix`` (an expanded instance) and its geometry mapped through ``T``."""
    pt = np.asarray(lj.axis_point, float)
    d = np.asarray(lj.axis_dir, float)
    if T is not None:
        pt = T[:3, :3] @ pt + T[:3, 3]
        d = T[:3, :3] @ d
        if lj.type == "revolute" and np.linalg.det(T[:3, :3]) < 0:
            # a hinge axis is a pseudo-vector: reflected, it turns the
            # other way, so the stops keep their sense
            d = -d
    a_owner = getattr(lj, "a_owner", None)
    b_owner = getattr(lj, "b_owner", None)
    return {"a": prefix + lj.a, "b": prefix + lj.b, "type": lj.type,
            "axis_point": pt, "axis_dir": d,
            "lower": lj.lower, "upper": lj.upper,
            "a_owner": prefix + a_owner if a_owner else None,
            "b_owner": prefix + b_owner if b_owner else None}


def _posed_limit_offset(lj, saved_a, saved_b, posed_a, posed_b):
    """How far a limit mate's sides moved between the sub-assembly document
    and a flexible instance of it, in the mate's own travel.

    A limit mate inside a sub-assembly is read in that sub-assembly's
    document: its ``lower``/``upper`` count from the angle or distance there.
    A flexible instance poses the parts differently, and URDF position 0 is
    the pose in the robot, so the range must count from that pose instead:
    subtract this offset from both stops.

    Parameters
    ----------
    lj : LimitJoint
        The limit mate, its axis in the sub-assembly document's frame; side
        ``a`` moving +axis relative to side ``b`` grows the travel.
    saved_a, saved_b : numpy.ndarray
        4x4 poses of sides ``a`` and ``b`` in the sub-assembly document.
    posed_a, posed_b : numpy.ndarray
        4x4 poses of sides ``a`` and ``b`` in the robot.

    Returns
    -------
    offset : float
        The turn of ``a`` about the axis (radians, revolute) or its shift
        along it (metres, prismatic), relative to ``b``.  A turn is taken
        modulo a full turn as the one nearest the stops.
    off_axis : float
        How much of the relative motion the joint cannot make: the tilt of
        the axis (radians) for a revolute, the shift across the axis
        (metres) for a prismatic.  Zero when the instance only moved the
        joint.
    """
    rel_saved = np.linalg.inv(saved_b) @ saved_a
    rel_posed = np.linalg.inv(posed_b) @ posed_a
    inv_b = np.linalg.inv(saved_b)
    d = inv_b[:3, :3] @ np.asarray(lj.axis_dir, float)
    d = d / np.linalg.norm(d)
    if lj.type == "prismatic":
        p = inv_b[:3, :3] @ np.asarray(lj.axis_point, float) + inv_b[:3, 3]
        p_on_a = np.linalg.inv(rel_saved) @ np.append(p, 1.0)
        shift = (rel_posed @ p_on_a)[:3] - p
        along = float(shift @ d)
        return along, float(np.linalg.norm(shift - along * d))
    rot = (rel_posed @ np.linalg.inv(rel_saved))[:3, :3]
    sin = 0.5 * float(np.array([rot[2, 1] - rot[1, 2],
                                rot[0, 2] - rot[2, 0],
                                rot[1, 0] - rot[0, 1]]) @ d)
    cos = 0.5 * (float(np.trace(rot)) - 1.0)
    turn = float(np.arctan2(sin, cos))
    tilt = float(np.arccos(np.clip(float((rot @ d) @ d), -1.0, 1.0)))
    full = 2.0 * np.pi

    def miss(t):
        return max(lj.lower - t, t - lj.upper, 0.0)
    turn = min((turn + k * full for k in range(-2, 3)),
               key=lambda t: (miss(t), abs(t - turn)))
    return turn, tilt


def _axis_translation_is_free(rel, d, tol=1e-4):
    """True if the relative-twist nullspace ``rel`` (6 x k: rows wx,wy,wz,
    vx,vy,vz) can realise a PURE translation along unit ``d`` (zero rotation).

    Used to second-guess the single-edge axial-slide weld with the assembly-
    wide solve: if the two bodies can still slide freely along the concentric
    axis once EVERY mate in the assembly is accounted for, that slide is a real
    linear guide (the printer's Z gantry on its rails), not a bolt's unmodelled
    face contact -- exactly what SolidWorks lets you drag."""
    if rel.shape[1] == 0:
        return False
    d = np.asarray(d, float)
    nd = float(np.linalg.norm(d))
    if nd < 1e-9:
        return False
    target = np.concatenate([np.zeros(3), d / nd])
    Q, _ = np.linalg.qr(rel)                  # orthonormal basis of col-space
    resid = target - Q @ (Q.T @ target)
    return float(np.linalg.norm(resid)) < tol


# |cos| between a joint's axis and a limit mate's axis for them to count as
# parallel.  A hand-typed axis_dir has about 6 digits, so allow ~0.8 degrees.
_CARRY_PARALLEL_COS = 0.9999
