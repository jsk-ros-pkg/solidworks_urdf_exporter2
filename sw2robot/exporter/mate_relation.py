"""How the two parts of one mate pair can move relative to each other.

Whether a mated pair is rigid, turns or slides was decided in several
places, each reading the mates in its own way: the joint classifier, the
check whether a pair is only a configured hinge's bearing, the axis a
configured row reads from its edge, the binding of a row to a part of an
expanded sub-assembly, and the test whether a sub-assembly moves inside.
They now all ask :func:`mate_relation` for the pair's
:class:`MateRelation`.

The mate geometry (the twist nullspace of the pair's deduped mates) is
computed once per mate set and reused by every caller; what each caller
then reads from it -- the joint the build infers (with the sub-assembly
fastener rules), the motions the mates leave free, the concentric axes --
is derived from that one computation.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from functools import cached_property
from typing import NamedTuple

import numpy as np

from . import report as _report
from .joint_types import is_rotary, is_single_dof
from .linalg import lstsq as _lstsq
from .linalg import rank_tol
from .linalg import svd as _svd
from .mate_rank import MateFrame, frame_of_forms
from .modelparts.ties import clearly_below
from .state import edge_ends


def classify_edge(types, axis):
    """Default (auto) joint type from a mate set -- a starting suggestion only.

    Mates are counted ~twice (once per component), so one real CONCENTRIC mate
    shows up as 1-2 occurrences (a single shared shaft => revolute hinge) while
    a bolt circle / pressed bearing has 2+ real concentric mates (3+
    occurrences => rigid).  A **LOCK** mate genuinely blocks rotation => fixed.

    A **PARALLEL** mate does NOT: on a hinge it usually just keeps the two shaft
    axes parallel (redundant with the CONCENTRIC alignment) and leaves rotation
    free.  Treating PARALLEL as anti-rotation wrongly froze one joint per finger
    on the feetech_hand (the short-distal / metacarpal mates use PARALLEL where
    the others use COINCIDENT), so PARALLEL no longer forces ``fixed``.  Genuine
    rigid joints are still pinned down with a joint config (export --config)."""
    if axis is None:
        return "fixed", None
    nconc = types.count("CONCENTRIC")
    if 1 <= nconc <= 2 and "LOCK" not in types:
        return "revolute", axis
    return "fixed", None


# --------------------------------------------------------------------
# Geometric (twist-nullspace) classification.
#
# Mate-type counting cannot tell a hinge from a bolt pair: both are
# "CONCENTRIC x2".  With the full entity geometry we can: each mate
# contributes linear constraints on the relative twist xi = (omega, v)
# (world frame; velocity of a material point x is  v + omega x x), and the
# nullspace of the stacked constraint matrix is the set of motions the
# mates actually leave free.  A bolt pair (two parallel, offset axes)
# kills all rotation; a hinge (everything concentric to ONE line) leaves
# exactly the rotation about it.
# --------------------------------------------------------------------

# mates that COUPLE two otherwise-free DOFs (gear trains etc.) -- they do
# not remove DOF between the pair in a tree sense, so they contribute no
# constraint rows; their presence is surfaced in the note (mimic candidate).
_COUPLING_MATES = {"GEAR", "RACKPINION", "SCREW", "CAMFOLLOWER",
                   "LINEARCOUPLER", "PATH", "UNIVERSALJOINT"}
# swMateEntityType_e values
_ET_POINT, _ET_LINE, _ET_CIRCLE, _ET_PLANE, _ET_CYL, _ET_SPHERE = \
    0, 1, 2, 3, 4, 5


def _perp_basis(d):
    d = np.asarray(d, float)
    a = np.array([1.0, 0.0, 0.0])
    if abs(d @ a) > 0.9:
        a = np.array([0.0, 1.0, 0.0])
    u1 = np.cross(d, a); u1 /= np.linalg.norm(u1)
    u2 = np.cross(d, u1)
    return u1, u2


def _row_trans(u, p):
    """Row for  u . (v + omega x p) = 0  (translation along u blocked at p)."""
    return np.concatenate([np.cross(p, u), u])


def _row_rot(u):
    """Row for  u . omega = 0  (rotation component along u blocked)."""
    return np.concatenate([u, np.zeros(3)])


# The key of a build mate record whose concentric mate keeps the pair from
# turning about its axis: SolidWorks' Lock rotation, applied when the joint
# config sets ``honor_lock_rotation: true`` (see mate_records).  The graph
# records the CAD option itself as ``MateGeo.lock_rotation`` whether or not a
# build applies it; only this key changes how a pair moves.
ROTATION_LOCKED = "rotation_locked"


def mate_records(mates, lock_rotation=False):
    """The build's mate records of one graph edge.

    Parameters
    ----------
    mates : list of MateGeo or None
        The edge's mates, as graph.json records them.
    lock_rotation : bool
        Apply SolidWorks' Lock rotation: a CONCENTRIC mate the CAD locks
        gets :data:`ROTATION_LOCKED`, so the pair does not turn about its
        axis.  False (the default) reads every concentric mate as free to
        turn, as SolidWorks' option is often ticked only to hold a part's
        displayed angle.

    Returns
    -------
    list of dict
        One record per mate, without the graph's ``lock_rotation`` field.
    """
    out = []
    for g in mates or ():
        rec = _as_dict(g).copy()
        locked = rec.pop("lock_rotation", None)
        if lock_rotation and locked and rec.get("type") == "CONCENTRIC":
            rec[ROTATION_LOCKED] = True
        out.append(rec)
    return out


def _mate_content(m, digits=None):
    """What a mate record says, as a hashable value: everything
    :func:`_mate_constraints` reads of it (see :data:`_GEOMETRY_FIELDS`).

    Parameters
    ----------
    m : dict
        A mate record.
    digits : int or None
        None keeps the values exactly and the entities in their order (the
        analysis reads which entity comes first).  An int rounds the values
        to that many digits and sorts the entities, so the same mate read
        through either part's ``GetMates`` gives the same value.

    Returns
    -------
    tuple
        ``(type, rotation_locked, limit_mate, entities, bodies)``; one entity
        is its kind, point, direction and radius together, so two different
        mates whose entities only share points and directions stay apart.
        ``bodies`` is :func:`_owner_pattern`'s, only for the exact value.
    """
    etypes = list(m.get("etypes") or ())
    radii = list(m.get("radii") or ())
    dirs = list(m["dirs"])

    def num(v):
        v = float(v)
        return v if digits is None else round(v, digits) + 0.0

    def radius(i):
        r = radii[i] if i < len(radii) else None
        return None if r is None else num(r)

    ents = tuple(
        (etypes[i] if i < len(etypes) else None,
         tuple(num(v) for v in p),
         tuple(num(v) for v in dirs[i]) if i < len(dirs) else None,
         radius(i))
        for i, p in enumerate(m["points"]))
    if digits is not None:
        ents = tuple(sorted(ents, key=repr))
    return (m["type"], bool(m.get(ROTATION_LOCKED)), bool(m.get(LIMIT_MATE)),
            ents, _owner_pattern(m) if digits is None else None)


def _owner_pattern(m):
    """Which entities of a SYMMETRIC or WIDTH mate of three or more are on
    one body, whatever its name: what :func:`mirror_roles` reads of the
    owners.  None for any other mate, whose reading they do not change."""
    n = len(m.get("points") or ())
    if m["type"] not in ("SYMMETRIC", "WIDTH") or n < 3:
        return None
    bodies = [_body(m, i) for i in range(n)]
    return tuple(bodies.index(b) if b else None for b in bodies)


def _dedup_geo(mates):
    """Drop the duplicate mate records from per-component GetMates iteration.

    Only the same mate read twice is a duplicate: the key is all the mate
    says (:func:`_mate_content`), rounded, with its entities in any order.
    """
    seen = {}
    for m in mates:
        seen.setdefault(_mate_content(m, digits=9), m)
    return list(seen.values())


def _mate_entities(m):
    """[(etype, point, dir|None), ...] with unit dirs.

    The direction is None when it is degenerate, and for a point or a
    sphere: SolidWorks records a placeholder ``(1, 0, 0)`` there, which is
    no axis and no normal of anything.
    """
    out = []
    etypes, dirs = m.get("etypes") or (), m.get("dirs") or ()
    for i, p in enumerate(m.get("points") or ()):
        et = etypes[i] if i < len(etypes) else None
        d = np.asarray(dirs[i], float) if i < len(dirs) else None
        if et in _NO_DIRECTION or (d is not None
                                   and np.linalg.norm(d) < 1e-9):
            d = None
        if d is not None:
            d = d / np.linalg.norm(d)
        out.append((et, np.asarray(p, float), d))
    return out


# swMateEntityType_e value of a conical face
_ET_CONE = 7
# entity kinds whose recorded direction is a placeholder
_NO_DIRECTION = (_ET_POINT, _ET_SPHERE)
# What a mate entity is to the constraint table: a plane (point, normal), a
# line (an edge or an axis: point, direction), a cylinder (a point on its
# axis, the axis; the face lies at its radius around it), a circle (its
# centre, its axis), a cone (a point on its axis, the axis), a sphere (its
# centre) or a point (a vertex).  Any other entity is a "surface" the table
# knows only as tangent to a plane.
_KIND = {_ET_PLANE: "plane", _ET_LINE: "line", _ET_CYL: "cylinder",
         _ET_CIRCLE: "circle", _ET_CONE: "cone", _ET_SPHERE: "sphere",
         _ET_POINT: "point"}
_KIND_ORDER = ("plane", "line", "cylinder", "circle", "cone", "sphere",
               "point", "surface")
# the kinds that name an axis line, and those that name only a centre
_AXIAL = ("line", "cylinder", "circle", "cone")
_CENTRED = ("sphere", "point")
# Two directions whose cross product is below this are parallel.  Saved
# directions of parallel entities differ by up to ~1e-6 (rounding in the
# CAD's transforms); lines a mate holds crossed are far apart from that.
_PARALLEL_TOL = 1e-4


@dataclass(frozen=True)
class _Ent:
    """One mate entity as the constraint table reads it."""

    i: int            # its index in the mate record
    kind: str         # see _KIND
    p: np.ndarray
    d: object         # unit direction, or None (sphere, point, surface)


def _table_entities(ents, mtype):
    """The entities of ``ents`` (:func:`_mate_entities`) of a ``mtype`` mate
    as :class:`_Ent`, sorted by kind so the table sees one order whatever
    the pick order (entities of one kind stay in the mate's order).

    An entity without a recorded kind is a surface, but on a CONCENTRIC or
    HINGE mate its direction can only be the axis: a record keeps a
    direction only where it means one (:class:`~.state.MateGeo`).
    """
    out = []
    for i, (et, p, d) in enumerate(ents):
        kind = _KIND.get(et, "surface")
        if et is None and d is not None and mtype in ("CONCENTRIC", "HINGE"):
            kind = "line"
        if kind not in _CENTRED and d is None:
            kind = "surface"          # no usable axis or normal
        out.append(_Ent(i, kind, p, d))
    return sorted(out, key=lambda e: _KIND_ORDER.index(e.kind))


def _parallel(a, b):
    return np.linalg.norm(np.cross(a.d, b.d)) < _PARALLEL_TOL


def _first(a, b):
    """The one of two entities the mate lists first.

    Where the rows read one of two entities that should coincide (two axes
    made one, two points made one), they read this one, so the rows and
    the axis they give stay what they were when the mate was read by its
    first entity: the saved pose does not always satisfy a mate (one
    suppressed in this configuration, a nested instance posed differently
    from its document), and the axis' sign is the joint's.
    """
    return a if a.i < b.i else b


def _separation(a, b):
    """Unit vector from ``a`` to ``b`` normal to ``a``'s direction (or the
    full offset when ``a`` has none); None when they touch."""
    s = b.p - a.p
    if a.d is not None:
        s = s - (s @ a.d) * a.d
    n = np.linalg.norm(s)
    return None if n < 1e-9 else s / n


def _plane_plane(m, a, b, axes_out):
    # the two rotation rows keep the normal, so the translation row may act
    # at any point of the plane -- the reference point will do
    u1, u2 = _perp_basis(a.d)
    return [_con_trans(a.d, a.p), _con_rot(u1, a.d), _con_rot(u2, a.d)], a.i


def _plane_line(m, a, b, axes_out):
    # a line held in (or parallel at a distance to) a plane.  A circle is
    # read as its axis through its centre, as it always was: in a plane it
    # keeps its centre's height (its axis along the normal adds no row).
    w = np.cross(b.d, a.d)
    rows = [_con_trans(a.d, b.p)]
    if np.linalg.norm(w) > 1e-9:
        rows.append(_con_dirs(w / np.linalg.norm(w), a.d, b.d))
    return rows, a.i


def _plane_point(m, a, b, axes_out):
    # the one row acts at the point (a sphere's centre, two points kept
    # symmetric: their midpoint): no rotation row goes with it, so it
    # depends on where it acts, and the plane's reference point is anywhere
    # on the plane.  A ball on a plate still rolls about any axis.
    return [_con_trans(a.d, b.p)], a.i


def _plane_surface(m, a, b, axes_out):
    # a curved face on a plane: it only cannot leave the plane.  The record
    # does not give the contact, so the row stays at the plane's point.
    return [_con_trans(a.d, a.p)], a.i


def _axis_rows(a, b, axes_out):
    """A shared axis: no slide across it, no tilt.  Read on the entity the
    mate lists first (:func:`_first`)."""
    f = _first(a, b)
    axes_out.append((f.p, f.d))
    u1, u2 = _perp_basis(f.d)
    return [_con_trans(u1, f.p), _con_trans(u2, f.p),
            _con_rot(u1, f.d), _con_rot(u2, f.d)]


def _line_line_on(m, a, b, axes_out):
    # two lines, two cylinders, or circles on them: one axis
    return _axis_rows(a, b, axes_out), _first(a, b).i


def _line_on_cylinder(m, a, b, axes_out):
    # a line ``a`` on the face of cylinder ``b``: it stays parallel to the
    # axis, at the radius from it; it may roll round the axis, turn about
    # itself and slide along itself
    if not _parallel(a, b):
        return None
    s = _separation(b, a)
    if s is None:                       # the line is the axis itself
        return _line_line_on(m, a, b, axes_out)
    u1, u2 = _perp_basis(b.d)
    return [_con_trans(s, a.p), _con_rot(u1, b.d), _con_rot(u2, b.d)], b.i


def _same_circle(m, a, b, axes_out):
    # two cones, or a circle on a cone: one axis and one place along it
    # (the apex, the circle's seat), only the turn about the axis is left.
    # A cone's record does not give its apex, but with the tilts blocked
    # the axial row reads the same anywhere on the axis.
    f = _first(a, b)
    return [*_axis_rows(a, b, axes_out), _con_trans(f.d, f.p)], f.i


def _lines_apart(m, a, b, axes_out):
    # two lines (or cylinder axes) keep their distance: one row along the
    # line between them.  Parallel lines: along their separation; once
    # they tilt the distance depends on where it is measured, and it is
    # measured at the midpoint of the two points.  Crossed lines: along
    # their common normal, at the closest point, where the distance does
    # not change to first order as the closest points move.
    w = np.cross(a.d, b.d)
    if np.linalg.norm(w) < _PARALLEL_TOL:
        s = _separation(a, b)
        if s is None:
            return None
        return [_con_trans(s, (a.p + b.p) / 2.0)], a.i
    n = w / np.linalg.norm(w)
    # the point of ``b`` closest to ``a``: (b.p + t b.d - a.p) . (a.d x n) = 0
    t = float((a.p - b.p) @ np.cross(a.d, n)) / float(b.d @ np.cross(a.d, n))
    return [_con_trans(n, b.p + t * b.d)], a.i


def _line_point_on(m, a, b, axes_out):
    # a point on a line: no motion of it across the line
    u1, u2 = _perp_basis(a.d)
    return [_con_trans(u1, b.p), _con_trans(u2, b.p)], a.i


def _point_from_line(m, a, b, axes_out):
    # a point at a distance from a line, or on a cylinder's face: it keeps
    # its distance from the axis
    s = _separation(a, b)
    if s is None:
        return None
    return [_con_trans(s, b.p)], a.i


def _circle_point_on(m, a, b, axes_out):
    # a point on a circle: it stays in the circle's plane and at its radius
    s = _separation(a, b)
    if s is None:
        return None
    return [_con_trans(a.d, b.p), _con_trans(s, b.p)], a.i


def _point_point_on(m, a, b, axes_out):
    f = _first(a, b)
    return [_con_trans(e, f.p) for e in np.eye(3)], f.i


def _point_point_apart(m, a, b, axes_out):
    s = _separation(a, b)
    if s is None:
        return None
    return [_con_trans(s, b.p)], a.i


def _concentric_axes(m, a, b, axes_out):
    f = _first(a, b)
    rows = _axis_rows(a, b, axes_out)
    if m["type"] == "HINGE":                   # hinge also blocks axial slide
        rows.append(_con_trans(f.d, f.p))
    if m.get(ROTATION_LOCKED):
        # Lock rotation: no turn about the axis; the slide along it is
        # left to the other mates, as in SolidWorks
        u1, u2 = _perp_basis(f.d)
        rows.append(_con_dirs(f.d, u2, u1))
    return rows, f.i


def _concentric_point(m, a, b, axes_out):
    # a point (a sphere's centre) on an axis: it may turn about any line
    # through the point, so no tilt is blocked
    axes_out.append((b.p, a.d))
    return _line_point_on(m, a, b, axes_out)


def _parallel_dirs(m, a, b, axes_out):
    # the first-listed direction stays put: two rows
    f = _first(a, b)
    u1, u2 = _perp_basis(f.d)
    return [_con_rot(u1, f.d), _con_rot(u2, f.d)], f.i


def _parallel_line_plane(m, a, b, axes_out):
    # an edge e parallel to a plane of normal n: e . n = 0, the one row
    # omega . (e x n) = 0
    w = np.cross(b.d, a.d)
    if np.linalg.norm(w) < 1e-9:
        return None
    return [_con_dirs(w / np.linalg.norm(w), a.d, b.d)], a.i


def _pairs(kinds):
    """Every (k1, k2) of ``kinds`` with k1 not after k2 in _KIND_ORDER."""
    return [(k1, k2) for k1 in kinds for k2 in kinds
            if _KIND_ORDER.index(k1) <= _KIND_ORDER.index(k2)]


# The constraint rows of a two-entity mate, by (mate type, kind, kind) with
# the kinds in _KIND_ORDER.  Each entry gives ``(constraints, holder)``, or
# None when the saved geometry does not fit it (a line "on" a cylinder's
# face that is not parallel to its axis).  What is not here adds no rows
# and is named in the build report.
_MATE_TABLE = {}
for _t in ("COINCIDENT", "DISTANCE", "TANGENT"):
    for _k in ("line", "cylinder", "circle"):
        _MATE_TABLE[_t, "plane", _k] = _plane_line
    _MATE_TABLE[_t, "plane", "point"] = _plane_point
    _MATE_TABLE[_t, "plane", "plane"] = _plane_plane
for _t in ("COINCIDENT", "DISTANCE"):
    # a sphere or a cone on a plane keeps the plane's normal, as it always
    # did (a ball at a distance from a plate does not roll here)
    for _k in ("sphere", "cone"):
        _MATE_TABLE[_t, "plane", _k] = _plane_plane
_MATE_TABLE["TANGENT", "plane", "sphere"] = _plane_point
_MATE_TABLE["TANGENT", "plane", "cone"] = _plane_surface
_MATE_TABLE["TANGENT", "plane", "surface"] = _plane_surface
for _t in ("DISTANCE", "TANGENT"):
    for _k1, _k2 in _pairs(("line", "cylinder")):
        _MATE_TABLE[_t, _k1, _k2] = _lines_apart
    for _k1 in ("line", "cylinder"):
        for _k2 in _CENTRED:
            _MATE_TABLE[_t, _k1, _k2] = _point_from_line
for _k1, _k2 in _pairs(("line", "cylinder", "circle")):
    _MATE_TABLE["COINCIDENT", _k1, _k2] = _line_line_on
_MATE_TABLE["COINCIDENT", "line", "cylinder"] = _line_on_cylinder
for _k1, _k2 in (("circle", "cone"), ("cone", "cone")):
    _MATE_TABLE["COINCIDENT", _k1, _k2] = _same_circle
_MATE_TABLE["COINCIDENT", "line", "point"] = _line_point_on
_MATE_TABLE["COINCIDENT", "cylinder", "point"] = _point_from_line
_MATE_TABLE["COINCIDENT", "circle", "point"] = _circle_point_on
_MATE_TABLE["COINCIDENT", "point", "point"] = _point_point_on
_MATE_TABLE["DISTANCE", "point", "point"] = _point_point_apart
for _t in ("CONCENTRIC", "HINGE"):
    for _k1, _k2 in _pairs(_AXIAL):
        _MATE_TABLE[_t, _k1, _k2] = _concentric_axes
for _k1 in _AXIAL:
    for _k2 in _CENTRED:
        _MATE_TABLE["CONCENTRIC", _k1, _k2] = _concentric_point
for _k1, _k2 in _pairs(_CENTRED):
    _MATE_TABLE["CONCENTRIC", _k1, _k2] = _point_point_on
for _k1, _k2 in [("plane", "plane"), ("plane", "circle"), *_pairs(_AXIAL)]:
    _MATE_TABLE["PARALLEL", _k1, _k2] = _parallel_dirs
for _k in ("line", "cylinder", "cone"):
    _MATE_TABLE["PARALLEL", "plane", _k] = _parallel_line_plane
del _t, _k, _k1, _k2


# |residual| / size below which an entity reflected in a symmetry plane is
# read as the other entity: saved poses carry rounding of ~1e-6
_MIRROR_TOL = 1e-5


def _reflect(e, plane):
    """Entity ``e`` reflected in ``plane`` (an :class:`_Ent` of kind plane)."""
    n = plane.d
    p = e.p - 2.0 * float((e.p - plane.p) @ n) * n
    d = None if e.d is None else e.d - 2.0 * float(e.d @ n) * n
    return _Ent(e.i, e.kind, p, d)


def _mirror_misfit(e1, e2, plane):
    """How far ``e1`` reflected in ``plane`` is from ``e2``: 0 when the plane
    maps one onto the other (a plane onto the same plane, a line onto the
    same line, a point onto the same point)."""
    r = _reflect(e1, plane)
    if r.kind != e2.kind:
        return np.inf
    off = r.p - e2.p
    if r.d is None or e2.d is None:
        return float(np.linalg.norm(off))
    turn = float(np.linalg.norm(np.cross(r.d, e2.d)))
    if r.kind == "plane":
        return turn + abs(float(off @ e2.d))
    return turn + float(np.linalg.norm(off - (off @ e2.d) * e2.d))


def _owner(m, i):
    owners = list(m.get("owners") or ())
    return owners[i] if i < len(owners) else None


# The key of a SYMMETRIC or WIDTH record that names, for each entity's owner,
# the part standing for the rigid body the owner is in (:func:`name_bodies`)
BODIES = "bodies"


def shared_by_three(m):
    """Whether a SYMMETRIC or WIDTH mate (a record or a MateGeo) has its
    entities on more than two parts."""
    kind, owners = (m.get("type"), m.get("owners")) if isinstance(m, dict) \
        else (m.type, m.owners)
    return kind in ("SYMMETRIC", "WIDTH") and len(set(owners or ())) > 2


def _body(m, i):
    """The rigid body entity ``i`` belongs to: its owner where the record
    names no bodies."""
    bodies = list(m.get(BODIES) or ())
    return bodies[i] if i < len(bodies) else _owner(m, i)


def in_bodies(m, body_of):
    """The record ``m`` with its entities on the bodies ``body_of(owner)``
    names (:data:`BODIES`); None: on their parts, as the CAD states it."""
    if body_of is None:
        return {k: v for k, v in _as_dict(m).items() if k != BODIES}
    return {**_as_dict(m),
            BODIES: [body_of(o) or "" for o in m.get("owners") or ()]}


def _symmetric_roles(ents):
    """``(plane, (one, other))`` of a SYMMETRIC mate with three or more
    entities, or None.

    The one place that says which entity is the symmetry plane.  It is the
    plane that maps the other two onto each other at the saved pose, read
    from the geometry so the pick order does not matter; when no plane fits
    (a pose that does not satisfy the mate), the plane lying between the
    other two.  Two points kept symmetric are the points.
    """
    planes = [e for e in ents if e.kind == "plane"]
    if not planes:
        return None
    best = None
    for pl in planes:
        rest = [e for e in ents if e is not pl]
        if len(rest) != 2:
            continue
        a, b = sorted(rest, key=lambda e: e.i)
        miss = _mirror_misfit(a, b, pl)
        # between them: the two lie on either side of the plane
        side = float((a.p - pl.p) @ pl.d) * float((b.p - pl.p) @ pl.d)
        key = (miss > _MIRROR_TOL * max(1.0, float(np.linalg.norm(a.p - b.p))),
               side > 0, miss, pl.i)
        if best is None or key < best[0]:
            best = (key, pl, (a, b))
    return None if best is None else best[1:]


def _width_roles(m, ents):
    """``(mid plane, (one, other))`` of a WIDTH mate of four planes: the
    width's two faces kept centred on the mid plane of the tab's two; None
    for any other WIDTH.  The tab is the two faces of one part when the
    owners say so (the width's faces may lie on two parts), else the last
    two the mate lists."""
    if len(ents) != 4 or any(e.kind != "plane" for e in ents):
        return None
    ents = sorted(ents, key=lambda e: e.i)
    owners = [_owner(m, e.i) for e in ents]
    same = [(i, j) for i in range(4) for j in range(i + 1, 4)
            if owners[i] is not None and owners[i] == owners[j]]
    i, j = same[0] if len(same) == 1 else (2, 3)
    t1, t2 = ents[i], ents[j]
    w1, w2 = (e for k, e in enumerate(ents) if k not in (i, j))
    mid = _Ent(t1.i, "plane", (t1.p + t2.p) / 2.0, t1.d)
    return mid, (w1, w2)


def _width_about_axis(m, ents):
    """``(mid plane, axis)`` of a WIDTH mate that centres a pin or a bore
    between two faces of one body, or None for any other mate: the axis lies
    in the plane midway between the faces."""
    if m["type"] != "WIDTH" or len(ents) != 3:
        return None
    w1, w2, tab = ents
    if (w1.kind, w2.kind) != ("plane", "plane") or tab.kind not in _AXIAL \
            or _body(m, w1.i) != _body(m, w2.i) \
            or float(np.linalg.norm(np.cross(w1.d, w2.d))) > _PARALLEL_TOL:
        return None
    return (_Ent(w1.i, "plane", (w1.p + w2.p) / 2.0, w1.d),
            _Ent(tab.i, "line", tab.p, tab.d))


def mirror_roles(m, ents=None, part_of=_body):
    """How a SYMMETRIC or WIDTH mate of more than two entities reads.

    The one function that decides it, for the pair's rows
    (:func:`_table_pair`), for the global solve (:func:`mirror_constraints`),
    for the build's coupling (:func:`mirror_couplings`) and for the report
    (:func:`unmodelled_mates`).

    Parameters
    ----------
    m : dict
        A mate record; ``m["owners"][i]`` names the part of entity ``i``.
    ents : list of _Ent, optional
        Its entities (:func:`_table_entities`).
    part_of : callable, optional
        ``part_of(m, i)``: what entity ``i`` belongs to.  The rigid body of
        its part (:func:`_body`) by default: two walls bolted together are
        one part to whatever is centred between them.

    Returns
    -------
    tuple or None
        ``(kind, plane, (one, other), plane owner)``.  ``kind`` is
        ``"coupling"`` when the entities belong to more than two bodies (two
        jaws about a base's plane, a width across four parts): the mate holds
        no pair by itself; ``"pair"`` otherwise: the two mirrored entities on
        one part centred on the plane of another, or one of them on the
        plane's part, which makes the other the first one's mirror image.
        The plane owner is None when no one part owns the plane (a WIDTH tab
        across two parts).  None when it is no such mate.
    """
    m = _as_dict(m)
    if m.get("type") not in ("SYMMETRIC", "WIDTH"):
        return None
    if ents is None:
        ents = _table_entities(_mate_entities(m), m["type"])
    if len(ents) <= 2:
        return None
    roles = _symmetric_roles(ents) if m["type"] == "SYMMETRIC" \
        else _width_roles(m, ents)
    if roles is None:
        return None
    plane, (a, b) = roles
    op = part_of(m, plane.i)
    if m["type"] == "WIDTH":
        tab = [part_of(m, e.i) for e in ents if e.i not in (a.i, b.i)]
        op = tab[0] if len(set(tab)) == 1 else None
    owners = {part_of(m, e.i) for e in ents}
    if not all(owners):
        # an entity on nothing the build knows (an old record, or the
        # assembly's own plane where no part holds the assembly): the mate
        # is read on the pair it is filed under
        return "pair", plane, (a, b), None
    return ("coupling" if len(owners) > 2 else "pair"), plane, (a, b), op


def own_mirror_plane(m, foreign, holder):
    """The owners of a SYMMETRIC or WIDTH mate, those that are no part of
    the build replaced.

    The symmetry plane of a SYMMETRIC mate is often a plane of the assembly
    itself; it stands still with the part that holds the assembly.  Any other
    entity SolidWorks gives to the assembly may as well be a face of one of
    the mated parts (``ReferenceComponent`` can resolve to the assembly for
    those), so its owner is left open and the mate is read on its pair.

    Parameters
    ----------
    m : dict
        A mate record.
    foreign : callable
        ``foreign(owner)``: the owner is no part of the build.
    holder : str
        The part that holds the assembly; empty where none does.

    Returns
    -------
    list of str
        One owner per entity, empty where it is not known.
    """
    owners = list(m.get("owners") or ())
    if not any(map(foreign, owners)):
        return owners
    roles = mirror_roles(m) if m.get("type") == "SYMMETRIC" else None
    plane = roles[1].i if roles else None
    return [o if not foreign(o) else holder if i == plane else ""
            for i, o in enumerate(owners)]


def _turn_keeps(e, line):
    """Whether a turn about ``line`` leaves entity ``e`` where it is: a plane
    across the line, an axis along it, a point or a sphere's centre on it."""
    p, d = line
    if e.kind == "surface":
        return False
    if e.d is not None and np.linalg.norm(np.cross(e.d, d)) > _PARALLEL_TOL:
        return False
    return e.kind == "plane" or \
        np.linalg.norm(np.cross(e.p - p, d)) < _MIRROR_TOL


def _couplings_leave_turn(rec, line):
    """Whether every mate of a pair is a mirror coupling (:func:`mirror_roles`)
    that a turn of any of its parts about ``line`` keeps: two rings centred on
    two others along their shaft."""
    mates = [_as_dict(m) for m in rec.get("mates") or ()]
    return bool(mates) and all(
        (mirror_roles(m) or ("",))[0] == "coupling"
        and all(_turn_keeps(e, line)
                for e in _table_entities(_mate_entities(m), m["type"]))
        for m in mates)


def holds_no_pair(rec):
    """Whether every mate of a pair only relates motions and none holds the
    two parts together: a gear or rack, or a mirror mate that couples three
    parts (:func:`mirror_roles`), which is filed under one of its pairs.

    Parameters
    ----------
    rec : dict
        The pair's adjacency record.

    Returns
    -------
    bool
        False for a pair without mates.
    """
    types = rec.get("types") or []
    mirrors = {}
    if {"SYMMETRIC", "WIDTH"} & set(types):
        for m in rec.get("mates") or ():
            m = _as_dict(m)
            mirrors.setdefault(m.get("type"), []).append(
                (mirror_roles(m) or ("",))[0] == "coupling")
    return bool(types) and all(
        t in _COUPLING_MATES
        or (t in ("SYMMETRIC", "WIDTH") and all(mirrors.get(t) or [False]))
        for t in types)


def _table_pair(m, ents):
    """The two entities the table reads of a mate record, or None.

    A two-entity mate is its two entities.  WIDTH and SYMMETRIC name more
    (:func:`mirror_roles`): two entities centred on a plane read as that
    plane with the first of them (two points: with their midpoint); one
    entity on the plane's part makes the other its mirror image, read as
    COINCIDENT with it.  A WIDTH between two faces and a pin puts the pin's
    axis on their mid plane (:func:`_width_about_axis`).  A mate coupling three parts has no pair.
    """
    if len(ents) == 2:
        return ents
    about = _width_about_axis(m, ents)
    if about is not None:
        return about
    roles = mirror_roles(m, ents)
    if roles is None or roles[0] != "pair":
        return None
    _, plane, (a, b), owner = roles
    if owner is not None and _body(m, a.i) != _body(m, b.i):
        # one of the two is fixed to the plane: the other is its mirror image
        held, moving = (a, b) if _body(m, a.i) == owner else (b, a)
        return _reflect(held, plane), moving
    if a.kind == "point" and b.kind == "point":
        # two points kept symmetric: their midpoint stays on the plane
        mid = (a.p + b.p) / 2.0
        return plane, _Ent(a.i, "point", mid, None)
    return plane, a


class MirrorCoupling(NamedTuple):
    """A SYMMETRIC / WIDTH mate that keeps two parts mirror images of each
    other about the plane of a third (:func:`mirror_couplings`)."""
    type: str            # the mate type
    one: str             # the owner of one mirrored entity
    other: str           # the owner of the other
    plane_owner: str     # the owner of the plane
    point: np.ndarray    # a point of the plane
    normal: np.ndarray   # its unit normal
    mate: dict           # the record it was read from

    def holds(self, body_of, joints):
        """Whether the joints between two bodies move as the mate lets them.

        Parameters
        ----------
        body_of : callable
            ``body_of(owner)``: the rigid body of the robot a part is in.
        joints : list of tuple
            ``(joint type, axis)`` of the movable joints between the bodies.

        Returns
        -------
        bool
            True when the three parts are on two bodies, the mate is one
            between those (:func:`mirror_roles`), and every joint's motion
            is one it leaves.
        """
        geo = _geometry([in_bodies(self.mate, body_of)])
        return geo is not None and geo.basis.shape[1] < 6 and all(
            axis is not None and _motion_in_basis(geo.basis, jtype, axis)
            for jtype, axis in joints)


def mirror_couplings(mates):
    """The SYMMETRIC / WIDTH mates of ``mates`` that couple three parts.

    Returns
    -------
    list of MirrorCoupling
        One per distinct mate whose plane one part owns (a coupling whose
        plane spans two parts has none).
    """
    out = []
    for m in _dedup_geo([in_bodies(m, None) for m in mates or ()]):
        roles = mirror_roles(m)
        if roles is None or roles[0] != "coupling" or roles[3] is None:
            continue
        _, plane, (a, b), plane_owner = roles
        out.append(MirrorCoupling(str(m["type"]), _owner(m, a.i),
                                  _owner(m, b.i), plane_owner,
                                  plane.p, plane.d, m))
    return out


def _mirror_dirs(e):
    """The directions along which a point of entity ``e`` is held when
    another entity is laid onto it: a plane's normal, the two across a
    line's axis, all three for a point; none for a curved face, whose
    record does not say where it is."""
    if e.kind == "surface":
        return []
    if e.kind == "plane":
        return [e.d]
    if e.d is not None and e.kind not in _CENTRED:
        return list(_perp_basis(e.d))
    return list(np.eye(3))


def mirror_constraints(m):
    """What a SYMMETRIC / WIDTH mate coupling three parts holds, for the
    global solve: the one entity reflected in the plane lies on the other.

    The plane's part reads both: the reflection ``S`` of a displacement of
    entity ``one`` and the displacement of entity ``other``, both relative
    to the plane's part, must agree along each direction ``w`` the second
    entity holds (:func:`_mirror_dirs`), and the reflected direction of
    ``one`` must stay on that of ``other``.  Each such condition is the
    difference of two pair forms (:func:`_con_trans`, :func:`_con_dirs`)
    whose first part is the plane's: ``S w`` read at ``one`` and ``w`` read
    at ``other``.  The two jaws of a gripper slide in opposite directions;
    either jaw held, the other is held too.

    Parameters
    ----------
    m : dict or MateGeo
        A mate record.

    Returns
    -------
    list of tuple
        One per condition: ``((sign, first owner, second owner, (row,
        form)), ...)``, the condition the sum of the signed forms.  Empty
        when the mate is no coupling (:func:`mirror_roles`) or no one part
        owns its plane.
    """
    m = _as_dict(m)
    # by part, not by body: the solve moves the parts one by one, and the
    # condition is the same whichever of them are held together
    roles = mirror_roles(m, part_of=_owner)
    if roles is None or roles[0] != "coupling" or roles[3] is None:
        return []
    _, plane, (a, b), owner = roles
    n = plane.d

    def reflect(v):
        return v - 2.0 * float(v @ n) * n
    one, other = _owner(m, a.i), _owner(m, b.i)
    out = []
    if a.d is not None and b.d is not None:
        for u in _perp_basis(b.d):
            out.append(((1.0, owner, one, _con_dirs(np.cross(a.d, reflect(u)),
                                                    reflect(u), a.d)),
                        (-1.0, owner, other, _con_dirs(np.cross(b.d, u),
                                                       u, b.d))))
    for w in _mirror_dirs(b):
        out.append(((1.0, owner, one, _con_trans(reflect(w), a.p)),
                    (-1.0, owner, other, _con_trans(w, b.p))))
    return out


def _table_rule(m, ents):
    """``(rule, (a, b))`` of one mate, or ``(None, label)`` when the table
    does not know it; ``label`` names the mate type and entity kinds."""
    pair = _table_pair(m, ents)
    t = "COINCIDENT" if m["type"] in ("WIDTH", "SYMMETRIC") else m["type"]
    if pair is not None:
        rule = _MATE_TABLE.get((t, pair[0].kind, pair[1].kind))
        if rule is not None:
            return rule, pair
    return None, f"{m['type']} {'-'.join(e.kind for e in ents) or 'empty'}"


def mate_axis_line(m):
    """The line a CONCENTRIC or HINGE mate puts its parts on, or None.

    Parameters
    ----------
    m : dict or MateGeo
        A mate record.

    Returns
    -------
    tuple or None
        ``(point, unit direction)`` of the axis the mate's constraint rows
        read (:data:`_MATE_TABLE`; for two axes, the one listed first), or
        of its one entity when it names only one; None for any other mate,
        for a ball in its socket (no axis), and for geometry the table does
        not know.
    """
    m = _as_dict(m)
    if m.get("type") not in ("CONCENTRIC", "HINGE"):
        return None
    ents = _table_entities(_mate_entities(m), m["type"])
    if len(ents) == 1 and ents[0].kind in _AXIAL:
        return ents[0].p, ents[0].d           # the one axis it names
    rule, pair = _table_rule(m, ents)
    if rule is None:
        return None
    axes = []
    if rule(m, *pair, axes) is None or not axes:
        return None
    return axes[0]


def _con_trans(u, p):
    """Translation along ``u`` blocked at ``p``: (row, finite form)."""
    return _row_trans(u, p), ("t", np.asarray(u, float), np.asarray(p, float))


def _con_rot(u, d):
    """Rotation about ``u`` blocked by keeping ``d`` aligned, ``u`` normal to
    ``d``: (row, finite form)."""
    return _row_rot(u), ("r", np.cross(u, d), np.asarray(d, float))


def _con_dirs(row_u, e, f):
    """Rotation about ``row_u`` blocked by keeping the angle between
    direction ``e`` of one part and ``f`` of the other: (row, finite form)."""
    return _row_rot(row_u), ("r", np.asarray(e, float), np.asarray(f, float))


def _owning_end(owner, ends):
    """The end of an edge that owns the mate entity of ``owner`` (a component
    name or a path below one), or None when neither does."""
    hits = [e for e in ends
            if owner and (owner == e or owner.startswith(e + "/"))]
    return max(hits, key=len) if hits else None


def mate_form_ends(key, m, holder):
    """The parts a mate's finite forms read as first and second.

    Parameters
    ----------
    key : frozenset
        The edge.
    m : dict
        The mate record; ``m["owners"][i]`` names the part that owns entity
        ``i``.
    holder : int or None
        The entity the first part owns (:func:`_mate_constraints`).

    Returns
    -------
    tuple
        ``(first, second)``.  The owner of ``holder`` is first; when only
        another entity's owner is known, its part is second.  When no owner
        names an end (a lock the build added, a record without owners) the
        forms are read in :func:`edge_ends` order: nothing tells the parts'
        entities apart then, and the one order keeps the reading the same in
        every process.
    """
    ends = edge_ends(key)
    owners = list(m.get("owners") or [])
    if holder is not None:
        mine = _owning_end(owners[holder], ends) \
            if holder < len(owners) else None
        if mine is not None:
            return mine, next(e for e in ends if e != mine)
        for i, o in enumerate(owners):
            other = _owning_end(o, ends) if i != holder else None
            if other is not None:
                return next(e for e in ends if e != other), other
    return ends


def _mate_rows(m, axes_out, flags):
    """Constraint rows (list of 6-vectors) for one deduped mate record."""
    return [row for row, _ in _mate_constraints(m, axes_out, flags)[0]]


def _mate_constraints(m, axes_out, flags):
    """Constraint rows of one deduped mate record, each with the finite form
    it linearises, and the entity whose part is the forms' first part.

    A row is a 6-vector on the relative twist (see :func:`_row_trans`).  Its
    finite form says what the mate keeps at any pose, not only at the saved
    one: ``("t", u, p)`` -- the point at ``p`` of the second part stays on the
    plane through it normal to ``u`` of the first part; ``("r", e, f)`` --
    direction ``e`` of the first part keeps its angle to direction ``f`` of
    the second.  :func:`_lock_moves_beyond_first_order` uses it to move the
    assembly a finite step.

    The rows of every mate but a LOCK, a coupling, a PERPENDICULAR and an
    ANGLE come from :data:`_MATE_TABLE`, by mate type and entity kinds; a
    mate it does not know, or whose saved geometry does not fit its entry,
    adds no row and leaves an :data:`_UNMODELLED` flag naming it.

    Which part is the first one is a property of the mate, not of the order
    the two parts are listed in: the plane of a line held in a plane belongs
    to one part and the line to the other, and the two readings differ past
    first order.  The first part is the one that owns the entity returned
    here (``m["owners"][i]``).

    Returns
    -------
    tuple
        ``(constraints, i)``: the ``(row, form)`` list, and the index of the
        entity the first part owns -- the plane, the axis or the first
        direction the forms are read off; None when no entity is (a LOCK,
        whose forms hold either way round).
    """
    if m.get(LIMIT_MATE):
        # a SolidWorks limit mate bounds the motion; it holds nothing
        # (see limit_mates)
        return [], None
    t = m["type"]
    ents = _mate_entities(m)
    if t in _COUPLING_MATES or (mirror_roles(m) or ("",))[0] == "coupling":
        # no rows on the pair; the global solve reads a mirror coupling of
        # three parts through mirror_constraints
        flags.add("coupling")
        return [], None
    if t == "LOCK":
        eye = np.eye(3)
        return [_con_rot(eye[i], eye[(i + 1) % 3]) for i in range(3)] + \
               [_con_trans(e, np.zeros(3)) for e in eye], None

    if t in ("PERPENDICULAR", "ANGLE"):
        dirs = [(i, dd) for i, (_, _, dd) in enumerate(ents) if dd is not None]
        if len(dirs) >= 2:
            w = np.cross(dirs[0][1], dirs[1][1])
            n = np.linalg.norm(w)
            if n > 1e-9:
                return [_con_dirs(w / n, dirs[0][1], dirs[1][1])], dirs[0][0]
            # 0 or 180 degrees: it holds a hinge in the CAD, but its
            # first-order row is empty (see parallel_angle_mates)
            flags.add(_PARALLEL_ANGLE)
        flags.add("partial")
        return [], None

    rule, pair = _table_rule(m, _table_entities(ents, t))
    if rule is None:
        flags.add("partial")
        flags.add(_UNMODELLED + pair)
        return [], None
    out = rule(m, *pair, axes_out)
    if out is None:
        flags.add("partial")
        flags.add(_UNMODELLED +
                  f"{t} {pair[0].kind}-{pair[1].kind} (geometry does not fit)")
        return [], None
    return out


# prefix of a flag naming a mate the constraint table does not model
_UNMODELLED = "unmodelled: "


# The key a build mate record carries when it is a SolidWorks limit mate of
# its pair (see limit_mates): it bounds the motion and gives no rows.
LIMIT_MATE = "limit_mate"

# The mate a SolidWorks limit mate shows up as in an edge's mates.
_LIMIT_MATE_TYPE = {"prismatic": "DISTANCE", "revolute": "ANGLE"}

# |cos| of the angle between two directions read as perpendicular/parallel
_LIMIT_AXIS_TOL = 1e-3


def _fits_limit_axis(m, jtype, axis):
    """Whether a mate's geometry can be the limit mate of a joint on
    ``axis``: a LimitAngle measures between directions square to the hinge
    axis, a LimitDistance across planes normal to the slide.  A mate with no
    directions recorded cannot be ruled out."""
    a = np.asarray(axis, float)
    n = np.linalg.norm(a)
    if n < 1e-12:
        return True
    a = a / n
    cos = [(et, abs(float(d @ a))) for et, _p, d in _mate_entities(m)
           if d is not None]
    if jtype == "revolute":
        # saved at an angle, the limit's axis is the faces' line, square to
        # both; saved at 0 or 180 degrees the extraction keeps the face
        # normal for its axis, along both
        return all(c <= _LIMIT_AXIS_TOL for _et, c in cos) or \
            all(c >= 1.0 - _LIMIT_AXIS_TOL for _et, c in cos)
    return all(c >= 1.0 - _LIMIT_AXIS_TOL for et, c in cos if et == 3)


def _at_limit_point(m, point):
    """Whether one of a mate's entities sits at a limit's ``axis_point``
    (the extraction writes the point of the limit mate's first entity)."""
    if point is None:
        return False
    p = np.asarray(point, float)
    return any(np.linalg.norm(q - p) < 1e-6
               for _et, q, _d in _mate_entities(m) if q is not None)


def limit_mates(mates, limits):
    """Which of one pair's mates are its SolidWorks limit mates.

    The one place that says it.  The extraction records a LimitAngle /
    LimitDistance mate twice: as an ANGLE / DISTANCE mate of the pair's
    edge, and as a ``limit_joints`` entry of the same pair.  Such a mate
    bounds the motion and never holds the pair, whether or not its range is
    applied (``use_limit_joints:``), so the build (:func:`mark_limit_mates`)
    and ``check`` both leave it out of the constraints.

    A mate of the limit's type whose geometry fits the limit's axis is a
    candidate.  When the pair has no more distinct candidates than limits
    of that type, they are its limit mates.  When it has more, the record
    cannot tell which is the limit one: every candidate is returned (it
    locks on neither) and the type is named in ``unsure``.

    Parameters
    ----------
    mates : list of MateGeo or dict
        One pair's mates (duplicates of one mate included).
    limits : iterable of LimitJoint or dict
        The limit joints of the same pair, in the same frame.

    Returns
    -------
    idx : set of int
        Indices into ``mates`` of its limit mates.
    unsure : list of str
        The mate types where the record cannot tell which one is the limit.
    """
    mates = [_as_dict(m) for m in mates or ()]
    idx, unsure = set(), []
    by_type = {}
    for lj in limits or ():
        lj = _as_dict(lj)
        if lj.get("type") in _LIMIT_MATE_TYPE:
            by_type.setdefault(lj["type"], []).append(lj)
    for jtype, ljs in sorted(by_type.items()):
        mtype = _LIMIT_MATE_TYPE[jtype]
        cand = [i for i, m in enumerate(mates) if m.get("type") == mtype
                and any(_fits_limit_axis(m, jtype, lj.get("axis_dir"))
                        for lj in ljs)]
        # an ordinary mate of the same type on the pair is not one: when
        # some candidates hold a limit's own point, they are the limit mates
        at = [i for i in cand
              if any(_at_limit_point(mates[i], lj.get("axis_point"))
                     for lj in ljs)]
        if at:
            cand = at
        distinct = {_mate_content(mates[i], digits=9) for i in cand}
        idx.update(cand)
        if len(distinct) > len(ljs):
            unsure.append(mtype)
    return idx, unsure


def pair_limits(limits, a, b):
    """The limit joints among ``limits`` between ``a`` and ``b``."""
    pair = frozenset((a, b))
    return [lj for lj in limits or ()
            if frozenset((_as_dict(lj)["a"], _as_dict(lj)["b"])) == pair]


def mark_limit_mates(records, limits, label=None):
    """Mark the build mate records of one pair that are its limit mates
    (:func:`limit_mates`) with :data:`LIMIT_MATE`, in place.

    ``label`` names the pair in the note said when the record cannot tell
    which mate is the limit one; None says nothing (a caller that only
    asks whether a level moves)."""
    if not limits:
        return records
    idx, unsure = limit_mates(records, limits)
    for i in idx:
        records[i][LIMIT_MATE] = True
    if unsure and label:
        _report.note(
            "cad", f"{label}: the record cannot tell which of its "
            f"{', '.join(unsure)} mates is the limit mate; none of them "
            "holds the pair", subject=label, once=True)
    return records


def unmodelled_mates(mates):
    """The types of the mates whose constraint the twist analysis leaves out.

    The one place that says it: a mate :func:`_mate_constraints` reads as
    a coupling (gear, rack and pinion, screw ...) or does not model (a slot,
    an entity combination it cannot read) gives it no rows.

    Parameters
    ----------
    mates : list of MateGeo or dict
        One pair's mate geometry.

    Returns
    -------
    list of str
        The types, sorted, one entry per such mate.
    """
    out = []
    for m in _dedup_geo([in_bodies(m, None) for m in mates or ()]):
        flags = set()
        rows, _ = _mate_constraints(m, [], flags)
        if not rows and flags & {"coupling", "partial"} \
                and _PARALLEL_ANGLE not in flags:
            out.append(str(m["type"]))
    return sorted(out)


# flag of an ANGLE / PERPENDICULAR mate between parallel directions
_PARALLEL_ANGLE = "parallel angle"


def parallel_angle_mates(mates):
    """The ANGLE / PERPENDICULAR mates that keep two directions parallel:
    an ANGLE at 0 or 180 degrees, a PERPENDICULAR between an edge and a face
    normal to it.  One ``(type, direction)`` entry per mate, sorted by type;
    ``direction`` is the unit direction of its first entity.

    Such a mate gives the twist analysis no row (its first-order row is
    empty), so the build leaves the joint it may hold movable; whether it
    holds one is :func:`parallel_mate_holds`.  A limit mate
    (:data:`LIMIT_MATE`) holds nothing and is not one.
    """
    out = []
    for m in _dedup_geo([_as_dict(m) for m in mates or ()]):
        flags = set()
        _mate_constraints(m, [], flags)
        if _PARALLEL_ANGLE in flags:
            d = next(d for _, _, d in _mate_entities(m) if d is not None)
            out.append((str(m["type"]), d))
    return sorted(out, key=lambda e: e[0])


def parallel_mate_holds(direction, jtype, axis):
    """Whether a mate that keeps ``direction`` of one part parallel to the
    other's (:func:`parallel_angle_mates`) holds a joint of ``jtype`` on
    ``axis`` (world frame, as the mate).

    A turn about the axis moves the direction unless the axis is parallel
    to it (within :data:`_PARALLEL_TOL`); a slide never does.

    Returns
    -------
    bool or None
        None when it cannot tell: a joint with several coordinates, or one
        without an axis.
    """
    jtype = str(jtype)
    if not is_single_dof(jtype):
        return None
    if not is_rotary(jtype):
        return False
    if axis is None:
        return None
    a = np.asarray(axis, float)
    n = np.linalg.norm(a)
    if n < 1e-12:
        return None
    d = np.asarray(direction, float)
    return bool(np.linalg.norm(np.cross(a / n, d / np.linalg.norm(d)))
                >= _PARALLEL_TOL)


def _cluster_axes(axes):
    """Merge collinear (point, dir) axis candidates; keep first of each line."""
    out = []
    for p, d in axes:
        dup = False
        for q, e in out:
            if abs(float(d @ e)) > 1.0 - 1e-8 \
                    and np.linalg.norm(np.cross(p - q, e)) < 1e-6:
                dup = True
                break
        if not dup:
            out.append((p, d))
    return out


# Below this radius a free rotation axis inside a sub-assembly is read as a
# screw or a pin rather than a bearing.  3 mm suits machined hardware, but a
# robot built from hobby servos has real joints under it: an STS3215's horn
# mates on a 2.4 mm boss, so every servo in that quadruped welded shut and the
# robot came out with 0 revolute joints.  `strict_min_radius:` in joints.yaml
# lets such a machine lower it without weakening the default for everyone else.
# A non-fastener pair whose mates leave a single turn, or that the CAD shows
# turned, is exempt without it (see _small_boss_bearing).  A radius equal to
# the cut-off within the tie tolerance is not below it (ties.clearly_below):
# 3 mm is a usual shaft size, recorded a few bits either side of 0.003.
_STRICT_MIN_RADIUS = 0.003


def strict_min_radius(value):
    """The fastener/bearing radius cut-off (metres), or the default for None."""
    return _STRICT_MIN_RADIUS if value is None else float(value)


def _max_concentric_radius(recs):
    radii = [r for m in recs if m["type"] == "CONCENTRIC"
             for r in (m.get("radii") or []) if r]
    return max(radii) if radii else None


# Two entries closer than this count as equal when a canonical basis picks its
# next pivot or the sign of a vector.  Far above rounding noise (1e-16 on unit
# vectors), far below any difference a design means.
_CANONICAL_TIE_TOL = 1e-9


def canonical_sign(v, tol=_CANONICAL_TIE_TOL):
    """``v`` or ``-v``, whichever has its leading entry positive.

    The leading entry is the largest in magnitude; entries within ``tol`` of
    it are tied and the first of them leads.  An SVD may return a singular
    vector with either sign, and which one depends on the CPU and the BLAS;
    this picks one from the vector alone.

    Parameters
    ----------
    v : array_like
        A vector.
    tol : float
        How close two magnitudes are to tie.

    Returns
    -------
    numpy.ndarray
        ``v`` or ``-v`` as a float array; a zero vector is returned as it is.
    """
    v = np.asarray(v, float)
    mag = np.abs(v)
    if not mag.size or mag.max() == 0.0:
        return v.copy()
    lead = int(np.argmax(mag >= mag.max() - tol))
    return -v if v[lead] < 0.0 else v.copy()


def canonical_basis(basis, tol=_CANONICAL_TIE_TOL):
    """An orthonormal basis of the span of ``basis``'s columns, fixed by the span.

    An SVD returns a null space in whatever orthonormal basis its kernels
    reach, and Intel and AMD kernels reach different ones.  Code that walks
    the columns (a joint axis read off a one-column null space, a probe
    stepping along each free motion) then gives a different answer on a
    different machine.  This basis depends only on the span: it is read off
    the span's projector, which is the same whatever basis it came from.
    Pivoted Gram-Schmidt picks the projector column with the largest
    remaining norm (the first of those within ``tol``), and each column is
    then given its :func:`canonical_sign`.

    Parameters
    ----------
    basis : array_like
        n x k matrix with orthonormal columns.
    tol : float
        How close two norms (or entries) are to tie.

    Returns
    -------
    numpy.ndarray
        n x k matrix with orthonormal columns and the same span.
    """
    basis = np.asarray(basis, float)
    if basis.ndim != 2 or basis.shape[1] == 0:
        return basis.copy()
    rest = basis @ basis.T
    cols = []
    for _ in range(basis.shape[1]):
        norms = np.linalg.norm(rest, axis=0)
        pivot = int(np.argmax(norms >= norms.max() - tol))
        col = rest[:, pivot] / norms[pivot]
        cols.append(canonical_sign(col, tol))
        rest = rest - np.outer(col, col @ rest)
    return np.column_stack(cols)


# A pair's one first-order motion that takes a mate's finite form further
# than this off its mate at second order, beyond what the other mates can
# take up, is no motion (metres, or the cosine of an angle, per unit twist).
_SECOND_ORDER_TOL = 1e-6


def _leaves_at_second_order(recs, xi):
    """Whether the mates ``recs`` hold the pair still although ``xi`` is
    the one relative twist they leave free to first order.

    A point held on a plane at the turning point of its circle about a
    hinge moves along the plane at first order, yet leaves it at the second:
    the hinge cannot turn.  Along a motion of constant twist ``xi`` a form
    ``("t", u, p)`` drifts by ``u . (w x (v + w x p))`` and a form
    ``("r", e, f)`` by ``e . (w x (w x f))`` at second order; a path that
    starts along ``xi`` can take up the drift only where it lies in the span
    of the forms' first-order rows.  A twist and its reverse drift alike, so
    which part a form reads as first does not matter.

    Parameters
    ----------
    recs : list of dict
        The deduped mate records.
    xi : numpy.ndarray
        The one relative twist ``(w, v)`` the records' rows leave free.

    Returns
    -------
    bool
    """
    w, v = xi[:3], xi[3:]
    jac, drift = [], []
    for m in recs:
        for _, form in _mate_constraints(m, [], set())[0]:
            if form[0] == "t":
                _, u, p = form
                jac.append(np.concatenate([np.cross(p, u), u]))
                drift.append(float(u @ np.cross(w, v + np.cross(w, p))))
            else:
                _, e, f = form
                jac.append(np.concatenate([np.cross(f, e), np.zeros(3)]))
                drift.append(float(e @ np.cross(w, np.cross(w, f))))
    if not jac:
        return False
    jac, drift = np.asarray(jac), np.asarray(drift)
    taken = jac @ _lstsq(jac, -drift)
    return float(np.max(np.abs(drift + taken))) > _SECOND_ORDER_TOL


def _twist_nullspace(rows, frame):
    """Orthonormal 6 x k basis of the relative twists constraint ``rows`` allow,
    counted in ``frame`` (:meth:`mate_rank.MateFrame.nullspace`).

    The basis is :func:`canonical_basis`: a joint axis is read off it, so it
    must not depend on the machine's SVD.
    """
    return canonical_basis(frame.nullspace(rows)[1])


@dataclass(frozen=True, eq=False)
class _Geometry:
    """The twist analysis of one deduped mate set.

    Attributes
    ----------
    recs : list of dict
        The deduped mate records.
    basis : numpy.ndarray
        Orthonormal 6 x k basis of the relative twists the mates leave free.
    axes : list of tuple
        ``(point, unit direction)`` of every axis entity the mates name.
    flags : frozenset of str
        ``coupling`` and / or ``partial`` (see :func:`_mate_constraints`).
    frame : MateFrame
        Where and at what size the mates were counted
        (:func:`mate_rank.frame_of_forms`).
    """

    recs: list
    basis: np.ndarray
    axes: list
    flags: frozenset
    frame: MateFrame


# Mate sets already analysed, by their content (see _geometry_key).  A pair's
# mate set is read by the tree builder, the loop and rider code and the
# row binding; the analysis is done once.  Bounded, as the editor keeps one
# process for many builds.
_GEOMETRY_CACHE = OrderedDict()
_GEOMETRY_CACHE_SIZE = 1 << 16
# what a mate set's key holds of each mate: everything _mate_constraints and
# _dedup_geo read
_GEOMETRY_FIELDS = ("type", "etypes", "points", "dirs", "radii",
                    ROTATION_LOCKED, LIMIT_MATE, "owners", BODIES)


def _as_dict(m):
    return m if isinstance(m, dict) else m.model_dump()


def _geometry_key(mates):
    """A hashable copy of the parts of ``mates`` the analysis reads."""
    return tuple(_mate_content(m) for m in mates)


def _geometry_rows(recs):
    """(rows, axes, flags, frame) of the deduped mate records ``recs``;
    ``frame`` is the :class:`MateFrame` their rows are counted in."""
    rows, forms, axes, flags = [], [], [], set()
    for m in recs:
        for row, form in _mate_constraints(m, axes, flags)[0]:
            rows.append(row)
            forms.append(form)
    return rows, axes, flags, frame_of_forms(forms)


def _motion_in_basis(basis, jtype, axis, tol=1e-6):
    """Whether the free-motion ``basis`` holds the motion of a joint.

    Parameters
    ----------
    basis : numpy.ndarray
        ``(6, k)`` orthonormal free relative twists (wx, wy, wz, vx, vy, vz).
    jtype : str
        ``revolute``, ``continuous`` or ``prismatic``.
    axis : tuple
        ``(point, direction)``.
    tol : float
        Relative residual below which the motion counts as free.

    Returns
    -------
    bool
    """
    p = np.asarray(axis[0], float)
    d = np.asarray(axis[1], float)
    d = d / np.linalg.norm(d)
    if jtype == "prismatic":
        xi = np.concatenate([np.zeros(3), d])
    else:
        xi = np.concatenate([d, -np.cross(d, p)])
    r = xi - basis @ (basis.T @ xi)
    return float(np.linalg.norm(r)) < tol * float(np.linalg.norm(xi))


def motion_margin(mates):
    """How clearly ``mates`` fix the number of motions they leave.

    Parameters
    ----------
    mates : list of dict
        One mate set's geometry (world frame).

    Returns
    -------
    float
        The smallest singular value of the mates' constraint rows that
        counts as a constraint, over the largest: near 0 when a direction
        is held only nearly (a near-singular set), 0.0 when no row
        constrains.
    """
    # Left on the world-origin rows and linalg.rank_tol: the bound the tree
    # builder reads it against (tree._MERGE_FIXED_MARGIN) was set on this
    # ratio, and reading it in the mechanism's frame changes joints that no
    # record noise decides.
    rows, _axes, _flags, _frame = _geometry_rows(
        _dedup_geo([_as_dict(m) for m in mates]))
    if not rows:
        return 0.0
    s = _svd(np.asarray(rows, float), compute_uv=False)
    tol = rank_tol(s)
    kept = s[s > tol]
    return float(kept[-1] / s[0]) if len(kept) else 0.0


def _geometry(mates):
    """The twist analysis of ``mates``, or None when no mate constrains.

    Parameters
    ----------
    mates : list of dict
        One pair's mate geometry (world frame).

    Returns
    -------
    _Geometry or None
        None when no mate has geometry the classifier models.
    """
    mates = [_as_dict(m) for m in mates]
    key = _geometry_key(mates)
    if key in _GEOMETRY_CACHE:
        _GEOMETRY_CACHE.move_to_end(key)
        return _GEOMETRY_CACHE[key]
    recs = _dedup_geo(mates)
    rows, axes, flags, frame = _geometry_rows(recs)
    geo = None
    if rows:
        basis = _twist_nullspace(rows, frame)
        if basis.shape[1] == 1 and _leaves_at_second_order(recs, basis[:, 0]):
            basis = basis[:, :0]
        geo = _Geometry(recs, basis, axes, frozenset(flags), frame)
    _GEOMETRY_CACHE[key] = geo
    if len(_GEOMETRY_CACHE) > _GEOMETRY_CACHE_SIZE:
        _GEOMETRY_CACHE.popitem(last=False)
    return geo


def mate_motion_basis(mates):
    """The relative motions a pair's mates leave free, or None.

    Parameters
    ----------
    mates : list of MateGeo or dict
        One edge's mate geometry (world frame).

    Returns
    -------
    numpy.ndarray | None
        Orthonormal 6 x k basis of the free relative twists (rows wx, wy, wz,
        vx, vy, vz; ``k`` = free DOF), or None when no mate has geometry the
        classifier models.
    """
    geo = _geometry(mates)
    return None if geo is None else geo.basis.copy()


class LinelessAxis(tuple):
    """``(point, direction)`` of a motion that has a direction but no line.

    A slide between plane mates moves along ``direction`` anywhere: the
    point is only a reference (where its frame sits), not a line the part
    rides on.  Readers that compare lines ask :func:`axis_has_line`."""

    __slots__ = ()

    def __new__(cls, point, direction):
        return super().__new__(cls, (point, direction))

    def __getnewargs__(self):
        return tuple(self)                    # copy / pickle keep the kind


def axis_has_line(axis):
    """Whether ``axis`` (point, direction) names a line in space.

    False for None and for a :class:`LinelessAxis`: two such axes with the
    same direction are never "the same line"."""
    return axis is not None and not isinstance(axis, LinelessAxis)


def _unmodelled_names(flags):
    """The mates the constraint table did not model, from a geometry's
    flags: ``["DISTANCE line-plane", ...]``, sorted."""
    return sorted(f[len(_UNMODELLED):] for f in flags
                  if f.startswith(_UNMODELLED))


def _classify_geometry(geo, strict=False, min_radius=None):
    """(jtype, axis, note) of one analysed mate set (see classify_edge_geo)."""
    recs, N, axes, flags = geo.recs, geo.basis, geo.axes, geo.flags
    k = N.shape[1]
    extra = "; has coupling mate (mimic candidate)" if "coupling" in flags \
        else ""
    extra += "; some mates unmodelled" if "partial" in flags else ""

    if k == 0:
        return "fixed", None, "geo: fully constrained" + extra

    # is rotation about one of the CAD axes still free?
    for p, d in _cluster_axes(axes):
        xi = np.concatenate([d, -np.cross(d, p)])
        r = xi - N @ (N.T @ xi)
        if np.linalg.norm(r) < 1e-6 * np.linalg.norm(xi):
            if strict:
                rmax = _max_concentric_radius(recs)
                if rmax is not None and clearly_below(
                        rmax, strict_min_radius(min_radius)):
                    return "fixed", None, \
                        (f"geo: free axis but r={rmax*1000:.1f}mm "
                         f"= fastener, not bearing -> fixed" + extra)
            note = f"geo: free rotation about mate axis ({k} DOF)" + extra
            return "revolute", (p.copy(), d.copy()), note
    if k == 1:
        w, v = N[:3, 0], N[3:, 0]
        if geo.frame.slides_only(N[:, 0]):
            vn = v / np.linalg.norm(v)
            # axial slide along a bolt/boss (concentric) axis is just an
            # unmodelled face contact, not an intended prismatic joint
            if any(abs(float(vn @ d)) > 0.999 for _, d in axes):
                return "fixed", None, \
                    "geo: only axial slide along a fastener axis" + extra
            p0 = recs[0]["points"][0] if recs[0]["points"] else [0, 0, 0]
            return "prismatic", LinelessAxis(np.array(p0, float), vn), \
                "geo: 1 DOF pure translation" + extra
        pitch = float(w @ v) / float(w @ w)
        if abs(pitch) < 1e-6:
            p0 = np.cross(w, v) / float(w @ w)
            return "revolute", (p0, w / np.linalg.norm(w)), \
                "geo: 1 DOF rotation (derived axis)" + extra
        return "fixed", None, "geo: screw-like 1 DOF -> fixed" + extra
    if len(axes) and k >= 2:
        return "fixed", None, \
            f"geo: rotation blocked, under-constrained ({k} DOF)" + extra
    return "fixed", None, \
        f"geo: under-constrained ({k} DOF) -> fixed; verify" + extra


def classify_edge_geo(mates, strict=False, min_radius=None):
    """(jtype, axis, note) from full mate geometry; None -> caller falls back.

    Builds the twist constraint matrix from the deduped mates and inspects
    its nullspace: 0 DOF -> fixed; free rotation about a concentric axis ->
    revolute about it; a single pure translation -> prismatic; anything
    else stays fixed with an explanatory note.

    ``strict`` (used for SUB-ASSEMBLY internals): a free rotation whose
    concentric radius is below ~3 mm is a screw or pin hole, not a bearing
    -- inside sub-assemblies these are almost always fasteners, so they
    classify fixed instead of revolute."""
    geo = _geometry(mates)
    if geo is None:
        return None                            # nothing usable -- legacy path
    return _classify_geometry(geo, strict, min_radius)


def classify_edge_auto(rec):
    """(jtype, axis, note): geometric when the graph has it, else legacy.

    The joint of :func:`mate_relation`; see :attr:`MateRelation.joint`."""
    return mate_relation(rec).joint


# The note of the joint the build gives a pair it welds as a fastener.
_FASTENER_WELDED = "fastener welded fixed"


# Keys the tree builder writes on the edges between one pair of rigid groups
# whose mates it read as one relation (see model._merge_group_edges): the
# edge that carries the joint holds it under MERGED_JOINT, the others name
# that edge under MERGED_INTO.
MERGED_JOINT = "merged_joint"
MERGED_INTO = "merged_into"


def _auto_joint(rec):
    """(jtype, axis, note) the build infers for one edge record."""
    stated = _stated_joint(rec)
    if stated is not None:
        return stated
    mates = rec.get("mates")
    if mates:
        try:
            geo = _geometry(mates)
            out = None if geo is None else _classify_geometry(
                geo, strict=rec.get("strict", False),
                min_radius=rec.get("strict_min_radius"))
            if out is not None and out[0] == "fixed" \
                    and "fastener, not bearing" in (out[2] or ""):
                why = _small_boss_bearing(rec, geo)
                if why:
                    jt, ax, note = _classify_geometry(geo, strict=False)
                    if jt != "fixed":
                        return jt, ax, f"{note}; small boss, but {why}"
            if geo is not None:
                for what in _unmodelled_names(geo.flags):
                    _report.note("cad", f"mate {what} is not modelled; it "
                                 "adds no constraint", once=True)
            if out is not None:
                return out
        except Exception as e:
            # the mate-type heuristic below still gives the pair a joint, and
            # the build report names the failure next to it
            _report.note("inferred", f"geometric classify failed ({e!r}); "
                  f"using mate-type heuristic")
    jt, ax = classify_edge(rec.get("types", []), rec.get("axis"))
    return jt, ax, None


def _stated_joint(rec):
    """(jtype, axis, note) a record's own statement gives, or None.

    A ``force_fixed`` or declared row, a merge the tree builder wrote, a
    limit mate, a CAD reference axis or a welded fastener: each decides the
    pair whatever its mates leave.  None when the mates alone decide.
    """
    if rec.get("force_fixed"):
        return "fixed", None, rec.get("declared_note") or "config: force_fixed"
    into = rec.get(MERGED_INTO)
    if into:
        return "fixed", None, (
            f"merged: its mates are part of the joint between the same two "
            f"rigid groups, carried by {' -- '.join(into)}")
    if rec.get(MERGED_JOINT):
        return rec[MERGED_JOINT]
    lj = rec.get("limit_joint")
    if lj:                  # declared joint, or SolidWorks LimitDistance/Angle
        return lj["type"], lj["axis"], \
            lj.get("note") or "limit mate (SolidWorks slider/hinge)"
    ra = rec.get("reference_axis")
    if ra:
        # a reference axis the DESIGNER drew across this pair: the mates are
        # whatever they are, but the author has said where the joint is.  Wins
        # over the fastener heuristic -- an axis drawn through a shoulder bolt
        # means it turns.
        return "revolute", ra["axis"], \
            f"reference axis {ra['name']!r} drawn in CAD"
    if rec.get("fastener"):
        return "fixed", None, _FASTENER_WELDED
    return None


def _small_boss_bearing(rec, geo):
    """Why a free axis under the fastener radius cut-off is a bearing, or None.

    The cut-off reads a small boss inside a sub-assembly as a screw.  A hobby
    servo's horn turns on one (an STS3215's is 2.4 mm), so it is overruled
    when either

    - a placed instance shows the pair turned about the axis
      (``rec["turns_in_cad"]``), or
    - neither part is a fastener (``rec["hardware_free"]``) and the pair's own
      mates leave exactly one free motion -- the turn about the axis.  A screw
      is concentric + coincident too, which is why fasteners are excluded.

    Parameters
    ----------
    rec : dict
        Sub-assembly edge record.
    geo : _Geometry
        The twist analysis of its mates.

    Returns
    -------
    str or None
        A short reason for the joint note, or None to keep the weld.
    """
    if rec.get("turns_in_cad"):
        return "turned in CAD"
    if rec.get("hardware_free"):
        if geo.basis.shape[1] == 1:
            return "no fastener and its mates leave one free turn"
    return None


def _edge_is_weak(jt_ax_note, rec):
    """True for edges that should be a LAST RESORT as tree parents.

    Inter-part alignment leftovers (under-constrained DISTANCE pairs, the
    axial slide of an unmodelled face contact) and pure coupling mates
    (:func:`holds_no_pair`) describe a relationship, not an attachment -- routing
    the spanning tree through one of them parents a link to the wrong side
    (e.g. vial_pick's right fingertip ended up under the LEFT fingertip via
    their alignment mate instead of under its own bolted finger)."""
    note = jt_ax_note[2]
    if note and ("under-constrained" in note or "only axial slide" in note
                 or "screw-like" in note):
        return True
    return holds_no_pair(rec)


def _concentric_axis_of(rec):
    """(point, unit dir) of an edge's concentric/cylinder axis, or None.

    A concentric mate whose rotation is locked (:data:`ROTATION_LOCKED`)
    gives the axis only when no other concentric or hinge mate of the edge
    does: a locked mate is often a second, offset pin, and a limit-angle
    joint must turn on the hinge.
    """
    try:
        recs = _dedup_geo(rec.get("mates") or [])
    except Exception as e:
        _report.note("cad", f"mates could not be read ({e!r}); its concentric axis is not used")
        return None
    locked = None
    for m in recs:
        axis = mate_axis_line(m)
        if axis is not None:
            if m.get(ROTATION_LOCKED):
                locked = locked or axis
                continue
            return axis
    return locked


# ---------------------------------------------------------------------------
# The relation of one mate pair.
# ---------------------------------------------------------------------------

# Mates that align directions but pin no position, so they cannot carry a part
# (a PARALLEL between a servo case and the bracket on its horn is CAD
# authoring, not a bond).
_ORIENTATION_ONLY_MATES = {"PARALLEL", "PERPENDICULAR", "ANGLE"}

# How far (metres) a concentric mate may sit off a joint axis and still be that
# joint's bearing rather than a bolt circle around it.
_BEARING_RADIAL_TOL = 0.003

# What the mates alone leave free between the two parts (MateRelation.dof).
RIGID = "rigid"          # nothing: the mates fix the pair
TURNING = "turning"      # one turn about a line
SLIDING = "sliding"      # one slide along a direction
LOOSE = "loose"          # more than one motion, or one screw motion
UNKNOWN = "unknown"      # no mate geometry the analysis models


def _dof_class(basis):
    """The :data:`RIGID` ... :data:`UNKNOWN` class of a free-motion basis."""
    if basis is None:
        return UNKNOWN
    k = basis.shape[1]
    if k == 0:
        return RIGID
    if k > 1:
        return LOOSE
    w, v = basis[:3, 0], basis[3:, 0]
    if np.linalg.norm(w) < 1e-9:
        return SLIDING
    return TURNING if abs(float(w @ v) / float(w @ w)) < 1e-6 else LOOSE


def _bearing_lines(mates):
    """The concentric mates' lines a bearing test reads, or None.

    Parameters
    ----------
    mates : list of dict
        One pair's mate geometry, as recorded (not deduped).

    Returns
    -------
    tuple or None
        ``((point, unit direction), ...)`` of every CONCENTRIC mate, in mate
        order; None when one of them has no usable line.
    """
    out = []
    for m in mates:
        if m.get("type") != "CONCENTRIC":
            continue
        line = mate_axis_line(m)
        if line is None:
            return None
        out.append(line)
    return tuple(out)


@dataclass(frozen=True, eq=False)
class MateRelation:
    """How the two parts of one mate pair can move relative to each other.

    Built by :func:`mate_relation` from an adjacency record.  Two readings
    are kept apart:

    - :attr:`joint` is the joint the build infers for the pair.  It
      applies the record's own rules on top of the mates: a declared or
      limit-mate joint, a CAD reference axis, a welded fastener, and inside
      a sub-assembly the fastener radius cut-off.
    - :attr:`dof` and :attr:`basis` are what the mates alone leave free.

    Everything is read from the record when first asked for, and from one
    twist analysis of its mates (shared by every record with the same
    mates).

    Attributes
    ----------
    rec : dict
        The adjacency record the relation reads.
    geometry : _Geometry or None
        The twist analysis of its mates; None when no mate has geometry the
        analysis models, or the mates could not be read.
    """

    rec: dict = field(repr=False)
    geometry: _Geometry | None = field(repr=False)

    @cached_property
    def joint(self):
        """``(jtype, axis, note)``: the joint the build infers for the pair.

        ``axis`` is ``(point, unit direction)`` in the record's frame, or
        None.
        """
        return _auto_joint(self.rec)

    @property
    def jtype(self):
        """The inferred joint type (``fixed``, ``revolute``, ...)."""
        return self.joint[0]

    @property
    def movable(self):
        """Whether the inferred joint moves."""
        return is_single_dof(self.joint[0])

    @property
    def welded_fastener(self):
        """Whether the build welds the pair as a fastener.

        False when a declared or limit-mate joint, a CAD reference axis or
        ``force_fixed`` decides the pair, even across a fastener.
        """
        return self.joint[2] == _FASTENER_WELDED

    @cached_property
    def fixed_for_want_of_mates(self):
        """Whether the pair is fixed only because its mates do not say more.

        True when no statement of the record decides the pair (see
        :func:`_stated_joint`) and its mates leave more than one motion with
        no free turn about a mate axis, so the classifier welds it for want
        of a single motion.  Any other fixed reading (no motion left, a
        fastener or a screw, a lock mate -- also one whose geometry the
        record lacks, as a rigid sub-assembly's tie --, a declared row) is a
        decision.
        """
        if _stated_joint(self.rec) is not None or self.geometry is None \
                or "LOCK" in (self.rec.get("types") or []) \
                or self.geometry.basis.shape[1] < 2:
            return False
        return _classify_geometry(self.geometry)[0] == "fixed"

    @cached_property
    def basis(self):
        """Orthonormal 6 x k basis of the free relative twists, or None.

        Rows wx, wy, wz, vx, vy, vz; ``k`` is the number of free motions.
        """
        return None if self.geometry is None else self.geometry.basis.copy()

    @cached_property
    def dof(self):
        """What the mates alone leave free: :data:`RIGID`, :data:`TURNING`,
        :data:`SLIDING`, :data:`LOOSE` or :data:`UNKNOWN`."""
        return _dof_class(None if self.geometry is None
                          else self.geometry.basis)

    @cached_property
    def free_axis(self):
        """The axis the mates leave free, without the fastener cut-off.

        ``(point, unit direction)`` or None.  The axis a configured movable
        row reads when the record has no concentric axis of its own.
        """
        if self.geometry is None:
            return None
        try:
            return _classify_geometry(self.geometry)[1]
        except Exception as e:
            _report.note("cad", f"mates could not be read ({e!r}); no free axis is read from them")
            return None

    @property
    def mate_axis(self):
        """The record's concentric axis, else :attr:`free_axis`, else the
        line of a concentric mate with Lock rotation (which leaves no turn
        free, but is still where a configured joint turns)."""
        axis = self.rec.get("axis")
        if axis is not None:
            return axis
        axis = self.free_axis
        if axis is None and any(_as_dict(m).get(ROTATION_LOCKED)
                                for m in self.rec.get("mates") or ()):
            axis = self.concentric_axis
        return axis

    @property
    def declared_axis(self):
        """A limit mate, a declared joint or a CAD reference axis gives the
        pair its axis."""
        return bool(self.rec.get("limit_joint")
                    or self.rec.get("reference_axis"))

    @property
    def has_axis(self):
        """Whether a movable joint across the pair has an axis to use.

        The sources a configured row reads its axis from: a limit or
        declared joint, a CAD reference axis, the concentric mate axis, or
        the axis the mate geometry leaves free.
        """
        return self.declared_axis or self.mate_axis is not None

    @cached_property
    def turn_line(self):
        """The line the pair turns about, or None.

        The one answer for a hinge whose mates (not a limit mate's record)
        give its line: the single line the mates leave free to turn about,
        whatever mates leave it (a Concentric, a Hinge, an axis-axis or
        edge-edge Coincident, or several together); else, when the mates
        leave no such turn, the line of the first concentric or hinge mate
        (:attr:`concentric_axis`, also one with Lock rotation).

        ``(point, unit direction)`` in the record's frame.
        """
        if self.geometry is not None:
            try:
                jtype, axis, _note = _classify_geometry(self.geometry)
            except (ValueError, np.linalg.LinAlgError) as e:
                raise ValueError(f"mates could not be read: {e!r}") from e
            if jtype == "revolute":
                return axis
        return self.concentric_axis

    @cached_property
    def concentric_axis(self):
        """The first concentric (or hinge) mate's line, deduped, or None."""
        return _concentric_axis_of(self.rec)

    @cached_property
    def positional(self):
        """Some mate pins a position, so the pair can carry a part.

        False when every mate only aligns directions or couples motions
        (or there is none).
        """
        return any(t not in _ORIENTATION_ONLY_MATES
                   and t not in _COUPLING_MATES
                   for t in self.rec.get("types") or [])

    def turns_about(self, line):
        """Whether the mates leave the turn about ``line`` free.

        Parameters
        ----------
        line : tuple
            ``(point, direction)`` in the record's frame.

        Returns
        -------
        bool or None
            None when the mates have no geometry the analysis models and
            are not all mirror couplings the turn keeps
            (:func:`_couplings_leave_turn`).
        """
        p = np.asarray(line[0], float)
        d = np.asarray(line[1], float)
        d = d / np.linalg.norm(d)
        if self.geometry is None:
            return _couplings_leave_turn(self.rec, (p, d)) or None
        xi = np.concatenate([d, -np.cross(d, p)])
        N = self.geometry.basis
        r = xi - N @ (N.T @ xi)
        return bool(np.linalg.norm(r) < 1e-6 * np.linalg.norm(xi))

    def locks_turn(self):
        """Whether the mates lock the turn about the pair's concentric line.

        A pulley keyed to its shaft (a keyway or D-cut face held parallel or
        coincident) has its bore on the shaft's axis like a bearing, but
        its mates leave it no turn about that axis.

        Returns
        -------
        bool
            True when some concentric mate's line is not free to turn
            about; False without concentric mates or mate geometry.
        """
        conc = _bearing_lines(self.rec.get("mates") or [])
        return bool(conc) and any(self.turns_about(line) is False
                                  for line in conc)

    def is_bearing_of(self, axes, radial_tol=_BEARING_RADIAL_TOL):
        """Does the pair touch only through a configured joint's bearing?

        A bracket bolted to a servo horn often also sits on the boss of the
        servo case on the far side.  That on-axis concentric is the joint
        itself, not a bond, so the bracket must not be read as riding the
        case through it.

        Parameters
        ----------
        axes : JointAxes or list of tuple
            ``(point, direction)`` of every configured revolute joint; a
            caller asking for many pairs passes them once as
            :class:`JointAxes`.
        radial_tol : float
            Maximum distance (metres) of a bearing's concentric from the
            axis.

        Returns
        -------
        bool
            True when the pair has concentric mates and every one of them is
            coaxial with one configured joint axis.  See
            :meth:`locks_turn` for a pair keyed on the axis.
        """
        conc = _bearing_lines(self.rec.get("mates") or [])
        if not conc:
            return False
        if not isinstance(axes, JointAxes):
            axes = JointAxes(axes)
        return axes.hold_all(conc, radial_tol)


class JointAxes:
    """The configured joints' axes, as arrays, for the bearing test of
    :meth:`MateRelation.is_bearing_of` on many pairs.

    Parameters
    ----------
    axes : iterable of tuple
        ``(point, direction)`` of every configured revolute joint.
    """

    def __init__(self, axes):
        axes = list(axes)
        self.points = np.array([np.asarray(pt, float) for pt, _d in axes],
                               float).reshape(-1, 3)
        self.dirs = np.array([np.asarray(d, float) / np.linalg.norm(d)
                              for _pt, d in axes], float).reshape(-1, 3)

    def hold_all(self, lines, radial_tol):
        """Whether one axis has every line of ``lines`` on it.

        Parameters
        ----------
        lines : sequence of tuple
            ``(point, unit direction)`` of a pair's concentric mates.
        radial_tol : float
            Maximum distance (metres) of a line's point from the axis.

        Returns
        -------
        bool
            A line is off an axis when its direction is not within 0.999
            of the axis' (either sense) or its point lies clearly farther
            than ``radial_tol`` from it (:func:`~.ties.clearly_below`).
        """
        on_axis = np.ones(len(self.dirs), bool)
        for q, e in lines:
            off = q - self.points
            along = (off * self.dirs).sum(axis=1)
            radial = np.sqrt(((off - along[:, None] * self.dirs) ** 2)
                             .sum(axis=1))
            off_axis = ((np.abs((self.dirs * e).sum(axis=1)) < 0.999)
                        | clearly_below(radial_tol, radial))
            on_axis &= ~off_axis
        return bool(on_axis.any())


def mate_relation(rec):
    """The :class:`MateRelation` of one adjacency record.

    Parameters
    ----------
    rec : dict
        Adjacency record: ``types``, ``axis``, ``mates`` (world frame) and
        the build's flags (``strict``, ``fastener``, ``limit_joint`` ...).

    Returns
    -------
    MateRelation
    """
    mates = rec.get("mates")
    geometry = None
    if mates:
        try:
            geometry = _geometry(mates)
        except Exception as e:
            _report.note("cad", f"mates could not be read ({e!r}); their geometry is not used")
            geometry = None
    return MateRelation(rec=rec, geometry=geometry)
