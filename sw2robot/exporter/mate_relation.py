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

import numpy as np

from . import report as _report
from .joint_types import is_single_dof
from .linalg import svd as _svd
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
        ``(type, rotation_locked, entities)``; one entity is its kind,
        point, direction and radius together, so two different mates whose
        entities only share points and directions stay apart.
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
    return (m["type"], bool(m.get(ROTATION_LOCKED)), ents)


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
    """[(etype, point, dir|None), ...] with unit dirs, None when degenerate."""
    out = []
    for i, p in enumerate(m["points"]):
        et = m["etypes"][i] if i < len(m["etypes"]) else None
        d = np.asarray(m["dirs"][i], float) if i < len(m["dirs"]) else None
        if d is not None and np.linalg.norm(d) < 1e-9:
            d = None
        out.append((et, np.asarray(p, float), d))
    return out


def _axis_entity(ents):
    """First entity with a usable direction (axis or normal), with its index:
    ``(i, etype, point, dir)``."""
    for i, (et, p, d) in enumerate(ents):
        if d is not None:
            return i, et, p, d
    return None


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
    t = m["type"]
    ents = _mate_entities(m)
    if t in _COUPLING_MATES:
        flags.add("coupling")
        return [], None
    if t == "LOCK":
        eye = np.eye(3)
        return [_con_rot(eye[i], eye[(i + 1) % 3]) for i in range(3)] + \
               [_con_trans(e, np.zeros(3)) for e in eye], None

    ax = _axis_entity(ents)
    if ax is None:
        flags.add("partial")
        return [], None
    i_ax, _, p, d = ax

    if t in ("CONCENTRIC", "HINGE"):
        axes_out.append((p, d))
        u1, u2 = _perp_basis(d)
        rows = [_con_trans(u1, p), _con_trans(u2, p),
                _con_rot(u1, d), _con_rot(u2, d)]
        if t == "HINGE":                      # hinge also blocks axial slide
            rows.append(_con_trans(d, p))
        if m.get(ROTATION_LOCKED):
            # Lock rotation: no turn about the axis; the slide along it is
            # left to the other mates, as in SolidWorks
            rows.append(_con_dirs(d, u2, u1))
        return rows, i_ax

    if t == "PARALLEL":
        u1, u2 = _perp_basis(d)
        return [_con_rot(u1, d), _con_rot(u2, d)], i_ax

    if t in ("PERPENDICULAR", "ANGLE"):
        dirs = [dd for _, _, dd in ents if dd is not None]
        if len(dirs) >= 2:
            w = np.cross(dirs[0], dirs[1])
            n = np.linalg.norm(w)
            if n > 1e-9:
                return [_con_dirs(w / n, dirs[0], dirs[1])], i_ax
        flags.add("partial")
        return [], None

    if t in ("COINCIDENT", "DISTANCE", "WIDTH", "SYMMETRIC", "TANGENT"):
        etypes = [et for et, _, _ in ents]
        planes = [(i, pp, dd) for i, (et, pp, dd) in enumerate(ents)
                  if et == _ET_PLANE and dd is not None]
        lines = [(i, pp, dd) for i, (et, pp, dd) in enumerate(ents)
                 if et in (_ET_LINE, _ET_CYL, _ET_CIRCLE) and dd is not None]
        points = [(i, pp) for i, (et, pp, _) in enumerate(ents)
                  if et in (_ET_POINT, None)]
        if len(planes) >= 1 and not lines and (_ET_POINT not in etypes):
            i_pl, pp, n = planes[0]
            if t == "TANGENT":
                # a curved face on a plane: it only cannot leave the plane;
                # a ball on a plate still rolls about any axis, so no
                # rotation row.  Alone, the one row depends on where it
                # acts: on the line through the contact along n.  A
                # sphere's recorded point is its centre, on that line.  Any
                # other face's recorded point (a cone's, a general
                # surface's) need not be, and the record does not give the
                # contact, so the row stays at the plane's reference point.
                at = next((q for et, q, _ in ents if et == _ET_SPHERE), pp)
                return [_con_trans(n, at)], i_pl
            # a plane on a plane: the two rotation rows keep the normal, so
            # the translation row may act at any point of the plane -- the
            # reference point will do
            u1, u2 = _perp_basis(n)
            return [_con_trans(n, pp), _con_rot(u1, n), _con_rot(u2, n)], i_pl
        if planes and lines:                  # line constrained into a plane
            i_pl, _, n = planes[0]
            _, lp, ld = lines[0]
            w = np.cross(ld, n)
            rows = [_con_trans(n, lp)]
            if np.linalg.norm(w) > 1e-9:
                rows.append(_con_dirs(w / np.linalg.norm(w), n, ld))
            return rows, i_pl
        if planes and _ET_POINT in etypes:    # point held on a plane
            # the one row acts at the point (two points kept symmetric:
            # their midpoint): no rotation row goes with it, so it depends
            # on where it acts, and the plane's reference point is anywhere
            # on the plane
            i_pl, _, n = planes[0]
            pt = np.mean([q for et, q, _ in ents if et == _ET_POINT], axis=0)
            return [_con_trans(n, pt)], i_pl
        if len(lines) >= 2 and t == "COINCIDENT":   # edge-on-edge = axis
            i_ln, lp, ld = lines[0]
            axes_out.append((lp, ld))
            u1, u2 = _perp_basis(ld)
            return [_con_trans(u1, lp), _con_trans(u2, lp),
                    _con_rot(u1, ld), _con_rot(u2, ld)], i_ln
        if len(points) >= 2 and t == "COINCIDENT":  # point-on-point
            i_pt, pp = points[0]
            return [_con_trans(e, pp) for e in np.eye(3)], i_pt
        # unknown entity combination: fall back to plane-like if any dir
        if t != "TANGENT":
            u1, u2 = _perp_basis(d)
            return [_con_trans(d, p), _con_rot(u1, d), _con_rot(u2, d)], i_ax
        flags.add("partial")
        return [], None

    flags.add("partial")                      # unmodelled mate type
    return [], None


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
    for m in _dedup_geo([_as_dict(m) for m in mates or ()]):
        flags = set()
        rows, _ = _mate_constraints(m, [], flags)
        if not rows and flags & {"coupling", "partial"}:
            out.append(str(m["type"]))
    return sorted(out)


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
# turned, is exempt without it (see _small_boss_bearing).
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
    taken = jac @ np.linalg.lstsq(jac, -drift, rcond=None)[0]
    return float(np.max(np.abs(drift + taken))) > _SECOND_ORDER_TOL


def _twist_nullspace(rows):
    """Orthonormal 6 x k basis of the relative twists constraint ``rows`` allow.

    The basis is :func:`canonical_basis`: a joint axis is read off it, so it
    must not depend on the machine's SVD.
    """
    A = np.asarray(rows, float)
    _, s, vt = _svd(A)
    tol = max(s[0] * 1e-8, 1e-12) if len(s) else 1e-12
    rank = int((s > tol).sum())
    return canonical_basis(vt[rank:].T)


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
    """

    recs: list
    basis: np.ndarray
    axes: list
    flags: frozenset


# Mate sets already analysed, by their content (see _geometry_key).  A pair's
# mate set is read by the tree builder, the loop and rider code and the
# row binding; the analysis is done once.  Bounded, as the editor keeps one
# process for many builds.
_GEOMETRY_CACHE = OrderedDict()
_GEOMETRY_CACHE_SIZE = 1 << 16
# what a mate set's key holds of each mate: everything _mate_constraints and
# _dedup_geo read
_GEOMETRY_FIELDS = ("type", "etypes", "points", "dirs", "radii",
                    ROTATION_LOCKED)


def _as_dict(m):
    return m if isinstance(m, dict) else m.model_dump()


def _geometry_key(mates):
    """A hashable copy of the parts of ``mates`` the analysis reads."""
    return tuple(_mate_content(m) for m in mates)


def _geometry_rows(recs):
    """(rows, axes, flags) of the deduped mate records ``recs``."""
    rows, axes, flags = [], [], set()
    for m in recs:
        rows.extend(_mate_rows(m, axes, flags))
    return rows, axes, flags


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
    rows, _axes, _flags = _geometry_rows(_dedup_geo([_as_dict(m)
                                                      for m in mates]))
    if not rows:
        return 0.0
    s = _svd(np.asarray(rows, float), compute_uv=False)
    tol = max(s[0] * 1e-8, 1e-12)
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
    rows, axes, flags = _geometry_rows(recs)
    geo = None
    if rows:
        basis = _twist_nullspace(rows)
        if basis.shape[1] == 1 and _leaves_at_second_order(recs, basis[:, 0]):
            basis = basis[:, :0]
        geo = _Geometry(recs, basis, axes, frozenset(flags))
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
                if rmax is not None and rmax < strict_min_radius(min_radius):
                    return "fixed", None, \
                        (f"geo: free axis but r={rmax*1000:.1f}mm "
                         f"= fastener, not bearing -> fixed" + extra)
            note = f"geo: free rotation about mate axis ({k} DOF)" + extra
            return "revolute", (p.copy(), d.copy()), note
    if k == 1:
        w, v = N[:3, 0], N[3:, 0]
        if np.linalg.norm(w) < 1e-9:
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


def _edge_is_weak(jt_ax_note, types):
    """True for edges that should be a LAST RESORT as tree parents.

    Inter-part alignment leftovers (under-constrained DISTANCE pairs, the
    axial slide of an unmodelled face contact) and pure coupling mates
    (RACKPINION/GEAR) describe a relationship, not an attachment -- routing
    the spanning tree through one of them parents a link to the wrong side
    (e.g. vial_pick's right fingertip ended up under the LEFT fingertip via
    their alignment mate instead of under its own bolted finger)."""
    note = jt_ax_note[2]
    if note and ("under-constrained" in note or "only axial slide" in note
                 or "screw-like" in note):
        return True
    if types and all(t in _COUPLING_MATES for t in types):
        return True
    return False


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
        if m.get("type") in ("CONCENTRIC", "HINGE"):
            pts, dirs = m.get("points") or [], m.get("dirs") or []
            if pts and dirs:
                d = np.asarray(dirs[0], float)
                n = float(np.linalg.norm(d))
                if n > 1e-9:
                    axis = np.asarray(pts[0], float), d / n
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
        pts, dirs = m.get("points") or [], m.get("dirs") or []
        if not (pts and dirs) or np.linalg.norm(dirs[0]) < 1e-9:
            return None
        out.append((np.asarray(pts[0], float),
                    np.asarray(dirs[0], float) / np.linalg.norm(dirs[0])))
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
            None when the mates have no geometry the analysis models.
        """
        if self.geometry is None:
            return None
        p = np.asarray(line[0], float)
        d = np.asarray(line[1], float)
        d = d / np.linalg.norm(d)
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
            of the axis' (either sense) or its point lies farther than
            ``radial_tol`` from it.
        """
        on_axis = np.ones(len(self.dirs), bool)
        for q, e in lines:
            off = q - self.points
            along = (off * self.dirs).sum(axis=1)
            radial = np.sqrt(((off - along[:, None] * self.dirs) ** 2)
                             .sum(axis=1))
            off_axis = ((np.abs((self.dirs * e).sum(axis=1)) < 0.999)
                        | (radial > radial_tol))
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
