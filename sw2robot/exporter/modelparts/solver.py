"""The mate solver: lock probe, twist / motion span, the global solve and
the demotions it makes.
"""

from __future__ import annotations

import itertools

import networkx as nx
import numpy as np
from skrobot.coordinates.math import rotation_matrix

from .. import report as _report
from ..joint_types import (
    is_rotary,
    is_single_dof,
    placeholder_origin,
    placeholder_range,
)
from ..linalg import lstsq as _lstsq
from ..linalg import svd as _svd
from ..mate_rank import MateFrame, frame_of_forms
from ..mate_relation import (
    _COUPLING_MATES,
    BODIES,
    JointAxes,
    _dedup_geo,
    _edge_is_weak,
    _mate_constraints,
    _mate_content,
    _owning_end,
    _stated_joint,
    axis_has_line,
    canonical_basis,
    holds_no_pair,
    mate_form_ends,
    mate_relation,
    mirror_constraints,
    shared_by_three,
)
from ..name_index import NameIndex
from ..state import edge_ends
from ..sw2urdf_import._common import _axis_line
from .com_parts import _AXIS_ENTITY_TYPES
from .limits import _axis_translation_is_free
from .records import _SYNTHETIC_LOCK, _cad_lock
from .ties import sort_tied

# A pair the linearised assembly cannot move may still move: at a stationary
# pose of a closed loop (a slider-crank with its crank square to the slide, a
# four-bar with its crank along the frame) its relative motion is second
# order.  _lock_moves_beyond_first_order steps the assembly a finite amount
# along each first-order motion, puts the mates back together, and looks.
# The step: the largest turn of any part (rad), or its largest shift as a
# fraction of the mechanism's size.
_LOCK_PROBE_STEP = 0.05
# A pair that turned or shifted (same units) more than this times step**2
# moves; one that moved less than _LOCK_PROBE_STILL under every step is locked.
# In between, the probe cannot tell.
_LOCK_PROBE_MOVES = 1e-2
_LOCK_PROBE_STILL = 1e-7
# Largest mate residual (rad, or fraction of the size) of a re-solved pose,
# and the Gauss-Newton iterations allowed to reach it.
_LOCK_PROBE_RESIDUAL = 1e-10
_LOCK_PROBE_ITERS = 30
# A pose below _LOCK_PROBE_RESIDUAL has arrived when the next Gauss-Newton
# update is below _LOCK_PROBE_ARRIVED; short of that the iteration goes on
# for at most _LOCK_PROBE_SETTLE_ITERS updates while each lowers the
# residual to less than _LOCK_PROBE_SHRINK of what it was.  What the next
# update still moves a pair, times _LOCK_PROBE_REST, is how far the pair may
# yet be from the pose.  Where the mates hold the pose at second order (a
# closed loop at a stationary pose) the residual goes as the square of the
# distance, so an update that passes _LOCK_PROBE_SHRINK closes in by
# rho = sqrt(_LOCK_PROBE_SHRINK) at worst, and the updates still to come add
# up to the next one times 1 / (1 - rho).  Fewer, and a locked pair still on
# its way reads as moved by what is left, which a reduced step then scales
# up as 1 / scale**2.  Where an update no longer lowers the residual the pose
# is as close as the arithmetic gets: about sqrt(eps) for a root the mates
# hold at second order, whatever the step (_LOCK_PROBE_RESOLUTION).
_LOCK_PROBE_ARRIVED = 1e-9
_LOCK_PROBE_SETTLE_ITERS = 30
_LOCK_PROBE_SHRINK = 0.5
_LOCK_PROBE_REST = 1.0 / (1.0 - np.sqrt(_LOCK_PROBE_SHRINK))
# How far (same units as _LOCK_PROBE_STEP) a settled pose may leave a pair
# the mates lock at second order: residuals at the arithmetic's eps put the
# parts about sqrt(eps) (1.5e-8) off, measured at 3e-8 on a folded linkage.
# It does not shrink with the step, so a pair is still when what a step moved
# it beyond this is under _LOCK_PROBE_STILL times the step**2; otherwise a
# locked pair would read as "cannot tell" at the reduced steps only, and
# whether a build needs them hangs on the last bits of the record.  A pair
# moving at second order by _LOCK_PROBE_MOVES moves 3 times this at the
# smallest step of _LOCK_PROBE_TRIES.
_LOCK_PROBE_RESOLUTION = 8.0 * float(np.sqrt(np.finfo(float).eps))
# A last update that lowered the residual to less than this part of it
# closed in quadratically, as Gauss-Newton does on an ordinary root only:
# that pose has arrived and needs no further update.
_LOCK_PROBE_QUADRATIC = 1e-3
# Times a careful Gauss-Newton update is halved when it does not lower the
# residual.
# Near a pose where the mates' Jacobian loses rank, the full update can throw
# the parts far off; whether it does then hangs on the last bits of the
# least-squares solution, which differ between machines.
_LOCK_PROBE_HALVINGS = 20
# Smallest singular value of the mates' Jacobian, over the largest, that a
# Gauss-Newton update solves along.  Two mate rows that agree to the last
# bits of the record (one axis stated by two mates) differ by about 1e-13:
# an update along their difference follows those bits.  A pose 1e-9
# (_LOCK_PROBE_ARRIVED) short of a root the mates hold only at second order
# still has a singular value about that small, which the update must solve
# along to get there.  The first-order motions are another question, with
# its own bound (mate_rank.MateFrame.nullspace).
_LOCK_PROBE_UPDATE_RANK = 1e-11
# A re-solve that moves a part more than this times the step from where the
# step took it has left for another pose of the mates (_lock_probe_strayed).
_LOCK_PROBE_STRAY = 2.0
# How a step is tried, in turn, until the mates are put back together: the
# fraction of _LOCK_PROBE_STEP, and whether each update must lower the
# residual.  Plain Gauss-Newton first: it may pass through a larger residual
# on its way to the mates, which a careful update would stop short of.
_LOCK_PROBE_TRIES = ((1.0, False), (1.0, True), (0.5, True), (0.25, True),
                     (0.125, True))
# More first-order motions than this and the probe is not run (cost bound).
# Welded fasteners ride their holder in the probe, so a screw spinning in its
# hole is not one of them.
_LOCK_PROBE_MAX_MODES = 48
# Work the probe may spend on its linear algebra, in rows * columns**2 of the
# matrices it factors (about 1e9 a second on one core).  A probe whose steps,
# each taking all _LOCK_PROBE_ITERS iterations, would pass it is not run; one
# that passes it anyway stops and cannot tell the pairs it has not seen move.
# The estimate is far above what a probe spends: most steps settle in a few
# iterations (59 parts and 628 mate rows along 94 steps, 2.2e11 by it, add
# no measurable time to a 3 s build).
_LOCK_PROBE_MAX_COST = 3e11
# The runs on parts of a group too large to probe whole
# (_lock_probe_answer) share this bound, in the same units: they look for
# a pair the group's own mates lock, and most pairs asked are not.
_LOCK_PROBE_SMALLER_COST = 5e8
# Random combinations of the motions stepped along besides each motion alone,
# so a pair moved only by a cross term of two motions is still seen.
_LOCK_PROBE_MIXES = 4


class _ProbeForms:
    """The constant arrays of a list of finite mate forms, made once.

    :func:`_lock_probe_residual` is called thousands of times on one list
    of forms; this holds what does not change between the calls, split by
    kind: ``"t"`` forms (rows ``t_rows``, parts ``ta``, ``tb``, constants
    ``u``, ``p``) and direction forms (rows ``r_rows``, parts ``ra``,
    ``rb``, constants ``e``, ``f``, ``c0``).

    Parameters
    ----------
    cons : list of tuple
        ``(ia, ib, form)`` with ``form`` from :func:`_mate_constraints`
        (``("r", e, f, c0)`` for a direction pair, its saved value ``c0``).
    """

    def __init__(self, cons):
        t = [(i, ia, ib, form) for i, (ia, ib, form) in enumerate(cons)
             if form[0] == "t"]
        r = [(i, ia, ib, form) for i, (ia, ib, form) in enumerate(cons)
             if form[0] == "r"]
        # the forms that tie more than two parts, one at a time
        self.mixed = [(i, form[1]) for i, (_, _, form) in enumerate(cons)
                      if form[0] == "m"]
        self.m = len(cons)
        self.t_rows = np.array([i for i, *_ in t], dtype=int)
        self.ta = np.array([ia for _, ia, _, _ in t], dtype=int)
        self.tb = np.array([ib for _, _, ib, _ in t], dtype=int)
        self.u = np.array([f[1] for *_, f in t], dtype=float).reshape(-1, 3)
        self.p = np.array([f[2] for *_, f in t], dtype=float).reshape(-1, 3)
        self.r_rows = np.array([i for i, *_ in r], dtype=int)
        self.ra = np.array([ia for _, ia, _, _ in r], dtype=int)
        self.rb = np.array([ib for _, _, ib, _ in r], dtype=int)
        self.e = np.array([f[1] for *_, f in r], dtype=float).reshape(-1, 3)
        self.f = np.array([f[2] for *_, f in r], dtype=float).reshape(-1, 3)
        self.c0 = np.array([f[3] for *_, f in r], dtype=float)

    def __len__(self):
        return self.m


def _rotate(rots, v):
    """``rots[k] @ v[k]`` for each k; the same bits as one product at a time."""
    return np.matmul(rots, v[:, :, None])[:, :, 0]


def _dot(a, b):
    """Row-wise dot product, summed in the order of ``a[k] @ b[k]``."""
    return a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2]


def _cross(a, b):
    """Row-wise cross product, the formula of :func:`numpy.cross`."""
    return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
                     a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                     a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], axis=1)


# A finite form that ties more than two parts (a SYMMETRIC mate between two
# jaws and the base's plane, mate_relation.mirror_constraints) is
# ``("m", terms)``, each term ``(sign, ia, ib, pair form)``: it holds the
# signed sum of its terms.  Its entry ``(ia, ib, form)`` names the first
# term's two parts; _con_parts names all of them, and _con_remap is the one
# way an entry is moved onto other part numbers (bodies, holders, rows).


def _con_parts(con):
    """Every part an entry ``(ia, ib, form)`` ties."""
    ia, ib, form = con
    if form[0] != "m":
        return (ia, ib)
    return tuple(sorted({j for _, a, b, _ in form[1] for j in (a, b)}))


def _con_remap(con, to):
    """Entry ``con`` with each part ``i`` read as ``to(i)``; None when a part
    has none or the entry then ties no two parts.  A term of an ``"m"``
    form within one part is constant and dropped; one term left is that
    pair form."""
    ia, ib, form = con
    if form[0] != "m":
        a, b = to(ia), to(ib)
        return None if a is None or b is None or a == b else (a, b, form)
    terms = [(s, to(a), to(b), f) for s, a, b, f in form[1]]
    if any(a is None or b is None for _, a, b, _ in terms):
        return None
    terms = tuple(t for t in terms if t[1] != t[2])
    if not terms:
        return None
    if len(terms) == 1:
        return terms[0][1], terms[0][2], terms[0][3]
    return terms[0][1], terms[0][2], ("m", terms)


def _form_residual(form, rots, trans, ia, ib, scale):
    """Residual of one pair form and its two blocks of the Jacobian, as
    :func:`_lock_probe_residual` gives them for many."""
    if form[0] == "t":
        ua = rots[ia] @ form[1]
        xa = rots[ia] @ form[2] + trans[ia]
        xb = rots[ib] @ form[2] + trans[ib]
        c = np.cross(ua, xb)
        return (float(ua @ (xb - xa)) / scale,
                np.concatenate([c, -ua]) / scale,
                np.concatenate([-c, ua]) / scale)
    ea = rots[ia] @ form[1]
    fb = rots[ib] @ form[2]
    c = np.cross(ea, fb)
    return (float(ea @ fb) - form[3], np.concatenate([c, np.zeros(3)]),
            np.concatenate([-c, np.zeros(3)]))


def _lock_probe_residual(forms, rots, trans, scale):
    """Residuals and Jacobian of the finite mate forms at the given poses.

    Parameters
    ----------
    forms : _ProbeForms
        The mate forms, prepared once by the caller that steps them.
    rots, trans : numpy.ndarray
        ``(n, 3, 3)`` rotations and ``(n, 3)`` translations of each part,
        relative to its saved pose.
    scale : float
        Length that makes translation residuals dimensionless.

    Returns
    -------
    g : numpy.ndarray
        ``(m,)`` residuals, zero at the saved pose.
    jac : numpy.ndarray
        ``(m, 6n)`` derivative of ``g`` with respect to a world twist
        ``(omega, v)`` applied to each part.  A form whose two parts are
        one writes the second part's block over the first's.
    """
    rots = np.asarray(rots, dtype=float)
    trans = np.asarray(trans, dtype=float)
    n = len(rots)
    g = np.zeros(forms.m)
    jac = np.zeros((forms.m, n, 6))
    rows, ta, tb = forms.t_rows, forms.ta, forms.tb
    if len(rows):
        ua = _rotate(rots[ta], forms.u)
        xa = _rotate(rots[ta], forms.p) + trans[ta]
        xb = _rotate(rots[tb], forms.p) + trans[tb]
        g[rows] = _dot(ua, xb - xa) / scale
        c = _cross(ua, xb)
        jac[rows, ta, :3] = c / scale
        jac[rows, ta, 3:] = -ua / scale
        # after the first part's block, as one form at a time did
        jac[rows, tb, :3] = -c / scale
        jac[rows, tb, 3:] = ua / scale
    rows, ra, rb = forms.r_rows, forms.ra, forms.rb
    if len(rows):
        ea = _rotate(rots[ra], forms.e)
        fb = _rotate(rots[rb], forms.f)
        g[rows] = _dot(ea, fb) - forms.c0
        c = _cross(ea, fb)
        jac[rows, ra, :3] = c
        jac[rows, ra, 3:] = 0.0
        jac[rows, rb, :3] = -c
        jac[rows, rb, 3:] = 0.0
    for row, terms in forms.mixed:
        for sign, ia, ib, form in terms:
            gi, ja, jb = _form_residual(form, rots, trans, ia, ib, scale)
            g[row] += sign * gi
            jac[row, ia] += sign * ja
            jac[row, ib] += sign * jb
    return g, jac.reshape(forms.m, 6 * n)


def _lock_probe_apply(rots, trans, step):
    """Move each part by the world twist in ``step`` (6n,), in place."""
    for i in range(len(rots)):
        w = step[6 * i:6 * i + 3]
        th = float(np.linalg.norm(w))
        rot = rotation_matrix(th, w) if th > 0.0 else np.eye(3)
        rots[i] = rot @ rots[i]
        trans[i] = rot @ trans[i] + step[6 * i + 3:6 * i + 6]


def _lock_probe_hold_welded(cons, welded):
    """The mate forms with each welded fastener riding its holder.

    A part the build welds as a fastener moves with the part it is welded
    to, so the probe need not solve for it: its mates with another part
    become mates of its holder with that part, and its mates with the holder
    hold anyway.

    Parameters
    ----------
    cons : list of tuple
        ``(ia, ib, form)`` finite mate forms (see
        :func:`_lock_moves_beyond_first_order`).
    welded : set of int
        Parts welded as fasteners on every mate pair.

    Returns
    -------
    list of tuple
        The forms between parts that are not welded fasteners.  A welded
        part is held by the first part that is not one, reached through
        mates in index order; a cluster of welded parts mated to nothing
        else is left out.
    """
    if not welded:
        return list(cons)
    near = {}
    for con in cons:
        parts = _con_parts(con)
        for i in parts:
            near.setdefault(i, set()).update(j for j in parts if j != i)
    holder = {i: i for i in sorted(near) if i not in welded}
    frontier = list(holder)
    while frontier:
        nxt = []
        for i in frontier:
            for j in sorted(near[i]):
                if j not in holder:
                    holder[j] = holder[i]
                    nxt.append(j)
        frontier = nxt
    out = [_con_remap(con, holder.get) for con in cons]
    return [con for con in out if con is not None]


# A pair whose own mates hold all six freedoms is one body.  Smallest singular
# value of its unit rows (lengths over the spread of its mate points) that
# counts as holding one: two directions a hair apart must not.
_LOCK_PROBE_HOLDS = 1e-3


def _lock_probe_rigid_bodies(cons):
    """The body each part belongs to once the pairs that the mates between
    them hold in all six freedoms are one body.

    Six independent rows leave a pair no motion of any order, so the probe
    loses nothing by solving for the body alone.  A body formed this way can
    hold a part that none of its members holds by itself.

    Parameters
    ----------
    cons : list of tuple
        ``(ia, ib, form)`` finite mate forms (see
        :func:`_lock_moves_beyond_first_order`).

    Returns
    -------
    dict
        Part index -> index of the part standing for its body, for every
        part in ``cons``.
    """
    body = {i: i for con in cons for i in _con_parts(con)}
    loose = {}                          # pair -> how many forms did not hold it
    while True:
        between = {}
        for ia, ib, form in cons:
            if form[0] == "m":
                continue                # it holds no pair by itself
            a, b = body[ia], body[ib]
            if a != b:
                between.setdefault((min(a, b), max(a, b)), []).append(form)
        joined = {}
        for (a, b), forms in sorted(between.items()):
            if len(forms) < 6 or a in joined or b in joined \
                    or loose.get((a, b)) == len(forms):
                continue
            pts = np.array([f[2] for f in forms if f[0] == "t"])
            if len(pts) < 3:
                continue                # nothing holds all three shifts
            centre = pts.mean(axis=0)
            spread = float(np.max(np.linalg.norm(pts - centre, axis=1)))
            spread = spread if spread > 1e-9 else 1.0
            rows = [np.concatenate([np.cross((f[2] - centre) / spread, f[1]),
                                    f[1]]) if f[0] == "t"
                    else np.concatenate([np.cross(f[1], f[2]), np.zeros(3)])
                    for f in forms]
            held = _svd(np.array(rows), compute_uv=False)
            if held[-1] > _LOCK_PROBE_HOLDS:
                joined[a] = joined[b] = a
            else:
                loose[(a, b)] = len(forms)
        if not joined:
            return body
        body = {i: joined.get(b, b) for i, b in body.items()}


def name_bodies(records, together=()):
    """Name the rigid bodies in the mates that three or more entities share.

    A SYMMETRIC or WIDTH mate whose entities are on more than two parts is a
    condition between two bodies as soon as some of those parts are held
    together by their own mates: a fan between two bolted walls is centred as
    in one part with both walls.  Each such record gets the bodies of its
    owners (:data:`~..mate_relation.BODIES`), which
    :func:`~..mate_relation.mirror_roles` reads.  A mate so read may hold a
    pair, which may make a further body, so it is asked until nothing changes.

    Parameters
    ----------
    records : dict
        ``frozenset((a, b)) -> mate record``; changed in place.
    together : iterable of iterable of str
        Groups of parts held together otherwise (the Fixed ones).

    Returns
    -------
    callable
        ``name(mates)`` gives further records of the same parts' mates their
        bodies.
    """
    shared = [m for rec in records.values() for m in rec.get("mates") or ()
              if shared_by_three(m)]
    if not shared:
        return lambda mates: None
    names = {n for key in records for n in key}
    held = nx.utils.UnionFind(names)
    for group in together:
        held.union(*(n for n in group if n in names))
    for key, rec in records.items():
        if rec.get(_SYNTHETIC_LOCK) or rec.get("force_fixed"):
            held.union(*key)
    while True:
        cons = []
        for key, rec in records.items():
            if _person_stated(rec):
                continue
            try:
                mates = _dedup_geo(rec.get("mates") or [])
            except (KeyError, TypeError, ValueError):
                continue        # reported where the joints are read
            axes, flags = [], set()
            for m in mates:
                forms, holder = _mate_constraints(m, axes, flags)
                a, b = mate_form_ends(key, m, holder)
                cons.extend((a, b, form) for _, form in forms)
        body = _lock_probe_rigid_bodies(
            [(held[a], held[b], f) for a, b, f in cons if held[a] != held[b]])

        def name(mates, body=body):
            for m in filter(shared_by_three, mates):
                owners = [_owning_end(o, names) for o in m["owners"]]
                m[BODIES] = [(o and body.get(held[o], held[o])) or ""
                             for o in owners]
        before = [m.get(BODIES) for m in shared]
        name(shared)
        if before == [m[BODIES] for m in shared]:
            return name


def _lock_moves_beyond_first_order(n, cons, pairs, welded=frozenset()):
    """Tell a pair locked by the assembly from one that only stops at the
    saved pose.

    Each pair in ``pairs`` has no relative motion in the nullspace of the
    linearised mates.  That holds both for a pair the assembly locks and for
    a pair at a stationary pose of a closed loop, which moves on both sides
    of it.  Step the parts a finite amount along each first-order motion of
    the assembly (and a few mixes of them), restore the mates by
    Gauss-Newton, and measure how far each pair moved relative to itself.

    The ``welded`` parts ride the part they are welded to
    (:func:`_lock_probe_hold_welded`): the build welds them, so their own
    motions (a screw spinning in its hole) cannot move a pair, and they add
    nothing to solve.  Parts whose own mates hold them together are solved
    as one body (:func:`_lock_probe_rigid_bodies`).  The linear algebra
    stops at :data:`_LOCK_PROBE_MAX_COST`; a factorisation that fails is
    reported.

    Parameters
    ----------
    n : int
        Number of parts; ``cons`` index them.
    cons : list of tuple
        ``(ia, ib, form)``: every finite mate form of the assembly-wide
        system (see :func:`_mate_constraints`), the form's first part ``ia``.
    pairs : dict
        ``key -> (ia, ib)`` for the pairs to judge.
    welded : set of int
        Parts the build welds as fasteners on every mate pair; none of them
        may be a part of a pair.

    Returns
    -------
    dict
        ``key -> (moves, why)``: ``moves`` is True when a step moves the
        pair, False when no step does, None when the probe cannot tell;
        ``why`` says why for None, else is empty.
    """
    cons = _lock_probe_hold_welded(cons, welded)
    body = _lock_probe_rigid_bodies(cons)
    own_pts = {key: [f[2] for a, b, f in cons if f[0] == "t"
                     and {a, b} == set(pair)] for key, pair in pairs.items()}
    cons = [c for c in (_con_remap(c, body.get) for c in cons)
            if c is not None]
    pairs = {key: (body.get(a, a), body.get(b, b))
             for key, (a, b) in pairs.items()}
    still = {key: (False, "") for key, (a, b) in pairs.items() if a == b}
    pairs = {key: pair for key, pair in pairs.items() if key not in still}
    if not pairs:
        return still
    return {**still, **_lock_probe_steps(n, cons, pairs, own_pts)}


def _lock_probe_steps(n, cons, pairs, own_pts):
    """The stepping of :func:`_lock_moves_beyond_first_order`, on bodies.

    Parameters
    ----------
    n : int
        Number of bodies ``cons`` and ``pairs`` may index.
    cons : list of tuple
        ``(ia, ib, form)`` finite mate forms between bodies.
    pairs : dict
        ``key -> (ia, ib)``, two bodies, for the pairs to judge.
    own_pts : dict
        ``key ->`` the mate points of the pair itself, where its shift is
        measured.

    Returns
    -------
    dict
        ``key -> (moves, why)`` as in :func:`_lock_moves_beyond_first_order`.
    """
    # Only the parts tied by mates to a pair matter.
    root = _lock_probe_groups(n, cons)
    groups = {root[ia] for ia, _ in pairs.values()} | \
        {root[ib] for _, ib in pairs.values()}
    keep = [i for i in range(n) if root[i] in groups]
    return _lock_probe_answer(_lock_probe_run(cons, keep), cons, pairs,
                              own_pts)


def _lock_probe_answer(probe, cons, pairs, own_pts):
    """Measure ``pairs`` on ``probe`` (:func:`_lock_probe_measure`); a pair
    the whole group was too large to tell is asked again on a part of it.

    A mate can only take motion away: a pair a subset of the mates locks,
    all of them lock.  So where the group is over a bound of the probe
    (:data:`_LOCK_PROBE_MAX_MODES`, :data:`_LOCK_PROBE_MAX_COST`), its idle
    parts elsewhere do not keep a pair from being found locked: the pair's
    own mates are probed, then those of the bodies next to it, growing
    while the probe can afford it.  "Locked" there is the answer; "moves"
    there is none, the rest of the group may still lock the pair.  All
    the smaller runs of a group share :data:`_LOCK_PROBE_SMALLER_COST`.

    A step of the group the mates could not be put back after is asked
    about the same way: it says nothing about a pair a part of the mates
    locks, and only such a pair is answered by the smaller runs; any other
    pair it might have moved stays None.
    """
    out = _lock_probe_measure(probe, pairs, own_pts)
    untold = probe["why"] is not None or probe["over_budget"] \
        or probe["failed"] or probe["unsolved"]
    if not untold:
        return out
    # kept with the group's run: later questions on it reuse them
    runs = probe.setdefault("smaller", {})
    for key, (a, b) in pairs.items():
        if out[key][0] is not None:
            continue
        near = {a, b}
        while True:
            sub_cons = [c for c in cons if near.issuperset(_con_parts(c))]
            # no mates among them (the pair is tied only through others)
            # locks nothing: grow
            if sub_cons:
                # one run answers every pair among its bodies
                small = runs.get(frozenset(near))
                if small is None:
                    # the smaller runs of one group share one cost bound
                    if sum(r["spent"] for r in runs.values()) \
                            > _LOCK_PROBE_SMALLER_COST:
                        break
                    small = runs[frozenset(near)] = _lock_probe_run(
                        sub_cons, sorted(near))
                if small["why"] is not None or small["over_budget"]:
                    break               # no longer affordable
                moves, _why = _lock_probe_measure(
                    small, {key: (a, b)}, {key: own_pts[key]})[key]
                if moves is False:
                    out[key] = (False, "")
                    break
            grown = near.union(*(_con_parts(c) for c in cons
                                 if near.intersection(_con_parts(c))))
            if grown == near:
                break
            near = grown
    return out


def _lock_probe_groups(n, cons):
    """``body -> root``: the bodies ``cons`` tie together share a root."""
    root = list(range(n))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    for con in cons:
        first, *rest = _con_parts(con)
        for i in rest:
            root[find(i)] = find(first)
    return [find(i) for i in range(n)]


def _lock_probe_run(cons, keep):
    """Step the bodies ``keep`` along their first-order motions.

    What the stepping finds does not depend on the pairs asked: they are
    measured on it afterwards (:func:`_lock_probe_measure`), so one run
    answers any pair among ``keep``.

    Parameters
    ----------
    cons : list of tuple
        ``(ia, ib, form)`` finite mate forms between bodies.
    keep : list of int
        The bodies to step: whole groups of bodies ``cons`` tie together.

    Returns
    -------
    dict
        ``sub`` (body -> row), ``centre`` and ``size`` of the mate points,
        ``poses`` (``(rots, trans, scale)`` of each step the mates were put
        back together after), and why a pair cannot be told: ``why`` (before
        any step), ``over_budget``, ``failed``, ``unsolved``, ``n_steps``.
    """
    sub = {i: j for j, i in enumerate(keep)}
    m = len(keep)
    frame = frame_of_forms(form for ia, _, form in cons if ia in sub)
    centre, size = frame.centre, frame.length
    probe = {"sub": sub, "centre": centre, "size": size, "poses": [],
             "why": None, "over_budget": None, "failed": [], "unsolved": 0,
             "n_steps": 0, "spent": 0.0}
    local = []
    def at_centre(form):
        if form[0] == "t":
            return "t", form[1], form[2] - centre
        return "r", form[1], form[2], float(form[1] @ form[2])
    for con in cons:
        if con[0] not in sub:
            continue
        ia, ib, form = _con_remap(con, sub.get)
        if form[0] == "m":
            form = ("m", tuple((s, a, b, at_centre(f))
                               for s, a, b, f in form[1]))
        else:
            form = at_centre(form)
        local.append((ia, ib, form))

    # one factorisation of the mate Jacobian, in rows * columns**2
    factor_cost = float(len(local)) * (6.0 * m) ** 2
    if factor_cost > _LOCK_PROBE_MAX_COST:
        probe["why"] = (f"{m} parts and {len(local)} mate rows are more than "
                        f"the probe's cost bound allows to solve")
        return probe
    local = _ProbeForms(local)
    probe["solve"] = (local, size, factor_cost)
    eye = np.tile(np.eye(3), (m, 1, 1))
    zero = np.zeros((m, 3))
    # the rows in metres about the centre, counted in the frame's units
    _, jac0 = _lock_probe_residual(local, eye, zero, 1.0)
    try:
        _, null, _s = MateFrame(np.zeros(3), size).nullspace(jac0)
    except np.linalg.LinAlgError as e:
        probe["why"] = f"the first-order motions could not be found ({e})"
        return probe
    spent = factor_cost
    # drop the motions of the whole group as one body
    rigid = np.zeros((6 * m, 6))
    for i in range(m):
        rigid[6 * i:6 * i + 6, :] = np.eye(6) / np.sqrt(m)
    inner = null - rigid @ (rigid.T @ null)
    if inner.size:
        u_in, s_in, _ = _svd(inner, full_matrices=False)
        # the probe steps along each column and along mixes of them: the
        # columns must not depend on which basis the machine's SVD returned
        modes = canonical_basis(u_in[:, s_in > 1e-6])
    else:
        modes = np.zeros((6 * m, 0))
    k = modes.shape[1]
    if k == 0:
        return probe
    if k > _LOCK_PROBE_MAX_MODES:
        probe["why"] = (f"{k} first-order motions, more than the "
                        f"{_LOCK_PROBE_MAX_MODES} the probe steps along")
        return probe
    dirs = [modes[:, j] for j in range(k)]
    if k > 1:
        rng = np.random.default_rng(0)
        dirs += [modes @ rng.standard_normal(k)
                 for _ in range(_LOCK_PROBE_MIXES)]
    steps = [(d, sign) for d in dirs for sign in (1.0, -1.0)]
    probe["n_steps"] = len(steps)
    over_budget_why = (f"re-solving {m} parts and {len(local)} mate rows "
                       f"along {len(steps)} steps is more than the probe's "
                       f"cost bound allows")
    # give up before the first step when every step taking its full
    # iterations would pass the bound; the running count below is a backstop
    if spent + len(steps) * _LOCK_PROBE_ITERS * factor_cost \
            > _LOCK_PROBE_MAX_COST:
        probe["why"] = over_budget_why
        return probe
    failed = probe["failed"]            # why a re-solve broke off
    over_budget = False
    for d, sign in steps:
        mag = max(max(float(np.linalg.norm(d[6 * i:6 * i + 3])),
                      float(np.linalg.norm(d[6 * i + 3:6 * i + 6])) / size)
                  for i in range(m))
        # a step the mates cannot be put back from (Gauss-Newton stalls
        # short of them, or diverges until the least-squares solve breaks
        # off, where the loop is near a singular pose) is taken again,
        # smaller; what the pair moves then is scaled up as the square of
        # the step, the order of a motion the first-order solve does not see.
        # A try that broke off ends that try only: whether it does hangs on
        # the last bits of the document, the answer must not.
        for scale, careful in _LOCK_PROBE_TRIES:
            step = scale * sign * _LOCK_PROBE_STEP * d / mag
            pose, broke, over_budget, spent = _lock_probe_solve(
                local, eye, zero, size, step, careful, spent, factor_cost)
            if pose is not None or over_budget:
                break
        if over_budget:
            probe["over_budget"] = over_budget_why
            break
        if pose is None:
            if broke is not None:
                failed.append(broke)
            else:
                probe["unsolved"] += 1
            continue
        probe["poses"].append([*pose, scale])
    probe["spent"] = spent
    return probe


def _lock_probe_newton(local, rots, trans, size, g, jac, careful):
    """One Gauss-Newton update of the mates at ``rots, trans``.

    Returns ``(rots, trans, g, jac, dx)`` after the update, ``dx`` the
    update taken; ``None`` when ``careful`` and no part of the update lowers
    the residual.  Raises :class:`numpy.linalg.LinAlgError` when the
    least-squares solve breaks off.
    """
    dx = _lstsq(jac, -g, _LOCK_PROBE_UPDATE_RANK)
    if not careful:
        rots, trans = rots.copy(), trans.copy()
        _lock_probe_apply(rots, trans, dx)
        g, jac = _lock_probe_residual(local, rots, trans, size)
        return rots, trans, g, jac, dx
    # take the update, or the largest half of it that lowers the residual;
    # none does only where Gauss-Newton stalls
    before = float(g @ g)
    for _half in range(_LOCK_PROBE_HALVINGS + 1):
        r2, t2 = rots.copy(), trans.copy()
        _lock_probe_apply(r2, t2, dx)
        g2, jac2 = _lock_probe_residual(local, r2, t2, size)
        if float(g2 @ g2) < before:
            return r2, t2, g2, jac2, dx
        dx = 0.5 * dx
    return None


def _lock_probe_closer(g, g2):
    """Whether an update from residual ``g`` to ``g2`` still closes in on
    the mates.  One that does not lower the residual below
    :data:`_LOCK_PROBE_SHRINK` of it moves only within what the arithmetic
    (or mates a little at odds with each other) leaves open: the pose has
    arrived as far as the mates can tell."""
    return float(g2 @ g2) < _LOCK_PROBE_SHRINK ** 2 * float(g @ g)


def _lock_probe_solve(local, eye, zero, size, step, careful, spent,
                      factor_cost):
    """Take ``step`` from the saved pose and put the mates back together.

    A pose whose residual is below :data:`_LOCK_PROBE_RESIDUAL` is not yet
    taken for where the parts are: where the mates hold it only to second
    or higher order the residual is that small while the parts are still
    far from it, and Gauss-Newton closes in only linearly.  So unless the
    last update closed in quadratically (:data:`_LOCK_PROBE_QUADRATIC`),
    one more update is taken there; when it still closes in on the mates
    (:func:`_lock_probe_closer`) and is not below
    :data:`_LOCK_PROBE_ARRIVED`, the pose one update further on is kept
    with it.  What that update moves a pair is what the pose has not yet
    arrived at (:func:`_lock_probe_measure`), which settles further
    (:func:`_lock_probe_settle`) only the poses a pair's answer hangs on.

    Returns
    -------
    tuple
        ``(pose, broke, over_budget, spent)``: ``pose`` is a list ``[rots,
        trans, rest]``, ``rest`` None when the pose has arrived, else
        ``(rots, trans, g, jac)`` one update on; or ``pose`` is None when
        the mates were not put back.  ``broke`` says why the least-squares
        solve broke off, else None.
    """
    rots, trans = eye.copy(), zero.copy()
    _lock_probe_apply(rots, trans, step)
    start = (rots, trans)
    g, jac = _lock_probe_residual(local, rots, trans, size)
    solved, before = False, None
    best = (rots, trans, g, jac)        # lowest residual a plain try met
    for pass_careful in ((careful,) if careful else (False, True)):
        for _ in range(_LOCK_PROBE_ITERS):
            if float(np.max(np.abs(g))) < _LOCK_PROBE_RESIDUAL:
                solved = True
                break
            before = float(g @ g)
            if spent + factor_cost > _LOCK_PROBE_MAX_COST:
                return None, None, True, spent
            spent += factor_cost
            try:
                out = _lock_probe_newton(local, rots, trans, size, g, jac,
                                         pass_careful)
            except np.linalg.LinAlgError as e:
                return None, str(e), False, spent
            if out is None:
                break                   # no part of the update lowers it
            rots, trans, g, jac, _dx = out
            if np.max(np.abs(g)) < np.max(np.abs(best[2])):
                best = (rots, trans, g, jac)
        if solved:
            break
        if not pass_careful:
            # plain Gauss-Newton that hovers about the mates without
            # settling below the bound goes on carefully from the lowest
            # residual it met
            rots, trans, g, jac = best
            before = None
    if not solved or _lock_probe_strayed(start, rots, trans, size, step):
        return None, None, False, spent
    if before is not None and \
            float(g @ g) < _LOCK_PROBE_QUADRATIC ** 2 * before:
        # the last update closed in quadratically: an ordinary root, which
        # the pose has reached
        return [rots, trans, None], None, False, spent
    rest, spent = _lock_probe_onward(local, size, rots, trans, g, jac,
                                     spent, factor_cost)
    return [rots, trans, rest], None, False, spent


def _lock_probe_strayed(start, rots, trans, size, step):
    """Whether putting the mates back moved a part farther from where
    ``step`` took it (``start``) than the step itself moves any part.

    Back on the mates after a step along a first-order motion is at most
    the step away (a pair the mates lock is pulled all the way back, about
    as far as the step took it).  Gauss-Newton that went past
    :data:`_LOCK_PROBE_STRAY` times that has reached another pose of the
    mates (the mechanism flipped to another branch), which says nothing
    about how a pair moves near the saved one; whether plain Gauss-Newton
    gets there hangs on the last bits of the record.  Same units as
    :data:`_LOCK_PROBE_STEP`.
    """
    m = len(rots)
    reach = max(max(float(np.linalg.norm(step[6 * i:6 * i + 3])),
                    float(np.linalg.norm(step[6 * i + 3:6 * i + 6])) / size)
                for i in range(m))
    worst = 0.0
    for i in range(m):
        d = start[0][i].T @ rots[i]
        turn = 0.5 * float(np.linalg.norm(
            [d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]]))
        if float(np.trace(d)) < 1.0:
            turn = 1.0
        worst = max(worst, turn,
                    float(np.linalg.norm(trans[i] - start[1][i])) / size)
    return worst > _LOCK_PROBE_STRAY * reach


def _lock_probe_onward(local, size, rots, trans, g, jac, spent, factor_cost):
    """The next update from a pose the mates hold, as ``(rest, spent)``.

    ``rest`` is ``(rots, trans, g, jac)`` one update on, or None when the
    pose has arrived: the update is below :data:`_LOCK_PROBE_ARRIVED` or no
    longer closes in on the mates.  ``rest`` is ``"unknown"`` when the
    update could not be taken (the cost bound, a solve that broke off):
    then the pose may show a pair moves, never that it is still.
    """
    if spent + factor_cost > _LOCK_PROBE_MAX_COST:
        return "unknown", spent
    spent += factor_cost
    try:
        out = _lock_probe_newton(local, rots, trans, size, g, jac, False)
    except np.linalg.LinAlgError:
        return "unknown", spent
    r2, t2, g2, jac2, dx = out
    if float(np.max(np.abs(dx))) < _LOCK_PROBE_ARRIVED \
            or not _lock_probe_closer(g, g2):
        return None, spent
    return (r2, t2, g2, jac2), spent


def _lock_probe_settle(probe, pose):
    """Carry the iteration of ``pose`` (one of ``probe["poses"]``) on, in
    place, until it has arrived or :data:`_LOCK_PROBE_SETTLE_ITERS` updates
    are spent; for a pair whose answer hangs on it."""
    local, size, factor_cost = probe["solve"]
    for _ in range(_LOCK_PROBE_SETTLE_ITERS):
        rest = pose[2]
        if rest is None or isinstance(rest, str):
            return
        rots, trans, g, jac = rest
        new_rest, probe["spent"] = _lock_probe_onward(
            local, size, rots, trans, g, jac, probe["spent"], factor_cost)
        if isinstance(new_rest, str):
            return                      # keep the pose and its rest
        pose[:3] = [rots, trans, new_rest]


def _lock_probe_pair_step(rots, trans, rest_r, rest_t, ja, jb, p, size):
    """How far going from ``rots, trans`` to ``rest_r, rest_t`` moves body
    ``jb`` against ``ja`` (turn in rad, shift at ``p`` over ``size``)."""
    rel = rots[ja].T @ rots[jb]
    rel2 = rest_r[ja].T @ rest_r[jb]
    d = rel.T @ rel2
    turn = 0.5 * float(np.linalg.norm(
        [d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]]))
    if float(np.trace(d)) < 1.0:
        turn = 1.0
    # p as seen from body ja, before and after
    def in_a(r, t):
        return r[ja].T @ ((r[jb] @ p + t[jb]) - t[ja])
    shift = float(np.linalg.norm(in_a(rest_r, rest_t) - in_a(rots, trans)))
    return max(turn, shift / size)


def _lock_probe_measure(probe, pairs, own_pts):
    """How far the steps of ``probe`` (:func:`_lock_probe_run`) move each
    pair; ``(moves, why)`` as in :func:`_lock_moves_beyond_first_order`."""
    if probe["why"] is not None:
        return dict.fromkeys(pairs, (None, probe["why"]))
    if not probe["n_steps"]:
        return dict.fromkeys(pairs, (False, ""))
    sub, centre, size = probe["sub"], probe["centre"], probe["size"]
    moved = dict.fromkeys(pairs, 0.0)       # surely moved, at least
    near = dict.fromkeys(pairs, 0.0)        # may have moved, at most
    for key, (ia, ib) in pairs.items():
        ja, jb = sub[ia], sub[ib]
        p = (np.mean(own_pts[key], axis=0) - centre if own_pts[key]
             else np.zeros(3))

        def pair_moved(rots, trans):
            ra, rb = rots[ja], rots[jb]
            ta, tb = trans[ja], trans[jb]
            rel = ra.T @ rb
            turn = 0.5 * float(np.linalg.norm(
                [rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0],
                 rel[1, 0] - rel[0, 1]]))
            if float(np.trace(rel)) < 1.0:       # past a quarter turn
                turn = 1.0
            shift = float(np.linalg.norm((rb @ p + tb) - (ra @ p + ta)))
            return max(turn, shift / size)
        moves_at = _LOCK_PROBE_MOVES * _LOCK_PROBE_STEP ** 2
        for pose in probe["poses"]:
            scale = pose[3]
            for settled in (False, True):
                if settled:
                    _lock_probe_settle(probe, pose)
                rots, trans, rest = pose[0], pose[1], pose[2]
                here = pair_moved(rots, trans)
                if rest is None:
                    gap = 0.0
                elif isinstance(rest, str):
                    gap = np.inf
                else:
                    # how far the next update still moves the pair against
                    # itself: Gauss-Newton closing in linearly on a pose
                    # the mates hold only at higher order leaves about
                    # _LOCK_PROBE_REST times that still to go
                    gap = _LOCK_PROBE_REST * _lock_probe_pair_step(
                        rots, trans, rest[0], rest[1], ja, jb, p, size)
                lo = (here - gap) / scale ** 2
                # what the arithmetic leaves at any step is no motion
                hi = max(here + gap - _LOCK_PROBE_RESOLUTION, 0.0) \
                    / scale ** 2
                # the pose decides nothing new, or tells clearly
                if hi < max(_LOCK_PROBE_STILL, moved[key]) or \
                        lo > moves_at or gap == 0.0:
                    break
            moved[key] = max(moved[key], lo)
            near[key] = max(near[key], hi)
    out = {}
    moves_at = _LOCK_PROBE_MOVES * _LOCK_PROBE_STEP ** 2
    failed, unsolved = probe["failed"], probe["unsolved"]
    n_steps = probe["n_steps"]
    for key in pairs:
        if moved[key] > moves_at:
            out[key] = (True, "")
        elif probe["over_budget"]:
            out[key] = (None, probe["over_budget"])
        elif failed:
            out[key] = (None, f"the least-squares re-solve failed in "
                              f"{len(failed)} of {n_steps} steps "
                              f"({failed[0]})")
        elif unsolved:
            out[key] = (None, f"the mates could not be put back together "
                              f"after {unsolved} of {n_steps} steps")
        elif near[key] < _LOCK_PROBE_STILL:
            out[key] = (False, "")
        else:
            out[key] = (None, f"a step of {_LOCK_PROBE_STEP:g} moved the pair "
                              f"by {max(moved[key], 0.0):.2e} to "
                              f"{near[key]:.2e}, too little to call it "
                              f"free and too much to call it locked")
    return out


def _probe_locks(key, moves, why):
    """Whether a pair with no first-order motion is locked, by the verdict
    ``(moves, why)`` of :func:`_lock_moves_beyond_first_order`.

    The one reading of that verdict wherever it picks a joint type.  The
    pair is locked to first order, which the probe is asked only to
    overturn (a closed loop at a stationary pose): "cannot tell" (None)
    finds no motion, so the pair is locked, and the build says so.
    """
    if moves is None:
        _report.say(f"      global solve: cannot tell whether "
                    f"{' -- '.join(sorted(key))} is locked or only stops at "
                    f"the saved pose ({why}); treating it as locked")
    return not moves


# Two hinge axes are one line when their directions agree to this (1 - |cos|)
# and each point lies this close (m) to the other line.
_SPIN_AXIS_DIR_TOL = 1e-6
_SPIN_AXIS_OFFSET_TOL = 1e-4


def _weld_idle_spinners(edge, adjacency, idx, A, N, cons, row_keys, welded,
                        rigid, fasteners=frozenset(), still=frozenset()):
    """Fix the hinges of a part that only spins between parts held together.

    A round standoff meets the frame and the plate by a pin-like pair each,
    so both of its edges are pairwise hinges about its own axis.  When the
    assembly holds the frame and the plate together (several standoffs at
    separate axes), the standoff's spin moves nothing else, yet the tree can
    reach the plate only through those hinges and hangs it behind a joint
    that cannot turn.  A part qualifies when

    - every edge it has, but those to welded fasteners, is a hinge
      (revolute or continuous), and all of them turn about one line;
    - it joins at least two parts, and no motion moves any of them relative
      to another -- in the whole assembly to first order, and with only the
      mates that hold them on its axis (the movable edges that are neither
      a spinner's nor a hinge parallel to it left out) both to first order
      and under the finite probe of :func:`_lock_moves_beyond_first_order`;
    - those parts are not already joined by edges that are not movable, so
      its hinges are the only way the tree can reach one from the other;
    - it is not one of the parts that hold the assembly still (``still``),
      nor joined to one by edges that are not movable: when such a part
      "spins", it is everything else that turns on it.

    A wheel on an axle bolted to the frame is joined to both, but the axle
    and the frame are bolted together, so it keeps its hinge; a hinge pin
    joins two leaves that turn relative to each other, so it does too; and
    so does an actuator between a frame and a link held still only by a
    loop through hinges about another axis.

    Parameters
    ----------
    edge : dict
        ``frozenset((a, b)) -> (joint_type, axis, note)``; updated in place.
    adjacency : dict
        ``frozenset((a, b)) -> mate record``.
    idx : dict
        Part name -> its index in ``N`` and ``cons``.
    A : numpy.ndarray
        ``(m, 6n)`` linearised mate rows of the assembly.
    N : numpy.ndarray
        ``(6n, k)`` first-order motions of the assembly.
    cons : list of tuple
        The finite mate forms of the rows of ``A`` (see
        :func:`_lock_moves_beyond_first_order`).
    row_keys : list of frozenset
        The edge each row of ``A`` comes from.
    welded : set of int
        Parts the build welds as fasteners on every pair.
    rigid : set of frozenset
        Edges the global solve holds rigid; the fixed hinges are added.
    fasteners : set of str
        The same parts as ``welded``, by name: one may share the number of
        the part it is welded to, or be outside this system.
    still : set of str
        The parts that hold the whole assembly still (the build's
        ``ground``, see :func:`~.assemble.from_graph`).

    Returns
    -------
    int
        The number of parts whose hinges were fixed.
    """
    if len(set(idx.values())) < 3:
        return 0                         # nothing to spin between
    near = {}
    for key in edge:
        a, b = edge_ends(key)
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    # parts joined by edges that are not movable
    root = {n: n for n in near}

    def find(n):
        while root[n] != n:
            root[n] = root[root[n]]
            n = root[n]
        return n
    for key, (jt, _ax, _note) in edge.items():
        if not is_single_dof(jt):
            a, b = edge_ends(key)
            root[find(a)] = find(b)
    grounded = {find(n) for n in still if n in root}

    def motion(n):
        return N[6 * idx[n]:6 * idx[n] + 6, :]

    spinners = {}                     # part -> the parts it joins
    pairs = {}                        # (part, i, j) -> pair of part indices
    for x in sorted(idx):
        if idx[x] in welded or x in fasteners or find(x) in grounded:
            continue
        held, line = [], None
        for y in near.get(x, ()):
            key = frozenset((x, y))
            jt, ax, _note = edge[key]
            if jt == "fixed" and y in fasteners:
                continue
            if y not in idx:
                break                    # it joins another system as well
            if jt == "fixed" and idx[y] in welded:
                continue
            rec = adjacency.get(key, {})
            if not is_rotary(jt) or ax is None \
                    or _person_stated(rec):
                break
            p = np.asarray(ax[0], float)
            d = np.asarray(ax[1], float)
            d = d / np.linalg.norm(d)
            if line is None:
                line = (p, d)
            elif abs(float(d @ line[1])) < 1.0 - _SPIN_AXIS_DIR_TOL \
                    or np.linalg.norm(np.cross(p - line[0], line[1])) \
                    > _SPIN_AXIS_OFFSET_TOL:
                break
            held.append(y)
        else:
            if len(held) < 2 or len({find(y) for y in held}) < 2:
                continue
            if any(np.linalg.norm(motion(u) - motion(v)) >= 1e-6
                   for i, u in enumerate(held) for v in held[i + 1:]):
                continue
            spinners[x] = held
            for i, u in enumerate(held):
                for v in held[i + 1:]:
                    pairs[(x, u, v)] = (idx[u], idx[v])
    if not spinners:
        return 0
    # Lock the parts a spinner joins only by what holds them on its axis.  A
    # loop through hinges about another axis (a leg closed by a pose mate
    # from the foot to the frame) freezes them in the full system, yet it is
    # a mechanism, not a mount: re-solve without the movable edges that are
    # neither a spinner's nor turn about an axis parallel to the spinner's.
    spin_edges = {frozenset((x, y)) for x, held in spinners.items()
                  for y in held}
    groups = []                       # (axis direction, spinners on it)
    for x in spinners:
        d = np.asarray(edge[frozenset((x, spinners[x][0]))][1][1], float)
        d = d / np.linalg.norm(d)
        for gd, members in groups:
            if abs(float(d @ gd)) >= 1.0 - _SPIN_AXIS_DIR_TOL:
                members.append(x)
                break
        else:
            groups.append((d, [x]))
    locked = set()
    for d, members in groups:
        keep = []
        for i, key in enumerate(row_keys):
            jt, ax, _note = edge.get(key, ("fixed", None, None))
            if is_single_dof(jt) and key not in spin_edges:
                if jt == "prismatic" or ax is None:
                    continue
                e = np.asarray(ax[1], float)
                if abs(float(d @ e)) < \
                        (1.0 - _SPIN_AXIS_DIR_TOL) * np.linalg.norm(e):
                    continue
            keep.append(i)
        if not keep:
            continue
        n_red = _system_frame(cons).nullspace(A[keep])[1]
        sub = {k: v for k, v in pairs.items() if k[0] in members
               and np.linalg.norm(n_red[6 * v[0]:6 * v[0] + 6, :]
                                  - n_red[6 * v[1]:6 * v[1] + 6, :]) < 1e-6}
        if not sub:
            continue
        judged = {i for pair in sub.values() for i in pair}
        verdict = _lock_moves_beyond_first_order(
            len(idx), [cons[i] for i in keep], sub, set(welded) - judged)
        # not _probe_locks: these are only the mates on the spinner's axis,
        # a part of the assembly's, and welding takes hinges away, which
        # "cannot tell" on a part of the mates does not justify
        locked |= {k for k, (moves, _why) in verdict.items()
                   if moves is False}
    count = 0
    for x, held in spinners.items():
        if any(k not in locked for k in pairs if k[0] == x):
            continue
        for y in held:
            key = frozenset((x, y))
            _jt, _ax, note = edge[key]
            edge[key] = ("fixed", None,
                         (note or "geo:") + "; only spins about its own axis "
                         "between parts the assembly holds together -> fixed")
            rigid.add(key)
        count += 1
    return count

# A pair's relative motion in the global solve counts a direction as one of
# its own when the singular value along it passes this; the same cut the lock
# probe takes its modes at.
_RELATIVE_MOTION_TOL = 1e-6


def _relative_motion_span(rel):
    """Orthonormal basis of the relative twists a pair can make.

    Parameters
    ----------
    rel : numpy.ndarray
        ``(6, k)`` relative twist of the pair (rows wx, wy, wz, vx, vy, vz)
        in each of the assembly's first-order motions.

    Returns
    -------
    numpy.ndarray
        ``(6, r)`` orthonormal basis of the span of ``rel``'s columns, ``r``
        its rank; :func:`canonical_basis`, so it does not depend on which
        basis the machine's SVD returned.
    """
    if rel.shape[1] == 0:
        return np.zeros((6, 0))
    u, s, _ = _svd(rel, full_matrices=False)
    return canonical_basis(u[:, s > _RELATIVE_MOTION_TOL])


def _twist_in_span(basis, xi):
    """True when the relative twist ``xi`` is one of the motions of ``basis``.

    Parameters
    ----------
    basis : numpy.ndarray
        ``(6, r)`` orthonormal basis (see :func:`_relative_motion_span`).
    xi : numpy.ndarray
        ``(6,)`` twist (rows wx, wy, wz, vx, vy, vz).

    Returns
    -------
    bool
        True when ``xi`` lies in the span, to the tolerance the pairwise
        classifier uses for a free axis.
    """
    r = xi - basis @ (basis.T @ xi)
    return float(np.linalg.norm(r)) < 1e-6 * float(np.linalg.norm(xi))


def _round_axis_mates(geo):
    """True when every concentric mate of ``geo`` pairs two round axes.

    A concentric mate between spheres (or points) pins a centre, not a line:
    the direction it is read with is a placeholder, and the turn and slide
    "along" it are not motions of the mate.

    Parameters
    ----------
    geo : _Geometry
        The twist analysis of one pair's mates.

    Returns
    -------
    bool
        True when the pair has a concentric mate and every entity of every
        one is a line, a circle or a cylinder.
    """
    conc = [m for m in geo.recs if m.get("type") in ("CONCENTRIC", "HINGE")]
    return bool(conc) and all(
        m.get("etypes") and all(et in _AXIS_ENTITY_TYPES for et in m["etypes"])
        for m in conc)


def _slide_turn_blocked_hinges(edge, adjacency, idx, A, N, cons, row_keys,
                               held_out, welded, rigid):
    """Settle a hinge the assembly does not let turn by whether it slides.

    A pair held only by a concentric mate is a hinge to the pairwise
    classifier: alone it can turn about the axis and slide along it.  The
    rest of the assembly may take the turn away (a carriage on two parallel
    round rods, each bore concentric to its rod, cannot turn about one rod
    without leaving the other).  Then the slide decides:

    - the slide is free with every mate of the assembly counted, the ones
      the global solve leaves out included (``held_out``): the slide is the
      joint -> prismatic;
    - those left-out mates hold the slide (two plates screwed together: each
      screw hole concentric to the other, the faces in contact by a mate
      the solve leaves out as a resting contact), and no finite step of the
      assembly moves the pair: nothing moves it -> fixed.

    The solve leaves those mates out so that they cannot lock a joint that
    turns; here the turn is gone without them, so they only judge the slide.
    An edge whose turn the assembly allows stays a hinge, whether or not it
    can slide too; so does one that can do neither but still moves some
    other way.

    Only an edge whose own mates say both motions are there is judged: its
    mates are all modelled (no unmodelled or coupling mate that could hold
    the slide), they are in the global system, every concentric mate pairs
    two round axes, and on their own they leave both the turn about and the
    slide along the hinge axis.

    Parameters
    ----------
    edge : dict
        ``frozenset((a, b)) -> (joint_type, axis, note)``; updated in place.
    adjacency : dict
        ``frozenset((a, b)) -> mate record``.
    idx : dict
        Part name -> its index in ``N``.
    A : numpy.ndarray
        ``(m, 6n)`` linearised mate rows of the global system.
    N : numpy.ndarray
        ``(6n, k)`` first-order motions of the assembly.
    cons : list of tuple
        The finite mate forms of the rows of ``A`` (see
        :func:`_lock_moves_beyond_first_order`).
    row_keys : list of frozenset
        The edge each row of the global system comes from.
    held_out : list of tuple
        ``(row, finite form)`` of every mate of the edges the global system
        leaves out (see :func:`_demote_globally_locked`); ``cons``' part
        indices.
    welded : set of int
        Parts the build welds as fasteners on every pair.
    rigid : set of frozenset
        Edges the global solve holds rigid; the fixed hinges are added.

    Returns
    -------
    tuple of int
        The number of hinges made prismatic, and the number fixed.
    """
    in_system = set(row_keys)
    slides = {}                     # key -> (p, d, slide twist, note)
    for key in sorted(edge, key=lambda k: tuple(sorted(k))):
        jt, ax, note = edge[key]
        if not is_rotary(jt) or ax is None:
            continue
        if key not in in_system:
            continue                # the global solve never saw its mates
        rec = adjacency.get(key, {})
        if _person_stated(rec):
            continue                # authoritative: the author said hinge
        geo = mate_relation(rec).geometry
        if geo is None or geo.flags or not _round_axis_mates(geo):
            continue
        a, b = edge_ends(key)
        if a not in idx or b not in idx:
            continue
        p = np.asarray(ax[0], float)
        d = np.asarray(ax[1], float)
        d = d / np.linalg.norm(d)
        turn = np.concatenate([d, -np.cross(d, p)])
        slide = np.concatenate([np.zeros(3), d])
        if not (_twist_in_span(geo.basis, turn)
                and _twist_in_span(geo.basis, slide)):
            continue                # its own mates do not leave both
        rel = N[6 * idx[b]:6 * idx[b] + 6, :] - N[6 * idx[a]:6 * idx[a] + 6, :]
        basis = _relative_motion_span(rel)
        if _twist_in_span(basis, turn) or not _twist_in_span(basis, slide):
            continue
        slides[key] = (p, d, slide, note)
    if not slides:
        return 0, 0
    # the same motions with the left-out mates counted
    if held_out:
        n_all = _system_frame(cons).nullspace(
            np.vstack([A] + [r for r, _ in held_out]))[1]
    else:
        n_all = N
    held = {}
    n_slide = 0
    for key, (p, d, slide, note) in slides.items():
        a, b = edge_ends(key)
        rel = n_all[6 * idx[b]:6 * idx[b] + 6, :] \
            - n_all[6 * idx[a]:6 * idx[a] + 6, :]
        if _twist_in_span(_relative_motion_span(rel), slide):
            edge[key] = ("prismatic", (p, d),
                         (note or "geo:") + "; the assembly blocks the turn "
                         "about the axis and leaves the slide along it "
                         "-> prismatic")
            n_slide += 1
        elif np.linalg.norm(rel) < 1e-6:
            held[key] = (idx[a], idx[b])
    # a pair with no first-order motion may still move a finite step (a
    # closed loop at a stationary pose): only one no step moves is fixed
    verdict = {}
    if held:
        judged = {i for pair in held.values() for i in pair}
        verdict = _lock_moves_beyond_first_order(
            len(idx), list(cons) + [c for _, c in held_out], held,
            set(welded) - judged)
    n_fixed = 0
    for key in sorted(held, key=lambda k: tuple(sorted(k))):
        if not _probe_locks(key, *verdict[key]):
            continue
        edge[key] = ("fixed", None,
                     (slides[key][3] or "geo:") + "; the assembly blocks "
                     "the turn about the axis, and the mates the global "
                     "solve leaves out hold the slide along it -> fixed")
        rigid.add(key)
        n_fixed += 1
    return n_slide, n_fixed


# The global solve factors a matrix of six columns a body: the most bodies it
# takes on, to keep builds bounded.
_GLOBAL_SOLVE_MAX_BODIES = 400


def _system_frame(cons):
    """The :class:`MateFrame` the rows of a system of finite forms ``cons``
    (``(ia, ib, form)``) are counted in."""
    return frame_of_forms(form for _ia, _ib, form in cons)


def _svd_rows(A):
    """Singular values and ALL right singular vectors of ``A``.

    Parameters
    ----------
    A : numpy.ndarray
        ``(m, n)`` matrix.

    Returns
    -------
    tuple
        As :func:`numpy.linalg.svd`, ``vt`` always ``(n, n)``.  A matrix with
        more rows than columns is not given its ``(m, m)`` left vectors,
        which nothing reads and which a large assembly cannot hold.
    """
    if not len(A):
        return None, np.zeros(0), np.eye(A.shape[1])
    return _svd(A, full_matrices=A.shape[0] < A.shape[1])


def _named_con(first, second, form, idx):
    """The entry ``(ia, ib, form)`` of a form stored with part names, by
    ``idx``.  A form tying three parts is None when one of them is not in
    ``idx`` or it ties no two of their numbers (see :func:`_con_remap`)."""
    if form[0] != "m":
        return idx[first], idx[second], form
    terms = tuple((sign, fa, fb, f) for sign, fa, fb, _, f in form[1])
    return _con_remap((first, second, ("m", terms)), idx.get)


def _global_solve_bodies(idx, forms, ties):
    """Number the parts of a large assembly by the body they belong to.

    Parts whose own mates hold them together cannot move against each other,
    so the global solve loses no motion by giving them one set of columns.  A
    screw is not one with the part it is welded to: it may spin in its hole,
    and the solve must see that it holds no turn.

    Parameters
    ----------
    idx : dict
        Part name -> its own number.
    forms : dict
        Edge -> ``(row, (first part, second part, finite form))`` of each
        mate in the global system (see :func:`mate_form_ends`).
    ties : list of tuple
        ``(edge, the same)`` of the mates between three parts.

    Returns
    -------
    dict
        Part name -> the number of its body.
    """
    cons = [_named_con(first, second, form, idx)
            for own in (*forms.values(), [entry for _, entry in ties])
            for _, (first, second, form) in own]
    body = _lock_probe_rigid_bodies([c for c in cons if c is not None])
    return {n: body.get(i, i) for n, i in idx.items()}


def _blocks(pairs):
    """Split a graph where a single node holds two sides together.

    Parameters
    ----------
    pairs : iterable of tuple
        ``(a, b)`` edges between sortable nodes, ``a != b``.

    Returns
    -------
    list of list
        The nodes of each biconnected component, sorted; two components share
        at most one node, and the ends of every edge share one component.
    """
    near = {}
    for a, b in pairs:
        near.setdefault(a, set()).add(b)
        near.setdefault(b, set()).add(a)
    order, low, out = {}, {}, []
    for start in sorted(near):
        if start in order:
            continue
        order[start] = low[start] = len(order)
        path, passed = [(start, None, iter(sorted(near[start])))], [start]
        while path:
            node, parent, rest = path[-1]
            for nb in rest:
                if nb == parent:
                    continue
                if nb in order:
                    low[node] = min(low[node], order[nb])
                    continue
                order[nb] = low[nb] = len(order)
                passed.append(nb)
                path.append((nb, node, iter(sorted(near[nb]))))
                break
            else:
                path.pop()
                if parent is None:
                    continue
                low[parent] = min(low[parent], low[node])
                if low[node] >= order[parent]:
                    cut = passed.index(node)
                    out.append(sorted([parent, *passed[cut:]]))
                    del passed[cut:]
    return out


def _globally_locked(note):
    """The joint of a pair that moves by its own mates but not in the assembly."""
    return ("fixed", None,
            (note or "geo:") + "; globally locked (pairwise "
            "free, but no assembly-wide motion moves this "
            "pair -- matches the SolidWorks drag solve)")


def _global_solve_systems(body, adjacency, edge, ties):
    """Cut a large assembly into systems that can be solved one by one.

    Two sides that meet in a single body put no condition on each other, so
    the motions of each side are those it has alone.  A mate between three
    parts is a condition on all their bodies at once: it keeps them in one
    system and goes with that system, not with the edge it is filed under,
    whose two parts may be one body.

    Parameters
    ----------
    body : dict
        Part name -> the number of its body.
    adjacency : dict
        ``frozenset((a, b)) -> mate record``.
    edge : dict
        ``frozenset((a, b)) -> (joint_type, axis, note)``.
    ties : list of tuple
        The mates between three parts (see :func:`_solve_globally`).

    Returns
    -------
    tuple of list
        ``(part name -> number, edges, ties)`` of the systems to solve, and
        ``(number of parts, number of bodies, edges)`` of those with too many
        bodies.
    """
    between = {}
    for key in edge:
        a, b = (body[n] for n in key)
        rec = adjacency.get(key, {})
        if a != b and not _person_stated(rec):
            between.setdefault((min(a, b), max(a, b)), []).append(key)
    tied = []                                # (bodies it ties, tie)
    for tie in ties:
        terms = tie[1][1][2][1]
        # a part outside the assembly solved: _named_con drops the tie
        if any(n not in body for t in terms for n in t[1:3]):
            continue
        ends = sorted({body[n] for t in terms if body[t[1]] != body[t[2]]
                       for n in t[1:3]})
        if ends:
            tied.append((ends, tie))
            for pair in itertools.combinations(ends, 2):
                between.setdefault(pair, [])
    members = {}
    for n in sorted(body):
        members.setdefault(body[n], []).append(n)
    inside = {}                              # body -> the systems it is in
    blocks = _blocks(between)
    for i, block in enumerate(blocks):
        for b in block:
            inside.setdefault(b, set()).add(i)
    keys_of = [[] for _ in blocks]
    for (a, b), keys in between.items():
        keys_of[min(inside[a] & inside[b])].extend(keys)
    ties_of = [[] for _ in blocks]
    for ends, tie in tied:
        ties_of[min(set.intersection(*(inside[b] for b in ends)))].append(tie)
    systems, skipped = [], []
    for block, keys, own in zip(blocks, keys_of, ties_of):
        part = {n: i for i, b in enumerate(block) for n in members[b]}
        if len(block) > _GLOBAL_SOLVE_MAX_BODIES:
            skipped.append((len(part), len(block), keys))
        else:
            systems.append((part, keys, own))
    return systems, skipped


def _orientation_only(types):
    """Whether an edge's mate types only set an orientation (a display pose).

    PARALLEL/ANGLE and nothing else carry no position, only a chosen pose
    (a hinge arm held parallel to a cover): the global solve leaves them
    out, and no slide is held still by them.
    """
    return bool(types) and set(types) <= {"PARALLEL", "ANGLE"}


# A build with more hinges the CAD's mates hold still than this summarises
# them in one warning.
_HELD_HINGES_LISTED = 5


def _fix_slides_the_mates_hold(edge, adjacency, motions):
    """Fix the slides the whole assembly's mates lock; find such hinges.

    The global solve leaves some mates out (clocking mates, resting
    contacts, see :func:`_demote_globally_locked`), so a pair only those
    hold still keeps its pairwise joint.  Every movable joint the mates
    alone gave is asked once more with them counted (:func:`_held_still`).
    A locked slide becomes fixed; whether it also welds its two parts
    together is :func:`_welds_keeping_hinges`'s answer.  A hinge stays as it
    is.  A stated joint (:func:`_stated_joint`: joints.yaml, a limit mate, a
    CAD reference axis, ...) is not asked, nor a joint of a part in a
    coupling (gear, rack, screw).

    Parameters
    ----------
    edge : dict
        ``frozenset((a, b)) -> (joint_type, axis, note)``; updated in place.
    adjacency : dict
        ``frozenset((a, b)) -> mate record``.
    motions : AssemblyMotions
        The systems the global solve ran.

    Returns
    -------
    slides : dict
        ``key -> (joint_type, axis)`` the mates of each slide made fixed
        gave it: its role, which the mirror fallback lends its twins.
    hinges : set of frozenset
        The hinges the mates hold still.
    """
    coupled = {n for key, rec in adjacency.items()
               if set(rec.get("types") or []) & _COUPLING_MATES for n in key}
    asked = {}
    for key in sorted(edge, key=lambda k: tuple(sorted(k))):
        jt, ax, _note = edge[key]
        if not is_single_dof(jt) or ax is None or key & coupled:
            continue
        if _stated_joint(adjacency.get(key, {})) is not None:
            continue
        asked[key] = (jt, *edge_ends(key))
    slides, hinges = _held_still(motions, asked)
    roles = {}
    for key in sorted(slides, key=lambda k: tuple(sorted(k))):
        roles[key] = edge[key][:2]
        edge[key] = ("fixed", None, (edge[key][2] or "geo:") + _HELD_STILL_NOTE)
    return roles, hinges


# What a joint's note says when the mates of the whole assembly lock its slide.
_HELD_STILL_NOTE = ("; the mates of the whole assembly, the ones the global "
                    "solve leaves out included, lock the two parts -> fixed")


def _held_still(motions, joints):
    """The movable joints whose two parts the whole assembly's mates lock.

    The one place that decides what such a joint becomes: a slide is to be
    fixed, a hinge stays movable (the designer may want a hinge a mate
    happens to freeze; :func:`_warn_held_hinges` says so).  A pair the
    finite-step probe cannot tell is locked (:func:`_probe_locks`), as in
    the global solve; a pair no solve ran for keeps the joint
    (:meth:`AssemblyMotions.pairs_locked` answers None).
    One call asks all the joints at once.

    Parameters
    ----------
    motions : AssemblyMotions or None
        The systems the global solve ran; None answers "cannot tell".
    joints : dict
        ``key -> (joint_type, a, b)``: the movable joints to ask about.

    Returns
    -------
    slides, hinges : set
        The keys of the slides to be fixed, and of the hinges held still.
    """
    if motions is None or not joints:
        return set(), set()
    verdict = motions.pairs_locked(
        {key: (a, b) for key, (_jt, a, b) in joints.items()})
    slides, hinges = set(), set()
    for key, (jt, _a, _b) in joints.items():
        if verdict[key][0]:
            (slides if jt == "prismatic" else hinges).add(key)
    return slides, hinges


def _welds_keeping_hinges(edge, slides, tied):
    """The locked slides that may weld their two parts together.

    A slide the mates lock (:func:`_fix_slides_the_mates_hold`) is fixed.
    Welding it joins the rigid groups of its two parts, and that must never
    take a hinge away: when a hinge, or a chain of them, also joins those
    groups, the weld would close a ring through the hinge and the tree would
    drop the hinge from the export.  So a locked slide welds only when no
    ring of the rigid groups (``tied``), the movable hinges and the locked
    slides passes through both it and a hinge.  The others are no joint and
    no weld: the tree takes the hinge and leaves them as loop closures.

    All locked slides are decided together, on the whole graph: two slides
    may close a ring only together.  The answer depends on neither the names
    nor the order of the parts.

    Parameters
    ----------
    edge : dict
        ``frozenset((a, b)) -> (joint_type, axis, note)``.
    slides : set of frozenset
        The locked slides, fixed in ``edge``.
    tied : set of frozenset
        The edges that hold parts together into rigid groups.

    Returns
    -------
    set of frozenset
        The slides to weld.
    """
    root = {n: n for key in edge for n in key}

    def find(n):
        while root[n] != n:
            root[n] = root[root[n]]
            n = root[n]
        return n
    for key in tied:
        if key in edge:
            a, b = edge_ends(key)
            root[find(a)] = find(b)
    # each edge is a node of its own between its two groups, so that two
    # edges between the same two groups make a ring
    graph = nx.Graph()
    hinges = set()
    for key, (jt, _ax, _note) in edge.items():
        if key in slides or (is_rotary(jt) and key not in tied):
            a, b = edge_ends(key)
            node = ("edge", key)
            graph.add_edge(("group", find(a)), node)
            graph.add_edge(node, ("group", find(b)))
            if key not in slides:
                hinges.add(node)
    blocked = set()
    for block in nx.biconnected_components(graph):
        if len(block) > 2 and block & hinges:
            blocked.update(node[1] for node in block
                           if node[0] == "edge" and node[1] in slides)
    return set(slides) - blocked


def _warn_held_hinges(hinges, edge_info):
    """Warn of the hinges of the exported robot the CAD's mates hold still.

    ``hinges`` are the edges :func:`_held_still` found held;
    ``edge_info`` maps ``(child, parent)`` to the joints of the tree.  Only
    a tree joint that is still a hinge is named; more than
    :data:`_HELD_HINGES_LISTED` are summarised in one warning.
    """
    names = sorted(" -- ".join(sorted(pair)) for pair, info in edge_info.items()
                   if frozenset(pair) in hinges and is_rotary(info.get("type"))
                   and info.get("axis") is not None)
    if len(names) > _HELD_HINGES_LISTED:
        _report.note("cad", f"{len(names)} hinges stay movable although "
                            "the CAD's mates hold them still (e.g. "
                            f"{'; '.join(names[:3])})")
        return
    for name in names:
        _report.note("cad", f"{name}: the hinge stays movable although "
                            "the CAD's mates hold it still", subject=name)


class AssemblyMotions:
    """What the whole assembly lets two of its parts do, every mate counted.

    The global solve judges the edges as they stand; a later step that
    turns edges it left fixed into a moving joint (see
    ``tree._merge_group_edges``) asks here whether the assembly lets that
    joint move.  Each system the solve ran keeps its rows, the rows of the
    mates the solve leaves out (resting contacts, clocking mates: SolidWorks
    counts them) and their finite forms; the motions with all of them are
    worked out once per system, when first asked.
    """

    def __init__(self, why_none="", poses=frozenset()):
        # [idx, A, held_out, cons, welded, {with poses: N}, held keys,
        #  {welded: finite steps}]
        self._systems = []
        self._skipped = set()
        self._why_none = why_none or "the global solve did not run"
        self._poses = frozenset(poses)    # display-pose edges (see
                                          # :func:`_orientation_only`)

    def add_system(self, idx, A, held_out, cons, welded, held_keys=()):
        """Keep one solved system (see :func:`_solve_globally`).

        ``held_keys`` names the edge of each row of ``held_out``.
        """
        held_keys = list(held_keys) or [None] * len(held_out)
        self._systems.append([idx, A, held_out, cons, welded, {}, held_keys,
                              {}])

    def _system_of(self, a, b):
        """The system holding both parts, or ``(None, why)``."""
        system = next((s for s in self._systems
                       if a in s[0] and b in s[0]), None)
        if system is not None:
            return system, ""
        if a in self._skipped and b in self._skipped:
            return None, ("the global solve was skipped for these parts "
                          "(too many bodies in one loop)")
        return None, self._why_none

    def _held(self, system, poses):
        """``(row, finite form)`` of the left-out mates counted."""
        return [h for h, k in zip(system[2], system[6])
                if poses or k not in self._poses]

    def _motions(self, system, poses):
        """First-order motions of a system, every left-out mate counted
        (the display poses only when ``poses``); worked out once."""
        if not any(k in self._poses for k in system[6]):
            poses = True              # the same rows either way
        cache = system[5]
        if poses not in cache:
            rows = [system[1]] + [r for r, _ in self._held(system, poses)]
            cache[poses] = _system_frame(system[3]).nullspace(
                np.vstack(rows))[1]
        return cache[poses]

    def pairs_locked(self, pairs):
        """Which pairs the mates of the whole assembly lock.

        Every mate counts, the ones the global solve leaves out included,
        except orientation-only edges (a display pose).  One solve and one
        finite-step check a system answer for all the pairs in it.

        Parameters
        ----------
        pairs : dict
            ``key -> (a, b)`` part names.

        Returns
        -------
        dict
            ``key -> (locked, why)``: True when no first-order motion moves
            the pair and no finite step does
            (:func:`_lock_moves_beyond_first_order`, read by
            :func:`_probe_locks`); False when one does; None when it cannot
            be told (the solve did not run or was skipped for the parts).
            ``why`` says why for None.
        """
        out, still = {}, {}
        for key, (a, b) in pairs.items():
            system, why = self._system_of(a, b)
            if system is None:
                out[key] = (None, why)
                continue
            idx = system[0]
            ia, ib = idx[a], idx[b]
            if ia == ib:
                out[key] = (True, "")
                continue
            n_all = self._motions(system, poses=False)
            rel = n_all[6 * ib:6 * ib + 6, :] - n_all[6 * ia:6 * ia + 6, :]
            if np.linalg.norm(rel) >= 1e-6:
                out[key] = (False, "")
                continue
            still.setdefault(id(system), (system, {}))[1][key] = (ia, ib)
        for system, held in still.values():
            judged = {i for pair in held.values() for i in pair}
            probe = self._probe(system, frozenset(set(system[4]) - judged),
                                held.values())
            for key, (ia, ib) in held.items():
                out[key] = (_probe_locks(key, *probe(key, ia, ib)), "")
        return out

    def _probe(self, system, welded, asked):
        """The finite-step check of a system, every left-out mate but the
        display poses counted, as ``probe(key, ia, ib) -> (moves, why)``
        (see :func:`_lock_moves_beyond_first_order`).

        The groups of bodies the mates tie to the ``asked`` pairs are
        stepped together once and kept: a further question about pairs in
        groups already stepped costs only the pairs asked.  ``welded`` is
        the parts welded as fasteners; none may be a part of a pair asked.
        """
        kept = system[7]
        if welded not in kept:
            idx, cons = system[0], system[3]
            n = len(set(idx.values()))
            every = _lock_probe_hold_welded(
                list(cons) + [c for _, c in self._held(system, False)],
                welded)
            body = _lock_probe_rigid_bodies(every)
            pts = {}
            for a, b, f in every:
                if f[0] == "t":
                    pts.setdefault(frozenset((a, b)), []).append(f[2])
            bcons = [c for c in (_con_remap(c, body.get) for c in every)
                     if c is not None]
            kept[welded] = (n, body, pts, bcons,
                            _lock_probe_groups(n, bcons), {})
        n, body, pts, bcons, root, runs = kept[welded]
        need = {root[body.get(i, i)] for pair in asked for i in pair}
        run = next((r for groups, r in runs.items() if need <= groups), None)
        if run is None and need:
            run = runs[frozenset(need)] = _lock_probe_run(
                bcons, [i for i in range(n) if root[i] in need])

        def probe(key, ia, ib):
            a, b = body.get(ia, ia), body.get(ib, ib)
            if a == b:
                return False, ""
            return _lock_probe_answer(
                run, bcons, {key: (a, b)},
                {key: pts.get(frozenset((ia, ib)), [])})[key]
        return probe

    def add_skipped(self, names):
        """Mark parts of a system the global solve did not solve."""
        self._skipped.update(names)

    def joint_moves(self, a, b, jtype, axis):
        """Whether the assembly lets part ``b`` move against ``a`` by a joint.

        Parameters
        ----------
        a, b : str
            The two parts.
        jtype : str
            ``revolute``, ``continuous`` or ``prismatic``.
        axis : tuple
            ``(point, direction)`` of the joint.

        Returns
        -------
        tuple
            ``(moves, why)``: True when the assembly's first-order motions,
            with the left-out mates counted, hold the joint's motion between
            the two parts, or when the pair has no first-order motion and a
            finite step of the assembly moves it
            (:func:`_lock_moves_beyond_first_order`); False when they do
            not; None when it cannot be told (the solve was skipped for
            these parts, or did not run, or the probe cannot tell).  ``why``
            says why for False and None.
        """
        system, why = self._system_of(a, b)
        if system is None:
            return None, why
        idx, _, held_out, cons, welded = system[:5]
        ia, ib = idx[a], idx[b]
        if ia == ib:
            return False, "the assembly holds the two parts as one body"
        n_all = self._motions(system, poses=True)
        p = np.asarray(axis[0], float)
        d = np.asarray(axis[1], float)
        d = d / np.linalg.norm(d)
        xi = np.concatenate([np.zeros(3), d]) if jtype == "prismatic" \
            else np.concatenate([d, -np.cross(d, p)])
        rel = n_all[6 * ib:6 * ib + 6, :] - n_all[6 * ia:6 * ia + 6, :]
        if _twist_in_span(_relative_motion_span(rel), xi):
            return True, ""
        if np.linalg.norm(rel) >= 1e-6:
            return False, ("the mates of the whole assembly, the ones the "
                           "global solve leaves out included, leave the two "
                           "parts other motions, not this one")
        pair = {"pair": (ia, ib)}
        moves, why = _lock_moves_beyond_first_order(
            len(set(idx.values())), list(cons) + [c for _, c in held_out],
            pair, set(welded) - {ia, ib})["pair"]
        if moves:
            return True, ""
        if moves is None:
            return None, (f"the finite-step check cannot tell whether the "
                          f"assembly lets it move ({why})")
        return False, ("the mates of the whole assembly, the ones the global "
                       "solve leaves out included, lock the two parts")


def _solve_globally(idx, keys, forms, ties, out_forms, welded, adjacency, edge,
                    rigid, count, motions=None, promoted=None,
                    still=frozenset()):
    """Judge the edges of one system by the motions it has as a whole.

    Parameters
    ----------
    idx : dict
        Part name -> the number of its body in this system.
    keys : list of frozenset
        The edges to judge.
    forms, out_forms : dict
        Edge -> ``(row, (first part, second part, finite form))`` of each of
        its mates (see :func:`mate_form_ends`): the mates of the
        assembly, and those left out of the solve.
    ties : list of tuple
        ``(edge, (None, (first part, second part, finite form)))`` of the
        mates between three parts that tie bodies of this system, whichever
        edge each is filed under.
    welded : set of str
        Parts the build welds as fasteners on every pair.
    adjacency : dict
        ``frozenset((a, b)) -> mate record``.
    edge : dict
        ``frozenset((a, b)) -> (joint_type, axis, note)``; updated in place.
    rigid : set of frozenset
        The edges that cannot move; added to.
    count : dict
        How many edges each rule changed; added to.
    motions : AssemblyMotions, optional
        Keeps this system for later questions.
    promoted : set of frozenset, optional
        The lone concentric slides this solve proves free and makes
        prismatic; added to.
    still : set of str, optional
        The parts that hold the whole assembly still (see
        :func:`_weld_idle_spinners`).
    """
    n_body = len(set(idx.values()))
    fasteners = welded
    loose = {idx[n] for n in idx if n not in welded}
    welded = {n for n in welded if n in idx and idx[n] not in loose}

    def system(entries):
        """The rows of the whole system, and their finite forms."""
        for key, (r6, (first, second, form)) in entries:
            con = _named_con(first, second, form, idx)
            if con is None:
                continue
            row = np.zeros(6 * n_body)
            if r6 is None:              # a form tying three parts
                for sign, fa, fb, t6, _ in form[1]:
                    row[6 * idx[fa]:6 * idx[fa] + 6] -= sign * t6
                    row[6 * idx[fb]:6 * idx[fb] + 6] += sign * t6
            else:
                a, b = edge_ends(key)
                row[6 * idx[a]:6 * idx[a] + 6] = -r6
                row[6 * idx[b]:6 * idx[b] + 6] = r6
            yield key, row, con

    def of_keys(group):
        return [(key, entry) for key in keys for entry in group.get(key, ())]
    solved = list(system(of_keys(forms) + list(ties)))
    held = list(system(of_keys(out_forms)))
    held_out = [(row, con) for _, row, con in held]
    row_keys = [key for key, _, _ in solved]
    cons = [con for _, _, con in solved]     # finite forms of the rows
    A = np.asarray([row for _, row, _ in solved]).reshape(-1, 6 * n_body)
    rank, N, _s = _system_frame(cons).nullspace(A)  # (6n) x k, with rigid modes
    if motions is not None:
        motions.add_system(idx, A, held_out, cons,
                           {idx[n] for n in welded if n in idx},
                           [key for key, _, _ in held])
    candidates = {}
    for key in keys:
        a, b = edge_ends(key)
        arec = adjacency.get(key, {})
        if _person_stated(arec):
            continue                # authoritative: a limit mate or an
                                    # author-drawn reference axis
        rel = N[6 * idx[b]:6 * idx[b] + 6, :] - N[6 * idx[a]:6 * idx[a] + 6, :]
        if np.linalg.norm(rel) < 1e-6:
            if is_single_dof(edge[key][0]):
                candidates[key] = (idx[a], idx[b])
            else:
                rigid.add(key)
    # The nullspace above is first order: a pair at a stationary pose of a
    # closed loop has no first-order motion either, yet moves on both sides
    # of it.  Only a pair that a finite step of the assembly leaves still is
    # locked.
    judged = {i for pair in candidates.values() for i in pair}
    welded_idx = {idx[n] for n in welded if n in idx} - judged
    verdict = _lock_moves_beyond_first_order(
        n_body, cons, candidates, welded_idx) if candidates else {}
    for key in candidates:
        if not _probe_locks(key, *verdict[key]):
            count["stationary"] += 1
            continue
        rigid.add(key)
        edge[key] = _globally_locked(edge[key][2])
        count["demoted"] += 1
    spun = _weld_idle_spinners(edge, adjacency, idx, A, N, cons, row_keys,
                               {idx[n] for n in welded if n in idx}, rigid,
                               fasteners, still)
    count["spun"] += spun
    slides, stilled = _slide_turn_blocked_hinges(
        edge, adjacency, idx, A, N, cons, row_keys, held_out,
        {idx[n] for n in welded if n in idx}, rigid)
    count["slides"] += slides
    count["stilled"] += stilled
    # The reverse of demotion: classify_edge_geo welds a lone concentric-axis
    # slide to fixed because, edge-on-its-own, it cannot tell a linear guide
    # from a bolt's unmodelled face contact.  The assembly-wide solve CAN -- if
    # the pair still slides freely along that axis with EVERY mate accounted
    # for, it is a real prismatic (the Z gantry rides its rails), so promote it
    # back.  Tagged fasteners never reach here (their edge is already "fastener
    # welded fixed", a different note), so this won't resurrect the bolt forest.
    for key in keys:
        jt, _ax, note = edge[key]
        if jt != "fixed" or not note or "only axial slide" not in note:
            continue
        if key in rigid:
            continue                          # global solve says it's locked
        a, b = edge_ends(key)
        if a not in idx or b not in idx:
            continue
        cax = mate_relation(adjacency.get(key, {})).concentric_axis
        if cax is None:
            continue
        rel = N[6 * idx[b]:6 * idx[b] + 6, :] - N[6 * idx[a]:6 * idx[a] + 6, :]
        if not _axis_translation_is_free(rel, cax[1]):
            continue
        edge[key] = ("prismatic", cax,
                     "geo: concentric slide the global solve proves FREE "
                     "(linear guide, not a fastener) -> prismatic")
        if promoted is not None:
            promoted.add(key)


def _person_stated(rec):
    """The edge record carries a joint a person stated: a limit mate (or a
    declared joint, which the build writes the same way) or a reference axis
    drawn across the pair.  Its mates are known to be incomplete, and no
    step may demote its joint."""
    return bool(rec.get("limit_joint") or rec.get("reference_axis"))


def _demote_globally_locked(comps, adjacency, edge, still=frozenset()):
    """Replicate SolidWorks' GLOBAL drag solve.

    Pairwise mates can leave a rotation free while other paths through the
    assembly lock it (a cover hinge-mated to its twin but ALSO pinned to the
    frame on a different axis can rotate about neither).  Build the whole-
    assembly constraint system -- 6-DOF twist per component, every mate of
    every edge contributing rows on the RELATIVE twist of its pair -- and
    keep a movable edge only if the system's nullspace contains a motion in
    which that pair actually moves relative to each other.

    Returns ``(rigid, motions, slides, hinges)``: the edges the solve holds
    rigid, the :class:`AssemblyMotions` of the systems it solved, which
    later steps ask whether the assembly lets a pair move, and the slides
    and hinges the mates it leaves out hold still
    (:func:`_fix_slides_the_mates_hold`; the slides are fixed, not rigid:
    see :func:`_welds_keeping_hinges`).  ``still`` names the parts that
    hold the whole assembly still, which no idle spinner can be (see
    :func:`_weld_idle_spinners`)."""
    names = sorted({n for key in edge for n in key})
    if not names:
        return set(), AssemblyMotions("no part has a mate"), set(), set()
    idx = {n: i for i, n in enumerate(names)}
    path_of = {c.name: c.part_path for c in comps}
    # parts the build welds as fasteners on every pair they are mated in:
    # their own motions (a screw spinning in its hole) cannot move a pair
    mated, held = set(), set()
    for key, rec in adjacency.items():
        mated |= key
        if not mate_relation(rec).welded_fastener:
            held |= key
    welded = mated - held
    forms = {}                    # edge -> (its row of 6, finite form)
    ties = []                     # their rows (see _solve_globally)
    mirrored = set()              # the mates tying three parts, by content
    # the same of the edges left out below as clocking mates or
    # resting contacts: SolidWorks counts them, so they still judge a slide
    # the rest of the assembly leaves a hinge (_slide_turn_blocked_hinges)
    out_forms = {}
    poses = set()                 # the orientation-only edges among them
    for key, rec in adjacency.items():
        a, b = edge_ends(key)
        if a not in idx or b not in idx:
            continue
        # a SolidWorks limit mate IS a slider/hinge -- its DISTANCE/ANGLE mate
        # rows would (over-)constrain the global system and falsely lock the
        # mechanism, so keep them out (and never demote it, below).  An edge
        # the designer drew a reference axis across is the same kind of
        # statement, made by hand: the mates there are known to be incomplete.
        if _person_stated(rec):
            continue
        # CLOCKING mates encode a display pose, not structure, yet they
        # really do freeze the mechanism in SolidWorks.  Two shapes:
        #  - pure-alignment between two instances of the SAME part (wheel
        #    faces kept parallel) without any concentric; a LOCK mate of the
        #    CAD is no pose but makes the two copies one body, so it keeps
        #    its rows (a lock the build added stays out, as before);
        #  - orientation-only edges (PARALLEL/ANGLE and nothing else) --
        #    they carry no position at all, only a chosen pose (a hinge
        #    arm held parallel to the cover).
        # Keep both out of the global system so they cannot lock joints.
        types = set(rec.get("types") or [])
        left_out = False
        if path_of.get(a) and path_of.get(a) == path_of.get(b) \
                and "CONCENTRIC" not in types and not _cad_lock(rec):
            left_out = True
        if _orientation_only(types):
            left_out = True
            poses.add(key)
        # pure plane-on-plane edges (COINCIDENT and nothing else) BETWEEN
        # different sub-assembly instances are resting contacts, not
        # structure; through a loop they freeze real hinges (vial gripper:
        # the stopper ring resting on linkB welded the A<->B hinge).
        # WITHIN one instance a plane stack is deliberate construction
        # (mechanum's battery box spacers) and must keep its rows.
        if types and types <= {"COINCIDENT"}:
            inst_a = a.rsplit("/", 1)[0] if "/" in a else None
            inst_b = b.rsplit("/", 1)[0] if "/" in b else None
            if inst_a != inst_b:
                left_out = True
        try:
            recs = _dedup_geo(rec.get("mates") or [])
        except (KeyError, TypeError, ValueError) as e:
            # a malformed mate record: the edge is left out of the check,
            # and the build report says so
            _report.note("cad", f"the mates between {a} and {b} cannot be "
                                f"read ({e!r}); they are left out of the "
                                "global lock check")
            continue
        axes, flags = [], set()
        for m in recs:
            constraints, holder = _mate_constraints(m, axes, flags)
            ends = mate_form_ends(key, m, holder)
            for r6, form in constraints:
                (out_forms if left_out else forms).setdefault(
                    key, []).append((r6, (*ends, form)))
            # a mate that ties three parts holds no pair, whichever it is
            # filed under: it is solved once, never left out with the pair
            conds = mirror_constraints(m)
            content = (_mate_content(m, digits=9),
                       frozenset(m.get("owners") or ()))
            if not conds or content in mirrored:
                continue
            mirrored.add(content)
            for cond in conds:
                terms = tuple((sign, _owning_end(fa, names),
                               _owning_end(fb, names), r6, form)
                              for sign, fa, fb, (r6, form) in cond)
                ties.append(
                    (key, (None, (terms[0][1], terms[0][2], ("m", terms)))))
    if not forms and not ties:
        return set(), AssemblyMotions("no mate of the assembly has rows "
                                      "the global solve can read"), \
            set(), set()
    motions = AssemblyMotions(poses=poses)
    # (part -> number, edges to judge) of each system solved by itself
    systems = [(idx, list(edge), ties)]
    rigid = set()
    demoted = 0
    if len(names) > _GLOBAL_SOLVE_MAX_BODIES:
        body = _global_solve_bodies(idx, forms, ties)
        for key in edge:
            a, b = edge_ends(key)
            arec = adjacency.get(key, {})
            if body[a] != body[b] or _person_stated(arec):
                continue
            rigid.add(key)
            if is_single_dof(edge[key][0]):
                edge[key] = _globally_locked(edge[key][2])
                demoted += 1
        systems, skipped = _global_solve_systems(body, adjacency, edge, ties)
        for parts, n_body, keys in skipped:
            motions.add_skipped(n for k in keys for n in k)
            # nothing is proven here: what the pair's own mates say stands
            rigid.update(k for k in keys if not is_single_dof(edge[k][0])
                         and not _edge_is_weak(
                             edge[k], adjacency.get(k, {})))
            _report.say(f"      WARNING: global solve skipped for {parts} parts: "
                        f"they make {n_body} bodies in one loop, more than the "
                        f"{_GLOBAL_SOLVE_MAX_BODIES} it solves; a joint the rest "
                        f"of the assembly locks may stay movable")
    count = {"demoted": demoted, "stationary": 0, "spun": 0, "slides": 0,
             "stilled": 0}
    promoted = set()             # the concentric slides proven free
    for part, keys, tied in systems:
        _solve_globally(part, keys, forms, tied, out_forms, welded, adjacency, edge,
                        rigid, count, motions, promoted, still)
    held_still, held_hinges = _fix_slides_the_mates_hold(edge, adjacency,
                                                         motions)
    # a promoted slide the mates of the whole assembly lock is fixed now:
    # it is no longer a slide, so the twin-rail step below must not see it
    promoted -= set(held_still)
    if count["spun"]:
        _report.say(f"      global solve: {count['spun']} part(s) only spin about "
                    f"their own axis between parts the assembly holds together "
                    f"-> fixed")
    if count["slides"]:
        _report.say(f"      global solve: {count['slides']} hinge(s) cannot turn in "
                    f"the assembly, only slide along their axis -> prismatic")
    if count["stilled"]:
        _report.say(f"      global solve: {count['stilled']} hinge(s) can neither "
                    f"turn nor slide once the mates the solve leaves out are "
                    f"counted -> fixed")
    if count["demoted"]:
        _report.say(f"      global solve: {count['demoted']} pairwise-movable "
                    f"edge(s) are locked by the rest of the assembly")
    if count["stationary"]:
        _report.say(f"      global solve: {count['stationary']} pairwise-movable "
                    f"edge(s) only stop at the saved pose and move on either side "
                    f"of it -> kept movable")
    if held_still:
        _report.say(f"      global solve: {len(held_still)} slide(s) the mates "
                    f"of the whole assembly lock, the ones the solve leaves "
                    f"out included -> fixed")
    if promoted:
        _report.say(f"      global solve: {len(promoted)} concentric slide(s) "
                    f"are FREE in the assembly -> prismatic (linear guide, "
                    f"not a fastener)")
        # Two PARALLEL promoted slides off a common frame part, whose moving
        # ends are directly tied, are one carriage on twin rails (the gantry's
        # two rail holders): only ONE is the real DOF.  Weld the tie between
        # them rigid so the spanning tree keeps the carriage in one group and
        # drops the second rail as a loop closure -- otherwise the second
        # holder is a phantom slider that floats off when the gantry moves.
        prom = sorted(promoted, key=lambda k: tuple(sorted(k)))
        welded = 0
        for i in range(len(prom)):
            for j in range(i + 1, len(prom)):
                k1, k2 = prom[i], prom[j]
                common = k1 & k2
                if len(common) != 1:
                    continue
                frame = next(iter(common))
                c1 = next(iter(k1 - {frame}))
                c2 = next(iter(k2 - {frame}))
                d1 = np.asarray(edge[k1][1][1], float)
                d2 = np.asarray(edge[k2][1][1], float)
                if abs(float(d1 @ d2)) < 0.999:
                    continue                  # not the same rail direction
                tie = frozenset((c1, c2))
                # a mate that only relates the two slides ties no carriage
                if tie in edge and edge[tie][0] == "fixed" \
                        and tie not in rigid \
                        and not holds_no_pair(adjacency.get(tie, {})):
                    rigid.add(tie)
                    welded += 1
        if welded:
            _report.say(f"      global solve: {welded} twin-rail tie(s) welded "
                        f"rigid (one carriage, one slide DOF)")
    return rigid, motions, held_still, held_hinges


def _demote_coaxial_duplicates(edge, adjacency):
    """Within ONE expanded sub-assembly instance, several mate pairs can ride
    the same physical axis (output bearing + far-side flange of a servo, a
    bearing ring between a shaft and a pulley).  Those that add no freedom
    of their own are support bearings -- left movable they add phantom DOF
    and half the unit (servo body included) spins.

    Riding one line is not enough to be one joint: two jaws on one guide rod
    each slide by themselves, two fingers on one pin each turn.  Each line
    of an instance is looked at as a whole (:func:`_coaxial_line_fixes`):
    its edges stay movable as many times as the parts on it that are not
    loose bearing parts need to move against each other, and the others are
    fixed.  Of the edges that could be the joint, the largest-radius one
    (then the name) is kept, as before.  Where the mates do not tell a
    hinge's part from a bearing ring, the line keeps one edge, as before,
    and the report names the fixed ones.

    Only an axis that is a line (:func:`axis_has_line`) can be shared: a
    slide between plane mates has a direction but no line of its own.

    An edge shares a line only with edges of the same kind of motion (a
    slide is no support bearing of a hinge on its line), and a joint a
    person stated (:func:`_person_stated`) is never fixed here.

    Returns {key: (the joint type, the axis) it had} for the edges it
    fixed."""
    demoted = {}

    def prefix(name):
        return name.rsplit("/", 1)[0] if "/" in name else None

    def radius_of(key):
        radii = [r for m in adjacency.get(key, {}).get("mates", [])
                 if m.get("type") == "CONCENTRIC"
                 for r in (m.get("radii") or []) if r]
        return max(radii) if radii else 0.0

    def stated(key):
        return _person_stated(adjacency.get(key, {}))

    relations = {}

    def relation(key):
        if key not in relations:
            relations[key] = mate_relation(adjacency.get(key, {}))
        return relations[key]

    groups = {}
    for key, (jt, ax, _note) in edge.items():
        if not is_single_dof(jt) or ax is None:
            continue
        prefs = {prefix(n) for n in key}
        if len(prefs) != 1 or None in prefs:
            continue                      # only inside one expanded instance
        groups.setdefault(next(iter(prefs)), []).append(key)

    graph = nx.Graph()
    graph.add_edges_from((*edge_ends(k), {"key": k}) for k in edge)

    for _pref, keys in groups.items():
        keys[:] = sort_tied(keys, lambda k: (-radius_of(k), *sorted(k)))
        lines = []                        # (point, direction, rotary, keys)
        for key in keys:
            jt, ax, _note = edge[key]
            if not axis_has_line(ax):
                continue                  # a slide between planes: no line
            p = np.asarray(ax[0], float)
            d = np.asarray(ax[1], float)
            kind = is_rotary(jt)
            on = next((members for lp, ld, lk, members in lines
                       if lk == kind and abs(float(d @ ld)) > 1.0 - 1e-6
                       and np.linalg.norm(np.cross(p - lp, ld)) < 1e-4), None)
            if on is None:
                lines.append((p, d, kind, [key]))
            else:
                on.append(key)
        for p, d, kind, line_keys in lines:
            if len(line_keys) < 2:
                continue
            fixes = _coaxial_line_fixes(graph, relation, (p, d), line_keys,
                                        kind, stated)
            for key in line_keys:
                if key not in fixes:
                    continue
                jt, ax, note = edge[key]
                edge[key] = ("fixed", None,
                             (note or "geo:") + "; coaxial support bearing "
                             "of an existing joint -> fixed")
                demoted[key] = (jt, ax)
                if fixes[key] == "unclear":
                    a, b = edge_ends(key)
                    _report.note(
                        "cad", f"{a} -- {b}: a hinge on the line of "
                        f"{' -- '.join(edge_ends(line_keys[0]))}; its mates "
                        f"do not tell it from a bearing ring -> fixed; a "
                        f"joints: row (parent: {a}, child: {b}, type: {jt}) "
                        f"makes it movable", subject=f"{a} -- {b}")
    return demoted


def _coaxial_line_fixes(graph, relation, line, keys, rotary, stated):
    """The edges of one line of one instance that add no freedom.

    ``keys`` are the movable edges of one kind on ``line`` (point,
    direction), the one to keep first.

    - The bodies on the line are the parts its edges join, parts joined to
      each other by any other edge (``graph``) taken as one body.  Two edges
      between the same two bodies close onto one joint (the far-side flange
      of a servo).  A ring's bearing on the line in another instance (the
      shaft of the assembly above) does not make ring and shaft one body: it
      is the joint itself, and the ring would count as the shaft and give a
      second hinge in series.
    - A body is loose when everything that holds it, welded fasteners
      aside, is a bearing on the line
      (:meth:`~..mate_relation.MateRelation.is_bearing_of`) or leaves the
      turn about it free (a face it rests on across the line): a ring,
      spacer, bush or flange that carries nothing off the line.  What the body
      across a bearing carries is not carried by it.  On a slide no body is
      loose: each one's turn is stopped by the mate that makes its edge a
      slide.
    - A loose body adds no freedom: it goes with a neighbour.  So of the
      bodies that are not loose, each set connected through the line's
      edges keeps one edge fewer than it has bodies; the edges kept are the
      first in ``keys`` that do it, the others are fixed.
    - When the line's edges join no two bodies that are not loose, the
      first edge is kept and the others are fixed, as before.  When every
      body is loose, the mates do not tell which part is the moving one, and
      an edge so fixed that joins two bodies no edge before it joins is
      answered ``"unclear"``.

    ``graph`` holds each edge's key as its ``key``.  ``relation`` gives
    the :class:`~..mate_relation.MateRelation` of an edge, ``stated``
    whether a person stated it: such an edge is never fixed.
    Returns ``{key: "bearing" or "unclear"}`` of the edges fixed.
    """
    own = set(keys)
    axes = JointAxes([line])

    def on_line(key):
        rel = relation(key)
        return (key in own or rel.is_bearing_of(axes)
                or rel.turns_about(line) is True or rel.welded_fastener)

    parts = {n for k in keys for n in k}
    turning = {key for n in parts for _n, _m, key in graph.edges(n, data="key")
               if rotary and on_line(key) and not relation(key).welded_fastener}
    rest = nx.restricted_view(graph, [], [edge_ends(k) for k in own | turning])
    body_of, loose = {}, []
    for part in sorted(parts):
        if part in body_of:
            continue
        body = nx.node_connected_component(rest, part)
        for n in body & parts:
            body_of[n] = len(loose)
        held_by = (key for n in body for _n, _m, key
                   in graph.edges(n, data="key"))
        loose.append(rotary and all(on_line(key) for key in held_by))
    moving = loose.count(False)

    def bodies(key):
        return [body_of[n] for n in edge_ends(key)]

    fixes = {}
    joined = nx.utils.UnionFind(range(len(loose)))
    reach = nx.utils.UnionFind(range(len(loose)))
    for key in keys:
        reach.union(*bodies(key))
    if len({reach[b] for b, lo in enumerate(loose) if not lo}) == moving:
        for key in keys:
            a, b = (joined[x] for x in bodies(key))
            joined.union(a, b)
            if key == keys[0] or stated(key):
                continue
            fixes[key] = "unclear" if moving == 0 and a != b else "bearing"
        return fixes
    # a body without a moving one is welded to its neighbour, the last edge
    # first, while it does not weld two moving bodies together ...
    held = nx.utils.UnionFind(range(len(loose)))
    has_moving = {b: not lo for b, lo in enumerate(loose)}
    for key in reversed(keys):
        if stated(key):
            continue
        a, b = (held[x] for x in bodies(key))
        if a == b or not (has_moving[a] and has_moving[b]):
            held.union(a, b)
            has_moving[held[a]] = has_moving[a] or has_moving[b]
            fixes[key] = "bearing"
    # ... and of the edges left between two of them, one per pair stays
    for key in sorted((k for k in keys if k not in fixes),
                      key=lambda k: not stated(k)):
        a, b = (joined[held[x]] for x in bodies(key))
        if a == b and not stated(key):
            fixes[key] = "bearing"
        joined.union(a, b)
    return fixes


# Mirror twins whose reflected axes pass farther apart than this (m) turn
# about different lines of the part.
_MIRROR_LINE_TOL = 1e-4


def _shared_instances(a, b):
    """How many enclosing sub-assembly instances the component names ``a``
    and ``b`` (``inst-1/inner-2/part-1``) have in common."""
    pa, pb = a.split("/")[:-1], b.split("/")[:-1]
    n = 0
    for x, y in zip(pa, pb):
        if x != y:
            break
        n += 1
    return n


def _mirror_axis_fallback(comps, edge_info, inherit_type=False,
                          sources=None, motions=None, roles=None):
    """Give a mate-less child the joint of its mated twin.

    A SolidWorks mirror-feature copy or pattern copy carries no mates, so its
    edge reaches here with no axis (and, in the auto tree, no joint type).  But
    the SAME part is a real joint on the original side: the axis is a feature of
    that part, identical in the part's own frame, so reflect each twin's axis
    into this child's pose -- ``ax = W_child . W_twin^-1 . ax_twin`` -- and
    accept it when every same-part twin AGREES up to sign -- and, for a turn,
    on the axis LINE too (four identical wheels share one spin axis; a part
    used in unrelated roles, or turning about a different line in each, stays
    ambiguous and is left untouched).  The nearest twin gives the sign.  With
    ``inherit_type`` the twin's joint TYPE is copied too
    (the auto tree has no mate to type the copy, so a mirrored revolute would
    otherwise weld as a fixed link).

    ``sources`` maps an edge ``(child, parent)`` to the axis its child
    lends its twins; by default the edge's own ``axis``.  The configured
    tree passes the axis its mates give, so that a twin's row type (a
    floating row has no axis) does not decide whether the others get one.

    ``motions`` (:class:`AssemblyMotions`) is asked about the copied types
    as about every other movable joint (:func:`_held_still`): a slide copied
    onto two parts the whole assembly's mates lock stays fixed.  ``roles``
    maps an edge ``(child, parent)`` the mates' lock made fixed to the
    ``(joint_type, axis)`` its own mates gave it
    (:func:`_fix_slides_the_mates_hold`): it lends its twins that joint, as
    it did before the lock, and takes none from them."""
    roles = roles or {}
    by_name = {c.name: c for c in comps}
    if sources is None:
        sources = {key: info["axis"] for key, info in edge_info.items()}
    sources = {**sources, **{key: role[1] for key, role in roles.items()
                             if key in edge_info}}
    axis_by_child = {ch: sources[(ch, pa)] for (ch, pa) in edge_info
                     if sources.get((ch, pa)) is not None}
    type_by_child = {ch: roles.get((ch, pa), (edge_info[(ch, pa)].get("type"),
                                              None))[0]
                     for (ch, pa) in edge_info
                     if sources.get((ch, pa)) is not None}
    # The twins of each part, grouped once (in axis_by_child's order, which
    # the sort below breaks no ties of), and each twin's inverse pose made
    # once: axis_by_child is fixed before the loop, so neither changes as
    # children get their axes.  None marks a singular pose.
    twins_of_part = {}
    for ch in axis_by_child:
        if by_name.get(ch):
            twins_of_part.setdefault(by_name[ch].part_path, []).append(ch)
    inv_of = {}

    def _inv_world(ch):
        if ch not in inv_of:
            try:
                inv_of[ch] = np.linalg.inv(
                    np.asarray(by_name[ch].world, float))
            except np.linalg.LinAlgError:
                inv_of[ch] = None
        return inv_of[ch]

    inherited = {}                        # (child, parent) -> twins' type
    for (child, parent), info in edge_info.items():
        if info.get("axis") is not None or info.get("declared") \
                or (child, parent) in roles:
            continue
        # the child's OWN mates hold it rigid (a bolted mount, a fully
        # constrained pair): that is evidence, where the twin is only an
        # analogy -- the same part bolted here and hinged elsewhere is two
        # roles, not a mirror copy
        if info.get("rigid"):
            continue
        cR = by_name.get(child)
        if cR is None or not cR.part_path:
            continue
        if cR.is_fastener:
            continue          # hardware welds fixed -- no twin spin axis to copy
        # a part RIGIDLY fixed onto its OWN same-part twin rides that twin's
        # joint (the gantry's two rail holders are one carriage on one slide);
        # inheriting a second copy of the joint here would double the DOF and
        # the part would float off when the real joint moves -- leave it fixed.
        pR = by_name.get(parent)
        if info.get("type") == "fixed" and pR is not None \
                and pR.part_path == cR.part_path:
            continue
        # the nearest twin first: the one sharing the most of the child's
        # instance path (the other finger of the same gripper), then by name.
        # Twins that agree only up to sign give the sign of the first, so
        # their order must not depend on which other instances are
        # expanded; dict order did, and keeping one sub-assembly whole
        # turned joints in another one around.
        sibs = sorted((ch for ch in twins_of_part.get(cR.part_path, ())
                       if ch != child),
                      key=lambda ch: (-_shared_instances(child, ch), ch))
        cands = []
        WR = np.asarray(cR.world, float)
        agree = True
        for s in sibs:
            inv = _inv_world(s)
            if inv is None:
                continue
            T = WR @ inv
            axS = axis_by_child[s]
            pt = (T @ np.append(np.asarray(axS[0], float), 1.0))[:3]
            d = T[:3, :3] @ np.asarray(axS[1], float)
            nrm = float(np.linalg.norm(d))
            if nrm > 1e-9:
                cands.append((pt, d / nrm))
                # one twin off the first one's axis leaves the child
                # untouched whatever the others say: stop there
                if not abs(float(cands[0][1] @ cands[-1][1])) > 0.99:
                    agree = False
                    break
        if not cands or not agree:
            continue                      # siblings disagree -> truly ambiguous
        p0, d0 = cands[0]
        # a turn is about a LINE: twins turning about different lines of the
        # part (the same bracket hinged at either end) do not say which one
        # this copy turns about.  A slide's position does not matter.
        turns = any(type_by_child.get(s) != "prismatic" for s in sibs)
        if turns and not all(
                np.linalg.norm(np.cross(p - p0, d0)) < _MIRROR_LINE_TOL
                for p, _ in cands):
            continue
        # a support bearing's own mates gave it its joint type too: a twin
        # moving another way (a slide where it turns) is another role, not a
        # copy of this joint
        own_type = info.get("own_type")
        if own_type is not None and any(
                is_single_dof(type_by_child.get(s))
                and type_by_child[s] != own_type for s in sibs):
            continue
        # a support bearing fixed by _demote_coaxial_duplicates still has the
        # axis its own mates gave it.  When the twins turn about that same
        # line, the sign is its own: the first twin's sign changes when
        # another instance is kept whole and that twin goes with it.
        own = info.get("own_axis")
        if own is not None:
            po = np.asarray(own[0], float)
            do = np.asarray(own[1], float)
            do = do / float(np.linalg.norm(do))
            if abs(float(do @ d0)) > 0.99 and (
                    not turns
                    or np.linalg.norm(np.cross(po - p0, d0))
                    < _MIRROR_LINE_TOL):
                cands[0] = (po, do)
        info["axis"] = cands[0]
        info["mirrored_axis"] = True
        if inherit_type and not is_single_dof(info.get("type")):
            ttypes = {type_by_child[s] for s in sibs
                      if is_single_dof(type_by_child.get(s))}
            if len(ttypes) == 1:
                inherited[(child, parent)] = next(iter(ttypes))
    held, _hinges = _held_still(motions, {
        frozenset(pair): (jt, pair[1], pair[0])
        for pair, jt in inherited.items()})
    for pair, jt in inherited.items():
        info = edge_info[pair]
        if frozenset(pair) in held:
            info["note"] = (info.get("note") or "geo:") + (
                f"; its twins are {jt}, but" + _HELD_STILL_NOTE[1:])
            continue
        info["type"] = jt
        # the type changed: the range the old type had says nothing now
        info["lower"], info["upper"] = placeholder_range(jt)
        info["range_origin"] = placeholder_origin()
    return edge_info


def apply_reference_axis_overrides(comps, adjacency, reference_axes,
                                   assignments, cad_instances=None):
    """Let a CAD reference axis define ONE joint.

    Designers draw a reference axis exactly where the mates say least -- a
    joint whose constraints were never modelled.  The SW2URDF import routes
    already read these axes, but only as part of an all-or-nothing
    reconstruction of the WHOLE tree, which needs the add-in's naming or its
    payload; when any part of that fails, the axes are extracted and then
    ignored.  This is the partial form: one axis overrides one pair's verdict
    and every other edge keeps its inferred one.

    Which pair an axis belongs to has to be SAID, via ``axis_joints`` in the
    joint config::

        axis_joints:
          - {axis: knee_axis, parent: thigh-1, child: calf-1}

    The pair may have no mate at all -- the case where the constraint was
    forgotten outright, which is what a hand-drawn axis is usually for.
    Deriving the pair from the axis geometry is deliberately not attempted:
    an axis through a clevis passes through fork, pin and fork alike, so the
    geometry does not identify the joint.  That is also why the official
    add-in has the user assign each axis to a joint in a dialog.

    An entry's ends are read by :meth:`~..name_index.NameIndex.pair_end`;
    ``cad_instances`` (:func:`~..name_index.cad_instance_names`) tells it
    an instance of the CAD from a part moved into a sub-assembly.

    Returns the number of edges overridden.
    """
    axes = list(reference_axes or [])
    # no early return when the extract holds no axis: every axis_joints entry
    # must still be answered, or the pair is quietly left fixed
    index = NameIndex(comps, cad_instances=cad_instances)

    applied, notes = 0, []
    for entry in (assignments or []):
        entry = entry or {}
        name = str(entry.get("axis") or "").strip()
        pa = index.pair_end(str(entry.get("parent") or "").strip())
        ch = index.pair_end(str(entry.get("child") or "").strip())
        if not name or pa is None or ch is None:
            notes.append(f"axis_joints entry {entry!r} names an unknown "
                         "axis/parent/child")
            continue
        if pa == ch:
            # a 1-element frozenset is not an edge key: every consumer does
            # `a, b = edge_ends(key)` and would raise
            notes.append(f"axis_joints entry for {name!r} has the same parent "
                         "and child")
            continue
        line = next((_axis_line(ax) for ax in axes
                     if str(getattr(ax, "name", "")) == name), None)
        if line is None:
            notes.append(f"axis {name!r} is not a reference axis in this "
                         "extract (or its direction is degenerate)"
                         + ("" if axes else "; this extract holds no "
                            "reference axis at all"))
            continue
        key = frozenset((pa, ch))
        rec = adjacency.setdefault(key, {"types": [], "axis": None,
                                         "mates": []})
        rec["reference_axis"] = {"name": name, "axis": line}
        # a part locked to its sub-assembly only for having no mate now has
        # the joint its author drew: the lock must not compete with it
        for other in [k for k, r in adjacency.items()
                      if r.get("mate_less_lock") and k != key and k & key]:
            del adjacency[other]
        applied += 1
    if applied:
        print(f"      reference axes: {applied} joint(s) taken from "
              "author-drawn CAD reference axes")
    for msg in notes:
        _report.note("inferred", f"{msg}")
    # an axis nobody claimed is a hint the author left in the CAD: say it is
    # there rather than dropping it silently
    used = {str((e or {}).get("axis") or "").strip()
            for e in (assignments or [])}
    idle = sorted(str(getattr(ax, "name", "?")) for ax in axes
                  if str(getattr(ax, "name", "")) not in used)
    if idle:
        print(f"      note: {len(idle)} CAD reference axis/axes define no "
              "joint; assign one with axis_joints "
              "[{axis: <name>, parent: <part>, child: <part>}]: "
              + ", ".join(repr(x) for x in idle[:6])
              + (" ..." if len(idle) > 6 else ""))
    return applied
