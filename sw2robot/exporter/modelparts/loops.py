"""Loops and mimic: four-bar tracks, loop closures and automatic mimic."""

from __future__ import annotations

import numpy as np

from .. import report as _report
from ..joint_types import (
    RANGE_COMPUTED,
    RANGE_CONFIG,
    RANGE_NONE,
    can_mimic,
    has_range,
    is_movable,
    is_placeholder_end,
    is_rotary,
    is_single_dof,
    range_origin,
)
from ..jointcfg import row_range_origin
from ..jointref import JointIdentity, pair_key
from ..linalg import svd as _svd
from ..mate_relation import (
    _COUPLING_MATES,
    _con_rot,
    _con_trans,
    _perp_basis,
    canonical_sign,
    mate_relation,
    mirror_couplings,
    parallel_angle_mates,
    parallel_mate_holds,
    unmodelled_mates,
)
from ..state import edge_ends
from .hardware import on_motor_axis
from .limits import _carried_limit_misfit
from .records import safe_name
from .solver import _lock_probe_run
from .ties import pick_min


def _auto_mimic(comps, adjacency, parent_of, edge_info):
    """Couple joints that a RACKPINION/GEAR mate ties to a common component.

    A dual-rack gripper mates BOTH racks to the same pinion; each rack's
    nearest movable tree ancestor is one prismatic jaw joint.  Their absolute
    motions are equal and opposite, so the follower mimics the master with
    multiplier -1 (independent jaws) or -2 (jaw2 is a tree CHILD of jaw1, so
    its joint value is relative to jaw1).  Only prismatic pairs are coupled;
    gear ratios for revolute pairs need tooth/radius data we don't trust yet."""
    link_of = {c.name: c.link_name for c in comps}

    def movable_anchor(name):
        cur = name
        for par in _parent_chain(parent_of, name):
            info = edge_info.get((cur, par))
            if info and is_single_dof(info["type"]):
                return (cur, par)
            cur = par
        return None

    def ancestors(name):
        return _parent_chain(parent_of, name)

    def body(name):
        """The topmost component that no movable joint of the tree
        separates from ``name``: two components with the same one are one
        rigid body."""
        cur = name
        for par in _parent_chain(parent_of, name):
            info = edge_info.get((cur, par))
            if info and is_movable(info["type"]):
                break
            cur = par
        return cur

    partners = {}
    for key, rec in adjacency.items():
        if not (set(rec.get("types") or []) & _COUPLING_MATES):
            continue
        a, b = edge_ends(key)
        partners.setdefault(a, set()).add(b)
        partners.setdefault(b, set()).add(a)

    for common, parts in sorted((k, v) for k, v in partners.items()):
        if len(parts) != 2:
            continue
        q1, q2 = sorted(parts)
        j1, j2 = movable_anchor(q1), movable_anchor(q2)
        if not j1 or not j2 or j1 == j2:
            continue
        i1, i2 = edge_info[j1], edge_info[j2]
        if i1["type"] != "prismatic" or i2["type"] != "prismatic":
            continue
        if i1.get("axis") is None or i2.get("axis") is None:
            continue
        a1 = np.asarray(i1["axis"][1], float)
        a2 = np.asarray(i2["axis"][1], float)
        dot = float(a1 @ a2)
        if abs(dot) < 0.999:                  # racks must share the slide axis
            continue
        if j1[0] in ancestors(j2[0]):
            master, follower, mult = j1, j2, -2.0 * dot
        elif j2[0] in ancestors(j1[0]):
            master, follower, mult = j2, j1, -2.0 * dot
        else:
            master, follower, mult = j1, j2, -1.0 * dot
        _set_mimic(edge_info, link_of, master, follower, mult,
                   f"dual rack on {link_of.get(common, common)}")
    _mirror_mimic(comps, adjacency, edge_info, movable_anchor, ancestors,
                  body)


def _set_mimic(edge_info, link_of, master, follower, mult, why):
    """Make the joint ``follower`` a mimic of ``master`` times ``mult``,
    unless it already is one."""
    fi = edge_info[follower]
    if fi.get("mimic"):
        return
    mname = pair_key(link_of[master[1]], link_of[master[0]])
    fi["mimic"] = {"joint": mname, "multiplier": round(mult, 6),
                   "offset": 0.0}
    # the follower must be able to reach multiplier x the master's whole
    # range, otherwise it clamps mid-stroke and the coupling freezes; an
    # end the follower states itself stays, and limits the master
    # through the multiplier (couple_mimic_ranges)
    mi = edge_info[master]
    _fill_unstated(fi, sorted((mult * mi["lower"], mult * mi["upper"])),
                   (mi["lower"], mi["upper"]))
    note = fi.get("note") or "geo:"
    fi["note"] = note + f"; mimic {mname} x{round(mult, 3)} ({why})"


def _owning_comp(names, owner):
    """The component that owns a mate entity of ``owner`` (its name or a
    path below it), or None."""
    hits = [n for n in names
            if owner and (owner == n or owner.startswith(n + "/"))]
    return max(hits, key=len) if hits else None


def _mirror_mult(i1, i2, centre, normal, nested):
    """The multiplier that keeps joint 2 the mirror image of joint 1 about a
    plane of ``normal``, or None when the two joints are not mirrored by it.

    Two slides: joint 2 moves by the reflection of joint 1's motion; when
    it is joint 1's descendant (``nested``) its value is relative to it.
    Two hinges: the reflection of a turn about an axis is the opposite turn
    about the reflected axis, which must be joint 2's line.  ``centre``
    is a point of the plane.
    """
    n = np.asarray(normal, float)
    p1, a1 = (np.asarray(v, float) for v in i1["axis"])
    p2, a2 = (np.asarray(v, float) for v in i2["axis"])
    a1, a2 = a1 / np.linalg.norm(a1), a2 / np.linalg.norm(a2)
    m1 = a1 - 2.0 * float(a1 @ n) * n
    dot = float(m1 @ a2)
    if abs(dot) < 0.999:
        return None
    if i1["type"] == "prismatic" and i2["type"] == "prismatic":
        return float((m1 - a1) @ a2) if nested else dot
    if is_rotary(i1["type"]) and is_rotary(i2["type"]) and not nested:
        # the reflected line of hinge 1 must be hinge 2's line
        r = p1 - 2.0 * float((p1 - np.asarray(centre, float)) @ n) * n
        off = (r - p2) - float((r - p2) @ a2) * a2
        if np.linalg.norm(off) > 1e-4 * max(1.0, np.linalg.norm(p1 - p2)):
            return None
        return -dot
    return None


def _mirror_mimic(comps, adjacency, edge_info, movable_anchor, ancestors,
                  body):
    """Couple two joints a SYMMETRIC or WIDTH mate keeps mirror images of
    each other about a third part's plane
    (:func:`~..mate_relation.mirror_couplings`): two slides across the
    plane, or two hinges the plane mirrors.

    The mimic holds only while the plane stands still in the frame both
    joints move against: the part that owns the plane, the parent of the
    outer joint and, for two joints side by side, the parent of the other
    are one rigid body (``body``: no movable joint of the tree between
    them).  A plane that moves with a joint of its own, or with one of the
    two jaws, adds a motion no mimic of one joint on the other states.  Any
    such pair, or any other, stays as it is, and the build report lists the
    mate (report_unrepresented_couplings)."""
    link_of = {c.name: c.link_name for c in comps}
    names = list(link_of)
    seen = set()
    for key in sorted(adjacency, key=lambda k: tuple(sorted(k))):
        for mc in mirror_couplings(adjacency[key].get("mates")):
            q1, q2, qp = (_owning_comp(names, o)
                          for o in (mc.one, mc.other, mc.plane_owner))
            if q1 is None or q2 is None or qp is None:
                continue
            j1, j2 = movable_anchor(q1), movable_anchor(q2)
            if not j1 or not j2 or j1 == j2 or (j1, j2) in seen:
                continue
            i1, i2 = edge_info[j1], edge_info[j2]
            if i1.get("axis") is None or i2.get("axis") is None:
                continue
            if j2[0] in ancestors(j1[0]):
                j1, j2, i1, i2 = j2, j1, i2, i1
            nested = j1[0] in ancestors(j2[0])
            frames = {qp, j1[1]} if nested else {qp, j1[1], j2[1]}
            if len({body(f) for f in frames}) != 1:
                continue
            mult = _mirror_mult(i1, i2, mc.point, mc.normal, nested)
            if mult is None:
                continue
            seen.update({(j1, j2), (j2, j1)})
            _set_mimic(edge_info, link_of, j1, j2, mult,
                       f"mirrored about {link_of.get(q1, q1)} and "
                       f"{link_of.get(q2, q2)}'s symmetry plane")


def _is_stated(origin, end):
    """The ``end`` of a range with ``origin`` is stated by the CAD or the
    joint config: neither the placeholder nor worked out by the build."""
    src = ((origin or {}).get(end) or {}).get("source")
    return src not in (None, RANGE_NONE, RANGE_COMPUTED)


def _fill_unstated(info, span, over):
    """Give each end of ``info``'s range that nothing states the computed
    ``span``'s; a stated end keeps its value and origin.  ``over`` is the
    master's ``(lower, upper)`` that ``span`` was worked out over; it is
    kept as ``computed_over`` (:attr:`Joint.computed_over`)."""
    origin = dict(info.get("range_origin") or {})
    for end, value in zip(("lower", "upper"), span):
        if not _is_stated(origin, end):
            info[end] = value
            origin[end] = range_origin(RANGE_COMPUTED)[end]
    info["range_origin"] = origin
    info["computed_over"] = tuple(float(x) for x in over)


def _mimic_map(mimic):
    """``q_follower = f(q_master)`` of a resolved ``mimic``, and ``(a, b)``
    when it is the line ``a * q + b`` (else None)."""
    mult = float(mimic.get("multiplier", 1.0))
    off = float(mimic.get("offset", 0.0) or 0.0)
    poly = mimic.get("poly")
    if poly:
        coeffs = [float(c) for c in poly]
        return (lambda q: float(np.polyval(coeffs, q)) + off), None
    return (lambda q: mult * q + off), (mult, off)


def _compose(outer, inner):
    """``outer`` after ``inner``, both as :func:`_mimic_map` returns."""
    (fo, lo), (fi, li) = outer, inner
    line = None
    if lo is not None and li is not None:
        line = (lo[0] * li[0], lo[0] * li[1] + lo[1])
    return (lambda q: fo(fi(q))), line


_COUPLE_SAMPLES = 401

def _preimage(fmap, lo, hi, span):
    """The leader values in ``span`` whose follower value lies in
    ``[lo, hi]`` (either may be infinite), as ``(a, b)``; None when they
    leave no motion (none, or one value).

    Only the one stretch the drawn pose (leader value 0) can reach without
    leaving ``[lo, hi]``: a fitted polynomial, far outside the range it was
    fitted on, may come back into the limit, but the linkage cannot get
    there.  A drawn pose outside ``[lo, hi]`` (or ``span``) takes the
    stretch nearest it."""
    f, line = fmap
    if line is not None:
        a, b = line
        if abs(a) < 1e-15:
            return span if lo <= b <= hi else None
        ends = sorted(((lo - b) / a, (hi - b) / a))
        out = (max(span[0], ends[0]), min(span[1], ends[1]))
        return out if out[0] < out[1] else None
    # a polynomial coupling: sample the leader's span, then bisect each edge
    qs = np.linspace(span[0], span[1], _COUPLE_SAMPLES)

    def ok(q):
        return lo - 1e-12 <= f(q) <= hi + 1e-12
    inside = [i for i, q in enumerate(qs) if ok(q)]
    if not inside:
        return None

    def edge(good, bad):
        for _ in range(60):
            mid = 0.5 * (good + bad)
            good, bad = (mid, bad) if ok(mid) else (good, mid)
        return good
    # the connected stretch of samples around the drawn pose
    ref = min(range(len(qs)), key=lambda i: abs(qs[i]))
    near = min(inside, key=lambda i: (abs(i - ref), i))
    i0 = i1 = near
    while i0 > 0 and ok(qs[i0 - 1]):
        i0 -= 1
    while i1 < len(qs) - 1 and ok(qs[i1 + 1]):
        i1 += 1
    a = qs[i0] if i0 == 0 else edge(qs[i0], qs[i0 - 1])
    b = qs[i1] if i1 == len(qs) - 1 else edge(qs[i1], qs[i1 + 1])
    a, b = round(float(a), 9), round(float(b), 9)
    return (a, b) if a < b else None


def _image(fmap, span):
    """``(min, max)`` of the follower over the leader's ``span``."""
    f, line = fmap
    if line is not None:
        return tuple(sorted((f(span[0]), f(span[1]))))
    vals = [f(q) for q in np.linspace(span[0], span[1], _COUPLE_SAMPLES)]
    return round(min(vals), 9), round(max(vals), 9)


def computed_range(follower, master, span):
    """The range the build works out for ``follower`` over its ``master``'s
    ``span``: the one place that does, for the first build and for one
    from a joints.yaml alike.

    The linkage's own swing when the follower is a four-bar's
    (:attr:`Joint.swings`), else what its coupling drives it over.

    Parameters
    ----------
    follower : Joint
        A mimic follower, its master resolved to a joint id.
    master : str
        The id of the joint it mimics.
    span : tuple of float or None
        The master's ``(lower, upper)``; ``(None, None)`` for a master
        without ends (continuous).

    Returns
    -------
    dict or None
        ``{"lower", "upper", "origin", "tol"}`` as
        :func:`~..jointcfg.row_range_origin` takes it (``tol``: how far
        the same range worked out again may lie from the one the build
        wrote); ``lower``/``upper`` infinite for a follower that turns all
        the way round; None when nothing works it out (no swing over a
        master without ends, a linkage that cannot be followed).
    """
    swing = (follower.swings or {}).get(master)
    if swing is not None:
        got, tol = swing(*span), 1e-5
    elif span[0] is None or span[1] is None:
        return None
    else:
        fmap = _mimic_map(follower.mimic)
        # a polynomial's image is sampled; a line's is exact
        got, tol = _image(fmap, span), (1e-6 if fmap[1] else 1e-4)
    if got is None:
        return None
    return {"lower": got[0], "upper": got[1], "tol": tol,
            "origin": range_origin(RANGE_COMPUTED)["lower"]}


def _recorded_span(follower, master):
    """The master range ``follower``'s computed range was worked out over:
    the ``over`` its row's mimic records (:func:`~..jointcfg.write_template`),
    else, for a joints.yaml without it (an earlier release's), the master's
    range as the file gives it."""
    over = (follower.mimic or {}).get("over")
    if isinstance(over, (list, tuple)) and len(over) == 2 and all(
            isinstance(x, (int, float)) and not isinstance(x, bool)
            for x in over):
        return float(over[0]), float(over[1])
    if has_range(master.jtype) and master.lower is not None \
            and master.upper is not None:
        return master.lower, master.upper
    return None


def _restated_computed_ends(by_id, master_of):
    """Give back their computed origin to the follower range ends a joints.yaml
    restates.

    A build writes a follower's computed range into its row; read back,
    the row's ends are ``config``.  An end whose value is the one the build
    computes over the master range it was computed over
    (:func:`_recorded_span`, :func:`computed_range`) is the build's,
    restated (:func:`~..jointcfg.row_range_origin`), and is worked out
    again for the master's present range; any other value is a person's
    and limits the master.
    """
    for name, master in sorted(master_of.items()):
        fj = by_id[name]
        fo = dict(fj.range_origin or {})
        ends = [e for e in ("lower", "upper")
                if (fo.get(e) or {}).get("source") == RANGE_CONFIG]
        if not ends or fj.lower is None or fj.upper is None:
            continue
        span = _recorded_span(fj, by_id[master])
        known = None if span is None else computed_range(fj, master, span)
        if known is None:
            continue
        stated = row_range_origin(fj.lower, fj.upper, [known])
        hit = [e for e in ends if stated[e]["source"] == RANGE_COMPUTED]
        for end in hit:
            fo[end] = dict(stated[end])
        if hit:
            fj.range_origin = fo
            fj.computed_over = span


def _set_computed(fj, ends, got):
    """Give ``fj``'s computed ``ends`` the range ``got``; a follower that
    turns all the way round (infinite ``got``) has no range: it becomes
    continuous."""
    if not np.all(np.isfinite(got)):
        fj.jtype = "continuous"
        fj.lower = fj.upper = None
        fj.range_origin = fj.computed_over = None
        return
    got = dict(zip(("lower", "upper"), got))
    for end in ends:
        setattr(fj, end, round(float(got[end]), 9))


def couple_mimic_ranges(joints, keep=()):
    """Make every mimic chain's ranges agree: the one place that does.

    A follower's end that the CAD or the joint config states limits its
    leader through the coupling (any multiplier, a polynomial too, through
    chains of mimics and several followers), whichever joint leads; an end
    that is only the placeholder narrows nothing, and a leader's end whose
    source is in ``keep`` is never narrowed.  When the stated ranges leave
    no motion in common, it is reported and the ranges are left as they are.

    Then a follower's end the build computed (a rack's, a four-bar's) is
    worked out again, as what the leader's range drives it over, only when
    its master's range is no longer the one it was computed over
    (:attr:`Joint.computed_over`): a four-bar's sampled swing is exact, the
    image of its fitted polynomial is not.  Stated and placeholder ends
    stay.

    Parameters
    ----------
    joints : list of Joint
        The model's joints, mimic masters resolved to joint ids
        (:func:`resolve_mimic_masters`); ranges are changed in place.
    keep : collection of str
        Range sources (:data:`~..joint_types.RANGE_SOURCES`) whose ends
        stay exactly as given: ``RANGE_SW2URDF`` under ``sw2urdf_compat``,
        which reproduces the add-in's own export.
    """
    by_id = {j.name: j for j in joints}
    master_of = {j.name: str(j.mimic["joint"]) for j in joints
                 if j.mimic and j.mimic.get("joint")
                 and str(j.mimic["joint"]) in by_id}
    _restated_computed_ends(by_id, master_of)
    followers = {}
    for f, m in sorted(master_of.items()):
        followers.setdefault(m, []).append(f)
    roots = sorted(m for m in followers if m not in master_of)
    for root in roots:
        lead = by_id[root]
        if not has_range(lead.jtype):
            # a leader that turns round: its followers' computed ranges are
            # their whole swing
            for name in followers[root]:
                fj = by_id[name]
                computed = _computed_ends(fj)
                got = computed and computed_range(fj, root, (None, None))
                if got:
                    _set_computed(fj, computed, (got["lower"], got["upper"]))
                    if fj.range_origin is not None:
                        fj.computed_over = None
            continue
        if lead.lower is None or lead.upper is None:
            continue
        # every follower below the root with its map from the root's value,
        # masters before their followers
        chain, order = {}, []
        level = [(f, _mimic_map(by_id[f].mimic)) for f in followers[root]]
        while level:
            nxt = []
            for name, fmap in level:
                if name in chain:
                    continue
                chain[name] = fmap
                order.append(name)
                nxt += [(sub, _compose(_mimic_map(by_id[sub].mimic), fmap))
                        for sub in followers.get(name, ())]
            level = nxt
        origin = lead.range_origin or {}
        span = [lead.lower if not is_placeholder_end(origin, "lower")
                else -np.inf,
                lead.upper if not is_placeholder_end(origin, "upper")
                else np.inf]
        kept = {e for e in ("lower", "upper")
                if (origin.get(e) or {}).get("source") in keep}
        new_origin = {e: dict(origin[e]) for e in ("lower", "upper")
                      if origin.get(e)}
        empty, narrowed_by = None, {}
        for name in sorted(chain):
            fj = by_id[name]
            fo = fj.range_origin or {}
            flo = (fj.lower if fj.lower is not None
                   and _is_stated(fo, "lower") else -np.inf)
            fhi = (fj.upper if fj.upper is not None
                   and _is_stated(fo, "upper") else np.inf)
            if flo == -np.inf and fhi == np.inf:
                continue
            probe = span
            if not np.all(np.isfinite(probe)) and chain[name][1] is None:
                # a polynomial is sampled over a finite span: the leader's
                # own range, placeholder included, is where it was fitted
                probe = [lead.lower if span[0] == -np.inf else span[0],
                         lead.upper if span[1] == np.inf else span[1]]
            got = _preimage(chain[name], flo, fhi, tuple(probe))
            if got is None:
                empty = name
                break
            for i, end in ((0, "lower"), (1, "upper")):
                if end in kept:
                    continue
                if (got[i] > span[0]) if i == 0 else (got[i] < span[1]):
                    span[i] = got[i]
                    narrowed_by[end] = name
                    # the end follower whose stated end now bounds the leader
                    a = chain[name][1][0] if chain[name][1] else (
                        chain[name][0](got[1]) - chain[name][0](got[0]))
                    fend = end if a > 0 else ("upper" if end == "lower"
                                              else "lower")
                    if _is_stated(fo, fend):
                        new_origin[end] = dict(fo[fend])
        if empty is not None:
            _report.note(
                "cad",
                f"joint '{empty}' mimics a chain led by '{root}', but their "
                f"stated ranges leave no motion in common; the ranges are "
                f"left as they are -- fix a limit in the CAD or the joint "
                f"config", subject=empty)
            continue
        lo = lead.lower if span[0] == -np.inf else float(span[0])
        hi = lead.upper if span[1] == np.inf else float(span[1])
        if (lo, hi) != (lead.lower, lead.upper):
            _report.note(
                "corrected",
                f"joint '{root}': range [{lead.lower:g}, {lead.upper:g}] "
                f"narrowed to [{round(lo, 9):g}, {round(hi, 9):g}] by the "
                f"stated range of {_names(narrowed_by)}, which "
                f"{'mimics' if len(narrowed_by) == 1 else 'mimic'} it",
                subject=root)
            lead.lower, lead.upper = round(lo, 9), round(hi, 9)
            lead.range_origin = new_origin
        if any(is_placeholder_end(lead.range_origin, e)
               for e in ("lower", "upper")):
            continue      # a range nobody stated drives no follower's range
        for name in order:
            fj = by_id[name]
            master = by_id[master_of[name]]
            if fj.lower is None or fj.upper is None:
                continue
            over = (master.lower, master.upper)
            if fj.computed_over is not None and tuple(fj.computed_over) == over:
                continue      # what the build computed over this very range
            computed = _computed_ends(fj)
            if not computed:
                # a stated end stays what was stated: the leader now keeps
                # the follower within it.  A placeholder end stays one, as
                # a package edited without the build keeps it
                continue
            # a four-bar's from the linkage, else the coupling's image
            got = ((fj.swings or {}).get(master_of[name])
                   and computed_range(fj, master_of[name], over))
            got = ((got["lower"], got["upper"]) if got
                   else _image(chain[name], (lead.lower, lead.upper)))
            _set_computed(fj, computed, got)
            if fj.range_origin is not None:
                fj.computed_over = over


def _computed_ends(fj):
    """The ends of ``fj``'s range the build computed."""
    fo = fj.range_origin or {}
    return [e for e in ("lower", "upper")
            if (fo.get(e) or {}).get("source") == RANGE_COMPUTED]


def _names(narrowed_by):
    """The joints ``narrowed_by`` names, for the log."""
    names = sorted(set(narrowed_by.values()))
    return ("joint " if len(names) == 1 else "joints ") + ", ".join(
        f"'{n}'" for n in names)


def _circle_isect(c0, r0, c1, r1, branch):
    """One intersection of circles (c0,r0)/(c1,r1) in the plane, or None.

    ``branch`` (+1/-1) picks which of the two; the caller fixes it once to the
    assembled pose so the four-bar tracks the same configuration as it sweeps."""
    d = np.linalg.norm(c1 - c0)
    if d < 1e-12 or d > r0 + r1 or d < abs(r0 - r1):
        return None
    a = (r0 * r0 - r1 * r1 + d * d) / (2 * d)
    h2 = r0 * r0 - a * a
    if h2 < 0:
        return None
    m = c0 + a * (c1 - c0) / d
    perp = np.array([-(c1 - c0)[1], (c1 - c0)[0]]) / d
    return m + branch * np.sqrt(h2) * perp


def _unwrap_near(a, ref):
    """``a`` plus the multiple of 2 pi that puts it nearest ``ref``."""
    return float(ref + (a - ref + np.pi) % (2.0 * np.pi) - np.pi)


class _FourBarTrack:
    """A four-bar's coupler and output as its driver turns, followed
    continuously from the saved pose.

    Two things jump if each driver value is solved on its own:

    * the coupler-output pin is one of the two intersections of the coupler
      and output circles, and a fixed side of the line between their centres
      stays on the linkage's assembly only until a change point (a
      parallelogram whose bars go collinear with the ground), where the two
      intersections meet and the same side continues as the *crossed*
      assembly;
    * a member's angle read with ``arctan2`` jumps by 2 pi where it crosses
      +-pi (a parallelogram's coupler sits there whenever it points from the
      driver's side towards the other ground pivot).

    The track steps out from the saved pose, takes at each step the
    intersection nearest the pin's path extrapolated from the last two
    steps, and carries each member's angle on from the previous step.
    """

    STEP = np.radians(0.5)

    def __init__(self, pd, pe, l_in, l_cpl, l_out, phi0, pi, po):
        self.pd, self.pe = pd, pe
        self.l_in, self.l_cpl, self.l_out, self.phi0 = l_in, l_cpl, l_out, phi0
        po = np.asarray(po, float)
        home = (po, float(np.arctan2(*(po - pi)[::-1])),
                float(np.arctan2(*(po - pe)[::-1])))
        # (pin, coupler angle, output angle) at k * STEP from the saved pose,
        # per direction; None where the circles stop meeting (a toggle)
        self.path = {1.0: [home], -1.0: [home]}

    def _next(self, dphi, prev, prev2, frac=1.0):
        pi_ = self.pd + self.l_in * np.array([np.cos(self.phi0 + dphi),
                                              np.sin(self.phi0 + dphi)])
        cands = [p for p in (_circle_isect(pi_, self.l_cpl, self.pe,
                                           self.l_out, br) for br in (1, -1))
                 if p is not None]
        if not cands:
            return None
        guess = (prev[0] if prev2 is None
                 else prev[0] + frac * (prev[0] - prev2[0]))
        pin = min(cands, key=lambda p: float(np.linalg.norm(p - guess)))
        return (pin,
                _unwrap_near(np.arctan2(*(pin - pi_)[::-1]), prev[1]),
                _unwrap_near(np.arctan2(*(pin - self.pe)[::-1]), prev[2]))

    def state(self, dphi):
        """``(pin, coupler angle, output angle)`` at driver ``dphi`` from the
        saved pose (angles continuous from the saved ones), or None past a
        toggle."""
        sign = 1.0 if dphi >= 0 else -1.0
        steps = abs(float(dphi)) / self.STEP
        n = int(steps)
        path = self.path[sign]
        while len(path) <= n and path[-1] is not None:
            k = len(path)
            path.append(self._next(sign * k * self.STEP, path[-1],
                                   path[-2] if k >= 2 else None))
        if len(path) <= n or path[n] is None:
            return None
        frac = steps - n
        if frac < 1e-12:
            return path[n]
        return self._next(dphi, path[n], path[n - 1] if n >= 1 else None,
                          frac)


# The four-bar coupling poly: samples over the driver's arc, the largest
# follower error (rad) it may leave, and the highest degree tried for it.
_LOOP_FIT_SAMPLES = 81
_LOOP_FIT_TOL = 1e-6
_LOOP_FIT_MAX_DEG = 13


def _restated_arc(di, geo_lo, geo_hi):
    """Give back their computed origin to the ends of a four-bar driver's
    row that restate the arc the linkage lets it turn over
    (:func:`~..jointcfg.row_range_origin`), as the first build wrote it."""
    origin = dict(di.get("range_origin") or {})
    arc = {"lower": round(geo_lo, 6), "upper": round(geo_hi, 6),
           "origin": range_origin(RANGE_COMPUTED)["lower"]}
    stated = row_range_origin(di.get("lower"), di.get("upper"), [arc])
    for end in ("lower", "upper"):
        if (origin.get(end) or {}).get("source") == RANGE_CONFIG \
                and stated[end]["source"] == RANGE_COMPUTED:
            origin[end] = dict(stated[end])
    di["range_origin"] = origin


class _LoopSwing:
    """How one follower hinge of a four-bar swings as its driver turns.

    Called with a range of the driver's, it samples the linkage as
    :func:`_auto_loop_mimic` samples it to fit the coupling, so over the
    range the coupling was fitted over it gives the follower range the
    build wrote, and over another range what the linkage really does,
    which the fitted polynomial does not (outside its range).

    Parameters
    ----------
    track : _FourBarTrack
    groups : tuple
        The ground, input, coupler and output rigid groups.
    home : tuple of float
        The coupler's and the output's angle in the saved pose.
    ends : tuple
        The groups of the follower joint's child and parent.
    sign : float
        The follower axis's sign against the linkage's common axis.
    sdrv : float
        The driver joint's value per turn of the input bar.
    """

    def __init__(self, track, groups, home, ends, sign, sdrv):
        self.track, self.groups, self.home = track, groups, home
        self.ends, self.sign, self.sdrv = ends, sign, sdrv

    def value(self, q):
        """The follower's value at driver value ``q``, None past a toggle."""
        dphi = q / self.sdrv
        st = self.track.state(dphi)
        if st is None:
            return None
        ground, g_in, g_cpl, g_out = self.groups
        rot = {ground: 0.0, g_in: float(dphi), g_cpl: st[1] - self.home[0],
               g_out: st[2] - self.home[1]}
        return self.sign * (rot[self.ends[0]] - rot[self.ends[1]])

    def __call__(self, lower=None, upper=None):
        """``(min, max)`` of the follower over the driver's ``[lower,
        upper]`` (both None: a whole turn), rounded as the build writes
        them; ``(-inf, inf)`` when it turns all the way round, None when
        the linkage cannot be followed over the range."""
        whole = lower is None or upper is None
        qs = (np.linspace(-np.pi, np.pi, 8 * _LOOP_FIT_SAMPLES + 1) if whole
              else np.linspace(lower, upper, _LOOP_FIT_SAMPLES))
        vals = [v for v in (self.value(q) for q in qs) if v is not None]
        if len(vals) < 2:
            return None
        lo, hi = min(vals), max(vals)
        if hi - lo >= 2.0 * np.pi - 1e-6:
            return -np.inf, np.inf
        return round(float(lo), 6), round(float(hi), 6)


def _fit_through_origin(q, f, tol=_LOOP_FIT_TOL, max_deg=_LOOP_FIT_MAX_DEG):
    """Least-squares polynomial ``f(q)`` with ``f(0) = 0``, coefficients
    highest power first (``numpy.polyval`` order), constant term 0.

    The saved pose is a pose of the loop (driver 0, follower 0), so the
    coupling passes through it exactly.  The degree rises from 3 until the
    fit leaves at most ``tol`` at every sample (or reaches ``max_deg``)."""
    q, f = np.asarray(q, float), np.asarray(f, float)
    best = None
    for deg in range(3, min(max_deg, len(q) - 1) + 1):
        a = np.stack([q ** k for k in range(deg, 0, -1)], axis=1)
        c, *_ = np.linalg.lstsq(a, f, rcond=None)
        coeffs = [round(float(x), 8) for x in c] + [0.0]
        err = float(np.max(np.abs(np.polyval(coeffs, q) - f)))
        if best is None or err < best[0]:
            best = (err, coeffs)
        if err <= tol:
            break
    return best[1]


def _auto_loop_mimic(comps, adjacency, parent_of, edge_info, base,
                     drive_axes=(), rebuild=False):
    """Couple the passive joints of a closed-loop *planar four-bar* to its driver.

    A SolidWorks closed linkage (a needle-holder pantograph, a parallel-jaw
    gripper, ...) is fully constrained: four revolute hinges about parallel axes
    around one loop, so only ONE joint is really free.  The spanning tree keeps
    three of the four hinges as independent revolute joints and drops the fourth
    as a loop closure; with no coupling those three move independently and the
    linkage flies apart.  Detect the four-bar, keep the most crank-like grounded
    hinge as the driver, and ``<mimic>`` the other two tree hinges to it with the
    multiplier read off the linkage geometry.

    The ratio is exact only for a parallelogram, but a general four-bar's
    velocity ratio is near-constant over a wide travel, so a least-squares
    linear fit over a +-25 deg sweep tracks it closely -- far better than the
    frozen/free joints we would emit otherwise.

    Every follower hinge also learns how it swings with its driver
    (``swings`` in its ``edge_info``, :class:`_LoopSwing`).  With
    ``rebuild`` (a tree the joint config gives, whose rows already state
    the couplings) only that is done, for either grounded hinge as the
    driver, and nothing else is changed."""
    link_of = {c.name: c.link_name for c in comps}

    def di_of(h):
        return edge_info[h["tedge"]]

    # rigid groups: union components joined by a FIXED tree edge, so a hinge
    # whose far link is bolted to the base reads as a hinge to GROUND.
    uf = {c.name: c.name for c in comps}

    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    movable_tree = {}
    for child, par in parent_of.items():
        info = edge_info.get((child, par), {})
        if is_single_dof(info.get("type")) and info.get("axis") is not None:
            movable_tree[(child, par)] = info
        else:
            uf[find(child)] = find(par)

    tree_pairs = {frozenset((c, p)) for c, p in parent_of.items()}
    # the groups CAD holds still: a loop's ground bar, whichever part the
    # tree is rooted at
    fixed_groups = {find(c.name) for c in comps if c.fixed}

    def root_path(n):
        return [n, *_parent_chain(parent_of, n)]

    for key, rec in adjacency.items():
        if key in tree_pairs:
            continue
        jt, ax, _note = mate_relation(rec).joint
        if not is_single_dof(jt) or ax is None:
            continue                          # only a movable loop closure
        # The ends in name order: which end comes first sets the way round
        # the ring is walked, so the first hinge's axis sign and the plane
        # basis, and with them the last digits of the fitted coupling.
        a, b = edge_ends(key)
        if not (_in_tree(parent_of, base, a)
                and _in_tree(parent_of, base, b)):
            continue
        # fundamental cycle: tree paths to the root, cut at their LCA
        pa, pb = root_path(a), root_path(b)
        sb = set(pb)
        lca = next((x for x in pa if x in sb), None)
        if lca is None:
            continue
        ring = pa[:pa.index(lca) + 1] + list(reversed(pb[:pb.index(lca)]))
        # the four real hinges around the loop, in ring order
        hinges = []
        for u, v in zip(ring, ring[1:] + ring[:1]):
            if (u, v) in movable_tree:
                info, tedge = movable_tree[(u, v)], (u, v)
            elif (v, u) in movable_tree:
                info, tedge = movable_tree[(v, u)], (v, u)
            elif frozenset((u, v)) == key:
                info, tedge = {"axis": ax, "type": jt}, None  # the closure
            else:
                continue                              # fixed edge -> collapses
            pt, d = info["axis"]
            hinges.append({"pt": np.asarray(pt, float),
                           "d": np.asarray(d, float),
                           "type": info.get("type"),
                           "tedge": tedge, "gu": find(u), "gv": find(v),
                           "names": tuple(sorted((link_of[u], link_of[v]))),
                           "motor": on_motor_axis((pt, d), drive_axes)})
        groups = []
        for n in ring:
            g = find(n)
            if not groups or groups[-1] != g:
                groups.append(g)
        if groups and groups[0] == groups[-1]:
            groups.pop()
        # the loop's GROUND bar: the one group of the loop CAD holds fixed,
        # so the same hinge drives the linkage whichever part is the root.
        # With none (or more than one) it is the group where the loop's two
        # branches rejoin the tree toward the root (the LCA) -- not
        # necessarily the URDF root, so the four-bar is still found when the
        # part is rooted elsewhere (e.g. at a module-mount connector reached
        # through an extra joint)
        held = [g for g in groups if g in fixed_groups]
        ground = held[0] if len(held) == 1 else find(lca)
        # one 1-DOF loop = 4 distinct rigid groups, 4 hinges (3 tree + closure)
        if len(groups) != 4 or len(hinges) != 4:
            continue
        if sum(1 for h in hinges if h["tedge"] is None) != 1:
            continue
        # a four-bar of hinges: a slide in the loop (a slider-crank) moves
        # by a length, which a turn's multiplier does not give
        if any(not is_rotary(h["type"]) for h in hinges):
            continue
        if ground not in groups:
            continue                          # a free-floating loop -- skip
        # all hinge axes must be parallel (a planar single-DOF linkage)
        # the common axis, signed from itself rather than from whichever
        # hinge the ring starts at
        n_hat = canonical_sign(hinges[0]["d"]
                               / (np.linalg.norm(hinges[0]["d"]) or 1.0))
        if any(abs(abs(h["d"] @ n_hat /
                       (np.linalg.norm(h["d"]) or 1.0)) - 1.0) > 1e-3
               for h in hinges):
            continue
        # planar basis perpendicular to the common axis; project pivots to 2D
        e1, e2 = _perp_basis(n_hat)
        for h in hinges:
            h["p2"] = np.array([h["pt"] @ e1, h["pt"] @ e2])
        ground_h = [h for h in hinges if ground in (h["gu"], h["gv"])]
        if len(ground_h) != 2:
            continue                          # ground must be one contiguous bar
        drivers = [h for h in ground_h if h["tedge"] is not None]
        if not drivers:
            continue                          # both ground pivots dropped (rare)

        def moving_group(h):
            return h["gu"] if h["gv"] == ground else h["gv"]

        def moving_bar(h):
            gm = moving_group(h)
            h2 = next((x for x in hinges
                       if x is not h and gm in (x["gu"], x["gv"])), None)
            return (np.linalg.norm(h["p2"] - h2["p2"])
                    if h2 is not None else float("inf"))
        # driver = the grounded hinge a motor turns (``drive_axes``, the
        # axes review_joint_drives reads too); with none or both, the most
        # crank-like one: the shorter its moving bar, the more it swings per
        # unit linkage travel, so it is the natural input (and the
        # best-conditioned to drive).  Ties by the names of the links it
        # joins, not by the tree around it.
        # a rebuild from joints.yaml keeps the coupling its rows state and
        # only learns how each follower swings with either grounded hinge,
        # whichever of them the rows made the leader
        picked = (drivers if rebuild else
                  [pick_min(drivers, lambda h: (not h["motor"],
                                                float(moving_bar(h)),
                                                h["names"]))])
        for driver in picked:
            other_ground = next(h for h in ground_h if h is not driver)
            g_in = moving_group(driver)
            g_out = moving_group(other_ground)
            g_cpl = next((g for g in groups
                          if g not in (ground, g_in, g_out)), None)
            if g_cpl is None or g_in == g_out:
                continue
            # the two non-ground hinges: one input<->coupler, one coupler<->output
            h_ic = next((h for h in hinges
                         if {h["gu"], h["gv"]} == {g_in, g_cpl}), None)
            h_oc = next((h for h in hinges
                         if {h["gu"], h["gv"]} == {g_out, g_cpl}), None)
            if h_ic is None or h_oc is None:
                continue

            Pd, Pe = driver["p2"], other_ground["p2"]
            Pi, Po = h_ic["p2"], h_oc["p2"]
            L_in = np.linalg.norm(Pi - Pd)
            L_cpl = np.linalg.norm(Po - Pi)
            L_out = np.linalg.norm(Po - Pe)
            if min(L_in, L_cpl, L_out) < 1e-6:
                continue
            phi0 = np.arctan2(*(Pi - Pd)[::-1])
            branch = None
            for br in (+1, -1):
                test = _circle_isect(Pi, L_cpl, Pe, L_out, br)
                if test is not None and np.linalg.norm(test - Po) < 1e-6:
                    branch = br
                    break
            if branch is None:
                continue

            cpl0 = np.arctan2((Po - Pi)[1], (Po - Pi)[0])
            out0 = np.arctan2((Po - Pe)[1], (Po - Pe)[0])
            track = _FourBarTrack(Pd, Pe, L_in, L_cpl, L_out, phi0, Pi, Po)

            def solve(dphi):
                """Group rotations {ground:0, in, coupler, out} at driver += dphi."""
                st = track.state(dphi)
                if st is None:
                    return None
                return {ground: 0.0, g_in: float(dphi), g_cpl: st[1] - cpl0,
                        g_out: st[2] - out0}

            def jval(h, dth):
                c, p = h["tedge"]
                s = 1.0 if (h["d"] @ n_hat) >= 0 else -1.0
                return s * (dth[find(c)] - dth[find(p)])

            # The loop itself bounds how far the driver can turn: a non-Grashof
            # four-bar binds at a TOGGLE (coupler & output go collinear) where
            # solve() has no solution.  Walk out from the home pose in each
            # direction until it binds -> the reachable driver arc.  This is the
            # real servo travel; the default +-pi is physically unreachable.
            # driver value q = sdrv * dphi: the hinge axis's sign against the
            # common axis, and which way the tree edge crosses the hinge (the
            # moving bar may be the joint's parent when the root is a loop part)
            sdrv = ((1.0 if (driver["d"] @ n_hat) >= 0 else -1.0)
                    * (1.0 if find(driver["tedge"][0]) == g_in else -1.0))
            followers = [h for h in (h_ic, h_oc, other_ground)
                         if h is not driver and h["tedge"] is not None]
            # the linkage's own hinges, whichever of them the tree kept: the
            # gearing that bounds the driver is read off all three, so the cut
            # does not move the driver's ends
            # how each follower swings with this driver, from the linkage
            # itself: what a range of the driver's becomes for a follower
            # when the range changes after the coupling was fitted
            # (couple_mimic_ranges), keyed by the driver joint's id
            lead_id = _edge_joint_id(di_of(driver), link_of[driver["tedge"][1]],
                                     link_of[driver["tedge"][0]])
            for h in followers:
                c, p = h["tedge"]
                edge_info[h["tedge"]].setdefault("swings", {})[lead_id] = \
                    _LoopSwing(track, (ground, g_in, g_cpl, g_out),
                               (cpl0, out0), (find(c), find(p)),
                               1.0 if (h["d"] @ n_hat) >= 0 else -1.0, sdrv)
            passive = [h for h in hinges if h is not driver]
            step = np.radians(0.5)
            d0, d1, dm1 = solve(0.0), solve(step), solve(-step)
            # one side may bind within a step (saved at a toggle); the other
            # side still drives it
            if d0 is None or (d1 is None and dm1 is None) or not followers:
                continue

            def frate(da, db):
                return max((abs((da[h["gu"]] - da[h["gv"]])
                                - (db[h["gu"]] - db[h["gv"]])) / step
                            for h in passive), default=0.0)
            # near a toggle the follower velocity ratio diverges; bound the usable
            # arc to where it stays well-conditioned (<= 4x the home gearing) so the
            # driver gets a real, drivable limit and the coupling fit stays accurate
            # driver arc and its home gearing, read both ways from the home pose:
            # which way is "+" follows the reported sign of a hinge axis
            home_rate = max(frate(d, d0) for d in (d1, dm1) if d is not None)
            rate_cap = max(4.0 * home_rate, 3.0)

            def reach(direction):
                prev, d, last = d0, 0.0, 0.0
                while d < np.radians(178):
                    d += step
                    cur = solve(direction * d)
                    if cur is None or frate(cur, prev) > rate_cap:
                        break
                    last, prev = direction * d, cur
                return last
            hi_phi, lo_phi = reach(+1), reach(-1)

            # One toggle can be far (the input rocker can swing most of a turn the
            # "long way", which collisions we don't model would block anyway, and
            # over which the linear/cubic coupling is meaningless), so each side is
            # capped at 60 deg: a change-point linkage (parallelogram) keeps one
            # clean assembly branch only over a limited swing, and 60 deg is a
            # safe, well-conditioned default (a CAD limit-mate can widen it).
            # Each side keeps its own extent: a linkage saved close to one toggle
            # still swings the other way, and cutting that side down to the near
            # toggle would leave no arc and the loop uncoupled.
            def side(extent):
                extent = min(extent, np.radians(60.0))
                return extent - min(np.radians(3.0), 0.08 * extent)  # off the toggle
            hi_phi, lo_phi = side(hi_phi), -side(-lo_phi)
            if hi_phi - lo_phi < np.radians(1):
                continue                       # locked / degenerate -- not drivable

            mname = (f"{link_of[driver['tedge'][1]]}__"
                     f"{link_of[driver['tedge'][0]]}")
            di = edge_info[driver["tedge"]]
            # driver value q = sdrv * dphi.  Intersect the linkage arc with any
            # existing range (a SolidWorks limit-mate servo stop) so a real, tighter
            # CAD limit still wins.
            geo_lo, geo_hi = sorted((sdrv * lo_phi, sdrv * hi_phi))
            if rebuild:
                if not di.get("mimic"):
                    _restated_arc(di, geo_lo, geo_hi)
                continue
            d_lo = geo_lo if di.get("lower") is None else max(geo_lo, di["lower"])
            d_hi = geo_hi if di.get("upper") is None else min(geo_hi, di["upper"])
            if d_hi - d_lo < np.radians(1):      # CAD limit disjoint -- keep linkage
                d_lo, d_hi = geo_lo, geo_hi
            # an end the existing range decided keeps its origin; the
            # linkage's own arc is computed
            d_origin = range_origin(RANGE_COMPUTED)
            for end, value in (("lower", d_lo), ("upper", d_hi)):
                had = (di.get("range_origin") or {}).get(end)
                if had and di.get(end) is not None and value == di[end]:
                    d_origin[end] = dict(had)
            di["lower"], di["upper"] = round(d_lo, 6), round(d_hi, 6)
            di["range_origin"] = d_origin

            # sample the coupling over the REACHABLE range -> the poly fits the real
            # travel and each follower's limit is its actual swing (not mult*pi)
            qs = np.linspace(d_lo, d_hi, _LOOP_FIT_SAMPLES)
            dths = [(q, solve(q / sdrv)) for q in qs]
            dths = [(q, d) for q, d in dths if d is not None]
            if len(dths) < 4:
                continue
            qa = np.array([q for q, _ in dths])
            n_set = 0
            for follower in (h_ic, h_oc, other_ground):
                if follower is driver or follower["tedge"] is None:
                    continue
                fi = edge_info[follower["tedge"]]
                if fi.get("mimic"):
                    continue
                qf = np.array([jval(follower, d) for _, d in dths])
                den = float(qa @ qa)
                if den < 1e-12:
                    continue
                mult = float(qa @ qf) / den
                # a polynomial captures the four-bar's nonlinearity that the
                # linear URDF <mimic> cannot (a consumer can drive the follower by
                # this poly for an exact loop); highest-degree coeff first,
                # numpy.polyval order
                poly = _fit_through_origin(qa, qf)
                fi["mimic"] = {"joint": mname, "multiplier": round(mult, 6),
                               "offset": 0.0, "poly": poly}
                # the follower's real limit is the span it actually sweeps over the
                # driver's reachable arc; an end the follower states stays, and
                # limits the driver (couple_mimic_ranges)
                _fill_unstated(fi, (round(float(qf.min()), 6),
                                    round(float(qf.max()), 6)),
                               (di["lower"], di["upper"]))
                note = fi.get("note") or "geo:"
                fi["note"] = note + (f"; mimic {mname} x{round(mult, 3)} "
                                     f"(four-bar loop closure)")
                n_set += 1
            if n_set:
                print(f"      four-bar loop: driver {link_of[driver['tedge'][1]]}"
                      f"->{link_of[driver['tedge'][0]]} "
                      f"range [{round(np.degrees(d_lo))},{round(np.degrees(d_hi))}] deg"
                      f", {n_set} mimic follower(s)")


def _edge_joint_id(info, parent_link, child_link):
    """The id of the joint a tree edge becomes.

    Parameters
    ----------
    info : dict
        The edge's ``edge_info`` entry; its ``name`` is the id a row (or a
        declared joint) decided.
    parent_link, child_link : str
        The link names the edge joins.

    Returns
    -------
    str
        ``name``; for a joint no row names (an unlisted part, an inferred
        joint), the pair of links it joins.
    """
    return info.get("name") or JointIdentity(parent_link, child_link).key


# the name a loop closure gives the model's root link, whatever the URDF
# calls it (``root_link_name:``)
CLOSURE_ROOT_LINK = "base_link"


def loop_closure_link_name(link_name, base_link):
    """The name :attr:`RobotModel.loop_closures` gives a link.

    These are the model's own names, not the URDF's: ``link_names:`` and
    ``root_link_name:`` are applied when the closures are written out
    (:func:`~.export._loop_closures_cfg`).

    Parameters
    ----------
    link_name : str
        The link's name in the model.
    base_link : str
        The model's root link.

    Returns
    -------
    str
        :data:`CLOSURE_ROOT_LINK` for the root, else the sanitised name.
    """
    return (CLOSURE_ROOT_LINK if link_name == base_link
            else safe_name(link_name))


def loop_closure_link_keys(model):
    """``{closure link name: model link name}`` for the links of ``model``.

    The inverse of :func:`loop_closure_link_name` over the model's links.

    Parameters
    ----------
    model : RobotModel

    Returns
    -------
    dict
    """
    keys = {safe_name(c.link_name): c.link_name for c in model.components}
    keys[CLOSURE_ROOT_LINK] = model.base_link
    return keys


def _joint_twist(jtype, axis, centre, scale):
    """The unit twist ``[w; v]`` a single-DOF joint allows, in world frame.

    Positions are taken about ``centre`` and divided by ``scale`` so that
    the angular and linear rows weigh alike whatever the assembly's size.
    """
    pt, d = axis
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    if jtype == "prismatic":
        return np.concatenate([np.zeros(3), d])
    r = (np.asarray(pt, float) - centre) / scale
    return np.concatenate([d, np.cross(r, d)])


# a singular value below this (relative to the largest) is no constraint: CAD
# axes are parallel to about this, and a real constraint is far above it
_RANK_TOL = 1e-3


def _rank(cols):
    if not cols:
        return 0
    s = _svd(np.array(cols).T, compute_uv=False)
    return int(np.sum(s > _RANK_TOL * max(1.0, s[0])))


def _joint_forms(jtype, axis):
    """The finite mate forms (see :func:`~..mate_relation._mate_constraints`)
    that a single-DOF joint keeps between its two bodies at any pose: one
    shared axis, and no slide along it (a hinge) or no turn about it (a
    slide)."""
    pt, d = axis
    p = np.asarray(pt, float)
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    u1, u2 = _perp_basis(d)
    rows = [_con_trans(u1, p), _con_trans(u2, p), _con_rot(u1, d),
            _con_rot(u2, d),
            _con_rot(d, u1) if jtype == "prismatic" else _con_trans(d, p)]
    return [form for _row, form in rows]


def _closed_poses_near(joints):
    """Poses a finite step from the saved one at which every loop of
    ``joints`` is closed again.

    The finite-step probe of the global solve (:func:`~.solver.
    _lock_probe_run`) does the stepping and the closing: it steps the
    bodies along each first-order motion the joints leave (and mixes of
    them), puts the joints back together by Gauss-Newton and keeps only the
    poses it reached.  A pose it does not reach is left out.

    Parameters
    ----------
    joints : list of tuple
        ``(body_a, body_b, type, axis)`` of every joint, ``axis`` its
        ``(point, direction)`` in the world frame.

    Returns
    -------
    list of dict
        Per closed pose, ``{body: (rot, shift)}``: a world point ``x`` of the
        body is at ``rot @ x + shift`` there.
    """
    bodies = sorted({b for a, b_, _t, _x in joints for b in (a, b_)})
    idx = {b: i for i, b in enumerate(bodies)}
    cons = [(idx[a], idx[b], form) for a, b, jt, ax in joints
            for form in _joint_forms(jt, ax)]
    probe = _lock_probe_run(cons, list(range(len(bodies))))
    centre = probe["centre"]
    poses = []
    for rots, trans, *_rest in probe["poses"]:
        poses.append({b: (rots[i], trans[i] + centre - rots[i] @ centre)
                      for b, i in idx.items()})
    return poses


def _loops_solved(rings, edge_info, jname, link_of, root_path, body_of):
    """The joints the loop closures decide, for all loops together.

    The one rule for it.  Every loop says that the relative twists around
    it add up to nothing; stacked, these are the closure equations of the
    whole mechanism (velocity level).  Their rank is how many joints they
    decide, and the joints left are the mechanism's degrees of freedom.

    The rank is that of a general pose of the mechanism, not of the saved
    one: CAD often saves a linkage folded or stretched (every pin of a
    four-bar on one line), where the equations lose rank although the
    mechanism moves as it does everywhere else.  So it is taken at the
    saved pose and at the closed poses a finite step away
    (:func:`_closed_poses_near`), and the pose with the largest rank (the
    saved one when it has it, which keeps a pose no step could close to
    the saved answer) decides everything below.

    The cut joints are decided first (they are no joint of the model),
    then tree joints in this order while the rank grows: ``<mimic>``
    followers of a joint in a loop of theirs (the four-bar pass's fit only
    approximates the loop; such a follower is always decided, never
    independent), then the plain joints farthest from the root first (of
    two alike, the last by name); the joints a mimic follows and the
    ``<mimic>`` followers of a joint outside their loops (a ``joints.yaml``
    mimic, a gear mate to another linkage: they drive their loop) come
    last.

    Parameters
    ----------
    rings : list of tuple
        Per loop ``(steps, cut)``: ``steps`` the loop's movable tree edges
        ``(child, parent)`` with the sign (+1/-1) they are crossed in, ``cut``
        the cut joint's ``(type, axis, part_a, part_b)``.
    edge_info : dict
        Each edge's joint data; its ``mimic`` names the joint it follows.
    jname : callable
        The id of the joint an edge becomes.
    link_of : dict
        ``{component: link name}``.
    root_path : callable
        A component and its ancestors up to the root.
    body_of : callable
        The part that stands for the rigid body a part is fixed to.

    Returns
    -------
    set of str
    """
    edges = sorted({te for steps, _ in rings for te, _s in steps},
                   key=jname)
    def ids(te):
        c, p = te
        return {jname(te), pair_key(link_of[p], link_of[c]),
                JointIdentity(link_of[p], link_of[c]).key}

    # per tree edge, the ids of every joint that shares a loop with it
    loop_mates = {te: set() for te in edges}
    for steps, _ in rings:
        in_loop = set().union(*(ids(te) for te, _s in steps))
        for te, _s in steps:
            loop_mates[te] |= in_loop
    leaders = {edge_info[te]["mimic"].get("joint") for te in edges
               if edge_info[te].get("mimic")}
    pts = [np.asarray(edge_info[te]["axis"][0], float) for te in edges]
    pts += [np.asarray(cut[1][0], float) for _, cut in rings]
    centre = np.mean(pts, axis=0)
    scale = max(max(float(np.linalg.norm(p - centre)) for p in pts), 1e-9)
    n = len(rings)

    def column(blocks):
        col = np.zeros(6 * n)
        for k, tw in blocks:
            col[6 * k:6 * k + 6] += tw
        return col

    # every joint as (body, body, type, axis): the cut joints, then the tree
    joints = [(body_of(a), body_of(b), jt, ax)
              for _, (jt, ax, a, b) in rings]
    joints += [(body_of(te[0]), body_of(te[1]), edge_info[te]["type"],
                edge_info[te]["axis"]) for te in edges]

    def columns(pose):
        """The cut joints' columns and the tree joints' ones at ``pose``
        (``{body: (rot, shift)}``; None for the saved pose)."""
        twists = []
        for a, _b, jt, (pt, d) in joints:
            if pose is not None:
                rot, shift = pose[a]
                pt = rot @ np.asarray(pt, float) + shift
                d = rot @ np.asarray(d, float)
            twists.append(_joint_twist(jt, (pt, d), centre, scale))
        cut_cols = [column([(k, twists[k])]) for k in range(n)]
        tree = {te: column([(k, s * twists[n + i])
                            for k, (steps, _) in enumerate(rings)
                            for e, s in steps if e == te])
                for i, te in enumerate(edges)}
        return cut_cols, tree

    cols, tree_col = columns(None)
    full = _rank(cols + list(tree_col.values()))
    if full < len(cols) + len(tree_col):
        for pose in _closed_poses_near(joints):
            there = columns(pose)
            rank = _rank(there[0] + list(there[1].values()))
            if rank > full:
                full, (cols, tree_col) = rank, there
    basis = []
    for col in cols:
        if _rank([*basis, col]) > len(basis):
            basis.append(col)

    def order(te):
        mimic = (edge_info[te].get("mimic") or {}).get("joint")
        if mimic in loop_mates[te]:
            group = 0
        elif mimic or jname(te) in leaders:
            group = 2
        else:
            group = 1
        return (group, -len(root_path(te[0])))

    # a tie keeps the joint with the first name (stable sort)
    solved = set()
    for te in sorted(sorted(edges, key=jname, reverse=True), key=order):
        follower = order(te)[0] == 0
        if len(basis) >= full and not follower:
            break
        if _rank([*basis, tree_col[te]]) > len(basis):
            basis.append(tree_col[te])
            solved.add(jname(te))
        elif follower:
            # its loop holds the joint it follows: the follower moves with
            # that joint, never on its own
            solved.add(jname(te))
    return solved


def _collect_loop_closures(comps, adjacency, parent_of, edge_info, base):
    """General closed-loop data for the runtime-IK relay.

    For every dropped (non-tree) movable edge -- a loop the spanning tree had to
    cut -- record the two links it rejoined, the cut joint's
    ``type`` (revolute, continuous or prismatic: which relative motion it
    leaves free) and its point/axis in base_link frame, and split the loop's movable joints into DRIVEN
    (independent) vs SOLVED (dependent).  The relay closes each loop numerically
    with skrobot FK, so NO four-bar-specific geometry is needed here: this works
    for any planar or spatial linkage.  Returns ``None`` when the assembly has no closed loop.

    The split is :func:`split_loop_joints` with no joint known to be driven
    yet; the result keeps ``movable`` and ``loops`` so that the build can
    split again once it knows which joints a motor turns."""
    link_of = {c.name: c.link_name for c in comps}
    wb_inv = np.linalg.inv(base.world)        # SW world -> base_link frame

    uf = {c.name: c.name for c in comps}

    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    movable_tree = {}
    for child, par in parent_of.items():
        info = edge_info.get((child, par), {})
        if is_single_dof(info.get("type")) and info.get("axis") is not None:
            movable_tree[(child, par)] = info
        else:
            uf[find(child)] = find(par)
    tree_pairs = {frozenset((c, p)) for c, p in parent_of.items()}

    def root_path(n):
        return [n, *_parent_chain(parent_of, n)]

    def jname(te):                            # the joint's id in the model
        c, p = te
        return _edge_joint_id(edge_info[te], link_of[p], link_of[c])

    def lname(comp):
        return loop_closure_link_name(link_of[comp], base.link_name)

    def link_of_comp(name):                   # up through fixed joints
        seen = set()
        while name in parent_of and name not in seen:
            seen.add(name)
            if (name, parent_of[name]) in movable_tree:
                break
            name = parent_of[name]
        return name

    def limits_a_joint(lj, a, b):
        """The limit mate on ``a``--``b`` is the travel of the tree joint
        between their links (see :func:`_carry_limits`): no loop."""
        la, lb = link_of_comp(a), link_of_comp(b)
        for c, other in ((la, lb), (lb, la)):
            info = movable_tree.get((c, parent_of.get(c)))
            if info is None or link_of_comp(parent_of[c]) != other:
                continue
            if _carried_limit_misfit(lj["type"], lj["axis"][1], info["type"],
                                     info["axis"]) is None:
                return True
        return False

    closures, loops, rings = [], [], []
    for key, rec in adjacency.items():
        if key in tree_pairs:
            continue
        if len(key) == 2 and rec.get("limit_joint") \
                and limits_a_joint(rec["limit_joint"], *edge_ends(key)):
            continue
        jt, ax, _n = mate_relation(rec).joint
        if not is_single_dof(jt) or ax is None:
            continue
        # ``key`` is a frozenset, iterated in string-hash order (which
        # changes from process to process): sort for a stable link_a / link_b
        a, b = edge_ends(key)
        if not (_in_tree(parent_of, base, a)
                and _in_tree(parent_of, base, b)):
            continue
        pa, pb = root_path(a), root_path(b)
        sb = set(pb)
        lca = next((x for x in pa if x in sb), None)
        if lca is None:
            continue
        ring = pa[:pa.index(lca) + 1] + list(reversed(pb[:pb.index(lca)]))
        steps = []
        for u, v in zip(ring, ring[1:] + ring[:1]):
            if (u, v) in movable_tree:        # crossed child -> parent
                steps.append(((u, v), -1.0))
            elif (v, u) in movable_tree:
                steps.append(((v, u), 1.0))
        if not steps:
            continue
        rings.append((steps, (jt, ax, a, b)))
        loops.append({"members": sorted(jname(te) for te, _ in steps)})
        pt, d = ax
        p_b = (wb_inv @ np.append(np.asarray(pt, float), 1.0))[:3]
        d_b = wb_inv[:3, :3] @ np.asarray(d, float)
        closures.append({"link_a": lname(a), "link_b": lname(b),
                         "point": [round(float(x), 8) for x in p_b],
                         "axis": [round(float(x), 8) for x in d_b],
                         "type": jt})
    if not closures:
        return None
    solved = _loops_solved(rings, edge_info, jname, link_of, root_path,
                           link_of_comp)
    for loop in loops:
        loop["solved"] = sorted(solved.intersection(loop["members"]))
    lc = {"closures": closures,
          "movable": sorted(jname(te) for te in movable_tree),
          "loops": loops}
    return split_loop_joints(lc, keep_loops=True)


def split_loop_joints(lc, driven=(), keep_loops=False):
    """Split the loop joints of ``lc`` into driven and solved ones.

    The one place that decides it.  A loop joint in ``driven`` (a motor
    turns it, see :func:`~.hardware.review_joint_drives`) is driven and never
    solved, so a loop with as many motors as degrees of freedom keeps every
    command.  On a loop with no motor joint the joints
    :func:`_loops_solved` decides for all loops together are solved.

    Parameters
    ----------
    lc : dict
        The loop-closure data of :func:`_collect_loop_closures`, with its
        ``movable`` joints and ``loops``.
    driven : collection of str
        The joints a motor turns.
    keep_loops : bool
        Keep ``movable`` and ``loops`` for a later call; otherwise they are
        dropped (they are no part of ``loop_closures.yaml``).

    Returns
    -------
    dict
        ``lc`` with ``dependent`` and ``independent`` set (changed in place).
    """
    driven = set(driven)
    dependent = set()
    for loop in lc["loops"]:
        motors = driven.intersection(loop["members"])
        dependent.update(set(loop["members"]) - motors if motors
                         else loop["solved"])
    dependent -= driven
    lc["dependent"] = sorted(dependent)
    lc["independent"] = sorted(set(lc["movable"]) - dependent)
    if not keep_loops:
        del lc["movable"], lc["loops"]
    return lc


def _in_tree(parent_of, base, name):
    """Whether ``name`` is in the joint tree: a part with a parent, or the
    root itself, which has none.

    A loop the tree cuts at the root (its dropped hinge on the root part) is
    a loop like any other: which hinge the tree leaves out depends only on
    the order it adds the parts in, down to their names.
    """
    return name in parent_of or name == base.name


def _parent_chain(parent_of, name):
    """Ancestors of ``name`` in ``parent_of``, nearest first.

    Raises
    ------
    ValueError
        If the parent pointers loop: walking them would never reach a root.
    """
    out, seen = [], {name}
    while name in parent_of:
        name = parent_of[name]
        if name in seen:
            raise ValueError(
                f"the joint tree has a cycle through {name!r}; check the "
                "parent/child directions in the joint config")
        seen.add(name)
        out.append(name)
    return out


def resolve_mimic_masters(joints, joint_names=None, index=None):
    """Point every ``mimic`` at its master's joint id.

    A joint config names a mimic's master by joint id (the row's ``name:``,
    else ``parent__child``: the key ``joint_names:`` uses), and the URDF
    writer maps that id to the emitted name, so the reference follows the
    master through a rename.  Other references resolve through
    :class:`~.jointref.JointIndex`: the row's pair written the other way
    round (a row reversed after the mimic was written; with a note), and a
    ``joint_names:`` display name of exactly one joint (the form an older
    editor wrote).  A master that names no joint of the model (its parts
    are left out of this build) is reported and the mimic dropped.  A master that is a fixed joint is reported and the mimic
    dropped: the follower then moves on its own, as in a variant that
    freezes the master.  A follower that is itself not one scalar
    coordinate (fixed, planar, floating) is reported and its mimic dropped.

    Parameters
    ----------
    joints : list of Joint
        The model's joints; a resolved ``mimic`` dict is replaced, not
        mutated in place.
    joint_names : dict, optional
        The config's ``joint_names:`` renames (joint id -> display name).
    index : JointIndex, optional
        The index of ``joints`` with ``joint_names``; built when omitted.

    Returns
    -------
    list of tuple of str
        ``(follower, master)`` for each mimic whose master names no joint.
    """
    if index is None:
        from ..jointref import JointIndex
        index = JointIndex.from_joints(joints, joint_names)
    dangling = []
    by_id = {j.name: j for j in joints}
    for j in joints:
        mimic = getattr(j, "mimic", None)
        if not mimic or not mimic.get("joint"):
            continue
        master = str(mimic["joint"])
        if not can_mimic(j.jtype):
            # the follower itself is no one scalar coordinate: it follows
            # nothing.  The config keeps the coupling, so the joint made
            # movable again follows its master again.
            _report.note(
                "corrected",
                f"joint '{j.name}' mimics '{master}', but is itself a "
                f"{j.jtype} joint, which is no single coordinate; its "
                f"<mimic> is dropped -- make it a moving joint or remove "
                f"the mimic in the joint config",
                subject=j.name)
            j.mimic = None
            continue
        m = index.match(master)
        if m.key is not None:
            if m.how != "key":
                if m.note:
                    print(f"      note: joint '{j.name}' mimic: {m.note}")
                j.mimic = dict(mimic, joint=m.key)
            target = by_id.get(m.key)
            if target is not None and not is_single_dof(target.jtype):
                # a variant drops a mimic of a joint it freezes the same way
                # (variant.variant_model); the editor refuses such a master
                why = ("never moves" if target.jtype == "fixed" else
                       "has several coordinates a scalar mimic cannot "
                       "follow")
                _report.note(
                    "corrected",
                    f"joint '{j.name}' mimics '{master}', "
                      f"which is a {target.jtype} joint and {why}; "
                      f"its <mimic> is dropped -- name a moving joint in "
                      f"the mimic's `joint:` in the joint config",
                    subject=j.name)
                j.mimic = None
            continue
        dangling.append((j.name, master))
        why = (m.note if m.how == "ambiguous" else
               "a joint this build does not make")
        # a master that names nothing at all stops the build first
        # (check_joint_refs); one whose parts this build leaves out is
        # dropped like a frozen master, so no <mimic> names a missing joint
        _report.note(
            "corrected",
            f"joint '{j.name}' mimics '{master}', which names no joint of "
            f"this model ({why}); its <mimic> is dropped and it moves on "
            f"its own -- fix the mimic's `joint:` in the joint config",
            subject=j.name)
        j.mimic = None
    _drop_mimic_cycles(joints)
    return dangling


def _drop_mimic_cycles(joints):
    """Report and drop every mimic on a cycle of mimic masters.

    A joint that mimics itself, or a ring of joints each mimicking the next,
    has no joint that moves on its own to follow; the editor refuses a joint
    mimicking itself (``editor.core.set_mimic``).  Each joint on such a ring
    is reported and its ``mimic`` dropped, so every one moves on its own.
    A chain that ends in a free joint is left alone.

    Parameters
    ----------
    joints : list of Joint
        The model's joints, mimic masters already resolved to joint ids.

    Returns
    -------
    list of list of str
        The joint ids of each ring dropped, in mimic order.
    """
    master_of = {}
    for j in joints:
        mimic = getattr(j, "mimic", None)
        if mimic and mimic.get("joint"):
            master_of[j.name] = str(mimic["joint"])
    by_id = {j.name: j for j in joints}
    rings = mimic_rings(master_of)
    for ring in rings:
        loop = " -> ".join([*ring, ring[0]])
        _report.note(
            "corrected",
            f"mimic masters form a cycle ({loop}); no joint "
              f"on it moves on its own, so the <mimic> of "
              f"{', '.join(repr(r) for r in ring)} is dropped -- name a "
              f"joint off the cycle in the mimic's `joint:` in the joint "
              f"config")
        for jid in ring:
            by_id[jid].mimic = None
    return rings


class MimicRingError(ValueError):
    """A mimic refused because its master already follows the follower,
    directly or through other joints (or is the follower itself).

    Attributes
    ----------
    follower, master : str
        The refused mimic.
    ring : list of str
        The joints of the ring it would close, in mimic order, starting at
        ``follower``.
    """

    def __init__(self, follower, master, ring):
        self.follower, self.master, self.ring = follower, master, list(ring)
        if len(self.ring) == 1:
            msg = f"joint '{follower}' cannot follow itself"
        else:
            loop = " -> ".join([*self.ring, self.ring[0]])
            msg = (f"joint '{master}' already follows '{follower}' "
                   f"(mimic ring {loop}); unlink the mimic of '{master}' "
                   f"first")
        super().__init__(msg)

    def reply(self, child, show=str):
        """The editor's JSON reply refusing the mimic.

        Parameters
        ----------
        child : str
            The follower's child link, as the request named it.
        show : callable
            Maps a joint id to the name the page shows.

        Returns
        -------
        dict
            ``error`` (English), and ``mimic_ring`` with the follower's
            ``child``, the ``master`` and the ``ring`` (shown names, from
            the follower), for the page to say it in its language.
        """
        ring = [show(k) for k in self.ring]
        master = show(self.master)
        if len(ring) == 1:
            error = f"joint '{ring[0]}' cannot follow itself"
        else:
            loop = " -> ".join([*ring, ring[0]])
            error = (f"the mimic was not saved: joint '{master}' already "
                     f"follows '{ring[0]}' (mimic ring {loop}); unlink the "
                     f"mimic of '{master}' first")
        return {"error": error,
                "mimic_ring": {"child": child, "master": master,
                               "ring": ring}}


def mimic_rings(master_of):
    """The rings of mimic masters: the build, the CAD editor and the URDF
    editor all decide here whether mimics form a cycle.

    Parameters
    ----------
    master_of : dict
        ``{follower: master}``, one entry per joint with a mimic.

    Returns
    -------
    list of list of str
        Each ring once, in mimic order (a joint following itself is a ring
        of one).
    """
    rings = []
    done = set()
    for start in master_of:
        path = []
        on_path = {}
        cur = start
        while cur in master_of and cur not in done and cur not in on_path:
            on_path[cur] = len(path)
            path.append(cur)
            cur = master_of[cur]
        if cur in on_path:
            rings.append(path[on_path[cur]:])
        done.update(path)
    return rings


def check_mimic_ring(master_of, follower, master):
    """Refuse making ``follower`` follow ``master`` when that closes a ring.

    Parameters
    ----------
    master_of : dict
        ``{follower: master}`` of the mimics as they are now; the mimic of
        ``follower`` in it, if any, is the one being replaced.
    follower, master : str

    Raises
    ------
    MimicRingError
        Naming the ring, starting at ``follower``.
    """
    after = dict(master_of)
    after[follower] = master
    for ring in mimic_rings(after):
        if follower in ring:
            i = ring.index(follower)
            raise MimicRingError(follower, master, ring[i:] + ring[:i])


def report_unrepresented_couplings(comps, adjacency, joints, closures=()):
    """Say which mates the robot does not represent between two links.

    A mate the twist analysis leaves out
    (:func:`~..mate_relation.unmodelled_mates`: a gear, rack and pinion,
    screw or slot mate ...) ties the motions of its two parts together.
    When the parts sit on different links and no ``<mimic>`` or loop
    closure of the built robot ties the joints between those links, the
    coupling is not in the robot: one note per mate type says so, with the
    link pairs.  A SYMMETRIC / WIDTH mate that keeps two parts mirror
    images about a third's plane (:func:`~..mate_relation.mirror_couplings`)
    ties all three, whichever pair it is filed under: it is in the robot
    when every two of their links are tied so, or when two of them are one
    body of the robot and the joints between it and the third move only as
    the mate lets them.  An ANGLE / PERPENDICULAR mate that keeps two directions
    parallel (:func:`~..mate_relation.parallel_angle_mates`) states no
    coupling: when it holds every movable joint between its links
    (:func:`~..mate_relation.parallel_mate_holds`: each a turn about an axis
    not parallel to those directions), the CAD holds them while the robot
    builds them movable, and its note says so.  When it holds none, or the
    build cannot tell, nothing is said.  Nothing here changes a joint.

    Parameters
    ----------
    comps : list of Component
    adjacency : dict
        The pairs the tree was built from.
    joints : list of Joint
        The built tree.
    closures : iterable of dict
        The loop-closure data of :func:`_collect_loop_closures`.
    """
    link_of = {c.name: c.link_name for c in comps}
    comp_names = list(link_of)
    up = {j.child: j for j in joints}
    # joints whose motions the robot ties: a mimic and its master, the
    # members of one closed loop
    tie = {}

    def find(x):
        tie.setdefault(x, x)
        while tie[x] != x:
            x = tie[x]
        return x

    def union(a, b):
        tie[find(a)] = find(b)

    for j in joints:
        if j.mimic and j.mimic.get("joint"):
            union(j.name, j.mimic["joint"])
    for lc in closures or ():
        for loop in lc.get("loops") or ():
            members = list(loop.get("members") or ())
            for m in members[1:]:
                union(members[0], m)

    def chain(link):
        out, seen = [link], {link}
        while link in up and up[link].parent not in seen:
            link = up[link].parent
            seen.add(link)
            out.append(link)
        return out

    def movable_joints_between(la, lb):
        ca, cb = chain(la), chain(lb)
        common = next((x for x in ca if x in set(cb)), None)
        if common is None:
            return None
        path = ca[:ca.index(common)] + cb[:cb.index(common)]
        return [up[x] for x in path if up[x].jtype != "fixed"]

    def movable_between(la, lb):
        moving = movable_joints_between(la, lb)
        return None if moving is None else [j.name for j in moving]

    def held_joints(direction, la, lb):
        """The movable joints between the links when the mate keeping
        ``direction`` parallel holds every one of them, else None."""
        moving = movable_joints_between(la, lb)
        if not moving or not all(
                parallel_mate_holds(direction, j.jtype, j.sw_axis_dir)
                for j in moving):
            return None
        return [j.name for j in moving]

    def represented(la, lb):
        moving = movable_between(la, lb)
        if moving is None:
            return False
        if not moving:                       # one rigid body: nothing to tie
            return True
        roots = {find(n) for n in moving}
        return len(roots) == 1 and sum(
            find(n) == next(iter(roots)) for n in tie) >= 2

    def rigid_body(link):
        """The topmost link no movable joint of the tree separates."""
        for x in chain(link):
            link = x
            if x in up and up[x].jtype != "fixed":
                break
        return link

    def held_as_built(mc, links):
        """The mate is one between two bodies of the robot, and the joints
        between those move only as it lets them."""
        body = {o: rigid_body(link) for o, link in
                zip((mc.one, mc.other, mc.plane_owner), links)}
        ends = sorted(set(body.values()))
        if len(ends) != 2:
            return False
        moving = movable_joints_between(*ends)
        return moving is not None and mc.holds(
            lambda o: body.get(o) or rigid_body(
                link_of.get(_owning_comp(comp_names, o), o)),
            [(j.jtype, None if j.sw_axis_dir is None else
              (j.sw_axis_point, j.sw_axis_dir)) for j in moving])

    found, held = {}, {}
    for key, rec in adjacency.items():
        if len(key) != 2:
            continue
        types = unmodelled_mates(rec.get("mates"))
        for mc in mirror_couplings(rec.get("mates")):
            ls = [link_of.get(_owning_comp(comp_names, o))
                  for o in (mc.one, mc.other, mc.plane_owner)]
            if None in ls:
                continue                    # read as filed, below
            types.remove(mc.type)
            loose = [(x, y) for x, y in ((ls[0], ls[1]), (ls[0], ls[2]),
                                         (ls[1], ls[2]))
                     if not represented(x, y)]
            if loose and not held_as_built(mc, ls):
                found.setdefault(mc.type, set()).add(tuple(sorted(loose[0])))
        a, b = edge_ends(key)
        la, lb = link_of.get(a), link_of.get(b)
        if la is None or lb is None or la == lb:
            continue
        for t, d in parallel_angle_mates(rec.get("mates")):
            names = held_joints(d, la, lb)
            if names:
                held.setdefault(t, set()).add(
                    (*sorted((la, lb)), tuple(names)))
        if not types or represented(la, lb):
            continue
        for t in types:
            found.setdefault(t, set()).add(tuple(sorted((la, lb))))
    for t, pairs in sorted(found.items()):
        listed = ", ".join(f"{x}--{y}" for x, y in sorted(pairs))
        _report.note(
            "cad",
            f"{t} mate between {listed}: the coupling it states is not in "
            f"the robot (no mimic or loop closure ties these links); "
            f"`mimic:` in joints.yaml can state it",
            subject=t)
    for t, pairs in sorted(held.items()):
        listed = ", ".join(
            f"{x}--{y} (joint{'s' if len(names) > 1 else ''} "
            f"{', '.join(names)})" for x, y, names in sorted(pairs))
        what = _HOLDING_MATE[t]
        _report.note(
            "cad",
            f"{t} mate between {listed}: {what}, which holds the turn in the "
            f"CAD, but the robot builds it movable; `type: fixed` in "
            f"joints.yaml holds it",
            subject=t)


# What an ANGLE / PERPENDICULAR mate that keeps two directions parallel
# (mate_relation.parallel_angle_mates) states, in its note
_HOLDING_MATE = {
    "ANGLE": "at 0 or 180 degrees it keeps two directions parallel",
    "PERPENDICULAR": "it holds an edge perpendicular to a face",
}
