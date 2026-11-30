"""Screw diagnostics: the size a hole takes, whether a screw holds, how few types.

Three questions about the fasteners in a package, each answered without CAD
running (``graph.json`` plus the meshes beside it):

1. **Which screw size fits a concentric mate?**  Each hole diameter can play one
   of four roles for a metric screw of size S -- a tap/pilot hole the thread
   cuts into, the shank of a modelled screw, a clearance hole it passes
   through, or a counterbore for its head -- and a size is only accepted when
   EVERY diameter of the mate has a role for it.  Reading the larger diameter
   alone calls an M2 pilot hole plus its head counterbore (φ1.7 / φ4.2) an M4.
   See :func:`classify_holes`.

2. **Does a modelled screw hold, and does it stop where it should?**  The
   screw's own mesh gives its axis, the bearing plane under the head, the
   length under the head and the shank diameter.  Rays parallel to the axis on
   a ring just inside the thread's major radius then find where OTHER parts
   have material the thread cuts into -- a clearance hole leaves that ring
   empty, a tap or pilot hole (or solid vendor geometry with no hole modelled)
   does not.  From that profile: the thread engaged must reach
   :data:`ENGAGEMENT_RATIO` times the diameter (or fill all the threaded
   material there is), and the tip must end inside the threaded material or in
   free space, not inside another part.  See :func:`check_screw`.

3. **How few screw types fasten every position?**  Each checked position has a
   set of stock lengths that pass both rules there; choosing one type (thread x
   length) per position with the fewest DISTINCT types is a set cover, solved
   exactly because the instances are tiny.  With an inventory (only the screws
   a kit ships with) the same search answers whether the kit fastens every
   position and which it does not.  See :func:`choose_stock`.

:func:`analyze` runs all three on a :class:`~sw2robot.exporter.state.GraphState`;
:mod:`sw2robot.exporter.check` turns the result into findings.

Ray casting is plain numpy (Moller-Trumbore), so no spatial-index dependency is
needed; each screw only tests the triangles near it.
"""
from __future__ import annotations

import itertools
import os
import re

import numpy as np

from .model import is_fastener_part

MM = 0.001                      # metres per millimetre

# ------------------------------------------------------------- hole sizes
# size -> (major diameter, tap drill, clearance grades 1/2/3, pan-head dk), mm.
# - Clearance holes, grades 1/2/3: JIS B 1001:1985 (the same values as ISO 273
#   fine/medium/coarse for the sizes both list).
#   https://jis.eomec.com/jisb10011985
#   https://www.nbk1560.com/resources/other/article/technical-20-diameter-of-clearance-holes-and-counterbores-for-bolts-and-screws/
# - Tap drills for coarse threads: https://www.guhring.co.jp/techinfo/techinfo03/
# - Pan-head diameters: ISO 7045 dk.  M2.6 is not an ISO size and reuses M2.5.
SCREW_TABLE = {
    "M2": (2.0, 1.6, (2.2, 2.4, 2.6), 4.0),
    "M2.5": (2.5, 2.05, (2.7, 2.9, 3.1), 5.0),
    "M2.6": (2.6, 2.15, (2.8, 3.0, 3.2), 5.0),
    "M3": (3.0, 2.5, (3.2, 3.4, 3.6), 5.6),
    "M4": (4.0, 3.3, (4.3, 4.5, 4.8), 7.5),
}
# M5 and up are left out on purpose: in small robots the concentric fits at φ5+
# are pins, shafts and bearings (a φ5.0 pin pressed into φ4.85, paired φ6.76
# bores), and hole diameters alone cannot tell those from a screw.  Add sizes
# only together with evidence that separates them.

# Match tolerance on a tabulated diameter (mm): the CAD rounds hole diameters
# to 0.1 mm, and a fit 0.15 mm off is already the next grade.
TOLERANCE = 0.15

# A modelled shank is drawn at the major diameter; within this (mm) it is one.
SHANK_TOLERANCE = 0.05

# Pilot holes for self-tapping screws in plastic run below the metal tap drill;
# accept down to this fraction of it.
PILOT_MIN_RATIO = 0.9

# A counterbore is at least the head diameter minus the first value and at most
# the head diameter plus the second (mm).
HEAD_SLACK = (0.3, 1.0)

# Candidates whose error is this close to the best are reported as ambiguous
# ("M3/M4") rather than silently picking one.  With no tap hole or shank the
# pair is only two aligned clearance holes, and every size within the match
# tolerance is equally plausible.
AMBIGUITY_MM = 0.06
AMBIGUITY_UNTHREADED_MM = TOLERANCE

# Sizes whose tabulated holes differ by less than the modelling precision; when
# one fits, both are named.
TWINS = ({"M2.5", "M2.6"},)

# --------------------------------------------------------- engagement rules
# Least thread engaged, as a fraction of the nominal diameter.  0.75 d is a
# design rule of thumb for a screw in a tapped hole (not a standard); a blind
# hole shallower than that only has to be filled.
ENGAGEMENT_RATIO = 0.75

# Probe ring radius as a fraction of the shank radius: inside the major
# diameter (where a thread cuts) but outside any tap drill.
RING_RATIO = 0.9

# Radius of the near-axis probe that tells a hole from solid, as a fraction of
# the thread probe ring.
AXIS_PROBE_RATIO = 0.2

# Rays per ring; a depth counts as material where at least half agree, which
# tolerates the odd missing triangle of a non-watertight CAD tessellation.
RAYS = 8

# How far past the tip to look for what a longer screw would run into (m).
LOOK_PAST = 0.010

# Depth sampling step along the axis (m).
STEP = 0.00005

# Name length vs. geometry tolerance (m): the length a name promises and the
# mesh under the head may differ by tessellation, not by a stock step (>= 1 mm).
LENGTH_TOLERANCE = 0.0003

# A vertex farther than this times the shank radius from the axis belongs to
# the head; a part without such vertices (pin, rod, nut, washer) is not a
# headed screw and is not length-checked.
HEAD_RATIO = 1.3

# Stock lengths (mm) tried at every position.  The catalogue series for ISO
# 7045 pan-head screws, not a standard-mandated list:
# https://www.mcmaster.com/products/screws/specifications-met~iso-7045/
STOCK_LENGTHS_MM = (3, 4, 5, 6, 8, 10, 12, 14, 16, 20)

# Give up the exact set cover above this many candidate types (never reached on
# real robots: ~10 lengths x ~3 threads).
MAX_CANDIDATES = 40

# A hole-pair mate is on a modelled screw's axis when its axis is within this
# distance (m) of the screw's and parallel to it within AXIS_PARALLEL (|cos|).
AXIS_MATCH = 0.0003
AXIS_PARALLEL = 0.999

# "M3x6", "M2.5 x 8", "m3X10" -- the thread and the length under the head.
NAME_PATTERN = re.compile(r"M\s?(\d+(?:\.\d+)?)\s?x\s?(\d+(?:\.\d+)?)",
                          re.IGNORECASE)

CONCENTRIC = "CONCENTRIC"


# ======================================================== 1. hole -> size
def hole_roles(diameter, size):
    """Roles one hole diameter can play for a screw size.

    Parameters
    ----------
    diameter : float
        Hole (or shank) diameter in millimetres.
    size : str
        A key of :data:`SCREW_TABLE`.

    Returns
    -------
    list[tuple[str, float]]
        ``(role, error_mm)`` for each of ``tap``, ``shank``, ``clearance`` and
        ``counterbore`` the diameter fits.
    """
    major, tap, clearance, head = SCREW_TABLE[size]
    roles = []
    if tap * PILOT_MIN_RATIO - TOLERANCE <= diameter < major:
        roles.append(("tap", abs(diameter - tap)))
    if abs(diameter - major) <= SHANK_TOLERANCE:
        roles.append(("shank", abs(diameter - major)))
    if clearance[0] - TOLERANCE <= diameter <= clearance[2] + TOLERANCE:
        roles.append(("clearance", min(abs(diameter - c) for c in clearance)))
    if head - HEAD_SLACK[0] <= diameter <= head + HEAD_SLACK[1]:
        roles.append(("counterbore", abs(diameter - head)))
    return roles


def _best_assignment(diameters, size):
    """Lowest-error role per diameter, or None if one has no role.

    Two tap holes on one axis cannot be screwed together (neither side lets the
    screw pass), one axis holds one screw, not two shanks, and a counterbore
    needs a hole under it; those assignments are rejected.
    """
    choices = []
    for diameter in diameters:
        roles = hole_roles(diameter, size)
        if len(roles) == 0:
            return None
        choices.append(roles)
    best = None
    for picked in itertools.product(*choices):
        names = [role for role, _ in picked]
        if (names.count("tap") > 1 or names.count("shank") > 1
                or all(n == "counterbore" for n in names)):
            continue
        error = sum(e for _, e in picked)
        if best is None or error < best[1]:
            best = (names, error)
    return best


def classify_holes(diameters_mm):
    """Screw size(s) consistent with every diameter of one concentric mate.

    Parameters
    ----------
    diameters_mm : sequence of float
        The mate's cylinder diameters in millimetres (one or two).

    Returns
    -------
    dict | None
        ``{"size", "roles", "threaded", "candidates"}``.  ``size`` is one
        designation, or several joined by ``/`` when the table cannot tell them
        apart; ``roles`` gives each diameter's role for the first candidate;
        ``threaded`` says a tap hole or a shank backs the answer (two clearance
        holes alone are weak evidence).  None when no screw size fits.
    """
    diameters = [float(d) for d in diameters_mm if d is not None and d > 0]
    if len(diameters) == 0:
        return None
    scored = []
    for size in SCREW_TABLE:
        assignment = _best_assignment(diameters, size)
        if assignment is None:
            continue
        roles, error = assignment
        # A thread has to bite somewhere, or a modelled screw has to be there;
        # a lone diameter has no partner to be threaded against.
        threaded = len(diameters) > 1 and ("tap" in roles or "shank" in roles)
        scored.append((not threaded, error, size, roles))
    if len(scored) == 0:
        return None
    scored.sort(key=lambda s: (s[0], s[1]))
    first = scored[0]
    window = (AMBIGUITY_MM if not first[0]
              else AMBIGUITY_UNTHREADED_MM * len(diameters))
    close = [s for s in scored if s[0] == first[0] and s[1] - first[1] <= window]
    names = {s[2] for s in close}
    for twins in TWINS:
        if names & twins:
            close += [s for s in scored
                      if s[2] in twins - names and s[0] == first[0]]
    order = list(SCREW_TABLE)
    close.sort(key=lambda s: order.index(s[2]))
    return {
        "size": "/".join(s[2] for s in close),
        "roles": list(first[3]),
        "threaded": not first[0],
        "candidates": [s[2] for s in scored],
    }


def hole_fits_screw(diameter, size):
    """Whether a hole a modelled screw sits in can belong to that screw.

    Parameters
    ----------
    diameter : float
        The hole's diameter in millimetres.
    size : str
        The screw's thread, a key of :data:`SCREW_TABLE`.

    Returns
    -------
    bool
        True when the hole is a tap/pilot, clearance or counterbore hole for
        the size -- or is drawn at the major diameter itself, which hobby CAD
        often does for a hole the screw merely passes through.
    """
    major = SCREW_TABLE[size][0]
    if abs(diameter - major) <= SHANK_TOLERANCE:
        return True
    return any(role != "shank" for role, _ in hole_roles(diameter, size))


# ==================================================== 2. screw geometry
def measure_screw(mesh):
    """Axis, bearing point, length under the head and shank diameter.

    The axis is the principal direction about which the vertex cloud is
    rotationally symmetric -- the one whose two OTHER principal variances are
    equal.  Longest extent is not enough: a short screw with a wide head (M4x3)
    is wider than it is long.  The head is the end with the larger radial
    extent.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        World-frame screw mesh (metres).

    Returns
    -------
    dict | None
        None when the mesh has no head (a pin, a rod, a nut or a washer).
        Otherwise ``axis`` (unit, head -> tip), ``bearing`` (point on the axis
        in the plane under the head), ``under_head`` (m), ``diameter`` (m).
    """
    vertices = np.asarray(mesh.vertices, float)
    center = vertices.mean(axis=0)
    offsets = vertices - center
    _, singular, basis = np.linalg.svd(offsets, full_matrices=False)
    variance = singular ** 2

    def asymmetry(index):
        others = [variance[j] for j in range(3) if j != index]
        return abs(others[0] - others[1]) / (others[0] + others[1])

    # near-ties (a stubby screw) are broken by extent along the axis
    order = sorted(range(3), key=lambda i: (round(asymmetry(i), 2),
                                            -np.ptp(offsets @ basis[i])))
    axis = basis[order[0]]
    heights = offsets @ axis
    length = np.ptp(heights)
    radial = offsets - np.outer(heights, axis)
    radius = np.linalg.norm(radial, axis=1)
    low = heights < heights.min() + 0.25 * length
    high = heights > heights.max() - 0.25 * length
    if radius[low].max() < radius[high].max():
        axis = -axis
        heights = -heights
        low, high = high, low
    shank_radius = radius[high].max()
    on_axis = center + radial[high].mean(axis=0)
    head = radius > shank_radius * HEAD_RATIO
    if not head.any():
        return None
    bearing = heights[head].max()
    return {
        "axis": axis,
        "bearing": on_axis + axis * bearing,
        "under_head": float(heights.max() - bearing),
        "diameter": float(2 * shank_radius),
    }


def _ray_hits(origin, direction, triangles):
    """Sorted distances where a ray crosses ``triangles`` (n, 3, 3)."""
    edge1 = triangles[:, 1] - triangles[:, 0]
    edge2 = triangles[:, 2] - triangles[:, 0]
    p = np.cross(direction, edge2)
    det = np.einsum("ij,ij->i", edge1, p)
    valid = np.abs(det) > 1e-18
    inv = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
    t_vec = origin - triangles[:, 0]
    u = np.einsum("ij,ij->i", t_vec, p) * inv
    q = np.cross(t_vec, edge1)
    v = (q @ direction) * inv
    t = np.einsum("ij,ij->i", edge2, q) * inv
    hit = valid & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0)
    return np.unique(np.round(t[hit], 7))


def _near_triangles(triangles, point, axis, reach, radius):
    """Triangles that can touch the probe cylinder."""
    along = (triangles - point) @ axis
    # a large flat triangle can cover the axis with every vertex far away, so
    # bound by centroid distance minus the triangle's size
    centroid = triangles.mean(axis=1) - point
    centroid_across = np.linalg.norm(
        centroid - np.outer(centroid @ axis, axis), axis=1)
    size = np.linalg.norm(
        triangles - triangles.mean(axis=1, keepdims=True), axis=2).max(axis=1)
    keep = ((along.max(axis=1) >= 0) & (along.min(axis=1) <= reach)
            & (centroid_across - size <= radius * 2))
    return triangles[keep]


def material_profile(origin, axis, radius, triangles, reach):
    """Where a part has material on the probe ring, sampled by depth.

    Each ray's crossings are paired by parity (entry, exit); a ray that ends
    inside the mesh means solid up to ``reach``.

    Parameters
    ----------
    origin : numpy.ndarray
        Ring centre (the screw's bearing point), metres.
    axis : numpy.ndarray
        Unit direction the rays travel (head -> tip).
    radius : float
        Ring radius (m).
    triangles : numpy.ndarray
        ``(n, 3, 3)`` world-frame triangles of the part.
    reach : float
        How far along the axis to sample (m).

    Returns
    -------
    numpy.ndarray
        One bool per :data:`STEP` from 0 to ``reach``.
    """
    samples = np.arange(0.0, reach, STEP)
    near = _near_triangles(triangles, origin, axis, reach, radius)
    if len(near) == 0:
        return np.zeros(len(samples), dtype=bool)
    helper = np.array([1.0, 0.0, 0.0])
    if abs(axis @ helper) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    votes = np.zeros(len(samples), dtype=int)
    for k in range(RAYS):
        angle = 2 * np.pi * k / RAYS
        start = origin + radius * (np.cos(angle) * u + np.sin(angle) * w)
        hits = _ray_hits(start, axis, near)
        crossings = np.searchsorted(hits, samples, side="right")
        votes += (crossings % 2 == 1)
    return votes * 2 >= RAYS


def _runs(mask):
    """``(start, stop)`` index pairs of True runs in a bool array."""
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _thread_from_diameter(diameter_mm):
    """The tabulated thread whose major diameter is nearest, within tolerance."""
    best = min(SCREW_TABLE, key=lambda s: abs(SCREW_TABLE[s][0] - diameter_mm))
    if abs(SCREW_TABLE[best][0] - diameter_mm) <= TOLERANCE:
        return best
    return None


def check_screw(name, label, mesh, others, geometry=None):
    """Length and engagement verdict for one modelled screw.

    Parameters
    ----------
    name : str
        Full path of the screw component.
    label : str
        Its catalogue name (part file stem), read for ``M3x6``.
    mesh : trimesh.Trimesh
        World-frame screw mesh (metres).
    others : dict
        Full path -> ``(n, 3, 3)`` world-frame triangles of every part a thread
        can cut into (every leaf part except the headed screws).
    geometry : dict | None
        :func:`measure_screw` of ``mesh`` when the caller already has it.

    Returns
    -------
    dict | None
        None when the mesh has no head.  Otherwise ``name``, ``label``,
        ``thread`` (``"M3"``; from the name, else from the shank),
        ``name_thread`` / ``nominal_mm`` (what the name says, or None),
        ``diameter_mm`` / ``under_head_mm`` (geometry), ``length_ok``,
        ``bite_mm``, ``needed_mm``, ``fill_all`` (the hole is shallower than
        the engagement rule, so filling it is enough), ``threaded_into`` (part
        path or None), ``holds``, ``stops`` (``"ok"`` / ``"unchecked"`` -- the
        threaded part is solid past the tip, tap depth unknown / ``"pokes"`` --
        the tip runs into another part / ``"bottoms"`` -- only its own hole's
        bottom is in the way), ``poke_into``, ``exits_mm`` (how far the tip
        leaves the threaded part into free space), ``also_threaded`` (clamped
        parts whose hole is under the thread diameter), ``hole_depth_mm``,
        ``depth_known``, ``feasible_lengths_mm`` (stock lengths passing both
        rules here) and ``feasible_if_deeper_mm`` (ones that fail only by
        bottoming out in their own hole).
    """
    if geometry is None:
        geometry = measure_screw(mesh)
    if geometry is None:
        return None
    axis = geometry["axis"]
    bearing = geometry["bearing"]
    under = geometry["under_head"]
    diameter_mm = geometry["diameter"] / MM
    match = NAME_PATTERN.search(label)
    name_thread = f"M{match.group(1)}" if match else None
    nominal = float(match.group(2)) * MM if match else None
    thread = name_thread or _thread_from_diameter(diameter_mm)
    major_mm = float(match.group(1)) if match else diameter_mm
    # two extra samples so a stock length exactly LOOK_PAST beyond the modelled
    # one is still judged
    reach = under + LOOK_PAST + 2 * STEP
    radius = geometry["diameter"] / 2 * RING_RATIO

    profiles = {}
    holed = {}
    for other, triangles in others.items():
        lo = triangles.reshape(-1, 3).min(axis=0)
        hi = triangles.reshape(-1, 3).max(axis=0)
        if np.any(bearing < lo - reach) or np.any(bearing > hi + reach):
            continue
        profile = material_profile(bearing, axis, radius, triangles, reach)
        if profile.any():
            profiles[other] = profile
            # material on the ring but not near the axis: a hole.  The near-axis
            # probe is a small ring, not the axis itself: a hole bottom is a
            # triangle fan around the axis, and a ray through the fan's centre
            # vertex misses every triangle.
            on_axis = material_profile(bearing, axis, radius * AXIS_PROBE_RATIO,
                                       triangles, reach)
            holed[other] = profile & ~on_axis

    tip_index = round(under / STEP)
    result = {
        "name": name,
        "label": label,
        "thread": thread,
        "name_thread": name_thread,
        "nominal_mm": None if nominal is None else round(nominal / MM, 2),
        "diameter_mm": round(diameter_mm, 2),
        "under_head_mm": round(under / MM, 2),
        "length_ok": bool(nominal is None
                          or abs(nominal - under) <= LENGTH_TOLERANCE),
        "bite_mm": 0.0,
        "needed_mm": None,
        "fill_all": False,
        "threaded_into": None,
        "holds": False,
        "stops": "unchecked",
        "poke_into": [],
        "exits_mm": 0.0,
        "also_threaded": [],
        "hole_depth_mm": None,
        "depth_known": False,
        "feasible_lengths_mm": [],
        "feasible_if_deeper_mm": [],
    }

    # The threaded part is the one whose material run reaches deepest along the
    # shank, preferring runs that are a hole (a solid part the tip reaches is
    # something it pokes into).  Only when no holed run exists is a solid part
    # taken: vendor CAD often leaves the tapped hole unmodelled, so its depth
    # is then unknown.
    best = None
    for prefer_hole in (True, False):
        for other, profile in profiles.items():
            mask = holed[other] if prefer_hole else profile
            for start, stop in _runs(mask[:tip_index]):
                if best is None or stop > best[2]:
                    best = (other, start, stop, prefer_hole)
        if best is not None:
            break
    if best is None:
        # too short to reach anything: take the nearest run ahead, so the
        # verdict (bite 0) and the longer stock lengths still count
        for prefer_hole in (True, False):
            for other, profile in profiles.items():
                mask = holed[other] if prefer_hole else profile
                for start, stop in _runs(mask):
                    if start >= tip_index and (best is None or start < best[1]):
                        best = (other, start, stop, prefer_hole)
            if best is not None:
                break
    if best is None:
        return result               # nothing for the thread to bite into
    other, start, _, is_hole = best
    threaded = holed[other] if is_hole else profiles[other]
    run_stop = next(stop for s, stop in _runs(threaded) if s == start)
    solid_past_reach = run_stop >= len(profiles[other])
    available = (run_stop - start) * STEP
    needed = ENGAGEMENT_RATIO * major_mm * MM
    fill_all = not solid_past_reach and available < needed
    if fill_all:
        needed = available

    # material BEFORE the threaded run belongs to a clamped part whose hole is
    # smaller than the thread
    also_threaded = sorted(part for part, profile in profiles.items()
                           if part != other and profile[:start].any())

    def bite_at(index):
        return max(0, min(run_stop, index) - start) * STEP

    def pokes_at(index):
        # includes the threaded part itself past its hole (a blind hole's bottom)
        hits = []
        for part, profile in profiles.items():
            mask = profile[start:index].copy()
            if part == other:
                mask[:max(0, run_stop - start)] = False
            if mask.any():
                hits.append(part)
        return sorted(hits)

    bite = bite_at(tip_index)
    poke_into = pokes_at(tip_index)
    # reaching only the bottom of its own hole is told apart from running into
    # another part: vendor CAD often draws a pilot hole shallower than the real
    # tapped depth, so it may be a drawing shortcut rather than a design error
    if poke_into and poke_into != [other]:
        stops = "pokes"
    elif poke_into:
        stops = "bottoms"
    elif run_stop >= tip_index and solid_past_reach:
        stops = "unchecked"
    else:
        stops = "ok"

    # every stock length the probe reaches, judged by the same rules; and the
    # ones that only fail by bottoming out in their own hole
    feasible = []
    if_deeper = []
    for length in STOCK_LENGTHS_MM:
        index = round(length * MM / STEP)
        if index >= len(profiles[other]):
            break
        if bite_at(index) < needed - STEP:
            continue
        hits = pokes_at(index)
        if not hits:
            feasible.append(length)
        elif hits == [other]:
            if_deeper.append(length)

    result.update({
        "threaded_into": other,
        "bite_mm": round(bite / MM, 2),
        "needed_mm": round(needed / MM, 2),
        "fill_all": bool(fill_all),
        "holds": bool(bite >= needed - STEP),
        "stops": stops,
        "poke_into": poke_into,
        "exits_mm": round(max(0, tip_index - run_stop) * STEP / MM, 2),
        "also_threaded": also_threaded,
        "hole_depth_mm": round(available / MM, 2),
        "depth_known": not solid_past_reach,
        "feasible_lengths_mm": feasible,
        "feasible_if_deeper_mm": if_deeper,
    })
    return result


# ==================================================== 3. fewest types
def type_name(screw_type):
    """``("M3", 6.0)`` -> ``"M3x6"``."""
    thread, length = screw_type
    return f"{thread}x{length:g}"


def parse_type(text):
    """``"M3x6"`` -> ``("M3", 6.0)``.

    Raises
    ------
    ValueError
        When ``text`` is not ``M<thread>x<length>``.
    """
    match = re.fullmatch(r"\s*(M\d+(?:\.\d+)?)\s*[xX]\s*(\d+(?:\.\d+)?)\s*",
                         text, re.IGNORECASE)
    if match is None:
        raise ValueError(f"not a screw type (M<thread>x<length>): {text!r}")
    return match.group(1).upper(), float(match.group(2))


def choose_stock(results, inventory=None):
    """Smallest set of screw types covering every checked position.

    Parameters
    ----------
    results : list[dict]
        :func:`check_screw` results.
    inventory : list[str] | None
        The only types allowed (``["M2x6", "M3x6"]``, e.g. the screws shipped
        with the servos); every stock length when None.

    Returns
    -------
    dict | None
        ``types`` (chosen type names), ``assignment`` (screw name -> type
        name), ``changes`` (positions whose modelled type is replaced,
        ``{"name", "from", "to"}``), ``uncovered`` (screw names no allowed
        type fastens), ``modelled_types`` (distinct types the CAD uses) and
        ``depth_unknown`` (assigned positions whose hole depth the CAD does
        not give, so their pass covers engagement only, not the tip).  None
        when there are more than :data:`MAX_CANDIDATES` candidate types.
    """
    allowed = None
    if inventory is not None:
        allowed = {parse_type(t) for t in inventory}
    options = {}
    uncovered = []
    current = {}
    for r in results:
        if r["name_thread"] is not None and r["nominal_mm"] is not None:
            current[r["name"]] = (r["name_thread"], float(r["nominal_mm"]))
        choices = ({(r["thread"], float(length))
                    for length in r["feasible_lengths_mm"]}
                   if r["thread"] is not None else set())
        if allowed is not None:
            choices &= allowed
        if choices:
            options[r["name"]] = choices
        else:
            uncovered.append(r["name"])

    def pick(choice, name):
        """Keep the modelled type when it passes; else the shortest."""
        usable = sorted(choice, key=lambda t: t[1])
        if current.get(name) in usable:
            return current[name]
        return usable[0]

    candidates = sorted(set().union(*options.values())) if options else []
    if len(candidates) > MAX_CANDIDATES:
        return None
    chosen = []
    for size in range(1, len(candidates) + 1):
        best = None
        for combo in itertools.combinations(candidates, size):
            picked = set(combo)
            if not all(picked & choice for choice in options.values()):
                continue
            # among equally few types: change the fewest modelled screws, then
            # prefer short ones (less to poke, less to carry)
            changed = sum(1 for name, choice in options.items()
                          if pick(picked & choice, name) != current.get(name))
            key = (changed, sum(length for _, length in combo))
            if best is None or key < best[0]:
                best = (key, combo)
        if best is not None:
            chosen = list(best[1])
            break

    assignment = {}
    changes = []
    for name, choice in options.items():
        screw_type = pick(set(chosen) & choice, name)
        assignment[name] = type_name(screw_type)
        if current.get(name) is not None and screw_type != current[name]:
            changes.append({"name": name, "from": type_name(current[name]),
                            "to": type_name(screw_type)})
    return {
        "types": [type_name(t) for t in chosen],
        "assignment": assignment,
        "changes": changes,
        "uncovered": sorted(uncovered),
        "modelled_types": sorted({type_name(t) for t in current.values()}),
        "depth_unknown": sorted(r["name"] for r in results
                                if r["name"] in options
                                and not r.get("depth_known", False)),
    }


# ==================================================== the package walk
def leaf_parts(graph):
    """Every visible leaf part and sub-assembly instance, posed in the world.

    Returns
    -------
    tuple[list, list]
        ``(parts, instances)``: ``parts`` is ``[(path, component, world)]`` for
        every leaf part at any depth; ``instances`` is ``[(path, sub-graph,
        world)]`` for every sub-assembly instance whose internals are known.
        A path is the full nested Name2 (``"leg-1/screw-2"``).  Poses use the
        as-posed ``deep_worlds`` when the extract captured them, and parts the
        extract lists as ``hidden`` are left out (with everything under them).
        Downstream tools that place parts in the world should walk the graph
        with this rather than compose ``world`` matrices themselves, which
        misplaces any instance whose sub-assembly is posed differently from
        its file (a servo horn turned in place, a flexible sub-assembly).
    """
    deep = graph.deep_worlds or {}
    hidden = set(graph.hidden or ())
    parts, instances = [], []

    def walk(prefix, components, parent_world, branch):
        for c in components:
            path = f"{prefix}/{c.name}" if prefix else c.name
            if path in hidden:
                continue
            if path in deep:
                world = np.array(deep[path], float).reshape(4, 4)
            else:
                world = parent_world @ c.world_matrix()
            sub = graph.subassemblies.get(c.part_path) if c.is_subassembly \
                else None
            # a sub-assembly cannot contain itself; guard anyway so a corrupt
            # graph cannot spin here
            if sub is not None and c.part_path not in branch:
                instances.append((path, sub, world))
                walk(path, sub.components, world, branch | {c.part_path})
            else:
                parts.append((path, c, world))

    walk("", graph.components, np.eye(4), frozenset())
    return parts, instances


def _part_label(component):
    """Catalogue name of a part: its file stem, else the instance name."""
    if component.part_path:
        stem = re.split(r"[\\/]", component.part_path)[-1]
        return stem.rsplit(".", 1)[0]
    return component.name


def _concentric_mates(graph, instances):
    """Every concentric mate in the world frame, with full owner paths.

    Returns
    -------
    list[dict]
        ``{"owners", "diameters_mm", "point", "dir"}``; ``owners`` and
        ``diameters_mm`` are parallel, one slot per mate entity.
    """
    scopes = [("", graph.edges, np.eye(4))]
    scopes += [(path, sub.edges, world) for path, sub, world in instances]
    out = []
    for prefix, edges, world in scopes:
        for edge in edges:
            for mate in edge.mates or ():
                if mate.type != CONCENTRIC or not mate.owners:
                    continue
                owners = [f"{prefix}/{o}" if prefix else o for o in mate.owners]
                diameters = [None if r is None else round(r * 2 / MM, 2)
                             for r in mate.radii]
                point = direction = None
                if mate.points and mate.dirs:
                    point = world[:3, :3] @ np.asarray(mate.points[0], float) \
                        + world[:3, 3]
                    direction = world[:3, :3] @ np.asarray(mate.dirs[0], float)
                out.append({"owners": owners, "diameters_mm": diameters,
                            "point": point, "dir": direction})
    return out


def _load_mesh(pkg_dir, mesh_file, cache):
    """World-independent mesh of a ``mesh_file``, metres, loaded once."""
    if mesh_file in cache:
        return cache[mesh_file]
    from .ros_export import _load_mesh_metres
    root = os.path.realpath(pkg_dir)
    path = os.path.realpath(os.path.join(
        root, *mesh_file.replace("\\", "/").split("/")))
    mesh = None
    # the same containment rule as the check's mesh-outside-package finding
    if os.path.commonpath([root, path]) == root and os.path.exists(path):
        mesh = _load_mesh_metres(path)
    cache[mesh_file] = mesh
    return mesh


def _on_axis(mate, axes):
    """Whether a mate's axis coincides with one of the screws' axes."""
    if mate["point"] is None or mate["dir"] is None:
        return False
    d = mate["dir"] / max(np.linalg.norm(mate["dir"]), 1e-12)
    for point, axis in axes:
        if abs(float(d @ axis)) < AXIS_PARALLEL:
            continue
        offset = mate["point"] - point
        across = offset - (offset @ axis) * axis
        if np.linalg.norm(across) <= AXIS_MATCH:
            return True
    return False


def analyze(graph, pkg_dir, extra=None, keep=None, inventory=None):
    """Run the screw diagnostics on a package.

    Parameters
    ----------
    graph : GraphState
    pkg_dir : str
        Directory the mesh paths are relative to.
    extra, keep : list[str] | None
        The joint config's ``fastener:`` / ``not_fastener:`` substrings, as
        :func:`sw2robot.exporter.model.is_fastener_part` takes them.
    inventory : list[str] | None
        Screw types the stock plan may use, as :func:`choose_stock` takes it.

    Returns
    -------
    dict
        ``screws`` (:func:`check_screw` results, path order), ``unmeshed``
        (fastener paths with no loadable mesh), ``hole_mismatch`` (``{"name",
        "thread", "owner", "diameter_mm", "holes_suggest"}`` for each hole a
        modelled screw sits in that cannot belong to its size),
        ``hole_positions`` (screw-sized hole-pair mates with no modelled screw:
        ``{"owners", "diameters_mm", "size", "roles"}``) and ``stock``
        (:func:`choose_stock`, or None with no checked screw), and
        ``inventory`` (the allowed types, or None).
    """
    parts, instances = leaf_parts(graph)
    fastener_paths = {path for path, c, _ in parts
                      if c.is_fastener
                      or is_fastener_part(c.name, c.part_path, extra, keep)}
    out = {"screws": [], "unmeshed": [], "hole_mismatch": [],
           "hole_positions": [], "stock": None,
           "inventory": None if inventory is None else list(inventory)}
    mates = _concentric_mates(graph, instances)
    cache = {}
    screws = {}
    others = {}
    if fastener_paths:
        for path, c, world in parts:
            mesh = _load_mesh(pkg_dir, c.mesh_file, cache) if c.mesh_file \
                else None
            if mesh is None:
                if path in fastener_paths:
                    out["unmeshed"].append(path)
                continue
            posed = mesh.copy()
            posed.apply_transform(world)
            # a headless fastener (nut, washer, pin) is material a thread can
            # meet; a headed screw is a position of its own
            geometry = measure_screw(posed) if path in fastener_paths else None
            if geometry is not None:
                screws[path] = (c, posed, geometry)
            else:
                others[path] = np.asarray(posed.triangles, float)
    axes = []
    for path in sorted(screws):
        c, mesh, geometry = screws[path]
        out["screws"].append(check_screw(path, _part_label(c), mesh, others,
                                         geometry))
        axes.append((geometry["bearing"], geometry["axis"]))

    # the holes each modelled screw sits in must fit its size
    by_name = {r["name"]: r for r in out["screws"]}
    seen = set()
    for mate in mates:
        for path in set(mate["owners"]) & set(by_name):
            thread = by_name[path]["thread"]
            if thread not in SCREW_TABLE:
                continue
            for owner, d in zip(mate["owners"], mate["diameters_mm"]):
                if owner == path or d is None or (path, owner, d) in seen:
                    continue
                seen.add((path, owner, d))
                if not hole_fits_screw(d, thread):
                    suggest = classify_holes([d])
                    out["hole_mismatch"].append({
                        "name": path, "thread": thread, "owner": owner,
                        "diameter_mm": d,
                        "holes_suggest": suggest["size"] if suggest else None})

    # hole pairs no modelled screw fills: their size from the diameters alone
    positions = []
    for mate in mates:
        if set(mate["owners"]) & fastener_paths or _on_axis(mate, axes):
            continue
        result = classify_holes(mate["diameters_mm"])
        if result is None or not result["threaded"]:
            continue
        # GetMates lists each mate once per component: keep one per axis
        if any(_on_axis(mate, [(p["point"], p["axis"])]) for p in positions
               if p["point"] is not None):
            continue
        axis = None
        if mate["dir"] is not None:
            axis = mate["dir"] / max(np.linalg.norm(mate["dir"]), 1e-12)
        positions.append({"owners": mate["owners"],
                          "diameters_mm": mate["diameters_mm"],
                          "size": result["size"], "roles": result["roles"],
                          "point": mate["point"], "axis": axis})
    out["hole_positions"] = [{k: p[k] for k in ("owners", "diameters_mm",
                                                "size", "roles")}
                             for p in positions]
    if out["screws"]:
        out["stock"] = choose_stock(out["screws"], inventory=inventory)
    return out
