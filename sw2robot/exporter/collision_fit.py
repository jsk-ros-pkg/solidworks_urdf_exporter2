"""Fit collision primitives to a link's mesh (or a region of it).

The fitted primitives are ordinary ``collision:`` primitives
(:class:`sw2robot.exporter.collision.Primitive`, in the link frame), so they
land in the joint config like hand-made ones and can be tuned by hand after.

Two fits:

:func:`fit_spheres`
    A sphere set covering the mesh's SOLID, every sphere reaching at most
    about ``max_error`` past it (scikit-robot's
    :func:`~skrobot.planner.swept_sphere.compute_fitted_spheres` with
    ``solid='mesh'``: what the mesh itself encloses, not its convex hull, so
    a hook's inner arc stays open).  Ask for a ``count`` instead and the
    tolerance is searched for the tightest set of at most that many.
:func:`fit_capsule_chain`
    A chain of capsules along a curve-like (tube-like) solid: the solid's
    voxels are ordered by their geodesic distance from one end of it, the
    centroids of thin slices of that order make a medial polyline, and each
    segment of it becomes a capsule just wide enough to enclose the surface
    nearest to it.

:func:`crop_to_box` cuts a closed region out of a watertight mesh first, so
either fit can work on part of a link (the arc of a hook, not its shank).

:func:`fit_report` measures a fit: how far the mesh surface sits outside the
primitives (``uncovered``) and how far the primitives reach outside the mesh
(``overreach``), both in metres.
"""

from __future__ import annotations

import numpy as np

from .collision import CAPSULE, SPHERE, Primitive

# sphere fit: the tolerance search for a target count
SPHERE_SEARCH_STEPS = 14
# lower end of that search, as a fraction of the mesh's largest extent
SPHERE_MIN_TOLERANCE_FRACTION = 1e-3
# capsule chain: voxel pitch as a fraction of the solid's largest extent
CAPSULE_VOXELS_PER_EXTENT = 48
# slices of the geodesic order per capsule segment (the medial polyline)
CAPSULE_SLICES_PER_SEGMENT = 4
# the most segments a max_error capsule fit tries before it gives up
CAPSULE_MAX_SEGMENTS = 32
# a slice's medial point: the centroid of its voxels at least this deep,
# relative to its deepest one
MEDIAL_DEPTH_FRACTION = 0.9
# a medial polyline of at least this many slices drops its two end ones
MIN_SLICES_TO_TRIM_ENDS = 4
# neighbour radius of the voxel graph, in voxel pitches (26-connectivity)
VOXEL_NEIGHBOUR_PITCHES = np.sqrt(3.0) * 1.01
# fit_report sampling
REPORT_SURFACE_SAMPLES = 4000
REPORT_PRIMITIVE_SAMPLES = 400
REPORT_SEED = 0
# a primitive surface point counts as inside another primitive within this
UNION_SURFACE_EPS_M = 1e-9
# margin on a primitive's bounding radius against rounding (metres)
BOUNDING_SLACK_M = 1e-9

DEFAULT_SPHERE_PREFIX = "fit_sphere"
DEFAULT_CAPSULE_PREFIX = "fit_capsule"


class FitError(ValueError):
    """A fit that cannot run on the given mesh / region / settings."""


def _surface_samples(mesh, count):
    """``count`` reproducible points on ``mesh``'s surface.

    ``trimesh.sample.sample_surface`` takes ``seed`` from trimesh 4.0 on;
    the ``Trimesh.sample(seed=)`` shortcut only from 5.0, and it returns the
    same points.

    Parameters
    ----------
    mesh : trimesh.Trimesh
    count : int

    Returns
    -------
    numpy.ndarray
        ``(count, 3)``.
    """
    import trimesh.sample

    points, _ = trimesh.sample.sample_surface(mesh, count, seed=REPORT_SEED)
    return points


# ------------------------------------------------------------------ input
def link_mesh(urdf_root, pkg_dir, link_name):
    """A link's visual mesh(es) as one trimesh in the link frame (metres).

    Parameters
    ----------
    urdf_root : xml.etree.ElementTree.Element
        The working URDF.
    pkg_dir : str
        Its package directory.
    link_name : str
        The URDF link name.

    Returns
    -------
    trimesh.Trimesh

    Raises
    ------
    FitError
        When the link has no visual mesh to fit.
    """
    import trimesh

    from .geometry import urdf_origin_matrix
    from .ros_export import (
        MeshScaleError,
        _own_pkg_names,
        _resolve_mesh,
        mesh_scale,
        scaled_mesh_metres,
    )

    link = next((el for el in urdf_root.findall("link")
                 if el.get("name") == link_name), None)
    if link is None:
        raise FitError(f"the URDF has no link {link_name!r}")
    own = _own_pkg_names(pkg_dir)
    parts = []
    for visual in link.findall("visual"):
        mesh_el = visual.find("geometry/mesh")
        if mesh_el is None:
            continue
        _base, src, _ext = _resolve_mesh(pkg_dir, mesh_el.get("filename"),
                                         own_pkgs=own)
        if src is None:
            raise FitError(f"link {link_name!r}: mesh "
                           f"{mesh_el.get('filename')!r} not found")
        try:
            scale = mesh_scale(mesh_el)
        except MeshScaleError as exc:
            raise FitError(f"link {link_name!r}: {exc}") from exc
        mesh = scaled_mesh_metres(src, scale)
        mesh.apply_transform(urdf_origin_matrix(visual.find("origin")))
        parts.append(mesh)
    if not parts:
        raise FitError(f"link {link_name!r} has no visual mesh to fit")
    return trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]


def crop_to_box(mesh, center, half_extents):
    """The closed part of ``mesh`` inside an axis-aligned box.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Watertight.
    center, half_extents : array_like
        The box (mesh frame, metres).

    Returns
    -------
    trimesh.Trimesh
        Watertight, the cut faces capped.

    Raises
    ------
    FitError
        When the mesh is not watertight (a cut could not be capped) or the
        box holds none of it.
    """
    center = np.asarray(center, float)
    half = np.asarray(half_extents, float)
    if half.shape != (3,) or np.any(half <= 0):
        raise FitError(f"region half extents must be 3 positive numbers, "
                       f"got {half_extents!r}")
    if not mesh.is_watertight:
        raise FitError("cropping to a region needs a watertight mesh (its cut "
                       "faces are capped to keep a solid); fit the whole link "
                       "instead")
    out = mesh
    for axis in range(3):
        for sign in (1.0, -1.0):
            normal = np.zeros(3)
            normal[axis] = -sign          # keep the side inside the box
            origin = center.copy()
            origin[axis] += sign * half[axis]
            out = out.slice_plane(origin, normal, cap=True)
            if out is None or len(out.faces) == 0:
                raise FitError("the region holds none of the mesh")
    return out


# ------------------------------------------------------------- the fits
def _unique_names(prefix, count, taken):
    names, i = [], 0
    taken = set(taken or ())
    while len(names) < count:
        name = f"{prefix}_{i}"
        if name not in taken:
            names.append(name)
        i += 1
    return names


def _spheres(mesh, tol):
    from skrobot.planner.swept_sphere import compute_fitted_spheres

    return compute_fitted_spheres(mesh, tol=tol, solid="mesh")


def fit_spheres(mesh, max_error=None, count=None, prefix=DEFAULT_SPHERE_PREFIX,
                taken=()):
    """Spheres covering the solid ``mesh`` encloses.

    Give exactly one of ``max_error`` (how far a sphere may reach out of the
    solid, metres) or ``count`` (the most spheres; the tightest tolerance
    that keeps to it is searched for).

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Link frame, metres; closed (its inside is what is covered).
    max_error : float, optional
    count : int, optional
    prefix : str
        Name prefix of the spheres.
    taken : iterable of str
        Names already used on the link.

    Returns
    -------
    list of Primitive

    Raises
    ------
    FitError
    """
    if (max_error is None) == (count is None):
        raise FitError("give exactly one of max_error or count")
    if max_error is not None:
        if not max_error > 0:
            raise FitError(f"max_error must be positive, got {max_error!r}")
        centers, radii = _spheres(mesh, float(max_error))
    else:
        if int(count) != count or count < 1:
            raise FitError(f"count must be a positive integer, got {count!r}")
        extent = float(np.max(mesh.extents))
        lo, hi = extent * SPHERE_MIN_TOLERANCE_FRACTION, extent
        best = _spheres(mesh, hi)
        if len(best[0]) > count:
            raise FitError(f"even the loosest fit needs {len(best[0])} "
                           f"spheres; ask for at least that many")
        for _ in range(SPHERE_SEARCH_STEPS):
            mid = float(np.sqrt(lo * hi))
            trial = _spheres(mesh, mid)
            if len(trial[0]) <= count:
                best, hi = trial, mid
            else:
                lo = mid
        centers, radii = best
    names = _unique_names(prefix, len(radii), taken)
    return [Primitive(name=n, type=SPHERE, xyz=tuple(float(v) for v in c),
                      radius=float(r))
            for n, c, r in zip(names, centers, radii)]


def _solid_points(mesh):
    """Voxel centres inside the closed ``mesh``, each one's depth (distance
    to the nearest voxel outside, metres) and the voxel pitch."""
    from scipy import ndimage

    pitch = float(np.max(mesh.extents)) / CAPSULE_VOXELS_PER_EXTENT
    grid = mesh.voxelized(pitch).fill()
    points = np.asarray(grid.points)
    if len(points) < 2:
        raise FitError("the mesh encloses too little to fit capsules to")
    matrix = np.pad(np.asarray(grid.matrix, bool), 1)
    depth_grid = ndimage.distance_transform_edt(matrix) * pitch
    depth = depth_grid[tuple((np.asarray(grid.sparse_indices) + 1).T)]
    return points, depth, pitch


def _medial_polyline(points, depth, pitch, slices):
    """A polyline through the solid's middle: the solid's voxels are ordered
    by their geodesic distance from one end of it, cut into ``slices`` slices
    of that order, and each slice gives the centroid of its deepest voxels
    (the medial axis runs through those, also in the lopsided slices next to
    the end the distances start from)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    pairs = tree.query_pairs(VOXEL_NEIGHBOUR_PITCHES * pitch, output_type="ndarray")
    if len(pairs) == 0:
        raise FitError("the solid is too thin for its voxels to connect")
    weights = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    n = len(points)
    graph = coo_matrix((weights, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _ncomp, labels = connected_components(graph, directed=False)
    main = np.argmax(np.bincount(labels))
    keep = np.flatnonzero(labels == main)
    graph = graph.tocsr()[keep][:, keep]
    points = points[keep]
    depth = depth[keep]
    first = dijkstra(graph, directed=False, indices=0)
    a = int(np.argmax(np.where(np.isfinite(first), first, -1)))
    along = dijkstra(graph, directed=False, indices=a)
    along = np.where(np.isfinite(along), along, 0.0)
    edges = np.linspace(0.0, along.max(), slices + 1)
    centroids = []
    for k in range(slices):
        upper = along <= edges[k + 1] if k == slices - 1 else along < edges[k + 1]
        sel = np.flatnonzero((along >= edges[k]) & upper)
        if len(sel):
            deep = sel[depth[sel] >= MEDIAL_DEPTH_FRACTION * depth[sel].max()]
            centroids.append(points[deep].mean(axis=0))
    centroids = np.asarray(centroids)
    if len(centroids) >= MIN_SLICES_TO_TRIM_ENDS:
        # the end slices are the least medial (the distances start from a
        # corner); drop them and run the polyline out to the ends instead
        centroids = centroids[1:-1]
    if len(centroids) < 2:
        return centroids
    return np.vstack([_run_out(centroids[1], centroids[0], points, depth, pitch),
                      centroids,
                      _run_out(centroids[-2], centroids[-1], points, depth,
                               pitch)])


def _run_out(inner, end, points, depth, pitch):
    """The polyline's end point past ``end`` (coming from ``inner``): as far
    along that direction as the solid goes near its axis, less the solid's
    depth there, so an end sphere of that radius just reaches the end face."""
    t = end - inner
    norm = float(np.linalg.norm(t))
    if norm == 0.0:
        return end
    t = t / norm
    rel = points - end
    ahead = rel @ t
    lateral = np.linalg.norm(rel - ahead[:, None] * t, axis=1)
    near = np.linalg.norm(rel, axis=1) <= depth.max()
    radius = float(depth[near].max()) if np.any(near) else pitch
    on_axis = (lateral <= radius) & (ahead > 0.0)
    if not np.any(on_axis):
        return end
    # voxel centres sit half a pitch inside the surface
    reach = float(ahead[on_axis].max()) + 0.5 * pitch
    return end + max(reach - radius, 0.0) * t


def _resample(polyline, count):
    """``count`` points evenly spaced by arc length along ``polyline``."""
    seg = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, s[-1], count)
    return np.stack([np.interp(targets, s, polyline[:, i]) for i in range(3)],
                    axis=1)


def _point_segment_distance(points, a, b):
    ab = b - a
    denom = float(ab @ ab)
    t = np.zeros(len(points)) if denom == 0.0 else \
        np.clip((points - a) @ ab / denom, 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


def _capsule_between(name, a, b, radius):
    """A capsule primitive from end-sphere centre ``a`` to ``b``."""
    from skrobot.coordinates.math import matrix2xyzrpy

    axis = b - a
    length = float(np.linalg.norm(axis))
    M = np.eye(4)
    if length > 0.0:
        z = axis / length
        helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 \
            else np.array([0.0, 1.0, 0.0])
        x = np.cross(helper, z)
        x /= np.linalg.norm(x)
        M[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    M[:3, 3] = (a + b) / 2.0
    _xyz, rpy = matrix2xyzrpy(M)
    if length == 0.0:
        return Primitive(name=name, type=SPHERE,
                         xyz=tuple(float(v) for v in M[:3, 3]),
                         radius=float(radius))
    return Primitive(name=name, type=CAPSULE,
                     xyz=tuple(float(v) for v in M[:3, 3]),
                     rpy=tuple(float(v) for v in rpy),
                     radius=float(radius), length=length)


def _capsule_chain(mesh, segments, surface, points, depth, pitch, names):
    polyline = _medial_polyline(points, depth, pitch,
                                segments * CAPSULE_SLICES_PER_SEGMENT)
    if len(polyline) < 2:
        raise FitError("the solid has no length to put capsules along")
    nodes = _resample(polyline, segments + 1)
    dists = np.stack([_point_segment_distance(surface, nodes[k], nodes[k + 1])
                      for k in range(segments)], axis=1)
    nearest = np.argmin(dists, axis=1)
    prims = []
    for k in range(segments):
        mine = dists[nearest == k, k]
        radius = float(mine.max()) if len(mine) else pitch
        prims.append(_capsule_between(names[k], nodes[k], nodes[k + 1], radius))
    return prims


def fit_capsule_chain(mesh, segments=None, max_error=None,
                      prefix=DEFAULT_CAPSULE_PREFIX, taken=()):
    """A chain of capsules along a curve-like solid, enclosing its surface.

    Give exactly one of ``segments`` (how many capsules) or ``max_error``
    (add segments until no capsule reaches further than that out of the
    solid, up to :data:`CAPSULE_MAX_SEGMENTS`).

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Closed, link frame, metres (crop it to the curve-like part first).
    segments : int, optional
    max_error : float, optional
    prefix : str
    taken : iterable of str

    Returns
    -------
    list of Primitive

    Raises
    ------
    FitError
    """
    if (segments is None) == (max_error is None):
        raise FitError("give exactly one of segments or max_error")
    points, depth, pitch = _solid_points(mesh)
    surface = np.vstack([np.asarray(mesh.vertices),
                         _surface_samples(mesh, REPORT_SURFACE_SAMPLES)])
    if segments is not None:
        if int(segments) != segments or segments < 1:
            raise FitError(f"segments must be a positive integer, "
                           f"got {segments!r}")
        names = _unique_names(prefix, int(segments), taken)
        return _capsule_chain(mesh, int(segments), surface, points, depth,
                              pitch, names)
    if not max_error > 0:
        raise FitError(f"max_error must be positive, got {max_error!r}")
    report = None
    for n in range(1, CAPSULE_MAX_SEGMENTS + 1):
        names = _unique_names(prefix, n, taken)
        prims = _capsule_chain(mesh, n, surface, points, depth, pitch,
                               names)
        report = fit_report(mesh, prims)
        if report["overreach"] <= max_error:
            return prims
    raise FitError(f"{CAPSULE_MAX_SEGMENTS} capsules still reach "
                   f"{report['overreach']:.4g} m out of the solid; raise "
                   "max_error or fit spheres")


# --------------------------------------------------------------- quality
def primitive_signed_distance(prim, points):
    """Signed distance (metres, positive outside) from ``points`` (link
    frame) to a primitive.

    Parameters
    ----------
    prim : Primitive
    points : (n, 3) array_like

    Returns
    -------
    numpy.ndarray
    """
    return _local_signed_distance(prim, prim.matrix(), points)


def _local_signed_distance(prim, M, points):
    """:func:`primitive_signed_distance` with the pose ``M`` already built;
    the one place that computes a primitive's distance."""
    local = (np.asarray(points, float) - M[:3, 3]) @ M[:3, :3]
    if prim.type == SPHERE:
        return np.linalg.norm(local, axis=1) - prim.radius
    if prim.type == CAPSULE:
        z = np.clip(local[:, 2], -prim.length / 2.0, prim.length / 2.0)
        axis_pt = np.zeros_like(local)
        axis_pt[:, 2] = z
        return np.linalg.norm(local - axis_pt, axis=1) - prim.radius
    if prim.type == "cylinder":
        d = np.stack([np.linalg.norm(local[:, :2], axis=1) - prim.radius,
                      np.abs(local[:, 2]) - prim.length / 2.0], axis=1)
    else:
        d = np.abs(local) - np.asarray(prim.size) / 2.0
    outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    inside = np.minimum(d.max(axis=1), 0.0)
    return outside + inside


def _bounding_radius(prim):
    """Radius of a sphere round the primitive's origin that holds the
    primitive and :func:`primitive_mesh` of it."""
    if prim.type == SPHERE:
        return float(prim.radius)
    if prim.type == CAPSULE:
        return prim.length / 2.0 + prim.radius
    if prim.type == "cylinder":
        return float(np.hypot(prim.radius, prim.length / 2.0))
    return float(np.linalg.norm(prim.size)) / 2.0


class _PrimitiveSet:
    """Primitives with their poses and bounding spheres built once, so a
    point is only tested against primitives near it."""

    def __init__(self, prims):
        self.prims = list(prims)
        self.matrices = [p.matrix() for p in self.prims]
        self.centres = np.array([M[:3, 3] for M in self.matrices], float)
        self.radii = np.array([_bounding_radius(p) for p in self.prims])

    def distance(self, i, points):
        return _local_signed_distance(self.prims[i], self.matrices[i], points)

    def union(self, points):
        """Signed distance to the union of the primitives."""
        return np.min(np.stack([self.distance(j, points)
                                for j in range(len(self.prims))]), axis=0)

    def inside_another(self, points, owner, eps):
        """Which ``points`` lie more than ``eps`` inside a primitive other
        than their ``owner`` (an index per point).

        A primitive is at a positive distance from every point outside its
        bounding sphere, so each primitive is asked only about the points
        inside that sphere: one evaluation per primitive."""
        from scipy.spatial import cKDTree

        inside = np.zeros(len(points), bool)
        if not len(points):
            return inside
        hits = cKDTree(points).query_ball_point(
            self.centres, self.radii + BOUNDING_SLACK_M + eps)
        for j, idx in enumerate(hits):
            idx = np.asarray(idx, int)
            idx = idx[(owner[idx] != j) & ~inside[idx]]
            if len(idx):
                inside[idx] = self.distance(j, points[idx]) <= -eps
        return inside


def primitive_mesh(prim):
    """A trimesh of a primitive, in the link frame.

    Parameters
    ----------
    prim : Primitive

    Returns
    -------
    trimesh.Trimesh
    """
    import trimesh

    if prim.type == SPHERE:
        mesh = trimesh.creation.icosphere(radius=prim.radius)
    elif prim.type == CAPSULE:
        # centred, along Z, height = end-sphere centre distance
        mesh = trimesh.creation.capsule(height=prim.length, radius=prim.radius)
    elif prim.type == "cylinder":
        mesh = trimesh.creation.cylinder(radius=prim.radius, height=prim.length)
    else:
        mesh = trimesh.creation.box(extents=prim.size)
    mesh.apply_transform(prim.matrix())
    return mesh


def union_signed_distance(prims, points):
    """Signed distance to the union of ``prims`` (positive outside all)."""
    return _PrimitiveSet(prims).union(points)


def fit_report(mesh, prims):
    """How well ``prims`` stand in for ``mesh``.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Closed, link frame.
    prims : list of Primitive

    Returns
    -------
    dict
        ``uncovered``: the furthest a mesh surface point sits outside every
        primitive; ``overreach``: the furthest a point of the primitives'
        outer surface sits outside the mesh (metres, 0 when none does);
        ``count``: the number of primitives.
    """
    import trimesh

    if not prims:
        raise FitError("no primitives to measure")
    surface = np.vstack([np.asarray(mesh.vertices),
                         _surface_samples(mesh, REPORT_SURFACE_SAMPLES)])
    pset = _PrimitiveSet(prims)
    uncovered = float(max(0.0, pset.union(surface).max()))
    samples = [_surface_samples(primitive_mesh(p), REPORT_PRIMITIVE_SAMPLES)
               for p in prims]
    owner = np.repeat(np.arange(len(prims)), [len(x) for x in samples])
    samples = np.vstack(samples)
    outer = samples[~pset.inside_another(samples, owner,
                                         UNION_SURFACE_EPS_M)]
    overreach = 0.0
    if len(outer):
        signed = trimesh.proximity.signed_distance(mesh, outer)  # + inside
        overreach = float(max(0.0, -signed.min()))
    return {"uncovered": uncovered, "overreach": overreach,
            "count": len(prims)}
