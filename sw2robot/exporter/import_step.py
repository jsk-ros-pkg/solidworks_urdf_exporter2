"""CLI: import a STEP assembly into a sw2robot package (no SolidWorks).

    uv run --extra step python -m sw2robot.exporter.import_step <assembly.step> [-o OUT] [-n NAME]

The SolidWorks extract reads mates out of a live session; a STEP file has no
mates.  This importer writes the same ``graph.json`` + meshes the extract does,
recovering the constraints the build infers joints from out of the exact B-rep:

- **CONCENTRIC** -- a cylindrical face of one part coaxial with one of another
  part (axes parallel and collinear within the radial clearance, at most
  :data:`MAX_OFFSET_MM`) whose axial extents overlap or nearly touch.  Both
  radii are kept, so the build can tell a fastener-sized hole from a bearing.
- **COINCIDENT** -- planar faces of two parts facing each other in one plane
  and actually touching.
- **TANGENT** -- a cylinder of one part resting on a plane of the other.

Relations are only looked for between parts whose surfaces touch (within
:data:`CONTACT_MM`): a shaft passing through a clearance hole it never touches
is not an attachment.  Everything after this (``sw2robot`` build, the web
editor) runs unchanged on the result.  Limits, stated rather than papered over:

- relations are inferred from geometry, not read from the CAD: a hinge whose
  parts do not touch, or a rigid joint that happens to look like a hinge, is
  classified accordingly and has to be fixed in the joint config / editor;
- the STEP assembly hierarchy is flattened -- every solid becomes one
  top-level component (subassemblies do not become units);
- the grounded (``fixed``) component is the largest solid by volume -- STEP
  carries no "fixed" flag.  The build still roots the tree at the part most
  others attach to, as for a SolidWorks extract (``--base`` overrides);
- STEP has no configurations, materials or mass properties: inertia comes
  from the mesh at build time.

Needs the ``step`` extra (build123d / OCP for the B-rep, python-fcl for the
contact test).
"""
from __future__ import annotations

import argparse
import os
import re
import tempfile

import numpy as np

from .. import __version__
from .inertia import MM_TO_M
from .model import safe_name
from .state import ComponentState, GraphState, MateEdge, MateGeo, SourceInfo

GRAPH_FILE = "graph.json"

#: Linear / angular tessellation tolerance for the written meshes (mm, rad).
MESH_TOLERANCE_MM = 0.05
MESH_ANGULAR_RAD = 0.2

#: Geometric tolerance for coaxial tests (mm) and the cosine a pair of axes
#: or normals must exceed to count as parallel.
TOLERANCE_MM = 0.05
PARALLEL_COS = np.cos(np.deg2rad(0.5))

#: Upper bound on the radial-clearance allowance for coaxial holes (mm).
MAX_OFFSET_MM = 0.5

#: Gap still counted as face contact (mm) for coplanar and tangent faces.
FACE_CONTACT_MM = 0.1

#: sin of the angle within which a cylinder axis counts as lying in a
#: plane's direction (tangency test).
TANGENT_SIN = np.sin(np.deg2rad(0.5))

#: Axial gap still accepted between two coaxial cylinders (mm): a screw
#: through a bracket into a horn joins holes that can sit a few mm apart
#: along the axis (recesses, counterbores).  The contact test keeps this from
#: pairing parts that merely line up.
AXIAL_GAP_MM = 5.0

#: Two parts only get relations when their surfaces are at most this far
#: apart (mm), measured on the tessellation (within MESH_TOLERANCE_MM of the
#: B-rep).
CONTACT_MM = 0.3

#: Bounding boxes are inflated by this before pairing parts (mm).
PAIR_MARGIN_MM = 1.0

# MateGeo entity kinds (swMateEntityType_e numbering, see state.MateGeo)
_ET_PLANE = 3
_ET_CYLINDER = 4

#: Labels that name the exporter or a feature, not the part.  Such a solid
#: takes its nearest meaningful assembly label instead.
GENERIC_LABEL = re.compile(
    r"^(Open_CASCADE_STEP_translator.*|Part\d*|Body\d*|Solid\d*|"
    r"Extruded\d*|Boss-Extrude\d*|Component\d*|)$")


def _vec(vector):
    return np.array([vector.X, vector.Y, vector.Z], dtype=float)


def _canonical(direction):
    """Flip ``direction`` so its first significant component is positive."""
    for value in direction:
        if abs(value) > 1e-9:
            return direction if value > 0 else -direction
    return direction


def _location_matrix(location):
    """4x4 homogeneous matrix (mm) of a build123d ``Location``."""
    trsf = location.wrapped.Transformation()
    matrix = np.eye(4)
    for row in range(3):
        for col in range(4):
            matrix[row, col] = trsf.Value(row + 1, col + 1)
    return matrix


def part_label(path, label):
    """Meaningful part label of a solid.

    Parameters
    ----------
    path : str
        ``/``-joined assembly labels down to the solid.
    label : str
        The solid's own label.

    Returns
    -------
    str
        ``label``, or the nearest assembly label when ``label`` is generic
        (``'PCB/Board/Open_CASCADE_...'`` -> ``'Board'``).
    """
    if not GENERIC_LABEL.match(label or ""):
        return label
    for parent in reversed(path.split("/")[:-1]):
        if not GENERIC_LABEL.match(parent):
            return parent
    return label or "part"


def shape_signature(solid):
    """Pose-invariant fingerprint: volume and surface area (mm^3, mm^2).

    Two instances of one part share it at any rotation; two different parts
    an exporter gave the same label almost never do.
    """
    return (round(float(solid.volume), 1), round(float(solid.area), 1))


def leaf_solids(shape, prefix=""):
    """Every part of an imported STEP tree.

    Parameters
    ----------
    shape : build123d.Shape
        The root returned by ``build123d.import_step``.
    prefix : str
        Assembly path of ``shape``'s parent (recursion).

    Returns
    -------
    list of tuple
        ``(path, label, solid, world)``: ``/``-joined assembly path, the
        solid's label, the solid in world coordinates (mm), and the 4x4
        placement of its STEP instance in the world (mm).
    """
    label = shape.label or ""
    children = list(getattr(shape, "children", ()) or ())
    if children:
        path = f"{prefix}{label}/" if label else prefix
        out = []
        for child in children:
            out.extend(leaf_solids(child, path))
        return out
    # A leaf's geometry is in its parents' frame: apply every parent placement
    # (the global location without the leaf's own, which the shape carries).
    parents = shape.global_location * shape.location.inverse()
    world = _location_matrix(shape.global_location)
    # Open shells (surface bodies, zero volume) are not parts.
    solids = [solid.moved(parents) for solid in shape.solids()]
    if len(solids) == 0:
        return []
    if len(solids) == 1:
        return [(prefix + label, label, solids[0], world)]
    if not prefix:
        # No assembly structure at all: the bodies are the parts.
        return [(f"{label}#{i}", label, solid, world)
                for i, solid in enumerate(solids)]
    # Inside an assembly one leaf is one part, even when it is multi-body;
    # splitting it would invent parts and relations between its bodies.
    from build123d import Compound
    return [(prefix + label, label, Compound(solids), world)]


def face_features(solid):
    """Cylinders and planes of a solid, in mm, world frame.

    Parameters
    ----------
    solid : build123d.Shape
        One part.

    Returns
    -------
    dict
        ``cylinders``: list of ``{point, dir, radius, lo, hi, lo_box, hi_box,
        face}`` (axis point, unit axis with canonical sign, radius, axial
        extent of the face along ``dir`` from ``point``, face bounding box).
        ``planes``: list of ``{point, normal, lo, hi, face}`` (a point on the
        face, outward unit normal, face bounding box corners).
    """
    cylinders = []
    planes = []
    for face in solid.faces():
        kind = str(face.geom_type).split(".")[-1].upper()
        vertices = face.vertices()
        corners = np.array([_vec(v) for v in vertices]) if vertices else None
        if kind == "CYLINDER":
            axis = face.axis_of_rotation
            direction = _canonical(_vec(axis.direction))
            direction /= np.linalg.norm(direction)
            point = _vec(axis.position)
            box = face.bounding_box()
            extent = np.array([_vec(box.min), _vec(box.max)])
            probes = np.array([[x, y, z] for x in extent[:, 0]
                               for y in extent[:, 1] for z in extent[:, 2]])
            if corners is not None and len(corners):
                probes = np.vstack([probes, corners])
            along = (probes - point) @ direction
            cylinders.append({"point": point, "dir": direction,
                              "radius": float(face.radius),
                              "lo": float(along.min()),
                              "hi": float(along.max()),
                              "lo_box": extent[0], "hi_box": extent[1],
                              "face": face})
        elif kind == "PLANE":
            normal = _vec(face.normal_at())
            box = face.bounding_box()
            planes.append({"point": _vec(face.center()), "normal": normal,
                           "lo": _vec(box.min), "hi": _vec(box.max),
                           "face": face})
    return {"cylinders": cylinders, "planes": planes}


def _line_distance(point, origin, direction):
    offset = point - origin
    return float(np.linalg.norm(offset - (offset @ direction) * direction))


def concentric_mates(a, b):
    """Coaxial cylinder pairs between two parts' features.

    One relation per shared axis: among the coaxial face pairs on it, the one
    with the closest radii (a shaft and its hole, a screw and its tap hole)
    is kept.

    Parameters
    ----------
    a, b : dict
        :func:`face_features` of the two parts.

    Returns
    -------
    list of dict
        ``{type: 'CONCENTRIC', ca, cb, at}``; ``at`` is a point on the axis
        in the middle of the overlap (mm).
    """
    best = {}
    for ca in a["cylinders"]:
        for cb in b["cylinders"]:
            if abs(ca["dir"] @ cb["dir"]) < PARALLEL_COS:
                continue
            # A shaft or screw in a clearance hole may sit off the hole's axis
            # by up to the radial clearance.
            allowed = min(max(TOLERANCE_MM, abs(ca["radius"] - cb["radius"])),
                          MAX_OFFSET_MM)
            if _line_distance(cb["point"], ca["point"], ca["dir"]) > allowed:
                continue
            shift = (cb["point"] - ca["point"]) @ ca["dir"]
            sign = 1.0 if ca["dir"] @ cb["dir"] > 0 else -1.0
            b_lo, b_hi = sorted((shift + sign * cb["lo"],
                                 shift + sign * cb["hi"]))
            gap = max(b_lo - ca["hi"], ca["lo"] - b_hi)
            if gap > AXIAL_GAP_MM:
                continue
            key = tuple(np.round(ca["dir"], 3)) + tuple(np.round(
                ca["point"] - (ca["point"] @ ca["dir"]) * ca["dir"], 2))
            score = abs(ca["radius"] - cb["radius"])
            if key not in best or score < best[key][0]:
                mid = (max(ca["lo"], b_lo) + min(ca["hi"], b_hi)) / 2
                best[key] = (score, ca, cb, ca["point"] + ca["dir"] * mid)
    return [{"type": "CONCENTRIC", "ca": ca, "cb": cb, "at": at}
            for _, ca, cb, at in best.values()]


def _boxes_touch(lo_a, hi_a, lo_b, hi_b, tolerance):
    return not np.any(np.maximum(lo_a, lo_b) - np.minimum(hi_a, hi_b)
                      > tolerance)


def _faces_touch(face_a, face_b):
    """Exact face-to-face distance within :data:`FACE_CONTACT_MM`.

    Face bounding boxes overlap for an L-shaped face next to a rectangle it
    never touches; the exact distance does not.  Only asked for candidates
    that already passed the cheap tests.
    """
    return face_a.distance_to(face_b) <= FACE_CONTACT_MM


def coincident_mates(a, b):
    """Facing coplanar faces of two parts that actually touch.

    Parameters
    ----------
    a, b : dict
        :func:`face_features` of the two parts.

    Returns
    -------
    list of dict
        ``{type: 'COINCIDENT', pa, pb}``, one per shared plane.
    """
    mates = []
    seen = set()
    for pa in a["planes"]:
        for pb in b["planes"]:
            if pa["normal"] @ pb["normal"] > -PARALLEL_COS:
                continue
            if abs((pb["point"] - pa["point"]) @ pa["normal"]) \
                    > FACE_CONTACT_MM:
                continue
            if not _boxes_touch(pa["lo"], pa["hi"], pb["lo"], pb["hi"],
                                FACE_CONTACT_MM):
                continue
            key = (tuple(np.round(_canonical(pa["normal"]), 3)),
                   round(float(pa["point"] @ _canonical(pa["normal"])), 2))
            if key in seen:
                continue
            if not _faces_touch(pa["face"], pb["face"]):
                continue
            seen.add(key)
            mates.append({"type": "COINCIDENT", "pa": pa, "pb": pb})
    return mates


def tangent_mates(a, b):
    """A cylinder of one part lying on a plane of the other.

    Axis parallel to the plane and one radius from it (a shaft or roller
    resting on a flat face: a line contact the coaxial and coplanar tests
    both miss).

    Parameters
    ----------
    a, b : dict
        :func:`face_features` of the two parts.

    Returns
    -------
    list of dict
        ``{type: 'TANGENT', cylinder, plane, swapped}``; ``swapped`` is True
        when the cylinder belongs to ``b``.
    """
    mates = []
    seen = set()
    for first, second in ((a, b), (b, a)):
        for cylinder in first["cylinders"]:
            for plane in second["planes"]:
                if abs(cylinder["dir"] @ plane["normal"]) > TANGENT_SIN:
                    continue
                # One relation per (axis line, plane): a cylinder split into
                # half faces, or a plane split by edges, is one line contact.
                axis = cylinder["dir"]
                key = (tuple(np.round(axis, 3)) + tuple(np.round(
                    cylinder["point"] - (cylinder["point"] @ axis) * axis,
                    1)), tuple(np.round(_canonical(plane["normal"]), 3)),
                    round(float(plane["point"]
                                @ _canonical(plane["normal"])), 1))
                if key in seen:
                    continue
                height = (cylinder["point"] - plane["point"]) \
                    @ plane["normal"]
                if abs(abs(height) - cylinder["radius"]) > FACE_CONTACT_MM:
                    continue
                if not _boxes_touch(cylinder["lo_box"], cylinder["hi_box"],
                                    plane["lo"], plane["hi"],
                                    FACE_CONTACT_MM):
                    continue
                if not _faces_touch(cylinder["face"], plane["face"]):
                    continue
                seen.add(key)
                mates.append({"type": "TANGENT", "cylinder": cylinder,
                              "plane": plane, "swapped": first is b})
    return mates


def _mate_geo(mate, owner_a, owner_b):
    """One inferred relation as a :class:`MateGeo` (metres)."""
    if mate["type"] == "CONCENTRIC":
        ca, cb, at = mate["ca"], mate["cb"], mate["at"]
        point = (at * MM_TO_M).tolist()
        return MateGeo(type="CONCENTRIC", etypes=[_ET_CYLINDER, _ET_CYLINDER],
                       points=[point, point],
                       dirs=[ca["dir"].tolist(), cb["dir"].tolist()],
                       radii=[ca["radius"] * MM_TO_M, cb["radius"] * MM_TO_M],
                       owners=[owner_a, owner_b])
    if mate["type"] == "TANGENT":
        cylinder, plane = mate["cylinder"], mate["plane"]
        etypes = [_ET_CYLINDER, _ET_PLANE]
        points = [(cylinder["point"] * MM_TO_M).tolist(),
                  (plane["point"] * MM_TO_M).tolist()]
        dirs = [cylinder["dir"].tolist(), plane["normal"].tolist()]
        radii = [cylinder["radius"] * MM_TO_M, None]
        if mate["swapped"]:
            etypes.reverse()
            points.reverse()
            dirs.reverse()
            radii.reverse()
        return MateGeo(type="TANGENT", etypes=etypes, points=points,
                       dirs=dirs, radii=radii, owners=[owner_a, owner_b])
    pa, pb = mate["pa"], mate["pb"]
    return MateGeo(type="COINCIDENT", etypes=[_ET_PLANE, _ET_PLANE],
                   points=[(pa["point"] * MM_TO_M).tolist(),
                           (pb["point"] * MM_TO_M).tolist()],
                   dirs=[pa["normal"].tolist(), pb["normal"].tolist()],
                   radii=[None, None], owners=[owner_a, owner_b])


def _fcl_object(mesh):
    """FCL collision object for a mesh (built once per part, reused)."""
    import fcl
    from trimesh.collision import mesh_to_BVH
    return fcl.CollisionObject(mesh_to_BVH(mesh), fcl.Transform())


def _mesh_distance(object_a, object_b):
    """Surface distance between two FCL objects, 0 when they overlap.

    Collision is asked first: FCL's distance query can abort on some
    overlapping pairs, and an overlapping pair is in contact anyway.
    """
    import fcl
    if fcl.collide(object_a, object_b, fcl.CollisionRequest(),
                   fcl.CollisionResult()):
        return 0.0
    return float(fcl.distance(object_a, object_b, fcl.DistanceRequest(),
                              fcl.DistanceResult()))


def _tessellate(solid):
    """World-frame triangle mesh of a solid, in mm."""
    import trimesh
    from build123d import export_stl

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "solid.stl")
        if not export_stl(solid, path, tolerance=MESH_TOLERANCE_MM,
                          angular_tolerance=MESH_ANGULAR_RAD):
            raise ValueError("build123d could not tessellate a solid")
        return trimesh.load(path, force="mesh")


def import_step(step_path, out_dir=None, robot_name=None, verbose=False):
    """Write a sw2robot package (``graph.json`` + meshes) for a STEP assembly.

    Parameters
    ----------
    step_path : str
        The ``.step`` / ``.stp`` assembly.
    out_dir : str | None
        Parent of the package directory (default ``./output``), as for the
        SolidWorks extract.
    robot_name : str | None
        Robot and package name (default: the STEP file's stem).
    verbose : bool
        Print each part's face counts.

    Returns
    -------
    str
        The package directory, ``<out_dir>/<robot_name>``.
    """
    from build123d import import_step as read_step

    robot_name = safe_name(robot_name or os.path.splitext(
        os.path.basename(step_path))[0])
    if out_dir is None:
        out_dir = os.path.join(os.getcwd(), "output")
    pkg_dir = os.path.join(os.path.abspath(out_dir), robot_name)

    root = read_step(step_path)
    leaves = leaf_solids(root)
    if len(leaves) == 0:
        shells = len(root.shells())
        raise ValueError(
            f"no solids in {step_path}"
            + (f" ({shells} surface bodies only: nothing to assemble)"
               if shells else ""))
    meshes_dir = os.path.join(pkg_dir, "meshes")
    os.makedirs(meshes_dir, exist_ok=True)

    # Part identity = meaningful label + shape signature: a label shared by
    # differently shaped solids is split into label, label~2, ...
    signatures = {}
    identity = []
    for path, label, solid, _ in leaves:
        base_label = part_label(path, label)
        variants = signatures.setdefault(base_label, [])
        signature = shape_signature(solid)
        if signature not in variants:
            variants.append(signature)
        index = variants.index(signature)
        identity.append(base_label if index == 0
                        else f"{base_label}~{index + 1}")

    components = []
    features = {}
    boxes = {}
    volumes = {}
    contact = {}
    counts = {}
    links = set()
    for (_, _, solid, world_mm), part in zip(leaves, identity):
        counts[part] = counts.get(part, 0) + 1
        name = f"{part}-{counts[part]}"
        link = safe_name(name)
        suffix = 2
        while link in links:
            link = f"{safe_name(name)}_{suffix}"
            suffix += 1
        links.add(link)
        mesh_mm = _tessellate(solid)
        contact[name] = _fcl_object(mesh_mm)
        # The mesh is written in metres in the component's own frame (its
        # STEP instance placement), like a SolidWorks extract.
        world = world_mm.copy()
        world[:3, 3] *= MM_TO_M
        mesh = mesh_mm.copy()
        mesh.apply_scale(MM_TO_M)
        mesh.apply_transform(np.linalg.inv(world))
        mesh.units = "meter"
        mesh_file = f"meshes/{link}.stl"
        mesh.export(os.path.join(pkg_dir, mesh_file))
        # The loose box only prefilters pairs (never smaller than the exact).
        box = solid.bounding_box(optimal=False)
        boxes[name] = np.array([_vec(box.min), _vec(box.max)])
        volumes[name] = float(solid.volume)
        features[name] = face_features(solid)
        components.append(ComponentState(
            name=name, link_name=link, part_path=f"{part}.step",
            world=[float(x) for x in world.reshape(-1)],
            mesh_file=mesh_file, configuration=None))
        if verbose:
            print(f"  {name}: {len(features[name]['cylinders'])} cylinders, "
                  f"{len(features[name]['planes'])} planes")
    base = max(volumes, key=volumes.get)
    for component in components:
        component.fixed = component.name == base

    edges = []
    names = [c.name for c in components]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            gap = np.maximum(boxes[a][0], boxes[b][0]) - np.minimum(
                boxes[a][1], boxes[b][1])
            if np.any(gap > PAIR_MARGIN_MM):
                continue
            # Contact first (cheap with cached FCL objects), relations only
            # for parts that touch.
            if _mesh_distance(contact[a], contact[b]) > CONTACT_MM:
                continue
            found = (concentric_mates(features[a], features[b])
                     + coincident_mates(features[a], features[b])
                     + tangent_mates(features[a], features[b]))
            if not found:
                continue
            mates = [_mate_geo(m, a, b) for m in found]
            first = next((m for m in mates if m.type == "CONCENTRIC"), None)
            edges.append(MateEdge(
                a=a, b=b, types=sorted({m.type for m in mates}),
                axis_point=first.points[0] if first else None,
                axis_dir=first.dirs[0] if first else None,
                mates=mates))

    graph = GraphState(
        robot_name=robot_name,
        source_assembly=os.path.abspath(step_path),
        source=SourceInfo(cad="step", extractor=f"sw2robot {__version__}"),
        components=components, edges=edges, ground=[base])
    graph.save(os.path.join(pkg_dir, GRAPH_FILE))
    return pkg_dir


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", help="path to the .step / .stp assembly")
    ap.add_argument("-o", "--out", default=None,
                    help="parent of the package directory (default ./output)")
    ap.add_argument("-n", "--name", default=None,
                    help="robot / package name (default: the file's stem)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    try:
        import build123d  # noqa: F401
        import fcl  # noqa: F401
    except ImportError as e:
        ap.error(f"{e.name} is missing: install the 'step' extra "
                 "(pip install 'sw2robot[step]')")
    pkg_dir = import_step(args.step, args.out, robot_name=args.name,
                          verbose=args.verbose)
    graph = GraphState.load(os.path.join(pkg_dir, GRAPH_FILE))
    kinds = {}
    for edge in graph.edges:
        for mate in edge.mates or []:
            kinds[mate.type] = kinds.get(mate.type, 0) + 1
    summary = ", ".join(f"{k} {v}" for k, v in sorted(kinds.items()))
    print(f"{len(graph.components)} solids, {len(graph.edges)} contacts "
          f"({summary or 'no relations'}); grounded (largest solid): "
          f"{graph.ground[0]}")
    print(f"wrote {os.path.join(pkg_dir, GRAPH_FILE)}")
    print(f"next: python -m sw2robot.exporter.build {pkg_dir}")


if __name__ == "__main__":
    main()
