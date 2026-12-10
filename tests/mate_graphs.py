"""Seeded mate graphs whose saved poses satisfy every mate, and URDF kinematics.

The build infers joints from mate geometry with many heuristics.  To check them
against physics rather than against past outputs, :func:`generate` assembles
box-shaped parts into a tree from a seed: each part is attached to one already
placed part through a pair of *features* (a local frame on a face, its z axis
the outward normal), as a hinge (CONCENTRIC + COINCIDENT), a slide (two
COINCIDENT planes) or a bolted mount (two CONCENTRIC + COINCIDENT).  The child
is placed so that every mate holds, so the right answer is known:

* at the zero joint values, every part sits where ``graph.json`` put it;
* at any joint values, every mate still holds (a hinge's hole stays on its
  pin, a slide stays on its rail);
* a hinge turns about its CONCENTRIC axis, a slide moves along its rail, a
  bolted mount does not move.

A part type can be placed more than once (copies of one part file), and
through different features each time -- the shape of a part used in two
roles.

:func:`check_build` builds a generated package and returns every violation of
those properties, each a line of text naming the part and the numbers.
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

from sw2robot.exporter.state import ComponentState, GraphState, MateEdge, MateGeo

# swMateEntityType_e
CYLINDER = 4
PLANE = 3
# metres / radians: what the URDF's printed numbers keep
POSE_TOL = 1e-5
ANGLE_TOL = 1e-5
# a bolted mount's second hole, along the feature's x axis
BOLT_SPACING = 0.012
HOLE_RADIUS = 0.004
DENSITY = 1000.0
TYPE_NAMES = ("Plate", "Lever", "Bracket", "Arm", "Link", "Block", "Carrier",
              "Tab")


@dataclass
class PartType:
    """A box-shaped part file: its size, its features, where its origin is.

    Attributes
    ----------
    name : str
        Part file name (no instance suffix).
    size : numpy.ndarray
        Box edge lengths (m), box centred on ``-origin`` in the part frame.
    features : list of numpy.ndarray
        4x4 local frames on the box faces, z the outward normal.
    origin : numpy.ndarray
        Where the part frame's origin is, in box-centred coordinates.
    """

    name: str
    size: np.ndarray
    features: list
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def part_path(self):
        return f"C:/cad/{self.name}.SLDPRT"

    @property
    def mesh_file(self):
        return f"meshes/{self.name}.stl"

    def mesh(self):
        """The part's box as a trimesh in its own frame."""
        import trimesh

        box = trimesh.creation.box(self.size)
        box.apply_translation(-self.origin)
        return box


@dataclass
class Attachment:
    """One generated mate edge and the joint it should become.

    Attributes
    ----------
    parent, child : str
        Component names; ``parent`` was placed first.
    kind : str
        ``"revolute"``, ``"prismatic"`` or ``"fixed"``.
    point, axis : numpy.ndarray
        World point on and direction of the hinge axis / slide direction.
    """

    parent: str
    child: str
    kind: str
    point: np.ndarray
    axis: np.ndarray


@dataclass
class Generated:
    """A generated assembly: the graph, its part types and expected joints."""

    graph: GraphState
    types: dict
    attachments: list
    seed: int | None = None

    def write(self, pkg_dir):
        """Write ``graph.json`` and the part meshes into ``pkg_dir``."""
        os.makedirs(os.path.join(pkg_dir, "meshes"), exist_ok=True)
        for t in self.types.values():
            t.mesh().export(os.path.join(pkg_dir, t.mesh_file))
        self.graph.save(os.path.join(pkg_dir, "graph.json"))
        return pkg_dir

    def describe(self):
        """Compact text of the assembly, for a failure message."""
        lines = [f"seed={self.seed}"]
        for c in self.graph.components:
            t = self.types[c.name.rsplit("-", 1)[0]]
            xyz = np.round(np.array(c.world).reshape(4, 4)[:3, 3], 4)
            lines.append(f"  {c.name}: origin at box {np.round(t.origin, 4)}"
                         f", world xyz {xyz.tolist()}")
        for a in self.attachments:
            lines.append(f"  {a.parent} -> {a.child}: {a.kind} "
                         f"point {np.round(a.point, 4).tolist()} "
                         f"axis {np.round(a.axis, 4).tolist()}")
        return "\n".join(lines)


def rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    t = np.eye(4)
    t[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    return t


def trans(xyz):
    t = np.eye(4)
    t[:3, 3] = xyz
    return t


# turn a feature so its z faces the other way (faces touching)
FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


def face_feature(size, face, u, v, spin):
    """A feature frame on a box face, in box-centred coordinates.

    Parameters
    ----------
    size : numpy.ndarray
        Box edge lengths.
    face : int
        0..5: +x, -x, +y, -y, +z, -z.
    u, v : float
        Position on the face, each in -0.5..0.5 of the face's extent.
    spin : float
        Rotation of the frame's x axis about the face normal (rad).

    Returns
    -------
    numpy.ndarray
        4x4 frame, z the outward normal.
    """
    axis, sign = divmod(face, 2)
    sign = 1.0 if sign == 0 else -1.0
    n = np.zeros(3)
    n[axis] = sign
    a, b = [k for k in range(3) if k != axis]
    p = np.zeros(3)
    p[axis] = sign * size[axis] / 2
    p[a] = u * size[a]
    p[b] = v * size[b]
    x = np.zeros(3)
    x[a] = 1.0
    y = np.cross(n, x)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([x, y, n])
    t[:3, 3] = p
    return t @ rot_z(spin)


def random_part_type(rng, name):
    """A part type with a random box, 2-4 features, origin on a feature or not."""
    size = rng.uniform([0.03, 0.01, 0.004], [0.12, 0.04, 0.012])
    features = []
    for _ in range(int(rng.integers(2, 5))):
        face = int(rng.integers(0, 6))
        features.append(face_feature(size, face, rng.uniform(-0.4, 0.4),
                                     rng.uniform(-0.4, 0.4),
                                     float(rng.choice([0.0, np.pi / 2]))))
    roll = rng.random()
    if roll < 0.5:                       # origin at the first feature (a hole)
        origin = features[0][:3, 3].copy()
    elif roll < 0.75:
        origin = np.zeros(3)
    else:
        origin = rng.uniform(-size / 2, size / 2)
    return PartType(name=name, size=size,
                    features=[trans(-origin) @ f for f in features],
                    origin=origin)


def _geo(kind, etype, points, dirs, owners, radius=None):
    return MateGeo(type=kind, etypes=[etype, etype],
                   points=[[float(x) for x in p] for p in points],
                   dirs=[[float(x) for x in d] for d in dirs],
                   radii=[radius, radius], owners=list(owners))


def _signed(rng, d):
    """``d`` or ``-d``: an extractor reports a cylinder axis either way."""
    return d if rng.random() < 0.5 else -d


def attach(rng, kind, parent, parent_world, f_parent, child, f_child,
           value=0.0):
    """Place ``child`` on ``parent`` and write the mates that hold it there.

    Parameters
    ----------
    rng : numpy.random.Generator
        For the reported signs and points along the axes.
    kind : str
        ``"revolute"``, ``"prismatic"`` or ``"fixed"``.
    parent : str
        Parent component name.
    parent_world : numpy.ndarray
        4x4 world pose of the parent.
    f_parent, f_child : numpy.ndarray
        Feature frames, local to parent and child.
    child : str
        Child component name.
    value : float
        Turn about the hinge (rad) or travel along the slide (m) of the
        saved pose.

    Returns
    -------
    tuple
        ``(child_world, MateEdge, Attachment)``.
    """
    fp = parent_world @ f_parent
    if kind == "prismatic":
        contact = fp @ trans([value, 0.0, 0.0])
    else:
        contact = fp @ rot_z(value)
    child_world = contact @ FLIP @ np.linalg.inv(f_child)
    origin, x, y, z = fp[:3, 3], fp[:3, 0], fp[:3, 1], fp[:3, 2]
    owners = (parent, child)
    mates = []

    def along(d):
        # each component's own entity lies somewhere on the shared axis
        return [origin + d * rng.uniform(-0.005, 0.005) for _ in range(2)]

    if kind == "revolute":
        mates.append(_geo("CONCENTRIC", CYLINDER, along(z),
                          [_signed(rng, z), _signed(rng, z)], owners,
                          HOLE_RADIUS))
        mates.append(_geo("COINCIDENT", PLANE, [origin, origin], [z, -z],
                          owners))
        point, axis = origin, z
    elif kind == "fixed":
        second = origin + x * BOLT_SPACING
        mates.append(_geo("CONCENTRIC", CYLINDER, along(z),
                          [_signed(rng, z), _signed(rng, z)], owners,
                          HOLE_RADIUS))
        mates.append(_geo("CONCENTRIC", CYLINDER,
                          [second + d for d in (z * 0.002, -z * 0.001)],
                          [_signed(rng, z), _signed(rng, z)], owners,
                          HOLE_RADIUS))
        mates.append(_geo("COINCIDENT", PLANE, [origin, origin], [z, -z],
                          owners))
        point, axis = origin, z
    elif kind == "prismatic":
        mates.append(_geo("COINCIDENT", PLANE, [origin, contact[:3, 3]],
                          [z, -z], owners))
        mates.append(_geo("COINCIDENT", PLANE, [origin, contact[:3, 3]],
                          [y, -y], owners))
        point, axis = origin, x
    else:
        raise ValueError(kind)
    # SolidWorks lists each mate once per component
    mates = mates + mates
    conc = next((m for m in mates if m.type == "CONCENTRIC"), None)
    edge = MateEdge(a=parent, b=child, types=[m.type for m in mates],
                    axis_point=conc.points[0] if conc else None,
                    axis_dir=conc.dirs[0] if conc else None, mates=mates)
    return child_world, edge, Attachment(parent, child, kind, point, axis)


def _component(name, t, world, fixed=False):
    return ComponentState(
        name=name, link_name=name.replace("-", "_"), part_path=t.part_path,
        world=[float(x) for x in np.asarray(world, float).flatten()],
        fixed=fixed, mesh_file=t.mesh_file, density=DENSITY)


def generate(seed, n_parts=None, kinds=("revolute", "revolute", "prismatic",
                                         "fixed")):
    """A random tree assembly whose saved poses satisfy every mate.

    Parameters
    ----------
    seed : int
        Random seed; the same seed gives the same assembly.
    n_parts : int | None
        Number of components including the base (random 2..7 when None).
    kinds : sequence of str
        Joint kinds to draw from (repeat one to weight it).

    Returns
    -------
    Generated
    """
    rng = np.random.default_rng(seed)
    n_parts = int(rng.integers(2, 8)) if n_parts is None else n_parts
    base_type = random_part_type(rng, "Plate")
    base_type.size = np.array([0.4, 0.3, 0.01])
    base_type.features = [
        trans(-base_type.origin) @ face_feature(
            base_type.size, 4, rng.uniform(-0.45, 0.45),
            rng.uniform(-0.45, 0.45), 0.0)
        for _ in range(6)]
    types = {"Plate": base_type}
    counts = {"Plate": 1}
    base_name = "Plate-1"
    worlds = {base_name: np.eye(4)}
    comps = [_component(base_name, base_type, np.eye(4), fixed=True)]
    free = {base_name: list(range(len(base_type.features)))}
    edges, attachments = [], []
    pool = [n for n in TYPE_NAMES if n != "Plate"]
    for _ in range(n_parts - 1):
        parents = [n for n, f in free.items() if f]
        if not parents:
            break
        # copies of one part on one parent are the interesting case: lean
        # towards the base and towards an existing part type
        parent = base_name if (base_name in parents and rng.random() < 0.5) \
            else str(rng.choice(parents))
        existing = [n for n in types if n != "Plate"]
        if existing and (not pool or rng.random() < 0.5):
            tname = str(rng.choice(existing))
        else:
            tname = pool.pop(int(rng.integers(0, len(pool))))
            types[tname] = random_part_type(rng, tname)
        t = types[tname]
        counts[tname] = counts.get(tname, 0) + 1
        child = f"{tname}-{counts[tname]}"
        fi = free[parent].pop(int(rng.integers(0, len(free[parent]))))
        ci = int(rng.integers(0, len(t.features)))
        kind = str(rng.choice(kinds))
        value = (rng.uniform(-np.pi, np.pi) if kind == "revolute"
                 else rng.uniform(-0.02, 0.02) if kind == "prismatic" else 0.0)
        ptype = types[parent.rsplit("-", 1)[0]]
        world, edge, att = attach(rng, kind, parent, worlds[parent],
                                  ptype.features[fi], child, t.features[ci],
                                  value)
        worlds[child] = world
        comps.append(_component(child, t, world))
        free[child] = [k for k in range(len(t.features)) if k != ci]
        edges.append(edge)
        attachments.append(att)
    graph = GraphState(robot_name="gen", source_assembly="gen.SLDASM",
                       components=comps, edges=edges, ground=[base_name],
                       base=base_name)
    return Generated(graph, types, attachments, seed)


def levers():
    """Two copies of one lever pinned to a base through different holes.

    The lever has holes 60 mm apart along its x, its origin at the first
    hole; the first copy turns about its first hole, the second about its
    second, on pins 300 mm apart.
    """
    base = PartType("Plate", np.array([0.4, 0.05, 0.01]), [
        trans([0.0, 0.0, 0.005]), trans([0.3, 0.0, 0.005])],
        origin=np.array([-0.15, 0.0, 0.0]))
    lever = PartType("Lever", np.array([0.08, 0.02, 0.005]), [
        trans([0.0, 0.0, -0.0025]) @ FLIP, trans([0.06, 0.0, -0.0025]) @ FLIP],
        origin=np.array([-0.03, 0.0, 0.0]))
    rng = np.random.default_rng(0)
    comps = [_component("Plate-1", base, np.eye(4), fixed=True)]
    edges, atts = [], []
    for k, (fi, ci, ang) in enumerate([(0, 0, 0.0), (1, 1, 0.0)], start=1):
        name = f"Lever-{k}"
        world, edge, att = attach(rng, "revolute", "Plate-1", np.eye(4),
                                  base.features[fi], name, lever.features[ci],
                                  ang)
        comps.append(_component(name, lever, world))
        edges.append(edge)
        atts.append(att)
    graph = GraphState(robot_name="levers", source_assembly="levers.SLDASM",
                       components=comps, edges=edges, ground=["Plate-1"],
                       base="Plate-1")
    return Generated(graph, {"Plate": base, "Lever": lever}, atts, None)


# ---------------------------------------------------------------- URDF side
def rpy_matrix(rpy):
    """URDF's fixed-axis roll-pitch-yaw: ``Rz(y) @ Ry(p) @ Rx(r)``."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p), np.sin(p),
                              np.cos(y), np.sin(y))
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr]])


def _origin(el):
    t = np.eye(4)
    if el is None:
        return t
    t[:3, :3] = rpy_matrix([float(v) for v in el.get("rpy", "0 0 0").split()])
    t[:3, 3] = [float(v) for v in el.get("xyz", "0 0 0").split()]
    return t


def _axis_angle(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    t = np.eye(4)
    t[:3, :3] = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
    return t


@dataclass
class UrdfJoint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float | None
    upper: float | None
    mimic: tuple | None


@dataclass
class Urdf:
    """The kinematics and per-component visuals of a built URDF.

    Attributes
    ----------
    joints : dict
        Joint name -> :class:`UrdfJoint`.
    visuals : dict
        Component link key (the ``sw2robot key`` comment) -> (link name,
        visual origin 4x4).
    root : str
        Root link name.
    """

    joints: dict
    visuals: dict
    root: str

    @classmethod
    def parse(cls, path):
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        root = ET.parse(path, parser=parser).getroot()
        visuals = {}
        for link in root.findall("link"):
            key = None
            for node in link:
                if node.tag is ET.Comment and "sw2robot key=" in (node.text or ""):
                    key = node.text.split('key="', 1)[1].split('"', 1)[0]
            vis = link.findall("visual")
            if key is not None and len(vis) == 1:
                visuals[key] = (link.get("name"), _origin(vis[0].find("origin")))
        joints = {}
        for j in root.findall("joint"):
            lim = j.find("limit")
            mim = j.find("mimic")
            ax = j.find("axis")
            joints[j.get("name")] = UrdfJoint(
                name=j.get("name"), type=j.get("type"),
                parent=j.find("parent").get("link"),
                child=j.find("child").get("link"),
                origin=_origin(j.find("origin")),
                axis=np.array([float(v) for v in
                               (ax.get("xyz") if ax is not None
                                else "1 0 0").split()]),
                lower=(float(lim.get("lower")) if lim is not None
                       and lim.get("lower") is not None else None),
                upper=(float(lim.get("upper")) if lim is not None
                       and lim.get("upper") is not None else None),
                mimic=((mim.get("joint"), float(mim.get("multiplier", 1)),
                        float(mim.get("offset", 0))) if mim is not None
                       else None))
        children = {j.child for j in joints.values()}
        roots = [x.get("name") for x in root.findall("link")
                 if x.get("name") not in children]
        if len(roots) != 1:
            raise ValueError(f"{path}: {len(roots)} root links {roots}")
        return cls(joints, visuals, roots[0])

    def movable(self):
        return [j for j in self.joints.values()
                if j.type in ("revolute", "continuous", "prismatic")
                and j.mimic is None]

    def link_poses(self, q=None):
        """World pose of every link for joint values ``q`` (name -> value)."""
        q = dict(q or {})
        for j in self.joints.values():
            if j.mimic is not None:
                q[j.name] = j.mimic[1] * q.get(j.mimic[0], 0.0) + j.mimic[2]
        by_parent = {}
        for j in self.joints.values():
            by_parent.setdefault(j.parent, []).append(j)
        poses = {self.root: np.eye(4)}
        todo = [self.root]
        while todo:
            link = todo.pop()
            for j in by_parent.get(link, []):
                v = q.get(j.name, 0.0)
                if j.type in ("revolute", "continuous"):
                    motion = _axis_angle(j.axis, v)
                elif j.type == "prismatic":
                    motion = trans(np.asarray(j.axis, float)
                                   / np.linalg.norm(j.axis) * v)
                else:
                    motion = np.eye(4)
                poses[j.child] = poses[link] @ j.origin @ motion
                todo.append(j.child)
        return poses

    def part_poses(self, q=None):
        """World pose of every component's part frame (link key -> 4x4)."""
        poses = self.link_poses(q)
        return {key: poses[link] @ vis for key, (link, vis)
                in self.visuals.items() if link in poses}


# ----------------------------------------------------------------- oracles
def _local(world, point, direction):
    inv = np.linalg.inv(world)
    return inv[:3, :3] @ point + inv[:3, 3], inv[:3, :3] @ direction


def _to_world(world, local):
    p, d = local
    return world[:3, :3] @ p + world[:3, 3], world[:3, :3] @ d


def mate_violation(m, before, after):
    """How far a mate is from holding after the parts moved, or None.

    Parameters
    ----------
    m : MateGeo
        The mate, in the saved world poses.
    before : dict
        Component name -> saved world pose.
    after : dict
        Component name -> moved world pose.

    Returns
    -------
    str | None
        Why the mate no longer holds, None when it does.
    """
    ents = []
    for owner, p, d in zip(m.owners, m.points, m.dirs):
        p, d = np.asarray(p, float), np.asarray(d, float)
        d = d / np.linalg.norm(d)
        ents.append(_to_world(after[owner], _local(before[owner], p, d)))
    (p0, d0), (p1, d1) = ents
    if np.linalg.norm(np.cross(d0, d1)) > ANGLE_TOL:
        return f"{m.type} directions part by {np.linalg.norm(np.cross(d0, d1)):.3g}"
    if m.type == "CONCENTRIC":
        off = float(np.linalg.norm(np.cross(p1 - p0, d0)))
        if off > POSE_TOL:
            return f"CONCENTRIC axes {off * 1000:.3f} mm apart"
    elif m.type == "COINCIDENT":
        off = abs(float((p1 - p0) @ d0))
        if off > POSE_TOL:
            return f"COINCIDENT planes {off * 1000:.3f} mm apart"
    return None


def pose_gap(a, b):
    """(translation m, rotation rad) between two 4x4 poses."""
    r = a[:3, :3].T @ b[:3, :3]
    ang = float(np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0)))
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), ang


def _sample(joint, rng):
    lo = joint.lower if joint.lower is not None else -np.pi
    hi = joint.upper if joint.upper is not None else np.pi
    if joint.type == "continuous":
        lo, hi = -np.pi, np.pi
    return float(rng.uniform(lo, hi))


def check_urdf(gen, urdf, n_samples=4, rng_seed=0):
    """Every violation of the generated assembly's physics in a built URDF.

    Parameters
    ----------
    gen : Generated
        The assembly the URDF was built from.
    urdf : Urdf
        The parsed build output.
    n_samples : int
        Random joint configurations to try the mates at.
    rng_seed : int
        Seed for those configurations.

    Returns
    -------
    list of str
        One line per violation; empty when the URDF is right.
    """
    out = []
    saved = {c.name: np.array(c.world).reshape(4, 4)
             for c in gen.graph.components}
    key_of = {c.name: c.link_name for c in gen.graph.components}
    missing = [n for n, k in key_of.items() if k not in urdf.visuals]
    if missing:
        return [f"no single visual for {missing}"]
    # 1. zero joint values: every part where graph.json put it
    zero = urdf.part_poses()
    for name, world in saved.items():
        dt, dr = pose_gap(zero[key_of[name]], world)
        if dt > POSE_TOL or dr > ANGLE_TOL:
            out.append(f"zero pose: {name} is {dt * 1000:.3f} mm / "
                       f"{np.degrees(dr):.3f} deg from its graph.json pose")
    # 2. the joint between each attached pair: kind and axis
    link_of = {name: urdf.visuals[key_of[name]][0] for name in saved}
    poses0 = urdf.link_poses()
    for a in gen.attachments:
        pair = {link_of[a.parent], link_of[a.child]}
        j = next((j for j in urdf.joints.values()
                  if {j.parent, j.child} == pair), None)
        if j is None:
            out.append(f"{a.parent} -> {a.child}: no joint between them")
            continue
        jt = "revolute" if j.type == "continuous" else j.type
        if jt != a.kind:
            out.append(f"{a.parent} -> {a.child}: {j.type} joint {j.name}, "
                       f"expected {a.kind}")
            continue
        if jt in ("revolute", "prismatic"):
            frame = poses0[j.parent] @ j.origin
            d = frame[:3, :3] @ (j.axis / np.linalg.norm(j.axis))
            if np.linalg.norm(np.cross(d, a.axis)) > ANGLE_TOL:
                out.append(f"{a.parent} -> {a.child}: joint {j.name} axis "
                           f"{np.round(d, 4).tolist()}, expected "
                           f"{np.round(a.axis, 4).tolist()}")
            elif jt == "revolute":
                off = float(np.linalg.norm(np.cross(frame[:3, 3] - a.point,
                                                    a.axis)))
                if off > POSE_TOL:
                    out.append(f"{a.parent} -> {a.child}: joint {j.name} "
                               f"axis {off * 1000:.3f} mm off the hinge")
    # 3. any joint values: every mate still holds
    rng = np.random.default_rng(rng_seed)
    movable = urdf.movable()
    for s in range(n_samples if movable else 0):
        q = {j.name: _sample(j, rng) for j in movable}
        moved = urdf.part_poses(q)
        after = {name: moved[key_of[name]] for name in saved}
        for e in gen.graph.edges:
            for m in e.mates[:len(e.mates) // 2]:
                why = mate_violation(m, saved, after)
                if why:
                    qs = ", ".join(f"{k}={v:.3f}" for k, v in sorted(q.items()))
                    out.append(f"sample {s}: {e.a} -- {e.b}: {why} at {qs}")
                    break
    return out


def build_and_check(gen, pkg_dir, n_samples=4, config_path=None):
    """Write ``gen`` to ``pkg_dir``, build it, and return the violations."""
    from sw2robot.exporter.export import build

    gen.write(pkg_dir)
    build(pkg_dir, config_path=config_path, check_geometry=False)
    urdf = Urdf.parse(os.path.join(pkg_dir, "urdf",
                                   f"{gen.graph.robot_name}.urdf"))
    return check_urdf(gen, urdf, n_samples=n_samples)
