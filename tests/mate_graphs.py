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

from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    LimitJoint,
    MateEdge,
    MateGeo,
    SubGraph,
)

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
    turn : numpy.ndarray
        4x4 rotation of the part frame against the box axes (the part frame
        is ``trans(origin) @ turn`` in box-centred coordinates).
    """

    name: str
    size: np.ndarray
    features: list
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    turn: np.ndarray = field(default_factory=lambda: np.eye(4))

    @property
    def frame(self):
        """The part frame in box-centred coordinates (4x4)."""
        return trans(self.origin) @ self.turn

    @property
    def volume(self):
        return float(np.prod(self.size))

    def inertia(self):
        """Mass (kg) and inertia about the box centre in box axes (3x3)."""
        mass = DENSITY * self.volume
        a, b, c = self.size
        return mass, np.diag([b * b + c * c, a * a + c * c,
                              a * a + b * b]) * mass / 12.0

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
        box.apply_transform(np.linalg.inv(self.frame))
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
    loop: bool = False      # one hinge of a closed loop: the build may cut it


@dataclass
class Generated:
    """A generated assembly: the graph, its part types and expected joints."""

    graph: GraphState
    types: dict
    attachments: list
    seed: int | None = None
    # lines :meth:`describe` adds (what :func:`add_subassembly` put in)
    notes: list = field(default_factory=list)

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
            xyz = np.round(np.array(c.world).reshape(4, 4)[:3, 3], 4)
            t = self.types.get(c.name.rsplit("-", 1)[0])
            where = (f"origin at box {np.round(t.origin, 4)}, "
                     if t is not None and not c.is_subassembly else "")
            lines.append(f"  {c.name}: {where}world xyz {xyz.tolist()}")
        for a in self.attachments:
            lines.append(f"  {a.parent} -> {a.child}: {a.kind} "
                         f"point {np.round(a.point, 4).tolist()} "
                         f"axis {np.round(a.axis, 4).tolist()}")
        lines += [f"  {n}" for n in self.notes]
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


# ------------------------------------------------- sub-assembly instances
SUBASSEMBLY = "Servo"
SUBASSEMBLY_PATH = f"C:/cad/{SUBASSEMBLY}.SLDASM"
# what :func:`add_subassembly` can vary, each on or off
SUBASSEMBLY_FEATURES = ("override", "flexible")


def _part_mass(t):
    """``(mass, com, inertia about the com)`` of a box part, in its frame."""
    mass, inertia = t.inertia()
    box = np.linalg.inv(t.frame)
    return placed(box, (mass, np.zeros(3), inertia))


def _sw_inertia(tensor):
    """A 3x3 tensor as ``sw_inertia`` stores it (ixx ixy ixz iyy iyz izz)."""
    return [float(tensor[0, 0]), float(tensor[0, 1]), float(tensor[0, 2]),
            float(tensor[1, 1]), float(tensor[1, 2]), float(tensor[2, 2])]


def add_subassembly(gen, rng, kind="revolute", override=False,
                    flexible=False):
    """``gen`` with a sub-assembly instance bolted onto one of its parts.

    The sub-assembly (``Servo.SLDASM``) is a case, Fixed in its document,
    and a horn on a hinge (``kind="revolute"``) or a slide
    (``kind="prismatic"``) with a limit mate (LimitAngle / LimitDistance):
    the stops lie on either side of the horn's pose, and are stored the way
    the extract reads them, counted from the horn's pose in the document.
    The case is bolted (two CONCENTRIC + COINCIDENT) to a random part of
    ``gen``.  The instance carries the mass properties SolidWorks reports
    for it: the union of its parts where the sub-assembly document puts
    them, however the robot poses a flexible instance.

    Parameters
    ----------
    gen : Generated
        The assembly to add to (not changed).
    rng : numpy.random.Generator
        For the parts, the mount, the poses and the stops.
    kind : str
        ``"revolute"`` or ``"prismatic"``: the horn's joint.
    override : bool
        The instance's mass is typed into SolidWorks' Override Mass
        Properties (``sw_mass`` with ``sw_mass_overridden``): a value
        between half and three times what its parts weigh, the inertia
        scaled with it and the centre of mass the parts' own.
    flexible : bool
        The instance is flexible: the horn is posed in the robot at another
        angle (or travel) than in the sub-assembly document, recorded in
        ``deep_worlds``.  Both poses lie inside the stops.

    Returns
    -------
    Generated
        A copy with the instance ``Servo-1`` (component names, edges and
        ``deep_worlds`` as an extract writes them); its :meth:`describe`
        names the choices.
    """
    import copy

    graph = copy.deepcopy(gen.graph)
    types = dict(gen.types)
    case_t = random_part_type(rng, "Case")
    horn_t = random_part_type(rng, "Horn")
    types["Case"], types["Horn"] = case_t, horn_t
    inst = f"{SUBASSEMBLY}-1"

    if kind == "revolute":
        values = rng.uniform(-1.2, 1.2, size=2)
        margins = rng.uniform(0.1, 1.0, size=2)
    else:
        values = rng.uniform(-0.02, 0.02, size=2)
        margins = rng.uniform(0.005, 0.03, size=2)
    v_doc = float(values[0])
    v_robot = float(values[1]) if flexible else v_doc
    lower = min(v_doc, v_robot) - float(margins[0])
    upper = max(v_doc, v_robot) + float(margins[1])

    # the document: the case somewhere, the horn on it at v_doc
    case_local = trans(rng.uniform(-0.02, 0.02, size=3)) @ random_rotation(rng)
    fc = int(rng.integers(0, len(case_t.features)))
    fh = int(rng.integers(0, len(horn_t.features)))
    horn_local, sub_edge, joint = attach(
        rng, kind, "Case-1", case_local, case_t.features[fc], "Horn-1",
        horn_t.features[fh], v_doc)
    limit = LimitJoint(
        a="Horn-1", b="Case-1", type=kind,
        axis_point=[float(x) for x in joint.point],
        axis_dir=[float(x) for x in joint.axis],
        lower=lower - v_doc, upper=upper - v_doc,
        a_owner="Horn-1", b_owner="Case-1")

    # the robot: the case bolted to a part, the horn at v_robot
    parents = [c for c in graph.components if not c.is_subassembly]
    parent = parents[int(rng.integers(0, len(parents)))]
    ptype = types[parent.name.rsplit("-", 1)[0]]
    mount = [k for k in range(len(case_t.features)) if k != fc] or [fc]
    case_world, edge, _ = attach(
        rng, "fixed", parent.name, np.array(parent.world).reshape(4, 4),
        ptype.features[int(rng.integers(0, len(ptype.features)))],
        f"{inst}/Case-1", case_t.features[int(rng.choice(mount))])
    edge.b = inst
    inst_world = case_world @ np.linalg.inv(case_local)
    horn_world = attach(rng, kind, "Case-1", case_world,
                        case_t.features[fc], "Horn-1", horn_t.features[fh],
                        v_robot)[0]

    bodies = {"Case-1": _part_mass(case_t), "Horn-1": _part_mass(horn_t)}
    robot = {"Case-1": case_world, "Horn-1": horn_world}
    document = {"Case-1": case_local, "Horn-1": horn_local}
    mass, com, inertia = combine(
        placed(document[n], b) for n, b in bodies.items())
    factor = float(rng.uniform(0.5, 3.0)) if override else 1.0

    def part(name, t, world, fixed=False):
        m, c, i = bodies[name]
        comp = _component(name, t, world, fixed=fixed)
        comp.sw_mass, comp.sw_com = float(m), [float(x) for x in c]
        comp.sw_inertia = _sw_inertia(i)
        return comp

    graph.subassemblies[SUBASSEMBLY_PATH] = SubGraph(
        components=[part("Case-1", case_t, case_local, fixed=True),
                    part("Horn-1", horn_t, horn_local)],
        edges=[sub_edge], limit_joints=[limit])
    graph.components.append(ComponentState(
        name=inst, link_name=inst.replace("-", "_"),
        part_path=SUBASSEMBLY_PATH, is_subassembly=True,
        world=[float(x) for x in inst_world.flatten()],
        mesh_file=case_t.mesh_file, sw_mass=mass * factor,
        sw_com=[float(x) for x in com],
        sw_inertia=_sw_inertia(inertia * factor),
        sw_mass_overridden=override))
    graph.edges.append(edge)
    graph.deep_worlds[inst] = [float(x) for x in inst_world.flatten()]
    for name, world in robot.items():
        graph.deep_worlds[f"{inst}/{name}"] = [float(x)
                                               for x in world.flatten()]
    unit, scale = ("deg", np.degrees(1.0)) if kind == "revolute" \
        else ("mm", 1000.0)
    note = (f"{inst} on {parent.name}: horn {kind} at {v_doc * scale:.4g} "
            f"{unit} in the document, {v_robot * scale:.4g} {unit} in the "
            f"robot, stops [{lower * scale:.4g}, {upper * scale:.4g}] {unit}")
    if override:
        note += (f", mass overridden to {mass * factor:.6g} kg (parts "
                 f"{mass:.6g} kg)")
    notes = [*gen.notes, note]
    return Generated(graph, types, list(gen.attachments), gen.seed, notes)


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



def ring_of_copies():
    """Six mate-less copies of one part on a hexagon, symmetric about a plane.

    Nothing is mated, so the build hangs each copy from the nearest part it
    has placed.  The hexagon gives every copy two placed neighbours exactly
    as far away, mirror images of each other through the hexagon's plane of
    symmetry: which one the copy is hung from must not follow set order.
    """
    tab = PartType("Tab", np.array([0.004, 0.003, 0.003]), [])
    c, d = 0.005, 0.005 * np.sqrt(3.0)
    corners = [(c, -d), (-c, -d), (-2 * c, 0.0), (-c, d), (c, d), (2 * c, 0.0)]
    comps = []
    for k, (y, z) in enumerate(corners, start=1):
        world = trans([0.004, y, z])
        comps.append(_component(f"Tab-{k}", tab, world, fixed=True))
    graph = GraphState(robot_name="ring", source_assembly="ring.SLDASM",
                       components=comps, edges=[], ground=[], base="Tab-1")
    return Generated(graph, {"Tab": tab}, [], None)

def bar_type(name, spacing, rng, thick=0.005, width=0.012):
    """A flat bar with a hole at each end through both faces.

    Features: ``[hole 0 bottom, hole 0 top, hole 1 bottom, hole 1 top]``,
    the holes ``spacing`` apart along the bar's x, x of every feature along
    the bar.  The part origin is at hole 0, the bar's centre, or anywhere.
    """
    size = np.array([spacing + 0.02, width, thick])
    u = spacing / 2 / size[0]
    feats = [face_feature(size, 5, -u, 0.0, 0.0),
             face_feature(size, 4, -u, 0.0, 0.0),
             face_feature(size, 5, u, 0.0, 0.0),
             face_feature(size, 4, u, 0.0, 0.0)]
    roll = rng.random()
    origin = (feats[0][:3, 3].copy() if roll < 0.4 else np.zeros(3)
              if roll < 0.7 else rng.uniform(-size / 2, size / 2))
    return PartType(name, size, [trans(-origin) @ f for f in feats], origin)


def _angle(v):
    return float(np.arctan2(v[1], v[0]))


def fourbar(seed, parallelogram=None):
    """A planar four-bar on a plate, its saved pose closing the loop.

    Crank and rocker lie on the plate, pinned at ground pivots A and B; the
    coupler lies on both and is pinned to each.  All four hinges turn about
    the plate normal.  With ``parallelogram`` (random when None) crank and
    rocker are two copies of one bar and the coupler is as long as the
    ground, so the loop stays closed with linear (``<mimic>``) coupling.
    The four mate edges are listed in a random order, so the build may cut
    the loop at any of them.
    """
    rng = np.random.default_rng(seed)
    if parallelogram is None:
        parallelogram = bool(rng.random() < 0.5)
    plate = PartType("Plate", np.array([0.4, 0.3, 0.01]), [], np.zeros(3))
    ground = rng.uniform(0.04, 0.12)
    a_len = rng.uniform(0.02, 0.06)
    theta = rng.uniform(-np.pi, np.pi)
    pa = rng.uniform([-0.1, -0.08], [0.0, 0.0])
    pb = pa + ground * np.array([np.cos(theta), np.sin(theta)])
    phi = rng.uniform(-np.pi, np.pi)
    pi_ = pa + a_len * np.array([np.cos(phi), np.sin(phi)])
    if parallelogram:
        b_len, psi = a_len, phi
    else:
        while True:
            b_len = rng.uniform(0.02, 0.08)
            psi = rng.uniform(-np.pi, np.pi)
            if np.linalg.norm(pb + b_len * np.array([np.cos(psi), np.sin(psi)])
                              - pi_) > 0.02:
                break
    po = pb + b_len * np.array([np.cos(psi), np.sin(psi)])
    c_len = float(np.linalg.norm(po - pi_))
    top = plate.size[2] / 2
    plate.features = [trans([pa[0], pa[1], top]), trans([pb[0], pb[1], top])]
    crank = bar_type("Crank", a_len, rng)
    rocker = crank if parallelogram else bar_type("Rocker", b_len, rng)
    coupler = bar_type("Coupler", c_len, rng)
    names = {"crank": "Crank-1",
             "rocker": "Crank-2" if parallelogram else "Rocker-1",
             "coupler": "Coupler-1"}
    types = {"Plate": plate, "Crank": crank, "Coupler": coupler}
    types[rocker.name] = rocker
    worlds = {"Plate-1": np.eye(4)}
    edges, atts = [], []

    def hinge(parent, f_parent, child, ptype, f_child, value):
        world, edge, att = attach(rng, "revolute", parent, worlds[parent],
                                  ptype.features[f_parent], child,
                                  types[child.rsplit("-", 1)[0]]
                                  .features[f_child], value)
        att.loop = True
        edges.append(edge)
        atts.append(att)
        return world

    worlds[names["crank"]] = hinge("Plate-1", 0, names["crank"], plate, 0, phi)
    worlds[names["rocker"]] = hinge("Plate-1", 1, names["rocker"], plate, 0,
                                    psi)
    cpl = _angle(po - pi_)
    worlds[names["coupler"]] = hinge(names["crank"], 3, names["coupler"],
                                     crank, 0, cpl - phi)
    closed = hinge(names["rocker"], 3, names["coupler"], rocker, 2, cpl - psi)
    gap = pose_gap(closed, worlds[names["coupler"]])
    if gap[0] > 1e-9 or gap[1] > 1e-6:
        raise AssertionError(f"four-bar seed {seed} does not close: {gap}")
    order = rng.permutation(len(edges))
    comps = [_component("Plate-1", plate, np.eye(4), fixed=True)]
    comps += [_component(n, types[n.rsplit("-", 1)[0]], worlds[n])
              for n in (names["crank"], names["rocker"], names["coupler"])]
    graph = GraphState(robot_name="gen", source_assembly="gen.SLDASM",
                       components=comps, edges=[edges[i] for i in order],
                       ground=["Plate-1"], base="Plate-1")
    return Generated(graph, types, atts, seed)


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


def _inertial(el):
    """``(mass, com 3, inertia about the com 3x3)`` of an ``<inertial>``, in
    its link's frame."""
    o = _origin(el.find("origin"))
    mass = float(el.find("mass").get("value"))
    i = el.find("inertia")
    g = {k: float(i.get(k, 0.0)) for k in
         ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}
    tensor = np.array([[g["ixx"], g["ixy"], g["ixz"]],
                       [g["ixy"], g["iyy"], g["iyz"]],
                       [g["ixz"], g["iyz"], g["izz"]]])
    rot = o[:3, :3]
    return mass, o[:3, 3].copy(), rot @ tensor @ rot.T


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
    inertials: dict = field(default_factory=dict)
    # where the root link sits in graph.json's world (see :func:`anchor`)
    world: np.ndarray = field(default_factory=lambda: np.eye(4))
    # joint name -> the joints.yaml mimic ``poly`` that replaces the linear
    # ``<mimic>`` (a four-bar's exact coupling; see :meth:`load_polys`)
    polys: dict = field(default_factory=dict)

    def load_polys(self, joints_yaml):
        """Drive mimic followers by the joints.yaml ``poly`` where it has one."""
        import yaml

        with open(joints_yaml) as f:
            doc = yaml.safe_load(f) or {}
        # joints.yaml names links before the root becomes base_link; the
        # joint keeps the ``<parent>__<child>`` name of those
        for row in doc.get("joints") or []:
            mim = row.get("mimic") or {}
            name = f"{row.get('parent')}__{row.get('child')}"
            if name in self.joints and mim.get("poly"):
                self.polys[name] = [float(c) for c in mim["poly"]]
        return self

    @classmethod
    def parse(cls, path):
        """Parse a URDF file (a path) or its text (bytes / str with ``<``)."""
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        if isinstance(path, bytes) or (isinstance(path, str)
                                       and path.lstrip().startswith("<")):
            root = ET.fromstring(path, parser=parser)
        else:
            root = ET.parse(path, parser=parser).getroot()
        visuals, inertials = {}, {}
        for link in root.findall("link"):
            iner = link.find("inertial")
            if iner is not None:
                inertials[link.get("name")] = _inertial(iner)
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
            raise ValueError(f"{len(roots)} root links {roots}")
        return cls(joints, visuals, roots[0], inertials)

    def movable(self):
        return [j for j in self.joints.values()
                if j.type in ("revolute", "continuous", "prismatic")
                and j.mimic is None]

    def link_poses(self, q=None):
        """World pose of every link for joint values ``q`` (name -> value)."""
        q = dict(q or {})
        for j in self.joints.values():
            if j.mimic is not None:
                master = q.get(j.mimic[0], 0.0)
                poly = self.polys.get(j.name)
                q[j.name] = (float(np.polyval(poly, master)) if poly
                             else j.mimic[1] * master + j.mimic[2])
        by_parent = {}
        for j in self.joints.values():
            by_parent.setdefault(j.parent, []).append(j)
        poses = {self.root: np.array(self.world, float)}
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
def anchor(gen, urdf):
    """Place the URDF in graph.json's world by its base component.

    A URDF has no world: its root link is the origin.  The build makes the
    base part's frame the root, which is graph.json's world only when the
    base sits at the identity; anchoring on the base compares the rest of the
    assembly whatever the base's saved pose.
    """
    base = next(c for c in gen.graph.components if c.name == gen.graph.base)
    if base.link_name not in urdf.visuals:
        return urdf
    urdf.world = np.eye(4)
    here = urdf.part_poses()[base.link_name]
    urdf.world = np.array(base.world).reshape(4, 4) @ np.linalg.inv(here)
    return urdf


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
    if m.type not in ("CONCENTRIC", "COINCIDENT"):
        return None                     # a coupling (GEAR, RACKPINION, ...)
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


def check_urdf(gen, urdf, n_samples=4, rng_seed=0, hidden=()):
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
    hidden : collection of str
        Components hidden in the assembly, each held rigidly to the base:
        they must show no visual, and their mates are checked against their
        saved pose.  A part attached to one must still move the way the
        attachment says, under whatever URDF parent.

    Returns
    -------
    list of str
        One line per violation; empty when the URDF is right.
    """
    out = []
    hidden = set(hidden)
    saved = {c.name: np.array(c.world).reshape(4, 4)
             for c in gen.graph.components}
    key_of = {c.name: c.link_name for c in gen.graph.components}
    shown = [n for n in hidden if key_of[n] in urdf.visuals]
    if shown:
        out.append(f"hidden parts with a visual: {sorted(shown)}")
    missing = [n for n, k in key_of.items()
               if k not in urdf.visuals and n not in hidden]
    if missing:
        return [*out, f"no single visual for {missing}"]
    # 1. zero joint values: every part where graph.json put it
    zero = urdf.part_poses()
    for name, world in saved.items():
        if name in hidden:
            continue
        dt, dr = pose_gap(zero[key_of[name]], world)
        if dt > POSE_TOL or dr > ANGLE_TOL:
            out.append(f"zero pose: {name} is {dt * 1000:.3f} mm / "
                       f"{np.degrees(dr):.3f} deg from its graph.json pose")
    # 2. the joint between each attached pair: kind and axis
    link_of = {name: urdf.visuals[key_of[name]][0] for name in saved
               if name not in hidden}
    poses0 = urdf.link_poses()
    for a in gen.attachments:
        if a.child in hidden:
            continue
        if a.parent in hidden:
            # the part moves against the base however the tree holds it
            j = next((j for j in urdf.joints.values()
                      if j.child == link_of[a.child]), None)
        else:
            pair = {link_of[a.parent], link_of[a.child]}
            j = next((j for j in urdf.joints.values()
                      if {j.parent, j.child} == pair), None)
        if j is None:
            if not a.loop:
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
        after = {name: (saved[name] if name in hidden
                        else moved[key_of[name]]) for name in saved}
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


# ------------------------------------------------------- mass properties
# the URDF prints masses and inertias to 6 significant digits
MASS_RTOL = 2e-5
INERTIA_RTOL = 1e-4


def combine(bodies):
    """Total ``(mass, com, inertia about the com)`` of bodies in one frame.

    Parameters
    ----------
    bodies : iterable of tuple
        ``(mass, com 3, inertia about its com 3x3)``, all in one frame.

    Returns
    -------
    tuple
        The rigid union, in that frame (parallel-axis theorem).
    """
    bodies = list(bodies)
    mass = float(sum(b[0] for b in bodies))
    if mass <= 0:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    com = sum(b[0] * np.asarray(b[1], float) for b in bodies) / mass
    inertia = np.zeros((3, 3))
    for m, c, i in bodies:
        r = np.asarray(c, float) - com
        inertia += np.asarray(i, float) + m * (r @ r * np.eye(3)
                                               - np.outer(r, r))
    return mass, com, inertia


def placed(pose, body):
    """A body given in a frame, expressed in the frame's parent (``pose``)."""
    m, c, i = body
    rot = pose[:3, :3]
    return m, rot @ np.asarray(c, float) + pose[:3, 3], rot @ i @ rot.T


def part_bodies(gen, part_poses):
    """Each component's box as a world body, the part frames at ``part_poses``
    (component name -> 4x4)."""
    out = {}
    for c in gen.graph.components:
        if c.name not in part_poses:
            continue
        t = gen.types[c.name.rsplit("-", 1)[0]]
        box = part_poses[c.name] @ np.linalg.inv(t.frame)
        mass, inertia = t.inertia()
        out[c.name] = placed(box, (mass, np.zeros(3), inertia))
    return out


def urdf_bodies(urdf, q=None):
    """Each link's ``<inertial>`` as a world body at joint values ``q``."""
    poses = urdf.link_poses(q)
    return {link: placed(poses[link], body)
            for link, body in urdf.inertials.items() if link in poses}


def body_gap(got, want):
    """Why two bodies differ beyond print precision, or None."""
    (m0, c0, i0), (m1, c1, i1) = got, want
    if abs(m0 - m1) > MASS_RTOL * max(abs(m1), 1e-12):
        return f"mass {m0:.6g} kg, expected {m1:.6g}"
    off = float(np.linalg.norm(np.asarray(c0) - np.asarray(c1)))
    if off > POSE_TOL:
        return f"centre of mass {off * 1000:.3f} mm off"
    scale = max(float(np.abs(i1).max()), 1e-15)
    err = float(np.abs(np.asarray(i0) - np.asarray(i1)).max())
    if err > INERTIA_RTOL * scale:
        return f"inertia off by {err / scale:.3g} of its largest entry"
    return None


def check_inertia(gen, urdf, hidden=()):
    """Every link's inertial against the box it shows, and the robot total.

    Each component link's ``<inertial>`` must be its box (density x volume,
    centred on the box, the box's inertia tensor) placed where the link's
    visual puts the box; the whole robot's mass properties must be the rigid
    union of all boxes.  ``hidden`` components are not exported: they weigh
    nothing.
    """
    out = []
    key_of = {c.name: c.link_name for c in gen.graph.components
              if c.name not in hidden}
    if any(k not in urdf.visuals for k in key_of.values()):
        return ["no single visual for some component"]
    poses = urdf.part_poses()
    want = part_bodies(gen, {n: poses[k] for n, k in key_of.items()})
    got = urdf_bodies(urdf)
    for name, body in want.items():
        link = urdf.visuals[key_of[name]][0]
        if link not in got:
            out.append(f"inertia: {name} link {link} has no <inertial>")
            continue
        why = body_gap(got[link], body)
        if why:
            out.append(f"inertia: {name} link {link}: {why}")
    why = body_gap(combine(got.values()), combine(want.values()))
    if why:
        out.append(f"inertia: whole robot: {why}")
    return out


def check_export(gen, pkg_dir, urdf, merge_fixed, n_samples=3, rng_seed=0):
    """The ROS package's URDF moves like the build and weighs the same.

    The ROS export bakes visual origins into the meshes and, with
    ``merge_fixed``, folds fixed children into their parents; neither may
    change any movable joint, nor the whole robot's mass properties at any
    joint values.
    """
    from sw2robot.exporter.ros_export import build_ros_description

    tag = "merged" if merge_fixed else "ros"
    files = build_ros_description(pkg_dir, gen.graph.robot_name,
                                  merge_fixed=merge_fixed)
    text = next(b for n, b in files if n.endswith(".urdf"))
    ros = Urdf.parse(text)
    ros.world = urdf.world
    out = []
    moving = {j.name for j in urdf.movable()}
    lost = sorted(moving - {j.name for j in ros.movable()})
    if lost:
        return [f"{tag}: movable joints {lost} missing"]
    key_of = {c.name: c.link_name for c in gen.graph.components}
    rng = np.random.default_rng(rng_seed)
    movable = urdf.movable()
    for s in range(1 + (n_samples if movable else 0)):
        q = {} if s == 0 else {j.name: _sample(j, rng) for j in movable}
        poses = urdf.part_poses(q)
        want = combine(part_bodies(
            gen, {n: poses[k] for n, k in key_of.items()}).values())
        why = body_gap(combine(urdf_bodies(ros, q).values()), want)
        if why:
            qs = ", ".join(f"{k}={v:.3f}" for k, v in sorted(q.items()))
            out.append(f"{tag}: whole robot at [{qs}]: {why}")
    return out


# ------------------------------------------------------- metamorphic
def kinematics(gen, urdf):
    """Each component's joint, by component name, in world terms.

    Returns
    -------
    dict
        Component name -> ``(parent component, type, axis, point, lower,
        upper)``; ``axis`` / ``point`` are world, None for a fixed joint.
        The root component maps to None.
    """
    comp_of = {urdf.visuals[c.link_name][0]: c.name
               for c in gen.graph.components if c.link_name in urdf.visuals}
    poses = urdf.link_poses()
    out = {comp_of[urdf.root]: None} if urdf.root in comp_of else {}
    for j in urdf.joints.values():
        if j.child not in comp_of:
            continue
        jt = "revolute" if j.type == "continuous" else j.type
        axis = point = None
        if jt in ("revolute", "prismatic"):
            frame = poses[j.parent] @ j.origin
            axis = frame[:3, :3] @ (j.axis / np.linalg.norm(j.axis))
            point = frame[:3, 3].copy()
        out[comp_of[j.child]] = (comp_of.get(j.parent, j.parent), jt, axis,
                                 point, j.lower, j.upper)
    return out


def kinematics_gap(a, b, rename=None):
    """How two :func:`kinematics` results differ (``rename`` maps a's
    component names to b's)."""
    rename = rename or {}

    def r(n):
        return rename.get(n, n)

    out = []
    a = {r(k): v for k, v in a.items()}
    if set(a) != set(b):
        return [f"components {sorted(set(a) ^ set(b))} differ"]
    for name in sorted(a):
        ja, jb = a[name], b[name]
        if ja is None or jb is None:
            if (ja is None) != (jb is None):
                out.append(f"{name}: root in one build only")
            continue
        if r(ja[0]) != jb[0] or ja[1] != jb[1]:
            out.append(f"{name}: {ja[1]} on {r(ja[0])} vs {jb[1]} on {jb[0]}")
            continue
        if ja[2] is None:
            continue
        lo_a, hi_a = ja[4], ja[5]
        dot = float(ja[2] @ jb[2])
        if abs(abs(dot) - 1.0) > ANGLE_TOL:
            out.append(f"{name}: axis {np.round(ja[2], 4).tolist()} vs "
                       f"{np.round(jb[2], 4).tolist()}")
            continue
        if dot < 0 and lo_a is not None and hi_a is not None:
            lo_a, hi_a = -hi_a, -lo_a
        if (lo_a is None) != (jb[4] is None) or (
                lo_a is not None and (abs(lo_a - jb[4]) > ANGLE_TOL
                                      or abs(hi_a - jb[5]) > ANGLE_TOL)):
            out.append(f"{name}: limits [{lo_a}, {hi_a}] vs "
                       f"[{jb[4]}, {jb[5]}]")
        if ja[1] == "revolute":
            off = float(np.linalg.norm(np.cross(ja[3] - jb[3], jb[2])))
            if off > POSE_TOL:
                out.append(f"{name}: hinge lines {off * 1000:.3f} mm apart")
    return out


def distinct_mates(edge):
    """Each mate object of ``edge`` once: :func:`attach` lists every mate
    twice (as SolidWorks does), as the same object, so changing them in
    place must visit each once."""
    seen, out = set(), []
    for m in edge.mates or []:
        if id(m) not in seen:
            seen.add(id(m))
            out.append(m)
    return out


def _rename_graph(graph, rename):
    import copy

    g = copy.deepcopy(graph)
    for c in g.components:
        new = rename.get(c.name, c.name)
        c.name, c.link_name = new, new.replace("-", "_")
    for e in g.edges:
        e.a, e.b = rename.get(e.a, e.a), rename.get(e.b, e.b)
        for m in distinct_mates(e):
            m.owners = [rename.get(o, o) for o in m.owners]
    g.ground = [rename.get(n, n) for n in g.ground]
    g.base = rename.get(g.base, g.base)
    return g


def relabel(gen, rng):
    """The same assembly with the copies of each part numbered differently.

    Returns
    -------
    tuple
        ``(Generated, rename)``; ``rename`` maps old component names to new.
    """
    by_type = {}
    for c in gen.graph.components:
        by_type.setdefault(c.name.rsplit("-", 1)[0], []).append(c.name)
    rename = {}
    for names in by_type.values():
        # a cyclic shift by 1..n-1: every copy of a part with copies gets
        # another copy's number
        k = int(rng.integers(1, len(names))) if len(names) > 1 else 0
        for old, new in zip(names, names[k:] + names[:k]):
            rename[old] = new
    atts = [Attachment(rename[a.parent], rename[a.child], a.kind, a.point,
                       a.axis) for a in gen.attachments]
    return (Generated(_rename_graph(gen.graph, rename), gen.types, atts,
                      gen.seed), rename)


def random_rotation(rng):
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    t = np.eye(4)
    t[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z),
                  2 * (x * z + w * y)],
                 [2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                  2 * (y * z - w * x)],
                 [2 * (x * z - w * y), 2 * (y * z + w * x),
                  1 - 2 * (x * x + y * y)]]
    return t


def reorigin(gen, rng, turn=True):
    """The same assembly with every part file's origin (and, with ``turn``,
    axes) taken somewhere else: the mesh, the features and each copy's saved
    pose move with the frame, the mates (world) do not.
    """
    import copy

    types, moves = {}, {}
    for tname, t in gen.types.items():
        move = trans(rng.uniform(-t.size / 2, t.size / 2))
        if turn:
            move = move @ random_rotation(rng)
        moves[tname] = move
        frame = t.frame @ move
        rot = np.eye(4)
        rot[:3, :3] = frame[:3, :3]
        types[tname] = PartType(
            t.name, t.size.copy(),
            [np.linalg.inv(move) @ f for f in t.features],
            origin=frame[:3, 3].copy(), turn=rot)
    graph = copy.deepcopy(gen.graph)
    for c in graph.components:
        world = np.array(c.world).reshape(4, 4) @ moves[c.name.rsplit("-", 1)[0]]
        c.world = [float(x) for x in world.flatten()]
    return Generated(graph, types, list(gen.attachments), gen.seed)


def build(gen, pkg_dir, config_path=None):
    """Write ``gen`` to ``pkg_dir``, build it, return the parsed URDF."""
    from sw2robot.exporter.export import build as _build

    gen.write(pkg_dir)
    _build(pkg_dir, config_path=config_path, check_geometry=False)
    return anchor(gen, Urdf.parse(os.path.join(
        pkg_dir, "urdf", f"{gen.graph.robot_name}.urdf")))


def flip_signs(gen, rng):
    """The same assembly with each CONCENTRIC mate's reported axis directions
    drawn again: an extractor reports a cylinder's axis either way, so the
    build may not depend on the sign."""
    import copy

    graph = copy.deepcopy(gen.graph)
    for e in graph.edges:
        # a mate listed twice is drawn twice: still a fair redraw
        for m in e.mates:
            if m.type == "CONCENTRIC":
                m.dirs = [[-x for x in d] if rng.random() < 0.5 else d
                          for d in m.dirs]
        conc = next((m for m in e.mates if m.type == "CONCENTRIC"), None)
        if conc is not None:
            e.axis_dir = conc.dirs[0]
    return Generated(graph, gen.types, list(gen.attachments), gen.seed)


# closure error a cubic ``poly`` may leave in a general four-bar (m); a
# parallelogram's coupling is linear and must close to POSE_TOL
LOOP_TOL = 1e-4


def check_loop(gen, urdf, n_samples=25):
    """A generated closed loop moves as one degree of freedom and stays shut.

    The loop must leave exactly one independent joint (the others coupled by
    ``<mimic>``, or the joints.yaml ``poly`` for a general four-bar), and at
    driver values across its limits every mate -- the cut one included --
    must hold: to print precision when the coupling is linear (every
    follower without a ``poly``, as for a parallelogram), to
    :data:`LOOP_TOL` through a ``poly``.
    """
    free = urdf.movable()
    if len(free) != 1:
        return [f"loop: {len(free)} independent joints "
                f"{sorted(j.name for j in free)}, expected 1"]
    drv = free[0]
    tol = LOOP_TOL if urdf.polys else POSE_TOL
    saved = {c.name: np.array(c.world).reshape(4, 4)
             for c in gen.graph.components}
    key_of = {c.name: c.link_name for c in gen.graph.components}
    lo = drv.lower if drv.lower is not None else -np.pi
    hi = drv.upper if drv.upper is not None else np.pi
    out = []
    for v in np.linspace(lo, hi, n_samples):
        moved = urdf.part_poses({drv.name: float(v)})
        after = {n: moved[key_of[n]] for n in saved}
        for e in gen.graph.edges:
            m = next(m for m in e.mates if m.type == "CONCENTRIC")
            ents = [_to_world(after[o], _local(saved[o], np.asarray(p, float),
                                               np.asarray(d, float)
                                               / np.linalg.norm(d)))
                    for o, p, d in zip(m.owners, m.points, m.dirs)]
            off = float(np.linalg.norm(np.cross(ents[1][0] - ents[0][0],
                                                ents[0][1])))
            if off > tol:
                out.append(f"loop: {e.a} -- {e.b} hinge {off * 1000:.3f} mm "
                           f"open at {drv.name}={v:.3f}")
                break
        if out:
            break
    return out


def check_poly_home(urdf):
    """A follower's ``poly`` must give its home value (0) at driver 0: the
    saved pose is a pose of the loop, so the coupling passes through it."""
    return [f"poly: {name} is {p[-1]:.3g} rad off its saved pose at driver 0"
            for name, p in sorted(urdf.polys.items())
            if abs(p[-1]) > ANGLE_TOL]


# nested units: Servo (case, horn on a hinge) inside Leg (frame, rod on a
# hinge to the servo's horn), optionally inside Hip (plate, link bolted to
# the horn two levels down)
NESTED_DOCS = {"Servo": "C:/cad/NServo.SLDASM", "Leg": "C:/cad/NLeg.SLDASM",
               "Hip": "C:/cad/NHip.SLDASM"}


def add_nested_units(gen, rng, depth=2, held="fixed", hide_horn=False,
                     swap=False, names=None, case_mate=False):
    """``gen`` with an instance of a two- or three-level nested unit.

    ``Servo.SLDASM``: ``Case-1`` and ``Horn-1`` on a hinge.  ``Leg.SLDASM``:
    ``Frame-1``, the flexible instance ``Servo-1`` (its horn posed in the
    robot at another angle than in its document) and ``Rod-1`` on a hinge
    to ``Servo-1/Horn-1``, with a limit mate between rod and horn counted
    from the Leg document.  With ``depth=3``, ``Hip.SLDASM``: ``Plate-1``,
    ``Leg-1`` and ``Link-1`` bolted to ``Leg-1/Servo-1/Horn-1``.  The
    mates that reach into a nested unit are filed under its instance, the
    owner a deeper part, as an extract writes them.

    Parameters
    ----------
    depth : int
        2 or 3 levels of nesting.
    held : str
        ``"fixed"``: Case and Frame are Fixed in their documents.
        ``"origin"``: they are mated to their document's origin instead (the
        level's ``ground``), the Servo held in Leg by its origin only, and
        the Servo document's origin on the horn.
    hide_horn : bool
        The horn is hidden: it carries the mates of the outer levels.
    swap : bool
        Write the mates filed under an instance with the instance on side
        ``b`` instead of ``a``.
    names : dict, optional
        Other names for ``Frame``, ``Rod``, ``Plate`` and ``Link`` (another
        sort order).
    case_mate : bool
        The rod's pin on the horn is parallel to the Servo's hinge, and the
        rod's edge to ``Servo-1`` has, first, a PARALLEL mate on a face of
        ``Servo-1/Case-1``: one edge with mates owned by two parts of the
        nested unit, standing apart in the robot.

    Returns
    -------
    tuple
        ``(Generated, expect)``: ``expect`` has ``hinges`` (name ->
        ``(world point, world axis)``), ``limit`` (the rod hinge's
        ``(lower, upper)`` counted from the robot's pose), ``moving`` (part
        name -> number of hinges between it and the unit's holder) and
        ``instance`` (the outer instance's name).
    """
    import copy

    nm = {"Frame": "Frame", "Rod": "Rod", "Plate": "Plate", "Link": "Link",
          **(names or {})}
    graph = copy.deepcopy(gen.graph)
    types = dict(gen.types)
    t = {k: random_part_type(rng, f"Nested{k}")
         for k in ("Case", "Horn", "Frame", "Rod", "Plate", "Link")}
    for k, v in t.items():
        types[f"Nested{k}"] = v
    origin_held = held == "origin"
    fixed = not origin_held

    def feat(k):
        return t[k].features[int(rng.integers(0, len(t[k].features)))]

    def edge_into(e, unit):
        # file the end at the nested owner under the unit's instance
        if swap:
            e.a, e.b = e.b, unit
        else:
            e.a = unit
        return e

    deep, docs = {}, {}
    v_doc, v_rob = (float(x) for x in rng.uniform(-1.0, 1.0, size=2))
    w_doc, w_rob = (float(x) for x in rng.uniform(-1.0, 1.0, size=2))
    if abs(v_rob - v_doc) < 0.2:
        v_rob = v_doc + 0.5
    # Servo document
    fc, fh = feat("Case"), feat("Horn")
    case_l = trans(rng.uniform(-0.02, 0.02, size=3)) @ random_rotation(rng)
    horn_l, servo_edge, _ = attach(rng, "revolute", "Case-1", case_l, fc,
                                   "Horn-1", fh, v_doc)
    if origin_held:
        # the document's origin on the horn: the nearest child to it is
        # the horn, not the case that holds the unit
        shift = trans(-horn_l[:3, 3])
        case_l, horn_l = shift @ case_l, shift @ horn_l
        servo_edge = attach(rng, "revolute", "Case-1", case_l, fc,
                            "Horn-1", fh, v_doc)[1]
    docs["Servo"] = SubGraph(
        components=[_component("Case-1", t["Case"], case_l, fixed=fixed),
                    _component("Horn-1", t["Horn"], horn_l)],
        edges=[servo_edge], ground=["Case-1"] if origin_held else [])
    # Leg document
    frame, rod = f"{nm['Frame']}-1", f"{nm['Rod']}-1"
    frame_l = trans(rng.uniform(-0.03, 0.03, size=3)) @ random_rotation(rng)
    case_in_leg, bolt, _ = attach(rng, "fixed", frame, frame_l, feat("Frame"),
                                  "Servo-1/Case-1", feat("Case"))
    servo_l = case_in_leg @ np.linalg.inv(case_l)
    horn_in_leg = servo_l @ horn_l
    # the rod's hinge on another face of the horn than the horn's own
    others = [f for f in t["Horn"].features if f is not fh]
    fr, fh2 = feat("Rod"), others[int(rng.integers(0, len(others)))]
    if case_mate:
        # a crank pin beside the Servo's hinge, parallel to it
        fh2 = fh @ trans([0.015, 0.0, 0.0])
    rod_l, crank, rod_joint = attach(rng, "revolute", "Servo-1/Horn-1",
                                     horn_in_leg, fh2, rod, fr, w_doc)
    if case_mate:
        axis = (case_in_leg @ fc)[:3, 2]
        clock = _geo("PARALLEL", PLANE, [case_in_leg[:3, 3], rod_l[:3, 3]],
                     [axis, axis], ("Servo-1/Case-1", rod))
        crank = crank.model_copy(update={
            "types": ["PARALLEL", *crank.types],
            "mates": [clock, *crank.mates]})
    margins = rng.uniform(0.1, 0.8, size=2)
    lower, upper = (-float(margins[0]), float(margins[1]))
    limit = LimitJoint(
        a=rod, b="Servo-1", type="revolute",
        axis_point=[float(x) for x in rod_joint.point],
        axis_dir=[float(x) for x in rod_joint.axis],
        lower=lower, upper=upper, a_owner=rod, b_owner="Servo-1/Horn-1")
    leg_edges = [edge_into(crank, "Servo-1")]
    if not origin_held:
        bolt.b = "Servo-1"
        leg_edges.append(bolt)
    servo_comp = ComponentState(
        name="Servo-1", link_name="Servo_1",
        part_path=NESTED_DOCS["Servo"], is_subassembly=True,
        world=[float(x) for x in servo_l.flatten()])
    docs["Leg"] = SubGraph(
        components=[_component(frame, t["Frame"], frame_l, fixed=fixed),
                    servo_comp, _component(rod, t["Rod"], rod_l)],
        edges=leg_edges, limit_joints=[limit],
        ground=[frame, "Servo-1"] if origin_held else [])
    # Hip document
    top_doc, top_parts = "Leg", {frame: frame_l, "Servo-1": servo_l,
                                 rod: rod_l}
    if depth == 3:
        plate, link = f"{nm['Plate']}-1", f"{nm['Link']}-1"
        plate_l = trans(rng.uniform(-0.03, 0.03, size=3)) @ \
            random_rotation(rng)
        frame_in_hip, hb, _ = attach(rng, "fixed", plate, plate_l,
                                     feat("Plate"), f"Leg-1/{frame}",
                                     feat("Frame"))
        hb.b = "Leg-1"
        leg_l = frame_in_hip @ np.linalg.inv(frame_l)
        link_l, lb, _ = attach(rng, "fixed", "Leg-1/Servo-1/Horn-1",
                               leg_l @ horn_in_leg, feat("Horn"), link,
                               feat("Link"))
        leg_comp = ComponentState(
            name="Leg-1", link_name="Leg_1", part_path=NESTED_DOCS["Leg"],
            is_subassembly=True, world=[float(x) for x in leg_l.flatten()])
        docs["Hip"] = SubGraph(
            components=[_component(plate, t["Plate"], plate_l, fixed=True),
                        leg_comp, _component(link, t["Link"], link_l)],
            edges=[hb, edge_into(lb, "Leg-1")])
        top_doc = "Hip"
        top_parts = {plate: plate_l, "Leg-1": leg_l, link: link_l}
    for k, sub in docs.items():
        graph.subassemblies[NESTED_DOCS[k]] = sub
    # the robot: the outer unit bolted to a part of gen
    inst = f"{top_doc}-1"
    holder = plate if depth == 3 else frame
    parents = [c for c in graph.components if not c.is_subassembly]
    parent = parents[int(rng.integers(0, len(parents)))]
    ptype = types[parent.name.rsplit("-", 1)[0]]
    holder_w, edge, _ = attach(
        rng, "fixed", parent.name, np.array(parent.world).reshape(4, 4),
        ptype.features[int(rng.integers(0, len(ptype.features)))],
        f"{inst}/{holder}", feat("Plate" if depth == 3 else "Frame"))
    edge.b = inst
    W = holder_w @ np.linalg.inv(top_parts[holder])
    graph.components.append(ComponentState(
        name=inst, link_name=inst.replace("-", "_"),
        part_path=NESTED_DOCS[top_doc], is_subassembly=True,
        world=[float(x) for x in W.flatten()]))
    graph.edges.append(edge)
    deep[inst] = W
    for n, local in top_parts.items():
        deep[f"{inst}/{n}"] = W @ local
    leg_w = deep[f"{inst}/Leg-1"] if depth == 3 else W
    leg = f"{inst}/Leg-1" if depth == 3 else inst
    servo_w = leg_w @ servo_l
    deep[f"{leg}/{frame}"] = leg_w @ frame_l
    deep[f"{leg}/Servo-1"] = servo_w
    case_w = servo_w @ case_l
    deep[f"{leg}/Servo-1/Case-1"] = case_w
    horn_w = attach(rng, "revolute", "c", case_w, fc, "h", fh, v_rob)[0]
    deep[f"{leg}/Servo-1/Horn-1"] = horn_w
    rod_w, _, rod_hinge = attach(rng, "revolute", "h", horn_w, fh2, "r", fr,
                                 w_rob)
    deep[f"{leg}/{rod}"] = rod_w
    if depth == 3:
        deep[f"{inst}/{link}"] = horn_w @ np.linalg.inv(
            leg_l @ horn_in_leg) @ link_l
    for k, w in deep.items():
        graph.deep_worlds[k] = [float(x) for x in np.asarray(w).flatten()]
    if hide_horn:
        graph.hidden.append(f"{leg}/Servo-1/Horn-1")
    servo_hinge = (case_w @ fc)
    # the stops count from the rod's turn in the Leg document; the robot
    # turned it on by w_rob - w_doc about the limit's axis
    off = w_rob - w_doc
    expect = {
        "instance": inst,
        "hinges": {"servo": (servo_hinge[:3, 3], servo_hinge[:3, 2]),
                   "rod": (rod_hinge.point, rod_hinge.axis)},
        "limit": (lower - off, upper - off),
        "moving": {"Case-1": 0, "Horn-1": 1, rod: 2, frame: 0,
                   **({f"{nm['Link']}-1": 1,
                       f"{nm['Plate']}-1": 0} if depth == 3 else {})},
    }
    note = (f"{inst}: depth {depth}, held {held}, case mate {case_mate}, "
            "horn "
            f"{'hidden' if hide_horn else 'shown'}, swap {swap}, horn "
            f"{v_doc:.3g}->{v_rob:.3g} rad, rod {w_doc:.3g}->{w_rob:.3g} "
            f"rad, stops [{lower:.3g}, {upper:.3g}] in the document")
    return (Generated(graph, types, list(gen.attachments), gen.seed,
                      [*gen.notes, note]), expect)
