"""An opposite-hand copy of a sub-assembly kept whole keeps its record.

A mirrored (opposite-hand) configuration of a sub-assembly is weighed in its
own document, but the graph holds one sub-graph per document: the parts and
document placements of the configuration it mirrors.  The record is then
that arrangement reflected through one of the instance's reference planes,
and the robot places each part at its document placement reflected through
that plane and through a plane of the part's own (the part is the
opposite-hand copy).  Nothing has moved, so the record already is the
instance as the robot has it.  Taken for a flexible instance, the record
matched no arrangement of the parts, or matched the unmirrored one when its
centre of mass lies on the plane and was then moved onto the wrong-handed
parts.

The fixture is a limb (``limb.SLDASM``) of two asymmetric parts on a base,
and its opposite-hand copy mirrored through the limb's XY plane.
"""
import contextlib
import io

import numpy as np
import pytest

from sw2robot.exporter.instance_tree import InstanceTree
from sw2robot.exporter.mass_model import (
    MassModel,
    combine,
    in_frame,
    record_inertial,
)
from sw2robot.exporter.model import from_graph
from sw2robot.exporter.state import ComponentState, GraphState, SubGraph

LIMB = "X:/fake/limb.SLDASM"
COPY = "limb-2"
# The limb's XY plane, and the planes the opposite-hand parts are
# reflected through in their own frames.
PLANE = np.diag([1.0, 1.0, -1.0, 1.0])
PART_PLANE = np.diag([-1.0, 1.0, 1.0, 1.0])


def _pose(xyz=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), degrees=0.0):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.radians(degrees)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    m = np.eye(4)
    m[:3, :3] = np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k
    m[:3, 3] = xyz
    return m


def _flat(matrix):
    return [float(v) for v in np.asarray(matrix, float).flatten()]


def _part(name, local, mass, com, inertia):
    return ComponentState(
        name=name, link_name=name.replace("-", "_"),
        part_path=f"X:/fake/{name.split('-')[0]}.SLDPRT",
        world=_flat(local), sw_mass=mass, sw_com=list(com),
        sw_inertia=list(inertia))


def _limb(z=(0.01, 0.004), extra=None, flexed=None):
    """A base carrying the opposite-hand copy of a two-part limb.

    Parameters
    ----------
    z : tuple of float
        The parts' z offsets in the limb's document; ``(0.01, -0.01)``
        with equal masses puts the limb's centre of mass on its XY plane.
    extra : tuple, optional
        ``(mass, com)`` the copy's record weighs beyond its parts.
    flexed : numpy.ndarray, optional
        A further pose the robot gives the second part in the copy (a
        flexible copy).

    Returns
    -------
    GraphState
    """
    link = _part("link-1", _pose((0.0, 0.0, z[0]), (1, 0, 0), 30.0), 0.2,
                 (0.01, 0.02, 0.005), (4e-4, 1e-5, 2e-5, 5e-4, 3e-5, 6e-4))
    motor = _part("motor-1", _pose((0.05, 0.01, z[1]), (0, 1, 0), 40.0),
                  0.2, (0.003, -0.004, 0.006),
                  (2e-4, -1e-5, 1e-5, 3e-4, 2e-5, 2e-4))
    parts = [link, motor]
    document = combine(*(in_frame(record_inertial(p), np.array(
        p.world).reshape(4, 4)) for p in parts))
    record = in_frame(document, PLANE)
    if extra is not None:
        record = combine(record, {"mass": extra[0], "com": list(extra[1]),
                                  "inertia": (0.0,) * 6})
    world = _pose((0.1, -0.2, 0.3), (0, 0, 1), 25.0)
    copy = ComponentState(
        name=COPY, link_name="limb_2", part_path=LIMB, is_subassembly=True,
        world=_flat(world), sw_mass=record["mass"], sw_com=record["com"],
        sw_inertia=list(record["inertia"]),
        configuration="mirrored-default")
    base = _part("base-1", _pose(), 1.0, (0.0, 0.0, 0.0),
                 (1e-3, 0.0, 0.0, 1e-3, 0.0, 1e-3))
    deep = {COPY: world}
    for i, p in enumerate(parts):
        placed = PLANE @ np.array(p.world).reshape(4, 4) @ PART_PLANE
        if flexed is not None and i == 1:
            placed = placed @ flexed
        deep[f"{COPY}/{p.name}"] = world @ placed
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[base, copy], ground=["base-1"],
        subassemblies={LIMB: SubGraph(components=parts, ground=["link-1"])},
        deep_worlds={k: _flat(v) for k, v in deep.items()})


def _record(graph):
    return record_inertial(graph.components[1])


@pytest.mark.parametrize("z", [(0.01, 0.004), (0.01, -0.01)],
                         ids=["off the plane", "on the plane"])
def test_an_opposite_hand_copy_keeps_its_record(z):
    graph = _limb(z=z)
    tree = InstanceTree(graph)
    mass = MassModel(tree)
    node = tree.find(COPY)
    own = _record(graph)
    info = mass.inertial(node)
    assert info["mass"] == own["mass"]
    assert info["com"] == list(own["com"])
    assert tuple(info["inertia"]) == tuple(own["inertia"])
    assert mass.mirrored(node)
    assert not mass.moved(node) and not mass.unmatched(node)


def test_the_parts_really_look_posed_apart():
    """The copy's parts are not where the limb's document puts them, so
    without the mirror the copy would be taken for a flexible instance."""
    graph = _limb()
    tree = InstanceTree(graph)
    node = tree.find(COPY)
    to_node = np.linalg.inv(node.world)
    assert not all(np.allclose(to_node @ c.world, c.local)
                   for c in node.children)


def test_a_flexed_copy_is_not_taken_for_a_mirror():
    """A part the robot turns further than the mirror placement leaves a
    motion over: the copy is not an unmoved opposite-hand copy."""
    graph = _limb(flexed=_pose((0.0, 0.003, 0.0), (0, 0, 1), 20.0))
    tree = InstanceTree(graph)
    mass = MassModel(tree)
    assert not mass.mirrored(tree.find(COPY))


def test_a_mirrored_record_heavier_than_its_parts_is_kept_unmatched():
    """A record weighing more than its parts does not match their mirrored
    arrangement either: it is kept, as any unmatched record is."""
    graph = _limb(extra=(0.05, (0.0, 0.08, 0.0)))
    tree = InstanceTree(graph)
    mass = MassModel(tree)
    node = tree.find(COPY)
    assert mass.inertial(node)["com"] == list(_record(graph)["com"])
    assert mass.unmatched(node) and not mass.mirrored(node)


def test_a_build_keeping_the_copy_whole_writes_its_record():
    graph = _limb(z=(0.01, -0.01))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        comps, _adjacency, _ground = from_graph(graph, no_expand=[COPY])
    copy = next(c for c in comps if c.name == COPY)
    own = _record(graph)
    np.testing.assert_allclose(copy.sw_com, own["com"], rtol=0, atol=0)
    assert copy.sw_mass == own["mass"]
    assert "opposite-hand configuration" in out.getvalue()
    assert "posed apart" not in out.getvalue()


def test_a_turned_instance_that_looks_the_same_mirrored_is_moved():
    """A flexible instance whose part the robot turns half a turn about the
    instance's Z axis also sits at a reflected placement (the half turn is
    two reflections), and a body symmetric about the instance's YZ plane
    looks the same reflected.  Its record matches the unmirrored
    arrangement at least as well, so it is moved with its part."""
    part = _part("arm-1", _pose(), 0.3, (0.0, 0.02, 0.01),
                 (3e-4, 0.0, 0.0, 4e-4, 0.0, 5e-4))
    world = _pose((0.1, 0.0, 0.2))
    record = in_frame(record_inertial(part), _pose())
    unit = ComponentState(
        name="unit-1", link_name="unit_1", part_path="X:/fake/unit.SLDASM",
        is_subassembly=True, world=_flat(world), sw_mass=record["mass"],
        sw_com=record["com"], sw_inertia=list(record["inertia"]))
    base = _part("base-1", _pose(), 1.0, (0.0, 0.0, 0.0),
                 (1e-3, 0.0, 0.0, 1e-3, 0.0, 1e-3))
    graph = GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[base, unit], ground=["base-1"],
        subassemblies={"X:/fake/unit.SLDASM": SubGraph(components=[part])},
        deep_worlds={"unit-1": _flat(world),
                     "unit-1/arm-1": _flat(world @ _pose(degrees=180.0))})
    tree = InstanceTree(graph)
    mass = MassModel(tree)
    node = tree.find("unit-1")
    assert not mass.mirrored(node) and mass.moved(node)
    np.testing.assert_allclose(mass.inertial(node)["com"],
                               [0.0, -0.02, 0.01], atol=1e-12)
