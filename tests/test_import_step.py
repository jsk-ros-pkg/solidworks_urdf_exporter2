"""STEP import: an assembly with no SolidWorks becomes a package that builds.

STEP carries no mates, so the importer infers them from the B-rep.  A pin in a
matching hole must come out as a CONCENTRIC relation with both radii, the
build must turn it into a revolute joint about the pin's axis, and a part that
merely sits on another must stay rigid.
"""
import importlib
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from sw2robot.exporter import import_step
from sw2robot.exporter.export import build
from sw2robot.exporter.schema import main as schema_main
from sw2robot.exporter.state import GraphState


def _import_extra(name):
    """Import an optional dependency, skipping when it is absent -- unless CI
    lists it in SW2ROBOT_REQUIRE_EXTRAS, where a broken install must fail."""
    required = os.environ.get("SW2ROBOT_REQUIRE_EXTRAS", "").split(",")
    if name in required:
        return importlib.import_module(name)
    return pytest.importorskip(name)


def _hinge_step(path):
    """A block with a d10 through hole, an arm whose d10 pin sits in it, and
    a cap resting on the block.  The arm is in a subassembly placed 20 mm
    along x, so its geometry is only right if that placement is applied."""
    bd = _import_extra("build123d")
    base = bd.Box(60, 40, 20) - bd.Pos(20, 0, 0) * bd.Cylinder(5, 20)
    base.label = "base"
    arm = (bd.Pos(0, 0, 12.5) * bd.Box(50, 10, 5)
           + bd.Pos(0, 0, 5) * bd.Cylinder(5, 10))
    arm.label = "arm"
    cap = bd.Pos(-20, 0, 11.5) * bd.Box(10, 10, 3)
    cap.label = "cap"
    sub = bd.Compound(children=[arm], label="arm_asm")
    sub.location = bd.Location((20, 0, 0))
    bd.export_step(bd.Compound(children=[base, sub, cap], label="hinge"),
                   path)


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    _import_extra("fcl")
    out = tmp_path_factory.mktemp("step")
    step = str(out / "hinge.step")
    _hinge_step(step)
    return import_step.import_step(step, str(out))


def test_graph_validates_and_keeps_placements(package):
    graph_path = os.path.join(package, "graph.json")
    assert schema_main(["--validate", graph_path]) == 0
    graph = GraphState.load(graph_path)
    assert graph.source.cad == "step"
    by_name = {c.name: c for c in graph.components}
    assert sorted(by_name) == ["arm-1", "base-1", "cap-1"]
    assert graph.ground == ["base-1"] and by_name["base-1"].fixed
    # the subassembly's placement is the arm's frame; its mesh is local, metres
    np.testing.assert_allclose(by_name["arm-1"].world_matrix()[:3, 3],
                               [0.02, 0, 0], atol=1e-9)
    import trimesh
    mesh = trimesh.load(os.path.join(package, by_name["arm-1"].mesh_file))
    np.testing.assert_allclose(mesh.bounds, [[-0.025, -0.005, 0.0],
                                             [0.025, 0.005, 0.015]],
                               atol=1e-6)


def test_pin_in_hole_is_concentric_with_both_radii(package):
    graph = GraphState.load(os.path.join(package, "graph.json"))
    edges = {frozenset((e.a, e.b)): e for e in graph.edges}
    hinge = edges[frozenset(("base-1", "arm-1"))]
    concentric = [m for m in hinge.mates if m.type == "CONCENTRIC"]
    assert len(concentric) == 1
    assert concentric[0].radii == pytest.approx([0.005, 0.005])
    np.testing.assert_allclose(np.abs(hinge.axis_dir), [0, 0, 1], atol=1e-9)
    np.testing.assert_allclose(hinge.axis_point[:2], [0.02, 0], atol=1e-9)
    # the cap only rests on the block: a plane contact, no axis
    rest = edges[frozenset(("base-1", "cap-1"))]
    assert rest.types == ["COINCIDENT"]
    assert frozenset(("arm-1", "cap-1")) not in edges


def test_builds_a_urdf_with_the_inferred_hinge(package):
    root = ET.parse(build(package)).getroot()
    links = {link.get("name") for link in root.iter("link")}
    assert links == {"base_link", "arm_1", "cap_1"}
    joints = {j.find("child").get("link"): j for j in root.iter("joint")}
    hinge = joints["arm_1"]
    assert hinge.get("type") == "revolute"
    assert hinge.find("parent").get("link") == "base_link"
    axis = [float(v) for v in hinge.find("axis").get("xyz").split()]
    np.testing.assert_allclose(np.abs(axis), [0, 0, 1], atol=1e-9)
    xyz = [float(v) for v in hinge.find("origin").get("xyz").split()]
    np.testing.assert_allclose(xyz[:2], [0.02, 0], atol=1e-9)
    assert joints["cap_1"].get("type") == "fixed"
    assert joints["cap_1"].find("parent").get("link") == "base_link"


def test_clearance_hole_slightly_off_axis_still_pairs():
    # a d3.2 clearance hole 0.13 mm off a d2.5 pilot still shares one axis
    base = {"point": np.zeros(3), "dir": np.array([0.0, 0.0, 1.0])}
    pilot = dict(base, radius=1.25, lo=-2.5, hi=0.0)
    clear = dict(base, point=np.array([0.13, 0.0, 0.0]), radius=1.6,
                 lo=0.0, hi=4.0)
    found = import_step.concentric_mates({"cylinders": [pilot]},
                                         {"cylinders": [clear]})
    assert len(found) == 1
    # two equal d2.5 holes 0.13 mm apart are two different axes
    other = dict(clear, radius=1.25)
    assert import_step.concentric_mates({"cylinders": [pilot]},
                                        {"cylinders": [other]}) == []


def test_generic_labels_take_the_assembly_name():
    assert import_step.part_label(
        "PCB/Board/Open_CASCADE_STEP_translator_7_5",
        "Open_CASCADE_STEP_translator_7_5") == "Board"
    assert import_step.part_label("robot/arm", "arm") == "arm"


def _instances_step(path):
    """A base with three equal pins (one STEP product, placed three times at
    different rotations), and plates of one label, volume and area: one
    placed twice, its mirror image, one with its hole moved (equal by
    ``shape_signature``, but not one shape), and one placed with a mirror
    in its STEP placement."""
    bd = _import_extra("build123d")
    holes = [(-30, 0), (0, 0), (30, 0)]
    base = bd.Box(100, 40, 10)
    for x, y in holes:
        base -= bd.Pos(x, y, 0) * bd.Cylinder(3, 10)
    base.label = "base"
    pin = bd.Pos(0, 0, 5) * bd.Cylinder(3, 20) + bd.Pos(2, 0, 16) * bd.Box(
        10, 4, 2)
    children = [base]
    for i, (x, y) in enumerate(holes):
        arm = pin.moved(bd.Location((x, y, 0), (0, 0, 1), 40 * i))
        arm.label = "arm"
        children.append(arm)
    plate = bd.Box(20, 10, 2) - bd.Pos(5, 2, 0) * bd.Cylinder(1, 2)
    moved_hole = bd.Box(20, 10, 2) - bd.Pos(-5, 2, 0) * bd.Cylinder(1, 2)
    mirror = np.diag([-1.0, 1.0, 1.0, 1.0])
    mirror[:3, 3] = [-10, 0, 6]
    for shape in (plate.moved(bd.Location((0, -10, 6))),
                  plate.moved(bd.Location((25, -10, 6), (0, 0, 1), 90)),
                  bd.mirror(plate, bd.Plane.YZ).moved(
                      bd.Location((25, 10, 6))),
                  moved_hole.moved(bd.Location((0, 10, 6))),
                  plate.moved(import_step._matrix_location(mirror))):
        shape.label = "plate"
        children.append(shape)
    bd.export_step(bd.Compound(children=children, label="pins"), path)


def _world_mesh(package, component):
    import trimesh
    mesh = trimesh.load(os.path.join(package, component.mesh_file),
                        force="mesh")
    mesh.apply_transform(component.world_matrix())
    return mesh


def test_equal_instances_share_one_mesh_and_give_the_same_robot(
        tmp_path, monkeypatch):
    _import_extra("fcl")
    step = str(tmp_path / "pins.step")
    _instances_step(step)
    tessellated = []
    tessellate = import_step._tessellate
    monkeypatch.setattr(import_step, "_tessellate",
                        lambda solid: tessellated.append(1)
                        or tessellate(solid))
    shared = import_step.import_step(step, str(tmp_path / "shared"))
    # every instance worked out by itself, as before sharing
    monkeypatch.setattr(import_step, "same_shape", lambda *args: False)
    alone = import_step.import_step(step, str(tmp_path / "alone"))

    graph = GraphState.load(os.path.join(shared, "graph.json"))
    reference = GraphState.load(os.path.join(alone, "graph.json"))
    by_name = {c.name: c for c in graph.components}
    # base, one pin, the plate placed twice, its mirror image, the plate
    # with the moved hole, the plate with a mirror in its placement
    assert len(tessellated) - len(reference.components) == 6
    assert len({c.mesh_file for c in graph.components}) == 6
    assert len({by_name[f"arm-{i}"].mesh_file for i in (1, 2, 3)}) == 1
    plates = [by_name[name].mesh_file
              for name in ("plate-1", "plate-2", "plate-3", "plate-4")]
    assert plates[0] == plates[1]
    assert len(set(plates[1:])) == 3
    # a mirror in the placement flips the volume's sign: its own identity
    assert by_name["plate~2-1"].mesh_file not in plates

    # the same robot: components, poses, relations and ground
    assert graph.ground == reference.ground
    assert [c.name for c in graph.components] == \
        [c.name for c in reference.components]
    for ours, theirs in zip(graph.components, reference.components):
        np.testing.assert_allclose(ours.world, theirs.world, atol=1e-12)
        assert ours.fixed == theirs.fixed
        a, b = _world_mesh(shared, ours), _world_mesh(alone, theirs)
        np.testing.assert_allclose(a.bounds, b.bounds, atol=1e-9)
        assert a.volume == pytest.approx(b.volume, rel=1e-9)
    assert len(graph.edges) == len(reference.edges)
    for ours, theirs in zip(graph.edges, reference.edges):
        assert (ours.a, ours.b, ours.types) == \
            (theirs.a, theirs.b, theirs.types)
        assert len(ours.mates) == len(theirs.mates)
        for m, n in zip(ours.mates, theirs.mates):
            assert m.type == n.type
            np.testing.assert_allclose(m.points, n.points, atol=1e-9)
            np.testing.assert_allclose(m.dirs, n.dirs, atol=1e-9)
    hinges = [e for e in graph.edges if "CONCENTRIC" in e.types]
    assert {frozenset((e.a, e.b)) for e in hinges} >= {
        frozenset(("base-1", f"arm-{i}")) for i in (1, 2, 3)}
