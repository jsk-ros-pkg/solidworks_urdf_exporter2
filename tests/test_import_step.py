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
