"""STEP import: mirrored, scaled and empty parts.

A link's place in a URDF is a rotation and a shift.  A STEP instance placed
through a mirror or a scale has to come out where the file has it, at its size
and inside out nowhere: the reflection or scale goes into that instance's
mesh and ``graph.json`` only holds rigid placements.  A part with no body is
left out instead of stopping the import.
"""
import importlib
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from sw2robot.exporter import import_step
from sw2robot.exporter.check import check_package
from sw2robot.exporter.export import build
from sw2robot.exporter.geometry import (
    rigid_placement_error,
    urdf_link_world_poses,
    urdf_origin_matrix,
)
from sw2robot.exporter.graph_builder import GraphBuilder
from sw2robot.exporter.inertia import DEFAULT_DENSITY
from sw2robot.exporter.state import GraphState


def _import_extra(name):
    """Import an optional dependency, skipping when it is absent -- unless CI
    lists it in SW2ROBOT_REQUIRE_EXTRAS, where a broken install must fail."""
    required = os.environ.get("SW2ROBOT_REQUIRE_EXTRAS", "").split(",")
    if name in required:
        return importlib.import_module(name)
    return pytest.importorskip(name)


def _reflection(normal, point=(0.0, 0.0, 0.0)):
    """4x4 reflection through the plane with ``normal`` through ``point``."""
    n = np.asarray(normal, float)
    n /= np.linalg.norm(n)
    m = np.eye(4)
    m[:3, :3] -= 2.0 * np.outer(n, n)
    m[:3, 3] = 2.0 * (np.asarray(point, float) @ n) * n
    return m


def _turn(axis, degrees, shift):
    bd = _import_extra("build123d")
    return import_step._location_matrix(
        bd.Location(tuple(shift), tuple(axis), degrees))


def _bracket():
    """An L bracket at x 20..50, z 5..35 mm, 10000 mm^3."""
    bd = _import_extra("build123d")
    return (bd.Pos(35, 0, 10) * bd.Box(30, 20, 10)
            + bd.Pos(45, 0, 25) * bd.Box(10, 20, 20))


def _write(path, plate, items):
    """Export ``plate`` and each ``(label, shape, placement, outer)`` of
    ``items``: the shape is one STEP product in a sub-assembly placed at
    ``placement``, itself inside one placed at ``outer`` (or not)."""
    bd = _import_extra("build123d")
    children = [plate]
    for i, (label, shape, placement, outer) in enumerate(items):
        shape = shape.moved(bd.Location())
        shape.label = label
        sub = bd.Compound(children=[shape], label=f"{label}_asm{i}")
        sub.location = import_step._matrix_location(placement)
        if outer is not None:
            sub = bd.Compound(children=[sub], label=f"{label}_outer")
            sub.location = import_step._matrix_location(outer)
        children.append(sub)
    bd.export_step(bd.Compound(children=children, label="robot"), path)


def _plate():
    bd = _import_extra("build123d")
    plate = bd.Box(100, 40, 10)
    plate.label = "plate"
    return plate


def _urdf_bodies(urdf):
    """Link -> (mass, world centre of mass, world inertia tensor about it)."""
    root = ET.parse(urdf).getroot()
    poses = urdf_link_world_poses(root)
    out = {}
    for link in root.iter("link"):
        inertial = link.find("inertial")
        if inertial is None:
            continue
        frame = poses[link.get("name")] @ urdf_origin_matrix(
            inertial.find("origin"))
        i = {k: float(v) for k, v in inertial.find("inertia").attrib.items()}
        tensor = np.array([[i["ixx"], i["ixy"], i["ixz"]],
                           [i["ixy"], i["iyy"], i["iyz"]],
                           [i["ixz"], i["iyz"], i["izz"]]])
        rotation = frame[:3, :3]
        out[link.get("name")] = (
            float(inertial.find("mass").get("value")), frame[:3, 3],
            rotation @ tensor @ rotation.T)
    return root, out


def _expected(solid):
    """Mass (kg), centre of mass (m) and inertia (kg m^2) of ``solid`` at the
    build's default density, from its own tessellation in the world."""
    mesh = import_step._tessellate(solid)
    mesh.apply_scale(1e-3)
    if mesh.volume < 0:
        mesh.invert()
    mesh.density = DEFAULT_DENSITY
    return mesh.mass, mesh.center_mass, mesh.moment_inertia


def _world_mesh(pkg, component):
    import trimesh
    mesh = trimesh.load(os.path.join(pkg, component.mesh_file), force="mesh")
    mesh.apply_transform(component.world_matrix())
    return mesh


MIRROR_X = _reflection((1, 0, 0))
PLACEMENTS = {
    "mirror-yz": (MIRROR_X, None),
    "mirror-xz": (_reflection((0, 1, 0), (0, 30, 0)), None),
    "mirror-xy": (_reflection((0, 0, 1), (0, 0, -5)), None),
    "mirror-tilted": (_reflection((1, 1, 1), (-10, 0, 0)), None),
    "mirror-in-turned-subassembly": (MIRROR_X, "turn"),
    "scale-2": (np.diag([2.0, 2.0, 2.0, 1.0]), None),
}


@pytest.mark.parametrize("case", sorted(PLACEMENTS))
def test_mirrored_or_scaled_instance_is_where_the_file_has_it(
        case, tmp_path):
    _import_extra("fcl")
    bd = _import_extra("build123d")
    placement, outer = PLACEMENTS[case]
    if outer == "turn":
        outer = _turn((0, 0, 1), 30, (10, 0, 0))
    step = str(tmp_path / "robot.step")
    _write(step, _plate(), [("arm", _bracket(), np.eye(4), None),
                            ("arm", _bracket(), placement, outer)])
    # what build123d reads from the file is the reference
    leaves = {path: solid for path, _, solid, _ in
              import_step.leaf_solids(bd.import_step(step))}
    moved = next(s for p, s in leaves.items() if "arm_asm1" in p)
    plain = next(s for p, s in leaves.items() if "arm_asm0" in p)
    pkg = import_step.import_step(step, str(tmp_path))

    graph = GraphState.load(os.path.join(pkg, "graph.json"))
    for component in graph.components:
        assert rigid_placement_error(component.world) is None
    by_name = {c.name: c for c in graph.components}
    assert sorted(by_name) == ["arm-1", "arm~2-1", "plate-1"]
    mesh = _world_mesh(pkg, by_name["arm~2-1"])
    box = moved.bounding_box()
    np.testing.assert_allclose(
        mesh.bounds, 1e-3 * np.array([[box.min.X, box.min.Y, box.min.Z],
                                      [box.max.X, box.max.Y, box.max.Z]]),
        atol=1e-5)
    assert mesh.volume == pytest.approx(abs(moved.volume) * 1e-9, rel=1e-3)
    assert mesh.is_winding_consistent and mesh.volume > 0

    root, bodies = _urdf_bodies(build(pkg))
    mass, com, inertia = _expected(moved)
    got_mass, got_com, got_inertia = bodies["arm_2_1"]
    assert got_mass == pytest.approx(mass, rel=1e-3)
    np.testing.assert_allclose(got_com, com, atol=1e-6)
    np.testing.assert_allclose(got_inertia, inertia,
                               atol=1e-3 * np.abs(inertia).max())
    # rigid instances keep their results
    mass, com, _ = _expected(plain)
    assert bodies["arm_1"][0] == pytest.approx(mass, rel=1e-3)
    np.testing.assert_allclose(bodies["arm_1"][1], com, atol=1e-6)
    for joint in root.iter("joint"):
        axis = joint.find("axis")
        if axis is not None:
            xyz = np.array([float(v) for v in axis.get("xyz").split()])
            assert np.linalg.norm(xyz) == pytest.approx(1.0, abs=1e-9)


def _hinge_parts():
    """A block with d10 holes at x = +-20, an arm whose d10 pin sits in the
    +20 hole, and a cap resting on the block at x = -35..-25."""
    bd = _import_extra("build123d")
    base = (bd.Box(100, 40, 20) - bd.Pos(20, 0, 0) * bd.Cylinder(5, 20)
            - bd.Pos(-20, 0, 0) * bd.Cylinder(5, 20))
    base.label = "base"
    arm = (bd.Pos(20, 0, 12.5) * bd.Box(50, 10, 5)
           + bd.Pos(20, 0, 5) * bd.Cylinder(5, 10))
    cap = bd.Pos(40, 12, 11.5) * bd.Box(10, 10, 3)
    return base, arm, cap


def test_mirrored_pin_in_hole_and_plane_contact(tmp_path):
    _import_extra("fcl")
    base, arm, cap = _hinge_parts()
    step = str(tmp_path / "hinge.step")
    # the arm's product once as it is and once mirrored to the other hole;
    # the cap only mirrored, onto the block
    _write(step, base, [("arm", arm, np.eye(4), None),
                        ("arm", arm, MIRROR_X, None),
                        ("cap", cap, MIRROR_X, None)])
    pkg = import_step.import_step(step, str(tmp_path))
    graph = GraphState.load(os.path.join(pkg, "graph.json"))
    edges = {frozenset((e.a, e.b)): e for e in graph.edges}
    for arm_name, x in (("arm-1", 0.02), ("arm~2-1", -0.02)):
        hinge = edges[frozenset(("base-1", arm_name))]
        concentric = [m for m in hinge.mates if m.type == "CONCENTRIC"]
        assert len(concentric) == 1
        assert concentric[0].radii == pytest.approx([0.005, 0.005])
        np.testing.assert_allclose(np.abs(hinge.axis_dir), [0, 0, 1],
                                   atol=1e-9)
        np.testing.assert_allclose(hinge.axis_point[:2], [x, 0], atol=1e-9)
    rest = edges[frozenset(("base-1", "cap-1"))]
    assert rest.types == ["COINCIDENT"]
    plane = rest.mates[0]
    # the block's top faces up, the mirrored cap's bottom faces down
    np.testing.assert_allclose(plane.dirs, [[0, 0, 1], [0, 0, -1]],
                               atol=1e-9)

    root = ET.parse(build(pkg)).getroot()
    joints = {j.find("child").get("link"): j for j in root.iter("joint")}
    for link, x in (("arm_1", 0.02), ("arm_2_1", -0.02)):
        hinge = joints[link]
        assert hinge.get("type") == "revolute"
        axis = [float(v) for v in hinge.find("axis").get("xyz").split()]
        np.testing.assert_allclose(np.abs(axis), [0, 0, 1], atol=1e-9)
        origin = urdf_origin_matrix(hinge.find("origin"))
        world = urdf_link_world_poses(root)[link]
        np.testing.assert_allclose(world[:2, 3], [x, 0], atol=1e-9)
        assert rigid_placement_error(origin) is None
    assert joints["cap_1"].get("type") == "fixed"


def test_mirrored_multi_body_part(tmp_path):
    _import_extra("fcl")
    bd = _import_extra("build123d")
    twin = bd.Compound([bd.Pos(30, 0, 10) * bd.Box(10, 10, 10),
                        bd.Pos(45, 0, 20) * bd.Box(10, 10, 30)])
    step = str(tmp_path / "robot.step")
    _write(step, _plate(), [("arm", twin, MIRROR_X, None)])
    pkg = import_step.import_step(step, str(tmp_path))
    graph = GraphState.load(os.path.join(pkg, "graph.json"))
    arm = next(c for c in graph.components if c.name.startswith("arm"))
    mesh = _world_mesh(pkg, arm)
    np.testing.assert_allclose(mesh.bounds, [[-0.05, -0.005, 0.005],
                                             [-0.025, 0.005, 0.035]],
                               atol=1e-5)
    assert mesh.volume == pytest.approx(4e-6, rel=1e-3)
    _, bodies = _urdf_bodies(build(pkg))
    assert bodies[arm.link_name][0] == pytest.approx(
        4e-6 * DEFAULT_DENSITY, rel=1e-3)


def _empty_part_step(path, with_plate):
    """A STEP file with a product holding an empty shape (a placeholder),
    beside a plate or alone.  build123d's writer drops empty shapes, so the
    document is put together through OCCT's XCAF directly."""
    bd = _import_extra("build123d")
    from nanocct.BRep import BRep_Builder
    from nanocct.STEPCAFControl import STEPCAFControl_Writer
    from nanocct.STEPControl import STEPControl_AsIs
    from nanocct.TCollection import TCollection_ExtendedString
    from nanocct.TDataStd import TDataStd_Name
    from nanocct.TDocStd import TDocStd_Document
    from nanocct.TopLoc import TopLoc_Location
    from nanocct.TopoDS import TopoDS_Compound
    from nanocct.XCAFDoc import XCAFDoc_DocumentTool

    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    assembly = tool.NewShape()
    TDataStd_Name.Set_s(assembly, TCollection_ExtendedString("robot"))

    def add(shape, name):
        label = tool.AddShape(shape, False)
        TDataStd_Name.Set_s(label, TCollection_ExtendedString(name))
        component = tool.AddComponent(assembly, label, TopLoc_Location())
        TDataStd_Name.Set_s(component, TCollection_ExtendedString(name))

    if with_plate:
        add(bd.Box(100, 40, 10).wrapped, "plate")
    empty = TopoDS_Compound()
    BRep_Builder().MakeCompound(empty)
    add(empty, "ghost")
    tool.UpdateAssemblies()
    writer = STEPCAFControl_Writer()
    writer.Transfer(doc, STEPControl_AsIs)
    writer.Write(path)


def test_empty_part_is_left_out_and_named(tmp_path, caplog):
    _import_extra("fcl")
    step = str(tmp_path / "robot.step")
    _empty_part_step(step, with_plate=True)
    with caplog.at_level("WARNING", logger=import_step.__name__):
        pkg = import_step.import_step(step, str(tmp_path))
    graph = GraphState.load(os.path.join(pkg, "graph.json"))
    assert [c.name for c in graph.components] == ["plate-1"]
    assert "robot/ghost" in caplog.text


def test_file_with_only_empty_parts_has_no_solids(tmp_path):
    _import_extra("build123d")
    step = str(tmp_path / "robot.step")
    _empty_part_step(step, with_plate=False)
    with pytest.raises(ValueError, match="no solids"):
        import_step.import_step(step, str(tmp_path))


@pytest.mark.parametrize("pose, problem", [
    (np.diag([-1.0, 1.0, 1.0, 1.0]), "reflection"),
    (np.diag([2.0, 2.0, 2.0, 1.0]), "scale"),
    (np.array([[1.0, 0.5, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
     "shear"),
    (np.array([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]]),
     "last row"),
])
def test_builder_refuses_a_placement_that_is_not_rigid(pose, problem):
    import trimesh
    builder = GraphBuilder("robot")
    with pytest.raises(ValueError, match=rf"'arm'.*{problem}"):
        builder.add_part("arm", trimesh.creation.box((1, 1, 1)), pose=pose)


def test_check_and_build_stop_on_a_placement_that_is_not_rigid(tmp_path):
    import trimesh
    builder = GraphBuilder("robot")
    builder.add_part("base", trimesh.creation.box((1, 1, 1)), fixed=True)
    builder.add_part("arm", trimesh.creation.box((1, 1, 1)))
    pkg = builder.write(str(tmp_path))
    path = os.path.join(pkg, "graph.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for component in data["components"]:
        if component["name"] == "arm":
            component["world"][0] = -1.0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f)

    report = check_package(pkg, screw_check=False)
    assert not report["ok"]
    invalid = [f for f in report["findings"] if f["code"] == "graph-invalid"]
    assert len(invalid) == 1
    assert "'arm'" in invalid[0]["message"]
    assert "reflection" in invalid[0]["message"]
    with pytest.raises(ValueError, match=r"(?s)'arm'.*reflection"):
        build(pkg)


def test_a_part_of_a_subassembly_is_asked_too():
    from sw2robot.exporter.state import ComponentState, GraphState, SubGraph
    mirrored = np.diag([-1.0, 1.0, 1.0, 1.0]).ravel().tolist()
    arm = ComponentState(name="arm-1", link_name="arm_1", world=mirrored)
    with pytest.raises(ValueError, match=r"(?s)leg\.SLDASM: arm-1.*reflection"):
        GraphState(robot_name="robot", source_assembly="robot.SLDASM",
                   components=[], edges=[],
                   subassemblies={r"C:\cad\leg.SLDASM": SubGraph(
                       components=[arm])})
