"""The official example assemblies of ros/solidworks_urdf_exporter, built without SolidWorks.

``tests/fixtures/ros_examples/<name>`` holds what an extract of each example wrote (``graph.json``
and the meshes) and the URDF the add-in itself exported for it (``addin.urdf``); see the README
there.  The graphs carry the add-in's ``URDF Export Configuration (v1.4)`` payload.

The tests marked ``xfail(strict=True)`` reproduce known problems: they fail today and start to
pass (and so break the run, as a reminder to drop the mark) once the problem is fixed.

- #2 (default Origin_/Axis_ names handled; user mapping still open, see #36):
  the naming route reads ``Origin_global`` /
  ``Origin_<joint>`` with ``Axis_<joint>``, and rebuilds the joints without the payload.
- #3: expanded sub-assemblies lose their limit mates and their reference axes.
"""
import json
import math
import os
import shutil
import xml.etree.ElementTree as ET

import pytest

from sw2robot.exporter.export import build
from sw2robot.exporter.state import GraphState
from sw2robot.exporter.sw2urdf_import import (
    detect_sw2urdf_reference_geometry,
    reconstruct_sw2urdf_config,
)

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "ros_examples")


def _package(tmp_path, name, payload=True, axes=True, rename_joint_origins=False):
    """A writable copy of one example.

    ``payload=False`` keeps the marker but drops the payload; ``axes=False`` also drops the
    reference axes, so no SW2URDF route can apply.
    ``rename_joint_origins=True`` breaks the add-in name pairs while preserving the root frame.
    """
    pkg = tmp_path / name
    shutil.copytree(os.path.join(FIXTURES, name), pkg)
    if not (payload and axes) or rename_joint_origins:
        graph_path = pkg / "graph.json"
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
        if not payload:
            graph["sw2urdf_config_xml"] = None
        if not axes:
            graph["reference_axes"] = []
        if rename_joint_origins:
            for frame in graph["coordinate_systems"]:
                if frame["name"].startswith("Origin_") and frame["name"] != "Origin_global":
                    frame["name"] = f"X_{frame['name']}"
        graph_path.write_text(json.dumps(graph), encoding="utf-8")
    return pkg


def _build(pkg, capsys, compat=True):
    """Build the package; returns (log, parsed URDF root, add-in URDF root)."""
    config = None
    if compat:
        config = pkg / "compat.yaml"
        config.write_text("sw2urdf_config: sw2urdf_compat\n", encoding="utf-8")
    capsys.readouterr()
    build(str(pkg), config_path=str(config) if config else None)
    log = capsys.readouterr().out
    (urdf,) = list((pkg / "urdf").glob("*.urdf"))
    return log, ET.parse(urdf).getroot(), ET.parse(pkg / "addin.urdf").getroot()


def _numbers(element, attribute):
    return [float(x) for x in element.get(attribute).split()]


def _joints(root):
    return {j.get("name"): j for j in root.findall("joint")}


def _parents(root):
    """child link -> (joint name, parent link) of a URDF."""
    return {j.find("child").get("link"): (j.get("name"), j.find("parent").get("link"))
            for j in root.findall("joint")}


def _chain(root, leaf):
    """The links from the root down to ``leaf``."""
    parents = _parents(root)
    chain = [leaf]
    while chain[0] in parents:
        chain.insert(0, parents[chain[0]][1])
    return chain


def _movable(root):
    return [j.get("name") for j in root.findall("joint") if j.get("type") != "fixed"]


def _assert_same_robot(ours, addin, tol=1e-6):
    links = {l.get("name"): l for l in ours.findall("link")}
    for link in addin.findall("link"):
        mine = links[link.get("name")]
        assert float(mine.find("inertial/mass").get("value")) == pytest.approx(
            float(link.find("inertial/mass").get("value")), abs=1e-9)
    joints = _joints(ours)
    for joint in addin.findall("joint"):
        mine = joints[joint.get("name")]
        assert mine.get("type") == joint.get("type")
        assert mine.find("parent").get("link") == joint.find("parent").get("link")
        assert mine.find("child").get("link") == joint.find("child").get("link")
        for tag, attribute in (("origin", "xyz"), ("origin", "rpy"), ("axis", "xyz")):
            assert _numbers(mine.find(tag), attribute) == pytest.approx(
                _numbers(joint.find(tag), attribute), abs=tol), (joint.get("name"), tag, attribute)


# --- what works: the payload route reproduces the add-in's URDF ---------------------------------

@pytest.mark.parametrize("name", ["3_DOF_ARM", "4_WHEELER"])
def test_payload_route_reproduces_the_addin_urdf(tmp_path, capsys, name):
    log, ours, addin = _build(_package(tmp_path, name), capsys)
    assert "SW2URDF config: applied (payload route)" in log
    _assert_same_robot(ours, addin)


def test_payload_axis_without_a_reference_axis_is_read_in_the_joint_frame(tmp_path, capsys):
    """Two joints of this example name a reference axis the extract does not hold, so the
    payload route falls back to the payload's axis.  That axis is written in the joint frame, as
    in the add-in's URDF; read as a document-frame vector it tilted the joints by 90 and 7.9 deg.
    """
    log, ours, addin = _build(_package(tmp_path, "ORIGINAL_3_DOF_ARM"), capsys)
    assert "SW2URDF config: applied (payload route)" in log
    assert "falling back to payload axis" in log
    assert "payload axis and reference axis disagree" not in log
    joints = _joints(ours)
    for joint in addin.findall("joint"):
        mine = joints[joint.get("name")]
        assert _numbers(mine.find("axis"), "xyz") == pytest.approx(
            _numbers(joint.find("axis"), "xyz"), abs=1e-6), joint.get("name")


# --- #2: naming route --------------------------------------------------------------------------

# Per example: the fixed component (the add-in's base_link) and, per joint, its
# (parent, child) components.  The joint names are the ``Axis_<joint>`` suffixes.
_ADDIN_TREES = {
    "3_DOF_ARM": ("3_DOF_ARM_BASE-1", {
        "prox_joint": ("3_DOF_ARM_BASE-1", "3_DOF_ARM_SEGMENT-1"),
        "dist_joint": ("3_DOF_ARM_SEGMENT-1", "3_DOF_ARM_SEGMENT-2"),
        "effector_joint": ("3_DOF_ARM_SEGMENT-2", "3_DOF_ARM_END_EFFECTOR-1"),
    }),
    "4_WHEELER": ("4_WHEELER_CHASSIS-1", {
        "front_right_joint": ("4_WHEELER_CHASSIS-1", "4_WHEELER_WHEEL-2"),
        "back_right_joint": ("4_WHEELER_CHASSIS-1", "4_WHEELER_WHEEL-1"),
        "front_left_joint": ("4_WHEELER_CHASSIS-1", "4_WHEELER_WHEEL-3"),
        "back_left_joint": ("4_WHEELER_CHASSIS-1", "4_WHEELER_WHEEL-4"),
    }),
    "ORIGINAL_3_DOF_ARM": ("Arm_base-1", {
        "joint1": ("Arm_base-1", "Arm_link-1"),
    }),
}


@pytest.mark.parametrize("name", ["3_DOF_ARM", "4_WHEELER", "ORIGINAL_3_DOF_ARM"])
def test_naming_route_reads_the_addin_default_frame_names(name):
    """The name route needs no payload: it reads ``Origin_global`` / ``Origin_<joint>`` /
    ``Axis_<joint>`` and rebuilds the add-in's tree from them."""
    graph = GraphState.load(os.path.join(FIXTURES, name, "graph.json"))
    names = {c.name for c in graph.coordinate_systems}
    assert "Origin_global" in names or any(n.startswith("Origin_") for n in names)
    config = reconstruct_sw2urdf_config(graph.components, graph.coordinate_systems,
                                        graph.reference_axes, graph.edges, graph.ground)
    assert config is not None
    root, tree = _ADDIN_TREES[name]
    assert config["root_link"] == root
    assert {j["name"]: (j["parent"], j["child"]) for j in config["joints"]} == tree
    assert config["links"][root]["origin_name"] == "Origin_global"
    for joint, (_parent, child) in tree.items():
        assert config["links"][child]["origin_name"] == f"Origin_{joint}"
    assert detect_sw2urdf_reference_geometry(graph.components, graph.coordinate_systems,
                                             graph.reference_axes) is True


def _unit(v):
    n = math.sqrt(sum(a * a for a in v))
    return [a / n for a in v]


@pytest.mark.parametrize("name", ["3_DOF_ARM", "4_WHEELER"])
def test_naming_route_reproduces_the_addin_joints(tmp_path, capsys, name):
    """Without the payload the name route places every joint where the add-in does.

    Not checked: the joint type and the link names.  Without the payload they are revolute and
    the component stems, while the add-in writes continuous and its own link names.
    """
    log, ours, addin = _build(_package(tmp_path, name, payload=False), capsys, compat=False)
    lines = [line.strip() for line in log.splitlines()]
    assert "SW2URDF config: applied" in lines
    assert "SW2URDF config: applied (payload route)" not in log
    assert "SW2URDF config: applied (geometric route)" not in log
    assert "name route failed" not in log

    joints = _joints(ours)
    children = {j.find("child").get("link") for j in ours.findall("joint")}
    (our_root,) = [l.get("name") for l in ours.findall("link") if l.get("name") not in children]
    for joint in addin.findall("joint"):
        jname = joint.get("name")
        assert jname in joints, (jname, sorted(joints))
        mine = joints[jname]
        for attribute in ("xyz", "rpy"):
            assert _numbers(mine.find("origin"), attribute) == pytest.approx(
                _numbers(joint.find("origin"), attribute), abs=1e-6), (jname, attribute)
        dot = sum(a * b for a, b in zip(_unit(_numbers(mine.find("axis"), "xyz")),
                                        _unit(_numbers(joint.find("axis"), "xyz"))))
        assert dot == pytest.approx(1.0, abs=1e-6), (jname, "axis")
        addin_parent_is_root = joint.find("parent").get("link") == "base_link"
        assert (mine.find("parent").get("link") == our_root) == addin_parent_is_root, jname


# --- #3: geometric route, fallback, sub-assemblies, log -----------------------------------------

def test_geometric_route_keeps_two_instances_of_one_part_apart(tmp_path, capsys):
    pkg = _package(tmp_path, "3_DOF_ARM", payload=False, rename_joint_origins=True)
    log, ours, _addin = _build(pkg, capsys, compat=False)
    assert "link name collision" not in log
    assert "SW2URDF config: applied (geometric route)" in log
    # the URDF writer always names the root 'base_link'; the log names the base component
    assert "root: 3_DOF_ARM_BASE (3_DOF_ARM_BASE-1)" in log
    # only the duplicated part keeps its instance number
    assert _chain(ours, "c_3_DOF_ARM_END_EFFECTOR") == [
        "base_link", "c_3_DOF_ARM_SEGMENT_1", "c_3_DOF_ARM_SEGMENT_2",
        "c_3_DOF_ARM_END_EFFECTOR"]


def test_geometric_route_tells_identical_wheels_apart(tmp_path, capsys):
    pkg = _package(tmp_path, "4_WHEELER", payload=False, rename_joint_origins=True)
    log, ours, _addin = _build(pkg, capsys, compat=False)
    assert "matched by multiple axes" not in log
    assert "SW2URDF config: applied (geometric route)" in log
    # the same pairing as the Origin_<joint> frames and the add-in's URDF
    children = {joint: child for child, (joint, _parent) in _parents(ours).items()}
    assert children == {
        "Axis_front_right_joint": "c_4_WHEELER_WHEEL_2",
        "Axis_back_right_joint": "c_4_WHEELER_WHEEL_1",
        "Axis_front_left_joint": "c_4_WHEELER_WHEEL_3",
        "Axis_back_left_joint": "c_4_WHEELER_WHEEL_4",
    }


@pytest.mark.parametrize("name, base", [
    ("3_DOF_ARM", "c_3_DOF_ARM_BASE_1"),
    ("4_WHEELER", "c_4_WHEELER_CHASSIS_1"),   # the hub rule already picks the chassis
])
def test_fallback_base_is_the_part_with_the_root_frame(tmp_path, capsys, name, base):
    pkg = _package(tmp_path, name, payload=False, axes=False, rename_joint_origins=True)
    log, _ours, _addin = _build(pkg, capsys, compat=False)
    assert "reconstruction failed in every applicable route" in log
    assert f"base link: {base}" in log


def test_fallback_base_ignores_the_marker_when_sw2urdf_config_is_off(tmp_path, capsys):
    # 'off' turns every SW2URDF route off, the base taken from the add-in's marker included
    pkg = _package(tmp_path, "3_DOF_ARM")
    config = pkg / "off.yaml"
    config.write_text("sw2urdf_config: \"off\"\n", encoding="utf-8")
    capsys.readouterr()
    build(str(pkg), config_path=str(config))
    log = capsys.readouterr().out
    assert "base from SW2URDF marker" not in log
    assert "base link: c_3_DOF_ARM_SEGMENT_2" in log


@pytest.mark.xfail(strict=True, reason="#3: limit mates of expanded sub-assemblies are dropped, "
                   "so joint2 / joint3 become fixed")
def test_expanded_sub_assemblies_keep_their_joints(tmp_path, capsys):
    pkg = _package(tmp_path, "ORIGINAL_3_DOF_ARM", payload=False, rename_joint_origins=True)
    log, ours, _addin = _build(pkg, capsys, compat=False)
    assert "SW2URDF config: applied (geometric route)" in log
    assert "not applied" not in log
    assert len(_movable(ours)) == 3


@pytest.mark.xfail(strict=True, reason="#3: reference axes inside sub-assemblies "
                   "('Primary Axis <Arm_link-2>') are not found")
def test_reference_axes_inside_sub_assemblies_are_found(tmp_path, capsys):
    log, ours, addin = _build(_package(tmp_path, "ORIGINAL_3_DOF_ARM"), capsys)
    assert "SW2URDF config: applied (payload route)" in log
    assert "is missing" not in log
    joints = _joints(ours)
    for joint in addin.findall("joint"):
        # the add-in's URDF rounds to 5 significant digits
        mine = _numbers(joints[joint.get("name")].find("axis"), "xyz")
        assert mine == pytest.approx(_numbers(joint.find("axis"), "xyz"), abs=1e-3)


def test_reference_axes_inside_sub_assemblies_reproduce_today(tmp_path, capsys):
    """Pins the current behaviour behind the xfail above, so the fixture keeps reproducing it."""
    log, ours, _addin = _build(_package(tmp_path, "ORIGINAL_3_DOF_ARM"), capsys)
    assert "reference axis 'Primary Axis <Arm_link-2>' is missing" in log
    axis = _numbers(_joints(ours)["joint2"].find("axis"), "xyz")
    assert math.isclose(sum(a * a for a in axis), 1.0, abs_tol=1e-6)


def test_log_counts_continuous_joints(tmp_path, capsys):
    log, ours, _addin = _build(_package(tmp_path, "3_DOF_ARM"), capsys)
    assert [j.get("type") for j in ours.findall("joint")] == ["continuous"] * 3
    assert "0 revolute, 0 prismatic, 3 fixed" not in log


@pytest.mark.parametrize("name", ["3_DOF_ARM", "4_WHEELER"])
def test_no_missing_geometry_warning_when_every_mesh_is_written(tmp_path, capsys, name):
    log, ours, _addin = _build(_package(tmp_path, name), capsys)
    for link in ours.findall("link"):
        assert link.find("visual/geometry/mesh") is not None, link.get("name")
    assert "MISSING from the URDF" not in log
