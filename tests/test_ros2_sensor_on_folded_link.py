"""A ``gazebo_sensors:`` entry on a link the ROS 2 export folds away.

The ROS 2 export folds every fixed ``mass_only:`` child into its parent and,
with ``merge_fixed``, every fixed child with geometry.  A sensor on such a
link moves onto the link it is folded into, at the same place, as a build
variant moves one: its pose is re-expressed there, a contact sensor still
reports only the folded link's collisions, and an IMU the move turns gets
a frame link of its own.
"""

import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

ROBOT = "fold"
XACRO_NS = "{http://ros.org/wiki/xacro}"
BOX = '<geometry><box size="0.02 0.02 0.02"/></geometry>'
INERTIAL = ('<inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="1"/>'
            '<inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>'
            '</inertial>')
# where the fixed children sit on their parent ``arm``
FOOT_XYZ = (0.1, 0.0, 0.0)
FOOT_YAW = math.pi / 2
BOARD_XYZ = (0.0, 0.2, 0.0)


def _package(tmp_path):
    """``base_link`` -hinge- ``arm``, which holds a fixed, solid ``foot``
    (turned a quarter about z) and a fixed, mass-only ``board``."""
    (tmp_path / "urdf").mkdir()
    foot = " ".join(map(str, FOOT_XYZ))
    board = " ".join(map(str, BOARD_XYZ))
    urdf = (
        f'<?xml version="1.0"?>\n<robot name="{ROBOT}">\n'
        f'  <link name="base_link"><visual>{BOX}</visual>'
        f'<collision>{BOX}</collision>{INERTIAL}</link>\n'
        '  <joint name="hinge" type="revolute">\n'
        '    <parent link="base_link"/><child link="arm"/>\n'
        '    <axis xyz="0 0 1"/>'
        '<limit lower="-1" upper="1" effort="1" velocity="1"/>\n  </joint>\n'
        f'  <link name="arm"><visual>{BOX}</visual>'
        f'<collision>{BOX}</collision>{INERTIAL}</link>\n'
        '  <joint name="arm__foot" type="fixed">\n'
        f'    <origin xyz="{foot}" rpy="0 0 {FOOT_YAW!r}"/>\n'
        '    <parent link="arm"/><child link="foot"/>\n  </joint>\n'
        f'  <link name="foot"><visual>{BOX}</visual>'
        f'<collision>{BOX}</collision>{INERTIAL}</link>\n'
        '  <joint name="arm__board" type="fixed">\n'
        f'    <origin xyz="{board}" rpy="0 0 0"/>\n'
        '    <parent link="arm"/><child link="board"/>\n  </joint>\n'
        f'  <link name="board">{INERTIAL}</link>\n'
        '</robot>\n')
    (tmp_path / "urdf" / f"{ROBOT}.urdf").write_text(urdf, encoding="utf-8")
    (tmp_path / "mass_only.yaml").write_text(yaml.safe_dump(["board"]),
                                             encoding="utf-8")
    return str(tmp_path)


def _export(pkg_dir, sensors, **kwargs):
    from sw2robot.exporter.ros_export import build_ros_description

    files = dict(build_ros_description(pkg_dir, ROBOT, ros_version=2,
                                       zero_origins=False,
                                       gazebo_sensors=sensors, **kwargs))
    pkg = f"{ROBOT}_description/urdf/{ROBOT}_description"
    robot = ET.fromstring(files[pkg + ".urdf"].decode())
    control = ET.fromstring(files[pkg + ".ros2_control.xacro"].decode())
    cond = control.find(XACRO_NS + "macro").find(XACRO_NS + "if")
    placed = {g.find("sensor").get("name"): g for g in cond.findall("gazebo")
              if g.find("sensor") is not None}
    return robot, placed


def _pose(sensor):
    return [float(v) for v in sensor.findtext("pose").split()]


def test_an_imu_on_a_mass_only_link_moves_onto_its_parent(tmp_path):
    pkg_dir = _package(tmp_path)
    robot, placed = _export(pkg_dir, [
        {"name": "board_imu", "type": "imu", "link": "board",
         "pose": [0.0, 0.0, 0.005, 0.0, 0.0, 0.0]}])
    assert "board" not in {el.get("name") for el in robot.findall("link")}
    gazebo = placed["board_imu"]
    assert gazebo.get("reference") == "${prefix}arm"
    np.testing.assert_allclose(_pose(gazebo.find("sensor")),
                               [*BOARD_XYZ[:2], 0.005, 0.0, 0.0, 0.0],
                               atol=1e-9)


def test_a_contact_sensor_on_a_merged_link_reports_only_its_collisions(
        tmp_path):
    pkg_dir = _package(tmp_path)
    robot, placed = _export(pkg_dir, [
        {"name": "foot_contact", "type": "contact", "link": "foot"}],
        merge_fixed=True)
    arm = next(el for el in robot.findall("link") if el.get("name") == "arm")
    assert [c.get("name") for c in arm.findall("collision")] == [None, "foot"]
    gazebo = placed["foot_contact"]
    assert gazebo.get("reference") == "${prefix}arm"
    sensor = gazebo.find("sensor")
    np.testing.assert_allclose(_pose(sensor), [*FOOT_XYZ, 0.0, 0.0, FOOT_YAW],
                               atol=1e-9)
    reported = [c.text for c in sensor.findall("contact/collision")]
    assert len(reported) == 1
    assert "foot" in reported[0]


def test_an_imu_the_merge_turns_gets_a_frame_link(tmp_path):
    from sw2robot.exporter.geometry import urdf_origin_matrix

    pkg_dir = _package(tmp_path)
    robot, placed = _export(pkg_dir, [
        {"name": "foot_imu", "type": "imu", "link": "foot"}],
        merge_fixed=True)
    joint = next(j for j in robot.findall("joint")
                 if j.find("child").get("link") == "foot_imu_frame")
    assert joint.get("type") == "fixed"
    assert joint.find("parent").get("link") == "arm"
    M = urdf_origin_matrix(joint.find("origin"))
    np.testing.assert_allclose(M[:3, 3], FOOT_XYZ, atol=1e-9)
    np.testing.assert_allclose(M[:3, 0], [0.0, 1.0, 0.0], atol=1e-9)
    gazebo = placed["foot_imu"]
    assert gazebo.get("reference") == "${prefix}foot_imu_frame"
    assert gazebo.find("sensor").find("pose") is None


def test_a_contact_sensor_on_a_folded_link_without_collisions_stops(tmp_path):
    pkg_dir = _package(tmp_path)
    with pytest.raises(ValueError, match=r"board_contact.*no collision"):
        _export(pkg_dir, [{"name": "board_contact", "type": "contact",
                           "link": "board"}])
