"""``build(..., variant=NAME)`` and ``--variant``: the variant's own URDF and
packages, written beside the normal build without touching it."""
import re
import sys
import xml.etree.ElementTree as ET

import pytest
import yaml
from test_expand import make_coordinate_frame_graph

from sw2robot.exporter import build as build_cli
from sw2robot.exporter.export import build
from sw2robot.exporter.variant import VariantError

CONFIG = {
    "base": "plate-1",
    "joint_names": {"plate_1__servo_1__case_1": "servo_mount"},
    "variants": {"servo": {"links": {"servo_1": {
        "origin": {"coordinate_system": "top_servo_frame"},
        "joint": {"type": "revolute", "lower": -1, "upper": 1,
                  "axis_reference": "fl_hip"}}}}},
}


@pytest.fixture
def pkg(tmp_path):
    pkg = tmp_path / "t"
    pkg.mkdir()
    make_coordinate_frame_graph().save(str(pkg / "graph.json"))
    (pkg / "t.joints.yaml").write_text(yaml.safe_dump(CONFIG))
    return pkg


def _robot(path):
    return ET.parse(path).getroot()


def test_cli_variant_writes_its_own_urdf(pkg, monkeypatch):
    build(str(pkg), config_path=str(pkg / "t.joints.yaml"))
    normal = (pkg / "urdf" / "t.urdf").read_text()
    sidecars = sorted(p.name for p in pkg.iterdir() if p.is_file())
    monkeypatch.setattr(sys, "argv", [
        "build", str(pkg), "--config", str(pkg / "t.joints.yaml"),
        "--variant", "servo"])
    build_cli.main()
    robot = _robot(pkg / "urdf" / "t_servo.urdf")
    # the CAD coordinate systems stay frame links, on the variant link
    assert {link.get("name") for link in robot.findall("link")} == {
        "base_link", "servo_1", "servo_mount_frame", "top_servo_frame"}
    parents = {j.find("child").get("link"): j.find("parent").get("link")
               for j in robot.findall("joint")}
    assert parents["servo_mount_frame"] == "servo_1"
    joint = next(j for j in robot.findall("joint")
                 if j.find("child").get("link") == "servo_1")
    assert (joint.get("name"), joint.get("type")) == ("servo_mount",
                                                      "revolute")
    # the normal build's URDF and sidecars are left as they were
    assert (pkg / "urdf" / "t.urdf").read_text() == normal
    assert sorted(p.name for p in pkg.iterdir() if p.is_file()) == sidecars


def test_variant_ros2_package(pkg):
    build(str(pkg), config_path=str(pkg / "t.joints.yaml"), variant="servo",
          ros_pkg=True, ros_version=2)
    desc = pkg.parent / "t_servo_description"
    robot = _robot(desc / "urdf" / "t_servo_description.urdf")
    assert sorted(j.get("type") for j in robot.findall("joint")) == [
        "fixed", "fixed", "revolute"]
    assert (desc / "launch" / "display.launch.py").is_file()
    assert (desc / "launch" / "gz_sim.launch.py").is_file()
    assert "ament_cmake" in (desc / "package.xml").read_text()


def test_unknown_variant_fails(pkg):
    with pytest.raises(VariantError, match="no variant 'nope'"):
        build(str(pkg), config_path=str(pkg / "t.joints.yaml"),
              variant="nope")
    assert not (pkg / "urdf" / "t_nope.urdf").exists()


def test_unresolvable_variant_fails(pkg, tmp_path):
    cfg = dict(CONFIG, variants={"bad": {"links": {"servo_1": {
        "joint": {"type": "revolute", "axis_reference": "fl_hip",
                  "lower": -1, "upper": 1}}}}})
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(VariantError, match="off the axis"):
        build(str(pkg), config_path=str(path), variant="bad")


def test_variant_named_without_ascii_keeps_off_the_normal_packages(
        pkg, tmp_path):
    """``t_モジュール`` sanitises to ``t``: built, its packages would
    overwrite the normal robot's ``t_description`` (#377)."""
    cfg = dict(CONFIG, variants={"モジュール": CONFIG["variants"]["servo"]})
    path = tmp_path / "ja.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True),
                    encoding="utf-8")
    build(str(pkg), config_path=str(path), ros_pkg=True, ros_version=2)
    desc = pkg.parent / "t_description" / "urdf" / "t_description.urdf"
    normal = desc.read_text()
    with pytest.raises(VariantError, match="no ASCII letter or digit"):
        build(str(pkg), config_path=str(path), variant="モジュール",
              ros_pkg=True, ros_version=2, mujoco=True)
    assert desc.read_text() == normal
    assert not (pkg.parent / "t_mjcf").exists()
    assert not (pkg / "urdf" / "t_モジュール.urdf").exists()


def test_variant_named_with_an_ampersand_builds(pkg):
    """A variant name is free text: its ``&`` and ``'`` are escaped in
    ``<robot name>``, and the packages take the sanitised name (#415)."""
    name = "servo & limb's"
    cfg = dict(CONFIG, variants={name: CONFIG["variants"]["servo"]})
    (pkg / "t.joints.yaml").write_text(yaml.safe_dump(cfg))
    build(str(pkg), config_path=str(pkg / "t.joints.yaml"), variant=name,
          ros_pkg=True, ros_version=2)
    assert _robot(pkg / "urdf" / f"t_{name}.urdf").get("name") == f"t_{name}"
    desc = pkg.parent / "t_servo___limb_s_description"
    assert _robot(desc / "urdf" / f"{desc.name}.urdf").get("name") \
        == desc.name


@pytest.mark.parametrize("name, shown", [
    ("servo <limbs>", "'<', '>'"),
    ('servo "x"', "'\"'"),
    ("servo: a|b?", "':', '?', '|'"),
])
def test_variant_name_a_file_name_cannot_hold_is_refused(pkg, name, shown):
    """Its URDF is ``urdf/t_<name>.urdf``: a name Windows cannot give a file
    is refused before anything is written, on every platform (#415)."""
    cfg = dict(CONFIG, variants={name: CONFIG["variants"]["servo"]})
    (pkg / "t.joints.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(VariantError, match=f"cannot hold {re.escape(shown)}, "
                       "since it names the file"):
        build(str(pkg), config_path=str(pkg / "t.joints.yaml"), variant=name)
    assert not (pkg / "urdf").exists()


@pytest.mark.parametrize("name, others, message", [
    ("_", [], "no ASCII letter or digit"),
    ("isaac", [], "which the normal robot 't' writes"),
    ("Servo", ["servo"], "like variant 'servo'"),
    ("a-b", ["a_b"], "like variant 'a_b'"),
    ("a/b", [], "cannot hold"),
    ("ab.", [], "cannot end with"),
])
def test_variant_package_names_must_stay_apart(name, others, message):
    from sw2robot.exporter.variant import variant_robot_name

    config = {"variants": {n: {} for n in [name, *others]}}
    with pytest.raises(VariantError, match=message):
        variant_robot_name("t", name, config)
    assert variant_robot_name("t", "servo", {"variants": {"servo": {}}}) \
        == "t_servo"


# ----------------------------------------------------------- gazebo sensors
def _sensor_setup():
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.variant import build_variant, expanded_model

    graph = make_coordinate_frame_graph()
    normal = build_model(graph, config=CONFIG)
    expanded = expanded_model(graph, CONFIG)
    model, plan = build_variant(graph, CONFIG, "servo", model=expanded)
    return normal, expanded, plan, model


def test_imu_on_a_folded_link_moves_onto_the_variant_link():
    import numpy as np

    from sw2robot.exporter.variant import (
        _pose_matrix,
        link_frames,
        variant_gz_sensors,
    )

    normal, expanded, plan, model = _sensor_setup()
    own = [0.0, 0.01, 0.0, 0.0, 0.3, 0.0]
    entries = [{"name": "horn_imu", "type": "imu", "link": "servo_1__horn_1",
                "pose": own},
               {"name": "plate_imu", "type": "imu", "link": "base_link"}]
    moved, kept = variant_gz_sensors(entries, normal, expanded, plan, model)
    assert kept == entries[1]
    assert (moved["name"], moved["link"]) == ("horn_imu", "servo_1")
    world = link_frames(normal)["servo_1__horn_1"] \
        @ _pose_matrix(own[:3], own[3:])
    np.testing.assert_allclose(
        plan.frames["servo_1"] @ _pose_matrix(moved["pose"][:3],
                                              moved["pose"][3:]),
        world, atol=1e-9)


def test_contact_sensor_without_a_collision_fails_by_name():
    from sw2robot.exporter.variant import variant_gz_sensors

    normal, expanded, plan, model = _sensor_setup()
    with pytest.raises(VariantError, match=r"'horn_contact'.*no collision"):
        variant_gz_sensors([{"name": "horn_contact", "type": "contact",
                             "link": "servo_1__horn_1"}],
                           normal, expanded, plan, model)


@pytest.mark.parametrize("entry, message", [
    ({"pose": [0, 0, 0]}, "pose must be"),
    ({"pose": ["a"] * 6}, "pose must be numbers"),
    ({"collisions": ["c"]}, "contact sensor only"),
    ({"type": "contact", "collisions": []}, "list of collision names"),
])
def test_sensor_placement_is_validated(entry, message):
    from sw2robot.exporter.ros_export import gz_sensors_from_config

    with pytest.raises(ValueError, match=message):
        gz_sensors_from_config([{"name": "s", "type": "imu", "link": "l",
                                 **entry}])


def test_contact_sensor_collisions_must_be_on_the_link():
    from skrobot.urdf.ros_config import GzSensor

    from sw2robot.exporter.ros_export import _gz_sensor_elements

    urdf = ('<robot name="r"><link name="a"><collision name="x">'
            '<geometry><box size="1 1 1"/></geometry></collision></link>'
            '</robot>')
    sensor = GzSensor(name="touch", type="contact", link="a")
    with pytest.raises(ValueError, match=r"'touch'.*none of them"):
        _gz_sensor_elements(urdf, [sensor],
                            {"touch": {"pose": None, "collisions": ["y"]}})
    gazebo = _gz_sensor_elements(
        urdf, [sensor], {"touch": {"pose": [1, 2, 3, 0, 0, 0],
                                   "collisions": ["x"]}})[0]
    assert gazebo.find("sensor/pose").text == "1 2 3 0 0 0"
    assert [c.text for c in gazebo.iter("collision")] == [
        "${prefix}a_fixed_joint_lump__x_collision"]


@pytest.mark.parametrize("prefix, expected", [
    ("", "a__b__x_collision_1"),
    ("r_", "r_a_fixed_joint_lump__a__b__x_collision_1"),
])
def test_contact_sensor_on_a_folded_part_uses_gazebos_name(prefix, expected):
    """SDFormat adds ``<link>_fixed_joint_lump__`` only to a collision name
    that does not start with the link's name, which a folded part's does."""
    from skrobot.urdf.ros_config import GzSensor

    from sw2robot.exporter.ros_export import _gz_sensor_elements

    urdf = ('<robot name="r"><link name="a"><collision name="y">'
            '<geometry><box size="1 1 1"/></geometry></collision></link>'
            '<link name="a__b"><collision name="a__b__x">'
            '<geometry><box size="1 1 1"/></geometry></collision></link>'
            '<joint name="j" type="fixed"><parent link="a"/>'
            '<child link="a__b"/></joint></robot>')
    sensor = GzSensor(name="touch", type="contact", link="a__b")
    gazebo = _gz_sensor_elements(
        urdf, [sensor], {"touch": {"pose": None,
                                   "collisions": ["a__b__x"]}})[0]
    (text,) = [c.text for c in gazebo.iter("collision")]
    assert text.startswith("${") and text.endswith("}")
    # what xacro does with the ${...} once the macro's prefix is known
    assert eval(text[2:-1], {"__builtins__": {}}, {"prefix": prefix}) \
        == expected


# ------------------------------------------------------- sensor frame links
def _with_sensors(tmp_path, sensors):
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump(dict(CONFIG, gazebo_sensors=sensors)))
    return str(path)


def _xacro_sensor(desc, name):
    stem = desc.name
    root = ET.parse(desc / "urdf" / f"{stem}.ros2_control.xacro").getroot()
    gazebo = next(g for g in root.iter("gazebo")
                  if g.find("sensor") is not None
                  and g.find("sensor").get("name") == name)
    return gazebo.get("reference").replace("${prefix}", ""), \
        gazebo.find("sensor")


def _parent(robot, link):
    return next(j.find("parent").get("link") for j in robot.findall("joint")
                if j.find("child").get("link") == link)


def test_sensor_on_a_cad_frame_link_stays_on_it_in_a_variant(pkg, tmp_path):
    config = _with_sensors(tmp_path, [
        {"name": "mount_imu", "type": "imu", "link": "servo_mount_frame"}])
    build(str(pkg), config_path=config, variant="servo", ros_pkg=True,
          ros_version=2)
    desc = pkg.parent / "t_servo_description"
    robot = _robot(desc / "urdf" / "t_servo_description.urdf")
    # the coordinate-system link is still its own link, under the variant link
    assert _parent(robot, "servo_mount_frame") == "servo_1"
    link, sensor = _xacro_sensor(desc, "mount_imu")
    assert link == "servo_mount_frame"
    assert sensor.find("pose") is None
    assert sensor.find("gz_frame_id").text == "${prefix}servo_mount_frame"


def test_rotated_sensor_frame_survives_every_package(pkg, tmp_path):
    config = _with_sensors(tmp_path, [
        {"name": "plate_imu", "type": "imu", "link": "base_link",
         "pose": [0.01, 0.0, 0.0, 0.0, 0.0, 1.0]},
        {"name": "plate_shift", "type": "imu", "link": "base_link",
         "pose": [0.0, 0.02, 0.0, 0.0, 0.0, 0.0]}])
    build(str(pkg), config_path=config, ros_pkg=True, ros_version=2,
          merge_fixed=True, mujoco=True)
    desc = pkg.parent / "t_description"
    robot = _robot(desc / "urdf" / "t_description.urdf")
    # a frame-only link, kept by --merge-fixed like the CAD frames
    assert _parent(robot, "plate_imu_frame") == "base_link"
    link, sensor = _xacro_sensor(desc, "plate_imu")
    assert (link, sensor.find("pose")) == ("plate_imu_frame", None)
    assert sensor.find("gz_frame_id").text == "${prefix}plate_imu_frame"
    # a translation only stays on the link, with its pose
    link, sensor = _xacro_sensor(desc, "plate_shift")
    assert link == "base_link"
    assert sensor.find("pose").text.split()[:3] == ["0", "0.02", "0"]
    assert sensor.find("gz_frame_id").text == "${prefix}base_link"
    mjcf = next((pkg.parent / "t_mjcf").rglob("*.xml")).read_text()
    assert "plate_imu_frame" in mjcf
    # and the working URDF the editor shows
    working = _robot(pkg / "urdf" / "t.urdf")
    assert _parent(working, "plate_imu_frame") == "base_link"


def test_sensor_frame_name_must_be_free(pkg, tmp_path):
    config = _with_sensors(tmp_path, [
        {"name": "servo_mount", "type": "imu", "link": "base_link",
         "pose": [0, 0, 0, 0.5, 0, 0]}])
    with pytest.raises(ValueError, match=r"'servo_mount_frame'.*rename"):
        build(str(pkg), config_path=config)
