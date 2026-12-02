"""``build(..., variant=NAME)`` and ``--variant``: the variant's own URDF and
packages, written beside the normal build without touching it."""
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
