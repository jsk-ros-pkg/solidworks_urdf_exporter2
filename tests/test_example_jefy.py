"""The jefy example builds into its 4-servo robot without SolidWorks."""
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "jefy"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    pytest.importorskip("skrobot")
    from sw2robot.exporter.export import build

    pkg = tmp_path_factory.mktemp("jefy") / "jefy"
    shutil.copytree(EXAMPLE, pkg, ignore=shutil.ignore_patterns("cad"))
    build(str(pkg), config_path=str(pkg / "jefy.joints.yaml"),
          check_geometry=False, ros_pkg=True, ros_version=2)
    return pkg


def test_the_four_hip_servos_are_the_only_moving_joints(built):
    robot = ET.parse(built / "urdf" / "jefy.urdf").getroot()
    assert len(robot.findall("link")) == 70
    moving = [j for j in robot.findall("joint") if j.get("type") != "fixed"]
    assert len(moving) == 4
    assert all(j.get("type") == "revolute" for j in moving)
    # one servo of the body sub-assembly per leg
    assert sorted(j.get("name").split("__")[1] for j in moving) == \
        ["KRS3300_1", "KRS3300_2", "KRS3300_3", "KRS3300_4"]


def test_every_link_has_mass_and_the_ros2_package_is_written(built):
    robot = ET.parse(built / "urdf" / "jefy.urdf").getroot()
    masses = [float(m.get("value")) for m in robot.iter("mass")]
    assert masses and all(m > 0 for m in masses)
    desc = built.parent / "jefy_description"
    assert (desc / "urdf" / "jefy_description.urdf").is_file()
    assert (desc / "launch" / "gz_sim.launch.py").is_file()
