"""The jefy example: its modules variant against the fully expanded robot."""
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "jefy"
MODULES = ["leg_left_krs_1", "leg_left_krs_2", "leg_right_krs_1", "leg_right_krs_2"]


@pytest.fixture(scope="module")
def urdfs(tmp_path_factory):
    pytest.importorskip("skrobot")
    from sw2robot.exporter.export import build

    pkg = tmp_path_factory.mktemp("jefy") / "jefy"
    shutil.copytree(EXAMPLE, pkg, ignore=shutil.ignore_patterns("cad"))
    config = str(pkg / "jefy.joints.yaml")
    build(str(pkg), config_path=config, check_geometry=False)
    build(str(pkg), config_path=config, check_geometry=False, variant="modules")
    return (ET.parse(pkg / "urdf" / "jefy.urdf").getroot(),
            ET.parse(pkg / "urdf" / "jefy_modules.urdf").getroot())


def _moving(root):
    return [j for j in root.findall("joint") if j.get("type") != "fixed"]


def test_modules_variant_keeps_the_servo_joints(urdfs):
    normal, modules = urdfs
    assert len(modules.findall("link")) == 22
    assert sorted(j.get("name") for j in _moving(modules)) == \
        sorted(j.get("name") for j in _moving(normal))
    assert sorted(j.find("child").get("link") for j in _moving(modules)) == MODULES


def test_modules_variant_keeps_mass_and_motion(urdfs):
    from skrobot.assembly.module_assembly import RobotAssembly

    normal, modules = urdfs

    def total(root):
        return sum(float(m.get("value")) for m in root.iter("mass"))

    assert total(modules) == pytest.approx(total(normal), rel=1e-6)
    servos = [j.get("name") for j in _moving(modules)]
    child_in_normal = {j.get("name"): j.find("child").get("link")
                       for j in _moving(normal)}
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = {s: rng.uniform(-1.0, 1.0) for s in servos}
        tv = RobotAssembly._link_transforms(modules, q)
        tn = RobotAssembly._link_transforms(normal, q)
        for joint in _moving(modules):
            leg = joint.find("child").get("link")
            horn = child_in_normal[joint.get("name")]
            # the leg turns exactly as the servo horn it is screwed onto
            np.testing.assert_allclose(
                tv[leg][:3, :3], tn[horn][:3, :3], atol=1e-8)
