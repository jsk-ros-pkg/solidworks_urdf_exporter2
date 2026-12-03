"""The hook_robot example: its hook's capsule chain survives URDF and MJCF."""
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "hook_robot"
HOOK = "hook_1"
CAPSULES = 12


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    pytest.importorskip("skrobot")
    from sw2robot.exporter.export import build

    pkg = tmp_path_factory.mktemp("hook_robot") / "hook_robot"
    shutil.copytree(EXAMPLE, pkg, ignore=shutil.ignore_patterns("cad", "rl"))
    build(str(pkg), config_path=str(pkg / "hook_robot.joints.yaml"),
          check_geometry=False)
    return pkg


def test_hook_collision_is_the_capsule_chain(package):
    root = ET.parse(package / "urdf" / "hook_robot.urdf").getroot()
    hook = next(el for el in root.findall("link") if el.get("name") == HOOK)
    names = {c.get("name") for c in hook.findall("collision")}
    # URDF has no capsule: a cylinder and two spheres per capsule, all
    # carrying its name; no mesh left
    assert names == {f"fit_capsule_{i}" for i in range(CAPSULES)}
    assert all(c.find("geometry/mesh") is None
               for c in hook.findall("collision"))


def test_mjcf_has_native_capsules(package, tmp_path):
    pytest.importorskip("mujoco")
    from sw2robot.exporter.mjcf_export import write_mjcf_package

    out = write_mjcf_package(str(package), "hook_robot", str(tmp_path))
    root = ET.parse(Path(out) / "mjcf" / "hook_robot.xml").getroot()
    capsules = [g for g in root.iter("geom") if g.get("type") == "capsule"]
    assert len(capsules) == CAPSULES
