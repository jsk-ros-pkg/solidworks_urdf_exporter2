"""A mimic whose master is a fixed joint is reported and dropped.

A fixed joint never moves, so a ``<mimic>`` of it would hold the follower
at ``offset``.  The editor refuses such a master (``core.set_mimic``) and a
variant drops a mimic of a joint it freezes (``variant.variant_model``);
the build now drops it too, with a warning naming both joints, instead of
writing it silently.
"""

import contextlib
import io
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "hook_robot"
ARM_2 = ("- parent: body_1\n  child: arm_2\n  type: revolute\n"
         "  lower: -3.14159\n  upper: 3.14159\n")


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    pkg = tmp_path_factory.mktemp("pkg") / "hook_robot"
    (pkg / "meshes").mkdir(parents=True)
    shutil.copy(EXAMPLE / "graph.json", pkg / "graph.json")
    for mesh in (EXAMPLE / "meshes").iterdir():
        shutil.copy(mesh, pkg / "meshes" / mesh.name)
    txt = (EXAMPLE / "hook_robot.joints.yaml").read_text(encoding="utf-8")
    assert txt.count(ARM_2) == 1
    assert "child: hook_1\n  type: fixed\n" in txt
    return pkg, txt


def _build(pkg, txt):
    from sw2robot.exporter.export import build

    yml = pkg / "edited.joints.yaml"
    yml.write_text(txt, encoding="utf-8")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        urdf = build(str(pkg), config_path=str(yml), check_geometry=False)
    robot = ET.parse(urdf).getroot()
    mimics = {j.get("name"): j.find("mimic").get("joint")
              for j in robot.findall("joint") if j.find("mimic") is not None}
    return mimics, out.getvalue()


def _follower(master):
    return ARM_2 + (f"  mimic:\n    joint: {master}\n"
                    "    multiplier: 1.0\n    offset: 0.2\n")


def test_a_mimic_of_a_fixed_joint_is_dropped_and_named(pkg):
    pkg, txt = pkg
    mimics, log = _build(pkg, txt.replace(ARM_2, _follower("body_1__hook_1")))
    assert "body_1__arm_2" not in mimics
    warned = [line for line in log.splitlines() if "WARN" in line
              and "body_1__arm_2" in line and "body_1__hook_1" in line]
    assert warned, log


def test_a_mimic_of_a_moving_joint_stays(pkg):
    pkg, txt = pkg
    mimics, log = _build(pkg, txt.replace(ARM_2, _follower("body_1__arm_1")))
    assert mimics.get("body_1__arm_2") == "body_1__arm_1"
    assert "never moves" not in log
