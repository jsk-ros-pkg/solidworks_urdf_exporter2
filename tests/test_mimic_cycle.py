"""A mimic on a cycle of mimic masters is reported and dropped.

A joint that mimics itself, or two joints that mimic each other, leave no
joint that moves on its own to follow.  The editor refuses a joint that
mimics itself (``core.set_mimic``); the build now drops every mimic on such
a cycle, with a warning naming the joints, instead of writing it silently.
A chain of mimics that ends in a free joint is kept.
"""

import contextlib
import io
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "hook_robot"
ARM_1 = ("- parent: body_1\n  child: arm_1\n  type: revolute\n"
         "  lower: -3.14159\n  upper: 3.14159\n")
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
    assert txt.count(ARM_1) == 1 and txt.count(ARM_2) == 1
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


def _mimic(row, master):
    return row + (f"  mimic:\n    joint: {master}\n"
                  "    multiplier: 1.0\n    offset: 0.0\n")


def _warned(log, *names):
    return [line for line in log.splitlines()
            if "WARN" in line and "cycle" in line
            and all(n in line for n in names)]


def test_a_joint_mimicking_itself_is_dropped_and_named(pkg):
    pkg, txt = pkg
    mimics, log = _build(pkg, txt.replace(
        ARM_2, _mimic(ARM_2, "body_1__arm_2")))
    assert "body_1__arm_2" not in mimics
    assert _warned(log, "body_1__arm_2"), log


def test_two_joints_mimicking_each_other_are_dropped_and_named(pkg):
    pkg, txt = pkg
    txt = txt.replace(ARM_1, _mimic(ARM_1, "body_1__arm_2"))
    txt = txt.replace(ARM_2, _mimic(ARM_2, "body_1__arm_1"))
    mimics, log = _build(pkg, txt)
    assert not {"body_1__arm_1", "body_1__arm_2"} & set(mimics)
    assert _warned(log, "body_1__arm_1", "body_1__arm_2"), log


def test_a_mimic_of_a_free_joint_stays(pkg):
    pkg, txt = pkg
    mimics, log = _build(pkg, txt.replace(
        ARM_2, _mimic(ARM_2, "body_1__arm_1")))
    assert mimics.get("body_1__arm_2") == "body_1__arm_1"
    assert "cycle" not in log
