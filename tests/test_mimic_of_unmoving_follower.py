"""A follower that is not one scalar coordinate follows nothing.

A joint coupled to another one (``mimic:``) and later made fixed, planar
or floating kept its ``mimic``: the URDF wrote a ``<mimic>`` on a fixed
joint, and the MuJoCo package an equality naming a joint it does not make,
which MuJoCo refuses.  The build now drops such a mimic with a note, while
the joint config keeps it, so the joint made movable again follows again.
"""
import contextlib
import io
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml
from test_loop_mimic import _comp, _graph, _hinge_z

from sw2robot.exporter import jointcfg
from sw2robot.exporter.model import build_model
from sw2robot.exporter.urdf_writer import write_urdf

MIMIC = {"joint": "base__arm", "multiplier": 0.5, "offset": 0.2}


def _assembly():
    base = _comp("base", fixed=True)
    arm, plate = _comp("arm", (0, 1, 0)), _comp("plate", (0, 2, 0))
    return _graph([base, arm, plate],
                  [_hinge_z("base", "arm", (0, 1, 0)),
                   _hinge_z("arm", "plate", (0, 2, 0))], ground=["base"])


def _config(graph, tmp_path, jtype, **extra):
    path = tmp_path / "joints.yaml"
    jointcfg.write_template(build_model(graph, base_hint="base"), str(path))
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for row in cfg["joints"]:
        if row["child"] == "plate":
            row["type"] = jtype
            row["mimic"] = dict(MIMIC)
            for k in ("lower", "upper"):
                row.pop(k, None)
    cfg.update(extra)
    return cfg


def _build(graph, cfg):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        model = build_model(graph, config=cfg)
    return model, out.getvalue()


@pytest.mark.parametrize("jtype", ["fixed", "planar", "floating"])
def test_an_unmoving_follower_has_no_mimic(tmp_path, jtype):
    graph = _assembly()
    cfg = _config(graph, tmp_path, jtype)
    model, log = _build(graph, cfg)
    plate = next(j for j in model.joints if j.child == "plate")
    assert plate.jtype == jtype
    assert not plate.mimic
    notes = [ln for ln in log.splitlines()
             if plate.name in ln and "is itself a" in ln]
    assert len(notes) == 1, log
    # the config keeps the coupling
    row = next(r for r in cfg["joints"] if r["child"] == "plate")
    assert row["mimic"] == MIMIC
    urdf = tmp_path / "t.urdf"
    write_urdf(model, str(urdf))
    assert ET.parse(urdf).getroot().find("joint/mimic") is None


def test_the_follower_made_movable_again_follows_again(tmp_path):
    graph = _assembly()
    cfg = _config(graph, tmp_path, "continuous")
    model, log = _build(graph, cfg)
    plate = next(j for j in model.joints if j.child == "plate")
    assert plate.mimic["joint"] == "base__arm"
    assert "is itself a" not in log


def test_a_mirrored_fixed_follower_has_no_mimic(tmp_path):
    graph = _assembly()
    cfg = _config(graph, tmp_path, "fixed", mirror_limbs=[
        {"root": "arm", "plane": "yz", "prefix": "left_"}])
    model, _log = _build(graph, cfg)
    plates = [j for j in model.joints if j.child.endswith("plate")]
    assert len(plates) == 2
    assert all(not j.mimic for j in plates)


ARM = Path(__file__).resolve().parent / "fixtures" / "ros_examples" / "3_DOF_ARM"
ARM_CONFIG = """\
base: base_link
joints:
  - {parent: base_link, child: prox_link, type: continuous, name: prox_joint}
  - {parent: prox_link, child: dist_Link, type: fixed, name: dist_joint, \
mimic: {joint: prox_joint, multiplier: 0.5, offset: 0.2}}
  - {parent: dist_Link, child: effector_link, type: continuous, \
name: effector_joint}
frame_only: [prox_link]
"""


def test_the_mujoco_equality_names_only_its_joints(tmp_path):
    from sw2robot.exporter.export import build

    pkg = tmp_path / "3_DOF_ARM"
    shutil.copytree(ARM, pkg, ignore=shutil.ignore_patterns(
        "addin.urdf", "*.joints.yaml"))
    cfg = tmp_path / "c.yaml"
    cfg.write_text(ARM_CONFIG, encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        urdf = build(str(pkg), config_path=str(cfg), mujoco=True,
                     mujoco_pkg_name="m")
    robot = ET.parse(urdf).getroot()
    dist = robot.find("joint[@name='dist_joint']")
    assert dist.get("type") == "fixed" and dist.find("mimic") is None
    (mjcf,) = (tmp_path / "m" / "mjcf").glob("*.xml")
    root = ET.parse(mjcf).getroot()
    joints = {j.get("name") for j in root.find("worldbody").iter("joint")}
    for eq in root.iter("equality"):
        for c in eq:
            for key in ("joint1", "joint2"):
                if c.get(key):
                    assert c.get(key) in joints, ET.tostring(c)


PLAIN_URDF = """<?xml version="1.0"?>
<robot name="toy">
  <link name="base"/><link name="arm"/><link name="plate"/><link name="tip"/>
  <joint name="j1" type="continuous">
    <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
  </joint>
  <joint name="j2" type="continuous">
    <parent link="arm"/><child link="plate"/><axis xyz="0 0 1"/>
    <mimic joint="j1" multiplier="0.7" offset="0"/>
  </joint>
  <joint name="j3" type="continuous">
    <parent link="plate"/><child link="tip"/><axis xyz="0 0 1"/>
  </joint>
</robot>
"""


def _mimics(txt):
    root = ET.fromstring(txt.encode("utf-8"))
    return {j.get("name"): j.find("mimic").get("joint")
            for j in root.findall("joint") if j.find("mimic") is not None}


@pytest.mark.parametrize("jtype", ["fixed", "planar", "floating"])
def test_plain_urdf_follower_made_unmoving_has_no_mimic(tmp_path, jtype):
    from sw2robot.editor import core

    urdf = tmp_path / "toy.urdf"
    urdf.write_text(PLAIN_URDF, encoding="utf-8", newline="\n")
    state = core.load_module(str(urdf))
    before = core.build_urdf(state, sanitize=False)
    assert _mimics(before) == {"j2": "j1"}
    # the file's own mimic and one set by an edit
    core.set_mimic(state, "j3", "j1", 0.5, 0.1)
    with_edit = core.build_urdf(state, sanitize=False)
    for joint in ("j2", "j3"):
        core.set_joint_type(state, joint, jtype)
    assert _mimics(core.build_urdf(state, sanitize=False)) == {}
    for joint in ("j2", "j3"):
        core.set_joint_type(state, joint, "continuous")
    assert core.build_urdf(state, sanitize=False) == with_edit
    core.clear_mimic(state, "j3")
    state.edits.pop("j3", None)
    assert core.build_urdf(state, sanitize=False) == before
