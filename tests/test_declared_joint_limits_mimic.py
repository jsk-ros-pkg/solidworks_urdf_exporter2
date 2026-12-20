"""A declared joint's effort/velocity and mimic reach the URDF in one build.

GraphBuilder declares them with the joint, graph.json stores them in metres,
and a build without ``--config`` writes ``<limit effort= velocity=>`` and
``<mimic>``.  The joints.yaml template the build writes keeps a declared
joint's name and values, so a rebuild from that file makes the same joints;
a row of it that sets a value wins over the declared one.
"""
import json
import os
import re
import xml.etree.ElementTree as ET

import numpy as np
import pydantic
import pytest
import trimesh

from sw2robot.exporter.export import build
from sw2robot.exporter.graph_builder import GraphBuilder
from sw2robot.exporter.state import GraphState


def _pose(xyz):
    T = np.eye(4)
    T[:3, 3] = xyz
    return T


def _hand(unit="m", s=1.0, mimics=True):
    """base, a hinged arm and a finger sliding on it, plus a second arm and
    finger that follow the first pair.  Lengths are scaled by ``s``."""
    g = GraphBuilder("hand", unit=unit, cad="trimesh")
    box = trimesh.creation.box(extents=[0.04 * s, 0.02 * s, 0.02 * s])
    g.add_part("base", box, fixed=True, density=1000)
    g.add_part("arm", box, pose=_pose([0, 0.05 * s, 0]), density=1000)
    g.add_part("arm2", box, pose=_pose([0, -0.05 * s, 0]), density=1000)
    g.add_part("finger", box, pose=_pose([0.05 * s, 0.05 * s, 0]),
               density=1000)
    g.add_part("finger2", box, pose=_pose([0.05 * s, -0.05 * s, 0]),
               density=1000)
    g.add_joint("base", "arm", "revolute", axis_dir=[0, 0, 1],
                lower=-1.0, upper=1.0, name="arm_joint",
                effort=2.5, velocity=4.0)
    g.add_joint("arm", "finger", "prismatic", axis_dir=[1, 0, 0],
                lower=0.0, upper=0.02 * s, name="finger_joint",
                effort=30.0, velocity=0.1 * s)
    if mimics:
        g.add_joint("base", "arm2", "revolute", axis_dir=[0, 0, 1],
                    lower=-1.0, upper=1.0, name="arm2_joint",
                    mimic={"joint": "arm_joint", "multiplier": -1.0,
                               "offset": 0.25})
        # a slide following a slide: the multiplier is unit-free, the
        # offset a length
        g.add_joint("arm2", "finger2", "prismatic", axis_dir=[1, 0, 0],
                    lower=0.0, upper=0.02 * s,
                    mimic={"joint": "finger_joint", "multiplier": 0.5,
                               "offset": 0.004 * s})
    else:
        g.add_joint("base", "arm2", "revolute", axis_dir=[0, 0, 1],
                    lower=-1.0, upper=1.0, name="arm2_joint")
        g.add_joint("arm2", "finger2", "prismatic", axis_dir=[1, 0, 0],
                    lower=0.0, upper=0.02 * s)
    return g


def _joints(urdf):
    return {j.get("name"): j for j in ET.parse(urdf).getroot().iter("joint")}


def _limit(joint):
    lim = joint.find("limit")
    return float(lim.get("effort")), float(lim.get("velocity"))


def _mimic(joint):
    m = joint.find("mimic")
    if m is None:
        return None
    return (m.get("joint"), float(m.get("multiplier")),
            float(m.get("offset")))


@pytest.mark.parametrize("unit, s", [("m", 1.0), ("mm", 1000.0)])
def test_one_build_writes_limits_and_mimics(tmp_path, unit, s):
    pkg = _hand(unit, s).write(str(tmp_path))
    joints = _joints(build(pkg, check_geometry=False))
    assert _limit(joints["arm_joint"]) == pytest.approx((2.5, 4.0))
    # a prismatic velocity is converted to m/s, its effort (N) is not
    assert _limit(joints["finger_joint"]) == pytest.approx((30.0, 0.1))
    name, mult, off = _mimic(joints["arm2_joint"])
    assert (name, mult, off) == ("arm_joint", pytest.approx(-1.0),
                                 pytest.approx(0.25))
    follower = next(n for n in joints if n.endswith("finger2"))
    name, mult, off = _mimic(joints[follower])
    assert name == "finger_joint"
    assert mult == pytest.approx(0.5)
    assert off == pytest.approx(0.004)          # metres, whatever the unit
    assert _mimic(joints["arm_joint"]) is None


def test_slide_following_a_hinge_converts_its_multiplier(tmp_path):
    g = GraphBuilder("cam", unit="mm", cad="trimesh")
    box = trimesh.creation.box(extents=[40, 20, 20])
    g.add_part("base", box, fixed=True, density=1000)
    g.add_part("arm", box, pose=_pose([0, 50, 0]), density=1000)
    g.add_part("finger", box, pose=_pose([0, -50, 0]), density=1000)
    g.add_joint("base", "arm", "revolute", axis_dir=[0, 0, 1], lower=-1,
                upper=1, name="arm_joint")
    # 10 mm of travel per radian, 2 mm offset
    g.add_joint("base", "finger", "prismatic", axis_dir=[1, 0, 0], lower=0,
                upper=20, name="finger_joint",
                mimic={"joint": "arm_joint", "multiplier": 10.0, "offset": 2.0})
    pkg = g.write(str(tmp_path))
    graph = GraphState.load(os.path.join(pkg, "graph.json"))
    m = next(j.mimic for j in graph.joints if j.name == "finger_joint")
    assert (m.multiplier, m.offset) == pytest.approx((0.01, 0.002))
    joints = _joints(build(pkg, check_geometry=False))
    assert _mimic(joints["finger_joint"]) == (
        "arm_joint", pytest.approx(0.01), pytest.approx(0.002))


def test_bad_declarations_are_refused(tmp_path):
    g = _hand(mimics=False)
    g.add_part("tip", trimesh.creation.box(extents=[0.01] * 3),
               pose=_pose([0.1, 0, 0]))
    g.add_joint("base", "tip", "revolute", axis_dir=[0, 0, 1],
                name="tip_joint", mimic={"joint": "no_such_joint"})
    with pytest.raises(ValueError, match="'no_such_joint', which names no "
                                         "declared joint"):
        g.write(str(tmp_path))

    g = GraphBuilder("r")
    box = trimesh.creation.box(extents=[0.01] * 3)
    for part in ("base", "arm", "finger"):
        g.add_part(part, box, fixed=part == "base")
    with pytest.raises(pydantic.ValidationError, match="greater than 0"):
        g.add_joint("base", "arm", "revolute", axis_dir=[0, 0, 1], effort=0)
    with pytest.raises(pydantic.ValidationError, match="greater than 0"):
        g.add_joint("base", "arm", "revolute", axis_dir=[0, 0, 1],
                    velocity=-1.0)
    with pytest.raises(ValueError, match="fixed joint has no mimic"):
        g.add_joint("base", "arm", "fixed", mimic={"joint": "x"})
    with pytest.raises(ValueError, match="mimics itself"):
        g.add_joint("base", "arm", "revolute", axis_dir=[0, 0, 1], name="a",
                    mimic={"joint": "a"})
    with pytest.raises(pydantic.ValidationError, match="extra"):
        g.add_joint("base", "arm", "revolute", axis_dir=[0, 0, 1],
                    mimic={"joint": "a", "ratio": 2.0})
    g.add_joint("base", "arm", "revolute", axis_dir=[0, 0, 1], name="a",
                mimic={"joint": "b"})
    g.add_joint("arm", "finger", "revolute", axis_dir=[0, 0, 1], name="b",
                mimic={"joint": "a"})
    with pytest.raises(ValueError, match="cycle"):
        g.write(str(tmp_path))


def test_graph_without_the_fields_loads_and_builds_the_same(tmp_path):
    pkg = _hand(mimics=False).write(str(tmp_path / "new"))
    path = os.path.join(pkg, "graph.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for j in data["joints"]:
        for k in ("effort", "velocity", "mimic"):
            j.pop(k, None)
    old_pkg = str(tmp_path / "old" / "hand")
    os.makedirs(old_pkg)
    os.symlink(os.path.join(pkg, "meshes"), os.path.join(old_pkg, "meshes"))
    with open(os.path.join(old_pkg, "graph.json"), "w",
              encoding="utf-8") as f:
        json.dump(data, f)
    graph = GraphState.load(os.path.join(old_pkg, "graph.json"))
    assert all(j.effort is None and j.velocity is None and j.mimic is None
               for j in graph.joints)

    def without_declared(urdf):
        # the declared effort/velocity are the one intended difference
        text = open(urdf, encoding="utf-8").read()
        return re.sub(r'effort="[^"]*" |velocity="[^"]*"', "", text)

    new_urdf = build(pkg, check_geometry=False)
    old_urdf = build(old_pkg, check_geometry=False)
    assert without_declared(old_urdf) == without_declared(new_urdf)
    # with nothing declared the build's defaults stand
    assert _limit(_joints(old_urdf)["arm_joint"]) == pytest.approx((10, 3.14))


def test_rebuild_from_template_keeps_declared_values_and_a_row_wins(
        tmp_path):
    pkg = _hand().write(str(tmp_path))
    first = _joints(build(pkg, check_geometry=False))
    tmpl = os.path.join(pkg, "hand.joints.yaml")
    with open(tmpl, encoding="utf-8") as f:
        text = f.read()
    again = _joints(build(pkg, config_path=tmpl, check_geometry=False))
    for name in ("arm_joint", "finger_joint", "arm2_joint"):
        assert _limit(again[name]) == pytest.approx(_limit(first[name]))
        assert _mimic(again[name]) == _mimic(first[name])

    # a row's effort, velocity and mimic win over the declared ones ...
    rows = text.replace("    effort:   2.5\n    velocity: 4\n",
                        "    effort:   7\n    velocity: 1.5\n", 1)
    rows = rows.replace("      joint: arm_joint\n      multiplier: -1\n",
                        "      joint: arm_joint\n      multiplier: 2\n", 1)
    # ... and fill nothing a row leaves out: the declared values stand
    rows = rows.replace("    effort:   30\n    velocity: 0.1\n", "", 1)
    rows = rows.replace("    mimic:\n      joint: finger_joint\n"
                        "      multiplier: 0.5\n      offset: 0.004\n", "", 1)
    table = rows[rows.index("\njoints:"):]
    assert table.count("effort:") == 1 and table.count("mimic:") == 1
    cfg = str(tmp_path / "edited.joints.yaml")
    with open(cfg, "w", encoding="utf-8") as f:
        f.write(rows)
    joints = _joints(build(pkg, config_path=cfg, check_geometry=False))
    assert _limit(joints["arm_joint"]) == pytest.approx((7.0, 1.5))
    assert _mimic(joints["arm2_joint"]) == ("arm_joint", 2.0, 0.25)
    assert _limit(joints["finger_joint"]) == pytest.approx((30.0, 0.1))
    follower = next(n for n in joints if n.endswith("finger2"))
    assert _mimic(joints[follower]) == ("finger_joint", 0.5, 0.004)


def test_unset_fields_are_not_written(tmp_path):
    """An sw2robot from before these fields refuses unknown joint keys, so a
    graph that does not use them must not carry them, not even as null."""
    keys = ("effort", "velocity", "mimic")
    pkg = _hand(mimics=False).write(str(tmp_path / "plain"))
    with open(os.path.join(pkg, "graph.json"), encoding="utf-8") as f:
        joints = json.load(f)["joints"]
    unused = [j for j in joints if j["name"] in ("arm2_joint", None)]
    assert len(unused) == 2
    assert not any(k in j for j in unused for k in keys)
    used = next(j for j in joints if j["name"] == "arm_joint")
    assert (used["effort"], used["velocity"]) == (2.5, 4.0)
    assert "mimic" not in used

    g = GraphBuilder("plain", cad="trimesh")
    box = trimesh.creation.box(extents=[0.01] * 3)
    g.add_part("base", box, fixed=True)
    g.add_part("arm", box, pose=_pose([0.02, 0, 0]))
    g.add_joint("base", "arm", "revolute", axis_dir=[0, 0, 1], name="a")
    pkg = g.write(str(tmp_path / "bare"))
    with open(os.path.join(pkg, "graph.json"), encoding="utf-8") as f:
        (joint,) = json.load(f)["joints"]
    assert not any(k in joint for k in keys)
    # what such a file holds is the key set the class had before them
    assert set(joint) == {"parent", "child", "type", "axis_point", "axis_dir",
                          "lower", "upper", "name", "source", "source_type"}
