"""An effort or velocity of 0 read from a file states nothing.

The SW2URDF add-in writes 0 for a field left blank, and older builds copied
that 0 into the joints.yaml they wrote.  A 0 in the add-in's configuration,
a joints.yaml row or a variant's ``joint:`` is taken as not stated, so the
URDF (and from it ros2_control and the MJCF) gets what the joint has without
it: a source's value, else the default.  The build names these joints in one
log line, with where each 0 was read.  A 0 somebody types in the editor is
refused, as a joint declared in code refuses it; negative and non-finite
numbers stay refused everywhere.
"""
import contextlib
import io
import json
import os
import re
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import test_editor_name_invariants_generated as rigmod
import trimesh
import yaml
from test_config_invariants import _post, _serve
from test_expand import make_coordinate_frame_graph

from sw2robot.exporter.export import build
from sw2robot.exporter.graph_builder import GraphBuilder
from sw2robot.exporter.jointcfg import (
    ConfigError,
    blank_limits,
    blank_limits_note,
    check_row_values,
    over_source,
    stated_limit_problem,
)
from sw2robot.exporter.urdf_writer import DEFAULT_EFFORT, DEFAULT_VELOCITY
from sw2robot.exporter.variant import VariantError, parse_variant

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "ros_examples")
LINE = "effort/velocity 0 states no actuator limit"


def test_a_zero_in_a_file_states_nothing():
    assert blank_limits({"effort": 0, "velocity": 0.0}) == ("effort",
                                                            "velocity")
    assert blank_limits({"effort": 2, "velocity": None}) == ()
    # a source's 0
    values, stated = over_source({"effort": None, "velocity": None,
                                  "mimic": None},
                                 {"effort": 0, "velocity": 3})
    assert values["effort"] is None and values["velocity"] == 3
    assert stated == ("velocity",)
    # a row's 0: the source's value, else none
    values, _ = over_source({"effort": 0, "velocity": 0, "mimic": None},
                            {"effort": 2.5, "velocity": None})
    assert values["effort"] == 2.5 and values["velocity"] is None


def test_the_log_line_names_each_joint_once_with_its_files():
    line = blank_limits_note([
        ("arm", ("effort", "velocity"), "row"),
        ("arm", ("effort", "velocity"), "source"),
        ("plate", ("velocity",), "row"), ("plate", ("effort",), "source"),
        ("base", ("effort",), "variant")])
    assert line.startswith(LINE)
    assert line.endswith(
        ": arm (effort/velocity in joints.yaml and the SW2URDF add-in), "
        "plate (velocity in joints.yaml; effort in the SW2URDF add-in), "
        "base (effort in a variant)")
    assert blank_limits_note([]) is None


def test_a_typed_zero_is_refused():
    from sw2robot.editor.server import routes_joints
    from sw2robot.editor.server.edit_front import Answer

    assert "effort 0" in stated_limit_problem(effort=0)
    assert "velocity 0" in stated_limit_problem(velocity=0.0)
    assert stated_limit_problem(effort=2, velocity=3) is None
    with pytest.raises(Answer) as e:
        routes_joints._physics_before(None, {"physics": [
            {"child": "arm", "effort": 0}]})
    assert e.value.status == 400
    assert "arm: effort 0" in e.value.payload["error"]


def test_a_rows_zero_passes_and_a_negative_or_infinite_one_does_not():
    check_row_values([{"parent": "base", "child": "arm", "type": "revolute",
                       "effort": 0, "velocity": 0}])
    with pytest.raises(ConfigError, match=r"arm.*effort -1 is negative"):
        check_row_values([{"parent": "base", "child": "arm",
                           "type": "revolute", "effort": -1}])
    with pytest.raises(ConfigError, match=r"arm.*velocity must be a finite"):
        check_row_values([{"parent": "base", "child": "arm",
                           "type": "revolute", "velocity": float("inf")}])


def _addin_with_zero_limits(tmp_path):
    """The add-in example with every blank effort/velocity written as 0."""
    pkg = tmp_path / "arm"
    shutil.copytree(os.path.join(FIXTURES, "3_DOF_ARM"), pkg)
    path = pkg / "graph.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    graph["sw2urdf_config_xml"] = re.sub(
        r"(<AttributeType>(?:effort|velocity)</AttributeType>"
        r"<IsRequired>\w+</IsRequired>)<Value i:nil=\"true\"/>",
        r"\1<Value>0</Value>", graph["sw2urdf_config_xml"])
    path.write_text(json.dumps(graph), encoding="utf-8", newline="\n")
    return pkg


def _built(pkg, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        urdf = build(str(pkg), check_geometry=False, **kw)
    return urdf, out.getvalue()


def _note_lines(log):
    return [line for line in log.splitlines() if LINE in line]


def test_addin_zero_limits_get_the_default(tmp_path):
    pkg = _addin_with_zero_limits(tmp_path)
    urdf, log = _built(pkg)
    movable = [j for j in ET.parse(urdf).getroot().iter("joint")
               if j.get("type") != "fixed"]
    assert movable
    for joint in movable:
        # a continuous joint with nothing stated carries no <limit>; one
        # that does carries the defaults
        limit = joint.find("limit")
        if limit is not None:
            assert float(limit.get("effort")) == DEFAULT_EFFORT
            assert float(limit.get("velocity")) == DEFAULT_VELOCITY
    (line,) = _note_lines(log)
    assert "in the SW2URDF add-in" in line
    # the row the build writes does not carry the 0 back
    (yml,) = list(pkg.glob("*.joints.yaml"))
    assert not re.search(r"^\s+(effort|velocity):\s+0\s*$",
                         yml.read_text(encoding="utf-8"), re.M)
    # as revolute joints each gets a <limit>: with the defaults, not 0
    text = re.sub(r"type:(\s+)continuous", r"type:\1revolute",
                  yml.read_text(encoding="utf-8"))
    yml.write_text(text, encoding="utf-8", newline="\n")
    urdf, _ = _built(pkg, config_path=str(yml))
    limits = [j.find("limit") for j in ET.parse(urdf).getroot().iter("joint")
              if j.get("type") == "revolute"]
    assert limits and all(
        float(lim.get("effort")) == DEFAULT_EFFORT
        and float(lim.get("velocity")) == DEFAULT_VELOCITY for lim in limits)


def _with_zero_rows(yml, children):
    """Give the rows into ``children`` ``effort: 0`` and ``velocity: 0``,
    as an older build wrote the add-in's blank fields into joints.yaml."""
    text = yml.read_text(encoding="utf-8")
    for child in children:
        text, n = re.subn(rf"(\n  child: {child}\n  type: \w+\n)",
                          r"\1  effort: 0\n  velocity: 0\n", text)
        assert n == 1, child
    yml.write_text(text, encoding="utf-8", newline="\n")


def _rig_with_zero_rows(tmp_path):
    pkg = rigmod._package(tmp_path, {})
    yml = pkg / f"{rigmod.ROBOT}.joints.yaml"
    _with_zero_rows(yml, ["arm_1"])
    return pkg, yml


def _joint_to(urdf, child):
    return next(j for j in ET.parse(urdf).getroot().iter("joint")
                if j.find("child").get("link") == child)


def test_an_older_joints_yaml_with_zeros_builds(tmp_path):
    pkg, yml = _rig_with_zero_rows(tmp_path)
    urdf, log = _built(pkg, config_path=str(yml))
    lim = _joint_to(urdf, "arm_1").find("limit")
    assert float(lim.get("effort")) == DEFAULT_EFFORT
    assert float(lim.get("velocity")) == DEFAULT_VELOCITY
    (line,) = _note_lines(log)
    assert re.search(r"arm_1 \(effort/velocity in joints\.yaml\)", line)
    assert "leg_1" not in line


def _pose(xyz):
    T = np.eye(4)
    T[:3, 3] = xyz
    return T


def test_a_rows_zero_takes_a_declared_joints_value(tmp_path):
    g = GraphBuilder("rig", unit="m", cad="trimesh")
    box = trimesh.creation.box(extents=[0.04, 0.02, 0.02])
    g.add_part("base", box, fixed=True, density=1000)
    g.add_part("arm", box, pose=_pose([0, 0.05, 0]), density=1000)
    g.add_joint("base", "arm", "revolute", axis_dir=[0, 0, 1],
                lower=-1.0, upper=1.0, name="shoulder",
                effort=2.5, velocity=4.0)
    pkg = g.write(str(tmp_path))
    urdf, _ = _built(pkg)
    (yml,) = [os.path.join(pkg, f) for f in os.listdir(pkg)
              if f.endswith(".joints.yaml")]
    with open(yml, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    (row,) = [r for r in cfg["joints"] if r.get("type") == "revolute"]
    row["effort"] = row["velocity"] = 0
    with open(yml, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    urdf, log = _built(pkg, config_path=yml)
    lim = _joint_to(urdf, "arm").find("limit")
    assert (float(lim.get("effort")), float(lim.get("velocity"))) == (2.5,
                                                                      4.0)
    (line,) = _note_lines(log)
    assert "shoulder (effort/velocity in joints.yaml)" in line


def test_an_unrelated_edit_of_a_package_with_zeros_works(tmp_path):
    pkg, yml = _rig_with_zero_rows(tmp_path)
    urdf, _ = _built(pkg, config_path=str(yml))
    with _serve(pkg) as base:
        code, reply = _post(base, "/api/set_limits", {"limits": [
            {"child": "leg_1", "lower": -0.3, "upper": 0.8}]})
        assert code == 200, reply
        code, reply = _post(base, "/api/set_color",
                            {"link": "plate_1", "color": "#ff0000"})
        assert code == 200, reply
        code, reply = _post(base, "/api/rename", {
            "kind": "link", "old": "plate_1", "new": "deck"})
        assert code == 200, reply
        code, reply = _post(base, "/api/undo", {})
        assert code == 200, reply
        # a 0 typed now is refused
        code, reply = _post(base, "/api/set_physics", {"physics": [
            {"child": "leg_1", "effort": 0}]})
        assert code == 400, reply
    leg = _joint_to(urdf, "leg_1").find("limit")
    assert (float(leg.get("lower")), float(leg.get("upper"))) == (-0.3, 0.8)
    arm = _joint_to(urdf, "arm_1").find("limit")
    assert float(arm.get("effort")) == DEFAULT_EFFORT
    # the zeros nobody edited stay in the file as they were
    assert "  effort: 0\n  velocity: 0\n" in yml.read_text(encoding="utf-8")


def test_a_variants_zero_takes_the_source_joints_value(tmp_path):
    spec = parse_variant("v", {"links": {"a": {"joint": {"effort": 0}}}})
    assert spec.links["a"].joint.effort == 0
    with pytest.raises(VariantError, match="effort -1 is negative"):
        parse_variant("v", {"links": {"a": {"joint": {"effort": -1}}}})

    pkg = tmp_path / "t"
    pkg.mkdir()
    make_coordinate_frame_graph().save(str(pkg / "graph.json"))
    config = {
        "base": "plate-1",
        "joint_names": {"plate_1__servo_1__case_1": "servo_mount"},
        "variants": {"servo": {"links": {"servo_1": {
            "origin": {"coordinate_system": "top_servo_frame"},
            "joint": {"type": "revolute", "lower": -1, "upper": 1,
                      "effort": 0, "velocity": 2,
                      "axis_reference": "fl_hip"}}}}},
    }
    yml = pkg / "t.joints.yaml"
    yml.write_text(yaml.safe_dump(config), encoding="utf-8", newline="\n")
    urdf, log = _built(pkg, config_path=str(yml), variant="servo")
    lim = _joint_to(urdf, "servo_1").find("limit")
    assert float(lim.get("effort")) == DEFAULT_EFFORT
    assert float(lim.get("velocity")) == 2.0
    (line,) = _note_lines(log)
    assert "plate_1__servo_1__case_1 (effort in a variant)" in line


def test_a_variant_edit_keeps_a_zero_the_file_has_and_refuses_a_typed_one():
    from sw2robot.editor.server.variant_edits import _apply_type

    spec = parse_variant("v", {"links": {"arm": {"joint": {
        "type": "revolute", "lower": -1, "upper": 1, "effort": 0}}}})
    preview = {"payload": {"joint_type_choices": [{"edge": "arm"}]}}
    _apply_type(spec, preview, {"link": "arm", "type": "revolute",
                                "lower": -0.5, "upper": 0.5})
    assert spec.links["arm"].joint.lower == -0.5
    with pytest.raises(ValueError, match="velocity 0"):
        _apply_type(spec, preview, {"link": "arm", "type": "revolute",
                                    "velocity": 0})
    with pytest.raises(ValueError, match="is above"):
        _apply_type(spec, preview, {"link": "arm", "type": "revolute",
                                    "lower": 1, "upper": 0})
