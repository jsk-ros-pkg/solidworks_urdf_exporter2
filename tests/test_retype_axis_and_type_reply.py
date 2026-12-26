"""A plain URDF keeps a joint's <axis> through fixed, as a CAD package does,
and set_types answers each item by child link and joint name.

``joint_types.retype_drops`` decides the first, for the overlay's writer;
``server/joint_edits.type_reply`` the second, for both set_types writers.
"""
import xml.etree.ElementTree as ET

import pytest

_URDF = """<robot name="t">
  <link name="base"/><link name="arm"/><link name="plate"/>
  <joint name="base__arm" type="revolute">
    <parent link="base"/><child link="arm"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="10" velocity="3"/>
  </joint>
  <joint name="arm__plate" type="fixed">
    <parent link="arm"/><child link="plate"/>
    <axis xyz="1 0 0"/>
  </joint>
</robot>"""


@pytest.fixture
def state(tmp_path, monkeypatch):
    from sw2robot.editor.server import urdf_mode
    from sw2robot.editor.state import RobotCompilerState
    p = tmp_path / "t.urdf"
    p.write_text(_URDF, encoding="utf-8")
    monkeypatch.setattr(urdf_mode, "_um_save", lambda st: None)
    monkeypatch.setattr(urdf_mode, "_invalidate_preview_parts", lambda: None)
    return RobotCompilerState(
        robot_name="t", urdf_path=str(p), package_dir=str(tmp_path),
        joints=[{"name": "base__arm", "type": "revolute",
                 "child_link": "arm"},
                {"name": "arm__plate", "type": "fixed",
                 "child_link": "plate"}],
        links=[{"name": n} for n in ("base", "arm", "plate")],
        root_link="base")


def _joint(state, name):
    from sw2robot.editor import core
    root = ET.fromstring(core.build_urdf(state, sanitize=False))
    return next(j for j in root.findall("joint") if j.get("name") == name)


def _axis(j):
    ax = j.find("axis")
    return None if ax is None else ax.get("xyz")


def test_a_joint_made_fixed_and_back_keeps_its_axis(state):
    from sw2robot.editor.server.urdf_mode import _um_set_axis, _um_set_types
    _um_set_axis(state, ["base__arm"])
    flipped = _axis(_joint(state, "base__arm"))
    _um_set_types(state, [{"child": "arm", "type": "fixed"}])
    j = _joint(state, "base__arm")
    assert j.get("type") == "fixed" and _axis(j) == flipped
    _um_set_types(state, [{"child": "arm", "type": "revolute"}])
    j = _joint(state, "base__arm")
    assert j.get("type") == "revolute" and _axis(j) == flipped


def test_floating_still_drops_the_axis(state):
    from sw2robot.editor.server.urdf_mode import _um_set_types
    _um_set_types(state, [{"child": "arm", "type": "floating"}])
    assert _axis(_joint(state, "base__arm")) is None


def test_a_fixed_joint_never_edited_stays_as_written(state):
    assert _axis(_joint(state, "arm__plate")) == "1 0 0"


def test_set_types_answers_by_child_and_joint_name(state):
    """What the page reads of the reply: ``applied`` (counted) and the
    ``name``, else ``child``, of each ``missed`` item (joint-type.js).  The
    command line and the MCP server do not call set_types."""
    from sw2robot.editor.server.urdf_mode import _um_set_types
    r = _um_set_types(state, [
        {"child": "arm", "type": "prismatic"},
        {"child": "plate", "name": "arm__plate", "type": "weld"},
        {"child": "nothing", "name": "j_x", "type": "fixed"},
        {"child": "ghost", "type": "fixed"}])
    assert r["applied"] == [{"child": "arm", "name": "base__arm"}]
    assert r["missed"] == [{"child": "plate", "name": "arm__plate"},
                           {"child": "nothing", "name": "j_x"},
                           {"child": "ghost"}]
    shown = [m.get("name") or m["child"] for m in r["missed"]]
    assert shown == ["arm__plate", "j_x", "ghost"]


def test_type_reply_takes_a_malformed_child():
    """A child that is no name is a missed item, not an error after the
    good items of the same request were applied."""
    from sw2robot.editor.server.joint_edits import decide_types, type_reply

    decided = decide_types([{"child": [1], "name": "j", "type": "fixed"},
                            {"child": {}, "type": "fixed"}])
    assert type_reply(decided, ({}, {})) == [
        {"child": [1], "name": "j"}, {"child": {}}]
