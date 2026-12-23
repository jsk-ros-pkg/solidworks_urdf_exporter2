"""A joint edit writes the fields it sends and leaves the others as they are.

The editor sends only the fields the user changed.  A range edit with one
end, or a physics edit with one field, used to write every field it did
not send from what the page believed (an absent field was cleared, a
missing bound became 0), so correcting one value reset the others.  A
type edit answers with everything the rebuilt URDF says about each joint,
so the page never works out for itself what an unlocked joint looks like.
CAD packages and plain URDFs (the URDF-only mode) behave the same.
"""

import contextlib
import io
import xml.etree.ElementTree as ET

import mate_graphs as mg
import pytest
from test_config_invariants import _ok, _serve

PHYS = {"effort": 1.3, "velocity": 2.0, "damping": 0.02, "friction": 0.01}


def _joint(pkg, child):
    root = ET.parse(pkg / "urdf" / "levers.urdf").getroot()
    return next(j for j in root.findall("joint")
                if j.find("child").get("link") == child)


def _values(j):
    lim, dyn = j.find("limit"), j.find("dynamics")
    return {"lower": float(lim.get("lower")), "upper": float(lim.get("upper")),
            "effort": float(lim.get("effort")),
            "velocity": float(lim.get("velocity")),
            "damping": None if dyn is None else dyn.get("damping"),
            "friction": None if dyn is None else dyn.get("friction")}


@pytest.fixture
def cad(tmp_path):
    """A plate with two levers, built; a lever's child name and its joint."""
    pkg = tmp_path / "levers"
    with contextlib.redirect_stdout(io.StringIO()):
        mg.build(mg.levers(), str(pkg))
    root = ET.parse(pkg / "urdf" / "levers.urdf").getroot()
    j = next(j for j in root.findall("joint") if j.get("type") == "revolute")
    return pkg, j.find("child").get("link"), j.get("name")


def _set_up(base, child):
    _ok(base, "/api/set_limits", {"limits": [
        {"child": child, "lower": -1.0, "upper": 1.2, "continuous": False}]})
    _ok(base, "/api/set_physics", {"physics": [{"child": child, **PHYS}]})


def test_one_physics_field_leaves_the_others(cad):
    pkg, child, _ = cad
    with _serve(pkg) as base:
        _set_up(base, child)
        r = _ok(base, "/api/set_physics",
                {"physics": [{"child": child, "damping": 0.1}]})
        assert r["applied"] == [child]
        got = _values(_joint(pkg, child))
    assert (got["effort"], got["velocity"]) == (1.3, 2.0)
    assert (got["damping"], got["friction"]) == ("0.1", "0.01")


def test_an_emptied_physics_field_still_clears(cad):
    pkg, child, _ = cad
    with _serve(pkg) as base:
        _set_up(base, child)
        _ok(base, "/api/set_physics",
            {"physics": [{"child": child, "friction": None}]})
        got = _values(_joint(pkg, child))
    assert got["friction"] is None and got["damping"] == "0.02"
    assert got["effort"] == 1.3


def test_one_end_of_the_range_leaves_the_other(cad):
    pkg, child, _ = cad
    with _serve(pkg) as base:
        _set_up(base, child)
        r = _ok(base, "/api/set_limits", {"limits": [
            {"child": child, "upper": 0.5, "continuous": False}]})
        assert r["applied"] == [child]
        got = _values(_joint(pkg, child))
    assert (got["lower"], got["upper"]) == (-1.0, 0.5)
    assert got["effort"] == 1.3


def test_unlocking_answers_with_the_rebuilt_joint(cad):
    pkg, child, name = cad
    with _serve(pkg) as base:
        _set_up(base, child)
        _ok(base, "/api/set_types", {"changes": [
            {"name": name, "child": child, "type": "fixed"}]})
        r = _ok(base, "/api/set_types", {"changes": [
            {"name": name, "child": child, "type": "revolute"}]})
        built = ET.fromstring(r["joints"][name])
    assert built.get("type") == "revolute"
    assert _values(built) == _values(_joint(pkg, child))
    assert _values(built)["effort"] == 1.3


# ------------------------------------------------------ URDF-only mode
_URDF = """<?xml version="1.0"?>
<robot name="t">
  <link name="base"/><link name="arm"/>
  <joint name="base__arm" type="revolute">
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <parent link="base"/><child link="arm"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1" upper="1.2" effort="1.3" velocity="2"/>
    <dynamics damping="0.02" friction="0.01"/>
  </joint>
</robot>"""


@pytest.fixture
def um_state(tmp_path):
    from sw2robot.editor.state import RobotCompilerState
    from sw2robot.editor.webserver import _um
    p = tmp_path / "t.urdf"
    p.write_text(_URDF, encoding="utf-8")
    st = RobotCompilerState(
        robot_name="t", urdf_path=str(p), package_dir=str(tmp_path),
        joints=[{"name": "base__arm", "type": "revolute",
                 "child_link": "arm", "lower_limit": -1.0,
                 "upper_limit": 1.2}],
        links=[{"name": "base"}, {"name": "arm"}], root_link="base")
    saved = _um["state"]
    _um["state"] = st
    yield st
    _um["state"] = saved


def _um_joint(st):
    from sw2robot.editor import core
    return _values(ET.fromstring(core.build_urdf(st, sanitize=False))
                   .find("joint"))


def test_urdf_mode_one_field_leaves_the_others(um_state, monkeypatch):
    from sw2robot.editor.server import urdf_mode
    from sw2robot.editor.server.urdf_mode import _um_set_limits, _um_set_physics
    monkeypatch.setattr(urdf_mode, "_um_save", lambda st: None)
    _um_set_physics(um_state, [{"child": "arm", "damping": 0.1}])
    _um_set_limits(um_state, [{"child": "arm", "upper": 0.5}])
    got = _um_joint(um_state)
    assert (got["lower"], got["upper"]) == (-1.0, 0.5)
    assert (got["effort"], got["velocity"]) == (1.3, 2.0)
    assert (got["damping"], got["friction"]) == ("0.1", "0.01")


def test_urdf_mode_type_edit_answers_with_the_joint(um_state, monkeypatch):
    from sw2robot.editor.server import urdf_mode
    from sw2robot.editor.webserver import _um_set_types
    monkeypatch.setattr(urdf_mode, "_um_save", lambda st: None)
    r = _um_set_types(um_state, [{"child": "arm", "type": "revolute"}])
    built = ET.fromstring(r["joints"]["base__arm"])
    assert _values(built) == _um_joint(um_state)
    assert "base__arm" in r["origins"]
