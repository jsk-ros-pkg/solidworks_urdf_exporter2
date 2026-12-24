"""The auto-limits sweep saves the range it found for a continuous joint.

The sweep posts every joint it swept to /api/set_limits in one request.  A
range for a continuous joint used to be refused (a continuous joint has no
range), and with it every other joint of the request, so the sweep saved
nothing.  A request marked ``sweep`` makes such a joint revolute with its
range, in the same single write; a range typed by hand is still refused.
CAD packages and plain URDFs behave the same.
"""

import contextlib
import io
import xml.etree.ElementTree as ET

import mate_graphs as mg
import pytest
from test_config_invariants import _ok, _post, _serve


def _joints(pkg):
    root = ET.parse(pkg / "urdf" / "levers.urdf").getroot()
    return {j.find("child").get("link"): j for j in root.findall("joint")
            if j.get("type") in ("revolute", "continuous")}


@pytest.fixture
def cad(tmp_path):
    """Two levers on a plate, one of them made continuous."""
    pkg = tmp_path / "levers"
    with contextlib.redirect_stdout(io.StringIO()):
        mg.build(mg.levers(), str(pkg))
    cont, other = list(_joints(pkg))[:2]
    with _serve(pkg) as base:
        _ok(base, "/api/set_limits",
            {"limits": [{"child": cont, "continuous": True}]})
    assert _joints(pkg)[cont].get("type") == "continuous"
    return pkg, cont, other


def _sweep(cont, other, **extra):
    return {"limits": [
        {"child": cont, "lower": -0.5, "upper": 1.0, "continuous": False},
        {"child": other, "lower": -0.25, "upper": 0.75,
         "continuous": False}], **extra}


def test_sweep_range_makes_a_continuous_joint_revolute(cad):
    pkg, cont, other = cad
    with _serve(pkg) as base:
        r = _ok(base, "/api/set_limits", _sweep(cont, other, sweep=True))
    assert sorted(r["applied"]) == sorted([cont, other]), r
    got = _joints(pkg)
    assert got[cont].get("type") == "revolute"
    for child, (lo, hi) in ((cont, (-0.5, 1.0)), (other, (-0.25, 0.75))):
        lim = got[child].find("limit")
        assert (float(lim.get("lower")), float(lim.get("upper"))) == (lo, hi)


def test_hand_typed_range_on_a_continuous_joint_is_still_refused(cad):
    pkg, cont, other = cad
    before = (pkg / "levers.joints.yaml").read_text(encoding="utf-8")
    with _serve(pkg) as base:
        code, r = _post(base, "/api/set_limits", _sweep(cont, other))
    assert code == 409 and "continuous" in r["error"], r
    assert (pkg / "levers.joints.yaml").read_text(encoding="utf-8") == before


# ------------------------------------------------------ URDF-only mode
_URDF = """<?xml version="1.0"?>
<robot name="t">
  <link name="base"/><link name="arm"/>
  <joint name="base__arm" type="continuous">
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <parent link="base"/><child link="arm"/>
    <axis xyz="0 0 1"/>
  </joint>
</robot>"""


@pytest.fixture
def um_state(tmp_path, monkeypatch):
    from sw2robot.editor.server import urdf_mode
    from sw2robot.editor.state import RobotCompilerState
    p = tmp_path / "t.urdf"
    p.write_text(_URDF, encoding="utf-8")
    monkeypatch.setattr(urdf_mode, "_um_save", lambda st: None)
    return RobotCompilerState(
        robot_name="t", urdf_path=str(p), package_dir=str(tmp_path),
        joints=[{"name": "base__arm", "type": "continuous",
                 "child_link": "arm"}],
        links=[{"name": "base"}, {"name": "arm"}], root_link="base")


def test_urdf_mode_sweep_range_makes_a_continuous_joint_revolute(um_state):
    from sw2robot.editor import core
    from sw2robot.editor.server.urdf_mode import _um_set_limits
    r = _um_set_limits(um_state, [
        {"child": "arm", "lower": -0.5, "upper": 1.0}], True)
    assert r["applied"] == ["arm"]
    j = ET.fromstring(core.build_urdf(um_state, sanitize=False)).find("joint")
    assert j.get("type") == "revolute"
    lim = j.find("limit")
    assert (float(lim.get("lower")), float(lim.get("upper"))) == (-0.5, 1.0)
