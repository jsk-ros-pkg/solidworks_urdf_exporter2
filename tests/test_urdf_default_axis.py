"""A URDF joint without <axis> turns about x (the URDF default, 1 0 0).

An edit of such a joint in the editor must write that axis in, not z, and
every reader of a missing axis asks ``joint_types.urdf_axis_xyz``.
"""
import xml.etree.ElementTree as ET

import pytest

_URDF = """<robot name="t">
  <link name="base"/><link name="arm"/>
  <joint name="base__arm" type="revolute">
    <parent link="base"/><child link="arm"/>
    <origin xyz="0.1 0 0.1"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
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
                 "child_link": "arm"}],
        links=[{"name": n} for n in ("base", "arm")],
        root_link="base")


def _axis(state):
    from sw2robot.editor import core
    root = ET.fromstring(core.build_urdf(state, sanitize=False))
    j = root.find("joint")
    ax = j.find("axis")
    return None if ax is None else [float(v) for v in ax.get("xyz").split()]


def test_a_limit_edit_keeps_the_default_axis(state):
    from sw2robot.editor.server.urdf_mode import _um_set_limits
    _um_set_limits(state, [{"child": "arm", "upper": 0.698,
                            "continuous": False}])
    assert _axis(state) in (None, [1.0, 0.0, 0.0])


def test_a_type_change_keeps_the_default_axis(state):
    from sw2robot.editor.server.urdf_mode import _um_set_types
    _um_set_types(state, [{"child": "arm", "type": "continuous"}])
    assert _axis(state) in (None, [1.0, 0.0, 0.0])


def test_a_flip_of_the_default_axis_gives_minus_x(state):
    from sw2robot.editor.server.urdf_mode import _um_set_axis
    _um_set_axis(state, ["base__arm"])
    assert _axis(state) == [-1.0, 0.0, 0.0]


def test_readers_of_a_missing_axis_use_the_urdf_default():
    from sw2robot.exporter.joint_types import URDF_DEFAULT_AXIS, urdf_axis_xyz
    from sw2robot.exporter.urdf_writer import LOOP_COUPLING_RELAY_PY
    j = ET.fromstring(_URDF).find("joint")
    assert urdf_axis_xyz(j) == URDF_DEFAULT_AXIS == (1.0, 0.0, 0.0)
    # the ROS loop relay cannot import sw2robot: it gets the default written in
    assert "@URDF_DEFAULT_AXIS@" not in LOOP_COUPLING_RELAY_PY
    assert "np.array([1.0, 0.0, 0.0])" in LOOP_COUPLING_RELAY_PY
