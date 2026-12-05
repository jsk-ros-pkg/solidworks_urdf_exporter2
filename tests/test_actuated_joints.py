"""``actuated_joints_only``: keep only the movable joints a motor turns."""
from types import SimpleNamespace

import pytest

from sw2robot.exporter.model import Joint, is_actuator_part, keep_actuated_joints


@pytest.mark.parametrize("name, expected", [
    ("XL430-W250-T-2", True),
    ("sub-1/XM430_W210-1", True),
    ("motor_arris_s2205_kv2300-5", True),
    ("tmotor_mn4010_kv470-1", True),
    ("robstride02-1", True),
    ("motor_mount_link1_v2-1", False),
    ("esc_t_motor_air_40A-1", False),
    ("t_motor_F35A-1", False),
    ("XC330_horn-1", False),
    ("main_body-1", False),
])
def test_actuator_names(name, expected):
    assert is_actuator_part(name) is expected


def test_actuator_name_overrides():
    assert is_actuator_part("pump_unit-1", extra=["pump"])
    assert not is_actuator_part("XL430-W250-T-2", keep=["XL430"])


def _comp(name):
    return SimpleNamespace(name=name, link_name=name.replace("-", "_"))


def _joint(parent, child, point, direction, jtype="revolute"):
    return Joint(name=f"{parent}__{child}", parent=parent, child=child,
                 jtype=jtype, xyz=[0, 0, 0], rpy=[0, 0, 0], axis=[0, 0, 1],
                 sw_axis_point=point, sw_axis_dir=direction)


def test_only_joints_on_a_motor_axis_stay_movable():
    comps = [_comp(n) for n in ("frame-1", "XL430-1", "horn_link-1",
                                "spacer-1", "motor_2205_kv2300-1", "prop-1")]
    joints = [
        # the servo's output shaft turns the next link
        _joint("frame_1", "horn_link_1", [0.1, 0, 0], [0, 0, 1]),
        # a spacer left free about a bolt elsewhere
        _joint("frame_1", "spacer_1", [0.3, 0, 0], [0, 0, 1]),
        # a brushless motor on the frame, and the propeller on its shaft
        _joint("frame_1", "motor_2205_kv2300_1", [0.5, 0, 0], [0, 0, 1],
               "continuous"),
        _joint("motor_2205_kv2300_1", "prop_1", [0.5, 0, 0.01], [0, 0, -1],
               "continuous"),
    ]
    # the servo is bolted to the frame; its shaft mate carries the axis
    adjacency = {frozenset({"XL430-1", "horn_link-1"}):
                 {"types": ["CONCENTRIC"], "axis": ([0.1, 0, 0.02], [0, 0, 1])}}
    fixed = keep_actuated_joints(joints, comps, adjacency)
    # the propeller rides on the motor's joint: one shaft, one joint
    assert fixed == ["frame_1__spacer_1", "motor_2205_kv2300_1__prop_1"]
    assert [j.jtype for j in joints] == [
        "revolute", "fixed", "continuous", "fixed"]
    assert joints[1].lower is None and joints[1].effort is None


def test_a_belt_driven_shaft_stays_movable():
    comps = [_comp(n) for n in ("frame-1", "XL430-1", "servo_pulley-1",
                                "shaft_pulley-1", "link-1", "far_pulley-1",
                                "far_link-1")]
    for c in comps:
        c.world = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    comps[3].world = [[1, 0, 0, 0.05], [0, 1, 0, 0], [0, 0, 1, 0],
                      [0, 0, 0, 1]]
    comps[5].world = [[1, 0, 0, 1.0], [0, 1, 0, 0], [0, 0, 1, 0],
                      [0, 0, 0, 1]]
    adjacency = {
        frozenset({"XL430-1", "servo_pulley-1"}): {"types": ["COINCIDENT"]},
        frozenset({"frame-1", "servo_pulley-1"}):
            {"types": ["CONCENTRIC"], "axis": ([0, 0, 0], [0, 0, 1])},
        frozenset({"frame-1", "shaft_pulley-1"}):
            {"types": ["CONCENTRIC"], "axis": ([0.05, 0, 0], [0, 0, 1])},
        frozenset({"frame-1", "far_pulley-1"}):
            {"types": ["CONCENTRIC"], "axis": ([1.0, 0, 0], [0, 0, 1])},
    }
    joints = [
        # the link on the shaft the belt turns
        _joint("frame_1", "link_1", [0.05, 0, 0.1], [0, 0, 1]),
        # a pulley a metre away shares no belt with the servo's
        _joint("frame_1", "far_link_1", [1.0, 0, 0.1], [0, 0, 1]),
    ]
    fixed = keep_actuated_joints(joints, comps, adjacency)
    assert fixed == ["frame_1__far_link_1"]
