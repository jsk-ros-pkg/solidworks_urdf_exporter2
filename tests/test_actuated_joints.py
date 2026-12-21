"""``actuated_joints_only``: keep only the movable joints a motor turns."""
from types import SimpleNamespace

import numpy as np
import pytest

from sw2robot.exporter.model import (
    Joint,
    is_actuator_part,
    keep_actuated_joints,
    review_joint_drives,
)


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
    ("T-motor-CFProp-15x5-1", False),       # a propeller of that brand
    ("arm-1/XL,XC-330.stp-1/DC15_A01_CASE_F_DUMMY.stp-1", True),
    ("arm-1/XL,XC-330.stp-1/DC15_A01_HORN_DUMMY.stp-1", False),
    ("arm-1/motor_module-1/guard-1", False),
])
def test_actuator_names(name, expected):
    assert is_actuator_part(name) is expected


def test_actuator_name_overrides():
    assert is_actuator_part("pump_unit-1", extra=["pump"])
    assert not is_actuator_part("XL430-W250-T-2", keep=["XL430"])


def _comp(name):
    return SimpleNamespace(name=name, link_name=name.replace("-", "_"),
                           world=np.eye(4))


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
    # one motor turns one joint: the propeller's, not the motor can's
    assert fixed == ["frame_1__spacer_1", "frame_1__motor_2205_kv2300_1"]
    assert [j.jtype for j in joints] == [
        "revolute", "fixed", "fixed", "continuous"]
    assert joints[1].lower is None and joints[1].effort is None


def test_a_belt_driven_shaft_stays_movable():
    comps = [_comp(n) for n in ("frame-1", "XL430-1", "servo_pulley-1",
                                "shaft_pulley-1", "link-1", "far_pulley-1",
                                "far_link-1")]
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


def test_the_horn_side_turns_not_the_servo_body():
    # the tree hangs both the servo and the rotor it tilts off one holder,
    # each free about the servo axis
    comps = [_comp(n) for n in ("holder-1", "XL330-1", "rotor-1")]
    joints = [_joint("holder_1", "XL330_1", [0, 0, 0], [1, 0, 0]),
              _joint("holder_1", "rotor_1", [0, 0, 0], [1, 0, 0])]
    assert keep_actuated_joints(joints, comps, {}) == ["holder_1__XL330_1"]


def test_coaxial_joints_of_two_motors_both_stay():
    comps = [_comp(n) for n in ("body-1", "XL430-1", "XL430-2", "leg-1",
                                "leg-2")]
    comps[1].world = np.eye(4)
    comps[1].world[:3, 3] = [0, 0.1, 0]
    comps[2].world = np.eye(4)
    comps[2].world[:3, 3] = [0, -0.1, 0]
    adjacency = {
        frozenset({"XL430-1", "leg-1"}):
            {"types": ["CONCENTRIC"], "axis": ([0, 0.12, 0], [0, 1, 0])},
        frozenset({"XL430-2", "leg-2"}):
            {"types": ["CONCENTRIC"], "axis": ([0, -0.12, 0], [0, 1, 0])},
    }
    joints = [_joint("body_1", "leg_1", [0, 0.12, 0], [0, 1, 0]),
              _joint("body_1", "leg_2", [0, -0.12, 0], [0, 1, 0])]
    assert keep_actuated_joints(joints, comps, adjacency) == []


def test_a_belt_on_a_driven_pulley_is_fixed():
    comps = [_comp(n) for n in ("frame-1", "XL430-1", "S3M219-1")]
    joints = [_joint("XL430_1", "S3M219_1", [0, 0, 0], [0, 0, 1])]
    assert keep_actuated_joints(joints, comps, {}) == ["XL430_1__S3M219_1"]


def test_a_gimbal_whose_child_is_the_rotor_motor_keeps_both_joints():
    comps = [_comp(n) for n in ("arm-1", "motor_kv470-1", "prop-1")]
    joints = [_joint("arm_1", "motor_kv470_1", [0, 0, 0], [1, 0, 0]),
              _joint("motor_kv470_1", "prop_1", [0, 0, 0.05], [0, 0, 1],
                     "continuous")]
    assert keep_actuated_joints(joints, comps, {}) == []


def test_review_tags_every_movable_joint_and_changes_nothing():
    comps = [_comp(n) for n in ("frame-1", "XL430-1", "horn_link-1",
                                "spacer-1", "motor_2205_kv2300-1", "prop-1")]
    joints = [
        _joint("frame_1", "horn_link_1", [0.1, 0, 0], [0, 0, 1]),
        _joint("frame_1", "spacer_1", [0.3, 0, 0], [0, 0, 1]),
        _joint("frame_1", "motor_2205_kv2300_1", [0.5, 0, 0], [0, 0, 1],
               "continuous"),
        _joint("motor_2205_kv2300_1", "prop_1", [0.5, 0, 0.01], [0, 0, -1],
               "continuous"),
        _joint("frame_1", "XL430_1", None, None),
    ]
    adjacency = {frozenset({"XL430-1", "horn_link-1"}):
                 {"types": ["CONCENTRIC"], "axis": ([0.1, 0, 0.02], [0, 0, 1])}}
    review_joint_drives(joints, comps, adjacency,
                        authored={"frame_1__XL430_1"})
    assert [j.drive for j in joints] == [
        "motor", "free", "shaft", "motor", "authored"]
    assert "XL430_1" in joints[0].drive_note
    assert joints[2].drive_note == "rides with motor_2205_kv2300_1__prop_1"
    # a review only: every joint keeps its type
    assert [j.jtype for j in joints] == [
        "revolute", "revolute", "continuous", "continuous", "revolute"]


def test_a_mimic_follower_of_a_kept_joint_stays_movable():
    # a servo on the base turns the crank; the rocker and coupler hinges
    # follow it through the linkage, and a spacer spins free on a bolt
    comps = [_comp(n) for n in ("base-1", "XL430-1", "crank-1", "rocker-1",
                                "coupler-1", "spacer-1")]
    adjacency = {frozenset({"XL430-1", "crank-1"}):
                 {"types": ["CONCENTRIC"], "axis": ([0, 0, 0], [0, 0, 1])}}
    joints = [
        _joint("XL430_1", "crank_1", [0, 0, 0], [0, 0, 1]),
        _joint("base_1", "rocker_1", [0.1, 0, 0], [0, 0, 1]),
        _joint("crank_1", "coupler_1", [0, 0.05, 0], [0, 0, 1]),
        _joint("base_1", "spacer_1", [0.3, 0, 0], [0, 0, 1]),
    ]
    joints[1].mimic = {"joint": "XL430_1__crank_1", "multiplier": 0.09,
                       "offset": 0.0}
    joints[2].mimic = {"joint": "XL430_1__crank_1", "multiplier": -1.6,
                       "offset": 0.0}
    fixed = keep_actuated_joints(joints, comps, adjacency)
    assert fixed == ["base_1__spacer_1"]
    assert [j.jtype for j in joints] == [
        "revolute", "revolute", "revolute", "fixed"]
    assert joints[1].mimic["joint"] == "XL430_1__crank_1"
