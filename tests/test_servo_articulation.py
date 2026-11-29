"""A robot driven by hobby servos articulates: turning a hip moves the leg.

``tests/fixtures/sts3215_quadruped.graph.json`` is a SolidWorks extract of a
quadruped built from eight Feetech STS3215 servos (case + output horn, mated
by a 2.4 mm concentric boss) plus 56 screws.  Two things used to go wrong:

- with no config, the 2.4 mm boss read as a screw (below the 3 mm fastener
  cut-off), every servo welded shut and the build had 0 revolute joints;
- with a config listing only the eight case -> horn joints, every other part
  was fixed to the base, so the horns turned alone (a star-shaped tree).

The CAD shows each horn at a different angle in each servo instance, which
is what now marks the boss as a bearing; and parts left out of a config ride
the joint their rigid mates hang them on.  The fixture is the extracted graph
only (paths anonymised, no meshes): ``build_model`` needs no geometry files.
"""
from pathlib import Path

import numpy as np
import pytest
from skrobot.coordinates.math import rotation_matrix, rpy2homogeneous

from sw2robot.exporter.model import (
    _is_bearing_of,
    build_model,
    observed_turning_pairs,
)
from sw2robot.exporter.state import GraphState

GRAPH = Path(__file__).resolve().parent / "fixtures" / \
    "sts3215_quadruped.graph.json"
HIP_HORN = "body_servo_1__STS3215_1__STS3215_horn_1"
FOOT = "leg_left_1__bracket_outline_1"
SERVOS = ([f"body_servo_1__STS3215_{i}" for i in range(1, 5)]
          + [f"{leg}__STS3215_3" for leg in
             ("leg_left_1", "leg_left_2", "leg_right_1", "leg_right_2")])
# only the servo outputs, as a person would write them by hand
SERVO_ONLY_CONFIG = {
    "base": "body_servo_1__body_1",
    "joints": [{"parent": f"{s}__STS3215_case_1",
                "child": f"{s}__STS3215_horn_1",
                "type": "revolute", "lower": -2.0, "upper": 2.0}
               for s in SERVOS],
}


def _fk(model, q):
    """World pose of every link at joint angles ``q`` (name -> rad)."""
    poses = {model.base_link: np.eye(4)}
    pending = list(model.joints)
    while pending:
        rest = []
        for j in pending:
            if j.parent not in poses:
                rest.append(j)
                continue
            local = rpy2homogeneous(*j.rpy)
            local[:3, 3] = j.xyz
            angle = q.get(j.name, 0.0)
            if angle:
                turn = np.eye(4)
                turn[:3, :3] = rotation_matrix(angle, j.axis)
                local = local @ turn
            poses[j.child] = poses[j.parent] @ local
        assert len(rest) < len(pending), "joint tree is not connected"
        pending = rest
    return poses


def _foot_travel(model):
    """How far (m) the foot bracket moves when the hip turns by 1 rad."""
    hip = next(j for j in model.joints if j.child == HIP_HORN)
    assert hip.jtype == "revolute"
    rest = _fk(model, {})
    turned = _fk(model, {hip.name: 1.0})
    return float(np.linalg.norm(turned[FOOT][:3, 3] - rest[FOOT][:3, 3]))


@pytest.fixture(scope="module")
def graph():
    return GraphState.load(GRAPH)


def test_every_servo_is_seen_turning_in_the_cad(graph):
    turning = observed_turning_pairs(graph)
    (servo,) = [p for p in turning if p.endswith("STS3215.SLDASM")]
    assert turning[servo] == {frozenset(("STS3215_case-1",
                                         "STS3215_horn-1"))}
    # the screws in the leg sub-assemblies are never re-posed about their axis
    assert all(p.endswith("STS3215.SLDASM") for p in turning)


def test_no_config_builds_eight_servo_joints_carrying_the_legs(graph):
    model = build_model(graph)
    revolute = [j for j in model.joints if j.jtype == "revolute"]
    assert len(revolute) == 8
    assert {j.child for j in revolute} == {f"{s}__STS3215_horn_1"
                                           for s in SERVOS}
    # the leg rides the hip horn, the foot rides the knee horn
    parent = {j.child: j.parent for j in model.joints}
    assert parent["leg_left_1__leg_link1_2"] == HIP_HORN
    assert parent[FOOT] == "leg_left_1__STS3215_3__STS3215_horn_1"
    assert _foot_travel(model) > 0.12


def test_a_servo_only_config_no_longer_builds_a_star(graph):
    model = build_model(graph, config=SERVO_ONLY_CONFIG)
    assert sum(j.jtype == "revolute" for j in model.joints) == 8
    parent = {j.child: j.parent for j in model.joints}
    assert parent["leg_left_1__leg_link1_2"] == HIP_HORN
    # the knee servo case rides the thigh, so the knee moves with the hip
    assert parent["leg_left_1__STS3215_3__STS3215_case_1"] == \
        "leg_left_1__leg_link1_2"
    # parts that ride no joint keep the base, as before
    assert parent["body_servo_1__STS3215_1__STS3215_case_1"] == \
        model.base_link
    assert _foot_travel(model) == pytest.approx(0.1415, abs=1e-3)


def test_both_routes_give_the_same_neutral_pose(graph):
    auto = _fk(build_model(graph), {})
    configured = _fk(build_model(graph, config=SERVO_ONLY_CONFIG), {})
    assert auto.keys() == configured.keys()
    for link, pose in auto.items():
        np.testing.assert_allclose(configured[link][:3, 3], pose[:3, 3],
                                   atol=1e-9, err_msg=link)


def test_the_cut_off_still_welds_when_the_cad_shows_no_turn(graph):
    """Without per-instance poses there is no evidence of motion, and the
    radius rule decides exactly as before."""
    blind = graph.model_copy(update={"deep_worlds": {}})
    model = build_model(blind)
    assert not any(j.jtype == "revolute" for j in model.joints)


def _concentric(point, direction):
    return {"type": "CONCENTRIC", "points": [point, point],
            "dirs": [direction, direction], "radii": [0.004, 0.004]}


def test_a_boss_on_the_joint_axis_is_its_bearing_not_a_bond():
    axes = [(np.zeros(3), np.array([0.0, 0.0, 1.0]))]
    on_axis = {"mates": [_concentric([0.0, 0.0, 0.03], [0.0, 0.0, -1.0])]}
    assert _is_bearing_of(on_axis, axes)
    # a screw circle around the axis is a bond
    off_axis = {"mates": [_concentric([0.01, 0.0, 0.03], [0.0, 0.0, 1.0])]}
    assert not _is_bearing_of(off_axis, axes)
    # so is a boss across the axis
    across = {"mates": [_concentric([0.0, 0.0, 0.03], [1.0, 0.0, 0.0])]}
    assert not _is_bearing_of(across, axes)
