"""A robot driven by hobby servos articulates: turning a hip moves the leg.

``tests/fixtures/sts3215_quadruped.graph.json`` is a SolidWorks extract of a
quadruped built from eight Feetech STS3215 servos (case + output horn, mated
by a 2.4 mm concentric boss) plus 56 screws.  Two things used to go wrong:

- with no config, the 2.4 mm boss read as a screw (below the 3 mm fastener
  cut-off), every servo welded shut and the build had 0 revolute joints;
- with a config listing only the eight case -> horn joints, every other part
  was fixed to the base, so the horns turned alone (a star-shaped tree).

Now a small boss inside a sub-assembly is a bearing when neither part is a
fastener and the pair's own mates leave exactly one free turn, or when a
placed instance shows the pair turned; and parts left out of a config ride the
joint their rigid mates hang them on.  The fixture is the extracted graph only
(paths anonymised, no meshes; ``build_model`` needs no geometry files), saved
with every horn at the sub-assembly's own angle, so it carries no pose
evidence: the turned state is made here by rotating horns in ``deep_worlds``.
"""
from pathlib import Path

import numpy as np
import pytest
from skrobot.coordinates.math import rotation_matrix, rpy2homogeneous

from sw2robot.exporter.mate_relation import mate_relation
from sw2robot.exporter.model import (
    _edge_rec,
    build_model,
    classify_edge_auto,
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


def _revolute_count(graph, config=None):
    return sum(j.jtype == "revolute"
               for j in build_model(graph, config=config).joints)


def _turned(graph, angle=0.7):
    """A copy of ``graph`` whose first hip horn is turned by ``angle``."""
    (path,) = [p for p in graph.subassemblies
               if p.endswith("STS3215.SLDASM")]
    sub = graph.subassemblies[path]
    edge = next(e for e in sub.edges
                if {e.a, e.b} == {"STS3215_case-1", "STS3215_horn-1"})
    pt, d = mate_relation(_edge_rec(edge)).concentric_axis
    case_local = next(c for c in sub.components
                      if c.name == "STS3215_case-1").world_matrix()
    deep = dict(graph.deep_worlds)
    prefix = "body_servo-1/STS3215-1/"
    case_world = np.array(deep[prefix + "STS3215_case-1"]).reshape(4, 4)
    to_world = case_world @ np.linalg.inv(case_local)
    turn = np.eye(4)
    turn[:3, :3] = rotation_matrix(angle, to_world[:3, :3] @ d)
    centre = to_world[:3, :3] @ pt + to_world[:3, 3]
    turn[:3, 3] = centre - turn[:3, :3] @ centre
    horn = np.array(deep[prefix + "STS3215_horn-1"]).reshape(4, 4)
    deep[prefix + "STS3215_horn-1"] = list((turn @ horn).ravel())
    return graph.model_copy(update={"deep_worlds": deep})


def test_the_saved_angle_carries_no_pose_evidence(graph):
    assert observed_turning_pairs(graph) == {}


def test_a_turned_instance_is_pose_evidence(graph):
    turning = observed_turning_pairs(_turned(graph))
    assert list(turning.values()) == [{frozenset(("STS3215_case-1",
                                                  "STS3215_horn-1"))}]


def test_pose_evidence_alone_overrules_the_cut_off():
    """A turned instance is enough even when the mates leave more than one
    free motion (here a bare concentric: turn + axial slide)."""
    conc = {"type": "CONCENTRIC", "etypes": [4, 4],
            "points": [[0.0, 0.0, 0.0]] * 2, "dirs": [[0.0, 0.0, 1.0]] * 2,
            "radii": [0.0024, 0.0024]}
    rec = {"strict": True, "mates": [conc], "hardware_free": True}
    assert classify_edge_auto(rec)[0] == "fixed"
    rec["turns_in_cad"] = True
    jt, _ax, note = classify_edge_auto(rec)
    assert jt == "revolute"
    assert "turned in CAD" in note


def test_the_turned_graph_builds_the_same_robot(graph):
    assert _revolute_count(_turned(graph)) == 8


def test_a_part_named_a_fastener_still_welds(graph):
    """Screws are concentric + coincident too; the fastener rule (here told
    that the horn is one) keeps them welded."""
    assert _revolute_count(graph, {"fastener": ["STS3215_horn"]}) == 0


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


def _concentric(point, direction):
    return {"type": "CONCENTRIC", "points": [point, point],
            "dirs": [direction, direction], "radii": [0.004, 0.004]}


def test_a_boss_on_the_joint_axis_is_its_bearing_not_a_bond():
    axes = [(np.zeros(3), np.array([0.0, 0.0, 1.0]))]
    on_axis = {"mates": [_concentric([0.0, 0.0, 0.03], [0.0, 0.0, -1.0])]}
    assert mate_relation(on_axis).is_bearing_of(axes)
    # a screw circle around the axis is a bond
    off_axis = {"mates": [_concentric([0.01, 0.0, 0.03], [0.0, 0.0, 1.0])]}
    assert not mate_relation(off_axis).is_bearing_of(axes)
    # so is a boss across the axis
    across = {"mates": [_concentric([0.0, 0.0, 0.03], [1.0, 0.0, 0.0])]}
    assert not mate_relation(across).is_bearing_of(axes)
