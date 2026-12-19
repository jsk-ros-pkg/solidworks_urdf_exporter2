"""Several edges between the same two rigid groups make ONE joint.

A rod made of three parts held by LOCK mates rides in a body: one rod part is
concentric with the body (it turns and slides), another is held parallel to a
second body part (that stops the turn), and a limit mate between a third rod
part and the body bounds the slide.  Each edge read alone says something else:
the concentric pair a hinge, the parallel pair nothing, the limit mate a slide
that the tree then drops as a loop closure.  Read together they leave one slide,
and the build makes one prismatic joint with the limit mate's range.
"""
import numpy as np

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    LimitJoint,
    MateEdge,
    MateGeo,
)

CYL, PLANE = 4, 3
LOWER, UPPER = -0.0847, 0.0153


def _comp(name, xyz=(0, 0, 0), fixed=False):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(
        name=name, link_name=name, part_path=f"{name}.SLDPRT",
        is_subassembly=False, world=[float(x) for x in w.flatten()],
        fixed=fixed)


def _geo(mtype, ents):
    return MateGeo(type=mtype,
                   etypes=[e[0] for e in ents],
                   points=[list(map(float, e[1])) for e in ents],
                   dirs=[list(map(float, e[2])) for e in ents],
                   radii=[None] * len(ents))


def _edge(a, b, mates):
    return MateEdge(a=a, b=b, types=[m.type for m in mates], mates=mates)


def _lock(a, b):
    return _edge(a, b, [_geo("LOCK", [])])


def _graph(block_turn=True, tie_body=True):
    """The rod {shaft, plug, nut} in the body {guide, extension}, along +Y."""
    comps = [_comp("guide", fixed=True), _comp("extension", (0, 0.03, 0)),
             _comp("shaft", (0, 0.05, 0)), _comp("plug", (0, 0.08, 0)),
             _comp("nut", (0, 0.1, 0))]
    y = [0.0, 1.0, 0.0]
    edges = [
        _lock("shaft", "plug"),
        _lock("plug", "nut"),
        # the turn and the slide along Y
        _edge("shaft", "guide", [
            _geo("CONCENTRIC", [(CYL, [0, 0, 0], y), (CYL, [0, 0, 0], y)]),
            _geo("CONCENTRIC", [(CYL, [0, 0.02, 0], y),
                                (CYL, [0, 0.02, 0], y)])]),
        # the limit mate's own distance, which the limit replaces
        _edge("nut", "guide", [
            _geo("DISTANCE", [(PLANE, [0, 0.1, 0], y),
                              (PLANE, [0, 0.0, 0], y)])]),
    ]
    if block_turn:
        x = [1.0, 0.0, 0.0]
        edges.append(_edge("nut", "extension", [
            _geo("PARALLEL", [(PLANE, [0.01, 0.1, 0], x),
                              (PLANE, [0.01, 0.03, 0], x)]),
            _geo("PARALLEL", [(PLANE, [-0.01, 0.1, 0], x),
                              (PLANE, [-0.01, 0.03, 0], x)])]))
    if tie_body:
        edges.append(_lock("guide", "extension"))
    limit = LimitJoint(a="nut", b="guide", type="prismatic",
                       axis_point=[0.0, 0.1, 0.0], axis_dir=y,
                       lower=LOWER, upper=UPPER)
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=comps, edges=edges, ground=["guide"],
                      limit_joints=[limit], base="guide")


def _moving(model):
    return [j for j in model.joints
            if j.jtype in ("revolute", "continuous", "prismatic")]


def test_rod_held_by_turn_blocker_is_one_prismatic_with_limit_range():
    model = build_model(_graph())
    moving = _moving(model)
    assert [j.jtype for j in moving] == ["prismatic"]
    j = moving[0]
    assert {j.parent, j.child} & {"guide", "extension"}
    assert {j.parent, j.child} & {"shaft", "plug", "nut"}
    assert abs(abs(float(np.dot(j.axis, [0, 1, 0]))) - 1.0) < 1e-6
    assert sorted((j.lower, j.upper)) in (
        sorted((LOWER, UPPER)), sorted((-UPPER, -LOWER)))
    # the rod is one rigid group: no other part of it moves
    assert not any(j.jtype != "fixed" for j in model.joints if j not in moving)


def test_concentric_pair_nothing_blocks_stays_a_hinge():
    # Without the parallel pair the rod turns as well as slides: two motions,
    # which no single joint carries, so the edges stay as they were read one
    # by one -- the concentric pair a hinge, the limit slide a loop closure.
    model = build_model(_graph(block_turn=False))
    moving = _moving(model)
    assert [j.jtype for j in moving] == ["revolute"]
    assert {moving[0].parent, moving[0].child} == {"shaft", "guide"}
    assert "merged" not in (moving[0].geo_note or "")


def test_blocker_on_an_untied_body_part_does_not_merge():
    # The body part the parallel pair holds is not tied to the guide: the
    # pair is not between the same two groups, so it cannot stop the turn.
    model = build_model(_graph(tie_body=False))
    moving = _moving(model)
    assert [j.jtype for j in moving] == ["revolute"]
    assert {moving[0].parent, moving[0].child} == {"shaft", "guide"}
