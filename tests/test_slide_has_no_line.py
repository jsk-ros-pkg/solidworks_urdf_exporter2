"""A slide between plane mates has a direction but no line of its own.

Two jaws of one gripper sub-assembly each slide between the housing's top
face and a side guide of their own.  The slide's reference point used to be
read as its line: when the top-face mate came first, both jaws got the same
point, looked coaxial, and the second was fixed as a "coaxial support
bearing".  Neither jaw may depend on the order of its mates, while a real
support bearing on a hinge's line is still fixed.
"""

import itertools

import numpy as np
from test_classify_geo import O, X, Z, coinc_planes, conc, dup
from test_expand import _comp, _edge

from sw2robot.exporter.mate_relation import (
    LinelessAxis,
    axis_has_line,
    classify_edge_geo,
)
from sw2robot.exporter.model import build_model
from sw2robot.exporter.modelparts.solver import _demote_coaxial_duplicates
from sw2robot.exporter.state import GraphState, SubGraph

TOP = [0.0, 0.0, 0.02]


def _jaw_mates(side, order):
    pair = [coinc_planes(TOP, Z), coinc_planes([side * 0.015, 0, 0], X)]
    return dup(*(pair[i] for i in order))


def _graph(order_left, order_right):
    sub = SubGraph(
        components=[_comp("housing-1", "housing_1"),
                    _comp("left-1", "left_1", xyz=(-0.015, 0, 0.02)),
                    _comp("right-1", "right_1", xyz=(0.015, 0, 0.02))],
        edges=[_edge("housing-1", "left-1", _jaw_mates(-1, order_left)),
               _edge("housing-1", "right-1", _jaw_mates(1, order_right))],
        ground=["housing-1"])
    inst = _comp("gripper-1", "gripper_1", xyz=(0.1, 0, 0), sub=True,
                 path="X:/fake/gripper.SLDASM")
    base = _comp("base-1", "base_1")
    mount = _edge("base-1", "gripper-1",
                  dup(conc([0.11, 0, 0], Z), conc([0.09, 0, 0], Z),
                      coinc_planes([0.1, 0, 0], Z)))
    for g in mount.mates:
        g.owners = ["base-1", "gripper-1/housing-1"]
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=[base, inst], edges=[mount],
                      ground=["base-1"],
                      subassemblies={"X:/fake/gripper.SLDASM": sub})


def test_a_plane_slide_has_no_line():
    jt, ax, _ = classify_edge_geo(_jaw_mates(1, (0, 1)))
    assert jt == "prismatic" and isinstance(ax, LinelessAxis)
    assert not axis_has_line(ax)
    assert axis_has_line((np.zeros(3), np.array(Z)))


def test_both_jaws_slide_whatever_the_order_of_their_mates():
    orders = list(itertools.permutations(range(2)))
    for ol, orr in itertools.product(orders, orders):
        model = build_model(_graph(ol, orr))
        jaws = {j.child: j.jtype for j in model.joints
                if "left" in j.child or "right" in j.child}
        assert len(jaws) == 2, (ol, orr, jaws)
        assert set(jaws.values()) == {"prismatic"}, (ol, orr, jaws)


def test_a_support_bearing_on_a_hinge_line_is_still_fixed():
    def m(r):
        c = conc(O, Z)
        c["radii"] = [r, r]
        return {"mates": [c]}
    hinge = (np.zeros(3), np.array(Z))
    flange = (np.array([0, 0, -0.01]), np.array(Z))
    edge = {("u/case", "u/horn"): ("revolute", hinge, "geo:"),
            ("u/case", "u/flange"): ("revolute", flange, "geo:")}
    adj = {("u/case", "u/horn"): m(0.01), ("u/case", "u/flange"): m(0.004)}
    demoted = _demote_coaxial_duplicates(edge, adj)
    assert list(demoted) == [("u/case", "u/flange")]
    assert edge[("u/case", "u/flange")][0] == "fixed"
