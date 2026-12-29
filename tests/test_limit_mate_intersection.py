"""A joint's range is what every limit mate acting on it allows.

A horn turns on a case with its own limit mate; an arm screwed to the horn
has a second, tighter limit mate to the base.  Both hold in the CAD, so the
joint's range is their intersection, each end recording its mate.
"""
import contextlib
import io
import math

import numpy as np
import pytest

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    LimitJoint,
    MateEdge,
)


def _comp(name, xyz=(0, 0, 0), fixed=False):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(name=name, link_name=name,
                          world=[float(x) for x in w.flatten()], fixed=fixed)


OWN, ARM, PLATE = "horn <-> case", "arm <-> base", "plate <-> base"


def _graph(own=(-90, 90), carried=((-30, 45),)):
    comps = [_comp("base", fixed=True), _comp("case", (0, 0, 0.1)),
             _comp("horn", (0, 0, 0.2)), _comp("arm", (0.1, 0, 0.2)),
             _comp("plate", (0.2, 0, 0.2))]
    edges = [MateEdge(a="base", b="case", types=["LOCK"]),
             MateEdge(a="horn", b="case", types=["CONCENTRIC", "COINCIDENT"]),
             MateEdge(a="arm", b="horn", types=["LOCK"]),
             MateEdge(a="plate", b="arm", types=["LOCK"])]
    lims = []
    if own:
        lims.append(LimitJoint(a="horn", b="case", type="revolute",
                               axis_point=[0, 0, 0.2], axis_dir=[0, 0, 1],
                               lower=math.radians(own[0]),
                               upper=math.radians(own[1])))
    for part, (lo, up) in zip(("arm", "plate"), carried):
        lims.append(LimitJoint(a=part, b="base", type="revolute",
                               axis_point=[0, 0, 0.2], axis_dir=[0, 0, 1],
                               lower=math.radians(lo), upper=math.radians(up)))
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=comps, edges=edges, ground=["base"],
                      limit_joints=lims)


def _config():
    return {"base": "base", "joints": [
        {"parent": "case", "child": "horn", "type": "revolute"}]}


def _horn(graph, config=None):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        model = build_model(graph, config=config)
    j = next(j for j in model.joints if j.jtype == "revolute")
    return j, out.getvalue()


@pytest.mark.parametrize("config", [None, _config()])
def test_own_and_carried_limit_mates_meet(config):
    j, _ = _horn(_graph(), config)
    assert math.degrees(j.lower) == pytest.approx(-30)
    assert math.degrees(j.upper) == pytest.approx(45)
    assert j.range_origin["lower"].get("mate") == ARM
    assert j.range_origin["upper"].get("mate") == ARM


def test_each_end_keeps_the_mate_it_came_from():
    j, _ = _horn(_graph(own=(-20, 90)), _config())
    assert math.degrees(j.lower) == pytest.approx(-20)
    assert math.degrees(j.upper) == pytest.approx(45)
    assert j.range_origin["lower"].get("mate") == OWN
    assert j.range_origin["upper"].get("mate") == ARM


def test_several_carried_mates_meet_whatever_their_order():
    j, _ = _horn(_graph(own=None, carried=((-30, 80), (-60, 45))), _config())
    assert math.degrees(j.lower) == pytest.approx(-30)
    assert math.degrees(j.upper) == pytest.approx(45)
    assert j.range_origin["lower"].get("mate") == ARM
    assert j.range_origin["upper"].get("mate") == PLATE


def test_disjoint_ranges_warn_and_keep_the_joints_own():
    j, log = _horn(_graph(own=(-90, -50), carried=((10, 45),)), _config())
    assert math.degrees(j.lower) == pytest.approx(-90)
    assert math.degrees(j.upper) == pytest.approx(-50)
    assert "warning" in log and ARM in log and OWN in log


def test_a_range_in_the_config_still_wins():
    cfg = _config()
    cfg["joints"][0].update(lower=-1.0, upper=1.0)
    j, _ = _horn(_graph(), cfg)
    assert (j.lower, j.upper) == pytest.approx((-1.0, 1.0))
