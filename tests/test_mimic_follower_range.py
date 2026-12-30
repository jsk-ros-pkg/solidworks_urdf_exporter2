"""A mimic follower's stated range limits its leader, whichever leads.

Two racks on one pinion: the build makes one jaw a ``<mimic>`` of the other,
taking the first name as the leader.  A limit mate on the follower jaw was
lost: the follower's range was overwritten with the leader's placeholder
+-50 mm times the multiplier.  ``couple_mimic_ranges`` is the one place that
makes a mimic chain's ranges agree.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from sw2robot.exporter import report
from sw2robot.exporter.joint_types import (
    RANGE_COMPUTED,
    RANGE_CONFIG,
    RANGE_LIMIT_MATE,
    RANGE_SW2URDF,
    placeholder_origin,
    range_origin,
)
from sw2robot.exporter.model import build_model
from sw2robot.exporter.modelparts import assemble
from sw2robot.exporter.modelparts.loops import couple_mimic_ranges
from sw2robot.exporter.modelparts.records import Joint
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    LimitJoint,
    MateEdge,
    MateGeo,
)

CYL, PLANE = 4, 3


def _comp(name, xyz=(0, 0, 0), fixed=False):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(name=name, link_name=name, is_subassembly=False,
                          world=[float(x) for x in w.flatten()], fixed=fixed)


def _geo(mtype, ents):
    return MateGeo(type=mtype, etypes=[e[0] for e in ents],
                   points=[list(map(float, e[1])) for e in ents],
                   dirs=[list(map(float, e[2])) for e in ents],
                   radii=[None] * len(ents))


def _edge(a, b, mates, **kw):
    return MateEdge(a=a, b=b, types=[m.type for m in mates], mates=mates,
                    **kw)


def _plane(mtype, p, n):
    return _geo(mtype, [(PLANE, p, n), (PLANE, p, n)])


def _rail(a, b, y):
    """``b`` slides along z on ``a``: two plane mates."""
    return _edge(a, b, [_plane("COINCIDENT", [0, y, 0], [1, 0, 0]),
                        _plane("DISTANCE", [0, y, 0], [0, 1, 0])])


def _gripper(limited, other):
    """``base`` holds a ``pinion``; jaws ``limited`` (y=-0.05, with a limit
    mate -10 .. 15 mm) and ``other`` (y=+0.05) are racks on it."""
    comps = [_comp("base", fixed=True), _comp("pinion"),
             _comp(limited, (0, -0.05, 0)), _comp(other, (0, 0.05, 0))]
    edges = [
        _edge("base", "pinion",
              [_geo("CONCENTRIC", [(CYL, [0, 0, 0], [1, 0, 0])] * 2),
               _plane("COINCIDENT", [0, 0, 0], [1, 0, 0])],
              axis_point=[0.0, 0.0, 0.0], axis_dir=[1.0, 0.0, 0.0]),
        _rail("base", limited, -0.05), _rail("base", other, 0.05)]
    for jaw, y in ((limited, -0.05), (other, 0.05)):
        edges.append(_edge("pinion", jaw, [_geo(
            "RACKPINION", [(CYL, [0, 0, 0], [1, 0, 0]),
                           (PLANE, [0, y, 0], [0, 0, 1])])]))
    lj = LimitJoint(a="base", b=limited, type="prismatic",
                    axis_point=[0, -0.05, 0], axis_dir=[0, 0, 1],
                    lower=-0.01, upper=0.015)
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=comps, edges=edges, ground=["base"],
                      limit_joints=[lj])


def _jaw(model, name):
    return next(j for j in model.joints if j.child == name)


@pytest.mark.parametrize("limited,other", [("plate", "arm"),
                                           ("arm", "plate")])
def test_limit_of_either_rack_bounds_both(limited, other):
    model = build_model(_gripper(limited, other))
    lim, oth = _jaw(model, limited), _jaw(model, other)
    assert (lim.mimic is None) != (oth.mimic is None)
    assert lim.jtype == oth.jtype == "prismatic"
    lead, fol = (oth, lim) if lim.mimic else (lim, oth)
    mult = fol.mimic["multiplier"]
    assert abs(mult) == pytest.approx(1.0)
    # the limit mate's own joint keeps its stop
    assert (lim.lower, lim.upper) == pytest.approx((-0.01, 0.015))
    assert lim.range_origin["lower"]["source"] == RANGE_LIMIT_MATE
    assert lim.range_origin["upper"]["source"] == RANGE_LIMIT_MATE
    # and the coupling carries it to the other jaw
    assert sorted((mult * lead.lower, mult * lead.upper)) == pytest.approx(
        [fol.lower, fol.upper])
    assert oth.upper - oth.lower == pytest.approx(0.025)


def _joint(name, lower, upper, origin, mimic=None, jtype="revolute"):
    return Joint(name=name, parent="base", child=name, jtype=jtype,
                 lower=lower, upper=upper, range_origin=origin, mimic=mimic)


def test_chain_and_several_followers_limit_the_leader():
    lead = _joint("arm", -3.141592, 3.141592, placeholder_origin())
    # x -2 with a stated 0 .. 1 -> leader -0.5 .. 0
    mid = _joint("plate", 0.0, 1.0, range_origin(RANGE_CONFIG),
                 {"joint": "arm", "multiplier": -2.0, "offset": 0.0})
    # x 1 of plate, stated upper only -> plate <= 0.4 -> leader >= -0.2
    tip = _joint("tip", -9.0, 0.4,
                 {"lower": {"source": "computed"},
                  "upper": {"source": "config"}},
                 {"joint": "plate", "multiplier": 1.0, "offset": 0.0})
    couple_mimic_ranges([lead, mid, tip])
    assert (lead.lower, lead.upper) == pytest.approx((-0.2, 0.0))
    assert lead.range_origin["lower"]["source"] == RANGE_CONFIG
    # stated ends stay as stated; the rest is what the leader drives
    assert (mid.lower, mid.upper) == (0.0, 1.0)
    assert (tip.lower, tip.upper) == pytest.approx((0.0, 0.4))
    assert tip.range_origin["lower"]["source"] == "computed"


def test_placeholder_follower_narrows_nothing():
    lead = _joint("arm", -0.5, 0.5, range_origin(RANGE_CONFIG))
    fol = _joint("plate", -3.141592, 3.141592, placeholder_origin(),
                 {"joint": "arm", "multiplier": 3.0, "offset": 0.0})
    couple_mimic_ranges([lead, fol])
    assert (lead.lower, lead.upper) == (-0.5, 0.5)


def test_disjoint_ranges_are_reported():
    lead = _joint("arm", 0.0, 0.5, range_origin(RANGE_CONFIG))
    fol = _joint("plate", 0.0, 1.0, range_origin(RANGE_CONFIG),
                 {"joint": "arm", "multiplier": -1.0, "offset": 0.0})
    with report.collecting() as notes:
        couple_mimic_ranges([lead, fol])
    assert any("no motion in common" in n.message for n in notes)
    assert (lead.lower, lead.upper) == (0.0, 0.5)


def _sw2urdf_pair():
    """A revolute ``arm`` and a slide ``plate`` x 0.011 on it, both ranges
    as an SW2URDF add-in configuration authored them."""
    lead = _joint("arm", -2.356, 2.356, range_origin(RANGE_SW2URDF))
    fol = _joint("plate", -0.015, 0.015, range_origin(RANGE_SW2URDF),
                 {"joint": "arm", "multiplier": 0.011, "offset": 0.0},
                 jtype="prismatic")
    return SimpleNamespace(joints=[lead, fol]), lead, fol


@pytest.mark.parametrize("compat", [False, True])
def test_sw2urdf_compat_keeps_the_add_in_range(compat):
    model, lead, fol = _sw2urdf_pair()
    assemble.resolve_joint_names(model, None, set(), sw2_compat=compat)
    if compat:
        # sw2urdf_compat reproduces the add-in's own export
        assert (lead.lower, lead.upper) == (-2.356, 2.356)
    else:
        assert (lead.lower, lead.upper) == pytest.approx(
            (-0.015 / 0.011, 0.015 / 0.011))
    assert lead.range_origin == range_origin(RANGE_SW2URDF)
    assert (fol.lower, fol.upper) == (-0.015, 0.015)


def _hinge(a, b, p):
    """``b`` turns on ``a`` about z through ``p``."""
    return _edge(a, b, [_geo("CONCENTRIC", [(CYL, p, [0, 0, 1])] * 2),
                        _geo("COINCIDENT", [(PLANE, p, [0, 0, 1])] * 2)],
                 axis_point=[float(x) for x in p], axis_dir=[0.0, 0.0, 1.0])


def _four_bar(limits=()):
    """A crank-rocker: ``base`` holds ``arm`` and ``plate``, ``link`` joins
    them; its coupling is no line, so the build fits a polynomial."""
    a, b, c, d = (0, 0, 0), (0.4, 0.4, 0), (1.2, 0.7, 0), (1.5, 0, 0)
    comps = [_comp("base", fixed=True), _comp("arm", a), _comp("link", b),
             _comp("plate", c)]
    edges = [_hinge("base", "arm", a), _hinge("arm", "link", b),
             _hinge("link", "plate", c), _hinge("plate", "base", d)]
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=comps, edges=edges, ground=["base"],
                      limit_joints=list(limits))


def _ranges(model):
    return {j.name: (j.lower, j.upper) for j in model.joints
            if j.jtype != "fixed"}


def _uncoupled(graph, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(assemble, "couple_mimic_ranges", lambda *a, **k: None)
        return build_model(graph)


def test_four_bar_follower_keeps_its_sampled_swing(monkeypatch):
    model = build_model(_four_bar())
    followers = [j for j in model.joints if j.mimic]
    assert len(followers) == 2
    assert all(j.mimic.get("poly") for j in followers)
    assert all(j.range_origin == range_origin(RANGE_COMPUTED)
               for j in followers)
    # the swing the build sampled over the leader's arc, to the last digit
    assert _ranges(model) == _ranges(_uncoupled(_four_bar(), monkeypatch))


def test_four_bar_narrowed_leader_narrows_its_followers(monkeypatch):
    stop = LimitJoint(a="base", b="plate", type="revolute",
                      axis_point=[1.5, 0, 0], axis_dir=[0, 0, 1],
                      lower=0.0, upper=0.3)
    model = build_model(_four_bar([stop]))
    free = _ranges(_uncoupled(_four_bar(), monkeypatch))
    lead = next(j for j in model.joints if j.jtype != "fixed"
                and not j.mimic)
    plate = _jaw(model, "plate")
    link = _jaw(model, "link")
    assert (plate.lower, plate.upper) == (0.0, 0.3)
    # the plate's stop narrows the leader ...
    lo, hi = free[lead.name]
    assert lo <= lead.lower < lead.upper <= hi
    assert lead.upper - lead.lower < hi - lo - 0.1
    assert lead.range_origin["lower"]["source"] == RANGE_LIMIT_MATE
    # ... and with it the computed swing of the other follower
    lo, hi = free[link.name]
    assert lo <= link.lower < link.upper <= hi
    assert link.upper - link.lower < hi - lo - 0.1
    assert link.range_origin == range_origin(RANGE_COMPUTED)
