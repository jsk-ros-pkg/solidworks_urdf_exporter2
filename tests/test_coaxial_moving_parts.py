"""Riding one line inside an expanded sub-assembly is not being one joint.

``_demote_coaxial_duplicates`` keeps one edge per axis line inside an
expanded instance.  It used to fix every other edge of the same kind on that
line as a "coaxial support bearing", so the second jaw of a gripper on one
guide rod was fixed in the sub-assembly while it slid at the top level.  A
line is looked at as a whole: its edges stay movable as often as the bodies
on it that are not loose bearing parts need to move against each other, so
a ring between a shaft and a wheel stays fixed while two jaws both slide.
"""

import itertools

import numpy as np
import pytest
from test_classify_geo import O, X, Y, Z, coinc_planes, conc, dup, para_planes
from test_expand import _comp, _edge

from sw2robot.exporter import report
from sw2robot.exporter.mate_relation import mate_relation
from sw2robot.exporter.model import build_model
from sw2robot.exporter.modelparts.solver import _demote_coaxial_duplicates
from sw2robot.exporter.state import GraphState, SubGraph


def _jaw_mates():
    """A bore on the rod along x and a face that stops it turning."""
    return dup(conc(O, X), para_planes(Z))


def _gripper_parts(prefix=""):
    comps = [_comp(f"{prefix}housing-1", "housing_1"),
             _comp(f"{prefix}jaw-1", "jaw_1", xyz=(-0.02, 0, 0)),
             _comp(f"{prefix}jaw-2", "jaw_2", xyz=(0.02, 0, 0))]
    edges = [_edge("housing-1", "jaw-1", _jaw_mates()),
             _edge("housing-1", "jaw-2", _jaw_mates())]
    return comps, edges


def _jaw_types(model):
    return {j.child: j.jtype for j in model.joints if "jaw" in j.child}


def test_both_jaws_slide_at_the_top_level():
    comps, edges = _gripper_parts()
    model = build_model(GraphState(robot_name="t", source_assembly="t.SLDASM",
                                   components=comps, edges=edges,
                                   ground=["housing-1"]))
    assert set(_jaw_types(model).values()) == {"prismatic"}


def test_both_jaws_slide_in_an_expanded_sub_assembly():
    comps, edges = _gripper_parts()
    sub = SubGraph(components=comps, edges=edges, ground=["housing-1"])
    inst = _comp("gripper-1", "gripper_1", sub=True,
                 path="X:/fake/gripper.SLDASM")
    base = _comp("base-1", "base_1", xyz=(0, 0, -0.05))
    mount = _edge("base-1", "gripper-1",
                  dup(conc([0.01, 0, -0.03], Z), conc([-0.01, 0, -0.03], Z),
                      para_planes(X)))
    for g in mount.mates:
        g.owners = ["base-1", "gripper-1/housing-1"]
    model = build_model(GraphState(
        robot_name="t", source_assembly="t.SLDASM", components=[base, inst],
        edges=[mount], ground=["base-1"],
        subassemblies={"X:/fake/gripper.SLDASM": sub}))
    types = _jaw_types(model)
    assert len(types) == 2, types
    assert set(types.values()) == {"prismatic"}, types


def _rec(r=0.005):
    c = conc(O, Z)
    c["radii"] = [r, r]
    return {"mates": [c]}


LINE = (np.zeros(3), np.array(Z))


def _axis(z):
    return (np.array([0, 0, z]), np.array(Z))


def test_three_carriages_on_one_rod_all_slide():
    edge = {frozenset(("g/base", f"g/carriage{i}")):
            ("prismatic", _axis(0.01 * i), "geo:") for i in range(3)}
    adj = {k: _rec() for k in edge}
    assert _demote_coaxial_duplicates(edge, adj) == {}
    assert {v[0] for v in edge.values()} == {"prismatic"}


def test_far_side_flange_of_a_servo_is_one_joint_with_its_bearing():
    out = frozenset(("u/case", "u/horn"))
    far = frozenset(("u/case", "u/flange"))
    edge = {out: ("revolute", LINE, "geo:"),
            far: ("revolute", _axis(-0.02), "geo:"),
            frozenset(("u/horn", "u/arm")): ("fixed", None, "geo:"),
            frozenset(("u/flange", "u/arm")): ("fixed", None, "geo:")}
    adj = {k: _rec() for k in edge}
    adj[out] = _rec(0.01)
    assert list(_demote_coaxial_duplicates(edge, adj)) == [far]
    assert edge[out][0] == "revolute"


def test_a_bearing_ring_on_a_shaft_stays_fixed():
    shaft = frozenset(("m/base", "m/shaft"))
    ring = frozenset(("m/shaft", "m/ring"))
    edge = {shaft: ("revolute", LINE, "geo:"),
            ring: ("revolute", _axis(0.01), "geo:"),
            frozenset(("m/shaft", "m/plate")): ("fixed", None, "geo:")}
    adj = {k: _rec() for k in edge}
    adj[shaft] = _rec(0.01)
    assert list(_demote_coaxial_duplicates(edge, adj)) == [ring]


def _bolted(x=0.03):
    """Two bolts along z off the line: a part held off it."""
    return {"mates": [conc([x, y, 0], Z) for y in (-0.005, 0.005)]}


def test_two_fingers_with_parts_of_their_own_both_turn():
    edge = {frozenset(("h/base", "h/finger1")): ("revolute", LINE, "geo:"),
            frozenset(("h/base", "h/finger2")):
                ("revolute", _axis(0.01), "geo:"),
            frozenset(("h/finger1", "h/pad1")): ("fixed", None, "geo:"),
            frozenset(("h/finger2", "h/pad2")): ("fixed", None, "geo:"),
            frozenset(("h/base", "h/plate")): ("fixed", None, "geo:")}
    adj = {k: _rec() for k in edge}
    for i in (1, 2):                      # each pad bolted off the pin
        adj[frozenset((f"h/finger{i}", f"h/pad{i}"))] = _bolted()
    # the housing holding the pin is held off it too: no loose ring
    adj[frozenset(("h/base", "h/plate"))] = _bolted(-0.03)
    assert _demote_coaxial_duplicates(edge, adj) == {}


def _chain(names, radii, held_shaft=True):
    """Parts in a row on one line along z, each pair a hinge, the last one
    carrying a pad bolted off the line; the first (the shaft) held by a
    plate bolted off the line when ``held_shaft``."""
    edge, adj = {}, {}
    for i, (a, b) in enumerate(itertools.pairwise(names)):
        key = frozenset((f"m/{a}", f"m/{b}"))
        edge[key] = ("revolute", _axis(0.005 * i), "geo:")
        adj[key] = _rec(radii[i])
    pad = frozenset((f"m/{names[-1]}", "m/pad"))
    edge[pad] = ("fixed", None, "geo:")
    adj[pad] = _bolted()
    if held_shaft:
        plate = frozenset((f"m/{names[0]}", "m/plate"))
        edge[plate] = ("fixed", None, "geo:")
        adj[plate] = _bolted(-0.03)
    return edge, adj


def _movable(edge):
    return {k for k, (jt, _ax, _n) in edge.items() if jt != "fixed"}


@pytest.mark.parametrize("radii", [(0.004, 0.01), (0.01, 0.004)])
@pytest.mark.parametrize("held_shaft", [True, False])
def test_a_ring_between_a_shaft_and_a_wheel_is_one_hinge(radii, held_shaft):
    edge, adj = _chain(["shaft", "ring", "wheel"], radii, held_shaft)
    hinges = [k for k in edge if edge[k][0] == "revolute"]
    with report.collecting() as notes:
        demoted = _demote_coaxial_duplicates(edge, adj)
    kept = max(hinges, key=lambda k: adj[k]["mates"][0]["radii"][0])
    assert _movable(edge) == {kept}
    assert set(demoted) == set(hinges) - {kept}
    assert not [n for n in notes if "bearing ring" in n.message]


@pytest.mark.parametrize("radii", [(0.004, 0.006, 0.01), (0.01, 0.006, 0.004),
                                   (0.006, 0.01, 0.004)])
def test_a_ring_and_a_spacer_between_a_shaft_and_a_wheel_are_one_hinge(
        radii):
    edge, adj = _chain(["shaft", "ring", "spacer", "wheel"], radii)
    _demote_coaxial_duplicates(edge, adj)
    assert len(_movable(edge)) == 1


def test_a_ring_with_a_set_screw_between_a_shaft_and_a_wheel_is_one_hinge():
    edge, adj = _chain(["shaft", "ring", "wheel"], (0.004, 0.01))
    screw = frozenset(("m/ring", "m/screw"))
    edge[screw] = ("fixed", None, "geo:")
    adj[screw] = {"mates": [conc([0, 0.01, 0.01], Y)], "fastener": True}
    _demote_coaxial_duplicates(edge, adj)
    assert _movable(edge) == {frozenset(("m/ring", "m/wheel"))}


def test_two_fingers_each_on_its_own_ring_on_one_pin_are_two_hinges():
    edge = {frozenset(("h/base", "h/plate")): ("fixed", None, "geo:")}
    adj = {frozenset(("h/base", "h/plate")): _bolted(-0.03)}
    for i in (1, 2):
        rings = [frozenset(("h/base", f"h/ring{i}")),
                 frozenset((f"h/ring{i}", f"h/finger{i}"))]
        for j, key in enumerate(rings):
            edge[key] = ("revolute", _axis(0.01 * i), "geo:")
            adj[key] = _rec((0.004, 0.006)[j])
        pad = frozenset((f"h/finger{i}", f"h/pad{i}"))
        edge[pad] = ("fixed", None, "geo:")
        adj[pad] = _bolted()
    _demote_coaxial_duplicates(edge, adj)
    # each ring goes with one of its neighbours; each finger turns
    assert _movable(edge) == {frozenset(("h/ring1", "h/finger1")),
                              frozenset(("h/ring2", "h/finger2"))}


def test_a_ring_between_a_shaft_and_a_wheel_in_an_expanded_sub_assembly():
    hinge = (0, 0, 0)
    comps = [_comp("shaft-1", "shaft_1"), _comp("ring-1", "ring_1"),
             _comp("wheel-1", "wheel_1"),
             _comp("pad-1", "pad_1", xyz=(0, 0.03, 0))]
    bolts = dup(conc([0.01, 0.03, 0], Z), conc([-0.01, 0.03, 0], Z),
                coinc_planes([0, 0.03, 0], Z))
    edges = [_edge("shaft-1", "ring-1",
                   dup(conc(hinge, Z), coinc_planes([0, 0, 0.01], Z))),
             _edge("ring-1", "wheel-1",
                   dup(conc(hinge, Z), coinc_planes([0, 0, 0.02], Z))),
             _edge("wheel-1", "pad-1", bolts)]
    edges[0].mates[0].radii = [0.004, 0.004]
    edges[1].mates[0].radii = [0.01, 0.01]
    sub = SubGraph(components=comps, edges=edges, ground=["shaft-1"])
    inst = _comp("wheelset-1", "wheelset_1", sub=True,
                 path="X:/fake/wheelset.SLDASM")
    base = _comp("base-1", "base_1", xyz=(0, 0, -0.05))
    mount = _edge("base-1", "wheelset-1",
                  dup(conc([0.01, 0, -0.03], Z), conc([-0.01, 0, -0.03], Z),
                      coinc_planes([0, 0, -0.03], Z)))
    for g in mount.mates:
        g.owners = ["base-1", "wheelset-1/shaft-1"]
    model = build_model(GraphState(
        robot_name="t", source_assembly="t.SLDASM", components=[base, inst],
        edges=[mount], ground=["base-1"],
        subassemblies={"X:/fake/wheelset.SLDASM": sub}))
    movable = [(j.parent, j.child, j.jtype) for j in model.joints
               if j.jtype != "fixed"]
    assert [m[2] for m in movable] == ["revolute"], movable


def test_a_ring_on_a_shaft_of_the_assembly_above_is_no_second_hinge():
    # a wheel with a ring in each end; the shaft lies in the assembly above
    # and runs in ring 2, so that pair is the hinge of the wheel
    shaft = frozenset(("shaft", "m/ring2"))
    ends = [frozenset((f"m/ring{i}", "m/wheel")) for i in (1, 2)]
    edge = {k: ("revolute", _axis(0.005 * i), "geo:")
            for i, k in enumerate([shaft, *ends])}
    adj = {k: _rec() for k in edge}
    for a, b in (("m/wheel", "m/pad"), ("shaft", "plate")):
        key = frozenset((a, b))
        edge[key] = ("fixed", None, "geo:")
        adj[key] = _bolted()
    _demote_coaxial_duplicates(edge, adj)
    assert _movable(edge) == {shaft, ends[0]}


def _centred_faces(normal):
    """A WIDTH that centres two rings of this wheel on two of another one:
    a face of each, all with ``normal``."""
    return {"type": "WIDTH", "etypes": [3] * 4, "radii": [None] * 4,
            "points": [[0, 0, z] for z in (0.03, -0.03, 0.01, -0.01)],
            "dirs": [list(normal)] * 4,
            "owners": ["m/ring1", "m/ring2", "n/ring1", "n/ring2"]}


@pytest.mark.parametrize("normal, turns", [(Z, True), (X, None)])
def test_a_mate_between_more_parts_says_whether_it_leaves_a_turn(
        normal, turns):
    # faces across the axis stay where they are when a ring turns
    rel = mate_relation({"mates": [_centred_faces(normal)]})
    assert rel.geometry is None                 # it holds no pair
    assert rel.turns_about(LINE) is turns
    # any other mate that only relates motions is no answer
    gear = {"type": "GEAR", "etypes": [4, 4], "points": [O, X],
            "dirs": [Z, Z], "radii": [0.01, 0.01]}
    both = mate_relation({"mates": [_centred_faces(normal), gear]})
    assert both.turns_about(LINE) is None


def test_a_ring_centred_on_rings_of_another_wheel_is_no_second_hinge():
    # as above; a WIDTH between the rings of two wheels is filed under ring 2
    shaft = frozenset(("shaft", "m/ring2"))
    ends = [frozenset((f"m/ring{i}", "m/wheel")) for i in (1, 2)]
    edge = {k: ("revolute", _axis(0.005 * i), "geo:")
            for i, k in enumerate([shaft, *ends])}
    adj = {k: _rec() for k in edge}
    for a, b in (("m/wheel", "m/pad"), ("shaft", "plate")):
        key = frozenset((a, b))
        edge[key] = ("fixed", None, "geo:")
        adj[key] = _bolted()
    width = frozenset(("m/ring2", "n/ring2"))
    edge[width] = ("fixed", None, "geo:")
    adj[width] = {"mates": [_centred_faces(Z)]}
    _demote_coaxial_duplicates(edge, adj)
    assert _movable(edge) == {shaft, ends[0]}


def test_moving_parts_no_edge_of_the_line_joins_leave_it_one_hinge():
    # two wheels with pads, each on a ring of its own, nothing between them
    edge, adj = {}, {}
    for i in (1, 2):
        hinge = frozenset((f"m/ring{i}", f"m/wheel{i}"))
        pad = frozenset((f"m/wheel{i}", f"m/pad{i}"))
        edge[hinge], adj[hinge] = ("revolute", _axis(0.01 * i), "geo:"), _rec()
        edge[pad], adj[pad] = ("fixed", None, "geo:"), _bolted()
    _demote_coaxial_duplicates(edge, adj)
    assert _movable(edge) == {frozenset(("m/ring1", "m/wheel1"))}


def test_a_bearing_with_a_spacer_and_a_set_screw_stays_fixed():
    shaft = frozenset(("m/base", "m/shaft"))
    ring = frozenset(("m/shaft", "m/ring"))
    edge = {shaft: ("revolute", LINE, "geo:"),
            ring: ("revolute", _axis(0.01), "geo:"),
            frozenset(("m/ring", "m/spacer")): ("fixed", None, "geo:"),
            frozenset(("m/ring", "m/screw")): ("fixed", None, "geo:"),
            frozenset(("m/base", "m/plate")): ("fixed", None, "geo:")}
    adj = {k: _rec() for k in edge}
    adj[shaft] = _rec(0.01)
    adj[frozenset(("m/base", "m/plate"))] = {
        "mates": [conc([0.03, 0, 0], Z)]}
    # a set screw across the ring is a fastener, not a part it carries
    adj[frozenset(("m/ring", "m/screw"))] = {
        "mates": [conc([0, 0.01, 0.01], Y)], "fastener": True}
    assert list(_demote_coaxial_duplicates(edge, adj)) == [ring]


def test_two_bare_parts_on_one_pin_stay_as_before_and_are_reported():
    first = frozenset(("h/base", "h/arm"))
    second = frozenset(("h/base", "h/plate"))
    edge = {first: ("revolute", LINE, "geo:"),
            second: ("revolute", _axis(0.01), "geo:")}
    adj = {k: _rec() for k in edge}
    with report.collecting() as notes:
        assert list(_demote_coaxial_duplicates(edge, adj)) == [second]
    text = "\n".join(n.message for n in notes)
    assert "h/base -- h/plate" in text and "joints:" in text


def test_a_washer_resting_on_the_ring_leaves_the_ring_loose():
    edge, adj = _chain(["shaft", "ring", "wheel"], (0.004, 0.01))
    washer = frozenset(("m/ring", "m/washer"))
    edge[washer] = ("fixed", None, "geo:")
    # only a face across the line: the washer turns with the ring
    adj[washer] = {"mates": [coinc_planes([0, 0, 0.002], Z)]}
    _demote_coaxial_duplicates(edge, adj)
    assert _movable(edge) == {frozenset(("m/ring", "m/wheel"))}
