"""Hidden components that anchor a joint keep it (#422).

A hidden part can be the only mate partner of a moving part, e.g. a hidden
travel-limit slot holding a slider through a LimitDistance mate.  Dropping the
hidden part also drops that mate, so the slider loses its joint.  A hidden part
that anchors a joint stays as a geometry-free frame link instead; every other
hidden part is still dropped, so assemblies with many hidden parts do not gain
empty links.
"""
import numpy as np
from test_classify_geo import O, Z, coinc_planes, conc, dup
from test_expand import _comp as _xcomp
from test_expand import _edge
from test_limit_joints import _comp, _graph, _sub_slider_graph

from sw2robot.exporter import urdf_writer
from sw2robot.exporter.model import build_model, from_graph
from sw2robot.exporter.state import GraphState, LimitJoint, MateEdge, MateGeo


def _assert_frame_only(comp):
    assert comp.frame_only
    xml = urdf_writer._link_xml(comp)
    assert "<visual" not in xml
    assert "<collision" not in xml
    assert "<inertial" not in xml


def test_hidden_subassembly_ground_still_anchors_limit_slider():
    g = _sub_slider_graph()
    g.hidden = ["module-1/case-1"]
    model = build_model(GraphState.model_validate_json(g.model_dump_json()))
    j = next(j for j in model.joints if j.child == "module_1__slider_1")
    assert j.jtype == "prismatic"
    np.testing.assert_allclose([round(x) for x in j.axis], [-1, 0, 0])
    assert abs(j.lower + 0.05) < 1e-9 and abs(j.upper - 0.15) < 1e-9
    _assert_frame_only(next(c for c in model.components
                            if c.name == "module-1/case-1"))


def test_hidden_top_level_part_still_anchors_limit_slider():
    lj = LimitJoint(a="slider", b="base", type="prismatic",
                    axis_point=[0, 0, 0], axis_dir=[0, 1, 0],
                    lower=-0.05, upper=0.15)
    g = _graph(lj)
    g.hidden = ["base"]
    model = build_model(g)
    j = next(j for j in model.joints if j.child == "slider")
    assert j.jtype == "prismatic"
    _assert_frame_only(next(c for c in model.components if c.name == "base"))


def test_hidden_part_without_a_moving_mate_stays_dropped():
    # a hidden bracket bolted (fixed) to the hidden case anchors no joint, so
    # it is still dropped while the case that holds the slider is kept
    g = _sub_slider_graph()
    sub = g.subassemblies["module.SLDASM"]
    sub.components.append(_comp("bracket-1", (0, -0.03, 0)))
    bolt = [MateGeo(type="CONCENTRIC", etypes=[4, 4],
                    points=[[x, -0.03, 0]] * 2, dirs=[[0, 0, 1]] * 2,
                    radii=[0.002, 0.002]) for x in (-0.01, 0.01)]
    face = MateGeo(type="COINCIDENT", etypes=[3, 3],
                   points=[[0, -0.03, 0]] * 2, dirs=[[0, 0, 1]] * 2,
                   radii=[None, None])
    sub.edges.append(MateEdge(a="case-1", b="bracket-1",
                              types=["CONCENTRIC", "CONCENTRIC", "COINCIDENT"],
                              mates=[*bolt, face]))
    g.hidden = ["module-1/case-1", "module-1/bracket-1"]
    g = GraphState.model_validate_json(g.model_dump_json())
    comps, _, _ = from_graph(g)
    names = {c.name for c in comps}
    assert "module-1/case-1" in names
    assert "module-1/bracket-1" not in names
    model = build_model(g)
    j = next(j for j in model.joints if j.child == "module_1__slider_1")
    assert j.jtype == "prismatic"


def _bolted(a, b, x):
    return _edge(a, b, dup(conc([x + 0.01, 0, 0], Z), conc([x - 0.01, 0, 0], Z),
                           coinc_planes([x, 0, 0], Z)))


def test_hidden_moving_part_without_visible_support_stays_dropped():
    # a stowed arm hinged on the visible base, with a hidden gripper bolted to
    # it: the arm is the moving side and holds nothing visible, so both stay
    # dropped instead of becoming an empty revolute link
    base = _xcomp("base", "base")
    base.fixed = True
    arm = _xcomp("arm", "arm", xyz=(0, 0, 0.02))
    grip = _xcomp("grip", "grip", xyz=(0.1, 0, 0.02))
    g = GraphState(robot_name="t", source_assembly="t.SLDASM",
                   components=[base, arm, grip],
                   edges=[_edge("base", "arm", dup(conc(O, Z),
                                                   coinc_planes([0, 0, 0.02], Z))),
                          _bolted("arm", "grip", 0.1)],
                   ground=["base"], hidden=["arm", "grip"])
    names = {c.name for c in from_graph(g)[0]}
    assert "arm" not in names
    assert "grip" not in names


def test_hidden_support_through_a_dropped_hidden_part_does_not_count():
    # the hidden slot holds the visible cart, but its only other mate is to a
    # hidden bracket that anchors nothing; with the bracket dropped the slot
    # would be a bare leaf, so it is dropped too
    base = _comp("base")
    base.fixed = True
    cart = _comp("cart", (0.1, 0, 0))
    slot = _comp("slot", (0.1, 0, 0))
    bracket = _comp("bracket", (0.2, 0, 0))
    lj = LimitJoint(a="cart", b="slot", type="prismatic",
                    axis_point=[0, 0, 0], axis_dir=[0, 1, 0],
                    lower=-0.05, upper=0.15)
    g = GraphState(robot_name="t", source_assembly="t.SLDASM",
                   components=[base, cart, slot, bracket],
                   edges=[MateEdge(a="cart", b="slot", types=["DISTANCE"]),
                          _bolted("slot", "bracket", 0.2)],
                   ground=["base"], hidden=["slot", "bracket"],
                   limit_joints=[lj])
    names = {c.name for c in from_graph(g)[0]}
    assert "slot" not in names
    assert "bracket" not in names


def _joint_rows(model):
    return sorted((j.parent, j.child, j.jtype) for j in model.joints)


def test_hidden_pin_through_a_visible_hinge_stays_dropped():
    # the arm already turns on the visible base; the hidden pin through both
    # anchors nothing, and keeping it would weld the arm through the pin
    base = _xcomp("base", "base")
    base.fixed = True
    arm = _xcomp("arm", "arm", xyz=(0, 0, 0.02))
    pin = _xcomp("pin", "pin")
    g = GraphState(robot_name="t", source_assembly="t.SLDASM",
                   components=[base, arm, pin],
                   edges=[_edge("base", "arm", dup(conc(O, Z),
                                                   coinc_planes([0, 0, 0.02], Z))),
                          _edge("pin", "base", dup(conc(O, Z),
                                                   coinc_planes(O, Z))),
                          _edge("pin", "arm", dup(conc(O, Z)))],
                   ground=["base"], hidden=["pin"])
    model = build_model(g)
    assert {c.name for c in model.components} == {"base", "arm"}
    assert _joint_rows(model) == [("base", "arm", "revolute")]


def test_hidden_screw_through_bolted_plates_stays_dropped():
    # a hidden screw is welded like any fastener, so it anchors no joint
    base = _xcomp("base", "base")
    base.fixed = True
    plate = _xcomp("plate", "plate", xyz=(0, 0, 0.01))
    screw = _xcomp("screw", "screw", xyz=(0.01, 0, 0))
    g = GraphState(robot_name="t", source_assembly="t.SLDASM",
                   components=[base, plate, screw],
                   edges=[_bolted("base", "plate", 0.0),
                          _edge("screw", "base", dup(conc([0.01, 0, 0], Z),
                                                     coinc_planes([0.01, 0, 0], Z))),
                          _edge("screw", "plate", dup(conc([0.01, 0, 0], Z)))],
                   ground=["base"], hidden=["screw"])
    model = build_model(g)
    assert {c.name for c in model.components} == {"base", "plate"}
    assert _joint_rows(model) == [("base", "plate", "fixed")]


def test_hidden_slot_held_through_a_hidden_fixed_rail_keeps_the_slider():
    # the slot is held only through the hidden rail it is bolted to; both stay
    # as frame-only links so the cart keeps its limit-mate slide
    base = _comp("base")
    base.fixed = True
    rail = _comp("rail", (0.1, 0, 0))
    rail.fixed = True
    slot = _comp("slot", (0.1, 0, 0))
    cart = _comp("cart", (0.1, 0, 0))
    lj = LimitJoint(a="cart", b="slot", type="prismatic",
                    axis_point=[0, 0, 0], axis_dir=[0, 1, 0],
                    lower=-0.05, upper=0.15)
    g = GraphState(robot_name="t", source_assembly="t.SLDASM",
                   components=[base, rail, slot, cart],
                   edges=[MateEdge(a="cart", b="slot", types=["DISTANCE"]),
                          _bolted("slot", "rail", 0.1)],
                   ground=["base", "rail"], hidden=["slot", "rail"],
                   limit_joints=[lj])
    model = build_model(g)
    j = next(j for j in model.joints if j.child == "cart")
    assert j.jtype == "prismatic"
    for name in ("slot", "rail"):
        _assert_frame_only(next(c for c in model.components if c.name == name))


def _hinge(a, b, p):
    return _edge(a, b, dup(conc(p, Z), coinc_planes(p, Z)))


def _slide_x(a, b, p):
    # two face pairs leave only travel along x
    return _edge(a, b, dup(coinc_planes(p, Z), coinc_planes(p, [0.0, 1.0, 0.0])))


def _joint_of(model, child):
    return next(j for j in model.joints if j.child == child)


def test_hidden_axle_keeps_the_hinge_of_an_arm_that_carries_a_slider():
    # the arm turns on a hidden axle bolted to the base and carries a cart;
    # the cart moving on the arm does not hold the arm, so the axle stays
    base = _xcomp("base", "base")
    base.fixed = True
    axle = _xcomp("axle", "axle", xyz=(0.05, 0, 0))
    arm = _xcomp("arm", "arm", xyz=(0.05, 0, 0.02))
    cart = _xcomp("cart", "cart", xyz=(0.1, 0, 0.03))
    g = GraphState(robot_name="t", source_assembly="t.SLDASM",
                   components=[base, axle, arm, cart],
                   edges=[_bolted("base", "axle", 0.05),
                          _hinge("axle", "arm", [0.05, 0, 0.02]),
                          _slide_x("arm", "cart", [0.1, 0, 0.03])],
                   ground=["base"], base="base", hidden=["axle"])
    model = build_model(g)
    assert _joint_of(model, "arm").jtype == "revolute"
    assert _joint_of(model, "cart").jtype == "prismatic"
    assert _joint_of(model, "cart").parent == "arm"
    _assert_frame_only(next(c for c in model.components if c.name == "axle"))


def test_a_part_hanging_on_the_hidden_part_does_not_hold_it():
    # base -bolted- hidden rail -bolted- hidden axle; an arm turns and a cart
    # slides on the axle.  Neither holds the axle, so the rail that does is
    # kept too.  (The cart sits nearest the base: re-attached by a guess, it
    # was welded there and the axle slid on it, carrying the arm.)
    base = _xcomp("base", "base")
    base.fixed = True
    rail = _xcomp("rail", "rail", xyz=(0.05, 0, 0))
    axle = _xcomp("axle", "axle", xyz=(0.05, 0, 0.01))
    arm = _xcomp("arm", "arm", xyz=(0.05, 0, 0.02))
    cart = _xcomp("cart", "cart", xyz=(0.001, 0, 0.0))
    g = GraphState(robot_name="t", source_assembly="t.SLDASM",
                   components=[base, rail, axle, arm, cart],
                   edges=[_bolted("base", "rail", 0.05),
                          _edge("rail", "axle", dup(
                              conc([0.06, 0, 0.01], Z), conc([0.04, 0, 0.01], Z),
                              coinc_planes([0.05, 0, 0.01], Z))),
                          _hinge("axle", "arm", [0.05, 0, 0.02]),
                          _slide_x("axle", "cart", [0.001, 0, 0.0])],
                   ground=["base"], base="base", hidden=["rail", "axle"])
    model = build_model(g)
    rows = {(j.parent, j.child, j.jtype) for j in model.joints}
    assert rows == {("base", "rail", "fixed"), ("rail", "axle", "fixed"),
                    ("axle", "arm", "revolute"), ("axle", "cart", "prismatic")}
    for name in ("rail", "axle"):
        _assert_frame_only(next(c for c in model.components if c.name == name))


def test_a_part_bolted_to_a_hidden_bracket_moves_with_it():
    # a block bolted to a hidden bracket on a hinged arm: the bracket is all
    # that holds the block, so it stays (frame-only) and the block turns with
    # the arm instead of being welded to the base as a mate-less island
    base = _xcomp("base", "base")
    base.fixed = True
    arm = _xcomp("arm", "arm", xyz=(0, 0, 0.02))
    bracket = _xcomp("bracket", "bracket", xyz=(0.05, 0, 0.03))
    block = _xcomp("block", "block", xyz=(0.05, 0, 0.04))
    g = GraphState(robot_name="t", source_assembly="t.SLDASM",
                   components=[base, arm, bracket, block],
                   edges=[_hinge("base", "arm", [0, 0, 0.02]),
                          _edge("arm", "bracket", dup(
                              conc([0.06, 0, 0.03], Z), conc([0.04, 0, 0.03], Z),
                              coinc_planes([0.05, 0, 0.03], Z))),
                          _edge("bracket", "block", dup(
                              conc([0.06, 0, 0.04], Z), conc([0.04, 0, 0.04], Z),
                              coinc_planes([0.05, 0, 0.04], Z)))],
                   ground=["base"], base="base", hidden=["bracket"])
    model = build_model(g)
    rows = {(j.parent, j.child, j.jtype) for j in model.joints}
    assert rows == {("base", "arm", "revolute"), ("arm", "bracket", "fixed"),
                    ("bracket", "block", "fixed")}
    _assert_frame_only(next(c for c in model.components
                            if c.name == "bracket"))


def test_a_hidden_bracket_bolted_to_the_base_leaves_no_empty_link():
    # a block bolted to a hidden bracket that is bolted to the base: the block
    # sits rigidly on the base either way, so it is locked there at its own
    # pose and the bracket is dropped instead of kept as an empty link
    base = _xcomp("base", "base")
    base.fixed = True
    bracket = _xcomp("bracket", "bracket", xyz=(0.05, 0, 0.01))
    block = _xcomp("block", "block", xyz=(0.05, 0, 0.02))
    g = GraphState(robot_name="t", source_assembly="t.SLDASM",
                   components=[base, bracket, block],
                   edges=[_edge("base", "bracket", dup(
                              conc([0.06, 0, 0.01], Z), conc([0.04, 0, 0.01], Z),
                              coinc_planes([0.05, 0, 0.01], Z))),
                          _edge("bracket", "block", dup(
                              conc([0.06, 0, 0.02], Z), conc([0.04, 0, 0.02], Z),
                              coinc_planes([0.05, 0, 0.02], Z)))],
                   ground=["base"], base="base", hidden=["bracket"])
    model = build_model(g)
    assert {c.name for c in model.components} == {"base", "block"}
    assert _joint_rows(model) == [("base", "block", "fixed")]
    np.testing.assert_allclose(_joint_of(model, "block").xyz, [0.05, 0, 0.02],
                               atol=1e-9)
