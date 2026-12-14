"""One policy keeps a sub-assembly instance whole or expands it.

The graph is synthetic: a fixed ``base`` and four sub-assembly instances,

- ``servo-1``: a case and a horn on a hinge (a 5 mm boss), so it moves inside;
- ``bracket-1``: two plates with no mate between them, rigid inside;
- ``empty-1``: its one part is suppressed;
- ``ghost-1``: its file has no sub-graph in the graph.
"""
import numpy as np
import pytest

from sw2robot.exporter.model import build_model
from sw2robot.exporter.representation import (
    EXPAND,
    HELD,
    MOVES,
    NO_EXPAND,
    NO_INTERNALS,
    NO_LOADED_PARTS,
    RIGID,
    RepresentationPolicy,
)
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    MateEdge,
    MateGeo,
    SubGraph,
)

Z = [0.0, 0.0, 1.0]
O = [0.0, 0.0, 0.0]
CYL, PLANE = 4, 3


def _comp(name, xyz=(0, 0, 0), part_path=None):
    w = np.eye(4)
    w[:3, 3] = xyz
    c = ComponentState(name=name, link_name=name.replace("-", "_"),
                       world=[float(x) for x in w.flatten()], fixed=False)
    if part_path:
        c.is_subassembly = True
        c.part_path = part_path
    return c


def _hinge(a, b, radius, face=True):
    """A boss of ``radius`` in a bore; with ``face``, a face against a face
    too, so only the turn is free."""
    mates = [MateGeo(type="CONCENTRIC", etypes=[CYL, CYL], points=[O, O],
                     dirs=[Z, Z], radii=[radius, radius])]
    if face:
        mates.append(MateGeo(type="COINCIDENT", etypes=[PLANE, PLANE],
                             points=[O, O], dirs=[Z, Z], radii=[None, None]))
    return MateEdge(a=a, b=b, types=[m.type for m in mates], mates=mates)


def _graph():
    case, horn = _comp("case-1"), _comp("horn-1")
    case.fixed = True
    servo = SubGraph(components=[case, horn],
                     edges=[_hinge("case-1", "horn-1", 0.005)],
                     ground=["case-1"])
    p1, p2 = _comp("plate-1"), _comp("plate-2", (0, 0, 0.01))
    p1.fixed = True
    bracket = SubGraph(components=[p1, p2], edges=[], ground=["plate-1"])
    empty = SubGraph(components=[_comp("gone-1")], edges=[], ground=[])
    base = _comp("base")
    base.fixed = True
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[base, _comp("servo-1", (0.1, 0, 0), "servo.SLDASM"),
                    _comp("bracket-1", (0.2, 0, 0), "bracket.SLDASM"),
                    _comp("empty-1", (0.3, 0, 0), "empty.SLDASM"),
                    _comp("ghost-1", (0.4, 0, 0), "ghost.SLDASM")],
        edges=[], ground=["base"], hidden=["empty-1/gone-1"],
        subassemblies={"servo.SLDASM": servo, "bracket.SLDASM": bracket,
                       "empty.SLDASM": empty})


def _reasons(policy):
    return {name: policy.decide(name).reason
            for name in ("servo-1", "bracket-1", "empty-1", "ghost-1")}


def test_with_nothing_named_it_expands_what_moves_inside():
    policy = RepresentationPolicy.from_config(_graph(), None)
    assert _reasons(policy) == {
        "servo-1": MOVES, "bracket-1": RIGID,
        "empty-1": NO_LOADED_PARTS, "ghost-1": NO_INTERNALS}
    assert policy.decide("servo-1").expand
    assert policy.decide("bracket-1").whole


def test_the_build_expands_what_the_policy_expands():
    graph = _graph()
    policy = RepresentationPolicy.from_config(graph, None)
    links = {c.link_name for c in build_model(graph).components}
    for name in ("servo-1", "bracket-1", "empty-1", "ghost-1"):
        link = name.replace("-", "_")
        assert (link not in links) == policy.decide(name).expand, name


def test_config_names_win_over_what_moves():
    policy = RepresentationPolicy.from_config(
        _graph(), {"expand": ["BRACKET", "empty"], "no_expand": ["servo"]})
    reasons = _reasons(policy)
    assert reasons["servo-1"] == NO_EXPAND
    assert reasons["bracket-1"] == EXPAND
    # nothing to expand into: a name does not change that
    assert reasons["empty-1"] == NO_LOADED_PARTS


def test_no_expand_wins_over_expand():
    policy = RepresentationPolicy.from_config(
        _graph(), {"expand": ["servo"], "no_expand": ["servo-1"]})
    assert policy.decide("servo-1").reason == NO_EXPAND


def test_a_held_instance_is_kept_whole_unless_expand_names_it():
    graph = _graph()
    held = RepresentationPolicy.from_config(graph, None, hold=["SERVO-1"])
    assert held.decide("servo-1").reason == HELD
    named = RepresentationPolicy.from_config(graph, {"expand": ["servo"]},
                                             hold=["servo-1"])
    assert named.decide("servo-1").reason == EXPAND


def test_a_frame_only_instance_is_kept_whole():
    policy = RepresentationPolicy.from_config(_graph(), {"expand": [""]})
    assert policy.decide("servo-1", frame_only=True).whole


def test_the_radius_cut_off_decides_a_small_boss():
    """A 2.4 mm boss free to turn and slide reads as a screw under the
    default cut-off, and as a bearing under ``strict_min_radius: 0.002``."""
    graph = _graph()
    graph.subassemblies["servo.SLDASM"].edges = [
        _hinge("case-1", "horn-1", 0.0024, face=False)]
    assert RepresentationPolicy.from_config(
        graph, None).decide("servo-1").reason == RIGID
    assert RepresentationPolicy.from_config(
        graph, {"strict_min_radius": 0.002}).decide("servo-1").reason == MOVES


def test_an_unknown_instance_is_an_error():
    with pytest.raises(RuntimeError, match="not in the graph's instance"):
        RepresentationPolicy.from_config(_graph(), None).decide("nope-1")
