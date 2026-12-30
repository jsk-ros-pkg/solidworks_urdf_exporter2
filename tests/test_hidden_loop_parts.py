"""A hidden part that closes a loop is kept, so hiding it does not free the
shown parts.

A hidden part is still in the assembly: SolidWorks solves its mates and only
does not draw it.  When dropping it lets the shown parts move in a way they
cannot with it there (the coupler of a four-bar, an axle two bars turn on), it
is kept as a frame-only link.  A part whose removal changes nothing about the
shown parts' motion (a cover, a screw, a part on its own hinge, a second
support) is dropped as before.
"""
import pytest
from test_loop_mimic import _comp, _graph, _hinge_z

from sw2robot.exporter.model import build_model
from sw2robot.exporter.modelparts import expand
from sw2robot.exporter.state import MateEdge, SubGraph

# pivots of a crank-rocker four-bar on ``base``
A, B, C, D = (0, 0, 0), (0.4, 0.4, 0), (1.2, 0.7, 0), (1.5, 0, 0)


def _bolt(a, b):
    return MateEdge(a=a, b=b, types=["COINCIDENT"], force_fixed=True)


def _four_bar(extra_comps=(), extra_edges=(), coupler_edges=None):
    comps = [_comp("base", fixed=True), _comp("crank", A),
             _comp("coupler", B), _comp("rocker", C)]
    edges = [_hinge_z("base", "crank", A), _hinge_z("base", "rocker", D)]
    edges += coupler_edges if coupler_edges is not None else [
        _hinge_z("crank", "coupler", B), _hinge_z("coupler", "rocker", C)]
    return _graph(comps + list(extra_comps), edges + list(extra_edges),
                  ground=["base"])


def _axle_four_bar():
    """The crank and the coupler both turn on a separate ``axle`` at B."""
    return _four_bar(extra_comps=[_comp("axle", B)], coupler_edges=[
        _hinge_z("crank", "axle", B), _hinge_z("axle", "coupler", B),
        _hinge_z("coupler", "rocker", C)])


def _split_coupler():
    """The coupler is two pieces bolted together: two hidden parts in a row."""
    return _four_bar(extra_comps=[_comp("link", C)], coupler_edges=[
        _hinge_z("crank", "coupler", B), _bolt("coupler", "link"),
        _hinge_z("link", "rocker", C)])


def _motion(graph):
    """What the build makes of the visible parts' motion."""
    model = build_model(graph)
    moving = [j for j in model.joints if j.jtype != "fixed"]
    return {"independent": sum(1 for j in moving if not j.mimic),
            "followers": sum(1 for j in moving if j.mimic),
            "loop": model.loop_closures is not None}


def _hidden(graph, *names):
    graph.hidden = list(names)
    return graph


@pytest.mark.parametrize("make, hide", [
    (_four_bar, ("coupler",)),
    (_four_bar, ("rocker",)),
    (_axle_four_bar, ("axle",)),
    (_split_coupler, ("coupler", "link")),
])
def test_hidden_part_closing_the_loop_keeps_the_motion(make, hide):
    shown = _motion(make())
    assert _motion(_hidden(make(), *hide)) == shown


def _kept(graph, hidden, strict=False):
    names = {c.name for c in graph.components}
    level = SubGraph(components=graph.components, edges=graph.edges,
                     ground=graph.ground)
    kept, _locks = expand._hidden_anchors(level, names, set(hidden), True,
                                          strict=strict)
    return kept


@pytest.mark.parametrize("strict", [False, True])
def test_only_the_parts_the_motion_needs_are_kept(strict):
    """In a sub-assembly (strict) as at the top level."""
    assert _kept(_four_bar(), {"coupler"}, strict) == {"coupler"}
    assert _kept(_axle_four_bar(), {"axle"}, strict) == {"axle"}
    assert _kept(_split_coupler(), {"coupler", "link"}, strict) == \
        {"coupler", "link"}
    # a cover bolted on, a screw in it, a flag on its own hinge, a second
    # brace between parts already bolted together: none changes the motion
    extra = _four_bar(
        extra_comps=[_comp("cover"), _comp("screw"), _comp("flag", C),
                     _comp("post"), _comp("brace")],
        extra_edges=[_bolt("base", "cover"), _bolt("cover", "screw"),
                     _hinge_z("rocker", "flag", C), _bolt("base", "post"),
                     _bolt("post", "brace"), _bolt("brace", "base")])
    assert _kept(extra, {"cover", "screw", "flag", "brace"}, strict) == set()


def test_shown_mobility_counts_the_four_bar():
    graph = _four_bar()
    names = {c.name for c in graph.components}
    level = SubGraph(components=graph.components, edges=graph.edges,
                     ground=graph.ground)
    relation = expand._edge_relation(level, names)
    rows = {}
    for e in graph.edges:
        rows.setdefault(tuple(sorted((e.a, e.b))), []).extend(
            expand._pair_rows(relation, [e])[0])
    shown = {"base", "crank", "rocker"}
    assert expand._shown_mobility(names, shown, {"base"}, rows) == 1
    assert expand._shown_mobility(names - {"coupler"}, shown, {"base"},
                                  rows) == 2
