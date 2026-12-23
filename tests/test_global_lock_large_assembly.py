"""The global solve on an assembly with more parts than it takes on at once.

It used to be skipped without a word above a number of parts, so a joint the
rest of the assembly locks stayed movable in a large robot only.  Now parts
their own mates hold together count as one, and sides that meet in a single
one are solved apart; neither may change an answer."""
import pytest
from test_classify_geo import X, Y, Z, coinc_planes, conc, dup
from test_transient_global_lock import (
    _comp,
    _edge,
    _graph,
    _pin,
    slider_crank,
)

from sw2robot.exporter import model as model_mod
from sw2robot.exporter.model import build_model
from sw2robot.exporter.modelparts import solver

MOVABLE = ("revolute", "continuous", "prismatic")


def _panels(a, b, c, p):
    """Three plates at ``p``: each two slide on each other, the three lock."""
    p = [float(v) for v in p]
    return [_edge(a, b, dup(coinc_planes(p, X), coinc_planes(p, Y))),
            _edge(b, c, dup(coinc_planes(p, Y), coinc_planes(p, Z))),
            _edge(c, a, dup(coinc_planes(p, Z), coinc_planes(p, X)))]


def _bolted(a, b, p):
    p = [float(v) for v in p]
    q = [p[0] + 0.02, p[1], p[2]]
    return _edge(a, b, dup(conc(p, Z), conc(q, Z), coinc_planes(p, Z)))


def two_boxes():
    """Two boxes of three plates, the second on a hinge of the first; a
    cover bolted to each."""
    names = ["base-1", "side-1", "top-1", "cover-1",
             "arm-1", "cheek-1", "lid-1", "cap-1"]
    return _graph("boxes", [_comp(n) for n in names],
                  [*_panels("base-1", "side-1", "top-1", (0, 0, 0)),
                   _bolted("top-1", "cover-1", (0, 0.05, 0)),
                   _pin("side-1", "arm-1", (0.1, 0, 0)),
                   *_panels("arm-1", "cheek-1", "lid-1", (0.2, 0, 0)),
                   _bolted("lid-1", "cap-1", (0.2, 0.05, 0))])


def _joints(graph):
    model = build_model(graph)
    return {(j.parent, j.child): j.jtype for j in model.joints}


def test_a_large_assembly_is_solved_body_by_body(monkeypatch, capsys):
    monkeypatch.setattr(solver, "_GLOBAL_SOLVE_MAX_BODIES", 3)
    joints = _joints(two_boxes())
    assert [t for t in joints.values() if t in MOVABLE] == ["revolute"]
    assert "skipped" not in capsys.readouterr().out


def crank_with_a_flag(deg):
    """A loop of four parts and one more part on a hinge of its own."""
    graph = slider_crank(deg)
    graph.components.append(_comp("flag-1", (0, -0.1, 0)))
    graph.edges.append(_pin("base-1", "flag-1", (0, -0.1, 0)))
    return graph


@pytest.mark.parametrize("graph", [two_boxes(), crank_with_a_flag(50.0),
                                   crank_with_a_flag(90.0)],
                         ids=["boxes", "crank", "crank at a stop"])
def test_cutting_the_assembly_up_changes_no_joint(graph, monkeypatch):
    whole = _joints(graph)
    assert len(graph.components) > 4
    monkeypatch.setattr(solver, "_GLOBAL_SOLVE_MAX_BODIES", 4)
    assert _joints(graph) == whole


def test_a_loop_too_large_to_solve_is_reported(monkeypatch, capsys):
    monkeypatch.setattr(solver, "_GLOBAL_SOLVE_MAX_BODIES", 2)
    _joints(two_boxes())
    assert "WARNING: global solve skipped" in capsys.readouterr().out


def test_blocks_share_one_node_at_most():
    square = [(0, 1), (1, 2), (2, 3), (3, 0)]
    assert sorted(model_mod._blocks([*square, (3, 4), (4, 5), (5, 3), (5, 6),
                                     (8, 9)])) \
        == [[0, 1, 2, 3], [3, 4, 5], [5, 6], [8, 9]]
