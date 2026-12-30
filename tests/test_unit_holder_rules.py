"""Which part of an expanded unit stands for it, asked one way everywhere.

The host of a level's origin mates is the first holder in
``holding_first``'s order, not the one a place in the world picks; a hidden
part that holds its unit is not kept for the outer mates it owns when a
visible part holds the unit too; and an orientation-only outer mate carries
no joint, so the hidden part owning it is not kept for it.
"""
from types import SimpleNamespace

import mate_graphs
import numpy as np

from sw2robot.exporter.instance_tree import holding_first
from sw2robot.exporter.modelparts import expand
from sw2robot.exporter.modelparts.records import _edge_rec
from sw2robot.exporter.state import ComponentState, MateEdge, SubGraph


def _turned(yaw):
    m = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    m[:2, :2] = [[c, -s], [s, c]]
    return m


def _comp(name, x, fixed=False):
    m = np.eye(4)
    m[0, 3] = x
    return ComponentState(name=name, link_name=name, fixed=fixed,
                          world=list(m.ravel()))


def test_holding_first_takes_fixed_then_component_order():
    level = SubGraph(components=[_comp("plate", 0.0), _comp("base", 0.1),
                                 _comp("arm", 0.2, fixed=True)])
    assert holding_first(level, ["base", "plate", "arm"]) == \
        ["arm", "plate", "base"]


def test_origin_host_does_not_follow_where_the_assembly_stands(monkeypatch):
    """Two parts held by the origin: the same one hosts its mates whether
    the assembly is turned half round or not."""
    level = SimpleNamespace(
        components=[_comp("plate", 0.1), _comp("base", -0.1)],
        origin=SimpleNamespace(edges=[], limit_joints=[]))
    monkeypatch.setattr(expand, "origin_locked", lambda _lvl: ["base", "plate"])
    monkeypatch.setattr(expand, "origin_unread", lambda _lvl: [])
    hosts = []
    for yaw in (0.0, np.pi):
        world_of = {c.name: _turned(yaw) @ c.world_matrix()
                    for c in level.components}
        host, _limits, _unread = expand._join_origin(
            level, {}, {"plate": "plate", "base": "base"}, world_of,
            lambda e, host: {})
        hosts.append(host)
    assert hosts == ["plate", "plate"]


def _outer(mate_type):
    return {frozenset(("unit-1", "arm")): {"types": [mate_type], "mates": [
        {"type": mate_type, "owners": ["unit-1/horn-1", "arm"]}]}}


def _outer_attached(kind):
    """The outer pair of ``arm`` attached to ``unit-1/horn-1`` by mates of
    ``kind`` (``"fixed"``: bolted, ``"revolute"``: a hinge)."""
    rng = np.random.default_rng(3)
    face = np.eye(4)
    _world, edge, _ = mate_graphs.attach(rng, kind, "unit-1/horn-1",
                                         np.eye(4), face, "arm", face, 0.0)
    return {frozenset(("unit-1", "arm")): _edge_rec(edge)}


def test_orientation_only_outer_mate_carries_no_joint():
    assert expand._outer_carriers("unit-1", _outer("PARALLEL")) == set()
    assert expand._outer_carriers("unit-1", _outer_attached("fixed")) == \
        {"horn-1"}


def test_hinge_on_a_hidden_part_carries_nothing_the_unit_cannot():
    """``arm`` turns on ``horn-1`` (a shaft in a bearing): dropping the
    hidden part moves the hinge onto the part it sits in, with no motion
    lost, so it is not kept for it; bolted on, ``arm`` needs it."""
    assert expand._outer_carriers("unit-1", _outer_attached("revolute")) \
        == set()


def _hinge(a, b):
    return MateEdge(a=a, b=b, types=["CONCENTRIC", "COINCIDENT"],
                    axis_point=[0.0, 0.0, 0.0], axis_dir=[0.0, 0.0, 1.0])


def test_hidden_holder_is_not_kept_when_a_visible_part_holds_the_unit():
    """``plate`` (hidden) and ``base`` both hold the unit, ``arm`` turns on
    ``plate``: the outer mate ``plate`` owns goes to ``base``, which stands
    as the unit does, and ``plate`` brings no hinge of its own."""
    sub = SubGraph(components=[_comp("base", 0.0, fixed=True),
                               _comp("plate", 0.0), _comp("arm", 0.1)],
                   edges=[_hinge("plate", "arm"), _hinge("base", "arm")],
                   ground=["plate"])
    names = {"base", "plate", "arm"}
    kept, _locks = expand._hidden_anchors(sub, names, {"plate"}, True,
                                          carriers={"plate"})
    assert "plate" not in kept
    # a hidden part that does not hold the unit still carries the joint
    kept, _locks = expand._hidden_anchors(sub, names, {"arm"}, True,
                                          carriers={"arm"})
    assert "arm" in kept
