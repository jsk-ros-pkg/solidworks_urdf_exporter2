"""A turntable whose post is the part the assembly holds still.

Two plates turn on one post, each by a hinge about the post's axis, and
three rods between the plates, off that axis, hold the plates together.
The rods only spin between parts held together, so they are welded.  The
post seems to do the same, but when the CAD holds the post still it is the
plates and rods that turn on it: the post's hinges must not be welded.
"""
import math

import pytest
from test_classify_geo import O, X, Y, Z, coinc_planes
from test_origin_mates import _to_origin
from test_standoff_bridge import _bolted, _comp, _movable, _pin, _rigid_between

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import GraphState, OriginMates

LOW, HIGH = 0.01, 0.05           # heights of the plates (m)
RADIUS = 0.05                    # rods' distance from the axis (m)


def _turntable(fixed=None, origin=False, arm=False, base=False):
    comps = [_comp("post-1"), _comp("lower-1", (0, 0, LOW)),
             _comp("upper-1", (0, 0, HIGH))]
    edges = [_pin("post-1", "lower-1", (0, 0, LOW)),
             _pin("post-1", "upper-1", (0, 0, HIGH))]
    if base:
        # the post bolted to a base below it
        comps.append(_comp("base-1", (0, 0, -0.01)))
        edges.append(_bolted("base-1", "post-1", (0.01, 0, 0), (-0.01, 0, 0)))
    for i in range(3):
        a = 2 * math.pi * i / 3
        x, y = RADIUS * math.cos(a), RADIUS * math.sin(a)
        rod = f"rod-{i + 1}"
        comps.append(_comp(rod, (x, y, LOW)))
        edges.append(_pin(rod, "lower-1", (x, y, LOW)))
        edges.append(_pin(rod, "upper-1", (x, y, HIGH)))
    if arm:
        comps.append(_comp("arm-1", (0, 0, HIGH + 0.02)))
        edges.append(_pin("upper-1", "arm-1", (0, 0, HIGH + 0.02), X))
    for c in comps:
        c.fixed = c.name == fixed
    graph = GraphState(robot_name="table", source_assembly="table.SLDASM",
                       components=comps, edges=edges)
    # a Fixed part need not be in ``ground``: extracts often leave it out
    if origin:
        graph.ground = ["post-1"]
        graph.origin = OriginMates(edges=[_to_origin(
            "post-1", [coinc_planes(O, n) for n in (X, Y, Z)])])
    return build_model(graph)


def _rods_rigid(model):
    return all(_rigid_between(model, f"rod_{i}", "lower_1")
               and _rigid_between(model, f"rod_{i}", "upper_1")
               for i in (1, 2, 3))


@pytest.mark.parametrize("held", ["fixed", "origin"])
def test_a_grounded_post_keeps_the_turntable_joint(held):
    model = _turntable(fixed="post-1" if held == "fixed" else None,
                       origin=held == "origin")
    assert len(_movable(model)) == 1
    assert not _rigid_between(model, "post_1", "lower_1")
    assert _rigid_between(model, "lower_1", "upper_1")
    assert _rods_rigid(model)


def test_a_post_bolted_to_a_fixed_base_keeps_the_turntable_joint():
    model = _turntable(fixed="base-1", base=True)
    assert len(_movable(model)) == 1
    assert _rigid_between(model, "base_1", "post_1")
    assert not _rigid_between(model, "post_1", "lower_1")
    assert _rigid_between(model, "lower_1", "upper_1")
    assert _rods_rigid(model)


def test_an_arm_on_the_turntable_keeps_the_yaw_joint():
    model = _turntable(fixed="post-1", arm=True)
    assert len(_movable(model)) == 2
    assert not _rigid_between(model, "post_1", "upper_1")
    assert not _rigid_between(model, "upper_1", "arm_1")
    assert _rigid_between(model, "lower_1", "upper_1")
    assert _rods_rigid(model)


@pytest.mark.parametrize("fixed", ["lower-1", None])
def test_a_post_between_held_plates_stays_an_idle_part(fixed):
    # the plate is held still, or nothing is: the post only spins between
    # the plates and its hinges stay fixed, as before
    model = _turntable(fixed=fixed)
    assert _movable(model) == []
    assert _rods_rigid(model)
    assert _rigid_between(model, "post_1", "lower_1")
