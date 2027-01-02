"""A four-bar whose limit mate is on the lever the driver does not turn
keeps the same ranges on every build.

The limit narrows the driver through the fitted polynomial of the coupling.
On a rebuild the driver starts at the placeholder (it has no limit of its
own), and far outside the range it was fitted on the polynomial comes back
into the limit; the driver's range took in that stretch, which the linkage
cannot reach from its drawn pose.
"""
import itertools

import numpy as np
import pytest
from test_computed_follower_range import GROUND, _by_hand, _first, _graph, _rebuild
from test_mimic_follower_range import _jaw

from sw2robot.exporter.modelparts.loops import _preimage
from sw2robot.exporter.state import LimitJoint

SHORT = {"ground": 0.04, "crank": 0.03, "rocker": 0.04, "coupler": 0.03}


def _limited(lo, hi, **dims):
    graph = _graph(**dims)
    graph.limit_joints = [LimitJoint(
        a="base", b="plate", type="revolute",
        axis_point=[dims.get("ground", GROUND), 0.0, 0.0],
        axis_dir=[0.0, 0.0, 1.0], lower=lo, upper=hi)]
    return graph


def _ranges(model):
    return [(j.name, j.jtype, j.lower, j.upper) for j in model.joints]


@pytest.mark.parametrize("dims", [{}, SHORT])
@pytest.mark.parametrize("lo,hi", [(-0.3, 0.2), (-0.6, 0.1), (-0.1, 0.6)])
def test_every_build_gives_the_first_builds_ranges(tmp_path, dims, lo, hi):
    graph = _limited(lo, hi, **dims)
    first, text = _first(tmp_path, graph)
    second, _ = _rebuild(tmp_path, graph, text)
    third, _ = _rebuild(tmp_path, graph, text)
    for a, b, c in itertools.zip_longest(
            _ranges(first), _ranges(second), _ranges(third)):
        assert a[:2] == b[:2] == c[:2]
        assert a[2:] == pytest.approx(b[2:], abs=1e-6)
        assert b[2:] == pytest.approx(c[2:], abs=1e-6)


@pytest.mark.parametrize("lo,hi", [(-0.6, 0.1), (-0.3, 0.2)])
def test_the_driver_stops_where_the_lever_first_meets_its_limit(
        tmp_path, lo, hi):
    model, _ = _first(tmp_path, _limited(lo, hi, **SHORT))
    arm = _jaw(model, "arm")
    # over the driver's range the lever never leaves its limit
    for s in (1.0, -1.0):
        a, b = sorted((s * arm.lower, s * arm.upper))
        swing = _by_hand(a, b, **SHORT)["plate"]
        for t in (1.0, -1.0):
            got = sorted((t * swing[0], t * swing[1]))
            if got[0] >= lo - 2e-3 and got[1] <= hi + 2e-3:
                return
    raise AssertionError("the driver's range takes the lever past its limit")


def test_preimage_keeps_the_stretch_around_the_drawn_pose():
    f = (lambda q: q * q * q - q, None)     # back into [-.1, .1] far out
    a, b = _preimage(f, -0.1, 0.1, (-2.0, 2.0))
    assert a == pytest.approx(-0.1, abs=2e-3) and b == pytest.approx(0.1,
                                                                    abs=2e-3)
    # a drawn pose outside the limit takes the nearest stretch
    a, b = _preimage(f, 0.5, 1.0, (-2.0, 2.0))
    assert a < b < 0 or 0 < a < b
    assert np.isfinite([a, b]).all()
