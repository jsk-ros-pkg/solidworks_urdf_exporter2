"""Limit bounds within 1e-12 of zero are stored as exactly 0 (#86).

Two identical slides could come out of extract as ``lower: 0.0`` and
``lower: 1.1102230246251565e-16``: the end stop sits where the slider starts,
and the face positions subtract to floating-point noise.  Extract snaps such
a bound to 0 so ``graph.json`` and the URDF are clean, and keeps a real small
travel such as 1e-6 m.

Uses the fake mate features of ``test_width_mate_travel``.
"""
import numpy as np
import pytest
from test_width_mate_travel import (
    SW_MATE_WIDTH,
    SW_MATE_WIDTH_FREE,
    _Doc,
    _Entity,
    _Feature,
    _identity_as_iface,  # noqa: F401  (autouse fixture)
    _Mate,
    _WidthData,
)

from sw2robot.exporter import model
from sw2robot.exporter.state import ComponentState

COMPS = [ComponentState(name=n, link_name=n,
                        world=[float(x) for x in np.eye(4).flatten()])
         for n in ("rail-1", "slider-1")]
X = np.array([1.0, 0.0, 0.0])


def _width(a0, a1, b0, b1):
    ents = [_Entity("rail-1", (a0, 0.2, 0.1), -X),
            _Entity("rail-1", (a1, 0.2, 0.1), X),
            _Entity("slider-1", (b0, 0.3, 0.1), -X),
            _Entity("slider-1", (b1, 0.3, 0.1), X)]
    return _Feature("MateWidth", _Mate(SW_MATE_WIDTH, ents),
                    _WidthData(SW_MATE_WIDTH_FREE))


def _spec(a0, a1, b0, b1):
    specs = model.extract_limit_joints(_Doc([_width(a0, a1, b0, b1)]), COMPS)
    assert len(specs) == 1
    return specs[0]


def _bounds(spec):
    return sorted((spec["lower"], spec["upper"]), key=abs)


def test_noise_bound_is_stored_as_exact_zero():
    # the start stop: 0.1 + 0.2 - 0.3 is 5.55e-17, not 0
    spec = _spec(0.1 + 0.2, 2.517008376, 0.3, 0.3 + 0.038)
    near, far = _bounds(spec)
    assert near == 0.0
    assert abs(far) == pytest.approx(2.517008376 - 0.338, abs=1e-12)


def test_real_small_bound_is_kept():
    spec = _spec(0.3 + 1e-6, 2.517008376, 0.3, 0.3 + 0.038)
    near, _far = _bounds(spec)
    assert abs(near) == pytest.approx(1e-6, rel=1e-6)


def test_snap_limit_noise_unit():
    spec = {"lower": 1.1102230246251565e-16, "upper": 0.750000001}
    model._snap_limit_noise(spec)
    assert spec["lower"] == 0.0 and spec["upper"] == 0.750000001
    spec = {"lower": -1e-6, "upper": -2.5e-13}
    model._snap_limit_noise(spec)
    assert spec == {"lower": -1e-6, "upper": 0.0}
