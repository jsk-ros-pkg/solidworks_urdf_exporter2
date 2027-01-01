"""Mate rows are counted about the mechanism, in metres (mate_rank).

A shaft in two seats: one concentric mate at the base, a face on its
shoulder, and a second concentric mate 60 mm along the same axis whose
recorded axis is off by ``d``.  Within what SolidWorks records (up to about
1e-7 m) the two seats are one axis and the shaft turns; a real offset
(0.01 mm and more) is a second constraint.  Where the assembly sits, how it
is turned and its size do not change that.
"""
import numpy as np
import pytest
from test_classify_geo import PLANE, X, Z, coinc_planes, conc, dup, mate

from sw2robot.exporter.mate_rank import MATE_AGREE_M, frame_of_forms
from sw2robot.exporter.model import classify_edge_geo


def _rot(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.radians(deg)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def _moved(mates, shift=(0, 0, 0), turn=None, scale=1.0):
    turn = np.eye(3) if turn is None else turn
    out = []
    for m in mates:
        m = dict(m)
        m["points"] = [list(turn @ (scale * np.asarray(p)) + shift)
                       for p in m["points"]]
        m["dirs"] = [list(turn @ np.asarray(d)) for d in m["dirs"]]
        out.append(m)
    return out


def _shaft(d, length=0.06):
    """base/arm: two seats ``length`` apart, the second off by ``d``."""
    return dup(conc([0, 0, 0]), coinc_planes([0, 0, 0.01], Z),
               conc([d, 0, length]))


SHIFT = (5.0, 5.0, 5.0)
TURN = _rot([1, 2, 3], 37.0)


@pytest.mark.parametrize("d, jtype", [
    (0.0, "revolute"), (1e-8, "revolute"), (3e-8, "revolute"),
    (1e-7, "revolute"), (1e-5, "fixed"), (1e-4, "fixed")])
@pytest.mark.parametrize("where", ["origin", "shifted", "turned"])
def test_two_seats_within_the_record_are_one_axis(d, jtype, where):
    moved = {"origin": {}, "shifted": {"shift": SHIFT},
             "turned": {"shift": SHIFT, "turn": TURN}}[where]
    assert classify_edge_geo(_moved(_shaft(d), **moved))[0] == jtype


@pytest.mark.parametrize("scale", [0.1, 10.0])
@pytest.mark.parametrize("d, jtype", [(0.0, "revolute"), (1e-3, "fixed")])
def test_scale_keeps_the_joint(scale, d, jtype):
    assert classify_edge_geo(_moved(_shaft(d), scale=scale))[0] == jtype


def test_noise_on_every_mate_point_keeps_the_hinge():
    rng = np.random.default_rng(0)
    for i in range(20):
        mates = _moved(_shaft(0.0), shift=SHIFT if i % 2 else (0, 0, 0))
        for m in mates:
            m["points"] = [list(np.asarray(p) + rng.normal(0, 1e-8, 3))
                           for p in m["points"]]
        assert classify_edge_geo(mates)[0] == "revolute"


def test_an_offset_of_a_hundredth_mm_stays_a_constraint():
    jt, _ax, note = classify_edge_geo(_moved(_shaft(1e-5), shift=SHIFT))
    assert jt == "fixed" and "fully constrained" in note


def test_axial_slide_on_two_pins_is_read_as_a_slide():
    # plate on two parallel pins 38 mm apart, the second recorded 1e-10 rad
    # off: one axial slide, not a screw
    tilt = [np.sin(1e-10), 0.0, np.cos(1e-10)]
    jt, _ax, note = classify_edge_geo(
        dup(conc([0, 0, 0]), conc([0, 0.038, 0], tilt)))
    assert jt == "fixed" and "axial slide" in note


def test_frame_is_the_mechanism_not_the_origin():
    forms = [("t", np.array(Z), np.array(SHIFT)),
             ("t", np.array(X), np.add(SHIFT, [0.03, 0, 0]))]
    frame = frame_of_forms(forms)
    assert np.allclose(frame.centre, np.add(SHIFT, [0.015, 0, 0]))
    assert frame.length == pytest.approx(0.015)
    assert MATE_AGREE_M < 1e-5            # a 0.01 mm offset stays a constraint


def test_plane_rows_about_a_far_point_still_hold_the_slide():
    # three plane contacts far from the origin hold the three shifts
    mates = _moved(dup(coinc_planes([0, 0, 0], Z), coinc_planes([0, 0, 0], X),
                       mate("COINCIDENT", [(PLANE, [0, 0, 0], [0, 1, 0])] * 2)),
                   shift=SHIFT)
    jt, _ax, _note = classify_edge_geo(mates)
    assert jt == "fixed"
