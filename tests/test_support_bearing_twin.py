"""A support bearing brought back by the mirror fallback turns the way its
own mates say.

Inside one expanded instance, a second mate pair on the line of a kept joint
(the far-side flange of a servo) is fixed as a support bearing.  When the
same part is a hinge elsewhere, the mirror fallback brings the edge back as
a joint.  It used to take the axis sign of whichever same-part twin came
first, and keeping another sub-assembly whole (its twins gone) turned the
joint around.  The edge's own mates give the sign now; the twins still
decide whether it turns.
"""

import numpy as np
from test_classify_geo import O, Z, coinc_planes, conc, dup
from test_expand import _comp, _edge, make_graph

from sw2robot.exporter.model import (
    Component,
    _mirror_axis_fallback,
    build_model,
)

FLANGE = "X:/fake/flange.SLDPRT"


def _conc_r(p, r, d=Z):
    m = conc(p, d)
    m["radii"] = [r, r]
    return m


def _graph():
    """The servo unit with a far-side flange on the horn's line (+Z), and
    the same flange part hinged on the plate, mated the other way (-Z)."""
    g = make_graph()
    sub = g.subassemblies["X:/fake/servo_unit.SLDASM"]
    flange = _comp("flange-1", "flange_1", xyz=(0, 0, -0.01))
    flange.part_path = FLANGE
    sub.components.append(flange)
    sub.edges = [
        _edge("case-1", "horn-1", dup(_conc_r(O, 0.010))),
        _edge("case-1", "flange-1", dup(_conc_r([0, 0, -0.01], 0.004))),
    ]
    twin = _comp("flange-2", "flange_2", xyz=(-0.1, 0, 0))
    twin.part_path = FLANGE
    g.components.append(twin)
    g.edges.append(_edge("plate-1", "flange-2",
                         dup(_conc_r([-0.1, 0, 0], 0.004, d=-np.asarray(Z)),
                             coinc_planes([-0.1, 0, 0], Z))))
    return g


def test_a_revived_support_bearing_keeps_its_own_sign():
    model = build_model(_graph())
    inner = next(j for j in model.joints if "flange_1" in j.child)
    outer = next(j for j in model.joints if "flange_2" in j.child)
    assert inner.jtype == "revolute" and outer.jtype == "revolute"
    # both flanges sit unrotated, so their axes compare directly: the twin
    # was mated along -Z, the servo's flange along +Z like its horn
    di = np.asarray(inner.axis, float)
    do = np.asarray(outer.axis, float)
    assert float(di @ do) < -0.99


def _unit(name, part_path=FLANGE):
    return Component(name=name, link_name=name.replace("/", "__"),
                     part_path=part_path, is_subassembly=False,
                     world=np.eye(4), fixed=False, dof=0)


def _info(with_twins):
    info = {("servo-1/flange-1", "servo-1/case-1"): {
        "type": "fixed", "axis": None,
        "own_axis": (np.zeros(3), np.array([0.0, 0.0, 1.0]))}}
    for name, sign in with_twins:
        info[(name, "plate-1")] = {
            "type": "revolute",
            "axis": (np.zeros(3), np.array([0.0, 0.0, sign]))}
    return info


def _bearing_axis(twins):
    comps = [_unit("servo-1/flange-1"), _unit("servo-1/case-1", "case.SLDPRT"),
             _unit("plate-1", "plate.SLDPRT")]
    comps += [_unit(n) for n, _ in twins]
    info = _info(twins)
    _mirror_axis_fallback(comps, info, inherit_type=True)
    rec = info[("servo-1/flange-1", "servo-1/case-1")]
    return rec["type"], None if rec["axis"] is None else np.asarray(
        rec["axis"][1], float)


def test_the_sign_does_not_depend_on_which_twins_are_there():
    # twins mated either way round, one of them gone (kept whole elsewhere)
    for twins in ([("arm-1/flange-1", -1.0), ("leg-1/flange-1", 1.0)],
                  [("leg-1/flange-1", 1.0)],
                  [("arm-1/flange-1", -1.0)]):
        jtype, axis = _bearing_axis(twins)
        assert jtype == "revolute"
        np.testing.assert_allclose(axis, [0, 0, 1], atol=1e-12)


def test_a_twin_on_another_line_still_decides_alone():
    # the twin turns 50 mm off the bearing's own line: its line is not the
    # bearing's, so the twin's axis is taken as before
    comps = [_unit("servo-1/flange-1"), _unit("arm-1/flange-1"),
             _unit("servo-1/case-1", "case.SLDPRT"),
             _unit("plate-1", "plate.SLDPRT")]
    info = _info([("arm-1/flange-1", -1.0)])
    info[("arm-1/flange-1", "plate-1")]["axis"] = (
        np.array([0.05, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]))
    _mirror_axis_fallback(comps, info, inherit_type=True)
    rec = info[("servo-1/flange-1", "servo-1/case-1")]
    np.testing.assert_allclose(np.asarray(rec["axis"][1], float), [0, 0, -1],
                               atol=1e-12)


def test_a_sliding_twin_does_not_make_a_turning_bearing_slide():
    # the bearing's own mates made it a hinge; a twin that slides is the same
    # part in another role, so the bearing stays fixed
    comps = [_unit("servo-1/flange-1"), _unit("arm-1/flange-1"),
             _unit("servo-1/case-1", "case.SLDPRT"),
             _unit("plate-1", "plate.SLDPRT")]
    info = _info([("arm-1/flange-1", 1.0)])
    info[("servo-1/flange-1", "servo-1/case-1")]["own_type"] = "revolute"
    info[("arm-1/flange-1", "plate-1")]["type"] = "prismatic"
    _mirror_axis_fallback(comps, info, inherit_type=True)
    rec = info[("servo-1/flange-1", "servo-1/case-1")]
    assert rec["type"] == "fixed" and rec["axis"] is None
