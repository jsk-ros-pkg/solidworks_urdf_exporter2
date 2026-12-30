"""A LimitAngle hinge turns about the line its pair's own mates leave free.

The extraction writes a LimitAngle's ``axis_point`` on one of its faces, off
the pin.  The line the hinge turns about comes from the pair's mates
(``MateRelation.turn_line``), whatever mates leave it: a Concentric or an
axis-axis Coincident.  The mate a ``limit_joints`` entry was made from is a
limit mate at every saved angle (``mate_relation.limit_mates``), so a limit
saved with its faces parallel is no ANGLE mate that holds the turn.
"""
import numpy as np
import pytest

from sw2robot.exporter import report
from sw2robot.exporter.mate_relation import limit_mates
from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    LimitJoint,
    MateEdge,
    MateGeo,
)

LINE, PLANE, CYL = 1, 3, 4
Z = [0.0, 0.0, 1.0]
FACE_PT = [0.06, 0.02, 0.01]


def _comp(name, fixed=False):
    return ComponentState(name=name, link_name=name, is_subassembly=False,
                          world=[float(x) for x in np.eye(4).flatten()],
                          fixed=fixed)


def _geo(mtype, ents):
    return MateGeo(type=mtype, etypes=[e[0] for e in ents],
                   points=[list(map(float, e[1])) for e in ents],
                   dirs=[list(map(float, e[2])) for e in ents],
                   radii=[None] * len(ents))


def _face(deg):
    t = np.radians(deg)
    return [float(np.cos(t)), float(np.sin(t)), 0.0]


def _limit_mate(deg):
    return _geo("ANGLE", [(PLANE, FACE_PT, _face(deg)),
                          (PLANE, [0.0, 0.0, 0.01], _face(0))])


def _pin(kind):
    if kind == "concentric":
        return _geo("CONCENTRIC", [(CYL, [0, 0, 0], Z)] * 2)
    return _geo("COINCIDENT", [(LINE, [0, 0, 0], Z)] * 2)


def _limit(a, b, deg):
    # at 0/180 degrees the extraction keeps the face normal for the axis
    axis = Z if deg % 180 else _face(deg)
    return LimitJoint(a=a, b=b, type="revolute", axis_point=FACE_PT,
                      axis_dir=list(axis), lower=np.radians(-20),
                      upper=np.radians(40))


def _graph(edges, limits, names=("base", "arm")):
    comps = [_comp(names[0], fixed=True)] + [_comp(n) for n in names[1:]]
    return GraphState(robot_name="toy", source_assembly="toy.SLDASM",
                      components=comps, edges=edges, base=names[0],
                      limit_joints=list(limits))


def _edge(a, b, mates):
    return MateEdge(a=a, b=b, types=[m.type for m in mates], mates=mates)


def _hinge(pin, limit_deg, order=("arm", "base")):
    mates = [_pin(pin), _geo("COINCIDENT", [(PLANE, [0, 0, 0], Z)] * 2)]
    limits = []
    if limit_deg is not None:
        mates.append(_limit_mate(limit_deg))
        limits.append(_limit(*order, limit_deg))
    return _graph([_edge(*order, mates)], limits)


def _build(graph, config=None):
    with report.collecting() as notes:
        model = build_model(graph, config=config)
    return model, [n.message for n in notes]


def _origin(joint):
    return np.asarray(joint.xyz, float)


@pytest.mark.parametrize("order", [("arm", "base"), ("base", "arm")])
@pytest.mark.parametrize("pin", ["concentric", "axis"])
@pytest.mark.parametrize("limit_deg", [None, 30])
def test_hinge_turns_on_the_pin(pin, limit_deg, order):
    model, _ = _build(_hinge(pin, limit_deg, order))
    (joint,) = model.joints
    assert joint.jtype == "revolute"
    assert abs(abs(float(np.asarray(joint.axis) @ Z)) - 1) < 1e-9
    assert np.allclose(_origin(joint)[:2], 0, atol=1e-9)
    if limit_deg is not None:
        assert sorted(map(abs, (joint.lower, joint.upper))) == \
            pytest.approx(sorted(np.radians([20, 40])))


@pytest.mark.parametrize("config", [None, {"use_limit_joints": False}])
@pytest.mark.parametrize("deg", [0, 30, 180])
@pytest.mark.parametrize("order", [("arm", "base"), ("base", "arm")])
def test_limit_saved_parallel_is_no_holding_angle_mate(deg, config, order):
    model, notes = _build(_hinge("concentric", deg, order), config)
    (joint,) = model.joints
    assert joint.jtype == "revolute"
    assert not [n for n in notes if "ANGLE mate" in n]


@pytest.mark.parametrize("deg", [0, 30, 180])
def test_limit_mate_found_with_the_pin_on_a_third_part(deg):
    # the pin holds the arm on a plate bolted to the base; the limit sits
    # between arm and base
    mates = [_limit_mate(deg)]
    limit = _limit("arm", "base", deg)
    idx, unsure = limit_mates(mates, [limit])
    assert idx == {0} and not unsure
    graph = _graph(
        [_edge("arm", "plate", [_pin("concentric"),
                                _geo("COINCIDENT",
                                     [(PLANE, [0, 0, 0], Z)] * 2)]),
         _edge("arm", "base", mates),
         _edge("plate", "base", [_geo("LOCK", [])])],
        [limit], names=("base", "plate", "arm"))
    _model, notes = _build(graph, {"use_limit_joints": False})
    assert not [n for n in notes if "ANGLE mate" in n]


def test_ordinary_angle_mate_beside_a_limit_still_holds():
    plain = _geo("ANGLE", [(PLANE, [0.0, -0.03, 0], _face(90)),
                           (PLANE, [0.0, -0.03, 0], _face(90))])
    mates = [_pin("concentric"), _limit_mate(0), plain]
    idx, _unsure = limit_mates(mates, [_limit("arm", "base", 0)])
    assert idx == {1}


def test_parallel_limit_warning_names_the_range(capsys):
    _build(_hinge("concentric", 0))
    out = capsys.readouterr().out
    assert "lower: -0.349" in out and "upper: 0.6981" in out
