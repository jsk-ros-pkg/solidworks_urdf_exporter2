"""A LimitAngle hinge turns about its pin (issue #950).

A shin hangs on a thigh by one pin along Y (concentric + coincident); a
LimitAngle between their front faces bounds the knee.  Saved bent, the faces
cross and the extract gives the pin's direction.  Saved straight, the faces
are parallel: an extract written before the extractor left such a limit out
holds the face normal (square to the pin) for its axis, and so does the
extractor now.  That axis does not say which way the angle opens about the
pin, so the build turns the knee about the pin and leaves the range out,
with a warning.
"""
import numpy as np
import pytest

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    LimitJoint,
    MateEdge,
    MateGeo,
)

PIN_POINT = [0.0, 0.015, -0.2]
Y = [0.0, 1.0, 0.0]


def _comp(name, fixed=False):
    return ComponentState(name=name, link_name=name,
                          world=[float(x) for x in np.eye(4).flatten()],
                          fixed=fixed)


def _graph(limit, face_normal_shin):
    pin = MateGeo(type="CONCENTRIC", etypes=[4, 4],
                  points=[PIN_POINT, PIN_POINT], dirs=[Y, Y],
                  radii=[0.005, 0.005], owners=["thigh", "shin"])
    side = MateGeo(type="COINCIDENT", etypes=[3, 3],
                   points=[PIN_POINT, PIN_POINT], dirs=[Y, [0.0, -1.0, 0.0]],
                   radii=[None, None], owners=["thigh", "shin"])
    angle = MateGeo(type="ANGLE", etypes=[3, 3],
                    points=[[0.02, 0.0, -0.1], [0.02, 0.0, -0.3]],
                    dirs=[[1.0, 0.0, 0.0], face_normal_shin],
                    radii=[None, None], owners=["thigh", "shin"])
    edge = MateEdge(a="thigh", b="shin",
                    types=["CONCENTRIC", "COINCIDENT", "ANGLE"],
                    axis_point=PIN_POINT, axis_dir=Y,
                    mates=[pin, side, angle])
    return GraphState(robot_name="leg", source_assembly="leg.SLDASM",
                      components=[_comp("thigh", fixed=True), _comp("shin")],
                      edges=[edge], ground=["thigh"], limit_joints=[limit])


def _knee(graph, config=None):
    return next(j for j in build_model(graph, config=config).joints
                if j.child == "shin")


CONFIGURED = {"base": "thigh", "joints": [
    {"parent": "thigh", "child": "shin", "type": "revolute"}]}


@pytest.mark.parametrize("config", [None, CONFIGURED],
                         ids=["automatic", "configured"])
def test_straight_knee_turns_about_its_pin(config, capsys):
    lj = LimitJoint(a="shin", b="thigh", type="revolute",
                    axis_point=[0.02, 0.0, -0.1], axis_dir=[-1.0, 0.0, 0.0],
                    lower=0.0, upper=np.radians(120))
    j = _knee(_graph(lj, [1.0, 0.0, 0.0]), config)
    assert j.jtype == "revolute"
    d = np.asarray(j.sw_axis_dir, float)
    assert abs(d @ Y) == pytest.approx(1.0)
    # the line goes through the pin, not the thigh's front face
    np.testing.assert_allclose(np.asarray(j.sw_axis_point)[[0, 2]],
                               [0.0, -0.2], atol=1e-9)
    # the saved pose does not tell which way the angle opens: the limit's
    # range is not applied
    assert (j.lower, j.upper) != pytest.approx((0.0, np.radians(120)))
    assert (j.lower, j.upper) != pytest.approx((-np.radians(120), 0.0))
    out = capsys.readouterr().out
    assert "not along the pin" in out and "'shin' <-> 'thigh'" in out


def test_bent_knee_keeps_its_limits(capsys):
    n = [np.cos(np.radians(30)), 0.0, np.sin(np.radians(30))]
    lj = LimitJoint(a="shin", b="thigh", type="revolute",
                    axis_point=[0.02, 0.0, -0.1], axis_dir=Y,
                    lower=-np.radians(30), upper=np.radians(90))
    j = _knee(_graph(lj, n))
    assert j.jtype == "revolute"
    assert abs(np.asarray(j.sw_axis_dir, float) @ Y) == pytest.approx(1.0)
    np.testing.assert_allclose(np.asarray(j.sw_axis_point)[[0, 2]],
                               [0.0, -0.2], atol=1e-9)
    assert sorted((j.lower, j.upper)) == pytest.approx(
        sorted((-np.radians(30), np.radians(90))))
    assert "not along the pin" not in capsys.readouterr().out
