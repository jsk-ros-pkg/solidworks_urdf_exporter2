"""A limit mate between parts screwed on either side of a slide (#686).

The table ``plate`` is screwed to the ``carriage``, the end ``stop`` to the
``base``; the carriage slides on the ``rail``.  The LimitDistance plate <->
stop is the slide's travel: the automatic tree gives it to the slide, the
generated joints.yaml keeps it, and no build leaves the mate as a loop
closure no joint can close.
"""
import pytest
import yaml
from test_carry_mate_limits import _comp, _geo_edge
from test_classify_geo import Y, Z, coinc_planes, conc, dup

from sw2robot.exporter.jointcfg import write_template
from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import GraphState, LimitJoint


def _screwed(a, b, p):
    """``a`` and ``b`` screwed together at ``p``: two holes and a face."""
    x, y, z = p
    return _geo_edge(a, b, dup(conc([x + 0.01, y, z]), conc([x - 0.01, y, z]),
                               coinc_planes(p, Z)))


def _slide():
    base = _comp("base")
    base.fixed = True
    comps = [base, _comp("rail", (0, 0, 0.02)), _comp("carriage", (0, 0, 0.05)),
             _comp("plate", (0, 0, 0.08)), _comp("stop", (0.2, 0, 0.05))]
    edges = [_screwed("base", "rail", (0, 0, 0.02)),
             _screwed("base", "stop", (0.2, 0, 0.05)),
             _screwed("carriage", "plate", (0, 0, 0.08)),
             _geo_edge("rail", "carriage",
                       [coinc_planes([0, 0, 0.05], Y),
                        coinc_planes([0, 0, 0.05], Z)])]
    lj = LimitJoint(a="plate", b="stop", type="prismatic",
                    axis_point=[0, 0, 0.08], axis_dir=[-1, 0, 0],
                    lower=0.015 - 0.055, upper=0.135 - 0.055)
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=comps, edges=edges, ground=["base"],
                      limit_joints=[lj])


def _rods():
    base = _comp("base")
    base.fixed = True
    comps = [base, _comp("rod_1", (0, 0.05, 0.02)),
             _comp("rod_2", (0, -0.05, 0.02)), _comp("carriage", (0, 0, 0.02))]
    edges = [_screwed("base", "rod_1", (0, 0.05, 0.02)),
             _screwed("base", "rod_2", (0, -0.05, 0.02)),
             _geo_edge("rod_1", "carriage",
                       [coinc_planes([0, 0.05, 0.02], Y),
                        coinc_planes([0, 0.05, 0.02], Z)])]
    lj = LimitJoint(a="carriage", b="base", type="prismatic",
                    axis_point=[0, 0, 0.02], axis_dir=[1, 0, 0],
                    lower=-0.03, upper=0.07)
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=comps, edges=edges, ground=["base"],
                      limit_joints=[lj])


CASES = [(_slide, (-0.08, 0.04)), (_rods, (-0.03, 0.07))]


def _slide_joint(model):
    return next(j for j in model.joints if j.child == "carriage")


def _closures(model):
    return (model.loop_closures or {}).get("closures") or []


@pytest.mark.parametrize("graph, travel", CASES)
def test_default_build_gives_the_slide_the_mate_travel(graph, travel):
    model = build_model(graph())
    j = _slide_joint(model)
    assert j.jtype == "prismatic"
    assert (j.lower, j.upper) == pytest.approx(travel, abs=1e-9)
    assert _closures(model) == []


@pytest.mark.parametrize("graph, travel", CASES)
def test_rebuild_from_the_written_joints_yaml_keeps_it(graph, travel,
                                                        tmp_path):
    path = tmp_path / "t.joints.yaml"
    write_template(build_model(graph()), str(path))
    cfg = yaml.safe_load(path.read_text())
    model = build_model(graph(), config=cfg)
    j = _slide_joint(model)
    assert (j.lower, j.upper) == pytest.approx(travel, abs=1e-9)
    assert _closures(model) == []
    # without the row's range the travel is carried, still without a closure
    for row in cfg["joints"]:
        if row.get("child") == "carriage":
            row.pop("lower", None)
            row.pop("upper", None)
    model = build_model(graph(), config=cfg)
    j = _slide_joint(model)
    assert (j.lower, j.upper) == pytest.approx(travel, abs=1e-9)
    assert _closures(model) == []
