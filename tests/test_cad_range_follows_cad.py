"""A range the CAD gives follows the CAD after the joints.yaml template.

The template used to write a limit mate's range into the joint's row.  Read
back, a row value is the limit mate's only while it equals the mate's, so
once the limit mate changed in the CAD the old value was taken for one a
person wrote and won: the rebuilt URDF kept the first range and said
nothing.  The template now writes such an end as a comment and the build
reads it from the CAD; a value in the row (a person's, the editor's) still
wins, and an older file's value is kept with a warning.
"""
import math

import numpy as np
import pytest

from sw2robot.exporter import jointcfg
from sw2robot.exporter.jointsdoc import JointsDoc
from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    LimitJoint,
    MateEdge,
    MateGeo,
)

DEG30 = math.radians(30)
DEG60 = math.radians(60)


def _comp(name, xyz=(0, 0, 0)):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(name=name, link_name=name,
                          world=[float(x) for x in w.flatten()], fixed=False)


def _graph(limit=None):
    """base + arm on a hinge; ``limit``: the limit mate's (lower, upper)."""
    base = _comp("base")
    base.fixed = True
    arm = _comp("arm", (0.2, 0, 0))
    conc = MateGeo(type="CONCENTRIC", etypes=[4, 4],
                   points=[[0.05, 0.0, 0.0], [0.05, 0.0, 0.02]],
                   dirs=[[0, 0, 1], [0, 0, 1]], radii=[None, None],
                   lock_rotation=False)
    edge = MateEdge(a="base", b="arm", types=["CONCENTRIC"],
                    axis_point=None, axis_dir=None, mates=[conc])
    limits = []
    if limit is not None:
        limits = [LimitJoint(a="arm", b="base", type="revolute",
                             axis_point=[0.05, 0, 0], axis_dir=[0, 0, 1],
                             lower=limit[0], upper=limit[1],
                             mate="LimitAngle1")]
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=[base, arm], edges=[edge], ground=["base"],
                      limit_joints=limits)


def _arm(model):
    return next(j for j in model.joints if j.child == "arm")


def _template(tmp_path, graph, config=None):
    path = tmp_path / "t.joints.yaml"
    jointcfg.write_template(build_model(graph, config=config), str(path))
    return path


def _rebuild(path, graph):
    return _arm(build_model(graph, config=jointcfg.load(path)))


def test_changed_limit_mate_is_followed(tmp_path):
    path = _template(tmp_path, _graph((-DEG30, DEG30)))
    row = jointcfg.load(path)["joints"][0]
    assert "lower" not in row and "upper" not in row
    # a rebuild from the template makes the same joint
    j = _rebuild(path, _graph((-DEG30, DEG30)))
    assert (j.lower, j.upper) == pytest.approx((-DEG30, DEG30))
    # the limit mate changes in the CAD: the rebuild follows it
    j = _rebuild(path, _graph((-DEG60, DEG60)))
    assert (j.lower, j.upper) == pytest.approx((-DEG60, DEG60))
    assert j.range_origin["lower"]["source"] == "limit_mate"


def test_removed_limit_mate_leaves_the_placeholder(tmp_path):
    path = _template(tmp_path, _graph((-DEG30, DEG30)))
    j = _rebuild(path, _graph())
    assert j.jtype == "revolute"
    assert j.range_origin["lower"]["source"] == "none"
    assert j.range_origin["upper"]["source"] == "none"


def test_added_limit_mate_is_taken(tmp_path):
    path = _template(tmp_path, _graph())
    j = _rebuild(path, _graph((-DEG30, DEG60)))
    assert (j.lower, j.upper) == pytest.approx((-DEG30, DEG60))


def test_a_persons_value_wins_over_the_changed_cad(tmp_path, capsys):
    path = _template(tmp_path, _graph((-DEG30, DEG30)))
    text = path.read_text()
    with open(path, "w", newline="\n") as f:
        f.write(text.replace("    type:   revolute",
                             "    type:   revolute\n    lower: -0.1", 1))
    j = _rebuild(path, _graph((-DEG60, DEG60)))
    # the person's end stays, the other end follows the CAD
    assert (j.lower, j.upper) == pytest.approx((-0.1, DEG60))
    assert j.range_origin["lower"]["source"] == "config"
    # a file the template wrote is no older file: nothing to warn of
    assert "warning" not in capsys.readouterr().out


def test_editor_range_edit_wins_over_the_changed_cad(tmp_path):
    path = _template(tmp_path, _graph((-DEG30, DEG30)))
    doc = JointsDoc(path.read_text())
    doc.set_limits(doc.rows()[0], -0.2, 0.3)
    with open(path, "w", newline="\n") as f:
        f.write(doc.text)
    j = _rebuild(path, _graph((-DEG60, DEG60)))
    assert (j.lower, j.upper) == pytest.approx((-0.2, 0.3))


def test_older_file_keeps_its_value_and_warns(tmp_path, capsys):
    # an older template: the mate's first range restated, no cad_ranges key
    cfg = {"base": "base", "joints": [
        {"parent": "base", "child": "arm", "type": "revolute",
         "lower": -DEG30, "upper": DEG30}]}
    j = _arm(build_model(_graph((-DEG60, DEG60)), config=cfg))
    assert (j.lower, j.upper) == pytest.approx((-DEG30, DEG30))
    out = capsys.readouterr().out
    line = next(x for x in out.splitlines() if "warning" in x)
    assert "base__arm" in line or "arm" in line
    assert "-0.523599" in line and "1.0472" in line
    assert "fresh-config" in line
    # the same older file while the CAD still says it: no warning
    _arm(build_model(_graph((-DEG30, DEG30)), config=cfg))
    assert "warning" not in capsys.readouterr().out


def test_flipped_row_follows_the_changed_cad(tmp_path):
    path = _template(tmp_path, _graph((-DEG30, DEG60)))
    text = path.read_text().replace(
        "    type:   revolute", "    type:   revolute\n    flip_axis: true", 1)
    with open(path, "w", newline="\n") as f:
        f.write(text)
    j = _rebuild(path, _graph((-DEG30, DEG30 * 3)))
    # the joint turned around: the CAD's range, negated and swapped
    assert (j.lower, j.upper) == pytest.approx((-DEG30 * 3, DEG30))


def test_template_decides_each_end_in_one_place():
    ends = jointcfg.template_range_ends
    assert ends({"lower": {"source": "limit_mate"},
                 "upper": {"source": "config"}}) == {
        "lower": "cad", "upper": "value"}
    assert ends({"lower": {"source": "sw2urdf"},
                 "upper": {"source": "declared"}}) == {
        "lower": "cad", "upper": "cad"}
    assert ends({"lower": {"source": "none"},
                 "upper": {"source": "computed"}}) == {
        "lower": "placeholder", "upper": "value"}
