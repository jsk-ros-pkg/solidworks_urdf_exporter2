"""Name references that one path resolved and another did not.

The graph is synthetic: a fixed ``base`` hinged to a sub-assembly instance
``bracket-1`` (two plates, rigid inside), and a part ``clash-1`` whose link
name begins with the link-name prefix of ``bracket-1``'s parts.
"""
import contextlib
import io

import numpy as np

from sw2robot.exporter.model import build_model
from sw2robot.exporter.name_index import NameIndex
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    MateEdge,
    MateGeo,
    SubGraph,
)

Z = [0.0, 0.0, 1.0]
O = [0.0, 0.0, 0.0]
CYL, PLANE = 4, 3


def _comp(name, xyz=(0, 0, 0), part_path=None, link_name=None):
    w = np.eye(4)
    w[:3, 3] = xyz
    c = ComponentState(name=name,
                       link_name=link_name or name.replace("-", "_"),
                       world=[float(x) for x in w.flatten()], fixed=False)
    if part_path:
        c.is_subassembly = True
        c.part_path = part_path
    return c


def _hinge(a, b):
    mates = [MateGeo(type="CONCENTRIC", etypes=[CYL, CYL], points=[O, O],
                     dirs=[Z, Z], radii=[0.01, 0.01]),
             MateGeo(type="COINCIDENT", etypes=[PLANE, PLANE],
                     points=[O, O], dirs=[Z, Z], radii=[None, None])]
    return MateEdge(a=a, b=b, types=[m.type for m in mates], mates=mates)


def _graph():
    p1, p2 = _comp("plate-1"), _comp("plate-2", (0, 0, 0.01))
    p1.fixed = True
    bracket = SubGraph(components=[p1, p2], edges=[], ground=["plate-1"])
    base = _comp("base")
    base.fixed = True
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[base, _comp("bracket-1", (0.2, 0, 0), "bracket.SLDASM"),
                    _comp("clash-1", (0.4, 0, 0),
                          link_name="bracket_1__clash_1")],
        edges=[_hinge("base", "bracket-1")], ground=["base"],
        subassemblies={"bracket.SLDASM": bracket})


def _build(config):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        model = build_model(_graph(), config=config)
    return model, out.getvalue()


def _joint(model, a, b):
    links = {a, b}
    return next(j for j in model.joints if {j.parent, j.child} == links)


def test_a_part_outside_an_expanded_instance_is_no_member_of_it():
    model, _ = _build({"expand": ["bracket"]})
    index = NameIndex(model.components)
    assert index.expanded_members("bracket_1") == [
        "bracket-1/plate-1", "bracket-1/plate-2"]
    assert index.expanded_members("bracket-1") == [
        "bracket-1/plate-1", "bracket-1/plate-2"]


def test_force_fixed_names_a_part_of_a_kept_whole_instance():
    # the joint config was written against a build that expanded bracket-1;
    # a joint row naming the plate lands on the kept-whole link, so the
    # weld does too
    model, out = _build({"no_expand": ["bracket"],
                         "force_fixed": [["base", "bracket-1/plate-2"]]})
    assert "excluded" not in out
    assert _joint(model, "base", "bracket_1").jtype == "fixed"


def test_force_fixed_inside_one_kept_whole_instance_is_skipped():
    model, out = _build({"no_expand": ["bracket"],
                         "force_fixed": [["bracket-1/plate-1",
                                          "bracket-1/plate-2"]]})
    assert "both ends lie in 'bracket-1'" in out


def test_force_fixed_naming_an_expanded_instance_says_so():
    model, out = _build({"expand": ["bracket"],
                         "force_fixed": [["base", "bracket-1"]]})
    assert "excluded" not in out
    assert "sub-assembly this build expands" in out
