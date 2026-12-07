"""Hidden components that anchor a joint keep it (#422).

A hidden part can be the only mate partner of a moving part, e.g. a hidden
travel-limit slot holding a slider through a LimitDistance mate.  Dropping the
hidden part also drops that mate, so the slider loses its joint.  A hidden part
that anchors a joint stays as a geometry-free frame link instead; every other
hidden part is still dropped, so assemblies with many hidden parts do not gain
empty links.
"""
import numpy as np
from test_limit_joints import _comp, _graph, _sub_slider_graph

from sw2robot.exporter import urdf_writer
from sw2robot.exporter.model import build_model, from_graph
from sw2robot.exporter.state import GraphState, LimitJoint, MateEdge, MateGeo


def _assert_frame_only(comp):
    assert comp.frame_only
    xml = urdf_writer._link_xml(comp)
    assert "<visual" not in xml
    assert "<collision" not in xml
    assert "<inertial" not in xml


def test_hidden_subassembly_ground_still_anchors_limit_slider():
    g = _sub_slider_graph()
    g.hidden = ["module-1/case-1"]
    model = build_model(GraphState.model_validate_json(g.model_dump_json()))
    j = next(j for j in model.joints if j.child == "module_1__slider_1")
    assert j.jtype == "prismatic"
    np.testing.assert_allclose([round(x) for x in j.axis], [-1, 0, 0])
    assert abs(j.lower + 0.05) < 1e-9 and abs(j.upper - 0.15) < 1e-9
    _assert_frame_only(next(c for c in model.components
                            if c.name == "module-1/case-1"))


def test_hidden_top_level_part_still_anchors_limit_slider():
    lj = LimitJoint(a="slider", b="base", type="prismatic",
                    axis_point=[0, 0, 0], axis_dir=[0, 1, 0],
                    lower=-0.05, upper=0.15)
    g = _graph(lj)
    g.hidden = ["base"]
    model = build_model(g)
    j = next(j for j in model.joints if j.child == "slider")
    assert j.jtype == "prismatic"
    _assert_frame_only(next(c for c in model.components if c.name == "base"))


def test_hidden_part_without_a_moving_mate_stays_dropped():
    # a hidden bracket bolted (fixed) to the hidden case anchors no joint, so
    # it is still dropped while the case that holds the slider is kept
    g = _sub_slider_graph()
    sub = g.subassemblies["module.SLDASM"]
    sub.components.append(_comp("bracket-1", (0, -0.03, 0)))
    bolt = [MateGeo(type="CONCENTRIC", etypes=[4, 4],
                    points=[[x, -0.03, 0]] * 2, dirs=[[0, 0, 1]] * 2,
                    radii=[0.002, 0.002]) for x in (-0.01, 0.01)]
    face = MateGeo(type="COINCIDENT", etypes=[3, 3],
                   points=[[0, -0.03, 0]] * 2, dirs=[[0, 0, 1]] * 2,
                   radii=[None, None])
    sub.edges.append(MateEdge(a="case-1", b="bracket-1",
                              types=["CONCENTRIC", "CONCENTRIC", "COINCIDENT"],
                              mates=[*bolt, face]))
    g.hidden = ["module-1/case-1", "module-1/bracket-1"]
    g = GraphState.model_validate_json(g.model_dump_json())
    comps, _, _ = from_graph(g)
    names = {c.name for c in comps}
    assert "module-1/case-1" in names
    assert "module-1/bracket-1" not in names
    model = build_model(g)
    j = next(j for j in model.joints if j.child == "module_1__slider_1")
    assert j.jtype == "prismatic"
