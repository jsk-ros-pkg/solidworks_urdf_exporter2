"""Mate-derived limits follow the components into the joint the user built (#72).

A slider slides in a guide part that is rigidly mated to the frame, and the travel
is read from the slider <-> guide mate.  When the guide is excluded, or folded into
the frame's link, and the joint config builds ``frame -> slider``, the travel must
land on that joint: same type, axis parallel to the mate's, sign flipped for
a reversed axis.  Without this the slider fell back to the default range.
"""
import numpy as np
import pytest

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    LimitJoint,
    MateEdge,
)

TRAVEL = 0.750000001


def _comp(name, xyz=(0, 0, 0)):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(name=name, link_name=name,
                          world=[float(x) for x in w.flatten()], fixed=False)


def _graph(limit_type="prismatic"):
    frame = _comp("frame")
    frame.fixed = True
    guide = _comp("guide", (0, 0.2, 0))
    slider = _comp("slider", (0, 0.2, 0.1))
    edges = [MateEdge(a="frame", b="guide", types=["LOCK"]),
             MateEdge(a="slider", b="guide", types=["DISTANCE"])]
    lj = LimitJoint(a="slider", b="guide", type=limit_type,
                    axis_point=[0, 0.2, 0.1], axis_dir=[1, 0, 0],
                    lower=0.0, upper=TRAVEL)
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=[frame, guide, slider], edges=edges,
                      ground=["frame"], limit_joints=[lj])


def _config(axis_dir=(1, 0, 0), exclude=True, jtype="prismatic", **row):
    joint = {"parent": "frame", "child": "slider", "type": jtype}
    if axis_dir is not None:
        joint["axis_dir"] = list(axis_dir)
    joint.update(row)
    cfg = {"base": "frame", "joints": [joint]}
    if exclude:
        cfg["exclude"] = ["guide"]
    return cfg


def _slider_joint(config):
    model = build_model(_graph(), config=config)
    return next(j for j in model.joints if j.child == "slider")


def test_excluded_guide_travel_reaches_frame_to_slider_joint():
    j = _slider_joint(_config())
    assert j.jtype == "prismatic"
    assert j.lower == pytest.approx(0.0, abs=1e-12)
    assert j.upper == pytest.approx(TRAVEL, abs=1e-12)


def test_excluded_guide_travel_in_written_urdf(tmp_path):
    import xml.etree.ElementTree as ET

    from sw2robot.exporter import urdf_writer as uw
    frag = ET.fromstring("<robot>" + uw._joint_xml(_slider_joint(_config()))
                         + "</robot>")[0]
    lim = frag.find("limit")
    assert float(lim.get("lower")) == pytest.approx(0.0, abs=1e-9)
    assert float(lim.get("upper")) == pytest.approx(TRAVEL, abs=1e-5)


def test_reversed_axis_flips_the_carried_travel():
    j = _slider_joint(_config(axis_dir=(-1, 0, 0)))
    assert j.lower == pytest.approx(-TRAVEL, abs=1e-12)
    assert j.upper == pytest.approx(0.0, abs=1e-12)


def test_guide_folded_into_frame_link_carries_travel():
    # guide kept, unlisted: it rides the frame through its rigid mate, so it is
    # part of the frame's link and the slider <-> guide travel belongs to frame->slider
    j = _slider_joint(_config(exclude=False))
    assert j.lower == pytest.approx(0.0, abs=1e-12)
    assert j.upper == pytest.approx(TRAVEL, abs=1e-12)


def test_no_axis_in_config_takes_the_mate_axis_and_travel():
    j = _slider_joint(_config(axis_dir=None))
    np.testing.assert_allclose(j.sw_axis_dir, [1, 0, 0], atol=1e-9)
    assert j.upper == pytest.approx(TRAVEL, abs=1e-12)


def test_skewed_axis_does_not_take_the_travel():
    j = _slider_joint(_config(axis_dir=(0, 1, 0)))
    assert j.upper != pytest.approx(TRAVEL)


def test_other_joint_type_does_not_take_the_travel():
    j = _slider_joint(_config(jtype="revolute"))
    assert j.upper != pytest.approx(TRAVEL)


def test_limits_in_the_config_still_win():
    j = _slider_joint(_config(lower=0.0, upper=1.0))
    assert j.upper == pytest.approx(1.0)


def test_two_sliders_on_locked_guides_each_reach_the_frame():
    # a two-slider unit: two sliders, each sliding in its own guide; the guides are
    # locked to each other and only guide-1 is mated to the frame.  Before its
    # limit is attached a slider <-> guide edge reads as fixed, so the host walk
    # must not hand guide-2 to slider-1 (or guide-1 to slider-2).
    frame = _comp("frame")
    frame.fixed = True
    comps = [frame, _comp("guide-1", (0, 0.2, 0)), _comp("guide-2", (0, 0.4, 0)),
             _comp("slider-1", (0, 0.2, 0.1)), _comp("slider-2", (0, 0.4, 0.1))]
    edges = [MateEdge(a="frame", b="guide-1", types=["LOCK"]),
             MateEdge(a="guide-1", b="guide-2", types=["LOCK"]),
             MateEdge(a="slider-1", b="guide-1", types=["LOCK"]),
             MateEdge(a="slider-2", b="guide-2", types=["LOCK"])]
    lims = [LimitJoint(a=f"slider-{i}", b=f"guide-{i}", type="prismatic",
                       axis_point=[0, 0.2 * i, 0.1], axis_dir=[1, 0, 0],
                       lower=0.0, upper=TRAVEL) for i in (2, 1)]
    g = GraphState(robot_name="t", source_assembly="t.SLDASM",
                   components=comps, edges=edges, ground=["frame"],
                   limit_joints=lims)
    cfg = {"base": "frame", "exclude": ["guide"],
           "joints": [{"parent": "frame", "child": f"slider-{i}",
                       "type": "prismatic", "axis_dir": [1, 0, 0]}
                      for i in (1, 2)]}
    model = build_model(g, config=cfg)
    for i in (1, 2):
        j = next(j for j in model.joints if j.child == f"slider_{i}"
                 or j.child == f"slider-{i}")
        assert j.lower == pytest.approx(0.0, abs=1e-12)
        assert j.upper == pytest.approx(TRAVEL, abs=1e-12)


def test_guide_held_by_no_mate_carries_travel_to_the_base():
    # a pattern copy of the slider unit has no mate to the frame at all, and
    # its guide is fixed in the CAD: the guide stays where it was placed, i.e.
    # with the base, so frame->slider (the frame is the base) takes the travel
    frame = _comp("frame")
    frame.fixed = True
    guide = _comp("guide", (0, 0.2, 0))
    guide.fixed = True
    comps = [frame, guide, _comp("slider", (0, 0.2, 0.1))]
    lj = LimitJoint(a="slider", b="guide", type="prismatic",
                    axis_point=[0, 0.2, 0.1], axis_dir=[1, 0, 0],
                    lower=0.0, upper=TRAVEL)
    g = GraphState(robot_name="t", source_assembly="t.SLDASM",
                   components=comps,
                   edges=[MateEdge(a="slider", b="guide", types=["DISTANCE"])],
                   ground=["frame"], limit_joints=[lj])
    model = build_model(g, config=_config(axis_dir=(-1, 0, 0)))
    j = next(j for j in model.joints if j.child == "slider")
    assert j.lower == pytest.approx(-TRAVEL, abs=1e-12)
    assert j.upper == pytest.approx(0.0, abs=1e-12)


def test_carried_limit_source_is_logged(capsys):
    _slider_joint(_config())
    out = capsys.readouterr().out
    assert "frame->slider" in out
    assert "slider <-> guide" in out


# ---------------------------------------------------------------- guesses
def _geo_edge(a, b, mates_):
    """A mate edge with full geometry (``mates_`` as test_classify_geo
    builds them)."""
    from sw2robot.exporter.state import MateGeo

    axis = next(((m["points"][0], m["dirs"][0]) for m in mates_
                 if m["type"] == "CONCENTRIC"), (None, None))
    return MateEdge(a=a, b=b, types=[m["type"] for m in mates_],
                    axis_point=axis[0], axis_dir=axis[1],
                    mates=[MateGeo(**m) for m in mates_])


def _joint_of(model, child):
    return next(j for j in model.joints if j.child == child)


def test_unfixed_mateless_guide_is_not_guessed_to_stay_with_the_base():
    # the slider is locked to an arm that turns on the frame; its limit mate
    # runs to a guide that has no other mate and is not fixed in the CAD.
    # Nothing says where that guide is held, so the limit is not carried to
    # the base: the slider stays locked to the arm.
    from test_classify_geo import O, Z, coinc_planes, conc, dup

    frame = _comp("frame")
    frame.fixed = True
    comps = [frame, _comp("arm", (0, 0, 0.05)), _comp("guide", (0, 0.2, 0)),
             _comp("slider", (0, 0.2, 0.1))]
    edges = [_geo_edge("frame", "arm", dup(conc(O, Z), coinc_planes(O, Z))),
             MateEdge(a="arm", b="slider", types=["LOCK"]),
             MateEdge(a="slider", b="guide", types=["DISTANCE"])]
    lj = LimitJoint(a="slider", b="guide", type="prismatic",
                    axis_point=[0, 0.2, 0.1], axis_dir=[1, 0, 0],
                    lower=0.0, upper=TRAVEL)
    g = GraphState(robot_name="t", source_assembly="t.SLDASM",
                   components=comps, edges=edges, ground=["frame"],
                   limit_joints=[lj])
    j = _joint_of(build_model(g, config={"exclude": ["guide"]}), "slider")
    assert (j.parent, j.jtype) == ("arm", "fixed")


# ------------------------------------------------------- the automatic tree
def _auto_graph(own_mates=None):
    """The slider unit of :func:`_graph`, plus ``own_mates`` between the
    frame and the slider themselves."""
    g = _graph()
    if own_mates is not None:
        g.edges.append(_geo_edge("frame", "slider", own_mates))
    return g


def test_auto_tree_carries_travel_onto_a_slide_of_the_same_axis():
    # no joints config: the frame and the slider are mated as a slide along
    # +X themselves, so the joint the automatic tree makes for them takes the
    # travel of the excluded guide's limit mate
    from test_classify_geo import Y, Z, coinc_planes

    own = [coinc_planes([0, 0.2, 0.1], Y), coinc_planes([0, 0.2, 0.1], Z)]
    j = _joint_of(build_model(_auto_graph(own), config={"exclude": ["guide"]}),
                  "slider")
    assert (j.parent, j.jtype) == ("frame", "prismatic")
    assert j.lower == pytest.approx(0.0, abs=1e-12)
    assert j.upper == pytest.approx(TRAVEL, abs=1e-12)


def test_auto_tree_keeps_a_slide_of_another_axis_without_the_travel():
    # the frame-slider mates slide along +Z: the limit mate's +X travel is
    # not theirs, so the joint keeps its own axis and no carried travel
    from test_classify_geo import X, Y, coinc_planes

    own = [coinc_planes([0, 0.2, 0.1], X), coinc_planes([0, 0.2, 0.1], Y)]
    j = _joint_of(build_model(_auto_graph(own), config={"exclude": ["guide"]}),
                  "slider")
    assert j.jtype == "prismatic"
    np.testing.assert_allclose(np.abs(j.sw_axis_dir), [0, 0, 1], atol=1e-9)
    assert j.upper != pytest.approx(TRAVEL)


def test_auto_tree_does_not_make_a_joint_from_a_carried_limit_alone():
    # nothing mates the frame and the slider themselves: the carried limit
    # does not invent a slide between them in the automatic tree
    j = _joint_of(build_model(_auto_graph(), config={"exclude": ["guide"]}),
                  "slider")
    assert j.jtype == "fixed"


# ------------------------------------------------------------------ the log
def test_a_joint_without_a_carried_limit_logs_no_limit_line(capsys):
    _slider_joint(_config(lower=0.0, upper=1.0))
    out = capsys.readouterr().out
    assert "limits frame->slider" not in out


def test_a_joint_taking_the_mate_axis_is_not_said_to_default_to_z(capsys):
    _slider_joint(_config(axis_dir=None, exclude=False))
    out = capsys.readouterr().out
    assert "defaulting to world +Z" not in out
