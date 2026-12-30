"""A SolidWorks limit mate bounds a motion; it never holds the pair.

The extraction records a LimitAngle / LimitDistance mate twice: as an
ANGLE / DISTANCE mate in the pair's edge and as a ``limit_joints`` entry of
the same pair.  Whether that mate is the pair's limit mate is decided in one
place (``mate_relation.limit_mates``); the build and ``check`` both ask it,
so the saved angle never locks the pair, with or without
``use_limit_joints``, and a limit mate that became the joint is no "coupling
not in the robot".
"""
import numpy as np
import pytest

from sw2robot.exporter import report
from sw2robot.exporter.check import check_graph
from sw2robot.exporter.mate_relation import limit_mates
from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    DeclaredJoint,
    GraphState,
    LimitJoint,
    MateEdge,
    MateGeo,
    SubGraph,
)

LINE, CYL, PLANE = 1, 4, 3
Z = [0.0, 0.0, 1.0]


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
    """Normal of a face that contains the Z pin axis, ``deg`` about Z."""
    t = np.radians(deg)
    return [float(np.cos(t)), float(np.sin(t)), 0.0]


def _angle_mate(deg):
    return _geo("ANGLE", [(PLANE, [0.02, 0, 0], _face(0)),
                          (PLANE, [0.02, 0, 0], _face(deg))])


def _hinge_edge(*extra):
    mates = [_geo("CONCENTRIC", [(CYL, [0, 0, 0], Z)] * 2),
             _geo("COINCIDENT", [(PLANE, [0, 0, 0], Z)] * 2), *extra]
    return MateEdge(a="arm", b="base", types=[m.type for m in mates],
                    mates=mates)


def _limit(jtype="revolute", axis=Z):
    return LimitJoint(a="arm", b="base", type=jtype, axis_point=[0, 0, 0],
                      axis_dir=list(axis), lower=-0.5, upper=0.5)


def _graph(edge, limits=()):
    return GraphState(robot_name="toy", source_assembly="toy.SLDASM",
                      components=[_comp("base", fixed=True), _comp("arm")],
                      edges=[edge], base="base", limit_joints=list(limits))


def _build(graph, config=None):
    with report.collecting() as notes:
        model = build_model(graph, config=config)
    (joint,) = model.joints
    return joint, [n.message for n in notes]


@pytest.mark.parametrize("deg", [0, 30])
def test_applied_limit_hinge_has_its_range_and_no_coupling_note(deg):
    joint, notes = _build(_graph(_hinge_edge(_angle_mate(deg)), [_limit()]))
    assert joint.jtype == "revolute"
    assert (joint.lower, joint.upper) == pytest.approx((-0.5, 0.5))
    assert not [n for n in notes if "ANGLE mate" in n]


@pytest.mark.parametrize("deg", [0, 30])
def test_unused_limit_mate_does_not_lock_the_hinge(deg):
    joint, _ = _build(_graph(_hinge_edge(_angle_mate(deg)), [_limit()]),
                      {"use_limit_joints": False})
    assert joint.jtype == "revolute"


def test_unused_limit_distance_does_not_lock_the_slide():
    # a block on a rail: two plane pairs leave the slide along X; the
    # limit distance is between faces normal to X
    X, Y = [1.0, 0, 0], [0, 1.0, 0]
    mates = [_geo("COINCIDENT", [(PLANE, [0, 0, 0], Z)] * 2),
             _geo("COINCIDENT", [(PLANE, [0, 0, 0], Y)] * 2),
             _geo("DISTANCE", [(PLANE, [0, 0, 0], X),
                               (PLANE, [0.03, 0, 0], X)])]
    edge = MateEdge(a="arm", b="base", types=[m.type for m in mates],
                    mates=mates)
    joint, _ = _build(_graph(edge, [_limit("prismatic", X)]),
                      {"use_limit_joints": False})
    assert joint.jtype == "prismatic"


def test_plain_angle_mate_keeps_todays_behaviour_with_a_true_note():
    joint, notes = _build(_graph(_hinge_edge(_angle_mate(0))))
    assert joint.jtype == "revolute"
    held = [n for n in notes if "ANGLE mate" in n]
    assert len(held) == 1
    assert "type: fixed" in held[0] and "mimic" not in held[0]
    joint, _ = _build(_graph(_hinge_edge(_angle_mate(30))))
    assert joint.jtype == "fixed"


def test_two_candidates_for_one_limit_lock_on_neither_and_warn():
    edge = _hinge_edge(_angle_mate(30), _angle_mate(60))
    idx, unsure = limit_mates(edge.mates, [_limit()])
    assert idx == {2, 3} and unsure
    joint, notes = _build(_graph(edge, [_limit()]),
                          {"use_limit_joints": False})
    assert joint.jtype == "revolute"
    assert [n for n in notes if "cannot tell" in n]


def test_check_reads_the_limit_mate_as_the_build_does():
    edge = _hinge_edge(_angle_mate(30))
    graph = _graph(edge, [_limit()])
    graph.joints = [DeclaredJoint(parent="base", child="arm",
                                  type="revolute", axis_dir=Z,
                                  axis_point=[0, 0, 0])]
    found = [f for f in check_graph(graph)
             if f.code == "joint-motion-blocked"]
    assert found == []


# --- the note on a mate that keeps two directions parallel -----------------
# It is said only when that mate holds the joint the build made movable: a
# turn about an axis not parallel to the directions.

X = [1.0, 0.0, 0.0]


def _held_notes(notes):
    return [n for n in notes if "type: fixed" in n]


@pytest.mark.parametrize("mtype, ents, held", [
    # faces normal to X at 0 degrees: the turn about Z moves them apart
    ("ANGLE", [(PLANE, [0.02, 0, 0], X), (PLANE, [0.02, 0, 0], X)], True),
    # faces normal to Z: the turn about Z keeps them parallel
    ("ANGLE", [(PLANE, [0, 0, 0.01], Z), (PLANE, [0, 0, 0.01], Z)], False),
    # an edge along Z perpendicular to a face normal to Z: nothing held
    ("PERPENDICULAR", [(PLANE, [0, 0, 0.01], Z), (LINE, [0.02, 0, 0], Z)],
     False),
    # an edge along X perpendicular to a face normal to X: the turn is held
    ("PERPENDICULAR", [(PLANE, [0.02, 0, 0], X), (LINE, [0.02, 0, 0], X)],
     True),
])
def test_parallel_mate_note_follows_the_built_joint(mtype, ents, held):
    joint, notes = _build(_graph(_hinge_edge(_geo(mtype, ents))))
    assert joint.jtype == "revolute"
    said = _held_notes(notes)
    if not held:
        assert said == []
        return
    assert len(said) == 1
    assert said[0].startswith(f"{mtype} mate between arm--base (joint ")
    assert "mimic" not in said[0]
    if mtype == "PERPENDICULAR":
        assert "edge perpendicular to a face" in said[0]
        assert "0 or 180" not in said[0]
    else:
        assert "0 or 180" in said[0]


def test_parallel_mate_never_holds_a_slide():
    # a block on a rail along X, with a PERPENDICULAR between an edge along
    # Z and a face normal to Z: the slide keeps them parallel
    Y = [0.0, 1.0, 0.0]
    mates = [_geo("COINCIDENT", [(PLANE, [0, 0, 0], Z)] * 2),
             _geo("COINCIDENT", [(PLANE, [0, 0, 0], Y)] * 2),
             _geo("PERPENDICULAR", [(PLANE, [0, 0, 0], X),
                                    (LINE, [0, 0, 0], X)])]
    edge = MateEdge(a="arm", b="base", types=[m.type for m in mates],
                    mates=mates)
    joint, notes = _build(_graph(edge))
    assert joint.jtype == "prismatic"
    assert _held_notes(notes) == []


# --- a limit mate of a pair whose one side is an expanded sub-assembly -----

def _expanded_graph(owner):
    """``base`` hinged about Z to ``arm-1`` inside the ``module-1``
    sub-assembly, with a limit angle mate saved 30 degrees apart.  The
    top-level limit joint names the instance; ``owner`` says which part of
    it holds the mated face (None: an older record, not attached)."""
    arm, plate = _comp("arm-1"), _comp("plate-1")
    sub = SubGraph(components=[arm, plate], ground=["plate-1"],
                   edges=[MateEdge(a="arm-1", b="plate-1", types=["LOCK"],
                                   mates=[MateGeo(type="LOCK")])])
    inst = _comp("module-1")
    inst.is_subassembly = True
    inst.part_path = "module.SLDASM"
    mates = [_geo("CONCENTRIC", [(CYL, [0, 0, 0], Z)] * 2),
             _geo("COINCIDENT", [(PLANE, [0, 0, 0], Z)] * 2),
             _angle_mate(30)]
    for m in mates:
        m.owners = ["base", "module-1/arm-1"]
    edge = MateEdge(a="base", b="module-1", types=[m.type for m in mates],
                    mates=mates)
    limit = LimitJoint(a="module-1", b="base", type="revolute",
                       axis_point=[0, 0, 0], axis_dir=Z, lower=-0.5,
                       upper=0.5, a_owner=owner,
                       b_owner="base" if owner else None)
    return GraphState(robot_name="toy", source_assembly="toy.SLDASM",
                      components=[_comp("base", fixed=True), inst],
                      edges=[edge], base="base", limit_joints=[limit],
                      subassemblies={"module.SLDASM": sub})


@pytest.mark.parametrize("owner", ["module-1/arm-1", None])
@pytest.mark.parametrize("use", [True, False])
def test_limit_mate_into_an_expanded_subassembly_does_not_lock(owner, use):
    graph = GraphState.model_validate_json(
        _expanded_graph(owner).model_dump_json())
    with report.collecting():
        model = build_model(graph, config={"expand": ["module"],
                                           "use_limit_joints": use})
    (joint,) = [j for j in model.joints if j.child.startswith("module_1")
                and j.parent == "base"]
    assert joint.jtype == "revolute"
    if use and owner:
        assert (joint.lower, joint.upper) == pytest.approx((-0.5, 0.5))
