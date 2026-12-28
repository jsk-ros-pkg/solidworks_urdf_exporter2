"""A part with no mate inside an expanded sub-assembly is welded to the
first part the sub-assembly holds fixed.  When it holds others that move
against that one, the CAD does not say which the part rides: the build says
so, once per sub-assembly, and a force_fixed: row puts the part on another."""
import numpy as np
from test_classify_geo import O, Z, coinc_planes, conc, dup
from test_expand import _comp, _edge

from sw2robot.exporter import report
from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import GraphState, SubGraph

X, Y = [1.0, 0, 0], [0, 1.0, 0]
UNIT = "X:/fake/unit.SLDASM"


def _graph(units=1, arm_held=True, slide=True):
    """A plate with ``units`` sub-assemblies: a base (Fixed), an arm (held
    by the sub-assembly's origin when ``arm_held``) that slides on the base
    or is locked to it, a lever hinged on the base, and a screw with no
    mate."""
    base = _comp("base-1", "base_1")
    base.fixed = True
    arm = _comp("arm-1", "arm_1", xyz=(0.1, 0, 0))
    lever = _comp("lever-1", "lever_1", xyz=(0, 0.1, 0))
    screw = _comp("screw-1", "screw_1", xyz=(0.1, 0, 0.05))
    held = (coinc_planes(O, Z), coinc_planes(O, Y))
    if not slide:
        held += (coinc_planes(O, X),)
    edges = [_edge("base-1", "arm-1", dup(*held)),
             _edge("base-1", "lever-1",
                   dup(conc([0, 0.1, 0], Z), coinc_planes([0, 0.1, 0], Z)))]
    sub = SubGraph(components=[base, arm, lever, screw], edges=edges,
                   ground=["arm-1"] if arm_held else [])
    plate = _comp("plate-1", "plate_1", xyz=(0, 0, -1))
    plate.fixed = True
    top = [plate]
    for i in range(units):
        inst = _comp(f"unit-{i + 1}", f"unit_{i + 1}", xyz=(i, 0, 0),
                     sub=True, path=UNIT)
        inst.fixed = True
        top.append(inst)
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=top, edges=[], ground=["plate-1"],
                      subassemblies={UNIT: sub})


def _build(graph, config=None):
    with report.collecting() as notes:
        model = build_model(graph, base_hint="plate_1", config=config)
    riders = [n for n in notes if "NO mates in sub-assembly" in n.message]
    return model, riders


def test_two_held_parts_that_slide_give_one_note():
    model, riders = _build(_graph())
    assert len(riders) == 1
    note = riders[0]
    assert note.kind == "cad" and note.subject == "unit-1"
    assert note.message.startswith("'unit-1/screw-1' has NO mates in "
                                   "sub-assembly 'unit-1'")
    assert "FIXED to 'unit-1/base-1'" in note.message
    assert "'unit-1/arm-1'" in note.message
    assert "force_fixed:" in note.message
    by_child = {j.child: j for j in model.joints}
    assert by_child["unit_1__screw_1"].parent == "unit_1__base_1"
    assert by_child["unit_1__arm_1"].jtype == "prismatic"


def test_the_force_fixed_row_it_proposes_moves_the_part():
    model, riders = _build(_graph(), {
        "force_fixed": [["unit-1/screw-1", "unit-1/arm-1"]]})
    assert riders == []
    by_child = {j.child: j for j in model.joints}
    assert by_child["unit_1__screw_1"].parent == "unit_1__arm_1"
    assert by_child["unit_1__screw_1"].jtype == "fixed"
    assert by_child["unit_1__arm_1"].jtype == "prismatic"


def test_held_parts_locked_together_give_no_note():
    model, riders = _build(_graph(slide=False))
    assert {j.jtype for j in model.joints if "lever" in j.child} == {
        "revolute"}
    assert riders == []


def test_one_held_part_gives_no_note():
    _model, riders = _build(_graph(arm_held=False))
    assert riders == []


def test_one_note_per_sub_assembly():
    _model, riders = _build(_graph(units=2))
    assert sorted(n.subject for n in riders) == ["unit-1", "unit-2"]


def test_several_mate_less_parts_are_counted_in_one_note():
    graph = _graph()
    sub = graph.subassemblies[UNIT]
    for i in (2, 3, 4, 5):
        w = np.eye(4)
        w[:3, 3] = (0.1 * i, 0, 0.05)
        part = _comp(f"screw-{i}", f"screw_{i}")
        part.world = [float(x) for x in w.flatten()]
        sub.components.append(part)
    _model, riders = _build(graph)
    assert len(riders) == 1
    assert riders[0].message.startswith(
        "5 parts ('unit-1/screw-1', 'unit-1/screw-2', 'unit-1/screw-3' "
        "and 2 more) have NO mates")


def test_a_joints_row_placing_the_part_gives_no_note():
    rows = [{"parent": "plate_1", "child": "unit_1__base_1", "type": "fixed"},
            {"parent": "unit_1__base_1", "child": "unit_1__arm_1",
             "type": "prismatic", "axis_dir": [1, 0, 0]},
            {"parent": "unit_1__base_1", "child": "unit_1__lever_1",
             "type": "revolute", "axis_dir": [0, 0, 1]},
            {"parent": "unit_1__base_1", "child": "unit_1__screw_1",
             "type": "fixed"}]
    _model, riders = _build(_graph(), {"joints": rows})
    assert riders == []
