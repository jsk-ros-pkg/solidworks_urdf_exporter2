"""What the build and the checker tell the user about a setting or a part:
the facts in the message (which part, which reason), and that following its
advice works."""
import numpy as np

from sw2robot.exporter import check
from sw2robot.exporter import report as _report
from sw2robot.exporter.export import dropped_geometry_exempt
from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    MateEdge,
    MateGeo,
    ReferenceAxisState,
    SubGraph,
    is_grounded,
)


def _comp(name, xyz=(0, 0, 0), fixed=False, sub=False, path=None):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(name=name, link_name=name.replace("-", "_"),
                          fixed=fixed, is_subassembly=sub, part_path=path,
                          world=[float(x) for x in w.flatten()])


def _hinge(a, b, pin):
    return MateEdge(a=a, b=b, types=["CONCENTRIC", "COINCIDENT"], mates=[
        MateGeo(type="CONCENTRIC", etypes=[4, 4], points=[pin, pin],
                dirs=[[0, 0, 1], [0, 0, 1]], radii=[0.004, 0.004]),
        MateGeo(type="COINCIDENT", etypes=[3, 3], points=[pin, pin],
                dirs=[[0, 0, 1], [0, 0, 1]], radii=[None, None]),
    ])


def _notes(graph, config):
    with _report.collecting() as notes:
        model = build_model(graph, config=config)
    return model, [n.message for n in notes]


# -- axis_joints when the extract holds no reference axis --------------------

def _plate_and_arm(axes=()):
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=[_comp("plate-1", fixed=True),
                                  _comp("arm-1", xyz=(0.1, 0, 0))],
                      edges=[], ground=[], reference_axes=list(axes))


_AXIS_CONFIG = {"base": "plate-1", "axis_joints": [
    {"axis": "hinge_axis", "parent": "plate-1", "child": "arm-1"}]}


def test_an_axis_joint_without_any_axis_is_reported(capsys):
    model, notes = _notes(_plate_and_arm(), _AXIS_CONFIG)
    said = [n for n in notes if "'hinge_axis'" in n]
    assert len(said) == 1
    assert "is not a reference axis in this extract" in said[0]
    assert "holds no reference axis at all" in said[0]
    assert "WARN: axis 'hinge_axis'" in capsys.readouterr().out
    assert [j.jtype for j in model.joints] == ["fixed"]


def test_an_axis_joint_naming_another_axis_says_the_same():
    other = ReferenceAxisState(name="other_axis", document_point=[0, 0, 0],
                               document_direction=[0, 0, 1])
    _, notes = _notes(_plate_and_arm([other]), _AXIS_CONFIG)
    said = [n for n in notes if "'hinge_axis'" in n]
    assert len(said) == 1
    assert "is not a reference axis in this extract" in said[0]
    assert "at all" not in said[0]


def test_the_axis_the_message_asks_for_makes_the_joint():
    axis = ReferenceAxisState(name="hinge_axis",
                              document_point=[0.05, 0, 0],
                              document_direction=[0, 0, 1])
    model, notes = _notes(_plate_and_arm([axis]), _AXIS_CONFIG)
    assert not [n for n in notes if "'hinge_axis'" in n]
    assert [j.jtype for j in model.joints] == ["revolute"]


# -- ground-missing --------------------------------------------------------

def test_grounded_means_fixed_or_held_to_the_origin():
    assert is_grounded(_comp("plate-1", fixed=True), set())
    assert is_grounded(_comp("plate-1"), {"plate-1"})
    assert not is_grounded(_comp("plate-1"), {"arm-1"})


def _ground_codes(graph, config=None):
    model = build_model(graph, config=config)
    return model, [f for f in check.base_findings(model, graph)
                   if f.code == "ground-missing"]


def test_a_part_fixed_in_solidworks_is_grounded():
    graph = GraphState(robot_name="t", source_assembly="t.SLDASM",
                       components=[_comp("plate-1", fixed=True),
                                   _comp("arm-1", xyz=(0.1, 0, 0))],
                       edges=[_hinge("plate-1", "arm-1", [0.1, 0, 0])],
                       ground=[])
    model, found = _ground_codes(graph)
    assert model.base_link == "plate_1"
    assert found == []


def test_a_base_other_than_the_grounded_part_is_named():
    # the arm is the hub of the mates, so the build roots the robot at it;
    # the plate, fixed in the CAD, turns on it
    graph = GraphState(robot_name="t", source_assembly="t.SLDASM",
                       components=[_comp("plate-1", fixed=True),
                                   _comp("arm-1", xyz=(0.1, 0, 0)),
                                   _comp("tip-1", xyz=(0.2, 0, 0))],
                       edges=[_hinge("plate-1", "arm-1", [0.1, 0, 0]),
                              _hinge("arm-1", "tip-1", [0.2, 0, 0])],
                       ground=[])
    model, found = _ground_codes(graph)
    assert model.base_link == "arm_1"
    assert len(found) == 1
    message = found[0].message
    assert "plate-1 is grounded in the CAD" in message
    assert "rooted the robot at arm_1" in message
    assert "`base:`" in message
    assert "no component is grounded" not in message
    _, found = _ground_codes(graph, {"base": "plate-1"})
    assert found == []


def test_nothing_grounded_keeps_its_sentence():
    graph = GraphState(robot_name="t", source_assembly="t.SLDASM",
                       components=[_comp("plate-1"),
                                   _comp("arm-1", xyz=(0.1, 0, 0))],
                       edges=[_hinge("plate-1", "arm-1", [0.1, 0, 0])],
                       ground=[])
    _, found = _ground_codes(graph)
    assert len(found) == 1
    assert found[0].message.startswith("no component is grounded")


# -- a setting naming a part inside a sub-assembly kept whole ------------------

def _plate_and_kit(hidden=()):
    kit = SubGraph(components=[_comp("board-1"),
                               _comp("bracket-1", xyz=(0, 0.01, 0))],
                   edges=[], ground=["board-1"])
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=[_comp("plate-1", fixed=True),
                                  _comp("kit-1", xyz=(0.1, 0, 0), sub=True,
                                        path="X:/fake/kit.SLDASM")],
                      edges=[], ground=["plate-1"], hidden=list(hidden),
                      subassemblies={"X:/fake/kit.SLDASM": kit})


def test_a_part_inside_a_kept_whole_link_gets_the_true_reason(capsys):
    for ref in ("board-1", "board_1", "kit-1/board-1"):
        build_model(_plate_and_kit(), config={"masses": {ref: 0.1}})
        out = capsys.readouterr().out
        line = next(ln for ln in out.splitlines() if f"'{ref}'" in ln)
        assert "keeps whole as link(s) kit_1" in line
        assert "key the entry by the link" in line
        assert "leaves it out" not in line


def test_keying_the_setting_by_the_link_applies_it(capsys):
    model = build_model(_plate_and_kit(), config={"masses": {"kit_1": 0.1}})
    assert "kit_1" not in "\n".join(
        ln for ln in capsys.readouterr().out.splitlines() if "masses" in ln)
    kit = next(c for c in model.components if c.link_name == "kit_1")
    assert kit.mass_target == 0.1


# -- parts of a hidden sub-assembly are left out on purpose ----------------

def test_the_parts_of_a_hidden_sub_assembly_are_exempt():
    graph = _plate_and_kit(hidden=["kit-1"])
    model = build_model(graph)
    assert "kit-1" in model.left_out
    assert {c.name for c in model.components} == {"plate-1"}
    worlds = {"plate-1": [], "kit-1": [], "kit-1/board-1": [],
              "kit-1/bracket-1": []}
    exempt = dropped_geometry_exempt(model, {"deep_worlds": worlds})
    assert {"kit-1", "kit-1/board-1", "kit-1/bracket-1"} <= exempt
    # a visible part is still checked beside the hidden sub-assembly
    assert "plate-1" not in exempt


def test_hidden_parts_of_an_expanded_sub_assembly_are_exempt():
    graph = _plate_and_kit(hidden=["kit-1/bracket-1"])
    model = build_model(graph, config={"expand": ["kit"]})
    assert "kit-1/bracket-1" in model.left_out
    exempt = dropped_geometry_exempt(model, graph)
    assert "kit-1/bracket-1" in exempt
    assert "kit-1/board-1" not in model.left_out


def test_the_parts_of_a_sub_assembly_kept_as_a_bare_frame_are_exempt():
    """A hidden sub-assembly that other parts hang on stays as a link without
    shape: its parts are no more missing than it is."""
    from types import SimpleNamespace

    model = SimpleNamespace(left_out=[], components=[
        SimpleNamespace(name="Kit-1", frame_only=True, mass_only=False),
        SimpleNamespace(name="Kit-10", frame_only=False, mass_only=False)])
    worlds = dict.fromkeys(("Kit-1", "Kit-1/Screw-1", "Kit-1/Sub-1/Nut-1", "Kit-10", "Kit-10/Screw-1"))
    assert dropped_geometry_exempt(model, {"deep_worlds": worlds}) == {
        "Kit-1", "Kit-1/Screw-1", "Kit-1/Sub-1/Nut-1"}
