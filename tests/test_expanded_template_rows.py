"""The ``joints:`` rows a build writes while it keeps a sub-assembly whole are
accepted once the variant preview expands it.

A fixed row whose sub-assembly has no mate to the other end binds to a part
of it when the sub-assembly's own mates hold every part rigid; a joint the
embedded SW2URDF configuration declares binds with the axis the row
restating it states; and a row that really cannot be placed is an issue of
the preview's validation, so the editor's sub-assembly panel still opens,
while ``build --variant`` stops on it.  The graphs are synthetic.
"""
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from test_expanded_row_binding import (
    _build,
    _component,
    _edge,
    _graph,
    _hinge,
    _rigid,
    _split_hinge,
    _sub,
    _world,
)

from sw2robot.exporter.state import GraphState


def _loose_arm(inner):
    """``Base-1`` holds ``Arm-1`` (``Plate-1`` and ``Link-1``) with no mate
    at all, and neither part is fixed in the arm; ``inner`` mates the two
    parts to each other."""
    arm = _sub([_component("Plate-1", "C:/cad/Plate.SLDPRT"),
                _component("Link-1", "C:/cad/Link.SLDPRT",
                           _world((0.02, 0, 0)))],
               [_edge("Link-1", "Plate-1", inner)])
    top = [_component("Base-1", "C:/cad/Base.SLDPRT", fixed=True),
           _component("Arm-1", "C:/cad/Arm.SLDASM", _world((0, 0, 0.05)),
                      sub=True)]
    return _graph(top, [], {"C:/cad/Arm.SLDASM": arm})


ROWS = {"base": "Base_1", "joints": [
    {"parent": "Base_1", "child": "Arm_1", "type": "fixed"}],
    "variants": {"open": {"subassemblies": {"Arm-1": "expand"}}}}


def test_a_fixed_row_into_a_rigid_unit_binds_to_a_part(tmp_path, capsys):
    """The arm's parts are locked to each other: fixing either fixes the
    whole arm where it stands, so the row is placed, on the first part by
    name, and the note says why."""
    joints = _build(tmp_path, _loose_arm(_rigid(("Link-1", "Plate-1"))),
                    {**ROWS, "expand": ["Arm"]})
    assert joints["Arm_1__Link_1"][:2] == ("fixed", "base_link")
    assert joints["Arm_1__Plate_1"][0] == "fixed"
    out = capsys.readouterr().out
    assert "fixing it at 'Arm-1/Link-1'" in out
    assert "rigid to one another" in out


def _preview(graph, config):
    from sw2robot.editor.server.variants import _variant_preview

    return _variant_preview(GraphState.model_validate(graph),
                            yaml.safe_dump(config, sort_keys=False), "open")


def test_a_row_that_cannot_be_placed_is_a_validation_issue():
    """A hinge inside the arm: which part holds it changes the robot, so
    the row is not placed; the preview still answers, with the problem in
    its validation, and the variant build stops with the same message."""
    pytest.importorskip("skrobot")
    from sw2robot.exporter.jointcfg import ConfigError
    from sw2robot.exporter.pipeline import variant_output

    graph = _loose_arm(_hinge((0.02, 0, 0), ("Link-1", "Plate-1")))
    preview = _preview(graph, ROWS)
    issues = preview["payload"]["validation"]["issues"]
    problem = [i for i in issues if i["code"] == "joint_config"]
    assert len(problem) == 1, issues
    assert "names an expanded sub-assembly" in problem[0]["message"]
    assert not preview["plan"].ok
    assert preview["payload"]["subassemblies"]
    with pytest.raises(ConfigError, match=problem[0]["message"][:40]):
        variant_output(GraphState.model_validate(graph), ROWS, "open")


def test_a_variant_that_builds_is_unchanged_by_the_collection():
    """With every row placed, the preview's plan has no joint_config issue
    and the rows give the same joints with and without collecting."""
    pytest.importorskip("skrobot")
    from sw2robot.exporter.pipeline import variant_output

    graph = _loose_arm(_rigid(("Link-1", "Plate-1")))
    quiet = variant_output(GraphState.model_validate(graph), ROWS, "open")
    shown = variant_output(GraphState.model_validate(graph), ROWS, "open",
                           collect=True)

    def joints(out):
        return [(j.name, j.parent, j.child, j.jtype)
                for j in out.model.joints]

    assert joints(quiet) == joints(shown)
    assert not [i for i in shown.plan.issues if i["code"] == "joint_config"]


def test_a_sw2urdf_joint_binds_with_the_axis_its_row_states():
    """The SW2URDF joint into the unit has no axis, and no part's mates give
    one; the joints.yaml row restating it states the axis, so the part
    mated to the base carries the joint."""
    from sw2robot.exporter.jointcfg import ConfigError
    from sw2robot.exporter.modelparts.assemble import from_graph
    from sw2robot.exporter.modelparts.sw2urdf import _sw2urdf_rebind_expanded

    graph = _split_hinge()
    graph["edges"][0]["mates"].pop()          # no axis, even together
    graph["edges"][0]["types"].pop()
    comps, adjacency, _ground = from_graph(GraphState.model_validate(graph),
                                           expand=[""])
    entry = {"name": "plate_turn", "parent": "Base-1", "child": "Unit-1",
             "type": "revolute", "axis_point": [0.0, 0.0, 0.05],
             "axis_dir": None}
    sw2cfg = {"links": {"Base-1": {"link_name": "base"},
                        "Unit-1": {"link_name": "unit"}}}
    with pytest.raises(ConfigError, match="mate with an axis"):
        _sw2urdf_rebind_expanded(comps, [entry], adjacency, sw2cfg, [])
    row = {"parent": "base", "child": "unit", "type": "revolute",
           "axis_point": [0.0, 0.0, 0.05], "axis_dir": [0.0, 0.0, 1.0]}
    directed, bound = _sw2urdf_rebind_expanded(comps, [entry], adjacency,
                                               sw2cfg, [row])
    assert [(d["parent"], d["child"]) for d in directed] == [
        ("Base-1", "Unit-1/Plate-1")]
    assert directed[0]["axis_dir"] is None    # the entry itself is kept
    assert bound == {"Unit-1": "Unit-1/Plate-1"}
    problems = []
    assert _sw2urdf_rebind_expanded(comps, [entry], adjacency, sw2cfg, [],
                                    problems)[0] == []
    assert len(problems) == 1
