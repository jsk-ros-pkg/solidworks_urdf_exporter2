"""The frames of a sub-assembly are named after the sub-assembly.

A coordinate system drawn in a sub-assembly hangs off one of its parts when
the build splits it, and was named after that part: which part it is changes
with how the parts are fixed to each other, so the name changed
(``clip_1__dial_1_grip``, ``clip_1__plate_1_grip``) in a robot that did not.
It is ``clip_1_grip``, as when the sub-assembly is one link.
"""
import numpy as np
import pytest
from test_hidden_support_on_chain import _bolted, _comp, _hinge, _pose

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import CoordinateSystemState, GraphState, SubGraph

CLIP = "C:/cad/clip.SLDASM"
PLACES = {"clip-1": np.array([0.2, 0.0, 0.0]),
          "clip-2": np.array([-0.2, 0.0, 0.0])}
LID = {"parent": "base_1", "child": "lid_1", "type": "revolute"}


def _graph(dial_turns=True, turned=False, owner=None):
    """A lid, and two clips bolted to the base, each a plate with a dial and
    a coordinate system of its own."""
    parts = [_comp("plate-1", [0, 0, 0], fixed=True),
             _comp("dial-1", [0, 0, 0.02])]
    join = _hinge if dial_turns else (
        lambda a, b, at: _bolted(a, b, at, [a, b]))
    comps = [_comp("base-1", [0, 0, 0], fixed=True),
             _comp("lid-1", [0, 0.2, 0]),
             *(_comp(clip, at, sub=CLIP) for clip, at in PLACES.items())]
    edges = [_bolted("base-1", clip, at, ["base-1", f"{clip}/plate-1"])
             for clip, at in PLACES.items()]
    edges.append(_hinge("base-1", "lid-1", [0, 0.2, 0]))
    if turned:
        parts.reverse()
        comps = [comps[0], *reversed(comps[1:])]
        edges.reverse()
    frame = CoordinateSystemState(
        name="grip", document_from_frame=_pose([0, 0, 0.05]))
    frame.owner_component = owner
    return GraphState(
        robot_name="rig", source_assembly="C:/cad/rig.SLDASM",
        components=comps, edges=edges, ground=["base-1"],
        subassemblies={CLIP: SubGraph(
            components=parts, ground=["plate-1"],
            edges=[join("plate-1", "dial-1", [0, 0, 0.02])],
            coordinate_systems=[frame])})


def _frames(graph, *rows):
    model = build_model(graph, config={"base": "base_1",
                                       "joints": [LID, *rows]})
    return model, {p.name: p.parent_link for p in model.ports}


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("parent", [None, "base_1", "clip_1__plate_1"])
def test_name_is_the_sub_assemblys_however_its_parts_are_fixed(parent, turned):
    rows = [] if parent is None else [
        {"parent": parent, "child": "clip_1__dial_1", "type": "fixed"}]
    model, frames = _frames(_graph(turned=turned), *rows)
    assert "clip_1__dial_1" in {c.link_name for c in model.components}
    assert set(frames) == {"clip_1_grip", "clip_2_grip"}


def test_split_or_whole_the_name_is_the_same():
    model, frames = _frames(_graph(dial_turns=False))
    assert "clip_1" in {c.link_name for c in model.components}
    assert frames == {"clip_1_grip": "clip_1", "clip_2_grip": "clip_2"}


def test_frame_hangs_off_the_part_the_fewest_joints_move():
    """The dial turns in the plate: the clip's frame stays with the plate,
    though the dial's name comes first."""
    _model, frames = _frames(_graph(), *(
        {"parent": f"clip_{i}__plate_1", "child": f"clip_{i}__dial_1",
         "type": "revolute"} for i in (1, 2)))
    assert frames == {f"clip_{i}_grip": f"clip_{i}__plate_1" for i in (1, 2)}


def test_frame_built_on_a_part_is_named_after_that_part():
    _model, frames = _frames(_graph(owner="dial-1"))
    assert frames == {f"clip_{i}__dial_1_grip": f"clip_{i}__dial_1"
                      for i in (1, 2)}
