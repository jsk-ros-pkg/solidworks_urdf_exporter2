"""A movable joints.yaml row across a pair a CAD LOCK mate holds.

The LOCK leaves the pair no motion, so no mate gives the row an axis.  The
build says that a LOCK holds the pair and what to do, instead of asking for a
part name that then builds a joint along the world +Z default; with an
explicit ``axis_dir`` it builds the row and reports the override.
"""
import numpy as np
import pytest

from sw2robot.exporter import report
from sw2robot.exporter.jointcfg import ConfigError
from sw2robot.exporter.model import _bind_expanded, _lock_record, build_model
from sw2robot.exporter.state import ComponentState, GraphState, MateEdge, MateGeo

PLANE = 3


def _lock_rec():
    return {"types": ["COINCIDENT", "LOCK"], "axis": None,
            "mates": [{"type": "LOCK", "etypes": [6, 6],
                       "points": [[0, 0, 0], [0, 0, 0]],
                       "dirs": [[1, 0, 0], [1, 0, 0]], "radii": [0, 0],
                       "owners": ["base", "sub/servo"]}]}


def test_expanded_row_on_a_locked_pair_names_the_lock():
    adjacency = {frozenset(("sub/servo", "base")): _lock_rec()}
    with pytest.raises(ConfigError) as err:
        _bind_expanded([], ["sub/servo", "sub/horn"], ["base"], adjacency,
                       True, "sub", "base")
    msg = str(err.value)
    assert "a LOCK mate holds 'sub/servo' and 'base' rigid in the CAD" in msg
    assert "remove the row, make it fixed, or give an explicit axis_dir" in msg
    assert "name the part" not in msg


def test_expanded_row_on_a_synthetic_lock_keeps_the_old_message():
    # a LOCK the build made (a sub-assembly's grounded parts) is no CAD mate
    adjacency = {frozenset(("sub/servo", "base")): _lock_record()}
    with pytest.raises(ConfigError) as err:
        _bind_expanded([], ["sub/servo"], ["base"], adjacency, True, "sub",
                       "base")
    assert "LOCK" not in str(err.value)
    assert "name the part in the joint config" in str(err.value)


def _comp(name, xyz=(0, 0, 0)):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(
        name=name, link_name=name, part_path=f"{name}.SLDPRT",
        is_subassembly=False, world=[float(x) for x in w.flatten()])


def _graph():
    lock = MateGeo(type="LOCK", etypes=[6, 6], points=[[0, 0, 0]] * 2,
                   dirs=[[1, 0, 0]] * 2, radii=[0.0, 0.0],
                   owners=["frame", "slider"])
    face = MateGeo(type="COINCIDENT", etypes=[PLANE, PLANE],
                   points=[[0, 0, 0.05]] * 2, dirs=[[0, 0, 1]] * 2,
                   radii=[None, None])
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[_comp("frame"), _comp("slider", (0, 0, 0.1))],
        edges=[MateEdge(a="frame", b="slider", types=["COINCIDENT", "LOCK"],
                        mates=[face, lock])],
        ground=["frame"], base="frame")


def test_named_part_row_on_a_locked_pair_stops_without_axis_dir():
    cfg = {"base": "frame", "joints": [
        {"parent": "frame", "child": "slider", "type": "prismatic"}]}
    with pytest.raises(ConfigError) as err:
        build_model(_graph(), config=cfg)
    msg = str(err.value)
    assert ("joint config 'frame->slider' makes a prismatic joint, but a "
            "LOCK mate holds 'frame' and 'slider' rigid in the CAD") in msg
    assert "give an explicit axis_dir to override the LOCK on purpose" in msg


def test_named_part_row_with_axis_dir_overrides_the_lock_loudly():
    cfg = {"base": "frame", "joints": [
        {"parent": "frame", "child": "slider", "type": "prismatic",
         "axis_dir": [1, 0, 0]}]}
    with report.collecting() as notes:
        model = build_model(_graph(), config=cfg)
    j = next(j for j in model.joints if j.child == "slider")
    assert j.jtype == "prismatic"
    said = [n.message for n in notes if n.kind == "cad"]
    assert any("LOCK mate holds 'frame' and 'slider'" in m
               and "the LOCK is overridden: the joint takes the row's "
               "axis_dir" in m for m in said), said
