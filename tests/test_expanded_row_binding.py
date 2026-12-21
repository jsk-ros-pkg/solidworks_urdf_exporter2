"""A joint config written while a sub-assembly is kept whole builds the same
joints once the sub-assembly is expanded.

The kept-whole build sees one link for the sub-assembly and one mate edge
to it, made of every mate of every part inside.  Expanded, a row naming the
sub-assembly binds to one of its parts (``_bind_expanded``), which must find
the same joint from the parts' own mates.  The graphs are synthetic
``graph.json`` files written here.
"""
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

from sw2robot.exporter.state import SCHEMA_VERSION

EYE = np.eye(4).flatten().tolist()


def _world(xyz):
    T = np.eye(4)
    T[:3, 3] = xyz
    return T.flatten().tolist()


def _component(name, path, world=None, fixed=False, sub=False):
    return {"name": name, "link_name": name.replace("-", "_"),
            "part_path": path, "is_subassembly": sub,
            "world": world or EYE, "fixed": fixed, "sw_mass": 0.1,
            "sw_com": [0.0, 0.0, 0.0],
            "sw_inertia": [1e-4, 0.0, 0.0, 1e-4, 0.0, 1e-4]}


def _mate(kind, etype, point, direction, owners, radius=None):
    return {"type": kind, "etypes": [etype, etype],
            "points": [list(point), list(point)],
            "dirs": [list(direction), list(direction)],
            "radii": [radius, radius], "owners": list(owners)}


def _edge(a, b, mates):
    out = {"a": a, "b": b, "types": [m["type"] for m in mates],
           "mates": mates, "force_fixed": False}
    conc = next((m for m in mates if m["type"] == "CONCENTRIC"), None)
    if conc is not None:
        out["axis_point"], out["axis_dir"] = conc["points"][0], conc["dirs"][0]
    return out


def _hinge(point, owners, radius=0.004):
    """A concentric pin and a face on it, about +Z through ``point``."""
    return [_mate("CONCENTRIC", 4, point, (0, 0, 1), owners, radius),
            _mate("COINCIDENT", 3, point, (0, 0, 1), owners)]


def _graph(components, edges, subassemblies, name="rig"):
    return {"schema_version": SCHEMA_VERSION, "robot_name": name,
            "source_assembly": f"{name}.SLDASM", "components": components,
            "edges": edges, "ground": [], "subassemblies": subassemblies,
            "deep_worlds": {}, "hidden": [], "limit_joints": [],
            "joints": []}


def _sub(components, edges, ground=()):
    return {"components": components, "edges": edges, "ground": list(ground),
            "coordinate_systems": [], "limit_joints": []}


def _build(tmp_path, graph, config):
    pytest.importorskip("skrobot")
    from sw2robot.exporter.export import build

    pkg = tmp_path / graph["robot_name"]
    pkg.mkdir()
    (pkg / "graph.json").write_text(json.dumps(graph))
    path = pkg / "rig.joints.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    build(str(pkg), config_path=str(path), check_geometry=False)
    root = ET.parse(pkg / "urdf" / f"{graph['robot_name']}.urdf").getroot()
    out = {}
    for j in root.findall("joint"):
        axis = j.find("axis")
        out[j.find("child").get("link")] = (
            j.get("type"), j.find("parent").get("link"),
            None if axis is None else [float(v)
                                       for v in axis.get("xyz").split()])
    return out


def _rigid(owners, at=(0.0, 0.0, 0.0)):
    """A lock: the two parts keep their saved pose."""
    return [_mate("LOCK", 3, at, (0, 0, 1), owners)]


def _nested_arm():
    """``Base-1`` turns ``Arm-1`` on a hinge whose pin is on ``Horn-1``,
    a part of ``Servo-1``, which is a sub-assembly inside ``Arm-1``."""
    servo = _sub([_component("Case-1", "C:/cad/Case.SLDPRT", fixed=True),
                  _component("Horn-1", "C:/cad/Horn.SLDPRT",
                             _world((0, 0, 0.02)))],
                 [_edge("Case-1", "Horn-1",
                        _hinge((0, 0, 0.02), ("Case-1", "Horn-1")))],
                 ground=["Case-1"])
    arm = _sub([_component("Bracket-1", "C:/cad/Bracket.SLDPRT", fixed=True),
                _component("Servo-1", "C:/cad/Servo.SLDASM", sub=True)],
               [_edge("Bracket-1", "Servo-1",
                      _rigid(("Bracket-1", "Servo-1/Case-1")))],
               ground=["Bracket-1"])
    top = [_component("Base-1", "C:/cad/Base.SLDPRT", fixed=True),
           _component("Arm-1", "C:/cad/Arm.SLDASM", _world((0, 0, 0.05)),
                      sub=True)]
    pin = (0.0, 0.0, 0.07)
    edges = [_edge("Base-1", "Arm-1",
                   _hinge(pin, ("Base-1", "Arm-1/Servo-1/Horn-1")))]
    return _graph(top, edges, {"C:/cad/Arm.SLDASM": arm,
                               "C:/cad/Servo.SLDASM": servo})


KEPT_WHOLE_ARM = {"base": "Base_1", "joints": [
    {"parent": "Base_1", "child": "Arm_1", "type": "revolute",
     "lower": -1.0, "upper": 1.0}]}


@pytest.mark.parametrize("extra", [{"expand": ["Arm"]},
                                   {"expand": ["Arm"], "no_expand": ["Servo"]}])
def test_a_row_into_a_nested_part_binds_to_it(tmp_path, extra):
    """The pin of the arm's hinge is on a part of a sub-assembly nested in
    the arm: the row binds to that part, expanded or kept whole."""
    joints = _build(tmp_path, _nested_arm(), {**KEPT_WHOLE_ARM, **extra})
    moving = {c: j for c, j in joints.items() if j[0] == "revolute"
              and j[1] == "base_link"}
    assert len(moving) == 1, joints
    (child, (_t, _p, axis)), = moving.items()
    assert child.startswith("Arm_1__Servo_1")
    assert np.allclose(np.abs(axis), [0, 0, 1])


def _unit_with_core():
    """``Unit-1`` holds ``Core-1``, a sub-assembly fixed in it, whose
    ``Plate-1`` is fixed in it and carries ``Lever-1`` on a hinge.  The unit
    is locked to ``Base-1``; ``Box-1`` sits on it with no mate at all."""
    core = _sub([_component("Plate-1", "C:/cad/Plate.SLDPRT", fixed=True),
                 _component("Lever-1", "C:/cad/Lever.SLDPRT",
                            _world((0.02, 0, 0)))],
                [_edge("Lever-1", "Plate-1",
                       _hinge((0.02, 0, 0), ("Lever-1", "Plate-1")))],
                ground=["Plate-1"])
    unit = _sub([_component("Core-1", "C:/cad/Core.SLDASM", fixed=True,
                            sub=True)], [], ground=["Core-1"])
    top = [_component("Base-1", "C:/cad/Base.SLDPRT", fixed=True),
           _component("Unit-1", "C:/cad/Unit.SLDASM", _world((0, 0, 0.05)),
                      sub=True),
           _component("Box-1", "C:/cad/Box.SLDPRT", _world((0, 0, 0.09)))]
    edges = [_edge("Base-1", "Unit-1",
                   _rigid(("Base-1", "Unit-1/Core-1/Plate-1"),
                          (0, 0, 0.05)))]
    return _graph(top, edges, {"C:/cad/Unit.SLDASM": unit,
                               "C:/cad/Core.SLDASM": core})


def test_a_fixed_row_with_no_mate_holds_the_unit_frame(tmp_path):
    """The kept-whole build fixed a mate-less part to the unit's link, whose
    frame is the part fixed in it: expanded, the row binds to that part,
    here two levels down."""
    config = {"base": "Base_1", "expand": ["Unit"], "joints": [
        {"parent": "Base_1", "child": "Unit_1", "type": "fixed"},
        {"parent": "Unit_1", "child": "Box_1", "type": "fixed"}]}
    joints = _build(tmp_path, _unit_with_core(), config)
    assert joints["Box_1"][:2] == ("fixed", "Unit_1__Core_1__Plate_1")


def _split_hinge():
    """``Unit-1`` turns on ``Base-1`` about +Z through (0, 0, 0.05), but no
    one part of it has a mate with an axis: ``Plate-1`` lies on a face of
    the base and the tip of ``Core-1``'s ``Pin-1``, a part one level down,
    sits on a point of it.  Taken together the mates leave the turn."""
    core = _sub([_component("Pin-1", "C:/cad/Pin.SLDPRT", fixed=True)], [],
                ground=["Pin-1"])
    unit = _sub([_component("Plate-1", "C:/cad/Plate.SLDPRT", fixed=True),
                 _component("Core-1", "C:/cad/Core.SLDASM", fixed=True,
                            sub=True)], [], ground=["Plate-1", "Core-1"])
    top = [_component("Base-1", "C:/cad/Base.SLDPRT", fixed=True),
           _component("Unit-1", "C:/cad/Unit.SLDASM", _world((0, 0, 0.05)),
                      sub=True)]
    at = (0.0, 0.0, 0.05)
    edges = [_edge("Base-1", "Unit-1", [
        _mate("COINCIDENT", 3, at, (0, 0, 1),
              ("Base-1", "Unit-1/Plate-1")),
        _mate("COINCIDENT", 0, at, (1, 0, 0),
              ("Base-1", "Unit-1/Core-1/Pin-1"))])]
    return _graph(top, edges, {"C:/cad/Unit.SLDASM": unit,
                               "C:/cad/Core.SLDASM": core})


SPLIT_ROWS = {"base": "Base_1", "joints": [
    {"parent": "Base_1", "child": "Unit_1", "type": "revolute",
     "lower": -1.0, "upper": 1.0}]}


@pytest.mark.parametrize("extra", [{}, {"expand": ["Unit"]}])
def test_a_hinge_carried_by_several_parts_keeps_its_axis(tmp_path, capsys,
                                                       extra):
    """Kept whole, the unit's one edge has the axis; expanded, the row binds
    to the part holding the unit and keeps the axis of all the mates."""
    joints = _build(tmp_path, _split_hinge(), {**SPLIT_ROWS, **extra})
    assert "defaulting to world +Z" not in capsys.readouterr().out
    child = "Unit_1__Plate_1" if extra else "Unit_1"
    jtype, parent, axis = joints[child]
    assert (jtype, parent) == ("revolute", "base_link")
    assert np.allclose(np.abs(axis), [0, 0, 1])


def test_an_ambiguous_row_names_the_candidates(tmp_path):
    """A row whose parts have mates but no axis, even together, stays an
    error, and the error lists the parts that are mated."""
    from sw2robot.exporter.jointcfg import ConfigError

    graph = _split_hinge()
    graph["edges"][0]["mates"].pop()          # the pin's point goes
    graph["edges"][0]["types"].pop()
    with pytest.raises(ConfigError, match="Unit-1/Plate-1"):
        _build(tmp_path, graph, {**SPLIT_ROWS, "expand": ["Unit"]})
