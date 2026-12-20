"""Parts SolidWorks fixes in one sub-assembly keep still against each other.

A part with the Fix flag has no freedom in its assembly, so two of them form
one body in the robot whatever mates they carry: mates that alone read as a
hinge, none at all, or only mates with parts outside the sub-assembly."""
import numpy as np
from test_classify_geo import Z, coinc_planes, conc, dup

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    MateEdge,
    MateGeo,
    SubGraph,
)

UNIT = "X:/unit.SLDASM"


def _comp(name, xyz=(0.0, 0.0, 0.0), path=None, fixed=False):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(name=name, link_name=name.replace("-", "_"),
                          part_path=path or f"X:/{name.split('-')[0]}.SLDPRT",
                          is_subassembly=path is not None,
                          world=[float(x) for x in w.flatten()], fixed=fixed)


def _edge(a, b, *mates, owners=()):
    geos = dup(*mates)
    for m in geos:
        m["owners"] = list(owners)
    pin = next(m for m in geos if m["type"] == "CONCENTRIC")
    return MateEdge(a=a, b=b, types=[m["type"] for m in geos],
                    axis_point=pin["points"][0], axis_dir=pin["dirs"][0],
                    mates=[MateGeo(**m) for m in geos])


def _hinge(a, b, p, owners=()):
    return _edge(a, b, conc(p, Z), coinc_planes(p, Z), owners=owners)


def _build(parts, edges, outside=(), extra=(), ground="base-1"):
    graph = GraphState(
        robot_name="r", source_assembly="r.SLDASM", ground=[ground],
        components=[_comp("base-1"), _comp("unit-1", path=UNIT), *extra],
        edges=list(outside))
    graph.subassemblies = {UNIT: SubGraph(components=parts, edges=edges)}
    return build_model(graph, config={"expand": ["unit"]})


def _body(model, part):
    """The link at the top of the fixed joints above ``part``."""
    above = {j.child: j for j in model.joints}
    link = next(n for n in {*above, *(j.parent for j in model.joints)}
                if n.endswith(part))
    while link in above and above[link].jtype == "fixed":
        link = above[link].parent
    return link


def _types(model):
    return {frozenset((j.parent.split("__")[-1], j.child.split("__")[-1])):
            j.jtype for j in model.joints}


def test_fixed_parts_joined_by_a_hinge_mate_do_not_turn():
    model = _build([_comp("frame-1", fixed=True), _comp("cap-1", fixed=True),
                    _comp("arm-1")],
                   [_hinge("frame-1", "cap-1", [0, 0, 0]),
                    _hinge("frame-1", "arm-1", [0.1, 0, 0])])
    assert _body(model, "cap_1") == _body(model, "frame_1")
    assert _types(model)[frozenset(("frame_1", "arm_1"))] == "revolute"


def test_a_part_that_is_not_fixed_still_turns():
    model = _build([_comp("frame-1", fixed=True), _comp("cap-1")],
                   [_hinge("frame-1", "cap-1", [0, 0, 0])])
    assert _types(model)[frozenset(("frame_1", "cap_1"))] == "revolute"


def test_a_fixed_part_without_mates_hangs_from_the_fixed_ones(capsys):
    # gear-2 has no mate; its twin gear-1 sits on the arm, which turns.  The
    # unit is held to the robot's origin, so nothing else locks its children
    model = _build([_comp("frame-1", fixed=True), _comp("arm-1"),
                    _comp("gear-1", [0.2, 0, 0]),
                    _comp("gear-2", [0.21, 0, 0], fixed=True)],
                   [_hinge("frame-1", "arm-1", [0.1, 0, 0]),
                    _edge("arm-1", "gear-1", conc([0.2, 0, 0], Z),
                          conc([0.2, 0.05, 0], Z),
                          coinc_planes([0.2, 0, 0], Z))], ground="unit-1")
    assert _body(model, "gear_2") == _body(model, "frame_1")
    assert _body(model, "gear_1") != _body(model, "frame_1")
    assert "it is fixed in its sub-assembly" in capsys.readouterr().out


def test_fixed_parts_mated_only_outside_keep_together():
    # one shaft outside carries a hinge to each of the two fixed parts; the
    # unit turns on it as one body
    out = [_edge("shaft-1", "unit-1", conc([0, 0, 0], Z),
                 coinc_planes([0, 0, 0], Z),
                 owners=["shaft-1", "unit-1/frame-1"]),
           _edge("base-1", "shaft-1", conc([0, 0, 0], Z),
                 conc([0.05, 0, 0], Z), coinc_planes([0, 0, 0], Z))]
    tail = _edge("shaft-1", "unit-1", conc([0, 0, 0.1], Z),
                 coinc_planes([0, 0, 0.1], Z),
                 owners=["shaft-1", "unit-1/cap-1"])
    out[0].types += tail.types
    out[0].mates += tail.mates
    model = _build([_comp("frame-1", fixed=True),
                    _comp("cap-1", [0, 0, 0.1], fixed=True)], [],
                   outside=out, extra=[_comp("shaft-1")])
    assert _body(model, "cap_1") == _body(model, "frame_1")
    assert _body(model, "frame_1") != _body(model, "shaft_1")


def test_a_fixed_unit_is_held_by_the_part_fixed_in_it():
    # drive-1 is fixed in the unit as a whole.  Inside it the servo is fixed
    # and the horn, which sits at the drive's origin, turns on the servo
    drive = "X:/drive.SLDASM"
    graph = GraphState(
        robot_name="r", source_assembly="r.SLDASM", ground=["unit-1"],
        components=[_comp("unit-1", path=UNIT)], edges=[])
    graph.subassemblies = {
        UNIT: SubGraph(
            components=[_comp("battery-1", [0.3, 0, 0], fixed=True),
                        _comp("frame-1", [0.2, 0, 0], fixed=True),
                        _comp("drive-1", path=drive, fixed=True)],
            edges=[_hinge("battery-1", "frame-1", [0.3, 0, 0]),
                   _hinge("drive-1", "frame-1", [0.2, 0, 0],
                          owners=["drive-1/servo-1", "frame-1"])]),
        drive: SubGraph(
            components=[_comp("servo-1", [0.1, 0, 0], fixed=True),
                        _comp("horn-1")],
            edges=[_hinge("servo-1", "horn-1", [0, 0, 0])])}
    model = build_model(graph, config={"expand": ["unit", "drive"]})
    assert _types(model)[frozenset(("servo_1", "horn_1"))] == "revolute"
    for part in ("battery_1", "frame_1"):
        assert _body(model, part) == _body(model, "servo_1")
