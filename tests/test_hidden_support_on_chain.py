"""A hidden part kept as a frame stays on the chain of the parts it holds.

A sub-assembly hinged on an arm has a hidden part, Fixed in the
sub-assembly, that a visible bearing turns on; the build keeps it as a
frame-only link so the bearing has something to hang on.  A joint config
written before that part was kept has no row for it.  Fixed to the base, it
would make the bearing's mate a loop closure across every joint of the arm,
and a coordinate system drawn in the sub-assembly would land on it, since it
would be the sub-assembly's part closest to the base.  It rides the visible
part it is mated to instead, as long as every part it is mated to rides a
configured joint; one the base side holds keeps the base.
"""
import contextlib
import io

import numpy as np

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    CoordinateSystemState,
    GraphState,
    MateEdge,
    MateGeo,
    SubGraph,
)

PLANE, CYLINDER = 3, 4
SUB_PATH = "C:/cad/pulley.SLDASM"
# the sub-assembly sits on the arm, its parts on one axis along world Z
SUB_AT = np.array([0.2, 0.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])
HIDDEN = "pulley-1/wheel-1"
HIDDEN_LINK = "pulley_1__wheel_1"
BEARING_LINK = "pulley_1__bearing_1"
AXLE_LINK = "pulley_1__axle_1"
ARM_LINK = "arm_1"


def _pose(xyz):
    t = np.eye(4)
    t[:3, 3] = xyz
    return [float(x) for x in t.flatten()]


def _comp(name, xyz, sub=None, fixed=False):
    return ComponentState(
        name=name, link_name=name.replace("-", "_"),
        part_path=sub or f"C:/cad/{name.split('-')[0]}.SLDPRT",
        is_subassembly=sub is not None, world=_pose(xyz), fixed=fixed,
        sw_mass=0.05, sw_com=[0, 0, 0],
        sw_inertia=[1e-5, 0, 0, 1e-5, 0, 1e-5])


def _mate(kind, etype, point, owners, radius=None):
    p = [float(x) for x in point]
    return MateGeo(type=kind, etypes=[etype, etype], points=[p, p],
                   dirs=[list(Z), list(Z)], radii=[radius, radius],
                   owners=list(owners))


def _edge(a, b, mates):
    # SolidWorks lists each mate once per component
    mates = list(mates) + list(mates)
    return MateEdge(a=a, b=b, types=[m.type for m in mates], mates=mates)


def _hinge(a, b, point, owners=None):
    """A hinge about Z through ``point``: CONCENTRIC + COINCIDENT."""
    owners = owners or [a, b]
    point = np.asarray(point, float)
    return _edge(a, b, [_mate("CONCENTRIC", CYLINDER, point, owners, 0.004),
                        _mate("COINCIDENT", PLANE, point + 0.005 * Z,
                              owners)])


def _bolted(a, b, point, owners):
    """Two bolts along Z and a face: a rigid mount."""
    point = np.asarray(point, float)
    bolts = [_mate("CONCENTRIC", CYLINDER, point + np.array([x, 0.01, 0.0]),
                   owners, 0.0015) for x in (0.01, -0.01)]
    return _edge(a, b, [*bolts, _mate("COINCIDENT", PLANE, point, owners)])


def _graph(held_by_base):
    """A base, an arm hinged on it, and the pulley sub-assembly hinged on
    the arm by its axle.

    In the sub-assembly the wheel is Fixed and hidden, the bearing turns on
    it and sits on the axle, and a coordinate system is drawn on the
    sub-assembly's own origin.  With ``held_by_base`` the wheel is also
    bolted to the base.
    """
    sub = SubGraph(
        components=[_comp("wheel-1", (0, 0, 0), fixed=True),
                    _comp("bearing-1", (0, 0, 0)),
                    _comp("axle-1", (0, 0, 0.01))],
        edges=[_hinge("wheel-1", "bearing-1", (0, 0, 0)),
               _hinge("axle-1", "bearing-1", (0, 0, 0))],
        coordinate_systems=[CoordinateSystemState(
            name="port", document_from_frame=_pose((0, 0, 0.02)))])
    edges = [_hinge("base-1", "arm-1", (0.05, 0, 0)),
             _hinge("arm-1", "pulley-1", SUB_AT,
                    owners=["arm-1", "pulley-1/axle-1"])]
    if held_by_base:
        edges.append(_bolted("base-1", "pulley-1", SUB_AT - 0.03 * Z,
                             owners=["base-1", HIDDEN]))
    return GraphState(
        robot_name="r", source_assembly="r.SLDASM",
        components=[_comp("base-1", (0, 0, 0), fixed=True),
                    _comp("arm-1", (0.1, 0, 0)),
                    _comp("pulley-1", SUB_AT, sub=SUB_PATH)],
        edges=edges, ground=["base-1"], hidden=[HIDDEN],
        subassemblies={SUB_PATH: sub})


# a row for every part but the hidden one, as a config written before that
# part was kept has them
CONFIG = {"base": "base-1",
          "joints": [{"parent": "base_1", "child": ARM_LINK,
                      "type": "revolute"},
                     {"parent": ARM_LINK, "child": AXLE_LINK,
                      "type": "revolute"},
                     {"parent": AXLE_LINK, "child": BEARING_LINK,
                      "type": "fixed"}]}


def _build(held_by_base=False):
    with contextlib.redirect_stdout(io.StringIO()):
        return build_model(_graph(held_by_base), config=CONFIG)


def _ancestors(model, link):
    parent = {j.child: j.parent for j in model.joints}
    out = []
    while link in parent:
        link = parent[link]
        out.append(link)
    return out


def test_the_hidden_part_is_kept_as_a_frame():
    model = _build()
    wheel = next(c for c in model.components if c.name == HIDDEN)
    assert wheel.frame_only


def test_a_hidden_part_without_a_row_rides_the_bearing_it_holds():
    model = _build()
    joint = next(j for j in model.joints if j.child == HIDDEN_LINK)
    assert joint.jtype == "fixed"
    assert joint.parent == BEARING_LINK
    assert ARM_LINK in _ancestors(model, HIDDEN_LINK)


def test_the_bearing_on_the_hidden_part_closes_no_loop():
    model = _build()
    closures = (model.loop_closures or {}).get("closures") or []
    assert not [c for c in closures
                if HIDDEN_LINK in (c["link_a"], c["link_b"])]


def test_a_frame_drawn_in_the_sub_assembly_moves_with_the_arm():
    model = _build()
    port = next(p for p in model.ports if p.name == "port")
    assert port.parent_link == AXLE_LINK
    assert ARM_LINK in _ancestors(model, port.parent_link)


def test_a_hidden_part_the_base_holds_keeps_the_base():
    model = _build(held_by_base=True)
    joint = next(j for j in model.joints if j.child == HIDDEN_LINK)
    assert joint.parent == model.base_link
