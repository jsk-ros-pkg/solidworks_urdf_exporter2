"""A ``base:`` naming a sub-assembly the normal build keeps whole.

A build variant starts from the fully expanded model, where no link carries
the sub-assembly's name.  The variant must root at the part the sub-assembly
is fixed by (the normal build's root frame), not at whichever of its parts
sorts first by name -- here a screw, as upper-case names sort first.
"""
import numpy as np
from test_classify_geo import Z, coinc_planes, conc, dup
from test_expand import _comp, _edge

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import GraphState, SubGraph
from sw2robot.exporter.variant import build_variant, expanded_model

SUB = "X:/fake/chassis.SLDASM"


def _screw_mate(p):
    """A screw's M3 shank in its hole: welded, so the chassis stays whole."""
    shank = conc(p, Z)
    shank["radii"] = [0.0015, 0.0015]
    return dup(shank, coinc_planes(p, Z))


def _graph():
    screws = [_comp(f"ISO 7045 M3x6-{i}", f"ISO_7045_M3x6_{i}",
                    xyz=(x, 0.03, 0.01))
              for i, x in ((1, 0.05), (2, -0.05))]
    plate = _comp("plate-1", "plate_1")
    plate.fixed = True
    sub = SubGraph(
        components=[*screws, plate],
        edges=[_edge(s.name, "plate-1", _screw_mate(s.world[3::4][:3]))
               for s in screws],
        ground=["plate-1"])
    chassis = _comp("chassis-1", "chassis_1", xyz=(0, 0, 0.1), sub=True,
                    path=SUB)
    chassis.fixed = True
    arm = _comp("arm-1", "arm_1", xyz=(0.1, 0, 0.12))
    hinge = _edge("chassis-1", "arm-1",
                  dup(conc([0.1, 0, 0.12], Z),
                      coinc_planes([0.1, 0, 0.12], Z)))
    for g in hinge.mates:
        g.owners = ["chassis-1/plate-1", "arm-1"]
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=[arm, chassis], edges=[hinge],
                      ground=["chassis-1"], subassemblies={SUB: sub})


def _arm_origin(model):
    joint = next(j for j in model.joints if j.child.endswith("arm_1"))
    return np.asarray(joint.xyz, float)


def test_variant_roots_at_the_part_a_base_subassembly_is_fixed_by():
    graph = _graph()
    config = {"base": "chassis_1", "variants": {"modules": {}}}
    normal = build_model(graph, base_hint="chassis_1", config=config)
    assert normal.base_link == "chassis_1"

    expanded = expanded_model(graph, config, base_hint="chassis_1")
    assert expanded.base_link == "chassis_1__plate_1"

    variant, plan = build_variant(graph, config, "modules", model=expanded)

    assert plan.ok
    assert variant.base_link == "chassis_1"
    np.testing.assert_allclose(_arm_origin(variant), _arm_origin(normal))
    np.testing.assert_allclose(_arm_origin(variant), [0.1, 0.0, 0.02])
