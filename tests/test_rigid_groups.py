"""The rigid groups a build makes into one link (``rigid_groups``)."""
import numpy as np
import pytest
from test_expand_invariants import FLEX_INSTANCE
from test_hidden_part_mass import _servo_with_hidden_cover

from sw2robot.exporter.instance_tree import InstanceTree
from sw2robot.exporter.mass_model import MassModel, record_inertial
from sw2robot.exporter.rigid_groups import (
    SW2URDF,
    VARIANT,
    expanded_sw2urdf_group,
    fixed_rows,
    group_inertial,
    lumped_links,
    sw2urdf_groups,
    variant_group,
    whole_instance_inertial,
)


def _swcfg():
    return {"links": {
        "plate-1": {"link_name": "plate", "extra_components": ["nut-1",
                                                              "nut-2"]},
        "arm-1": {"link_name": "arm"},
    }}


def test_sw2urdf_links_are_groups_carried_by_their_main_component():
    groups = sw2urdf_groups(_swcfg())
    assert [g.link for g in groups] == ["plate-1", "arm-1"]
    plate, arm = groups
    assert plate.kind == SW2URDF and plate.folded
    assert plate.carrier == "plate-1"
    assert plate.riders == ("nut-1", "nut-2")
    assert arm.members == ("arm-1",) and arm.riders == ()


def test_fixed_rows_hang_the_riders_from_the_carrier():
    rows = fixed_rows(sw2urdf_groups(_swcfg())[0])
    assert [(r["parent"], r["child"], r["type"]) for r in rows] == [
        ("plate-1", "nut-1", "fixed"), ("plate-1", "nut-2", "fixed")]
    assert all(r["name"] is None and r["axis_dir"] is None for r in rows)


def test_lumped_links_are_the_riders_of_folded_groups_in_the_model():
    groups = [*sw2urdf_groups(_swcfg()),
              variant_group("unit", ["case", "horn"], "case"),
              expanded_sw2urdf_group("sub-1", "sub-1/a-1",
                                     ["sub-1/a-1", "sub-1/b-1"])]
    link_of = {"nut-1": "nut_1", "horn": "horn", "sub-1/b-1": "b_1"}
    # nut-2 is not in the model; an expanded SW2URDF link is not folded
    assert lumped_links(groups, link_of) == ["nut_1", "horn"]
    assert groups[2].kind == VARIANT


def test_an_expanded_sw2urdf_link_holds_its_parts_to_its_anchor():
    names = ["base", "sub-1/a-1", "sub-1/b-1", "sub-1/c-1", "sub-10/d-1"]
    group = expanded_sw2urdf_group("sub-1", "sub-1/b-1", names,
                                   exclude={"sub-1/c-1"})
    assert not group.folded
    assert group.carrier == "sub-1/b-1"
    assert group.riders == ("sub-1/a-1",)


def test_a_kept_whole_instance_weighs_what_its_parts_lumped_weigh():
    """The record's mass properties of a sub-assembly and its parts
    combined in its frame are the same rigid body."""
    tree = InstanceTree(_servo_with_hidden_cover())
    node = tree.find(FLEX_INSTANCE)
    whole = whole_instance_inertial(node, MassModel(tree), node.world)
    by_path = {n.path: n for n in tree}
    parts = [c.path for c in node.children]
    lumped = group_inertial(
        variant_group(node.path, [node.path, *parts], node.path),
        lambda m: None if m == node.path else record_inertial(
            by_path[m].record),
        lambda m: by_path[m].world)
    assert lumped["mass"] == pytest.approx(whole["mass"])
    np.testing.assert_allclose(lumped["com"], whole["com"], atol=1e-12)


def _link_inertial_world(built, link):
    """A link's mass and centre of mass in the root frame (zero pose)."""
    mass, com, _inertia = built.urdf.inertials[link]
    pose = built.urdf.link_poses()[link]
    return mass, (pose @ np.append(com, 1.0))[:3]


def test_a_variant_link_weighs_what_the_kept_whole_link_weighs(tmp_path):
    """A sub-assembly kept whole and the same sub-assembly folded into one
    link by a build variant are the same rigid body: same mass, same centre
    of mass, its hidden part included."""
    import expand_invariants as ei

    graph = _servo_with_hidden_cover()
    whole = ei.build(graph, tmp_path / "whole",
                     config=f"no_expand: [{FLEX_INSTANCE}]\n")
    folded = ei.build(graph, tmp_path / "folded",
                      config="variants:\n  folded:\n    default: no_expand\n",
                      variant="folded")
    # the parts are keyed by their link names: the instance's link kept
    # whole, the case's link folded
    w_link = whole.parts["servo_1"][0]
    f_link = folded.parts["servo_1__case_1"][0]
    (mw, cw), (mf, cf) = (_link_inertial_world(whole, w_link),
                          _link_inertial_world(folded, f_link))
    assert mf == pytest.approx(mw, rel=1e-5)
    np.testing.assert_allclose(cf, cw, atol=1e-6)
