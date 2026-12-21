"""The shared walk of a graph's sub-assembly instance tree."""

import numpy as np

from sw2robot.exporter.instance_tree import (
    InstanceTree,
    instanced_file,
    instances_subassembly,
    level_anchors,
)
from sw2robot.exporter.model import from_graph, make_component
from sw2robot.exporter.state import ComponentState, GraphState, SubGraph


def _at(x=0.0, y=0.0, z=0.0, yaw=0.0):
    m = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    m[:2, :2] = [[c, -s], [s, c]]
    m[:3, 3] = (x, y, z)
    return m


def _comp(name, link, world, path=None, sub=False, **kw):
    return ComponentState(name=name, link_name=link, part_path=path,
                          is_subassembly=sub,
                          world=list(np.asarray(world).ravel()), **kw)


def _graph(components, subs, **kw):
    return GraphState(robot_name="r", source_assembly="r.SLDASM",
                      components=components, subassemblies=subs, **kw)


def _nested():
    """``arm-1`` (an ``arm`` instance) holds ``hand-1`` (a ``hand``
    instance) and ``link-1``; ``hand-1`` holds ``finger-1``."""
    hand = SubGraph(components=[_comp("finger-1", "finger", _at(z=0.1),
                                      "finger.SLDPRT")])
    arm = SubGraph(components=[
        _comp("hand-1", "hand", _at(x=0.5, yaw=np.pi / 2), "hand.SLDASM",
              sub=True),
        _comp("link-1", "link", _at(y=0.2), "link.SLDPRT")])
    comps = [_comp("base-1", "base", _at(), "base.SLDPRT"),
             _comp("arm-1", "arm", _at(x=1.0), "arm.SLDASM", sub=True)]
    return comps, {"arm.SLDASM": arm, "hand.SLDASM": hand}


def test_nested_instances_are_walked_in_preorder_and_composed():
    comps, subs = _nested()
    tree = InstanceTree(_graph(comps, subs))
    assert [n.path for n in tree] == [
        "base-1", "arm-1", "arm-1/hand-1", "arm-1/hand-1/finger-1",
        "arm-1/link-1"]
    finger = tree.find("arm-1/hand-1/finger-1")
    assert finger.parent.path == "arm-1/hand-1"
    assert finger.parent.parent is tree.find("arm-1")
    assert finger.depth == 2 and finger.part_id == finger.path
    assert not finger.posed
    np.testing.assert_allclose(
        finger.world, _at(x=1.0) @ _at(x=0.5, yaw=np.pi / 2) @ _at(z=0.1))
    np.testing.assert_allclose(finger.local, _at(z=0.1))
    assert tree.find("arm-1").is_instance
    assert not tree.find("arm-1/link-1").is_instance
    assert tree.find("arm-1/nothing-1") is None
    assert tree.find("base-1/finger-1") is None
    assert finger.link_stem == "arm__hand__finger"
    assert finger.link_name == "arm__hand__finger"


def test_hidden_parent_hides_its_visible_children():
    comps, subs = _nested()
    tree = InstanceTree(_graph(comps, subs, hidden=["arm-1/hand-1"]))
    hand = tree.find("arm-1/hand-1")
    finger = tree.find("arm-1/hand-1/finger-1")
    assert hand.hidden and hand.effective_hidden
    assert not finger.hidden and finger.effective_hidden
    assert [n.path for n in tree.visible()] == [
        "base-1", "arm-1", "arm-1/link-1"]
    # the build drops a hidden part, so it gets no expanded link name
    assert hand.link_name is None and finger.link_name is None
    assert tree.find("arm-1/link-1").link_name == "arm__link"


def test_flexible_instance_is_posed_by_deep_worlds():
    comps, subs = _nested()
    posed_hand = _at(x=2.0, y=1.0, yaw=0.3)
    graph = _graph(comps, subs, deep_worlds={
        "arm-1": list(_at(x=1.0).ravel()),
        "arm-1/hand-1": list(posed_hand.ravel())})
    tree = InstanceTree(graph)
    hand = tree.find("arm-1/hand-1")
    finger = tree.find("arm-1/hand-1/finger-1")
    assert hand.posed and not finger.posed
    np.testing.assert_allclose(hand.world, posed_hand)
    # what is under a posed instance follows the pose, not the saved layout
    np.testing.assert_allclose(finger.world, posed_hand @ _at(z=0.1))
    # the top level can be taken as saved
    moved = _graph(comps, subs, deep_worlds={
        "arm-1": list(_at(x=9.0).ravel())})
    np.testing.assert_allclose(InstanceTree(moved).find("arm-1").world,
                               _at(x=9.0))
    np.testing.assert_allclose(
        InstanceTree(moved, pose_roots=False).find("arm-1/link-1").world,
        _at(x=1.0) @ _at(y=0.2))


def test_repeated_link_names_get_the_suffix_the_build_gives():
    sub = SubGraph(components=[
        _comp("p-1", "p", _at(z=0.1), "p.SLDPRT"),
        _comp("p-2", "p", _at(z=0.2), "p.SLDPRT"),
        _comp("v-1", "v", _at(x=0.3), "v.SLDASM", sub=True)])
    inner = SubGraph(components=[_comp("q-1", "q", _at(), "q.SLDPRT")])
    comps = [_comp("u-1", "u", _at(), "u.SLDASM", sub=True),
             _comp("u-2", "u", _at(x=1.0), "u.SLDASM", sub=True),
             _comp("taken-1", "u__v__q", _at(y=1.0), "t.SLDPRT")]
    graph = _graph(comps, {"u.SLDASM": sub, "v.SLDASM": inner})
    tree = InstanceTree(graph)
    names = {n.path: n.link_name for n in tree}
    assert names["u-1/p-1"] == "u__p"
    assert names["u-1/p-2"] == "u__p_2"
    assert names["u-2/p-1"] == "u__p_3"
    assert tree.find("u-1/p-2").link_stem == "u__p"
    # the build, told to expand everything, names its links the same way
    built, _adjacency, _ground = from_graph(graph, expand=[""])
    assert {c.name: c.link_name for c in built} == {
        path: name for path, name in names.items()
        if not tree.find(path).is_instance}


def test_a_sub_assembly_inside_itself_is_walked_once():
    loop = SubGraph(components=[_comp("self-1", "s", _at(), "loop.SLDASM",
                                      sub=True)])
    tree = InstanceTree(_graph(
        [_comp("top-1", "t", _at(), "loop.SLDASM", sub=True)],
        {"loop.SLDASM": loop}))
    assert [n.path for n in tree] == ["top-1", "top-1/self-1"]
    assert tree.find("top-1/self-1").cyclic
    assert not tree.find("top-1/self-1").is_instance


def test_unflagged_component_is_walked_only_when_asked():
    sub = SubGraph(components=[_comp("c-1", "c", _at(), "c.SLDPRT")])
    graph = _graph([_comp("a-1", "a", _at(), "a.SLDASM")],
                   {"a.SLDASM": sub})
    assert len(InstanceTree(graph)) == 1
    assert InstanceTree(graph, descend_unflagged=True).find("a-1/c-1")


def test_a_plain_dict_graph_reads_the_same():
    comps, subs = _nested()
    graph = _graph(comps, subs, hidden=["arm-1/link-1"])
    as_dict = InstanceTree(graph.model_dump(mode="json"))
    as_model = InstanceTree(graph)
    for a, b in zip(as_dict, as_model, strict=True):
        assert (a.path, a.link_name, a.effective_hidden) \
            == (b.path, b.link_name, b.effective_hidden)
        np.testing.assert_array_equal(a.world, b.world)



def test_sub_assembly_flag_and_file_read_alike_from_any_record():
    comps, subs = _nested()
    graph = _graph(comps, subs,
                   deep_worlds={"arm-1/link-1": list(_at(y=3.0).ravel())})
    no_file = _comp("x-1", "x", _at(), None, sub=True)
    for record in (comps[0], comps[1], no_file):
        as_dict = record.model_dump(mode="json")
        assert instances_subassembly(as_dict) \
            == instances_subassembly(record) == record.is_subassembly
        assert instanced_file(as_dict) == instanced_file(record)
    assert instanced_file(comps[1]) == "arm.SLDASM"
    assert instanced_file(comps[0]) is None
    assert instanced_file(no_file) is None
    tree = InstanceTree(graph)
    assert tree.find("arm-1").instanced_file == "arm.SLDASM"
    assert tree.find("arm-1/link-1").instanced_file is None
    assert list(tree.posed_worlds) == ["arm-1/link-1"]
    assert InstanceTree(_graph(comps, subs)).posed_worlds == {}

def _held_unit():
    """``unit-1`` holds a bracket mated to its origin, a plate Fixed in it,
    a hidden screw and a free arm."""
    unit = SubGraph(
        components=[
            _comp("arm-1", "arm", _at(z=0.1), "arm.SLDPRT"),
            _comp("plate-1", "plate", _at(y=0.1), "plate.SLDPRT",
                  fixed=True),
            _comp("bracket-1", "bracket", _at(), "bracket.SLDPRT"),
            _comp("screw-1", "screw", _at(x=0.1), "screw.SLDPRT")],
        ground=["bracket-1"])
    comps = [_comp("base-1", "base", _at(), "base.SLDPRT", fixed=True),
             _comp("unit-1", "unit", _at(x=1.0), "unit.SLDASM", sub=True)]
    return _graph(comps, {"unit.SLDASM": unit}, ground=["base-1"],
                  hidden=["unit-1/screw-1"],
                  deep_worlds={"unit-1/arm-1": list(_at(x=3.0).ravel())})


def test_level_anchors_are_ground_and_fixed_parts_in_order():
    graph = _held_unit()
    assert level_anchors(graph) == ("base-1",)
    assert level_anchors(graph.subassemblies["unit.SLDASM"]) \
        == ("plate-1", "bracket-1")
    assert level_anchors(graph.model_dump(mode="json")) == ("base-1",)


def test_instance_view_reads_hidden_anchors_and_poses():
    tree = InstanceTree(_held_unit())
    view = tree.view("unit-1")
    assert view.path == "unit-1"
    assert view.hidden == frozenset({"screw-1"})
    assert view.anchors == ("plate-1", "bracket-1")
    assert view.is_anchor("bracket-1") and not view.is_anchor("arm-1")
    np.testing.assert_allclose(view.world, _at(x=1.0))
    # a posed child keeps its as-posed world, the others compose
    np.testing.assert_allclose(
        view.child_world("arm-1", _at(z=0.1), _at(x=5.0)), _at(x=3.0))
    np.testing.assert_allclose(
        view.child_world("plate-1", _at(y=0.1), _at(x=5.0)),
        _at(x=5.0) @ _at(y=0.1))
    assert tree.view("base-1") is None
    assert tree.view("nothing-1") is None


def test_expanded_children_are_held_by_the_view_anchors():
    comps, _adj, ground = from_graph(_held_unit(), expand=["unit"])
    by_name = {c.name: c for c in comps}
    assert "unit-1/screw-1" not in by_name
    held = {n for n, c in by_name.items() if c.sub_anchor}
    assert held == {"unit-1/plate-1", "unit-1/bracket-1"}
    assert by_name["unit-1/bracket-1"].frame_anchor_of == ("unit-1",)
    # a child Fixed in its sub-assembly is not fixed in the robot
    assert not by_name["unit-1/plate-1"].fixed
    assert ground == {"base-1"}


def test_make_component_keeps_top_level_fields_only_at_the_top():
    record = _comp("plate-1", "plate", _at(), "plate.SLDPRT", fixed=True,
                   dof=0, sw_mass=0.5)
    top = make_component(record, name="plate-1", link_name="plate",
                         world=_at())
    assert top.fixed and top.dof == 0 and top.sw_mass == 0.5
    assert not top.frame_only and not top.sub_anchor
    child = make_component(record, name="unit-1/plate-1",
                           link_name="unit__plate", world=_at(), nested=True,
                           sub_anchor=True, hidden_support=True)
    assert not child.fixed and child.dof is None
    assert child.sub_anchor and child.frame_only and child.hidden_support
    assert child.sw_mass == 0.5


def test_expanded_child_keeps_mass_only_and_configuration():
    graph = _held_unit()
    unit = graph.subassemblies["unit.SLDASM"]
    unit.components[1].mass_only = True
    unit.components[1].configuration = "Short"
    comps, _adj, _ground = from_graph(graph, expand=["unit"])
    plate = next(c for c in comps if c.name == "unit-1/plate-1")
    assert plate.mass_only
    assert plate.configuration == "Short"


def test_placed_parts_say_which_part_in_which_configuration_and_where():
    """The instance turned in the robot, its finger posed apart from its
    document: each part is listed with both poses, in the instance's frame."""
    comps, subs = _nested()
    subs["hand.SLDASM"].components[0].configuration = "long"
    finger = _at(x=1.0) @ _at(x=0.5, yaw=np.pi / 2) @ _at(y=0.3, z=0.1)
    tree = InstanceTree(_graph(
        comps, subs, hidden=["arm-1/link-1"],
        deep_worlds={"arm-1/hand-1/finger-1": list(finger.ravel())}))
    arm = tree.find("arm-1")
    parts = arm.placed_parts()
    assert [(p.node.path, p.part_path, p.configuration, p.hidden, p.moved())
            for p in parts] == [
        ("arm-1/hand-1/finger-1", "finger.SLDPRT", "long", False, True),
        ("arm-1/link-1", "link.SLDPRT", None, True, False)]
    hand = _at(x=0.5, yaw=np.pi / 2)
    np.testing.assert_allclose(parts[0].document, hand @ _at(z=0.1),
                               atol=1e-12)
    np.testing.assert_allclose(parts[0].posed, hand @ _at(y=0.3, z=0.1),
                               atol=1e-12)
    # one level only, and a nested instance taken as one part
    assert [p.node.name for p in arm.placements()] == ["hand-1", "link-1"]
    assert not any(p.moved() for p in arm.placements())
    assert [p.node.name for p in arm.placed_parts(
        whole=lambda node: node.name == "hand-1")] == ["hand-1", "link-1"]
    assert parts[0].node.placed_parts() == []
