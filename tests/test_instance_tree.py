"""The shared walk of a graph's sub-assembly instance tree."""

import numpy as np

from sw2robot.exporter.instance_tree import InstanceTree
from sw2robot.exporter.model import from_graph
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
