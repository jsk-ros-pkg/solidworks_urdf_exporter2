"""Synthetic checks for SolidWorks solving and concentric lock rotation.

The extraction records both settings; a build applies them only when the
joint config turns ``honor_solve_as_rigid:`` / ``honor_lock_rotation:`` on.
"""
from types import SimpleNamespace

import pytest
from test_classify_geo import O, Z, coinc_planes, conc, dup
from test_expand import _comp, _edge, make_graph

from sw2robot.exporter import report
from sw2robot.exporter.jointcfg import ConfigError, validate
from sw2robot.exporter.mate_relation import (
    LOOSE,
    SLIDING,
    mate_records,
    mate_relation,
)
from sw2robot.exporter.model import (
    build_mate_graph,
    build_model,
    capture_deep_worlds,
    extract_components,
    to_graph_state,
)
from sw2robot.exporter.state import GraphState, MateGeo, SubGraph
from sw2robot.exporter.urdf_writer import write_urdf
from sw2robot.exporter.variant import build_variant

HONOR = {"honor_solve_as_rigid": True, "honor_lock_rotation": True}


def _no_wrap(obj, _iface, **_kw):
    return obj


def test_extraction_records_solving_per_instance(monkeypatch, tmp_path):
    monkeypatch.setattr("sw2robot.exporter.modelparts.com_parts.as_iface", _no_wrap)
    parts = [SimpleNamespace(Name2=name, GetPathName=path, Solving=mode)
             for name, path, mode in [
                 ("rigid", "unit.SLDASM", 0), ("flexible", "unit.SLDASM", 1),
                 ("unknown", "unit.SLDASM", -1), ("part", "pin.SLDPRT", -1),
             ]]
    doc = SimpleNamespace(GetComponents=lambda _: parts)
    graph = to_graph_state(extract_components(doc), {}, set(), "test",
                           "t.SLDASM")
    path = tmp_path / "graph.json"
    graph.save(str(path))
    reloaded = GraphState.load(str(path))
    assert {c.name: c.solving for c in reloaded.components} == {
        "rigid": "rigid", "flexible": "flexible", "unknown": None,
        "part": None,
    }


@pytest.mark.parametrize("locked", [True, False])
def test_extraction_records_concentric_lock(monkeypatch, tmp_path, locked):
    # GetMates' IMate2 has no feature data: the option is read from the
    # mate feature and matched to the mate by its entities
    monkeypatch.setattr("sw2robot.exporter.modelparts.com_parts.as_iface", _no_wrap)
    a, b = (SimpleNamespace(Name2=name) for name in ("a", "b"))

    def entities(axis_x):
        return [SimpleNamespace(ReferenceComponent=c, ReferenceType=4,
                                EntityParams=[axis_x, 0, 0, 0, 0, 1, 0.01])
                for c in (a, b)]

    hinge = SimpleNamespace(Type=1, GetMateEntityCount=lambda: 2,
                            MateEntity=entities(0.0).__getitem__)
    pin = SimpleNamespace(Type=1, GetMateEntityCount=lambda: 2,
                          MateEntity=entities(0.05).__getitem__)

    def feature(mate, lock, nxt=None):
        return SimpleNamespace(
            GetTypeName2="MateConcentric", GetSpecificFeature2=mate,
            GetDefinition=SimpleNamespace(LockRotation=lock),
            GetNextSubFeature=nxt)

    group = SimpleNamespace(
        GetTypeName2="MateGroup",
        GetFirstSubFeature=feature(pin, False, feature(hinge, locked)),
        GetNextFeature=None)
    a.GetMates = b.GetMates = lambda: [hinge, pin]
    adjacency, ground = build_mate_graph(
        SimpleNamespace(GetComponents=lambda _: [a, b], FirstFeature=group),
        [SimpleNamespace(name=name) for name in ("a", "b")],
    )
    graph = to_graph_state([], adjacency, ground, "test", "t.SLDASM")
    path = tmp_path / "graph.json"
    graph.save(str(path))
    edge, = GraphState.load(str(path)).edges
    by_x = {m.points[0][0]: m.lock_rotation for m in edge.mates}
    assert by_x == {0.0: locked, 0.05: False}


def _graph(solving=None, locked=None):
    data = make_graph().model_dump()
    if solving:
        data["components"][1]["solving"] = solving
    if locked is not None:
        sub, = data["subassemblies"].values()
        for mate in sub["edges"][0]["mates"]:
            if mate["type"] == "CONCENTRIC":
                mate["lock_rotation"] = locked
    return GraphState.model_validate(data)


@pytest.mark.parametrize(("solving", "locked", "movable"), [
    ("rigid", False, False), ("flexible", False, True),
    ("flexible", True, False), ("rigid", True, False),
])
def test_native_and_variant_auto(solving, locked, movable):
    graph = _graph(solving, locked)
    model = build_model(graph, config={"base": "plate-1", **HONOR})
    assert any(j.jtype == "revolute" for j in model.joints) is movable
    assert any(c.name == "servo-1/horn-1" for c in model.components) is movable

    model, _ = build_variant(graph, {
        "base": "plate-1", "variants": {"v": {"default": "auto"}}, **HONOR,
    }, "v")
    assert any(j.jtype == "revolute" for j in model.joints) is movable
    assert bool(model.lumped_links) is not movable


@pytest.mark.parametrize(("solving", "locked"), [
    ("rigid", True), ("rigid", False), ("flexible", True)])
def test_switches_off_by_default(tmp_path, solving, locked):
    # SolidWorks makes sub-assemblies rigid by default and Lock rotation
    # often only holds a displayed angle: a build applies neither unless
    # the config asks, and its URDF is the one of a graph without them
    def urdf(graph, name):
        path = tmp_path / name
        write_urdf(build_model(graph, config={"base": "plate-1"}), str(path))
        return path.read_bytes()

    graph = _graph(solving, locked)
    model = build_model(graph, config={"base": "plate-1"})
    assert any(j.jtype == "revolute" for j in model.joints)
    assert urdf(graph, "flags.urdf") == urdf(make_graph(), "plain.urdf")


@pytest.mark.parametrize("key", list(HONOR))
def test_switch_without_recorded_setting_stops_the_build(key):
    # a graph from before the settings were recorded has none to apply
    with pytest.raises(ConfigError, match=key):
        build_model(make_graph(), config={"base": "plate-1", key: True})


def test_switch_with_some_settings_unknown_notes_them():
    graph = _graph("flexible", True)
    sub, = graph.subassemblies.values()
    sub.edges[0].mates[0].lock_rotation = None
    with report.collecting() as notes:
        build_model(graph, config={"base": "plate-1", **HONOR})
    assert any("honor_lock_rotation" in n.message for n in notes)


@pytest.mark.parametrize("value", ["yes", 1, [True]])
def test_switch_must_be_a_boolean(value):
    cfg = {"base": "plate-1", "honor_lock_rotation": value}
    assert any("honor_lock_rotation" in p for p in validate(cfg))
    with pytest.raises(ConfigError, match="honor_lock_rotation"):
        build_model(_graph("flexible", True), config=cfg)


@pytest.mark.parametrize(("solving", "locked"),
                         [("rigid", False), ("flexible", True)])
def test_explicit_expansion_keeps_internal_joint_fixed(solving, locked):
    graph = _graph(solving, locked)
    model = build_model(graph, config={"base": "plate-1",
                                       "expand": ["servo-1"], **HONOR})
    assert any(c.name == "servo-1/horn-1" for c in model.components)
    joint, = [j for j in model.joints if j.child == "servo_1__horn_1"]
    assert joint.jtype == "fixed"


@pytest.mark.parametrize(("nested", "movable"),
                         [("rigid", False), ("flexible", True)])
def test_auto_does_not_look_into_a_nested_rigid_unit(nested, movable):
    graph = make_graph()
    plate, servo = graph.components
    wrapper_path = "wrapper.SLDASM"
    graph.subassemblies[wrapper_path] = SubGraph(
        components=[servo.model_copy(update={"solving": nested})],
        edges=[], ground=[servo.name],
    )
    graph.components = [plate, _comp("wrapper-1", "wrapper_1", sub=True,
                                     path=wrapper_path)]
    graph.edges = []
    model = build_model(graph, config={"base": "plate-1",
                                       "honor_solve_as_rigid": True})
    assert any(j.jtype == "revolute" for j in model.joints) is movable
    assert any(c.name == "wrapper-1/servo-1/horn-1"
               for c in model.components) is movable


def test_expanded_rigid_unit_can_rotate_at_its_external_mate():
    graph = _graph(solving="rigid")
    graph.edges = [_edge("plate-1", "servo-1",
                         dup(conc(O, Z), coinc_planes(O, Z)),
                         owners_of={0: "plate-1", 1: "servo-1/case-1"})]
    model = build_model(graph, config={"base": "plate-1",
                                       "expand": ["servo-1"],
                                       "honor_solve_as_rigid": True})
    assert {j.child: j.jtype for j in model.joints} == {
        "servo_1__case_1": "revolute", "servo_1__horn_1": "fixed",
    }


def test_lock_rotation_stops_the_turn_and_leaves_the_slide():
    mates = [MateGeo(**m, lock_rotation=True) for m in dup(conc(O, Z))]
    free = mate_relation({"types": ["CONCENTRIC"] * 2, "axis": None,
                          "mates": mate_records(mates)})
    locked = mate_relation({"types": ["CONCENTRIC"] * 2, "axis": None,
                            "mates": mate_records(mates, lock_rotation=True)})
    assert free.dof == LOOSE and free.jtype == "revolute"
    # a slide along a concentric axis alone is read as a face contact
    assert locked.dof == SLIDING and locked.jtype == "fixed"


def test_extraction_records_nested_solving_in_root_context(monkeypatch,
                                                          tmp_path):
    # the root assembly may solve a nested instance apart from the default
    # its parent document saves: record what the root says, per instance
    for module in ("com_parts", "com_document"):
        monkeypatch.setattr(f"sw2robot.exporter.modelparts.{module}.as_iface",
                            _no_wrap)
    comps = [SimpleNamespace(Name2=name, GetPathName=path, Solving=mode,
                             Visible=True)
             for name, path, mode in [
                 ("a-1/inner-1", "inner.SLDASM", 0),
                 ("a-2/inner-1", "inner.SLDASM", 1),
                 ("a-1/inner-1/part-1", "part.SLDPRT", 0),
                 ("a-1", "a.SLDASM", 1)]]
    solving = {}
    capture_deep_worlds(SimpleNamespace(GetComponents=lambda _: comps),
                        solving_out=solving)
    graph = to_graph_state([], {}, set(), "test", "t.SLDASM",
                           deep_solving=solving)
    path = tmp_path / "graph.json"
    graph.save(str(path))
    assert GraphState.load(str(path)).deep_solving == {
        "a-1/inner-1": "rigid", "a-2/inner-1": "flexible"}


def test_root_assembly_mode_of_a_nested_instance_wins():
    # the servo's parent document saves it rigid; the root assembly solves
    # one placed instance flexible and leaves the other rigid
    graph = make_graph()
    plate, servo = graph.components
    wrapper_path = "wrapper.SLDASM"
    graph.subassemblies[wrapper_path] = SubGraph(
        components=[servo.model_copy(update={"solving": "rigid"})],
        edges=[], ground=[servo.name])
    graph.components = [
        plate,
        _comp("wrapper-1", "wrapper_1", sub=True, path=wrapper_path),
        _comp("wrapper-2", "wrapper_2", sub=True, path=wrapper_path)]
    graph.edges = []
    graph.deep_solving = {"wrapper-1/servo-1": "flexible",
                          "wrapper-2/servo-1": "rigid"}
    model = build_model(graph, config={"base": "plate-1",
                                       "honor_solve_as_rigid": True})
    assert [j.child for j in model.joints if j.jtype == "revolute"] == [
        "wrapper_1__servo_1__horn_1"]
    assert "wrapper-2" in {c.name for c in model.components}
