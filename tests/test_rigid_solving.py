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


# --- joints: rows on parts a switch keeps whole or welds -------------------

Y = [0.0, 1.0, 0.0]
X = [1.0, 0.0, 0.0]
SERVO = "X:/fake/servo_y.SLDASM"
WRAPPER = "X:/fake/wrapper.SLDASM"
HINGE_ROWS = [
    {"parent": "plate-1", "child": "servo-1/case-1", "type": "fixed"},
    {"parent": "servo-1/case-1", "child": "servo-1/horn-1",
     "type": "revolute", "lower": -1.0, "upper": 1.0},
]


def _servo_sub(locked=False, solving=None):
    # the horn turns about +Y on a shaft 12 mm off the case's origin, so
    # neither the axis nor the origin is the +Z default through the horn
    mates = [MateGeo(**m) for m in dup(conc([0, 0, 0.012], Y),
                                       coinc_planes([0, 0.02, 0], Y))]
    for m in mates:
        if m.type == "CONCENTRIC":
            m.lock_rotation = locked
    hinge = _edge("case-1", "horn-1", [])
    hinge.types = [m.type for m in mates]
    hinge.mates = mates
    hinge.axis_point, hinge.axis_dir = [0, 0, 0.012], Y
    servo = _comp("servo-1", "servo_1", sub=True, path=SERVO)
    servo.solving = solving
    sub = SubGraph(components=[_comp("case-1", "case_1"),
                               _comp("horn-1", "horn_1", xyz=(0, 0.02, 0))],
                   edges=[hinge], ground=["case-1"])
    return servo, sub


def _servo_graph(locked=False, solving=None):
    servo, sub = _servo_sub(locked, solving)
    servo.world[3] = 0.1
    mount = _edge("plate-1", "servo-1",
                  dup(conc([0.11, 0, 0], Z), conc([0.09, 0, 0], Z),
                      coinc_planes([0.1, 0, 0], Z)),
                  owners_of={0: "plate-1", 1: "servo-1/case-1"})
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=[_comp("plate-1", "plate_1"), servo],
                      edges=[mount], ground=["plate-1"],
                      subassemblies={SERVO: sub})


def _moving(model):
    return {j.child: (j.jtype, [round(a, 6) for a in j.axis],
                      [round(v, 6) for v in j.xyz], j.lower, j.upper)
            for j in model.joints if j.jtype != "fixed"}


def _kept_whole_notes(notes):
    return [n.message for n in notes if "keeps whole" in n.message]


@pytest.mark.parametrize(("extra", "why"), [
    ({"honor_lock_rotation": True},
     "honor_lock_rotation: true, and the Lock rotation"),
    ({"no_expand": ["servo-1"]}, "no_expand: names it"),
])
def test_rows_inside_a_kept_whole_unit_are_reported(extra, why):
    graph = _servo_graph(locked=True)
    config = {"base": "servo-1/case-1", "joints": HINGE_ROWS, **extra}
    with report.collecting() as notes:
        model = build_model(graph, config=config)
    assert not _moving(model)
    rows, base = _kept_whole_notes(notes)
    # one message for the unit, naming the row as written, the link that
    # holds its parts, why it is whole and what uses the row
    assert "'servo-1/case-1->servo-1/horn-1' (revolute)" in rows
    assert "plate-1->servo-1/case-1" not in rows
    assert "link 'servo_1'" in rows and why in rows
    assert "expand: [servo-1] uses them" in rows
    assert base.startswith("base: 'servo-1/case-1' lies inside "
                           "sub-assembly 'servo-1'") and why in base
    # following the advice gives the hinge the row asks for
    with report.collecting() as notes:
        model = build_model(graph, config={**config, "expand": ["servo-1"],
                                           "no_expand": []})
    assert not _kept_whole_notes(notes)
    assert _moving(model) == {
        "servo_1__horn_1": ("revolute", Y, [0.0, 0.02, 0.012], -1.0, 1.0)}


def test_a_row_takes_the_mates_of_a_pair_solved_as_rigid():
    plain = _moving(build_model(_servo_graph(), config={
        "base": "plate-1", "joints": HINGE_ROWS}))
    assert plain == {
        "servo_1__horn_1": ("revolute", Y, [0.0, 0.02, 0.012], -1.0, 1.0)}
    rigid = _servo_graph(solving="rigid")
    config = {"base": "plate-1", "joints": HINGE_ROWS,
              "honor_solve_as_rigid": True, "expand": ["servo-1"]}
    with report.collecting() as notes:
        model = build_model(rigid, config=config)
    assert _moving(model) == plain
    assert not any("no CAD axis" in n.message for n in notes)
    # without a row the pair stays welded
    model = build_model(rigid, config={**config, "joints": HINGE_ROWS[:1]})
    assert not _moving(model)
    # a build variant expands it as well
    variant, _ = build_variant(rigid, {
        **config, "variants": {"v": {"default": "expand"}}}, "v")
    assert _moving(variant) == plain


def test_a_row_on_a_rigid_pair_without_a_mate_keeps_the_default(capsys):
    graph = _servo_graph(solving="rigid")
    graph.subassemblies[SERVO].edges = []
    graph.subassemblies[SERVO].ground = ["case-1", "horn-1"]
    build_model(graph, config={"base": "plate-1", "joints": HINGE_ROWS,
                               "honor_solve_as_rigid": True,
                               "expand": ["servo-1"]})
    assert "revolute: no CAD axis, defaulting to world +Z" in \
        capsys.readouterr().out


def test_rows_inside_nested_rigid_units_take_their_mates():
    # a bracket in a rigid wrapper turns the horn of a rigid servo inside
    # it about X; the horn turns on the case about Y
    servo, sub = _servo_sub(solving="rigid")
    bracket = _comp("bracket-1", "bracket_1", xyz=(0, 0.03, 0))
    crank = _edge("bracket-1", "servo-1", dup(conc([0, 0.03, 0.0], X)),
                  owners_of={0: "bracket-1", 1: "servo-1/horn-1"})
    wrapper = SubGraph(components=[bracket, servo], edges=[crank],
                       ground=[servo.name])
    top = _comp("wrapper-1", "wrapper_1", sub=True, path=WRAPPER)
    top.solving = "rigid"
    mount = _edge("plate-1", "wrapper-1",
                  dup(conc([0.01, 0, 0], Z), conc([-0.01, 0, 0], Z),
                      coinc_planes([0, 0, 0], Z)),
                  owners_of={0: "plate-1", 1: "wrapper-1/servo-1/case-1"})
    graph = GraphState(robot_name="t", source_assembly="t.SLDASM",
                       components=[_comp("plate-1", "plate_1"), top],
                       edges=[mount], ground=["plate-1"],
                       subassemblies={SERVO: sub, WRAPPER: wrapper})
    rows = [{"parent": "plate-1", "child": "wrapper-1/servo-1/case-1"},
            {"parent": "wrapper-1/servo-1/case-1",
             "child": "wrapper-1/servo-1/horn-1", "type": "revolute"},
            {"parent": "wrapper-1/servo-1/horn-1",
             "child": "wrapper-1/bracket-1", "type": "revolute"}]
    config = {"base": "plate-1", "joints": rows,
              "expand": ["wrapper-1", "servo-1"]}
    plain = _moving(build_model(graph, config=config))
    assert {k: v[1] for k, v in plain.items()} == {
        "wrapper_1__servo_1__horn_1": Y, "wrapper_1__bracket_1": X}
    rigid = build_model(graph, config={**config,
                                       "honor_solve_as_rigid": True})
    assert _moving(rigid) == plain
