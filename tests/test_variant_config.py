"""Build variant settings: schema, every per-link capability, migration."""
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from test_expand import make_coordinate_frame_graph, make_graph

from sw2robot.exporter.model import Component, Joint, RobotModel, build_model
from sw2robot.exporter.state import ComponentState, GraphState
from sw2robot.exporter.urdf_writer import write_urdf
from sw2robot.exporter.variant import (
    VariantError,
    build_variant,
    expanded_model,
    parse_variant,
    plan_variant,
    unparse_variant,
    variant_model,
    variant_names,
    variant_spec,
)

HINGE = "servo_1__case_1__servo_1__horn_1"
MOUNT = "plate_1__servo_1__case_1"


BASE = {"base": "plate-1"}


def _config(settings, name="v"):
    return {**BASE, "variants": {name: settings}}


def _variant(graph, settings, name="v"):
    return build_variant(graph, _config(settings, name), name)


def _urdf(model, tmp_path, **kwargs):
    path = tmp_path / "urdf" / "v.urdf"
    write_urdf(model, str(path), **kwargs)
    return ET.parse(path).getroot()


def _joint(root, child):
    return next(j for j in root.findall("joint")
                if j.find("child").get("link") == child)


def _vec(el, attr="xyz"):
    return [float(x) for x in el.get(attr).split()]


# ------------------------------------------------------------------ schema
@pytest.mark.parametrize("raw, message", [
    ({"collapse": {}}, "unknown key"),
    ({"default": "fold"}, "must be one of"),
    ({"subassemblies": {"servo-1": "maybe"}}, "must be one of"),
    ({"links": {"a": {"origin": {"frame": "x"}}}}, "unknown origin kind"),
    ({"links": {"a": {"origin": {"link": "x", "coordinate_system": "y"}}}},
     "exactly one"),
    ({"links": {"a": {"joint": {"type": "ball"}}}}, "type must be one of"),
    ({"links": {"a": {"joint": {"lower": 1, "upper": 0}}}}, "is above"),
    ({"links": {"a": {"joint": {"lower": float("nan")}}}}, "finite"),
    ({"links": {"a": {"joint": {"upper": float("inf")}}}}, "finite"),
    ({"links": {"a": {"joint": {"axis": [0, 0]}}}}, "axis must be"),
    ({"links": {"a": {"joint": {"axis": [0, 0, 1],
                                "axis_reference": "r"}}}}, "not both"),
    ({"drop_joints": "j"}, "must be a list"),
])
def test_malformed_settings_are_rejected(raw, message):
    with pytest.raises(VariantError, match=message):
        parse_variant("v", raw)


def test_settings_round_trip():
    raw = {"default": "auto", "subassemblies": {"servo-1": "no_expand"},
           "links": {"servo_1": {
               "parent": "plate_1", "origin": {"link": "servo_1__horn_1"},
               "joint": {"source": HINGE, "type": "revolute",
                         "lower": -1.0, "upper": 1.0}}},
           "drop_joints": ["j"]}
    assert unparse_variant(parse_variant("v", raw)) == raw


def test_unknown_variant_and_subassembly_names_fail():
    with pytest.raises(VariantError, match="no variant 'nope'"):
        build_variant(make_graph(), _config({}), "nope")
    with pytest.raises(VariantError, match="no CAD sub-assembly"):
        _variant(make_graph(), {"subassemblies": {"motor-9": "expand"}})



@pytest.mark.parametrize("key", [2024, True, 1.5])
def test_a_variant_name_that_is_not_text_is_refused(key):
    """``2024:`` reads as a number, which no ``--variant 2024`` matched:
    the error said there was no variant '2024' while listing '2024'."""
    config = {"base": "plate-1", "variants": {key: {}}}
    for call in (lambda: variant_names(config),
                 lambda: variant_spec(config, str(key))):
        with pytest.raises(VariantError, match="quote the name"):
            call()
    assert variant_names({"variants": {"2024": {}}}) == ["2024"]
    assert variant_spec({"variants": {"2024": {}}}, "2024").name == "2024"

# ------------------------------------------------------------------ modes
def test_default_collapses_every_subassembly(tmp_path):
    graph = make_graph()
    # the case is a body: a bodiless child would be a bare frame, and the
    # collapsed link would then take the horn's component
    for sub in graph.subassemblies.values():
        for c in sub.components:
            c.sw_mass = 0.05
    model, plan = _variant(graph, {})
    assert {c.link_name for c in model.components} == {
        "plate_1", "servo_1", "servo_1__horn_1"}
    assert model.lumped_links == ["servo_1__horn_1"]
    root = _urdf(model, tmp_path)
    assert {link.get("name") for link in root.findall("link")} == {
        "base_link", "servo_1"}
    # the mount is rigid and the plate has no movable joint to promote
    assert [(j.get("name"), j.get("type")) for j in root.findall("joint")] \
        == [(MOUNT, "fixed")]
    assert plan.promoted == {}


@pytest.mark.parametrize("mode", ["expand", "auto"])
def test_expand_and_auto_keep_a_moving_subassembly(mode):
    model, _plan = _variant(make_graph(),
                            {"subassemblies": {"servo-1": mode}})
    assert {c.link_name for c in model.components} == {
        "plate_1", "servo_1__case_1", "servo_1__horn_1"}
    assert {j.name: j.jtype for j in model.joints}[HINGE] == "revolute"
    assert model.lumped_links == []


def test_variant_never_changes_the_normal_build():
    cfg = {"no_expand": ["servo"]}
    before = build_model(make_graph(), config=cfg)
    cfg["variants"] = {"v": {"subassemblies": {"servo-1": "expand"},
                             "links": {"servo_1": {
                                 "joint": {"type": "revolute"}}}}}
    after = build_model(make_graph(), config=cfg)
    assert [(j.name, j.jtype, j.xyz) for j in after.joints] == \
        [(j.name, j.jtype, j.xyz) for j in before.joints]
    assert [c.link_name for c in after.components] == \
        [c.link_name for c in before.components]


# ------------------------------------------------------------------ origin
def test_origin_member_link_reexpresses_joint_and_visuals(tmp_path):
    graph = make_graph()
    model, plan = _variant(graph, {"links": {"servo_1": {
        "origin": {"link": "servo_1__horn_1"}}}})
    np.testing.assert_allclose(plan.frames["servo_1"][:3, 3], [0.1, 0, 0.02])
    joint = next(j for j in model.joints if j.child == "servo_1")
    np.testing.assert_allclose(joint.xyz, [0.1, 0, 0.02], atol=1e-12)
    # the carrier's mesh (and the inertial placed by it) stays where the
    # CAD has it, now expressed in the new frame
    from sw2robot.exporter.variant import _pose_matrix

    carrier = next(c for c in model.components if c.link_name == "servo_1")
    np.testing.assert_allclose(
        plan.frames["servo_1"]
        @ _pose_matrix(carrier.visual_xyz, carrier.visual_rpy),
        carrier.world, atol=1e-12)


def test_origin_coordinate_systems():
    graph = make_coordinate_frame_graph()
    _model, plan = _variant(graph, {"links": {"servo_1": {
        "origin": {"subassembly_coordinate_system": "servo_mount_frame"}}}})
    np.testing.assert_allclose(plan.frames["servo_1"][:3, 3],
                               [0.1, 0.02, 0.03])
    _model, plan = _variant(graph, {"links": {"servo_1": {
        "origin": {"coordinate_system": "top_servo_frame"}}}})
    np.testing.assert_allclose(plan.frames["servo_1"][:3, 3], [0.3, 0.4, 0.5])


@pytest.mark.parametrize("origin, code", [
    ({"link": "plate_1"}, "invalid_origin_link"),
    ({"coordinate_system": "nope"}, "unresolved_coordinate_frame"),
    ({"subassembly_coordinate_system": "nope"},
     "unresolved_coordinate_frame"),
])
def test_stale_origin_is_an_error(origin, code):
    graph = make_coordinate_frame_graph()
    cfg = _config({"links": {"servo_1": {"origin": origin}}})
    model = expanded_model(graph, cfg)
    plan = plan_variant(model, graph, variant_spec(cfg, "v", graph), cfg)
    assert [i["code"] for i in plan.errors()] == [code]
    with pytest.raises(VariantError, match="cannot be built"):
        variant_model(model, plan)


# ------------------------------------------------------- joint type / axis
def test_boundary_joint_type_limits_and_reference_axis(tmp_path):
    graph = make_coordinate_frame_graph()
    model, _plan = _variant(graph, {"links": {"servo_1": {
        "origin": {"coordinate_system": "top_servo_frame"},
        "joint": {"type": "revolute", "lower": -0.5, "upper": 0.75,
                  "effort": 3, "velocity": 4, "axis_reference": "fl_hip"}}}})
    joint = _joint(_urdf(model, tmp_path), "servo_1")
    assert joint.get("type") == "revolute"
    np.testing.assert_allclose(_vec(joint.find("axis")), [-1, 0, 0],
                               atol=1e-12)
    limit = joint.find("limit")
    assert [float(limit.get(k)) for k in ("lower", "upper", "effort",
                                          "velocity")] == [-0.5, 0.75, 3, 4]


def test_explicit_axis_in_the_link_frame():
    model, _plan = _variant(make_graph(), {"links": {"servo_1": {
        "joint": {"type": "prismatic", "axis": [0, 0, 2],
                  "lower": 0, "upper": 0.01}}}})
    joint = next(j for j in model.joints if j.child == "servo_1")
    assert (joint.jtype, joint.axis) == ("prismatic", [0.0, 0.0, 1.0])


@pytest.mark.parametrize("joint, code", [
    ({"type": "revolute", "lower": -1, "upper": 1,
      "axis_reference": "fl_hip"}, "origin_off_axis"),
    ({"type": "revolute", "axis": [0, 0, 1]}, "missing_limits"),
    ({"type": "continuous"}, "missing_axis"),
    ({"type": "continuous", "axis_reference": "nope"},
     "unresolved_reference_axis"),
    ({"source": "nope"}, "unknown_boundary_joint"),
])
def test_unresolvable_boundary_joint_is_an_error(joint, code):
    graph = make_coordinate_frame_graph()
    cfg = _config({"links": {"servo_1": {"joint": joint}}})
    model = expanded_model(graph, cfg)
    plan = plan_variant(model, graph, variant_spec(cfg, "v", graph), cfg)
    assert code in [i["code"] for i in plan.errors()]


# ------------------------------------------- parents, boundary joints, loops
def _comp(name, link, xyz):
    w = np.eye(4)
    w[:3, 3] = xyz
    return Component(name=name, link_name=link, part_path=None,
                     is_subassembly=False, world=w, fixed=False, dof=0)


def _graph_with_instance():
    inst = ComponentState(name="servo-1", link_name="servo_1",
                          part_path="X:/servo.SLDASM", is_subassembly=True,
                          world=[float(x) for x in np.eye(4).flatten()])
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=[inst])


def _two_parent_model():
    """servo-1 is mounted on the plate AND on a bracket hanging off it."""
    comps = [_comp("plate-1", "plate", (0, 0, 0)),
             _comp("servo-1/case-1", "case", (0.1, 0, 0)),
             _comp("servo-1/horn-1", "horn", (0.1, 0, 0.02)),
             _comp("bracket-1", "bracket", (0.2, 0, 0))]
    joints = [Joint("plate__case", "plate", "case", "fixed", xyz=[0.1, 0, 0]),
              Joint("case__bracket", "case", "bracket", "revolute",
                    xyz=[0.1, 0, 0], axis=[0, 0, 1], lower=-1, upper=1),
              Joint("bracket__horn", "bracket", "horn", "fixed",
                    xyz=[-0.1, 0, 0.02])]
    return RobotModel(name="t", components=comps, joints=joints,
                      base_link="plate")


def _plan(settings, model=None):
    graph = _graph_with_instance()
    cfg = {"variants": {"v": settings}}
    model = model or _two_parent_model()
    return model, plan_variant(model, graph, variant_spec(cfg, "v", graph),
                               cfg)


def test_two_parents_need_a_choice():
    _model, plan = _plan({})
    issue = plan.errors()[0]
    assert issue["code"] == "multiple_parents"
    assert issue["parents"] == ["bracket", "plate"]
    assert set(plan.groups["servo_1"]["candidates"]) >= {
        "plate__case", "bracket__horn"}


def test_parents_that_move_as_one_body_need_no_choice():
    # the bracket is bolted to the servo case: plate and bracket move as one
    # body, so either holds the servo the same way -- the plate, nearest the
    # root, is taken
    model = _two_parent_model()
    for j in model.joints:
        if j.name == "case__bracket":
            j.jtype, j.axis, j.lower, j.upper = "fixed", None, None, None
    _model, plan = _plan({}, model)
    assert plan.ok and plan.boundary["servo_1"] == "plate__case"
    assert plan.cut == ["bracket__horn"]
    assert [i["code"] for i in plan.issues
            if i["code"] == "rigid_parents"] == ["rigid_parents"]


def test_a_movable_joint_both_of_whose_sides_are_one_body_is_locked():
    # the case is fixed to the plate and the horn turns against the bracket,
    # but the bracket is bolted to the case: the horn cannot turn, so the
    # servo takes the fixed joint and the revolute is reported, not chosen
    model = _two_parent_model()
    for j in model.joints:
        if j.name == "case__bracket":
            j.jtype, j.axis, j.lower, j.upper = "fixed", None, None, None
        if j.name == "bracket__horn":
            j.jtype, j.axis, j.lower, j.upper = "revolute", [0, 0, 1], -1, 1
    _model, plan = _plan({}, model)
    assert plan.ok and plan.boundary["servo_1"] == "plate__case"
    assert plan.cut == ["bracket__horn"]
    locked = [i for i in plan.issues if i["code"] == "locked_joint"]
    assert [i["joints"] for i in locked] == [["bracket__horn"]]
    assert locked[0]["severity"] == "warning"


def test_a_fixed_mount_across_joints_no_motor_turns_locks_them():
    # the servo is fixed to the plate and to the bracket; nothing drives the
    # bracket's hinge, so the servo holds it still and the plate is its parent
    model = _two_parent_model()
    for j in model.joints:
        if j.name == "case__bracket":
            j.drive = "free"
    _model, plan = _plan({}, model)
    assert plan.ok and plan.boundary["servo_1"] == "plate__case"
    assert plan.cut == ["bracket__horn"]
    locked = [i for i in plan.issues if i["code"] == "locked_undriven"]
    assert [i["joints"] for i in locked] == [["case__bracket"]]
    assert locked[0]["severity"] == "warning"


def test_a_fixed_mount_across_a_motor_still_needs_a_choice():
    model = _two_parent_model()
    for j in model.joints:
        if j.name == "case__bracket":
            j.drive = "motor"
    _model, plan = _plan({}, model)
    assert plan.errors()[0]["code"] == "multiple_parents"


def test_an_entry_on_the_axis_of_the_joint_it_repeats_adds_nothing():
    # the horn turns against the bracket about the bracket's own hinge line:
    # with the case fixed to the plate it repeats that hinge
    model = _two_parent_model()
    for j in model.joints:
        if j.name == "bracket__horn":
            j.jtype, j.axis, j.lower, j.upper = "revolute", [0, 0, 1], -1, 1
            j.xyz = [0.0, 0.0, 0.02]
    _model, plan = _plan({}, model)
    assert plan.ok and plan.boundary["servo_1"] == "plate__case"
    assert plan.cut == ["bracket__horn"]
    assert [i["joint"] for i in plan.issues
            if i["code"] == "repeated_joint"] == ["bracket__horn"]


def test_an_undriven_entry_off_the_axis_is_held_still():
    # neither the horn's slide nor the bracket's hinge has a motor: the servo
    # fixed to the plate holds both
    model = _two_parent_model()
    for j in model.joints:
        if j.name == "case__bracket":
            j.drive = "free"
        if j.name == "bracket__horn":
            j.jtype, j.axis, j.lower, j.upper = "prismatic", [1, 0, 0], -1, 1
            j.drive = "free"
    _model, plan = _plan({}, model)
    assert plan.ok and plan.boundary["servo_1"] == "plate__case"
    locked = [i for i in plan.issues if i["code"] == "locked_undriven"]
    assert sorted(locked[0]["joints"]) == ["bracket__horn", "case__bracket"]


def test_an_entry_off_the_axis_still_needs_a_choice():
    model = _two_parent_model()
    for j in model.joints:
        if j.name == "bracket__horn":
            j.jtype, j.axis, j.lower, j.upper = "revolute", [0, 0, 1], -1, 1
    _model, plan = _plan({}, model)
    assert plan.errors()[0]["code"] == "multiple_parents"


def test_two_parents_are_listed_per_parent():
    _model, plan = _plan({})
    message = plan.errors()[0]["message"]
    assert "from plate: plate__case (fixed)" in message
    assert "from bracket: bracket__horn (fixed)" in message


def test_parent_choice_cuts_the_other_joint():
    model, plan = _plan({"links": {"servo_1": {"parent": "plate"}}})
    assert plan.ok and plan.boundary["servo_1"] == "plate__case"
    assert plan.cut == ["bracket__horn"]
    built = variant_model(model, plan)
    assert {(j.parent, j.child, j.jtype) for j in built.joints
            if "__lump__" not in j.name} == {
        ("plate", "servo_1", "fixed"),
        ("servo_1", "bracket", "revolute")}


def test_boundary_joint_choice_that_closes_a_loop_is_an_error():
    _model, plan = _plan({"links": {"servo_1": {
        "joint": {"source": "bracket__horn"}}}})
    assert [i["code"] for i in plan.errors()] == ["cycle"]
    assert set(plan.errors()[0]["candidates"]) == {
        "bracket__horn", "case__bracket"}


def test_drop_joints_break_the_loop():
    _model, plan = _plan({"drop_joints": ["bracket__horn"]})
    assert plan.ok and plan.boundary["servo_1"] == "plate__case"
    assert plan.cut == []
    _model, plan = _plan({"drop_joints": ["nope"]})
    assert "unknown_drop_joint" in [i["code"] for i in plan.errors()]


@pytest.mark.parametrize("settings, code", [
    ({"links": {"nope": {"parent": "plate"}}}, "unknown_link"),
    ({"links": {"servo_1": {"parent": "nope"}}}, "stale_parent"),
])
def test_stale_link_settings_are_errors(settings, code):
    _model, plan = _plan(settings)
    assert code in [i["code"] for i in plan.errors()]


def test_explicit_driver_inside_the_parent_group():
    """A boundary joint chosen inside the parent group pulls the parts it
    moves into the child group (the servo horn turns with the module)."""
    comps = [_comp("servo-1/case-1", "case", (0, 0, 0)),
             _comp("servo-1/horn-1", "horn", (0, 0, 0.02)),
             _comp("arm-1", "arm", (0, 0, 0.03))]
    joints = [Joint("case__horn", "case", "horn", "revolute",
                    xyz=[0, 0, 0.02], axis=[0, 0, 1], lower=-1, upper=1),
              Joint("horn__arm", "horn", "arm", "fixed", xyz=[0, 0, 0.01])]
    model = RobotModel(name="t", components=comps, joints=joints,
                       base_link="case")
    _m, auto = _plan({}, model)
    _m, explicit = _plan({"links": {"arm": {
        "joint": {"source": "case__horn"}}}}, model)
    for plan in (auto, explicit):
        assert plan.ok
        assert plan.boundary["arm"] == "case__horn"
        assert sorted(plan.groups["arm"]["members"]) == ["arm", "horn"]
        assert plan.groups["arm"]["entry"] == "horn"
    built = variant_model(model, explicit)
    joint = next(j for j in built.joints if j.child == "arm")
    assert (joint.parent, joint.jtype, joint.lower) == (
        "servo_1", "revolute", -1)
    assert sorted(c.link_name for c in built.components) == [
        "arm", "horn", "servo_1"]
    assert built.lumped_links == ["horn"]


# ------------------------------------------------------------------ names
def test_renames_apply_to_variant_links_and_joints(tmp_path):
    model, _plan = _variant(make_graph(), {})
    root = _urdf(model, tmp_path, link_overrides={"servo_1": "servo"},
                 joint_overrides={MOUNT: "servo_mount"})
    assert {link.get("name") for link in root.findall("link")} == {
        "base_link", "servo"}
    assert [j.get("name") for j in root.findall("joint")] == ["servo_mount"]


# ------------------------------------------------------------------ migration
LEGACY = """
subassembly_modes:
  servo-1: no_expand
subassembly_parent_overrides:
  servo-1: plate_1
subassembly_origin_links:
  servo-1: servo_1__horn_1
collapsed_driver_joints:
  plate_1__servo_1: renamed_mount
collapsed_joint_axis_sources:
  plate_1__servo_1: top_level_reference_axis
collapsed_joint_axis_names:
  plate_1__servo_1: fl_hip
subassembly_cycle_break_joints:
- some_joint
joint_names:
  plate_1__servo_1__case_1: renamed_mount
"""


def test_legacy_keys_read_as_a_variant():
    import yaml

    cfg = yaml.safe_load(LEGACY)
    assert variant_names(cfg) == ["collapsed"]
    with pytest.warns(FutureWarning, match="deprecated"):
        spec = variant_spec(cfg, "collapsed", make_graph(),
                            known_links=["plate_1", "servo_1__horn_1"])
    assert unparse_variant(spec) == {
        "subassemblies": {"servo-1": "no_expand"},
        "links": {"servo_1": {
            "parent": "plate_1",
            "origin": {"link": "servo_1__horn_1"},
            "joint": {"source": MOUNT, "axis_reference": "fl_hip"}}},
        "drop_joints": ["some_joint"]}


def test_legacy_expand_list_resolves_to_explicit_modes():
    cfg = {"expand": ["serv"], "subassembly_parent_overrides": {}}
    cfg["subassembly_cycle_break_joints"] = []
    with pytest.warns(FutureWarning):
        spec = variant_spec(cfg, "collapsed", make_graph())
    assert spec.subassemblies == {"servo-1": "expand"}


def test_new_form_wins_over_legacy_keys():
    cfg = {"subassembly_modes": {"servo-1": "expand"},
           "variants": {"collapsed": {}}}
    with pytest.warns(FutureWarning, match="ignored"):
        spec = variant_spec(cfg, "collapsed", make_graph())
    assert spec.subassemblies == {}


# ------------------------------------------------------------- closed loops
def _loop_model(closure_links):
    """servo-1 (case, horn) on a plate, a bracket on the horn; one closed
    loop between the two links named."""
    comps = [_comp("plate-1", "plate", (0, 0, 0)),
             _comp("servo-1/case-1", "case", (0.1, 0, 0)),
             _comp("servo-1/horn-1", "horn", (0.1, 0, 0.02)),
             _comp("bracket-1", "bracket", (0.1, 0, 0.05))]
    joints = [Joint("plate__case", "plate", "case", "fixed", xyz=[0.1, 0, 0]),
              Joint("case__horn", "case", "horn", "revolute",
                    xyz=[0, 0, 0.02], axis=[0, 0, 1], lower=-1, upper=1),
              Joint("horn__bracket", "horn", "bracket", "revolute",
                    xyz=[0, 0, 0.03], axis=[1, 0, 0], lower=-1, upper=1)]
    a, b = closure_links
    return RobotModel(
        name="t", components=comps, joints=joints, base_link="plate",
        loop_closures={"closures": [{"link_a": a, "link_b": b,
                                     "point": [0.1, 0.0, 0.05],
                                     "axis": [0.0, 1.0, 0.0]}],
                       "dependent": ["horn__bracket"],
                       "independent": ["case__horn"]})


def test_loop_between_two_variant_links_is_carried():
    model, plan = _plan({}, _loop_model(("base_link", "bracket")))
    assert plan.ok, plan.issues
    built = variant_model(model, plan)
    # the hinge stays where it was (the base frame is unchanged); the servo
    # joint the variant freezes leaves the loop's joint list
    assert built.loop_closures == {
        "closures": [{"link_a": "base_link", "link_b": "bracket",
                      "point": [0.1, 0.0, 0.05], "axis": [0.0, 1.0, 0.0]}],
        "dependent": ["horn__bracket"], "independent": []}


def test_loop_point_follows_a_moved_base_frame():
    graph = _graph_with_instance()
    cfg = {"variants": {"v": {"links": {"servo_1": {
        "origin": {"link": "horn"}}}}}}
    model = _loop_model(("case", "bracket"))
    model.base_link = "case"
    model.joints[0] = Joint("case__plate", "case", "plate", "fixed",
                            xyz=[-0.1, 0, 0])
    plan = plan_variant(model, graph, variant_spec(cfg, "v", graph), cfg)
    assert plan.ok, plan.issues
    closure = variant_model(model, plan).loop_closures["closures"][0]
    # the root link's frame moved 20 mm up onto the horn: the hinge point,
    # fixed in the world, is 20 mm lower in it
    assert closure["link_a"] == "base_link"
    np.testing.assert_allclose(closure["point"], [0.1, 0.0, 0.03],
                               atol=1e-9)


def test_loop_inside_one_variant_link_is_dropped(capsys):
    model, plan = _plan({}, _loop_model(("case", "horn")))
    built = variant_model(model, plan)
    assert built.loop_closures is None
    assert "redundant" in capsys.readouterr().out
