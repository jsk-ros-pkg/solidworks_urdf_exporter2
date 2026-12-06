"""Build variants on the STS3215 quadruped: each CAD module is one link."""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "sts3215_quadruped.graph.json"
MODULES = ["body_servo-1", "leg_left-1", "leg_left-2", "leg_right-1",
           "leg_right-2"]
LEGS = ["leg_left_1", "leg_left_2", "leg_right_1", "leg_right_2"]
CONFIG = {"variants": {"modules": {}}}       # default: every module collapsed


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    pytest.importorskip("skrobot")
    from sw2robot.exporter.state import GraphState
    from sw2robot.exporter.urdf_writer import write_urdf
    from sw2robot.exporter.variant import build_variant, expanded_model

    out = tmp_path_factory.mktemp("variant") / "urdf"
    out.mkdir()
    graph = GraphState.load(str(FIXTURE))
    expanded = expanded_model(graph, CONFIG)
    model, plan = build_variant(graph, CONFIG, "modules", model=expanded)
    emitted = {}
    write_urdf(expanded, str(out / "normal.urdf"), emitted_names=emitted)
    write_urdf(model, str(out / "modules.urdf"))
    return (plan, emitted, ET.parse(out / "normal.urdf").getroot(),
            ET.parse(out / "modules.urdf").getroot())


def test_servo_joints_drive_the_modules(built):
    plan, _emitted, _normal, modules = built
    assert sorted(plan.promoted) == LEGS
    moving = [j for j in modules.findall("joint") if j.get("type") != "fixed"]
    assert sorted(j.find("child").get("link") for j in moving) == LEGS
    assert {j.find("parent").get("link") for j in moving} == {"base_link"}
    # the boundary joint keeps the expanded servo joint's name
    assert sorted(j.get("name") for j in moving) == sorted(
        plan.promoted.values())


def test_kinematics_match_the_expanded_robot(built):
    from skrobot.assembly.module_assembly import RobotAssembly

    plan, emitted, normal, modules = built
    servos = [j.get("name") for j in modules.findall("joint")
              if j.get("type") != "fixed"]
    rng = np.random.default_rng(0)
    for _ in range(10):
        q = {s: rng.uniform(-1.5, 1.5) for s in servos}
        tv = RobotAssembly._link_transforms(modules, q)
        tn = RobotAssembly._link_transforms(normal, q)
        for leg in LEGS:
            # each module's frame is the servo horn that now turns with it
            horn = emitted["links"][plan.groups[leg]["entry"]]
            np.testing.assert_allclose(tv[leg], tn[horn], atol=1e-10)


def test_mass_is_kept(built):
    _plan, _emitted, normal, modules = built

    def total(root):
        return sum(float(x.get("value")) for x in root.iter("mass"))

    assert total(modules) == pytest.approx(total(normal), rel=1e-6)
    assert len(modules.findall("link")) == 5 + 16       # modules + loose screws


def test_every_member_visual_is_kept(built):
    _plan, _emitted, normal, modules = built
    assert len(modules.findall(".//visual")) == len(normal.findall(".//visual"))


@pytest.mark.parametrize("reference", [False, True])
def test_a_reversed_axis_turns_the_source_limits_around(tmp_path, reference):
    """A joint axis set against the source joint's keeps the leg's range."""
    from sw2robot.exporter.state import GraphState
    from sw2robot.exporter.variant import build_variant, expanded_model

    graph = GraphState.load(str(FIXTURE))
    expanded = expanded_model(graph, CONFIG)
    _model, plan = build_variant(graph, CONFIG, "modules", model=expanded)
    leg = LEGS[0]
    source = next(j for j in expanded.joints if j.name == plan.promoted[leg])
    source.lower, source.upper = -0.3, 1.2
    axis = [-x for x in plan.joints[leg]["axis"]]
    joint = {"axis": axis}
    if reference:
        # the same reversed axis, as a CAD reference axis through the joint
        F = plan.frames[leg]
        graph.reference_axes = [type("Axis", (), {
            "name": "reversed", "document_point": list(F[:3, 3]),
            "document_direction": list(F[:3, :3] @ np.asarray(axis))})()]
        joint = {"axis_reference": "reversed"}
    config = {"variants": {"modules": {"links": {leg: {"joint": joint}}}}}
    _model, plan = build_variant(graph, config, "modules", model=expanded)
    out = plan.joints[leg]
    np.testing.assert_allclose(out["axis"], axis, atol=1e-12)
    assert (out["lower"], out["upper"]) == (-1.2, 0.3)
    # a limit the row sets stays as it is; the other still turns around
    config["variants"]["modules"]["links"][leg]["joint"]["lower"] = -0.5
    _model, plan = build_variant(graph, config, "modules", model=expanded)
    assert (plan.joints[leg]["lower"], plan.joints[leg]["upper"]) == (-0.5,
                                                                      0.3)
