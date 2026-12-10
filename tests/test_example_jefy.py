"""The jefy example: its modules variant against the fully expanded robot."""
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "jefy"
MODULES = ["leg_left_krs_1", "leg_left_krs_2", "leg_right_krs_1", "leg_right_krs_2"]


@pytest.fixture(scope="module")
def urdfs(tmp_path_factory):
    pytest.importorskip("skrobot")
    from sw2robot.exporter.export import build

    pkg = tmp_path_factory.mktemp("jefy") / "jefy"
    shutil.copytree(EXAMPLE, pkg, ignore=shutil.ignore_patterns("cad"))
    config = str(pkg / "jefy.joints.yaml")
    build(str(pkg), config_path=config, check_geometry=False)
    build(str(pkg), config_path=config, check_geometry=False, variant="modules")
    return (ET.parse(pkg / "urdf" / "jefy.urdf").getroot(),
            ET.parse(pkg / "urdf" / "jefy_modules.urdf").getroot())


def _moving(root):
    return [j for j in root.findall("joint") if j.get("type") != "fixed"]


def test_modules_variant_keeps_the_servo_joints(urdfs):
    normal, modules = urdfs
    assert len(modules.findall("link")) == 22
    assert sorted(j.get("name") for j in _moving(modules)) == \
        sorted(j.get("name") for j in _moving(normal))
    assert sorted(j.find("child").get("link") for j in _moving(modules)) == MODULES


def test_modules_variant_keeps_mass_and_motion(urdfs):
    from skrobot.assembly.module_assembly import RobotAssembly

    normal, modules = urdfs

    def total(root):
        return sum(float(m.get("value")) for m in root.iter("mass"))

    assert total(modules) == pytest.approx(total(normal), rel=1e-6)
    servos = [j.get("name") for j in _moving(modules)]
    child_in_normal = {j.get("name"): j.find("child").get("link")
                       for j in _moving(normal)}
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = {s: rng.uniform(-1.0, 1.0) for s in servos}
        tv = RobotAssembly._link_transforms(modules, q)
        tn = RobotAssembly._link_transforms(normal, q)
        for joint in _moving(modules):
            leg = joint.find("child").get("link")
            horn = child_in_normal[joint.get("name")]
            # the leg turns exactly as the servo horn it is screwed onto
            np.testing.assert_allclose(
                tv[leg][:3, :3], tn[horn][:3, :3], atol=1e-8)


FOOT = "leg_left_krs_1__foot_left_krs_1"
SENSORS = [
    {"name": "foot_imu", "type": "imu", "link": FOOT,
     "pose": [0.01, 0.0, 0.02, 0.0, 0.0, 0.5]},
    {"name": "foot_contact", "type": "contact", "link": FOOT},
    {"name": "foot_accel", "type": "imu", "link": FOOT,
     "pose": [0.0, 0.01, 0.0, 0.0, 0.0, 0.0]},
]
# a contact sensor on the root, which the variant folds screws and servo
# cases into but keeps by name and frame
BODY_CONTACT = {"name": "body_contact", "type": "contact",
                "link": "base_link"}
# where each sensor ends up: (normal package, modules package).  A turned
# IMU reports in a frame link of its own; one only shifted stays on its link,
# until a variant link's frame turns it too
CARRIERS = {
    "foot_imu": ("foot_imu_frame", "foot_imu_frame"),
    "foot_contact": (FOOT, "leg_left_krs_1"),
    "foot_accel": (FOOT, "foot_accel_frame"),
}


@pytest.fixture(scope="module")
def sensor_packages(tmp_path_factory):
    """ROS 2 packages of the normal robot and the modules variant, with an
    IMU and a contact sensor on a foot inside a leg sub-assembly."""
    pytest.importorskip("skrobot")
    import yaml

    from sw2robot.exporter.export import build

    root = tmp_path_factory.mktemp("jefy_sensors")
    pkg = root / "jefy"
    shutil.copytree(EXAMPLE, pkg, ignore=shutil.ignore_patterns("cad"))
    config = pkg / "jefy.joints.yaml"
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["gazebo_sensors"] = [*SENSORS, BODY_CONTACT]
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    for variant in (None, "modules"):
        build(str(pkg), config_path=str(config), check_geometry=False,
              ros_pkg=True, ros_version=2, variant=variant)
    return root


def _package(root, name):
    desc = root / f"{name}_description" / "urdf"
    robot = ET.parse(desc / f"{name}_description.urdf").getroot()
    xacro = ET.parse(desc / f"{name}_description.ros2_control.xacro").getroot()
    sensors = {}
    for gazebo in xacro.iter("gazebo"):
        sensor = gazebo.find("sensor")
        if sensor is not None:
            sensors[sensor.get("name")] = (
                gazebo.get("reference").replace("${prefix}", ""), sensor)
    return robot, sensors


def _pose(sensor):
    from sw2robot.exporter.variant import _pose_matrix

    el = sensor.find("pose")
    v = [float(x) for x in el.text.split()] if el is not None else [0.0] * 6
    return _pose_matrix(v[:3], v[3:])


def test_sensors_move_onto_the_variant_link(sensor_packages):
    from skrobot.assembly.module_assembly import RobotAssembly

    normal, normal_sensors = _package(sensor_packages, "jefy")
    modules, module_sensors = _package(sensor_packages, "jefy_modules")
    from sw2robot.exporter.variant import _pose_matrix

    working = ET.parse(sensor_packages / "jefy" / "urdf" / "jefy.urdf")
    tw = RobotAssembly._link_transforms(working.getroot(), {})
    tn = RobotAssembly._link_transforms(normal, {})
    tv = RobotAssembly._link_transforms(modules, {})
    for spec in SENSORS:
        link_n, sensor_n = normal_sensors[spec["name"]]
        link_v, sensor_v = module_sensors[spec["name"]]
        assert (link_n, link_v) == CARRIERS[spec["name"]]
        for link, sensor in ((link_n, sensor_n), (link_v, sensor_v)):
            if link.endswith("_frame"):
                # on its own frame: no pose, and the readings name that frame
                assert sensor.find("pose") is None
                assert sensor.find("gz_frame_id").text == "${prefix}" + link
            elif spec["type"] == "imu":
                assert sensor.find("gz_frame_id").text == "${prefix}" + link
        own = spec.get("pose") or [0.0] * 6
        # where the config puts it: the foot's frame in the built URDF
        expected = tw[FOOT] @ _pose_matrix(own[:3], own[3:])
        # the same place in the world, whichever link carries it
        np.testing.assert_allclose(tn[link_n] @ _pose(sensor_n), expected,
                                   atol=1e-7)
        np.testing.assert_allclose(tv[link_v] @ _pose(sensor_v), expected,
                                   atol=1e-7)


def test_sensors_named_by_key_of_a_renamed_link_move_alike(sensor_packages,
                                                            tmp_path):
    """A sensor's ``link`` may be the link's key even when ``link_names:``
    renames it; the variant then moves it exactly as when it is named by
    its URDF name (the foot's rename touches no variant link name)."""
    import yaml

    from sw2robot.exporter.export import build

    pkg = tmp_path / "jefy"
    shutil.copytree(EXAMPLE, pkg, ignore=shutil.ignore_patterns("cad"))
    config = pkg / "jefy.joints.yaml"
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg.setdefault("link_names", {})[FOOT] = "left_foot_renamed"
    cfg["gazebo_sensors"] = [*SENSORS, BODY_CONTACT]
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    build(str(pkg), config_path=str(config), check_geometry=False,
          ros_pkg=True, ros_version=2, variant="modules")
    _, renamed = _package(tmp_path, "jefy_modules")
    _, plain = _package(sensor_packages, "jefy_modules")
    assert sorted(renamed) == sorted(plain)
    for name, (link, sensor) in plain.items():
        assert renamed[name][0] == link, name
        np.testing.assert_allclose(_pose(renamed[name][1]), _pose(sensor),
                                   atol=1e-9, err_msg=name)


def test_sensor_frame_links_hang_from_the_right_link(sensor_packages):
    normal, _ = _package(sensor_packages, "jefy")
    modules, _ = _package(sensor_packages, "jefy_modules")

    def parent(root, link):
        return next(j.find("parent").get("link") for j in root.findall("joint")
                    if j.find("child").get("link") == link)

    assert parent(normal, "foot_imu_frame") == FOOT
    assert parent(modules, "foot_imu_frame") == "leg_left_krs_1"
    assert parent(modules, "foot_accel_frame") == "leg_left_krs_1"
    # frame links carry nothing: no geometry, no mass
    for root in (normal, modules):
        frame = next(l for l in root.findall("link")
                     if l.get("name") == "foot_imu_frame")
        assert list(frame) == []


def _sdformat_collision_names(link):
    """The ``<collision>`` names SDFormat's URDF parser gives ``link``.

    ``CreateCollisions`` names the n-th collision ``<name or link>_collision``
    with ``_<n>`` added for n above 0, and ``CreateCollision`` puts
    ``<link>_fixed_joint_lump__`` in front only when that name does not
    already start with the link's name.  See
    https://github.com/gazebosim/sdformat/blob/0af4bdba653dd90eb6c050216ef7707cb0cb6a8b/src/parser_urdf.cc#L2880-L2921
    and
    https://github.com/gazebosim/sdformat/blob/0af4bdba653dd90eb6c050216ef7707cb0cb6a8b/src/parser_urdf.cc#L3190-L3215

    Parameters
    ----------
    link : xml.etree.ElementTree.Element
        A URDF ``<link>``; only its own collisions are named.

    Returns
    -------
    list of str
        Its collisions' SDFormat names, in URDF order.
    """
    lname = link.get("name")
    names = []
    for n, col in enumerate(link.findall("collision")):
        name = (col.get("name") or lname) + "_collision"
        if n > 0:
            name += f"_{n}"
        if not name.startswith(lname):
            name = lname + "_fixed_joint_lump__" + name
        names.append(name)
    return names


def _xacro_text(text, prefix):
    """``text`` as xacro writes it for the macro argument ``prefix``.

    Parameters
    ----------
    text : str
        ``${prefix}...`` or one ``${<python expression>}``.
    prefix : str
        The macro's ``prefix``.

    Returns
    -------
    str
        The expanded text.
    """
    if text.startswith("${prefix}"):
        return prefix + text[len("${prefix}"):]
    assert text.startswith("${") and text.endswith("}"), text
    return eval(text[2:-1], {"__builtins__": {}}, {"prefix": prefix})


# Regression: #414
def test_issue_414_contact_sensor_lists_the_collisions_gazebo_creates(
        sensor_packages):
    """The modules variant folds the foot into its leg link; the contact
    sensor must list exactly the foot's collisions under the names SDFormat
    gives them, not ``<leg>_fixed_joint_lump__<leg>__...`` ones Gazebo never
    creates."""
    modules, module_sensors = _package(sensor_packages, "jefy_modules")
    listed = [_xacro_text(c.text, "") for c in
              module_sensors["foot_contact"][1].iter("collision")]
    leg = next(el for el in modules.findall("link")
               if el.get("name") == "leg_left_krs_1")
    # SDFormat appends a fixed child's collisions after the link's own
    # (``ReduceCollisionToParent``'s ``collision_array.push_back``, same
    # file, L349-L370), so the own collisions keep the numbers counted here.
    # The foot's own parts (it is a sub-assembly of the leg), nothing else
    # of the leg the variant folded it into, named as SDFormat names them
    expected = [name for name in _sdformat_collision_names(leg)
                if name.startswith(f"{FOOT}__")]
    assert expected
    assert listed == expected
    assert len(leg.findall("collision")) > len(listed)


def test_contact_sensor_on_the_root_keeps_only_the_body_collision(
        sensor_packages):
    """The root keeps its name and frame in the variant; its contact sensor
    still reports only its own part, not the parts folded into it."""
    normal, normal_sensors = _package(sensor_packages, "jefy")
    modules, module_sensors = _package(sensor_packages, "jefy_modules")
    mine = [c.text for c in normal_sensors["body_contact"][1].iter("collision")]
    folded = [c.text for c in
              module_sensors["body_contact"][1].iter("collision")]
    assert mine == ["${prefix}base_link_collision"]
    assert len(folded) == 1 and "body_krs_1" in folded[0]
    root = next(el for el in modules.findall("link")
                if el.get("name") == "base_link")
    assert len(root.findall("collision")) > 1


def test_modules_variant_keeps_a_mirrored_limb_apart(tmp_path):
    """A ``mirror_limbs:`` copy keeps the instance name of the part it was
    copied from; it must not join that part's sub-assembly.  It did: the
    mirrored leg was folded into the right leg, and the variant either
    failed (two joints entering one link) or lost the mirrored hip."""
    pytest.importorskip("skrobot")
    from sw2robot.exporter.export import build

    pkg = tmp_path / "jefy"
    shutil.copytree(EXAMPLE, pkg, ignore=shutil.ignore_patterns("cad"))
    config = pkg / "jefy.joints.yaml"
    config.write_text(config.read_text(encoding="utf-8") + (
        "mirror_limbs:\n"
        "- root: body_servo_krs_1__KRS3300_1__small_diameter_hornB_1\n"
        "  plane: yz\n  prefix: mirrored_\n"), encoding="utf-8")
    build(str(pkg), config_path=str(config), check_geometry=False)
    build(str(pkg), config_path=str(config), check_geometry=False,
          variant="modules")
    normal = ET.parse(pkg / "urdf" / "jefy.urdf").getroot()
    modules = ET.parse(pkg / "urdf" / "jefy_modules.urdf").getroot()
    assert sorted(j.get("name") for j in _moving(modules)) == \
        sorted(j.get("name") for j in _moving(normal))
    assert any(j.get("name").startswith("mirrored_") for j in _moving(modules))


def test_modules_variant_places_a_sensor_on_a_limb_that_was_mirrored(
        tmp_path):
    """A sensor on a sub-assembly link of a limb that ``mirror_limbs:``
    copies goes onto that limb's module.  The mirrored copies keep the
    instance names of the limb's parts, and were taken for parts of the
    sensor's link, so the variant refused the sensor as split over the
    module and the copies."""
    pytest.importorskip("skrobot")
    import yaml

    from sw2robot.exporter.export import build
    from sw2robot.exporter.variant import VariantError

    pkg = tmp_path / "jefy"
    shutil.copytree(EXAMPLE, pkg, ignore=shutil.ignore_patterns("cad"))
    config = pkg / "jefy.joints.yaml"
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["mirror_limbs"] = [{
        "root": "body_servo_krs_1__KRS3300_4__small_diameter_hornB_1",
        "plane": "yz", "prefix": "mirrored_"}]
    cfg["gazebo_sensors"] = [{"name": "foot_imu", "type": "imu",
                              "link": FOOT}]
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    # raised "splits over ['leg_left_krs_1', 'mirrored_leg_left_krs_1__...']"
    build(str(pkg), config_path=str(config), check_geometry=False,
          variant="modules")
    modules = ET.parse(pkg / "urdf" / "jefy_modules.urdf").getroot()
    assert any(j.get("name").startswith("mirrored_") for j in _moving(modules))

    # the copy of that foot is no sub-assembly: the variant keeps its parts
    # as links, and a sensor on it names them
    cfg["gazebo_sensors"] = [{"name": "foot_imu", "type": "imu",
                              "link": "mirrored_" + FOOT}]
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    with pytest.raises(VariantError, match=r"splits over .*mirrored_"):
        build(str(pkg), config_path=str(config), check_geometry=False,
              variant="modules")


def test_one_limit_above_the_inherited_other_is_an_error():
    """``lower: 4`` alone on a hip whose source joint ends at pi gave a
    plan that resolved and a URDF limit with lower above upper."""
    import yaml

    from sw2robot.exporter.state import GraphState
    from sw2robot.exporter.variant import (
        expanded_model,
        plan_variant,
        variant_spec,
    )

    graph = GraphState.load(str(EXAMPLE / "graph.json"))
    cfg = yaml.safe_load((EXAMPLE / "jefy.joints.yaml").read_text(
        encoding="utf-8"))
    cfg["variants"]["modules"]["links"] = {
        "leg_left_krs_1": {"joint": {"lower": 4}}}
    model = expanded_model(graph, cfg)
    plan = plan_variant(model, graph, variant_spec(cfg, "modules", graph),
                        cfg)
    assert [i["code"] for i in plan.errors()] == ["inverted_limits"]


@pytest.mark.parametrize("setting", [
    # joint settings made for the promoted servo hinge, which stops being
    # the hip's boundary joint once the body module is expanded
    {"joint": {"type": "revolute", "lower": -1, "upper": 1}},
    {"joint": {"source": "body_servo_krs_1__KRS3300_4__KRS3300_scale_1__"
                          "body_servo_krs_1__KRS3300_4__small_diameter_"
                          "hornB_1"}},
    # an origin on the promoted horn, no member once the body is expanded
    {"origin": {"link": "body_servo_krs_1__KRS3300_4__small_diameter_"
                         "hornB_1"}},
])
def test_an_edit_drops_the_settings_it_strands(setting):
    """Expanding the body changes the left hip's boundary joint and members:
    settings made for the old ones are dropped instead of failing the
    variant."""
    import copy

    import yaml

    from sw2robot.editor import webserver as w
    from sw2robot.exporter.state import GraphState

    graph = GraphState.load(str(EXAMPLE / "graph.json"))
    cfg = yaml.safe_load((EXAMPLE / "jefy.joints.yaml").read_text(
        encoding="utf-8"))
    cfg["variants"]["modules"]["links"] = {"leg_left_krs_1": setting}
    preview = w._variant_preview(graph, yaml.safe_dump(cfg), "modules")
    assert preview["plan"].ok
    spec = copy.deepcopy(preview["spec"])
    w._apply_variant_body("/api/set_subassembly_mode", spec, preview,
                          {"name": "body_servo_krs-1", "mode": "expand"})
    w._tidy_spec(spec)
    assert "leg_left_krs_1" not in spec.links
    doc = w._parse_doc(yaml.safe_dump(cfg))
    w._save_variant_yaml(doc, "modules", spec, graph, preview["known_links"])
    txt = doc.text
    assert w._variant_preview(graph, txt, "modules")["plan"].ok


def test_an_edit_keeps_the_setting_it_makes():
    """The driver joint the user picks in the same edit is kept, even
    though it changes the boundary joint."""
    import copy

    from sw2robot.editor import webserver as w
    from sw2robot.exporter.state import GraphState

    graph = GraphState.load(str(EXAMPLE / "graph.json"))
    txt = (EXAMPLE / "jefy.joints.yaml").read_text(encoding="utf-8")
    preview = w._variant_preview(graph, txt, "modules")
    choice = next(c for c in preview["payload"]["driver_joint_choices"]
                  if c["edge"] == "leg_left_krs_1")
    other = next(c["source_joint"] for c in choice["candidates"]
                 if c["role"] != "stale"
                 and c["source_joint"] != preview["plan"].boundary[
                     "leg_left_krs_1"])
    spec = copy.deepcopy(preview["spec"])
    w._apply_variant_body("/api/set_subassembly_driver_joint", spec, preview,
                          {"link": "leg_left_krs_1", "source_joint": other})
    assert spec.links["leg_left_krs_1"].joint.source == other


# per-link settings keyed by FOOT, which the normal build keeps whole (a
# nested sub-assembly) and the modules variant builds from its six parts
FOOT_INSTANCE = "leg_left_krs-1/foot_left_krs-1"
FOOT_PARTS = ["M2x6_lowhead_1", "M2x6_lowhead_2", "M2x6_lowhead_3",
              "M2x6_lowhead_4", "bracket_outline_krs_1",
              "small_diameter_hornB_1"]


def _jefy_variant(**settings):
    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.state import GraphState
    from sw2robot.exporter.variant import build_variant

    graph = GraphState.load(str(EXAMPLE / "graph.json"))
    config = jointcfg.load(str(EXAMPLE / "jefy.joints.yaml"))
    config.update(settings)
    return build_variant(graph, config, "modules")


@pytest.mark.parametrize("settings", [
    {"masses": {FOOT: 0.5}},
    {"frame_only": [FOOT]},
    {"colors": {FOOT: "#ff0000"}},
], ids=["masses", "frame_only", "colors"])
def test_variant_refuses_a_setting_on_a_link_the_normal_build_folds(settings):
    pytest.importorskip("skrobot")
    from sw2robot.exporter.variant import VariantError

    key = next(iter(settings))
    with pytest.raises(VariantError) as err:
        _jefy_variant(**settings)
    message = str(err.value)
    assert f"{key}: {FOOT!r} names a link the normal build folds" in message
    assert f"{FOOT}__bracket_outline_krs_1" in message


def test_variant_takes_a_folded_link_setting_given_for_each_part():
    pytest.importorskip("skrobot")

    parts = {f"{FOOT}__{p}": 0.05 for p in FOOT_PARTS}
    model, plan = _jefy_variant(masses={FOOT: 0.5, **parts})
    assert plan.ok
    targets = {c.collision_name or c.link_name: c.mass_target
               for c in model.components
               if c.name.startswith(FOOT_INSTANCE + "/")}
    assert targets == parts


HIP_1 = ("body_servo_krs_1__KRS3300_1__KRS3300_scale_1__"
         "body_servo_krs_1__KRS3300_1__small_diameter_hornB_1")
HIP_2 = ("body_servo_krs_1__KRS3300_2__KRS3300_scale_1__"
         "body_servo_krs_1__KRS3300_2__small_diameter_hornB_1")


def _hip_mimic_variant(master, freeze_master=False):
    """The modules variant with the second hip mimicking the first, the
    first renamed ``hip_master`` and the mimic naming it ``master``."""
    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.state import GraphState
    from sw2robot.exporter.variant import build_variant

    graph = GraphState.load(str(EXAMPLE / "graph.json"))
    config = jointcfg.load(str(EXAMPLE / "jefy.joints.yaml"))
    config["joint_names"] = {HIP_1: "hip_master"}
    row = next(r for r in config["joints"] if r["child"]
               == "body_servo_krs_1__KRS3300_2__small_diameter_hornB_1")
    row["mimic"] = {"joint": master, "multiplier": -1}
    if freeze_master:
        config["variants"]["modules"]["links"] = {
            "leg_right_krs_1": {"joint": {"type": "fixed"}}}
    model, _plan = build_variant(graph, config, "modules")
    return {j.name: j for j in model.joints}[HIP_2]


@pytest.mark.parametrize("master", ["hip_master", HIP_1],
                         ids=["renamed", "original"])
def test_variant_keeps_a_mimic_of_a_renamed_master(master, capsys):
    pytest.importorskip("skrobot")

    follower = _hip_mimic_variant(master)
    assert follower.mimic is not None
    # a master named by its display name is mapped back to its joint key,
    # which the URDF writer maps to the emitted name
    assert follower.mimic["joint"] == HIP_1
    assert "no longer mimics" not in capsys.readouterr().out


def test_variant_drops_a_mimic_of_a_master_it_freezes(capsys):
    pytest.importorskip("skrobot")

    follower = _hip_mimic_variant("hip_master", freeze_master=True)
    assert follower.mimic is None
    assert (f"{HIP_2} no longer mimics '{HIP_1}', which this variant "
            "freezes") in capsys.readouterr().out


def test_variant_stops_on_a_setting_on_no_link_and_no_part():
    pytest.importorskip("skrobot")
    from sw2robot.exporter.jointcfg import ConfigError

    # a name of no link and no part is a misspelt or stale entry: dropping
    # it with a warning line would build without the setting
    with pytest.raises(ConfigError, match="masses: 'no_such_link' names no "
                                          "link and no part"):
        _jefy_variant(masses={"no_such_link": 0.5})
