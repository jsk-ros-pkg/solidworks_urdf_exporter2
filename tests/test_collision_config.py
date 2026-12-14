"""The joint config's per-link ``collision:``: the schema, and that every
output (working URDF, ROS packages, MuJoCo, build variants, Gazebo contact
sensors) writes the collision it asks for while the inertia stays put."""
import os
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh
import yaml

from sw2robot.exporter import ros_export
from sw2robot.exporter.collision import (
    CONFIG_MARKER,
    CollisionConfigError,
    LinkCollision,
    Primitive,
    parse_collision_config,
    unparse_collision_config,
    urdf_shapes,
)
from sw2robot.exporter.export import build
from sw2robot.exporter.mjcf_export import merge_capsules

EXAMPLE = os.path.join("examples", "fingertip")
BACK = "fingertip_back_1"
FRONT = "fingertip_front_2"
BASE = "screwlock_male_hard_jointbase_v4_1"   # the root
ROOT = "base_link"                   # ... as the URDF names it

ARC = {"name": "arc_0", "type": "cylinder", "xyz": [0, 0.01, 0],
       "rpy": [0, 0, 0], "radius": 0.005, "length": 0.02}
GRIP = {"name": "grip", "type": "capsule", "xyz": [0, 0, 0.01],
        "rpy": [np.pi / 2, 0, 0], "radius": 0.004, "length": 0.02}


# ------------------------------------------------------------------ schema
def test_parse_round_trips_every_field():
    raw = {
        "a": {"mode": "coacd",
              "coacd": {"quality": "fine", "threshold": 0.05,
                        "max_convex_hull": 12}},
        "b": {"mode": "file", "file": "meshes/b_collision.stl"},
        "c": {"combine": "add", "mode": "hull", "primitives": [
            {"name": "s", "type": "sphere", "xyz": [0, 0, 1], "radius": 0.1},
            {"name": "bx", "type": "box", "size": [1, 2, 3]}]},
        "d": {"mode": "none"},
    }
    specs = parse_collision_config(raw)
    assert specs["a"].coacd.overrides() == {"threshold": 0.05,
                                            "max_convex_hull": 12}
    assert specs["c"].primitives[1].size == (1.0, 2.0, 3.0)
    assert not specs["d"].emits_source
    back = unparse_collision_config(specs)
    assert parse_collision_config(back) == specs
    assert back["c"]["primitives"][0] == {
        "name": "s", "type": "sphere", "xyz": [0.0, 0.0, 1.0],
        "rpy": [0.0, 0.0, 0.0], "radius": 0.1}


@pytest.mark.parametrize("raw, match", [
    ({"l": {"mod": "hull"}}, "unknown key"),
    ({"l": {"mode": "convex"}}, "mode must be one of"),
    ({"l": {"mode": "file"}}, "needs a file"),
    ({"l": {"mode": "hull", "file": "meshes/x.stl"}}, "only read with mode 'file'"),
    ({"l": {"mode": "file", "file": "../x.stl"}}, "stay inside"),
    ({"l": {"mode": "file", "file": "meshes/x.step"}}, "must be one of"),
    ({"l": {"coacd": {"quality": "fine"}}}, "only read with mode 'coacd'"),
    ({"l": {"mode": "coacd", "coacd": {"quality": "ultra"}}}, "quality"),
    ({"l": {"mode": "coacd", "coacd": {"iterations": 3}}}, "unknown key"),
    ({"l": {"mode": "coacd", "coacd": {"max_convex_hull": 0}}}, "positive integer"),
    ({"l": {"primitives": [{"name": "a", "type": "cone", "radius": 1}]}}, "type must"),
    ({"l": {"primitives": [{"name": "a", "type": "sphere"}]}}, "needs"),
    ({"l": {"primitives": [{"name": "a", "type": "sphere", "radius": -1}]}}, "positive"),
    ({"l": {"primitives": [{"name": "a", "type": "box", "radius": 1,
                            "size": [1, 1, 1]}]}}, "not \\['radius'\\]"),
    ({"l": {"primitives": [{"name": "a", "type": "sphere", "radius": 1,
                            "colour": "red"}]}}, "unknown key"),
    ({"l": {"primitives": [{"name": "a", "type": "sphere", "radius": 1,
                            "xyz": [0, 0]}]}}, "list of 3"),
    ({"l": {"primitives": [{"name": "1a", "type": "sphere", "radius": 1}]}}, "name"),
    ({"l": {"primitives": [dict(ARC), dict(ARC)]}}, "two primitives"),
    ({"l": {"combine": "add"}}, "needs primitives"),
    ({"l": {"mode": "hull", "primitives": [dict(ARC)]}}, "never be used"),
    (["l"], "mapping"),
])
def test_parse_rejects(raw, match):
    with pytest.raises(CollisionConfigError, match=match):
        parse_collision_config(raw)


def test_capsule_is_a_cylinder_and_two_end_spheres():
    prim = Primitive(name="c", type="capsule", xyz=(1, 2, 3),
                     rpy=(np.pi / 2, 0, 0), radius=0.1, length=0.4)
    shapes = urdf_shapes(prim)
    assert [s[0] for s in shapes] == ["cylinder", "sphere", "sphere"]
    axis = prim.matrix()[:3, 2]
    assert all(s[2] == prim.rpy for s in shapes)
    ends = sorted(tuple(np.round(s[1], 9)) for s in shapes[1:])
    want = sorted(tuple(np.round(np.array([1, 2, 3]) + k * 0.2 * axis, 9))
                  for k in (1, -1))
    assert ends == want


# ---------------------------------------------------------------- the build
@pytest.fixture
def pkg(tmp_path):
    if not os.path.isdir(EXAMPLE):
        pytest.skip("fingertip example not present")
    dst = tmp_path / "fingertip"
    shutil.copytree(EXAMPLE, dst)
    return dst


def _build(pkg, collision=None, **kw):
    cfg_path = pkg / "fingertip.joints.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg.pop("collision", None)
    if collision is not None:
        cfg["collision"] = collision
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    build(str(pkg), config_path=str(cfg_path), **kw)
    return _parse(pkg / "urdf" / "fingertip.urdf")


def _parse(path):
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    return ET.parse(path, parser=parser).getroot()


def _link(root, name):
    return next(link for link in root.findall("link")
                if link.get("name") == name)


def _inertials(root):
    return {link.get("name"): ET.tostring(link.find("inertial"))
            for link in root.findall("link") if link.find("inertial") is not None}


def test_default_collision_is_the_visual_mesh(pkg):
    root = _build(pkg)
    link = _link(root, BACK)
    assert (link.find("collision/geometry/mesh").get("filename")
            == link.find("visual/geometry/mesh").get("filename"))


def test_modes_change_the_collision_and_never_the_inertia(pkg):
    plain = _build(pkg)
    hull_file = pkg / "meshes" / "user" / "base_collision.stl"
    hull_file.parent.mkdir()
    hull_file.write_bytes(trimesh.creation.box(extents=(0.01, 0.01, 0.01))
                          .export(file_type="stl"))
    root = _build(pkg, {
        BACK: {"mode": "hull"},
        BASE: {"mode": "file", "file": "meshes/user/base_collision.stl"},
        FRONT: {"primitives": [ARC, GRIP]},
    })
    assert _inertials(root) == _inertials(plain)

    back = _link(root, BACK)
    (col,) = back.findall("collision")
    assert col.find("geometry/mesh").get("filename") \
        == "../meshes/collision/fingertip_back_1_hull.stl"
    assert any(CONFIG_MARKER in (c.text or "") for c in col
               if c.tag is ET.Comment)
    # placed like the visual, the hull's bounds are the visual mesh's
    assert col.find("origin").attrib == back.find("visual/origin").attrib
    hull = trimesh.load(pkg / "meshes" / "collision" / "fingertip_back_1_hull.stl")
    assert hull.is_convex and hull.is_watertight
    assert np.max(hull.extents) < 0.2          # metres, not millimetres

    base = _link(root, ROOT)
    assert base.find("collision/geometry/mesh").get("filename") \
        == "../meshes/user/base_collision.stl"


def test_primitives_replace_or_add(pkg):
    root = _build(pkg, {BACK: {"primitives": [ARC, GRIP]}})
    cols = _link(root, BACK).findall("collision")
    # replace: no mesh, the cylinder + the capsule as cylinder + 2 spheres
    assert [next(iter(c.find("geometry"))).tag for c in cols] == [
        "cylinder", "cylinder", "sphere", "sphere"]
    names = [c.get("name") for c in cols]
    assert len(set(names)) == len(cols)
    assert names == ["arc_0", "grip_cyl", "grip_s0", "grip_s1"]
    assert cols[0].find("origin").get("xyz") == "0 0.01 0"
    assert cols[0].find("geometry/cylinder").attrib == {"radius": "0.005",
                                                        "length": "0.02"}

    root = _build(pkg, {BACK: {"combine": "add", "primitives": [ARC]}})
    cols = _link(root, BACK).findall("collision")
    assert [next(iter(c.find("geometry"))).tag for c in cols] == ["mesh",
                                                                  "cylinder"]


def test_capsule_names_avoid_existing_collision_names(pkg):
    root = _build(pkg, {BACK: {"primitives": [GRIP, {**ARC, "name": "grip_cyl"}]}})
    cols = _link(root, BACK).findall("collision")
    assert [c.get("name") for c in cols] == ["grip_cyl_2", "grip_s0", "grip_s1", "grip_cyl"]


def test_none_and_missing_file(pkg):
    root = _build(pkg, {BACK: {"mode": "none"}})
    assert _link(root, BACK).find("collision") is None
    assert _link(root, BACK).find("visual") is not None
    with pytest.raises(FileNotFoundError, match=r"not_there\.stl"):
        _build(pkg, {BACK: {"mode": "file", "file": "meshes/not_there.stl"}})


def test_collision_on_a_frame_only_link_fails(pkg):
    cfg_path = pkg / "fingertip.joints.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["frame_only"] = [BACK]
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="frame_only"):
        _build(pkg, {BACK: {"mode": "hull"}})


def _coacd_module():
    # skrobot.utils re-exports a function of the module's own name, so the
    # module itself is only reachable through sys.modules
    import sys

    import skrobot.utils.convex_decomposition  # noqa: F401
    return sys.modules["skrobot.utils.convex_decomposition"]


def test_coacd_mode_uses_the_link_parameters(pkg, monkeypatch):
    """CoACD per link: the preset plus the link's overrides reach the
    decomposition (stubbed: the optional package is not needed here), and
    the parts are written as the link's collisions."""
    seen = {}

    def fake_decomposition(mesh, quality, **params):
        seen["call"] = (quality, params)
        lo, hi = mesh.bounds
        mid = (lo + hi) / 2
        halves = []
        for a, b in ((lo, np.array([mid[0], hi[1], hi[2]])),
                     (np.array([mid[0], lo[1], lo[2]]), hi)):
            box = trimesh.creation.box(bounds=[a, b])
            halves.append(box)
        return halves

    monkeypatch.setattr(ros_export, "convex_decomposition", fake_decomposition)
    monkeypatch.setattr(_coacd_module(), "is_coacd_available", lambda: True)
    root = _build(pkg, {BACK: {"mode": "coacd", "coacd": {
        "quality": "fine", "threshold": 0.04, "max_convex_hull": 9}}})
    assert seen["call"] == ("fine", {"threshold": 0.04, "max_convex_hull": 9})
    files = [c.find("geometry/mesh").get("filename")
             for c in _link(root, BACK).findall("collision")]
    assert files == ["../meshes/collision/fingertip_back_1_coacd_0.stl",
                     "../meshes/collision/fingertip_back_1_coacd_1.stl"]


def test_coacd_mode_without_the_package_fails_clearly(pkg, monkeypatch):
    monkeypatch.setattr(_coacd_module(), "is_coacd_available", lambda: False)
    with pytest.raises(RuntimeError, match="pip install coacd"):
        _build(pkg, {BACK: {"mode": "coacd"}})


# ------------------------------------------------------------- the exports
def _ros_files(pkg, **kw):
    files = dict(ros_export.build_ros_description(str(pkg), "fingertip",
                                                  ros_version=2, **kw))
    urdf = files["fingertip_description/urdf/fingertip_description.urdf"]
    return files, ET.fromstring(urdf.decode())


def test_ros_export_keeps_the_configured_collisions(pkg):
    """A global --collision mode converts only the plain CAD-mesh collisions;
    the configured ones are exported as configured, primitives at their
    poses even where the export re-centres a fixed link."""
    _build(pkg, {BACK: {"mode": "hull"}, BASE: {"primitives": [ARC]}})
    files, robot = _ros_files(pkg, collision="hull")
    names = sorted(f.rsplit("/", 1)[-1] for f in files if "/meshes/" in f)
    # the configured hull ships once, under its own name -- not re-hulled
    assert "fingertip_back_1_hull.stl" in names
    assert "fingertip_back_1_hull_collision_hull.stl" not in names
    # the unconfigured link got the global hull
    front_cols = _link(robot, FRONT).findall("collision")
    assert [c.find("geometry/mesh").get("filename").rsplit("/", 1)[-1]
            for c in front_cols] == ["fingertip_front_2_collision_hull.stl"]

    # the primitive keeps its world pose through the export's re-centring
    _plain_files, plain = _ros_files(pkg)
    for robot_root in (robot, plain):
        (cyl,) = _link(robot_root, ROOT).findall("collision")
        assert cyl.find("geometry/cylinder") is not None
    from sw2robot.exporter.geometry import urdf_link_world_poses
    working = _parse(pkg / "urdf" / "fingertip.urdf")

    def world_of_cylinder(root):
        poses = urdf_link_world_poses(root)
        col = _link(root, ROOT).find("collision")
        from sw2robot.exporter.geometry import urdf_origin_matrix
        return poses[ROOT] @ urdf_origin_matrix(col.find("origin"))

    np.testing.assert_allclose(world_of_cylinder(robot),
                               world_of_cylinder(working), atol=1e-7)


def test_mujoco_gets_a_native_capsule(pkg, tmp_path):
    from sw2robot.exporter.mjcf_export import write_mjcf_package

    _build(pkg, {BACK: {"primitives": [ARC, GRIP]}})
    out = write_mjcf_package(str(pkg), "fingertip", str(tmp_path / "out"))
    mjcf = ET.parse(os.path.join(out, "mjcf", "fingertip.xml")).getroot()
    body = next(b for b in mjcf.iter("body") if b.get("name") == BACK)
    kinds = sorted(g.get("type") for g in body.findall("geom")
                   if g.get("group") == "3" and not g.get("name", "")
                   .endswith("_toe"))
    assert kinds == ["capsule", "cylinder"]
    capsule = next(g for g in body.findall("geom") if g.get("type") == "capsule")
    assert [float(v) for v in capsule.get("size").split()] == \
        pytest.approx([0.004, 0.01])


def test_merge_capsules_needs_both_matching_caps():
    root = ET.fromstring(
        '<mujoco><worldbody><body name="b">'
        '<geom type="cylinder" group="3" size="0.1 0.5" pos="0 0 0"/>'
        '<geom type="sphere" group="3" size="0.1" pos="0 0 0.5"/>'
        '<geom type="sphere" group="3" size="0.1" pos="0 0 -0.5"/>'
        '<geom type="cylinder" group="3" size="0.1 0.5" pos="1 0 0"/>'
        '<geom type="sphere" group="3" size="0.2" pos="1 0 0.5"/>'
        '<geom type="sphere" group="3" size="0.1" pos="1 0 -0.5"/>'
        '</body></worldbody></mujoco>')
    assert merge_capsules(root) == 1
    types = [g.get("type") for g in root.iter("geom")]
    assert types == ["capsule", "cylinder", "sphere", "sphere"]


@pytest.mark.parametrize(("name", "reported_names"), [
    ("arc_0", ["arc_0_collision_1"]),
    ("grip", ["grip_cyl_collision_2", "grip_s0_collision_3", "grip_s1_collision_4"]),
    ("grip_s0", ["grip_s0_collision_3"]),
])
def test_contact_sensor_reports_a_named_primitive(pkg, name, reported_names):
    _build(pkg, {BASE: {"combine": "add", "primitives": [ARC, GRIP]}})
    sensors = [{"name": "arc_touch", "type": "contact", "link": ROOT,
                "collisions": [name]}]
    files, _robot = _ros_files(pkg, gazebo_sensors=sensors)
    control = ET.fromstring(files[
        "fingertip_description/urdf/fingertip_description.ros2_control.xacro"
    ].decode())
    reported = [c.text for c in control.iter("collision")]
    assert reported == [
        f"${{prefix}}base_link_fixed_joint_lump__{collision_name}"
        for collision_name in reported_names
    ]


def test_variant_folds_keep_each_members_collision(tmp_path):
    """A build variant that folds a sub-assembly's parts into one link keeps
    every part's own collision, re-expressed in the variant link's frame and
    named after the part (what a contact sensor on it selects)."""
    from test_expand import make_coordinate_frame_graph

    pkg = tmp_path / "t"
    pkg.mkdir()
    make_coordinate_frame_graph().save(str(pkg / "graph.json"))
    cfg = {
        "base": "plate-1",
        "variants": {"servo": {"links": {"servo_1": {
            "origin": {"coordinate_system": "top_servo_frame"},
            "joint": {"type": "revolute", "lower": -1, "upper": 1,
                      "axis_reference": "fl_hip"}}}}},
        "collision": {
            "servo-1/case-1": {"primitives": [
                {"name": "c", "type": "box", "size": [0.01, 0.02, 0.03]}]},
            "servo_1__horn_1": {"primitives": [
                {"name": "h", "type": "sphere", "xyz": [0, 0, 0.01],
                 "radius": 0.01}]}},
    }
    (pkg / "t.joints.yaml").write_text(yaml.safe_dump(cfg))
    build(str(pkg), config_path=str(pkg / "t.joints.yaml"))
    normal = ET.parse(pkg / "urdf" / "t.urdf").getroot()
    assert _link(normal, "servo_1__case_1").find("collision").get("name") == "c"
    build(str(pkg), config_path=str(pkg / "t.joints.yaml"), variant="servo")
    robot = ET.parse(pkg / "urdf" / "t_servo.urdf").getroot()
    cols = _link(robot, "servo_1").findall("collision")
    assert [(c.get("name"), next(iter(c.find("geometry"))).tag) for c in cols] \
        == [("servo_1__case_1", "box"), ("servo_1__horn_1", "sphere")]
    # case at (0.1, 0, 0), the variant frame at (0.3, 0.4, 0.5) turned 90 deg
    xyz = [[float(v) for v in c.find("origin").get("xyz").split()] for c in cols]
    np.testing.assert_allclose(xyz, [[-0.4, 0.2, -0.5], [-0.4, 0.2, -0.47]],
                               atol=1e-9)


def test_mirrored_primitives_are_reflected():
    spec = LinkCollision(primitives=(Primitive(
        name="p", type="cylinder", xyz=(0.1, 0.2, 0.3), rpy=(0.3, 0, 0),
        radius=0.01, length=0.05),))
    S = np.diag([1.0, -1.0, 1.0, 1.0])
    (p,) = spec.mirrored(S, "right").primitives
    np.testing.assert_allclose(p.xyz, [0.1, -0.2, 0.3], atol=1e-12)
    np.testing.assert_allclose(p.rpy, [-0.3, 0, 0], atol=1e-12)
    file_spec = LinkCollision(mode="file", file="meshes/x.stl")
    assert file_spec.mirrored(S, "right").unmirrored_file_of == "right"
