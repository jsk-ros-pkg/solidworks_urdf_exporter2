"""Per-link collision geometry through the real optional back ends: CoACD
(the ``coacd`` extra) decomposing a link, and MuJoCo (the ``sim`` extra)
compiling and running the exported MJCF.  Each test skips when its package is
not installed, unless CI lists it in SW2ROBOT_REQUIRE_EXTRAS."""
import importlib
import os
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh
import yaml
from test_collision_fit import HOOK_CENTRE, HOOK_RADIUS, TUBE_RADIUS, make_hook

from sw2robot.exporter import ros_export
from sw2robot.exporter.export import build
from sw2robot.exporter.geometry import urdf_link_world_poses, urdf_origin_matrix

EXAMPLE = os.path.join("examples", "fingertip")
BACK = "fingertip_back_1"
FRONT = "fingertip_front_2"
BASE = "screwlock_male_hard_jointbase_v4_1"     # the root: URDF base_link
ROOT = "base_link"
COACD_SETTINGS = {"quality": "balanced", "threshold": 0.05,
                  "max_convex_hull": 12}
# MuJoCo prints 9 significant digits; poses agree to well below a micron
POSE_TOL_M = 1e-6
SIM_SECONDS = 0.2


def _extra(name):
    required = os.environ.get("SW2ROBOT_REQUIRE_EXTRAS", "").split(",")
    if name in required:
        return importlib.import_module(name)
    return pytest.importorskip(name)


def _hook_package(path):
    """A two-link package: a plate and, fixed on it 60 mm up, the hook."""
    from sw2robot.exporter.state import ComponentState, GraphState

    (path / "meshes").mkdir(parents=True)
    make_hook().export(str(path / "meshes" / "hook.stl"))
    plate = trimesh.creation.box(extents=(0.06, 0.06, 0.01))
    plate.export(str(path / "meshes" / "plate.stl"))
    lift = np.eye(4)
    lift[:3, 3] = [0.0, 0.0, 0.06]
    GraphState(robot_name="hook", source_assembly="hook.SLDASM", components=[
        ComponentState(name="plate", link_name="plate", fixed=True,
                       world=[float(v) for v in np.eye(4).flatten()],
                       mesh_file="meshes/plate.stl"),
        ComponentState(name="hook", link_name="hook",
                       world=[float(v) for v in lift.flatten()],
                       mesh_file="meshes/hook.stl"),
    ]).save(str(path / "graph.json"))
    return path


def _configure(pkg, stem, collision, extra=None):
    cfg_path = pkg / f"{stem}.joints.yaml"
    cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
    cfg = cfg or {}
    cfg["collision"] = collision
    cfg.update(extra or {})
    cfg_path.write_text(yaml.safe_dump(cfg))
    return cfg_path


def _parse(path):
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    return ET.parse(path, parser=parser).getroot()


def _link(root, name):
    return next(el for el in root.findall("link") if el.get("name") == name)


def _collision_parts(pkg, link_el):
    """The link's collision meshes, each in the link frame."""
    parts = []
    for col in link_el.findall("collision"):
        ref = col.find("geometry/mesh").get("filename")
        mesh = trimesh.load(pkg / "urdf" / ref, force="mesh")
        mesh.apply_transform(urdf_origin_matrix(col.find("origin")))
        parts.append(mesh)
    return parts


# ------------------------------------------------------------------- CoACD
@pytest.fixture
def hook_pkg(tmp_path):
    return _hook_package(tmp_path / "hook")


def test_coacd_hook_keeps_the_arc_open_and_honours_the_settings(
        hook_pkg, monkeypatch):
    _extra("coacd")
    pkg = hook_pkg
    counts = {}
    for label, settings in (("preset", {"quality": "balanced"}),
                            ("tuned", COACD_SETTINGS)):
        cfg = _configure(pkg, "hook", {"hook": {"mode": "coacd",
                                                "coacd": settings}})
        build(str(pkg), config_path=str(cfg))
        hook = _link(_parse(pkg / "urdf" / "hook.urdf"), "hook")
        parts = _collision_parts(pkg, hook)
        counts[label] = len(parts)
        assert all(p.is_convex and p.is_watertight for p in parts)
        # every part is in metres, and they span the hook
        lo = np.min([p.bounds[0] for p in parts], axis=0)
        hi = np.max([p.bounds[1] for p in parts], axis=0)
        assert np.all(hi - lo < 2 * (HOOK_RADIUS + TUBE_RADIUS) * 1.2)
        assert hi[0] - lo[0] > 2 * HOOK_RADIUS * 0.9
        # the inner arc stays open: the hook's centre is in no part
        for part in parts:
            assert not part.contains(HOOK_CENTRE)[0]
            assert trimesh.proximity.signed_distance(part, HOOK_CENTRE)[0] \
                < -(HOOK_RADIUS - TUBE_RADIUS) / 2
    # the link's own settings reach CoACD: a lower threshold, more parts
    assert counts["tuned"] > counts["preset"]
    assert counts["tuned"] <= COACD_SETTINGS["max_convex_hull"]

    # cached: rebuilding runs no decomposition at all
    def no_decomposition(*_a, **_k):
        raise AssertionError("CoACD ran again for a cached decomposition")

    monkeypatch.setattr(ros_export, "convex_decomposition", no_decomposition)
    build(str(pkg), config_path=str(pkg / "hook.joints.yaml"))
    cache = pkg / "meshes" / ".coacd_cache"
    keyed = [d for d in cache.iterdir() if (d / "parts.json").exists()]
    assert len(keyed) == 2                 # one per settings, same source


def test_coacd_on_a_cad_part(tmp_path):
    """A .3dxml part (millimetres) decomposes into parts in metres that sit
    on the part's visual mesh, and every export ships them."""
    _extra("coacd")
    if not os.path.isdir(EXAMPLE):
        pytest.skip("fingertip example not present")
    pkg = tmp_path / "fingertip"
    shutil.copytree(EXAMPLE, pkg)
    # the plain preset: the tighter COACD_SETTINGS add nothing this test
    # checks (the hook test covers per-link overrides) and cost ~75 s on the
    # Windows runner
    cfg = _configure(pkg, "fingertip", {BACK: {"mode": "coacd",
                                               "coacd": {"quality": "balanced"}}})
    build(str(pkg), config_path=str(cfg))
    urdf = _parse(pkg / "urdf" / "fingertip.urdf")
    back = _link(urdf, BACK)
    parts = _collision_parts(pkg, back)
    assert 1 <= len(parts) <= ros_export.COACD_PRESETS["balanced"]["max_convex_hull"]
    visual = ros_export._load_mesh_metres(str(pkg / "meshes" / f"{BACK}.3dxml"))
    visual.apply_transform(urdf_origin_matrix(back.find("visual/origin")))
    lo = np.min([p.bounds[0] for p in parts], axis=0)
    hi = np.max([p.bounds[1] for p in parts], axis=0)
    np.testing.assert_allclose(lo, visual.bounds[0], atol=2e-3)
    np.testing.assert_allclose(hi, visual.bounds[1], atol=2e-3)

    files = dict(ros_export.build_ros_description(str(pkg), "fingertip",
                                                  ros_version=2))
    shipped = sorted(f.rsplit("/", 1)[-1] for f in files
                     if "_coacd_" in f and f.endswith(".stl"))
    assert len(shipped) == len(parts)


# ------------------------------------------------------------------ MuJoCo
EVERY_TYPE = [
    {"name": "blk", "type": "box", "xyz": [0.002, 0.003, 0.004],
     "rpy": [0.1, 0.2, 0.3], "size": [0.004, 0.005, 0.006]},
    {"name": "rod", "type": "cylinder", "xyz": [-0.003, 0.002, 0.001],
     "rpy": [0.5, 0, 0], "radius": 0.002, "length": 0.01},
    {"name": "ball", "type": "sphere", "xyz": [0.001, -0.004, 0.002],
     "radius": 0.003},
    {"name": "grip", "type": "capsule", "xyz": [0.0, 0.004, -0.002],
     "rpy": [0, 1.0, 0.4], "radius": 0.0025, "length": 0.012},
]
CONFIGS = {
    # file, coacd + an added primitive, every type replacing the mesh
    "file_coacd_primitives": {
        BASE: {"mode": "file", "file": "meshes/user/base_collision.stl"},
        FRONT: {"mode": "coacd", "coacd": {"quality": "balanced"},
                "combine": "add", "primitives": [EVERY_TYPE[3]]},
        BACK: {"primitives": EVERY_TYPE},
    },
    # hull + a capsule, none, and the CAD mesh plus primitives
    "hull_none_mesh": {
        BASE: {"mode": "hull", "combine": "add", "primitives": [EVERY_TYPE[3]]},
        FRONT: {"mode": "none"},
        BACK: {"combine": "add", "primitives": EVERY_TYPE[:3]},
    },
}


def _fingertip(tmp_path, collision):
    if not os.path.isdir(EXAMPLE):
        pytest.skip("fingertip example not present")
    pkg = tmp_path / "fingertip"
    shutil.copytree(EXAMPLE, pkg)
    user = pkg / "meshes" / "user"
    user.mkdir()
    trimesh.creation.box(extents=(0.02, 0.02, 0.01)).export(
        str(user / "base_collision.stl"))
    cfg = _configure(pkg, "fingertip", collision)
    build(str(pkg), config_path=str(cfg))
    return pkg


def _urdf_primitive_poses(urdf_root, root_link):
    """``{(link, collision name): [(type, 4x4 in the root link's frame)]}``."""
    poses = urdf_link_world_poses(urdf_root)
    base_inv = np.linalg.inv(poses[root_link])
    out = {}
    for link in urdf_root.findall("link"):
        for col in link.findall("collision"):
            shape = next(iter(col.find("geometry")))
            if shape.tag == "mesh":
                continue
            T = base_inv @ poses[link.get("name")] \
                @ urdf_origin_matrix(col.find("origin"))
            out.setdefault(link.get("name"), []).append(
                (col.get("name"), shape.tag, T))
    return out


def _mjcf_geoms(mujoco, model, data, root_body):
    """``[(type name, 4x4 in the root body's frame, size)]`` of every
    collision primitive geom at the model's zero pose."""
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)
    rb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_body)
    B = np.eye(4)
    B[:3, :3] = data.xmat[rb].reshape(3, 3)
    B[:3, 3] = data.xpos[rb]
    B_inv = np.linalg.inv(B)
    names = {int(mujoco.mjtGeom.mjGEOM_BOX): "box",
             int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
             int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
             int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule"}
    out = []
    for g in range(model.ngeom):
        kind = names.get(int(model.geom_type[g]))
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if kind is None or model.geom_group[g] != 3 or name.endswith("_toe"):
            continue
        T = np.eye(4)
        T[:3, :3] = data.geom_xmat[g].reshape(3, 3)
        T[:3, 3] = data.geom_xpos[g]
        out.append((kind, B_inv @ T, np.array(model.geom_size[g])))
    return out


def _check_primitives_in_mjcf(mujoco, mjcf_path, urdf_root, root_link,
                              root_body, capsules):
    model = mujoco.MjModel.from_xml_path(mjcf_path)
    data = mujoco.MjData(model)
    geoms = _mjcf_geoms(mujoco, model, data, root_body)
    want = _urdf_primitive_poses(urdf_root, root_link)
    # capsules are native: one capsule geom each, no leftover end spheres
    expected = []
    capsule_names = {
        tuple(f"{name}_{suffix}" for suffix in ("cyl", "s0", "s1"))
        for name in capsules
    }
    for shapes in want.values():
        i = 0
        while i < len(shapes):
            parts = shapes[i:i + 3]
            names = tuple(name for name, _, _ in parts)
            kinds = [kind for _, kind, _ in parts]
            if names in capsule_names and kinds == ["cylinder", "sphere", "sphere"]:
                # URDF wrote a capsule as a cylinder + two end spheres
                expected.append(("capsule", shapes[i][2]))
                i += 3
            else:
                expected.append(shapes[i][1:])
                i += 1
    assert sum(k == "capsule" for k, _T, _s in geoms) == \
        sum(k == "capsule" for k, _T in expected)
    assert len(geoms) == len(expected)
    for kind, T in expected:
        match = [g for g in geoms if g[0] == kind
                 and np.linalg.norm(g[1][:3, 3] - T[:3, 3]) < POSE_TOL_M]
        assert match, f"no {kind} geom at {T[:3, 3]}"
        R = match[0][1][:3, :3]
        if kind == "sphere":
            continue
        if kind == "box":
            np.testing.assert_allclose(R, T[:3, :3], atol=1e-6)
        else:                               # symmetric about its own Z
            np.testing.assert_allclose(R[:, 2], T[:3, 2], atol=1e-6)
    return model, data


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_mujoco_compiles_and_runs_every_mode(tmp_path, name):
    mujoco = _extra("mujoco")
    collision = CONFIGS[name]
    if any(e.get("mode") == "coacd" for e in collision.values()):
        _extra("coacd")
    from sw2robot.exporter.mjcf_export import write_mjcf_package
    from sw2robot.exporter.sim_check import simulate

    pkg = _fingertip(tmp_path, collision)
    out = write_mjcf_package(str(pkg), "fingertip", str(tmp_path / "out"))
    mjcf = os.path.join(out, "mjcf", "fingertip.xml")
    urdf = _parse(pkg / "urdf" / "fingertip.urdf")
    capsules = {p["name"] for e in collision.values()
                for p in e.get("primitives", []) if p["type"] == "capsule"}
    _check_primitives_in_mjcf(mujoco, mjcf, urdf, ROOT, ROOT, capsules)
    report = simulate(mjcf, seconds=SIM_SECONDS)
    assert report["ok"], report["findings"]
    assert report["simulated"] >= SIM_SECONDS * 0.99


def test_mujoco_runs_a_build_variant(tmp_path):
    """A variant folding parts with primitives (a capsule among them) into
    one link compiles, keeps the capsule native and runs."""
    mujoco = _extra("mujoco")
    from test_expand import make_coordinate_frame_graph

    from sw2robot.exporter.sim_check import simulate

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
            "plate_1": {"primitives": [
                {"name": "deck", "type": "box", "xyz": [0, 0, -0.01],
                 "size": [0.3, 0.3, 0.02]}]},
            "servo-1/case-1": {"primitives": [
                {"name": "c", "type": "box", "size": [0.01, 0.02, 0.03]},
                {"name": "cap", "type": "capsule", "xyz": [0, 0, 0.02],
                 "rpy": [0.3, 0, 0], "radius": 0.004, "length": 0.01}]},
            "servo_1__horn_1": {"primitives": [
                {"name": "h", "type": "sphere", "xyz": [0, 0, 0.01],
                 "radius": 0.01}]}},
    }
    (pkg / "t.joints.yaml").write_text(yaml.safe_dump(cfg))
    build(str(pkg), config_path=str(pkg / "t.joints.yaml"), variant="servo",
          mujoco=True)
    mjcf = str(tmp_path / "t_servo_mjcf" / "mjcf" / "t_servo.xml")
    urdf = _parse(pkg / "urdf" / "t_servo.urdf")
    # the folded capsule is named after its part in the variant
    _check_primitives_in_mjcf(mujoco, mjcf, urdf, ROOT, ROOT,
                              {"servo_1__case_1"})
    report = simulate(mjcf, seconds=SIM_SECONDS)
    assert report["ok"], report["findings"]
