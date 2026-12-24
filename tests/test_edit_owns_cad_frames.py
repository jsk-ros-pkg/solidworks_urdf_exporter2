"""An edit owns the frame links the build adds for CAD coordinate systems
on the links it owns, and a frame only renamed because the number of parts
with its name changed is the same frame.

``base`` holds ``arm`` and ``plate`` on hinges; both part documents have a
coordinate system ``tip``, so the build names their frames ``arm_1_tip`` and
``plate_1_tip`` -- and ``tip`` once only one is left.
"""

import contextlib
import io
import json
import re
import xml.etree.ElementTree as ET

import numpy as np
from test_config_invariants import _post, _serve

from sw2robot.editor.server import commit
from sw2robot.exporter.state import SCHEMA_VERSION

ROBOT = "rig"
ARM_PIN = (0.0, 0.1, 0.0)
PLATE_PIN = (0.0, -0.1, 0.0)
EYE = np.eye(4).flatten().tolist()


def _world(xyz):
    t = np.eye(4)
    t[:3, 3] = xyz
    return t.flatten().tolist()


def _part(name, xyz=(0.0, 0.0, 0.0), fixed=False):
    stem = name.split("-")[0]
    return {"name": name, "link_name": name.replace("-", "_"),
            "part_path": f"C:/cad/{stem}.SLDPRT", "is_subassembly": False,
            "world": _world(xyz), "fixed": fixed,
            "mesh_file": f"meshes/{stem}.stl", "sw_mass": 0.1,
            "sw_com": [0.0, 0.0, 0.0],
            "sw_inertia": [1e-4, 0.0, 0.0, 1e-4, 0.0, 1e-4]}


def _mate(kind, etype, point, owners, radius=None):
    return {"type": kind, "etypes": [etype, etype],
            "points": [list(point), list(point)],
            "dirs": [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
            "radii": [radius, radius], "owners": list(owners)}


def _hinge(a, b, point):
    return {"a": a, "b": b, "types": ["CONCENTRIC", "COINCIDENT"],
            "mates": [_mate("CONCENTRIC", 4, point, (a, b), 0.004),
                      _mate("COINCIDENT", 3, point, (a, b))],
            "force_fixed": False, "axis_point": list(point),
            "axis_dir": [0.0, 0.0, 1.0]}


def _package(tmp_path):
    from sw2robot.exporter.export import build

    pkg = tmp_path / ROBOT
    (pkg / "meshes").mkdir(parents=True)
    tip = {"name": "tip", "document_from_frame": EYE}
    graph = {"schema_version": SCHEMA_VERSION, "robot_name": ROBOT,
             "source_assembly": f"{ROBOT}.SLDASM",
             "components": [_part("base-1", fixed=True),
                            _part("arm-1", ARM_PIN),
                            _part("plate-1", PLATE_PIN)],
             "edges": [_hinge("base-1", "arm-1", ARM_PIN),
                       _hinge("base-1", "plate-1", PLATE_PIN)],
             "ground": ["base-1"], "subassemblies": {}, "deep_worlds": {},
             "hidden": [], "limit_joints": [], "joints": [],
             "coordinate_systems": [], "reference_axes": [],
             "part_coordinate_systems": {"C:/cad/arm.SLDPRT": [tip],
                                         "C:/cad/plate.SLDPRT": [tip]}}
    (pkg / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    for stem in ("base", "arm", "plate"):
        (pkg / "meshes" / f"{stem}.stl").touch()
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), check_geometry=False)
        build(str(pkg), config_path=str(pkg / f"{ROBOT}.joints.yaml"),
              check_geometry=False)
    return pkg


def _links(pkg):
    text = (pkg / "urdf" / f"{ROBOT}.urdf").read_text(encoding="utf-8")
    return set(re.findall(r'<link name="([^"]+)"', text))


def _ok(base, path, body):
    code, reply = _post(base, path, body)
    assert code == 200, (path, body, reply)


def test_mirror_a_limb_with_a_frame_on_and_off(tmp_path):
    pkg = _package(tmp_path)
    links = _links(pkg)
    assert {"arm_1_tip", "plate_1_tip"} <= links
    with _serve(pkg) as base:
        _ok(base, "/api/set_mirror_limb", {"link": "arm_1", "prefix": "m_"})
        added = _links(pkg) - links
        # the copy and the frame on it
        assert len(added) == 2 and "m_arm_1" in added, added
        _ok(base, "/api/set_mirror_limb", {"link": "arm_1", "on": False})
        assert _links(pkg) == links


def test_exclude_one_and_two_parts_with_a_shared_frame_and_restore(tmp_path):
    pkg = _package(tmp_path)
    links = _links(pkg)
    with _serve(pkg) as base:
        _ok(base, "/api/set_exclude", {"name": "plate-1"})
        # the frame left is the only "tip": the build names it so
        assert _links(pkg) == links - {"plate_1", "plate_1_tip",
                                       "arm_1_tip"} | {"tip"}
        _ok(base, "/api/set_exclude", {"name": "arm-1"})
        assert _links(pkg) == {"base_link"} | (
            links - {"plate_1", "plate_1_tip", "arm_1", "arm_1_tip"})
        _ok(base, "/api/set_exclude", {"name": "plate-1", "on": False})
        assert _links(pkg) == links - {"arm_1", "arm_1_tip",
                                       "plate_1_tip"} | {"tip"}
        _ok(base, "/api/set_exclude", {"name": "arm-1", "on": False})
        assert _links(pkg) == links


def _robot(origin):
    root = ET.fromstring(
        '<robot name="r"><link name="base"/><link name="arm"/>'
        '<link name="tip"/>'
        '<joint name="j" type="revolute"><parent link="base"/>'
        '<child link="arm"/></joint>'
        '<joint name="dummy_joint_tip" type="fixed">'
        f'<origin xyz="{origin}" rpy="0 0 0"/>'
        '<parent link="arm"/><child link="tip"/></joint></robot>')
    robot = commit.Robot(root)
    robot.frames = {"tip": ("arm", "tip")}
    return robot


def _renamed(robot, name):
    """``robot`` with its frame link called ``name``."""
    out = ET.fromstring(
        '<robot name="r"><link name="base"/><link name="arm"/>'
        f'<link name="{name}"/>'
        '<joint name="j" type="revolute"><parent link="base"/>'
        '<child link="arm"/></joint>'
        f'<joint name="dummy_joint_{name}" type="fixed">'
        + ET.tostring(robot.by_child["tip"].find("origin"),
                      encoding="unicode")
        + f'<parent link="arm"/><child link="{name}"/></joint></robot>')
    r = commit.Robot(out)
    r.frames = {name: ("arm", "tip")}
    return r


def test_a_frame_is_renamed_only_where_it_was():
    before = _robot("0 0 0")
    assert commit._renamed_frames(before, _renamed(before, "arm_tip")) == {
        ("link", "tip"), ("link", "arm_tip"),
        ("joint", "dummy_joint_tip"), ("joint", "dummy_joint_arm_tip")}
    # moved as well as renamed: another change, the edit must own it
    moved = _renamed(_robot("0 0 0.1"), "arm_tip")
    assert commit._renamed_frames(before, moved) == set()
    # the frames on an owned link go with it, no others
    assert commit._with_frames(before, before, {("link", "arm")}) == {
        ("link", "arm"), ("link", "tip"), ("joint", "dummy_joint_tip")}
    assert commit._with_frames(before, before, {("link", "base")}) == {
        ("link", "base")}
