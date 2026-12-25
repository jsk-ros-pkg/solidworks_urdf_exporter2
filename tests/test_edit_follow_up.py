"""Settings that refer to what an edit changed follow it
(:func:`sw2robot.editor.server.commit.follow_edit`).

The rule: every edit of joints.yaml through the editor's server passes one
follow-up step.  A pose given in a link's frame (``collision:``,
``ports:``, ``gazebo_sensors:``, ``inertial:``) stays where it was on the
part when the edit moves that frame, and a build variant's settings for a
link whose parts the edit excluded neither stop the variant building nor
get lost (bringing the parts back brings them back).

The poses are checked on what the build makes: each collision, port,
sensor and centre of mass relative to its part's mesh, before and after
the edit.
"""
import ast
import contextlib
import copy
import inspect
import io
import shutil
from pathlib import Path

import numpy as np
import pytest
import test_editor_name_invariants_generated as rigmod
import yaml
from configgen import copy_example
from lf_files import write_lf
from test_config_invariants import _ok, _post, _serve

from sw2robot.editor import webserver
from sw2robot.exporter.variant import VariantError, _pose_matrix

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "hook_robot"
# a moved pose is written with 6 significant digits (format_number)
ATOL = 1e-5


def _build(pkg, variant=None):
    from sw2robot.exporter.export import build

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        build(str(pkg), config_path=str(_yml(pkg)), check_geometry=False,
              variant=variant)
    return out.getvalue()


def _yml(pkg):
    return pkg / f"{pkg.name}.joints.yaml"


def _add(pkg, **sections):
    cfg = yaml.safe_load(_yml(pkg).read_text(encoding="utf-8"))
    cfg.update(sections)
    write_lf(_yml(pkg), yaml.safe_dump(cfg, sort_keys=False))


def _floats(text):
    return np.array([float(v) for v in (text or "0 0 0").split()])


def _origin(el):
    o = None if el is None else el.find("origin")
    if o is None:
        return np.eye(4)
    return _pose_matrix(_floats(o.get("xyz")), _floats(o.get("rpy")))


def _on_parts(pkg):
    """Every collision, port, sensor and centre of mass of the built URDF,
    as a 4x4 pose relative to the mesh of the part it is on.

    Keys name the part by its mesh file, so a link that changes its name
    (a re-root moves the root's name) still compares.
    """
    import xml.etree.ElementTree as ET

    urdf = pkg / "urdf" / f"{pkg.name}.urdf"
    root = ET.parse(urdf).getroot()
    parent, joint_of = {}, {}
    for j in root.findall("joint"):
        child = j.find("child").get("link")
        parent[child] = j.find("parent").get("link")
        joint_of[child] = _origin(j)

    def world(link):
        if link not in parent:
            return np.eye(4)
        return world(parent[link]) @ joint_of[link]

    mesh = {}
    for link in root.findall("link"):
        for v in link.findall("visual"):
            m = v.find("geometry/mesh")
            if m is not None:
                mesh[link.get("name")] = (Path(m.get("filename")).name,
                                          world(link.get("name")) @ _origin(v))
                break
    seen = [m for m, _ in mesh.values()]
    unique = {k: v for k, v in mesh.items() if seen.count(v[0]) == 1}

    def on_part(link, pose):
        """(mesh, pose relative to it) of the nearest link with a mesh."""
        cur = link
        while cur not in mesh and cur in parent:
            cur = parent[cur]
        if cur not in unique:
            return None
        name, M = unique[cur]
        return name, np.linalg.inv(M) @ world(link) @ pose

    out = {}
    for link in root.findall("link"):
        name = link.get("name")
        for i, c in enumerate(link.findall("collision")):
            if c.find("geometry/mesh") is None:
                got = on_part(name, _origin(c))
                if got:
                    out[f"collision {got[0]} {i}"] = got[1]
        inertial = link.find("inertial")
        if inertial is not None:
            got = on_part(name, _origin(inertial))
            if got:
                M = np.eye(4)
                M[:3, 3] = got[1][:3, 3]     # the centre of mass is a point
                out[f"com {got[0]}"] = M
        if name not in mesh:
            got = on_part(name, np.eye(4))
            if got:
                out[f"frame {name}"] = got[1]
    sidecars = list(pkg.rglob("gazebo_sensors.yaml"))
    for side in sidecars:
        for entry in yaml.safe_load(side.read_text(encoding="utf-8")) or []:
            pose = [float(v) for v in entry.get("pose") or [0] * 6]
            got = on_part(str(entry["link"]),
                          _pose_matrix(pose[:3], pose[3:6]))
            if got:
                out[f"sensor {entry['name']}"] = got[1]
    return out


def _assert_same(before, after, removed=()):
    assert set(before) - set(removed) == set(after)
    for key in after:
        assert np.allclose(before[key], after[key], atol=ATOL), key


# ------------------------------------------------------------- packages
POSES = {
    "ports": [{"parent": "hook_1", "name": "tip",
               "xyz": [0.01, 0.002, 0.03], "rpy": [0.1, 0.2, 0.3]}],
    "inertial": {"hook_1": {"com": [0.02, 0.0, 0.04]}},
    "gazebo_sensors": [{"name": "touch", "type": "imu", "link": "hook_1",
                        "pose": [0.01, 0.0, 0.02, 0.3, 0.0, 0.1]}],
}


@pytest.fixture
def hook(tmp_path):
    pkg = tmp_path / "hook_robot"
    copy_example(EXAMPLE, pkg)
    _add(pkg, **POSES)
    _build(pkg)
    return pkg


@pytest.fixture(scope="module")
def built_rig(tmp_path_factory):
    pkg = rigmod._package(tmp_path_factory.mktemp("rig"), {})
    box = {"combine": "replace", "primitives": [{"name": "box_0", "type": "box",
                           "xyz": [0.01, 0.02, 0.0], "rpy": [0.0, 0.4, 0.0],
                           "size": [0.01, 0.02, 0.03]}]}
    # two copies: one object would be dumped as a YAML alias
    _add(pkg, collision={"base_1": box, "arm_1": copy.deepcopy(box)},
         ports=[{"parent": "base_1", "name": "plug", "xyz": [0.0, 0.02, 0.01],
                 "rpy": [0.0, 0.0, 0.5]}],
         inertial={"base_1": {"com": [0.01, 0.0, 0.02]}},
         gazebo_sensors=[{"name": "tilt", "type": "imu", "link": "base_1",
                          "pose": [0.0, 0.01, 0.0, 0.2, 0.0, 0.0]}])
    _build(pkg)
    return pkg


@pytest.fixture
def rig(built_rig, tmp_path):
    pkg = tmp_path / built_rig.name
    shutil.copytree(built_rig, pkg)
    return pkg


# ------------------------------------------------------- frames that move
def test_a_retyped_joint_keeps_the_poses_on_its_part(hook):
    """fixed -> revolute moves the hook's frame onto its axis; the
    collision, port, sensor and centre of mass stay where they were on the
    part, and going back gives the first values again."""
    first = _on_parts(hook)
    text = _yml(hook).read_text(encoding="utf-8")
    with _serve(hook) as base:
        reply = _ok(base, "/api/set_types", {"changes": [
            {"child": "hook_1", "type": "revolute"}]})
        assert reply.get("ok", True)
        moved = yaml.safe_load(_yml(hook).read_text(encoding="utf-8"))
        assert moved["ports"][0]["xyz"] != POSES["ports"][0]["xyz"]
        _assert_same(first, _on_parts(hook))
        _ok(base, "/api/set_types", {"changes": [
            {"child": "hook_1", "type": "fixed"}]})
    _assert_same(first, _on_parts(hook))
    back = yaml.safe_load(_yml(hook).read_text(encoding="utf-8"))
    was = yaml.safe_load(text)
    assert np.allclose(back["ports"][0]["xyz"], was["ports"][0]["xyz"],
                       atol=1e-6)
    assert np.allclose(back["inertial"]["hook_1"]["com"],
                       was["inertial"]["hook_1"]["com"], atol=1e-6)


@pytest.mark.parametrize("route, body", [
    ("/api/set_base", {"link": "arm_1"}),
    ("/api/set_types", {"changes": [{"child": "leg_1", "type": "fixed"}]}),
    ("/api/set_types", {"changes": [{"child": "arm_1", "type": "fixed"},
                                    {"child": "leg_1", "type": "fixed"}]}),
    ("/api/set_exclude", {"name": "plate_1"}),
])
def test_an_edit_keeps_the_poses_on_their_parts(rig, route, body):
    first = _on_parts(rig)
    assert any(k.startswith("sensor") for k in first)
    with _serve(rig) as base:
        _ok(base, route, body)
    gone = ("com plate.stl",) if body.get("name") == "plate_1" else ()
    _assert_same(first, _on_parts(rig), gone)


def test_an_edit_that_moves_no_frame_keeps_the_other_bytes(rig):
    """A range edit moves no frame: the poses keep their bytes."""
    text = _yml(rig).read_text(encoding="utf-8")
    poses = text[text.index("collision:"):]
    with _serve(rig) as base:
        _ok(base, "/api/set_limits", {"limits": [
            {"child": "arm_1", "lower": -0.3, "upper": 0.8}]})
    after = _yml(rig).read_text(encoding="utf-8")
    assert after[after.index("collision:"):] == poses


# --------------------------------------------- settings of a deleted link
def _variant(rig, link):
    cfg = yaml.safe_load(_yml(rig).read_text(encoding="utf-8"))
    cfg["variants"] = {"v": {"links": {link: {"joint": {
        "lower": -0.2, "upper": 0.3}}}}}
    write_lf(_yml(rig), yaml.safe_dump(cfg, sort_keys=False))
    _build(rig)


def _limit(pkg, child):
    import xml.etree.ElementTree as ET

    urdf = pkg / "urdf" / f"{pkg.name}_v.urdf"
    for j in ET.parse(urdf).getroot().findall("joint"):
        if j.find("child").get("link") == child:
            lim = j.find("limit")
            return float(lim.get("lower")), float(lim.get("upper"))
    return None


def test_a_deleted_link_keeps_its_variant_settings(rig):
    """Deleting a part keeps its variant's settings for it; the variant
    builds without them and says so, and they apply again once the part is
    back."""
    _variant(rig, "leg_1")
    assert _limit_after_build(rig) == (-0.2, 0.3)
    with _serve(rig) as base:
        _ok(base, "/api/set_exclude", {"name": "leg_1"})
        cfg = yaml.safe_load(_yml(rig).read_text(encoding="utf-8"))
        assert "leg_1" in cfg["variants"]["v"]["links"]
        log = _build(rig, variant="v")
        assert "settings for 'leg_1' not applied" in log
        assert _limit(rig, "leg_1") is None
        _ok(base, "/api/set_exclude", {"clear": True})
    assert _limit_after_build(rig) == (-0.2, 0.3)


def _limit_after_build(rig):
    _build(rig, variant="v")
    return _limit(rig, "leg_1")


def test_a_variant_link_name_that_never_existed_is_refused(rig):
    _variant(rig, "legg_1")
    with pytest.raises(VariantError, match="no link of this variant"):
        _build(rig, variant="v")


# ------------------------------------------------ one step for every route
# routes that save joints.yaml without edit_package, and why
NOT_EDITS = {
    # undo / redo write back a file as it was (commit.step_history): the
    # settings in it already were where that file put them
    "_post_undo": "puts back a snapshot",
    # switches graph.json to a saved configuration; joints.yaml is not
    # written
    "_post_configuration": "writes no joints.yaml",
    # wipes meshes/; joints.yaml is not written
    "_post_clear_mesh_cache": "writes no joints.yaml",
    # URDF-input mode only: no joints.yaml
    "_post_set_inertial": "writes no joints.yaml",
}
# the functions of sw2robot/editor that write files, and what they write
RAW_WRITERS = {"_commit_yaml", "_commit_and_build", "replace_text",
               "replace_bytes", "write_text", "write_bytes", "step_history"}
WRITES_ELSEWHERE = {
    ("urdf_mode.py", "_um_live_urdf"): "the URDF-input mode's live copy",
    ("webserver.py", "_switch_configuration"): "the snapshots index",
    ("routes_robot.py", "_post_undo"): "undo / redo",
    ("core.py", "save_state"): "the editor's state file",
    ("core.py", "export_ros_package"): "a ROS package of the editor's state",
    ("cli.py", "run"): "the editor's state file",
}


def test_every_route_that_saves_joints_yaml_passes_the_step():
    """Each POST_CHANGES handler saves through edit_package (directly or
    through a method of its own), which runs commit.follow_edit, or is on
    NOT_EDITS with the reason."""
    from sw2robot.editor.server import commit, edit_front

    assert "follow_edit" in _calls_of(commit.edit_package)
    for handler in sorted(set(webserver.POST_CHANGES.values())):
        if handler in NOT_EDITS:
            continue
        fn = getattr(webserver._Handler, handler)
        calls = _calls_of(fn)
        for name in list(calls):
            other = getattr(webserver._Handler, name or "", None)
            if callable(other) and name.startswith("_"):
                calls |= _calls_of(other)
        if "run_edit" in calls:
            # the edit front (server/edit_front.py) saves for the handler
            calls |= _calls_of(edit_front._run)
        assert "edit_package" in calls, handler


def _calls_of(fn):
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    return {(n.func.attr if isinstance(n.func, ast.Attribute)
             else getattr(n.func, "id", None))
            for n in ast.walk(tree) if isinstance(n, ast.Call)}


def test_no_editor_code_writes_a_file_outside_commit():
    """Only commit.py writes joints.yaml; every other writer in
    sw2robot/editor is on WRITES_ELSEWHERE with what it writes."""
    found = set()
    for path in (ROOT / "sw2robot" / "editor").rglob("*.py"):
        if path.name == "commit.py" and path.parent.name == "server":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for n in ast.walk(fn):
                if isinstance(n, ast.Call):
                    f = n.func
                    name = f.attr if isinstance(f, ast.Attribute) else \
                        getattr(f, "id", None)
                    if name in RAW_WRITERS:
                        found.add((path.name, fn.name))
    assert found <= set(WRITES_ELSEWHERE), found - set(WRITES_ELSEWHERE)


def test_a_rejected_follow_up_changes_nothing(rig, monkeypatch):
    """A follow-up that fails refuses the edit; joints.yaml is kept."""
    from sw2robot.editor.server import variant_edits

    def broken(*a, **k):
        raise ValueError("cannot place")

    text = _yml(rig).read_bytes()
    monkeypatch.setattr(variant_edits, "_move_link_frame_settings", broken)
    with _serve(rig) as base:
        code, reply = _post(base, "/api/set_types", {"changes": [
            {"child": "leg_1", "type": "fixed"}]})
    assert code == 409, reply
    assert "cannot place" in str(reply)
    assert _yml(rig).read_bytes() == text
