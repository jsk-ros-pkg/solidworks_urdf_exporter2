"""A joint edit answers the same for a package with CAD and for a plain URDF.

Whether an edit applies to a joint is decided by the joint's type in the URDF
the editor serves (the edits made so far included), once, before the way of
saving is chosen.  Each case turns the ``arm`` joint of a small assembly into
one type in both kinds of package, sends the same edit to both and compares
the HTTP status and the joint in the served URDF.
"""
import contextlib
import io
import json
import shutil
import socket
import threading
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from unittest import mock

import pytest
from test_config_invariants import _get, _post
from test_editor_name_invariants_generated import _hinge, _part

from sw2robot.exporter.joint_types import URDF_JOINT_TYPES, takes_axis
from sw2robot.exporter.state import SCHEMA_VERSION

ROBOT = "bot"
ARM = "arm_1"           # the child link of the joint every case edits
PIN = (0.02, 0.0, 0.0)


def _graph():
    return {"schema_version": SCHEMA_VERSION, "robot_name": ROBOT,
            "source_assembly": f"{ROBOT}.SLDASM",
            "components": [_part("base-1", fixed=True), _part("arm-1", PIN),
                           _part("plate-1", (0.05, 0.0, 0.0))],
            "edges": [_hinge("base-1", "arm-1", PIN),
                      _hinge("base-1", "plate-1", (0.05, 0.0, 0.0))],
            "ground": ["base-1"], "subassemblies": {}, "deep_worlds": {},
            "hidden": [], "limit_joints": [], "joints": [],
            "coordinate_systems": [], "reference_axes": []}


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    from sw2robot.exporter.export import build

    root = tmp_path_factory.mktemp("parity")
    cad = root / "cad"
    (cad / "meshes").mkdir(parents=True)
    (cad / "graph.json").write_text(json.dumps(_graph()), encoding="utf-8")
    for stem in ("base", "arm", "plate"):
        (cad / "meshes" / f"{stem}.stl").touch()
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(cad), check_geometry=False)
    plain = root / "plain"
    (plain / "urdf").mkdir(parents=True)
    shutil.copytree(cad / "meshes", plain / "meshes")
    shutil.copy2(cad / "urdf" / f"{ROBOT}.urdf", plain / "urdf" / f"{ROBOT}.urdf")
    return root


@contextlib.contextmanager
def _serving(pkg):
    """The editor serving ``pkg``; yields its base URL."""
    from sw2robot.editor import webserver

    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    httpd, port = webserver._bind_free_port(webserver._Handler, port)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with mock.patch.object(webserver, "_preconvert_meshes",
                               lambda _pkg: None):
            _get(base, f"/api/open?path={urllib.parse.quote(str(pkg))}")
            yield base
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


def _served_joint(base, child):
    """The ``<joint>`` of the served URDF whose child is ``child``."""
    url = _get(base, "/api/info")["urdf"]
    with urllib.request.urlopen(base + url) as r:
        root = ET.fromstring(r.read())
    return next(j for j in root.iter("joint")
                if j.find("child").get("link") == child)


def _canon(joint):
    """The joint as a tree of tags and attributes, numbers rounded (the two
    builds may print a float differently).  An ``<axis>`` on a joint whose
    type has none is left out: the build of a CAD package writes one on a
    fixed joint and nothing reads it."""
    if not takes_axis(joint.get("type")):
        for ax in joint.findall("axis"):
            joint.remove(ax)

    def walk(el):
        attrs = {}
        for k, v in sorted(el.attrib.items()):
            try:
                attrs[k] = " ".join(f"{float(x):.6g}" for x in v.split())
            except ValueError:
                attrs[k] = v
        return (el.tag, attrs, sorted(walk(c) for c in el))
    return walk(joint)


def _edits(base):
    """The edits each case sends, given the served joints (names)."""
    name = _served_joint(base, ARM).get("name")
    plate = _served_joint(base, "plate_1").get("name")
    return {
        "physics": ("/api/set_physics", {"physics": [
            {"child": ARM, "name": name, "damping": 0.5, "friction": 0.25,
             "effort": 3.0, "velocity": 1.5}]}),
        "limits": ("/api/set_limits", {"limits": [
            {"child": ARM, "lower": -0.4, "upper": 0.6}]}),
        "axis": ("/api/set_axis", {"joints": [name]}),
        "mimic": ("/api/set_mimic", {"changes": [
            {"child": ARM, "master": plate, "multiplier": 2.0,
             "offset": 0.1}]}),
    }


def _run(pkg, jtype, edit):
    with _serving(pkg) as base:
        # the plate turns too, so that it can lead a mimic
        for child, t in ((ARM, jtype), ("plate_1", "revolute")):
            code, reply = _post(base, "/api/set_types", {"changes": [
                {"child": child, "name": _served_joint(base, child).get("name"),
                 "type": t}]})
            assert code == 200 and reply["applied"], reply
        path, body = _edits(base)[edit]
        code, reply = _post(base, path, body)
        return code, reply, _canon(_served_joint(base, ARM))


@pytest.mark.parametrize("edit", ["physics", "limits", "axis", "mimic"])
@pytest.mark.parametrize("jtype", URDF_JOINT_TYPES)
def test_same_answer_with_and_without_cad(template, tmp_path, jtype, edit):
    got = {}
    for kind in ("cad", "plain"):
        pkg = tmp_path / kind
        shutil.copytree(template / kind, pkg)
        got[kind] = _run(pkg, jtype, edit)
    assert got["cad"][0] == got["plain"][0], got
    assert got["cad"][2] == got["plain"][2], got


@pytest.mark.parametrize("kind", ["cad", "plain"])
@pytest.mark.parametrize("path, body", [
    ("/api/set_physics", {"physics": [{"child": ARM, "damping": 0.5}]}),
    ("/api/set_limits", {"limits": [{"child": ARM, "lower": -0.4,
                                     "upper": 0.6}]}),
])
def test_refused_edit_changes_nothing(template, tmp_path, kind, path, body):
    """An edit refused for the joint's type saves nothing, adds no undo
    step and keeps the redo steps."""
    pkg = tmp_path / kind
    shutil.copytree(template / kind, pkg)
    with _serving(pkg) as base:
        for child, t in ((ARM, "fixed"), ("plate_1", "revolute")):
            code, _ = _post(base, "/api/set_types", {"changes": [
                {"child": child, "name": _served_joint(base, child).get("name"),
                 "type": t}]})
            assert code == 200
        code, _ = _post(base, "/api/set_physics", {"physics": [
            {"child": "plate_1", "damping": 0.2}]})
        assert code == 200
        code, _ = _post(base, "/api/undo", {})
        assert code == 200
        history = _get(base, "/api/history")
        assert history["redo"]
        before = _canon(_served_joint(base, ARM))
        code, reply = _post(base, path, body)
        assert code == 409, reply
        assert "is fixed" in reply["error"], reply
        assert _get(base, "/api/history") == history
        assert _canon(_served_joint(base, ARM)) == before
