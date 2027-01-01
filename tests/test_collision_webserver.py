"""The editor's collision endpoints on the fingertip example: read the
``collision:`` config, set a link's entry (validated, undoable, rebuilt, rolled
back when the build refuses it) and fit primitives to a link's mesh."""
import json
import os
import shutil
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

import pytest
import yaml

EXAMPLE = os.path.join("examples", "fingertip")
BACK = "fingertip_back_1"
BASE = "screwlock_male_hard_jointbase_v4_1"     # the root: URDF base_link
ARC = {"name": "arc_0", "type": "cylinder", "xyz": [0, 0.01, 0],
       "rpy": [0, 0, 0], "radius": 0.005, "length": 0.02}


def _free_port():
    import socket
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _get(base, path):
    with urllib.request.urlopen(base + path) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(base, path, body=None):
    req = urllib.request.Request(
        base + path, data=json.dumps(body or {}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


@pytest.fixture
def server(tmp_path):
    from sw2robot.editor import webserver
    from sw2robot.exporter.export import build

    if not os.path.isdir(EXAMPLE):
        pytest.skip("fingertip example not present")
    pkg = tmp_path / "fingertip"
    shutil.copytree(EXAMPLE, pkg)
    build(str(pkg), config_path=str(pkg / "fingertip.joints.yaml"))
    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        assert _get(base, f"/api/open?path={pkg}")["mode"] == "cad"
        yield base, pkg
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None
        webserver._history.pop(str(pkg), None)


def _config(pkg):
    return yaml.safe_load((pkg / "fingertip.joints.yaml").read_text()) or {}


def _urdf_link(pkg, name):
    root = ET.parse(pkg / "urdf" / "fingertip.urdf").getroot()
    return next(link for link in root.findall("link")
                if link.get("name") == name)


def test_set_read_and_undo_a_primitive(server):
    base, pkg = server
    assert _get(base, "/api/collision_config")["links"] == {}
    status, r = _post(base, "/api/set_collision",
                      {"link": BACK, "entry": {"primitives": [ARC]}})
    assert status == 200 and r["changed"] and r["key"] == BACK
    assert _config(pkg)["collision"][BACK]["primitives"][0]["radius"] == 0.005
    # the URDF on disk was rebuilt with it
    col = _urdf_link(pkg, BACK).find("collision")
    assert col.get("name") == "arc_0"
    assert col.find("geometry/cylinder").get("length") == "0.02"
    # the panel reads it back under the URDF link name
    links = _get(base, "/api/collision_config")["links"]
    assert links[BACK]["entry"]["combine"] == "replace"
    # flow-style vectors keep the block readable
    assert "xyz: [0.0, 0.01, 0.0]" in (pkg / "fingertip.joints.yaml").read_text()

    status, _r = _post(base, "/api/undo")
    assert status == 200
    assert "collision" not in _config(pkg)
    assert _urdf_link(pkg, BACK).find("collision/geometry/mesh") is not None


def test_the_root_link_maps_to_its_component(server):
    base, pkg = server
    status, r = _post(base, "/api/set_collision",
                      {"link": "base_link", "entry": {"mode": "hull"}})
    assert status == 200 and r["key"] == BASE
    assert _config(pkg)["collision"] == {BASE: {"mode": "hull"}}
    assert "base_link" in _get(base, "/api/collision_config")["links"]
    # clearing it drops the whole block
    status, _r = _post(base, "/api/set_collision",
                       {"link": "base_link", "entry": None})
    assert status == 200 and "collision" not in _config(pkg)


def test_bad_entries_change_nothing(server):
    base, pkg = server
    before = (pkg / "fingertip.joints.yaml").read_text()
    status, r = _post(base, "/api/set_collision",
                      {"link": BACK, "entry": {"mode": "convex"}})
    assert status == 400 and "mode must be one of" in r["error"]
    # valid, but the build refuses it: rolled back, no undo step left
    status, r = _post(base, "/api/set_collision", {
        "link": BACK, "entry": {"mode": "file", "file": "meshes/nope.stl"}})
    assert status == 400 and "nope.stl" in r["error"]
    assert (pkg / "fingertip.joints.yaml").read_text() == before
    assert _get(base, "/api/history")["undo"] == []


def test_fit_returns_editable_primitives(server):
    base, _pkg = server
    status, r = _post(base, "/api/collision/fit", {
        "link": BACK, "method": "spheres", "count": 8, "taken": ["fit_sphere_0"]})
    assert status == 200, r
    prims = r["primitives"]
    assert 1 <= len(prims) <= 8
    assert prims[0]["name"] == "fit_sphere_1"
    assert r["report"]["uncovered"] < 1e-3
    # they are valid config primitives as returned
    status, saved = _post(base, "/api/set_collision",
                          {"link": BACK, "entry": {"primitives": prims}})
    assert status == 200 and len(saved["entry"]["primitives"]) == len(prims)

    status, r = _post(base, "/api/collision/fit",
                      {"link": BACK, "method": "cones"})
    assert status == 400 and "method" in r["error"]


def _set_state(monkeypatch, state, **new):
    """Set ``new`` in a job's state and put all of it back after the test: the
    server's modules share the one dict, so it is changed in place."""
    for k, v in dict(state, **new).items():
        monkeypatch.setitem(state, k, v)


def test_frame_edit_rejects_late_preview_parts(server, monkeypatch):
    """An already running decomposition may finish after the edit."""
    from sw2robot.editor import webserver as web
    from sw2robot.exporter import ros_collision

    base, pkg = server

    def generate(*args, progress, should_cancel, **kwargs):
        progress(1, 2, BACK, "first.glb")
        assert _post(base, "/api/set_root_pose", {"xyz": [0.01, 0, 0]})[0] == 200
        progress(2, 2, "base_link", "late.glb")

    monkeypatch.setattr(ros_collision, "collision_preview_glbs", generate)
    _set_state(monkeypatch, web._coll_preview_job,
               running=True, parts={}, inflight=[])
    web._run_coll_preview_job(str(pkg), "fingertip", "urdf/fingertip.urdf", "balanced")
    status = _get(base, "/api/collision/preview/status")
    assert not status["error"]
    assert not status["parts"]
    assert status["cancelled"]


def test_invalidated_glbs_are_not_used_by_self_collision(server, monkeypatch):
    from types import SimpleNamespace

    from skrobot.models import urdf

    from sw2robot.editor import autoinit
    from sw2robot.editor import webserver as web

    base, pkg = server
    _set_state(monkeypatch, web._coll, key="preview")
    _set_state(monkeypatch, web._coll_preview_job,
               parts={BACK: "/pkg/back.glb"})
    assert _post(base, "/api/set_root_pose", {"xyz": [0.01, 0, 0]})[0] == 200
    requested = []
    monkeypatch.setattr(urdf, "RobotModelFromURDF", lambda **kw: SimpleNamespace(joint_list=[]))
    monkeypatch.setattr(autoinit, "link_meshes", lambda robot: {BACK: object()})
    monkeypatch.setattr(autoinit, "load_collision_parts",
                        lambda path, names: requested.extend(names) or {})
    monkeypatch.setattr(autoinit, "SelfCollision",
                        lambda *a, **kw: SimpleNamespace(baseline=[]))
    web._coll["key"] = "new"
    web._build_collision(str(pkg / "urdf/fingertip.urdf"), "new", str(pkg))
    assert web._coll["ctx"] is not None
    assert not requested
