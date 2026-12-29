"""URDF-input mode on a plain URDF whose folder cannot be written (an
installed ROS package): range and physics edits are applied to the
in-memory overlay like the others, without writing a file beside the URDF,
and the user is told once that the edits cannot be kept there.

The package is a tiny plain URDF (base -> arm -> plate) made here.  The
read-only folder is stood in for by making every write the editor does
there fail, so the test runs the same as root and on Windows.
"""

import json
import threading
import urllib.error
import urllib.request

import pytest

URDF = """<?xml version="1.0"?>
<robot name="toy">
  <link name="base"/>
  <link name="arm"/>
  <link name="plate"/>
  <joint name="base_arm" type="revolute">
    <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
    <limit lower="-1.0" upper="1.0" effort="1" velocity="1"/>
  </joint>
  <joint name="arm_plate" type="fixed">
    <parent link="arm"/><child link="plate"/>
  </joint>
</robot>
"""


def _free_port():
    import socket
    s = socket.socket()
    s.bind(("", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _post(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _get_text(base, path):
    with urllib.request.urlopen(base + path) as r:
        return r.read().decode("utf-8")


@pytest.fixture
def read_only(tmp_path, monkeypatch):
    from sw2robot.editor import core, webserver
    from sw2robot.editor.server import urdf_mode

    pkg = tmp_path / "toy"
    (pkg / "urdf").mkdir(parents=True)
    (pkg / "urdf" / "toy.urdf").write_text(URDF, encoding="utf-8",
                                           newline="\n")
    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    def denied(path, *a, **k):
        raise PermissionError(13, "Permission denied", str(path))
    try:
        _get_text(base, f"/api/open?path={pkg}")
        assert webserver._um["state"] is not None     # URDF mode engaged
        monkeypatch.setattr(urdf_mode, "replace_text", denied)
        monkeypatch.setattr(core, "save_state", denied)
        before = sorted(p.name for p in pkg.rglob("*"))
        yield base, pkg, before
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um_close()


def test_range_and_physics_edits_apply(read_only):
    base, pkg, before = read_only
    code, r = _post(base, "/api/set_limits", {"limits": [
        {"child": "arm", "lower": -0.5, "upper": 0.7}]})
    assert code == 200, r
    assert r["applied"] == ["arm"]
    code, r2 = _post(base, "/api/set_physics", {"physics": [
        {"child": "arm", "effort": 3}]})
    assert code == 200, r2
    assert r2["applied"] == ["arm"]
    from sw2robot.editor.server.urdf_mode import _um, _um_served_joints
    lim = _um_served_joints(_um["state"])["base_arm"].find("limit")
    assert (float(lim.get("lower")), float(lim.get("upper")),
            float(lim.get("effort"))) == (-0.5, 0.7, 3.0)
    # nothing was written beside the URDF
    assert sorted(p.name for p in pkg.rglob("*")) == before


def test_range_on_fixed_joint_is_still_refused(read_only):
    base, _, _ = read_only
    code, r = _post(base, "/api/set_limits", {"limits": [
        {"child": "plate", "lower": 0, "upper": 1}]})
    assert code == 409, r
    assert "fixed" in r["error"]


def test_user_told_once_edits_cannot_be_kept(read_only):
    base, _, _ = read_only
    _, r = _post(base, "/api/set_limits", {"limits": [
        {"child": "arm", "lower": -0.5, "upper": 0.7}]})
    assert len(r.get("notes", [])) == 1
    assert "cannot be kept" in r["notes"][0]
    assert "toy.sw2robot.json" in r["notes"][0]
    _, r = _post(base, "/api/set_color", {"link": "arm", "color": "#ff0000"})
    assert "notes" not in r
