"""The web editor's joints.yaml writers keep ``up_axis`` (issue #429).

Re-rooting (/api/set_base) and click-to-align (/api/set_root_pose) rewrite the
root keys of joints.yaml and rebuild.  ``up_axis`` must survive both, and the
rebuilt URDF must still come out with the CAD up (SolidWorks +Y) on +Z
when it says ``z``.

Drives a real in-process HTTP server against a synthetic CAD package."""
import json
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

LID_SW = (0.3, 0.5, 0.2)


def _xlate(x=0.0, y=0.0, z=0.0):
    m = np.eye(4)
    m[:3, 3] = [x, y, z]
    return list(m.flatten())


def _free_port():
    import socket
    s = socket.socket()
    s.bind(("", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _get(base, path):
    with urllib.request.urlopen(base + path) as r:
        return r.read().decode("utf-8")


def _get_json(base, path):
    return json.loads(_get(base, path))


def _post(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _start(pkg, cfg_text):
    from sw2robot.editor import webserver
    from sw2robot.exporter.export import build
    from sw2robot.exporter.state import ComponentState, GraphState

    GraphState(
        robot_name="demo", source_assembly="x.SLDASM",
        components=[
            ComponentState(name="base", link_name="base", world=_xlate(),
                           fixed=True, sw_mass=1.0, sw_com=[0, 0, 0],
                           sw_inertia=[1, 0, 0, 1, 0, 1]),
            ComponentState(name="lid", link_name="lid", world=_xlate(*LID_SW),
                           sw_mass=0.2, sw_com=[0, 0, 0],
                           sw_inertia=[1, 0, 0, 1, 0, 1]),
        ]).save(str(pkg / "graph.json"))
    cfg = pkg / "demo.joints.yaml"
    cfg.write_text(cfg_text, encoding="utf-8")
    build(str(pkg), config_path=str(cfg), check_geometry=False)

    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    assert _get_json(base, f"/api/open?path={pkg}")["mode"] == "cad"
    return httpd, base


@pytest.fixture
def editor(tmp_path):
    from sw2robot.editor import webserver
    started = []

    def start(cfg_text):
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        httpd, base = _start(pkg, cfg_text)
        started.append(httpd)
        return base, pkg

    try:
        yield start
    finally:
        for httpd in started:
            httpd.shutdown()
            httpd.server_close()
        webserver._um["state"] = None


CFG = ("base: base\n"
       "up_axis: {up}\n"
       "joints:\n"
       "  - parent: base\n"
       "    child: lid\n"
       "    type: fixed\n")


def _cfg(pkg):
    return yaml.safe_load((pkg / "demo.joints.yaml").read_text("utf-8")) or {}


def _served_joint(base, child):
    urdf = ET.fromstring(_get(base, _get_json(base, "/api/info")["urdf"]))
    joint = next(j for j in urdf.findall("joint")
                 if j.find("child").get("link") == child)
    o = joint.find("origin")
    return ([float(v) for v in o.get("xyz").split()],
            [float(v) for v in o.get("rpy").split()])


def _pose(xyz, rpy):
    from skrobot.coordinates.math import rpy2homogeneous
    m = np.array(rpy2homogeneous(*rpy), float)
    m[:3, 3] = xyz
    return m


def test_set_root_pose_keeps_up_axis(editor):
    base, pkg = editor(CFG.format(up="z"))
    code, r = _post(base, "/api/set_root_pose",
                    {"rpy": [0.0, 0.0, np.pi / 2]})
    assert code == 200, r
    cfg = _cfg(pkg)
    assert cfg["up_axis"] == "z"
    np.testing.assert_allclose(cfg["root_rpy"], [0, 0, np.pi / 2], atol=1e-5)
    # Z-up first (lid at (0.3, -0.2, 0.5)), then yaw +90 about that +Z
    xyz, _rpy = _served_joint(base, "lid")
    np.testing.assert_allclose(xyz, [-0.2, -0.3, 0.5], atol=1e-5)


def test_set_root_pose_absolute_keeps_up_axis_y(editor):
    base, pkg = editor(CFG.format(up="y"))
    code, r = _post(base, "/api/set_root_pose",
                    {"absolute": {"rpy": [0, 0, 0], "xyz": [0, 0, 0.1]}})
    assert code == 200, r
    cfg = _cfg(pkg)
    assert cfg["up_axis"] == "y"
    xyz, _rpy = _served_joint(base, "lid")
    np.testing.assert_allclose(xyz, [0.3, 0.5, 0.1], atol=1e-5)


def test_set_base_keeps_up_axis_and_the_new_root_comes_out_z_up(editor):
    base, pkg = editor(CFG.format(up="z")
                       + "root_rpy: [0, 0, 1.5707963]\n")
    code, r = _post(base, "/api/set_base", {"link": "lid"})
    assert code == 200, r
    cfg = _cfg(pkg)
    assert cfg["base"] == "lid"
    assert cfg["up_axis"] == "z"
    # root_rpy was authored against the old base and is dropped
    assert "root_rpy" not in cfg
    # the old base now hangs under the lid; seen from the lid's Z-up root it
    # sits 0.5 m DOWN (SolidWorks -Y), i.e. on -Z
    xyz, rpy = _served_joint(base, "base")
    np.testing.assert_allclose(_pose(xyz, rpy)[:3, 3], [-0.3, 0.2, -0.5],
                               atol=1e-5)
