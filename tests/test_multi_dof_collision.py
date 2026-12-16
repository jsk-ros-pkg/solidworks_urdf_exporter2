"""Live collision preview of planar and floating joints.

The editor sends a planar joint's ``[u, v, theta]`` and a floating joint's
``[x, y, z, rx, ry, rz]``; the server poses scikit-robot's PlanarJoint /
FloatingJoint with them.  A scikit-robot that loads both types as fixed joints
cannot, and the server then answers with ``unsupported_joints`` instead.

The package is a plain URDF of boxes: a slider on a planar joint whose normal
is the joint frame's x (not z), a free body on a floating joint, and a post
for each that only the right coordinate reaches.
"""

import json
import math
import threading
import time
import urllib.request

import numpy as np
import pytest

NEEDS_SKROBOT = (
    "needs a scikit-robot that loads URDF planar and floating joints as "
    "PlanarJoint / FloatingJoint (iory/scikit-robot#1031)")

SIZE = 0.02
TILT = 0.3                    # the planar joint's origin roll (rad)
SLIDER_ORIGIN = np.array([0.0, 0.1, 0.0])
FREE_ORIGIN = np.array([0.0, -0.1, 0.0])
REACH = 0.08                  # how far a coordinate moves a body onto its post


def _rot(axis, angle):
    """Rotation matrix about a unit axis (Rodrigues)."""
    k = np.asarray(axis, dtype=float)
    k = k / np.linalg.norm(k)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def _box(name):
    geom = f'<geometry><box size="{SIZE} {SIZE} {SIZE}"/></geometry>'
    return (f'<link name="{name}"><visual>{geom}</visual>'
            f'<collision>{geom}</collision></link>')


def _post_xyz(origin, rot, offset):
    return origin + rot @ np.asarray(offset, dtype=float)


# planar normal x in the joint frame: scikit-robot's in-plane axes are
# u = -z, v = y (x, y turned by the shortest rotation taking z onto x)
PLANAR_U = np.array([0.0, 0.0, -1.0])
PLANAR_V = np.array([0.0, 1.0, 0.0])
SLIDER_POST = _post_xyz(SLIDER_ORIGIN, _rot([1, 0, 0], TILT), REACH * PLANAR_U)
FREE_POST = _post_xyz(FREE_ORIGIN, np.eye(3), [REACH, 0, 0])


def _urdf():
    def fixed(name, xyz):
        return (f'<joint name="{name}" type="fixed">'
                f'<origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}"/>'
                f'<parent link="base"/><child link="{name[6:]}"/></joint>')

    return (
        '<robot name="boxes">'
        + _box("base") + _box("slider") + _box("free")
        + _box("slider_post") + _box("free_post")
        + fixed("base__slider_post", SLIDER_POST)
        + fixed("base__free_post", FREE_POST)
        + '<joint name="slide" type="planar">'
        f'<origin xyz="0 {SLIDER_ORIGIN[1]} 0" rpy="{TILT} 0 0"/>'
        '<parent link="base"/><child link="slider"/>'
        '<axis xyz="1 0 0"/></joint>'
        '<joint name="float" type="floating">'
        f'<origin xyz="0 {FREE_ORIGIN[1]} 0"/>'
        '<parent link="base"/><child link="free"/></joint>'
        '</robot>')


def _free_port():
    import socket
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _get_json(base, path):
    with urllib.request.urlopen(base + path) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read().decode("utf-8"))


@pytest.fixture
def server(tmp_path):
    from sw2robot.editor import webserver

    pkg = tmp_path / "boxes"
    (pkg / "urdf").mkdir(parents=True)
    (pkg / "urdf" / "boxes.urdf").write_text(_urdf(), encoding="utf-8")
    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    t = threading.Thread(target=httpd.serve_forever,
                         kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        assert _get_json(base, f"/api/open?path={pkg}").get("name") == "boxes"
        yield base
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


def _supported():
    from sw2robot.editor.webserver import _skrobot_multi_dof_types
    return _skrobot_multi_dof_types() == {"planar", "floating"}


def _ready(base):
    deadline = time.monotonic() + 60
    while True:
        r = _get_json(base, "/api/collision/init")
        if r["ready"]:
            return r
        assert not r["error"] and not r["unsupported_joints"], r
        assert time.monotonic() < deadline, r
        time.sleep(0.05)


def _query(base, angles, links=()):
    return _post(base, "/api/collision",
                 {"angles": angles, "link_poses": list(links)})


def test_unsupported_scikit_robot_reports_the_joints(server):
    if _supported():
        pytest.skip("the installed scikit-robot moves planar and floating "
                    "joints; the unsupported answer is for one that does not")
    init = _get_json(server, "/api/collision/init")
    assert init["ready"] is False and init["building"] is False
    assert init["unsupported_joints"] == ["float", "slide"]
    assert _query(server, {"slide": [REACH, 0, 0]}) == {
        "ready": False, "unsupported_joints": ["float", "slide"]}


def test_moving_planar_and_floating_joints_makes_new_contacts(server):
    if not _supported():
        pytest.skip(NEEDS_SKROBOT)
    _ready(server)
    rest = _query(server, {})
    assert rest["ready"] and rest["pairs"] == [], rest
    # u carries the slider onto its post; v moves it across, not onto it
    assert _query(server, {"slide": [REACH, 0, 0]})["pairs"] == [
        ["slider", "slider_post"]]
    assert _query(server, {"slide": [0, REACH, 0]})["pairs"] == []
    # x carries the free body onto its post; z does not
    assert _query(server, {"float": [REACH, 0, 0, 0, 0, 0]})["pairs"] == [
        ["free", "free_post"]]
    assert _query(server, {"float": [0, 0, REACH, 0, 0, 0]})["pairs"] == []


def test_collision_pose_follows_the_shared_coordinate_conventions(server):
    """The posed links come back in the root link's frame; they must be where
    the viewer puts them (three-setup.js): planar u, v along x, y turned by
    the shortest rotation taking z onto the normal, theta about the normal;
    floating xyz, then turns about the moved x, y, z axes."""
    if not _supported():
        pytest.skip(NEEDS_SKROBOT)
    _ready(server)
    planar = [0.01, -0.02, 0.4]
    floating = [0.01, 0.02, 0.03, 0.2, -0.3, 0.4]
    r = _query(server, {"slide": planar, "float": floating},
               links=("slider", "free"))
    slider = np.array(r["link_poses"]["slider"])
    free = np.array(r["link_poses"]["free"])

    tilt = _rot([1, 0, 0], TILT)
    want_slider = SLIDER_ORIGIN + tilt @ (planar[0] * PLANAR_U
                                          + planar[1] * PLANAR_V)
    assert slider[:3, 3] == pytest.approx(want_slider, abs=1e-9)
    assert slider[:3, :3] == pytest.approx(
        tilt @ _rot([1, 0, 0], planar[2]), abs=1e-9)

    assert free[:3, 3] == pytest.approx(FREE_ORIGIN + floating[:3], abs=1e-9)
    rx, ry, rz = floating[3:]
    assert free[:3, :3] == pytest.approx(
        _rot([1, 0, 0], rx) @ _rot([0, 1, 0], ry) @ _rot([0, 0, 1], rz),
        abs=1e-9)
