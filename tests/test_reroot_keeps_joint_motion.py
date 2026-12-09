"""Make root keeps the motion of each joint it turns around (issue #460).

``/api/set_base`` swaps ``parent:`` and ``child:`` of every joints.yaml row
between the old and the new root.  The joint value then moves the old parent
relative to the old child; with the axis direction kept by the build, the
row's range (and mimic) must be converted, or the same range bends the other
way.  Drives a real in-process HTTP server on the checked-in example."""
import json
import shutil
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "quadruped"
LOWER, UPPER = -0.29671, 2.00713
# a follower of the knee, so its mimic is re-signed with the knee's range
FOLLOWER = ("    mimic:\n"
            "      joint: thigh_1__shin_1\n"
            "      multiplier: 0.5\n"
            "      offset: 0.1\n")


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


@pytest.fixture
def editor(tmp_path):
    from sw2robot.editor import webserver
    from sw2robot.exporter.export import build

    pkg = tmp_path / "quadruped"
    (pkg / "meshes").mkdir(parents=True)
    shutil.copy(EXAMPLE / "graph.json", pkg / "graph.json")
    for mesh in (EXAMPLE / "meshes").glob("*.3dxml"):
        shutil.copy(mesh, pkg / "meshes" / mesh.name)
    txt = (EXAMPLE / "quadruped.joints.yaml").read_text(encoding="utf-8")
    knee = ("    child:  shin_1\n    type:   revolute\n"
            "    lower: -2.5\n    upper: 2.5\n")
    assert knee in txt
    txt = txt.replace(knee, knee.replace("-2.5", str(LOWER))
                      .replace("2.5\n", f"{UPPER}\n"))
    rear = ("    child:  shin_3\n    type:   revolute\n"
            "    lower: -2.5\n    upper: 2.5\n")
    assert rear in txt
    txt = txt.replace(rear, rear + FOLLOWER)
    yml = pkg / "quadruped.joints.yaml"
    yml.write_text(txt, encoding="utf-8")
    build(str(pkg), config_path=str(yml), check_geometry=False)

    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/open?path={pkg}") as r:
            assert json.loads(r.read())["mode"] == "cad"
        yield base, pkg
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


def _pose(origin):
    from skrobot.coordinates.math import rpy2homogeneous
    m = np.array(rpy2homogeneous(*[float(v) for v in
                                   origin.get("rpy", "0 0 0").split()]),
                 float)
    m[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
    return m


def _motion(joint, q):
    """The joint's child frame in its parent frame at value ``q``."""
    from skrobot.coordinates.math import rotation_matrix
    axis = np.array([float(v) for v in joint.find("axis").get("xyz").split()])
    m = np.eye(4)
    if joint.get("type") == "prismatic":
        m[:3, 3] = axis * q
    else:
        m[:3, :3] = rotation_matrix(q, axis)
    return _pose(joint.find("origin")) @ m


def _knee(pkg, thigh, shin):
    """``(joint, shin-part-in-thigh-part pose at q)`` of the knee, from the
    built URDF, through the parts' visual origins so link frames that move
    with the tree do not matter."""
    root = ET.parse(pkg / "urdf" / "quadruped.urdf").getroot()
    joint = next(j for j in root.findall("joint")
                 if {j.find("parent").get("link"),
                     j.find("child").get("link")} == {thigh, shin})
    visual = {link.get("name"): _pose(link.find("visual/origin"))
              for link in root.findall("link")
              if link.find("visual/origin") is not None}

    def rel(q):
        if joint.find("child").get("link") == shin:
            t_thigh, t_shin = np.eye(4), _motion(joint, q)
        else:
            t_thigh, t_shin = _motion(joint, q), np.eye(4)
        return (np.linalg.inv(t_thigh @ visual[thigh])
                @ t_shin @ visual[shin])
    return joint, rel


def _row(cfg, child):
    return next(j for j in cfg["joints"] if j["child"] == child)


def test_make_root_keeps_the_knee_motion_and_its_follower(editor):
    base, pkg = editor
    yml = pkg / "quadruped.joints.yaml"
    original = yml.read_text(encoding="utf-8")
    thigh, shin = "front_left_thigh", "front_left_shin"
    before, rel_before = _knee(pkg, thigh, shin)
    assert before.find("child").get("link") == shin

    code, r = _post(base, "/api/set_base", {"link": shin})
    assert code == 200, r
    # both rows on the path keep their mate axis, so both turn around
    assert r["ranges_reversed"] == ["front_left_knee", "front_left_hip"]
    cfg = yaml.safe_load(yml.read_text(encoding="utf-8"))
    row = _row(cfg, "thigh_1")
    assert row["parent"] == "shin_1"
    assert (row["lower"], row["upper"]) == (-UPPER, -LOWER)
    # the joint keeps its id (pinned with `name:`), so the follower's master
    # still names it and only the sign of the coupling changes
    assert row["name"] == "thigh_1__shin_1"
    mimic = _row(cfg, "shin_3")["mimic"]
    assert (mimic["joint"], mimic["multiplier"], mimic["offset"]) == (
        "thigh_1__shin_1", -0.5, 0.1)

    # the URDF: the knee's range reaches the same shin poses relative to the
    # thigh as before -- the joint value now runs the other way, so the old
    # lower is the new upper (the root link is named base_link)
    after, rel_after = _knee(pkg, thigh, "base_link")
    assert after.find("child").get("link") == thigh
    # and keeps its `joint_names:` name
    assert after.get("name") == before.get("name") == "front_left_knee"
    lim_b, lim_a = before.find("limit"), after.find("limit")
    for key_b, key_a in (("lower", "upper"), ("upper", "lower")):
        np.testing.assert_allclose(rel_after(float(lim_a.get(key_a))),
                                   rel_before(float(lim_b.get(key_b))),
                                   atol=1e-6)
    for q in np.linspace(LOWER, UPPER, 5):
        np.testing.assert_allclose(rel_after(-q), rel_before(q), atol=1e-6)

    # re-rooting back restores the rows as written
    code, r = _post(base, "/api/set_base", {"link": "body_1"})
    assert code == 200, r
    back = yaml.safe_load(yml.read_text(encoding="utf-8"))
    want = yaml.safe_load(original)
    assert _row(back, "shin_1") == _row(want, "shin_1")
    assert _row(back, "shin_3") == _row(want, "shin_3")
    # the pins are gone again: every row is back as written
    assert back["joints"] == want["joints"]
