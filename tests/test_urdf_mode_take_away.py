"""URDF-input mode: a request that clears a value the base URDF holds takes
it away -- from the served URDF, the export, the undo/redo steps and the
sidecar that a reload reads -- instead of answering "applied" and keeping
it.  A value the overlay only says "no edit" for (a colour reset, an
inertial field not sent) keeps the base's.

A small plain URDF (base -> arm -> plate -> tip, all continuous) made here,
whose ``plate`` joint holds a mimic, effort / velocity and every physics
value, and whose ``plate`` link a colour and an inertial.
"""

import io
import json
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import pytest

URDF = """<?xml version="1.0"?>
<robot name="toy">
  <material name="red"><color rgba="1 0 0 1"/></material>
  <link name="base"/>
  <link name="arm"/>
  <link name="plate">
    <inertial><mass value="2"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial>
    <visual><geometry><box size="0.1 0.1 0.1"/></geometry>
      <material name="red"/></visual>
  </link>
  <link name="tip"/>
  <joint name="j1" type="continuous">
    <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
  </joint>
  <joint name="j2" type="continuous">
    <parent link="arm"/><child link="plate"/><axis xyz="0 0 1"/>
    <limit effort="5" velocity="2"/>
    <mimic joint="j1" multiplier="0.7" offset="0"/>
    <dynamics damping="0.1" friction="0.2"/>
    <safety_controller soft_lower_limit="-1" soft_upper_limit="1"
                       k_position="3" k_velocity="4"/>
    <calibration rising="0.5" falling="-0.5"/>
  </joint>
  <joint name="j3" type="continuous">
    <parent link="plate"/><child link="tip"/><axis xyz="0 0 1"/>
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


@pytest.fixture
def server(tmp_path):
    from sw2robot.editor import webserver

    pkg = tmp_path / "toy"
    (pkg / "urdf").mkdir(parents=True)
    (pkg / "urdf" / "toy.urdf").write_text(URDF, encoding="utf-8",
                                           newline="\n")
    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        assert _get_json(base, f"/api/open?path={pkg}")["mode"] == "urdf"
        yield base, pkg
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um_close()


def _get(base, path):
    with urllib.request.urlopen(base + path) as r:
        return r.read()


def _get_json(base, path):
    return json.loads(_get(base, path).decode("utf-8"))


def _post(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _served(base):
    info = _get_json(base, "/api/info")
    return ET.fromstring(_get(base, info["urdf"]))


def _exported(base):
    zf = zipfile.ZipFile(io.BytesIO(_get(base, "/api/export/zip")))
    name = next(n for n in zf.namelist() if n.endswith(".urdf"))
    return ET.fromstring(zf.read(name))


def _undo_count(base):
    return len(_get_json(base, "/api/history")["undo"])


def _el(root, tag, name):
    return next(e for e in root.findall(tag) if e.get("name") == name)


def _attr(path, attr):
    """Read ``attr`` of the element at ``path`` under joint j2."""
    def read(root):
        el = _el(root, "joint", "j2").find(path)
        return None if el is None else el.get(attr)
    return read


def _phys(key, value):
    return ("/api/set_physics", {"physics": [{"child": "plate", key: value}]})


_SAFETY = ("soft_lower_limit", "soft_upper_limit", "k_position", "k_velocity")

# field: (read from a URDF, value in the base, clear request, value after
# clearing, set-again request, value after setting again)
CLEARS = {
    "mimic": (_attr("mimic", "joint"), "j1",
              ("/api/set_mimic", {"changes": [{"child": "plate",
                                               "clear": True}]}),
              None,
              ("/api/set_mimic", {"changes": [{"child": "plate",
                                               "master": "j3",
                                               "multiplier": 0.5}]}),
              "j3"),
    "effort": (_attr("limit", "effort"), "5", _phys("effort", None), "10",
               _phys("effort", 7), "7"),
    "velocity": (_attr("limit", "velocity"), "2", _phys("velocity", None),
                 "3.14", _phys("velocity", 6), "6"),
    "damping": (_attr("dynamics", "damping"), "0.1",
                _phys("damping", None), None, _phys("damping", 0.3), "0.3"),
    "friction": (_attr("dynamics", "friction"), "0.2",
                 _phys("friction", None), None, _phys("friction", 0.3),
                 "0.3"),
    "safety": (_attr("safety_controller", "k_velocity"), "4",
               ("/api/set_physics", {"physics": [
                   {"child": "plate", **dict.fromkeys(_SAFETY)}]}),
               None,
               ("/api/set_physics", {"physics": [
                   {"child": "plate", "k_velocity": 9}]}),
               "9"),
    "cal_rising": (_attr("calibration", "rising"), "0.5",
                   _phys("cal_rising", None), None,
                   _phys("cal_rising", 0.25), "0.25"),
    "cal_falling": (_attr("calibration", "falling"), "-0.5",
                    _phys("cal_falling", None), None,
                    _phys("cal_falling", -0.25), "-0.25"),
}


def _number(text):
    try:
        return None if text is None else float(text)
    except ValueError:
        return text


@pytest.mark.parametrize("field", sorted(CLEARS))
def test_clear_takes_the_base_value_away(server, field):
    base, pkg = server
    read, had, clear, gone, again, now = CLEARS[field]
    assert read(_served(base)) == had

    code, reply = _post(base, *clear)
    assert code == 200, reply
    assert _number(read(_served(base))) == _number(gone)
    assert _number(read(_exported(base))) == _number(gone)
    assert _undo_count(base) == 1

    _post(base, "/api/undo", {})
    assert read(_served(base)) == had
    _post(base, "/api/redo", {})
    assert _number(read(_served(base))) == _number(gone)

    # the sidecar keeps it over a reload
    _get_json(base, f"/api/open?path={pkg}")
    assert _number(read(_served(base))) == _number(gone)

    code, reply = _post(base, *again)
    assert code == 200, reply
    assert _number(read(_served(base))) == _number(now)
    assert _number(read(_exported(base))) == _number(now)


def test_unlink_takes_away_a_mimic_set_over_the_base_one(server):
    base, _pkg = server
    read = _attr("mimic", "joint")
    _post(base, "/api/set_mimic", {"changes": [
        {"child": "plate", "master": "j3", "multiplier": 0.5}]})
    assert read(_served(base)) == "j3"
    code, reply = _post(base, "/api/set_mimic",
                        {"changes": [{"child": "plate", "clear": True}]})
    assert (code, reply["applied"]) == (200, ["plate"])
    assert read(_served(base)) is None
    _post(base, "/api/undo", {})
    assert read(_served(base)) == "j3"


def test_unlinking_a_joint_without_mimic_changes_nothing(server):
    base, pkg = server
    code, _reply = _post(base, "/api/set_mimic",
                         {"changes": [{"child": "tip", "clear": True}]})
    assert code == 200
    assert _undo_count(base) == 0
    assert not list(pkg.glob("*.sw2robot.json"))


def test_colour_reset_keeps_the_base_colour(server):
    """A null colour asks for no override, which the base colour already
    is: nothing changes and the reply says there is no override."""
    base, _pkg = server
    code, reply = _post(base, "/api/set_color",
                        {"link": "plate", "color": None})
    assert (code, reply["color"]) == (200, None)
    assert _undo_count(base) == 0
    mat = _el(_served(base), "link", "plate").find("visual/material")
    assert mat.get("name") == "red"


def test_inertial_field_not_sent_keeps_the_base_value(server):
    base, _pkg = server
    code, reply = _post(base, "/api/set_inertial",
                        {"link": "plate", "mass": None})
    assert (code, reply["mass"]) == (200, None)
    assert _undo_count(base) == 0
    mass = _el(_served(base), "link", "plate").find("inertial/mass")
    assert mass.get("value") == "2"


def test_old_sidecar_none_means_no_edit(server):
    """A sidecar written before ``cleared`` existed: its None mimic is no
    edit, so the base URDF's mimic stays."""
    base, pkg = server
    _post(base, "/api/set_physics",
          {"physics": [{"child": "plate", "effort": 8}]})
    side = next(pkg.glob("*.sw2robot.json"))
    data = json.loads(side.read_text(encoding="utf-8"))
    data["edits"]["j2"].pop("cleared", None)
    data["edits"]["j2"]["mimic_joint"] = None
    side.write_text(json.dumps(data), encoding="utf-8", newline="\n")
    _get_json(base, f"/api/open?path={pkg}")
    root = _served(base)
    assert _attr("mimic", "joint")(root) == "j1"
    assert _attr("limit", "effort")(root) == "8"
