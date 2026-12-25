"""URDF-input mode: an edit that leaves the overlay as it was adds no undo
step and keeps the redo steps; a real edit adds one and clears redo.

The package is a tiny plain URDF (base -> arm -> plate) made here, with only
``urdf/`` and ``meshes/`` -- no graph.json, so the editor holds an overlay.
"""

import json
import threading
import urllib.error
import urllib.request

import pytest

URDF = """<?xml version="1.0"?>
<robot name="toy">
  <material name="red"><color rgba="1 0 0 1"/></material>
  <link name="base"/>
  <link name="arm">
    <inertial><origin xyz="0 0 0.1" rpy="0 0 0"/><mass value="1.5"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial>
  </link>
  <link name="plate">
    <visual><geometry><box size="0.1 0.1 0.1"/></geometry>
      <material name="red"/></visual>
  </link>
  <link name="wheel"/>
  <joint name="base_arm" type="revolute">
    <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
    <limit lower="-1.0" upper="1.0" effort="1" velocity="1"/>
    <dynamics damping="0.5" friction="0.1"/>
  </joint>
  <joint name="arm_plate" type="revolute">
    <parent link="arm"/><child link="plate"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
    <mimic joint="base_arm" multiplier="2" offset="0"/>
  </joint>
  <joint name="arm_wheel" type="continuous">
    <parent link="arm"/><child link="wheel"/><axis xyz="1 0 0"/>
    <limit effort="3" velocity="4"/>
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


def _get_json(base, path):
    with urllib.request.urlopen(base + path) as r:
        return json.loads(r.read().decode("utf-8"))


@pytest.fixture
def server(tmp_path):
    from sw2robot.editor import webserver

    pkg = tmp_path / "toy"
    (pkg / "urdf").mkdir(parents=True)
    (pkg / "meshes").mkdir()
    (pkg / "urdf" / "toy.urdf").write_text(URDF, encoding="utf-8",
                                           newline="\n")
    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        _get_json(base, f"/api/open?path={pkg}")
        assert webserver._um["state"] is not None     # URDF mode engaged
        yield base
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um_close()


def _history(base):
    h = _get_json(base, "/api/history")
    return len(h["undo"]), len(h["redo"])


# one request per edit a plain URDF accepts, each leaving the overlay as is
NOOP_EDITS = [
    ("/api/rename", {"kind": "joint", "old": "base_arm", "new": ""}),
    ("/api/reset_names", {}),
    ("/api/set_mimic", {"changes": [{"child": "wheel", "clear": True}]}),
    ("/api/set_types", {"changes": [{"child": "nothing", "type": "fixed"}]}),
    ("/api/set_limits", {"limits": [{"child": "nothing", "lower": 0,
                                     "upper": 1}]}),
    ("/api/set_physics", {"physics": [{"child": "nothing", "effort": 2}]}),
    ("/api/set_axis", {"joints": ["nothing"]}),
    ("/api/set_inertial", {"link": "plate"}),
]


def _make_history(base):
    """One undo step for a colour, undone: 0 undo / 1 redo."""
    assert _post(base, "/api/set_color",
                 {"link": "arm", "color": "#ff0000"})[0] == 200
    assert _history(base) == (1, 0)
    assert _post(base, "/api/undo", {})[0] == 200
    assert _history(base) == (0, 1)


@pytest.mark.parametrize("path,body", NOOP_EDITS,
                         ids=[p for p, _ in NOOP_EDITS])
def test_edit_that_changes_nothing_keeps_history(server, path, body):
    _make_history(server)
    code, _ = _post(server, path, body)
    assert code == 200
    assert _history(server) == (0, 1)
    # the colour can still be brought back
    assert _post(server, "/api/redo", {})[0] == 200
    assert _history(server) == (1, 0)


def test_same_colour_again_is_no_step(server):
    _post(server, "/api/set_color", {"link": "arm", "color": "#00ff00"})
    _post(server, "/api/set_color", {"link": "arm", "color": "#00ff00"})
    assert _history(server) == (1, 0)


def test_set_then_clear_mimic_entry_left_empty_is_no_entry(server):
    """Clearing a mimic on a joint that never had any edit creates an empty
    overlay entry; that is the same as no entry, so no step."""
    from sw2robot.editor import webserver
    _make_history(server)
    _post(server, "/api/set_mimic",
          {"changes": [{"child": "arm", "clear": True}]})
    assert _history(server) == (0, 1)
    st = webserver._um["state"]
    assert all(not e.model_dump(exclude_defaults=True)
               for e in st.edits.values())


def test_real_edit_adds_a_step_and_clears_redo(server):
    _make_history(server)
    code, r = _post(server, "/api/rename",
                    {"kind": "joint", "old": "base_arm", "new": "swing"})
    assert code == 200 and r["new"] == "swing"
    assert _history(server) == (1, 0)


# one request per edit a plain URDF accepts, each sending the value the
# served URDF already has (the base's): (request, the same edit with
# another value)
SAME_VALUE_EDITS = [
    (("/api/rename", {"kind": "joint", "old": "base_arm", "new": "base_arm"}),
     ("/api/rename", {"kind": "joint", "old": "base_arm", "new": "swing"})),
    (("/api/set_types", {"changes": [{"child": "arm", "name": "base_arm",
                                      "type": "revolute"}]}),
     ("/api/set_types", {"changes": [{"child": "arm", "name": "base_arm",
                                      "type": "prismatic"}]})),
    (("/api/set_types", {"changes": [{"child": "wheel", "name": "arm_wheel",
                                      "type": "continuous"}]}),
     ("/api/set_types", {"changes": [{"child": "wheel", "name": "arm_wheel",
                                      "type": "revolute"}]})),
    (("/api/set_limits", {"limits": [{"child": "arm", "lower": -1.0,
                                      "upper": 1.0}]}),
     ("/api/set_limits", {"limits": [{"child": "arm", "lower": -0.5,
                                      "upper": 1.0}]})),
    (("/api/set_physics", {"physics": [{"child": "arm", "effort": 1.0,
                                      "velocity": 1.0, "damping": 0.5,
                                      "friction": 0.1}]}),
     ("/api/set_physics", {"physics": [{"child": "arm", "effort": 2.0,
                                      "velocity": 3.0, "damping": 0.7,
                                      "friction": None}]})),
    (("/api/set_mimic", {"changes": [{"child": "plate", "master": "base_arm",
                                      "multiplier": 2, "offset": 0}]}),
     ("/api/set_mimic", {"changes": [{"child": "plate", "master": "base_arm",
                                      "multiplier": -1, "offset": 0.2}]})),
    (("/api/set_color", {"link": "plate", "color": "#ff0000"}),
     ("/api/set_color", {"link": "plate", "color": "#0000ff"})),
    (("/api/set_inertial", {"link": "arm", "mass": 1.5, "com": [0, 0, 0.1],
                            "inertia": [1, 0, 0, 1, 0, 1]}),
     ("/api/set_inertial", {"link": "arm", "mass": 2.5, "com": [0, 0, 0.3],
                            "inertia": [2, 0, 0, 2, 0, 2]})),
]
# a renamed joint is sent by the name it has now
RENAME_BACK = ("/api/rename", {"kind": "joint", "old": "swing",
                               "new": "base_arm"})
_IDS = [f"{same[0]}-{i}" for i, (same, _) in enumerate(SAME_VALUE_EDITS)]


@pytest.mark.parametrize("same,other", SAME_VALUE_EDITS, ids=_IDS)
def test_value_the_base_has_is_no_step(server, same, other):
    """On a joint or link that was never edited."""
    _make_history(server)
    assert _post(server, *same)[0] == 200
    assert _history(server) == (0, 1)
    assert _post(server, "/api/redo", {})[0] == 200
    assert _history(server) == (1, 0)


@pytest.mark.parametrize("same,other", SAME_VALUE_EDITS, ids=_IDS)
def test_set_back_by_hand_then_same_value_is_no_step(server, same, other):
    """Edited, set back to the base's value by hand (each a step), then the
    same value once more: no step, and the robot served is the base."""
    from sw2robot.editor import webserver
    from sw2robot.editor.server.urdf_mode import _um_meaning
    base = _um_meaning(webserver._um["state"])
    assert _post(server, *other)[0] == 200
    assert _history(server) == (1, 0)
    assert _um_meaning(webserver._um["state"]) != base
    back = RENAME_BACK if same[0] == "/api/rename" else same
    assert _post(server, *back)[0] == 200
    assert _history(server) == (2, 0)
    assert _um_meaning(webserver._um["state"]) == base
    assert _post(server, "/api/undo", {})[0] == 200
    assert _history(server) == (1, 1)
    assert _post(server, "/api/redo", {})[0] == 200
    assert _post(server, *same)[0] == 200
    assert _history(server) == (2, 0)


def _served_joint(base, name):
    import xml.etree.ElementTree as ET
    with urllib.request.urlopen(base + "/pkg/urdf/toy.urdf") as r:
        root = ET.fromstring(r.read().decode("utf-8"))
    return next(j for j in root.findall("joint") if j.get("name") == name)


def test_type_changed_and_back_is_the_base(server):
    """A continuous joint made revolute and then continuous again keeps the
    base's <limit>: the URDF served is the base's."""
    def limit():
        el = _served_joint(server, "arm_wheel").find("limit")
        return None if el is None else (el.get("effort"), el.get("velocity"))

    assert limit() == ("3", "4")
    for t in ("revolute", "continuous"):
        assert _post(server, "/api/set_types", {"changes": [
            {"child": "wheel", "name": "arm_wheel", "type": t}]})[0] == 200
    assert _served_joint(server, "arm_wheel").get("type") == "continuous"
    assert limit() == ("3", "4")
    assert _history(server) == (2, 0)


def test_entry_left_empty_keeps_the_base_physics(server):
    """Clearing a mimic the joint never had leaves an empty entry; the
    joint's <dynamics> from the base stays."""
    assert _post(server, "/api/set_mimic",
                 {"changes": [{"child": "arm", "clear": True}]})[0] == 200
    dyn = _served_joint(server, "base_arm").find("dynamics")
    assert dyn is not None and dyn.get("damping") == "0.5"
    assert _history(server) == (0, 0)
