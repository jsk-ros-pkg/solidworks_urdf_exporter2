"""A rename on a plain URDF follows every place that names the joint or link.

The overlay of a plain URDF renames joints and links in one place,
:func:`sw2robot.editor.core.rename_in_urdf`, which both the served URDF and
the export ask (through ``build_urdf``).  A joint renamed there must also be
renamed in ``<mimic>``, ``<transmission>`` (ROS 1 and ROS 2 forms),
``<ros2_control>`` and ``<gazebo reference>``; a link in ``<link>``,
parent/child, ``<gazebo reference>`` and sensor frames.  Free-form plugin
blocks are reported, never changed.
"""

import io
import json
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import pytest

_URDF = """<?xml version="1.0"?>
<robot name="bot">
  <link name="base"/>
  <link name="arm"/>
  <link name="plate"/>
  <joint name="elbow" type="revolute">
    <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
  <joint name="wrist" type="revolute">
    <parent link="arm"/><child link="plate"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
    <mimic joint="elbow" multiplier="1" offset="0"/>
  </joint>
  <transmission name="t_new">
    <type>transmission_interface/SimpleTransmission</type>
    <joint name="elbow">
      <hardwareInterface>hardware_interface/PositionJointInterface</hardwareInterface>
    </joint>
    <actuator name="m1"><mechanicalReduction>1</mechanicalReduction></actuator>
  </transmission>
  <transmission name="t_old" type="pr2_mechanism_model/SimpleTransmission">
    <joint name="elbow"/>
    <actuator name="m2"/>
  </transmission>
  <ros2_control name="sys" type="system">
    <hardware><plugin>mock_components/GenericSystem</plugin></hardware>
    <joint name="elbow"><command_interface name="position"/></joint>
    <joint name="wrist"><command_interface name="position"/></joint>
    <sensor name="imu"><param name="frame_id">plate</param></sensor>
    <transmission name="t2">
      <plugin>transmission_interface/SimpleTransmission</plugin>
      <joint name="elbow" role="joint1"/>
    </transmission>
  </ros2_control>
  <gazebo reference="elbow"><implicitSpringDamper>true</implicitSpringDamper></gazebo>
  <gazebo reference="arm"><material>Gazebo/Red</material></gazebo>
  <gazebo reference="plate">
    <sensor name="cam" type="camera"><gz_frame_id>plate</gz_frame_id></sensor>
  </gazebo>
  <gazebo>
    <plugin name="ctl" filename="libctl.so"><jointName>elbow</jointName></plugin>
  </gazebo>
</robot>
"""


def _names(root, path, attr="name"):
    return [el.get(attr) for el in root.findall(path)]


def _base_root():
    return ET.fromstring(_URDF)


# --------------------------------------------------------------- the function
def test_rename_joint_follows_every_named_place():
    from sw2robot.editor.core import rename_in_urdf

    root = _base_root()
    notes = rename_in_urdf(root, {"elbow": "elbow_joint"}, {})
    assert _names(root, "joint") == ["elbow_joint", "wrist"]
    assert _names(root, "joint/mimic", "joint") == ["elbow_joint"]
    assert _names(root, "transmission/joint") == ["elbow_joint"] * 2
    assert _names(root, "ros2_control/joint") == ["elbow_joint", "wrist"]
    assert _names(root, "ros2_control/transmission/joint") == ["elbow_joint"]
    assert _names(root, "gazebo", "reference")[0] == "elbow_joint"
    # the plugin block is not guessed at: left as it is, and reported
    assert root.find("gazebo/plugin/jointName").text == "elbow"
    assert len(notes) == 1 and "still names joint 'elbow'" in notes[0]


def test_rename_link_follows_every_named_place():
    from sw2robot.editor.core import rename_in_urdf

    root = _base_root()
    assert rename_in_urdf(root, {}, {"plate": "tool", "arm": "upper"}) == []
    assert _names(root, "link") == ["base", "upper", "tool"]
    assert _names(root, "joint/parent", "link") == ["base", "upper"]
    assert _names(root, "joint/child", "link") == ["upper", "tool"]
    assert _names(root, "gazebo", "reference")[1:3] == ["upper", "tool"]
    assert root.find("gazebo/sensor/gz_frame_id").text == "tool"
    assert root.find("ros2_control/sensor/param").text == "tool"


def test_swapped_names_come_out_swapped():
    from sw2robot.editor.core import rename_in_urdf

    root = _base_root()
    rename_in_urdf(root, {"elbow": "wrist", "wrist": "elbow"},
                   {"arm": "plate", "plate": "arm"})
    assert _names(root, "joint") == ["wrist", "elbow"]
    # the follower (base 'wrist', now 'elbow') still follows its master
    assert _names(root, "joint/mimic", "joint") == ["wrist"]
    assert _names(root, "transmission/joint") == ["wrist"] * 2
    assert _names(root, "ros2_control/joint") == ["wrist", "elbow"]
    assert _names(root, "joint/child", "link") == ["plate", "arm"]


# --------------------------------------------------------------- the editor
def _free_port():
    import socket
    s = socket.socket()
    s.bind(("", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _get(base, path):
    with urllib.request.urlopen(base + path) as r:
        return r.read()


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
def server(tmp_path):
    from sw2robot.editor import webserver

    pkg = tmp_path / "bot"
    (pkg / "urdf").mkdir(parents=True)
    (pkg / "urdf" / "bot.urdf").write_text(_URDF, encoding="utf-8",
                                           newline="\n")
    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        info = json.loads(_get(base, f"/api/open?path={pkg}"))
        assert info["mode"] == "urdf"
        yield base
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


def _served(base):
    info = json.loads(_get(base, "/api/info"))
    return ET.fromstring(_get(base, info["urdf"]))


def _exported(base):
    data = _get(base, "/api/export/zip?ros=1")
    zf = zipfile.ZipFile(io.BytesIO(data))
    name = next(n for n in zf.namelist() if n.endswith(".urdf"))
    return ET.fromstring(zf.read(name))


def test_joint_rename_reaches_served_and_exported_urdf(server):
    code, r = _post(server, "/api/rename",
                    {"kind": "joint", "old": "elbow", "new": "elbow_joint"})
    assert code == 200, r
    assert len(r["still_names"]) == 1 and "'elbow'" in r["still_names"][0]
    for root in (_served(server), _exported(server)):
        assert "elbow" not in _names(root, "joint")
        assert _names(root, "transmission/joint") == ["elbow_joint"] * 2
        assert _names(root, "ros2_control/joint")[0] == "elbow_joint"
        assert _names(root, "gazebo", "reference")[0] == "elbow_joint"


def test_link_rename_and_its_settings(server):
    code, r = _post(server, "/api/rename",
                    {"kind": "link", "old": "plate", "new": "tool"})
    assert code == 200, r
    assert "still_names" not in r
    # the page now names the link by its new name
    code, r = _post(server, "/api/set_color",
                    {"link": "tool", "color": "#ff0000"})
    assert code == 200 and r["link"] == "tool", r
    comps = json.loads(_get(server, "/api/components"))
    assert comps["colors"] == {"tool": "#ff0000"}
    for root in (_served(server), _exported(server)):
        assert _names(root, "link") == ["base", "arm", "tool"]
        assert _names(root, "joint/child", "link")[1] == "tool"
        assert _names(root, "gazebo", "reference")[2] == "tool"
        assert root.find("gazebo/sensor/gz_frame_id").text == "tool"


@pytest.mark.parametrize("new, why", [("arm", "already names"),
                                      ("1x", "invalid")])
def test_link_rename_refused_with_reason(server, new, why):
    code, r = _post(server, "/api/rename",
                    {"kind": "link", "old": "plate", "new": new})
    assert code == 400 and why in r["error"], r


def test_link_swap_in_two_steps_then_undo(server):
    before = _get(server, json.loads(_get(server, "/api/info"))["urdf"])
    for old, new in (("arm", "tmp"), ("plate", "arm"), ("tmp", "plate")):
        code, r = _post(server, "/api/rename",
                        {"kind": "link", "old": old, "new": new})
        assert code == 200, r
    root = _served(server)
    assert _names(root, "joint/child", "link") == ["plate", "arm"]
    for _ in range(3):
        assert _post(server, "/api/undo", {})[0] == 200
    assert _get(server, json.loads(_get(server, "/api/info"))["urdf"]) \
        == before
