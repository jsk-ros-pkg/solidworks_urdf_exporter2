"""Every launch file of a looped ROS 2 package that starts
robot_state_publisher puts the loop-closure relay between the joint-state
source and robot_state_publisher.

robot_state_publisher follows a cut loop's ``<mimic>`` only linearly, so
without the relay the linkage it draws comes apart.  The source is the GUI in
display.launch.py and joint_state_broadcaster in control.launch.py and
gz_sim.launch.py; the broadcaster publishes only the joints ros2_control has,
so the relay must close the loop from those.  No ROS is needed: the launch
files run against stand-ins that record the nodes they start, and the relay
script against stand-ins for rclpy."""
import sys
import types
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
import yaml
from test_loop_mimic import _comp, _graph, _hinge_z

from sw2robot.exporter.pipeline import normal_output
from sw2robot.exporter.ros_export import build_ros_description
from sw2robot.exporter.urdf_writer import (
    LOOP_RELAY_LAUNCH,
    LOOP_RELAY_OUTPUT_TOPIC,
    LOOP_RELAY_SOURCE_TOPIC,
)

# a crank-rocker four-bar (unequal bars, so it binds at a toggle): ground
# A-D on the base, crank A-B on the arm, coupler B-C, rocker D-C on the plate
_A, _B, _C, _D = (np.array(p, float) for p in
                  ((0, 0, 0), (0.4, 0.4, 0), (1.2, 0.7, 0), (1.5, 0, 0)))
_PARTS = {"base": _A, "arm": _A, "coupler": _B, "plate": _D}
_RSP = "robot_state_publisher"


def _package(tmp_path, looped=True):
    """``{arc: bytes}`` of the four-bar's ROS 2 package; without ``looped``
    the plate is not pinned to the coupler and there is no loop."""
    pkg_dir = tmp_path / "rig"
    (pkg_dir / "meshes").mkdir(parents=True)
    (pkg_dir / "urdf").mkdir()
    comps = []
    for name, at in _PARTS.items():
        trimesh.creation.box((0.05, 0.05, 0.05)).export(
            pkg_dir / "meshes" / f"{name}.stl")
        comp = _comp(name, at, fixed=name == "base")
        comp.mesh_file = f"meshes/{name}.stl"
        comps.append(comp)
    edges = [_hinge_z("base", "arm", _A), _hinge_z("arm", "coupler", _B),
             _hinge_z("plate", "base", _D)]
    if looped:
        edges.append(_hinge_z("coupler", "plate", _C))
    urdf_path = pkg_dir / "urdf" / "rig.urdf"
    out = normal_output(_graph(comps, edges, ground=["base"]), {},
                        urdf_path=str(urdf_path),
                        meshes_dir=str(pkg_dir / "meshes"))
    urdf_path.write_text(out.urdf, encoding="utf-8")
    assert bool(out.closures and out.closures.get("closures")) == looped
    return dict(build_ros_description(str(pkg_dir), "rig", ros_version=2,
                                      loop_closures=out.closures))


def _share(tmp_path, files):
    """Lay the package out as its install share directory."""
    share = tmp_path / "share"
    for arc, data in files.items():
        path = share / arc
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return share / "rig_description"


class _Recorded:
    """Any launch action: keeps its arguments."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


def _stub_launch(monkeypatch, share):
    """Stand-ins for the launch API; returns the list the Nodes go in."""
    nodes = []

    class _Node(_Recorded):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            nodes.append(kwargs)

    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        mod.__getattr__ = lambda _attr: _Recorded
        monkeypatch.setitem(sys.modules, name, mod)

    module("ament_index_python")
    module("ament_index_python.packages",
           get_package_share_directory=lambda _pkg: str(share))
    for name in ("launch", "launch.actions", "launch.conditions",
                 "launch.event_handlers", "launch.events",
                 "launch.launch_description_sources", "launch.substitutions",
                 "launch_ros", "launch_ros.parameter_descriptions"):
        module(name)
    module("launch_ros.actions", Node=_Node)
    return nodes


def _run_launch(share, arc):
    ns = {"__name__": "launch_file"}
    path = share / arc
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)
    ns["generate_launch_description"]()
    return ns


def _relay_node(monkeypatch, share, script):
    """The relay script's node under rclpy stand-ins, with the topics it
    publishes and subscribes."""
    topics = {"pub": [], "sub": []}
    published = []

    class _Param:
        def __init__(self, value):
            self.value = value

    class _Publisher:
        def publish(self, msg):
            published.append(msg)

    class _Node:
        def __init__(self, _name):
            pass

        def declare_parameter(self, _name, _default):
            pass

        def get_parameter(self, name):
            return _Param({
                "urdf_file": str(share / "urdf" / "rig_description.urdf"),
                "config_file": str(share / "config" / "loop_closures.yaml"),
            }[name])

        def get_logger(self):
            return types.SimpleNamespace(warn=lambda _msg: None)

        def create_publisher(self, _type, topic, _depth):
            topics["pub"].append(topic)
            return _Publisher()

        def create_subscription(self, _type, topic, _cb, _depth):
            topics["sub"].append(topic)

    class _JointState:
        def __init__(self):
            self.header = None
            self.name = []
            self.position = []

    rclpy = types.ModuleType("rclpy")
    rclpy.node = types.ModuleType("rclpy.node")
    rclpy.node.Node = _Node
    msgs = types.ModuleType("sensor_msgs.msg")
    msgs.JointState = _JointState
    for name, mod in (("rclpy", rclpy), ("rclpy.node", rclpy.node),
                      ("sensor_msgs", types.ModuleType("sensor_msgs")),
                      ("sensor_msgs.msg", msgs)):
        monkeypatch.setitem(sys.modules, name, mod)
    ns = {"__name__": "loop_closure_relay"}
    exec(compile(script, "loop_closure_relay.py", "exec"), ns)
    return ns["LoopClosureRelay"](), topics, published, _JointState


def _remapped(topic, remaps):
    """``topic`` after ``remaps``, as an absolute name (every node here runs
    in the root namespace)."""
    return "/" + dict(remaps).get(topic, topic).lstrip("/")


def _gz_remaps(files):
    """The remap rules gz_ros2_control (which runs the broadcaster inside
    Gazebo) is given in the ros2_control xacro."""
    xacro = files["rig_description/urdf/rig_description.ros2_control.xacro"]
    rules = [el.text.split(":=") for el in ET.fromstring(xacro).iter("remapping")]
    return [tuple(rule) for rule in rules]


def _broadcaster(files):
    """``(name, topic)`` of joint_state_broadcaster as the controllers config
    declares it: with ``use_local_topics`` it publishes on its own
    ``~/joint_states``, else on ``joint_states``."""
    cfg = yaml.safe_load(files["rig_description/config/ros2_controllers.yaml"])
    (name,) = [n for n, v in cfg["controller_manager"]["ros__parameters"].items()
               if isinstance(v, dict) and v.get("type")
               == "joint_state_broadcaster/JointStateBroadcaster"]
    params = (cfg.get(name) or {}).get("ros__parameters", {})
    local = params.get("use_local_topics", False)
    return name, f"/{name}/joint_states" if local else "/joint_states"


def _broadcast(files):
    """The joints ros2_control has, so joint_state_broadcaster publishes."""
    xacro = files["rig_description/urdf/rig_description.ros2_control.xacro"]
    return [j.get("name").replace("${prefix}", "")
            for j in ET.fromstring(xacro).iter("joint")]


def _driven(files):
    """The joints ros2_control can command: a mimic is listed with state
    interfaces only, so it is broadcast but not driven."""
    xacro = files["rig_description/urdf/rig_description.ros2_control.xacro"]
    return [j.get("name").replace("${prefix}", "")
            for j in ET.fromstring(xacro).iter("joint")
            if j.find("command_interface") is not None]


def test_every_launch_wires_source_relay_robot_state_publisher(
        tmp_path, monkeypatch):
    files = _package(tmp_path)
    share = _share(tmp_path, files)
    nodes = _stub_launch(monkeypatch, share)
    _relay, relay_topics, _out, _js = _relay_node(
        monkeypatch, share,
        files["rig_description/scripts/loop_closure_relay.py"].decode())
    assert relay_topics == {"sub": [LOOP_RELAY_SOURCE_TOPIC],
                            "pub": [LOOP_RELAY_OUTPUT_TOPIC]}
    broadcaster, broadcast_topic = _broadcaster(files)
    # the controller manager passes no remapping on to the broadcaster
    assert _gz_remaps(files) == []

    launches = sorted(arc.split("/", 1)[1] for arc, data in files.items()
                      if arc.startswith("rig_description/launch/")
                      and _RSP.encode() in data)
    assert launches == ["launch/control.launch.py",
                        "launch/display.launch.py",
                        "launch/gz_sim.launch.py"]
    for arc in launches:
        nodes.clear()
        ns = _run_launch(share, arc)
        if arc == "launch/gz_sim.launch.py":
            # started once the controllers are active
            assert broadcaster in ns["CONTROLLERS"]
            assert ns["AFTER_CONTROLLERS_LAUNCH"] == LOOP_RELAY_LAUNCH
            _run_launch(share, LOOP_RELAY_LAUNCH)
        by_exe = {}
        for n in nodes:
            by_exe.setdefault(n["executable"], []).append(n)
        (relay,) = by_exe["loop_closure_relay.py"]
        assert relay["package"] == "rig_description"
        relay_in = _remapped(LOOP_RELAY_SOURCE_TOPIC,
                             relay.get("remappings", []))
        relay_out = _remapped(LOOP_RELAY_OUTPUT_TOPIC,
                              relay.get("remappings", []))
        (rsp,) = by_exe[_RSP]
        rsp_in = _remapped("joint_states", rsp.get("remappings", []))
        if arc == "launch/display.launch.py":
            (gui,) = by_exe["joint_state_publisher_gui"]
            source_out = _remapped("joint_states", gui["remappings"])
        else:
            source_out = broadcast_topic
        if arc == "launch/control.launch.py":
            (manager,) = by_exe["ros2_control_node"]
            assert not [r for r in manager.get("remappings", [])
                        if "joint_states" in r[0]], manager["remappings"]
            spawned = {n["arguments"][0] for n in by_exe["spawner"]}
            assert broadcaster in spawned
        # source -> relay -> robot_state_publisher, and only the relay
        # publishes what robot_state_publisher reads
        assert source_out == relay_in, arc
        assert relay_out == rsp_in == "/joint_states", arc
        assert source_out != rsp_in, arc


def test_relay_closes_the_loop_from_the_broadcast_joints(tmp_path,
                                                        monkeypatch):
    files = _package(tmp_path)
    share = _share(tmp_path, files)
    cfg = yaml.safe_load(files["rig_description/config/loop_closures.yaml"])
    node, _topics, published, joint_state = _relay_node(
        monkeypatch, share,
        files["rig_description/scripts/loop_closure_relay.py"].decode())
    driven = _driven(files)
    broadcast = _broadcast(files)
    (driver,) = cfg["independent"]
    assert driver in driven
    assert not set(cfg["dependent"]) & set(driven)
    (closure,) = cfg["closures"]
    point = np.append(closure["point"], 1.0)
    ends = [(link, np.linalg.inv(node.fk.world(link, {})) @ point)
            for link in (closure["link_a"], closure["link_b"])]

    # the loop closes while the crank pin B stays within reach of the rocker
    # (|BC| - |DC| <= |BD| <= |BC| + |DC|)
    b_on_arm = np.linalg.inv(node.fk.world("arm", {})) @ np.append(_B, 1.0)
    bc, dc = np.linalg.norm(_C - _B), np.linalg.norm(_C - _D)

    def closes(angle):
        b = (node.fk.world("arm", {driver: angle}) @ b_on_arm)[:3]
        return abs(bc - dc) + 1e-3 < np.linalg.norm(b - _D) < bc + dc - 1e-3

    swept = 0
    for direction in (1.0, -1.0):
        angle = 0.0
        while abs(angle) < np.pi and closes(angle):
            msg = joint_state()
            msg.name = broadcast            # what the broadcaster sends
            msg.position = [angle if n == driver else 0.0 for n in broadcast]
            node._cb(msg)
            q = dict(zip(published[-1].name, published[-1].position))
            assert set(cfg["dependent"]) <= set(q)
            a, b = ((node.fk.world(link, q) @ local)[:3]
                    for link, local in ends)
            assert np.linalg.norm(a - b) < 1e-4, angle
            swept += 1
            angle += direction * 0.02
    assert swept > 20


def test_robot_without_loop_has_no_relay(tmp_path):
    files = _package(tmp_path, looped=False)
    assert not any("loop_closure" in arc for arc in files)
    for arc, data in files.items():
        if arc.startswith("rig_description/launch/"):
            assert b"loop_closure" not in data and b"joint_states_source" \
                not in data, arc
    xacro = files["rig_description/urdf/rig_description.ros2_control.xacro"]
    assert b"remapping" not in xacro
    assert _broadcaster(files)[1] == "/joint_states"
