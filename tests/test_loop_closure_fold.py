"""A closed loop's ROS 2 package names each closure end as the folded URDF
does: merging fixed links (or ``mass_only:``) moves an end on a folded link
onto the link it becomes part of, and the shipped relay refuses an end the
URDF lacks instead of giving it the root's pose."""
import os
import shutil
import sys
import types
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

from sw2robot.exporter.ros_export import build_ros_description

_SAMPLE_MESH = os.path.join("examples", "fingertip", "meshes",
                            "fingertip_back_1.3dxml")

# pivots of a non-parallelogram four-bar (m): ground A-D, crank A-B,
# coupler B-C, rocker D-C; the hinge at C is the cut one
_A, _B, _C, _D = (np.array(p, float) for p in
                  ((0, 0, 0), (0.4, 0.4, 0), (1.2, 0.7, 0), (1.5, 0, 0)))
# the bracket bolted to the coupler, carrying the rocker's pin, turned so
# its frame is not the coupler's
_BRACKET_XYZ = (0.8, 0.3, 0.0)
_BRACKET_RPY = (0.0, 0.0, 0.7)


def _xyz(v):
    return " ".join(str(float(x)) for x in v)


def _four_bar_pkg(tmp_path, robot):
    """A built-package layout of a four-bar whose cut hinge is on a fixed
    bracket, with the closure config build() leaves beside it."""
    if not os.path.exists(_SAMPLE_MESH):
        pytest.skip("sample .3dxml mesh not present")
    (tmp_path / "meshes").mkdir()
    (tmp_path / "urdf").mkdir()
    shutil.copy(_SAMPLE_MESH, tmp_path / "meshes" / "part.3dxml")
    mesh = '<mesh filename="../meshes/part.3dxml"/>'
    inertial = ('<inertial><origin xyz="0 0 0" rpy="0 0 0"/>'
                '<mass value="0.1"/><inertia ixx="1e-4" ixy="0" ixz="0" '
                'iyy="1e-4" iyz="0" izz="1e-4"/></inertial>')

    def link(name):
        return (f'  <link name="{name}"><visual><geometry>{mesh}</geometry>'
                f'</visual>{inertial}</link>\n')

    def joint(name, kind, parent, child, xyz, rpy=(0, 0, 0)):
        axis = '<axis xyz="0 0 1"/>' if kind != "fixed" else ""
        limit = ('<limit lower="-3" upper="3" effort="1" velocity="1"/>'
                 if kind == "revolute" else "")
        return (f'  <joint name="{name}" type="{kind}">'
                f'<origin xyz="{_xyz(xyz)}" rpy="{_xyz(rpy)}"/>'
                f'<parent link="{parent}"/><child link="{child}"/>'
                f'{axis}{limit}</joint>\n')

    urdf = (f'<?xml version="1.0"?>\n<robot name="{robot}">\n'
            + link("base_link") + link("crank") + link("coupler")
            + link("bracket") + link("rocker")
            + joint("base__crank", "revolute", "base_link", "crank", _A)
            + joint("crank__coupler", "revolute", "crank", "coupler", _B - _A)
            + joint("coupler__bracket", "fixed", "coupler", "bracket",
                    _BRACKET_XYZ, _BRACKET_RPY)
            + joint("base__rocker", "revolute", "base_link", "rocker", _D)
            + "</robot>\n")
    (tmp_path / "urdf" / f"{robot}.urdf").write_text(urdf, encoding="utf-8")
    closures = {
        "closures": [{"link_a": "bracket", "link_b": "rocker",
                      "point": [float(x) for x in _C],
                      "axis": [0.0, 0.0, 1.0]}],
        "dependent": ["base__rocker", "crank__coupler"],
        "independent": ["base__crank"],
    }
    (tmp_path / "loop_closures.yaml").write_text(yaml.safe_dump(closures),
                                                 encoding="utf-8")
    return str(tmp_path)


def _export(tmp_path, robot, **kwargs):
    pkg_dir = _four_bar_pkg(tmp_path, robot)
    files = dict(build_ros_description(pkg_dir, robot, ros_version=2,
                                       **kwargs))
    pkg = f"{robot}_description"
    urdf = files[f"{pkg}/urdf/{pkg}.urdf"].decode("utf-8")
    cfg = yaml.safe_load(files[f"{pkg}/config/loop_closures.yaml"])
    relay = files[f"{pkg}/scripts/loop_closure_relay.py"].decode("utf-8")
    return urdf, cfg, relay


def _stub_ros(monkeypatch, params):
    """Minimal rclpy / sensor_msgs stand-ins for the relay script."""
    published = []

    class _Param:
        def __init__(self, value):
            self.value = value

    class _Logger:
        def warn(self, _msg):
            pass

    class _Publisher:
        def publish(self, msg):
            published.append(msg)

    class _Node:
        def __init__(self, _name):
            pass

        def declare_parameter(self, _name, _default):
            pass

        def get_parameter(self, name):
            return _Param(params[name])

        def get_logger(self):
            return _Logger()

        def create_publisher(self, *_args):
            return _Publisher()

        def create_subscription(self, *_args):
            pass

    class _JointState:
        def __init__(self):
            self.header = None
            self.name = []
            self.position = []

    rclpy = types.ModuleType("rclpy")
    node = types.ModuleType("rclpy.node")
    node.Node = _Node
    rclpy.node = node
    sensor_msgs = types.ModuleType("sensor_msgs")
    msg = types.ModuleType("sensor_msgs.msg")
    msg.JointState = _JointState
    sensor_msgs.msg = msg
    for name, mod in (("rclpy", rclpy), ("rclpy.node", node),
                      ("sensor_msgs", sensor_msgs),
                      ("sensor_msgs.msg", msg)):
        monkeypatch.setitem(sys.modules, name, mod)
    return published, _JointState


def _relay(monkeypatch, tmp_path, urdf, cfg, relay):
    out = tmp_path / "relay_run"
    out.mkdir()
    (out / "robot.urdf").write_text(urdf, encoding="utf-8")
    (out / "closures.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    published, joint_state = _stub_ros(
        monkeypatch, {"urdf_file": str(out / "robot.urdf"),
                      "config_file": str(out / "closures.yaml")})
    ns = {"__name__": "loop_closure_relay"}
    exec(compile(relay, "loop_closure_relay.py", "exec"), ns)
    return ns["LoopClosureRelay"], published, joint_state


def _step_crank(monkeypatch, tmp_path, urdf, cfg, relay, angle):
    node_cls, published, joint_state = _relay(monkeypatch, tmp_path, urdf,
                                              cfg, relay)
    node = node_cls()
    for q in (0.0, angle):
        msg = joint_state()
        msg.name = ["base__crank", "crank__coupler", "base__rocker"]
        msg.position = [q, 0.0, 0.0]
        node._cb(msg)
    q = dict(zip(published[-1].name, published[-1].position))
    # the cut hinge C as carried by the coupler and by the rocker
    on_coupler = node.fk.world("coupler", q) @ np.append(_C - _B, 1.0)
    on_rocker = node.fk.world("rocker", q) @ np.append(_C - _D, 1.0)
    return q, float(np.linalg.norm(on_coupler[:3] - on_rocker[:3]))


@pytest.mark.parametrize("fold", ["merge_fixed", "mass_only"])
def test_folded_closure_end_names_the_link_it_is_folded_into(
        tmp_path, monkeypatch, fold):
    kwargs = ({"merge_fixed": True} if fold == "merge_fixed"
              else {"mass_only": {"bracket"}})
    urdf, cfg, relay = _export(tmp_path, f"fb_{fold}", **kwargs)
    links = {el.get("name") for el in ET.fromstring(urdf).findall("link")}
    assert "bracket" not in links
    closure = cfg["closures"][0]
    assert (closure["link_a"], closure["link_b"]) == ("coupler", "rocker")
    # the point and axis are in the root frame, which the fold leaves alone
    assert closure["point"] == pytest.approx(list(_C))
    assert closure["axis"] == pytest.approx([0.0, 0.0, 1.0])

    q, gap = _step_crank(monkeypatch, tmp_path, urdf, cfg, relay, 0.5)
    assert abs(q["base__rocker"]) > 0.1 and abs(q["crank__coupler"]) > 0.1
    assert gap < 1e-6


def test_unfolded_closure_keeps_its_ends(tmp_path, monkeypatch):
    urdf, cfg, relay = _export(tmp_path, "fb_plain")
    closure = cfg["closures"][0]
    assert (closure["link_a"], closure["link_b"]) == ("bracket", "rocker")
    _q, gap = _step_crank(monkeypatch, tmp_path, urdf, cfg, relay, 0.5)
    assert gap < 1e-6


def test_relay_refuses_a_closure_end_the_urdf_lacks(tmp_path, monkeypatch):
    urdf, cfg, relay = _export(tmp_path, "fb_stale", merge_fixed=True)
    cfg["closures"][0]["link_a"] = "bracket"        # a pre-fold name
    node_cls, _published, _js = _relay(monkeypatch, tmp_path, urdf, cfg,
                                       relay)
    with pytest.raises(ValueError, match="bracket"):
        node_cls()


def test_export_refuses_a_closure_end_the_urdf_lacks(tmp_path):
    pkg_dir = _four_bar_pkg(tmp_path, "fb_bad")
    with open(os.path.join(pkg_dir, "loop_closures.yaml"),
              encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["closures"][0]["link_b"] = "no_such_link"
    with pytest.raises(ValueError, match="no_such_link"):
        build_ros_description(pkg_dir, "fb_bad", ros_version=2,
                              loop_closures=cfg)
