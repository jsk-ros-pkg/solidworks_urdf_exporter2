"""The configuration ZIP of ``sw2robot PKG --export`` holds the robot
``build`` makes.

``--export`` used to render its URDF from the state alone: the joint
config's ``colors:`` and ``gazebo_sensors:`` were missing, the mass-only
links came from the sidecar beside the package (the normal robot's, also
for ``--variant``) and the loop closures were dropped, all without a word.
It now takes its inputs from :func:`core.package_inputs`, as
``--export-mujoco`` does.
"""
import dataclasses
import inspect
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest
import trimesh
import yaml
from test_loop_mimic import _comp, _graph, _hinge_z

from sw2robot.editor import cli, core
from sw2robot.exporter.export import build
from sw2robot.exporter.pipeline import RobotOutput
from sw2robot.exporter.ros_export import (
    _gz_sensor_elements,
    gz_sensors_from_config,
)

# a crank-rocker four-bar on the base (arm, coupler, plate), and a weight
# fixed to the base that the config makes mass-only
_A, _B, _C, _D = (0, 0, 0), (0.4, 0.4, 0), (1.2, 0.7, 0), (1.5, 0, 0)
_PARTS = {"base": _A, "arm": _A, "coupler": _B, "plate": _D,
          "weight": (0.1, -0.1, 0)}
_CONFIG = {"mass_only": ["weight"], "colors": {"arm": "#ff0000"},
           "gazebo_sensors": [{"name": "imu0", "type": "imu",
                               "link": "arm"}],
           "variants": {"whole": {"default": "no_expand"}}}


def _package(tmp_path, config=_CONFIG):
    pkg = tmp_path / "rig"
    (pkg / "meshes").mkdir(parents=True)
    comps = []
    for name, at in _PARTS.items():
        trimesh.creation.box((0.05, 0.05, 0.05)).export(
            pkg / "meshes" / f"{name}.stl")
        comp = _comp(name, at, fixed=name in ("base", "weight"))
        comp.mesh_file = f"meshes/{name}.stl"
        comps.append(comp)
    edges = [_hinge_z("base", "arm", _A), _hinge_z("arm", "coupler", _B),
             _hinge_z("plate", "base", _D), _hinge_z("coupler", "plate", _C)]
    _graph(comps, edges, ground=["base", "weight"]).save(
        str(pkg / "graph.json"))
    (pkg / "t.joints.yaml").write_text(yaml.safe_dump(config),
                                         encoding="utf-8", newline="\n")
    return pkg


def _zip(path):
    with zipfile.ZipFile(path) as zf:
        return {n: zf.read(n) for n in zf.namelist()}


def _one(files, suffix):
    (arc,) = [a for a in files if a.endswith(suffix)]
    return files[arc]


def _diffuse(dae):
    return re.search(rb"<diffuse>\s*<color>([^<]*)</color>", dae).group(1)


def _robot(urdf_bytes):
    """Links (mass) and joints (type, ends, origin) of a URDF."""
    root = ET.fromstring(urdf_bytes)
    links = {}
    for le in root.findall("link"):
        mass = le.find("inertial/mass")
        links[le.get("name")] = (round(float(mass.get("value")), 9)
                                 if mass is not None else None)
    joints = {}
    for je in root.findall("joint"):
        o = je.find("origin")
        joints[je.get("name")] = (
            je.get("type"), je.find("parent").get("link"),
            je.find("child").get("link"),
            tuple(round(float(v), 9) for v in (o.get("xyz") + " "
                                               + o.get("rpy")).split()))
    return links, joints


def _visual_mesh(urdf_bytes, link):
    root = ET.fromstring(urdf_bytes)
    le = next(le for le in root.findall("link") if le.get("name") == link)
    return le.find("visual/geometry/mesh").get("filename").rsplit("/", 1)[1]


@pytest.mark.parametrize("variant", [None, "whole"])
def test_the_export_zip_holds_the_robot_of_build(tmp_path, variant):
    pkg = _package(tmp_path)
    config = str(pkg / "t.joints.yaml")
    extra = ["--variant", variant] if variant else []
    cli.run([str(pkg), "--config", config, "--export",
             str(tmp_path / "out.zip"), *extra])
    got = _zip(tmp_path / "out.zip")
    build(str(pkg), config, ros_pkg=True, ros_version=2, variant=variant)
    stem = "t_whole" if variant else "t"
    ros = {str(p.relative_to(tmp_path)).replace("\\", "/"): p.read_bytes()
           for p in (tmp_path / f"{stem}_description").rglob("*")
           if p.is_file()}

    urdf, ros_urdf = _one(got, ".urdf"), _one(ros, ".urdf")
    links, joints = _robot(urdf)
    assert (links, joints) == _robot(ros_urdf)
    # the mass-only weight is folded into the base, its mass kept
    assert "weight" not in links
    # the coloured link is red, as in build's package
    dae = _one(got, "/" + _visual_mesh(urdf, "arm"))
    assert _diffuse(dae) == _diffuse(
        _one(ros, "/" + _visual_mesh(ros_urdf, "arm")))
    assert _diffuse(dae).split()[:3] == [b"1.0", b"0.0", b"0.0"]
    # the sensor is in the Gazebo half of the ros2_control xacro
    xacro = _one(got, "urdf/ros2_control.xacro").decode()
    assert '<sensor name="imu0" type="imu">' in xacro
    assert '<gazebo reference="arm">' in xacro
    ET.fromstring(xacro)
    # the loop closures in the ROS 2 package's file and format
    assert (_one(got, "config/loop_closures.yaml")
            == _one(ros, "config/loop_closures.yaml"))
    assert yaml.safe_load(_one(got, "config/loop_closures.yaml"))["closures"]


def test_a_variant_export_does_not_read_the_normal_robots_sidecar(tmp_path):
    pkg = _package(tmp_path)
    config = str(pkg / "t.joints.yaml")
    build(str(pkg), config)
    # the sidecar the normal build left names a link the variant keeps
    (pkg / "mass_only.yaml").write_text(yaml.safe_dump(["plate"]),
                                        encoding="utf-8", newline="\n")
    cli.run([str(pkg), "--config", config, "--variant", "whole",
             "--export", str(tmp_path / "out.zip")])
    links, _ = _robot(_one(_zip(tmp_path / "out.zip"), ".urdf"))
    assert "plate" in links and "weight" not in links


def test_what_cannot_be_carried_is_named(tmp_path, capsys):
    pkg = _package(tmp_path)
    state = core.import_module(str(pkg))
    inputs = core.package_inputs(str(pkg))
    assert set(inputs) == set(core.PACKAGE_INPUTS.values()) | {"colors"}
    capsys.readouterr()
    core.export_ros_package(state, tmp_path / "out.zip",
                            export_options={"include_gazebo": False},
                            **inputs)
    out = capsys.readouterr().out
    assert "imu0" in out and "include_gazebo" in out
    assert "loop_closure_relay" in out


def test_a_renamed_link_takes_its_sensor_and_colour_along(tmp_path):
    pkg = _package(tmp_path)
    state = core.import_module(str(pkg))
    core.rename_link(state, "arm", "crank")
    core.export_ros_package(state, tmp_path / "out.zip",
                            **core.package_inputs(str(pkg)))
    got = _zip(tmp_path / "out.zip")
    urdf = _one(got, ".urdf")
    assert "crank" in _robot(urdf)[0]
    assert b'<gazebo reference="crank">' in _one(got, "ros2_control.xacro")
    dae = _one(got, "/" + _visual_mesh(urdf, "crank"))
    assert _diffuse(dae).split()[:3] == [b"1.0", b"0.0", b"0.0"]
    closures = yaml.safe_load(_one(got, "config/loop_closures.yaml"))
    ends = {e for c in closures["closures"] for e in (c["link_a"],
                                                      c["link_b"])}
    assert "arm" not in ends


def test_a_contact_sensor_names_gazebos_collisions_without_a_prefix():
    # the ZIP's xacro is no macro: an expression with `prefix` in it, as the
    # ROS 2 package writes for a folded link named after its parent, would
    # stop xacro with "name 'prefix' is not defined"
    def link(name, *collisions):
        return f'<link name="{name}">' + "".join(
            f'<collision name="{c}"><geometry><box size="1 1 1"/></geometry>'
            "</collision>" for c in collisions) + "</link>"

    urdf = ('<robot name="r">' + link("arm", "arm_shell")
            + link("arm_tip", "arm_tip_a", "arm_tip_b")
            + '<joint name="j" type="fixed"><parent link="arm"/>'
              '<child link="arm_tip"/></joint></robot>')
    sensors = gz_sensors_from_config(
        [{"name": "touch", "type": "contact", "link": "arm_tip"}])
    placements = {"touch": {"collisions": ["arm_tip_a"]}}

    def collisions(**kwargs):
        (sensor, *_) = _gz_sensor_elements(urdf, sensors, placements, **kwargs)
        return [c.text for c in sensor.iter("collision")]

    (plain,) = collisions(prefix="")
    assert "prefix" not in plain
    (macro,) = collisions()
    # what the macro's expression gives with an empty prefix
    assert plain == eval(macro[2:-1], {"prefix": ""})


def test_every_robot_output_field_reaches_a_package_or_is_build_only():
    fields = {f.name for f in dataclasses.fields(RobotOutput)}
    assert fields == set(core.PACKAGE_INPUTS) | set(core.BUILD_ONLY_OUTPUTS)
    params = inspect.signature(core.export_ros_package).parameters
    for keyword in core.PACKAGE_INPUTS.values():
        assert keyword in params, keyword


@pytest.mark.parametrize("example", ["fingertip", "quadruped"])
def test_without_those_settings_the_zip_is_as_before(tmp_path, example):
    src = Path(__file__).resolve().parent.parent / "examples" / example
    pkg = tmp_path / example
    shutil.copytree(src, pkg)
    state = core.import_module(str(pkg))
    before = _zip(core.export_ros_package(state, tmp_path / "before.zip"))
    after = _zip(core.export_ros_package(state, tmp_path / "after.zip",
                                         **core.package_inputs(str(pkg))))
    assert after == before
