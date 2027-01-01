"""Every field of the package options reaches its writer from each entry
point that offers it (sw2robot.exporter.package_options).

A field added to an options class and not handed on by an entry point fails
here, unless the entry point's ``NOT_OFFERED`` names it."""
import contextlib
import dataclasses
import io
import sys
from urllib.parse import parse_qs

import numpy as np
import pytest

from sw2robot.exporter import export as export_mod
from sw2robot.exporter import mjcf_export, ros_export
from sw2robot.exporter.package_options import (
    IsaacOptions,
    MeshOptions,
    MujocoOptions,
    PackageOptions,
    RosOptions,
)

TARGETS = {"mesh": MeshOptions, "ros": RosOptions, "isaac": IsaacOptions,
           "mujoco": MujocoOptions}


def _fields():
    return [(target, f.name) for target, cls in TARGETS.items()
            for f in dataclasses.fields(cls)]


def _other(cls, name):
    """A value of field ``name`` of ``cls`` other than its default."""
    default = cls.__dataclass_fields__[name].default
    if isinstance(default, bool):
        return not default
    if name == "version":
        return 2
    if name in ("kp", "armature"):
        return default + 1.5
    if name == "kv":
        return 3.0
    choices = {"collision": "hull", "coacd_quality": "fine",
               "visual_format": "glb", "collision_format": "obj",
               "glb_up": "y", "actuator": "velocity",
               "mesh_dir": "urdf/mesh"}
    return choices.get(name, f"{name.replace('_', '')}x")


def _changed(target, name):
    """PackageOptions with every target on and field ``name`` of ``target``
    off its default."""
    parts = {t: cls() for t, cls in TARGETS.items()}
    cls = TARGETS[target]
    parts[target] = cls(**{name: _other(cls, name)})
    return PackageOptions(**parts)


def _get(options, target, name):
    return getattr(getattr(options, target), name)


# ------------------------------------------------ build() / export() keywords
# fields the keywords of build() / export() have no own keyword for: MuJoCo
# takes the shared collision / coacd_quality and always merges fixed links
BUILD_NOT_OFFERED = {("mujoco", "collision"), ("mujoco", "coacd_quality"),
                     ("mujoco", "merge_fixed")}


@pytest.mark.parametrize("target,name", _fields())
def test_build_keywords_carry_each_field(target, name):
    if (target, name) in BUILD_NOT_OFFERED:
        pytest.skip("not offered by build()")
    options = _changed(target, name)
    back = PackageOptions.from_build_kwargs(**options.to_build_kwargs())
    assert _get(back, target, name) == _get(options, target, name)


# ---------------------------------------------------------- the build itself
def _package(tmp_path):
    """A small package made in code: a base and an arm, no meshes."""
    from sw2robot.exporter.state import ComponentState, GraphState

    def comp(name, z):
        w = np.eye(4)
        w[2, 3] = z
        return ComponentState(name=name, link_name=name.replace("-", "_"),
                              world=[float(x) for x in w.flatten()],
                              sw_mass=0.1)

    pkg = tmp_path / "robot"
    pkg.mkdir()
    GraphState(robot_name="robot", source_assembly="robot.SLDASM",
               components=[comp("base-1", 0.0), comp("arm-1", 0.1)],
               edges=[], ground=["base-1"]).save(str(pkg / "graph.json"))
    return pkg


@pytest.fixture
def seen(monkeypatch):
    """What reaches the writers: the options the ROS / Isaac rebuild
    (build_ros_description) and the MuJoCo package get."""
    got = {"ros": [], "mujoco": []}

    def ros(pkg_dir, robot_name, **kwargs):
        got["ros"].append(kwargs["options"])
        return []

    def mujoco(pkg_dir, robot_name, out_root, opts, **kwargs):
        got["mujoco"].append(opts)

    monkeypatch.setattr(ros_export, "build_ros_description", ros)
    monkeypatch.setattr(ros_export, "_write_files", lambda *a: None)
    monkeypatch.setattr(mjcf_export, "_produce_mjcf_package", mujoco)
    return got


@pytest.mark.parametrize("target,name", _fields())
def test_build_hands_each_field_to_its_writer(tmp_path, seen, target, name):
    """build(options=...) gives the ROS writer the mesh and ROS options,
    the Isaac writer its name and the mesh options it uses, and the MuJoCo
    writer the MuJoCo options, whole."""
    options = _changed(target, name)
    with contextlib.redirect_stdout(io.StringIO()):
        export_mod.build(str(_package(tmp_path)), check_geometry=False,
                         options=options)
    ros_opts, isaac_opts = seen["ros"]
    [mujoco_opts] = seen["mujoco"]
    want = _get(options, target, name)
    if target == "mujoco":
        assert getattr(mujoco_opts, name) == want
    elif target == "ros":
        expect = want if name != "pkg_name" else "pkgnamex"
        assert getattr(ros_opts.ros, name) == expect
    elif target == "isaac":
        assert isaac_opts.ros.pkg_name == want
    else:
        assert getattr(ros_opts.mesh, name) == want
        # Isaac Sim writes its own mesh formats and no ROS-only mesh options
        if name not in ("visual_format", "collision_format", "glb_up",
                        "combine_link_meshes", "share_part_meshes"):
            assert getattr(isaac_opts.mesh, name) == want


def test_options_and_their_keywords_are_not_both_taken(tmp_path):
    with pytest.raises(TypeError, match="not both"):
        export_mod.build(str(_package(tmp_path)), collision="hull",
                         options=PackageOptions())


# ------------------------------------------------------------ command lines
# what each command line does not offer today
CLI_NOT_OFFERED = {
    "build": {("mesh", "merge_fixed"), ("mesh", "glb_up"),
              ("isaac", "pkg_name")},
    "export": set(),
}
CLI_FLAGS = [("--ros2",), ("--ros-pkg-name", "pkgnamex"),
             ("--ros-urdf-name", "u"), ("--ros-robot-name", "r"),
             ("--ros-mesh-dir", "urdf/mesh"), ("--combine-link-meshes",),
             ("--share-part-meshes",), ("--visual-format", "glb"),
             ("--collision-format", "obj"), ("--glb-up", "y"), ("--isaac",),
             ("--isaac-pkg-name", "i"), ("--collision", "hull"),
             ("--coacd-quality", "fine"), ("--merge-fixed",), ("--mujoco",),
             ("--mujoco-pkg-name", "m"), ("--mujoco-name", "n"),
             ("--mujoco-fixed-base",), ("--mujoco-actuator", "velocity"),
             ("--mujoco-kp", "1"), ("--mujoco-kv", "2"),
             ("--mujoco-armature", "3"), ("--mujoco-self-collision",),
             ("--mujoco-no-backemf-damping",)]


@pytest.mark.parametrize("command", ["build", "export"])
def test_command_lines_carry_each_field(monkeypatch, command):
    """Every option flag set: each field of the options build() gets is off
    its default, but for the ones this command line does not offer."""
    from sw2robot.exporter import build as build_cli

    module = build_cli if command == "build" else export_mod
    calls = []
    monkeypatch.setattr(module, command,
                        lambda *args, **kwargs: calls.append(kwargs))
    offered = module.parser()._option_string_actions
    argv = [a for flag in CLI_FLAGS if flag[0] in offered for a in flag]
    monkeypatch.setattr(sys, "argv", [command, "pkg", *argv])
    module.main()
    [kwargs] = calls
    package_keys = set(PackageOptions().to_build_kwargs())
    got = PackageOptions.from_build_kwargs(
        **{k: v for k, v in kwargs.items() if k in package_keys})
    for target, name in _fields():
        if (target, name) in BUILD_NOT_OFFERED | CLI_NOT_OFFERED[command]:
            continue
        assert _get(got, target, name) != TARGETS[target]().__getattribute__(
            name), (command, target, name)


# ------------------------------------------------------------ editor query
# what the editor's /api/export/zip query does not offer today
EDITOR_NOT_OFFERED = {
    "ros": {("mesh", "glb_up"), ("mesh", "share_part_meshes")},
    "mujoco": {("mujoco", "merge_fixed"), ("mujoco", "actuator"),
               ("mujoco", "kv"), ("mujoco", "self_collision"),
               ("mujoco", "backemf_damping")},
}
EDITOR_QUERY = {
    "ros": "ros=2&meshes=glb&colfmt=obj&collision=hull&cquality=fine"
           "&mergefixed=1&combine_link_meshes=1&name=pkgnamex&urdf=u"
           "&robotname=r&meshdir=urdf/mesh",
    "mujoco": "target=mujoco&collision=hull&cquality=fine&name=m&urdf=n"
              "&fixedbase=1&armature=3&kp=1",
}
EDITOR_FIELDS = {"ros": ("mesh", "ros"), "mujoco": ("mujoco",)}


@pytest.mark.parametrize("target", ["ros", "mujoco"])
def test_editor_query_carries_each_field(tmp_path, monkeypatch, target):
    """The editor's query parser makes one options object, and the export
    hands it whole to the writer."""
    from sw2robot.editor.server import export as server_export

    class Open:
        pkg_dir = str(tmp_path)
        urdf_rel = "urdf/robot.urdf"
        robot_name = "robot"

    monkeypatch.setattr(server_export, "_cad_mode", lambda pkg: True)
    params, err = server_export._parse_export_query(
        Open, parse_qs(EDITOR_QUERY[target]))
    assert err is None
    options = params["options"]
    for part, name in _fields():
        if part not in EDITOR_FIELDS[target] \
                or (part, name) in EDITOR_NOT_OFFERED[target]:
            continue
        assert _get(options, part, name) != TARGETS[part]().__getattribute__(
            name), (part, name)
    handed = []
    monkeypatch.setattr(server_export, "_export_zip",
                        lambda *a, **kw: handed.append(kw["options"]) or
                        ("p", b""))
    monkeypatch.setattr(server_export, "_export_mjcf_zip",
                        lambda *a, **kw: handed.append(kw["options"]) or
                        ("p", b""))
    server_export._export_target(str(tmp_path), "robot", None, params)
    assert handed == [options]


# ------------------------------------------------------- the sw2robot CLI
def test_sw2robot_cli_carries_its_mujoco_options(monkeypatch, tmp_path):
    from sw2robot.editor import cli, core

    class State:
        robot_name = "robot"
        joints = ()
        root_link = "base"

        def movable_joints(self):
            return []

    handed = []
    monkeypatch.setattr(core, "import_module", lambda *a, **kw: State())
    monkeypatch.setattr(core, "package_inputs", lambda *a, **kw: {})
    monkeypatch.setattr(core, "export_mjcf_package",
                        lambda state, dest, **kw: handed.append(kw["options"]))
    with contextlib.redirect_stdout(io.StringIO()):
        cli.run([str(tmp_path), "--export-mujoco", str(tmp_path / "out"),
                 "--mujoco-fixed-base", "--mujoco-collision", "hull",
                 "--mujoco-armature", "3"])
    [options] = handed
    assert options.mujoco == MujocoOptions(collision="hull",
                                           floating_base=False, armature=3.0)


def test_an_export_param_without_an_option_is_refused():
    from sw2robot.editor.server.export import _params_options

    with pytest.raises(TypeError, match="share_part_meshes"):
        _params_options({"target": "ros", "share_part_meshes": True})
    with pytest.raises(TypeError, match="ros_version"):
        _params_options({"target": "mujoco", "ros_version": 2})


def test_the_exporter_does_not_import_the_editor():
    """The editor is built on the exporter, never the other way round."""
    import re
    from pathlib import Path

    exporter = Path(export_mod.__file__).parent
    importing = [str(f.relative_to(exporter)) for f in exporter.rglob("*.py")
                 if re.search(r"^\s*(from|import) (sw2robot|\.\.+)\.?editor",
                              f.read_text(encoding="utf-8"), re.M)]
    assert importing == []
