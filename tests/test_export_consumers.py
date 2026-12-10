"""Every output format, read by the tool that actually consumes it.

Each case builds one checked-in example (optionally one of its build variants)
through one code path -- the ``build`` CLI's :func:`export.build`, or the
editor's ZIP export -- with one set of export options, and hands every file it
wrote to its real consumer:

- every ``.urdf``: ``check_urdf`` (urdfdom), and every ``<mesh filename>``
  resolves (``package://`` or relative) to a non-empty file trimesh reads as
  geometry
- every ``.xacro`` that makes a robot: ``xacro`` (ROS 2), for the argument sets
  the package's own launch files pass, then ``check_urdf`` on the result
- every ``package.xml``: ``catkin_pkg`` (the parser catkin and colcon use)
- every ``launch/*.launch.py``: the ROS 2 ``launch`` loader
- ``config/ros2_controllers.yaml``: names only joints the control URDF moves
- every MJCF: MuJoCo compiles it and :func:`sim_check.simulate` runs it
- every XML-shaped file (``.xml .urdf .xacro .srdf .sdf``)
  parses as one XML document, and every ``.yaml`` parses as YAML -- the floor
  every one of their consumers stands on

The oracle: an output that its consumer refuses is a bug, whatever the exit
code of the export was.  A consumer that is not installed skips its part with
the reason, unless ``SW2ROBOT_REQUIRE_EXTRAS`` names it (``check_urdf``,
``xacro``, ``ros2launch``, ``mujoco``, ``catkin_pkg``), where its absence fails.

The CI set covers each example and variant with two option rows and the
editor's two ZIP targets; the remaining rows (every visual format x every
collision mode) are marked ``slow`` -- run them with ``pytest -m slow``.
"""
from __future__ import annotations

import ast
import glob
import importlib
import io
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field

import pytest
import yaml

EXAMPLES_DIR = os.path.join(os.path.dirname(__file__), "..", "examples")
# extracts of the classic ROS URDF-exporter sample assemblies: graph.json +
# meshes and no joint config, so every limit and gain takes its default
ROS_EXAMPLES_DIR = os.path.join(os.path.dirname(__file__), "fixtures",
                                "ros_examples")
# the SolidWorks add-in's own URDF, kept beside each fixture for comparison;
# an input, not an output, so it is left out of the copied package
FIXTURE_INPUTS = ("addin.urdf",)


def _graph_dirs(root):
    return sorted(d for d in os.listdir(root)
                  if os.path.exists(os.path.join(root, d, "graph.json")))


# target name -> source package directory
SOURCES = {ex: os.path.join(EXAMPLES_DIR, ex) for ex in _graph_dirs(
    EXAMPLES_DIR)}
SOURCES.update({ex: os.path.join(ROS_EXAMPLES_DIR, ex)
                for ex in _graph_dirs(ROS_EXAMPLES_DIR)})
EXAMPLES = sorted(SOURCES)


def _config_path(src, example):
    """The example's joint config, or None when it has none."""
    path = os.path.join(src, f"{example}.joints.yaml")
    return path if os.path.exists(path) else None


def _robot_name(src):
    with open(os.path.join(src, "graph.json"), encoding="utf-8") as f:
        return json.load(f)["robot_name"]


def _variants(example):
    path = _config_path(SOURCES[example], example)
    if path is None:
        return []
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return sorted((cfg.get("variants") or {}).keys())


TARGETS = [(ex, None) for ex in EXAMPLES] + [
    (ex, v) for ex in EXAMPLES for v in _variants(ex)]

# build() option rows.  Together the rows take every value of every axis;
# the first two run in CI for every target, the rest are `slow`.
FAST_ROWS = [
    {"ros_pkg": True, "ros_version": 2, "visual_format": "dae",
     "collision": "copy", "merge_fixed": False, "isaac": True,
     "mujoco": True, "mujoco_fixed_base": False},
    {"ros_pkg": True, "ros_version": 1, "visual_format": "stl",
     "collision": "hull", "merge_fixed": True, "isaac": False,
     "mujoco": True, "mujoco_fixed_base": True},
]
SLOW_ROWS = [
    {"ros_pkg": True, "ros_version": 2, "visual_format": "glb",
     "collision": "box", "merge_fixed": True, "isaac": True,
     "mujoco": True, "mujoco_fixed_base": False, "glb_up": "y"},
    {"ros_pkg": True, "ros_version": 1, "visual_format": "dae",
     "collision": "cylinder", "merge_fixed": False, "isaac": False,
     "mujoco": True, "mujoco_fixed_base": True},
    {"ros_pkg": True, "ros_version": 2, "visual_format": "stl",
     "collision": "sphere", "merge_fixed": False, "isaac": True,
     "mujoco": False},
    {"ros_pkg": True, "ros_version": 2, "visual_format": "dae",
     "collision": "primitive", "merge_fixed": True, "isaac": False,
     "mujoco": True, "mujoco_fixed_base": False},
]
# editor ZIP export query params (webserver._parse_export_query's result)
FAST_EDITOR = [
    {"target": "ros", "visual_fmt": "dae", "collision_fmt": "stl",
     "ros_version": 2, "collision": "copy", "merge_fixed": False},
    {"target": "mujoco", "collision": "copy", "floating_base": True},
]
SLOW_EDITOR = [
    {"target": "ros", "visual_fmt": "glb", "collision_fmt": "glb",
     "ros_version": 1, "collision": "hull", "merge_fixed": True},
    {"target": "ros", "visual_fmt": "stl", "collision_fmt": "stl",
     "ros_version": 2, "collision": "box", "merge_fixed": True,
     "mesh_dir": "urdf/mesh"},
    {"target": "mujoco", "collision": "hull", "floating_base": False},
]


def _row_id(row):
    return "-".join(f"{k}={v}" for k, v in row.items()
                    if k not in ("ros_pkg",))


def _target_id(target):
    ex, variant = target
    return ex if variant is None else f"{ex}@{variant}"


def _cases(targets, rows, mark=None):
    out = []
    for t in targets:
        for r in rows:
            marks = [mark] if mark else []
            out.append(pytest.param(t, r, marks=marks,
                                    id=f"{_target_id(t)}:{_row_id(r)}"))
    return out


# ---------------------------------------------------------------- consumers

def _required(name):
    return name in os.environ.get("SW2ROBOT_REQUIRE_EXTRAS", "").split(",")


def _ros_setup():
    """The ROS 2 setup.bash to source for xacro / launch, or None: the one
    ``SW2ROBOT_ROS_SETUP`` names, else a ``/opt/ros/<distro>`` whose
    ros_environment says ROS_VERSION=2 (a ROS 1 install may sit beside it)."""
    env = os.environ.get("SW2ROBOT_ROS_SETUP")
    if env:
        return env
    for setup in sorted(glob.glob("/opt/ros/*/setup.bash")):
        hook = os.path.join(os.path.dirname(setup), "share", "ros_environment",
                            "environment", "1.ros_version.sh")
        if os.path.exists(hook) and "ROS_VERSION=2" in open(hook).read():
            return setup
    return None


@dataclass
class Consumers:
    check_urdf: str | None = None
    ros_setup: str | None = None
    xacro: bool = False
    ros2launch: bool = False
    mujoco: object = None
    catkin_pkg: object = None
    skipped: dict = field(default_factory=dict)


def _ros_env():
    """This environment without the test's virtualenv: ROS's own python3 must
    run its launch package, not the interpreter running pytest."""
    env = dict(os.environ)
    venv = env.pop("VIRTUAL_ENV", None)
    own = {os.path.dirname(sys.executable)}
    if venv:
        own.add(os.path.join(venv, "bin"))
    env["PATH"] = os.pathsep.join(
        p for p in env.get("PATH", "").split(os.pathsep) if p not in own)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return env


def _ros_has(setup, probe):
    cmd = f"source {setup} >/dev/null 2>&1 && {probe}"
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True,
                       env=_ros_env())
    return r.returncode == 0


_CONSUMERS = None


def consumers():
    global _CONSUMERS
    if _CONSUMERS is not None:
        return _CONSUMERS
    c = Consumers()
    c.check_urdf = shutil.which("check_urdf")
    if not c.check_urdf:
        c.skipped["check_urdf"] = "check_urdf (urdfdom) not on PATH"
    c.ros_setup = _ros_setup()
    if c.ros_setup:
        c.xacro = _ros_has(c.ros_setup, "command -v xacro")
        c.ros2launch = _ros_has(
            c.ros_setup,
            "python3 -c 'import launch.launch_description_sources, "
            "ament_index_python'")
    if not c.xacro:
        c.skipped["xacro"] = f"no xacro in a ROS setup ({c.ros_setup})"
    if not c.ros2launch:
        c.skipped["ros2launch"] = f"no ROS 2 launch package ({c.ros_setup})"
    for mod in ("mujoco", "catkin_pkg"):
        try:
            setattr(c, mod, importlib.import_module(
                "catkin_pkg.package" if mod == "catkin_pkg" else mod))
        except ImportError as e:
            c.skipped[mod] = f"python module {mod} missing: {e}"
    for name in c.skipped:
        if _required(name):
            raise RuntimeError(f"SW2ROBOT_REQUIRE_EXTRAS needs {name}: "
                               f"{c.skipped[name]}")
    _CONSUMERS = c
    return c


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def _check_urdf(path):
    """None when urdfdom accepts ``path``, else its complaint."""
    c = consumers()
    if not c.check_urdf:
        return None
    r = _run([c.check_urdf, path])
    if r.returncode != 0:
        msg = (r.stderr + r.stdout).strip().splitlines()
        return f"check_urdf refuses {path}: " + " | ".join(msg[-4:])
    return None


def _package_dirs(root):
    """``{ros package name: dir}`` for every package under ``root`` (by
    package.xml name, else by directory name for package-less outputs)."""
    out = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        if "package.xml" in filenames:
            tree = ET.parse(os.path.join(dirpath, "package.xml"))
            out[tree.findtext("name")] = dirpath
    for d in os.listdir(root):
        p = os.path.join(root, d)
        if os.path.isdir(p):
            out.setdefault(d, p)
    return out


def _resolve(url, urdf_path, packages):
    if url.startswith("package://"):
        pkg, _, rel = url[len("package://"):].partition("/")
        base = packages.get(pkg)
        if base is None:
            return None, f"package://{pkg} is not a package that was written"
        return os.path.join(base, rel), None
    if url.startswith("file://"):
        return url[len("file://"):], None
    return os.path.join(os.path.dirname(urdf_path), url), None


def _mesh_problems(urdf_path, packages, cache):
    import trimesh
    problems = []
    root = ET.parse(urdf_path).getroot()
    for mesh in root.iter("mesh"):
        url = mesh.get("filename")
        path, err = _resolve(url, urdf_path, packages)
        if err:
            problems.append(f"{urdf_path}: {url}: {err}")
            continue
        if not os.path.isfile(path):
            problems.append(f"{urdf_path}: {url}: no such file {path}")
            continue
        if os.path.getsize(path) == 0:
            problems.append(f"{urdf_path}: {url}: empty file")
            continue
        if path in cache:
            if cache[path]:
                problems.append(f"{urdf_path}: {url}: {cache[path]}")
            continue
        why = None
        try:
            loaded = trimesh.load(path, force="mesh")
            if len(getattr(loaded, "faces", [])) == 0:
                why = "trimesh reads no faces"
        except Exception as e:      # the reader's refusal is the finding
            why = f"trimesh cannot read it: {e!r}"
        cache[path] = why
        if why:
            problems.append(f"{urdf_path}: {url}: {why}")
    return problems


def _xacro_arg_sets(pkg_dir, xacro_rel):
    """The xacro argument sets the package's launch files pass to
    ``xacro_rel``: always the defaults, plus every launch file's
    ``XACRO_ARGS`` / launch argument default for an argument the xacro
    declares (``<xacro:arg name=...>``)."""
    with open(os.path.join(pkg_dir, xacro_rel), encoding="utf-8") as f:
        declared = {a.get("name") for a in ET.fromstring(f.read()).iter(
            "{http://ros.org/wiki/xacro}arg")}
    sets = [{}]
    for lf in sorted(glob.glob(os.path.join(pkg_dir, "launch", "*.py"))):
        with open(lf, encoding="utf-8") as f:
            src = f.read()
        if os.path.basename(xacro_rel) not in src:
            continue
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                    getattr(t, "id", None) == "XACRO_ARGS"
                    for t in node.targets):
                given = ast.literal_eval(node.value)
                sets.append({k: v for k, v in given.items() if k in declared})
            # DeclareLaunchArgument("plugin", default_value="...")
            if isinstance(node, ast.Call) and node.args \
                    and isinstance(node.args[0], ast.Constant):
                for kw in node.keywords:
                    if kw.arg == "default_value" \
                            and isinstance(kw.value, ast.Constant) \
                            and node.args[0].value in declared:
                        sets.append({node.args[0].value: kw.value.value})
    unique = []
    for s in sets:
        if s not in unique:
            unique.append(s)
    return unique


def _ament_prefix(out_root, packages, tmp):
    """A throwaway ament prefix that indexes the written packages, so
    ``$(find pkg)`` and ``get_package_share_directory`` resolve them."""
    prefix = os.path.join(tmp, "ament_prefix")
    index = os.path.join(prefix, "share", "ament_index", "resource_index",
                         "packages")
    os.makedirs(index, exist_ok=True)
    for name, d in packages.items():
        if not os.path.exists(os.path.join(d, "package.xml")):
            continue
        open(os.path.join(index, name), "w").close()
        link = os.path.join(prefix, "share", name)
        if not os.path.exists(link):
            os.symlink(os.path.abspath(d), link)
    return prefix


def _ros_bash(setup, prefix, cmd):
    return _run(["bash", "-c",
                 f"source {setup} >/dev/null 2>&1 && "
                 f"export AMENT_PREFIX_PATH={prefix}:$AMENT_PREFIX_PATH && "
                 f"{cmd}"], env=_ros_env())


def _movable_joints(urdf_text):
    root = ET.fromstring(urdf_text)
    return {j.get("name") for j in root.findall("joint")
            if j.get("type") not in ("fixed", "floating", "planar")}


LAUNCH_LOADER = r"""
import sys
from launch import LaunchContext
from launch.launch_description_sources import PythonLaunchDescriptionSource
bad = 0
for path in sys.argv[1:]:
    try:
        PythonLaunchDescriptionSource(path).get_launch_description(
            LaunchContext())
    except Exception as e:
        bad += 1
        print(f"{path}: {e!r}")
sys.exit(1 if bad else 0)
"""


def _ros_problems(pkg_dir, packages, tmp):
    """package.xml, xacro, launch and controller-config problems of one ROS
    package directory."""
    c = consumers()
    problems = []
    manifest = os.path.join(pkg_dir, "package.xml")
    if c.catkin_pkg is not None:
        try:
            c.catkin_pkg.parse_package(manifest)
        except Exception as e:
            problems.append(f"catkin_pkg refuses {manifest}: {e}")
    xacros = sorted(glob.glob(os.path.join(pkg_dir, "**", "*.xacro"),
                              recursive=True))
    launches = sorted(glob.glob(os.path.join(pkg_dir, "launch",
                                             "*.launch.py")))
    if not (xacros or launches):
        return problems
    prefix = _ament_prefix(os.path.dirname(pkg_dir), packages, tmp)
    control_urdfs = []
    if c.xacro:
        for x in xacros:
            text = open(x, encoding="utf-8").read()
            if "<link" not in text and ":=" not in text and "xacro:include" \
                    not in text:
                continue            # a macro-only file: nothing to expand
            for args in _xacro_arg_sets(pkg_dir, os.path.relpath(x, pkg_dir)):
                argv = " ".join(f"'{k}:={v}'" for k, v in args.items())
                r = _ros_bash(c.ros_setup, prefix, f"xacro '{x}' {argv}")
                if r.returncode != 0:
                    problems.append(f"xacro refuses {x} {argv}: "
                                    + r.stderr.strip()[-400:])
                    continue
                if "<link" not in r.stdout:
                    continue        # the macro file alone defines no robot
                out = os.path.join(tmp, "xacro_out.urdf")
                with open(out, "w", encoding="utf-8") as f:
                    f.write(r.stdout)
                why = _check_urdf(out)
                if why:
                    problems.append(f"{x} {argv} expands to a URDF that "
                                    + why)
                control_urdfs.append(r.stdout)
    if c.ros2launch and launches:
        r = _ros_bash(c.ros_setup, prefix,
                      "python3 -c " + _shquote(LAUNCH_LOADER) + " "
                      + " ".join(f"'{p}'" for p in launches))
        if r.returncode != 0:
            problems.append("ROS 2 launch cannot load: "
                            + (r.stdout + r.stderr).strip()[-600:])
    ctl = os.path.join(pkg_dir, "config", "ros2_controllers.yaml")
    if os.path.exists(ctl) and control_urdfs:
        with open(ctl, encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
        movable = set().union(*(_movable_joints(u) for u in control_urdfs))
        for ctrl, body in doc.items():
            params = (body or {}).get("ros__parameters") or {}
            for j in params.get("joints") or []:
                if j not in movable:
                    problems.append(f"{ctl}: controller {ctrl} names joint "
                                    f"{j!r}, which no control URDF moves")
    return problems


def _shquote(s):
    return "'" + s.replace("'", "'\"'\"'") + "'"


def _mjcf_problems(mjcf_dir):
    c = consumers()
    if c.mujoco is None:
        return []
    from sw2robot.exporter.sim_check import simulate
    problems = []
    xmls = sorted(glob.glob(os.path.join(mjcf_dir, "**", "*.xml"),
                            recursive=True))
    if not xmls:
        return [f"{mjcf_dir}: no MJCF written"]
    for x in xmls:
        report = simulate(x, seconds=0.5)
        for f in report["findings"]:
            f = f if isinstance(f, dict) else f.__dict__
            if f.get("severity") == "error":
                problems.append(f"MuJoCo: {x}: {f.get('code')}: "
                                f"{f.get('message')}")
    return problems


XML_SUFFIXES = (".xml", ".urdf", ".xacro", ".srdf", ".sdf")


def _parse_problems(out_root):
    """Files that are not even one well-formed XML document / YAML stream."""
    problems = []
    for dirpath, _, filenames in os.walk(out_root):
        for fn in sorted(filenames):
            path = os.path.join(dirpath, fn)
            try:
                if fn.endswith(XML_SUFFIXES):
                    ET.parse(path)
                elif fn.endswith((".yaml", ".yml")):
                    with open(path, encoding="utf-8") as f:
                        list(yaml.safe_load_all(f))
            except (ET.ParseError, yaml.YAMLError) as e:
                problems.append(f"not parseable: {path}: "
                                + str(e).splitlines()[0])
    return problems


def consumer_problems(out_root, tmp):
    """Every problem a consumer reports for the files under ``out_root``."""
    packages = _package_dirs(out_root)
    problems = _parse_problems(out_root)
    cache = {}
    for urdf in sorted(glob.glob(os.path.join(out_root, "**", "*.urdf"),
                                 recursive=True)):
        why = _check_urdf(urdf)
        if why:
            problems.append(why)
        problems += _mesh_problems(urdf, packages, cache)
    for manifest in sorted(glob.glob(os.path.join(out_root, "**",
                                                  "package.xml"),
                                     recursive=True)):
        problems += _ros_problems(os.path.dirname(manifest), packages, tmp)
    for mjcf_dir in sorted(glob.glob(os.path.join(out_root, "*_mjcf"))):
        problems += _mjcf_problems(mjcf_dir)
    return problems


def _fail_with(problems, what):
    skipped = consumers().skipped
    note = (f"\n(not run: {json.dumps(skipped)})" if skipped else "")
    assert not problems, (f"{what}: {len(problems)} consumer refusal(s):\n  "
                          + "\n  ".join(problems) + note)


# ---------------------------------------------------------------- producers

def _copy_example(example, tmp):
    out_root = os.path.join(tmp, "out")
    os.makedirs(out_root)
    pkg = os.path.join(out_root, example)
    shutil.copytree(SOURCES[example], pkg,
                    ignore=shutil.ignore_patterns("cad", "rl", "*.md",
                                                  "build_cad.py",
                                                  *FIXTURE_INPUTS))
    return out_root, pkg


def build_target(target, row, tmp):
    """Run :func:`export.build` (what the ``build`` CLI calls) for one case;
    return the directory the packages were written into."""
    from sw2robot.exporter.export import build
    example, variant = target
    out_root, pkg = _copy_example(example, tmp)
    build(pkg, config_path=_config_path(pkg, example), variant=variant, **row)
    return out_root


def editor_export(target, params, tmp):
    """Run the editor's ZIP export (``/api/export/zip``) for one case; return
    the directory the ZIP was unpacked into, next to the built package."""
    from sw2robot.editor import webserver
    from sw2robot.exporter.export import build
    example, variant = target
    out_root, pkg = _copy_example(example, tmp)
    build(pkg, config_path=_config_path(pkg, example))
    robot_name = _robot_name(pkg)
    urdf_rel = os.path.join("urdf", f"{robot_name}.urdf")
    params = dict(params, variant=variant or "")
    robot, params = webserver._variant_export_params(pkg, urdf_rel,
                                                     robot_name, params)
    colors = webserver._read_colors(pkg, urdf_rel)
    _, data = webserver._export_target(pkg, robot, colors, params)
    zip_root = os.path.join(tmp, "zip")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(zip_root)
    return zip_root


def headless_export(target, tmp):
    """Run the headless editor CLI (``sw2robot <pkg> --export ZIP
    --export-mujoco DIR [--variant V]``) in-process; return the directory
    holding the unpacked ZIP and the MuJoCo package."""
    from sw2robot.editor import cli
    example, variant = target
    _, pkg = _copy_example(example, tmp)
    dest = os.path.join(tmp, "headless")
    zip_path = os.path.join(tmp, "config.zip")
    argv = [pkg, "--export", zip_path, "--export-mujoco", dest]
    config = _config_path(pkg, example)
    if config:
        argv += ["--config", config]
    if variant:
        argv += ["--variant", variant]
    cli.main(argv)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(os.path.join(dest, "zip"))
    return dest


# ---------------------------------------------------------------- tests

def test_consumers_available():
    """Says which consumers this run could not use (they skip their part)."""
    skipped = consumers().skipped
    if skipped:
        pytest.skip("consumers not installed: " + json.dumps(skipped))


@pytest.mark.parametrize(("target", "row"),
                         _cases(TARGETS, FAST_ROWS)
                         + _cases(TARGETS, SLOW_ROWS, pytest.mark.slow))
def test_build_outputs_are_accepted(target, row, tmp_path):
    out_root = build_target(target, row, str(tmp_path))
    _fail_with(consumer_problems(out_root, str(tmp_path)),
               f"build {_target_id(target)} {_row_id(row)}")


@pytest.mark.parametrize(("target", "params"),
                         _cases(TARGETS, FAST_EDITOR)
                         + _cases(TARGETS, SLOW_EDITOR, pytest.mark.slow))
def test_editor_zip_is_accepted(target, params, tmp_path):
    out_root = editor_export(target, params, str(tmp_path))
    _fail_with(consumer_problems(out_root, str(tmp_path)),
               f"editor export {_target_id(target)} {_row_id(params)}")


def _upstream_ros2_control_fragment(problem):
    """scikit-robot's ``export_all_configs`` (0.4.30, the latest release)
    writes ``urdf/ros2_control.xacro`` as two sibling root elements, which
    neither an XML parser nor the ``xacro:include`` its README documents
    accepts.  The file is not sw2robot's; this names exactly that refusal so
    it is reported as expected while it lasts and every other one fails."""
    return (problem.startswith("not parseable: ")
            and "/urdf/ros2_control.xacro: junk after document element"
            in problem)


@pytest.mark.parametrize("target", TARGETS, ids=_target_id)
def test_headless_export_is_accepted(target, tmp_path):
    out_root = headless_export(target, str(tmp_path))
    problems = consumer_problems(out_root, str(tmp_path))
    upstream = [p for p in problems if _upstream_ros2_control_fragment(p)]
    _fail_with([p for p in problems if p not in upstream],
               f"headless export {_target_id(target)}")
    if upstream:
        pytest.xfail("scikit-robot writes a ros2_control.xacro that xacro "
                     "cannot include: " + upstream[0])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
