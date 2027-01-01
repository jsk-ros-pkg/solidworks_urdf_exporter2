"""Every path that packages a robot packages the same robot.

A package is written by four paths: the CLI ``build`` (``--ros-pkg`` /
``--mujoco``, optionally ``--variant``), the editor's ZIP download (ROS or
MuJoCo target, optionally a variant) and the headless ``--export-mujoco``.
Each feature of the joint config has to reach all of them; when one path
read a feature on its own, it missed it (the editor's ZIP left
``materials:`` out, the headless MuJoCo export left ``colors:`` out).

The check builds one robot whose joint config uses every feature the
packages carry -- per-link colours, PBR materials, mass-only links, a Gazebo
sensor, joint and link renames, a build variant -- and asserts that every
path writes byte-identical packages (COLLADA's time stamps and random ids
renumbered).  A new feature that one path forgets fails it.

A variant's own ``settings:`` replace those features for it alone, and a
variant's ``configuration:`` builds it from a saved snapshot: every path
resolves both in one place (``pipeline.package_output``), so the variants
``s`` and ``c`` are packaged alike by every path too.
"""
import io
import os
import re
import shutil
import zipfile

import pytest
import yaml

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "examples")

FEATURES = {
    "colors": {"arm_1": "#ff0000"},
    "materials": {"arm_2": {"metallic": 1.0, "roughness": 0.05}},
    "mass_only": ["hook_1"],
    "gazebo_sensors": [{"name": "arm_imu", "type": "imu", "link": "arm_1",
                        "pose": [0, 0, 0, 0, 0, 0.7]}],
    # the second key names its pair child-first, as a mate may
    "joint_names": {"body_1__arm_1": "shoulder", "arm_2__body_1": "elbow"},
    "link_names": {"arm_2": "forearm"},
    "variants": {
        "v": {},
        # every section the package writers read, replaced for this variant
        "s": {"settings": {
            "colors": {"arm_1": "#0000ff", "arm_2": "#00ff00"},
            "materials": {"arm_1": {"metallic": 0.5, "roughness": 0.5}},
            "gazebo_sensors": [{"name": "fore_imu", "type": "imu",
                                "link": "arm_2", "pose": [0, 0, 0, 0, 0, 0.7]}],
            "joint_names": {"body_1__arm_1": "lift"},
            "link_names": {"arm_1": "upper"},
        }},
        "c": {"configuration": "Copy"},
    },
}

#: what the ROS package's URDF of each variant holds, and the colour of
#: arm_1 in its MJCF
MARKERS = {
    None: ([b'name="shoulder"', b'name="elbow"', b'name="forearm"',
            b'<link name="arm_imu_frame"'], b'rgba="1 0 0 1"'),
    "s": ([b'name="lift"', b'name="elbow"', b'name="upper"',
           b'<link name="fore_imu_frame"'], b'rgba="0 0 1 1"'),
}
MARKERS["v"] = MARKERS["c"] = MARKERS[None]


def _norm(name, data):
    if name.endswith(".dae"):
        data = re.sub(rb"<(created|modified)>[^<]*</\1>", b"", data)
        ids = {}
        data = re.sub(rb"\b[0-9a-f]{32}\b",
                      lambda m: ids.setdefault(m.group(0),
                                               b"id%d" % len(ids)), data)
    return data


def _tree(root):
    return {p.relative_to(root.parent).as_posix(): _norm(p.name, p.read_bytes())
            for p in sorted(root.rglob("*")) if p.is_file()}


def _zip(data):
    z = zipfile.ZipFile(io.BytesIO(data))
    return {n: _norm(n, z.read(n)) for n in z.namelist()
            if not n.endswith("/")}


def _assert_same(cli, other, what):
    diff = sorted(k for k in set(cli) | set(other)
                  if cli.get(k) != other.get(k))
    assert not diff, (f"{what} differs from the CLI build in {len(diff)} "
                      f"file(s): {diff[:10]}")


@pytest.fixture
def package(tmp_path):
    src = os.path.join(EXAMPLES, "hook_robot")
    if not os.path.isfile(os.path.join(src, "graph.json")):
        pytest.skip("missing hook_robot example")
    pkg = tmp_path / "src" / "hook_robot"
    shutil.copytree(src, pkg, ignore=shutil.ignore_patterns(
        "cad", "urdf", "*_description", "*_mjcf"))
    yml = pkg / "hook_robot.joints.yaml"
    cfg = yaml.safe_load(yml.read_text(encoding="utf-8"))
    cfg.update(FEATURES)
    # a mass-only link has no geometry, so no collision of its own
    cfg["collision"] = {k: v for k, v in (cfg.get("collision") or {}).items()
                        if k not in FEATURES["mass_only"]}
    yml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return pkg


def _saved_configurations(pkg):
    """Save ``pkg`` as the configurations ``Default`` and ``Copy`` (the same
    parts), as ``extract --all-configurations`` does, for variant ``c``."""
    import json

    from sw2robot.exporter import snapshots

    graph = json.loads((pkg / "graph.json").read_bytes())
    names = ("Default", "Copy")
    paths = {n: f"{snapshots.STORE}/{i}" for i, n in enumerate(names)}
    for name, rel in paths.items():
        shutil.copytree(pkg / "meshes", pkg / rel / "meshes")
        (pkg / rel / "graph.json").write_text(json.dumps(dict(
            graph, configuration=name, configurations=list(names))),
            encoding="utf-8")
    index = {"active": "Default", "snapshots": paths}
    snapshots.write(pkg, index)
    snapshots.activate(pkg, index)


def _built(tmp_path, src, variant, **opts):
    """A fresh copy of ``src`` built by the CLI with ``opts``."""
    from sw2robot.exporter.export import build

    root = tmp_path / ("cli_" + "_".join(
        [variant or "normal", *(f"{k}{v}" for k, v in sorted(opts.items()))]))
    pkg = root / src.name
    shutil.copytree(src, pkg)
    if variant == "c":
        _saved_configurations(pkg)
    build(str(pkg), config_path=str(pkg / "hook_robot.joints.yaml"),
          check_geometry=False, variant=variant, **opts)
    return pkg


def _editor_zip(pkg, variant, query):
    """The ZIP the editor's download (``/api/export/zip``) sends for
    ``pkg``, opened as the user opens it."""
    import json
    import socket
    import threading
    import urllib.parse
    import urllib.request

    from sw2robot.editor import webserver

    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    httpd, port = webserver._bind_free_port(webserver._Handler, port)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/open?path={pkg}",
                                    timeout=120) as r:
            assert json.loads(r.read()).get("mode") == "cad"
        q = urllib.parse.urlencode(dict(query, variant=variant or "",
                                        ack="1"))
        with urllib.request.urlopen(f"{base}/api/export/zip?{q}",
                                    timeout=600) as r:
            return _zip(r.read())
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


@pytest.mark.parametrize("variant", [None, "v", "s", "c"])
@pytest.mark.parametrize("visual", ["dae", "glb"])
def test_the_editor_ros_zip_is_the_built_ros_package(tmp_path, package,
                                                     variant, visual):
    pkg = _built(tmp_path, package, variant, ros_pkg=True, ros_version=2,
                 visual_format=visual)
    stem = "hook_robot" if variant is None else f"hook_robot_{variant}"
    cli = _tree(pkg.parent / f"{stem}_description")
    assert any(k.endswith(".urdf") for k in cli), sorted(cli)
    # the features are in the package the paths are compared on
    urdf = cli[f"{stem}_description/urdf/{stem}_description.urdf"]
    for marker in MARKERS[variant][0]:
        assert marker in urdf, marker
    assert b'<link name="hook_1"' not in urdf
    _assert_same(cli, _editor_zip(pkg, variant, {
        "target": "ros", "ros": "2", "meshes": visual}),
        f"the editor's ROS ZIP ({visual}, variant {variant})")


@pytest.mark.parametrize("variant", [None, "v", "s", "c"])
def test_every_mujoco_package_is_the_built_one(tmp_path, package, variant):
    pytest.importorskip("mujoco")
    from sw2robot.editor import cli as headless

    pkg = _built(tmp_path, package, variant, mujoco=True)
    stem = "hook_robot" if variant is None else f"hook_robot_{variant}"
    cli = _tree(pkg.parent / f"{stem}_mjcf")
    assert MARKERS[variant][1] in cli[f"{stem}_mjcf/mjcf/{stem}.xml"]
    _assert_same(cli, _editor_zip(pkg, variant, {"target": "mujoco"}),
                 f"the editor's MuJoCo ZIP (variant {variant})")
    out = tmp_path / "headless"
    argv = [str(pkg), "--config", str(pkg / "hook_robot.joints.yaml"),
            "--export-mujoco", str(out)]
    if variant:
        argv += ["--variant", variant]
    headless.main(argv)
    _assert_same(cli, _tree(out / f"{stem}_mjcf"),
                 f"the headless MuJoCo export (variant {variant})")


@pytest.mark.parametrize("variant", [None, "s", "c"])
def test_the_headless_ros_export_takes_the_variant(tmp_path, package,
                                                   variant):
    """``sw2robot --export`` packages the variant's own settings, as the
    build does (it stopped on a variant with ``settings:`` or
    ``configuration:``)."""
    from sw2robot.editor import cli as headless

    pkg = _built(tmp_path, package, variant)
    out = tmp_path / "out.zip"
    argv = [str(pkg), "--config", str(pkg / "hook_robot.joints.yaml"),
            "--export", str(out)]
    if variant:
        argv += ["--variant", variant]
    headless.main(argv)
    z = zipfile.ZipFile(out)
    (urdf,) = [z.read(n) for n in z.namelist() if n.endswith(".urdf")]
    for marker in MARKERS[variant][0][:3]:
        assert marker in urdf, marker


#: the functions that decide the robot a package is written from and what
#: its writers take of the joint config; only pipeline.package_output (and
#: the model-only variant.build_variant) may call them
_RESOLVERS = {"variant_inputs", "normal_output", "variant_output",
              "colors_section", "materials_section"}
_ALLOWED = {("exporter/pipeline.py", "package_output"),
            ("exporter/pipeline.py", "_looks"),
            ("exporter/variant.py", "build_variant"),
            ("exporter/sectioncfg.py", "colors_map"),
            ("exporter/sectioncfg.py", "check_sections")}


def test_every_way_out_resolves_the_robot_in_one_place():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "sw2robot"
    found = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if not isinstance(node, ast.Call):
                    continue
                f = node.func
                name = f.id if isinstance(f, ast.Name) else getattr(
                    f, "attr", None)
                if name in _RESOLVERS and (rel, fn.name) not in _ALLOWED:
                    found.append(f"{rel}:{node.lineno} {fn.name} -> {name}")
    assert not found, found
