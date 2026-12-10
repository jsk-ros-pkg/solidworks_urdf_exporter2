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
    "variants": {"v": {}},
}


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


def _built(tmp_path, src, variant, **opts):
    """A fresh copy of ``src`` built by the CLI with ``opts``."""
    from sw2robot.exporter.export import build

    root = tmp_path / ("cli_" + "_".join(
        [variant or "normal", *(f"{k}{v}" for k, v in sorted(opts.items()))]))
    pkg = root / src.name
    shutil.copytree(src, pkg)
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


@pytest.mark.parametrize("variant", [None, "v"])
@pytest.mark.parametrize("visual", ["dae", "glb"])
def test_the_editor_ros_zip_is_the_built_ros_package(tmp_path, package,
                                                     variant, visual):
    pkg = _built(tmp_path, package, variant, ros_pkg=True, ros_version=2,
                 visual_format=visual)
    stem = "hook_robot" if variant is None else "hook_robot_v"
    cli = _tree(pkg.parent / f"{stem}_description")
    assert any(k.endswith(".urdf") for k in cli), sorted(cli)
    # the features are in the package the paths are compared on
    urdf = cli[f"{stem}_description/urdf/{stem}_description.urdf"]
    assert b'name="shoulder"' in urdf and b'name="elbow"' in urdf
    assert b'name="forearm"' in urdf
    assert b'<link name="hook_1"' not in urdf
    assert b'<link name="arm_imu_frame"' in urdf
    _assert_same(cli, _editor_zip(pkg, variant, {
        "target": "ros", "ros": "2", "meshes": visual}),
        f"the editor's ROS ZIP ({visual}, variant {variant})")


@pytest.mark.parametrize("variant", [None, "v"])
def test_every_mujoco_package_is_the_built_one(tmp_path, package, variant):
    pytest.importorskip("mujoco")
    from sw2robot.editor import cli as headless

    pkg = _built(tmp_path, package, variant, mujoco=True)
    stem = "hook_robot" if variant is None else "hook_robot_v"
    cli = _tree(pkg.parent / f"{stem}_mjcf")
    assert b'rgba="1 0 0 1"' in cli[f"{stem}_mjcf/mjcf/{stem}.xml"]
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
