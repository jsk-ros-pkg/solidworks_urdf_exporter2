"""The normal build makes its robot as the variant build does.

``build()`` used to write the URDF, check the file it had written, persist
the mass-only links and the Gazebo sensors beside the package, and then have
the package writers read those sidecar files back.  It now takes the robot
from :func:`sw2robot.exporter.pipeline.normal_output` (model, sensors, loop
closures, URDF text, all checked) and hands that result to the packages.
"""
import os
import shutil

import pytest
import yaml

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "examples")


def _package(tmp_path, **changes):
    src = os.path.join(EXAMPLES, "hook_robot")
    if not os.path.isfile(os.path.join(src, "graph.json")):
        pytest.skip("missing hook_robot example")
    pkg = tmp_path / "hook_robot"
    shutil.copytree(src, pkg, ignore=shutil.ignore_patterns("cad"))
    yml = pkg / "hook_robot.joints.yaml"
    cfg = yaml.safe_load(yml.read_text(encoding="utf-8"))
    cfg.update(changes)
    yml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return pkg, yml


def test_the_packages_take_the_build_result_not_the_sidecars(tmp_path,
                                                            monkeypatch):
    from sw2robot.exporter import ros_export
    from sw2robot.exporter.export import build

    def no_read_back(pkg_dir):
        raise AssertionError(f"read a sidecar of {pkg_dir} back")

    monkeypatch.setattr(ros_export, "_read_mass_only", no_read_back)
    monkeypatch.setattr(ros_export, "_read_gz_sensors", no_read_back)
    pkg, yml = _package(
        tmp_path, mass_only=["hook_1"], collision={},
        gazebo_sensors=[{"name": "arm_imu", "type": "imu", "link": "arm_1",
                         "pose": [0, 0, 0, 0, 0, 0.7]}])
    build(str(pkg), config_path=str(yml), check_geometry=False,
          ros_pkg=True, ros_version=2)
    desc = tmp_path / "hook_robot_description" / "urdf"
    urdf = (desc / "hook_robot_description.urdf").read_text(encoding="utf-8")
    assert '<link name="hook_1"' not in urdf          # mass-only: folded
    assert '<link name="arm_imu_frame"' in urdf       # the sensor's frame
    xacro = (desc / "hook_robot_description.ros2_control.xacro").read_text(
        encoding="utf-8")
    assert '<gazebo reference="${prefix}arm_imu_frame">' in xacro


def test_a_build_that_fails_the_check_writes_no_urdf(tmp_path):
    """The URDF is checked before it is written: a failed build leaves the
    previous one (it used to overwrite it with the refused one)."""
    from sw2robot.exporter.export import build
    from sw2robot.exporter.output_gate import OutputInvalid

    pkg, yml = _package(tmp_path)
    urdf = build(str(pkg), config_path=str(yml), check_geometry=False)
    with open(urdf, encoding="utf-8") as f:
        before = f.read()
    # an edit that changes the URDF, saved with a mesh gone from the package
    cfg = yaml.safe_load(yml.read_text(encoding="utf-8"))
    cfg["joint_names"] = {"body_1__arm_1": "shoulder"}
    yml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    os.remove(pkg / "meshes" / "hook_1.3dxml")
    with pytest.raises(OutputInvalid):
        build(str(pkg), config_path=str(yml), check_geometry=False)
    with open(urdf, encoding="utf-8") as f:
        assert f.read() == before


def test_the_export_runs_its_dropped_geometry_check(tmp_path, capsys):
    """The editor's export runs the check the per-edit rebuilds skip; it is
    advisory and swallows its own failures, so one that cannot even start
    (an import gone) has to be caught here."""
    from sw2robot.editor import webserver
    from sw2robot.exporter.export import build

    pkg, yml = _package(tmp_path)
    build(str(pkg), config_path=str(yml), check_geometry=False)
    capsys.readouterr()
    webserver._warn_dropped_geometry_on_export(str(pkg))
    assert "check skipped" not in capsys.readouterr().out


def _glb_finish(files, link):
    """``{glb file name: [(metallic, roughness), ...]}`` of ``link``'s
    ``.glb`` meshes among ``(name, bytes)`` pairs (collision is ``.stl``)."""
    from sw2robot.exporter.pbr import glb_materials
    return {os.path.basename(n): [(m[2], m[3]) for m in glb_materials(data)]
            for n, data in files if n.endswith(f"/{link}.glb")}


def test_the_editor_export_applies_the_materials_the_cli_applies(tmp_path):
    """The editor's ZIP left the joint config's ``materials:`` out: a glb
    visual came out with the finish the CAD gave it, where ``build
    --ros-pkg`` applied the override."""
    import io
    import zipfile

    from sw2robot.editor import webserver
    from sw2robot.exporter.export import build

    pkg, yml = _package(tmp_path, materials={
        "arm_1": {"metallic": 1.0, "roughness": 0.05}})
    build(str(pkg), config_path=str(yml), check_geometry=False,
          ros_pkg=True, visual_format="glb")
    desc = tmp_path / "hook_robot_description"
    cli = _glb_finish(
        [(p.relative_to(tmp_path).as_posix(), p.read_bytes())
         for p in desc.rglob("*.glb")], "arm_1")
    assert cli and all(f == [(1.0, 0.05)] for f in cli.values()), cli
    rel = "urdf/hook_robot.urdf"
    name, params = webserver._export_params(
        str(pkg), rel, "hook_robot", {"target": "ros", "visual_fmt": "glb"})
    _, data = webserver._export_target(
        str(pkg), name, webserver._read_colors(str(pkg), rel), params)
    z = zipfile.ZipFile(io.BytesIO(data))
    assert _glb_finish([(n, z.read(n)) for n in z.namelist()],
                       "arm_1") == cli


def _tree(root):
    return {str(p.relative_to(root)): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("variant", [None, "v"])
def test_the_headless_mujoco_package_is_the_built_one(tmp_path, variant):
    """The headless ``--export-mujoco`` left the joint config's ``colors:``
    out (a link kept the colour the CAD gave it) and, for a variant, guessed
    the mass-only links from the URDF's shape; it now packages the robot
    ``build --mujoco`` packages."""
    pytest.importorskip("mujoco")
    from sw2robot.editor import cli
    from sw2robot.exporter.export import build

    pkg, yml = _package(tmp_path, colors={"arm_1": "#ff0000"},
                        variants={"v": {}})
    stem = "hook_robot" if variant is None else "hook_robot_v"
    build(str(pkg), config_path=str(yml), check_geometry=False,
          mujoco=True, variant=variant)
    argv = [str(pkg), "--config", str(yml),
            "--export-mujoco", str(tmp_path / "headless")]
    if variant:
        argv += ["--variant", variant]
    cli.main(argv)
    built = _tree(tmp_path / f"{stem}_mjcf")
    assert b'rgba="1 0 0 1"' in built[f"mjcf/{stem}.xml"]
    assert _tree(tmp_path / "headless" / f"{stem}_mjcf") == built
