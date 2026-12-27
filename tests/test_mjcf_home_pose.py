"""The MuJoCo export places its foot contacts for the pose the ``home``
keyframe holds, not for a pose with every joint at 0.

The converter decides the start pose: a joint whose range leaves out 0 starts
at the end of its range nearest to 0, a mimic joint where its offset puts it.
"""
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

_SAMPLE_MESH = os.path.join("examples", "fingertip", "meshes",
                            "fingertip_back_1.3dxml")


def _link(name):
    return (f'  <link name="{name}">\n'
            '    <inertial><origin xyz="0 0 0" rpy="0 0 0"/>'
            '<mass value="0.2"/>'
            '<inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0"'
            ' izz="1e-4"/></inertial>\n'
            '    <visual><geometry>'
            '<mesh filename="../meshes/part.3dxml"/></geometry></visual>\n'
            '    <collision><geometry>'
            '<mesh filename="../meshes/part.3dxml"/></geometry></collision>\n'
            '  </link>\n')


def _joint(name, parent, child, xyz, lower, upper, mimic=""):
    return (f'  <joint name="{name}" type="revolute">\n'
            f'    <origin xyz="{xyz}" rpy="0 0 0"/>\n'
            f'    <parent link="{parent}"/><child link="{child}"/>\n'
            '    <axis xyz="0 1 0"/>\n'
            f'    <limit lower="{lower}" upper="{upper}" effort="3.0"'
            ' velocity="6.0"/>\n' + mimic + '  </joint>\n')


def _pkg(tmp_path, ranges, mimic=None):
    """``base`` with two legs, each ``<leg>_arm`` then ``<leg>_plate`` (the
    foot).  ``ranges`` gives the knee (arm -> plate) range of each leg;
    ``mimic`` makes the right knee follow the left one with that offset."""
    if not os.path.exists(_SAMPLE_MESH):
        pytest.skip("sample .3dxml mesh not present")
    (tmp_path / "meshes").mkdir(parents=True)
    (tmp_path / "urdf").mkdir(parents=True)
    shutil.copy(_SAMPLE_MESH, tmp_path / "meshes" / "part.3dxml")
    body = _link("base")
    for leg, y in (("l", 0.05), ("r", -0.05)):
        lower, upper = ranges[leg]
        tag = ""
        if mimic is not None and leg == "r":
            tag = (f'    <mimic joint="l_knee" multiplier="1"'
                   f' offset="{mimic}"/>\n')
        body += (_joint(f"{leg}_hip", "base", f"{leg}_arm", f"0 {y} -0.05",
                        -1.5, 1.5)
                 + _link(f"{leg}_arm")
                 + _joint(f"{leg}_knee", f"{leg}_arm", f"{leg}_plate",
                          "0.03 0 -0.06", lower, upper, tag)
                 + _link(f"{leg}_plate"))
    urdf = f'<?xml version="1.0"?>\n<robot name="rb">\n{body}</robot>\n'
    (tmp_path / "urdf" / "rb.urdf").write_text(urdf, encoding="utf-8")
    return str(tmp_path)


def _export(tmp_path, ranges, mimic=None):
    from sw2robot.exporter.mjcf_export import write_mjcf_package
    src = _pkg(tmp_path / "src", ranges, mimic)
    out = write_mjcf_package(src, "rb", str(tmp_path / "out"),
                             foot_links=["l_plate", "r_plate"])
    return out, os.path.join(out, "mjcf", "rb.xml")


def _check_standing(mjcf):
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(mjcf)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    # every hinge starts inside its range
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            low, high = model.jnt_range[j]
            q = data.qpos[model.jnt_qposadr[j]]
            assert low - 1e-9 <= q <= high + 1e-9, (j, q, low, high)
    # the lowest point of the collision geometry, spheres included, is on
    # the floor: nothing is below it and something touches it
    lowest = np.inf
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == 0 or model.geom_contype[g] == 0:
            continue
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
            z = data.geom_xpos[g][2] - model.geom_size[g][0]
        elif model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            m = model.geom_dataid[g]
            start, n = model.mesh_vertadr[m], model.mesh_vertnum[m]
            verts = model.mesh_vert[start:start + n]
            R = data.geom_xmat[g].reshape(3, 3)
            z = (verts @ R.T + data.geom_xpos[g])[:, 2].min()
        else:
            continue
        lowest = min(lowest, z)
    assert abs(lowest) < 1e-4, lowest
    # each foot sphere lies at its foot: tangent to that foot's lowest point
    for foot in ("l_plate", "r_plate"):
        sphere = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                   f"{foot}_toe")
        bottom = data.geom_xpos[sphere][2] - model.geom_size[sphere][0]
        mesh_low = np.inf
        body = model.geom_bodyid[sphere]
        for g in range(model.ngeom):
            if (model.geom_bodyid[g] == body and model.geom_contype[g]
                    and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH):
                m = model.geom_dataid[g]
                start, n = model.mesh_vertadr[m], model.mesh_vertnum[m]
                R = data.geom_xmat[g].reshape(3, 3)
                verts = model.mesh_vert[start:start + n] @ R.T \
                    + data.geom_xpos[g]
                mesh_low = min(mesh_low, verts[:, 2].min())
        assert abs(bottom - mesh_low) < 1e-6, (foot, bottom, mesh_low)
    # a few hundred steps raise no MuJoCo warning
    for _ in range(300):
        mujoco.mj_step(model, data)
    assert not any(w.number for w in data.warning)
    return model


@pytest.mark.parametrize("knee", [(-1.99, -0.24), (0.3, 1.8)],
                         ids=["below-zero", "above-zero"])
def test_a_range_without_zero_stands_from_the_keyframe(tmp_path, knee):
    out, mjcf = _export(tmp_path, {"l": knee, "r": knee})
    _check_standing(mjcf)
    readme = open(os.path.join(out, "README.md"), encoding="utf-8").read()
    assert "`l_knee`" in readme and "`r_knee`" in readme
    assert "`l_hip`" not in readme
    assert "home" in readme


def test_a_mimic_with_an_offset_stands_from_the_keyframe(tmp_path):
    _out, mjcf = _export(tmp_path, {"l": (-1.5, 1.5), "r": (-1.5, 1.5)},
                         mimic=0.7)
    model = _check_standing(mjcf)
    key = ET.parse(mjcf).getroot().find("keyframe/key")
    assert key.get("name") == "home"
    assert model is not None


def test_home_angles_follow_the_qpos_layout():
    from sw2robot.exporter.mjcf_export import _home_angles, _world_frames
    root = ET.fromstring(
        '<mujoco><worldbody><body name="base"><freejoint name="f"/>'
        '<body name="arm" pos="0 0 -1">'
        '<joint name="x" type="slide" axis="1 0 0"/>'
        '<joint name="y" type="slide" axis="0 1 0"/>'
        '<joint name="t" type="hinge" axis="0 0 1"/>'
        '<body name="plate" pos="1 0 0"/></body></body></worldbody>'
        '<keyframe><key name="home" qpos="0 0 0.5 1 0 0 0 0.2 0.3 1.5707963267948966"/>'
        '</keyframe></mujoco>')
    angles = _home_angles(root)
    assert angles == pytest.approx({"x": 0.2, "y": 0.3,
                                    "t": 1.5707963267948966})
    frames = _world_frames(root.find("worldbody"), angles)
    # a planar joint is three MJCF joints: all of them move the body
    assert frames["arm"][1] == pytest.approx([0.2, 0.3, -1.0])
    assert frames["plate"][1] == pytest.approx([0.2, 1.3, -1.0])


def test_ranges_holding_zero_give_the_files_of_before(tmp_path):
    from sw2robot.exporter import mjcf_export

    ranges = {"l": (-1.5, 1.5), "r": (-1.5, 1.5)}
    out, _mjcf = _export(tmp_path / "a", ranges)
    # the zero pose, as before: every joint 0
    real = mjcf_export._home_angles
    mjcf_export._home_angles = lambda root: {
        j.get("name"): 0.0 for j in root.iter("joint")}
    try:
        old, _ = _export(tmp_path / "b", ranges)
    finally:
        mjcf_export._home_angles = real
    for dirpath, _dirs, names in os.walk(out):
        for name in names:
            path = os.path.join(dirpath, name)
            other = os.path.join(old, os.path.relpath(path, out))
            with open(path, "rb") as a, open(other, "rb") as b:
                assert a.read() == b.read(), name


@pytest.mark.parametrize("example", ["hook_robot", "jefy"])
def test_a_world_link_robot_starts_on_the_floor(tmp_path, example):
    # world_link: true hangs the base from ``world`` by a joint with an
    # origin; the home keyframe has to hold that pose, lifted onto the floor
    mujoco = pytest.importorskip("mujoco")
    from sw2robot.exporter import sim_check

    pkg = tmp_path / example
    shutil.copytree(os.path.join("examples", example), pkg)
    config = pkg / f"{example}.joints.yaml"
    with open(config, "a", encoding="utf-8") as f:
        f.write("\nworld_link: true\n")
    subprocess.run([sys.executable, "-m", "sw2robot.exporter.build", str(pkg),
                    "--config", str(config), "--mujoco"], check=True)

    mjcf = next((tmp_path / f"{example}_mjcf" / "mjcf").glob("*.xml"))
    report = sim_check.simulate(str(mjcf), seconds=0.1)
    assert [f for f in report["findings"]
            if f["code"] == "sim-initial-penetration"] == []
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    # facing as in the model: the free joint's quaternion is the base body's
    np.testing.assert_allclose(model.key("home").qpos[3:7],
                               model.body("base_link").quat, atol=1e-6)
