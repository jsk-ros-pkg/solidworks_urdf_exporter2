"""A MuJoCo export's joints move the way their servos (or equalities) say.

The joint damping of the MJCF is the motor's torque-speed slope
(``effort / velocity``) of that joint's own servo.  A ``<mimic>`` follower has
no servo -- no actuator, moved only by its equality -- so it carries its URDF
``<dynamics damping>`` plus the small damping every joint without a servo gets
(the rate of the constraint that moves it); with a servo's damping on it, a light
follower lagged its leader by seconds.  A velocity servo is that motor,
``b * cmd - b * v``, so it reaches what it is commanded; with a fixed ``kv``
of 1 against the slope, a hinge reached about half of it and a slide did not
move.  The ``- b * v`` stays joint damping: as a ``kv`` its force is clamped
on a light link held against gravity, and MuJoCo then stops integrating it
implicitly.  These step MuJoCo rather than read the text.
"""

import xml.etree.ElementTree as ET

import pytest

_BOX = '<geometry><box size="0.02 0.02 0.02"/></geometry>'


def _link(name, mass):
    return (f'  <link name="{name}">\n'
            f'    <inertial><mass value="{mass}"/>'
            '<inertia ixx="8e-6" ixy="0" ixz="0" iyy="8e-6" iyz="0"'
            ' izz="8e-6"/></inertial>\n'
            f'    <visual>{_BOX}</visual><collision>{_BOX}</collision>\n'
            '  </link>\n')


def _joint(name, child, jtype, xyz, axis, limit, extra=""):
    return (f'  <joint name="{name}" type="{jtype}">\n'
            f'    <origin xyz="{xyz}" rpy="0 0 0"/>\n'
            f'    <parent link="base"/><child link="{child}"/>\n'
            f'    <axis xyz="{axis}"/>\n    <limit {limit}/>\n{extra}'
            '  </joint>\n')


def _package(tmp_path, follower_dynamics=""):
    """``base`` holding ``arm`` (hinge ``jaw``), ``plate`` (hinge
    ``jaw_mimic`` = -jaw, with the default limits a build gives a follower) and ``block``
    (slide ``lift``, 20 N at 50 mm/s, across gravity)."""
    pkg = tmp_path / "pkg"
    (pkg / "urdf").mkdir(parents=True)
    (pkg / "meshes").mkdir()
    text = ('<?xml version="1.0"?>\n<robot name="rb">\n'
            + _link("base", 1.0) + _link("arm", 0.015)
            + _link("plate", 0.015) + _link("block", 0.1)
            + _joint("jaw", "arm", "revolute", "0.05 0 0", "0 0 1",
                     'lower="-1" upper="1" effort="1.5" velocity="5"')
            + _joint("jaw_mimic", "plate", "revolute", "-0.05 0 0", "0 0 1",
                     'lower="-1" upper="1" effort="10" velocity="3.14"',
                     '    <mimic joint="jaw" multiplier="-1"/>\n'
                     + follower_dynamics)
            + _joint("lift", "block", "prismatic", "0 0.05 0", "1 0 0",
                     'lower="0" upper="0.04" effort="20" velocity="0.05"')
            + '</robot>\n')
    with open(pkg / "urdf" / "rb.urdf", "w", encoding="utf-8",
              newline="\n") as f:
        f.write(text)
    return str(pkg)


def _export(tmp_path, **kwargs):
    from sw2robot.exporter.mjcf_export import write_mjcf_package

    out = write_mjcf_package(_package(tmp_path, kwargs.pop("dyn", "")), "rb",
                             str(tmp_path / "out"), floating_base=False,
                             add_ground=False,
                             **kwargs)
    return f"{out}/mjcf/rb.xml"


def _joints(path):
    return {j.get("name"): j for j in ET.parse(path).getroot().iter("joint")
            if j.get("name")}


def _run(mujoco, model, seconds, ctrl):
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, key)
    for name, value in ctrl.items():
        data.ctrl[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR,
                                    name)] = value
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    return data


def _qpos(mujoco, model, data, joint):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
    return data.qpos[model.jnt_qposadr[jid]], data.qvel[model.jnt_dofadr[jid]]


def test_a_mimic_follower_tracks_its_leader(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    path = _export(tmp_path)
    joints = _joints(path)
    assert float(joints["jaw"].get("damping")) == pytest.approx(0.3)
    # 2 * plate's 8e-6 kg*m^2 / the 0.02 s of a mimic equality
    assert float(joints["jaw_mimic"].get("damping")) == pytest.approx(8e-4)
    with open(path.rsplit("/mjcf/", 1)[0] + "/README.md",
              encoding="utf-8") as f:
        readme = f.read()
    assert "not from the CAD" in readme and "`jaw_mimic` 0.0008" in readme
    model = mujoco.MjModel.from_xml_path(path)
    actuator = next(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                    for i in range(model.nu)
                    if model.actuator_trnid[i, 0] == mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_JOINT, "jaw"))
    data = _run(mujoco, model, 0.5, {actuator: 0.6})
    jaw, _ = _qpos(mujoco, model, data, "jaw")
    follower, _ = _qpos(mujoco, model, data, "jaw_mimic")
    assert jaw == pytest.approx(0.6, abs=0.02)
    assert follower == pytest.approx(-jaw, abs=0.02)


def test_a_mimic_follower_keeps_its_own_urdf_damping(tmp_path):
    pytest.importorskip("mujoco")
    joints = _joints(_export(
        tmp_path, dyn='    <dynamics damping="0.001" friction="0.002"/>\n'))
    assert float(joints["jaw_mimic"].get("damping")) == \
        pytest.approx(0.001 + 8e-4)
    assert float(joints["jaw_mimic"].get("frictionloss")) == \
        pytest.approx(0.002)


def test_velocity_servos_reach_the_commanded_speed(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    path = _export(tmp_path, actuator="velocity")
    joints = _joints(path)
    assert float(joints["jaw"].get("damping")) == pytest.approx(0.3)
    assert float(joints["lift"].get("damping")) == pytest.approx(400.0)
    actuators = list(ET.parse(path).getroot().find("actuator"))
    assert {a.tag for a in actuators} == {"general"}
    gain = {a.get("joint"): float(a.get("gainprm")) for a in actuators}
    assert gain == pytest.approx({"jaw": 0.3, "lift": 400.0})
    model = mujoco.MjModel.from_xml_path(path)
    by_joint = {}
    for i in range(model.nu):
        joint = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT,
                                  model.actuator_trnid[i, 0])
        by_joint[joint] = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    command = {"jaw": 1.0, "lift": 0.02}
    data = _run(mujoco, model, 0.3,
                {by_joint[j]: v for j, v in command.items()})
    for joint, wanted in command.items():
        _, speed = _qpos(mujoco, model, data, joint)
        assert speed == pytest.approx(wanted, rel=0.02), joint


def test_an_explicit_kv_is_written_on_every_velocity_servo(tmp_path):
    pytest.importorskip("mujoco")
    path = _export(tmp_path, actuator="velocity", actuator_kv=7.0)
    kvs = [float(a.get("kv"))
           for a in ET.parse(path).getroot().find("actuator")]
    assert kvs and all(kv == 7.0 for kv in kvs)


def test_cli_passes_mujoco_kv(monkeypatch):
    from sw2robot.exporter import build as build_cli

    seen = {}
    monkeypatch.setattr(build_cli, "build",
                        lambda *a, **kw: seen.update(kw))
    args = build_cli.parser().parse_args(
        ["pkg", "--mujoco", "--mujoco-kv", "12"])
    build_cli._build_from_args(args, "dae", "stl", None)
    assert seen["mujoco_kv"] == 12.0


def test_a_light_link_held_by_a_saturated_velocity_servo_stays_calm(tmp_path):
    """``arm`` (20 g, 5 cm out) on a hinge across gravity, whose servo
    (5 mN*m at 0.05 rad/s, slope 0.1) cannot hold it: commanded 0 it sinks at
    the speed its slope allows, gravity / slope = 0.098 rad/s.  With the slope
    as the servo's ``kv`` the clamped servo chattered at about 10 rad/s."""
    mujoco = pytest.importorskip("mujoco")
    from sw2robot.exporter.mjcf_export import write_mjcf_package

    pkg = tmp_path / "pkg"
    (pkg / "urdf").mkdir(parents=True)
    (pkg / "meshes").mkdir()
    arm = _link("arm", 0.02).replace(
        "<inertial>", '<inertial><origin xyz="0.05 0 0"/>')
    with open(pkg / "urdf" / "rb.urdf", "w", encoding="utf-8",
              newline="\n") as f:
        f.write('<?xml version="1.0"?>\n<robot name="rb">\n'
                + _link("base", 1.0) + arm
                + _joint("swing", "arm", "revolute", "0 0 0.1", "0 1 0",
                         'lower="-3" upper="3" effort="0.005" '
                         'velocity="0.05"')
                + "</robot>\n")
    out = write_mjcf_package(str(pkg), "rb", str(tmp_path / "out"),
                             floating_base=False, add_ground=False,
                             actuator="velocity")
    model = mujoco.MjModel.from_xml_path(f"{out}/mjcf/rb.xml")
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    fastest = 0.0
    for _ in range(int(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        fastest = max(fastest, abs(data.qvel[0]))
    assert fastest < 0.11
    assert not any(w.number for w in data.warning)


def test_joint_inertia_is_mujocos(tmp_path):
    """What :func:`passive_joint_damping` is sized from is the diagonal of
    MuJoCo's mass matrix, for a hinge with a link below it and for a slide."""
    mujoco = pytest.importorskip("mujoco")
    from sw2robot.exporter.mjcf_export import joint_inertia

    path = _export(tmp_path)
    model = mujoco.MjModel.from_xml_path(path)
    urdf = ET.parse(tmp_path / "pkg" / "urdf" / "rb.urdf").getroot()
    for name in ("jaw", "jaw_mimic", "lift"):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert joint_inertia(urdf, name) == pytest.approx(
            model.dof_M0[model.jnt_dofadr[jid]], rel=1e-6), name
