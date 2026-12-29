"""A closed loop's home pose is closed, and a mimic between two loops drives.

Two rules about which joints a loop closure decides:

* the ``home`` keyframe holds the joints a loop decides where the loop puts
  them, not where their linear ``<mimic>`` (exact only at 0) does -- seen
  when the driver's range leaves out 0, so home is off zero;
* a ``<mimic>`` that follows a joint outside its own loop drives that loop:
  the joint is no ``dependent`` and keeps its joint equality in the MJCF.
"""
import pathlib

import numpy as np
import pytest
import yaml

mujoco = pytest.importorskip("mujoco")
trimesh = pytest.importorskip("trimesh")

from test_mjcf_loop_closure import _bar, _cut_hinge_gap, _four_bar  # noqa: E402

# a closed hinge (m)
_CLOSED_M = 1e-5
# and two seconds after a sudden step of the driver (m)
_STEPPED_M = 1e-4


def _set_range(pkg, joint, lower, upper):
    path = pathlib.Path(pkg) / "fourbar.joints.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for row in config["joints"]:
        if row.get("name") == joint:
            row["lower"], row["upper"] = lower, upper
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(config, f)


@pytest.mark.parametrize("fixed_base", [True, False])
@pytest.mark.parametrize("lower, upper", [(0.5, 0.95), (0.9, 0.95)])
def test_home_closes_the_loop_when_the_range_leaves_out_zero(
        tmp_path, fixed_base, lower, upper):
    from sw2robot.exporter.export import build

    pkg = _four_bar(tmp_path)
    build(pkg, check_geometry=False)
    _set_range(pkg, "crank_joint", lower, upper)
    build(pkg, check_geometry=False, mujoco=True,
          mujoco_fixed_base=fixed_base)
    with open(f"{pkg}/loop_closures.yaml", encoding="utf-8") as f:
        closures = yaml.safe_load(f)
    model = mujoco.MjModel.from_xml_path(
        str(tmp_path / "fourbar_mjcf" / "mjcf" / "fourbar.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    crank = model.jnt_qposadr[model.joint("crank_joint").id]
    assert data.qpos[crank] == pytest.approx(lower)
    gap = _cut_hinge_gap(model, closures)
    assert gap(data) < _CLOSED_M, f"home is {gap(data) * 1e3:.3f} mm open"


def _two_four_bars(out, multiplier):
    """Two four-bars 20 mm apart on ``base``: ``l_*`` and ``r_*``, each a 30
    ``crank``, 55 ``coupler`` and 50 ``rocker``; the right crank ``r_drive``
    follows the left one ``l_drive``."""
    from sw2robot.exporter.graph_builder import GraphBuilder

    g = GraphBuilder("fourbar", unit="mm", cad="trimesh")
    plate = np.eye(4)
    plate[:3, 3] = [30.0, 0.0, -6.0]
    g.add_part("base", trimesh.creation.box(extents=[80.0, 20.0, 4.0]),
               pose=plate, fixed=True, density=2700)
    z = [0, 0, 1]
    for side, dz in (("l", 0.0), ("r", 20.0)):
        a, d = np.array([0.0, 0.0]), np.array([60.0, 0.0])
        b = np.array([0.0, 30.0])
        span = np.linalg.norm(d - b)
        along = (55.0 ** 2 - 50.0 ** 2 + span ** 2) / (2 * span)
        normal = np.array([(d - b)[1], -(d - b)[0]]) / span
        c = b + along * (d - b) / span + np.sqrt(55.0 ** 2 - along ** 2) * normal
        for name, p, q, h in (("crank", a, b, 0.0), ("coupler", b, c, 6.0),
                              ("rocker", d, c, 0.0)):
            mesh, pose = _bar(p, q, h + dz)
            g.add_part(f"{side}_{name}", mesh, pose=pose, density=2700)
        mimic = (None if side == "l" else
                 {"joint": "l_drive", "multiplier": multiplier, "offset": 0.0})
        g.add_joint("base", f"{side}_crank", "revolute", z, [*a, dz],
                    name=f"{side}_drive", effort=2, velocity=5, mimic=mimic)
        g.add_joint(f"{side}_crank", f"{side}_coupler", "revolute", z,
                    [*b, dz], name=f"{side}bc")
        g.add_joint(f"{side}_coupler", f"{side}_rocker", "revolute", z,
                    [*c, dz], name=f"{side}cd")
        g.add_joint("base", f"{side}_rocker", "revolute", z, [*d, dz],
                    name=f"{side}_rocker")
    return g.write(str(out))


@pytest.mark.parametrize("multiplier", [1.0, -1.0])
def test_a_mimic_to_another_loop_drives_its_loop(tmp_path, multiplier):
    from sw2robot.exporter.export import build

    pkg = _two_four_bars(tmp_path, multiplier)
    build(pkg, check_geometry=False, mujoco=True, mujoco_fixed_base=True)
    with open(f"{pkg}/loop_closures.yaml", encoding="utf-8") as f:
        closures = yaml.safe_load(f)
    assert "r_drive" not in closures["dependent"]
    assert {"l_drive", "r_drive"} <= set(closures["independent"])
    model = mujoco.MjModel.from_xml_path(
        str(tmp_path / "fourbar_mjcf" / "mjcf" / "fourbar.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    act = model.actuator("l_drive_act").id
    target = 0.5 * model.actuator_ctrlrange[act][1]
    data.ctrl[act] = target
    for _ in range(int(2.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    left = data.qpos[model.jnt_qposadr[model.joint("l_drive").id]]
    right = data.qpos[model.jnt_qposadr[model.joint("r_drive").id]]
    assert left == pytest.approx(target, abs=0.01)
    assert right == pytest.approx(multiplier * left, abs=0.01)
    # both loops stay closed after the sudden step
    assert _cut_hinge_gap(model, closures)(data) < _STEPPED_M
