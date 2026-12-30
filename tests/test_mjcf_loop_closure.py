"""A closed loop exported to MuJoCo stays closed.

The build records each closed loop's cut joint (``loop_closures.yaml``); the
ROS 2 package's relay closes it exactly.  The MJCF used to get only the
linear ``<mimic>`` of a four-bar as a joint equality, so a general four-bar
came apart at its cut hinge by millimetres, and a loop with no mimic was not
held at all.  The cut joint is now held by its type, the loop's dependent
joints get no actuator, and the gap is measured here by stepping MuJoCo.
"""
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

mujoco = pytest.importorskip("mujoco")
trimesh = pytest.importorskip("trimesh")

# a hinge held closed, once the driver has settled (m)
_CLOSED_M = 1e-5
# and while the driver sweeps its range in two seconds (the linear coupling
# left it 15 mm open at the end of the range); the closure carries the
# dependent joints' damping while the loop moves (1.1 mm on a floating base)
_MOVING_M = 2e-3
# MuJoCo time given to each driver target to settle (s): the dependent
# joints' damping slows the crank's last approach, and the cut hinge is
# closed once it has arrived (0.004 mm left after 0.5 s, none after 2 s)
_SETTLE_S = 2.0


def _bar(p, q, z):
    """A bar from ``p`` to ``q`` (mm, in the plane) and its pose."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    c, s = (q - p) / np.linalg.norm(q - p)
    pose = np.eye(4)
    pose[:2, :2] = [[c, -s], [s, c]]
    pose[:3, 3] = [*(p + q) / 2, z]
    return trimesh.creation.box(
        extents=[np.linalg.norm(q - p) + 8.0, 8.0, 4.0]), pose


def _four_bar(out):
    """A general four-bar (mm): ground pivots 60 apart on ``base``, a 30
    ``crank``, a 55 ``coupler`` and a 50 ``rocker``, all four hinges
    declared; the build cuts one of them."""
    from sw2robot.exporter.graph_builder import GraphBuilder

    a, d, b = np.array([0.0, 0.0]), np.array([60.0, 0.0]), np.array([0.0, 30.0])
    # the coupler's far end: 55 from b and 50 from d, above the ground
    span = np.linalg.norm(d - b)
    along = (55.0 ** 2 - 50.0 ** 2 + span ** 2) / (2 * span)
    normal = np.array([(d - b)[1], -(d - b)[0]]) / span
    c = b + along * (d - b) / span + np.sqrt(55.0 ** 2 - along ** 2) * normal
    g = GraphBuilder("fourbar", unit="mm", cad="trimesh")
    plate = np.eye(4)
    plate[:3, 3] = [30.0, 0.0, -6.0]
    g.add_part("base", trimesh.creation.box(extents=[80.0, 20.0, 4.0]),
               pose=plate, fixed=True, density=2700)
    for name, p, q, z in (("crank", a, b, 0.0), ("coupler", b, c, 6.0),
                          ("rocker", d, c, 0.0)):
        mesh, pose = _bar(p, q, z)
        g.add_part(name, mesh, pose=pose, density=2700)
    z = [0, 0, 1]
    g.add_joint("base", "crank", "revolute", z, [*a, 0], name="crank_joint",
                effort=2, velocity=5)
    g.add_joint("crank", "coupler", "revolute", z, [*b, 0], name="bc")
    g.add_joint("coupler", "rocker", "revolute", z, [*c, 0], name="cd")
    g.add_joint("base", "rocker", "revolute", z, [*d, 0], name="rocker_joint")
    return g.write(str(out))


def _build(tmp_path, fixed_base):
    from sw2robot.exporter.export import build

    pkg = _four_bar(tmp_path)
    build(pkg, check_geometry=False, mujoco=True,
          mujoco_fixed_base=fixed_base)
    with open(f"{pkg}/loop_closures.yaml", encoding="utf-8") as f:
        closures = yaml.safe_load(f)
    return str(tmp_path / "fourbar_mjcf" / "mjcf" / "fourbar.xml"), closures


def _cut_hinge_gap(model, closures):
    """A function of ``data`` giving the gap at each closure's point (m),
    each end followed from where the build saw it closed (qpos0)."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    base = model.body(closures["frame"]).id

    def world(body, local):
        return data.xpos[body] + data.xmat[body].reshape(3, 3) @ local

    def local(body, point):
        return data.xmat[body].reshape(3, 3).T @ (point - data.xpos[body])

    ends = []
    for c in closures["closures"]:
        p = world(base, np.asarray(c["point"], float))
        a, b = model.body(c["link_a"]).id, model.body(c["link_b"]).id
        ends.append((a, local(a, p), b, local(b, p)))

    def gap(d):
        return max(np.linalg.norm(
            d.xpos[a] + d.xmat[a].reshape(3, 3) @ pa
            - d.xpos[b] - d.xmat[b].reshape(3, 3) @ pb)
            for a, pa, b, pb in ends)
    return gap


def _sweep(model, data, legs, gap, seconds=2.0):
    """Drive the crank smoothly along each ``(from, to)`` leg, then hold it
    there; return the widest gap while moving and the gap once held."""
    moving, held = [], []
    n = int(seconds / model.opt.timestep)
    driver = model.jnt_qposadr[model.actuator_trnid[0][0]]
    for start, end in legs:
        for i in range(n):
            s = (1 - np.cos(np.pi * i / n)) / 2
            data.ctrl[0] = start + (end - start) * s
            mujoco.mj_step(model, data)
            moving.append(gap(data))
        data.ctrl[0] = end
        for _ in range(int(_SETTLE_S / model.opt.timestep)):
            mujoco.mj_step(model, data)
        # the driver got there: the loop is held closed, not locked
        assert abs(data.qpos[driver] - end) < 0.01
        held.append(gap(data))
    return max(moving), max(held)


@pytest.mark.parametrize("fixed_base", [True, False])
@pytest.mark.parametrize("start", ["qpos0", "home"])
def test_four_bar_stays_closed_over_the_driver_range(tmp_path, fixed_base,
                                                     start):
    mjcf, closures = _build(tmp_path, fixed_base)
    model = mujoco.MjModel.from_xml_path(mjcf)
    gap = _cut_hinge_gap(model, closures)
    # only the driver is actuated
    assert [model.actuator(i).name for i in range(model.nu)] == [
        f"{n}_act" for n in closures["independent"]]
    low, high = 0.99 * model.actuator_ctrlrange[0]
    data = mujoco.MjData(model)
    if start == "home":
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    assert gap(data) < _CLOSED_M
    moving, held = _sweep(model, data, [(0.0, high), (high, low), (low, 0.0)],
                          gap)
    assert held < _CLOSED_M, f"cut hinge opens by {held * 1e3:.3f} mm"
    assert moving < _MOVING_M, (
        f"cut hinge opens by {moving * 1e3:.3f} mm while the crank moves")
    assert np.isfinite(data.qpos).all()


def test_dependent_joints_have_no_linear_equality(tmp_path):
    from sw2robot.exporter.mjcf_export import loop_joint_damping

    mjcf, closures = _build(tmp_path, True)
    root = ET.parse(mjcf).getroot()
    followers = {el.get("joint1") for el in root.iter("joint")
                 if el.get("joint1")}
    assert not followers & set(closures["dependent"])
    # no motor: the damping of a joint a closed loop decides
    urdf = ET.parse(next((tmp_path / "fourbar").glob("urdf/*.urdf"))).getroot()
    joints = {j.get("name"): j for j in urdf.iter("joint")}
    damping = {el.get("name"): float(el.get("damping", 0.0))
               for el in root.iter("joint") if el.get("name")}
    for name in closures["dependent"]:
        assert loop_joint_damping(joints[name]) > 0
        assert damping[name] == pytest.approx(
            loop_joint_damping(joints[name]), rel=1e-6)
    readme = (tmp_path / "fourbar_mjcf" / "README.md").read_text(encoding="utf-8")
    assert "closed loops held closed" in readme
    assert "not from the CAD" in readme


def test_a_sudden_step_of_the_driver_does_not_diverge(tmp_path):
    """The dependent joints have no motor; without any damping of their
    own the light bars ring up under the stiff closure and the floating
    model diverges within half a second of a step of the crank."""
    mjcf, closures = _build(tmp_path, False)
    model = mujoco.MjModel.from_xml_path(mjcf)
    gap = _cut_hinge_gap(model, closures)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.ctrl[0] = 0.99 * model.actuator_ctrlrange[0][1]
    for _ in range(int(2.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    assert not data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
    assert np.isfinite(data.qpos).all()
    assert gap(data) < _CLOSED_M


def _slide_loop():
    """``base`` carries ``arm`` (hinge at the origin) and ``plate`` (slide
    along x); the cut joint is a slide between ``arm`` and ``plate``."""
    from sw2robot.exporter.mjcf_export import close_loops

    def inertial(mass):
        return (f'<inertial pos="0 0 0" mass="{mass}" '
                'diaginertia="1e-3 1e-3 1e-3"/>')
    mjcf = ET.fromstring(
        '<mujoco><worldbody><body name="base">' + inertial(1)
        + '<body name="arm" pos="0 0 0">'
        '<joint name="hinge" type="hinge" axis="0 0 1"/>' + inertial(0.1)
        + '</body><body name="plate" pos="0.1 0 0">'
        '<joint name="slide" type="slide" axis="1 0 0"/>' + inertial(0.1)
        + '</body></body></worldbody>'
        '<actuator><position name="hinge_act" joint="hinge"/>'
        '<position name="slide_act" joint="slide" kp="100" kv="10"/></actuator>'
        '<keyframe><key name="home" qpos="0 0" ctrl="0 0"/></keyframe>'
        '</mujoco>')
    urdf = ET.fromstring(
        '<robot name="r"><link name="base"/><link name="arm"/>'
        '<link name="plate"/>'
        '<joint name="hinge" type="revolute"><parent link="base"/>'
        '<child link="arm"/><axis xyz="0 0 1"/></joint>'
        '<joint name="slide" type="prismatic"><parent link="base"/>'
        '<child link="plate"/><origin xyz="0.1 0 0"/><axis xyz="1 0 0"/>'
        '</joint></robot>')
    closures = {"closures": [{"link_a": "arm", "link_b": "plate",
                              "point": [0.1, 0.0, 0.0],
                              "axis": [1.0, 0.0, 0.0],
                              "type": "prismatic"}],
                "dependent": ["hinge"], "independent": ["slide"],
                "frame": "base"}
    close_loops(mjcf, urdf, closures)
    return mjcf


def test_a_cut_slide_leaves_the_travel_free_and_the_turn_held():
    mjcf = _slide_loop()
    assert [a.get("joint") for a in mjcf.iter("position")] == ["slide"]
    key = next(mjcf.iter("key"))
    assert key.get("ctrl") == "0"
    model = mujoco.MjModel.from_xml_string(ET.tostring(mjcf,
                                                       encoding="unicode"))
    assert model.key_qpos.shape[1] == model.nq == 3
    data = mujoco.MjData(model)
    data.ctrl[0] = 0.05
    for _ in range(2000):
        mujoco.mj_step(model, data)
    hinge = model.jnt_qposadr[model.joint("hinge").id]
    slide = model.jnt_qposadr[model.joint("slide").id]
    assert abs(data.qpos[slide] - 0.05) < 5e-3
    assert abs(data.qpos[hinge]) < 1e-3


def _wedge_loop():
    """A wedge: ``base`` carries ``arm`` (slide along y, held up by the
    wedge against gravity along -y) and ``plate`` (slide along x, driven);
    the cut joint is a slide between them along the diagonal, so only the
    weld's translation holds ``arm`` up."""
    from sw2robot.exporter.mjcf_export import close_loops

    def inertial(mass):
        return (f'<inertial pos="0 0.01 0" mass="{mass}" '
                'diaginertia="1e-4 1e-4 1e-4"/>')
    mjcf = ET.fromstring(
        '<mujoco><option gravity="0 -9.81 0"/><worldbody><body name="base">'
        + inertial(1) + '<body name="arm">'
        '<joint name="lift" type="slide" axis="0 1 0"/>' + inertial(0.1)
        + '</body><body name="plate">'
        '<joint name="push" type="slide" axis="1 0 0"/>' + inertial(0.1)
        + '</body></body></worldbody>'
        '<actuator><position name="push_act" joint="push" kp="100" kv="10"/>'
        '<position name="lift_act" joint="lift"/></actuator>'
        '<keyframe><key name="home" qpos="0 0" ctrl="0 0"/></keyframe>'
        '</mujoco>')
    urdf = ET.fromstring(
        '<robot name="r"><link name="base"/><link name="arm"/>'
        '<link name="plate"/>'
        '<joint name="lift" type="prismatic"><parent link="base"/>'
        '<child link="arm"/><axis xyz="0 1 0"/></joint>'
        '<joint name="push" type="prismatic"><parent link="base"/>'
        '<child link="plate"/><axis xyz="1 0 0"/></joint></robot>')
    diagonal = 2 ** -0.5
    close_loops(mjcf, urdf, {
        "closures": [{"link_a": "arm", "link_b": "plate",
                      "point": [0.0, 0.0, 0.0],
                      "axis": [diagonal, diagonal, 0.0],
                      "type": "prismatic"}],
        "dependent": ["lift"], "independent": ["push"], "frame": "base"})
    return mjcf


def test_a_cut_slide_holds_its_link_under_load():
    """The body that holds a cut slide is welded to ``arm`` and takes a
    share of its inertia.  Nearly massless, it made MuJoCo soften the weld
    (by the body's inverse weight) until gravity pulled ``arm`` off the
    wedge by hundreds of millimetres."""
    mjcf = _wedge_loop()
    inertial = {b.get("name"): b.find("inertial") for b in mjcf.iter("body")}
    holder = next(n for n in inertial if n.endswith("_loop0"))
    # shared out, not added: the model weighs what the CAD gives
    assert float(inertial["arm"].get("mass")) + float(
        inertial[holder].get("mass")) == pytest.approx(0.1)
    model = mujoco.MjModel.from_xml_string(ET.tostring(mjcf,
                                                       encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    # nor moved: arm and its holder keep the arm's centre of mass
    arm, held = model.body("arm").id, model.body(holder).id
    com = (model.body_mass[arm] * data.xipos[arm] + model.body_mass[held]
           * data.xipos[held]) / (model.body_mass[arm] + model.body_mass[held])
    assert com == pytest.approx([0.0, 0.01, 0.0], abs=1e-9)
    lift, push = (model.jnt_qposadr[model.joint(n).id]
                  for n in ("lift", "push"))
    off = 0.0
    for _ in range(int(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        # on the wedge, lift = -push; off it, by this much across the slide
        off = max(off, abs(data.qpos[lift] + data.qpos[push]) * 2 ** -0.5)
    assert off < _MOVING_M, f"arm is {off * 1e3:.3f} mm off the wedge"


def test_a_cut_joint_of_another_type_is_refused():
    from sw2robot.exporter.mjcf_export import close_loops

    mjcf = ET.fromstring('<mujoco><worldbody><body name="base"/>'
                         '<body name="arm"/></worldbody></mujoco>')
    urdf = ET.fromstring('<robot name="r"><link name="base"/>'
                         '<link name="arm"/></robot>')
    with pytest.raises(ValueError, match="'planar'"):
        close_loops(mjcf, urdf, {"closures": [
            {"link_a": "base", "link_b": "arm", "point": [0, 0, 0],
             "axis": [0, 0, 1], "type": "planar"}], "frame": "base"})


@pytest.mark.parametrize("kind", ["revolute", "prismatic"])
def test_an_end_without_a_body_of_its_own_is_held_by_the_one_that_carries_it(
        kind):
    """The converter writes no body for a link with no shape and no mass that
    is fixed to its parent; a loop may be cut at such a link."""
    from sw2robot.exporter.mjcf_export import close_loops

    def closed(link_a, link_b):
        inertial = ('<inertial pos="0 0 0" mass="1" '
                    'diaginertia="1e-3 1e-3 1e-3"/>')
        mjcf = ET.fromstring(
            '<mujoco><worldbody><body name="base">' + inertial
            + '<body name="arm"><joint name="h" type="hinge" axis="0 0 1"/>'
            + inertial + '</body><body name="plate" pos="0.1 0 0">'
            '<joint name="p" type="hinge" axis="0 0 1"/>' + inertial
            + '</body></body></worldbody></mujoco>')
        urdf = ET.fromstring(
            '<robot name="r">' + "".join(
                f'<link name="{n}"/>' for n in
                ("base", "arm", "arm_frame", "arm_tip", "plate", "plate_tip"))
            + "".join(
                f'<joint name="{n}" type="{t}"><parent link="{a}"/>'
                f'<child link="{b}"/><origin xyz="{o}"/>'
                '<axis xyz="0 0 1"/></joint>' for n, t, a, b, o in (
                    ("h", "revolute", "base", "arm", "0 0 0"),
                    ("p", "revolute", "base", "plate", "0.1 0 0"),
                    ("f1", "fixed", "arm", "arm_frame", "0 0.02 0"),
                    ("f2", "fixed", "arm_frame", "arm_tip", "0.03 0 0"),
                    ("f3", "fixed", "plate", "plate_tip", "0 0 0.01")))
            + '</robot>')
        close_loops(mjcf, urdf, {"closures": [
            {"link_a": link_a, "link_b": link_b, "point": [0.05, 0.02, 0.01],
             "axis": [0, 0, 1], "type": kind}], "frame": "base"})
        return ET.tostring(mjcf)

    assert closed("arm_tip", "plate_tip") == closed("arm", "plate")


def _split_slide_loop(arm_mass, plate_mass, arm_part_mass=None,
                      link_a="arm", base_mass=1):
    """:func:`_slide_loop` with ``arm`` a link of mass ``arm_mass`` and,
    when ``arm_part_mass`` is given, a fixed child ``arm_part`` carrying
    that mass (a hidden part kept as a frame, with a part hung on it); the
    loop is cut between ``link_a`` and ``plate``."""
    from sw2robot.exporter.mjcf_export import close_loops

    def inertial(mass):
        return (f'<inertial pos="0.01 0 0" mass="{mass}" '
                'diaginertia="1e-3 1e-3 1e-3"/>' if mass else "")
    part = ('' if arm_part_mass is None else
            '<body name="arm_part" pos="0.02 0 0">'
            + inertial(arm_part_mass) + '</body>')
    mjcf = ET.fromstring(
        '<mujoco><worldbody><body name="base">' + inertial(base_mass)
        + '<body name="arm" pos="0 0 0">'
        '<joint name="hinge" type="hinge" axis="0 0 1"/>' + inertial(arm_mass)
        + part + '</body><body name="plate" pos="0.1 0 0">'
        '<joint name="slide" type="slide" axis="1 0 0"/>'
        + inertial(plate_mass) + '</body></body></worldbody>'
        '<actuator><position name="slide_act" joint="slide" kp="100" '
        'kv="10"/></actuator>'
        '<keyframe><key name="home" qpos="0 0" ctrl="0"/></keyframe>'
        '</mujoco>')
    urdf = ET.fromstring(
        '<robot name="r"><link name="base"/><link name="arm"/>'
        '<link name="arm_part"/><link name="plate"/>'
        '<joint name="hinge" type="revolute"><parent link="base"/>'
        '<child link="arm"/><axis xyz="0 0 1"/></joint>'
        '<joint name="fix" type="fixed"><parent link="arm"/>'
        '<child link="arm_part"/><origin xyz="0.02 0 0"/></joint>'
        '<joint name="slide" type="prismatic"><parent link="base"/>'
        '<child link="plate"/><origin xyz="0.1 0 0"/><axis xyz="1 0 0"/>'
        '</joint></robot>')
    close_loops(mjcf, urdf, {"closures": [
        {"link_a": link_a, "link_b": "plate", "point": [0.1, 0.0, 0.0],
         "axis": [1.0, 0.0, 0.0], "type": "prismatic"}],
        "dependent": ["hinge"] if link_a == "arm" else [],
        "independent": ["slide"], "frame": "base"})
    return mjcf


def _mass_props(mjcf):
    model = mujoco.MjModel.from_xml_string(ET.tostring(mjcf,
                                                       encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    mass = model.body_mass.sum()
    com = (model.body_mass[:, None] * data.xipos).sum(0) / mass
    return model, data, mass, com


def test_a_cut_slide_on_a_massless_link_is_held_by_its_rigid_group():
    """``arm`` carries no mass: the slide is held by the body of its rigid
    group that has (``arm_part``).  No mass is made up."""
    mjcf = _split_slide_loop(0, 0.1, 0.1)
    model, data, mass, _ = _mass_props(mjcf)
    assert mass == pytest.approx(1.2)
    data.ctrl[0] = 0.05
    for _ in range(2000):
        mujoco.mj_step(model, data)
    hinge = model.jnt_qposadr[model.joint("hinge").id]
    slide = model.jnt_qposadr[model.joint("slide").id]
    assert abs(data.qpos[slide] - 0.05) < 5e-3
    assert abs(data.qpos[hinge]) < 1e-3


def test_a_cut_slide_whose_link_a_group_has_no_mass_is_held_the_other_way():
    """A cut between a massless fixed ``base`` and ``plate``: the slide body
    sits on ``base`` and is welded to ``plate``, which holds the mass."""
    mjcf = _split_slide_loop(0.1, 0.1, link_a="base", base_mass=0)
    weld = next(mjcf.iter("weld"))
    assert weld.get("body2") == "plate"
    holder = next(b for b in mjcf.iter("body")
                  if b.get("name") == weld.get("body1"))
    assert holder in list(next(b for b in mjcf.iter("body")
                               if b.get("name") == "base"))
    model, data, mass, _ = _mass_props(mjcf)
    assert mass == pytest.approx(0.2)
    data.ctrl[0] = 0.05
    for _ in range(2000):
        mujoco.mj_step(model, data)
    slide = model.jnt_qposadr[model.joint("slide").id]
    assert np.isfinite(data.qpos).all()
    assert abs(data.qpos[slide] - 0.05) < 5e-3


def test_a_cut_slide_keeps_the_mass_where_the_cad_has_it():
    split = _split_slide_loop(0, 0.1, 0.1)
    assert next(split.iter("weld")).get("body2") == "arm_part"
    _, _, mass, com = _mass_props(split)
    assert mass == pytest.approx(1.2)
    assert com == pytest.approx(
        (np.array([0.01, 0, 0]) + 0.1 * np.array([0.03, 0, 0])
         + 0.1 * np.array([0.11, 0, 0])) / 1.2, abs=1e-9)


def test_a_cut_slide_with_no_mass_on_either_side_is_refused():
    with pytest.raises(ValueError, match=r"'arm' and 'plate'.*no mass"):
        _split_slide_loop(0, 0, 0)
