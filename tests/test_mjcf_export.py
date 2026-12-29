"""The MuJoCo (MJCF) export.

Built around the same committed ``.3dxml`` sample mesh the ROS export tests use,
so no SolidWorks and no MuJoCo install are needed for the structural checks; the
one test that actually compiles the model skips when ``mujoco`` is absent.
"""
import math
import os
import shutil
import xml.etree.ElementTree as ET

import pytest

_SAMPLE_MESH = os.path.join("examples", "fingertip", "meshes",
                            "fingertip_back_1.3dxml")


def _make_legged_pkg(tmp_path, robot="rb", tip_frames=False, root=None):
    """A body with two hinge-jointed legs, each ending in a meshed foot.

    Two legs rather than one so the foot detection has to find both, and a
    revolute joint with real effort/velocity limits so the derived damping has
    something to derive from.  ``tip_frames`` hangs a geometry-less frame link
    (a CAD coordinate system) off each foot, and a second frame off the left
    one, the way a tool tip or a sensor mount comes out of the exporter.
    ``root`` names a bare root link holding the base 0.2 m above it, the way
    ``world_link:`` writes one.
    """
    if not os.path.exists(_SAMPLE_MESH):
        pytest.skip("sample .3dxml mesh not present")
    (tmp_path / "meshes").mkdir(parents=True)
    (tmp_path / "urdf").mkdir(parents=True)
    shutil.copy(_SAMPLE_MESH, tmp_path / "meshes" / "part.3dxml")

    def link(name):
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

    def leg(tag, y):
        return (f'  <joint name="{tag}_hip" type="revolute">\n'
                f'    <origin xyz="0 {y} -0.05" rpy="0 0 0"/>\n'
                f'    <parent link="base_link"/><child link="{tag}_foot"/>\n'
                '    <axis xyz="0 1 0"/>\n'
                '    <limit lower="-1.5" upper="1.5" effort="3.0"'
                ' velocity="6.0"/>\n'
                '  </joint>\n' + link(f"{tag}_foot")
                + (frame(f"{tag}_tip", f"{tag}_foot", "0 0 -0.02", "0 0 1.5708")
                   if tip_frames else ""))

    def frame(name, parent, xyz, rpy):
        return (f'  <link name="{name}"/>\n'
                f'  <joint name="{name}_joint" type="fixed">\n'
                f'    <origin xyz="{xyz}" rpy="{rpy}"/>\n'
                f'    <parent link="{parent}"/><child link="{name}"/>\n'
                '  </joint>\n')

    urdf = (f'<?xml version="1.0"?>\n<robot name="{robot}">\n'
            + (frame("base_link", root, "0 0 0.2", "0 0 0").replace(
                '  <link name="base_link"/>\n', f'  <link name="{root}"/>\n')
               if root else "")
            + link("base_link") + leg("l", 0.05) + leg("r", -0.05)
            + (frame("l_marker", "l_tip", "0.01 0 0", "0 0 0")
               if tip_frames else "")
            + '</robot>\n')
    (tmp_path / "urdf" / f"{robot}.urdf").write_text(urdf, encoding="utf-8")
    return str(tmp_path)


def _export(tmp_path, tip_frames=False, root=None, **kwargs):
    from sw2robot.exporter.mjcf_export import write_mjcf_package

    pkg_dir = _make_legged_pkg(tmp_path / "src", robot="rb",
                               tip_frames=tip_frames, root=root)
    out = write_mjcf_package(pkg_dir, "rb", str(tmp_path / "out"), **kwargs)
    mjcf = os.path.join(out, "mjcf", "rb.xml")
    return out, mjcf, ET.parse(mjcf).getroot()


def _named(root, tag):
    return {el.get("name") for el in root.iter(tag)}


def test_package_layout(tmp_path):
    out, mjcf, root = _export(tmp_path)
    assert os.path.basename(out) == "rb_mjcf"
    assert os.path.isfile(mjcf)
    assert os.path.isfile(os.path.join(out, "README.md"))
    assert os.listdir(os.path.join(out, "mjcf", "assets"))
    assert root.tag == "mujoco"
    assert root.get("model") == "rb"          # the assembly, not the URDF stem


def test_joint_damping_comes_from_each_joints_own_limits(tmp_path):
    # effort 3.0 / velocity 6.0 -> 0.5 N*m*s/rad, the servo's torque-speed slope
    _out, _mjcf, root = _export(tmp_path)
    damping = {j.get("name"): j.get("damping")
               for body in root.iter("body") for j in body.findall("joint")}
    assert set(damping) == {"l_hip", "r_hip"}
    assert all(float(v) == pytest.approx(0.5) for v in damping.values())


def test_each_foot_gets_a_contact_sphere_and_a_site(tmp_path):
    _out, _mjcf, root = _export(tmp_path)
    spheres = {g.get("name"): g for g in root.iter("geom")
               if g.get("type") == "sphere"}
    assert set(spheres) == {"l_foot_toe", "r_foot_toe"}
    # sized from the foot's own contact patch, so a real positive radius
    assert all(float(g.get("size")) > 0 for g in spheres.values())
    assert {"l_foot", "r_foot"} <= _named(root, "site")


def test_frame_links_become_sites_and_keep_the_feet_found(tmp_path):
    # The converter writes a frame link as a site (scikit-robot >= 0.4.12);
    # as an empty body at the leg's end it would be the leaf the foot
    # detection picks, and the foot would get no sphere.
    _out, _mjcf, root = _export(tmp_path, tip_frames=True)
    assert not {"l_tip", "r_tip", "l_marker"} & _named(root, "body")
    feet = [b for b in root.iter("body") if b.get("name") in ("l_foot", "r_foot")]
    sites = {s.get("name"): s for b in feet for s in b.findall("site")}
    assert {"l_tip", "r_tip", "l_marker"} <= set(sites)
    assert {g.get("name") for g in root.iter("geom")
            if g.get("type") == "sphere"} == {"l_foot_toe", "r_foot_toe"}

    def floats(el, key):
        return [float(v) for v in el.get(key).split()]

    # poses in the foot's frame: the tip as written, and the marker composed
    # through the tip's 90 degree yaw (+x of the tip is +y of the foot)
    assert floats(sites["l_tip"], "pos") == pytest.approx([0, 0, -0.02], abs=1e-9)
    half = 1.5708 / 2
    assert floats(sites["l_tip"], "quat") == pytest.approx(
        [math.cos(half), 0, 0, math.sin(half)], abs=1e-6)
    assert floats(sites["l_marker"], "pos") == pytest.approx(
        [0, 0.01, -0.02], abs=1e-5)


def test_a_foot_tag_taken_by_a_frame_link_is_refused(tmp_path):
    # Site names are global in MuJoCo: with the frame "l_tip" already a site,
    # a foot tagged "l_tip" would leave the task reading the frame's pose
    # instead of the touch point.
    with pytest.raises(ValueError, match="l_tip"):
        _export(tmp_path, tip_frames=True,
                foot_links={"l_foot": "l_tip", "r_foot": "r_tip"})


def test_foot_extras_can_be_added_twice(tmp_path):
    # re-running the extras on a finished model recognises its own sites
    from sw2robot.exporter.mjcf_export import add_rl_extras

    _out, mjcf, root = _export(tmp_path)
    add_rl_extras(mjcf)
    again = ET.parse(mjcf).getroot()
    assert sorted(_named(again, "site")) == sorted(_named(root, "site"))


def test_imu_site_and_the_sensors_a_task_looks_up_by_name(tmp_path):
    _out, _mjcf, root = _export(tmp_path)
    assert "imu_in_body" in _named(root, "site")
    sensors = {s.get("name") for s in root.find("sensor")}
    assert sensors == {"imu_ang_vel", "imu_lin_vel", "imu_lin_acc",
                       "root_angmom"}


@pytest.mark.parametrize("root", [None, "world", "base_footprint"])
def test_the_imu_sits_on_the_base_link_under_a_world_link_root(tmp_path,
                                                               root):
    # a `world_link: base_footprint` root becomes the MJCF's first body, with
    # the base welded above it; the IMU must still measure the base
    _out, _mjcf, mj = _export(tmp_path, root=root)
    holder = [b.get("name") for b in mj.iter("body")
              if any(s.get("name") == "imu_in_body" for s in b.findall("site"))]
    assert holder == ["base_link"]
    angmom = mj.find("sensor/subtreeangmom")
    assert angmom.get("body") == "base_link"


def test_urdf_base_link_skips_only_a_bare_root():
    from sw2robot.exporter.ros_export import urdf_base_link

    def robot(root_link):
        return ET.fromstring(
            f'<robot name="r">{root_link}<link name="base"><inertial/></link>'
            '<joint name="j" type="fixed"><parent link="plate"/>'
            '<child link="base"/></joint></robot>')

    assert urdf_base_link(robot('<link name="plate"/>')) == "base"
    assert urdf_base_link(robot('<link name="plate"><inertial/></link>')) \
        == "plate"


def test_home_keyframe_stands_on_the_floor(tmp_path):
    _out, _mjcf, root = _export(tmp_path)
    key = root.find("keyframe").find("key")
    assert key.get("name") == "home"
    qpos = [float(v) for v in key.get("qpos").split()]
    # free joint (7) + one entry per hinge
    assert len(qpos) == 7 + 2
    assert qpos[2] > 0.0                       # lifted clear of the ground
    assert qpos[3:7] == [1.0, 0.0, 0.0, 0.0]   # identity orientation


def test_fixed_base_drops_the_legged_robot_extras(tmp_path):
    # An arm bolted to a table has no feet and no IMU, and its keyframe carries
    # no free joint.
    _out, _mjcf, root = _export(tmp_path, floating_base=False)
    assert next(root.iter("freejoint"), None) is None
    assert not [g for g in root.iter("geom") if g.get("type") == "sphere"]
    assert root.find("sensor") is None
    qpos = root.find("keyframe").find("key").get("qpos").split()
    assert len(qpos) == 2


def test_actuator_type_and_forcerange_from_the_effort_limit(tmp_path):
    _out, _mjcf, root = _export(tmp_path, actuator="motor")
    actuators = root.find("actuator")
    assert [a.tag for a in actuators] == ["motor", "motor"]
    # a motor is commanded in torque, so its ctrlrange is the effort limit
    assert all(a.get("ctrlrange") == "-3 3" for a in actuators)


@pytest.mark.parametrize("tip_frames", [False, True])
def test_mujoco_compiles_the_exported_model(tmp_path, tip_frames):
    mujoco = pytest.importorskip("mujoco")
    _out, mjcf, _root = _export(tmp_path, tip_frames=tip_frames)
    model = mujoco.MjModel.from_xml_path(mjcf)
    assert model.nu == 2                       # one actuator per hinge
    assert model.nq == 7 + 2                   # free joint + two hinges
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    for _ in range(100):
        mujoco.mj_step(model, data)
    assert not any(v != v for v in data.qpos)  # no NaN


def test_build_returns_the_same_package_in_memory(tmp_path):
    from sw2robot.exporter.mjcf_export import build_mjcf_package

    pkg_dir = _make_legged_pkg(tmp_path / "src", robot="rb")
    pkg, files = build_mjcf_package(pkg_dir, "rb")
    assert pkg == "rb_mjcf"
    names = {arc for arc, _data in files}
    assert "rb_mjcf/mjcf/rb.xml" in names
    assert "rb_mjcf/README.md" in names
    assert any(n.startswith("rb_mjcf/mjcf/assets/") and n.endswith(".stl")
               for n in names)


def test_package_and_model_names_reject_path_separators(tmp_path):
    from sw2robot.exporter.mjcf_export import mjcf_model_stem, mjcf_pkg_name

    assert mjcf_pkg_name("robot") == "robot_mjcf"
    assert mjcf_pkg_name("robot", "custom") == "custom"
    assert mjcf_model_stem("robot") == "robot"
    assert mjcf_model_stem("robot", "scene.xml") == "scene"
    for bad in ("../evil", "a/b", "a\\b", "."):
        with pytest.raises(ValueError):
            mjcf_pkg_name("robot", bad)
    for bad in ("a/b", "a\\b"):
        with pytest.raises(ValueError):
            mjcf_model_stem("robot", bad)


@pytest.mark.parametrize("fixed_base", [False, True])
def test_light_links_stay_stable_under_the_actuator_damping(tmp_path,
                                                            fixed_base):
    """The position actuators carry a velocity gain (``kv``), which MuJoCo
    integrates implicitly only under ``implicit``/``implicitfast``; under its
    default Euler integrator a light link (the arm's end effector here, a few
    grams with ~5e-6 kg*m^2 about its joint) is thrown out of control within
    a few dozen steps."""
    pytest.importorskip("mujoco")
    from sw2robot.exporter import sim_check
    from sw2robot.exporter.export import build

    src = os.path.join(os.path.dirname(__file__), "fixtures", "ros_examples",
                       "3_DOF_ARM")
    pkg = tmp_path / "3_DOF_ARM"
    shutil.copytree(src, pkg, ignore=shutil.ignore_patterns("addin.urdf"))
    build(str(pkg), mujoco=True, mujoco_fixed_base=fixed_base)
    mjcf = tmp_path / "c_3_DOF_ARM_mjcf" / "mjcf" / "c_3_DOF_ARM.xml"
    report = sim_check.simulate(str(mjcf), seconds=1.0)
    unstable = [f for f in report["findings"]
                if f["code"] in ("sim-unstable", "sim-diverged")]
    assert not unstable, unstable
    option = ET.parse(mjcf).getroot().find("option")
    assert option is not None and option.get("integrator") == "implicitfast"


def _inertia_urdf(moments):
    """A two-link URDF, ``base`` and ``arm``; ``arm`` has these moments."""
    ixx, iyy, izz = moments
    return ET.fromstring(
        '<robot name="rb">'
        '<link name="base"><inertial><mass value="1"/>'
        '<inertia ixx="1e-3" ixy="0" ixz="0" iyy="1e-3" iyz="0" izz="1e-3"/>'
        '</inertial></link>'
        '<link name="arm"><inertial><mass value="0.1"/>'
        f'<inertia ixx="{ixx}" ixy="0" ixz="0" iyy="{iyy}" iyz="0"'
        f' izz="{izz}"/></inertial></link>'
        '</robot>')


def _inertia_mjcf(diaginertia):
    return ET.fromstring(
        '<mujoco><worldbody>'
        '<body name="base"><inertial pos="0 0 0" mass="1"'
        ' diaginertia="0.001 0.001 0.001"/>'
        '<body name="arm"><inertial pos="0 0 0" mass="0.1"'
        f' diaginertia="{diaginertia}"/></body>'
        '</body></worldbody></mujoco>')


def test_an_inertia_rounded_past_the_triangle_inequality_is_balanced():
    from sw2robot.exporter.mjcf_export import balance_inertias

    # A + B = C in the URDF; printed to 9 digits, C came out above A + B
    root = _inertia_mjcf("5.40845218e-06 1.18189401e-05 1.72273923e-05")
    notes = balance_inertias(
        root, _inertia_urdf((5.40845218e-06, 1.18189401e-05,
                             5.40845218e-06 + 1.18189401e-05)))
    a, b, c = (float(v) for v in
               root.find(".//body[@name='arm']/inertial")
               .get("diaginertia").split())
    assert a + b >= c
    assert c == pytest.approx(1.72273923e-05, rel=1e-8)   # the smallest change
    assert a == 5.40845218e-06 and b == 1.18189401e-05
    assert len(notes) == 1 and "'arm'" in notes[0]
    # the sound inertia of base is left as it was
    assert (root.find(".//body[@name='base']/inertial").get("diaginertia")
            == "0.001 0.001 0.001")


def test_an_inertia_far_past_the_triangle_inequality_is_refused():
    from sw2robot.exporter.mjcf_export import balance_inertias

    root = _inertia_mjcf("1e-06 1e-06 2e-06")
    with pytest.raises(ValueError, match=r"link 'arm'.*triangle"):
        balance_inertias(root, _inertia_urdf((1e-6, 1e-6, 3e-6)))


def test_a_mesh_too_thin_for_a_volume_gets_shell_inertia(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    trimesh = pytest.importorskip("trimesh")
    from sw2robot.exporter.mjcf_export import _shell_thin_meshes_file

    (tmp_path / "assets").mkdir()
    trimesh.creation.box(extents=(0.02, 0.02, 1e-12)).export(
        tmp_path / "assets" / "plate.stl")
    trimesh.creation.box(extents=(0.02, 0.02, 0.02)).export(
        tmp_path / "assets" / "base.stl")
    mjcf = tmp_path / "rb.xml"
    mjcf.write_text(
        '<mujoco model="rb"><compiler meshdir="assets"/><asset>'
        '<mesh name="base" file="base.stl"/>'
        '<mesh name="plate" file="plate.stl"/></asset><worldbody>'
        '<body name="base"><freejoint/>'
        '<inertial pos="0 0 0" mass="1" diaginertia="1e-3 1e-3 1e-3"/>'
        '<geom type="mesh" mesh="base"/>'
        '<geom type="mesh" mesh="plate" contype="0" conaffinity="0"/>'
        '</body></worldbody></mujoco>', encoding="utf-8")
    with pytest.raises(ValueError, match="mesh volume is too small"):
        mujoco.MjModel.from_xml_path(str(mjcf))

    notes = _shell_thin_meshes_file(str(mjcf))

    assert len(notes) == 1 and "'plate'" in notes[0]
    meshes = {m.get("name"): m for m in ET.parse(mjcf).getroot().iter("mesh")}
    assert meshes["plate"].get("inertia") == "shell"
    assert meshes["base"].get("inertia") is None      # only what MuJoCo refused
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    # the body keeps the <inertial> it was given
    assert model.body_mass[1] == 1.0
    assert list(model.body_inertia[1]) == pytest.approx([1e-3] * 3)


def _box_and_sliver_pkg(tmp_path, mirrored):
    """``base`` + ``arm`` on one ``.glb`` part: a box, and a second piece of
    two triangles in another colour with no area MuJoCo can use (a sliver of
    a detailed part).  ``mirrored`` reflects the part first, the way
    ``mirror_limbs:`` writes ``<stem>__mirrored_<plane>.glb``."""
    trimesh = pytest.importorskip("trimesh")
    from trimesh.visual import ColorVisuals

    from sw2robot.exporter.limb_mirror import mirror_mesh_file

    (tmp_path / "meshes").mkdir(parents=True)
    (tmp_path / "urdf").mkdir()
    box = trimesh.creation.box(extents=(0.02, 0.02, 0.02))
    box.visual = ColorVisuals(box, face_colors=[200, 50, 50, 255])
    sliver = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1e-4, 0, 0], [2e-4, 1e-12, 0], [3e-4, 0, 1e-12]],
        faces=[[0, 1, 2], [0, 2, 3]], process=False)
    sliver.visual = ColorVisuals(sliver, face_colors=[50, 50, 200, 255])
    scene = trimesh.Scene()
    scene.add_geometry(box, "body")
    scene.add_geometry(sliver, "sliver")
    part = str(tmp_path / "meshes" / "plate.glb")
    scene.export(part)
    name = "plate.glb"
    if mirrored:
        name = "plate__mirrored_yz.glb"
        assert mirror_mesh_file(part, str(tmp_path / "meshes" / name),
                                (-1, 1, 1))

    def link(n):
        return (f'<link name="{n}"><inertial><origin xyz="0 0 0"/>'
                '<mass value="0.2"/><inertia ixx="1e-4" ixy="0" ixz="0"'
                ' iyy="1e-4" iyz="0" izz="1e-4"/></inertial>'
                f'<visual><geometry><mesh filename="../meshes/{name}"/>'
                '</geometry></visual><collision><geometry>'
                f'<mesh filename="../meshes/{name}"/></geometry></collision>'
                '</link>')

    (tmp_path / "urdf" / "rb.urdf").write_text(
        '<robot name="rb">' + link("base")
        + '<joint name="j" type="revolute"><origin xyz="0 0.05 0"/>'
        '<parent link="base"/><child link="arm"/><axis xyz="0 1 0"/>'
        '<limit lower="-1" upper="1" effort="3" velocity="6"/></joint>'
        + link("arm") + '</robot>', encoding="utf-8")
    return str(tmp_path)


@pytest.mark.parametrize("mirrored", [False, True])
def test_a_piece_without_surface_area_is_left_out(tmp_path, mirrored, capsys):
    mujoco = pytest.importorskip("mujoco")
    from sw2robot.exporter.mjcf_export import write_mjcf_package

    pkg = _box_and_sliver_pkg(tmp_path / "src", mirrored)
    out = write_mjcf_package(pkg, "rb", str(tmp_path / "out"))
    mjcf = os.path.join(out, "mjcf", "rb.xml")

    model = mujoco.MjModel.from_xml_path(mjcf)
    assert "1 mesh piece(s) with too little surface area" in capsys.readouterr().out
    root = ET.parse(mjcf).getroot()
    files = {m.get("file") for m in root.iter("mesh")}
    assert sorted(os.listdir(os.path.join(out, "mjcf", "assets"))) == sorted(files)
    for body in ("base", "arm"):
        el = next(b for b in root.iter("body") if b.get("name") == body)
        groups = sorted(g.get("group") for g in el.findall("geom")
                        if g.get("type") == "mesh")
        assert groups == ["2", "3"]          # the box: one visual, one collision
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        assert model.body_mass[bid] == pytest.approx(0.2)
        # the shape of the link stays: the box's own extent
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == bid
                 and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        assert model.geom_rbound[geoms[0]] == pytest.approx(0.01 * 3 ** 0.5,
                                                             rel=1e-3)


def test_a_body_of_only_flat_pieces_keeps_its_body_and_mass(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    trimesh = pytest.importorskip("trimesh")
    from sw2robot.exporter.mjcf_export import _shell_thin_meshes_file

    (tmp_path / "assets").mkdir()
    trimesh.Trimesh(
        vertices=[[0, 0, 0], [1e-4, 0, 0], [2e-4, 1e-12, 0], [3e-4, 0, 1e-12]],
        faces=[[0, 1, 2], [0, 2, 3]], process=False).export(
            tmp_path / "assets" / "plate.stl")
    mjcf = tmp_path / "rb.xml"
    mjcf.write_text(
        '<mujoco model="rb"><compiler meshdir="assets"/><asset>'
        '<mesh name="plate" file="plate.stl"/></asset><worldbody>'
        '<body name="plate"><freejoint/>'
        '<inertial pos="0 0 0" mass="1" diaginertia="1e-3 1e-3 1e-3"/>'
        '<geom type="mesh" mesh="plate" contype="0" conaffinity="0"/>'
        '</body></worldbody></mujoco>', encoding="utf-8")
    with pytest.raises(ValueError, match="too small"):
        mujoco.MjModel.from_xml_path(str(mjcf))

    notes = _shell_thin_meshes_file(str(mjcf))

    assert notes[-1].startswith("1 mesh piece(s)") and "plate" in notes[-1]
    assert not (tmp_path / "assets" / "plate.stl").exists()
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    assert model.nbody == 2 and model.body_mass[1] == 1.0


def _package_bytes(out):
    files = {}
    for dirpath, _dirs, names in os.walk(out):
        for name in names:
            path = os.path.join(dirpath, name)
            with open(path, "rb") as f:
                files[os.path.relpath(path, out)] = f.read()
    return files


def test_an_export_without_mujoco_says_once_it_was_not_checked(
        tmp_path, monkeypatch, capsys):
    import sys

    from sw2robot.exporter.output_gate import MUJOCO_INSTALL

    monkeypatch.setitem(sys.modules, "mujoco", None)    # import fails
    out, _mjcf, _root = _export(tmp_path / "without")
    printed = capsys.readouterr().out
    lines = [ln for ln in printed.splitlines() if "not checked with MuJoCo" in ln]
    assert len(lines) == 1, printed
    assert MUJOCO_INSTALL in lines[0] and "thin meshes" in lines[0]
    assert "rb_mjcf/mjcf/rb.xml" in lines[0]

    monkeypatch.delitem(sys.modules, "mujoco")
    pytest.importorskip("mujoco")
    out_with, _m, _r = _export(tmp_path / "with")
    assert "not checked with MuJoCo" not in capsys.readouterr().out
    # skipping the check changes no file of the package
    assert _package_bytes(out) == _package_bytes(out_with)


def test_the_editor_export_without_mujoco_logs_the_line_once(
        tmp_path, monkeypatch):
    import sys

    from sw2robot.editor.server import export as server_export
    from sw2robot.editor.server import jobs

    pkg_dir = _make_legged_pkg(tmp_path / "src", robot="rb")
    monkeypatch.setitem(sys.modules, "mujoco", None)
    jobs._prog_start("export", ["build MJCF"])
    try:
        server_export._export_mjcf_zip(pkg_dir, "rb")
        log = jobs._prog_snapshot()["log"]
    finally:
        jobs._prog_finish()
    assert sum("not checked with MuJoCo" in ln for ln in log) == 1, log

    monkeypatch.delitem(sys.modules, "mujoco")
    pytest.importorskip("mujoco")
    jobs._prog_start("export", ["build MJCF"])
    try:
        server_export._export_mjcf_zip(pkg_dir, "rb")
        log = jobs._prog_snapshot()["log"]
    finally:
        jobs._prog_finish()
    assert not any("not checked with MuJoCo" in ln for ln in log)


def _export_with_dynamics(tmp_path, dynamics, extra="", **kwargs):
    """The legged package with ``dynamics`` on ``l_hip`` and ``extra`` joints."""
    from sw2robot.exporter.mjcf_export import write_mjcf_package

    pkg_dir = _make_legged_pkg(tmp_path / "src", robot="rb")
    path = os.path.join(pkg_dir, "urdf", "rb.urdf")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    text = text.replace(
        '<child link="l_foot"/>\n',
        '<child link="l_foot"/>\n' + dynamics, 1)
    text = text.replace("</robot>", extra + "</robot>")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    out = write_mjcf_package(pkg_dir, "rb", str(tmp_path / "out"), **kwargs)
    mjcf = os.path.join(out, "mjcf", "rb.xml")
    joints = {j.get("name"): j for body in ET.parse(mjcf).getroot().iter("body")
              for j in body.findall("joint")}
    return out, mjcf, joints


_DYN = '    <dynamics damping="0.05" friction="0.2"/>\n'


def test_urdf_dynamics_add_to_the_backemf_damping(tmp_path):
    out, _mjcf, joints = _export_with_dynamics(tmp_path, _DYN)
    assert float(joints["l_hip"].get("damping")) == pytest.approx(0.55)
    assert float(joints["l_hip"].get("frictionloss")) == pytest.approx(0.2)
    assert float(joints["r_hip"].get("damping")) == pytest.approx(0.5)
    assert joints["r_hip"].get("frictionloss") is None
    with open(os.path.join(out, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    assert "0.55 on 1 joint" in readme and "included" in readme and "`l_hip` damping 0.05" in readme


def test_urdf_dynamics_alone_without_backemf_damping(tmp_path):
    _out, _mjcf, joints = _export_with_dynamics(tmp_path, _DYN,
                                                backemf_damping=False)
    assert float(joints["l_hip"].get("damping")) == pytest.approx(0.05)
    assert float(joints["l_hip"].get("frictionloss")) == pytest.approx(0.2)
    assert joints["r_hip"].get("damping") is None


def test_a_prismatic_and_a_mimic_joint_keep_their_dynamics(tmp_path):
    def link(name):
        return (f'  <link name="{name}"><inertial><mass value="0.1"/>'
                '<inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0"'
                ' izz="1e-4"/></inertial></link>\n')
    extra = (link("plate") + link("arm")
             + '  <joint name="slide" type="prismatic">\n'
             '    <parent link="base_link"/><child link="plate"/>\n'
             '    <axis xyz="0 0 1"/>\n'
             '    <limit lower="0" upper="0.02" effort="10" velocity="0.1"/>\n'
             '    <dynamics damping="2" friction="1.5"/>\n'
             '  </joint>\n'
             '  <joint name="follow" type="revolute">\n'
             '    <parent link="base_link"/><child link="arm"/>\n'
             '    <axis xyz="1 0 0"/>\n'
             '    <limit lower="-1" upper="1" effort="3" velocity="6"/>\n'
             '    <mimic joint="l_hip"/>\n'
             '    <dynamics damping="0.1" friction="0.3"/>\n'
             '  </joint>\n')
    _out, _mjcf, joints = _export_with_dynamics(tmp_path, _DYN, extra=extra,
                                                floating_base=False)
    assert float(joints["slide"].get("damping")) == pytest.approx(102.0)
    assert float(joints["slide"].get("frictionloss")) == pytest.approx(1.5)
    # a mimic follower has no servo, so its own <dynamics damping> and the
    # passive damping of a joint without one: 2 * arm's 1e-4 / 0.02 s
    assert float(joints["follow"].get("damping")) == pytest.approx(0.1 + 0.01)
    assert float(joints["follow"].get("frictionloss")) == pytest.approx(0.3)


def test_zero_dynamics_leave_the_mjcf_byte_for_byte(tmp_path):
    _o, plain, _j = _export_with_dynamics(tmp_path / "a", "")
    _o, zero, _j = _export_with_dynamics(
        tmp_path / "b", '    <dynamics damping="0" friction="0"/>\n')
    with open(plain, "rb") as a, open(zero, "rb") as b:
        assert a.read() == b.read()
