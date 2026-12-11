"""The portable ROS export: package:// URLs + colour .dae meshes, in a
``<robot_name>_description`` package.  No SolidWorks needed -- a synthetic
package is built around one committed sample ``.3dxml`` mesh."""
import io
import os
import re
import shutil

import pytest

_SAMPLE_MESH = os.path.join("examples", "fingertip", "meshes",
                            "fingertip_back_1.3dxml")


def _make_pkg(tmp_path, robot="robot"):
    """A minimal built-package layout (urdf + one mesh) for the converter."""
    if not os.path.exists(_SAMPLE_MESH):
        pytest.skip("sample .3dxml mesh not present")
    (tmp_path / "meshes").mkdir()
    (tmp_path / "urdf").mkdir()
    shutil.copy(_SAMPLE_MESH, tmp_path / "meshes" / "part.3dxml")
    urdf = (
        f'<?xml version="1.0"?>\n<robot name="{robot}">\n'
        '  <link name="base_link">\n'
        '    <visual><geometry>'
        "<mesh filename = '../meshes/part.3dxml'/></geometry></visual>\n"
        '    <collision><geometry>'
        '<mesh filename="../meshes/part.3dxml"/></geometry></collision>\n'
        '  </link>\n</robot>\n')
    (tmp_path / "urdf" / f"{robot}.urdf").write_text(urdf, encoding="utf-8")
    return str(tmp_path)


def _make_fixed_pkg(tmp_path, robot="rb"):
    """A two-link package: parent 'a' + a fixed-joint child 'b', both meshed."""
    if not os.path.exists(_SAMPLE_MESH):
        pytest.skip("sample .3dxml mesh not present")
    (tmp_path / "meshes").mkdir()
    (tmp_path / "urdf").mkdir()
    shutil.copy(_SAMPLE_MESH, tmp_path / "meshes" / "part.3dxml")
    urdf = (
        f'<?xml version="1.0"?>\n<robot name="{robot}">\n'
        '  <link name="a"><visual><geometry>'
        '<mesh filename="../meshes/part.3dxml"/></geometry></visual></link>\n'
        '  <joint name="a__b" type="fixed">\n'
        '    <origin xyz="0.1 0 0" rpy="0 0 0"/>\n'
        '    <parent link="a"/><child link="b"/>\n  </joint>\n'
        '  <link name="b"><visual><geometry>'
        '<mesh filename="../meshes/part.3dxml"/></geometry></visual></link>\n'
        '</robot>\n')
    (tmp_path / "urdf" / f"{robot}.urdf").write_text(urdf, encoding="utf-8")
    return str(tmp_path)


def test_export_merge_fixed_lumps_child_into_parent(tmp_path):
    import xml.etree.ElementTree as ET

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_fixed_pkg(tmp_path, robot="rb")
    files = dict(build_ros_description(pkg_dir, "rb", merge_fixed=True))
    urdf = files["rb_description/urdf/rb_description.urdf"].decode()
    root = ET.fromstring(urdf)

    links = {ln.get("name") for ln in root.findall("link")}
    assert links == {"a"}                       # 'b' lumped into 'a'
    assert not root.findall("joint")            # the fixed joint is gone
    # 'a' now carries both meshes (its own + the moved child's)
    assert len(root.find("link").findall("visual")) == 2
    # without merge_fixed the two links + fixed joint are preserved
    plain = dict(build_ros_description(pkg_dir, "rb"))
    proot = ET.fromstring(plain["rb_description/urdf/rb_description.urdf"].decode())
    assert {ln.get("name") for ln in proot.findall("link")} == {"a", "b"}


def _make_mass_only_pkg(tmp_path, robot="mo"):
    """parent 'a' (meshed + inertial) + a fixed, geometry-less mass-only child
    'pcb', plus the ``mass_only.yaml`` sidecar build() writes for the export."""
    if not os.path.exists(_SAMPLE_MESH):
        pytest.skip("sample .3dxml mesh not present")
    import yaml
    (tmp_path / "meshes").mkdir()
    (tmp_path / "urdf").mkdir()
    shutil.copy(_SAMPLE_MESH, tmp_path / "meshes" / "part.3dxml")
    urdf = (
        f'<?xml version="1.0"?>\n<robot name="{robot}">\n'
        '  <link name="a">\n'
        '    <visual><geometry>'
        '<mesh filename="../meshes/part.3dxml"/></geometry></visual>\n'
        '    <inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="2"/>'
        '<inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial>\n'
        '  </link>\n'
        '  <joint name="a__pcb" type="fixed">\n'
        '    <origin xyz="0.2 0 0" rpy="0 0 0"/>\n'
        '    <parent link="a"/><child link="pcb"/>\n  </joint>\n'
        '  <link name="pcb">\n'          # mass-only: inertial ONLY, no geometry
        '    <inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="3"/>'
        '<inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial>\n'
        '  </link>\n</robot>\n')
    (tmp_path / "urdf" / f"{robot}.urdf").write_text(urdf, encoding="utf-8")
    (tmp_path / "mass_only.yaml").write_text(yaml.safe_dump(["pcb"]),
                                             encoding="utf-8")
    return str(tmp_path)


def test_export_folds_mass_only_link_from_sidecar(tmp_path):
    """End-to-end: build_ros_description reads mass_only.yaml and folds the named
    link into its fixed parent (the ``only=`` path, NOT a full merge_fixed) --
    the exported URDF drops the mass-only link while its weight lands on the
    parent, and every OTHER structure is left as-is."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_mass_only_pkg(tmp_path, robot="mo")
    # default merge_fixed=False: only the sidecar-named mass-only link folds
    files = dict(build_ros_description(pkg_dir, "mo"))
    root = ET.fromstring(
        files["mo_description/urdf/mo_description.urdf"].decode())

    links = {ln.get("name") for ln in root.findall("link")}
    assert "pcb" not in links                     # the mass-only link folded away
    assert links == {"a"}
    assert not root.findall("joint")              # its fixed joint is gone too
    a = root.find("link")
    # weight preserved on the parent (2 + 3 = 5)
    assert abs(float(a.find("inertial").find("mass").get("value")) - 5.0) < 1e-9
    # the fold added no geometry from the geometry-less child
    assert len(a.findall("visual")) == 1

    # sanity: WITHOUT the sidecar the fixed child would survive as a frame
    os.remove(os.path.join(pkg_dir, "mass_only.yaml"))
    plain = dict(build_ros_description(pkg_dir, "mo"))
    proot = ET.fromstring(
        plain["mo_description/urdf/mo_description.urdf"].decode())
    assert {ln.get("name") for ln in proot.findall("link")} == {"a", "pcb"}


def _make_fixed_pkg_with_collision(tmp_path, robot="rc"):
    """parent 'a' + fixed child 'b', both with visual AND collision meshes."""
    if not os.path.exists(_SAMPLE_MESH):
        pytest.skip("sample .3dxml mesh not present")
    (tmp_path / "meshes").mkdir()
    (tmp_path / "urdf").mkdir()
    shutil.copy(_SAMPLE_MESH, tmp_path / "meshes" / "part.3dxml")

    def _link(name):
        m = '<mesh filename="../meshes/part.3dxml"/>'
        return (f'  <link name="{name}">'
                f'<visual><geometry>{m}</geometry></visual>'
                f'<collision><geometry>{m}</geometry></collision></link>\n')
    urdf = (f'<?xml version="1.0"?>\n<robot name="{robot}">\n' + _link("a")
            + '  <joint name="a__b" type="fixed">'
              '<origin xyz="0.1 0 0" rpy="0 0 0"/>'
              '<parent link="a"/><child link="b"/></joint>\n'
            + _link("b") + '</robot>\n')
    (tmp_path / "urdf" / f"{robot}.urdf").write_text(urdf, encoding="utf-8")
    return str(tmp_path)


def test_merge_fixed_plus_coacd_compose(tmp_path, monkeypatch):
    """merge_fixed + collision='coacd' together: the child lumps into the parent
    FIRST, then CoACD decomposes every (now parent-owned) collision block."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter import ros_collision, ros_export

    monkeypatch.setattr(ros_export, "is_coacd_available", lambda: True)
    monkeypatch.setattr(ros_collision, "convex_decomposition",
                        lambda mesh, quality: _two_unit_boxes())

    pkg_dir = _make_fixed_pkg_with_collision(tmp_path, robot="rc")
    files = dict(ros_export.build_ros_description(
        pkg_dir, "rc", merge_fixed=True, collision="coacd"))

    root = ET.fromstring(
        files["rc_description/urdf/rc_description.urdf"].decode())
    assert {ln.get("name") for ln in root.findall("link")} == {"a"}   # merged
    a = root.find("link")
    # a held 2 collision blocks after the merge (its own + b's); CoACD split each
    # into 2 convex parts -> 4 collision blocks, all pointing at coacd part STLs
    cols = a.findall("collision")
    assert len(cols) == 4
    assert all("_collision_" in c.find(".//mesh").get("filename") for c in cols)
    assert len(a.findall("visual")) == 2                 # both visuals lumped in


def test_collision_hull_single_convex_part(tmp_path):
    """collision='hull' replaces the link's collision mesh with ONE convex-hull
    STL (no optional dep, no CoACD), leaving the visual mesh untouched."""
    import xml.etree.ElementTree as ET

    import trimesh

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="fing")
    files = dict(build_ros_description(pkg_dir, "fing", collision="hull"))
    arcs = set(files)

    # the single hull STL ships; the per-link copy STL does NOT
    hull_arc = "fing_description/meshes/part_collision_hull.stl"
    assert hull_arc in arcs
    assert "fing_description/meshes/part.stl" not in arcs
    assert "fing_description/meshes/part.dae" in arcs            # visual untouched

    root = ET.fromstring(files["fing_description/urdf/fing_description.urdf"].decode())
    link = root.find("link")
    cols = link.findall("collision")
    assert len(cols) == 1                                        # one hull, not N
    assert (cols[0].find(".//mesh").get("filename")
            == "package://fing_description/meshes/part_collision_hull.stl")
    assert (link.find("visual").find(".//mesh").get("filename")
            == "package://fing_description/meshes/part.dae")

    # the emitted STL is genuinely a convex hull
    hull = trimesh.load(io.BytesIO(files[hull_arc]), file_type="stl")
    assert hull.is_convex
    assert len(hull.vertices) > 0


def test_collision_hull_preserves_nonidentity_origin(tmp_path):
    """A <collision> with a non-identity <origin> keeps that transform on the
    hull block: the hull STL is emitted in the SOURCE frame, so dropping the
    origin would misplace the collision volume (the same <origin> guarantee the
    CoACD path gives, but hull was never exercised with a moved origin)."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter.ros_export import build_ros_description

    if not os.path.exists(_SAMPLE_MESH):
        pytest.skip("sample .3dxml mesh not present")
    (tmp_path / "meshes").mkdir()
    (tmp_path / "urdf").mkdir()
    shutil.copy(_SAMPLE_MESH, tmp_path / "meshes" / "part.3dxml")
    urdf = (
        '<?xml version="1.0"?>\n<robot name="o">\n'
        '  <link name="base_link">\n'
        '    <visual><geometry>'
        '<mesh filename="../meshes/part.3dxml"/></geometry></visual>\n'
        '    <collision><origin xyz="0.05 0 0" rpy="0 0 0"/><geometry>'
        '<mesh filename="../meshes/part.3dxml"/></geometry></collision>\n'
        '  </link>\n</robot>\n')
    (tmp_path / "urdf" / "o.urdf").write_text(urdf, encoding="utf-8")

    files = dict(build_ros_description(str(tmp_path), "o", collision="hull"))
    link = ET.fromstring(
        files["o_description/urdf/o_description.urdf"].decode()).find("link")
    cols = link.findall("collision")
    assert len(cols) == 1
    assert "part_collision_hull.stl" in cols[0].find(".//mesh").get("filename")
    # the moved origin survives onto the hull block (not zeroed / not dropped)
    xyz = [float(x) for x in cols[0].find("origin").get("xyz").split()]
    assert abs(xyz[0] - 0.05) < 1e-6
    assert abs(xyz[1]) < 1e-6 and abs(xyz[2]) < 1e-6


def test_collision_hull_needs_no_coacd(tmp_path, monkeypatch):
    """hull mode is trimesh-only: it must still emit its convex hull when CoACD
    is unavailable -- this pins the PR's "no optional dependency" claim, which
    the plain hull test can't (it would pass with CoACD installed too)."""
    import trimesh

    from sw2robot.exporter import ros_export

    monkeypatch.setattr(ros_export, "is_coacd_available", lambda: False)
    pkg_dir = _make_pkg(tmp_path, robot="fing")
    files = dict(ros_export.build_ros_description(
        pkg_dir, "fing", collision="hull"))
    hull_arc = "fing_description/meshes/part_collision_hull.stl"
    assert hull_arc in files
    hull = trimesh.load(io.BytesIO(files[hull_arc]), file_type="stl")
    assert hull.is_convex and len(hull.vertices) > 0


def test_mesh_to_dae_scale_and_loadable():
    if not os.path.exists(_SAMPLE_MESH):
        pytest.skip("sample .3dxml mesh not present")
    import trimesh

    from sw2robot.exporter.ros_export import _mesh_to_dae_bytes

    src = trimesh.load(_SAMPLE_MESH)
    src = src.to_geometry() if hasattr(src, "to_geometry") \
        and isinstance(src, trimesh.Scene) else src
    src_m = (src.dump(concatenate=True) if isinstance(src, trimesh.Scene)
             else src).copy()
    src_m.apply_scale(0.001)                    # mm -> m, the same as the export

    data = _mesh_to_dae_bytes(_SAMPLE_MESH)
    assert data and len(data) > 1000
    dae = trimesh.load(io.BytesIO(data), file_type="dae")
    dae = dae.dump(concatenate=True) if isinstance(dae, trimesh.Scene) else dae

    src_ext = src_m.bounds[1] - src_m.bounds[0]
    dae_ext = dae.bounds[1] - dae.bounds[0]
    # round-trips in metres (3DXML mm scaled down), not 1000x off
    for a, b in zip(src_ext, dae_ext):
        assert abs(a - b) < 1e-4
    assert max(dae_ext) < 1.0                   # a fingertip part, not metres-big
    assert dae.visual is not None               # colour/material survived


def test_build_ros_description_layout(tmp_path):
    import trimesh

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="fing")
    files = dict(build_ros_description(pkg_dir, "fing"))
    arcs = set(files)

    assert "fing_description/package.xml" in arcs
    assert "fing_description/CMakeLists.txt" in arcs
    # URDF inside is named after the package by default (not the assembly name)
    assert "fing_description/urdf/fing_description.urdf" in arcs
    assert "fing_description/meshes/part.dae" in arcs       # visual
    assert "fing_description/meshes/part.stl" in arcs       # collision

    urdf = files["fing_description/urdf/fing_description.urdf"].decode()
    import xml.etree.ElementTree as ET
    link = ET.fromstring(urdf).find("link")
    vis = link.find("visual").find(".//mesh").get("filename")
    col = link.find("collision").find(".//mesh").get("filename")
    assert vis == "package://fing_description/meshes/part.dae"
    assert col == "package://fing_description/meshes/part.stl"
    assert ".3dxml" not in urdf and "../meshes" not in urdf

    pxml = files["fing_description/package.xml"].decode()
    assert re.search(r"<name>\s*fing_description\s*</name>", pxml)
    cmake = files["fing_description/CMakeLists.txt"].decode()
    assert "project(fing_description)" in cmake

    # every emitted mesh is real + loadable (colour .dae visual, .stl collision)
    for arc, data in files.items():
        if arc.endswith((".dae", ".stl")):
            m = trimesh.load(io.BytesIO(data), file_type=arc.rsplit(".", 1)[1])
            m = m.dump(concatenate=True) if isinstance(m, trimesh.Scene) else m
            assert len(m.faces) > 0


def test_rviz_tf_marker_scale_sized_to_model(tmp_path):
    """The generated .rviz caps the TF axis ("Marker Scale") at 1.0 and sizes it
    to the model, so the triads don't dwarf a small part."""
    import re as _re

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="fing")
    files = dict(build_ros_description(pkg_dir, "fing", ros_version=2))
    rviz = files["fing_description/rviz/fing_description.rviz"].decode()

    assert "rviz_default_plugins/TF" in rviz
    m = _re.search(r"Marker Scale:\s*([0-9.]+)", rviz)
    assert m, "TF display has no Marker Scale"
    scale = float(m.group(1))
    assert 0.0 < scale <= 1.0


def test_rviz_view_frames_the_model(tmp_path):
    """The generated .rviz points the orbit camera at the model from a distance
    and a grid cell on its scale, not RViz's 10 m / 1 m defaults that leave a
    small robot a dot in the middle of the grid."""
    import re as _re

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="fing")
    files = dict(build_ros_description(pkg_dir, "fing", ros_version=2))
    rviz = files["fing_description/rviz/fing_description.rviz"].decode()
    tf_scale = float(_re.search(r"Marker Scale:\s*([0-9.]+)", rviz).group(1))

    distance = float(_re.search(r"Distance:\s*([0-9.e-]+)", rviz).group(1))
    cell = float(_re.search(r"Cell Size:\s*([0-9.e-]+)", rviz).group(1))
    assert tf_scale <= distance < 10.0 * tf_scale + 1.0
    assert cell < 1.0 or distance > 5.0
    assert _re.search(r"Focal Point:\s*\n\s*X: \S+\n\s*Y: \S+\n\s*Z: \S+", rviz)


def _make_joint_kinds_pkg(tmp_path, robot="jk"):
    """One meshed base and a link per joint kind: revolute (limits that exclude
    zero), continuous, a mimic of the revolute, and fixed."""
    if not os.path.exists(_SAMPLE_MESH):
        pytest.skip("sample .3dxml mesh not present")
    (tmp_path / "meshes").mkdir()
    (tmp_path / "urdf").mkdir()
    shutil.copy(_SAMPLE_MESH, tmp_path / "meshes" / "part.3dxml")

    def child(joint, link, kind, extra=""):
        return (f'  <link name="{link}"/>\n'
                f'  <joint name="{joint}" type="{kind}">\n'
                f'    <parent link="base_link"/><child link="{link}"/>\n'
                '    <axis xyz="0 0 1"/>\n' + extra + '  </joint>\n')

    limit = '    <limit lower="0.2" upper="1.0" effort="1" velocity="1"/>\n'
    urdf = (
        f'<?xml version="1.0"?>\n<robot name="{robot}">\n'
        '  <link name="base_link"><visual><geometry>'
        '<mesh filename="../meshes/part.3dxml"/></geometry></visual></link>\n'
        + child("rev", "a", "revolute", limit)
        + child("cont", "b", "continuous")
        + child("mim", "c", "revolute",
                limit + '    <mimic joint="rev" multiplier="1"/>\n')
        + child("fix", "d", "fixed")
        + '</robot>\n')
    (tmp_path / "urdf" / f"{robot}.urdf").write_text(urdf, encoding="utf-8")
    return str(tmp_path)


def test_ros2_package_ships_xacro_and_ros2_control(tmp_path):
    """A ROS 2 package carries the robot as a xacro macro, a ros2_control
    entry for every moving joint (not the fixed one): the mimic with state
    interfaces and the mimic parameters only, no command interface, and still
    not in the trajectory controller's joints, which lists the others."""
    import xml.etree.ElementTree as ET

    import yaml

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_joint_kinds_pkg(tmp_path)
    files = dict(build_ros_description(pkg_dir, "jk", ros_version=2))
    urdf_dir = "jk_description/urdf/"
    macro = files[urdf_dir + "jk_description.urdf.xacro"].decode()
    assert '<xacro:macro name="jk_description"' in macro
    assert 'name="${prefix}rev"' in macro

    control = files[urdf_dir + "jk_description.ros2_control.xacro"].decode()
    root = ET.fromstring(control)
    joints = {j.get("name"): j for j in root.iter("joint")}
    assert set(joints) == {"${prefix}rev", "${prefix}cont", "${prefix}mim"}
    rev = joints["${prefix}rev"]
    params = {p.get("name"): p.text for p in rev.iter("param")}
    # mock hardware starts at initial_value: 0 is outside [0.2, 1], so 0.2
    assert params == {"min": "0.2", "max": "1", "initial_value": "0.2"}
    assert not [p for p in joints["${prefix}cont"].iter("param")
                if p.get("name") in ("min", "max")]

    cfg = yaml.safe_load(files["jk_description/config/ros2_controllers.yaml"])
    assert cfg["joint_trajectory_controller"]["ros__parameters"]["joints"] \
        == ["rev", "cont"]
    top = files[urdf_dir + "jk_description_control.urdf.xacro"].decode()
    assert "$(find jk_description)/urdf/jk_description.urdf.xacro" in top
    assert "jk_description/launch/control.launch.py" in files
    assert "config" in files["jk_description/CMakeLists.txt"].decode()


def test_ros2_control_holds_mimic_to_its_leader(tmp_path, capsys):
    """gz sim's physics does not apply a URDF <mimic>; gz_ros2_control does,
    for a joint listed in <ros2_control> with its mimic parameters.  So the
    follower is listed, state interfaces only, and an offset (which Humble
    ignores) is reported in the build log."""
    import xml.etree.ElementTree as ET

    import yaml

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_joint_kinds_pkg(tmp_path)
    urdf = tmp_path / "urdf" / "jk.urdf"
    text = urdf.read_text(encoding="utf-8").replace(
        '<mimic joint="rev" multiplier="1"/>',
        '<mimic joint="rev" multiplier="-1" offset="0.1"/>')
    with open(urdf, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    files = dict(build_ros_description(pkg_dir, "jk", ros_version=2))
    control = files["jk_description/urdf/jk_description.ros2_control.xacro"]
    root = ET.fromstring(control.decode())
    mim = next(j for j in root.iter("joint")
               if j.get("name") == "${prefix}mim")
    assert {p.get("name"): p.text for p in mim.iter("param")} == {
        "mimic": "${prefix}rev", "multiplier": "-1", "offset": "0.1"}
    assert [i.get("name") for i in mim.iter("state_interface")] \
        == ["position", "velocity"]
    assert not list(mim.iter("command_interface"))
    cfg = yaml.safe_load(files["jk_description/config/ros2_controllers.yaml"])
    assert "mim" not in \
        cfg["joint_trajectory_controller"]["ros__parameters"]["joints"]
    assert "'mim' has offset 0.1" in capsys.readouterr().out


def test_control_xacro_runs_the_robot_unprefixed(tmp_path):
    """The launched robot's joints must match the controllers config, which
    names them unprefixed, so the top-level xacro offers no prefix; and a
    URDF stem that starts with a digit still gives a valid macro tag."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_joint_kinds_pkg(tmp_path)
    files = dict(build_ros_description(pkg_dir, "jk", ros_version=2,
                                       urdf_name="3axis"))
    top = files["jk_description/urdf/3axis_control.urdf.xacro"].decode()
    assert "prefix" not in top
    root = ET.fromstring(top)     # parses: no <xacro:3axis> tag
    macros = [el.tag.split("}")[-1] for el in root
              if el.tag.startswith("{http://ros.org/wiki/xacro}")
              and el.tag.split("}")[-1] not in ("arg", "include")]
    assert macros == ["_3axis", "_3axis_ros2_control"]
    robot = files["jk_description/urdf/3axis.urdf.xacro"].decode()
    assert 'xacro:macro name="_3axis"' in robot
    launch = files["jk_description/launch/control.launch.py"].decode()
    assert '("~/robot_description", "/robot_description")' in launch
    compile(launch, "control.launch.py", "exec")


def _hang_from_world(pkg_dir, robot, world_extra=""):
    """Root the package's URDF at a ``world`` link, as ``world_link`` does,
    fixed to base_link at an offset and a turn."""
    path = os.path.join(pkg_dir, "urdf", f"{robot}.urdf")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    text = text.replace(
        '<link name="base_link">',
        f'<link name="world">{world_extra}</link>\n'
        '  <joint name="world_to_base_link" type="fixed">\n'
        '    <origin xyz="0.1 0.2 0.3" rpy="0 0 1.5"/>\n'
        '    <parent link="world"/><child link="base_link"/>\n  </joint>\n'
        '  <link name="base_link">', 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def test_world_link_root_is_not_declared_twice_in_the_control_xacro(tmp_path):
    """A URDF rooted at ``world`` (``world_link``) must not put a second
    ``world`` under the control xacro's own: the robot macro starts at the
    base, and its default xyz/rpy are the world-to-base origin, so the
    expanded model has one ``world`` and the robot at its assembly pose."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_joint_kinds_pkg(tmp_path)
    _hang_from_world(pkg_dir, "jk")
    files = dict(build_ros_description(pkg_dir, "jk", ros_version=2))
    urdf_dir = "jk_description/urdf/"
    # the export may move base_link's frame, so the pose to keep is the one
    # in the package's own URDF
    plain = ET.fromstring(files[urdf_dir + "jk_description.urdf"].decode())
    origin = next(j for j in plain.findall("joint")
                  if j.find("parent").get("link") == "world").find("origin")
    xyz, rpy = origin.get("xyz"), origin.get("rpy")

    xacro_ns = "{http://ros.org/wiki/xacro}"
    robot = ET.fromstring(files[urdf_dir + "jk_description.urdf.xacro"].decode())
    macro = robot.find(xacro_ns + "macro")
    assert f"xyz:='{xyz}'" in macro.get("params")
    assert f"rpy:='{rpy}'" in macro.get("params")

    # what xacro makes of the control xacro: its world, then the macro with
    # the wrapper's parent_link and the macro's own xyz/rpy defaults
    top = ET.fromstring(files[urdf_dir + "jk_description_control.urdf.xacro"].decode())
    call = top.find(xacro_ns + "jk_description")
    assert call.get("xyz") is None and call.get("rpy") is None
    text = "".join(ET.tostring(el, encoding="unicode") for el in macro)
    text = (text.replace("${parent_link}", call.get("parent_link"))
            .replace("${prefix}", "").replace("${xyz}", xyz)
            .replace("${rpy}", rpy))
    expanded = list(top.findall("link")) + list(ET.fromstring(f"<r>{text}</r>"))
    links = [el.get("name") for el in expanded if el.tag == "link"]
    assert links.count("world") == 1
    hangs = [el for el in expanded if el.tag == "joint"
             and el.find("parent").get("link") == "world"]
    assert [j.find("child").get("link") for j in hangs] == ["base_link"]
    assert hangs[0].find("origin").get("xyz") == xyz
    assert hangs[0].find("origin").get("rpy") == rpy


def test_world_root_with_more_than_a_hang_is_refused(tmp_path):
    """A root named ``world`` that is not a bare link would lose its
    contents if the ROS 2 export took it out of the macro, so it raises."""
    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_joint_kinds_pkg(tmp_path)
    _hang_from_world(pkg_dir, "jk", world_extra=(
        '<inertial><mass value="1"/>'
        '<inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial>'))
    with pytest.raises(ValueError, match="bare link"):
        build_ros_description(pkg_dir, "jk", ros_version=2)


def test_ros2_package_runs_in_gz_sim(tmp_path):
    """The ROS 2 package also runs in Gazebo: gz_sim.launch.py feeds the
    control xacro gz_ros2_control hardware, the ros2_control xacro then keeps
    the system plugin that starts the controller manager on the same
    controllers config, and the result passes the gz plugin lint."""
    import xml.etree.ElementTree as ET

    from skrobot.urdf.ros_config import GZ_HARDWARE_PLUGIN, GZ_SIM_EXEC_DEPENDS

    from sw2robot.exporter.check import gz_plugin_findings
    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_joint_kinds_pkg(tmp_path)
    files = dict(build_ros_description(pkg_dir, "jk", ros_version=2))
    pkg = "jk_description/"

    launch = files[pkg + "launch/gz_sim.launch.py"].decode()
    compile(launch, "gz_sim.launch.py", "exec")
    assert "urdf/jk_description_control.urdf.xacro" in launch
    assert GZ_HARDWARE_PLUGIN in launch
    assert "joint_trajectory_controller" in launch
    assert "/clock" in files[pkg + "config/ros_gz_bridge.yaml"].decode()
    package_xml = files[pkg + "package.xml"].decode()
    for dep in GZ_SIM_EXEC_DEPENDS:
        assert package_xml.count(f"<exec_depend>{dep}</exec_depend>") == 1

    xacro_ns = "{http://ros.org/wiki/xacro}"
    control = ET.fromstring(
        files[pkg + "urdf/jk_description.ros2_control.xacro"].decode())
    macro = control.find(xacro_ns + "macro")
    cond = macro.find(xacro_ns + "if")
    assert cond.get("value") == f"${{plugin == '{GZ_HARDWARE_PLUGIN}'}}"
    params = cond.find("gazebo/plugin/parameters").text
    assert params == "$(find jk_description)/config/ros2_controllers.yaml"

    # what xacro makes of the macro for plugin:=gz_ros2_control/GazeboSimSystem
    expanded = ET.Element("robot", name="jk")
    for el in macro:
        if el.tag == xacro_ns + "if":
            expanded.extend(el)
        else:
            expanded.append(el)
    text = ET.tostring(expanded, encoding="unicode").replace(
        "${plugin}", GZ_HARDWARE_PLUGIN).replace("${prefix}", "")
    assert gz_plugin_findings(text) == []


def test_gz_sim_all_fixed_has_no_control_system(tmp_path):
    from xml.etree import ElementTree as ET

    import yaml

    from sw2robot.exporter.ros_export import GZ_SENSORS_SIDECAR, build_ros_description

    pkg_dir = _make_joint_kinds_pkg(tmp_path)
    path = tmp_path / "urdf" / "jk.urdf"
    robot = ET.parse(path)
    for joint in robot.findall("joint"):
        joint.set("type", "fixed")
        for element in list(joint):
            if element.tag not in {"parent", "child", "origin"}:
                joint.remove(element)
    robot.write(path, encoding="utf-8")
    (tmp_path / GZ_SENSORS_SIDECAR).write_text(yaml.safe_dump([
        {"name": "base_imu", "type": "imu", "link": "base_link"},
    ]), encoding="utf-8")

    files = dict(build_ros_description(pkg_dir, "jk", ros_version=2))
    launch = files["jk_description/launch/gz_sim.launch.py"].decode()
    assert "CONTROLLERS = []" in launch
    control = ET.fromstring(files["jk_description/urdf/jk_description.ros2_control.xacro"])
    ns = {"xacro": "http://ros.org/wiki/xacro"}
    macro = control.find("xacro:macro", ns)
    gazebo = macro.find("xacro:if", ns)
    hardware = macro.find("xacro:unless", ns)
    assert macro.find("ros2_control") is None
    assert [plugin.get("filename") for plugin in gazebo.findall("gazebo/plugin")] == [
        "gz-sim-imu-system",
    ]
    sensor = gazebo.find("gazebo/sensor")
    assert sensor.get("name") == "base_imu"
    assert sensor.findtext("gz_frame_id") == "${prefix}base_link"
    assert hardware.get("value") == gazebo.get("value")
    assert hardware.find("ros2_control") is not None
    bridge = yaml.safe_load(files["jk_description/config/ros_gz_bridge.yaml"])
    assert [entry["ros_topic_name"] for entry in bridge] == ["/clock", "/base_imu"]


def test_gz_sensors_from_the_joint_config_reach_gazebo_and_ros(tmp_path):
    """``gazebo_sensors:`` (as build() leaves it beside the package) puts each
    sensor in the Gazebo half of the ros2_control xacro, ``${prefix}``-ed
    like the robot macro, names contact collisions as Gazebo renames them,
    and bridges every topic to ROS."""
    import xml.etree.ElementTree as ET

    import yaml
    from skrobot.urdf.ros_config import GZ_HARDWARE_PLUGIN

    from sw2robot.exporter.check import gz_plugin_findings
    from sw2robot.exporter.ros_export import GZ_SENSORS_SIDECAR, build_ros_description

    pkg_dir = _make_joint_kinds_pkg(tmp_path)
    urdf_path = tmp_path / "urdf" / "jk.urdf"
    urdf_path.write_text(urdf_path.read_text(encoding="utf-8").replace(
        '<link name="base_link"><visual><geometry>'
        '<mesh filename="../meshes/part.3dxml"/></geometry></visual></link>',
        '<link name="base_link"><visual><geometry>'
        '<mesh filename="../meshes/part.3dxml"/></geometry></visual>'
        '<collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>'
        '</link>'), encoding="utf-8")
    (tmp_path / GZ_SENSORS_SIDECAR).write_text(yaml.safe_dump([
        {"name": "body_imu", "type": "imu", "link": "d", "update_rate": 200},
        {"name": "base_contact", "type": "contact", "link": "base_link",
         "topic": "contacts/base"}]), encoding="utf-8")
    files = dict(build_ros_description(pkg_dir, "jk", ros_version=2))
    pkg = "jk_description/"

    xacro_ns = "{http://ros.org/wiki/xacro}"
    control = ET.fromstring(
        files[pkg + "urdf/jk_description.ros2_control.xacro"].decode())
    cond = control.find(xacro_ns + "macro").find(xacro_ns + "if")
    refs = {g.get("reference"): g.find("sensor") for g in cond.findall("gazebo")
            if g.get("reference")}
    assert refs["${prefix}d"].findtext("gz_frame_id") == "${prefix}d"
    assert refs["${prefix}d"].findtext("update_rate") == "200"
    # the macro hangs base_link from world, so base_link is not lumped and
    # keeps its own collision name
    assert [c.text for c in refs["${prefix}base_link"].findall("contact/collision")] \
        == ["${prefix}base_link_collision"]
    assert refs["${prefix}base_link"].findtext("contact/topic") == "/contacts/base"

    bridge = yaml.safe_load(files[pkg + "config/ros_gz_bridge.yaml"])
    assert [e["ros_topic_name"] for e in bridge] == \
        ["/clock", "/body_imu", "/contacts/base"]

    # what xacro makes of it: the sensors pass the Gazebo lint
    macro = control.find(xacro_ns + "macro")
    robot = ET.fromstring(files[pkg + "urdf/jk_description.urdf"].decode())
    expanded = ET.Element("robot", name="jk")
    expanded.append(ET.Element("link", name="world"))
    hang = ET.SubElement(expanded, "joint", name="world_to_base_link_joint", type="fixed")
    ET.SubElement(hang, "parent", link="world")
    ET.SubElement(hang, "child", link="base_link")
    expanded.extend(el for el in robot if el.tag in ("link", "joint"))
    for el in macro:
        expanded.extend(el if el.tag == xacro_ns + "if" else [el])
    text = ET.tostring(expanded, encoding="unicode").replace(
        "${plugin}", GZ_HARDWARE_PLUGIN).replace("${prefix}", "")
    assert gz_plugin_findings(text) == []


@pytest.mark.parametrize("entries, match", [
    ([{"name": "s", "type": "camera", "link": "base_link"}], "type"),
    ([{"name": "s", "type": "imu"}], "missing"),
    ([{"name": "s", "type": "imu", "link": "base_link", "rate": 5}], "unknown key"),
    ([{"name": "s", "type": "imu", "link": "nowhere"}], "nowhere"),
    ({"name": "s"}, "list"),
])
def test_gz_sensors_reject_a_bad_config(tmp_path, entries, match):
    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_joint_kinds_pkg(tmp_path)
    with pytest.raises(ValueError, match=match):
        build_ros_description(pkg_dir, "jk", ros_version=2, gazebo_sensors=entries)


def test_gz_spawn_height_keeps_a_swinging_link_off_the_ground():
    """The Gazebo spawn height comes from the package's own collision
    meshes and clears the ground for every joint value: a 0.1 m arm on a
    hinge at the origin could swing 0.1 m down, so it starts above that."""
    import trimesh

    from sw2robot.exporter.ros_export import _gz_spawn_z

    box = trimesh.creation.box(extents=(0.1, 0.02, 0.02))
    box.apply_translation((0.05, 0.0, 0.0))
    stl = trimesh.exchange.stl.export_stl(box)
    urdf = (
        '<robot name="arm"><link name="base_link"/>'
        '<link name="arm"><collision><geometry>'
        '<mesh filename="package://arm_description/meshes/arm.stl"/>'
        '</geometry></collision></link>'
        '<joint name="hinge" type="continuous"><parent link="base_link"/>'
        '<child link="arm"/><axis xyz="0 1 0"/></joint></robot>')
    files = [("arm_description/urdf/arm.urdf", urdf.encode()),
             ("arm_description/meshes/arm.stl", stl)]
    z = _gz_spawn_z(files, "arm_description/urdf/arm.urdf", "arm_description")
    assert z >= 0.1


def test_gz_plugin_findings_flag_a_limp_robot():
    """gz_ros2_control hardware with no system plugin is an error."""
    from sw2robot.exporter.check import gz_plugin_findings

    urdf = ('<robot name="r"><ros2_control name="s" type="system"><hardware>'
            '<plugin>gz_ros2_control/GazeboSimSystem</plugin></hardware>'
            '</ros2_control></robot>')
    findings = gz_plugin_findings(urdf, "r.urdf")
    assert [(f.code, f.severity) for f in findings] == [("gz-plugin", "error")]
    assert "r.urdf" in findings[0].subjects


def test_build_ros_description_custom_mesh_dir(tmp_path):
    """``mesh_dir`` moves the emitted meshes (and repoints the URDF's
    package:// refs) to a custom package-relative directory."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="fing")
    files = dict(build_ros_description(pkg_dir, "fing", mesh_dir="urdf/mesh"))
    arcs = set(files)

    # meshes ship under the custom dir, NOT the default meshes/
    assert "fing_description/urdf/mesh/part.dae" in arcs
    assert "fing_description/urdf/mesh/part.stl" in arcs
    assert not any(a.startswith("fing_description/meshes/") for a in arcs)

    urdf = files["fing_description/urdf/fing_description.urdf"].decode()
    link = ET.fromstring(urdf).find("link")
    assert (link.find("visual").find(".//mesh").get("filename")
            == "package://fing_description/urdf/mesh/part.dae")
    assert (link.find("collision").find(".//mesh").get("filename")
            == "package://fing_description/urdf/mesh/part.stl")


def test_ros_mesh_dir_default_and_validation():
    from sw2robot.exporter.ros_export import ros_mesh_dir

    # default + blank fall back to 'meshes'
    assert ros_mesh_dir() == "meshes"
    assert ros_mesh_dir("") == "meshes"
    assert ros_mesh_dir("   ") == "meshes"
    # trims surrounding slashes, normalises back-slashes, keeps subdirs
    assert ros_mesh_dir("/urdf/mesh/") == "urdf/mesh"
    assert ros_mesh_dir("urdf\\mesh") == "urdf/mesh"
    # an escaping / absolute / malformed path is rejected
    for bad in ("../evil", "urdf/../mesh", "a//b", "me sh", "/", ".."):
        with pytest.raises(ValueError):
            ros_mesh_dir(bad)


def test_build_ros2_description_layout(tmp_path):
    """ros_version=2 emits an ament_cmake manifest + launch + rviz, on top of
    the same package:// URDF and converted meshes."""
    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="fing")
    files = dict(build_ros_description(pkg_dir, "fing", ros_version=2))
    arcs = set(files)

    # same description payload as ROS 1 (URDF named after the package)
    assert "fing_description/urdf/fing_description.urdf" in arcs
    assert "fing_description/meshes/part.dae" in arcs
    assert "fing_description/meshes/part.stl" in arcs
    urdf = files["fing_description/urdf/fing_description.urdf"].decode()
    assert "package://fing_description/meshes/part.dae" in urdf

    # ROS 2 specific files
    assert "fing_description/launch/display.launch.py" in arcs
    assert "fing_description/rviz/fing_description.rviz" in arcs

    pxml = files["fing_description/package.xml"].decode()
    assert 'format="3"' in pxml
    assert "<buildtool_depend>ament_cmake</buildtool_depend>" in pxml
    assert "<build_type>ament_cmake</build_type>" in pxml

    cmake = files["fing_description/CMakeLists.txt"].decode()
    assert "find_package(ament_cmake REQUIRED)" in cmake
    assert "ament_package()" in cmake
    assert "launch rviz" in cmake

    launch = files["fing_description/launch/display.launch.py"].decode()
    assert "robot_state_publisher" in launch
    assert 'get_package_share_directory("fing_description")' in launch
    assert '"fing_description.urdf"' in launch     # urdf named after the package
    assert '"fing_description.rviz"' in launch
    # the launch python must be syntactically valid
    compile(launch, "display.launch.py", "exec")

    rviz = files["fing_description/rviz/fing_description.rviz"].decode()
    assert "RobotModel" in rviz
    assert "Fixed Frame: base_link" in rviz   # the urdf's root link


def test_invalid_ros_version_rejected(tmp_path):
    import pytest

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="r")
    with pytest.raises(ValueError, match="ros_version"):
        build_ros_description(pkg_dir, "r", ros_version=3)


_CLOSURES = {
    "closures": [{"link_a": "c", "link_b": "d",
                  "point": [0.01, 0.02, 0.03], "axis": [0.0, 0.0, 1.0]}],
    "dependent": ["c__d", "e__f"],
    "independent": ["a__b"],
}


def _add_closure_links(pkg_dir, robot, parent="base_link"):
    """Hang the links ``_CLOSURES`` names (``c``, ``d``) off ``parent``."""
    path = os.path.join(pkg_dir, "urdf", f"{robot}.urdf")
    with open(path, encoding="utf-8") as f:
        urdf = f.read()
    extra = "".join(
        f'  <link name="{child}"/>\n'
        f'  <joint name="{up}__{child}" type="continuous">'
        f'<parent link="{up}"/><child link="{child}"/>'
        '<axis xyz="0 0 1"/></joint>\n'
        for up, child in ((parent, "c"), ("c", "d")))
    with open(path, "w", encoding="utf-8") as f:
        f.write(urdf.replace("</robot>", extra + "</robot>"))


def test_ros2_loop_closures_ship_ik_relay_and_config(tmp_path):
    # a detected closed loop ships the skrobot IK relay + closure config + a
    # launch wired GUI -> relay -> robot_state_publisher so the loop tracks
    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="fb")
    _add_closure_links(pkg_dir, "fb")
    files = dict(build_ros_description(pkg_dir, "fb", ros_version=2,
                                       loop_closures=_CLOSURES))
    arcs = set(files)
    assert "fb_description/config/loop_closures.yaml" in arcs
    assert "fb_description/scripts/loop_closure_relay.py" in arcs

    import yaml
    parsed = yaml.safe_load(files["fb_description/config/loop_closures.yaml"])
    assert parsed["dependent"] == ["c__d", "e__f"]
    assert parsed["independent"] == ["a__b"]
    assert parsed["closures"][0]["link_a"] == "c"

    # relay node is valid python, pure-numpy URDF FK + the IK loop closure
    relay = files["fb_description/scripts/loop_closure_relay.py"].decode()
    compile(relay, "loop_closure_relay.py", "exec")
    assert "joint_states_source" in relay and "_resid" in relay
    assert "skrobot" not in relay              # no pip-only dependency

    launch = files["fb_description/launch/display.launch.py"].decode()
    compile(launch, "display.launch.py", "exec")
    assert '("joint_states", "joint_states_source")' in launch
    assert "loop_closure_relay.py" in launch

    cmake = files["fb_description/CMakeLists.txt"].decode()
    assert "config" in cmake and "scripts/loop_closure_relay.py" in cmake
    pxml = files["fb_description/package.xml"].decode()
    assert "python3-numpy" in pxml and "<exec_depend>rclpy</exec_depend>" in pxml
    assert "scikit-robot" not in pxml          # only rosdep-resolvable deps


def test_ros2_loop_closures_autoload_from_sidecar(tmp_path):
    # the editor's ZIP export calls build_ros_description directly (no model);
    # a loop_closures.yaml build() left beside the package must still ship
    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="sc")
    _add_closure_links(pkg_dir, "sc")
    import yaml
    (tmp_path / "loop_closures.yaml").write_text(
        yaml.safe_dump(_CLOSURES), encoding="utf-8")
    # note: NO loop_closures kwarg -- must be picked up from the sidecar
    files = dict(build_ros_description(pkg_dir, "sc", ros_version=2))
    assert "sc_description/scripts/loop_closure_relay.py" in files
    cfg = files["sc_description/config/loop_closures.yaml"].decode()
    assert "c__d" in cfg and "a__b" in cfg


def test_dae_pure_black_lifted_to_dark_grey(tmp_path):
    # a pure-black COLLADA material renders as a RED fallback in RViz2/Ogre;
    # _collada_meshes must lift near-black faces to a dark grey (>=12/255)
    import numpy as np
    import trimesh

    from sw2robot.exporter.ros_export import _collada_meshes

    box = trimesh.creation.box(extents=(1, 1, 1))
    # half the faces pure black, half a real colour (blue) -> two materials
    fc = np.tile([0, 0, 0, 255], (len(box.faces), 1)).astype(np.uint8)
    fc[: len(box.faces) // 2] = [0, 0, 200, 255]
    box.visual.face_colors = fc
    parts = _collada_meshes(box)
    allc = np.vstack([p.visual.face_colors for p in parts])
    # no face is left pure black (RGB all < 12); the blue is untouched
    assert not ((allc[:, :3] < 12).all(axis=1)).any()
    assert (allc[:, 2] == 200).any()           # the blue survives


def test_ros2_without_couplings_has_no_relay(tmp_path):
    # the plain ROS 2 package (no loop) keeps the simple GUI -> RSP launch and
    # ships none of the coupling machinery
    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="pl")
    files = dict(build_ros_description(pkg_dir, "pl", ros_version=2))
    arcs = set(files)
    assert "pl_description/config/loop_closures.yaml" not in arcs
    assert "pl_description/scripts/loop_closure_relay.py" not in arcs
    launch = files["pl_description/launch/display.launch.py"].decode()
    assert "joint_states_source" not in launch
    pxml = files["pl_description/package.xml"].decode()
    assert "rclpy" not in pxml


def test_glb_up_y_turns_only_the_glb(tmp_path):
    # glb_up="y" writes glTF's Y up, (x, y, z) -> (x, z, -y), for loaders that
    # turn glTF from Y up to Z up; the default keeps the link frame's Z up
    import io

    import numpy as np
    import trimesh

    from sw2robot.exporter.ros_export import ISAAC_CTX_FMT, build_ros_description

    def bounds(files, name):
        m = trimesh.load(io.BytesIO(files[name]),
                         file_type=name.rsplit(".", 1)[1])
        m = m.to_geometry() if isinstance(m, trimesh.Scene) else m
        return np.asarray(m.bounds)

    pkg_dir = _make_pkg(tmp_path, robot="u")
    z = dict(build_ros_description(pkg_dir, "u", ctx_fmt=ISAAC_CTX_FMT))
    y = dict(build_ros_description(pkg_dir, "u", ctx_fmt=ISAAC_CTX_FMT,
                                   glb_up="y"))
    glb, stl = "u_description/meshes/part.glb", "u_description/meshes/part.stl"
    bz, by = bounds(z, glb), bounds(y, glb)
    assert np.allclose(by[:, 0], bz[:, 0], atol=1e-6)            # x stays
    assert np.allclose(by[:, 1], bz[:, 2], atol=1e-6)            # y <- z
    assert np.allclose(by[:, 2], -bz[::-1, 1], atol=1e-6)        # z <- -y
    assert not np.allclose(bz[:, 1], bz[:, 2])                   # a real test
    assert z[stl] == y[stl]                                      # stl untouched
    with pytest.raises(ValueError):
        build_ros_description(pkg_dir, "u", ctx_fmt=ISAAC_CTX_FMT, glb_up="x")


def test_glb_ctx_exports_uniform_glb(tmp_path):
    import io
    import xml.etree.ElementTree as ET

    import trimesh

    from sw2robot.exporter.ros_export import GLB_CTX_FMT, build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="g")
    files = dict(build_ros_description(pkg_dir, "g", ctx_fmt=GLB_CTX_FMT))

    assert "g_description/meshes/part.glb" in files
    assert not any(a.endswith((".dae", ".stl")) for a in files)   # uniform glb
    link = ET.fromstring(
        files["g_description/urdf/g_description.urdf"].decode()).find("link")
    for ctx in ("visual", "collision"):
        assert (link.find(ctx).find(".//mesh").get("filename")
                == "package://g_description/meshes/part.glb")
    m = trimesh.load(io.BytesIO(files["g_description/meshes/part.glb"]),
                     file_type="glb")
    m = m.dump(concatenate=True) if isinstance(m, trimesh.Scene) else m
    assert len(m.faces) > 0


def test_colour_override_repaints_visual_mesh(tmp_path):
    """A per-link colour override repaints the <visual> mesh one solid colour
    (keyed by the mesh basename), overriding the CAD colours, in both the direct
    GLB converter and the full .dae export."""
    if not os.path.exists(_SAMPLE_MESH):
        pytest.skip("sample .3dxml mesh not present")
    import numpy as np
    import trimesh

    from sw2robot.exporter.ros_export import (
        _hex_to_rgba,
        _mesh_to_glb_bytes,
        build_ros_description,
    )

    assert (_hex_to_rgba("#1188ff") == np.array([0x11, 0x88, 0xFF, 255])).all()
    assert _hex_to_rgba("#abc") is None and _hex_to_rgba(None) is None

    # direct GLB converter: every vertex/face wears the solid override colour
    glb = _mesh_to_glb_bytes(_SAMPLE_MESH, color="#1188ff")
    m = trimesh.load(io.BytesIO(glb), file_type="glb")
    m = m.dump(concatenate=True) if isinstance(m, trimesh.Scene) else m
    vis = m.visual.to_color() if m.visual.kind == "texture" else m.visual
    cols = np.asarray(vis.vertex_colors)
    assert len(cols) and (cols[:, :3] == [0x11, 0x88, 0xFF]).all()

    # full export threads `colors` (keyed by the mesh basename 'part') into .dae
    pkg_dir = _make_pkg(tmp_path, robot="fing")
    files = dict(build_ros_description(pkg_dir, "fing",
                                       colors={"part": "#1188ff"}))
    dae_txt = files["fing_description/meshes/part.dae"].decode()
    triples = {tuple(round(float(x), 2) for x in c.split()[:3])
               for c in re.findall(r"<color[^>]*>([^<]+)</color>", dae_txt)}
    assert (0.07, 0.53, 1.0) in triples           # #1188ff in 0..1 floats

    # with no override the export keeps the mesh's own (non-override) colours
    plain = dict(build_ros_description(pkg_dir, "fing"))
    plain_txt = plain["fing_description/meshes/part.dae"].decode()
    plain_triples = {tuple(round(float(x), 2) for x in c.split()[:3])
                     for c in re.findall(r"<color[^>]*>([^<]+)</color>",
                                         plain_txt)}
    assert (0.07, 0.53, 1.0) not in plain_triples


_STL_CTX = (("visual", "stl"), ("collision", "stl"))


def test_stl_visual_emits_material_from_override(tmp_path):
    """An STL <visual> carries no colour, so the per-link override is emitted as a
    URDF <material><color> (and the collision is stl too)."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="fing")
    files = dict(build_ros_description(pkg_dir, "fing", ctx_fmt=_STL_CTX,
                                       colors={"part": "#1188ff"}))
    # both contexts are stl
    assert "fing_description/meshes/part.stl" in files
    assert not any(a.endswith((".dae", ".glb")) for a in files)

    link = ET.fromstring(
        files["fing_description/urdf/fing_description.urdf"].decode()).find("link")
    mat = link.find("visual").find("material")
    assert mat is not None
    rgba = [round(float(x), 2) for x in mat.find("color").get("rgba").split()]
    assert rgba[:3] == [0.07, 0.53, 1.0]                  # #1188ff
    assert link.find("collision").find("material") is None   # collision: no colour


def test_stl_visual_material_default_when_no_override(tmp_path):
    """With no override, the STL <material> uses the default colour (so the link
    isn't left RViz-default grey)."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter.ros_export import (
        _DEFAULT_VISUAL_RGBA,
        _rgba_attr,
        build_ros_description,
    )

    pkg_dir = _make_pkg(tmp_path, robot="fing")
    files = dict(build_ros_description(pkg_dir, "fing", ctx_fmt=_STL_CTX))
    link = ET.fromstring(
        files["fing_description/urdf/fing_description.urdf"].decode()).find("link")
    mat = link.find("visual").find("material")
    assert mat is not None
    assert mat.find("color").get("rgba") == _rgba_attr(_DEFAULT_VISUAL_RGBA)


def test_dae_visual_emits_no_material(tmp_path):
    """The default dae visual keeps colour in the mesh -> no URDF <material>."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="fing")
    files = dict(build_ros_description(pkg_dir, "fing"))   # default dae/stl
    link = ET.fromstring(
        files["fing_description/urdf/fing_description.urdf"].decode()).find("link")
    assert link.find("visual").find("material") is None


def _two_unit_boxes():
    """Two trivial convex parts (unit cubes), as a decomposition returns them --
    a stand-in for a real CoACD run so tests stay fast + CoACD-free."""
    import trimesh

    a = trimesh.creation.box(extents=(1, 1, 1))
    b = trimesh.creation.box(extents=(1, 1, 1))
    b.apply_translation((2, 0, 0))
    return [a, b]


def test_coacd_collision_expands_into_convex_parts(tmp_path, monkeypatch):
    """collision='coacd' replaces the single <collision> mesh with one block per
    convex part, each pointing at its own part STL; <visual> is untouched."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter import ros_collision, ros_export

    # stub CoACD itself so the test is fast and needs no compiled wheel
    monkeypatch.setattr(ros_export, "is_coacd_available", lambda: True)
    monkeypatch.setattr(ros_collision, "convex_decomposition",
                        lambda mesh, quality: _two_unit_boxes())

    pkg_dir = _make_pkg(tmp_path, robot="c")
    files = dict(ros_export.build_ros_description(pkg_dir, "c",
                                                  collision="coacd"))

    # two convex collision parts emitted, visual still a single .dae
    assert "c_description/meshes/part_collision_0.stl" in files
    assert "c_description/meshes/part_collision_1.stl" in files
    assert "c_description/meshes/part.dae" in files
    assert "c_description/meshes/part.stl" not in files   # no copied collision

    link = ET.fromstring(
        files["c_description/urdf/c_description.urdf"].decode()).find("link")
    cols = link.findall("collision")
    assert len(cols) == 2                                  # expanded 1 -> 2
    refs = {c.find(".//mesh").get("filename") for c in cols}
    assert refs == {"package://c_description/meshes/part_collision_0.stl",
                    "package://c_description/meshes/part_collision_1.stl"}
    # visual is left as the one .dae mesh
    assert (link.find("visual").find(".//mesh").get("filename")
            == "package://c_description/meshes/part.dae")


def test_coacd_decomposition_is_cached(tmp_path, monkeypatch):
    """The slow CoACD run is cached on disk: a second export of the same mesh
    reuses ``meshes/.coacd_cache`` instead of re-running the decomposition."""
    from sw2robot.exporter import ros_collision, ros_export

    calls = {"n": 0}

    def _counting_coacd(mesh, quality):
        calls["n"] += 1
        return _two_unit_boxes()

    monkeypatch.setattr(ros_export, "is_coacd_available", lambda: True)
    monkeypatch.setattr(ros_collision, "convex_decomposition", _counting_coacd)

    pkg_dir = _make_pkg(tmp_path, robot="c")
    ros_export.build_ros_description(pkg_dir, "c", collision="coacd")
    ros_export.build_ros_description(pkg_dir, "c", collision="coacd")
    assert calls["n"] == 1                                 # second run hit cache
    assert os.path.isdir(os.path.join(pkg_dir, "meshes", ".coacd_cache"))


def test_coacd_missing_package_errors(tmp_path, monkeypatch):
    """Requesting collision='coacd' without the optional package fails with a
    clear, install-pointing error rather than a confusing import traceback."""
    import pytest

    from sw2robot.exporter import ros_export

    monkeypatch.setattr(ros_export, "is_coacd_available", lambda: False)
    pkg_dir = _make_pkg(tmp_path, robot="c")
    with pytest.raises(ValueError, match="pip install coacd"):
        ros_export.build_ros_description(pkg_dir, "c", collision="coacd")


def test_coacd_invalid_quality_rejected(tmp_path, monkeypatch):
    import pytest

    from sw2robot.exporter import ros_export

    monkeypatch.setattr(ros_export, "is_coacd_available", lambda: True)
    pkg_dir = _make_pkg(tmp_path, robot="c")
    with pytest.raises(ValueError, match="coacd_quality"):
        ros_export.build_ros_description(pkg_dir, "c", collision="coacd",
                                         coacd_quality="ultra")


def test_preview_warms_export_cache(tmp_path, monkeypatch):
    """Generating the preview and then exporting with collision='coacd' share the
    on-disk part cache: CoACD runs ONCE per source mesh, and the ROS export ships
    those same convex parts as <collision>."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter import ros_collision, ros_export

    calls = {"n": 0}

    def _counting(mesh, quality):
        calls["n"] += 1
        return _two_unit_boxes()

    monkeypatch.setattr(ros_export, "is_coacd_available", lambda: True)
    monkeypatch.setattr(ros_collision, "is_coacd_available", lambda: True)
    monkeypatch.setattr(ros_collision, "convex_decomposition", _counting)

    pkg_dir = _make_pkg(tmp_path, robot="c")
    # 1) generate the preview (decomposes the one mesh -> 1 CoACD run)
    ros_export.collision_preview_glbs(pkg_dir, "c", quality="balanced")
    assert calls["n"] == 1
    # 2) export with collision='coacd' -- reuses the cache, no second CoACD run
    files = dict(ros_export.build_ros_description(pkg_dir, "c",
                                                  collision="coacd"))
    assert calls["n"] == 1                        # cache shared (no recompute)

    # the export's <collision> blocks point at the convex parts
    assert "c_description/meshes/part_collision_0.stl" in files
    assert "c_description/meshes/part_collision_1.stl" in files
    link = ET.fromstring(
        files["c_description/urdf/c_description.urdf"].decode()).find("link")
    assert len(link.findall("collision")) == 2


def test_collision_preview_glbs_per_link(tmp_path, monkeypatch):
    """collision_preview_glbs writes one colour-coded GLB per link with a collision
    mesh, reports progress per link, and shares the export's part cache."""
    import trimesh

    from sw2robot.exporter import ros_collision, ros_export

    monkeypatch.setattr(ros_collision, "is_coacd_available", lambda: True)
    monkeypatch.setattr(ros_collision, "convex_decomposition",
                        lambda mesh, quality: _two_unit_boxes())

    pkg_dir = _make_pkg(tmp_path, robot="c")
    seen = []
    out = ros_export.collision_preview_glbs(
        pkg_dir, "c", quality="balanced",
        progress=lambda d, t, link, rel: seen.append((d, t, link, rel)))

    assert "base_link" in out
    rel = out["base_link"]
    assert rel.startswith("meshes/.coacd_cache/preview/")
    glb_path = os.path.join(pkg_dir, *rel.split("/"))
    assert os.path.isfile(glb_path)
    # progress: one link, done == total, rel reported
    assert seen and seen[-1][0] == seen[-1][1] and seen[-1][3] == rel
    # the preview GLB is loadable and non-empty (two unit boxes merged)
    m = trimesh.load(io.BytesIO(open(glb_path, "rb").read()), file_type="glb")
    m = (m.to_geometry() if isinstance(m, trimesh.Scene)
         and hasattr(m, "to_geometry") else m)
    assert len(m.faces) > 0
    # the part cache the export also uses was populated
    assert os.path.isdir(os.path.join(pkg_dir, "meshes", ".coacd_cache"))


def test_working_package_is_not_modified(tmp_path):
    """The converter only READS the package -- the source urdf/mesh are untouched
    (the working URDF must stay mesh-relative for the viewer / auto-limits)."""
    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="r")
    src_urdf = (tmp_path / "urdf" / "r.urdf").read_text(encoding="utf-8")
    before = sorted(os.listdir(tmp_path / "meshes"))

    build_ros_description(pkg_dir, "r")

    assert (tmp_path / "urdf" / "r.urdf").read_text(encoding="utf-8") == src_urdf
    assert '../meshes/part.3dxml' in src_urdf
    # the source meshes are untouched -- no converted .dae/.stl leaks into the
    # working package (a hidden .mesh_cache/.coacd_cache dir is fine: it speeds a
    # re-export and is never shipped, like the CoACD cache)
    after = [n for n in os.listdir(tmp_path / "meshes") if not n.startswith(".")]
    assert sorted(after) == before


def test_texture_glb_colours_become_collada_materials(tmp_path):
    import numpy as np
    pytest.importorskip("PIL")
    import trimesh
    from PIL import Image
    from trimesh.visual.texture import TextureVisuals

    from sw2robot.exporter.ros_export import _mesh_to_dae_bytes

    mesh = trimesh.creation.box(extents=(1, 1, 1))
    img = Image.new("RGBA", (2, 2))
    img.putdata([(255, 0, 0, 255), (0, 255, 0, 255),
                 (0, 0, 255, 255), (255, 255, 0, 255)])
    uv = np.array([[0.25, 0.25], [0.75, 0.25],
                   [0.25, 0.75], [0.75, 0.75],
                   [0.25, 0.25], [0.75, 0.25],
                   [0.25, 0.75], [0.75, 0.75]])
    mesh.visual = TextureVisuals(uv=uv, image=img)
    src = tmp_path / "textured.glb"
    mesh.export(src, file_type="glb")

    data = _mesh_to_dae_bytes(str(src))
    txt = data.decode("utf-8")
    assert "colors-array" not in txt
    assert txt.count("<effect ") > 1
    # the texture's regions become >=2 distinct non-black material colours
    # (exact RGBA values are UV-interpolated, so don't assert literals)
    cols = re.findall(r"<color[^>]*>([^<]+)</color>", txt)
    distinct = {tuple(round(float(x), 2) for x in c.split()) for c in cols}
    nonblack = {c for c in distinct if any(v > 0.01 for v in c[:3])}
    assert len(nonblack) >= 2

    dae = trimesh.load(io.BytesIO(data), file_type="dae")
    assert isinstance(dae, trimesh.Scene)
    assert len(dae.geometry) > 1


def _write_desc(tmp_path, robot="fing", ros_version=1):
    """Write a real ``<robot>_description`` package to disk (the on-disk form ROS
    tooling sees) and return its directory."""
    from sw2robot.exporter.ros_export import write_ros_description_package

    src = tmp_path / "src"
    src.mkdir()
    pkg_dir = _make_pkg(src, robot=robot)
    return write_ros_description_package(pkg_dir, robot, str(tmp_path / "out"),
                                         ros_version=ros_version)


@pytest.mark.parametrize("ros_version, fmt, build_type",
                         [(1, 2, "catkin"), (2, 3, "ament_cmake")])
def test_package_xml_is_a_valid_ros_manifest(tmp_path, ros_version, fmt,
                                             build_type):
    """The manifest parses + validates under ``catkin_pkg`` -- the same parser
    catkin / colcon use -- not just a string match.  ``parse_package`` validates
    on read, so a malformed package.xml (bad format/build_type, illegal name or
    email, missing required tag) raises ``InvalidPackage`` and fails the test."""
    cp = pytest.importorskip("catkin_pkg.package")

    desc = _write_desc(tmp_path, "fing", ros_version)
    pkg = cp.parse_package(os.path.join(desc, "package.xml"))   # validates here

    assert pkg.name == "fing_description"
    assert pkg.package_format == fmt
    assert pkg.get_build_type() == build_type
    exec_deps = {d.name for d in pkg.exec_depends}
    assert "robot_state_publisher" in exec_deps


@pytest.mark.parametrize("ros_version", [1, 2])
def test_urdf_loads_in_skrobot_with_package_meshes_resolved(tmp_path,
                                                            ros_version):
    """The package loads as a real robot: skrobot parses the URDF into a link
    tree and resolves every ``package://`` mesh to a file with geometry.  No ROS
    environment is needed -- skrobot walks up from the urdf dir to find the
    sibling package -- so this guards URDF validity + mesh wiring in plain CI."""
    pytest.importorskip("skrobot")
    from skrobot.models.urdf import RobotModelFromURDF

    desc = _write_desc(tmp_path, "fing", ros_version)
    robot = RobotModelFromURDF(
        urdf_file=os.path.join(desc, "urdf", "fing_description.urdf"))

    assert "base_link" in [link.name for link in robot.link_list]
    vms = robot.link_list[0].visual_mesh
    vms = vms if isinstance(vms, (list, tuple)) else [vms]
    faces = sum(len(m.faces) for m in vms if hasattr(m, "faces"))
    assert faces > 0, "package:// visual mesh did not resolve to real geometry"


def test_custom_pkg_name_renames_everything(tmp_path):
    """An explicit ``pkg_name`` renames the package dir, the manifest <name>,
    the project(), every ``package://`` URL, AND the urdf file (which defaults
    to the package name) -- the assembly name 'fing' must not leak through."""
    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="fing")
    files = dict(build_ros_description(pkg_dir, "fing",
                                       pkg_name="bambu_a1_description"))
    arcs = set(files)

    assert "bambu_a1_description/package.xml" in arcs
    # urdf defaults to the package name, not the assembly name
    assert "bambu_a1_description/urdf/bambu_a1_description.urdf" in arcs
    assert "bambu_a1_description/meshes/part.dae" in arcs
    assert not any("/fing.urdf" in a for a in arcs)
    assert not any(a.startswith("fing_description/") for a in arcs)

    urdf = files["bambu_a1_description/urdf/bambu_a1_description.urdf"].decode()
    assert "package://bambu_a1_description/meshes/part.dae" in urdf
    pxml = files["bambu_a1_description/package.xml"].decode()
    assert re.search(r"<name>\s*bambu_a1_description\s*</name>", pxml)
    cmake = files["bambu_a1_description/CMakeLists.txt"].decode()
    assert "project(bambu_a1_description)" in cmake


def test_explicit_urdf_name_overrides_package_default(tmp_path):
    """An explicit ``urdf_name`` names the urdf (and ros2 launch/rviz), while
    the package keeps its own name; an empty urdf_name falls back to the pkg."""
    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="fing")
    files = dict(build_ros_description(pkg_dir, "fing", ros_version=2,
                                       pkg_name="my_arm", urdf_name="bambu_a1"))
    assert "my_arm/urdf/bambu_a1.urdf" in files            # explicit stem
    assert "my_arm/rviz/bambu_a1.rviz" in files
    launch = files["my_arm/launch/display.launch.py"].decode()
    assert 'get_package_share_directory("my_arm")' in launch   # pkg unchanged
    assert '"bambu_a1.urdf"' in launch                         # urdf stem
    compile(launch, "display.launch.py", "exec")

    # a '.urdf' suffix on the input is stripped, not doubled
    files2 = dict(build_ros_description(pkg_dir, "fing",
                                        pkg_name="my_arm", urdf_name="foo.urdf"))
    assert "my_arm/urdf/foo.urdf" in files2


def test_custom_pkg_name_ros2_launch_and_rviz(tmp_path):
    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="fing")
    files = dict(build_ros_description(pkg_dir, "fing", ros_version=2,
                                       pkg_name="my_arm"))
    assert "my_arm/launch/display.launch.py" in files
    assert "my_arm/urdf/my_arm.urdf" in files              # urdf = pkg by default
    launch = files["my_arm/launch/display.launch.py"].decode()
    assert 'get_package_share_directory("my_arm")' in launch
    compile(launch, "display.launch.py", "exec")


def test_invalid_pkg_name_rejected():
    import pytest

    from sw2robot.exporter.ros_export import ros_pkg_name, ros_urdf_stem

    assert ros_pkg_name("fing") == "fing_description"          # default
    # the default sanitises an assembly name with capitals/punctuation into a
    # VALID ROS package name (so the no-name export never 400s)
    assert ros_pkg_name("Assem1") == "assem1_description"
    assert ros_pkg_name("My-Robot 2") == "my_robot_2_description"
    assert ros_pkg_name("123") == "robot_123_description"      # must start alpha
    assert ros_pkg_name("fing", "robot_x2") == "robot_x2"      # valid passes
    for bad in ("Bad-Name", "2leading", "has space", "Caps", "-x"):
        with pytest.raises(ValueError, match="invalid ROS package name"):
            ros_pkg_name("fing", bad)
    # urdf stem: defaults to the package, accepts filename-ish names, rejects junk
    assert ros_urdf_stem("my_pkg") == "my_pkg"
    assert ros_urdf_stem("my_pkg", "Bambu_A1-v2") == "Bambu_A1-v2"
    for bad in ("has space", "/etc/passwd", "-x", ".hidden"):
        with pytest.raises(ValueError, match="invalid URDF name"):
            ros_urdf_stem("my_pkg", bad)


def test_robot_tag_follows_the_exported_names(tmp_path):
    """The exported ``<robot name>`` must not keep the CAD assembly name: it
    follows the urdf stem (hence the package name) unless set explicitly."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="Assem1")
    # renaming the package renames the robot too (urdf stem = pkg by default)
    files = dict(build_ros_description(pkg_dir, "Assem1",
                                       pkg_name="bambu_a1_description"))
    urdf = files["bambu_a1_description/urdf/bambu_a1_description.urdf"].decode()
    assert ET.fromstring(urdf).get("name") == "bambu_a1_description"

    # an explicit urdf name wins over the package name ...
    files = dict(build_ros_description(pkg_dir, "Assem1",
                                       pkg_name="bambu_a1_description",
                                       urdf_name="bambu_a1"))
    urdf = files["bambu_a1_description/urdf/bambu_a1.urdf"].decode()
    assert ET.fromstring(urdf).get("name") == "bambu_a1"

    # ... and an explicit robot_tag wins over both, without moving the file
    files = dict(build_ros_description(pkg_dir, "Assem1",
                                       pkg_name="bambu_a1_description",
                                       urdf_name="bambu_a1", robot_tag="A1"))
    urdf = files["bambu_a1_description/urdf/bambu_a1.urdf"].decode()
    assert ET.fromstring(urdf).get("name") == "A1"

    # no names at all: the default package name, not 'Assem1'
    files = dict(build_ros_description(pkg_dir, "Assem1"))
    urdf = files["assem1_description/urdf/assem1_description.urdf"].decode()
    assert ET.fromstring(urdf).get("name") == "assem1_description"


def test_invalid_robot_tag_rejected():
    import pytest

    from sw2robot.exporter.ros_export import ros_robot_tag

    assert ros_robot_tag("my_pkg") == "my_pkg"            # default = urdf stem
    assert ros_robot_tag("my_pkg", "  ") == "my_pkg"      # blank = default
    assert ros_robot_tag("my_pkg", "Bambu_A1-v2") == "Bambu_A1-v2"
    for bad in ("has space", "/etc/passwd", "-x", ".hidden"):
        with pytest.raises(ValueError, match="invalid robot name"):
            ros_robot_tag("my_pkg", bad)


def test_write_pkg_with_custom_name_returns_that_dir(tmp_path):
    from sw2robot.exporter.ros_export import write_ros_description_package

    src = tmp_path / "src"
    src.mkdir()
    pkg_dir = _make_pkg(src, robot="fing")
    out = write_ros_description_package(pkg_dir, "fing", str(tmp_path / "out"),
                                        pkg_name="custom_desc")
    assert os.path.basename(out) == "custom_desc"
    assert os.path.exists(os.path.join(out, "package.xml"))


def test_missing_mesh_aborts_instead_of_half_broken_package(tmp_path):
    from sw2robot.exporter.ros_export import build_ros_description

    (tmp_path / "meshes").mkdir()
    (tmp_path / "urdf").mkdir()
    urdf = ('<?xml version="1.0"?>\n<robot name="r">\n'
            '<link name="base"><visual><geometry>'
            '<mesh filename="../meshes/missing.3dxml"/>'
            '</geometry></visual></link>\n</robot>\n')
    (tmp_path / "urdf" / "r.urdf").write_text(urdf, encoding="utf-8")

    with pytest.raises(RuntimeError, match="no source mesh"):
        build_ros_description(str(tmp_path), "r")
    assert (tmp_path / "urdf" / "r.urdf").read_text(encoding="utf-8") == urdf
    assert sorted(os.listdir(tmp_path / "meshes")) == []


@pytest.mark.parametrize("vfmt,cfmt", [("glb", "stl"), ("dae", "glb"),
                                       ("stl", "glb")])
def test_visual_and_collision_formats_are_independent(tmp_path, vfmt, cfmt):
    """The visual and collision selectors are orthogonal: each context converts
    the same source to its OWN format.  The default (dae/stl) and uniform-glb
    cases are covered elsewhere; this pins the ASYMMETRIC combinations so a
    regression that couples the two (e.g. collision inheriting the visual fmt)
    is caught.  _make_pkg's single link references the one mesh from BOTH a
    <visual> and a <collision>, so the two outputs must be distinct files."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="mix")
    ctx_fmt = (("visual", vfmt), ("collision", cfmt))
    files = dict(build_ros_description(pkg_dir, "mix", ctx_fmt=ctx_fmt))

    # each context's <mesh> points at a file with ITS format's extension
    link = ET.fromstring(
        files["mix_description/urdf/mix_description.urdf"].decode()).find("link")
    assert link.find("visual").find(".//mesh").get("filename") \
        == f"package://mix_description/meshes/part.{vfmt}"
    assert link.find("collision").find(".//mesh").get("filename") \
        == f"package://mix_description/meshes/part.{cfmt}"

    # both output files are shipped; if vfmt==cfmt they'd share one, but here
    # the combos are asymmetric so exactly the two expected files exist
    assert f"mix_description/meshes/part.{vfmt}" in files
    assert f"mix_description/meshes/part.{cfmt}" in files
    mesh_arcs = {a for a in files if a.startswith("mix_description/meshes/")}
    assert mesh_arcs == {f"mix_description/meshes/part.{vfmt}",
                         f"mix_description/meshes/part.{cfmt}"}


def test_build_ros_description_reports_progress(tmp_path):
    """build_ros_description invokes the progress callback for the mesh-convert
    stage with monotonically advancing counts ending at the total (issue #21)."""
    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="rp")
    events = []
    build_ros_description(
        pkg_dir, "rp",
        progress=lambda stage, done, total, detail: events.append(
            (stage, done, total)))

    mesh = [(d, tot) for (s, d, tot) in events if s == "meshes"]
    assert mesh, "no mesh-conversion progress reported"
    total = mesh[-1][1]
    assert total >= 1
    dones = [d for d, _ in mesh]
    assert dones == sorted(dones)             # never regresses
    assert dones[-1] == total                 # ends at 100%
    assert all(tot == total for _d, tot in mesh)


def test_build_ros_description_cancels(tmp_path):
    """should_cancel turning true aborts the build with ExportCancelled rather
    than emitting a half-built package (issue #21 export stop button)."""
    import pytest as _pytest

    from sw2robot.exporter.ros_export import (
        ExportCancelled,
        build_ros_description,
    )

    pkg_dir = _make_pkg(tmp_path, robot="rc")
    with _pytest.raises(ExportCancelled):
        build_ros_description(pkg_dir, "rc", should_cancel=lambda: True)


def test_build_ros_description_cancels_during_collision_warm(tmp_path):
    """A cancel during the parallel CoACD warm aborts promptly via
    _parallel_cancellable (issue #21 — cancel mid-step, not after the whole
    phase), rather than running the whole batch first."""
    import pytest as _pytest

    from sw2robot.exporter.ros_export import (
        ExportCancelled,
        build_ros_description,
        is_coacd_available,
    )

    if not is_coacd_available():
        _pytest.skip("coacd not installed")
    pkg_dir = _make_pkg(tmp_path, robot="rw")
    with _pytest.raises(ExportCancelled):
        build_ros_description(pkg_dir, "rw", collision="coacd",
                              should_cancel=lambda: True)


@pytest.mark.parametrize("fmt", ["stl", "obj", "dae", "glb"])
@pytest.mark.parametrize("zero_origins", [False, True])
def test_combined_link_meshes_on_fingertip(tmp_path, fmt, zero_origins):
    from pathlib import Path
    from xml.etree import ElementTree as ET

    import numpy as np
    import trimesh

    from sw2robot.exporter.export import build
    from sw2robot.exporter.geometry import urdf_origin_matrix
    from sw2robot.exporter.ros_export import build_ros_description

    shutil.copytree("examples/fingertip", tmp_path / "source")
    source = tmp_path / "source"
    robot = Path(build(str(source))).stem
    options = {
        "merge_fixed": True,
        "ros_version": 2,
        "zero_origins": zero_origins,
        "ctx_fmt": (("visual", fmt), ("collision", "stl")),
    }
    baseline = dict(build_ros_description(str(source), robot, **options))
    combined = dict(build_ros_description(
        str(source), robot, **options, combine_link_meshes=True))
    urdf = next(path for path in baseline if path.endswith(".urdf"))
    before, after = [ET.fromstring(files[urdf]) for files in (baseline, combined)]
    assert [link.get("name") for link in before.findall("link")] == [
        link.get("name") for link in after.findall("link")]
    assert [ET.tostring(el) for el in before.findall("link/inertial")] == [
        ET.tostring(el) for el in after.findall("link/inertial")]
    assert any(len(link.findall("visual")) > 1 for link in before.findall("link"))

    def vertices(files, block):
        mesh = block.find("geometry/mesh")
        ref = mesh.get("filename").removeprefix("package://")
        path = tmp_path / ref
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[ref])
        if ref.endswith(".obj"):
            path.with_suffix(".mtl").write_bytes(files[ref[:-4] + ".mtl"])
        loaded = trimesh.load(path, force="mesh")
        return trimesh.transform_points(
            loaded.vertices, urdf_origin_matrix(block.find("origin")))

    for old, new in zip(before.findall("link"), after.findall("link")):
        for context in ("visual", "collision"):
            parts = old.findall(context)
            if not parts:
                assert new.find(context) is None
                continue
            block, = new.findall(context)
            np.testing.assert_allclose(urdf_origin_matrix(block.find("origin")), np.eye(4))
            union = np.vstack([vertices(baseline, part) for part in parts])
            actual = vertices(combined, block)
            np.testing.assert_allclose([actual.min(0), actual.max(0)],
                                       [union.min(0), union.max(0)], atol=1e-8)



@pytest.mark.parametrize("example", ["fingertip", "hook_robot", "jefy", "quadruped"])
def test_default_package_bytes_match_combining_disabled(tmp_path, example):
    from pathlib import Path

    from sw2robot.exporter.export import build
    from sw2robot.exporter.ros_export import build_ros_description

    source = tmp_path / example
    shutil.copytree(Path("examples") / example, source)
    robot = Path(build(str(source))).stem
    default = dict(build_ros_description(str(source), robot))
    disabled = dict(build_ros_description(str(source), robot, combine_link_meshes=False))
    assert default == disabled


def _make_two_part_link_pkg(tmp_path, colours, robot="tp"):
    """A link 'base' of two placed parts (visual + collision each), coloured
    ``colours``, beside a one-part link 'arm'."""
    if not os.path.exists(_SAMPLE_MESH):
        pytest.skip("sample .3dxml mesh not present")
    (tmp_path / "meshes").mkdir()
    (tmp_path / "urdf").mkdir()
    shutil.copy(_SAMPLE_MESH, tmp_path / "meshes" / "part.3dxml")
    mesh = '<geometry><mesh filename="../meshes/part.3dxml"/></geometry>'
    parts = "".join(
        f'<visual><origin xyz="{0.1 * i} 0 0" rpy="0 0 0"/>{mesh}'
        f'<material name="c{i}"><color rgba="{rgba}"/></material></visual>'
        f'<collision><origin xyz="{0.1 * i} 0 0" rpy="0 0 0"/>{mesh}</collision>'
        for i, rgba in enumerate(colours))
    urdf = (
        f'<?xml version="1.0"?>\n<robot name="{robot}">\n'
        f'  <link name="base">{parts}</link>\n'
        '  <joint name="base__arm" type="revolute">\n'
        '    <origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 0 1"/>\n'
        '    <limit lower="-1" upper="1" effort="1" velocity="1"/>\n'
        '    <parent link="base"/><child link="arm"/>\n  </joint>\n'
        f'  <link name="arm"><visual>{mesh}'
        '<material name="c9"><color rgba="0 0 1 1"/></material></visual>'
        f'<collision>{mesh}</collision></link>\n'
        '</robot>\n')
    (tmp_path / "urdf" / f"{robot}.urdf").write_text(urdf, encoding="utf-8")
    return str(tmp_path)


@pytest.mark.parametrize("vfmt, colours, warned", [
    ("stl", ["1 0 0 1", "0 1 0 1"], True),
    ("stl", ["1 0 0 1", "1 0 0 1"], False),
    ("dae", ["1 0 0 1", "0 1 0 1"], False),
    ("obj", ["1 0 0 1", "0 1 0 1"], False),
    ("glb", ["1 0 0 1", "0 1 0 1"], False),
])
def test_combined_stl_visual_warns_once_when_part_colours_differ(
        tmp_path, capsys, vfmt, colours, warned):
    """A combined STL <visual> has one <material>, the first part's colour:
    say so once for the link whose parts differ, and only for an STL visual
    (the collision STL carries no colour)."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_two_part_link_pkg(tmp_path, colours)
    files = dict(build_ros_description(
        pkg_dir, "tp", ctx_fmt=(("visual", vfmt), ("collision", "stl")),
        combine_link_meshes=True))
    out = capsys.readouterr().out
    warnings = [line for line in out.splitlines() if "WARN" in line]
    if warned:
        assert len(warnings) == 1
        assert "'base'" in warnings[0]
        assert "dae, obj or glb" in warnings[0]
    else:
        assert warnings == []
    link = ET.fromstring(
        files["tp_description/urdf/tp_description.urdf"].decode()).find("link")
    assert len(link.findall("visual")) == 1
    assert len(link.findall("collision")) == 1


def test_ros2_package_xacro_expands_with_cp950(tmp_path, monkeypatch):
    from xml.etree import ElementTree as ET

    from sw2robot.exporter.ros_export import build_ros_description

    xacro = pytest.importorskip("xacro")
    substitutions = pytest.importorskip("xacro.substitution_args")
    pkg_dir = _make_fixed_pkg(tmp_path)
    source = tmp_path / "urdf" / "rb.urdf"
    instance = "\u96f6\u4ef6\U0001f600"
    source.write_text(
        source.read_text(encoding="utf-8").replace(
            '<link name="b">', f'<!-- CAD instance {instance} --><link name="b">'
        ).replace('name="b"', f'name="{instance}"').replace(
            'link="b"', f'link="{instance}"'
        ),
        encoding="utf-8",
    )
    files = build_ros_description(
        pkg_dir, "rb", ros_version=2, urdf_name="rb", zero_origins=False)
    for name, data in files:
        if name.endswith(".xacro"):
            output = tmp_path / name
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(data)

    # xacro opens entrypoints and includes with the platform default encoding.
    def open_cp950(filename):
        return open(filename, encoding="cp950")

    monkeypatch.setattr(xacro, "open", open_cp950, raising=False)
    package = tmp_path / "rb_description"
    monkeypatch.setattr(substitutions, "_eval_find", lambda pkg: str(tmp_path / pkg))
    entry = package / "urdf" / "rb_control.urdf.xacro"
    robot = ET.fromstring(xacro.process_file(str(entry)).toxml())
    assert robot.find(f"link[@name='{instance}']") is not None


def _opens_without_encoding(source):
    """List the ``open`` calls in ``source`` that rely on the locale encoding.

    Parameters
    ----------
    source : str
        Python source text of a generated launch file or node.

    Returns
    -------
    list of int
        Line numbers of ``open(...)`` calls without an ``encoding`` keyword.
    """
    import ast

    return [node.lineno for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "open"
            and not any(kw.arg == "encoding" for kw in node.keywords)]


@pytest.mark.parametrize("loop_closures", [None, _CLOSURES],
                         ids=["plain", "coupled"])
def test_ros2_generated_files_load_on_any_locale(tmp_path, loop_closures):
    # The URDF is written as UTF-8 while xacro and plain open() use the
    # locale encoding, so the .xacro files must be ASCII and the generated
    # Python must name its encoding.  Needs neither xacro nor ROS, so CI
    # always runs it.
    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="lc")
    source = tmp_path / "urdf" / "lc.urdf"
    name = "零件"
    source.write_text(
        source.read_text(encoding="utf-8").replace(
            '<link name="base_link">',
            f'<!-- CAD instance {name} --><link name="{name}">'),
        encoding="utf-8")
    if loop_closures:
        _add_closure_links(pkg_dir, "lc", parent=name)
    files = dict(build_ros_description(pkg_dir, "lc", ros_version=2,
                                       loop_closures=loop_closures))

    xacros = {arc: data for arc, data in files.items()
              if arc.endswith(".xacro")}
    assert xacros
    for arc, data in xacros.items():
        assert data.isascii(), arc
    escaped = name.encode("ascii", "xmlcharrefreplace")
    assert any(escaped in data for data in xacros.values())

    sources = [arc for arc in files if arc.endswith(".py")]
    assert "lc_description/launch/display.launch.py" in sources
    if loop_closures:
        assert "lc_description/scripts/loop_closure_relay.py" in sources
    for arc in sources:
        assert _opens_without_encoding(files[arc].decode("utf-8")) == [], arc


def test_rviz_fixed_frame_is_the_root_not_the_first_link(tmp_path):
    """Links are written in part-name order, so the first one can sit behind
    a joint; RViz must still be fixed to the root."""
    from sw2robot.exporter.ros_export import build_ros_description

    pkg_dir = _make_pkg(tmp_path, robot="arm")
    urdf = (
        '<?xml version="1.0"?>\n<robot name="arm">\n'
        '  <link name="arm_1"/>\n'
        '  <link name="base_link"><visual><geometry>'
        '<mesh filename="../meshes/part.3dxml"/></geometry></visual></link>\n'
        '  <joint name="base_link__arm_1" type="revolute">\n'
        '    <parent link="base_link"/><child link="arm_1"/>\n'
        '    <axis xyz="0 0 1"/>\n'
        '    <limit lower="-1" upper="1" effort="1" velocity="1"/>\n'
        '  </joint>\n</robot>\n')
    (tmp_path / "urdf" / "arm.urdf").write_text(urdf, encoding="utf-8")
    files = dict(build_ros_description(pkg_dir, "arm", ros_version=2))
    rviz = files["arm_description/rviz/arm_description.rviz"].decode()
    assert "Fixed Frame: base_link" in rviz
    assert "Fixed Frame: arm_1" not in rviz


@pytest.mark.parametrize("fmt", ["obj", "dae", "stl", "glb"])
@pytest.mark.parametrize("fold", [False, True])
def test_repeated_cad_part_shares_package_mesh(tmp_path, fmt, fold):
    from pathlib import Path
    from xml.etree import ElementTree as ET

    import trimesh

    from sw2robot.exporter.export import build
    from sw2robot.exporter.ros_export import build_ros_description
    from sw2robot.exporter.state import ComponentState, DeclaredJoint, GraphState

    (tmp_path / "meshes").mkdir()
    mesh_file = "meshes/part.stl"
    mesh = trimesh.creation.box(extents=[0.1, 0.2, 0.3])
    mesh.apply_translation([0.04, 0.06, 0.08])
    mesh.export(tmp_path / mesh_file)
    components = []
    for name, angle, x in [("base", 0, 0), ("second", 1, 0.5)]:
        world = trimesh.transformations.rotation_matrix(angle, [0, 0, 1])
        world[0, 3] = x
        components.append(ComponentState(
            name=name, link_name=name, world=world.ravel().tolist(),
            mesh_file=mesh_file, part_path="part.sldprt", configuration="Default"))
    GraphState(robot_name="repeat", source_assembly="repeat.sldasm", base="base",
               components=components,
               joints=[DeclaredJoint(parent="base", child="second", type="fixed")],
               ).save(tmp_path / "graph.json")
    urdf = Path(build(str(tmp_path)))
    files = dict(build_ros_description(
        str(tmp_path), urdf.stem, ctx_fmt=(("visual", fmt), ("collision", "stl")),
        merge_fixed=fold, share_part_meshes=True))
    root = ET.fromstring(next(data for name, data in files.items()
                              if name.endswith(".urdf")))
    mesh_paths = {name for name in files if "/meshes/" in name and not name.endswith(".mtl")}
    assert len(mesh_paths) == len({fmt, "stl"}), sorted(mesh_paths)
    for context in ("visual", "collision"):
        refs = [el.get("filename").removeprefix("package://")
                for el in root.findall(f"link/{context}/geometry/mesh")]
        assert len(refs) == 2
        assert refs[0] == refs[1] and refs[0] in mesh_paths



@pytest.mark.parametrize("example", ["fingertip", "hook_robot", "jefy", "quadruped"])
def test_default_package_bytes_match_option_disabled(tmp_path, example):
    from pathlib import Path

    from sw2robot.exporter.export import build
    from sw2robot.exporter.ros_export import build_ros_description

    source = tmp_path / example
    shutil.copytree(Path("examples") / example, source)
    robot = Path(build(str(source))).stem
    default = dict(build_ros_description(str(source), robot))
    disabled = dict(build_ros_description(str(source), robot, share_part_meshes=False))
    assert default == disabled


def _placed_parts(files, context):
    """``{link: (sorted world vertices, colours)}`` of a package's ``context``
    meshes, placed through the joint origins at zero and each block's
    ``<origin>``/``scale``."""
    import io
    from xml.etree import ElementTree as ET

    import numpy as np
    import trimesh

    from sw2robot.exporter.geometry import urdf_origin_matrix

    root = ET.fromstring(next(d for n, d in files.items() if n.endswith(".urdf")))
    parent = {j.find("child").get("link"): (j.find("parent").get("link"),
                                            urdf_origin_matrix(j.find("origin")))
              for j in root.findall("joint")}

    def world(link):
        if link not in parent:
            return np.eye(4)
        up, origin = parent[link]
        return world(up) @ origin

    out = {}
    for link in root.findall("link"):
        pts, colours = [], []
        for block in link.findall(context):
            mesh = block.find("geometry/mesh")
            ref = mesh.get("filename").rsplit("/meshes/", 1)[1]
            data = next(d for n, d in files.items() if n.endswith("/" + ref))
            geo = trimesh.load(io.BytesIO(data), file_type=ref.rsplit(".", 1)[1],
                               force="mesh", process=False)
            scale = [float(s) for s in mesh.get("scale", "1 1 1").split()]
            M = world(link.get("name")) @ urdf_origin_matrix(block.find("origin"))
            pts.append((geo.vertices * scale) @ M[:3, :3].T + M[:3, 3])
            rgba = block.find("material/color")
            if rgba is not None:
                colours.append(rgba.get("rgba"))
            elif getattr(geo.visual, "kind", None) is not None:
                vis = geo.visual
                colour = vis.material.main_color if vis.kind == "texture" \
                    else vis.face_colors.mean(0)
                colours.append(tuple(int(c) for c in np.round(colour)))
        if pts:
            v = np.unique(np.round(np.vstack(pts), 5), axis=0)
            out[link.get("name")] = (v, sorted(map(str, colours)))
    return out


@pytest.mark.parametrize("fmt", ["dae", "stl"])
@pytest.mark.parametrize("fold", [False, True])
def test_shared_part_meshes_keep_every_part_in_place(tmp_path, fmt, fold):
    # repeated, folded, coloured, scaled and mirrored instances of one part
    # land on the same vertices with the same colour as in the default export
    from pathlib import Path
    from xml.etree import ElementTree as ET

    import numpy as np
    import trimesh

    from sw2robot.exporter.export import build
    from sw2robot.exporter.ros_export import build_ros_description
    from sw2robot.exporter.state import ComponentState, DeclaredJoint, GraphState

    (tmp_path / "meshes").mkdir()
    box = trimesh.creation.box(extents=[0.1, 0.2, 0.3])
    box.apply_translation([0.04, 0.06, 0.08])
    box.export(tmp_path / "meshes/part.stl")
    mirrored = box.copy()
    mirrored.apply_transform(np.diag([1.0, -1.0, 1.0, 1.0]))
    mirrored.export(tmp_path / "meshes/part_mirrored.stl")
    components = []
    for name, angle, x, mesh_file, color in [
            ("base", 0.0, 0.0, "part.stl", None),
            ("arm", 1.0, 0.5, "part.stl", None),
            ("hand", 2.0, 0.9, "part.stl", [1.0, 0.0, 0.0, 1.0]),
            ("tool", 0.5, 1.3, "part.stl", None),
            ("mirror", 0.3, -0.5, "part_mirrored.stl", None)]:
        world = trimesh.transformations.rotation_matrix(angle, [0, 0, 1])
        world[:3, 3] = [x, 0.1, 0.2]
        components.append(ComponentState(
            name=name, link_name=name, world=world.ravel().tolist(),
            mesh_file=f"meshes/{mesh_file}", part_path=f"{name}.sldprt",
            configuration="Default", color=color))
    GraphState(robot_name="repeat", source_assembly="repeat.sldasm", base="base",
               components=components,
               joints=[DeclaredJoint(parent="base", child="arm", type="revolute",
                                     axis_point=[0.5, 0.1, 0.2],
                                     axis_dir=[0, 0, 1], lower=-1, upper=1),
                       DeclaredJoint(parent="arm", child="hand", type="fixed"),
                       DeclaredJoint(parent="arm", child="tool", type="fixed"),
                       DeclaredJoint(parent="base", child="mirror", type="fixed")],
               ).save(tmp_path / "graph.json")
    urdf = Path(build(str(tmp_path)))
    text = urdf.read_text()
    # scale the tool's meshes, as a hand-edited URDF may
    head, tool = text.split('<link name="tool"', 1)
    tool, tail = tool.split("</link>", 1)
    tool = tool.replace('.stl"', '.stl" scale="2 1 0.5"')
    text = head + '<link name="tool"' + tool + "</link>" + tail
    kw = {"ctx_fmt": (("visual", fmt), ("collision", "stl")),
          "merge_fixed": fold, "urdf_text": text}
    default = dict(build_ros_description(str(tmp_path), urdf.stem, **kw))
    shared = dict(build_ros_description(str(tmp_path), urdf.stem,
                                        share_part_meshes=True, **kw))
    source = {"repeat.urdf": text.encode()}
    for mesh_file in ("part.stl", "part_mirrored.stl"):
        source[f"meshes/{mesh_file}"] = (tmp_path / "meshes" / mesh_file).read_bytes()

    def every_vertex(parts):
        return np.unique(np.vstack([v for v, _ in parts.values()]), axis=0)
    for context in ("visual", "collision"):
        want, got = _placed_parts(default, context), _placed_parts(shared, context)
        assert want.keys() == got.keys()
        assert np.allclose(every_vertex(got),
                           every_vertex(_placed_parts(source, context)), atol=1e-5)
        for link, (verts, colours) in want.items():
            assert got[link][1] == colours, (context, link)
            if 'scale="' not in ET.tostring(
                    next(el for el in ET.fromstring(next(
                        d for n, d in shared.items() if n.endswith(".urdf")))
                         .findall("link") if el.get("name") == link)).decode():
                assert np.allclose(got[link][0], verts, atol=1e-5), (context, link)


@pytest.mark.parametrize("fold", [False, True])
def test_combined_and_shared_part_meshes_together(tmp_path, fold):
    # with both options every link has one visual and one collision mesh, each
    # part on the same vertices with the same colour as in the default export;
    # the contact-sensor collisions, left out of the combined mesh, share the
    # repeated part's file
    from pathlib import Path
    from xml.etree import ElementTree as ET

    import numpy as np
    import trimesh

    from sw2robot.exporter.export import build
    from sw2robot.exporter.ros_export import build_ros_description
    from sw2robot.exporter.state import ComponentState, DeclaredJoint, GraphState

    (tmp_path / "meshes").mkdir()
    box = trimesh.creation.box(extents=[0.1, 0.2, 0.3])
    box.apply_translation([0.04, 0.06, 0.08])
    box.export(tmp_path / "meshes/part.stl")
    components = []
    for name, angle, x, color in [("base", 0.0, 0.0, None),
                                  ("arm", 1.0, 0.5, None),
                                  ("hand", 2.0, 0.9, [1.0, 0.0, 0.0, 1.0])]:
        world = trimesh.transformations.rotation_matrix(angle, [0, 0, 1])
        world[:3, 3] = [x, 0.1, 0.2]
        components.append(ComponentState(
            name=name, link_name=name, world=world.ravel().tolist(),
            mesh_file="meshes/part.stl", part_path=f"{name}.sldprt",
            configuration="Default", color=color))
    GraphState(robot_name="repeat", source_assembly="repeat.sldasm", base="base",
               components=components,
               joints=[DeclaredJoint(parent="base", child="arm", type="revolute",
                                     axis_point=[0.5, 0.1, 0.2],
                                     axis_dir=[0, 0, 1], lower=-1, upper=1),
                       DeclaredJoint(parent="arm", child="hand", type="fixed")],
               ).save(tmp_path / "graph.json")
    urdf = Path(build(str(tmp_path)))
    root = ET.fromstring(urdf.read_text())
    touched = [root.find("link").get("name"), "arm"]
    for link in root.findall("link"):
        if link.get("name") in touched:
            link.find("collision").set("name", f"{link.get('name')}_pad")
    sensors = [{"name": f"{link}_touch", "type": "contact", "link": link,
                "topic": f"touch/{link}", "collisions": [f"{link}_pad"]}
               for link in touched]
    kw = {"merge_fixed": fold, "ros_version": 2, "gazebo_sensors": sensors,
          "urdf_text": ET.tostring(root, encoding="unicode")}
    default = dict(build_ros_description(str(tmp_path), urdf.stem, **kw))
    both = dict(build_ros_description(str(tmp_path), urdf.stem,
                                      combine_link_meshes=True,
                                      share_part_meshes=True, **kw))
    out = ET.fromstring(next(d for n, d in both.items() if n.endswith(".urdf")))

    def colours(files):
        # {link: set of the RGBA colours its visual meshes show}
        tree = ET.fromstring(next(d for n, d in files.items()
                                  if n.endswith(".urdf")))
        found = {}
        for link in tree.findall("link"):
            for mesh in link.findall("visual/geometry/mesh"):
                ref = mesh.get("filename").rsplit("/meshes/", 1)[1]
                data = next(d for n, d in files.items() if n.endswith("/" + ref))
                scene = trimesh.load(io.BytesIO(data), file_type="dae",
                                     force="scene", process=False)
                for geo in scene.geometry.values():
                    if geo.visual.kind == "texture":
                        rows = [geo.visual.material.main_color]
                    else:
                        rows = np.unique(geo.visual.face_colors, axis=0)
                    found.setdefault(link.get("name"), set()).update(
                        tuple(int(c) for c in row) for row in rows)
        return found

    for link in out.findall("link"):
        assert len(link.findall("visual")) == 1, link.get("name")
        pads = [c for c in link.findall("collision") if c.get("name")]
        assert len(link.findall("collision")) - len(pads) <= 1, link.get("name")
    pads = {c.get("name"): c.find("geometry/mesh").get("filename")
            for c in out.iter("collision") if c.get("name", "").endswith("_pad")}
    assert len(pads) == 2 and len(set(pads.values())) == 1, pads
    for context in ("visual", "collision"):
        want, got = _placed_parts(default, context), _placed_parts(both, context)
        assert want.keys() == got.keys()
        for link, (verts, _) in want.items():
            assert np.allclose(got[link][0], verts, atol=1e-5), (context, link)
    assert colours(both) == colours(default)
    if fold:
        assert len(colours(both)["arm"]) == 2      # grey arm, red hand
