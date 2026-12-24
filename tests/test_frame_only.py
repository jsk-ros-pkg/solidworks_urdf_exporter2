"""Frame-only links: a CAD-only part (a 'dummy_axis' that exists to carry an
axis) stays in the kinematic tree but exports as a BARE coordinate frame -- no
visual, no collision, no inertial.  Covers the writer, the build_model config
key (incl. that it works on a movable joint, unlike mass_only), the
dropped-geometry check that must not flag it, and the editor's yaml plumbing."""
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest


def _eye():
    return list(np.eye(4).flatten())


# --------------------------------------------------------------- URDF writer

def _model_with_frame_only():
    from sw2robot.exporter.model import Component, Joint, RobotModel
    comps = [
        Component(name="Base-1", link_name="base_link", part_path=None,
                  is_subassembly=False, world=np.eye(4), fixed=True, dof=0,
                  mesh_file="meshes/base.3dxml", sw_mass=2.0, sw_com=[0, 0, 0],
                  sw_inertia=[1, 0, 0, 1, 0, 1]),
        # a dummy part: it HAS a mesh and a CAD mass, both fictional
        Component(name="dummy_axis-1", link_name="dummy_axis", part_path=None,
                  is_subassembly=False, world=np.eye(4), fixed=False, dof=1,
                  mesh_file="meshes/dummy_axis.3dxml", sw_mass=0.4,
                  sw_com=[0, 0, 0], sw_inertia=[0.1, 0, 0, 0.1, 0, 0.1],
                  frame_only=True),
    ]
    joints = [Joint(name="base_link__dummy_axis", parent="base_link",
                    child="dummy_axis", jtype="revolute", axis=[0, 0, 1],
                    lower=-1.0, upper=1.0)]
    return RobotModel(name="demo", components=comps, joints=joints,
                      base_link="base_link")


def test_frame_only_link_has_no_geometry_and_no_inertial(tmp_path):
    from sw2robot.exporter import urdf_writer
    out = tmp_path / "urdf" / "demo.urdf"
    urdf_writer.write_urdf(_model_with_frame_only(), str(out))

    root = ET.parse(out).getroot()
    links = {ln.get("name"): ln for ln in root.findall("link")}
    dummy = links["dummy_axis"]
    assert dummy.find("visual") is None
    assert dummy.find("collision") is None
    assert dummy.find("inertial") is None        # unlike a mass-only link
    # the link itself and its joint stay: it still carries the rotation axis
    joint = next(j for j in root.findall("joint")
                 if j.find("child").get("link") == "dummy_axis")
    assert joint.get("type") == "revolute"
    # a real link is untouched
    assert links["base_link"].find("visual") is not None
    assert links["base_link"].find("inertial") is not None


def test_frame_only_is_not_reported_as_an_inertia_source(capsys, tmp_path):
    """The per-link inertia summary counts sources; a link with no <inertial>
    must not show up as a 'None' bucket."""
    from sw2robot.exporter import urdf_writer
    urdf_writer.write_urdf(_model_with_frame_only(),
                           str(tmp_path / "urdf" / "demo.urdf"))
    assert "None" not in capsys.readouterr().out


# ---------------------------------------------------------------- build_model

def _graph(comp_states):
    from sw2robot.exporter.state import GraphState
    return GraphState(robot_name="r", source_assembly="x.SLDASM",
                      components=comp_states)


def _states():
    from sw2robot.exporter.state import ComponentState
    return [
        ComponentState(name="base", link_name="base", world=_eye(), fixed=True,
                       sw_mass=1.0, sw_com=[0, 0, 0],
                       sw_inertia=[1, 0, 0, 1, 0, 1]),
        ComponentState(name="dummy_axis", link_name="dummy_axis", world=_eye(),
                       sw_mass=0.4, sw_com=[0, 0, 0],
                       sw_inertia=[1, 0, 0, 1, 0, 1]),
    ]


def test_build_model_frame_only_works_on_a_movable_link():
    """mass_only is cleared on a movable child (an invisible heavy link is
    misleading); frame_only is exactly the case where that IS what you want."""
    from sw2robot.exporter.model import build_model
    config = {
        "base": "base",
        "joints": [{"parent": "base", "child": "dummy_axis",
                    "type": "revolute", "axis_dir": [0, 0, 1]}],
        "frame_only": ["dummy_axis"],
    }
    model = build_model(_graph(_states()), config=config)
    by = {c.link_name: c for c in model.components}
    assert by["dummy_axis"].frame_only is True
    assert by["base"].frame_only is False
    assert next(j for j in model.joints
                if j.child == "dummy_axis").jtype == "revolute"


def test_build_model_frame_only_clears_a_mass_override_on_that_link():
    from sw2robot.exporter.model import build_model
    config = {
        "base": "base",
        "joints": [{"parent": "base", "child": "dummy_axis", "type": "fixed"}],
        "masses": {"dummy_axis": 0.9},
        "mass_only": ["dummy_axis"],
        "frame_only": ["dummy_axis"],
    }
    model = build_model(_graph(_states()), config=config)
    c = next(c for c in model.components if c.link_name == "dummy_axis")
    assert c.frame_only is True
    assert c.mass_target is None and c.mass_only is False


def test_build_model_frame_only_unknown_name_stops():
    import pytest

    from sw2robot.exporter.jointcfg import ConfigError
    from sw2robot.exporter.model import build_model
    with pytest.raises(ConfigError, match="frame_only: 'nope' names no link"):
        build_model(_graph(_states()),
                    config={"base": "base", "frame_only": ["nope"]})


# --------------------------------------------------- dropped-geometry check

_URDF = """<?xml version="1.0"?>
<robot name="demo">
  <link name="base_link">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="../meshes/base.glb"/></geometry>
    </visual>
  </link>
  <link name="dummy_axis"/>
  <joint name="j" type="revolute">
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <parent link="base_link"/><child link="dummy_axis"/>
    <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
</robot>
"""


def _dropped_geometry_case(tmp_path, monkeypatch, skip):
    """Run the check on a URDF where 'dummy_axis' has NO geometry while the
    graph says it has a mesh, a metre away from anything in the scene."""
    from sw2robot.exporter import validate
    pkg = tmp_path / "pkg"
    (pkg / "urdf").mkdir(parents=True)
    (pkg / "meshes").mkdir()
    urdf = pkg / "urdf" / "demo.urdf"
    urdf.write_text(_URDF, encoding="utf-8")
    # stand in for the .glb reader: a small cube of points around the origin
    cube = np.array([[x, y, z] for x in (0, 0.01) for y in (0, 0.01)
                     for z in (0, 0.01)], float)
    monkeypatch.setattr(validate, "_load_glb_verts", lambda p: cube)
    far = np.eye(4)
    far[:3, 3] = [1.0, 0, 0]           # nowhere near the base link's mesh
    graph = {
        "components": [
            {"name": "base", "mesh_file": "meshes/base.glb",
             "is_subassembly": False},
            {"name": "dummy_axis", "mesh_file": "meshes/dummy.glb",
             "is_subassembly": False}],
        "deep_worlds": {"base": _eye(), "dummy_axis": list(far.flatten())},
    }
    return validate.warn_dropped_geometry(str(pkg), str(urdf), graph,
                                          skip_components=skip)


def test_dropped_geometry_check_flags_a_part_that_is_missing(tmp_path,
                                                             monkeypatch):
    # the control: without the skip set, this IS reported as dropped geometry
    assert _dropped_geometry_case(tmp_path, monkeypatch, None) == ["dummy_axis"]


def test_dropped_geometry_check_skips_geometry_free_links(tmp_path,
                                                          monkeypatch):
    """A frame-only part has no geometry in the URDF BY DESIGN -- it must not be
    reported as a part that fell out of the export."""
    assert _dropped_geometry_case(tmp_path, monkeypatch,
                                  {"dummy_axis"}) == []


# ------------------------------------------------------------ editor wiring

def test_set_frame_only_members_adds_and_removes():
    from sw2robot.editor.webserver import _parse_doc
    txt = ("base: x\njoints:\n  - parent: a\n    child: dummy_axis\n"
           "    type: revolute\n")
    doc = _parse_doc(txt)
    doc.update_list("frame_only", add=["dummy_axis"])
    assert doc.text == txt + "frame_only: [dummy_axis]\n"
    doc.update_list("frame_only", remove=["dummy_axis"])
    assert doc.text == txt
    # a no-op edit leaves the text unchanged
    doc.update_list("frame_only")
    assert doc.text == txt


def test_read_frame_only_reads_the_config_block(tmp_path):
    from sw2robot.editor.webserver import _read_frame_only
    (tmp_path / "r.joints.yaml").write_text(
        "base: x\nframe_only:\n- dummy_axis\n- probe\n", encoding="utf-8")
    assert _read_frame_only(str(tmp_path), "urdf/r.urdf") == {"dummy_axis",
                                                              "probe"}
    # no config -> empty, never an exception
    assert _read_frame_only(str(tmp_path), "urdf/other.urdf") == set()
    assert _read_frame_only(None, "urdf/r.urdf") == set()


# ------------------------------------------------------------ the packages

_CHAIN = """<?xml version="1.0"?>
<robot name="demo">
  <link name="base">
    <inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="1"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
  </link>
  <link name="dummy_axis"/>
  <link name="arm">
    <inertial><origin xyz="0 0 0.1" rpy="0 0 0"/><mass value="0.5"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
  </link>
  <link name="plate"/>
  <joint name="base__dummy_axis" type="revolute">
    <origin xyz="0 0 0.1" rpy="0 0 0"/>
    <parent link="base"/><child link="dummy_axis"/>
    <axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
  <joint name="dummy_axis__arm" type="revolute">
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <parent link="dummy_axis"/><child link="arm"/>
    <axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
  <joint name="arm__plate" type="fixed">
    <origin xyz="0 0 0.2" rpy="0 0 0"/>
    <parent link="arm"/><child link="plate"/>
  </joint>
</robot>
"""


def _chain_package(tmp_path):
    """A built package whose frame-only 'dummy_axis' sits between two
    hinges, and whose frame-only 'plate' is fixed to the arm."""
    pkg = tmp_path / "demo"
    (pkg / "urdf").mkdir(parents=True)
    (pkg / "urdf" / "demo.urdf").write_text(_CHAIN, encoding="utf-8")
    return pkg


def test_ros_package_gives_a_moving_frame_only_link_a_negligible_inertial(
        tmp_path):
    """MuJoCo refuses a moving body with no mass and Gazebo drops a link
    with no <inertial> (and every link below it): the ROS package gives a
    bare link on a moving joint a negligible one, and leaves a bare link on
    a fixed joint, and the built URDF, as they are."""
    from sw2robot.exporter.ros_export import (
        NEGLIGIBLE_INERTIA,
        NEGLIGIBLE_MASS,
        build_ros_description,
    )
    pkg = _chain_package(tmp_path)
    files = dict(build_ros_description(str(pkg), "demo", ros_version=2))
    urdf = next(data for arc, data in files.items() if arc.endswith(".urdf"))
    links = {ln.get("name"): ln for ln in ET.fromstring(urdf).findall("link")}
    inertial = links["dummy_axis"].find("inertial")
    assert inertial is not None
    assert float(inertial.find("mass").get("value")) == NEGLIGIBLE_MASS
    tensor = inertial.find("inertia")
    assert [float(tensor.get(k)) for k in ("ixx", "iyy", "izz")] == \
        [NEGLIGIBLE_INERTIA] * 3
    assert links["plate"].find("inertial") is None       # on a fixed joint
    assert float(links["arm"].find("inertial/mass").get("value")) == 0.5
    built = ET.parse(pkg / "urdf" / "demo.urdf").getroot()
    assert next(ln for ln in built.findall("link")
                if ln.get("name") == "dummy_axis").find("inertial") is None


def test_mjcf_package_gives_a_moving_frame_only_body_some_mass(tmp_path):
    """The MuJoCo package is converted from the ROS one: the frame-only body
    between the two hinges has a mass MuJoCo accepts (> mjMINVAL)."""
    from sw2robot.exporter.mjcf_export import build_mjcf_package
    pkg = _chain_package(tmp_path)
    _name, files = build_mjcf_package(str(pkg), "demo",
                                      floating_base=False, add_ground=False)
    xml = next(data for arc, data in files if arc.endswith("/demo.xml"))
    body = next(b for b in ET.fromstring(xml).iter("body")
                if b.get("name") == "dummy_axis")
    assert float(body.find("inertial").get("mass")) > 1e-15


def _bare_root_package(tmp_path, plate_mass=None):
    """A built package whose root 'base' has no <inertial>, with a 'plate'
    fixed to it (carrying ``plate_mass`` when given) and an 'arm' on a
    hinge."""
    plate = "" if plate_mass is None else (
        f'<inertial><origin xyz="0 0 0" rpy="0 0 0"/>'
        f'<mass value="{plate_mass}"/><inertia ixx="0.001" ixy="0" ixz="0"'
        f' iyy="0.001" iyz="0" izz="0.001"/></inertial>')
    urdf = f"""<?xml version="1.0"?>
<robot name="demo">
  <link name="base"/>
  <link name="plate">{plate}</link>
  <link name="arm">
    <inertial><origin xyz="0 0 0.1" rpy="0 0 0"/><mass value="0.5"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
  </link>
  <joint name="base__plate" type="fixed">
    <origin xyz="0 0 0.05" rpy="0 0 0"/>
    <parent link="base"/><child link="plate"/>
  </joint>
  <joint name="base__arm" type="revolute">
    <origin xyz="0 0 0.1" rpy="0 0 0"/>
    <parent link="base"/><child link="arm"/>
    <axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
</robot>
"""
    pkg = tmp_path / "demo"
    (pkg / "urdf").mkdir(parents=True)
    (pkg / "urdf" / "demo.urdf").write_text(urdf, encoding="utf-8")
    return pkg


def _links(files):
    urdf = next(data for arc, data in files if arc.endswith(".urdf"))
    return {ln.get("name"): ln for ln in ET.fromstring(urdf).findall("link")}


def test_a_free_root_with_no_mass_is_weighed_and_a_fixed_one_is_not(
        tmp_path, capsys):
    """The root of a free-base model moves although no URDF joint says so:
    it gets the negligible <inertial>, and is reported like the others.  A
    root fixed to the world (and so the ROS package) stays bare."""
    from sw2robot.exporter.ros_export import (
        NEGLIGIBLE_MASS,
        build_ros_description,
    )
    pkg = _bare_root_package(tmp_path)
    fixed = _links(build_ros_description(str(pkg), "demo"))
    assert fixed["base"].find("inertial") is None
    assert "base" not in capsys.readouterr().out
    free = _links(build_ros_description(str(pkg), "demo", free_root=True))
    assert float(free["base"].find("inertial/mass").get("value")) == \
        NEGLIGIBLE_MASS
    assert "given a negligible one" in capsys.readouterr().out
    assert free["plate"].find("inertial") is None


def test_a_free_root_whose_fixed_child_has_mass_is_left_as_it_is(tmp_path):
    """Links held together by fixed joints are one body: the plate's mass
    is the free root's, and nothing is added."""
    from sw2robot.exporter.ros_export import build_ros_description
    pkg = _bare_root_package(tmp_path, plate_mass=0.3)
    free = _links(build_ros_description(str(pkg), "demo", free_root=True))
    assert free["base"].find("inertial") is None
    assert float(free["plate"].find("inertial/mass").get("value")) == 0.3


@pytest.mark.parametrize("floating_base", [True, False])
def test_mjcf_package_of_a_root_with_no_mass_loads(tmp_path, floating_base):
    """A root with no mass of its own exports for MuJoCo with a free base
    as with a fixed one, and MuJoCo loads what is written."""
    mujoco = pytest.importorskip("mujoco")
    from sw2robot.exporter.mjcf_export import write_mjcf_package
    pkg = _bare_root_package(tmp_path)
    out = write_mjcf_package(str(pkg), "demo", str(tmp_path / "out"),
                             floating_base=floating_base, add_ground=False)
    xml = next(os.path.join(d, f) for d, _, fs in os.walk(out) for f in fs
               if f == "demo.xml")
    model = mujoco.MjModel.from_xml_path(xml)
    assert (model.jnt_type == mujoco.mjtJoint.mjJNT_FREE).any() == \
        floating_base
