"""The body that gets a free-base model's free joint has some mass.

MuJoCo refuses a moving body with no mass (``mjMINVAL``).  With a free base
the body that gets MuJoCo's free joint moves although no URDF joint says
so; which body that is, is the converter's doing: the URDF's root, unless
the root is named ``world`` (a ``world_link:``), which MuJoCo takes as its
own world body, so the root's single child gets the free joint.  The
negligible <inertial> has to go on that body, or it is lost with the
``world`` link and MuJoCo refuses the model.
"""
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml
from test_loop_mimic import _comp, _graph, _hinge_z

from sw2robot.exporter.ros_export import (
    NEGLIGIBLE_MASS,
    build_ros_description,
    free_base_link,
)

NOTE = "given a negligible one"


def _component(name, mass, frame_only=False, fixed=False):
    from sw2robot.exporter.model import Component
    return Component(name=f"{name}-1", link_name=name, part_path=None,
                     is_subassembly=False, world=np.eye(4), fixed=fixed,
                     dof=0, mesh_file=None, sw_mass=mass, sw_com=[0, 0, 0],
                     sw_inertia=[1e-3, 0, 0, 1e-3, 0, 1e-3],
                     frame_only=frame_only)


def _model(base_mass=None, plate_mass=None):
    """A 'base' with a 'plate' fixed to it and an 'arm' on a hinge; a part
    given no mass is ``frame_only`` (no <inertial> by request)."""
    from sw2robot.exporter.model import Joint, RobotModel
    comps = [
        _component("base", base_mass or 1.0, frame_only=base_mass is None,
                   fixed=True),
        _component("plate", plate_mass or 1.0,
                   frame_only=plate_mass is None),
        _component("arm", 0.5),
    ]
    joints = [
        Joint(name="base__plate", parent="base", child="plate",
              jtype="fixed", axis=None, xyz=[0, 0, 0.05], rpy=[0, 0, 0]),
        Joint(name="base__arm", parent="base", child="arm",
              jtype="revolute", axis=[1, 0, 0], lower=-1.0, upper=1.0,
              xyz=[0, 0, 0.1], rpy=[0, 0, 0]),
    ]
    return RobotModel(name="demo", components=comps, joints=joints,
                      base_link="base")


def _package(tmp_path, model, world_link=True):
    """Write ``model`` as a built package; ``world_link`` True adds the
    ``world`` root, a str a root of that name."""
    from sw2robot.exporter import urdf_writer
    pkg = tmp_path / "demo"
    kwargs = {"world_link": bool(world_link)}
    if isinstance(world_link, str):
        kwargs["world_link_name"] = world_link
    urdf_writer.write_urdf(model, str(pkg / "urdf" / "demo.urdf"), **kwargs)
    return pkg


def _robot_mass(pkg):
    root = ET.parse(pkg / "urdf" / "demo.urdf").getroot()
    return sum(float(m.get("value")) for m in root.iter("mass"))


def _export(pkg, floating_base, capsys, mass_only=None):
    """Write the MuJoCo package and load it: ``(model, free body or None,
    what the export printed)``."""
    mujoco = pytest.importorskip("mujoco")
    from sw2robot.exporter.mjcf_export import write_mjcf_package
    capsys.readouterr()
    out = write_mjcf_package(str(pkg), "demo", str(pkg.parent / "out"),
                             floating_base=floating_base, add_ground=False,
                             mass_only=mass_only)
    printed = capsys.readouterr().out
    xml = os.path.join(out, "mjcf", "demo.xml")
    model = mujoco.MjModel.from_xml_path(xml)
    free = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                              int(model.jnt_bodyid[j]))
            for j in range(model.njnt)
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    assert len(free) == (1 if floating_base else 0)
    return model, (free[0] if free else None), printed


def _note_links(printed):
    line = next((ln for ln in printed.splitlines() if NOTE in ln), "")
    return line.rsplit(": ", 1)[1].split(", ") if line else []


@pytest.mark.parametrize("floating_base", [True, False])
def test_world_link_over_a_root_without_mass(tmp_path, capsys, floating_base):
    """Under a ``world`` root the base link is the free body: it gets the
    negligible mass (``world`` is no body of the MJCF), the note names it,
    and the model weighs the robot plus that mass.  Fixed to the world,
    nothing is added."""
    pkg = _package(tmp_path, _model())
    robot = _robot_mass(pkg)
    model, free, printed = _export(pkg, floating_base, capsys)
    if floating_base:
        assert free == "base_link"
        assert _note_links(printed) == ["base_link"]
        assert model.body("base_link").mass[0] == pytest.approx(
            NEGLIGIBLE_MASS)
        assert model.body_mass.sum() == pytest.approx(robot + NEGLIGIBLE_MASS)
    else:
        assert _note_links(printed) == []
        assert model.body_mass.sum() == pytest.approx(robot)


@pytest.mark.parametrize("floating_base", [True, False])
def test_world_link_over_a_root_whose_fixed_child_has_mass(
        tmp_path, capsys, floating_base):
    """The plate fixed to the bare base is part of the free body: its mass
    is the body's, and nothing is added."""
    pkg = _package(tmp_path, _model(plate_mass=0.3))
    robot = _robot_mass(pkg)
    model, free, printed = _export(pkg, floating_base, capsys)
    assert free == ("base_link" if floating_base else None)
    assert _note_links(printed) == []
    assert model.body_mass.sum() == pytest.approx(robot)


@pytest.mark.parametrize("floating_base", [True, False])
def test_a_root_named_after_a_frame_is_the_free_body(
        tmp_path, capsys, floating_base):
    """A ``world_link:`` root of another name is a body of the MJCF and gets
    the free joint itself; with nothing of mass fixed to it, it is the one
    weighed."""
    pkg = _package(tmp_path, _model(), world_link="footprint")
    robot = _robot_mass(pkg)
    model, free, printed = _export(pkg, floating_base, capsys)
    if floating_base:
        assert free == "footprint"
        assert _note_links(printed) == ["footprint"]
        assert model.body_mass.sum() == pytest.approx(robot + NEGLIGIBLE_MASS)
    else:
        assert _note_links(printed) == []
        assert model.body_mass.sum() == pytest.approx(robot)


@pytest.mark.parametrize("world_link", [True, False])
def test_a_root_with_mass_is_exported_as_before(tmp_path, world_link):
    """A free base adds nothing to a robot whose root has mass: the URDF the
    MJCF is converted from is the fixed-base one, byte for byte."""
    pkg = _package(tmp_path, _model(base_mass=1.0), world_link=world_link)
    assert build_ros_description(str(pkg), "demo", free_root=True) == \
        build_ros_description(str(pkg), "demo")


@pytest.mark.parametrize("world_link", [True, False])
def test_a_root_with_mass_loads_free_and_fixed(tmp_path, capsys, world_link):
    pkg = _package(tmp_path, _model(base_mass=1.0), world_link=world_link)
    robot = _robot_mass(pkg)
    for floating_base in (True, False):
        model, _free, printed = _export(pkg, floating_base, capsys)
        assert _note_links(printed) == []
        assert model.body_mass.sum() == pytest.approx(robot)


_PLATE_INERTIAL = """
    <inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="0.3"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>"""
_TWO_ON_WORLD = """<?xml version="1.0"?>
<robot name="demo">
  <link name="world"/>
  <link name="base"/>
  <link name="plate">{plate}</link>
  <joint name="world_to_base" type="fixed">
    <parent link="world"/><child link="base"/>
  </joint>
  <joint name="world_to_plate" type="fixed">
    <origin xyz="0.2 0 0" rpy="0 0 0"/>
    <parent link="world"/><child link="plate"/>
  </joint>
</robot>
"""


@pytest.mark.parametrize("plate", [_PLATE_INERTIAL, ""])
def test_a_world_root_with_several_children_has_no_free_body(
        tmp_path, capsys, plate):
    """With several links fixed to a ``world`` root no free joint is placed
    (which would be the base is ambiguous): nothing moves, and neither
    ``world`` nor a bare child is weighed, whether the other child has mass
    or not."""
    urdf = _TWO_ON_WORLD.format(plate=plate)
    assert free_base_link(ET.fromstring(urdf)) is None
    pkg = tmp_path / "demo"
    (pkg / "urdf").mkdir(parents=True)
    (pkg / "urdf" / "demo.urdf").write_text(urdf, encoding="utf-8")
    assert build_ros_description(str(pkg), "demo", free_root=True) == \
        build_ros_description(str(pkg), "demo")
    assert NOTE not in capsys.readouterr().out


def test_free_base_link_follows_the_root():
    """The root is the free body, a ``world`` root's only child in its
    place."""
    plain = ET.fromstring(
        '<robot name="r"><link name="base"/><link name="arm"/>'
        '<joint name="j" type="revolute"><parent link="base"/>'
        '<child link="arm"/></joint></robot>')
    assert free_base_link(plain) == "base"
    world = ET.fromstring(
        '<robot name="r"><link name="world"/><link name="base"/>'
        '<joint name="j" type="fixed"><parent link="world"/>'
        '<child link="base"/></joint></robot>')
    assert free_base_link(world) == "base"


# ---------------------------------------------------- mirrored limb, built

def _part(name, xyz=(0, 0, 0), mass=0.5, fixed=False):
    comp = _comp(name, xyz, fixed=fixed)
    comp.sw_mass, comp.sw_com = mass, [0.0, 0.0, 0.0]
    comp.sw_inertia = [1e-3, 0, 0, 1e-3, 0, 1e-3]
    return comp


def _mirrored_package(tmp_path, mass_only):
    """A 'base' (frame only) with an 'arm' on a hinge, mirrored through xz,
    and a 'plate' fixed to the base; built with ``world_link: true``."""
    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.pipeline import normal_output
    graph = _graph([_part("base", fixed=True, mass=1.0),
                    _part("arm", (0, 0.5, 0)),
                    _part("plate", (0, -0.2, 0), mass=0.2)],
                   [_hinge_z("base", "arm", (0, 0.5, 0))],
                   ground=["base", "plate"])
    path = tmp_path / "joints.yaml"
    jointcfg.write_template(build_model(graph, base_hint="base"), str(path))
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["mirror_limbs"] = [{"root": "arm", "plane": "xz", "prefix": "right_"}]
    cfg["world_link"] = True
    cfg["frame_only"] = ["base"]
    if mass_only:
        cfg["mass_only"] = ["plate"]
    else:
        cfg["frame_only"].append("plate")
    pkg = tmp_path / "demo"
    urdf_path = pkg / "urdf" / "demo.urdf"
    out = normal_output(graph, cfg, urdf_path=str(urdf_path))
    urdf_path.parent.mkdir(parents=True)
    with open(urdf_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(out.urdf)
    return pkg, out.mass_only


@pytest.mark.parametrize("floating_base", [True, False])
def test_mirrored_limb_with_world_link_and_mass_only(
        tmp_path, capsys, floating_base):
    """A mass-only plate folded into the bare base gives the free body its
    mass: nothing is added, and the model weighs the robot."""
    pkg, mass_only = _mirrored_package(tmp_path, mass_only=True)
    assert mass_only == {"plate"}
    robot = _robot_mass(pkg)
    model, free, printed = _export(pkg, floating_base, capsys,
                                   mass_only=mass_only)
    assert free == ("base_link" if floating_base else None)
    assert _note_links(printed) == []
    assert model.body("right_arm").mass[0] == pytest.approx(0.5)
    assert model.body_mass.sum() == pytest.approx(robot)


@pytest.mark.parametrize("floating_base", [True, False])
def test_mirrored_limb_with_world_link_and_nothing_on_the_base(
        tmp_path, capsys, floating_base):
    pkg, _ = _mirrored_package(tmp_path, mass_only=False)
    robot = _robot_mass(pkg)
    model, free, printed = _export(pkg, floating_base, capsys)
    if floating_base:
        assert free == "base_link"
        assert _note_links(printed) == ["base_link"]
        assert model.body_mass.sum() == pytest.approx(robot + NEGLIGIBLE_MASS)
    else:
        assert _note_links(printed) == []
        assert model.body_mass.sum() == pytest.approx(robot)
