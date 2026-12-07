"""``up_axis``: an opt-in Z-up root frame (issue #429).

SolidWorks draws Y up.  ROS, Gazebo, Isaac Sim and MuJoCo expect +Z up.
``up_axis: z`` turns the root frame from SolidWorks Y-up to Z-up (RPY
(-pi/2, 0, 0) on the base anchor, the same rotation SW2URDF applies for
"Z is up"), and an explicit ``root_rpy`` / ``root_xyz`` composes on top of it.
The default, and ``up_axis: y``, keep the CAD frame as it is today.

The synthetic assembly: a base part at the CAD origin and a lid 0.5 m above it
along SolidWorks +Y (0.3 m along +X, 0.2 m along +Z)."""
import xml.etree.ElementTree as ET

import numpy as np
import pytest

LID_SW = (0.3, 0.5, 0.2)


def _xlate(x=0.0, y=0.0, z=0.0):
    m = np.eye(4)
    m[:3, 3] = [x, y, z]
    return list(m.flatten())


def _graph(base_world=None):
    from sw2robot.exporter.state import ComponentState, GraphState
    comps = [
        ComponentState(name="base", link_name="base", part_path="base.SLDPRT",
                       world=base_world or _xlate(), fixed=True, sw_mass=1.0,
                       sw_com=[0, 0, 0], sw_inertia=[1, 0, 0, 1, 0, 1]),
        ComponentState(name="lid", link_name="lid", part_path="lid.SLDPRT",
                       world=_xlate(*LID_SW), sw_mass=0.2, sw_com=[0, 0, 0],
                       sw_inertia=[1, 0, 0, 1, 0, 1]),
    ]
    return GraphState(robot_name="r", source_assembly="x.SLDASM",
                      components=comps)


def _config(joint_type="fixed", **extra):
    joint = {"parent": "base", "child": "lid", "type": joint_type}
    if joint_type == "revolute":
        # hinge axis along SolidWorks +Y (the CAD "up"), through the lid
        joint.update(axis_point=list(LID_SW), axis_dir=[0.0, 1.0, 0.0],
                     lower=-1.0, upper=1.0)
    return {"base": "base", "joints": [joint], **extra}


def _pose(xyz, rpy):
    from skrobot.coordinates.math import rpy2homogeneous
    m = np.array(rpy2homogeneous(*rpy), float)
    m[:3, 3] = xyz
    return m


def _lid_joint(model):
    return next(j for j in model.joints if j.child == "lid")


def _lid_in_root(model):
    """Lid frame origin in the URDF root frame."""
    j = _lid_joint(model)
    return _pose(j.xyz, j.rpy)[:3, 3]


def _lid_mesh_in_root(model):
    """Where the lid's mesh origin (its CAD part origin) sits in the root
    frame: the joint pose composed with the lid's visual origin."""
    j = _lid_joint(model)
    lid = next(c for c in model.components if c.link_name == "lid")
    return (_pose(j.xyz, j.rpy) @ _pose(lid.visual_xyz, lid.visual_rpy))


# ------------------------------------------------- default: the CAD frame

def test_default_keeps_the_cad_frame():
    from sw2robot.exporter.model import build_model
    model = build_model(_graph(), config=_config())
    np.testing.assert_allclose(_lid_in_root(model), LID_SW, atol=1e-9)
    np.testing.assert_allclose(_lid_joint(model).rpy, [0, 0, 0], atol=1e-9)
    base = next(c for c in model.components if c.link_name == "base")
    np.testing.assert_allclose(base.visual_xyz, [0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(base.visual_rpy, [0, 0, 0], atol=1e-12)


def test_explicit_up_axis_y_is_the_default():
    from sw2robot.exporter.model import build_model
    default = build_model(_graph(), config=_config("revolute"))
    explicit = build_model(_graph(), config=_config("revolute", up_axis="y"))
    np.testing.assert_allclose(_lid_in_root(explicit), _lid_in_root(default),
                               atol=1e-12)
    np.testing.assert_allclose(_lid_joint(explicit).axis,
                               _lid_joint(default).axis, atol=1e-12)


def test_unknown_up_axis_is_rejected():
    from sw2robot.exporter.model import build_model
    with pytest.raises(ValueError, match="up_axis"):
        build_model(_graph(), config=_config(up_axis="x"))


# --------------------------------------------------------------- up_axis: z

def test_up_axis_z_puts_solidworks_y_up_on_urdf_z():
    from sw2robot.exporter.model import build_model
    model = build_model(_graph(), config=_config(up_axis="z"))
    # SW (x, y, z) -> URDF (x, -z, y): up (SW +Y) is URDF +Z
    np.testing.assert_allclose(_lid_in_root(model), [0.3, -0.2, 0.5],
                               atol=1e-9)


def test_up_axis_z_turns_the_base_mesh_with_the_root_frame():
    from sw2robot.exporter.model import build_model
    model = build_model(_graph(), config=_config(up_axis="z"))
    base = next(c for c in model.components if c.link_name == "base")
    mesh = _pose(base.visual_xyz, base.visual_rpy)
    # the base part's own +Y (its CAD up) points along the URDF +Z
    np.testing.assert_allclose(mesh[:3, :3] @ [0, 1, 0], [0, 0, 1], atol=1e-9)
    np.testing.assert_allclose(mesh[:3, 3], [0, 0, 0], atol=1e-9)


def test_up_axis_z_puts_a_hinge_about_cad_up_on_urdf_z():
    from sw2robot.exporter.model import build_model
    model = build_model(_graph(), config=_config("revolute", up_axis="z"))
    j = _lid_joint(model)
    axis_in_root = _pose(j.xyz, j.rpy)[:3, :3] @ np.asarray(j.axis, float)
    np.testing.assert_allclose(np.abs(axis_in_root), [0, 0, 1], atol=1e-9)
    # the lid mesh still sits where the CAD has it, seen from the Z-up root
    np.testing.assert_allclose(_lid_mesh_in_root(model)[:3, 3],
                               [0.3, -0.2, 0.5], atol=1e-9)


def test_up_axis_is_case_insensitive():
    from sw2robot.exporter.model import build_model
    model = build_model(_graph(), config=_config(up_axis="Z"))
    np.testing.assert_allclose(_lid_in_root(model), [0.3, -0.2, 0.5],
                               atol=1e-9)


# ----------------------------------------------- root_rpy / root_xyz on top

def test_root_rpy_composes_on_top_of_the_up_axis_rotation():
    from sw2robot.exporter.model import build_model
    # yaw +90 deg about the (already Z-up) root +Z: (x, y, z) -> (y, -x, z)
    model = build_model(_graph(), config=_config(
        up_axis="z", root_rpy=[0.0, 0.0, np.pi / 2]))
    np.testing.assert_allclose(_lid_in_root(model), [-0.2, -0.3, 0.5],
                               atol=1e-9)


def test_root_xyz_shifts_along_the_z_up_axes():
    from sw2robot.exporter.model import build_model
    model = build_model(_graph(), config=_config(
        up_axis="z", root_xyz=[0.0, 0.0, 0.1]))
    np.testing.assert_allclose(_lid_in_root(model), [0.3, -0.2, 0.4],
                               atol=1e-9)


def test_up_axis_z_matches_a_hand_written_root_rpy():
    """``up_axis: z`` is what a hand-written ``root_rpy: [-pi/2, 0, 0]`` does
    on the default CAD frame."""
    from sw2robot.exporter.model import build_model
    by_hand = build_model(_graph(), config=_config(
        root_rpy=[-np.pi / 2, 0.0, 0.0]))
    z_up = build_model(_graph(), config=_config(up_axis="z"))
    np.testing.assert_allclose(_lid_in_root(z_up), _lid_in_root(by_hand),
                               atol=1e-9)
    np.testing.assert_allclose(_lid_joint(z_up).rpy,
                               _lid_joint(by_hand).rpy, atol=1e-9)


# ------------------------------------------------------- build (end to end)

def _urdf_lid_xyz(urdf_path):
    root = ET.parse(urdf_path).getroot()
    joint = next(j for j in root.findall("joint")
                 if j.find("child").get("link") == "lid")
    return [float(v) for v in joint.find("origin").get("xyz").split()]


def test_build_without_a_config_keeps_the_cad_frame(tmp_path):
    from sw2robot.exporter.export import build
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    _graph().save(str(pkg / "graph.json"))
    urdf = build(str(pkg), check_geometry=False)
    np.testing.assert_allclose(_urdf_lid_xyz(urdf), LID_SW, atol=1e-6)


def test_build_with_up_axis_z_comes_out_z_up(tmp_path):
    import yaml

    from sw2robot.exporter.export import build
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    _graph().save(str(pkg / "graph.json"))
    cfg = pkg / "r.joints.yaml"
    cfg.write_text(yaml.safe_dump(_config(up_axis="z")), encoding="utf-8")
    urdf = build(str(pkg), config_path=str(cfg), check_geometry=False)
    np.testing.assert_allclose(_urdf_lid_xyz(urdf), [0.3, -0.2, 0.5],
                               atol=1e-6)


# --------------------------------------------------------------- world_link

def _world_joint(model, tmp_path, name="world", **kwargs):
    from sw2robot.exporter.urdf_writer import write_urdf
    out = tmp_path / "urdf" / "r.urdf"
    write_urdf(model, str(out), **kwargs)
    joint = ET.parse(out).getroot().find(f"joint[@name='{name}_to_base_link']")
    o = joint.find("origin")
    return ([float(v) for v in o.get("xyz").split()],
            [float(v) for v in o.get("rpy").split()])


def test_world_link_is_z_up_at_the_assembly_origin(tmp_path):
    """``world_link`` puts the root at the CAD assembly origin.  With
    ``up_axis: z``, a base part 74 mm above the CAD floor (SolidWorks +Y)
    sits 74 mm up the world's +Z, not along its Y."""
    from sw2robot.exporter.model import build_model
    model = build_model(_graph(base_world=_xlate(0.0, 0.074, 0.0)),
                        config=_config(up_axis="z"))
    xyz, rpy = _world_joint(model, tmp_path, world_link=True)
    np.testing.assert_allclose(xyz, [0, 0, 0.074], atol=1e-6)
    np.testing.assert_allclose(rpy, [0, 0, 0], atol=1e-6)


def test_world_link_by_default_is_unchanged(tmp_path):
    from sw2robot.exporter.model import build_model
    model = build_model(_graph(base_world=_xlate(0.0, 0.074, 0.0)),
                        config=_config())
    xyz, rpy = _world_joint(model, tmp_path, world_link=True)
    np.testing.assert_allclose(xyz, [0, 0.074, 0], atol=1e-6)
    np.testing.assert_allclose(rpy, [0, 0, 0], atol=1e-6)


def test_named_world_link_keeps_the_robot_where_the_cad_puts_it(tmp_path):
    """``world_link: <name>`` roots the URDF at an authored assembly
    coordinate system.  That frame is used as drawn, whatever ``up_axis``
    says, so the base part sits at the same place in it with either up axis:
    only the base link frame between them turns."""
    from sw2robot.exporter.export import world_link_kwargs
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import CoordinateSystemState
    # a Z-up footprint frame 0.1 m below the base along SolidWorks -Y
    footprint = _pose([0.0, -0.1, 0.0], [-np.pi / 2, 0.0, 0.0])
    graph = _graph()
    graph.coordinate_systems = [CoordinateSystemState(
        name="base_footprint", document_from_frame=list(footprint.flatten()))]
    kwargs = world_link_kwargs(graph, {"world_link": "base_footprint"})
    placed = {}
    for up in ("y", "z"):
        model = build_model(graph, config=_config(up_axis=up))
        xyz, rpy = _world_joint(model, tmp_path / up, name="base_footprint",
                                **kwargs)
        base = next(c for c in model.components if c.link_name == "base")
        placed[up] = _pose(xyz, rpy) @ _pose(base.visual_xyz, base.visual_rpy)
    np.testing.assert_allclose(placed["z"], placed["y"], atol=1e-6)
    # the base part is 0.1 m up the footprint's +Z
    np.testing.assert_allclose(placed["z"][:3, 3], [0, 0, 0.1], atol=1e-6)


# ---------------------------------------------------------------- collision

def _hook_robot_urdf(tmp_path, name, **extra):
    """examples/hook_robot built with its joint config plus ``extra`` and a
    sphere on the base link."""
    import shutil
    from pathlib import Path

    import yaml

    from sw2robot.exporter.export import build
    src = Path(__file__).resolve().parents[1] / "examples" / "hook_robot"
    pkg = tmp_path / name
    pkg.mkdir()
    shutil.copy2(src / "graph.json", pkg / "graph.json")
    shutil.copytree(src / "meshes", pkg / "meshes")
    cfg = yaml.safe_load((src / "hook_robot.joints.yaml").read_text("utf-8"))
    cfg["collision"]["body_1"] = {"combine": "add", "primitives": [
        {"name": "top", "type": "sphere", "xyz": [0.0, 0.05, 0.0],
         "radius": 0.01}]}
    cfg.update(extra)
    path = pkg / "hook_robot.joints.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    urdf = build(str(pkg), config_path=str(path), check_geometry=False)
    return Path(urdf).read_text("utf-8")


def test_collisions_turn_with_the_base_link_frame(tmp_path):
    """Collision meshes are placed like the visuals and primitives are
    written in the LINK frame, so ``up_axis: z`` turns them with the base
    link exactly as a hand-written ``root_rpy: [-pi/2, 0, 0]`` does: both
    give the same URDF, mesh collisions, the hook's capsule chain and a
    primitive on the base link included."""
    z_up = _hook_robot_urdf(tmp_path, "z", up_axis="z")
    by_hand = _hook_robot_urdf(tmp_path, "rpy",
                               root_rpy=[-np.pi / 2, 0.0, 0.0])
    assert 'name="top"' in z_up and 'name="fit_capsule_0' in z_up
    assert z_up.count("<collision") == by_hand.count("<collision") > 12
    assert z_up == by_hand
    # and the turn is real: the default CAD-frame build differs
    assert _hook_robot_urdf(tmp_path, "cad") != z_up
