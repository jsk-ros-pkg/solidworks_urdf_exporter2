"""The joint config's ``inertial:`` key: a measured mass, centre of mass and
inertia per link, written to the URDF as given (link frame as the URDF has
it), the omitted fields keeping their computed values."""
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh
import yaml


def _pose(x=0.0, y=0.0, z=0.0):
    m = np.eye(4)
    m[:3, 3] = [x, y, z]
    return list(m.flatten())


ENTRY = {"mass": 0.005854, "com": [-0.016585, 0.011098, 0.009721],
         "ixx": 4.366e-7, "iyy": 1.018e-6, "izz": 8.498e-7,
         "ixy": -1.25e-8}


def _package(tmp_path, config):
    """base, an arm on a hinge and a plate fixed to the arm whose mesh sits
    away from its own origin (so the ROS export re-centres the plate)."""
    from sw2robot.exporter.state import ComponentState, GraphState

    pkg = tmp_path / "demo"
    (pkg / "meshes").mkdir(parents=True)
    for name, centre in (("base", (0, 0, 0)), ("arm", (0, 0, 0.05)),
                         ("plate", (0.08, 0.02, 0.0))):
        box = trimesh.creation.box(extents=(0.04, 0.02, 0.01))
        box.apply_translation(centre)
        box.export(str(pkg / "meshes" / f"{name}.stl"))
    states = [
        ComponentState(name="base", link_name="base", world=_pose(),
                       fixed=True, mesh_file="meshes/base.stl", sw_mass=1.0,
                       sw_com=[0, 0, 0], sw_inertia=[1e-3, 0, 0, 1e-3, 0, 1e-3]),
        ComponentState(name="arm", link_name="arm", world=_pose(z=0.1),
                       mesh_file="meshes/arm.stl", sw_mass=0.3,
                       sw_com=[0, 0, 0.05],
                       sw_inertia=[2e-4, 0, 0, 2e-4, 0, 1e-4]),
        ComponentState(name="plate", link_name="plate", world=_pose(z=0.2),
                       mesh_file="meshes/plate.stl", sw_mass=0.1,
                       sw_com=[0.08, 0.02, 0.0],
                       sw_inertia=[3e-5, 0, 0, 4e-5, 0, 5e-5]),
    ]
    GraphState(robot_name="demo", source_assembly="x.SLDASM",
               components=states).save(str(pkg / "graph.json"))
    cfg = {"base": "base",
           "joints": [{"parent": "base", "child": "arm", "type": "revolute",
                       "axis_dir": [0, 0, 1], "lower": -1, "upper": 1},
                      {"parent": "arm", "child": "plate", "type": "fixed"}],
           **config}
    (pkg / "demo.joints.yaml").write_text(yaml.safe_dump(cfg),
                                         encoding="utf-8")
    return pkg


def _build(pkg):
    from sw2robot.exporter.export import build
    build(str(pkg), config_path=str(pkg / "demo.joints.yaml"))
    return ET.parse(pkg / "urdf" / "demo.urdf").getroot()


def _inertial(root, link):
    el = next(ln for ln in root.findall("link")
              if ln.get("name") == link).find("inertial")
    tensor = el.find("inertia")
    return {"mass": float(el.find("mass").get("value")),
            "com": [float(v) for v in el.find("origin").get("xyz").split()],
            **{k: float(tensor.get(k))
               for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}}


def _assert_entry(got, entry):
    for key, want in entry.items():
        if key == "com":
            assert got["com"] == pytest.approx(want, rel=1e-9, abs=0)
        else:
            assert got[key] == pytest.approx(want, rel=1e-9, abs=0), key


def _world(root, link):
    """``link``'s frame in the root link's frame, all joints at zero."""
    from sw2robot.exporter.geometry import urdf_origin_matrix

    parent = {j.find("child").get("link"): j for j in root.findall("joint")}
    pose = np.eye(4)
    while link in parent:
        joint = parent[link]
        pose = urdf_origin_matrix(joint.find("origin")) @ pose
        link = joint.find("parent").get("link")
    return pose


def _world_inertial(root, link):
    """``link``'s centre of mass and inertia tensor in the root link's
    frame."""
    got = _inertial(root, link)
    pose = _world(root, link)
    rot = pose[:3, :3]
    tensor = np.array([[got["ixx"], got["ixy"], got["ixz"]],
                       [got["ixy"], got["iyy"], got["iyz"]],
                       [got["ixz"], got["iyz"], got["izz"]]])
    return (pose @ np.append(got["com"], 1.0))[:3], rot @ tensor @ rot.T


def test_entry_is_unchanged_in_the_urdf_and_on_the_same_point_in_ros(
        tmp_path):
    """The entry comes out unchanged in the URDF; the ROS package moves the
    plate's frame onto its mesh and keeps the centre of mass on the same
    point of the robot, as it does for every inertial."""
    from sw2robot.exporter.ros_export import build_ros_description

    pkg = _package(tmp_path, {"inertial": {"plate": ENTRY}})
    root = _build(pkg)
    _assert_entry(_inertial(root, "plate"), ENTRY)
    # the omitted product keeps the value the build computes
    assert _inertial(root, "plate")["ixz"] == 0.0
    files = dict(build_ros_description(str(pkg), "demo", ros_version=2,
                                       merge_fixed=False))
    urdf = next(d for a, d in files.items() if a.endswith(".urdf"))
    ros = ET.fromstring(urdf)
    # the export moved the plate's frame onto its mesh ...
    assert _world(ros, "plate")[:3, 3] != \
        pytest.approx(_world(root, "plate")[:3, 3])
    # ... and the centre of mass and the tensor stay where they were
    com, tensor = _world_inertial(root, "plate")
    ros_com, ros_tensor = _world_inertial(ros, "plate")
    assert ros_com == pytest.approx(com, rel=1e-9, abs=1e-12)
    assert ros_tensor == pytest.approx(tensor, rel=1e-9, abs=1e-15)
    assert _inertial(ros, "plate")["mass"] == pytest.approx(ENTRY["mass"],
                                                            rel=1e-9)


def test_without_the_key_the_ros_package_moves_the_com_with_the_frame(
        tmp_path):
    from sw2robot.exporter.ros_export import build_ros_description

    pkg = _package(tmp_path, {})
    built = _inertial(_build(pkg), "plate")
    files = dict(build_ros_description(str(pkg), "demo", ros_version=2,
                                       merge_fixed=False))
    ros = ET.fromstring(next(d for a, d in files.items()
                             if a.endswith(".urdf")))
    assert _inertial(ros, "plate")["com"] != pytest.approx(built["com"])


def test_omitted_fields_keep_the_computed_values(tmp_path):
    plain = _inertial(_build(_package(tmp_path / "a", {})), "arm")
    root = _build(_package(tmp_path / "b",
                           {"inertial": {"arm": {"com": [0.01, 0, 0.04]}}}))
    got = _inertial(root, "arm")
    assert got["com"] == [0.01, 0, 0.04]
    assert {k: v for k, v in got.items() if k != "com"} == \
        {k: v for k, v in plain.items() if k != "com"}


def test_entry_on_a_re_rooted_link_is_written_in_its_new_frame(tmp_path):
    """With the plate as the root the arm's frame moves to the joint above
    it; the entry is written in that frame, as given."""
    pkg = _package(tmp_path, {"inertial": {"arm": ENTRY}})
    cfg = yaml.safe_load((pkg / "demo.joints.yaml").read_text())
    cfg["base"] = "plate"
    cfg["joints"] = [{"parent": "plate", "child": "arm", "type": "fixed"},
                     {"parent": "arm", "child": "base", "type": "revolute",
                      "axis_dir": [0, 0, 1], "lower": -1, "upper": 1}]
    (pkg / "demo.joints.yaml").write_text(yaml.safe_dump(cfg))
    _assert_entry(_inertial(_build(pkg), "arm"), ENTRY)


def test_inertial_wins_over_masses_with_a_warning(tmp_path, capsys):
    pkg = _package(tmp_path, {"inertial": {"arm": {"com": [0, 0, 0.05]}},
                              "masses": {"arm": 2.0}})
    got = _inertial(_build(pkg), "arm")
    assert got["mass"] == pytest.approx(0.3)
    out = capsys.readouterr().out
    assert "`masses:` entry (2.0) is ignored" in out
    assert "'arm'" in out


@pytest.mark.parametrize("entry, match", [
    ({"mass": 0}, "mass 0 is not positive"),
    ({"mass": -1.0}, "mass -1 is not positive"),
    ({"ixx": -1e-4}, "not positive definite"),
    # 1 + 1 < 3: no mass distribution has these moments
    ({"ixx": 1e-4, "iyy": 1e-4, "izz": 3e-4}, "triangle"),
    ({"com": [0, 0]}, "com"),
    ({"weight": 1.0}, "unknown field"),
])
def test_an_invalid_entry_stops_the_build_naming_the_link(
        tmp_path, entry, match):
    from sw2robot.exporter.jointcfg import ConfigError

    pkg = _package(tmp_path, {"inertial": {"arm": entry}})
    with pytest.raises(ConfigError, match=match) as err:
        _build(pkg)
    assert "'arm'" in str(err.value)


def test_a_mirrored_link_takes_only_its_own_entry():
    from sw2robot.exporter.limb_mirror import _mirrored_component
    from sw2robot.exporter.model import Component

    c = Component(name="arm", link_name="arm", part_path=None,
                  is_subassembly=False, world=np.eye(4), fixed=False, dof=1,
                  inertial_entry={"mass": 1.0})
    out = _mirrored_component(c, "arm", "arm_l", (1, -1, 1), None)
    assert out.inertial_entry is None


def test_make_root_re_expresses_the_entry_in_the_new_link_frame(tmp_path):
    """Make root moves the arm's frame from its hinge back to its part
    frame (5 cm away); the stored centre of mass is re-expressed so it stays
    on the same point of the arm, as a port or a sensor is."""
    from sw2robot.editor.webserver import _move_link_frame_settings, _parse_doc
    from sw2robot.exporter.state import GraphState

    entry = {"mass": 0.4, "com": [0.01, 0.002, -0.003], "ixx": 2e-4}
    pkg = _package(tmp_path, {"inertial": {"arm": entry}})
    before = yaml.safe_load((pkg / "demo.joints.yaml").read_text())
    before["joints"][0]["axis_point"] = [0.05, 0, 0.1]
    after = dict(before, base="plate", joints=[
        {"parent": "plate", "child": "arm", "type": "fixed"},
        {"parent": "arm", "child": "base", "type": "revolute",
         "axis_dir": [0, 0, 1], "axis_point": [0.05, 0, 0.1],
         "lower": -1, "upper": 1}])
    doc = _parse_doc(yaml.safe_dump(after))
    moved = _move_link_frame_settings(
        doc, GraphState.load(str(pkg / "graph.json")), before,
        meshes_dir=str(pkg / "meshes"))
    assert moved == ["inertial arm"]
    got = doc.data["inertial"]["arm"]
    assert got["com"] == pytest.approx([0.06, 0.002, -0.003])
    # mass and tensor do not depend on where the frame is (no rotation)
    assert got["mass"] == 0.4 and got["ixx"] == 2e-4


def test_a_variant_that_merges_the_link_warns_its_entry_is_not_used(capsys):
    """The variant folds the plate and its screws into one link, whose
    frame is not the plate's: the plate's entry is not used there, and the
    build says so."""
    from test_variant_base_subassembly import _graph

    from sw2robot.exporter.variant import build_variant

    config = {"base": "chassis_1", "variants": {"modules": {}},
              "inertial": {"chassis_1__plate_1": {"mass": 0.5},
                           "arm_1": {"mass": 0.25}}}
    model, _plan = build_variant(_graph(), config, "modules")
    out = capsys.readouterr().out
    assert ("link 'chassis_1__plate_1' is moved or merged in this variant; "
            "its `inertial:` entry is not used in this variant") in out
    # the arm stays as it is, so its entry is used and not warned about
    assert "'arm_1'" not in out
    entries = {c.link_name: c.inertial_entry for c in model.components}
    assert entries["arm_1"] == {"mass": 0.25}
    assert entries["chassis_1"] is None
