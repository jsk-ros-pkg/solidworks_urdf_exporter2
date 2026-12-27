"""The output gate: no URDF leaves a build, a variant or an export that ROS
would refuse or that names a mesh the output does not contain."""
import os
import shutil

import pytest

from sw2robot.exporter import output_gate
from sw2robot.exporter.output_gate import OutputInvalid

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "examples")

_LINK = ('<link name="{name}"><visual><geometry>'
         '<mesh filename="{ref}"/></geometry></visual></link>')


def _urdf(ref, joint='<joint name="j" type="fixed"><parent link="a"/>'
                     '<child link="b"/></joint>'):
    return ('<robot name="r">' + _LINK.format(name="a", ref=ref)
            + '<link name="b"/>' + joint + '</robot>')


def test_a_package_member_resolves():
    files = [("p/urdf/r.urdf", _urdf("package://p/meshes/a.dae").encode()),
             ("p/meshes/a.dae", b"")]
    output_gate.require_valid_files(files)


def test_a_missing_package_member_is_named():
    files = [("p/urdf/r.urdf", _urdf("package://p/meshes/a.dae").encode())]
    with pytest.raises(OutputInvalid) as e:
        output_gate.require_valid_files(files)
    assert "Link 'a' mesh 'package://p/meshes/a.dae'" in str(e.value)


def test_a_relative_reference_resolves_from_the_urdf_folder():
    files = [("p/urdf/r.urdf", _urdf("../meshes/a.glb").encode()),
             ("p/meshes/a.glb", b"")]
    output_gate.require_valid_files(files)
    with pytest.raises(OutputInvalid):
        output_gate.require_valid_files(files[:1])


def test_another_package_is_not_checked():
    files = [("p/urdf/r.urdf", _urdf("package://other/meshes/a.dae").encode())]
    output_gate.require_valid_files(files)


def test_what_ros_refuses_is_named():
    joint = ('<joint name="j" type="revolute"><parent link="a"/>'
             '<child link="b"/><axis xyz="0 0 1"/></joint>')
    files = [("p/urdf/r.urdf", _urdf("package://p/m.dae", joint).encode()),
             ("p/m.dae", b"")]
    with pytest.raises(OutputInvalid) as e:
        output_gate.require_valid_files(files)
    assert "is revolute but has no <limit>" in str(e.value)


def test_a_mimic_of_a_missing_joint_is_named():
    joint = ('<joint name="j" type="continuous"><parent link="a"/>'
             '<child link="b"/><axis xyz="0 0 1"/><mimic joint="gone"/>'
             '</joint>')
    problems = output_gate.structure_problems(_urdf("x.dae", joint))
    assert any("mimics non-existent joint 'gone'" in p for p in problems)


def test_a_build_with_a_missing_mesh_stops(tmp_path):
    """A part's mesh missing from the package used to give a URDF that names
    it and a successful build."""
    from sw2robot.exporter.export import build
    pkg = tmp_path / "hook_robot"
    shutil.copytree(os.path.join(EXAMPLES, "hook_robot"), pkg)
    os.remove(pkg / "meshes" / "hook_1.3dxml")
    with pytest.raises(OutputInvalid) as e:
        build(str(pkg), config_path=str(pkg / "hook_robot.joints.yaml"),
              check_geometry=False)
    assert "mesh '../meshes/hook_1.3dxml' is not in the output" \
        in str(e.value)


def test_a_built_example_passes(tmp_path):
    from sw2robot.exporter.export import build
    pkg = tmp_path / "hook_robot"
    shutil.copytree(os.path.join(EXAMPLES, "hook_robot"), pkg)
    urdf = build(str(pkg), config_path=str(pkg / "hook_robot.joints.yaml"),
                 check_geometry=False, ros_pkg=True, ros_version=2)
    output_gate.require_valid_file(urdf)


def test_a_failed_build_keeps_the_last_good_urdf(tmp_path):
    """The URDF is checked before it is written: a build that stops leaves
    the URDF of the last good build, and its report, as they were."""
    from sw2robot.exporter import report
    from sw2robot.exporter.export import build
    pkg = tmp_path / "hook_robot"
    shutil.copytree(os.path.join(EXAMPLES, "hook_robot"), pkg)
    cfg = str(pkg / "hook_robot.joints.yaml")
    urdf = os.path.abspath(build(str(pkg), config_path=cfg,
                                 check_geometry=False))
    side = report.report_path(str(pkg), urdf)
    good = open(urdf, encoding="utf-8").read()
    good_report = open(side, encoding="utf-8").read()
    # a URDF that differs from the good one (a renamed link) and names a
    # mesh the package no longer has
    with open(cfg, "a", encoding="utf-8") as f:
        f.write("link_names:\n  arm_1: renamed_arm\n")
    os.remove(pkg / "meshes" / "hook_1.3dxml")
    with pytest.raises(OutputInvalid):
        build(str(pkg), config_path=cfg, check_geometry=False)
    assert open(urdf, encoding="utf-8").read() == good
    assert open(side, encoding="utf-8").read() == good_report


def test_a_urdf_checked_before_its_folder_exists_resolves(tmp_path):
    """A URDF rendered in memory is checked before ``urdf/`` is made (a
    variant built first in a fresh package): ``urdf/../meshes/a.glb`` names
    a file that is there."""
    (tmp_path / "meshes").mkdir()
    (tmp_path / "meshes" / "a.glb").write_bytes(b"")
    exists = output_gate.file_exists_resolver(
        str(tmp_path / "urdf" / "r.urdf"))
    assert exists("../meshes/a.glb")
    assert not exists("../meshes/b.glb")


def test_an_mjcf_mujoco_refuses_is_named(tmp_path):
    pytest.importorskip("mujoco")
    good = tmp_path / "good.xml"
    good.write_text('<mujoco><worldbody><body name="b"><geom size="0.1"/>'
                    '</body></worldbody></mujoco>')
    assert output_gate.require_loadable_mjcf(str(good))
    bad = tmp_path / "bad.xml"
    bad.write_text('<mujoco><worldbody><body name="b">'
                   '<geom type="mesh" mesh="gone"/></body></worldbody>'
                   '</mujoco>')
    with pytest.raises(OutputInvalid) as e:
        output_gate.require_loadable_mjcf(str(bad), what="p/mjcf/r.xml")
    assert "p/mjcf/r.xml is not a valid MJCF" in str(e.value)
    assert "gone" in str(e.value)


def test_an_mjcf_export_that_mujoco_refuses_stops(tmp_path, monkeypatch):
    """The MuJoCo package was written and reported as done whatever the
    converter and the extras made of it."""
    pytest.importorskip("mujoco")
    from sw2robot.exporter import mjcf_export
    from sw2robot.exporter.export import build

    def broken(path, name):
        with open(path, "w", encoding="utf-8") as f:
            f.write("<mujoco><worldbody><geom type='mesh' mesh='gone'/>"
                    "</worldbody></mujoco>")

    pkg = tmp_path / "hook_robot"
    shutil.copytree(os.path.join(EXAMPLES, "hook_robot"), pkg)
    monkeypatch.setattr(mjcf_export, "_set_model_name", broken)
    with pytest.raises(OutputInvalid) as e:
        build(str(pkg), config_path=str(pkg / "hook_robot.joints.yaml"),
              check_geometry=False, mujoco=True)
    assert "hook_robot_mjcf/mjcf/" in str(e.value)


# ---- the model's own rules (a URDF the build made) ------------------------

def _chain(*joints):
    """A URDF of links base, arm, plate (and tip) joined by ``joints``:
    ``(name, type, mimic master or None)``, each child of the last."""
    links = ["base", "arm", "plate", "tip"][:len(joints) + 1]
    out = ['<robot name="r">'] + [f'<link name="{n}"/>' for n in links]
    for i, (name, jtype, master) in enumerate(joints):
        out.append(f'<joint name="{name}" type="{jtype}">'
                   f'<parent link="{links[i]}"/><child link="{links[i + 1]}"/>'
                   '<axis xyz="0 0 1"/>'
                   + ('<limit lower="-1" upper="1" effort="1" velocity="1"/>'
                      if jtype in ("revolute", "prismatic") else "")
                   + (f'<mimic joint="{master}"/>' if master else "")
                   + '</joint>')
    return "".join(out) + "</robot>"


def _gate(text):
    output_gate.require_valid("r.urdf", text, lambda ref: True,
                              model_rules=True)


def test_a_mimic_between_joints_of_one_coordinate_passes():
    _gate(_chain(("shoulder", "revolute", None),
                 ("elbow", "continuous", "shoulder"),
                 ("slide", "prismatic", "elbow")))


def test_a_fixed_joint_with_a_mimic_is_refused():
    with pytest.raises(OutputInvalid) as e:
        _gate(_chain(("shoulder", "revolute", None),
                     ("elbow", "fixed", "shoulder")))
    assert "Joint 'elbow' is fixed but has a <mimic> of 'shoulder'" \
        in str(e.value)
    assert len(e.value.problems) == 1


def test_a_mimic_of_a_fixed_master_is_refused():
    with pytest.raises(OutputInvalid) as e:
        _gate(_chain(("shoulder", "fixed", None),
                     ("elbow", "revolute", "shoulder")))
    assert "Joint 'elbow' mimics 'shoulder', which is fixed" in str(e.value)


def test_a_planar_follower_is_refused():
    with pytest.raises(OutputInvalid) as e:
        _gate(_chain(("shoulder", "revolute", None),
                     ("elbow", "planar", "shoulder")))
    assert "Joint 'elbow' is planar" in str(e.value)


def test_a_ring_of_mimics_is_refused():
    with pytest.raises(OutputInvalid) as e:
        _gate(_chain(("shoulder", "revolute", "elbow"),
                     ("elbow", "revolute", "shoulder")))
    assert "ring of mimics" in str(e.value)
    assert "'shoulder'" in str(e.value) and "'elbow'" in str(e.value)


def test_a_users_own_urdf_is_held_to_urdfdom_only():
    """The plain-URDF editor exports the user's file: a fixed joint with a
    mimic, which urdfdom loads, does not begin to stop its export."""
    text = _chain(("shoulder", "revolute", None),
                  ("elbow", "fixed", "shoulder"))
    output_gate.require_valid("r.urdf", text, lambda ref: True)
    output_gate.require_valid_files([("p/urdf/r.urdf", text.encode())])


def test_a_build_that_keeps_a_fixed_joints_mimic_stops(tmp_path,
                                                       monkeypatch):
    """The old bug planted: a joint made fixed keeps its <mimic>."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter import pipeline
    from sw2robot.exporter.export import build
    real = pipeline.render_urdf

    def keeps_mimic(*a, **k):
        urdf, mass_only = real(*a, **k)
        root = ET.fromstring(urdf)
        joints = root.findall("joint")
        fixed = next(j for j in joints if j.get("type") == "fixed")
        moving = next(j for j in joints if j.get("type") != "fixed")
        ET.SubElement(fixed, "mimic", joint=moving.get("name"))
        return ET.tostring(root, encoding="unicode"), mass_only

    monkeypatch.setattr(pipeline, "render_urdf", keeps_mimic)
    pkg = tmp_path / "hook_robot"
    shutil.copytree(os.path.join(EXAMPLES, "hook_robot"), pkg)
    with pytest.raises(OutputInvalid) as e:
        build(str(pkg), config_path=str(pkg / "hook_robot.joints.yaml"),
              check_geometry=False)
    assert "is fixed but has a <mimic>" in str(e.value)
