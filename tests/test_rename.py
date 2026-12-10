"""Rename overlay: write_urdf applies link/joint name overrides (refs follow,
names sanitised) and the webserver's joints.yaml helpers round-trip."""
import xml.etree.ElementTree as ET

import numpy as np


def _model():
    from sw2robot.exporter.model import Component, Joint, RobotModel
    comps = [
        Component(name="Base-1", link_name="base_link", part_path=None,
                  is_subassembly=False, world=np.eye(4), fixed=True, dof=0),
        Component(name="Arm-1", link_name="arm_link", part_path=None,
                  is_subassembly=False, world=np.eye(4), fixed=False, dof=1),
    ]
    joints = [Joint(name="base_link__arm_link", parent="base_link",
                    child="arm_link", jtype="revolute", axis=[0, 0, 1],
                    lower=-1, upper=1)]
    return RobotModel(name="demo", components=comps, joints=joints,
                      base_link="base_link")


def test_link_and_joint_overrides_applied_with_refs(tmp_path):
    from sw2robot.exporter import urdf_writer
    out = tmp_path / "urdf" / "demo.urdf"
    urdf_writer.write_urdf(
        _model(), str(out),
        link_overrides={"arm_link": "distal", "base_link": "ignored_root"},
        joint_overrides={"base_link__arm_link": "hinge-1"})   # dirty on purpose
    root = ET.parse(out).getroot()

    links = {l.get("name") for l in root.findall("link")}
    assert links == {"base_link", "distal"}     # root_link_name wins
    j = root.find("joint")
    assert j.get("name") == "hinge_1"           # sanitised (hyphen -> _)
    assert j.find("parent").get("link") == "base_link"  # refs follow
    assert j.find("child").get("link") == "distal"


def test_no_overrides_is_unchanged(tmp_path):
    from sw2robot.exporter import urdf_writer
    a = tmp_path / "a" / "demo.urdf"
    b = tmp_path / "b" / "demo.urdf"
    urdf_writer.write_urdf(_model(), str(a))
    urdf_writer.write_urdf(_model(), str(b), link_overrides={}, joint_overrides={})
    assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")
    names = {l.get("name") for l in ET.parse(a).getroot().findall("link")}
    assert names == {"base_link", "arm_link"}


def test_webserver_yaml_helpers():
    from sw2robot.editor import webserver as w
    from sw2robot.exporter.names import package_names, rename_inverse
    txt = ("base: foo\njoints:\n  - parent: a\n    child:  b\n"
           "    type:   fixed\n")
    doc = w._parse_doc(txt)
    doc.set_map_entry("link_names", "b", "distal", at="start")
    t2 = doc.text
    assert rename_inverse(w._read_cfg(t2), "link_names") == {"distal": "b"}
    # updating the same key replaces, does not duplicate
    doc.set_map_entry("link_names", "b", "distal2", at="start")
    t3 = doc.text
    assert rename_inverse(w._read_cfg(t3), "link_names") == {"distal2": "b"}
    # the root's display name (root_link_name) reverse-maps to the base component
    root_yaml = ("base: rootcomp\nroot_link_name: root_disp\n"
                 "link_names:\n  b: distal2\n"
                 "joints:\n  - parent: a\n    child:  b\n    type: fixed\n")
    inv = package_names(root_yaml).link_keys
    assert inv["root_disp"] == "rootcomp"
    assert inv["distal2"] == "b"
    # the new map went on top, the rest of the file is as it was
    assert t3 == "link_names:\n  b: distal2\n" + txt
    doc = w._parse_doc(txt)
    doc.set_section("root_link_name", "r", at="start", uncomment=True)
    assert doc.text == "root_link_name: r\n" + txt
    # the template's commented-out line becomes the entry
    tmpl = txt + "\n# root_link_name: base_link   # input port\n# ports:\n"
    doc = w._parse_doc(tmpl)
    doc.set_section("root_link_name", "r", at="start", uncomment=True)
    assert doc.text == txt + "\nroot_link_name: r\n# ports:\n"


def test_webserver_reset_helpers():
    from sw2robot.editor import webserver as w
    t = ("link_names:\n  a: foo\n  b: bar\njoint_names:\n  x__y: jj\n"
         "base: z\njoints:\n  - parent: a\n    child: b\n")
    # remove one entry -> the other survives, the joints list is intact
    doc = w._parse_doc(t)
    assert doc.remove_map_entry("link_names", "a")
    assert doc.text == t.replace("  a: foo\n", "")
    # removing the last entry drops the whole block
    doc = w._parse_doc("link_names:\n  a: foo\nbase: z\n")
    doc.remove_map_entry("link_names", "a")
    assert doc.text == "base: z\n"
    # remove a whole block / clear the root override
    doc = w._parse_doc(t)
    doc.remove_section("joint_names")
    assert doc.text == t.replace("joint_names:\n  x__y: jj\n", "")
    doc = w._parse_doc("root_link_name: rr\nbase: z\n")
    doc.remove_section("root_link_name")
    assert doc.text == "base: z\n"
