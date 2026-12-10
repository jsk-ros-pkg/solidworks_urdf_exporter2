"""Mass-only links in the exporter (issue #16 backlog): keep a part's weight but
drop its visual/collision geometry.  Covers the URDF writer (geometry stripped,
inertial kept, final names reported), the build_model config + only-fixed guard,
and the sidecar the detached ROS export reads."""
import xml.etree.ElementTree as ET

import numpy as np
import yaml


def _eye():
    return list(np.eye(4).flatten())


# --------------------------------------------------------------- URDF writer

def _model_with_mass_only():
    from sw2robot.exporter.model import Component, Joint, RobotModel
    comps = [
        Component(name="Base-1", link_name="base_link", part_path=None,
                  is_subassembly=False, world=np.eye(4), fixed=True, dof=0,
                  mesh_file="meshes/base.3dxml", sw_mass=2.0, sw_com=[0, 0, 0],
                  sw_inertia=[1, 0, 0, 1, 0, 1]),
        # a mass-only internal part: it HAS a mesh, but mass_only must drop it
        Component(name="Pcb-1", link_name="pcb", part_path=None,
                  is_subassembly=False, world=np.eye(4), fixed=True, dof=0,
                  mesh_file="meshes/pcb.3dxml", sw_mass=0.3, sw_com=[0, 0, 0],
                  sw_inertia=[0.1, 0, 0, 0.1, 0, 0.1], mass_only=True),
    ]
    joints = [Joint(name="base_link__pcb", parent="base_link", child="pcb",
                    jtype="fixed")]
    return RobotModel(name="demo", components=comps, joints=joints,
                      base_link="base_link")


def test_write_urdf_strips_geometry_keeps_inertial_and_reports_names(tmp_path):
    from sw2robot.exporter import urdf_writer
    out = tmp_path / "urdf" / "demo.urdf"
    mass_only = urdf_writer.write_urdf(_model_with_mass_only(), str(out))

    # the writer reports the final link name so the export step can fold it
    assert mass_only == {"pcb"}

    root = ET.parse(out).getroot()
    links = {ln.get("name"): ln for ln in root.findall("link")}
    pcb = links["pcb"]
    # geometry dropped despite the part having a mesh; weight (inertial) kept
    assert pcb.find("visual") is None and pcb.find("collision") is None
    assert pcb.find("inertial") is not None
    assert abs(float(pcb.find("inertial").find("mass").get("value")) - 0.3) < 1e-9
    # the ordinary link is untouched -- still has its geometry
    assert links["base_link"].find("visual") is not None


# --------------------------------------------------------------- build_model

def _graph(comp_states, robot="r"):
    from sw2robot.exporter.state import GraphState
    return GraphState(robot_name=robot, source_assembly="x.SLDASM",
                      components=comp_states)


def test_build_model_sets_mass_only_on_fixed_child_only():
    """`mass_only:` config flags the matching part; the only-fixed guard keeps it
    on a fixed child and drops it (with a warning) on a movable one / the root."""
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import ComponentState
    comps = [
        ComponentState(name="base", link_name="base", world=_eye(), fixed=True,
                       sw_mass=1.0, sw_com=[0, 0, 0], sw_inertia=[1, 0, 0, 1, 0, 1]),
        ComponentState(name="pcb", link_name="pcb", world=_eye(),
                       sw_mass=0.2, sw_com=[0, 0, 0],
                       sw_inertia=[1, 0, 0, 1, 0, 1]),
        ComponentState(name="arm", link_name="arm", world=_eye(),
                       sw_mass=0.5, sw_com=[0, 0, 0],
                       sw_inertia=[1, 0, 0, 1, 0, 1]),
    ]
    # config wires the tree explicitly so joint types are deterministic:
    # pcb is fixed to base (mass-only OK), arm is revolute (mass-only invalid)
    config = {
        "base": "base",
        "joints": [
            {"parent": "base", "child": "pcb", "type": "fixed"},
            {"parent": "base", "child": "arm", "type": "revolute",
             "axis_dir": [0, 0, 1]},
        ],
        "mass_only": ["pcb", "arm"],
    }
    model = build_model(_graph(comps), config=config)
    by = {c.link_name: c for c in model.components}
    assert by["pcb"].mass_only is True          # fixed child -> kept
    assert by["arm"].mass_only is False         # revolute -> guard cleared it


def test_build_model_mass_only_unknown_name_stops():
    import pytest

    from sw2robot.exporter.jointcfg import ConfigError
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import ComponentState
    comps = [ComponentState(name="base", link_name="base", world=_eye(),
                            fixed=True, sw_mass=1.0, sw_com=[0, 0, 0],
                            sw_inertia=[1, 0, 0, 1, 0, 1])]
    with pytest.raises(ConfigError, match="mass_only: 'nope' names no link"):
        build_model(_graph(comps), config={"mass_only": ["nope"]})


# --------------------------------------------------------------- sidecar

def test_read_mass_only_sidecar_roundtrip(tmp_path):
    from sw2robot.exporter.ros_export import _read_mass_only
    assert _read_mass_only(str(tmp_path)) == set()      # no sidecar -> empty
    (tmp_path / "mass_only.yaml").write_text(yaml.safe_dump(["pcb", "wiring"]))
    assert _read_mass_only(str(tmp_path)) == {"pcb", "wiring"}


# --------------------------------------------------------------- editor wiring

def _update_list(txt, key, **kw):
    """``(text, members)`` after the editor's list edit (``mass_only:`` /
    ``exclude:`` / ``frame_only:`` ...) of joints.yaml text."""
    from sw2robot.editor.webserver import _parse_doc
    doc = _parse_doc(txt)
    members = doc.update_list(key, **kw)
    return doc.text, members


def test_mass_only_list_adds_and_removes():
    """The CAD set_types / set_mass_only edit toggles names in the joints.yaml
    mass_only list."""
    txt = "base: x\njoints:\n  - parent: a\n    child: pcb\n    type: fixed\n"
    added, members = _update_list(txt, "mass_only", add=["pcb"])
    assert added == txt + "mass_only: [pcb]\n" and members == ["pcb"]
    # selecting a real type later removes it again (empty list -> key dropped)
    cleared, members = _update_list(added, "mass_only", remove=["pcb"])
    assert cleared == txt and members == []
    # a remove that matches nothing is a no-op
    assert _update_list(txt, "mass_only", remove=["absent"]) == (txt, [])


def test_list_append_vs_prepend_and_clear():
    """mass_only: is created at the end of the file, exclude: at the top; a
    clear removes the list and reports no members."""
    txt = "base: x\njoints:\n  - parent: a\n    child: pcb\n    type: fixed\n"
    out, members = _update_list(txt, "mass_only", add=["pcb"])
    assert out.endswith("mass_only: [pcb]\n") and members == ["pcb"]
    out, members = _update_list(txt, "exclude", add=["bolt"],
                                remove=["bolt"], at="start")
    assert out == "exclude: [bolt]\n" + txt and members == ["bolt"]
    out2, members2 = _update_list(out, "exclude", clear=True)
    assert out2 == txt and members2 == []


def test_list_indented_items():
    """A hand-written ``key:\\n  - x`` list is edited as a list: removing its
    last item drops the whole key instead of leaving ``  - x`` to fold into
    the previous key, and an added item copies the indentation."""
    txt = "base: plate-1\nno_expand:\n  - servo-1\n"
    out, members = _update_list(txt, "no_expand", remove=["servo-1"])
    assert out == "base: plate-1\n" and members == []

    joints = "joints:\n  - parent: a\n    child: b\n    type: fixed\n"
    out, _ = _update_list(joints + "frame_only:\n  - cam\n", "frame_only",
                          remove=["cam"])
    assert out == joints

    txt = "base: x\nframe_only:\n  - dummy_axis\n" + joints
    out, members = _update_list(txt, "frame_only", add=["cam"])
    assert out == ("base: x\nframe_only:\n  - dummy_axis\n  - cam\n" + joints)
    assert members == ["dummy_axis", "cam"]
    out, members = _update_list(out, "frame_only", remove=["dummy_axis"])
    assert out == "base: x\nframe_only:\n  - cam\n" + joints
    assert members == ["cam"]


def test_list_flow_style():
    """``key: [a]`` (the style the joints.yaml template comment shows) is
    edited in place: no second ``key:`` (which YAML would read instead,
    dropping ``a``), and a remove really removes."""
    tail = "joints:\n  - parent: a\n    child: b\n    type: fixed\n"
    txt = "base: x\nframe_only: [dummy_axis]\n" + tail
    out, members = _update_list(txt, "frame_only", add=["cam"])
    assert out == "base: x\nframe_only: [dummy_axis, cam]\n" + tail
    assert members == ["dummy_axis", "cam"]
    out, members = _update_list(out, "frame_only", remove=["dummy_axis"])
    assert out == "base: x\nframe_only: [cam]\n" + tail and members == ["cam"]
    out, members = _update_list(out, "frame_only", remove=["cam"])
    assert out == "base: x\n" + tail and members == []
    # nothing to change -> text untouched; an empty flow list takes an add
    assert _update_list(txt, "frame_only", remove=["zz"]) == (
        txt, ["dummy_axis"])
    out, members = _update_list("exclude: []\nbase: x\n", "exclude",
                                add=["bolt"], at="start")
    assert out == "exclude: [bolt]\nbase: x\n" and members == ["bolt"]
    out, members = _update_list(out, "exclude", clear=True)
    assert out == "base: x\n" and members == []


def test_list_keeps_quoted_strings_in_a_flow_list():
    """Rewriting a flow list must not turn quoted names into booleans or
    numbers (``'on'`` -> True, ``'01'`` -> 1) on the next load."""
    out, members = _update_list("frame_only: ['on', '01']\n", "frame_only",
                                add=["cam"])
    assert yaml.safe_load(out)["frame_only"] == ["on", "01", "cam"]
    assert members == ["on", "01", "cam"]
    out, _ = _update_list("frame_only: [a, b]\n", "frame_only", add=["cam"])
    assert out == "frame_only: [a, b, cam]\n"     # plain names stay plain


def test_list_last_item_without_newline():
    """A file that ends on a list item with no trailing newline: the item is
    still part of the list, so an add or remove does not corrupt it."""
    for txt in ("frame_only:\n  - shin_1", "frame_only:\n- shin_1"):
        out, members = _update_list(txt, "frame_only", add=["shin_2"])
        assert yaml.safe_load(out)["frame_only"] == ["shin_1", "shin_2"]
        assert members == ["shin_1", "shin_2"]
        out, members = _update_list(txt, "frame_only", remove=["shin_1"])
        assert yaml.safe_load(out) is None and members == []


def test_um_set_types_maps_mass_only_to_fixed_plus_flag(tmp_path):
    """URDF-mode: a 'mass_only' type change sets the joint fixed AND flags the
    child link mass-only; switching to a real type clears the flag."""
    import sw2robot.editor.core as core
    from sw2robot.editor.webserver import _um, _um_set_types
    urdf = ('<robot name="r"><link name="a"/><link name="b"/>'
            '<joint name="j" type="revolute"><parent link="a"/><child link="b"/>'
            '<axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" '
            'velocity="1"/></joint></robot>')
    p = tmp_path / "urdf" / "r.urdf"
    p.parent.mkdir(parents=True)
    p.write_text(urdf, encoding="utf-8")
    st = core.load_module(str(p))
    _um["state"] = st

    _um_set_types(st, [{"child": "b", "type": "mass_only"}])
    assert st.edits["j"].jtype == "fixed"
    assert st.link_edits["b"].mass_only is True

    _um_set_types(st, [{"child": "b", "type": "revolute"}])
    assert st.edits["j"].jtype == "revolute"
    assert st.link_edits["b"].mass_only is False


def test_build_writes_mass_only_sidecar_for_export(tmp_path):
    """End-to-end through build(): the working URDF keeps the stripped link, and
    a mass_only.yaml sidecar lists its final name so the detached ROS export can
    fold it.  A build with no mass-only links leaves no stale sidecar behind."""
    from sw2robot.exporter.export import build
    from sw2robot.exporter.ros_export import _read_mass_only
    from sw2robot.exporter.state import ComponentState, GraphState

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    graph = GraphState(
        robot_name="demo", source_assembly="x.SLDASM",
        components=[
            ComponentState(name="base", link_name="base", world=_eye(),
                           fixed=True, sw_mass=1.0, sw_com=[0, 0, 0],
                           sw_inertia=[1, 0, 0, 1, 0, 1]),
            ComponentState(name="pcb", link_name="pcb", world=_eye(),
                           sw_mass=0.2, sw_com=[0, 0, 0],
                           sw_inertia=[1, 0, 0, 1, 0, 1]),
        ])
    graph.save(str(pkg / "graph.json"))

    cfg = pkg / "demo.joints.yaml"
    cfg.write_text(yaml.safe_dump({
        "base": "base",
        "joints": [{"parent": "base", "child": "pcb", "type": "fixed"}],
        "mass_only": ["pcb"],
    }))
    build(str(pkg), config_path=str(cfg))

    side = pkg / "mass_only.yaml"
    assert side.exists()
    assert _read_mass_only(str(pkg)) == {"pcb"}

    # the working URDF keeps the link (selectable) but with no geometry
    root = ET.parse(pkg / "urdf" / "demo.urdf").getroot()
    pcb = next(ln for ln in root.findall("link") if ln.get("name") == "pcb")
    assert pcb.find("visual") is None and pcb.find("inertial") is not None

    # a rebuild with the flag removed clears the sidecar (no stale state)
    cfg.write_text(yaml.safe_dump({
        "base": "base",
        "joints": [{"parent": "base", "child": "pcb", "type": "fixed"}],
    }))
    build(str(pkg), config_path=str(cfg))
    assert not side.exists()
