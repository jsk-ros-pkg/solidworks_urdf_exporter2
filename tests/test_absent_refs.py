"""One rule for a joints.yaml reference to a part the build being made
lacks: :meth:`LinkIndex.presence` answers present / left out / unknown, the
row is skipped with one line in one form when the part is left out, and
whether a name the CAD has nowhere stops the build is
:data:`~sw2robot.exporter.linkref.ABSENT_POLICY`'s value, not each
reader's."""

import numpy as np
import pytest

from sw2robot.exporter.jointcfg import TOP_LEVEL_KEYS, ConfigError
from sw2robot.exporter.linkref import ABSENT_POLICY, component_index
from sw2robot.exporter.model import Component, to_graph_state
from sw2robot.exporter.name_index import cad_part_names
from sw2robot.exporter.pipeline import normal_output


def _component(name, link_name, *, fixed=False):
    return Component(
        name=name, link_name=link_name, part_path=None, is_subassembly=False,
        world=np.eye(4), fixed=fixed, dof=0, mesh_file=None,
        sw_mass=1.0, sw_com=[0, 0, 0], sw_inertia=[1, 0, 0, 1, 0, 1],
    )


def _parts():
    return [_component("Base-1", "base", fixed=True),
             _component("Arm-1", "arm"),
             _component("Plate-1", "plate")]


def _graph():
    return to_graph_state(_parts(), {}, ["Base-1"], "demo", "demo.SLDASM")


def _base_config():
    return {"base": "base",
            "joints": [{"parent": "base", "child": "arm", "type": "fixed"}]}


# Every section whose references name a link, and the entry that names
# one; ``{}`` stands for the name.  Measured by building below.
LINK_ROWS = {
    "ports": lambda r: [{"name": "tip", "parent": r}],
    "gazebo_sensors": lambda r: [{"name": "touch", "type": "contact",
                                  "link": r}],
    "joints": lambda r: [{"parent": "arm", "child": r, "type": "fixed"}],
    "colors": lambda r: {r: "#ff0000"},
    "densities": lambda r: {r: 1000.0},
    "masses": lambda r: {r: 0.5},
    "mass_only": lambda r: [r],
    "frame_only": lambda r: [r],
}

#: The sections the build above does not reach with a link reference, and
#: why: each key of ABSENT_POLICY is in exactly one of LINK_ROWS and this.
NOT_BUILT_HERE = {
    key for key, policy in ABSENT_POLICY.items() if key not in LINK_ROWS}


def _config(section, ref):
    cfg = _base_config()
    row = LINK_ROWS[section](ref)
    if section == "joints":
        cfg["joints"] = cfg["joints"] + row
    else:
        cfg[section] = row
    return cfg


def test_every_joints_yaml_section_has_an_absence_policy():
    assert set(ABSENT_POLICY) == set(TOP_LEVEL_KEYS)
    assert set(LINK_ROWS) | NOT_BUILT_HERE == set(ABSENT_POLICY)
    for section in LINK_ROWS:
        assert ABSENT_POLICY[section].names in ("link", "part")


@pytest.mark.parametrize("how", ["exclude_section", "exclude_arg"])
@pytest.mark.parametrize("section", sorted(LINK_ROWS))
def test_a_row_on_a_left_out_part_is_skipped_once_in_one_form(
        section, how, capsys):
    cfg = _config(section, "plate")
    kwargs = {}
    if how == "exclude_section":
        cfg["exclude"] = ["Plate-1"]
    else:
        kwargs["exclude"] = ["Plate-1"]
    out = normal_output(_graph(), cfg, **kwargs)
    assert "plate" not in {c.link_name for c in out.model.components}
    lines = [ln for ln in capsys.readouterr().out.splitlines()
             if ln.lstrip().startswith(f"{section}:")
             and "is not in this model;" in ln]
    assert len(lines) == 1, lines
    assert "skipped" in lines[0]


@pytest.mark.parametrize("section", sorted(LINK_ROWS))
def test_a_misspelt_name_follows_the_policy_table(section, capsys):
    cfg = _config(section, "wheel_9")
    if ABSENT_POLICY[section].unknown_stops:
        with pytest.raises((ConfigError, ValueError),
                           match="names no link"):
            normal_output(_graph(), cfg)
    else:
        normal_output(_graph(), cfg)
        assert "names no link and no part" in capsys.readouterr().out


def test_presence_answers_present_left_out_and_unknown():
    graph = _graph()
    built = [c for c in _parts() if c.link_name != "plate"]
    index = component_index(built, excluded=["Plate-1", "plate"],
                            cad_names=cad_part_names(graph))
    assert index.presence("arm").state == "present"
    assert index.presence("Plate-1").state == "left_out"
    assert index.presence("plate").why == "exclude:"
    assert index.presence("wheel_9").state == "unknown"
    # a part the CAD has that this index was not told is excluded (a
    # saved configuration or a variant left it out) is left out too
    index = component_index(built, cad_names=cad_part_names(graph))
    assert index.presence("plate").state == "left_out"


# Every section of ABSENT_POLICY whose references name a link, and a row
# naming ``r`` -- for the build through the command line below.
CLI_LINK_ROWS = {
    "link_names": lambda r: {r: "big_" + r},
    "mirror_limbs": lambda r: [{"root": r, "plane": "xz", "prefix": "m_"}],
    "ports": LINK_ROWS["ports"],
    "colors": LINK_ROWS["colors"],
    "materials": lambda r: {r: {"metallic": 0.5}},
    "densities": LINK_ROWS["densities"],
    "masses": LINK_ROWS["masses"],
    "inertial": lambda r: {r: {"mass": 0.5}},
    "mass_only": LINK_ROWS["mass_only"],
    "frame_only": LINK_ROWS["frame_only"],
    "mass_reviewed": lambda r: [r],
    "collision": lambda r: {r: {"mode": "mesh"}},
    "gazebo_sensors": LINK_ROWS["gazebo_sensors"],
}


def test_every_link_section_has_a_row_in_the_cli_test():
    assert set(CLI_LINK_ROWS) == {
        key for key, policy in ABSENT_POLICY.items() if policy.names == "link"}


def _cli_build(tmp_path, cfg, *args):
    import subprocess
    import sys

    import yaml

    pkg = tmp_path / "demo"
    pkg.mkdir()
    _graph().save(str(pkg / "graph.json"))
    config = pkg / "demo.joints.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8", newline="\n")
    run = subprocess.run(
        [sys.executable, "-m", "sw2robot.exporter.build", str(pkg),
         "--config", str(config), "--ros2", *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert run.returncode == 0, run.stdout + run.stderr
    return (pkg / "urdf" / "demo.urdf").read_text(encoding="utf-8"), \
        (run.stdout + run.stderr).splitlines()


@pytest.mark.parametrize("how", ["exclude_section", "exclude_arg"])
def test_a_full_build_says_each_left_out_row_once(tmp_path, how):
    """Through the command line (every pass of the build and the exports):
    one line per row naming a left-out part, with the section, the name
    and why -- and no other line naming it."""
    cfg = _base_config()
    for section, row in CLI_LINK_ROWS.items():
        cfg[section] = row("plate")
    args = ()
    if how == "exclude_section":
        cfg["exclude"] = ["Plate-1"]
    else:
        args = ("--exclude", "Plate-1")
    urdf, out = _cli_build(tmp_path, cfg, *args)
    assert "plate" not in urdf
    said = [ln for ln in out if "plate" in ln]
    for section in CLI_LINK_ROWS:
        lines = [ln for ln in said if ln.lstrip().startswith(f"{section}:")]
        assert len(lines) == 1, (section, said)
        assert "'plate'" in lines[0], lines
        assert "is not in this model;" in lines[0], lines
        assert lines[0].endswith("(exclude:)"), lines
    assert len(said) == len(CLI_LINK_ROWS), said


def test_a_part_the_build_drops_is_said_as_left_out_not_unknown(capsys):
    """A part the CAD has but this build drops for another reason than
    ``exclude:`` (here: hidden in the assembly) is left out, not misspelt,
    in the first pass that meets it as in the last."""
    cfg = _base_config()
    sections = ("colors", "masses", "mass_only", "mass_reviewed",
                "link_names")
    for section in sections:
        cfg[section] = CLI_LINK_ROWS[section]("plate")
    graph = _graph()
    graph.hidden = ["Plate-1"]
    out = normal_output(graph, cfg)
    assert "plate" not in {c.link_name for c in out.model.components}
    said = [ln for ln in capsys.readouterr().out.splitlines()
            if "plate" in ln]
    for section in sections:
        lines = [ln for ln in said if ln.lstrip().startswith(f"{section}:")]
        assert len(lines) == 1, (section, said)
        assert "is not in this model; setting skipped" in lines[0], lines


def test_a_misspelt_name_is_said_once_per_build(tmp_path):
    cfg = _base_config()
    cfg["link_names"] = {"wheel_9": "w"}
    cfg["mass_reviewed"] = ["wheel_9"]
    _urdf, out = _cli_build(tmp_path, cfg)
    said = [ln for ln in out if "wheel_9" in ln]
    assert len(said) == 2, said
    assert all("names no link and no part" in ln for ln in said), said


def _copies():
    """``base`` and two copies of ``plate`` sharing the first one's mesh."""
    parts = [_component("Base-1", "base", fixed=True),
             _component("Plate-1", "plate_1"),
             _component("Plate-2", "plate_2")]
    for c in parts[1:]:
        c.mesh_file = "meshes/plate_1.stl"
    return parts


@pytest.mark.parametrize("how", ["hidden", "exclude_section"])
@pytest.mark.parametrize("ref", ["plate_1", "Plate-1"])
def test_a_left_out_copy_reaches_no_other_copy_through_its_mesh(
        how, ref, capsys):
    """A setting of a copy this build leaves out -- hidden in the assembly
    as well as excluded -- is skipped, not put on the copy that shares its
    mesh."""
    graph = to_graph_state(_copies(), {}, ["Base-1"], "demo", "demo.SLDASM")
    cfg = {"base": "base",
           "joints": [{"parent": "base", "child": "plate_2",
                       "type": "fixed"}],
           "densities": {ref: 1234.0}}
    if how == "hidden":
        graph.hidden = ["Plate-1"]
    else:
        cfg["exclude"] = ["Plate-1"]
    out = normal_output(graph, cfg)
    comps = {c.link_name: c for c in out.model.components}
    assert "plate_1" not in comps
    assert comps["plate_2"].density != 1234.0
    said = [ln for ln in capsys.readouterr().out.splitlines()
            if ln.lstrip().startswith("densities:")]
    assert len(said) == 1, said
    assert "is not in this model; setting skipped" in said[0]


# Every section whose entries are name patterns rather than one link, and
# its entry; measured by building as LINK_ROWS are.
PATTERN_ROWS = ("fastener", "not_fastener", "expand", "no_expand")


@pytest.mark.parametrize("how", ["exclude_section", "exclude_arg", "hidden"])
@pytest.mark.parametrize("section", PATTERN_ROWS)
def test_a_pattern_naming_only_a_left_out_part_is_said_once(
        section, how, capsys):
    cfg = _base_config()
    cfg[section] = ["Plate-1"]
    graph = _graph()
    kwargs = {}
    if how == "exclude_section":
        cfg["exclude"] = ["Plate-1"]
    elif how == "exclude_arg":
        kwargs["exclude"] = ["Plate-1"]
    else:
        graph.hidden = ["Plate-1"]
    out = normal_output(graph, cfg, **kwargs)
    assert "plate" not in {c.link_name for c in out.model.components}
    said = [ln for ln in capsys.readouterr().out.splitlines()
            if "Plate-1" in ln]
    assert len(said) == 1, said
    assert said[0].lstrip().startswith(f"{section}: 'Plate-1' is not in "
                                       "this model; skipped"), said
    assert said[0].endswith("(exclude:)") == how.startswith("exclude")


@pytest.mark.parametrize("section", PATTERN_ROWS)
def test_a_pattern_naming_nothing_follows_the_policy_table(section, capsys):
    cfg = _base_config()
    cfg[section] = ["Wheel-9"]
    if ABSENT_POLICY[section].unknown_stops:
        with pytest.raises((ConfigError, ValueError), match="names no link"):
            normal_output(_graph(), cfg)
        return
    normal_output(_graph(), cfg)
    said = [ln for ln in capsys.readouterr().out.splitlines()
            if "Wheel-9" in ln]
    assert len(said) == 1, said
    assert "names no link and no part" in said[0]


@pytest.mark.parametrize("section", PATTERN_ROWS)
def test_a_pattern_naming_a_built_part_says_nothing(section, capsys):
    cfg = _base_config()
    cfg[section] = ["Arm-1"]
    normal_output(_graph(), cfg)
    assert not [ln for ln in capsys.readouterr().out.splitlines()
                if "Arm-1" in ln and f"{section}:" in ln]


def test_every_section_naming_parts_is_built_by_a_test():
    """A new section of joints.yaml that names links, parts or
    sub-assemblies needs a row in LINK_ROWS / CLI_LINK_ROWS or in
    PATTERN_ROWS, or a reason it is built elsewhere."""
    elsewhere = {
        # a part the tree is built from, or a joint, or a variant's own
        # rules (variant.py): built by the tests of those readers
        "base", "joint_names", "joint_reviewed", "variants", "exclude",
        "axis_joints", "force_fixed", "actuators", "not_actuator",
        "subassembly_modes", "subassembly_parent_overrides",
        "subassembly_origin_links", "subassembly_frame_sources",
        "subassembly_frame_names", "subassembly_driver_joints",
        "collapsed_driver_joints", "collapsed_joint_axis_sources",
        "collapsed_joint_axis_names", "subassembly_cycle_break_joints"}
    naming = {key for key, policy in ABSENT_POLICY.items() if policy.names}
    built = set(LINK_ROWS) | set(CLI_LINK_ROWS) | set(PATTERN_ROWS)
    assert naming == built | elsewhere
    assert not built & elsewhere


@pytest.mark.parametrize("how", ["exclude", "hidden", "misspelt"])
def test_the_base_row_follows_the_policy_table(how, capsys):
    """Whether a ``base:`` naming a left-out or a misspelt part stops the
    build is the table's value, as for every other section."""
    from sw2robot.exporter.linkref import left_out_stops, unknown_stops

    cfg = _base_config()
    graph = _graph()
    cfg["base"] = "wheel_9" if how == "misspelt" else "plate"
    if how == "exclude":
        cfg["exclude"] = ["Plate-1"]
    elif how == "hidden":
        graph.hidden = ["Plate-1"]
    stops = (unknown_stops("base") if how == "misspelt"
             else left_out_stops("base"))
    if stops:
        with pytest.raises(ConfigError, match="base"):
            normal_output(graph, cfg)
    else:
        normal_output(graph, cfg)
        said = [ln for ln in capsys.readouterr().out.splitlines()
                if ln.lstrip().startswith("base:")]
        assert len(said) == 1, said


def test_only_the_base_stops_on_a_left_out_part():
    assert [section for section, policy in ABSENT_POLICY.items()
            if policy.left_out_stops] == ["base"]


@pytest.mark.parametrize("section", ["colors", "materials"])
@pytest.mark.parametrize("ref, said", [
    ("mirrored_plate", "names no link and no part"),   # a copy made no more
    ("wheel_9", "names no link and no part"),
    ("Plate-1", "is not in this model; setting skipped")])
def test_the_ros_export_says_an_absent_row_and_goes_on(
        tmp_path, section, ref, said, capsys):
    """The ROS export resolves the rows against the URDF and the components
    of graph.json, which are not the build's own."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter.linkref import LinkIndex, graph_components

    graph = _graph()
    graph.save(str(tmp_path / "graph.json"))
    comps = graph_components(str(tmp_path / "graph.json"))
    root = ET.Element("robot", name="r")
    for comp in comps:
        if comp.name != "Plate-1":
            ET.SubElement(root, "link", name=comp.link_name)
    index = LinkIndex.from_urdf(root, comps)
    assert index.resolve_map({ref: "x", "arm": "y"}, section) == {"arm": "y"}
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ref in ln]
    assert len(lines) == 1 and said in lines[0], lines
