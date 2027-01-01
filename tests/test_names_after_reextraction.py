"""A name in joints.yaml keeps meaning the same part after the CAD is
extracted again.

* An ``exclude:`` entry written as an instance name (``screw_1``) never
  takes a part whose number merely begins with it (``screw-10``), also once
  the CAD no longer has ``screw-1``; such an entry is reported.
* A part the CAD moved into a new sub-assembly (``thigh-1`` become
  ``leg-1/thigh-1``) is found by the ``joints:`` rows and by every per-link
  and per-joint section alike (:meth:`NameIndex.moved_parts`); where two
  parts fit, no per-link section guesses one.
* A name that is the full name of an instance the CAD still has, left out
  of this build (hidden, excluded, suppressed in the saved configuration
  being built), means that instance: it is not read as a part moved into a
  sub-assembly (:func:`cad_instance_names`).
"""
import contextlib
import io

import numpy as np
import pytest

from sw2robot.exporter import report, snapshots
from sw2robot.exporter.linkref import LinkIndex, component_index
from sw2robot.exporter.name_index import (
    ExcludeList,
    NameIndex,
    cad_instance_names,
    contains_name,
)
from sw2robot.exporter.pipeline import normal_output
from sw2robot.exporter.state import ComponentState, GraphState, SubGraph


def _at(x=0.0):
    m = np.eye(4)
    m[0, 3] = x
    return [float(v) for v in m.ravel()]


def _part(name, x=0.0, **kw):
    return ComponentState(
        name=name, link_name=name.replace("-", "_"), part_path="p.SLDPRT",
        world=_at(x), sw_mass=0.1, sw_com=[0, 0, 0],
        sw_inertia=[1e-4, 0, 0, 1e-4, 0, 1e-4], **kw)


def _build(graph, cfg):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), report.collecting() as notes:
        built = normal_output(graph, cfg)
    return built.model, out.getvalue(), notes


# -- exclude: ---------------------------------------------------------------

def _screws(numbers):
    return GraphState(
        robot_name="r", source_assembly="r.SLDASM",
        components=[_part("base-1", fixed=True), _part("plate-1", 0.1),
                    *[_part(f"screw-{n}", 0.01 * n) for n in numbers]],
        ground=["base-1"], base="base-1")


def test_an_instance_entry_never_matches_inside_a_longer_number():
    assert contains_name("screw_1", "leg_1__screw_1")
    assert not contains_name("screw_1", "screw_10")
    assert contains_name("screw", "screw_10")
    # full names of a CAD that no longer has screw-1
    exclude = ExcludeList.of(["screw_1"], {"screw-10", "screw_10"})
    assert not exclude.names("screw-10", "screw_10")


def test_exclude_of_a_removed_instance_takes_no_other_copy():
    # the entry the editor's Delete wrote while screw-1 was there
    model, _out, _notes = _build(_screws([1, 2, 10, 11]),
                                 {"exclude": ["screw_1"]})
    left = {c.name for c in model.components}
    assert "screw-1" not in left
    assert {"screw-2", "screw-10", "screw-11"} <= left
    # the CAD drops screw-1: the same entry now names nothing
    model, _out, notes = _build(_screws([2, 10, 11]),
                                {"exclude": ["screw_1"]})
    left = {c.name for c in model.components}
    assert {"screw-2", "screw-10", "screw-11"} <= left
    assert any("exclude: entry 'screw_1' names no part" in str(n)
               for n in notes), notes


def test_a_substring_exclude_entry_works_as_before():
    model, _out, _notes = _build(_screws([2, 10, 11]),
                                 {"exclude": ["screw"]})
    assert not [c for c in model.components if "screw" in c.name]


# -- a part moved into a sub-assembly ---------------------------------------

def _legs(*legs):
    comps = [_part("base-1", fixed=True)]
    deep = {}
    for leg in legs:
        comps.append(ComponentState(
            name=leg, link_name=leg.replace("-", "_"),
            part_path="leg.SLDASM", is_subassembly=True, world=_at(),
            sw_mass=0.2, sw_com=[0, 0, 0],
            sw_inertia=[1e-4, 0, 0, 1e-4, 0, 1e-4]))
        deep.update({leg: _at(), f"{leg}/thigh-1": _at(0.1),
                     f"{leg}/shin-1": _at(0.2)})
    return GraphState(
        robot_name="r", source_assembly="r.SLDASM", components=comps,
        subassemblies={"leg.SLDASM": SubGraph(components=[
            _part("thigh-1", 0.1), _part("shin-1", 0.2)])},
        ground=["base-1"], base="base-1", deep_worlds=deep)


def _flat():
    return GraphState(
        robot_name="r", source_assembly="r.SLDASM",
        components=[_part("base-1", fixed=True), _part("thigh-1", 0.1),
                    _part("shin-1", 0.2)],
        ground=["base-1"], base="base-1")


def _config(**extra):
    row = {"type": "revolute", "axis_dir": [0, 0, 1],
           "lower": -1, "upper": 1}
    return {"base": "base_1",
            "joints": [{"parent": "base_1", "child": "thigh_1", **row},
                       {"parent": "thigh_1", "child": "shin_1", **row}],
            "masses": {"thigh_1": 0.5}, "colors": {"shin_1": "#ff0000"},
            "link_names": {"thigh_1": "thigh"},
            "joint_names": {"base_1__thigh_1": "hip"}, **extra}


def _settings(model):
    thigh = next(c for c in model.components
                 if c.link_name.endswith("thigh_1"))
    hip = next(j for j in model.joints if j.child == thigh.link_name)
    return (thigh.mass_target, model.joint_names.get(hip.name),
            component_index(model.components).match("shin_1").key)


def test_settings_follow_a_part_into_a_new_sub_assembly(tmp_path):
    flat, _out, _notes = _build(_flat(), _config())
    assert _settings(flat) == (0.5, "hip", "shin_1")
    model, out, _notes = _build(_legs("leg-1"), _config(expand=["leg"]))
    assert _settings(model) == (0.5, "hip", "leg_1__shin_1")
    assert "leaves it out" not in out
    assert {j.child for j in model.joints} >= {"leg_1__thigh_1",
                                               "leg_1__shin_1"}
    with contextlib.redirect_stdout(io.StringIO()):
        built = normal_output(_legs("leg-1"), _config(expand=["leg"]),
                              urdf_path=str(tmp_path / "r.urdf"))
    assert '<link name="thigh">' in built.urdf
    assert '<joint name="hip"' in built.urdf


def _index_of_the_export(graph, tmp_path, cfg):
    """The link index an export makes from the URDF and the graph beside it
    (it has no model), which ``colors:`` and ``materials:`` are read with."""
    urdf = tmp_path / "r.urdf"
    with contextlib.redirect_stdout(io.StringIO()):
        urdf.write_text(normal_output(graph, cfg, urdf_path=str(urdf)).urdf,
                        encoding="utf-8")
    graph.save(tmp_path / "graph.json")
    return LinkIndex.from_urdf_file(str(urdf), str(tmp_path / "graph.json"))


def test_the_export_finds_the_moved_part_too(tmp_path):
    cfg = {"base": "base_1", "expand": ["leg"]}
    index = _index_of_the_export(_legs("leg-1"), tmp_path, cfg)
    assert index.match("shin_1").key == "leg_1__shin_1"
    two = _index_of_the_export(_legs("leg-1", "leg-2"), tmp_path, cfg)
    assert two.match("shin_1").how == "ambiguous"
    hidden = _index_of_the_export(_hidden_without_a_record(), tmp_path, cfg)
    assert hidden.match("thigh_1").key is None
    assert hidden.match("shin_1").key == "leg_1__shin_1"


def test_no_section_guesses_between_two_parts_that_fit():
    graph = _legs("leg-1", "leg-2")
    cfg = _config(expand=["leg"], joints=[], joint_names={})
    model, out, _notes = _build(graph, cfg)
    assert all(c.mass_target is None for c in model.components)
    line = next(ln for ln in out.splitlines() if "masses:" in ln)
    assert "leg-1/thigh-1" in line and "leg-2/thigh-1" in line
    assert "applied to none" in line


# -- a full instance name the CAD still has ----------------------------------
#
# The CAD has a top-level thigh-1 this build leaves out (hidden, excluded,
# suppressed in the saved configuration being built) and a sub-assembly
# leg-1 holding a part of the same short name.  thigh_1 is the full name of
# the top-level instance: its settings are left out, never given to
# leg-1/thigh-1.

NAMES = ("Default", "No thigh")


def _legs_beside_thigh(hidden=False):
    graph = _legs("leg-1")
    graph.components.append(_part("thigh-1", 0.5))
    if hidden:
        graph.hidden = ["thigh-1"]
    return graph


def _hidden_without_a_record():
    graph = _legs("leg-1")
    graph.hidden = ["thigh-1"]
    return graph


def _saved_without_thigh(tmp_path):
    """A package whose ``Default`` holds the top-level thigh-1 and whose
    ``No thigh`` suppresses it; the graph of ``No thigh``."""
    pkg = tmp_path / "pkg"
    paths = {name: f"{snapshots.STORE}/{i}" for i, name in enumerate(NAMES)}
    for name, graph in (("Default", _legs_beside_thigh()),
                        ("No thigh", _legs("leg-1"))):
        graph.configuration, graph.configurations = name, list(NAMES)
        folder = pkg / paths[name]
        (folder / "meshes").mkdir(parents=True)
        graph.save(folder / "graph.json")
    index = {"active": "Default", "snapshots": paths}
    snapshots.write(pkg, index)
    snapshots.activate(pkg, index)
    return GraphState.load(snapshots.snapshot_dir(
        pkg, snapshots.read(pkg), "No thigh") / snapshots.GRAPH_FILE)


def _left_out_case(case, tmp_path):
    if case == "hidden":
        return _legs_beside_thigh(hidden=True), {}
    if case == "hidden, no record":
        return _hidden_without_a_record(), {}
    if case == "excluded":
        return _legs_beside_thigh(), {"exclude": ["thigh_1"]}
    return _saved_without_thigh(tmp_path), {}


CASES = ("hidden", "hidden, no record", "excluded", "saved configuration")


@pytest.mark.parametrize("case", CASES)
def test_settings_of_a_left_out_instance_go_to_no_other_part(case,
                                                             tmp_path):
    graph, extra = _left_out_case(case, tmp_path)
    cfg = {"base": "base_1", "expand": ["leg"],
           "masses": {"thigh_1": 0.5}, "colors": {"thigh_1": "#ff0000"},
           "link_names": {"thigh_1": "thigh"},
           "joint_names": {"base_1__thigh_1": "hip"}, **extra}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        built = normal_output(graph, cfg, urdf_path=str(tmp_path / "r.urdf"))
    model = built.model
    nested = next(c for c in model.components
                  if c.name == "leg-1/thigh-1")
    assert "thigh-1" not in {c.name for c in model.components}
    assert nested.mass_target is None
    assert '<link name="thigh">' not in built.urdf
    assert all(model.joint_names.get(j.name) != "hip" for j in model.joints)
    assert '<joint name="hip"' not in built.urdf
    lines = [ln for ln in out.getvalue().splitlines()
             if ln.lstrip().startswith("masses:")]
    assert lines and all("is not in this model" in ln for ln in lines), lines
    assert "leg_1__thigh_1" not in " ".join(lines)


@pytest.mark.parametrize("case", CASES)
def test_rows_and_pair_ends_read_a_left_out_instance_as_before(case,
                                                               tmp_path):
    graph, extra = _left_out_case(case, tmp_path)
    comps = [c for c in graph.components if c.name != "thigh-1"]
    comps += [_part(f"leg-1/{n}") for n in ("thigh-1", "shin-1")]
    comps[-2].link_name, comps[-1].link_name = ("leg_1__thigh_1",
                                                "leg_1__shin_1")
    index = NameIndex(comps, cad_instances=cad_instance_names(graph))
    assert index.moved_parts("thigh_1") == []
    # a pair end takes no part of another name, as before the moved-part
    # rule existed; a row end keeps its substring rule
    assert index.pair_end("thigh_1") is None
    assert index.match_part("thigh_1") == "leg-1/thigh-1"
    # a name the CAD has no instance of is still the moved part
    assert [c.name for c in index.moved_parts("shin_1")] == ["leg-1/shin-1"]
    assert index.pair_end("shin_1") == "leg-1/shin-1"


def test_the_saved_configurations_instances_are_instances(tmp_path):
    graph = _saved_without_thigh(tmp_path)
    assert "thigh-1" not in {c.name for c in graph.components}
    assert {"thigh-1", "thigh_1", "leg-1/thigh-1",
            "leg_1__thigh_1"} <= cad_instance_names(graph)


def test_a_hidden_instance_is_known_by_its_link_name_too():
    graph = _legs("leg-1")
    graph.hidden = ["thigh-1", "arm-1/hand-2"]
    assert {"thigh-1", "thigh_1", "arm-1/hand-2",
            "arm_1__hand_2"} <= cad_instance_names(graph)


def test_the_moved_part_rule_has_one_home():
    # every section finds a moved part through NameIndex.moved_parts, which
    # knows the CAD's full instance names; a second copy of the rule would
    # not
    import pathlib

    import sw2robot

    root = pathlib.Path(sw2robot.__file__).parent
    users = sorted(
        p.relative_to(root).as_posix() for p in root.rglob("*.py")
        if "last_segment_names(" in p.read_text(encoding="utf-8")
        or ".moved_parts(" in p.read_text(encoding="utf-8"))
    assert users == ["exporter/linkref.py", "exporter/name_index.py"]
