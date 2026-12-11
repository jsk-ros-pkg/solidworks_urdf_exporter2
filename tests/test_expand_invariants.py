"""Expanding a sub-assembly must not change the robot (checked-in fixtures).

A sub-assembly instance built as its parts and the same instance kept whole
(``no_expand:`` in the joint config, or a build variant that collapses it)
are one physical robot: the same total mass and centre of mass, every part
in the same place, and a limit mate inside an expanded instance stopping
its moving part where the sub-assembly document puts the stops, whatever
pose a flexible instance has.  See ``expand_invariants`` for the checks and
their tolerances.

Both bugs this guards against dropped a property of the instance in the
robot when the instance was replaced by its parts: its overridden mass
(#503) and its flexible pose, which the limit mate's range must count from
(#504).

The graphs are the checked-in ``sts3215_quadruped.graph.json`` (eight
servos, two parts each, nested in other sub-assemblies) and the flexible
servo of #504 (``flexible_servo_limit.graph.json``), edited the way an
extract records each case.  Meshes are empty files: neither the joints nor
the SolidWorks masses depend on them.
"""
import copy
import json
from pathlib import Path

import expand_invariants as ei
import numpy as np
import pytest
from test_issue_steps_build import _servo_chain_graph

FIXTURES = Path(__file__).resolve().parent / "fixtures"
STS = FIXTURES / "sts3215_quadruped.graph.json"
STS_SERVO = r"C:\cad\STS3215.SLDASM"
FLEX = FIXTURES / "flexible_servo_limit.graph.json"
FLEX_SERVO = "servo.SLDASM"
FLEX_INSTANCE = "servo-1"
# a variant that keeps every top-level sub-assembly one link
ALL_WHOLE = "variants:\n  whole:\n    default: no_expand\n"


def _records(graph):
    """Every component record of a graph, nested ones included."""
    return graph["components"] + [
        c for s in graph["subassemblies"].values() for c in s["components"]]


def _sts(override=None):
    """The quadruped graph, optionally with each servo's mass overridden.

    Parameters
    ----------
    override : float, optional
        kg written on every ``STS3215.SLDASM`` record as SolidWorks' Override
        Mass Properties (``sw_mass`` with ``sw_mass_overridden``), as #503
        does.

    Returns
    -------
    dict
        The graph.
    """
    graph = json.loads(STS.read_text(encoding="utf-8"))
    if override is not None:
        for c in _records(graph):
            if (c["part_path"] or "").endswith("STS3215.SLDASM"):
                c["sw_mass"], c["sw_mass_overridden"] = override, True
    return graph


def _turned_z(degrees, z=0.03):
    """A 4x4 turned ``degrees`` about +Z at height ``z``, as 16 floats."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return [c, -s, 0.0, 0.0, s, c, 0.0, 0.0, 0.0, 0.0, 1.0, z,
            0.0, 0.0, 0.0, 1.0]


def _flex(horn_degrees=None, slide_mm=None, override=None):
    """The flexible servo of #504, posed and weighed as asked.

    The vendored graph was written by hand, not extracted: its servo has no
    mesh and its centre of mass is not its parts'.  The servo gets a mesh
    (so a whole servo's link shows where it is) and the centre of mass of
    its parts as posed in the robot, which is what the instance's mass
    properties are.

    Parameters
    ----------
    horn_degrees : float, optional
        The horn's turn in the robot (the fixture's is +30; 0 is the
        document's, so the instance is not flexible).
    slide_mm : tuple of float, optional
        ``(document, robot)`` heights of the horn in mm: the limit mate
        becomes #504's LimitDistance slide, stops at 10 and 110 mm.
    override : float, optional
        kg typed into the servo's Override Mass Properties.

    Returns
    -------
    dict
        The graph.
    """
    graph = json.loads(FLEX.read_text(encoding="utf-8"))
    sub = graph["subassemblies"][FLEX_SERVO]
    horn = next(c for c in sub["components"] if c["name"] == "horn-1")
    deep = graph["deep_worlds"]
    if horn_degrees is not None:
        deep[f"{FLEX_INSTANCE}/horn-1"] = _turned_z(horn_degrees)
    if slide_mm is not None:
        limit = sub["limit_joints"][0]
        limit["type"] = "prismatic"
        doc, robot = (v / 1000.0 for v in slide_mm)
        limit["lower"], limit["upper"] = 0.010 - doc, 0.110 - doc
        horn["world"] = _turned_z(0.0, doc)
        deep[f"{FLEX_INSTANCE}/horn-1"] = _turned_z(0.0, robot)
    servo = next(c for c in graph["components"]
                 if c["name"] == FLEX_INSTANCE)
    servo["mesh_file"] = "meshes/servo.stl"
    inst = np.array(servo["world"], float).reshape(4, 4)
    total, moment = 0.0, np.zeros(3)
    for c in sub["components"]:
        world = np.array(deep[f"{FLEX_INSTANCE}/{c['name']}"],
                         float).reshape(4, 4)
        local = np.linalg.inv(inst) @ world
        total += c["sw_mass"]
        moment += c["sw_mass"] * (local @ np.append(c["sw_com"], 1.0))[:3]
    servo["sw_com"] = (moment / total).tolist()
    if override is not None:
        servo["sw_mass"], servo["sw_mass_overridden"] = override, True
    return graph


def _expanded_or_whole(graph, tmp_path, sub_path, no_expand, fine=None):
    """Differences between the default build and one with ``no_expand``.

    Parameters
    ----------
    graph : dict
        The graph.
    tmp_path : pathlib.Path
        Where to build.
    sub_path : str
        The sub-assembly file whose instances are kept whole.
    no_expand : str
        The ``no_expand:`` entry that keeps them whole.
    fine : expand_invariants.Built, optional
        The default build, when already built.

    Returns
    -------
    list of str
        The violated invariants, the limit stops of the expanded build
        included.
    """
    cad = ei.cad_parts(graph)
    instances = ei.instance_keys(cad, sub_path)
    assert instances
    if fine is None:
        fine = ei.build(graph, tmp_path / "expanded")
    assert not set(instances) & set(fine.parts), "not expanded by default"
    whole = ei.build(graph, tmp_path / "whole",
                     config=f"no_expand: [{no_expand}]\n")
    assert set(instances) <= set(whole.parts), "not kept whole"
    return (ei.differences(cad, fine, whole, instances, motion=False)
            + ei.stop_differences(graph, cad, fine))


def _variant(graph, tmp_path, config, variant, collapsed):
    """Differences between the normal build and a variant of it.

    Returns
    -------
    tuple
        ``(normal build, list of violated invariants)``.
    """
    cad = ei.cad_parts(graph)
    fine = ei.build(graph, tmp_path / "pkg", config=config)
    coarse = ei.build(graph, tmp_path / "pkg", config=config,
                      variant=variant)
    return fine, ei.differences(cad, fine, coarse, collapsed)


@pytest.fixture(scope="module")
def sts_plain(tmp_path_factory):
    """The quadruped's normal build, and its differences from a variant
    that keeps every top-level sub-assembly one link."""
    root = tmp_path_factory.mktemp("sts")
    graph = _sts()
    cad = ei.cad_parts(graph)
    collapsed = sorted(c["link_name"] for c in graph["components"]
                       if c["is_subassembly"])
    fine, diffs = _variant(graph, root, ALL_WHOLE, "whole", collapsed)
    assert len(collapsed) == 5 and all(k in cad for k in collapsed)
    return graph, fine, diffs


def test_servos_expanded_or_kept_whole_are_one_robot(sts_plain, tmp_path):
    """The eight servos as case + horn, or each one link."""
    graph, fine, _ = sts_plain
    assert _expanded_or_whole(graph, tmp_path, STS_SERVO, "STS3215",
                              fine=fine) == []


def test_servos_with_an_overridden_mass_expanded_or_kept_whole(tmp_path):
    """#503: each servo set to 55 g in SolidWorks weighs 55 g expanded too,
    and its centre of mass stays."""
    assert _expanded_or_whole(_sts(override=0.055), tmp_path, STS_SERVO,
                              "STS3215") == []


def test_every_module_as_one_link_in_a_variant(sts_plain):
    """A variant collapsing the body and the four legs: the same mass,
    parts and joints across the modules."""
    assert sts_plain[2] == []


@pytest.mark.parametrize("horn_degrees", [30.0, -45.0, 75.0, 0.0])
def test_flexible_servo_expanded_or_kept_whole(horn_degrees, tmp_path):
    """#504: the horn posed at +30 (the fixture), -45 and +75 degrees in
    the robot, and at 0 (as in its document, not flexible): the stops stay
    at -90 and +90 degrees from the case."""
    graph = _flex(horn_degrees=horn_degrees)
    assert _expanded_or_whole(graph, tmp_path, FLEX_SERVO,
                              FLEX_INSTANCE) == []


def test_flexible_slide_expanded_or_kept_whole(tmp_path):
    """#504's LimitDistance: stops at 10 and 110 mm, the slider at 40 mm in
    the document and 60 mm in the robot."""
    graph = _flex(slide_mm=(40.0, 60.0))
    assert _expanded_or_whole(graph, tmp_path, FLEX_SERVO,
                              FLEX_INSTANCE) == []


def test_flexible_servo_with_an_overridden_mass(tmp_path):
    """#503 and #504 together: a posed servo set to 80 g."""
    graph = _flex(override=0.08)
    assert _expanded_or_whole(graph, tmp_path, FLEX_SERVO,
                              FLEX_INSTANCE) == []


def test_flexible_servo_as_a_variant_link(tmp_path):
    """The posed servo collapsed by a variant: its horn turns with nothing,
    so the servo is one rigid link on the base."""
    _, diffs = _variant(_flex(), tmp_path, ALL_WHOLE, "whole", ["servo_1"])
    assert diffs == []


def _chain(ground=True):
    """#473's servo chain, every part with a mesh of its own name.

    Parameters
    ----------
    ground : bool
        False empties each sub-assembly's ``ground``, so its first part is
        held only by SolidWorks' Fixed (#506).

    Returns
    -------
    dict
        The graph.
    """
    graph = _servo_chain_graph()
    for sub in graph.subassemblies.values():
        if not ground:
            sub.ground = []
        for c in sub.components:
            c.mesh_file = f"meshes/{c.name}.stl"
    for c in graph.components:
        c.mesh_file = f"meshes/{c.name}.stl"
    return json.loads(graph.model_dump_json())


CHAIN_VARIANT = ("base: base-1\nvariants:\n  modules:\n"
                 "    default: no_expand\n")


def test_servo_modules_as_variant_links(tmp_path):
    """Three horn-first modules, each one link: each still turns on its own
    servo, as in the normal build."""
    _, diffs = _variant(_chain(), tmp_path, CHAIN_VARIANT, "modules",
                        ["mod_1", "mod_2", "mod_3"])
    assert diffs == []


@pytest.mark.xfail(strict=True, reason=(
    "#506: a module whose bracket is held by SolidWorks' Fixed, with an "
    "empty ground, loses its servo joint in a build variant (the variant "
    "puts the first horn 50 mm off and holds the last two modules rigidly "
    "together)"))
def test_servo_modules_held_by_fixed_as_variant_links(tmp_path):
    """The same chain with each module's bracket Fixed, not in ``ground``."""
    _, diffs = _variant(_chain(ground=False), tmp_path, CHAIN_VARIANT,
                        "modules", ["mod_1", "mod_2", "mod_3"])
    assert diffs == []


def test_the_checks_report_a_lost_mass_and_a_shifted_stop(tmp_path):
    """Guard: a whole servo heavier than its parts, and a URDF range that
    counts from the wrong pose (the shapes #503 and #504 took), are
    reported -- a pass is not an empty comparison."""
    graph = _flex()
    cad = ei.cad_parts(graph)
    fine = ei.build(graph, tmp_path / "expanded")
    heavier = copy.deepcopy(graph)
    heavier["components"][1]["sw_mass"] = 0.06
    whole = ei.build(heavier, tmp_path / "whole",
                     config=f"no_expand: [{FLEX_INSTANCE}]\n")
    assert any(line.startswith("total mass") for line in
               ei.differences(cad, fine, whole, ["servo_1"], motion=False))
    shifted = copy.deepcopy(graph)
    limit = shifted["subassemblies"][FLEX_SERVO]["limit_joints"][0]
    limit["lower"] += np.radians(10.0)
    limit["upper"] += np.radians(10.0)
    assert len(ei.stop_differences(shifted, cad, fine)) == 1
