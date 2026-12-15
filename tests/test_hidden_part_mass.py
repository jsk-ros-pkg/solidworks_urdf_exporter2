"""A hidden part inside a sub-assembly counts toward the robot's mass.

SolidWorks' mass properties of a sub-assembly count its hidden parts, so a
sub-assembly kept whole weighs them.  Expanded, a hidden part draws nothing
and collides with nothing, but its weight is still there: one part the
expansion keeps carries it, at the hidden part's own pose.  The robot is
then the same expanded or kept whole -- the same total mass and centre of
mass -- and ``hidden_mass: false`` in the joint config leaves the hidden
weight out again.
"""
import contextlib
import copy
import io

import expand_invariants as ei
import numpy as np
import pytest
from test_classify_geo import O, X, Z, coinc_planes, conc, dup, mate
from test_expand import _edge, make_graph
from test_expand_invariants import FLEX_INSTANCE, FLEX_SERVO, _expanded_or_whole, _flex
from test_hidden_support_on_chain import _build as _pulley_build

from sw2robot.exporter.mass_model import (
    MassModel,
    combine,
    in_frame,
    link_inertial,
    record_inertial,
)
from sw2robot.exporter.model import from_graph
from sw2robot.exporter.state import ComponentState, GraphState, SubGraph

COVER = "cover-1"
COVER_MASS = 0.01
COVER_COM = [0.004, -0.002, 0.001]
COVER_AT = (0.015, 0.0, 0.01)


def _pose(xyz):
    t = np.eye(4)
    t[:3, 3] = xyz
    return t


def _flat(matrix):
    return [float(v) for v in np.asarray(matrix, float).flatten()]


def _servo_with_hidden_cover(horn_degrees=None, override=None):
    """The flexible servo with a hidden cover, weighed as SolidWorks does.

    The servo's record gets the mass and centre of mass of all its parts,
    the hidden cover included, as posed in the robot.

    Parameters
    ----------
    horn_degrees : float, optional
        The horn's turn in the robot, as for ``_flex``.
    override : float, optional
        kg typed into the servo's Override Mass Properties.

    Returns
    -------
    dict
        The graph.
    """
    graph = _flex(horn_degrees=horn_degrees)
    sub = graph["subassemblies"][FLEX_SERVO]
    case = next(c for c in sub["components"] if c["name"] == "case-1")
    cover = copy.deepcopy(case)
    cover.update(name=COVER, link_name="cover_1", part_path="cover.SLDPRT",
                 fixed=False, mesh_file="meshes/cover.stl",
                 sw_mass=COVER_MASS, sw_com=COVER_COM,
                 world=_flat(_pose(COVER_AT)))
    sub["components"].append(cover)
    servo = next(c for c in graph["components"]
                 if c["name"] == FLEX_INSTANCE)
    inst = np.array(servo["world"], float).reshape(4, 4)
    path = f"{FLEX_INSTANCE}/{COVER}"
    graph["hidden"] = [*(graph.get("hidden") or []), path]
    graph["deep_worlds"][path] = _flat(inst @ _pose(COVER_AT))
    total, moment = 0.0, np.zeros(3)
    for c in sub["components"]:
        world = np.array(graph["deep_worlds"][f"{FLEX_INSTANCE}/{c['name']}"],
                         float).reshape(4, 4)
        local = np.linalg.inv(inst) @ world
        total += c["sw_mass"]
        moment += c["sw_mass"] * (local @ np.append(c["sw_com"], 1.0))[:3]
    servo["sw_mass"], servo["sw_com"] = total, (moment / total).tolist()
    if override is not None:
        servo["sw_mass"], servo["sw_mass_overridden"] = override, True
    return graph


@pytest.mark.parametrize("horn_degrees", [None, 0.0])
def test_a_hidden_part_weighs_the_same_expanded_or_kept_whole(
        horn_degrees, tmp_path):
    """The hidden cover's 10 g and its place count in the expanded build."""
    graph = _servo_with_hidden_cover(horn_degrees=horn_degrees)
    assert _expanded_or_whole(graph, tmp_path, FLEX_SERVO,
                              FLEX_INSTANCE) == []


def test_a_hidden_part_draws_nothing(tmp_path):
    """Its weight is kept, not its geometry: no link or visual for it."""
    fine = ei.build(_servo_with_hidden_cover(), tmp_path / "expanded")
    text = fine.path.read_text(encoding="utf-8")
    assert "cover" not in text
    assert "+hidden" in text


def test_a_hidden_part_in_an_overridden_sub_assembly(tmp_path):
    """Override Mass Properties counts the hidden part too: the parts,
    hidden one included, are scaled to the typed mass together."""
    graph = _servo_with_hidden_cover(override=0.08)
    assert _expanded_or_whole(graph, tmp_path, FLEX_SERVO,
                              FLEX_INSTANCE) == []


def test_hidden_mass_false_leaves_the_hidden_weight_out(tmp_path):
    """The opt-out: expanded, the robot is the cover's 10 g lighter."""
    graph = _servo_with_hidden_cover()
    cad = ei.cad_parts(graph)
    fine = ei.build(graph, tmp_path / "expanded", config="hidden_mass: false\n")
    whole = ei.build(graph, tmp_path / "whole",
                     config=f"hidden_mass: false\nno_expand: [{FLEX_INSTANCE}]\n")
    (mf, _), (mw, _) = fine.mass(), whole.mass()
    assert mw - mf == pytest.approx(COVER_MASS)
    assert any(line.startswith("total mass") for line in
               ei.differences(cad, fine, whole, ["servo_1"], motion=False))


def _world_inertial(comp):
    """A component's own and carried weight, in the root frame."""
    own = record_inertial(comp)
    return combine(*(in_frame(info, comp.world) for info in
                     (own, comp.carried_mass) if info))


def test_a_hidden_support_keeps_its_weight():
    """A hidden wheel kept as a bare frame for the bearing that turns on
    it: no inertial of its own, its weight on the bearing it is mated to."""
    model = _pulley_build()
    wheel = next(c for c in model.components if c.name.endswith("/wheel-1"))
    bearing = next(c for c in model.components
                   if c.name.endswith("/bearing-1"))
    assert wheel.frame_only
    assert wheel.carried_mass is None
    assert bearing.carried_mass["mass"] == pytest.approx(0.05)
    total = sum(link_inertial(c, None, None)["mass"]
                for c in model.components if not c.frame_only)
    # base, arm, bearing, axle and the hidden wheel
    assert total == pytest.approx(5 * 0.05)


def _nested_graph():
    """A module holding a servo unit and a hidden cover.

    ``module-1`` (its own sub-assembly) holds ``servo-1``, an instance of
    the servo unit of ``test_expand`` (a case and a horn turning in it),
    and a hidden ``cover-1``.  The servo's horn turns, so both the module
    and the servo inside it are expanded.
    """
    inner = make_graph()
    unit = inner.subassemblies["X:/fake/servo_unit.SLDASM"]
    for c in unit.components:
        c.sw_mass, c.sw_com = 0.02, [0.0, 0.0, 0.0]
        c.sw_inertia = [1e-6, 0.0, 0.0, 1e-6, 0.0, 1e-6]
    servo = ComponentState(
        name="servo-1", link_name="servo_1",
        part_path="X:/fake/servo_unit.SLDASM", is_subassembly=True,
        world=_flat(_pose((0.03, 0.0, 0.0))), sw_mass=0.04,
        sw_com=[0.0, 0.0, 0.01], sw_inertia=[1e-6, 0, 0, 1e-6, 0, 1e-6])
    cover = ComponentState(
        name=COVER, link_name="cover_1", part_path="X:/fake/cover.SLDPRT",
        world=_flat(_pose(COVER_AT)), sw_mass=COVER_MASS, sw_com=COVER_COM,
        sw_inertia=[1e-6, 0, 0, 1e-6, 0, 1e-6])
    module = SubGraph(components=[servo, cover], ground=["servo-1"])
    plate = next(c for c in inner.components if c.name == "plate-1")
    inst = ComponentState(
        name="module-1", link_name="module_1",
        part_path="X:/fake/module.SLDASM", is_subassembly=True,
        world=_flat(_pose((0.1, 0.0, 0.0))))
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[plate, inst], ground=["plate-1"],
        hidden=[f"module-1/{COVER}"],
        subassemblies={"X:/fake/module.SLDASM": module,
                       "X:/fake/servo_unit.SLDASM": unit})


def test_the_weight_a_sub_assembly_carries_passes_to_its_part():
    """The hidden cover rides the servo; when the servo is expanded in turn
    its case carries the cover, still where the cover is."""
    with contextlib.redirect_stdout(io.StringIO()):
        comps, _adjacency, _ground = from_graph(_nested_graph(), expand=[""])
    carriers = [c for c in comps if c.carried_mass]
    assert [c.name for c in carriers] == ["module-1/servo-1/case-1"]
    carried = in_frame(carriers[0].carried_mass, carriers[0].world)
    assert carried["mass"] == pytest.approx(COVER_MASS)
    module = _pose((0.1, 0.0, 0.0))
    expected = (module @ _pose(COVER_AT) @ np.append(COVER_COM, 1.0))[:3]
    np.testing.assert_allclose(carried["com"], expected, atol=1e-12)


def test_an_instance_without_a_record_mass_weighs_its_parts():
    """The mass model of an instance whose record has no mass: its parts,
    the hidden one included, at their poses in it."""
    graph = _nested_graph()
    from sw2robot.exporter.instance_tree import InstanceTree

    tree = InstanceTree(graph)
    module = tree.find("module-1")
    info = MassModel(tree).inertial(module)
    assert info["mass"] == pytest.approx(0.04 + COVER_MASS)
    servo_com = np.array([0.03, 0.0, 0.01])
    cover_com = (_pose(COVER_AT) @ np.append(COVER_COM, 1.0))[:3]
    np.testing.assert_allclose(
        info["com"], (0.04 * servo_com + COVER_MASS * cover_com)
        / (0.04 + COVER_MASS), atol=1e-12)


@pytest.mark.parametrize("hidden", [False, True])
def test_a_whole_instance_without_a_record_mass_weighs_its_parts(
        hidden, tmp_path):
    """The extract read no mass for the servo: kept whole, it weighs its
    parts (the hidden cover too), as the expanded build does."""
    graph = _servo_with_hidden_cover() if hidden else _flex()
    servo = next(c for c in graph["components"]
                 if c["name"] == FLEX_INSTANCE)
    servo["sw_mass"] = servo["sw_com"] = servo["sw_inertia"] = None
    assert _expanded_or_whole(graph, tmp_path, FLEX_SERVO,
                              FLEX_INSTANCE) == []


def _bolt(a, b, at):
    """Two screws and a face holding ``b`` on ``a`` at height ``at``."""
    return _edge(a, b, dup(conc([0.005, 0.0, at], Z), conc([-0.005, 0.0, at], Z),
                           coinc_planes([0.0, 0.0, at], Z)))


def _parallel(a, b):
    """Two PARALLEL mates: they align ``b``'s faces with ``a``'s, nothing
    more."""
    plane = 3
    return _edge(a, b, dup(*(mate("PARALLEL", [(plane, O, d), (plane, O, d)])
                             for d in (Z, X))))


def _link(a, b, at):
    """A face against a face and a roller against a face: ``b`` can still
    swing and slide on ``a``, as one link of a cable carrier on the next."""
    plane, cylinder = 3, 4
    tangent = mate("TANGENT", [(plane, [0.0, 0.0, at], Z),
                               (cylinder, [0.0, 0.0, at], X)])
    return _edge(a, b, dup(tangent, coinc_planes([0.0, 0.0, at], X)))


def _posed_hinge(a, b, at):
    """A hinge (CONCENTRIC + COINCIDENT) that PARALLEL and ANGLE mates
    hold at its CAD pose: one drag-chain link on the next."""
    plane = 3
    posed = [mate(kind, [(plane, [0.0, 0.0, at], X),
                         (plane, [0.0, 0.0, at], X)])
             for kind in ("PARALLEL", "ANGLE")]
    return _edge(a, b, dup(conc([0.02, 0.0, at], Z),
                           coinc_planes([0.0, 0.0, at], Z), *posed))


def _servo_with_hidden(parts, edges):
    """The servo unit of ``test_expand`` with hidden parts mated in it.

    Parameters
    ----------
    parts : list of str
        Names of the hidden parts, 10 g each.
    edges : list of MateEdge
        Their mates, in the sub-assembly's edge order.

    Returns
    -------
    GraphState
        The graph, its case 40 g, horn 8 g and plate 100 g.
    """
    graph = make_graph()
    plate = next(c for c in graph.components if c.name == "plate-1")
    plate.sw_mass, plate.sw_com = 0.1, [0.0, 0.0, 0.0]
    plate.sw_inertia = [1e-6, 0.0, 0.0, 1e-6, 0.0, 1e-6]
    unit = graph.subassemblies["X:/fake/servo_unit.SLDASM"]
    for c, kg in zip(unit.components, (0.04, 0.008)):
        c.sw_mass, c.sw_com = kg, [0.0, 0.0, 0.0]
        c.sw_inertia = [1e-6, 0.0, 0.0, 1e-6, 0.0, 1e-6]
    for i, name in enumerate(parts):
        unit.components.append(ComponentState(
            name=name, link_name=name.replace("-", "_"),
            part_path=f"X:/fake/{name}.SLDPRT",
            world=_flat(_pose((0, 0, 0.03 + 0.01 * i))),
            sw_mass=0.01, sw_com=[0.0, 0.0, 0.0],
            sw_inertia=[1e-6, 0.0, 0.0, 1e-6, 0.0, 1e-6]))
    unit.edges.extend(edges)
    graph.hidden = [f"servo-1/{name}" for name in parts]
    return graph


def _servo_with_hidden_chain(chain, on):
    """The servo unit with hidden parts bolted in a row.

    Parameters
    ----------
    chain : list of str
        Names of the hidden parts; the first is bolted to ``on``, each
        next one to the one before.
    on : str
        The kept part the row starts on (``case-1`` or ``horn-1``).

    Returns
    -------
    GraphState
        The graph (see :func:`_servo_with_hidden`).
    """
    holders = [on, *chain[:-1]]
    return _servo_with_hidden(chain, [
        _bolt(a, b, 0.03 + 0.01 * i)
        for i, (a, b) in enumerate(zip(holders, chain))])


def _carried(graph):
    """Kept part -> the kg of hidden parts it carries."""
    with contextlib.redirect_stdout(io.StringIO()):
        comps, _adjacency, _ground = from_graph(graph, expand=[""])
    return {c.name: pytest.approx(c.carried_mass["mass"])
            for c in comps if c.carried_mass}


@pytest.mark.parametrize("chain", [["shell-1", "lid-1"],
                                   ["shell-1", "lid-1", "cap-1"]])
def test_a_hidden_part_weighs_on_the_part_holding_it_through_hidden_parts(
        chain):
    """A hidden lid bolted to a hidden shell bolted to the turning horn
    weighs on the horn, not on the case across the hinge."""
    graph = _servo_with_hidden_chain(chain, on="horn-1")
    assert _carried(graph) == {"servo-1/horn-1": 0.01 * len(chain)}


def test_a_hidden_row_on_the_fixed_part_weighs_on_it():
    """Bolted through hidden parts to the case, the case still carries it."""
    graph = _servo_with_hidden_chain(["shell-1", "lid-1"], on="case-1")
    assert _carried(graph) == {"servo-1/case-1": 0.02}


def test_a_hidden_part_does_not_ride_a_mate_that_holds_nothing():
    """A screw in a hidden holder whose only path to the horn is a pair of
    PARALLEL mates rides the holder's bolted path to the case instead."""
    graph = _servo_with_hidden(
        ["screw-1", "holder-1", "plate-2", "bracket-1"],
        [_parallel("holder-1", "bracket-1"), _bolt("horn-1", "bracket-1", 0.06),
         _bolt("holder-1", "screw-1", 0.03), _bolt("holder-1", "plate-2", 0.04),
         _bolt("case-1", "plate-2", 0.04)])
    assert _carried(graph) == {"servo-1/case-1": 0.03,
                               "servo-1/horn-1": 0.01}


def test_a_hidden_part_does_not_ride_through_a_swinging_chain():
    """Cable-carrier links swing on each other: a link held only by its
    neighbours is not bolted to the horn the end link is screwed to, and
    falls back to the part holding the unit."""
    graph = _servo_with_hidden(
        ["link-1", "link-2", "link-3"],
        [_bolt("horn-1", "link-1", 0.03), _link("link-1", "link-2", 0.04),
         _link("link-2", "link-3", 0.05), _bolt("case-1", "link-3", 0.05)])
    assert _carried(graph) == {"servo-1/case-1": 0.02,
                               "servo-1/horn-1": 0.01}


@pytest.mark.parametrize("build", [
    lambda: _servo_with_hidden_chain(["shell-1", "lid-1", "cap-1"],
                                     on="horn-1"),
    lambda: _servo_with_hidden(
        ["link-1", "link-2", "link-3"],
        [_bolt("horn-1", "link-1", 0.03), _link("link-1", "link-2", 0.04),
         _link("link-2", "link-3", 0.05), _bolt("case-1", "link-3", 0.05)]),
])
def test_hidden_parts_keep_the_total_mass_exactly(build):
    """The expanded links weigh what the CAD's parts weigh, to the last
    bit a sum of floats allows."""
    graph = build()
    unit = graph.subassemblies["X:/fake/servo_unit.SLDASM"]
    cad = 0.1 + sum(c.sw_mass for c in unit.components)
    with contextlib.redirect_stdout(io.StringIO()):
        comps, _adjacency, _ground = from_graph(graph, expand=[""])
    built = sum(link_inertial(c, None, None)["mass"] for c in comps
                if not c.frame_only)
    assert built == pytest.approx(cad, rel=1e-12, abs=0.0)


def test_a_hidden_part_does_not_ride_hinges_an_angle_mate_poses():
    """Drag-chain links hinged to each other and posed by PARALLEL and
    ANGLE mates still swing: a link held only by its neighbours falls back to the part
    holding the unit instead of riding the chain onto the horn."""
    graph = _servo_with_hidden(
        ["link-1", "link-2", "link-3"],
        [_bolt("horn-1", "link-1", 0.03),
         _posed_hinge("link-1", "link-2", 0.04),
         _posed_hinge("link-2", "link-3", 0.05),
         _bolt("case-1", "link-3", 0.05)])
    assert _carried(graph) == {"servo-1/case-1": 0.02,
                               "servo-1/horn-1": 0.01}
