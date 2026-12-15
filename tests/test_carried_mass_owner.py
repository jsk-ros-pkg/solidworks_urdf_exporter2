"""Weight a kept sub-assembly carries lands on the part it is mated to.

A hidden part of an expanded sub-assembly mated to a nested sub-assembly
the build keeps for now weighs on that nested instance.  When the nested
instance is expanded in turn, the weight goes to its part the hidden part's
mates land on -- not to the part holding the unit, which can sit across a
joint from it.
"""
import contextlib
import io

import numpy as np
import pytest
from test_classify_geo import O, X, Z, coinc_planes, conc, dup, mate
from test_expand import _comp, _edge

from sw2robot.exporter.mass_model import in_frame, link_inertial
from sw2robot.exporter.model import classify_edge_geo, from_graph
from sw2robot.exporter.state import GraphState, SubGraph

INERTIA = [1e-6, 0.0, 0.0, 1e-6, 0.0, 1e-6]
COVER_MASS = 0.01
COVER_COM = [0.002, -0.001, 0.003]
COVER_AT = (0.0, 0.0, 0.05)
MODULE_AT = (0.1, 0.0, 0.0)


def _pose(xyz):
    t = np.eye(4)
    t[:3, 3] = xyz
    return t


def _weigh(comp, kg, com=(0.0, 0.0, 0.0)):
    comp.sw_mass, comp.sw_com, comp.sw_inertia = kg, list(com), INERTIA
    return comp


def _bolt(a, b, at, owners):
    """Two screws and a face holding ``b`` on ``a`` at height ``at``; the
    entities lie on ``owners[0]`` and ``owners[1]``."""
    return _edge(a, b, dup(conc([0.005, 0.0, at], Z),
                           conc([-0.005, 0.0, at], Z),
                           coinc_planes([0.0, 0.0, at], Z)),
                 owners_of=dict(enumerate(owners)))


def _graph(through_hidden=False, cover_edge=None):
    """A module with a hidden cover bolted to the slider of a nested rail.

    ``module-1`` holds ``rail-unit-1`` (a sub-assembly: ``base-1``, Fixed,
    and ``slider-1`` sliding on it) and a hidden ``cover-1`` whose mates
    land on the slider.  With ``through_hidden`` the cover is bolted
    instead to a hidden ``bracket-1`` of the rail unit, itself bolted to
    the slider.  ``cover_edge`` replaces the cover's mates to the rail
    unit.
    """
    base = _weigh(_comp("base-1", "base_1"), 0.05)
    base.fixed = True
    slider = _weigh(_comp("slider-1", "slider_1", xyz=(0.0, 0.0, 0.03)), 0.02)
    slide = _edge("base-1", "slider-1",
                  dup(coinc_planes([0.0, 0.0, 0.03], X),
                      coinc_planes([0.0, 0.0, 0.03], Z)))
    rail_parts, rail_edges = [base, slider], [slide]
    owner = "rail-unit-1/slider-1"
    if through_hidden:
        rail_parts.append(_weigh(
            _comp("bracket-1", "bracket_1", xyz=(0.0, 0.0, 0.04)), 0.004))
        rail_edges.append(_bolt("slider-1", "bracket-1", 0.04,
                                ["slider-1", "bracket-1"]))
        owner = "rail-unit-1/bracket-1"
    rail = SubGraph(components=rail_parts, edges=rail_edges)
    unit = _weigh(_comp("rail-unit-1", "rail_unit_1", sub=True,
                        path="X:/fake/rail_unit.SLDASM"), 0.07)
    cover = _weigh(_comp("cover-1", "cover_1", xyz=COVER_AT,
                         path="X:/fake/cover.SLDPRT"), COVER_MASS, COVER_COM)
    module = SubGraph(
        components=[unit, cover], ground=["rail-unit-1"],
        edges=[cover_edge or _bolt("rail-unit-1", "cover-1", 0.05,
                                   [owner, "cover-1"])])
    plate = _weigh(_comp("plate-1", "plate_1"), 0.1)
    inst = _comp("module-1", "module_1", xyz=MODULE_AT, sub=True,
                 path="X:/fake/module.SLDASM")
    hidden = ["module-1/cover-1"]
    if through_hidden:
        hidden.append("module-1/rail-unit-1/bracket-1")
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[plate, inst], ground=["plate-1"], hidden=hidden,
        subassemblies={"X:/fake/module.SLDASM": module,
                       "X:/fake/rail_unit.SLDASM": rail})


def _build(graph, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        comps, adjacency, _ground = from_graph(graph, expand=[""], **kwargs)
    return comps, adjacency


def _carriers(comps):
    return {c.name: c for c in comps if c.carried_mass}


def _cover_com():
    return (_pose(MODULE_AT) @ _pose(COVER_AT)
            @ np.append(COVER_COM, 1.0))[:3]


def test_the_rail_unit_slides():
    """The fixture: the slider moves on the Fixed base."""
    _comps, adjacency = _build(_graph())
    key = frozenset(("module-1/rail-unit-1/base-1",
                     "module-1/rail-unit-1/slider-1"))
    assert adjacency[key]["types"].count("COINCIDENT") == 4
    assert classify_edge_geo(adjacency[key]["mates"])[0] == "prismatic"


@pytest.mark.parametrize("through_hidden", [False, True])
def test_carried_weight_lands_on_the_part_its_mates_land_on(through_hidden):
    """The hidden cover bolted to the slider weighs on the slider when the
    rail unit is expanded, not on the Fixed base across the slide."""
    comps, _adjacency = _build(_graph(through_hidden))
    carriers = _carriers(comps)
    slider = "module-1/rail-unit-1/slider-1"
    expected = COVER_MASS + (0.004 if through_hidden else 0.0)
    assert {n: pytest.approx(c.carried_mass["mass"])
            for n, c in carriers.items()} == {slider: expected}
    if not through_hidden:
        carried = in_frame(carriers[slider].carried_mass,
                           carriers[slider].world)
        np.testing.assert_allclose(carried["com"], _cover_com(), atol=1e-12)


def test_a_rail_unit_kept_whole_carries_the_cover_as_before():
    """Kept whole, the rail unit carries the cover at the cover's place."""
    comps, _adjacency = _build(_graph(), no_expand=["rail-unit-1"])
    carriers = _carriers(comps)
    assert list(carriers) == ["module-1/rail-unit-1"]
    unit = carriers["module-1/rail-unit-1"]
    carried = in_frame(unit.carried_mass, unit.world)
    assert carried["mass"] == COVER_MASS
    np.testing.assert_allclose(carried["com"], _cover_com(), atol=1e-12)


@pytest.mark.parametrize("through_hidden", [False, True])
def test_carried_weight_keeps_the_total_mass_exactly(through_hidden):
    """The expanded links weigh what the CAD's parts weigh."""
    graph = _graph(through_hidden)
    cad = sum(c.sw_mass for sub in graph.subassemblies.values()
              for c in sub.components if not c.is_subassembly) + 0.1
    comps, _adjacency = _build(graph)
    built = sum(link_inertial(c, None, None)["mass"] for c in comps
                if not c.frame_only)
    assert built == pytest.approx(cad, rel=1e-12, abs=0.0)


def test_a_housing_on_a_bore_does_not_say_which_side_holds_it():
    """A hidden housing whose only mates to the rail unit are concentric on
    the slider's bore turns or slides there: its mates do not say where it
    is fastened, so the part holding the unit carries it."""
    bore = _edge("rail-unit-1", "cover-1", dup(conc([0.0, 0.0, 0.05], Z)),
                 owners_of={0: "rail-unit-1/slider-1", 1: "cover-1"})
    comps, _adjacency = _build(_graph(cover_edge=bore))
    assert {n: pytest.approx(c.carried_mass["mass"])
            for n, c in _carriers(comps).items()} == {
        "module-1/rail-unit-1/base-1": COVER_MASS}


def test_an_orientation_only_mate_does_not_place_the_weight():
    """A PARALLEL mate to the base listed before the bolts to the slider
    aligns faces only: the cover's weight goes where it is bolted."""
    plane = 3
    parallel = mate("PARALLEL", [(plane, O, Z), (plane, O, Z)])
    at = 0.05
    edge = _edge("rail-unit-1", "cover-1", dup(
        parallel, conc([0.005, 0.0, at], Z), conc([-0.005, 0.0, at], Z),
        coinc_planes([0.0, 0.0, at], Z)))
    for g in edge.mates:
        side = "base-1" if g.type == "PARALLEL" else "slider-1"
        g.owners = [f"rail-unit-1/{side}", "cover-1"]
    comps, _adjacency = _build(_graph(cover_edge=edge))
    assert {n: pytest.approx(c.carried_mass["mass"])
            for n, c in _carriers(comps).items()} == {
        "module-1/rail-unit-1/slider-1": COVER_MASS}
