"""Mates to an assembly's own origin, planes and axes.

The extraction records them (``origin`` beside ``ground``), and the build
treats the origin as a body of its own: a part is held by it only when its
mates to it leave no motion, and a part moving on it moves against the parts
it holds.  Without the field, ``ground`` alone decides, as before.
"""
import itertools
import random
from types import SimpleNamespace

import numpy as np
import pytest
from test_classify_geo import (
    O,
    X,
    Y,
    Z,
    coinc_planes,
    conc,
    dist_planes,
    dup,
    para_planes,
)
from test_expand import _comp, _edge
from test_width_mate_travel import _DistanceData, _Doc, _Entity, _Feature, _Mate

from sw2robot.exporter.instance_tree import level_anchors
from sw2robot.exporter.model import (
    build_mate_graph,
    build_model,
    extract_limit_joints,
    from_graph,
    origin_mates,
    to_graph_state,
)
from sw2robot.exporter.modelparts import com_parts
from sw2robot.exporter.state import (
    ORIGIN,
    GraphState,
    MateEdge,
    MateGeo,
    OriginMates,
    SubGraph,
)

PLANE, CYL, LINE, POINT = 3, 4, 1, 0


# ---------------------------------------------------------------- extraction

def _no_wrap(obj, _iface, **_kw):
    return obj


def _entity(comp, etype, point, direction):
    return SimpleNamespace(ReferenceComponent=comp, ReferenceType=etype,
                           EntityParams=[*point, *direction, 0.01])


def _com_mate(mtype, *entities):
    return SimpleNamespace(Type=mtype, GetMateEntityCount=lambda: len(entities),
                           MateEntity=list(entities).__getitem__)


def _read(parts, names, origin=None, unresolved=None):
    doc = SimpleNamespace(GetComponents=lambda _: parts, FirstFeature=None)
    return build_mate_graph(doc, [SimpleNamespace(name=n) for n in names],
                            origin, unresolved)


# the assembly's root component: what an entity on the assembly's own
# geometry may name instead of no component
ROOT = SimpleNamespace(Name2="unit", IsRoot=lambda: True)
# a component the assembly does not list (a mirror's source, say)
SOURCE = SimpleNamespace(Name2="source-1")


@pytest.fixture
def com(monkeypatch):
    monkeypatch.setattr(com_parts, "as_iface", _no_wrap)


def _parts():
    """base: three planes of the origin; arm: its axis (a concentric) and a
    plane; plate: the origin point, and a coincident with base."""
    base, arm, plate = (SimpleNamespace(Name2=n)
                        for n in ("base", "arm", "plate"))
    base.GetMates = lambda: [
        _com_mate(0, _entity(base, PLANE, O, n), _entity(None, PLANE, O, n))
        for n in (X, Y, Z)]
    arm.GetMates = lambda: [
        _com_mate(1, _entity(arm, CYL, [0, 0, 0.1], Z),
                  _entity(None, LINE, O, Z)),
        _com_mate(0, _entity(arm, PLANE, [0, 0, 0.1], Z),
                  _entity(None, PLANE, O, Z))]
    with_base = _com_mate(0, _entity(plate, PLANE, [0.2, 0, 0], Z),
                          _entity(base, PLANE, [0.2, 0, 0], Z))
    plate.GetMates = lambda: [
        _com_mate(0, _entity(plate, POINT, [0.2, 0, 0], [0, 0, 0]),
                  _entity(None, POINT, O, [0, 0, 0])), with_base]
    return [base, arm, plate]


def test_extraction_records_each_mate_to_the_origin(com):
    parts = _parts()
    origin = {}
    adjacency, ground = _read(parts, ["base", "arm", "plate"], origin)
    # ground is kept as it was: every part with some mate to the origin
    assert ground == {"base", "arm", "plate"}
    assert list(adjacency) == [frozenset(("plate", "base"))]
    assert sorted(origin) == ["arm", "base", "plate"]
    assert origin["base"]["types"] == ["COINCIDENT"] * 3
    assert [g["dirs"][1] for g in origin["base"]["mates"]] == [X, Y, Z]
    assert origin["arm"]["types"] == ["CONCENTRIC", "COINCIDENT"]
    assert origin["arm"]["axis"] is not None
    assert origin["arm"]["mates"][0]["etypes"] == [CYL, LINE]
    assert origin["plate"]["mates"][0]["etypes"] == [POINT, POINT]
    # the origin side names no component
    assert origin["base"]["mates"][0]["owners"] == ["base", ""]

    # a sub-assembly's origin mates are written as the top level's are
    state = origin_mates(origin)
    graph = to_graph_state([], adjacency, ground, "t", "t.SLDASM",
                           origin=state,
                           subassemblies={"unit.SLDASM": ([], adjacency,
                                                          ground)},
                           subassembly_origin={"unit.SLDASM": state})
    for level in (graph, graph.subassemblies["unit.SLDASM"]):
        assert [(e.a, e.b) for e in level.origin.edges] == [
            ("arm", ORIGIN), ("base", ORIGIN), ("plate", ORIGIN)]
        assert level.ground == ["arm", "base", "plate"]


def test_extraction_without_origin_out_is_unchanged(com):
    adjacency, ground = _read(_parts(), ["base", "arm", "plate"])
    assert ground == {"base", "arm", "plate"}
    assert list(adjacency) == [frozenset(("plate", "base"))]


def test_a_suppressed_mate_is_left_out_as_between_parts(com):
    # SolidWorks' GetMates leaves suppressed mates out, to the origin as
    # between two parts: nothing is recorded for them
    base = SimpleNamespace(Name2="base", GetMates=list)
    origin = {}
    adjacency, ground = _read([base], ["base"], origin)
    assert (adjacency, ground, origin) == ({}, set(), {})


def test_a_mate_that_cannot_be_read_is_a_warning(com, capsys):
    parts = _parts()
    arm = parts[1]
    good = arm.GetMates()
    bad = _com_mate(0, SimpleNamespace(ReferenceComponent=arm,
                                       ReferenceType=PLANE,
                                       EntityParams=["x", 0, 0, 0, 0, 1]),
                    _entity(None, PLANE, O, Z))
    arm.GetMates = lambda: [bad, *good]
    origin = {}
    _read(parts, ["base", "arm", "plate"], origin)
    assert "a mate of 'arm' could not be read" in capsys.readouterr().out
    assert origin["arm"]["types"] == ["CONCENTRIC", "COINCIDENT"]


def _limit_doc(ents, part_names):
    """A document with one limit distance mate on ``ents``, which the
    ``GetMates`` of each of ``part_names`` returns."""
    mate = _Mate(5, ents)
    doc = _Doc([_Feature("MateDistanceDim", mate,
                         _DistanceData(0.0, 0.1, 0.05))])
    doc.GetComponents = lambda _top: [
        SimpleNamespace(Name2=n, GetMates=lambda: [mate]) for n in part_names]
    return doc


def _read_limits(doc, comps):
    """``(origin limit specs, origin mates)`` as the extraction reads them."""
    origin, limits = {}, []
    build_mate_graph(doc, comps, origin)
    assert extract_limit_joints(doc, comps, limits, origin) == []
    return limits, origin


def test_a_limit_mate_to_the_origin_is_recorded_apart(monkeypatch):
    monkeypatch.setattr(com_parts, "as_iface", lambda obj, _name: obj)
    comps = [SimpleNamespace(name="arm")]
    # the origin plane's entity has no component
    ents = [_Entity("arm", (0.0, 0.0, 0.05), Z),
            _Entity("origin", (0.0, 0.0, 0.0), Z)]
    ents[1].ReferenceComponent = None
    feat = _Feature("MateDistanceDim", _Mate(5, ents),
                    _DistanceData(0.0, 0.1, 0.05))
    origin, _mates = _read_limits(_limit_doc(ents, ["arm"]), comps)
    spec, = origin
    assert (spec["a"], spec["b"], spec["type"]) == ("arm", ORIGIN, "prismatic")
    # read as the same limit mate between two parts is
    pair_ents = [_Entity("arm", (0.0, 0.0, 0.05), Z),
                 _Entity("base", (0.0, 0.0, 0.0), Z)]
    pair, = extract_limit_joints(
        _Doc([_Feature("MateDistanceDim", _Mate(5, pair_ents),
                       _DistanceData(0.0, 0.1, 0.05))]),
        [*comps, SimpleNamespace(name="base")])
    for key in ("lower", "upper", "axis_dir", "axis_point"):
        assert spec[key] == pair[key]
    # without a list to receive it, it is left out as before
    assert extract_limit_joints(_Doc([feat]), comps) == []


@pytest.mark.parametrize("reversed_order", [False, True])
@pytest.mark.parametrize("ref", [None, ROOT], ids=["none", "root"])
@pytest.mark.parametrize("seen", ["arm", "plate"])
def test_a_mate_between_two_parts_is_no_origin_mate(com, seen, ref,
                                                    reversed_order):
    # SolidWorks names the assembly as the owner of one entity although
    # its geometry is the other part's: the part whose entity it names
    # correctly (``seen``) reads it as mated to the origin, the other one
    # as mated to it.  Both components' GetMates return the mate.
    arm, plate = (SimpleNamespace(Name2=n) for n in ("arm", "plate"))
    named = {"arm": arm, "plate": plate}[seen]
    p = [0.1, 0, 0]
    between = _com_mate(0, _entity(named, PLANE, p, Z),
                        _entity(ref, PLANE, p, Z))
    own = _com_mate(0, _entity(named, POINT, p, [0, 0, 0]),
                    _entity(None, POINT, O, [0, 0, 0]))
    arm.GetMates = lambda: [between] + ([own] if seen == "arm" else [])
    plate.GetMates = lambda: [between] + ([own] if seen == "plate" else [])
    parts = [plate, arm] if reversed_order else [arm, plate]
    origin, unresolved = {}, set()
    adjacency, ground = _read(parts, ["arm", "plate"], origin, unresolved)
    assert list(adjacency) == [frozenset(("arm", "plate"))]
    assert ground == {seen}                    # as before
    # only its own mate to the origin is recorded
    assert list(origin) == [seen]
    assert origin[seen]["types"] == ["COINCIDENT"]
    assert origin[seen]["mates"][0]["etypes"] == [POINT, POINT]
    assert unresolved == set()


def test_the_root_component_is_the_origin(com):
    base = SimpleNamespace(Name2="base")
    base.GetMates = lambda: [
        _com_mate(0, _entity(base, PLANE, O, n), _entity(ROOT, PLANE, O, n))
        for n in (X, Y, Z)]
    origin, unresolved = {}, set()
    _adjacency, ground = _read([base], ["base"], origin, unresolved)
    assert ground == {"base"} and unresolved == set()
    assert origin["base"]["types"] == ["COINCIDENT"] * 3
    assert origin["base"]["mates"][0]["owners"] == ["base", ""]


@pytest.mark.parametrize("reversed_order", [False, True])
def test_a_mate_to_an_unlisted_component_is_no_origin_mate(
        com, capsys, reversed_order):
    parts = _parts()
    base = parts[0]
    planes = base.GetMates()
    inner = _com_mate(0, _entity(base, PLANE, [0, 0, 0.3], Z),
                      _entity(SOURCE, PLANE, [0, 0, 0.3], Z))
    base.GetMates = lambda: [*planes, inner]
    origin, unresolved = {}, set()
    _adjacency, ground = _read(parts[::-1] if reversed_order else parts,
                               ["base", "arm", "plate"], origin, unresolved)
    assert ground == {"base", "arm", "plate"}  # as before
    assert origin["base"]["types"] == ["COINCIDENT"] * 3
    assert unresolved == {"base"}
    out = capsys.readouterr().out
    assert "'base' has a mate to a component this assembly does not list" \
        in out and "source-1" in out


@pytest.mark.parametrize("reversed_order", [False, True])
def test_a_mirrored_instance_naming_its_source(com, capsys, reversed_order):
    # every entity of the mirror's own geometry names the mirror's source
    base, mirror = (SimpleNamespace(Name2=n) for n in ("base", "mirror"))
    base_planes = [_com_mate(0, _entity(base, PLANE, O, n),
                             _entity(None, PLANE, O, n)) for n in (X, Y, Z)]
    on_base = _com_mate(0, _entity(SOURCE, PLANE, [0.2, 0, 0], X),
                        _entity(base, PLANE, [0.2, 0, 0], X))
    base.GetMates = lambda: [*base_planes, on_base]
    mirror.GetMates = lambda: [
        on_base, _com_mate(0, _entity(SOURCE, PLANE, [0.2, 0, 0], Z),
                           _entity(None, PLANE, O, Z))]
    parts = [mirror, base] if reversed_order else [base, mirror]
    origin, unresolved = {}, set()
    adjacency, ground = _read(parts, ["base", "mirror"], origin, unresolved)
    assert ground == {"base", "mirror"}         # as before
    assert frozenset(("base", "mirror")) in adjacency
    assert list(origin) == ["base"]
    assert unresolved == {"mirror"}
    assert "source-1" in capsys.readouterr().out
    # the build holds the mirror as ground held it
    level = SubGraph(components=[_comp("base", "base"),
                                 _comp("mirror", "mirror")],
                     origin=origin_mates(origin, (), unresolved))
    assert level.origin.unresolved == ["mirror"]
    assert level_anchors(level) == ("base", "mirror")


def test_a_limit_mate_to_an_unlisted_component_is_left_out(monkeypatch,
                                                           capsys):
    monkeypatch.setattr(com_parts, "as_iface", lambda obj, _name: obj)
    comps = [SimpleNamespace(name="arm")]
    ents = [_Entity("arm", (0.0, 0.0, 0.05), Z),
            _Entity("source-1", (0.0, 0.0, 0.0), Z)]
    limits, origin = _read_limits(_limit_doc(ents, ["arm"]), comps)
    assert (limits, origin) == ([], {})
    assert "its other side is a component this assembly does not list" \
        in capsys.readouterr().out


@pytest.mark.parametrize("order", [("arm", "plate"), ("plate", "arm")])
def test_a_limit_mate_between_two_parts_is_no_origin_mate(monkeypatch,
                                                          capsys, order):
    # the arm's entity names the assembly: read alone, the plate would
    # slide on the origin
    monkeypatch.setattr(com_parts, "as_iface", lambda obj, _name: obj)
    comps = [SimpleNamespace(name=n) for n in order]
    ents = [_Entity("plate", (0.0, 0.0, 0.05), Z),
            _Entity("arm", (0.0, 0.0, 0.0), Z)]
    ents[1].ReferenceComponent = ROOT
    limits, origin = _read_limits(_limit_doc(ents, order), comps)
    assert (limits, origin) == ([], {})
    assert "'plate' is not read as mated to the assembly's origin" \
        in capsys.readouterr().out
    # read only by the plate, it is a limit mate to the origin
    alone, _origin = _read_limits(_limit_doc(ents, ["plate"]), comps)
    assert [(s["a"], s["b"]) for s in alone] == [("plate", ORIGIN)]


def test_a_fixed_component_needs_no_origin_mate():
    sub = SubGraph(components=[_comp("base", "base"), _comp("arm", "arm")],
                   origin=OriginMates())
    sub.components[0].fixed = True
    assert level_anchors(sub) == ("base",)


# ----------------------------------------------------------------------- use

def _to_origin(part, mates_):
    """An origin edge: each mate's second entity is the origin's."""
    edge = _edge(part, ORIGIN, mates_)
    for g in edge.mates:
        g.owners = [part, ""]
    return edge


THREE_PLANES = [coinc_planes(O, n) for n in (X, Y, Z)]
HINGE = [conc(O, Z), coinc_planes([0, 0, 0.05], Z)]


def _unit(origin_edges, components=("base", "arm"), fixed=(), edges=()):
    comps = [_comp(n, n, xyz=(0.05 * i, 0, 0))
             for i, n in enumerate(components)]
    for c in comps:
        c.fixed = c.name in fixed
    return SubGraph(components=comps, edges=list(edges),
                    ground=sorted({e.a for e in origin_edges}),
                    origin=OriginMates(edges=origin_edges))


def test_one_plane_mate_does_not_hold_a_part_three_do():
    sub = _unit([_to_origin("base", THREE_PLANES),
                 _to_origin("arm", [coinc_planes(O, Z)])])
    assert level_anchors(sub) == ("base",)
    # the same graph without the field: ground holds both, as before
    assert level_anchors(sub.model_copy(update={"origin": None})) == (
        "base", "arm")


def test_a_part_mated_to_an_unlisted_component_is_an_anchor_not_locked(
        capsys):
    sub = _unit([_to_origin("base", THREE_PLANES),
                 _to_origin("arm", [coinc_planes(O, Z)])])
    assert level_anchors(sub) == ("base",)
    sub.origin.unresolved = ["arm"]
    assert level_anchors(sub) == ("base", "arm")
    graph = _top(sub)
    _comps, adjacency, ground = from_graph(graph)
    # in ground, as ground named it, but no lock over the pair's mates
    assert ground == {"base", "arm"}
    assert "LOCK" not in adjacency[frozenset(("arm", "base"))]["types"]
    assert "locked to nothing: ['arm']" in capsys.readouterr().out


def _top(level):
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=level.components, edges=level.edges,
                      ground=level.ground, origin=level.origin)


def _joint_types(model):
    return sorted(j.jtype for j in model.joints)


def test_a_hinge_to_the_origin_axis_turns():
    graph = _top(_unit([_to_origin("base", THREE_PLANES),
                        _to_origin("arm", HINGE)]))
    _comps, adjacency, ground = from_graph(graph)
    assert ground == {"base"}
    assert "LOCK" not in adjacency[frozenset(("arm", "base"))]["types"]
    assert _joint_types(build_model(graph)) == ["revolute"]
    # before, the first part of ``ground`` was locked to the arm
    old = graph.model_copy(update={"origin": None})
    assert _joint_types(build_model(old)) == ["fixed"]


def test_one_plane_mate_leaves_no_lock():
    graph = _top(_unit([_to_origin("base", THREE_PLANES),
                        _to_origin("arm", [coinc_planes(O, Z)])]))
    _comps, adjacency, _ground = from_graph(graph)
    rec = adjacency[frozenset(("arm", "base"))]
    assert rec["types"] == ["COINCIDENT"]


def test_parts_held_by_the_origin_but_not_mated_to_each_other_are_locked():
    graph = _top(_unit([_to_origin("base", THREE_PLANES),
                        _to_origin("arm", THREE_PLANES)]))
    _comps, adjacency, ground = from_graph(graph)
    assert ground == {"base", "arm"}
    assert "LOCK" in adjacency[frozenset(("arm", "base"))]["types"]
    assert _joint_types(build_model(graph)) == ["fixed"]


def test_nothing_held_leaves_the_origin_mates_out(capsys):
    graph = _top(_unit([_to_origin("base", [coinc_planes(O, Z)]),
                        _to_origin("arm", HINGE)]))
    _comps, adjacency, ground = from_graph(graph)
    # the parts mated to the origin hold the level, as ``ground`` named
    # them; holding it locks them to nothing
    assert ground == {"base", "arm"} and adjacency == {}
    assert "which nothing holds" in capsys.readouterr().out


def test_a_fixed_part_holds_the_origin_for_a_hinge():
    graph = _top(_unit([_to_origin("arm", HINGE)], fixed=("base",)))
    _comps, adjacency, ground = from_graph(graph)
    assert ground == {"base"}
    assert _joint_types(build_model(graph)) == ["revolute"]


def _unit_instance(sub):
    inst = _comp("unit-1", "unit_1", xyz=(0.1, 0, 0), sub=True,
                 path="X:/fake/unit.SLDASM")
    stand = _comp("stand-1", "stand_1")
    mount = _edge("stand-1", "unit-1",
                  dup(conc([0.1, 0, 0], Z), conc([0.12, 0, 0], Z),
                      coinc_planes([0.1, 0, 0], Z)))
    for g in mount.mates:
        g.owners = ["stand-1", "unit-1/base"]
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=[stand, inst], edges=[mount],
                      ground=["stand-1"],
                      subassemblies={"X:/fake/unit.SLDASM": sub})


def test_a_hinge_to_a_subassembly_origin_turns():
    sub = _unit([_to_origin("base", THREE_PLANES),
                 _to_origin("arm", HINGE)])
    model = build_model(_unit_instance(sub))
    turning = [j for j in model.joints if j.jtype == "revolute"]
    assert len(turning) == 1
    assert np.allclose(np.abs(turning[0].axis), Z)


def _signature(graph):
    model = build_model(graph)
    return sorted((j.jtype, () if j.axis is None
                   else tuple(np.round(np.abs(j.axis), 6)))
                  for j in model.joints)


def _shuffled(sub, seed, rename):
    rng = random.Random(seed)
    data = sub.model_dump()
    for key in ("components", "edges", "ground"):
        rng.shuffle(data[key])
    rng.shuffle(data["origin"]["edges"])
    for e in data["origin"]["edges"]:
        rng.shuffle(e["mates"])
    out = SubGraph.model_validate(data)
    if not rename:
        return out
    text = out.model_dump_json()
    for old, new in rename.items():
        text = text.replace(f'"{old}', f'"tmp_{new}')
    return SubGraph.model_validate_json(text.replace('"tmp_', '"'))


@pytest.mark.parametrize("seed", range(4))
def test_order_and_names_do_not_change_the_tree(seed):
    sub = _unit([_to_origin("base", THREE_PLANES),
                 _to_origin("plate", THREE_PLANES),
                 _to_origin("arm", HINGE)],
                components=("base", "arm", "plate"))
    want = _signature(_unit_instance(sub))
    names = ["base", "arm", "plate"]
    perm = list(itertools.permutations(["zeta", "alpha", "mid"]))[seed]
    shuffled = _shuffled(sub, seed, dict(zip(names, perm)))
    graph = _unit_instance(shuffled)
    for g in graph.edges[0].mates:
        g.owners = ["stand-1", f"unit-1/{dict(zip(names, perm))['base']}"]
    assert _signature(graph) == want
    assert ("revolute", (0.0, 0.0, 1.0)) in want


def test_a_graph_saved_without_the_field_saves_as_before(tmp_path):
    graph = _top(_unit([_to_origin("base", THREE_PLANES)]))
    old = graph.model_copy(update={"origin": None})
    path = tmp_path / "graph.json"
    old.save(str(path))
    text = path.read_text(encoding="utf-8")
    assert '"origin"' not in text
    graph.save(str(path))
    assert GraphState.load(str(path)).origin == graph.origin


def test_an_origin_edge_is_a_mate_edge():
    edge = _to_origin("base", THREE_PLANES)
    assert isinstance(edge, MateEdge) and isinstance(edge.mates[0], MateGeo)


# --------------------------------- a mate that was not read is no lock

def _chain(origin, ground=()):
    """base (Fixed) - arm - link - plate, each pair a hinge; plate and
    cover also have a mate to a component the unit does not list."""
    names = ("base", "arm", "link", "plate", "cover")
    edges = [_edge(a, b, [conc([0.05 * i, 0, 0], Z),
                          coinc_planes([0.05 * i, 0, 0.05], Z)])
             for i, (a, b) in enumerate(itertools.pairwise(names[:4]),
                                        start=1)]
    sub = _unit([], components=names, fixed=("base",), edges=edges)
    return sub.model_copy(update={"origin": origin, "ground": list(ground)})


def _joints(graph):
    return sorted((j.name, j.jtype, j.parent, j.child,
                   () if j.axis is None else tuple(np.round(j.axis, 6)))
                  for j in build_model(graph).joints)


def test_a_part_with_only_an_unread_mate_locks_no_hinge():
    sub = _chain(OriginMates(unresolved=["plate", "cover"]))
    assert level_anchors(sub) == ("base", "plate", "cover")
    got = _joints(_unit_instance(sub))
    assert [j[1] for j in got].count("revolute") == 3
    # what the same graph gave before the origin mates were recorded
    old = _chain(None, ground=["cover", "plate"])
    assert got == _joints(_unit_instance(old))


def test_an_unread_mate_beside_a_real_origin_mate_locks_no_hinge():
    sub = _chain(OriginMates(
        edges=[_to_origin("plate", [coinc_planes(O, Z)])],
        unresolved=["plate", "cover"]))
    got = _joints(_unit_instance(sub))
    assert [j[1] for j in got].count("revolute") == 3


class _Raising:
    """A mate entity whose ReferenceComponent cannot be read."""

    def __init__(self, etype, point, direction):
        self.ReferenceType = etype
        self.EntityParams = [*point, *direction, 0.01]

    @property
    def ReferenceComponent(self):
        raise OSError("cannot read")


@pytest.mark.parametrize("second", ["root", "two_roots", "raises"])
@pytest.mark.parametrize("ghost_returns", [False, True])
def test_an_origin_mate_is_returned_by_one_component_only(
        com, capsys, second, ghost_returns):
    # ``ghost`` is in GetComponents, but not listed (suppressed, say):
    # SolidWorks names the root as the owner of its entities
    arm = SimpleNamespace(Name2="arm")
    ghost = SimpleNamespace(Name2="ghost-1")
    p = [0.1, 0, 0]
    first = (_entity(ROOT, PLANE, p, Z) if second == "two_roots"
             else _entity(arm, PLANE, p, Z))
    other = (_Raising(PLANE, p, Z) if second == "raises"
             else _entity(ROOT, PLANE, p, Z))
    mate = _com_mate(0, first, other)
    arm.GetMates = lambda: [mate]
    ghost.GetMates = lambda: [mate] if ghost_returns else []
    for parts in ([arm, ghost], [ghost, arm]):
        origin, unresolved = {}, set()
        _adjacency, ground = _read(parts, ["arm"], origin, unresolved)
        assert ground == {"arm"}                   # as before
        if ghost_returns:
            assert (origin, unresolved) == ({}, {"arm"})
            assert "ghost-1" in capsys.readouterr().out
        else:
            assert list(origin) == ["arm"] and unresolved == set()


# ------------------- a unit whose origin holds nothing hangs from ``ground``

_MATE_LESS = ("cover", "label", "badge")


def _loose_unit(order=None):
    """A unit Fixed in its robot and expanded: ``frame`` has only a parallel
    mate to the unit's origin, ``axle`` two distance mates; neither is held.
    ``hub`` turns on the axle and carries ``plate`` and ``cap``; ``cover``,
    ``label`` and ``badge`` have no mates at all."""
    at = {"axle": (0, 0, 0), "frame": (0.05, 0, 0), "hub": (0, 0, 0.02),
          "plate": (0, 0.05, 0.02), "cap": (0, -0.05, 0.02),
          "cover": (0.1, 0, 0), "label": (0.1, 0.05, 0),
          "badge": (0.1, -0.05, 0)}
    comps = [_comp(n, n, xyz=at[n]) for n in order or at]

    def bolted(a, b):
        p = np.asarray(at[b], float)
        return _edge(a, b, dup(conc(p, Z), conc(p + np.array([0.01, 0, 0]), Z),
                               coinc_planes(p, Z)))
    edges = [_edge("axle", "hub", HINGE), bolted("hub", "plate"),
             bolted("hub", "cap"), _edge("frame", "axle", [coinc_planes(O, X)])]
    origin = OriginMates(edges=[
        _to_origin("frame", [para_planes(Z)]),
        _to_origin("axle", [dist_planes(O, X), dist_planes(O, Y)])])
    return SubGraph(components=comps, edges=edges,
                    ground=["axle", "frame"], origin=origin)


def _fixed_unit(sub):
    inst = _comp("unit-1", "unit_1", xyz=(0.1, 0, 0), sub=True,
                 path="X:/fake/unit.SLDASM")
    inst.fixed = True
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=[inst], ground=["unit-1"],
                      subassemblies={"X:/fake/unit.SLDASM": sub})


def _hung(graph):
    """The root link, and the parent of each mate-less part's link."""
    model = build_model(graph)
    parent = {j.child: j.parent for j in model.joints}
    return model.base_link, {n: parent.get(f"unit_1__{n}") for n in _MATE_LESS}


def test_a_unit_its_origin_holds_nothing_hangs_from_its_ground():
    sub = _loose_unit()
    # nothing held, nothing Fixed: the parts mated to the origin, all of
    # them, in the unit's component order
    assert level_anchors(sub) == ("axle", "frame")
    assert level_anchors(_loose_unit(reversed(_loose_unit_names()))) == (
        "frame", "axle")
    graph = _fixed_unit(sub)
    # the root and the hosts of the mate-less parts are those ``ground``
    # alone gives
    old = _fixed_unit(sub.model_copy(update={"origin": None}))
    assert _hung(graph) == _hung(old)
    # the two loosely mated parts are not locked together, and the hub
    # still turns on the axle
    _comps, adjacency, _ground = from_graph(graph)
    pair = adjacency[frozenset(("unit-1/axle", "unit-1/frame"))]
    assert "LOCK" not in pair["types"]
    hinge = [j for j in build_model(graph).joints if j.child == "unit_1__hub"]
    assert [j.jtype for j in hinge] == ["revolute"]


def test_a_hinge_on_a_part_beside_a_loose_anchor_turns():
    """``frame`` and ``arm`` each have one plane mate to the origin, and
    ``arm`` turns on ``frame``.  Neither is held: both hold the level, and
    holding it locks neither to the other, so the hinge stays a hinge."""
    comps = [_comp("frame", "frame"), _comp("arm", "arm", xyz=(0.05, 0, 0))]
    sub = SubGraph(
        components=comps, edges=[_edge("frame", "arm", HINGE)],
        ground=["arm", "frame"],
        origin=OriginMates(edges=[
            _to_origin("frame", [coinc_planes(O, Z)]),
            _to_origin("arm", [coinc_planes(O, Z)])]))
    assert level_anchors(sub) == ("frame", "arm")
    assert _joint_types(build_model(_top(sub))) == ["revolute"]
    # the same inside an expanded unit, which a fixed joint mounts
    assert _joint_types(build_model(_unit_instance(sub))) == [
        "fixed", "revolute"]


def _loose_unit_names():
    return [c.name for c in _loose_unit().components]


@pytest.mark.parametrize("seed", range(4))
def test_a_loose_unit_hangs_as_ground_alone_hangs_it_in_any_order(seed):
    """In any component order, the joints are those of the same unit
    without the origin mates and with the same ``ground``, but for the
    lock ``ground`` alone puts between the two loosely mated parts."""
    names = _loose_unit_names()
    random.Random(seed).shuffle(names)
    sub = _loose_unit(names)
    new = _fixed_unit(sub)
    old = _fixed_unit(sub.model_copy(update={"origin": None}))
    assert _hung(new) == _hung(old)
    got, want = _joints(new), _joints(old)
    assert [j for j in got if "frame" not in j[0]] == [
        j for j in want if "frame" not in j[0]]
