"""The relation of two rigid groups is decided once, from all mates between them.

A rebuild from the generated joints.yaml reads the same merged relation as
the first build (no extra loop closure), and edges that each read fixed but
together leave exactly one clear motion make one moving joint -- unless a
lock mate holds one of them, or the motion is not clear.
"""
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from sw2robot.exporter import jointcfg
from sw2robot.exporter import report as _report
from sw2robot.exporter.mate_relation import MERGED_INTO, mate_relation
from sw2robot.exporter.model import build_model
from sw2robot.exporter.modelparts.solver import (
    AssemblyMotions,
    _demote_globally_locked,
)
from sw2robot.exporter.modelparts.tree import _merge_group_edges
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    LimitJoint,
    MateEdge,
    MateGeo,
)

CYL, PLANE = 4, 3
ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted(p.parent for p in ROOT.glob("examples/*/*.joints.yaml")
                  if (p.parent / "graph.json").is_file())
MOVING = ("revolute", "continuous", "prismatic")


def _comp(name, xyz=(0, 0, 0), fixed=False):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(
        name=name, link_name=name, part_path=f"{name}.SLDPRT",
        is_subassembly=False, world=[float(x) for x in w.flatten()],
        fixed=fixed)


def _geo(mtype, ents, radius=0.002):
    return MateGeo(type=mtype, etypes=[e[0] for e in ents],
                   points=[list(map(float, e[1])) for e in ents],
                   dirs=[list(map(float, e[2])) for e in ents],
                   radii=[radius if e[0] == CYL else None for e in ents])


def _edge(a, b, mates):
    return MateEdge(a=a, b=b, types=[m.type for m in mates], mates=mates)


def _face(p, n):
    return _geo("COINCIDENT", [(PLANE, p, n), (PLANE, p, n)])


def _bolted(a, b, at):
    """``b`` screwed onto ``a``: two screw holes along z and a seat face."""
    x, y, z = at
    z_ = [0.0, 0.0, 1.0]
    return _edge(a, b, [
        _geo("CONCENTRIC", [(CYL, [x, y, z], z_), (CYL, [x, y, z], z_)]),
        _geo("CONCENTRIC", [(CYL, [x + 0.04, y, z], z_),
                            (CYL, [x + 0.04, y, z], z_)]),
        _face([x, y, z], z_)])


def _graph(comps, edges, limits=()):
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=comps, edges=edges, ground=["base"],
                      limit_joints=list(limits), base="base")


def _slide(side_on="arm", extra=()):
    """A plate on the base's top face, its side face on a part ``side_on``."""
    comps = [_comp("base", fixed=True), _comp("arm", (0, 0.05, 0)),
             _comp("plate", (0, 0.02, 0.01))]
    edges = [_bolted("base", "arm", (0.0, 0.05, 0.0)),
             _edge("plate", "base", [_face([0, 0, 0.01], [0, 0, 1])]),
             _edge("plate", side_on, [_face([0, 0.04, 0.02], [0, 1, 0])])]
    edges.extend(extra)
    return _graph(comps, edges)


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        return fn(*a, **kw), out.getvalue()


def _rebuild(model, graph, tmp_path):
    path = tmp_path / "j.yaml"
    jointcfg.write_template(model, str(path))
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    return _quiet(build_model, graph, config=cfg)[0]


def _shape(model):
    return sorted((j.parent, j.child, j.jtype) for j in model.joints)


def _closures(model):
    return [(c["link_a"], c["link_b"])
            for c in (model.loop_closures or {}).get("closures", [])]


def _moving(model):
    return [j for j in model.joints if j.jtype in MOVING]


def test_face_on_a_bolted_part_still_slides(tmp_path):
    graph = _slide()
    model, log = _quiet(build_model, graph)
    moving = _moving(model)
    assert [j.jtype for j in moving] == ["prismatic"]
    assert abs(abs(float(np.dot(moving[0].axis, [1, 0, 0]))) - 1) < 1e-6
    assert "merged mates" in log and "COINCIDENT" in log
    again = _rebuild(model, graph, tmp_path)
    assert _shape(again) == _shape(model)
    assert _closures(again) == _closures(model)


def test_three_edges_leave_one_slide(tmp_path):
    # a second side contact on the base: three edges, still one motion
    graph = _slide(extra=[
        _edge("plate", "base", [_face([0, 0, 0.01], [0, 0, 1]),
                                _face([0.03, 0.04, 0.02], [0, 1, 0])])])
    graph.edges.pop(1)
    model = _quiet(build_model, graph)[0]
    assert [j.jtype for j in _moving(model)] == ["prismatic"]
    assert _shape(_rebuild(model, graph, tmp_path)) == _shape(model)


@pytest.mark.parametrize("extra", [
    # an end face too: nothing moves
    [_edge("plate", "arm", [_face([0, 0.04, 0.02], [0, 1, 0]),
                            _face([0.05, 0.04, 0.02], [1, 0, 0])])],
])
def test_edges_that_leave_no_motion_stay_fixed(extra):
    graph = _slide(extra=extra)
    graph.edges.pop(2)
    model = _quiet(build_model, graph)[0]
    assert _moving(model) == []


def test_edges_that_leave_two_motions_stay_fixed():
    # both faces horizontal: the plate slides two ways and turns
    comps = [_comp("base", fixed=True), _comp("arm", (0, 0.05, 0)),
             _comp("plate", (0, 0.02, 0.01))]
    graph = _graph(comps, [
        _bolted("base", "arm", (0.0, 0.05, 0.0)),
        _edge("plate", "base", [_face([0, 0, 0.01], [0, 0, 1])]),
        _edge("plate", "arm", [_face([0, 0.05, 0.01], [0, 0, 1])])])
    model = _quiet(build_model, graph)[0]
    assert _moving(model) == []


def _relation_inputs(side_normal, side_types=("COINCIDENT",)):
    """edge / adjacency / tied for {base, arm} -- plate, read alone fixed."""
    def mates(p, n):
        return [{"type": "COINCIDENT", "etypes": [PLANE, PLANE],
                 "points": [p, p], "dirs": [n, n], "radii": [None, None]}]
    tied = frozenset(("base", "arm"))
    bottom = frozenset(("base", "plate"))
    side = frozenset(("arm", "plate"))
    adjacency = {
        tied: {"types": ["LOCK"], "mates": [
            {"type": "LOCK", "etypes": [], "points": [], "dirs": [],
             "radii": [], "owners": []}]},
        bottom: {"types": ["COINCIDENT"],
                 "mates": mates([0, 0, 0.01], [0, 0, 1])},
        side: {"types": list(side_types),
               "mates": mates([0, 0.04, 0.02], side_normal)},
    }
    edge = {k: mate_relation(r).joint for k, r in adjacency.items()}
    return edge, adjacency, {tied}, side


def _open_fixed(edge, adjacency):
    return {k for k in edge
            if mate_relation(adjacency[k]).fixed_for_want_of_mates}


def _motions(edge, adjacency):
    """What the whole assembly lets the parts do, from the global solve."""
    comps = [SimpleNamespace(name=n, part_path=f"{n}.SLDPRT")
             for n in sorted({n for k in edge for n in k})]
    return _quiet(_demote_globally_locked, comps, adjacency, edge)[0][1]


def test_merge_reads_two_fixed_edges_as_one_slide():
    edge, adjacency, tied, side = _relation_inputs([0, 1, 0])
    motions = _motions(edge, adjacency)
    assert _quiet(_merge_group_edges, edge, adjacency, tied,
                  _open_fixed(edge, adjacency), motions)[0] == 1
    assert sorted(j[0] for j in edge.values()) == \
        ["fixed", "fixed", "prismatic"]


def test_a_locked_edge_is_never_merged():
    edge, adjacency, tied, side = _relation_inputs(
        [0, 1, 0], side_types=("COINCIDENT", "LOCK"))
    before = dict(edge)
    motions = _motions(edge, adjacency)
    assert _quiet(_merge_group_edges, edge, adjacency, tied,
                  _open_fixed(edge, adjacency), motions)[0] == 0
    assert edge == before
    assert not any(MERGED_INTO in r for r in adjacency.values())


def test_a_near_singular_direction_does_not_merge():
    # the side face is all but parallel to the top face: the set leaves one
    # motion only by a hair
    n = np.array([0.0, 2e-5, 1.0])
    edge, adjacency, tied, side = _relation_inputs(list(n / np.linalg.norm(n)))
    before = dict(edge)
    motions = _motions(edge, adjacency)
    assert _quiet(_merge_group_edges, edge, adjacency, tied,
                  _open_fixed(edge, adjacency), motions)[0] == 0
    assert edge == before


def _ram_stage():
    """A ram in the base's bore (concentric only), the plate screwed to the
    ram, a flat on the plate parallel to the arm bolted to the base, and a
    limit mate between plate and base."""
    x = [1.0, 0.0, 0.0]
    y = [0.0, 1.0, 0.0]
    comps = [_comp("base", fixed=True), _comp("arm", (0, 0.05, 0)),
             _comp("ram", (0.02, 0, 0)), _comp("plate", (0.06, 0, 0))]
    edges = [
        _bolted("base", "arm", (0.0, 0.05, 0.0)),
        _edge("ram", "base", [
            _geo("CONCENTRIC", [(CYL, [0, 0, 0], x), (CYL, [0, 0, 0], x)])]),
        _edge("plate", "ram", [_lock_geo()]),
        _edge("plate", "arm", [
            _geo("PARALLEL", [(PLANE, [0.06, 0.04, 0], y),
                              (PLANE, [0.0, 0.04, 0], y)])]),
        _edge("plate", "base", [
            _geo("DISTANCE", [(PLANE, [0.06, 0, 0], x),
                              (PLANE, [0.0, 0, 0], x)])]),
    ]
    limit = LimitJoint(a="plate", b="base", type="prismatic",
                       axis_point=[0.06, 0.0, 0.0], axis_dir=x,
                       lower=-0.06, upper=0.06)
    return _graph(comps, edges, [limit])


def _lock_geo():
    return MateGeo(type="LOCK", etypes=[], points=[], dirs=[], radii=[])


def test_rebuild_from_rows_reads_the_merged_relation(tmp_path):
    graph = _ram_stage()
    model, log = _quiet(build_model, graph)
    assert "merged mates" in log
    assert [j.jtype for j in _moving(model)] == ["prismatic"]
    again = _rebuild(model, graph, tmp_path)
    assert _shape(again) == _shape(model)
    assert _closures(again) == _closures(model)
    assert ("base_link", "ram") not in _closures(again)


X = [1.0, 0.0, 0.0]


def _bearing(a, b, at, radius):
    """``a`` turns in ``b`` about the x axis through ``at``."""
    return _edge(a, b, [_geo("CONCENTRIC", [(CYL, at, X), (CYL, at, X)],
                             radius)])


def _unit(collar):
    """A housing with two bearings bolted on, a shaft in the large one and,
    with ``collar``, a collar in the small one coaxial with it; otherwise
    the shaft rides both.  Each turning part has a face on the housing.

    The small bearing's edge is a support bearing of the shaft's joint, so
    the build fixes it as a decision, not for want of mates.
    """
    names = ["housing", "b1", "b2", "shaft"] + (["collar"] if collar else [])
    comps = [_comp(f"unit/{n}", fixed=n == "housing") for n in names]
    edges = [_bolted("unit/housing", "unit/b1", (0.0, 0.0, 0.0)),
             _bolted("unit/housing", "unit/b2", (0.05, 0.0, 0.0)),
             _bearing("unit/shaft", "unit/b1", [0, 0, 0], 0.01),
             _edge("unit/shaft", "unit/housing", [_face([-0.01, 0, 0], X)])]
    if collar:
        edges += [_bearing("unit/collar", "unit/b2", [0.05, 0, 0], 0.005),
                  _edge("unit/collar", "unit/housing",
                        [_face([0.06, 0, 0], X)])]
    else:
        edges.append(_bearing("unit/shaft", "unit/b2", [0.05, 0, 0], 0.005))
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=comps, edges=edges, ground=["unit/housing"],
                      limit_joints=[], base="unit/housing")


def _notes(model):
    return " ".join(j.geo_note or "" for j in model.joints)


@pytest.mark.parametrize("collar", [False, True], ids=["shaft", "collar"])
def test_a_support_bearing_is_not_merged_into_a_second_joint(collar,
                                                             tmp_path):
    # shaft: the support is among the shaft's own edges, next to its moving
    # one; collar: an under-constrained face and the support bearing join
    # the collar to the housing, together leaving the turn the shaft's joint
    # already carries -- the support's weld is an answer, not a gap
    graph = _unit(collar)
    model, log = _quiet(build_model, graph)
    assert ("coaxial support bearing" in _notes(model)) == collar
    assert [j.jtype for j in _moving(model)] == ["revolute"]
    assert "merged mates" not in log
    again = _rebuild(model, graph, tmp_path)
    assert _shape(again) == _shape(model)
    assert _closures(again) == _closures(model)


def test_an_idle_spinner_stays_fixed(tmp_path):
    # two standoffs pinned between the base and the plate: each only spins
    # about its own axis, so the build welds them, and the plate's two
    # edges through them stay fixed
    z = [0.0, 0.0, 1.0]
    comps = [_comp("base", fixed=True), _comp("plate", (0, 0, 0.03)),
             _comp("s1", (0, 0, 0.01)), _comp("s2", (0.05, 0, 0.01))]
    edges = []
    for s, x in (("s1", 0.0), ("s2", 0.05)):
        for part, h in (("base", 0.0), ("plate", 0.03)):
            edges.append(_edge(s, part, [
                _geo("CONCENTRIC", [(CYL, [x, 0, 0], z), (CYL, [x, 0, 0], z)],
                     0.004),
                _face([x, 0, h], z)]))
    graph = _graph(comps, edges)
    model, log = _quiet(build_model, graph)
    assert "only spin" in log
    assert _moving(model) == []
    again = _rebuild(model, graph, tmp_path)
    assert _shape(again) == _shape(model)
    assert _closures(again) == _closures(model)


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda p: p.name)
def test_first_build_equals_rebuild_on_examples(example, tmp_path):
    graph = GraphState.model_validate_json(
        (example / "graph.json").read_text(encoding="utf-8"))
    model = _quiet(build_model, graph)[0]
    again = _rebuild(model, graph, tmp_path)
    assert _shape(again) == _shape(model)
    assert _closures(again) == _closures(model)


# -- the assembly as a whole must let a merged pair move ---------------------
#
# Two parts of different sub-assembly instances joined by plane-only edges:
# the global solve leaves such resting contacts out, so only the question
# asked at the merge, with the left-out mates counted, sees what blocks them.

POINT = 0
Y = [0.0, 1.0, 0.0]
Z = [0.0, 0.0, 1.0]


def _pin_point(a, b, at):
    return _edge(a, b, [_geo("COINCIDENT", [(POINT, at, Z), (POINT, at, Z)])])


def _guided(turn=False, stop=None):
    """``cart/plate`` on ``frame/base`` and ``frame/arm`` bolted together.

    Without ``turn`` the plate's bottom face is on the base and its side
    face on the arm: one slide along x.  With ``turn`` a point of the plate
    is held on the base and its bottom face on the arm: one turn about z.
    ``stop`` adds a path that blocks that motion: ``"part"`` a block held on
    the base by two faces (it slides along y) and touching the plate's end
    face; ``"unit"`` the same through a foot and a finger that a lock mate
    holds together, as a sub-assembly holds its fixed parts.
    """
    base, arm, plate = "frame/base", "frame/arm", "cart/plate"
    comps = [_comp(base, fixed=True), _comp(arm, (0, 0.05, 0)),
             _comp(plate, (0, 0.02, 0.01))]
    edges = [_bolted(base, arm, (0.0, 0.05, 0.0))]
    if turn:
        edges += [_pin_point(plate, base, [0.0, 0.0, 0.01]),
                  _edge(plate, arm, [_face([0, 0.05, 0.01], Z)])]
    else:
        edges += [_edge(plate, base, [_face([0, 0, 0.01], Z)]),
                  _edge(plate, arm, [_face([0, 0.04, 0.02], Y)])]
    if stop:
        foot = "stop/block" if stop == "part" else "stop/foot"
        touch = "stop/block" if stop == "part" else "stop/finger"
        comps.append(_comp(foot, (0.06, 0.02, 0.0)))
        edges.append(_edge(foot, base, [_face([0.06, 0.02, 0.0], Z),
                                        _face([0.08, 0.02, 0.0], X)]))
        if stop == "unit":
            comps.append(_comp(touch, (0.06, 0.02, 0.02)))
            edges.append(_edge(touch, foot, [_lock_geo()]))
        edges.append(_edge(plate, touch, [_face([0.05, 0.02, 0.01], X)]))
    return _graph(comps, edges)


def _plate_joint(model):
    return next(j.jtype for j in model.joints if j.child == "cart/plate")


@pytest.mark.parametrize("turn, stop, want", [
    (False, None, "prismatic"),       # (b) nothing blocks the slide
    (False, "part", "fixed"),         # (a) a plane-only path blocks it
    (False, "unit", "fixed"),         # (c) the path goes through a locked unit
    (True, None, "revolute"),
    (True, "part", "fixed"),          # (d) the rest blocks the turn
], ids=["slide", "slide-blocked", "slide-blocked-by-unit", "turn",
        "turn-blocked"])
def test_merged_pair_moves_only_when_the_assembly_lets_it(turn, stop, want,
                                                          tmp_path):
    graph = _guided(turn, stop)
    with _report.collecting() as notes:
        model, log = _quiet(build_model, graph)
    assert _plate_joint(model) == want
    kept = [n.message for n in notes if "kept fixed" in n.message]
    if want == "fixed":
        assert "merged mates" not in log
        assert len(kept) == 1 and "cart/plate" in kept[0]
    else:
        assert "merged mates" in log and not kept
    # (e) the rebuild from the generated rows reads the same
    again = _rebuild(model, graph, tmp_path)
    assert _shape(again) == _shape(model)
    assert _closures(again) == _closures(model)


def test_without_a_solve_the_pair_stays_fixed():
    edge, adjacency, tied, side = _relation_inputs([0, 1, 0])
    before = dict(edge)
    with _report.collecting() as notes:
        merged = _quiet(_merge_group_edges, edge, adjacency, tied,
                        _open_fixed(edge, adjacency), AssemblyMotions())[0]
    assert merged == 0
    assert edge == before
    assert [n.message for n in notes if "global solve did not run"
            in n.message]
