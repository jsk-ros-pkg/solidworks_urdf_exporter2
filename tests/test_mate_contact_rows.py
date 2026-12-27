"""Three readings of a mate that must say what the mate holds.

- a point held on a plane: the row acts at the point, not at the plane's
  reference point (which is anywhere on the plane); a plane on a plane
  reads the same wherever its row acts; a ball TANGENT to a plane keeps
  one row, at its centre, and rolls about any axis; a point at the
  turning point of its path about a hinge holds the hinge (second order);
- a LOCK between two copies of one part makes them one body in the whole-
  assembly solve, as a LOCK between two different parts does;
- a limit mate is never fixed as a coaxial "support bearing", and a slide is
  no duplicate of a hinge on its line.
"""
import numpy as np
import pytest
from test_classify_geo import O, X, Y, Z, coinc_planes, conc, dup, mate

from sw2robot.exporter.mate_relation import _mate_rows
from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    LimitJoint,
    MateEdge,
    MateGeo,
    SubGraph,
)

PLANE, POINT, CYL = 3, 0, 4
MOVING = ("revolute", "continuous", "prismatic")


def _comp(name, xyz=(0, 0, 0), path=None, sub=False, fixed=False):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(name=name, link_name=name.replace("-", "_"),
                          part_path=path or f"{name}.SLDPRT",
                          is_subassembly=sub, fixed=fixed,
                          world=[float(x) for x in w.flatten()])


def _edge(a, b, mates_, owners=None):
    geos = []
    for m in mates_:
        g = MateGeo(**m)
        if owners:
            g.owners = list(owners)
        geos.append(g)
    ax = next(((m["points"][0], m["dirs"][0]) for m in mates_
               if m["type"] == "CONCENTRIC"), None)
    return MateEdge(a=a, b=b, types=[m["type"] for m in mates_],
                    axis_point=ax[0] if ax else None,
                    axis_dir=ax[1] if ax else None, mates=geos)


def _joint(model, a, b):
    names = {n.replace("/", "__").replace("-", "_") for n in (a, b)}
    for j in model.joints:
        if {j.parent, j.child} == names:
            return j
    raise AssertionError(f"no joint between {a} and {b}: "
                         f"{[(j.parent, j.child) for j in model.joints]}")


# -- 1. a point held on a plane -------------------------------------------

HINGE_P = [0.082, 0.079, 0.0]
POINT_P = [-0.018, 0.069, 0.0]


def _point_on_plane_graph(plane_ref, mtype="COINCIDENT"):
    """``arm`` hinged to ``base`` about z through HINGE_P; a point of ``arm``
    held on a plane of ``base`` with normal x.  The hinge cannot turn."""
    hinge = dup(conc(HINGE_P, Z), coinc_planes(HINGE_P, Z))
    pin = dup(mate(mtype, [(POINT, POINT_P, [0, 0, 0]),
                           (PLANE, plane_ref, X)]))
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[_comp("base-1", fixed=True), _comp("arm-1")],
        edges=[_edge("base-1", "arm-1", hinge + pin)], ground=["base-1"])


def test_point_on_plane_row_acts_at_the_point():
    for ref in ([-0.018, 0.079, 0.0], [-0.018, 0.069, 0.0],
                [-0.018, -0.5, 0.3]):
        model = build_model(_point_on_plane_graph(ref))
        assert _joint(model, "base-1", "arm-1").jtype == "fixed", ref


def test_point_on_plane_row_does_not_depend_on_the_plane_point():
    def rows(ref, mtype):
        m = mate(mtype, [(POINT, POINT_P, [0, 0, 0]), (PLANE, ref, X)])
        return np.array(_mate_rows(m, [], set()))
    for mtype in ("COINCIDENT", "DISTANCE"):
        a = rows([-0.018, 0.079, 0.0], mtype)
        b = rows([-0.018, 0.9, -0.4], mtype)
        assert np.allclose(a, b), mtype


def _motions(rows):
    """The twists ``rows`` leave free, as a projector (basis-free)."""
    _, sv, vt = np.linalg.svd(np.array(rows, float))
    null = vt[int((sv > 1e-9).sum()):]
    return null.T @ null


BALL = [0.02, 0.2, 0.1]          # a ball of radius 0.02 on the plate x = 0


def _tangent_rows(ref, etype=5, point=BALL, face_first=False):
    # SolidWorks records a direction on a sphere too
    ents = [(PLANE, ref, X), (etype, point, X)]
    m = mate("TANGENT", ents[::-1] if face_first else ents)
    return np.array(_mate_rows(m, [], set()))


def _turn_about(w, c):
    """The twist (omega, v at the origin) of a turn about ``w`` through
    ``c``."""
    w = np.asarray(w, float)
    return np.concatenate([w, np.cross(c, w)])


def test_ball_tangent_to_a_plate_rolls_wherever_the_plane_point_is():
    # TANGENT alone: the ball only cannot leave the plate -- 5 freedoms,
    # every turn about its centre among them, wherever on the plate the
    # plane's reference point is recorded
    for ref, face_first in (([0.0, 0.0, 0.0], False),
                            ([0.0, -0.7, 0.4], False),
                            ([0.0, 0.2, 0.1], False),
                            ([0.0, -0.7, 0.4], True)):
        rows = _tangent_rows(ref, face_first=face_first)
        assert len(rows) == 1, ref
        kept = _motions(rows)
        assert np.trace(kept) == pytest.approx(5.0), ref
        for w in (X, Y, Z):
            tw = _turn_about(w, BALL)
            assert np.allclose(kept @ tw, tw), (ref, w)
        # and it cannot leave the plate
        assert not np.allclose(kept @ np.r_[0, 0, 0, 1, 0, 0],
                               np.r_[0, 0, 0, 1, 0, 0])


@pytest.mark.parametrize("etype", [6, 7, 11, 20, None])
def test_other_faces_tangent_to_a_plane_keep_one_row(etype):
    # the record gives no contact point for these faces: the one row stays
    # at the plane's reference point
    rows = _tangent_rows([0.0, -0.7, 0.4], etype)
    assert len(rows) == 1
    assert np.allclose(rows[0], np.r_[np.cross([0.0, -0.7, 0.4], X), X])


def test_plane_on_plane_keeps_three_rows():
    for mtype in ("COINCIDENT", "DISTANCE"):
        m = mate(mtype, [(PLANE, O, X), (PLANE, [0.0, 0.3, 0.1], X)])
        assert len(_mate_rows(m, [], set())) == 3, mtype


# -- 2. LOCK between two copies of one part -------------------------------

def _locked_pair_graph(same_part):
    """``link-1`` and ``link-2`` locked together, ``plate`` hinged to each
    about parallel z axes 0.1 apart: ``plate`` cannot turn."""
    pa = "link.SLDPRT" if same_part else "link1.SLDPRT"
    pb = "link.SLDPRT" if same_part else "link2.SLDPRT"
    lock = {"type": "LOCK", "etypes": [], "points": [], "dirs": [],
            "radii": []}
    p1, p2 = [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[_comp("link-1", path=pa, fixed=True),
                    _comp("link-2", path=pb, xyz=(0.1, 0, 0)),
                    _comp("plate-1", xyz=(0.05, 0, 0.01))],
        edges=[_edge("link-1", "link-2", dup(lock)),
               _edge("link-1", "plate-1",
                     dup(conc(p1, Z), coinc_planes(p1, Z))),
               _edge("link-2", "plate-1",
                     dup(conc(p2, Z), coinc_planes(p2, Z)))],
        ground=["link-1"])


def test_lock_between_copies_of_one_part_holds_like_between_two_parts():
    for same in (False, True):
        model = build_model(_locked_pair_graph(same))
        moving = [j for j in model.joints if j.jtype in MOVING]
        assert not moving, (same, [(j.name, j.jtype) for j in moving])


def test_a_lock_the_build_adds_between_copies_stays_out():
    # only a LOCK mate of the CAD makes two copies one body; a lock the
    # build adds between them stays out of the solve, as before
    from sw2robot.exporter.modelparts.records import _edge_rec, _lock_record
    from sw2robot.exporter.modelparts.solver import _demote_globally_locked
    g = _locked_pair_graph(True)
    adjacency = {frozenset((e.a, e.b)): _edge_rec(e) for e in g.edges}
    lock = frozenset(("link-1", "link-2"))
    hinge = frozenset(("link-1", "plate-1"))

    def hinge_after(rec):
        adj = {**adjacency, lock: rec}
        edge = {k: ("fixed", None, "geo: lock") if k == lock else
                ("revolute", ([0.0, 0.0, 0.0], Z), "geo: hinge") for k in adj}
        _demote_globally_locked(g.components, adj, edge)
        return edge[hinge][0]
    assert hinge_after(adjacency[lock]) == "fixed"
    assert hinge_after(_lock_record()) == "revolute"


# -- 3. a limit mate is no coaxial support bearing ------------------------

SUB = "X:/fake/unit.SLDASM"


def _unit():
    """``base`` (grounded), ``plate`` turning about z through the origin,
    ``arm`` sliding along z with a distance limit."""
    hinge = dup(dict(conc(O, Z), radii=[0.01, 0.01]), coinc_planes(O, Z))
    slide = dup(dict(conc(O, Z), radii=[0.004, 0.004]),
                mate("PARALLEL", [(PLANE, O, Y), (PLANE, O, Y)]))
    limit = LimitJoint(a="arm-1", b="base-1", type="prismatic",
                       axis_point=[0.0, 0.0, 0.0], axis_dir=Z,
                       lower=-0.01, upper=0.01,
                       a_owner="arm-1", b_owner="base-1")
    comps = [_comp("base-1", fixed=True), _comp("plate-1", xyz=(0, 0, 0.01)),
             _comp("arm-1", xyz=(0, 0, 0.02))]
    edges = [_edge("base-1", "plate-1", hinge),
             _edge("base-1", "arm-1", slide)]
    return comps, edges, limit


def test_limit_slide_survives_as_flexible_subassembly():
    comps, edges, limit = _unit()
    alone = build_model(GraphState(
        robot_name="t", source_assembly="t.SLDASM", components=comps,
        edges=edges, ground=["base-1"], limit_joints=[limit]))
    assert _joint(alone, "base-1", "arm-1").jtype == "prismatic"

    comps, edges, limit = _unit()
    inst = _comp("unit-1", xyz=(0.1, 0, 0), path=SUB, sub=True)
    mount = _edge("frame-1", "unit-1",
                  dup(conc([0.11, 0, 0], Z), conc([0.09, 0, 0], Z),
                      coinc_planes([0.1, 0, 0], Z)),
                  owners=["frame-1", "unit-1/base-1"])
    g = GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[_comp("frame-1", fixed=True), inst], edges=[mount],
        ground=["frame-1"],
        subassemblies={SUB: SubGraph(components=comps, edges=edges,
                                     ground=["base-1"],
                                     limit_joints=[limit])})
    model = build_model(g)
    slide = _joint(model, "unit-1/base-1", "unit-1/arm-1")
    assert slide.jtype == "prismatic", slide.geo_note
    assert _joint(model, "unit-1/base-1", "unit-1/plate-1").jtype in MOVING


def test_a_limit_hinge_is_never_a_support_bearing():
    from sw2robot.exporter.modelparts.solver import _demote_coaxial_duplicates
    ax = ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    big, small = (frozenset(("u-1/base-1", "u-1/plate-1")),
                  frozenset(("u-1/base-1", "u-1/arm-1")))
    edge = {big: ("revolute", ax, "geo"), small: ("revolute", ax, "limit")}
    adjacency = {big: {"mates": [dict(conc(O, Z), radii=[0.01, 0.01])]},
                 small: {"mates": [dict(conc(O, Z), radii=[0.004, 0.004])],
                         "limit_joint": {"type": "revolute", "axis": ax}}}
    demoted = _demote_coaxial_duplicates(edge, adjacency)
    # the limit hinge stays; the larger hinge on its line between other
    # parts is kept as the rule always kept it
    assert edge[small][0] == "revolute"
    assert edge[big][0] == "revolute"
    assert not demoted


def test_point_at_the_turning_point_of_its_path_holds_the_hinge():
    # ``arm`` hinged to ``base`` about x; a point of ``arm`` 0.01 off the
    # axis held on a plane of ``base`` with normal y: at first order it moves
    # along the plane, at the second it leaves it -- the hinge cannot turn
    def graph(point, normal):
        hinge = dup(conc(O, X), coinc_planes(O, X))
        pin = dup(mate("COINCIDENT", [(POINT, point, [1, 0, 0]),
                                      (PLANE, [0.0, point[1], 0.05], normal)]))
        return GraphState(
            robot_name="t", source_assembly="t.SLDASM",
            components=[_comp("base-1", fixed=True), _comp("arm-1")],
            edges=[_edge("base-1", "arm-1", hinge + pin)],
            ground=["base-1"])
    held = build_model(graph([0.0, 0.01, 0.0], Y))
    assert _joint(held, "base-1", "arm-1").jtype == "fixed"
    # the same point on the axis itself does not move: the hinge turns
    free = build_model(graph([0.0, 0.0, 0.0], Y))
    assert _joint(free, "base-1", "arm-1").jtype in MOVING
