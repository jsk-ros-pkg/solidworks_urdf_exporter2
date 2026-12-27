"""A slide the whole assembly's mates hold still is fixed; a hinge is warned.

The global solve leaves some mates out (resting contacts between two
sub-assembly instances, clocking mates).  A pair only those hold still kept
its pairwise joint.  Asked once more with every mate counted
(``AssemblyMotions.pairs_locked``), a locked slide becomes fixed and a locked
hinge stays movable with a build warning.  A stated joint, a coupled slide, a
display pose and a "cannot tell" answer change nothing.
"""
import numpy as np

from sw2robot.exporter import report
from sw2robot.exporter.model import build_model
from sw2robot.exporter.modelparts import solver
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    LimitJoint,
    MateEdge,
    MateGeo,
)

POINT, CYL, PLANE = 0, 4, 3
MOVABLE = ("prismatic", "revolute", "continuous")


def _comp(name, xyz=(0, 0, 0), fixed=False):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(name=name, link_name=name.replace("/", "_"),
                          is_subassembly=False,
                          world=[float(x) for x in w.flatten()], fixed=fixed)


def _geo(mtype, ents):
    """``ents``: list of (entity type, point, direction)."""
    return MateGeo(type=mtype, etypes=[e[0] for e in ents],
                   points=[list(map(float, e[1])) for e in ents],
                   dirs=[list(map(float, e[2])) for e in ents],
                   radii=[None] * len(ents))


def _edge(a, b, mates, **kw):
    return MateEdge(a=a, b=b, types=[m.type for m in mates], mates=mates,
                    **kw)


def _plane(mtype, p, n):
    return _geo(mtype, [(PLANE, p, n), (PLANE, p, n)])


def _bolted(a, b, x):
    """``b`` screwed to ``a`` at ``x``: two holes and a face."""
    holes = [[x - 0.01, 0.0, 0.0], [x + 0.01, 0.0, 0.0]]
    return _edge(a, b, [_geo("CONCENTRIC", [(CYL, h, [0, 0, 1])] * 2)
                        for h in holes]
                 + [_plane("COINCIDENT", [x, 0.0, 0.0], [0, 0, 1])])


def _rail(a, b):
    """``b`` slides along z on ``a``: two planes, 1 DOF pure translation."""
    return _edge(a, b, [_plane("COINCIDENT", [0, 0, 0], [1, 0, 0]),
                        _plane("DISTANCE", [0, 0, 0], [0, 1, 0])])


def _bore(a, b):
    """``b`` turns about z on ``a``: a concentric bore and a face."""
    return _edge(a, b, [_geo("CONCENTRIC", [(CYL, [0, 0, 0], [0, 0, 1])] * 2),
                        _plane("COINCIDENT", [0, 0, 0], [0, 0, 1])],
                 axis_point=[0.0, 0.0, 0.0], axis_dir=[0.0, 0.0, 1.0])


def _guide(a, b, x=0.0):
    """``b`` on a round rod of ``a`` along z at ``x``, clocked by a parallel
    face: a lone concentric slide the global solve promotes when it is
    free."""
    return _edge(a, b, [_geo("CONCENTRIC", [(CYL, [x, 0, 0], [0, 0, 1])] * 2),
                        _plane("PARALLEL", [x, 0, 0], [1, 0, 0])],
                 axis_point=[x, 0.0, 0.0], axis_dir=[0.0, 0.0, 1.0])


def _stop(mates):
    """The resting contact between the stop (in the ``frame`` instance) and
    the plate (in the ``unit`` instance): a COINCIDENT-only edge between two
    sub-assembly instances, which the global solve leaves out."""
    return _edge("frame/stop", "unit/plate", mates)


def _graph(joint, stop=None, **kw):
    comps = [_comp("unit/base", fixed=True), _comp("unit/plate", (0, 0, 0.1)),
             _comp("frame/stop", (0.2, 0, 0))]
    edges = [joint("unit/base", "unit/plate"),
             _bolted("unit/base", "frame/stop", 0.2)]
    if stop is not None:
        edges.append(_stop(stop))
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=comps, edges=edges, ground=["unit/base"],
                      **kw)


# the plate's face on the stop: holds the slide along z
FACE_Z = [_plane("COINCIDENT", [0.2, 0.0, 0.1], [0, 0, 1])]
# a face on the stop off the axis: holds the turn about z
FACE_X = [_plane("COINCIDENT", [0.2, 0.05, 0.1], [1, 0, 0])]


def _plate(model):
    joints = [j for j in model.joints if j.child == "unit/plate"
              or j.child == "unit_plate"]
    assert len(joints) == 1
    return joints[0]


def _check_tree(model):
    # every link but the root keeps exactly one parent joint
    children = [j.child for j in model.joints]
    assert len(children) == len(set(children)) == 2


def test_slide_locked_by_a_left_out_contact_is_fixed():
    model = build_model(_graph(_rail, FACE_Z))
    _check_tree(model)
    j = _plate(model)
    assert j.jtype == "fixed"


def test_slide_without_the_contact_stays_prismatic():
    model = build_model(_graph(_rail))
    _check_tree(model)
    assert _plate(model).jtype == "prismatic"


def test_promoted_concentric_slide_locked_by_the_contact_is_fixed():
    assert _plate(build_model(_graph(_guide))).jtype == "prismatic"
    model = build_model(_graph(_guide, FACE_Z))
    _check_tree(model)
    assert _plate(model).jtype == "fixed"


def test_twin_rails_one_locked_by_the_contact(capsys):
    # two parallel rods of the base carry the plate and the arm; the stop
    # holds the plate.  The plate's slide is fixed and leaves the promoted
    # slides: the twin-rail step sees the arm's alone
    arm = "unit/arm"
    g = _graph(_guide, FACE_Z)
    g.components.append(_comp(arm, (0.1, 0, 0.1)))
    g.edges.append(_guide("unit/base", arm, 0.1))
    model = build_model(g)
    assert _plate(model).jtype == "fixed"
    assert [j.jtype for j in model.joints
            if j.child in (arm, "unit_arm")] == ["prismatic"]
    out = capsys.readouterr().out
    assert "1 concentric slide(s) are FREE" in out
    assert "1 slide(s) the mates of the whole assembly lock" in out


def test_hinge_locked_by_the_contact_stays_revolute_and_is_warned():
    with report.collecting() as notes:
        model = build_model(_graph(_bore, FACE_X))
    assert _plate(model).jtype in ("revolute", "continuous")
    held = [n for n in notes if "hold it still" in n.message]
    assert len(held) == 1 and "unit/plate" in held[0].message


def test_hinge_not_held_is_not_warned():
    with report.collecting() as notes:
        build_model(_graph(_bore))
    assert not [n for n in notes if "hold it still" in n.message]


def test_many_held_hinges_are_summarised(monkeypatch):
    monkeypatch.setattr(solver, "_HELD_HINGES_LISTED", 0)
    with report.collecting() as notes:
        build_model(_graph(_bore, FACE_X))
    held = [n for n in notes if "hold" in n.message and "still" in n.message]
    assert len(held) == 1 and held[0].message.startswith("1 hinges")


def test_slide_held_only_by_a_display_pose_stays_prismatic():
    # an arm hinged on the base about x drives the plate: its tip point lies
    # on the plate's z face.  A PARALLEL-only edge holds the arm's turn (a
    # display pose), and through the loop the slide: it stays movable
    arm = "unit/arm"
    g = _graph(_rail)
    g.components.append(_comp(arm))
    g.edges += [
        _edge("unit/base", arm,
              [_geo("CONCENTRIC", [(CYL, [0, 0, 0], [1, 0, 0])] * 2),
               _plane("COINCIDENT", [0, 0, 0], [1, 0, 0])],
              axis_point=[0.0, 0.0, 0.0], axis_dir=[1.0, 0.0, 0.0]),
        _edge(arm, "unit/plate",
              [_geo("COINCIDENT", [(POINT, [0, 0.1, 0.1], [0, 0, 1]),
                                   (PLANE, [0, 0.1, 0.1], [0, 0, 1])])]),
        _edge("frame/stop", arm, [_plane("PARALLEL", [0, 0, 0], [0, 1, 0])]),
    ]
    model = build_model(g)
    assert _plate(model).jtype == "prismatic"


def test_locked_slide_with_a_limit_mate_is_kept():
    lj = LimitJoint(a="unit/base", b="unit/plate", type="prismatic",
                    axis_point=[0, 0, 0.1], axis_dir=[0, 0, 1],
                    lower=0.0, upper=0.05)
    model = build_model(_graph(_rail, FACE_Z, limit_joints=[lj]))
    assert _plate(model).jtype == "prismatic"


def test_locked_slide_set_in_joints_yaml_is_kept():
    config = {"joints": [{"parent": "unit/base", "child": "unit/plate",
                          "type": "prismatic", "axis_dir": [0, 0, 1]}]}
    model = build_model(_graph(_rail, FACE_Z), config=config)
    assert _plate(model).jtype == "prismatic"


def test_cannot_tell_keeps_the_slide(monkeypatch):
    def unsure(self, pairs):
        return dict.fromkeys(pairs, (None, "test: unsure"))
    monkeypatch.setattr(solver.AssemblyMotions, "pairs_locked", unsure)
    model = build_model(_graph(_rail, FACE_Z))
    assert _plate(model).jtype == "prismatic"


def test_locked_slide_in_a_rack_coupling_is_kept():
    # a pinion turning on the base drives the plate through a rack mate
    pinion = "unit/pinion"
    g = _graph(_rail, FACE_Z)
    g.components.append(_comp(pinion, (0, 0.05, 0.1)))
    g.edges += [
        _edge("unit/base", pinion,
              [_geo("CONCENTRIC", [(CYL, [0, 0.05, 0], [1, 0, 0])] * 2),
               _plane("COINCIDENT", [0, 0.05, 0], [1, 0, 0])],
              axis_point=[0.0, 0.05, 0.0], axis_dir=[1.0, 0.0, 0.0]),
        _edge(pinion, "unit/plate",
              [_geo("RACKPINION", [(CYL, [0, 0.05, 0.1], [1, 0, 0]),
                                   (PLANE, [0, 0, 0.1], [0, 0, 1])])]),
    ]
    model = build_model(g)
    assert _plate(model).jtype == "prismatic"


def _twin_graph(locked):
    """``unit/plate`` slides on the base; ``copy/plate``, the same part,
    rests on the base by one face (under-constrained, fixed) and so takes
    its twin's slide.  With ``locked``, two faces of the ``frame`` instance
    hold it: COINCIDENT-only edges between instances, left out of the solve.
    """
    g = _graph(_rail)
    for c in g.components:
        if c.name.endswith("/plate"):
            c.part_path = "plate.SLDPRT"
    copy = _comp("copy/plate", (0.0, 0.3, 0.1))
    copy.part_path = "plate.SLDPRT"
    g.components += [copy, _comp("frame/cap", (0.0, 0.3, 0.2))]
    g.edges += [
        _edge("unit/base", "copy/plate",
              [_plane("COINCIDENT", [0, 0.3, 0.1], [1, 0, 0])]),
        _bolted("unit/base", "frame/cap", 0.0),
    ]
    if locked:
        g.edges += [
            _edge("frame/stop", "copy/plate",
                  [_plane("COINCIDENT", [0, 0.3, 0.1], [0, 1, 0])]),
            _edge("frame/cap", "copy/plate",
                  [_plane("COINCIDENT", [0, 0.3, 0.2], [0, 0, 1])]),
        ]
    return g


def _copy(model):
    return [j for j in model.joints if j.child in ("copy/plate", "copy_plate")]


def test_mirrored_slide_on_a_free_copy_is_kept():
    joints = _copy(build_model(_twin_graph(locked=False)))
    assert [j.jtype for j in joints] == ["prismatic"]


def test_mirrored_slide_on_a_copy_the_mates_lock_stays_fixed():
    model = build_model(_twin_graph(locked=True))
    assert _plate(model).jtype == "prismatic"
    joints = _copy(model)
    assert [j.jtype for j in joints] == ["fixed"]
    assert "lock the two parts" in joints[0].geo_note


def _contact_rail(a, b, normals):
    """``b`` rests on ``a`` by two faces (COINCIDENT only): one slide, along
    the line both faces hold.  Between two sub-assembly instances the global
    solve leaves the edge out."""
    return _edge(a, b, [_plane("COINCIDENT", [0, 0, 0], n) for n in normals])


def _hinge_graph(ring):
    """A bearing bolted to the base; a holder turning on the bearing about
    z.  The base also holds the holder by a slide edge the global solve
    leaves out (``ring == 1``), or by two through a middle part
    (``ring == 2``), along different lines: the mates lock them all."""
    comps = [_comp("unit/base", fixed=True), _comp("unit/bearing", (0.1, 0, 0)),
             _comp("arm/holder", (0, 0, 0.1))]
    edges = [_bolted("unit/base", "unit/bearing", 0.1),
             _bore("unit/bearing", "arm/holder")]
    if ring == 1:
        edges.append(_contact_rail("unit/base", "arm/holder",
                                   [[1, 0, 0], [0, 1, 0]]))
    else:
        comps.append(_comp("link/middle", (0, 0.1, 0.1)))
        edges += [_contact_rail("unit/base", "link/middle",
                                [[1, 0, 0], [0, 1, 0]]),
                  _contact_rail("link/middle", "arm/holder",
                                [[0, 1, 0], [0, 0, 1]])]
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=comps, edges=edges, ground=["unit/base"])


def _kept_hinge(model):
    types = {j.child.replace("_", "/"): (j.jtype, j.parent.replace("_", "/"))
             for j in model.joints}
    assert types["arm/holder"][0] in ("revolute", "continuous")
    assert types["arm/holder"][1] == "unit/bearing"
    assert "prismatic" not in [t for t, _ in types.values()]
    return types


def test_locked_slide_never_takes_the_hinge_away():
    # welding the slide would put the holder into the base's rigid group and
    # drop the hinge; the slide is left as a loop closure instead
    with report.collecting() as notes:
        model = build_model(_hinge_graph(ring=1))
    _kept_hinge(model)
    assert len(model.joints) == 2
    held = [n for n in notes if "hold it still" in n.message]
    assert len(held) == 1 and "arm/holder" in held[0].message


def test_ring_of_two_locked_slides_keeps_the_hinge():
    types = _kept_hinge(build_model(_hinge_graph(ring=2)))
    assert types["link/middle"][0] == "fixed"


def test_welds_keeping_hinges_decides_the_ring_as_a_whole():
    hinge = frozenset(("bearing", "holder"))
    s1, s2 = frozenset(("base", "middle")), frozenset(("middle", "holder"))
    bolt = frozenset(("base", "bearing"))
    edge = {bolt: ("fixed", None, ""),
            hinge: ("revolute", ([0, 0, 0], [0, 0, 1]), ""),
            s1: ("fixed", None, ""), s2: ("fixed", None, "")}
    assert solver._welds_keeping_hinges(edge, {s1, s2}, {bolt}) == set()
    # each slide alone closes no ring through the hinge
    assert solver._welds_keeping_hinges(edge, {s1}, {bolt}) == {s1}
    # without the hinge the ring welds
    edge[hinge] = ("fixed", None, "")
    assert solver._welds_keeping_hinges(edge, {s1, s2}, {bolt, hinge}) \
        == {s1, s2}
