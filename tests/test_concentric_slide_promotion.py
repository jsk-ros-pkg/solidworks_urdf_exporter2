"""A concentric axial slide that the GLOBAL solve proves free is a prismatic.

classify_edge_geo welds a lone concentric-axis slide to fixed because, edge on
its own, a linear guide and a bolt's unmodelled face contact look identical (see
test_classify_geo.test_servo_mount_concentric_plus_perp_parallel_is_fixed).  The
assembly-wide twist solve CAN tell them apart: if the pair still slides freely
along that axis once every mate is accounted for, it is a real prismatic -- the
3D printer's Z gantry riding its rails.  These tests pin that promotion (and the
twin-rail carriage welding) so it cannot silently regress.
"""
import numpy as np

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import ComponentState, GraphState, MateEdge, MateGeo

CYL, PLANE = 4, 3


def _comp(name, xyz=(0, 0, 0), fixed=False, part_path=None):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(
        name=name, link_name=name.replace(" ", "_"), part_path=part_path,
        is_subassembly=False, world=[float(x) for x in w.flatten()],
        fixed=fixed)


def _geo(mtype, ents):
    """ents: list of (etype, point, dir)."""
    return MateGeo(type=mtype,
                   etypes=[e[0] for e in ents],
                   points=[list(map(float, e[1])) for e in ents],
                   dirs=[list(map(float, e[2])) for e in ents],
                   radii=[None] * len(ents))


def _conc_z(a, b, p):
    return MateEdge(a=a, b=b, types=["CONCENTRIC", "PARALLEL"],
                    axis_point=list(map(float, p)), axis_dir=[0.0, 0.0, 1.0],
                    mates=[_geo("CONCENTRIC", [(CYL, p, [0, 0, 1]),
                                              (CYL, p, [0, 0, 1])]),
                           _geo("PARALLEL", [(PLANE, p, [1, 0, 0]),
                                            (PLANE, p, [1, 0, 0])])])


def _graph(comps, edges, ground):
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=comps, edges=edges, ground=ground)


def test_free_concentric_slide_becomes_prismatic():
    # frame (grounded) + carriage held ONLY by a concentric Z + perpendicular
    # parallel -> nothing pins Z -> the global solve promotes it to prismatic
    frame = _comp("frame", fixed=True)
    car = _comp("carriage", (0, 0, 0.1))
    g = _graph([frame, car], [_conc_z("frame", "carriage", [0, 0, 0])],
               ground=["frame"])
    model = build_model(g)
    j = next(j for j in model.joints if j.child == "carriage")
    assert j.jtype == "prismatic"
    assert abs(abs(np.dot(j.axis, [0, 0, 1])) - 1.0) < 1e-6


def test_locked_concentric_slide_stays_fixed():
    # same, but a COINCIDENT plane with a Z normal pins the axial position ->
    # the global solve finds no motion -> it must stay fixed (NOT promoted)
    frame = _comp("frame", fixed=True)
    car = _comp("carriage", (0, 0, 0.1))
    e = _conc_z("frame", "carriage", [0, 0, 0])
    e.mates.append(_geo("COINCIDENT", [(PLANE, [0, 0, 0], [0, 0, 1]),
                                       (PLANE, [0, 0, 0], [0, 0, 1])]))
    e.types.append("COINCIDENT")
    g = _graph([frame, car], [e], ground=["frame"])
    model = build_model(g)
    j = next(j for j in model.joints if j.child == "carriage")
    assert j.jtype == "fixed"


def test_twin_rails_collapse_to_one_carriage_one_dof():
    # two rail holders (SAME part) each concentric-Z to the frame and tied to
    # each other: ONE slide DOF, the other rail welded rigidly into the carriage
    frame = _comp("frame", fixed=True)
    railA = _comp("rail-1", (0.1, 0, 0.1), part_path="rail.SLDPRT")
    railB = _comp("rail-2", (-0.1, 0, 0.1), part_path="rail.SLDPRT")
    edges = [
        _conc_z("frame", "rail-1", [0.1, 0, 0]),
        _conc_z("frame", "rail-2", [-0.1, 0, 0]),
        MateEdge(a="rail-1", b="rail-2", types=["WIDTH", "WIDTH"],
                 axis_point=None, axis_dir=None,
                 mates=[_geo("WIDTH", [(PLANE, [0, 0, 0.1], [1, 0, 0]),
                                       (PLANE, [0, 0, 0.1], [1, 0, 0])])]),
    ]
    g = _graph([frame, railA, railB], edges, ground=["frame"])
    model = build_model(g)
    prism = [j for j in model.joints if j.jtype == "prismatic"]
    assert len(prism) == 1                      # one carriage, one slide DOF
    # the other rail is fixed into the carriage (rides the single slide)
    other = next(j for j in model.joints if j.child in ("rail-1", "rail-2")
                 and j.jtype != "prismatic")
    assert other.jtype == "fixed"


def _bolted_z(a, b, holes, face_z):
    """``b`` screwed to ``a``: two concentric screw holes and a face."""
    mates = [_geo("CONCENTRIC", [(CYL, h, [0, 0, 1]), (CYL, h, [0, 0, 1])])
             for h in holes]
    mates.append(_geo("COINCIDENT", [(PLANE, [*holes[0][:2], face_z],
                                      [0, 0, 1]),
                                     (PLANE, [*holes[0][:2], face_z],
                                      [0, 0, 1])]))
    return MateEdge(a=a, b=b, types=["CONCENTRIC"] * len(holes)
                    + ["COINCIDENT"], axis_point=None, axis_dir=None,
                    mates=mates)


def _bore_z(a, b, p):
    """``b``'s bore concentric to ``a``'s round rod, and nothing else."""
    return MateEdge(a=a, b=b, types=["CONCENTRIC"],
                    axis_point=list(map(float, p)), axis_dir=[0.0, 0.0, 1.0],
                    mates=[_geo("CONCENTRIC", [(CYL, p, [0, 0, 1]),
                                              (CYL, p, [0, 0, 1])])])


def _two_rod_stage():
    """A base, two rods bolted to it 60 mm apart, a carriage on both."""
    base = _comp("base", fixed=True)
    rods = [_comp("rod-1", (-0.03, 0.0, 0.0), part_path="rod.SLDPRT"),
            _comp("rod-2", (0.03, 0.0, 0.0), part_path="rod.SLDPRT")]
    car = _comp("carriage", (0.0, 0.0, 0.08))
    edges = []
    for rod, x in zip(("rod-1", "rod-2"), (-0.03, 0.03)):
        edges.append(_bolted_z("base", rod, [[x - 0.008, 0.0, 0.0],
                                             [x + 0.008, 0.0, 0.0]], 0.0))
        edges.append(_bore_z(rod, "carriage", [x, 0.0, 0.08]))
    return _graph([base, *rods, car], edges, ground=["base"])


def test_carriage_on_two_round_rods_slides_along_them():
    # each bore alone lets the carriage turn about and slide along its rod;
    # together the two rods block the turn and leave only the slide
    model = build_model(_two_rod_stage())
    joints = [j for j in model.joints if j.child == "carriage"]
    assert len(joints) == 1
    j = joints[0]
    assert j.jtype == "prismatic"
    assert np.allclose(j.axis, [0, 0, 1]) or np.allclose(j.axis, [0, 0, -1])
    assert [jj.jtype for jj in model.joints].count("revolute") == 0


def test_carriage_on_one_round_rod_still_turns():
    # one rod alone: the carriage can turn about it (and slide), so the
    # pair keeps its hinge
    base = _comp("base", fixed=True)
    rod = _comp("rod-1", (-0.03, 0.0, 0.0))
    car = _comp("carriage", (0.0, 0.0, 0.08))
    g = _graph([base, rod, car],
               [_bolted_z("base", "rod-1", [[-0.038, 0.0, 0.0],
                                            [-0.022, 0.0, 0.0]], 0.0),
                _bore_z("rod-1", "carriage", [-0.03, 0.0, 0.08])],
               ground=["base"])
    model = build_model(g)
    j = next(j for j in model.joints if j.child == "carriage")
    assert j.jtype == "revolute"


def _two_rod_stage_with(bore_mates):
    """The two-rod stage with each bore's mates replaced by ``bore_mates(p)``."""
    g = _two_rod_stage()
    for e in g.edges:
        if "carriage" in (e.a, e.b):
            p = e.axis_point
            e.mates = bore_mates(p)
            e.types = [m.type for m in e.mates]
    return g


def test_ball_joints_on_two_rods_do_not_slide():
    # a concentric mate between spheres pins a centre: the direction it is
    # read with is a placeholder, and the slide "along" it is not a motion
    sphere = 5
    g = _two_rod_stage_with(lambda p: [
        _geo("CONCENTRIC", [(sphere, p, [0, 1, 0]), (sphere, p, [0, 1, 0])])])
    model = build_model(g)
    assert all(j.jtype != "prismatic" for j in model.joints)


def test_an_unmodelled_mate_on_a_bore_keeps_it_from_sliding():
    # a mate the analysis does not model may be what holds the slide
    g = _two_rod_stage_with(lambda p: [
        _geo("CONCENTRIC", [(CYL, p, [0, 0, 1]), (CYL, p, [0, 0, 1])]),
        _geo("PROFILECENTER", [(6, p, [1, 0, 0]), (6, p, [1, 0, 0])])])
    model = build_model(g)
    assert all(j.jtype != "prismatic" for j in model.joints)


def _stop_on_carriage(g, n_rods=2):
    """Put a stop under the carriage: a block bolted to the base, the same
    part as the carriage, whose top face meets the carriage's bottom face.

    The face mate joins two instances of one part and has no concentric, so
    the global solve leaves it out as a clocking mate; SolidWorks counts it.
    """
    car = next(c for c in g.components if c.name == "carriage")
    car.part_path = "block.SLDPRT"
    g.components.append(_comp("stop", (0.0, 0.05, 0.0),
                              part_path="block.SLDPRT"))
    g.edges.append(_bolted_z("base", "stop", [[-0.005, 0.05, 0.0],
                                              [0.005, 0.05, 0.0]], 0.0))
    g.edges.append(MateEdge(
        a="stop", b="carriage", types=["COINCIDENT"], axis_point=None,
        axis_dir=None,
        mates=[_geo("COINCIDENT", [(PLANE, [0.0, 0.05, 0.06], [0, 0, 1]),
                                   (PLANE, [0.0, 0.05, 0.06], [0, 0, -1])])]))
    return g


def test_carriage_on_two_rods_held_by_a_left_out_face_is_fixed():
    # the rods block the turn; the face on the stop, a mate the global solve
    # leaves out, holds the slide: nothing moves the carriage
    model = build_model(_stop_on_carriage(_two_rod_stage()))
    assert all(j.jtype not in ("prismatic", "revolute", "continuous")
               for j in model.joints)
    j = next(j for j in model.joints if j.child == "carriage")
    assert j.jtype == "fixed"


def test_carriage_on_one_rod_with_a_left_out_face_still_turns():
    # one rod: nothing blocks the turn, so the left-out face does not decide
    # anything and the pair keeps its hinge
    base = _comp("base", fixed=True)
    rod = _comp("rod-1", (-0.03, 0.0, 0.0))
    car = _comp("carriage", (0.0, 0.0, 0.08))
    g = _graph([base, rod, car],
               [_bolted_z("base", "rod-1", [[-0.038, 0.0, 0.0],
                                            [-0.022, 0.0, 0.0]], 0.0),
                _bore_z("rod-1", "carriage", [-0.03, 0.0, 0.08])],
               ground=["base"])
    model = build_model(_stop_on_carriage(g))
    j = next(j for j in model.joints if j.child == "carriage")
    assert j.jtype == "revolute"
