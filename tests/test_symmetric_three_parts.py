"""A SYMMETRIC mate between three parts couples two joints; by itself it
fixes none, and with the other mates it holds what the CAD holds.

Two jaws slide on rails of a base and a SYMMETRIC mate keeps a face of each
mirror images about the base's mid plane.  The mate used to be read as a
COINCIDENT of its first entity with another, on whatever edge it was filed
under, which locked the slides.  Now :func:`mate_relation.mirror_roles`
decides how such a mate reads, by its geometry and by the parts that own its
entities: two parts about a third's plane is a coupling (a mimic where the
build can state it, a report line where it cannot); two entities of one part
about another's plane is a centred part, read as before.  The global solve
reads the coupling as what it is (:func:`mate_relation.mirror_constraints`):
one jaw held holds the other, and a plane carried by one jaw makes the other
ride it.
"""
import numpy as np
import pytest

from sw2robot.exporter import report
from sw2robot.exporter.mate_relation import (
    classify_edge_geo,
    mirror_roles,
    unmodelled_mates,
)
from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    MateEdge,
    MateGeo,
    SubGraph,
)

POINT, CYL, PLANE = 0, 4, 3


def _comp(name, xyz=(0, 0, 0), fixed=False):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(name=name, link_name=name.replace("/", "_"),
                          is_subassembly=False,
                          world=[float(x) for x in w.flatten()], fixed=fixed)


def _geo(mtype, ents, owners=None):
    return MateGeo(type=mtype, etypes=[e[0] for e in ents],
                   points=[list(map(float, e[1])) for e in ents],
                   dirs=[list(map(float, e[2])) for e in ents],
                   radii=[None] * len(ents), owners=list(owners or []))


def _edge(a, b, mates):
    return MateEdge(a=a, b=b, types=[m.type for m in mates], mates=list(mates))


def _plane(mtype, p, n):
    return _geo(mtype, [(PLANE, p, n), (PLANE, p, n)])


def _rail(a, b, x):
    """``b`` slides along x on ``a``."""
    return [_plane("COINCIDENT", [x, 0, 0], [0, 1, 0]),
            _plane("COINCIDENT", [x, 0, 0], [0, 0, 1])]


def _hinge(a, b, x):
    """``b`` turns about z through ``(x, 0)`` on ``a``."""
    return [_geo("CONCENTRIC", [(CYL, [x, 0, 0], [0, 0, 1])] * 2),
            _plane("COINCIDENT", [x, 0, 0], [0, 0, 1])]


def _symmetric(order=(0, 1, 2), left=None, right=None, kind=PLANE,
               names=("arm", "plate", "base")):
    ents = [left or (kind, [-0.05, 0, 0], [1, 0, 0]),
            right or (kind, [0.05, 0, 0], [-1, 0, 0]),
            (PLANE, [0, 0, 0], [1, 0, 0])]
    return _geo("SYMMETRIC", [ents[i] for i in order],
                [names[i] for i in order])


def _gripper(sym, filed=("jaws",), joint=_rail, prefix="", extra=()):
    base, arm, plate = (prefix + n for n in ("base", "arm", "plate"))
    edges = {"left": _edge(base, arm, joint(base, arm, -0.05)),
             "right": _edge(base, plate, joint(base, plate, 0.05)),
             "jaws": _edge(arm, plate, [])}
    for where in filed:
        edges[where].mates.append(sym)
        edges[where].types.append(sym.type)
    for where, mate in extra:
        edges[where].mates.append(mate)
        edges[where].types.append(mate.type)
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[_comp(base, fixed=True), _comp(arm, (-0.05, 0, 0)),
                    _comp(plate, (0.05, 0, 0))],
        edges=[e for e in edges.values() if e.mates], ground=[base])


def _jaws(model, prefix=""):
    by_child = {j.child: j for j in model.joints}
    return (by_child[(prefix + "arm").replace("/", "_")],
            by_child[(prefix + "plate").replace("/", "_")])


def _assert_mirrored(arm, plate):
    """Moving the master moves the mimic so that the two jaws stay mirror
    images about x = 0."""
    master, follower = (arm, plate) if plate.mimic else (plate, arm)
    assert follower.mimic and follower.mimic["joint"] == master.name
    mult = follower.mimic["multiplier"]
    q = 0.01
    a_m = np.asarray(master.sw_axis_dir, float)
    a_f = np.asarray(follower.sw_axis_dir, float)
    x_m = (-0.05 if master is arm else 0.05) + q * a_m[0]
    x_f = (0.05 if master is arm else -0.05) + mult * q * a_f[0]
    assert x_m + x_f == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("filed", [("jaws",), ("jaws", "left", "right"),
                                   ("left",)])
@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1), (0, 2, 1),
                                   (1, 0, 2)])
def test_jaws_slide_together_wherever_the_mate_is_filed(filed, order):
    model = build_model(_gripper(_symmetric(order), filed))
    arm, plate = _jaws(model)
    assert arm.jtype == plate.jtype == "prismatic"
    assert arm.parent == plate.parent == "base"
    _assert_mirrored(arm, plate)


@pytest.mark.parametrize("normals", [([1, 0, 0], [-1, 0, 0]),
                                     ([-1, 0, 0], [1, 0, 0]),
                                     ([1, 0, 0], [1, 0, 0])])
def test_either_face_direction_couples(normals):
    sym = _symmetric(left=(PLANE, [-0.05, 0.01, 0], normals[0]),
                     right=(PLANE, [0.05, -0.02, 0], normals[1]))
    arm, plate = _jaws(build_model(_gripper(sym)))
    assert arm.jtype == plate.jtype == "prismatic"
    _assert_mirrored(arm, plate)


def test_cylinders_instead_of_faces():
    sym = _symmetric(left=(CYL, [-0.05, 0, 0.01], [0, 1, 0]),
                     right=(CYL, [0.05, 0, -0.03], [0, -1, 0]))
    arm, plate = _jaws(build_model(_gripper(sym)))
    assert arm.jtype == plate.jtype == "prismatic"
    _assert_mirrored(arm, plate)


def test_inside_an_expanded_subassembly():
    names = ("unit/arm", "unit/plate", "unit/base")
    g = _gripper(_symmetric(names=names), prefix="unit/")
    arm, plate = _jaws(build_model(g), "unit/")
    assert arm.jtype == plate.jtype == "prismatic"
    _assert_mirrored(arm, plate)


def test_mirrored_hinged_fingers_turn_opposite():
    sym = _symmetric(left=(PLANE, [-0.05, 0.03, 0], [1, 0, 0]),
                     right=(PLANE, [0.05, 0.03, 0], [-1, 0, 0]))
    arm, plate = _jaws(build_model(_gripper(sym, joint=_hinge)))
    assert arm.jtype != "fixed" and plate.jtype != "fixed"
    follower = plate if plate.mimic else arm
    # a turn about z mirrored in x = 0 is the opposite turn about z
    assert follower.mimic["multiplier"] == pytest.approx(
        -float(np.dot(arm.sw_axis_dir, plate.sw_axis_dir)))


def test_coupling_the_robot_cannot_state_is_reported():
    # a slide along x and one along the diagonal: the faces stay mirror
    # images, the second jaw moves sqrt(2) times as far, which no mimic of
    # a mirrored pair states.  Both stay movable, the mate is listed.  (A
    # hinged plate would not do: its face would tilt off the mirror image
    # of a face that cannot tilt, so the mate holds both.)
    g = _gripper(_symmetric())
    diag = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
    g.edges[1] = _edge("base", "plate",
                       [_plane("COINCIDENT", [0.05, 0, 0], diag),
                        _plane("COINCIDENT", [0.05, 0, 0], [0, 0, 1])])
    with report.collecting() as notes:
        model = build_model(g)
    arm, plate = _jaws(model)
    assert arm.jtype == "prismatic" and plate.jtype != "fixed"
    assert not arm.mimic and not plate.mimic
    assert any("SYMMETRIC" in n.message and "not in the robot" in n.message
               for n in notes)


def test_jaws_locked_by_distance_mates_stay_fixed():
    lock = [("left", _plane("DISTANCE", [-0.05, 0, 0], [1, 0, 0])),
            ("right", _plane("DISTANCE", [0.05, 0, 0], [1, 0, 0]))]
    arm, plate = _jaws(build_model(_gripper(_symmetric(), extra=lock)))
    assert arm.jtype == plate.jtype == "fixed"


def test_three_part_mate_holds_no_pair_and_is_named():
    sym = _symmetric()
    assert mirror_roles(sym)[0] == "coupling"
    assert unmodelled_mates([sym]) == ["SYMMETRIC"]


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
def test_centred_part_reads_as_before(order):
    # both faces on the plate, the plane on the base: the plate is centred
    sym = _symmetric(order, names=("plate", "plate", "base"))
    assert mirror_roles(sym)[0] == "pair"
    jt, _ax, _note = classify_edge_geo(
        [_plane("COINCIDENT", [0, 0, 0], [0, 1, 0]),
         _plane("COINCIDENT", [0, 0, 0], [0, 0, 1]), sym])
    assert jt == "fixed"
    assert unmodelled_mates([sym]) == []


def test_one_jaw_on_the_base_reduces_to_two_parts():
    # the left face belongs to the base itself: the plate's face is held at
    # its mirror image, and the plate's slide is locked
    sym = _symmetric(names=("base", "plate", "base"))
    assert mirror_roles(sym)[0] == "pair"
    g = _gripper(sym, filed=("right",))
    _arm, plate = _jaws(build_model(g))
    assert plate.jtype == "fixed"


def test_width_between_three_parts_is_a_coupling():
    # the width's faces on the two jaws, the tab's on the base
    ents = [(PLANE, [-0.05, 0, 0], [1, 0, 0]), (PLANE, [0.05, 0, 0], [-1, 0, 0]),
            (PLANE, [-0.01, 0, 0], [1, 0, 0]), (PLANE, [0.01, 0, 0], [-1, 0, 0])]
    width = _geo("WIDTH", ents, ["arm", "plate", "base", "base"])
    assert mirror_roles(width)[0] == "coupling"
    arm, plate = _jaws(build_model(_gripper(width, ("jaws", "left", "right"))))
    assert arm.jtype == plate.jtype == "prismatic"
    _assert_mirrored(arm, plate)


def _bolt(a, b, x):
    """``b`` is held on ``a``: three plane coincidents."""
    return [*_rail(a, b, x), _plane("COINCIDENT", [x, 0, 0], [1, 0, 0])]


def _carriage(car_joint, filed, jaws_on="base", owner="car", sym=None):
    """Two jaws mirrored about a plane of a third moving part ``owner``.

    ``car`` slides on (``_rail``) or is bolted to (``_bolt``) the base; the
    jaws slide on ``jaws_on``.  ``filed`` names the edge of the SYMMETRIC
    mate: ``"jaws"`` (arm--plate) or ``"car"`` (arm--owner)."""
    sym = sym or _symmetric(names=("arm", "plate", owner))
    edges = {("base", "car"): car_joint("base", "car", 0.0),
             (jaws_on, "arm"): _rail(jaws_on, "arm", -0.05),
             (jaws_on, "plate"): _rail(jaws_on, "plate", 0.05)}
    comps = [_comp("base", fixed=True), _comp("car"),
             _comp("arm", (-0.05, 0, 0)), _comp("plate", (0.05, 0, 0))]
    if owner == "tab":
        edges[("arm", "tab")] = _bolt("arm", "tab", -0.05)
        comps.append(_comp("tab", (-0.05, 0, 0)))
    pair = ("arm", "plate") if filed == "jaws" else ("arm", owner)
    pair = next((k for k in edges if set(k) == set(pair)), pair)
    edges.setdefault(pair, []).append(sym)
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM", components=comps,
        edges=[_edge(a, b, ms) for (a, b), ms in edges.items()],
        ground=["base"])


def _named(notes):
    return any("SYMMETRIC" in n.message and "not in the robot" in n.message
               for n in notes)


@pytest.mark.parametrize("filed", ["jaws", "car"])
def test_plane_of_a_sliding_carriage_gives_no_mimic(filed):
    # x_plate = 2 x_car - x_arm: two free motions, which no mimic of one
    # jaw on the other states
    with report.collecting() as notes:
        model = build_model(_carriage(_rail, filed))
    by_child = {j.child: j for j in model.joints}
    arm, plate, car = by_child["arm"], by_child["plate"], by_child["car"]
    assert arm.jtype == plate.jtype == car.jtype == "prismatic"
    assert not arm.mimic and not plate.mimic and not car.mimic
    assert _named(notes)


@pytest.mark.parametrize("filed", ["jaws", "car"])
def test_plane_of_a_part_carried_by_a_jaw_gives_no_mimic(filed):
    # the plane rides the arm, so the mirror image of the arm's face does
    # too: two of the three owners are one body, and the plate rides the
    # arm.  Filed on the jaws' pair, that pair is fixed; filed elsewhere,
    # no pair of the tree holds it and the report names the mate.
    with report.collecting() as notes:
        model = build_model(_carriage(_bolt, filed, owner="tab"))
    arm, plate = _jaws(model)
    assert arm.jtype == "prismatic"
    assert not arm.mimic and not plate.mimic
    if filed == "jaws":
        assert (plate.parent, plate.jtype) == ("arm", "fixed")
        assert not _named(notes)
    else:
        assert plate.jtype == "prismatic"
        assert _named(notes)


@pytest.mark.parametrize("filed", ["jaws", "car"])
def test_plane_of_a_carriage_bolted_to_the_base_couples(filed):
    with report.collecting() as notes:
        model = build_model(_carriage(_bolt, filed))
    arm, plate = _jaws(model)
    assert arm.jtype == plate.jtype == "prismatic"
    _assert_mirrored(arm, plate)
    assert (arm.mimic or plate.mimic)["multiplier"] == pytest.approx(-1.0)
    assert not _named(notes)


@pytest.mark.parametrize("filed", ["jaws", "car"])
def test_jaws_on_the_sliding_carriage_that_owns_the_plane_couple(filed):
    model = build_model(_carriage(_rail, filed, jaws_on="car"))
    arm, plate = _jaws(model)
    assert arm.parent == plate.parent == "car"
    assert arm.jtype == plate.jtype == "prismatic"
    _assert_mirrored(arm, plate)
    assert (arm.mimic or plate.mimic)["multiplier"] == pytest.approx(-1.0)


@pytest.mark.parametrize("filed", ["jaws", "car"])
def test_width_about_a_sliding_carriage_gives_no_mimic(filed):
    ents = [(PLANE, [-0.05, 0, 0], [1, 0, 0]), (PLANE, [0.05, 0, 0], [-1, 0, 0]),
            (PLANE, [-0.01, 0, 0], [1, 0, 0]), (PLANE, [0.01, 0, 0], [-1, 0, 0])]
    width = _geo("WIDTH", ents, ["arm", "plate", "car", "car"])
    with report.collecting() as notes:
        model = build_model(_carriage(_rail, filed, sym=width))
    arm, plate = _jaws(model)
    assert arm.jtype == plate.jtype == "prismatic"
    assert not arm.mimic and not plate.mimic
    assert any("WIDTH" in n.message and "not in the robot" in n.message
               for n in notes)


@pytest.mark.parametrize("filed", [("jaws",), ("jaws", "left", "right"),
                                   ("right",)])
@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1)])
def test_one_jaw_held_holds_the_other(filed, order):
    # a Distance mate holds the arm alone; the plate is held only by being
    # the arm's mirror image, which the global solve reads off the mate
    lock = [("left", _plane("DISTANCE", [-0.05, 0, 0], [1, 0, 0]))]
    model = build_model(_gripper(_symmetric(order), filed, extra=lock))
    arm, plate = _jaws(model)
    assert arm.jtype == plate.jtype == "fixed"
    assert not arm.mimic and not plate.mimic


def test_one_hinged_finger_held_holds_the_other():
    sym = _symmetric(left=(PLANE, [-0.05, 0.03, 0], [1, 0, 0]),
                     right=(PLANE, [0.05, 0.03, 0], [-1, 0, 0]))
    # the arm's face lies on a face of the base: the arm cannot turn
    lock = [("left", _plane("COINCIDENT", [-0.05, 0.03, 0], [1, 0, 0]))]
    arm, plate = _jaws(build_model(_gripper(sym, joint=_hinge, extra=lock)))
    assert arm.jtype == plate.jtype == "fixed"


def test_mirror_rows_are_the_slope_of_their_finite_forms():
    # the global solve's rows and the lock probe's residuals of a mate that
    # ties three parts are one condition: the rows are its derivative
    from sw2robot.exporter.mate_relation import mirror_constraints
    from sw2robot.exporter.modelparts.solver import (
        _lock_probe_residual,
        _ProbeForms,
    )
    sym = _symmetric(left=(PLANE, [-0.05, 0.02, 0.01], [0.6, 0.8, 0]),
                     right=(PLANE, [0.05, 0.02, 0.01], [0.6, -0.8, 0]))
    part = {"base": 0, "arm": 1, "plate": 2}
    conds = mirror_constraints(sym)
    assert len(conds) == 3              # two directions, one shift
    for cond in conds:
        row = np.zeros(18)
        terms = []
        for sign, first, second, (r6, form) in cond:
            a, b = part[first], part[second]
            row[6 * a:6 * a + 6] -= sign * r6
            row[6 * b:6 * b + 6] += sign * r6
            if form[0] == "r":
                form = (*form, float(form[1] @ form[2]))
            terms.append((sign, a, b, form))
        forms = _ProbeForms([(terms[0][1], terms[0][2], ("m", tuple(terms)))])
        g, jac = _lock_probe_residual(forms, np.tile(np.eye(3), (3, 1, 1)),
                                      np.zeros((3, 3)), 1.0)
        assert g[0] == pytest.approx(0.0, abs=1e-12)
        # the probe's Jacobian is on world twists of each part, the row on
        # the same twists
        assert jac[0] == pytest.approx(row, abs=1e-12)


# -- a plane of the assembly itself, and where the mate is filed --------------


def _bars():
    """Two bars along x: only the slide along them is left."""
    return [_geo("CONCENTRIC", [(CYL, [0, y, 0], [1, 0, 0])] * 2)
            for y in (0.02, -0.02)]


def _width(one, other, tab):
    """The tab's two faces centred between a face of ``one`` and ``other``."""
    return _geo("WIDTH", [(PLANE, [x, 0, 0], [n, 0, 0]) for x, n in
                          ((0.03, -1), (-0.03, 1), (0.01, 1), (-0.01, -1))],
                [one, other, tab, tab])


CENTRED = {
    "tab on the block": lambda own: _width("base", own, "block"),
    "tab on the base": lambda own: _width("block", own, "base"),
    "symmetric about it": lambda own: _symmetric(
        names=("base", "block", own)),
}


def _on_bars(mate, fixed=True):
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[_comp("base", fixed=fixed), _comp("block")],
        edges=[_edge("base", "block", [*_bars(), mate])],
        ground=["base"] if fixed else [])


@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("owner", ["t", ""])
@pytest.mark.parametrize("case", CENTRED)
def test_a_plane_of_the_assembly_centres_a_block(case, owner, fixed):
    # the owner of the assembly's own plane is the assembly's document
    # (nothing in old records): the plane stands still with the base; where
    # nothing holds the assembly the mate is read on its pair, as before
    model = build_model(_on_bars(CENTRED[case](owner), fixed))
    assert [j.jtype for j in model.joints] == ["fixed"]


def test_a_plane_of_an_expanded_sub_assembly_centres_a_block():
    # a lid hinged in the unit makes the build expand it
    level = _on_bars(_width("base", "unit", "block"))
    sub = SubGraph(components=[*level.components, _comp("lid")],
                   edges=[*level.edges,
                          _edge("base", "lid", _hinge("base", "lid", 0.2))],
                   ground=["base"])
    unit = _comp("unit-1").model_copy(update={
        "is_subassembly": True, "part_path": "X:/fake/unit.SLDASM"})
    mount = _edge("plate", "unit-1", [
        _geo("CONCENTRIC", [(CYL, [x, 0, 0], [0, 0, 1])] * 2,
             ["plate", "unit-1/base"]) for x in (0.1, -0.1)])
    mount.mates.append(_geo("COINCIDENT", [(PLANE, [0, 0, 0], [0, 0, 1])] * 2,
                            ["plate", "unit-1/base"]))
    mount.types.append("COINCIDENT")
    model = build_model(GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[_comp("plate", fixed=True), unit], edges=[mount],
        ground=["plate"], subassemblies={"X:/fake/unit.SLDASM": sub}))
    types = {j.child.split("__")[-1]: j.jtype for j in model.joints}
    assert types["lid"] == "revolute" and types["block"] == "fixed", types


def test_two_jaws_about_the_assembly_s_plane_mirror_each_other():
    sym = _symmetric(names=("arm", "plate", "t"))
    _assert_mirrored(*_jaws(build_model(_gripper(sym))))


@pytest.mark.parametrize("pair", [("wall_a", "block"), ("wall_b", "block"),
                                  ("wall_a", "wall_b")])
def test_the_pair_a_mirror_mate_is_filed_under_carries_no_part(pair):
    # wall A is bolted to the base, wall B and the block slide on it, and one
    # Width mate centres the block between the walls
    model = build_model(GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[_comp("base", fixed=True), _comp("wall_a"),
                    _comp("wall_b"), _comp("block")],
        edges=[_edge("base", "wall_a",
                     [_plane("COINCIDENT", [0.03, 0, 0], n) for n in np.eye(3)]),
               _edge("base", "wall_b", _bars()),
               _edge("base", "block", _bars()),
               _edge(*pair, [_width("wall_a", "wall_b", "block")])],
        ground=["base"]))
    joints = {j.child: (j.parent, j.jtype) for j in model.joints}
    assert joints["wall_a"] == ("base", "fixed")
    assert joints["wall_b"] == joints["block"] == ("base", "prismatic")


@pytest.mark.parametrize("owner", ["t", "unit-1"])
def test_a_plane_of_what_an_expanded_unit_holds_centres_a_block(owner):
    # the plane of the assembly, which the unit holds, or of the unit itself:
    # once the unit is expanded its fixed part owns the plane
    sub = SubGraph(
        components=[_comp("base"), _comp("lid")], ground=["base"],
        edges=[_edge("base", "lid", _hinge("base", "lid", 0.2))])
    unit = _comp("unit-1", fixed=True).model_copy(update={
        "is_subassembly": True, "part_path": "X:/fake/unit.SLDASM"})
    bolted = [_plane("COINCIDENT", [0, 0, 0], n) for n in np.eye(3)]
    for m in bolted:
        m.owners = ["unit-1/base", "plate"]
    model = build_model(GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[unit, _comp("plate"), _comp("block")],
        edges=[_edge("unit-1", "plate", bolted),
               _edge("plate", "block", [*_bars(), _symmetric(
                   names=("plate", "block", owner))])],
        ground=["unit-1"], subassemblies={"X:/fake/unit.SLDASM": sub}))
    types = {j.child.split("__")[-1]: j.jtype for j in model.joints}
    assert types["lid"] == "revolute" and types["block"] == "fixed", types


@pytest.mark.parametrize("owner", ["t", ""])
def test_a_width_face_given_to_the_assembly_does_not_tie_the_holder(owner):
    # SolidWorks gave the horn's second face to the assembly: a hand turning
    # on a hinged arm is centred on the arm, and neither is held by the base
    width = _geo("WIDTH", [(PLANE, [0.1, 0, z], [0, 0, n]) for z, n in
                           ((0.03, -1), (-0.03, 1), (0.01, 1), (-0.01, -1))],
                 ["arm", "arm", "hand", owner])
    model = build_model(GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[_comp("base", fixed=True), _comp("arm"), _comp("hand")],
        edges=[_edge("base", "arm", [
                   _geo("CONCENTRIC", [(CYL, [0, 0, 0], [1, 0, 0])] * 2),
                   _plane("COINCIDENT", [0, 0, 0], [1, 0, 0])]),
               _edge("arm", "hand", [
                   _geo("CONCENTRIC", [(CYL, [0.1, 0, 0], [0, 0, 1])] * 2),
                   width])],
        ground=["base"]))
    joints = {frozenset((j.parent, j.child)): j.jtype for j in model.joints}
    assert joints == {frozenset(("base", "arm")): "revolute",
                      frozenset(("arm", "hand")): "revolute"}


# -- an assembly cut into systems (more parts than one solve takes) -----------


@pytest.mark.parametrize("filed", [
    ("wall_a", "wall_b"), ("wall_a", "fan"), ("wall_b", "fan")])
@pytest.mark.parametrize("most", [2, 400])
def test_a_fan_centred_between_two_bolted_walls_stays_fixed(
        filed, most, monkeypatch):
    # the walls are one body with the base, so a mate filed under the two
    # walls is on no edge of any system: it goes with the fan's
    from sw2robot.exporter.modelparts import solver
    monkeypatch.setattr(solver, "_GLOBAL_SOLVE_MAX_BODIES", most)
    bolted = [_plane("COINCIDENT", [0, 0, 0], n) for n in np.eye(3)]
    sides = [_geo("WIDTH", [(PLANE, w * n, -w / abs(w) * n)
                            for w in (0.03, -0.03)]
                  + [(PLANE, t * n, t / abs(t) * n) for t in (0.01, -0.01)],
                  ["wall_a", "wall_a", "fan", "fan"])
             for n in np.eye(3)[1:]]
    edges = {("base", "wall_a"): bolted, ("base", "wall_b"): bolted,
             ("wall_a", "fan"): sides}
    edges[filed] = [*edges.get(filed, []), _width("wall_a", "wall_b", "fan")]
    model = build_model(GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[_comp("base", fixed=True), _comp("wall_a"),
                    _comp("wall_b"), _comp("fan")],
        edges=[_edge(*k, v) for k, v in edges.items()], ground=["base"]))
    assert {j.jtype for j in model.joints} == {"fixed"}


@pytest.mark.parametrize("filed", [("jaws",), ("left",), ("right",)])
@pytest.mark.parametrize("held", [False, True])
def test_cutting_the_assembly_up_keeps_two_jaws_coupled(
        filed, held, monkeypatch):
    from sw2robot.exporter.modelparts import solver
    extra = [("left", _plane("DISTANCE", [-0.05, 0, 0], [1, 0, 0]))] * held
    graph = _gripper(_symmetric(), filed, extra=extra)
    # a cover bolted on: four parts, three bodies
    graph.components.append(_comp("cover"))
    graph.edges.append(_edge("base", "cover", [
        _plane("COINCIDENT", [0, 0, 0], n) for n in np.eye(3)]))
    monkeypatch.setattr(solver, "_GLOBAL_SOLVE_MAX_BODIES", 3)
    arm, plate = _jaws(build_model(graph))
    assert arm.jtype == plate.jtype == ("fixed" if held else "prismatic")


@pytest.mark.parametrize("held", ["bolted", "force_fixed"])
def test_a_block_centred_between_two_walls_of_one_body_slides(held):
    # the walls are one body, so the Width mate is one between that body and
    # the block, which slides along z
    def flat(x, n):
        return _plane("COINCIDENT", x, n)
    bolted = [flat([0, 0, 0], n) for n in np.eye(3)]
    graph = GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[_comp("base", fixed=True), _comp("wall_a"),
                    _comp("wall_b"), _comp("block")],
        edges=[_edge("base", "wall_a", bolted), _edge("base", "wall_b", bolted),
               _edge("base", "block", [flat([0, 0.01, 0], [0, 1, 0])]),
               _edge("wall_a", "block", [_width("wall_a", "wall_b", "block")]),
               _edge("wall_b", "block", [_width("wall_a", "wall_b", "block")]),
               _edge("wall_a", "wall_b", [_width("wall_a", "wall_b",
                                                 "block")])],
        ground=["base"])
    if held != "bolted":
        # the walls only stand on the base: the setting alone holds them
        graph.edges[:2] = [_edge("base", w, [flat([0, 0, 0], [0, 1, 0])])
                           for w in ("wall_a", "wall_b")]
    with report.collecting() as notes:
        model = build_model(graph, config={"force_fixed": [
            ["base", "wall_a"], ["base", "wall_b"]]}
            if held == "force_fixed" else None)
    joint = next(j for j in model.joints if j.child == "block")
    assert joint.jtype == "prismatic"
    assert np.abs(joint.sw_axis_dir) == pytest.approx([0, 0, 1])
    # the slide is what the mate leaves: nothing is missing from the robot
    assert not any("not in the robot" in n.message for n in notes)


def test_a_spacer_on_two_shafts_between_two_walls_stays_fixed():
    # two pins through the spacer hold it, the Width mate centres it: it
    # turns on neither pin, though each pin spins
    def pin(x):
        return _geo("CONCENTRIC", [(CYL, [x, 0, 0], [0, 0, 1])] * 2)
    bolted = [_plane("COINCIDENT", [0, 0, 0], n) for n in np.eye(3)]
    centred = _geo("WIDTH", [(PLANE, [0, 0, z], [0, 0, n]) for z, n in
                             ((0.03, -1), (-0.03, 1), (0.01, 1), (-0.01, -1))],
                   ["wall_a", "wall_b", "spacer", "spacer"])
    rest = _plane("COINCIDENT", [0, 0, 0.03], [0, 0, 1])
    model = build_model(GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[_comp(n, fixed=n == "wall_a") for n in
                    ("wall_a", "wall_b", "spacer", "pin_1", "pin_2")],
        edges=[_edge("wall_a", "wall_b", [*bolted, centred]),
               _edge("wall_a", "pin_1", [pin(0.01), rest]),
               _edge("wall_a", "pin_2", [pin(-0.01), rest]),
               _edge("spacer", "pin_1", [pin(0.01)]),
               _edge("spacer", "pin_2", [pin(-0.01)]),
               _edge("spacer", "wall_a", [centred]),
               _edge("spacer", "wall_b", [centred])],
        ground=["wall_a"]))
    joints = {j.child: (j.parent, j.jtype) for j in model.joints}
    assert joints["spacer"][1] == "fixed"
    assert joints["spacer"][0] in ("wall_a", "wall_b")


def test_the_reading_of_a_mate_follows_its_owners_not_only_its_geometry():
    # the analysis keeps its results by what a mate says; two mates with the
    # same faces on other parts say different things
    three = _width("a", "b", "c").model_dump()
    two = _width("a", "a", "c").model_dump()
    assert classify_edge_geo([three]) != classify_edge_geo([two])
    assert classify_edge_geo([three]) == classify_edge_geo(
        [_width("d", "e", "f").model_dump()])


@pytest.mark.parametrize("also", [(), [("wall_a", "block")]])
def test_walls_held_together_by_the_whole_assembly_are_one_body(also):
    # neither pair of parts holds the walls by itself: wall_b stands on the
    # base, against wall_a's side and on the post.  The Width mate is filed
    # under the walls' own pair, and still leaves the block one slide
    def flat(x, n):
        return _plane("COINCIDENT", x, n)
    bolted = [flat([0, 0, 0], n) for n in np.eye(3)]
    model = build_model(GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[_comp("base", fixed=True), _comp("wall_a"),
                    _comp("wall_b"), _comp("post"), _comp("block")],
        edges=[_edge("base", "wall_a", bolted), _edge("base", "post", bolted),
               _edge("base", "wall_b", [flat([0, 0, 0], [0, 1, 0])]),
               _edge("post", "wall_b", [flat([0, 0, 0], [1, 0, 0]),
                                        flat([0, 0, 0], [0, 0, 1])]),
               _edge("wall_a", "wall_b", [_width("wall_a", "wall_b",
                                                 "block")]),
               _edge("wall_b", "block", [flat([0, 0.01, 0], [0, 1, 0])]),
               # the CAD reads the mate from each part: on this pair alone
               # it says nothing, which is no decision to fix it
               *(_edge(*pair, [_width("wall_a", "wall_b", "block")])
                 for pair in also)],
        ground=["base"]))
    joint = next(j for j in model.joints if j.child == "block")
    assert joint.jtype == "prismatic"
    assert np.abs(joint.sw_axis_dir) == pytest.approx([0, 0, 1])


@pytest.mark.parametrize("held", [False, True])
def test_a_width_mate_centres_a_pin_between_two_faces(held):
    # the pin's axis stays on the mid plane x = 0; with y and z held too the
    # part is fixed, without z it slides along z
    slot = _geo("WIDTH", [(PLANE, [0.03, 0, 0], [-1, 0, 0]),
                          (PLANE, [-0.03, 0, 0], [1, 0, 0]),
                          (CYL, [0, 0, 0], [0, 1, 0])],
                ["base", "base", "bracket"])
    flats = [_plane("COINCIDENT", [0, 0, 0], [0, 1, 0]),
             _plane("PARALLEL", [0, 0, 0], [1, 0, 0])]
    if held:
        flats.append(_plane("COINCIDENT", [0, 0, 0], [0, 0, 1]))
    model = build_model(GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[_comp("base", fixed=True), _comp("bracket")],
        edges=[_edge("base", "bracket", [*flats, slot])], ground=["base"]))
    joint, = model.joints
    assert joint.jtype == ("fixed" if held else "prismatic")
    if not held:
        assert np.abs(joint.sw_axis_dir) == pytest.approx([0, 0, 1])


@pytest.mark.parametrize("bolted", [True, False])
def test_a_unit_with_a_fan_between_its_two_walls_stays_whole(bolted):
    # nothing in the unit moves when its walls are bolted together, so it
    # stays one link; with one wall on a rail it is taken apart
    planes = [_plane("COINCIDENT", [0, 0, 0], n) for n in np.eye(3)]
    sides = [_plane("COINCIDENT", [0, 0, 0], n) for n in np.eye(3)[1:]]
    sub = SubGraph(
        components=[_comp("wall_a", fixed=True), _comp("wall_b"),
                    _comp("fan")],
        edges=[_edge("wall_a", "wall_b",
                     planes if bolted else _rail("wall_a", "wall_b", 0)),
               _edge("wall_a", "fan", [*sides, _width("wall_a", "wall_b",
                                                      "fan")])])
    unit = ComponentState(
        name="unit-1", link_name="unit_1", is_subassembly=True,
        part_path="X:/fake/unit.SLDASM",
        world=[float(x) for x in np.eye(4).flatten()], fixed=False)
    model = build_model(GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[_comp("plate", fixed=True), unit],
        edges=[_edge("plate", "unit-1", planes)],
        ground=["plate"], subassemblies={"X:/fake/unit.SLDASM": sub}))
    assert len(model.joints) == (1 if bolted else 3)
