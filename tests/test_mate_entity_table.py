"""The constraint rows of a mate come from one table, by mate type and the
kinds of its two entities (plane, line or axis, cone, point or sphere).

- every combination the table knows gives the same rows whichever entity
  is listed first, and the rows span what a numeric derivative of the
  mate's own distance or direction equations spans (a circle is read as
  its axis through its centre, and a sphere or a cone on a plane keeps
  the plane's normal, as before);
- a combination it does not know adds no rows and is named;
- the placeholder direction ``(1, 0, 0)`` SolidWorks records on a point or
  a sphere is never read as an axis or a normal.
"""
import numpy as np
import pytest
from test_classify_geo import X, Y, Z, dup, mate

from sw2robot.exporter import report
from sw2robot.exporter.mate_relation import (
    _MATE_TABLE,
    _mate_constraints,
    _mate_rows,
    classify_edge_auto,
    classify_edge_geo,
    mate_axis_line,
)

POINT, LINE, CIRCLE, PLANE, CYL, SPHERE, CONE = 0, 1, 2, 3, 4, 5, 7
KINDS = {PLANE: "plane", LINE: "line", CYL: "cylinder", CIRCLE: "circle",
         CONE: "cone", SPHERE: "sphere", POINT: "point"}
ORDER = ("plane", "line", "cylinder", "circle", "cone", "sphere", "point")
P0 = [0.1, 0.2, 0.3]


# -- the mate's own equations, on the entities sorted by kind ------------

def _perp(d, s):
    d = np.asarray(d, float)
    return s - (s @ d) * d


def _eq_plane_plane(a, b):
    return np.r_[a[2] @ (b[1] - a[1]), np.cross(a[2], b[2])]


def _eq_plane_line(a, b):
    return np.r_[a[2] @ (b[1] - a[1]), a[2] @ b[2]]


def _eq_plane_point(a, b):
    return np.r_[a[2] @ (b[1] - a[1])]


def _eq_line_on_cylinder(r):
    # the line keeps the radius from the axis and stays parallel to it
    def eq(a, b):
        return np.r_[np.linalg.norm(_perp(b[2], a[1] - b[1])) - r,
                     np.cross(b[2], a[2])]
    return eq


def _eq_on_axis(a, b):
    return np.r_[np.cross(a[2], b[1] - a[1]), np.cross(a[2], b[2])]


def _eq_on_axis_fixed_along(a, b):
    return np.r_[_eq_on_axis(a, b), a[2] @ (b[1] - a[1])]


def _eq_lines_apart(a, b):
    # the distance of the two parallel lines, measured from each line's
    # point to the other line, averaged
    return np.r_[(np.linalg.norm(_perp(a[2], b[1] - a[1]))
                  + np.linalg.norm(_perp(b[2], a[1] - b[1]))) / 2.0]


def _eq_crossed_lines_apart(a, b):
    # the distance of two crossed lines along their common normal
    n = np.cross(a[2], b[2])
    return np.r_[abs(n @ (b[1] - a[1])) / np.linalg.norm(n)]


def _eq_point_on_circle(r):
    # the point stays in the circle's plane, at its radius from the axis
    def eq(a, b):
        return np.r_[a[2] @ (b[1] - a[1]),
                     np.linalg.norm(_perp(a[2], b[1] - a[1])) - r]
    return eq


def _eq_point_on_line(a, b):
    return np.cross(a[2], b[1] - a[1])


def _eq_point_from_line(a, b):
    return np.r_[np.linalg.norm(_perp(a[2], b[1] - a[1]))]


def _eq_point_on_point(a, b):
    return b[1] - a[1]


def _eq_point_from_point(a, b):
    return np.r_[np.linalg.norm(b[1] - a[1])]


def _eq_parallel(a, b):
    return np.cross(a[2], b[2])


def _eq_parallel_line_plane(a, b):
    return np.r_[a[2] @ b[2]]


# (mate type, first entity, second entity, equations on the sorted pair);
# the geometry is the saved pose, where the equations hold
CASES = []
for _t in ("COINCIDENT", "DISTANCE", "TANGENT"):
    _gap = 0.0 if _t == "COINCIDENT" else 0.04
    CASES += [
        (_t, (PLANE, P0, Z), (PLANE, [0.4, -0.1, 0.3 + _gap], Z),
         _eq_plane_plane),
        (_t, (PLANE, P0, Z), (LINE, [0.2, 0.1, 0.3 + _gap], X),
         _eq_plane_line),
        (_t, (PLANE, P0, Z), (CYL, [0.2, 0.1, 0.3 + _gap], Y),
         _eq_plane_line),
        (_t, (PLANE, P0, Z), (POINT, [0.2, 0.4, 0.3 + _gap], X),
         _eq_plane_point),
        # a circle is read as its axis through its centre: lying in the
        # plane it keeps its centre's height; standing on it (a wheel), it
        # also keeps its axis level
        (_t, (PLANE, P0, Z), (CIRCLE, [0.2, 0.1, 0.3 + _gap], Z),
         _eq_plane_line),
        (_t, (PLANE, P0, Z), (CIRCLE, [0.2, 0.1, 0.3 + _gap], X),
         _eq_plane_line),
    ]
for _t in ("COINCIDENT", "DISTANCE"):
    _gap = 0.0 if _t == "COINCIDENT" else 0.04
    # a sphere or a cone on a plane keeps the plane's normal, as before.  A
    # sphere's recorded direction is a placeholder the rows do not read;
    # the case gives it the normal only so the equation sees the part turn.
    CASES += [
        (_t, (PLANE, P0, Z), (SPHERE, [0.2, 0.4, 0.3 + _gap], Z),
         _eq_plane_plane),
        (_t, (PLANE, P0, Z), (CONE, [0.2, 0.4, 0.3 + _gap], Z),
         _eq_plane_plane),
    ]
CASES.append(("TANGENT", (PLANE, P0, Z), (SPHERE, [0.2, 0.4, 0.3 + 0.02], X),
              _eq_plane_point))
for _t in ("DISTANCE", "TANGENT"):
    CASES += [
        (_t, (LINE, [0, 0, 0], Z), (LINE, [0.03, 0.015, 0.2], Z),
         _eq_lines_apart),
        (_t, (CYL, [0, 0, 0], Z), (CYL, [0.0, 0.045, -0.1], Z),
         _eq_lines_apart),
        (_t, (LINE, [0, 0, 0], Z), (CYL, [0.0, 0.045, -0.1], Z),
         _eq_lines_apart),
        # crossed: a roller across a roller, an edge across a hole
        (_t, (CYL, [0, 0, 0], Z), (CYL, [0.01, 0.03, 0.2], X),
         _eq_crossed_lines_apart),
        (_t, (LINE, [0, 0, 0], Z), (CYL, [0.01, 0.03, 0.2], [0, 0.6, 0.8]),
         _eq_crossed_lines_apart),
        (_t, (LINE, [0, 0, 0], Z), (POINT, [0.03, 0.015, 0.2], X),
         _eq_point_from_line),
        (_t, (CYL, [0, 0, 0], Z), (POINT, [0.03, 0.015, 0.2], X),
         _eq_point_from_line),
        (_t, (LINE, [0, 0, 0], Z), (SPHERE, [0.03, 0.015, 0.2], X),
         _eq_point_from_line),
        (_t, (CYL, [0, 0, 0], Z), (SPHERE, [0.03, 0.015, 0.2], X),
         _eq_point_from_line),
    ]
CASES += [
    ("COINCIDENT", (LINE, [0.1, 0.2, 0], Z), (LINE, [0.1, 0.2, 0.5], Z),
     _eq_on_axis),
    ("COINCIDENT", (CYL, [0.1, 0.2, 0], Z), (CYL, [0.1, 0.2, 0.5], Z),
     _eq_on_axis),
    ("COINCIDENT", (CYL, [0.1, 0.2, 0], Z), (CIRCLE, [0.1, 0.2, 0.05], Z),
     _eq_on_axis),
    ("COINCIDENT", (LINE, [0.1, 0.2, 0], Z), (CIRCLE, [0.1, 0.2, 0.05], Z),
     _eq_on_axis),
    # two circles are read as their axes, as before: the slide along the
    # axis is left to the other mates
    ("COINCIDENT", (CIRCLE, [0.05, 0.02, 0], Z), (CIRCLE, [0.05, 0.02, 0], Z),
     _eq_on_axis),
    # an edge on a cylinder's face, at its radius 20 mm
    ("COINCIDENT", (CYL, [0.1, 0.2, 0], Z), (LINE, [0.1, 0.22, 0.05], Z),
     _eq_line_on_cylinder(0.02)),
    # a vertex on a cylinder's face
    ("COINCIDENT", (CYL, [0.1, 0.2, 0], Z), (POINT, [0.12, 0.2, 0.05], X),
     _eq_point_from_line),
    ("COINCIDENT", (LINE, [0.1, 0.2, 0], Y), (POINT, [0.1, 0.5, 0], X),
     _eq_point_on_line),
    # a vertex on a circular edge of radius 20 mm
    ("COINCIDENT", (CIRCLE, [0.1, 0.2, 0], Z), (POINT, [0.1, 0.22, 0], X),
     _eq_point_on_circle(0.02)),
    ("COINCIDENT", (POINT, P0, X), (POINT, P0, X), _eq_point_on_point),
    ("DISTANCE", (POINT, P0, X), (POINT, [0.2, 0.1, 0.0], X),
     _eq_point_from_point),
    ("COINCIDENT", (CONE, [0.05, 0.02, 0], Z), (CONE, [0.05, 0.02, 0.002], Z),
     _eq_on_axis_fixed_along),
    ("COINCIDENT", (CIRCLE, [0.05, 0.02, 0], Z), (CONE, [0.05, 0.02, 0.002], Z),
     _eq_on_axis_fixed_along),
    ("CONCENTRIC", (SPHERE, P0, X), (SPHERE, P0, X), _eq_point_on_point),
    ("CONCENTRIC", (POINT, P0, X), (SPHERE, P0, X), _eq_point_on_point),
    ("CONCENTRIC", (POINT, P0, X), (POINT, P0, X), _eq_point_on_point),
    ("PARALLEL", (PLANE, P0, Z), (PLANE, [0, 0, 0.5], Z), _eq_parallel),
    ("PARALLEL", (PLANE, P0, Z), (CIRCLE, [0, 0, 0.5], Z), _eq_parallel),
]
_AXIAL = (LINE, CYL, CIRCLE, CONE)
for _i, _e1 in enumerate(_AXIAL):
    for _e2 in _AXIAL[_i:]:
        CASES += [
            ("CONCENTRIC", (_e1, [0.1, 0.2, 0], Z), (_e2, [0.1, 0.2, 0.3], Z),
             _eq_on_axis),
            ("HINGE", (_e1, [0.1, 0.2, 0], Z), (_e2, [0.1, 0.2, 0.3], Z),
             _eq_on_axis_fixed_along),
            ("PARALLEL", (_e1, P0, X), (_e2, [0, 0.4, 0.5], X), _eq_parallel),
        ]
    for _c in (POINT, SPHERE):
        CASES.append(("CONCENTRIC", (_e1, [0.1, 0.2, 0], Z),
                      (_c, [0.1, 0.2, 0.3], X), _eq_point_on_line))
for _e in (LINE, CYL, CONE):
    CASES.append(("PARALLEL", (PLANE, P0, Z), (_e, [0, 0.4, 0.5], X),
                  _eq_parallel_line_plane))


def _span(rows):
    """Projector onto the row space (basis-free)."""
    rows = np.atleast_2d(np.asarray(rows, float))
    _, s, vt = np.linalg.svd(rows)
    r = vt[:int((s > 1e-7 * max(s[0], 1e-12)).sum())]
    return r.T @ r


def _kind(et):
    return ORDER.index(KINDS[et])


def _numeric_rows(a, b, eq):
    """d eq / d twist, the twist moving entity ``b`` (velocity of a point x
    is v + w x x, a direction d turns at w x d)."""
    (ea, pa, da), (eb, pb, db) = a, b
    flip = _kind(eb) < _kind(ea)

    def f(xi):
        w, v = xi[:3], xi[3:]
        q = np.asarray(pb, float)
        d = np.asarray(db, float)
        moved = (eb, q + v + np.cross(w, q), d + np.cross(w, d))
        fixed = (ea, np.asarray(pa, float), np.asarray(da, float))
        return eq(*((moved, fixed) if flip else (fixed, moved)))

    h = 1e-6
    cols = [(f(h * e) - f(-h * e)) / (2 * h) for e in np.eye(6)]
    return np.column_stack(cols)


def _case_id(c):
    return f"{c[0]}-{c[1][0]}-{c[2][0]}"


@pytest.mark.parametrize("case", CASES, ids=[_case_id(c) for c in CASES])
def test_rows_are_the_derivative_of_the_mate_in_either_order(case):
    mtype, a, b, eq = case
    forward = _mate_rows(mate(mtype, [a, b]), [], set())
    backward = _mate_rows(mate(mtype, [b, a]), [], set())
    assert forward, case
    assert np.allclose(_span(forward), _span(backward)), case
    assert np.allclose(_span(forward), _span(_numeric_rows(a, b, eq)),
                       atol=1e-6), case


def test_every_table_entry_is_tested():
    tested = set()
    for mtype, a, b, _ in CASES:
        ka, kb = sorted((KINDS[a[0]], KINDS[b[0]]), key=ORDER.index)
        tested.add((mtype, ka, kb))
    # a curved face tangent to a plane: the record does not give the
    # contact, so there is no equation to compare with
    known = {k for k in _MATE_TABLE if "surface" not in k
             and k != ("TANGENT", "plane", "cone")}
    assert known <= tested, sorted(known - tested)


def test_the_finite_forms_fit_the_rows():
    # ("t", u, p) linearises to (p x u, u); ("r", e, f) to (f x e, 0) along
    # the row's axis (up to scale)
    for mtype, a, b, _ in CASES:
        for m in (mate(mtype, [a, b]), mate(mtype, [b, a])):
            for row, form in _mate_constraints(m, [], set())[0]:
                if form[0] == "t":
                    lin = np.r_[np.cross(form[2], form[1]), form[1]]
                else:
                    lin = np.r_[np.cross(form[2], form[1]), np.zeros(3)]
                assert np.linalg.norm(lin) > 1e-9, (mtype, form)
                assert np.linalg.norm(np.cross(lin[:3], row[:3])) < 1e-9
                assert np.allclose(lin[3:], row[3:]), (mtype, form)


def test_an_unknown_combination_adds_no_rows_and_is_named():
    # an entity of a kind the table does not know, at a vertex; its
    # direction is a placeholder like a point's
    flags = set()
    m = mate("COINCIDENT", [(9, P0, X), (POINT, P0, X)])
    assert _mate_constraints(m, [], flags) == ([], None)
    assert "unmodelled: COINCIDENT point-surface" in flags
    face = mate("COINCIDENT", [(PLANE, [0, 0, 0], Z), (PLANE, [0, 0, 0], Z)])
    pin = mate("CONCENTRIC", [(CYL, [0, 0, 0], Z), (CYL, [0, 0, 0], Z)])
    with report.collecting() as notes:
        jt, _, note = classify_edge_auto(
            {"types": [], "axis": None, "mates": dup(face, pin, m)})
    assert jt == "revolute"
    assert "some mates unmodelled" in note
    named = [n for n in notes if "COINCIDENT point-surface" in n.message]
    assert len(named) == 1


# -- the cases of a block on a tray, a disc on a base, a ball in a socket,
#    a lid on a hinge -------------------------------------------------------

def _block_on_tray(third):
    floor = mate("COINCIDENT", [(PLANE, [0, 0, 0], Z), (PLANE, [0.02, 0.03, 0], Z)])
    fence = mate("COINCIDENT", [(PLANE, [0, 0, 0], X), (PLANE, [0, 0.03, 0.01], X)])
    return classify_edge_geo(dup(floor, fence, third))


@pytest.mark.parametrize("third, expected", [
    # Distance 15 mm between two vertical edges, 15 mm apart in Y
    (mate("DISTANCE", [(LINE, [0.0, 0.0, 0.0], Z), (LINE, [0.0, 0.015, 0.01], Z)]),
     "fixed"),
    # Distance 45 mm between two vertical holes
    (mate("DISTANCE", [(CYL, [0.01, 0.0, 0.0], Z), (CYL, [0.01, 0.045, 0.0], Z)]),
     "fixed"),
    # the block's corner on a tray edge along X
    (mate("COINCIDENT", [(POINT, [0.0, 0.03, 0.0], X), (LINE, [0.05, 0.03, 0.0], X)]),
     "fixed"),
    # the same corner on a tray edge along Y
    (mate("COINCIDENT", [(POINT, [0.0, 0.03, 0.0], X), (LINE, [0.0, 0.07, 0.0], Y)]),
     "prismatic"),
])
def test_block_on_tray(third, expected):
    for m in (third, {**third, **{k: third[k][::-1] for k in
                                   ("etypes", "points", "dirs", "radii")}}):
        jt, axis, note = _block_on_tray(m)
        assert jt == expected, note
        if jt == "prismatic":
            assert abs(axis[1] @ np.array(Y)) == pytest.approx(1.0)


def test_disc_in_a_conical_seat_turns_about_the_seat():
    seat = mate("COINCIDENT", [(CONE, [0.05, 0.02, 0.0], Z),
                               (CONE, [0.05, 0.02, 0.0017], Z)])
    jt, axis, note = classify_edge_geo(dup(seat))
    assert jt == "revolute", note
    assert abs(axis[1] @ np.array(Z)) == pytest.approx(1.0)
    assert np.allclose(axis[0][:2], [0.05, 0.02])


def test_countersunk_head_off_the_pin_holds_the_disc():
    pin = mate("CONCENTRIC", [(CYL, [0, 0, 0], Z), (CYL, [0, 0, 0.01], Z)])
    face = mate("COINCIDENT", [(PLANE, [0, 0, 0], Z), (PLANE, [0.1, 0, 0], Z)])
    head = mate("COINCIDENT", [(CONE, [0.03, 0, 0.0], Z),
                               (CONE, [0.03, 0, 0.0017], Z)])
    jt, _, note = classify_edge_geo(dup(pin, face, head))
    assert jt == "fixed", note


BALL = [0.05, 0.02, 0.0]


@pytest.mark.parametrize("ball_first", [True, False])
def test_ball_in_socket_with_a_face_turns_about_the_face_normal(ball_first):
    ball = mate("CONCENTRIC", [(SPHERE, BALL, X), (SPHERE, BALL, X)])
    face = mate("COINCIDENT", [(PLANE, [0.0, 0.0, 0.0], Z),
                               (PLANE, [0.1, 0.1, 0.0], Z)])
    mates = dup(ball, face) if ball_first else dup(face, ball)
    jt, axis, note = classify_edge_geo(mates)
    assert jt == "revolute", note
    assert abs(axis[1] @ np.array(Z)) == pytest.approx(1.0)
    assert np.allclose(axis[0][:2], BALL[:2])


def test_ball_alone_is_left_fixed_with_a_note_and_no_axis():
    ball = mate("CONCENTRIC", [(SPHERE, BALL, X), (SPHERE, BALL, X)])
    jt, axis, note = classify_edge_geo(dup(ball))
    assert (jt, axis) == ("fixed", None)
    assert "under-constrained (3 DOF) -> fixed; verify" in note
    assert mate_axis_line(ball) is None


@pytest.mark.parametrize("point_first", [True, False])
def test_point_concentric_with_a_hole_in_either_order(point_first):
    ents = [(POINT, [0.02, 0.03, 0.01], X), (CYL, [0.02, 0.03, 0.0], Z)]
    pin = mate("CONCENTRIC", ents if point_first else ents[::-1])
    face = mate("COINCIDENT", [(PLANE, [0, 0, 0.01], Z), (PLANE, [0.1, 0, 0.01], Z)])
    jt, axis, note = classify_edge_geo(dup(pin, face))
    assert jt == "revolute", note
    assert abs(axis[1] @ np.array(Z)) == pytest.approx(1.0)
    assert np.allclose(mate_axis_line(pin)[1], Z)


@pytest.mark.parametrize("hinge", [X, Z])
@pytest.mark.parametrize("edge_first", [True, False])
def test_lid_levelled_by_an_edge_parallel_to_a_face(hinge, edge_first):
    pin = mate("CONCENTRIC", [(CYL, [0, 0, 0], hinge), (CYL, [0, 0, 0], hinge)])
    face = mate("COINCIDENT", [(PLANE, [0, 0, 0], hinge),
                               (PLANE, [0, 0, 0], hinge)])
    ents = [(LINE, [0, 0.05, 0.02], X), (PLANE, [0, 0, 0], Z)]
    level = mate("PARALLEL", ents if edge_first else ents[::-1])
    jt, axis, note = classify_edge_geo(dup(pin, face, level))
    assert jt == "revolute", note
    assert np.allclose(np.abs(axis[1]), np.abs(hinge))


# -- a vertex on a pin; directions saved a little off parallel still make a
#    mate --------------------------------------------------------------------

def test_vertex_on_a_cylinder_face_keeps_only_its_radius():
    # a vertex on the base's pin (radius 5 mm, axis Z), plus a face mate:
    # the arm can still turn about the pin and slide along it
    on_pin = mate("COINCIDENT", [(POINT, [0.005, 0.0, 0.01], X),
                                 (CYL, [0.0, 0.0, 0.0], Z)])
    rows = _mate_rows(on_pin, [], set())
    assert len(rows) == 1
    xi_turn = np.r_[Z, 0.0, 0.0, 0.0]
    assert abs(rows[0] @ xi_turn) < 1e-12


@pytest.mark.parametrize("tilt", [1e-6, 1e-2])
def test_a_concentric_saved_slightly_off_parallel_is_still_a_hinge(tilt):
    # the base's pin hole and the arm's pin, saved with axes ``tilt`` apart:
    # the mate still puts them on one axis, the one listed first
    off = [tilt, 0.0, 1.0]
    pin = mate("CONCENTRIC", [(CYL, [0, 0, 0], Z), (CYL, [0, 0, 0.01], off)])
    face = mate("COINCIDENT", [(PLANE, [0, 0, 0], Z), (PLANE, [0.1, 0, 0], Z)])
    jt, axis, note = classify_edge_auto(
        {"types": [], "axis": None, "mates": dup(pin, face)})
    assert jt == "revolute", note
    assert np.allclose(axis[1], Z)


def _two(mtype, etypes, second):
    return mate(mtype, [(etypes[0], P0, Z), (etypes[1], second, Z)])


@pytest.mark.parametrize("etypes", [[CYL, CYL], [CYL, CONE], [CONE, CYL]])
@pytest.mark.parametrize("mtype", ["CONCENTRIC", "HINGE"])
def test_axes_the_saved_pose_holds_apart_are_read_at_the_first_listed(
        mtype, etypes):
    # a mate suppressed in this configuration keeps two axes 5 mm apart:
    # every row acts on the axis listed first, not somewhere between them
    apart = [0.105, 0.2, 0.3]
    got = _mate_rows(_two(mtype, etypes, apart), [], set())
    want = _mate_rows(_two(mtype, etypes, P0), [], set())
    np.testing.assert_allclose(got, want, atol=1e-12)
    point, _ = mate_axis_line(_two(mtype, etypes, apart))
    np.testing.assert_allclose(point, P0, atol=1e-12)
