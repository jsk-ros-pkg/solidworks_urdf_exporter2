"""A closed loop saved where one of its hinges stops for an instant.

The global solve fixes a pairwise-movable pair that no assembly-wide motion
moves.  At a stationary pose of a loop (a slider-crank with its crank square
to the slide, a four-bar with its crank along the frame) the pair has no
first-order motion, yet it moves on both sides of that pose.  It must come
out the same as the linkage saved at a generic angle, while a pair the loop
locks at every pose stays fixed."""
import numpy as np
import pytest
from test_classify_geo import Y, Z, coinc_planes, conc, dup

from sw2robot.exporter import model as model_mod
from sw2robot.exporter.model import build_model
from sw2robot.exporter.modelparts import solver
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    MateEdge,
    MateGeo,
)

CRANK, ROD = 0.03, 0.08                         # slider-crank (m)
FRAME, ARM, COUPLER, ROCKER = 0.15, 0.04, 0.12, 0.08   # four-bar (m)


def _comp(name, xyz=(0.0, 0.0, 0.0)):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(name=name, link_name=name.replace("-", "_"),
                          part_path=f"X:/{name.split('-')[0]}.SLDPRT",
                          world=[float(x) for x in w.flatten()])


def _edge(a, b, mates_):
    ax = next(((m["points"][0], m["dirs"][0]) for m in mates_
               if m["type"] == "CONCENTRIC"), None)
    return MateEdge(a=a, b=b, types=[m["type"] for m in mates_],
                    axis_point=ax[0] if ax else None,
                    axis_dir=ax[1] if ax else None,
                    mates=[MateGeo(**m) for m in mates_])


def _pin(a, b, p):
    """A hinge: a concentric pin and a face contact normal to it."""
    p = [float(v) for v in p]
    return _edge(a, b, dup(conc(p, Z), coinc_planes(p, Z)))


def _graph(name, comps, edges):
    return GraphState(robot_name=name, source_assembly=f"{name}.SLDASM",
                      components=comps, edges=edges, ground=["base-1"])


def slider_crank(deg):
    """Crank on the base at the origin, slider guided along +x."""
    th = np.radians(deg)
    pin = np.array([CRANK * np.cos(th), CRANK * np.sin(th), 0.0])
    slide = np.array([pin[0] + np.sqrt(ROD ** 2 - pin[1] ** 2), 0.0, 0.0])
    sp = [float(v) for v in slide]
    rail = _edge("base-1", "slider-1",
                 dup(coinc_planes(sp, Y), coinc_planes(sp, Z)))
    return _graph("slider",
                  [_comp("base-1"), _comp("crank-1"), _comp("rod-1", pin),
                   _comp("slider-1", slide)],
                  [_pin("base-1", "crank-1", [0, 0, 0]),
                   _pin("crank-1", "rod-1", pin),
                   _pin("rod-1", "slider-1", slide), rail])


def _four_bar_points(deg):
    th = np.radians(deg)
    a = np.array([ARM * np.cos(th), ARM * np.sin(th), 0.0])
    g = np.array([FRAME, 0.0, 0.0])
    # coupler-rocker pin: circle |x - a| = COUPLER meets |x - g| = ROCKER
    d = float(np.linalg.norm(g - a))
    t = (COUPLER ** 2 - ROCKER ** 2 + d ** 2) / (2 * d)
    h = np.sqrt(COUPLER ** 2 - t ** 2)
    u = (g - a) / d
    c = a + t * u + h * np.array([-u[1], u[0], 0.0])
    return a, c, g


def four_bar(deg, extra=None):
    a, c, g = _four_bar_points(deg)
    comps = [_comp("base-1"), _comp("crank-1"), _comp("coupler-1", a),
             _comp("rocker-1", g)]
    edges = [_pin("base-1", "crank-1", [0, 0, 0]),
             _pin("crank-1", "coupler-1", a),
             _pin("coupler-1", "rocker-1", c),
             _pin("rocker-1", "base-1", g)]
    if extra:
        extra(a, c, comps, edges)
    return _graph("fb", comps, edges)


def _types(model):
    return {j.name: j.jtype for j in model.joints}


def _mimics(model):
    return sorted(j.name for j in model.joints if j.mimic)


def _locked(model):
    return [j.name for j in model.joints if "globally locked" in (j.geo_note or "")]


def _closure_pairs(model):
    lc = model.loop_closures or {}
    return sorted(tuple(sorted((c["link_a"], c["link_b"])))
                  for c in lc.get("closures", []))


def test_slider_crank_at_stationary_pose_keeps_its_slide():
    generic = build_model(slider_crank(60))
    square = build_model(slider_crank(90))
    assert _types(generic)["base_1__slider_1"] == "prismatic"
    assert _types(square) == _types(generic)
    assert _closure_pairs(square) == _closure_pairs(generic) \
        == [("rod_1", "slider_1")]
    assert not _locked(square)


def test_four_bar_with_crank_along_frame_keeps_every_hinge():
    generic = build_model(four_bar(30))
    inline = build_model(four_bar(0))
    assert sorted(_types(generic).values()) == ["revolute"] * 3
    assert _types(inline) == _types(generic)
    assert len(_mimics(generic)) == 2
    assert _mimics(inline) == _mimics(generic)
    assert _closure_pairs(inline) == _closure_pairs(generic)
    assert not _locked(inline)


@pytest.mark.parametrize("deg", [30, 0])
def test_hinges_locked_at_every_pose_stay_fixed(deg):
    # a three-hinge triangle (coupler, brace-1, brace-2) riding the coupler:
    # each of its hinges is free pairwise, but the triangle cannot fold at
    # any pose, while the four-bar under it still moves -- also when the
    # four-bar is saved at its stationary pose
    def triangle(a, c, comps, edges):
        q1 = a + np.array([0.02, 0.01, 0.0])
        q2 = a + np.array([0.05, 0.0, 0.0])
        q3 = a + np.array([0.035, 0.03, 0.0])
        comps += [_comp("brace-1", q1), _comp("brace-2", q2)]
        edges += [_pin("coupler-1", "brace-1", q1),
                  _pin("coupler-1", "brace-2", q2),
                  _pin("brace-1", "brace-2", q3)]
    model = build_model(four_bar(deg, extra=triangle))
    types = _types(model)
    brace = {n: t for n, t in types.items() if "brace" in n}
    assert brace and set(brace.values()) == {"fixed"}
    assert _locked(model)
    rest = sorted(t for n, t in types.items() if "brace" not in n)
    assert rest == ["revolute"] * 3
    assert len(_mimics(model)) == 2



@pytest.mark.parametrize("screws", [48, 60])
def test_welded_screws_leave_the_stationary_four_bar_movable(screws):
    # each screw (concentric + head face) spins in its hole as far as the
    # mates go, but the build welds it: those spins must not use up the
    # motions the probe steps along, or a real hinge is fixed
    plain = build_model(four_bar(0))
    model = build_model(four_bar(0, extra=_bolt_screws(screws)))
    types = _types(model)
    screw = {n: t for n, t in types.items() if "m3x8" in n.lower()}
    assert len(screw) == screws and set(screw.values()) == {"fixed"}
    assert sorted(_types(plain).values()) == ["revolute"] * 3
    assert {n: t for n, t in types.items() if n not in screw} \
        == _types(plain)
    assert _mimics(model) == _mimics(plain)
    assert _closure_pairs(model) == _closure_pairs(plain)
    assert not _locked(model)


def _bolt_screws(count):
    """Welded screws on the base, each a concentric pin and a head face."""
    def bolted(a, c, comps, edges):
        for i in range(count):
            p = np.array([0.01 * (i % 12), -0.05 - 0.01 * (i // 12), 0.0])
            comps.append(_comp(f"M3x8-{i + 1}", p))
            edges.append(_pin("base-1", f"M3x8-{i + 1}", p))
    return bolted


def _bolt_plates(count):
    """Plates held to the base by two pins each: one body with it."""
    def plated(a, c, comps, edges):
        for i in range(count):
            p = [0.01 * i, 0.1, 0.0]
            q = [0.01 * i, 0.12, 0.0]
            comps.append(_comp(f"plate-{i + 1}", p))
            edges.append(_edge("base-1", f"plate-{i + 1}",
                               dup(conc(p, Z), conc(q, Z),
                                   coinc_planes(p, Z))))
    return plated


def _hinge_plates(count):
    """Plates on one pin each: free to turn, so each is solved for."""
    def plated(a, c, comps, edges):
        for i in range(count):
            p = [0.01 * i, 0.1, 0.0]
            comps.append(_comp(f"plate-{i + 1}", p))
            edges.append(_pin("base-1", f"plate-{i + 1}", p))
    return plated


# A probe cost bound the four-bar alone stays under and 30 solved plates
# exceed.
_SMALL_COST = 1e6


def test_welded_screws_do_not_count_toward_the_probe_cost(monkeypatch):
    monkeypatch.setattr(solver, "_LOCK_PROBE_MAX_COST", _SMALL_COST)
    model = build_model(four_bar(0, extra=_bolt_screws(60)))
    rest = sorted(t for n, t in _types(model).items()
                  if "m3x8" not in n.lower())
    assert rest == ["revolute"] * 3
    assert not _locked(model)


def test_parts_held_by_their_own_mates_do_not_count_toward_the_probe_cost(
        monkeypatch):
    monkeypatch.setattr(solver, "_LOCK_PROBE_MAX_COST", _SMALL_COST)
    model = build_model(four_bar(0, extra=_bolt_plates(30)))
    types = _types(model)
    assert {t for n, t in types.items() if "plate" in n} == {"fixed"}
    assert sorted(t for n, t in types.items() if "plate" not in n) \
        == ["revolute"] * 3
    assert not _locked(model)


def _pin_forms(p):
    """The five finite forms of a hinge along Z at ``p``."""
    x, y, z = np.eye(3)
    p = np.asarray(p, float)
    return [("t", x, p), ("t", y, p), ("t", z, p), ("r", x, z), ("r", y, z)]


def test_only_six_held_freedoms_make_one_body():
    body = model_mod._lock_probe_rigid_bodies
    one = [(0, 1, f) for f in _pin_forms([0, 0, 0])]
    two = one + [(0, 1, f) for f in _pin_forms([0.05, 0, 0])]
    again = one + [(0, 1, f) for f in _pin_forms([0, 0, 0.05])]
    assert len(set(body(one).values())) == 2
    assert len(set(body(two).values())) == 1
    assert len(set(body(again).values())) == 2      # the same line twice


def test_a_body_holds_a_part_none_of_its_members_holds_alone():
    # part 2 hinges on 0 and on 1 along two lines; 0 and 1 are one body
    cons = [(0, 1, f) for p in ([0, 0, 0], [0.05, 0, 0])
            for f in _pin_forms(p)]
    cons += [(0, 2, f) for f in _pin_forms([0, 0.1, 0])]
    cons += [(1, 2, f) for f in _pin_forms([0.1, 0.1, 0])]
    assert len(set(model_mod._lock_probe_rigid_bodies(cons).values())) == 1


def test_probe_over_its_cost_bound_says_so_and_locks(monkeypatch, capsys):
    monkeypatch.setattr(solver, "_LOCK_PROBE_MAX_COST", _SMALL_COST)
    model = build_model(four_bar(0, extra=_hinge_plates(30)))
    out = capsys.readouterr().out
    assert "cannot tell whether" in out and "cost bound" in out
    assert "treating it as locked" in out
    assert len(_locked(model)) == 1


def test_probe_least_squares_failure_says_so_and_locks(monkeypatch, capsys):
    lstsq = np.linalg.lstsq
    probe_columns = 6 * 4                   # the four-bar's four parts

    def broken(a, b, rcond=None):
        if np.shape(a)[1] == probe_columns:
            raise np.linalg.LinAlgError(
                "SVD did not converge in Linear Least Squares")
        return lstsq(a, b, rcond=rcond)
    monkeypatch.setattr(np.linalg, "lstsq", broken)
    model = build_model(four_bar(0))
    out = capsys.readouterr().out
    assert "least-squares re-solve failed" in out
    assert "treating it as locked" in out
    assert len(_locked(model)) == 1


def test_probe_outlasts_an_update_that_throws_the_parts_off(monkeypatch,
                                                            capsys):
    # Near a pose where the mates' Jacobian loses rank, the least-squares
    # update far from the mates can come out much too large, and on some
    # machines only: here every such update is a hundred times too large.
    # The four-bar must still keep every hinge, as it does without this.
    lstsq = np.linalg.lstsq
    probe_columns = 6 * 4                   # the four-bar's four parts

    def wild(a, b, rcond=None):
        x, *rest = lstsq(a, b, rcond=rcond)
        if np.shape(a)[1] == probe_columns and np.max(np.abs(b)) > 1e-6:
            x = 100.0 * x
        return (x, *rest)
    monkeypatch.setattr(np.linalg, "lstsq", wild)
    model = build_model(four_bar(0))
    assert "cannot tell whether" not in capsys.readouterr().out
    assert set(_types(model).values()) == {"revolute"}
    assert not _locked(model)


def test_probe_predicted_over_its_cost_bound_solves_nothing(monkeypatch,
                                                            capsys):
    # the four-bar's own Jacobian, read from a build that runs the probe
    shapes = []
    residual = model_mod._lock_probe_residual

    def recording(cons, rots, trans, scale):
        g, jac = residual(cons, rots, trans, scale)
        shapes.append(jac.shape)
        return g, jac
    monkeypatch.setattr(solver, "_lock_probe_residual", recording)
    build_model(four_bar(0))
    rows, cols = shapes[0]
    # room for the first factorisation and one more, not for every step
    # taking all its iterations
    monkeypatch.setattr(solver, "_LOCK_PROBE_MAX_COST",
                        2.0 * rows * cols ** 2)
    calls = []
    lstsq = np.linalg.lstsq

    def counting(a, b, rcond=None):
        if np.shape(a) == (rows, cols):
            calls.append(1)
        return lstsq(a, b, rcond=rcond)
    monkeypatch.setattr(np.linalg, "lstsq", counting)
    capsys.readouterr()
    model = build_model(four_bar(0))
    out = capsys.readouterr().out
    assert not calls
    assert "cannot tell whether" in out and "cost bound" in out
    assert len(_locked(model)) == 1
