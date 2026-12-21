"""A four-bar the joint tree cuts at its root part is coupled like any other.

The tree adds the moving parts one at a time, so which of a loop's four
hinges it leaves out follows the order it adds them in, down to the parts'
names.  When the hinge it leaves out sits on the root part, the loop's two
ends are the root and a part beyond it.  The loop passes used to need a
parent on both ends, which the root never has, so the loop went uncoupled:
no ``<mimic>``, no loop-closure data, and nothing said so.
"""
import numpy as np
import pytest
import yaml
from test_loop_mimic import CYL, PLANE, _comp, _geo, _graph, _hinge_z

from sw2robot.exporter import jointcfg
from sw2robot.exporter.model import CLOSURE_ROOT_LINK, build_model
from sw2robot.exporter.state import MateEdge

# a crank-rocker: ground pivots A (crank) and D (rocker), moving pins B, C
A, B, C, D = (0, 0, 0), (0.4, 0.4, 0), (1.2, 0.7, 0), (1.5, 0, 0)
LOOP = ("crank", "coupler", "rocker")


def _bolted(a, b, p, q):
    """Two parallel concentric holes and a coincident face: no motion left."""
    return MateEdge(a=a, b=b, types=["CONCENTRIC", "CONCENTRIC", "COINCIDENT"],
                    mates=[_geo("CONCENTRIC", [(CYL, p, [0, 0, 1]),
                                               (CYL, p, [0, 0, 1])]),
                           _geo("CONCENTRIC", [(CYL, q, [0, 0, 1]),
                                               (CYL, q, [0, 0, 1])]),
                           _geo("COINCIDENT", [(PLANE, p, [0, 0, 1]),
                                               (PLANE, p, [0, 0, 1])])])


def _bench(base, loop=LOOP):
    """The four-bar on a fixed ``base`` with a motor bolted to it: a rigid
    edge makes the tree add the hinges one at a time.  ``loop`` names the
    crank, coupler and rocker; their order sets where the tree cuts."""
    crank, coupler, rocker = loop
    comps = [_comp(base, fixed=True), _comp("motor", (0, 0, -0.1)),
             _comp(crank, A), _comp(coupler, B), _comp(rocker, C)]
    edges = [_bolted(base, "motor", (0.05, 0, 0), (-0.05, 0, 0)),
             _hinge_z(base, crank, A), _hinge_z(crank, coupler, B),
             _hinge_z(coupler, rocker, C), _hinge_z(rocker, base, D)]
    return _graph(comps, edges, ground=[base])


def _coupled(model):
    """The movable joints split into (drivers, mimic followers)."""
    revs = [j for j in model.joints if j.jtype == "revolute"]
    return ([j for j in revs if not j.mimic], [j for j in revs if j.mimic])


def _range_about_z(j):
    sign = 1.0 if j.axis[2] > 0 else -1.0
    return tuple(round(x, 6) for x in sorted((sign * j.lower, sign * j.upper)))


@pytest.mark.parametrize("base", ["frame", "base", "zzz"])
def test_the_base_name_does_not_decide_whether_the_loop_is_coupled(base):
    # "frame" and "zzz" sort after "crank", so the tree runs base -> crank ->
    # coupler -> rocker and leaves out the rocker's pivot on the base
    model = build_model(_bench(base))
    drivers, followers = _coupled(model)
    assert len(drivers) == 1 and len(followers) == 2
    assert {f.mimic["joint"] for f in followers} == {drivers[0].name}
    assert (drivers[0].parent, drivers[0].child) == (base, "crank")
    # the driver's travel is read off all of the linkage's hinges, not only
    # the ones the tree kept, so the cut does not move its ends
    want = _range_about_z(_coupled(build_model(_bench("base")))[0][0])
    assert _range_about_z(drivers[0]) == want
    lc = model.loop_closures
    assert lc is not None and len(lc["closures"]) == 1
    assert sorted(lc["dependent"]) == sorted(f.name for f in followers)


def test_the_followers_close_a_loop_cut_at_the_root():
    model = build_model(_bench("frame"))
    by_pair = {(j.parent, j.child): j for j in model.joints}
    drv = by_pair[("frame", "crank")]
    f_ic = by_pair[("crank", "coupler")]
    f_cr = by_pair[("coupler", "rocker")]

    def about_z(j, q):
        return q if j.axis[2] > 0 else -q

    def turn(p, pivot, ang):
        r = np.array([[np.cos(ang), -np.sin(ang)],
                      [np.sin(ang), np.cos(ang)]])
        return np.asarray(pivot[:2]) + r @ (np.asarray(p[:2])
                                            - np.asarray(pivot[:2]))

    for q in np.linspace(drv.lower, drv.upper, 21):
        q_ic = np.polyval(f_ic.mimic["poly"], q)
        q_cr = np.polyval(f_cr.mimic["poly"], q)
        # the rocker's pivot D, carried down the chain, must stay on its mount
        d = turn(D, C, about_z(f_cr, q_cr))
        d = turn((*d, 0), B, about_z(f_ic, q_ic))
        d = turn((*d, 0), A, about_z(drv, q))
        gap = float(np.linalg.norm(d - np.asarray(D[:2])))
        assert gap < 1e-4, (q, gap)


@pytest.mark.parametrize("root", ["frame", "motor", *LOOP])
def test_any_root_keeps_the_loop(root):
    model = build_model(_bench("frame"), base_hint=root)
    drivers, followers = _coupled(model)
    assert len(followers) == 2
    assert model.loop_closures is not None
    assert len(model.loop_closures["closures"]) == 1


@pytest.mark.parametrize("root", ["frame", *LOOP])
def test_a_config_rooted_on_a_loop_part_keeps_the_closure(tmp_path, root):
    # the editor's "make root" rebuilds from the config with its base moved;
    # the closure the relay needs must survive whichever part that is
    path = tmp_path / "joints.yaml"
    jointcfg.write_template(build_model(_bench("frame")), str(path))
    cfg = dict(yaml.safe_load(path.read_text(encoding="utf-8")), base=root)
    model = build_model(_bench("frame"), config=cfg)
    _drivers, followers = _coupled(model)
    assert len(followers) == 2
    lc = model.loop_closures
    assert lc is not None and len(lc["closures"]) == 1
    assert sorted(lc["dependent"]) == sorted(f.name for f in followers)


@pytest.mark.parametrize("root", LOOP)
def test_make_root_on_a_loop_part_keeps_the_closure(tmp_path, root):
    # the rows the editor's make-root writes (/api/set_base), built again
    from sw2robot.editor.webserver import _parse_doc, _reroot_rows

    graph = _bench("frame")
    graph.save(str(tmp_path / "graph.json"))
    path = tmp_path / "joints.yaml"
    jointcfg.write_template(build_model(graph), str(path))
    doc = _parse_doc(path.read_text(encoding="utf-8"))
    up = {str(r.child): str(r.parent) for r in doc.rows()
          if r.parent is not None and r.child is not None}
    chain, cur = [], root
    while cur in up:
        chain.append((up[cur], cur))
        cur = up[cur]
    _reroot_rows(str(tmp_path / "graph.json"), doc, chain)
    doc.set_section("base", root, at="start", uncomment=True)
    model = build_model(graph, config=yaml.safe_load(doc.text))
    assert model.base_link == root
    _drivers, followers = _coupled(model)
    assert len(followers) == 2
    lc = model.loop_closures
    assert lc is not None and len(lc["closures"]) == 1
    assert sorted(lc["dependent"]) == sorted(f.name for f in followers)


# the crank's travel against the frame, about +Z, with the bench as built
# from "frame" (the tree keeps the crank and cuts the rocker's pivot)
def _crank_range(model, base="frame", crank="crank"):
    """The crank's range against ``base`` about +Z, whichever way its joint
    crosses the hinge."""
    j = next(j for j in model.joints
             if {j.parent, j.child} == {base, crank} and j.jtype == "revolute")
    lo, hi = _range_about_z(j)
    return (lo, hi) if j.child == crank else (-hi, -lo)


# names whose order makes the tree add the loop's parts differently, so it
# cuts a different hinge
NAMINGS = [LOOP, ("a_crank", "c_coupler", "b_rocker"),
           ("c_crank", "a_coupler", "b_rocker"),
           ("b_crank", "c_coupler", "a_rocker")]


def _cut(model, loop):
    """The loop hinge (a pair of part names) the tree left out."""
    crank, coupler, rocker = loop
    pairs = {frozenset((j.parent, j.child)) for j in model.joints}
    hinges = [frozenset(p) for p in (("frame", crank), (crank, coupler),
                                     (coupler, rocker), (rocker, "frame"))]
    return [h for h in hinges if h not in pairs]


def test_the_namings_cut_different_hinges():
    # the cases below only mean something if the tree really cuts the loop
    # in more than one place
    cuts = set()
    for loop in NAMINGS:
        cut = _cut(build_model(_bench("frame", loop)), loop)
        assert len(cut) == 1
        crank, coupler, rocker = loop
        names = {crank: "crank", coupler: "coupler", rocker: "rocker",
                 "frame": "frame"}
        cuts.add(frozenset(names[n] for n in cut[0]))
    assert len(cuts) >= 2


def _reference():
    """The crank's travel with the tree cutting the rocker's pivot, and the
    rocker's with it cutting the crank's (the third naming does)."""
    crank = _driver_range(build_model(_bench("frame")))
    rocker = _driver_range(build_model(_bench("frame", NAMINGS[2])))
    assert (crank[0], rocker[0]) == (LOOP[0], NAMINGS[2][2])
    return {"crank": crank[1], "rocker": rocker[1]}


def _driver_range(model, ground="frame"):
    """The driver's ground hinge and its range about +Z, read as the moving
    part against ``ground`` whichever way its joint crosses the hinge."""
    (j,) = _coupled(model)[0]
    moving = j.child if j.parent == ground else j.parent
    lo, hi = _range_about_z(j)
    return moving, ((lo, hi) if j.child == moving else (-hi, -lo))


REFERENCE = {}


@pytest.fixture(autouse=True, scope="module")
def _fill_reference():
    REFERENCE.update(_reference())


@pytest.mark.parametrize("loop", NAMINGS)
@pytest.mark.parametrize("root", ["frame", "motor", "crank", "coupler",
                                  "rocker"])
def test_the_cut_and_the_root_do_not_change_the_driver(loop, root):
    names = dict(zip(LOOP, loop), frame="frame", motor="motor")
    model = build_model(_bench("frame", loop), base_hint=names[root])
    drivers, followers = _coupled(model)
    assert len(drivers) == 1 and len(followers) == 2
    # the hinge on the part CAD holds still drives, whatever the root: the
    # crank's when the tree keeps it, else the rocker's (the tree cut the
    # crank's pivot, so it is no joint to drive) -- and each with the same
    # travel however the tree cut the rest of the loop
    moving, travel = _driver_range(model)
    crank_kept = frozenset(("frame", loop[0])) not in _cut(model, loop)
    assert moving == (loop[0] if crank_kept else loop[2])
    assert travel == REFERENCE["crank" if crank_kept else "rocker"]


def _rot(axis, q):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * k + (1 - np.cos(q)) * k @ k


def _rpy(r, p, y):
    return _rot((0, 0, 1), y) @ _rot((0, 1, 0), p) @ _rot((1, 0, 0), r)


def _poses(model, q):
    """Each link's pose in the root frame, with joint values ``q``."""
    by_child = {j.child: j for j in model.joints}
    out = {model.base_link: np.eye(4)}

    def pose(link):
        if link not in out:
            j = by_child[link]
            m = np.eye(4)
            m[:3, :3] = _rpy(*j.rpy)
            m[:3, 3] = j.xyz
            turn = np.eye(4)
            if j.jtype == "revolute":
                turn[:3, :3] = _rot(j.axis, q.get(j.name, 0.0))
            out[link] = pose(j.parent) @ m @ turn
        return out[link]
    for j in model.joints:
        pose(j.child)
    return out


@pytest.mark.parametrize("loop", NAMINGS)
@pytest.mark.parametrize("root", ["frame", "crank", "coupler", "rocker"])
def test_the_loop_stays_closed_over_the_drivers_travel(loop, root):
    names = dict(zip(LOOP, loop), frame="frame")
    model = build_model(_bench("frame", loop), base_hint=names[root])
    drivers, followers = _coupled(model)
    (drv,) = drivers
    (closure,) = model.loop_closures["closures"]
    # a rocker driving near its toggle gears the coupler up steeply, and the
    # coupling poly (main's fit, unchanged here) follows it a little less
    # closely there than a crank's
    tol = 1e-4 if loop[0] in (drv.parent, drv.child) else 3e-4
    point = np.array([*closure["point"], 1.0])
    home = _poses(model, {})
    ends = [model.base_link if k == CLOSURE_ROOT_LINK else k
            for k in (closure["link_a"], closure["link_b"])]
    local = {k: np.linalg.inv(home[k]) @ point for k in ends}
    for qd in np.linspace(drv.lower, drv.upper, 41):
        q = {drv.name: qd}
        for f in followers:
            q[f.name] = float(np.polyval(f.mimic["poly"], qd))
            # a follower's limits are the ends of its sampled swing, which
            # the swing between two samples can pass by a hair
            assert f.lower - tol <= q[f.name] <= f.upper + tol
        poses = _poses(model, q)
        a, b = (poses[k] @ local[k] for k in local)
        gap = float(np.linalg.norm(a[:3] - b[:3]))
        assert gap < tol, (qd, gap)
