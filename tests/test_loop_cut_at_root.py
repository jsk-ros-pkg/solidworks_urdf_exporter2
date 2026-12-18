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
from sw2robot.exporter.model import build_model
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


def _bench(base):
    """The four-bar on a fixed ``base`` with a motor bolted to it: a rigid
    edge makes the tree add the hinges one at a time."""
    comps = [_comp(base, fixed=True), _comp("motor", (0, 0, -0.1)),
             _comp("crank", A), _comp("coupler", B), _comp("rocker", C)]
    edges = [_bolted(base, "motor", (0.05, 0, 0), (-0.05, 0, 0)),
             _hinge_z(base, "crank", A), _hinge_z("crank", "coupler", B),
             _hinge_z("coupler", "rocker", C), _hinge_z("rocker", base, D)]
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
    # the driver's travel ends where a follower's gearing runs away, and the
    # followers are the hinges the tree kept, so the ends may differ a little
    want = _range_about_z(_coupled(build_model(_bench("base")))[0][0])
    np.testing.assert_allclose(_range_about_z(drivers[0]), want,
                               atol=np.radians(1))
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
