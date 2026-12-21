"""A mirrored limb's closed loop is driven by the copy's own driver.

``mirror_limbs:`` copies each joint of the limb and gives the copy its new
name, parent and child.  A four-bar inside the limb is coupled by two
``<mimic>`` followers; copied as they were, the copy's followers named the
SOURCE limb's driver, so turning one side's knee bent the other side's
coupler and turning the copy's own driver opened its loop.
"""
import numpy as np
import pytest
import yaml
from test_loop_mimic import _comp, _graph, _hinge_z

from sw2robot.exporter import jointcfg
from sw2robot.exporter.limb_mirror import origin_matrix
from sw2robot.exporter.model import build_model, loop_closure_link_keys

PREFIX = "right_"
# a parallelogram knee hanging off a hip that turns on the torso, all on the
# +y side: the hip pivot H, the knee's pivots on the hip A and D, its moving
# pins B and C
H, A, B, C, D = ((0, 0.5, 0), (0, 0.6, 0), (0, 1.6, 0), (2, 1.6, 0),
                 (2, 0.6, 0))
LOOP = ("hip", "inlink", "coupler", "outlink")


def _half_robot():
    torso = _comp("torso", fixed=True)
    hip, inl, cpl, outl = (_comp("hip", H), _comp("inlink", A),
                           _comp("coupler", B), _comp("outlink", C))
    edges = [_hinge_z("torso", "hip", H),
             _hinge_z("hip", "inlink", A), _hinge_z("inlink", "coupler", B),
             _hinge_z("coupler", "outlink", C), _hinge_z("outlink", "hip", D)]
    return _graph([torso, hip, inl, cpl, outl], edges, ground=["torso"])


@pytest.fixture(scope="module")
def mirrored(tmp_path_factory):
    graph = _half_robot()
    path = tmp_path_factory.mktemp("mirror_mimic") / "joints.yaml"
    jointcfg.write_template(build_model(graph, base_hint="torso"), str(path))
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["mirror_limbs"] = [{"root": "hip", "plane": "xz", "prefix": PREFIX}]
    return build_model(graph, config=cfg)


def _rot(axis, q):
    """4x4 rotation by ``q`` about the unit ``axis``."""
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K
    return T


def _positions(model, q):
    """Every joint's value for the free values ``q``, mimics applied."""
    by_name = {j.name: j for j in model.joints}
    out = {}

    def value(name):
        if name not in out:
            m = by_name[name].mimic
            if m:
                master = value(m["joint"])
                out[name] = (float(np.polyval(m["poly"], master))
                             if m.get("poly") else
                             m["multiplier"] * master + m["offset"])
            else:
                out[name] = q.get(name, 0.0)
        return out[name]

    for name in by_name:
        value(name)
    return out


def _fk(model, q):
    """``{link: 4x4 in the root frame}`` at the free values ``q``."""
    values = _positions(model, q)
    poses = {model.base_link: np.eye(4)}
    pending = list(model.joints)
    while pending:
        rest = []
        for j in pending:
            if j.parent not in poses:
                rest.append(j)
                continue
            T = poses[j.parent] @ origin_matrix(j.xyz, j.rpy)
            if j.jtype in ("revolute", "continuous"):
                T = T @ _rot(j.axis, values[j.name])
            poses[j.child] = T
        assert len(rest) < len(pending)
        pending = rest
    return poses


def _gaps(model, q, pins):
    """How far each ``(link_a, link_b, point)`` pin has come apart, in m.

    ``point`` is in the root frame at the saved pose; each link carries it
    to where the free values ``q`` put it.
    """
    rest = _fk(model, {})
    poses = _fk(model, q)
    gaps = {}
    for a, b, point in pins:
        p = np.append(np.asarray(point, float), 1.0)
        on_a = poses[a] @ np.linalg.inv(rest[a]) @ p
        on_b = poses[b] @ np.linalg.inv(rest[b]) @ p
        gaps[(a, b)] = float(np.linalg.norm(on_a[:3] - on_b[:3]))
    return gaps


def _knee(model, prefix=""):
    """(driver, followers) of the knee whose links carry ``prefix``."""
    links = {prefix + n for n in LOOP}
    knee = [j for j in model.joints if j.jtype == "revolute"
            and j.parent in links and j.child in links]
    return ([j for j in knee if not j.mimic], [j for j in knee if j.mimic])


def test_mirrored_followers_name_the_mirrored_driver(mirrored):
    driver, followers = _knee(mirrored)
    m_driver, m_followers = _knee(mirrored, PREFIX)
    assert len(driver) == len(m_driver) == 1
    assert len(followers) == len(m_followers) == 2
    assert {f.mimic["joint"] for f in followers} == {driver[0].name}
    assert {f.mimic["joint"] for f in m_followers} == {m_driver[0].name}
    # the coupling itself carries over unchanged
    src = {f.name: f.mimic for f in followers}
    for f in m_followers:
        twin = src[f.name[len(PREFIX):]]
        assert f.mimic["multiplier"] == twin["multiplier"]
        assert f.mimic["offset"] == twin["offset"]


def test_the_mirrored_loop_has_a_closure_of_its_own(mirrored):
    lc = mirrored.loop_closures
    assert len(lc["closures"]) == 2
    m_driver, m_followers = _knee(mirrored, PREFIX)
    assert {f.name for f in m_followers} <= set(lc["dependent"])
    assert m_driver[0].name in lc["independent"]
    # the copy's closure holds while the copy's knee turns
    keys = loop_closure_link_keys(mirrored)
    pins = [(keys[c["link_a"]], keys[c["link_b"]], c["point"])
            for c in lc["closures"]]
    assert {(a, b) for a, b, _p in pins} == {
        ("coupler", "outlink"), (PREFIX + "coupler", PREFIX + "outlink")}
    gaps = _gaps(mirrored, {m_driver[0].name: 0.5}, pins)
    assert max(gaps.values()) < 1e-6, gaps


@pytest.mark.parametrize("side", ["", PREFIX])
def test_turning_either_knee_keeps_both_loops_closed(mirrored, side):
    # the coupler-outlink pin C on each side: the xz plane turns y around
    pins = [("coupler", "outlink", C),
            (PREFIX + "coupler", PREFIX + "outlink", (C[0], -C[1], C[2]))]
    driver, _followers = _knee(mirrored, side)
    gaps = _gaps(mirrored, {driver[0].name: 0.5}, pins)
    assert max(gaps.values()) < 1e-6, gaps
