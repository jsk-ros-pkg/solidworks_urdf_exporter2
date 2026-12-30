"""The joints the loop closures decide are decided for all loops together.

A six-bar whose second loop hangs from a four-bar's coupler has one degree
of freedom: of its five tree hinges only the crank is independent.  The
second loop shares the coupler's hinge with the first; deciding loop by loop
(and counting only the four-bar pass's ``<mimic>`` followers in a loop that
holds one) left the lever and arm hinges independent, with motors of their
own.  So did a four-bar re-wired so that the rocker hangs from the coupler.
"""
import numpy as np
import pytest
import yaml
from test_loop_closure_drivers import _build, _drive, _gap, _joint
from test_loop_mimic import _comp, _hinge_z

# six-bar (m): crank O->B, rocker D->C, coupler B-C with a third hole E;
# arm E->G and lever F->G, F on the base
_O, _D, _F = np.array([0.0, 0, 0]), np.array([0.06, 0, 0]), np.array(
    [0.10, 0, 0])
_CRANK, _COUPLER, _ROCKER = 0.03, 0.055, 0.05


def _circles(p, rp, q, rq, near):
    """The intersection of circle (p, rp) and circle (q, rq) nearest
    ``near`` (in the xy plane)."""
    d = np.linalg.norm(q - p)
    a = (rp ** 2 - rq ** 2 + d ** 2) / (2 * d)
    h = np.sqrt(rp ** 2 - a ** 2)
    u = (q - p) / d
    n = np.array([-u[1], u[0], 0.0])
    m = p + a * u
    return min((m + h * n, m - h * n), key=lambda x: np.linalg.norm(x - near))


_B = np.array([0.0, _CRANK, 0])
_C = _circles(_B, _COUPLER, _D, _ROCKER, np.array([0.06, 0.05, 0]))
_E = (_B + _C) / 2 + np.array([0.0, 0.02, 0])
_G = np.array([0.10, 0.05, 0])
_ARM, _LEVER = np.linalg.norm(_G - _E), np.linalg.norm(_G - _F)


_BASE = np.array([0.05, -0.01, 0])


def _six_bar(tmp_path):
    comps = [_comp("base", _BASE, fixed=True),
             _comp("crank", _O), _comp("coupler", _B), _comp("rocker", _D),
             _comp("arm", _E), _comp("lever", _F)]
    edges = [_hinge_z("base", "crank", _O), _hinge_z("crank", "coupler", _B),
             _hinge_z("coupler", "rocker", _C), _hinge_z("base", "rocker", _D),
             _hinge_z("coupler", "arm", _E), _hinge_z("arm", "lever", _G),
             _hinge_z("base", "lever", _F)]
    return _build(tmp_path, comps, edges, ["base"])


def test_six_bar_has_one_independent_joint(tmp_path, monkeypatch):
    urdf, cfg = _six_bar(tmp_path)
    crank = _joint(cfg, "base", "crank")
    assert cfg["independent"] == [crank]
    assert len(cfg["dependent"]) == 4
    steps = [{crank: a} for a in (0.0, 0.1, 0.2, -0.1)]
    for command, (node, q) in zip(steps, _drive(monkeypatch, tmp_path, urdf,
                                                cfg, steps)):
        th = command[crank]
        assert q[crank] == th
        assert _gap(node, q) < 1e-4                    # both loops closed
        rot = np.array([[np.cos(th), -np.sin(th), 0],
                        [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        b = rot @ _B
        c = _circles(b, _COUPLER, _D, _ROCKER, _C)
        # E rides on the coupler: same place in the frame of B->C
        u0, u1 = (_C - _B) / _COUPLER, (c - b) / _COUPLER
        n0, n1 = np.cross([0, 0, 1], u0), np.cross([0, 0, 1], u1)
        e = b + ((_E - _B) @ u0) * u1 + ((_E - _B) @ n0) * n1
        g = _circles(e, _ARM, _F, _LEVER, _G)
        on_lever = node.fk.world("lever", q) @ np.append(_G - _F, 1.0)
        on_rocker = node.fk.world("rocker", q) @ np.append(_C - _D, 1.0)
        # fk is in base_link's frame, at the base part's origin
        assert on_lever[:3] == pytest.approx(g - _BASE, abs=1e-4)
        assert on_rocker[:3] == pytest.approx(c - _BASE, abs=1e-4)


def _graph_six_bar(out, rewired_four_bar=False):
    """The six-bar (mm) declared joint by joint, or a four-bar whose rocker
    hangs from the coupler and whose coupler hinge mimics the crank."""
    import trimesh
    from test_mjcf_loop_closure import _bar

    from sw2robot.exporter.graph_builder import GraphBuilder

    g = GraphBuilder("sixbar", unit="mm", cad="trimesh")
    plate = np.eye(4)
    plate[:3, 3] = [50.0, -10.0, -6.0]
    g.add_part("plate", trimesh.creation.box(extents=[140.0, 20.0, 4.0]),
               pose=plate, fixed=True, density=2700)
    mm = {k: v[:2] * 1000 for k, v in
          {"O": _O, "B": _B, "C": _C, "D": _D, "E": _E, "F": _F,
           "G": _G}.items()}
    bars = [("crank", "O", "B", 0.0), ("coupler", "B", "C", 6.0),
            ("rocker", "D", "C", 0.0)]
    if not rewired_four_bar:
        bars += [("arm", "E", "G", 12.0), ("lever", "F", "G", 0.0)]
    for name, p, q, h in bars:
        mesh, pose = _bar(mm[p], mm[q], h)
        g.add_part(name, mesh, pose=pose, density=2700)
    z = [0, 0, 1]

    def hinge(a, b, at, name, **kw):
        g.add_joint(a, b, "revolute", z, [*mm[at], 0.0], name=name, **kw)

    hinge("plate", "crank", "O", "drive", lower=-0.3, upper=0.3, effort=2,
          velocity=5)
    if rewired_four_bar:
        hinge("crank", "coupler", "B", "bc",
              mimic={"joint": "drive", "multiplier": -1.0, "offset": 0.0})
        hinge("coupler", "rocker", "C", "cd")
        hinge("plate", "rocker", "D", "rocker")
    else:
        hinge("crank", "coupler", "B", "bc")
        hinge("coupler", "rocker", "C", "cd")
        hinge("plate", "rocker", "D", "rocker")
        hinge("coupler", "arm", "E", "ea")
        hinge("arm", "lever", "G", "gl")
        hinge("plate", "lever", "F", "lever")
    return g.write(str(out))


def _closures(pkg):
    with open(f"{pkg}/loop_closures.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_six_bar_exports_one_motor(tmp_path):
    pytest.importorskip("mujoco")
    from sw2robot.exporter.export import build

    pkg = _graph_six_bar(tmp_path)
    build(pkg, check_geometry=False, mujoco=True, mujoco_fixed_base=True,
          ros_pkg=True, ros_version=2, ros_pkg_name="sixbar_description")
    closures = _closures(pkg)
    assert closures["independent"] == ["drive"]
    assert len(closures["dependent"]) == 4
    import mujoco
    model = mujoco.MjModel.from_xml_path(
        str(tmp_path / "sixbar_mjcf" / "mjcf" / "sixbar.xml"))
    acts = {model.actuator(i).name for i in range(model.nu)}
    assert acts == {"drive_act"}
    ctl, = (tmp_path / "sixbar_description").rglob("ros2_controllers.yaml")
    cfg = yaml.safe_load(ctl.read_text(encoding="utf-8"))
    joints = cfg["joint_trajectory_controller"]["ros__parameters"]["joints"]
    assert joints == ["drive"]


def test_rewired_four_bar_has_one_independent_joint(tmp_path):
    from sw2robot.exporter.export import build

    pkg = _graph_six_bar(tmp_path, rewired_four_bar=True)
    build(pkg, check_geometry=False)
    closures = _closures(pkg)
    assert closures["independent"] == ["drive"]
    assert len(closures["dependent"]) == 2


# Linkages saved in a singular pose (every pin of the four-bar on one line):
# the closure equations lose rank there, although the mechanism has one
# degree of freedom everywhere else.  The rank is taken at closed poses a
# finite step away too, so each still has one independent joint.

def _mimics(urdf):
    import xml.etree.ElementTree as ET

    root = ET.fromstring(urdf)
    return {j.get("name") for j in root.iter("joint")
            if j.find("mimic") is not None}


def _flat_four_bar(tmp_path, o1, a, b, o2, reverse=False):
    """base, crank (o1->a), coupler (a->b), rocker (o2->b); points in mm."""
    o1, a, b, o2 = (np.array([*p, 0.0]) / 1000 for p in (o1, a, b, o2))
    comps = [_comp("base", fixed=True), _comp("crank", o1),
             _comp("coupler", a), _comp("rocker", o2)]
    edges = [_hinge_z("base", "crank", o1), _hinge_z("crank", "coupler", a),
             _hinge_z("coupler", "rocker", b), _hinge_z("base", "rocker", o2)]
    if reverse:
        comps, edges = comps[::-1], edges[::-1]
    return _build(tmp_path, comps, edges, ["base"])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("pins", [
    # a parallelogram stretched flat
    ((0, 0), (40, 0), (110, 0), (70, 0)),
    # the same, nearly flat
    ((0, 0), (40, 0.03), (110, 0.03), (70, 0)),
    # unequal bars, flat
    ((0, 0), (40, 0), (100, 0), (70, 0)),
], ids=["flat-parallelogram", "nearly-flat-parallelogram",
        "flat-unequal"])
def test_flat_four_bar_has_one_independent_joint(tmp_path, pins, reverse):
    urdf, cfg = _flat_four_bar(tmp_path, *pins, reverse=reverse)
    crank = _joint(cfg, "base", "crank")
    assert cfg["independent"] == [crank]
    assert len(cfg["dependent"]) == 2
    # a <mimic> follower of a joint in its own loop is never independent
    assert not _mimics(urdf) & set(cfg["independent"])


def _six_bar_lifted(tmp_path, lift):
    """A six-bar whose four-bar (base, crank, coupler, rocker) is saved with
    the coupler ``lift`` m off the line through the ground pins: flat at 0."""
    o, d = np.zeros(3), np.array([0.06, 0, 0])
    b, c = np.array([0.03, lift, 0]), np.array([0.085, lift, 0])
    e = (b + c) / 2 + np.array([0.0, 0.02, 0])
    f, g = np.array([0.10, -0.03, 0]), np.array([0.10, 0.05, 0])
    comps = [_comp("base", fixed=True), _comp("crank", o),
             _comp("coupler", b), _comp("rocker", d), _comp("arm", e),
             _comp("lever", f)]
    edges = [_hinge_z("base", "crank", o), _hinge_z("crank", "coupler", b),
             _hinge_z("coupler", "rocker", c), _hinge_z("base", "rocker", d),
             _hinge_z("coupler", "arm", e), _hinge_z("arm", "lever", g),
             _hinge_z("base", "lever", f)]
    return _build(tmp_path, comps, edges, ["base"])


def test_six_bar_with_its_first_loop_flat(tmp_path):
    urdf, cfg = _six_bar_lifted(tmp_path / "flat", 0.0)
    _, lifted = _six_bar_lifted(tmp_path / "lifted", 0.004)
    assert len(cfg["independent"]) == 1
    assert len(cfg["dependent"]) == 4
    assert not _mimics(urdf) & set(cfg["independent"])
    # the same answer as off the singular pose
    assert cfg["independent"] == lifted["independent"]
    assert cfg["dependent"] == lifted["dependent"]
