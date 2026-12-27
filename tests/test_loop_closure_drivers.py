"""The ROS 2 loop-closure relay keeps every motor's command and closes a cut
joint by its type.

A loop with two motors (a five-bar) has two driven joints, neither solved;
a cut slide (a slider-crank's carriage) is closed as a slide, free along its
axis, not as a hinge.  Both are solved here by the shipped relay, in numbers.
"""
import numpy as np
import pytest
import trimesh
from test_classify_geo import coinc_planes, dup
from test_expand import _edge
from test_loop_closure_fold import _relay
from test_loop_mimic import _comp, _graph, _hinge_z

from sw2robot.exporter.modelparts.loops import split_loop_joints
from sw2robot.exporter.pipeline import normal_output
from sw2robot.exporter.urdf_writer import LOOP_COUPLING_RELAY_PY

_X, _Y, _Z = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]


def _build(tmp_path, comps, edges, ground):
    meshes = tmp_path / "pkg" / "meshes"
    meshes.mkdir(parents=True)
    (tmp_path / "pkg" / "urdf").mkdir()
    for comp in comps:
        trimesh.creation.box((0.01, 0.01, 0.01)).export(
            meshes / f"{comp.link_name}.stl")
        comp.mesh_file = f"meshes/{comp.link_name}.stl"
    out = normal_output(_graph(comps, edges, ground=ground),
                        {"actuators": ["motor"]},
                        urdf_path=str(tmp_path / "pkg" / "urdf" / "t.urdf"),
                        meshes_dir=str(meshes))
    return out.urdf, out.closures


def _rigid(a, b, p):
    return _edge(a, b, dup(*(coinc_planes(list(p), n) for n in (_X, _Y, _Z))))


def _joint(cfg, *parts):
    names = [n for n in cfg["independent"] + cfg["dependent"]
             if all(p in n for p in parts)]
    assert len(names) == 1, (parts, cfg)
    return names[0]


def _gap(node, q):
    """How far apart the relay's closure points are: 0 when closed."""
    return float(np.max(np.abs(node._resid(dict(q)))))


def _drive(monkeypatch, tmp_path, urdf, cfg, steps):
    node_cls, published, joint_state = _relay(
        monkeypatch, tmp_path, urdf, cfg, LOOP_COUPLING_RELAY_PY)
    node = node_cls()
    for command in steps:
        msg = joint_state()
        msg.name = list(command)
        msg.position = list(command.values())
        node._cb(msg)
        yield node, dict(zip(published[-1].name, published[-1].position))


# five-bar: two motors 40 mm apart on the ground, a thigh on each, the shins
# pinned together at the foot F
_A, _E = np.array([-0.02, 0, 0]), np.array([0.02, 0, 0])
_B, _D = np.array([-0.04, -0.06, 0]), np.array([0.04, -0.06, 0])
_F = np.array([0.0, -0.12, 0])


def _five_bar(tmp_path):
    comps = [_comp("base", (0, 0.01, 0), fixed=True),
             _comp("motor_l", _A), _comp("motor_r", _E),
             _comp("thigh_l", _A), _comp("thigh_r", _E),
             _comp("shin_l", _B), _comp("shin_r", _D)]
    edges = [_rigid("base", "motor_l", _A), _rigid("base", "motor_r", _E),
             _hinge_z("motor_l", "thigh_l", _A),
             _hinge_z("motor_r", "thigh_r", _E),
             _hinge_z("thigh_l", "shin_l", _B),
             _hinge_z("thigh_r", "shin_r", _D),
             _hinge_z("shin_l", "shin_r", _F)]
    return _build(tmp_path, comps, edges, ["base"])


def test_five_bar_keeps_both_motor_commands(tmp_path, monkeypatch):
    urdf, cfg = _five_bar(tmp_path)
    left, right = _joint(cfg, "motor_l"), _joint(cfg, "motor_r")
    assert sorted(cfg["independent"]) == sorted([left, right])
    assert len(cfg["dependent"]) == 2
    steps = [{left: 0.0, right: 0.0}, {left: 0.0, right: -0.3},
             {left: 0.2, right: -0.2}, {left: 0.2, right: 0.0}]
    for command, (node, q) in zip(steps, _drive(monkeypatch, tmp_path, urdf,
                                                cfg, steps)):
        assert q[left] == command[left] and q[right] == command[right]
        assert _gap(node, q) < 1e-4                    # < 0.1 mm
    assert any(abs(v) > 0.05 for k, v in q.items() if k in cfg["dependent"])


# slider-crank: a motor on the ground turns a 20 mm crank; a 60 mm rod moves
# a carriage that slides along x on the motor's frame
_O, _P, _C = np.array([0, 0, 0.0]), np.array([0.02, 0, 0]), np.array(
    [0.08, 0, 0])
_R, _L = 0.02, 0.06


def _slider_crank(tmp_path):
    comps = [_comp("base", (0.05, -0.01, 0), fixed=True), _comp("motor", _O),
             _comp("crank", _O), _comp("rod", _P), _comp("carriage", _C)]
    slide = _edge("base", "carriage",
                  dup(coinc_planes(list(_C), _Z), coinc_planes(list(_C), _Y)))
    edges = [_rigid("base", "motor", _O), _hinge_z("motor", "crank", _O),
             _hinge_z("crank", "rod", _P), _hinge_z("rod", "carriage", _C),
             slide]
    return _build(tmp_path, comps, edges, ["base"])


def test_slider_crank_closes_the_cut_slide_as_a_slide(tmp_path, monkeypatch):
    urdf, cfg = _slider_crank(tmp_path)
    crank = _joint(cfg, "motor", "crank")
    assert cfg["independent"] == [crank]
    closure, = cfg["closures"]
    assert closure["type"] == "prismatic"
    rail = np.asarray(closure["axis"], float)
    steps = [{crank: a} for a in (0.0, 0.2, 0.5)]
    rest = None
    for command, (node, q) in zip(steps, _drive(monkeypatch, tmp_path, urdf,
                                                cfg, steps)):
        assert q[crank] == command[crank]
        carriage = node.fk.world("carriage", q)
        rest = node.fk.world("carriage", {}) if rest is None else rest
        moved = carriage[:3, 3] - rest[:3, 3]
        th = command[crank]
        x = _R * np.cos(th) + np.sqrt(_L ** 2 - (_R * np.sin(th)) ** 2)
        # along the rail by the closed form, not off it, not turned
        assert abs(moved @ rail) == pytest.approx(_C[0] - x, abs=1e-4)
        assert np.linalg.norm(moved - rail * (moved @ rail)) < 1e-4
        assert carriage[:3, :3] == pytest.approx(rest[:3, :3], abs=1e-4)
        assert _gap(node, q) < 1e-4
    assert _C[0] - x > 0.003                           # it travelled


def test_a_closure_without_a_type_is_a_hinge(tmp_path, monkeypatch):
    urdf, cfg = _five_bar(tmp_path)
    for closure in cfg["closures"]:
        assert closure["type"] == "revolute"
        del closure["type"]
    left, right = _joint(cfg, "motor_l"), _joint(cfg, "motor_r")
    (node, q), = _drive(monkeypatch, tmp_path, urdf, cfg,
                        [{left: 0.1, right: -0.1}])
    assert _gap(node, q) < 1e-4
    assert abs(q[cfg["dependent"][0]]) > 0.01


def test_relay_refuses_a_cut_joint_it_cannot_close(tmp_path, monkeypatch):
    urdf, cfg = _five_bar(tmp_path)
    cfg["closures"][0]["type"] = "planar"
    node_cls, _, _ = _relay(monkeypatch, tmp_path, urdf, cfg,
                            LOOP_COUPLING_RELAY_PY)
    with pytest.raises(ValueError, match="'planar'"):
        node_cls()


def test_a_motor_joint_is_driven_and_never_solved():
    lc = {"closures": [{}], "movable": ["a", "b", "c", "d"],
          "loops": [{"members": ["a", "b", "c", "d"], "solved": ["b", "c", "d"]}]}
    split_loop_joints(lc, keep_loops=True)
    assert lc["independent"] == ["a"]
    split_loop_joints(lc, {"b", "d"})
    assert (lc["independent"], lc["dependent"]) == (["b", "d"], ["a", "c"])
    assert "loops" not in lc and "movable" not in lc
