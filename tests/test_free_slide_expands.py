"""Auto expands a sub-assembly whose rod only slides along its concentric
axis, whatever stops its turn: the same solve that makes the slide
prismatic once expanded decides that the sub-assembly moves."""
import pytest
from test_classify_geo import O, X, Z, coinc_planes, conc, dup, para_planes
from test_expand import _comp, _edge

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import GraphState, SubGraph

PATH = "X:/fake/cylinder.SLDASM"

def _graph(stop, solving="flexible", fixed=False):
    if stop == "lock":
        inner = _edge("barrel-1", "piston-1", dup(conc(O, Z)))
        for g in inner.mates:
            g.lock_rotation = True
    else:
        inner = _edge("barrel-1", "piston-1",
                      dup(conc(O, Z), para_planes(X)))
    barrel = _comp("barrel-1", "barrel_1")
    piston = _comp("piston-1", "piston_1", xyz=(0, 0, 0.05))
    # both Fixed in the cylinder's document: an expanded instance locks
    # them together over their mates
    barrel.fixed = piston.fixed = fixed
    sub = SubGraph(components=[barrel, piston], edges=[inner],
                   ground=["barrel-1"])
    inst = _comp("cylinder-1", "cylinder_1", xyz=(0.1, 0, 0), sub=True,
                 path=PATH)
    inst.solving = solving
    base = _comp("base-1", "base_1")
    mount = _edge("base-1", "cylinder-1",
                  dup(conc([0.11, 0, 0], Z), conc([0.09, 0, 0], Z),
                      coinc_planes([0.1, 0, 0], Z)))
    for g in mount.mates:
        g.owners = ["base-1", "cylinder-1/barrel-1"]
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=[base, inst], edges=[mount],
                      ground=["base-1"], subassemblies={PATH: sub})

@pytest.mark.parametrize(("stop", "config"), [
    ("lock", {"honor_solve_as_rigid": True, "honor_lock_rotation": True}),
    ("parallel", {}),
])
def test_auto_expands_a_free_concentric_slide(stop, config):
    model = build_model(_graph(stop), config={"base": "base-1", **config})
    joint, = [j for j in model.joints if j.child == "cylinder_1__piston_1"]
    assert joint.jtype == "prismatic"

def test_a_rigid_cylinder_stays_whole():
    model = build_model(_graph("lock", "rigid"), config={
        "base": "base-1", "honor_solve_as_rigid": True,
        "honor_lock_rotation": True})
    assert not any(c.name == "cylinder-1/piston-1" for c in model.components)
    assert all(j.jtype == "fixed" for j in model.joints)


def _config(stop, **more):
    """The joint config: Lock rotation honoured where it stops the turn."""
    lock = {"honor_lock_rotation": True} if stop == "lock" else {}
    return {"base": "base-1", **lock, **more}


def _piston_joint(model):
    """The joint of the piston, or None when the cylinder is kept whole."""
    return next((j for j in model.joints
                 if j.child == "cylinder_1__piston_1"), None)


def test_a_slide_the_document_holds_does_not_expand():
    # the earlier decision solved the mates inside alone and found the
    # piston free, though the build locks two Fixed parts together
    graph = _graph("parallel", fixed=True)
    assert _piston_joint(build_model(graph, config=_config("parallel"))) \
        is None
    expanded = build_model(_graph("parallel", fixed=True),
                           config=_config("parallel", expand=["cylinder-1"]))
    assert _piston_joint(expanded).jtype == "fixed"


@pytest.mark.parametrize("stop", ["lock", "parallel"])
@pytest.mark.parametrize("fixed", [False, True])
def test_auto_expands_exactly_when_the_expanded_build_moves(stop, fixed):
    """Auto expands a cylinder when, and only when, the build of it
    expanded gives the piston a moving joint."""
    auto = _piston_joint(build_model(_graph(stop, fixed=fixed),
                                     config=_config(stop)))
    named = _piston_joint(build_model(
        _graph(stop, fixed=fixed),
        config=_config(stop, expand=["cylinder-1"])))
    assert (auto is not None) == (named.jtype != "fixed")
    if auto is not None:
        assert (auto.jtype, auto.parent) == (named.jtype, named.parent)
