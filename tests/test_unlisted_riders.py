"""Parts a config leaves out ride the hinge they sit on.

A config may list only the hinges of a jointed arm.  The rest of the arm is
placed through its mates, but a hinge pin fixed in place in its sub-assembly
has none: only a LOCK to that sub-assembly's ground.  It rides the hinge's
parent side, on an arm the base reaches through its mates and on one it does
not.  Bearings are never walked, so a tube a shaft runs through stays put.
"""
import numpy as np

from sw2robot.exporter.model import Component, _config_parent_map

AXIS = [0.0, 1.0, 0.0]


def _comp(name, xyz=(0.0, 0.0, 0.0)):
    w = np.eye(4)
    w[:3, 3] = xyz
    return Component(name=name, link_name=name, part_path=None,
                     is_subassembly=False, world=w, fixed=False, dof=0)


def _lock():
    return {"types": ["LOCK"], "mates": []}


def _plate():
    return {"types": ["COINCIDENT"], "mates": []}


def _on_axis(x, y=0.0):
    point = [x, y, 0.0]
    return {"types": ["CONCENTRIC"],
            "mates": [{"type": "CONCENTRIC", "points": [point, point],
                       "dirs": [AXIS, AXIS], "radii": [0.002, 0.002]}]}


def _hinge(parent, child, x, y=0.0):
    return {"parent": parent, "child": child, "type": "revolute",
            "axis_point": [x, y, 0.0], "axis_dir": AXIS}


def _arm(prefix, y=0.0):
    """A root segment and two links, hinged at x = 0.1 and 0.2."""
    comps = [_comp(f"{prefix}root", (0.05, y, 0.0)),
             _comp(f"{prefix}link1", (0.15, y, 0.0)),
             _comp(f"{prefix}link2", (0.25, y, 0.0)),
             # the second hinge's pin and the screw in its end
             _comp(f"{prefix}pin", (0.2, y + 0.01, 0.0)),
             _comp(f"{prefix}screw", (0.2, y + 0.012, 0.0)),
             # fixed in place, but on no hinge
             _comp(f"{prefix}label", (0.15, y + 0.3, 0.0))]
    adjacency = {
        frozenset((f"{prefix}pin", f"{prefix}root")): _lock(),
        frozenset((f"{prefix}screw", f"{prefix}root")): _lock(),
        frozenset((f"{prefix}label", f"{prefix}root")): _lock(),
    }
    directed = [_hinge(f"{prefix}root", f"{prefix}link1", 0.1, y),
                _hinge(f"{prefix}link1", f"{prefix}link2", 0.2, y)]
    return comps, adjacency, directed


def _build():
    base = _comp("base")
    a_comps, a_adj, a_dir = _arm("a_")
    b_comps, b_adj, b_dir = _arm("b_", y=1.0)
    # arm a is bolted to the base; arm b has no mate to it
    adjacency = {frozenset(("base", "a_root")): _plate(), **a_adj, **b_adj}
    parent_of, _edge = _config_parent_map([base, *a_comps, *b_comps],
                                          adjacency, base, a_dir + b_dir)
    return parent_of


def test_an_unmated_pin_on_a_hinge_rides_its_parent_side():
    parent_of = _build()
    for arm in ("a_", "b_"):
        assert parent_of[f"{arm}pin"] == f"{arm}link1"
        # the screw in the pin's end, fixed in place the same way
        assert parent_of[f"{arm}screw"] == f"{arm}link1"


def test_a_frame_tube_on_a_shaft_axis_stays_with_the_frame():
    """A tube the driven shaft runs through is bonded to the frame by other
    mates; that it also sits on the shaft's axis must not carry it along."""
    base = _comp("base")
    frame = _comp("frame", (0.0, 0.0, 0.0))
    shaft = _comp("shaft", (0.1, 0.0, 0.0))
    # a clamp and the tube it holds, with no mate the base reaches
    clamp = _comp("clamp", (0.1, 0.05, 0.0))
    tube = _comp("tube", (0.1, 0.02, 0.0))
    adjacency = {frozenset(("base", "frame")): _plate(),
                 frozenset(("clamp", "tube")): _plate(),
                 # the shaft turns inside the tube
                 frozenset(("shaft", "tube")): _on_axis(0.1)}
    parent_of, _edge = _config_parent_map(
        [base, frame, shaft, clamp, tube], adjacency, base,
        [_hinge("frame", "shaft", 0.1)])
    assert parent_of["tube"] == "base"
    assert parent_of["clamp"] == "base"


def test_a_locked_part_off_every_hinge_keeps_the_base():
    parent_of = _build()
    assert parent_of["a_label"] == "base"
    assert parent_of["b_label"] == "base"


def test_a_sub_assembly_ground_on_a_hinge_axis_is_not_a_pin():
    """The screw a module was built around is LOCKed to every part of it;
    sitting on the rotor's axis does not make it the rotor's pin."""
    base = _comp("base")
    frame = _comp("frame")
    rotor = _comp("rotor", (0.1, 0.0, 0.0))
    screw = _comp("screw", (0.1, 0.01, 0.0))
    case = _comp("case", (0.1, 0.03, 0.0))
    motor = _comp("motor", (0.12, 0.03, 0.0))
    adjacency = {frozenset(("base", "frame")): _plate(),
                 frozenset(("rotor", "case")): _plate(),
                 frozenset(("screw", "case")): _lock(),
                 frozenset(("screw", "motor")): _lock()}
    parent_of, _edge = _config_parent_map(
        [base, frame, rotor, screw, case, motor], adjacency, base,
        [_hinge("frame", "rotor", 0.1)])
    # the module rides the rotor as one piece
    assert parent_of["case"] == "rotor"
    assert parent_of["screw"] == "case"
    assert parent_of["motor"] == "screw"
