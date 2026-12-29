"""A mate the robot does not represent between two links is reported.

A gear, rack and pinion or slot mate gives the twist analysis no rows, so
the build makes the two joints it joins independent.  It does not read a
ratio; it says, in the build report and the log, which mate between which
links is not in the robot.  No note when the parts share a link.
"""
import numpy as np

from sw2robot.exporter import report
from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import ComponentState, GraphState, MateEdge, MateGeo

LINE, CYL, PLANE = 1, 4, 3
Z, X, Y = [0, 0, 1], [1, 0, 0], [0, 1, 0]


def _comp(name, xyz=(0, 0, 0), fixed=False):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(name=name, link_name=name, is_subassembly=False,
                          world=[float(x) for x in w.flatten()], fixed=fixed)


def _geo(mtype, ents):
    return MateGeo(type=mtype, etypes=[e[0] for e in ents],
                   points=[list(map(float, e[1])) for e in ents],
                   dirs=[list(map(float, e[2])) for e in ents],
                   radii=[None] * len(ents))


def _edge(a, b, mates):
    return MateEdge(a=a, b=b, types=[m.type for m in mates], mates=mates)


def _hinge(a, b, x):
    p = [x, 0.0, 0.0]
    return _edge(a, b, [_geo("CONCENTRIC", [(CYL, p, Z)] * 2),
                        _geo("COINCIDENT", [(PLANE, p, Z)] * 2)])


def _slide(a, b):
    p = [0.0, 0.1, 0.0]
    return _edge(a, b, [_geo("COINCIDENT", [(PLANE, p, Z)] * 2),
                        _geo("COINCIDENT", [(PLANE, p, Y)] * 2)])


def _build(comps, edges, base="plate"):
    g = GraphState(robot_name="toy", source_assembly="toy.SLDASM",
                   components=comps, edges=edges, base=base)
    with report.collecting() as notes:
        model = build_model(g)
    return model, [n for n in notes if "coupling it states" in n.message]


def test_gear_pair_is_reported(capsys):
    comps = [_comp("plate", fixed=True), _comp("gear_a"),
             _comp("gear_b", (0.05, 0, 0))]
    edges = [_hinge("plate", "gear_a", 0.0), _hinge("plate", "gear_b", 0.05),
             _edge("gear_a", "gear_b",
                   [_geo("GEAR", [(CYL, [0, 0, 0], Z),
                                  (CYL, [0.05, 0, 0], Z)])])]
    model, notes = _build(comps, edges)
    assert sorted(j.jtype for j in model.joints) == ["revolute", "revolute"]
    assert not any(j.mimic for j in model.joints)
    assert len(notes) == 1
    assert "GEAR" in notes[0].message
    assert "gear_a--gear_b" in notes[0].message
    assert "GEAR mate" in capsys.readouterr().out


def test_rack_on_a_pinion_is_reported():
    comps = [_comp("plate", fixed=True), _comp("pinion"),
             _comp("rack", (0, 0.1, 0))]
    edges = [_hinge("plate", "pinion", 0.0), _slide("plate", "rack"),
             _edge("pinion", "rack",
                   [_geo("RACKPINION", [(CYL, [0, 0, 0], Z),
                                        (LINE, [0, 0.02, 0], X)])])]
    model, notes = _build(comps, edges)
    assert sorted(j.jtype for j in model.joints) == ["prismatic", "revolute"]
    assert [("RACKPINION" in n.message, "pinion--rack" in n.message)
            for n in notes] == [(True, True)]


def test_slot_of_a_scotch_yoke_is_reported():
    comps = [_comp("base", fixed=True), _comp("crank"),
             _comp("yoke", (0, 0.1, 0))]
    pin = [0.03, 0.0, 0.0]
    edges = [_hinge("base", "crank", 0.0), _slide("base", "yoke"),
             _edge("crank", "yoke",
                   [_geo("SLOT", [(CYL, pin, Z), (PLANE, pin, X)])])]
    model, notes = _build(comps, edges, base="base")
    assert sorted(j.jtype for j in model.joints) == ["prismatic", "revolute"]
    assert len(notes) == 1
    assert "SLOT mate" in notes[0].message
    assert "crank--yoke" in notes[0].message


def test_no_note_when_both_parts_are_on_one_link():
    comps = [_comp("plate", fixed=True), _comp("arm"),
             _comp("gear_a"), _comp("gear_b", (0.05, 0, 0))]
    for c in comps[2:]:
        c.link_name = "arm"
    edges = [_hinge("plate", "arm", 0.0),
             _edge("arm", "gear_a", [_geo("LOCK", [(PLANE, [0, 0, 0], Z)])]),
             _edge("arm", "gear_b", [_geo("LOCK", [(PLANE, [0, 0, 0], Z)])]),
             _edge("gear_a", "gear_b",
                   [_geo("GEAR", [(CYL, [0, 0, 0], Z),
                                  (CYL, [0.05, 0, 0], Z)])])]
    _model, notes = _build(comps, edges)
    assert notes == []
