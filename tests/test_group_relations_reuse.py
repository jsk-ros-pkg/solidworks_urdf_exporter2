"""The relations between rigid groups are solved once for the same mates.

A rebuild from the generated rows with the same components and mates reuses
the whole-assembly solve of the build before it; a changed mate solves again,
and either way the model, the log and the build notes are what a fresh
process gives.
"""
import contextlib
import io
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from sw2robot.exporter import jointcfg
from sw2robot.exporter import report as _report
from sw2robot.exporter.model import build_model
from sw2robot.exporter.modelparts import solver, tree
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    MateEdge,
    MateGeo,
)

CYL, PLANE = 4, 3


def _comp(name, xyz=(0, 0, 0), fixed=False):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(
        name=name, link_name=name, part_path=f"{name}.SLDPRT",
        is_subassembly=False, world=[float(x) for x in w.flatten()],
        fixed=fixed)


def _geo(mtype, ents, radius=0.002):
    return MateGeo(type=mtype, etypes=[e[0] for e in ents],
                   points=[list(map(float, e[1])) for e in ents],
                   dirs=[list(map(float, e[2])) for e in ents],
                   radii=[radius if e[0] == CYL else None for e in ents])


def _edge(a, b, mates):
    return MateEdge(a=a, b=b, types=[m.type for m in mates], mates=mates)


def _face(p, n):
    return _geo("COINCIDENT", [(PLANE, p, n), (PLANE, p, n)])


def _bolted(a, b, at):
    x, y, z = at
    z_ = [0.0, 0.0, 1.0]
    return _edge(a, b, [
        _geo("CONCENTRIC", [(CYL, [x, y, z], z_), (CYL, [x, y, z], z_)]),
        _geo("CONCENTRIC", [(CYL, [x + 0.04, y, z], z_),
                            (CYL, [x + 0.04, y, z], z_)]),
        _face([x, y, z], z_)])


def _graph(comps, edges):
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=comps, edges=edges, ground=["base"],
                      base="base")


def _hinged():
    """``arm`` bolted on ``base``, ``plate`` turning on ``arm``: no pair of
    rigid groups with more than one edge between them."""
    comps = [_comp("base", fixed=True), _comp("arm", (0, 0.05, 0)),
             _comp("plate", (0, 0.05, 0.02))]
    z_ = [0.0, 0.0, 1.0]
    return _graph(comps, [
        _bolted("base", "arm", (0.0, 0.05, 0.0)),
        _edge("arm", "plate", [
            _geo("CONCENTRIC", [(CYL, [0, 0.05, 0.02], z_),
                                (CYL, [0, 0.05, 0.02], z_)]),
            _face([0, 0.05, 0.02], z_)])])


def _slide(end_face=False):
    """A plate on the base's top face, its side face on ``arm``: two edges
    between the same two rigid groups, read together as one slide -- or,
    with an end face on ``arm`` too, held still."""
    comps = [_comp("base", fixed=True), _comp("arm", (0, 0.05, 0)),
             _comp("plate", (0, 0.02, 0.01))]
    side = [_face([0, 0.04, 0.02], [0, 1, 0])]
    if end_face:
        side.append(_face([0.05, 0.04, 0.02], [1, 0, 0]))
    return _graph(comps, [
        _bolted("base", "arm", (0.0, 0.05, 0.0)),
        _edge("plate", "base", [_face([0, 0, 0.01], [0, 0, 1])]),
        _edge("plate", "arm", side)])


def _build(graph, config=None):
    """(joints, log, notes) of one build."""
    with _report.collecting() as notes, \
            contextlib.redirect_stdout(io.StringIO()) as out:
        model = build_model(graph, config=config)
    joints = sorted((j.parent, j.child, j.jtype,
                     tuple(np.round(np.asarray(j.axis, float), 9))
                     if j.axis is not None else None,
                     tuple(np.round(np.asarray(j.xyz, float), 9)))
                    for j in model.joints)
    return model, joints, out.getvalue(), list(notes)


def _rows(model, tmp_path):
    path = tmp_path / "j.yaml"
    jointcfg.write_template(model, str(path))
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture
def solves(monkeypatch):
    """Count the whole-assembly solves and finite-step checks, from an
    empty store."""
    monkeypatch.setattr(tree, "_relations", type(tree._relations)())
    count = {"solve": 0, "finite": 0}
    demote, finite = (tree._demote_globally_locked,
                      solver._lock_moves_beyond_first_order)

    def counted_demote(*a, **kw):
        count["solve"] += 1
        return demote(*a, **kw)

    def counted_finite(*a, **kw):
        count["finite"] += 1
        return finite(*a, **kw)
    monkeypatch.setattr(tree, "_demote_globally_locked", counted_demote)
    monkeypatch.setattr(solver, "_lock_moves_beyond_first_order",
                        counted_finite)
    return count


def test_rebuild_from_rows_does_not_solve_again(solves, tmp_path):
    graph = _hinged()
    model, joints, _log, _notes = _build(graph)
    assert [j[2] for j in joints if j[2] != "fixed"] == ["revolute"]
    assert solves["solve"] == 1
    finite = solves["finite"]
    rows = _rows(model, tmp_path)
    for _ in range(3):
        again = _build(graph, config=rows)
        assert again[1] == joints
    assert solves == {"solve": 1, "finite": finite}


def test_reused_answer_is_what_a_fresh_process_gives(solves, tmp_path):
    graph = _slide()
    model, joints, log, notes = _build(graph)
    rows = _rows(model, tmp_path)
    reused = _build(graph, config=rows)
    assert solves["solve"] == 1
    tree._relations.clear()
    fresh = _build(graph, config=rows)
    assert solves["solve"] == 2
    assert reused[1:] == fresh[1:]
    assert "merged mates" in reused[2]
    # the first build again, from the store: the same log and notes
    first_again = _build(graph)
    assert solves["solve"] == 2
    assert first_again[1:] == (joints, log, notes)


def test_rebuild_after_a_mate_changed_solves_again(solves, tmp_path):
    graph = _slide()
    model, joints, _log, _notes = _build(graph)
    rows = _rows(model, tmp_path)
    changed = _slide(end_face=True)
    after = _build(changed, config=rows)
    assert solves["solve"] == 2
    tree._relations.clear()
    fresh = _build(changed, config=rows)
    assert after[1:] == fresh[1:]
    assert "merged mates" not in after[2]


def test_a_changed_setting_solves_again(solves, monkeypatch, tmp_path):
    graph = _hinged()
    model = _build(graph)[0]
    rows = _rows(model, tmp_path)
    monkeypatch.setattr(solver, "_GLOBAL_SOLVE_MAX_BODIES", 2)
    _build(graph, config=rows)
    assert solves["solve"] == 2


def _hinge(a, b, at):
    """``b`` turning on ``a`` about z through ``at``."""
    z_ = [0.0, 0.0, 1.0]
    return _edge(a, b, [_geo("CONCENTRIC", [(CYL, at, z_), (CYL, at, z_)]),
                        _face(at, z_)])


def _triangle():
    """``base``, ``arm`` and ``plate`` pinned in a ring by three parallel
    hinges: each pair could turn, the three together hold still."""
    comps = [_comp("base", fixed=True), _comp("arm", (0.1, 0, 0)),
             _comp("plate", (0.05, 0.08, 0))]
    return _graph(comps, [_hinge("base", "arm", [0.1, 0.0, 0.0]),
                          _hinge("arm", "plate", [0.05, 0.08, 0.0]),
                          _hinge("plate", "base", [0.0, 0.0, 0.0])])


@pytest.mark.parametrize("make, line", [(_slide, "merged mates"),
                                        (_triangle, "global solve:")])
def test_reused_call_prints_what_the_first_printed(make, line, monkeypatch):
    """Every line the solve prints is kept: what reaches the console while
    it runs is what the stored answer prints again, word for word."""
    solve = tree._read_group_relations
    printed = []

    def watched(comps, adjacency):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            result = solve(comps, adjacency)
        printed.append(out.getvalue())
        sys.stdout.write(out.getvalue())
        return result
    monkeypatch.setattr(tree, "_read_group_relations", watched)
    graph = make()
    _model, joints, log, notes = _build(graph)
    assert len(printed) == 1 and line in printed[0]
    (kept,) = tree._relations.values()
    assert "".join(f"{s}\n" for s in kept[3]) == printed[0]
    assert _build(graph)[1:] == (joints, log, notes)
    assert len(printed) == 1


def _solve_saying(lines, pause):
    """A stand-in for the solve: says its ``lines`` with ``pause`` seconds
    between them."""
    def solve(comps, adjacency):
        for i, line in enumerate(lines):
            if i:
                time.sleep(pause)
            _report.say(line)
        return {}, set(), set(), set(), {}
    return solve


def _parts(*names):
    return [SimpleNamespace(name=n, part_path=f"{n}.SLDPRT", grounded=False)
            for n in names]


def test_overlapping_solves_leave_stdout_as_it_was(monkeypatch):
    """Two solves at once in two threads (the editor's jobs): the process
    keeps its ``sys.stdout`` and each solve's lines are printed once."""
    pauses = {"arm": 0.2, "plate": 0.5}

    def solve(comps, adjacency):
        name = comps[0].name
        return _solve_saying([f"{name} starts", f"{name} ends"],
                             pauses[name])(comps, adjacency)
    monkeypatch.setattr(tree, "_read_group_relations", solve)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        first = threading.Thread(
            target=tree.read_group_relations, args=(_parts("arm"), {}))
        second = threading.Thread(
            target=tree.read_group_relations, args=(_parts("plate"), {}))
        first.start()
        time.sleep(0.05)
        second.start()
        first.join()
        second.join()
        assert sys.stdout is out
    assert sorted(out.getvalue().splitlines()) == [
        "arm ends", "arm starts", "plate ends", "plate starts"]


def test_line_of_another_thread_is_not_kept(monkeypatch):
    """A line another thread prints while the solve runs is printed once,
    by that thread; the reused answer prints only the solve's own lines."""
    monkeypatch.setattr(tree, "_read_group_relations",
                        _solve_saying(["solve starts", "solve ends"], 0.3))
    parts = _parts("base", "arm")

    def other():
        time.sleep(0.1)
        print("another build")
    with contextlib.redirect_stdout(io.StringIO()) as out:
        beside = threading.Thread(target=other)
        beside.start()
        tree.read_group_relations(parts, {})
        beside.join()
    assert sorted(out.getvalue().splitlines()) == [
        "another build", "solve ends", "solve starts"]
    with contextlib.redirect_stdout(io.StringIO()) as again:
        tree.read_group_relations(parts, {})
    assert again.getvalue() == "solve starts\nsolve ends\n"
