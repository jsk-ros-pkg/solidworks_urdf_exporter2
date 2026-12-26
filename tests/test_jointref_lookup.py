"""JointIndex.match looks references up in maps made once, same answers."""

import random

import numpy as np
import pytest

from sw2robot.exporter import jointref
from sw2robot.exporter.jointref import JointIndex, JointMatch, pair_key
from sw2robot.exporter.modelparts import hardware


def _old_match(index, ref, by_child=False):
    """The rule as it was: walk every joint for every reference."""
    ends, display = dict(index.ends), dict(index.display)
    ref = str(ref)
    if ref in ends:
        return JointMatch(ref, None, "key")
    pairs = [k for k, (p, c) in ends.items()
             if ref == pair_key(c, p) or (ref == pair_key(p, c) and ref != k)]
    if len(pairs) == 1:
        key = pairs[0]
        return JointMatch(key, f"'{ref}' names the pair of joint '{key}' "
                               f"(its id since the row was written); use "
                               f"'{key}'", "pair")
    if pairs:
        return JointMatch(None, f"'{ref}' names the pair of {len(pairs)} "
                                f"joints ({', '.join(sorted(pairs))}) -- "
                                "applied to none", "ambiguous")
    owners = [k for k in display.get(ref, []) if k in ends]
    if len(owners) == 1:
        return JointMatch(owners[0], None, "display")
    if by_child:
        kids = [k for k, (_p, c) in ends.items() if c == ref]
        if len(kids) == 1:
            return JointMatch(kids[0], f"'{ref}' is the child of joint "
                                       f"'{kids[0]}'; use '{kids[0]}'",
                              "child")
        if kids:
            return JointMatch(None, f"'{ref}' is the child of {len(kids)} "
                                    "joints -- applied to none", "ambiguous")
    return JointMatch(None, f"'{ref}' matched no joint", "none")


def _random_index(rng):
    names = ["base", "arm", "plate", "a__b", "a", "b"]
    rows = []
    for _ in range(rng.randint(0, 7)):
        row = {"parent": rng.choice(names), "child": rng.choice(names)}
        if rng.random() < 0.3:
            row["name"] = rng.choice([*names, "arm__plate", "plate__arm"])
        rows.append(row)
    joint_names = {}
    for _ in range(rng.randint(0, 3)):
        joint_names[rng.choice([*names, "base__arm", "x"])] = rng.choice(
            [*names, "shoulder"])
    return JointIndex.from_rows(rows, joint_names), names


def test_match_same_as_old_rule_on_random_indexes():
    rng = random.Random(7)
    kinds = set()
    for _ in range(3000):
        index, names = _random_index(rng)
        refs = set(names) | {"shoulder", "x"}
        refs |= {pair_key(a, b) for a in names for b in names}
        refs |= {pair_key(b, a) for a, b in index.ends.values()}
        for ref in sorted(refs):
            for by_child in (False, True):
                got = index.match(ref, by_child=by_child)
                assert got == _old_match(index, ref, by_child), (
                    dict(index.ends), dict(index.display), ref)
                kinds.add(got.how)
    assert kinds == set(jointref.MATCH_KINDS)


def test_match_does_not_walk_joints_per_reference(monkeypatch):
    rows = [{"parent": f"arm{i}", "child": f"arm{i + 1}"} for i in range(200)]
    index = JointIndex.from_rows(rows)
    calls = []
    real = jointref.pair_key
    monkeypatch.setattr(jointref, "pair_key",
                        lambda p, c: calls.append(1) or real(p, c))
    for i in range(200):
        assert index.match(f"arm{i + 1}__arm{i}").key == f"arm{i}__arm{i + 1}"
        assert index.match(f"arm{i + 1}", by_child=True).how == "child"
    assert len(calls) == 0


def test_index_cannot_go_stale():
    index = JointIndex.from_rows([{"parent": "base", "child": "arm"}],
                                 {"base__arm": "shoulder"})
    with pytest.raises(TypeError):
        index.ends["arm__plate"] = ("arm", "plate")
    with pytest.raises(TypeError):
        index.display["elbow"] = ["base__arm"]
    with pytest.raises(AttributeError):
        index.ends = {}
    # a dict passed in and changed later does not reach the index
    ends = {"base__arm": ("base", "arm")}
    index = JointIndex(ends=ends)
    ends["arm__plate"] = ("arm", "plate")
    assert index.match("plate__arm").how == "none"


def test_on_line_split_gives_same_answers():
    rng = np.random.default_rng(3)
    for _ in range(5000):
        p, lp = rng.normal(size=3) * 0.01, rng.normal(size=3) * 0.01
        d = rng.normal(size=3)
        ld = d + rng.normal(size=3) * rng.choice([0, 1e-9, 1e-4, 1])
        if rng.random() < 0.3:
            lp = p + ld * rng.normal() + rng.normal(size=3) * 1e-5
        if rng.random() < 0.05:
            d = np.zeros(3)
        old = _old_on_line(p, d, (lp, ld))
        assert hardware._on_line(p, d, (lp, ld)) == old
        assert hardware._axes_on_line(hardware._unit_axis(p, d),
                                      hardware._unit_axis(lp, ld)) == old


def _old_on_line(point, direction, line):
    lp, ld = (np.asarray(v, float) for v in line)
    d = np.asarray(direction, float)
    nd, nl = float(np.linalg.norm(d)), float(np.linalg.norm(ld))
    if nd < 1e-9 or nl < 1e-9:
        return False
    d, ld = d / nd, ld / nl
    if abs(float(d @ ld)) < hardware._ACTUATED_PARALLEL:
        return False
    v = np.asarray(point, float) - lp
    return (float(np.linalg.norm(v - ld * float(v @ ld)))
            <= hardware._ACTUATED_AXIS_TOL)
