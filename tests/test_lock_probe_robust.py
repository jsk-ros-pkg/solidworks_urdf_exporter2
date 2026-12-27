"""The lock probe's answer depends on the mates only.

``_lock_moves_beyond_first_order`` steps an assembly a finite amount and
puts the mates back by Gauss-Newton.  Its answer about a pair must not hang
on how the document happens to be turned, on the last bits of the mate
points, on a least-squares solve that broke off once, nor on idle parts
elsewhere in the same group of bodies.
"""
import numpy as np
import pytest

from sw2robot.exporter.modelparts import solver

Z = np.array([0.0, 0.0, 1.0])


def _pin(a, b, p):
    """Point ``p`` of ``a`` and of ``b`` stay together."""
    p = np.asarray(p, float)
    return [(a, b, ("t", u, p.copy())) for u in np.eye(3)]


def _hinge(a, b, p, axis=Z):
    """``b`` turns against ``a`` about ``axis`` through ``p``."""
    axis = np.asarray(axis, float)
    side = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0])]
    return _pin(a, b, p) + [(a, b, ("r", e, axis.copy(), 0.0)) for e in side]


def _turned(cons, rot, jitter=0.0, seed=0):
    """The same mates in a document turned by ``rot``; points moved by up
    to ``jitter``."""
    rng = np.random.default_rng(seed)
    out = []
    for a, b, f in cons:
        if f[0] == "t":
            p = rot @ f[2] + jitter * rng.uniform(-1, 1, 3)
            out.append((a, b, ("t", rot @ f[1], p)))
        else:
            out.append((a, b, ("r", rot @ f[1], rot @ f[2], f[3])))
    return out


def _rot(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((3, 3)))
    return q if np.linalg.det(q) > 0 else -q


TURNS = [np.eye(3)] + [_rot(s) for s in (1, 2, 3)]


def _folded():
    """``arm`` and ``plate`` folded flat along ``base``: arm from 0 to 1,
    plate from 1 to 2, plate pinned back to base at 2.  The lengths 1 + 1
    = 2 lock the triangle, though only at second order."""
    base, arm, plate = 0, 1, 2
    return 3, (_hinge(base, arm, [0, 0, 0]) + _hinge(arm, plate, [1, 0, 0])
               + _hinge(plate, base, [2, 0, 0]))


def _parallelogram():
    """A four-bar folded along its frame: ``arm`` 0 -> 1, ``link`` 1 -> 4,
    ``plate`` 3 -> 4, frame ``base`` 0 -> 3.  It moves out of the fold."""
    base, arm, link, plate = 0, 1, 2, 3
    return 4, (_hinge(base, arm, [0, 0, 0]) + _hinge(arm, link, [1, 0, 0])
               + _hinge(link, plate, [4, 0, 0])
               + _hinge(plate, base, [3, 0, 0]))


@pytest.mark.parametrize("turn", range(len(TURNS)))
@pytest.mark.parametrize("jitter", [0.0, 1e-12])
def test_folded_linkage_is_locked_however_turned(turn, jitter):
    n, cons = _folded()
    got = solver._lock_moves_beyond_first_order(
        n, _turned(cons, TURNS[turn], jitter, seed=turn), {"k": (0, 1)})
    assert got["k"] == (False, "")


@pytest.mark.parametrize("turn", range(len(TURNS)))
def test_folded_four_bar_still_moves_however_turned(turn):
    n, cons = _parallelogram()
    got = solver._lock_moves_beyond_first_order(
        n, _turned(cons, TURNS[turn]), {"k": (0, 1)})
    assert got["k"] == (True, "")


def test_one_broken_solve_changes_no_answer(monkeypatch):
    n, cons = _folded()
    cons = _turned(cons, TURNS[1])
    keep = list(range(n))
    plain = solver._lock_probe_run(cons, keep)
    real = np.linalg.lstsq
    broke = []

    def once(*args, **kw):
        if not broke:
            broke.append(True)
            raise np.linalg.LinAlgError("SVD did not converge")
        return real(*args, **kw)
    monkeypatch.setattr(solver.np.linalg, "lstsq", once)
    hit = solver._lock_probe_run(cons, keep)
    assert broke
    assert hit["failed"] == [] and hit["unsolved"] == plain["unsolved"]
    assert len(hit["poses"]) == len(plain["poses"])
    pairs = {"k": (0, 1)}
    own = {"k": [f[2] for a, b, f in cons if f[0] == "t" and {a, b} == {0, 1}]}
    assert solver._lock_probe_measure(hit, pairs, own) == \
        solver._lock_probe_measure(plain, pairs, own)


def test_pair_locked_among_many_idle_motions():
    """The folded triangle beside a ``hub`` that carries twenty loose balls:
    sixty idle motions, more than the probe steps along at once."""
    n, cons = _folded()
    hub = n
    cons = cons + _hinge(0, hub, [0, 5, 0])
    n += 1
    for i in range(20):
        cons += _pin(hub, n, [i, 6, 0])
        n += 1
    whole = solver._lock_probe_run(
        solver._lock_probe_hold_welded(cons, frozenset()), list(range(n)))
    assert whole["why"] is not None          # the whole group is too large
    got = solver._lock_moves_beyond_first_order(n, cons, {"k": (0, 1)})
    assert got["k"] == (False, "")


def test_pair_without_mates_of_its_own_among_many_idle_motions():
    """``arm`` and ``plate`` share no mate; both hang on ``base``."""
    base, arm, plate, hub = 0, 1, 2, 3
    cons = (_hinge(base, arm, [0, 0, 0]) + _hinge(base, plate, [1, 0, 0])
            + _hinge(base, hub, [0, 5, 0]))
    n = 4
    for i in range(20):
        cons += _pin(hub, n, [i, 6, 0])
        n += 1
    got = solver._lock_moves_beyond_first_order(n, cons, {"k": (arm, plate)})
    assert got["k"][0] is None
