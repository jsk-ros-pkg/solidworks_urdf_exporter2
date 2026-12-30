"""A step the mates cannot be put back after leaves the other answers alone.

Whether a re-solve converges near a singular pose hangs on the last bits of
the record: in one build a step is put back at the full size, in another
only at a reduced one, or not at all.  The probe's answer must be the same
either way: a reduced step must not read what Gauss-Newton has still to go
as motion, and a step that is missing must not take away the answer about a
pair that a part of the mates locks.
"""
import numpy as np
import pytest

from sw2robot.exporter.modelparts import solver

Z = np.array([0.0, 0.0, 1.0])
NOISE = 1e-13


def _pin(a, b, p):
    p = np.asarray(p, float)
    return [(a, b, ("t", u, p.copy())) for u in np.eye(3)]


def _hinge(a, b, p):
    """``b`` turns against ``a`` about Z through ``p``."""
    side = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0])]
    return _pin(a, b, p) + [(a, b, ("r", e, Z.copy(), 0.0)) for e in side]


def _noisy(cons, seed):
    """``cons`` with up to NOISE added to every nonzero recorded number."""
    if seed is None:
        return cons
    rng = np.random.default_rng(seed)
    out = []
    for a, b, form in cons:
        noisy = [form[0]]
        for x in form[1:]:
            if isinstance(x, np.ndarray):
                x = x + np.where(x == 0.0, 0.0, rng.uniform(-NOISE, NOISE, 3))
            noisy.append(x)
        out.append((a, b, tuple(noisy)))
    return out


# base 0, arm 1, plate 2: folded flat, 1 + 1 = 2 locks them at second order
TRIANGLE = (_hinge(0, 1, [0.1234567, 0.0456789, 0.0321])
            + _hinge(1, 2, [1.1234567, 0.0456789, 0.0321])
            + _hinge(2, 0, [2.1234567, 0.0456789, 0.0321]))
# base 0, crank 3, rod 4, rocker 5: a parallelogram folded along base, which
# moves out of the fold
FOUR_BAR = (_hinge(0, 3, [0.1234567, 1.0456789, 0.0321])
            + _hinge(3, 4, [1.1234567, 1.0456789, 0.0321])
            + _hinge(4, 5, [4.1234567, 1.0456789, 0.0321])
            + _hinge(5, 0, [3.1234567, 1.0456789, 0.0321]))


def _fail_tries(monkeypatch, failing):
    """Make the tries of each step at the sizes in ``failing`` (fractions of
    the step) end without a pose, as where the record's last bits keep
    Gauss-Newton from the mates."""
    real = solver._lock_probe_solve

    def solve(local, eye, zero, size, step, careful, spent, factor_cost):
        out = real(local, eye, zero, size, step, careful, spent, factor_cost)
        reach = max(max(np.linalg.norm(step[i:i + 3]),
                        np.linalg.norm(step[i + 3:i + 6]) / size)
                    for i in range(0, len(step), 6)) / solver._LOCK_PROBE_STEP
        if any(abs(reach - f) < 1e-9 for f in failing):
            return None, None, False, out[3]
        return out
    monkeypatch.setattr(solver, "_lock_probe_solve", solve)


@pytest.mark.parametrize("seed", [None, 0, 1, 2, 3])
@pytest.mark.parametrize("failing", [(), (1.0,), (1.0, 0.5),
                                     (1.0, 0.5, 0.25)])
def test_answer_does_not_hang_on_which_try_puts_a_step_back(
        monkeypatch, seed, failing):
    _fail_tries(monkeypatch, failing)
    # the locked triangle alone, and beside a four-bar that does not free it
    for n, cons in ((3, TRIANGLE), (6, TRIANGLE + FOUR_BAR)):
        got = solver._lock_moves_beyond_first_order(
            n, _noisy(cons, seed), {"k": (0, 1)})
        assert got["k"] == (False, ""), (n, seed, failing)
    got = solver._lock_moves_beyond_first_order(
        6, _noisy(TRIANGLE + FOUR_BAR, seed), {"k": (0, 3)})
    assert got["k"] == (True, ""), (seed, failing)


def test_missing_step_leaves_a_pair_its_own_mates_lock(monkeypatch):
    # every step of the whole group fails; the triangle's own mates still
    # lock base and arm, which no step of the four-bar could change
    real = solver._lock_probe_solve

    def solve(local, eye, zero, size, step, careful, spent, factor_cost):
        out = real(local, eye, zero, size, step, careful, spent, factor_cost)
        if len(eye) == 6:
            return None, None, False, out[3]
        return out
    monkeypatch.setattr(solver, "_lock_probe_solve", solve)
    cons = TRIANGLE + FOUR_BAR
    got = solver._lock_moves_beyond_first_order(
        6, cons, {"arm": (0, 1), "rocker": (3, 5)})
    assert got["arm"] == (False, "")
    # crank and rocker share no mate: nothing but the whole group, whose
    # steps are missing, can tell
    assert got["rocker"][0] is None
    assert "could not be put back" in got["rocker"][1]
