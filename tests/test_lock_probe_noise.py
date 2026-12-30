"""The finite-step probe's answer does not hang on the last bits of the record.

Each hinge below is stated twice, as two mates on one axis often are: the two
pairs of direction rows then agree only to the last bits, and with 1e-13 of
noise on every recorded number their difference is a singular value of about
1e-13.  A Gauss-Newton update that solves along it moves the parts by what
those bits say.  The answer must be the same for every noise seed, and the
same at every step size the probe tries.
"""
import numpy as np
import pytest

from sw2robot.exporter.modelparts import solver

Z = np.array([0.0, 0.0, 1.0])
NOISE = 1e-13
NOISE_SEEDS = range(8)


def _pin(a, b, p):
    p = np.asarray(p, float)
    return [(a, b, ("t", u, p.copy())) for u in np.eye(3)]


def _hinge(a, b, p):
    """``b`` turns against ``a`` about Z through ``p``, stated by two mates."""
    side = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0])]
    rows = [(a, b, ("r", e, Z.copy(), 0.0)) for e in side]
    return _pin(a, b, p) + rows + rows


def _folded():
    """``arm`` and ``plate`` folded flat along ``base``; the lengths 1 + 1 = 2
    lock the triangle, though only at second order."""
    base, arm, plate = 0, 1, 2
    return 3, (_hinge(base, arm, [0.1234567, 0.0456789, 0.0321])
               + _hinge(arm, plate, [1.1234567, 0.0456789, 0.0321])
               + _hinge(plate, base, [2.1234567, 0.0456789, 0.0321]))


def _parallelogram():
    """A four-bar folded along its frame; it moves out of the fold, which the
    first-order solve does not see."""
    base, arm, link, plate = 0, 1, 2, 3
    y, z = 0.0456789, 0.0321
    return 4, (_hinge(base, arm, [0.1234567, y, z])
               + _hinge(arm, link, [1.1234567, y, z])
               + _hinge(link, plate, [4.1234567, y, z])
               + _hinge(plate, base, [3.1234567, y, z]))


def _noisy(cons, seed):
    """``cons`` with up to NOISE added to every recorded number but 0, 1
    and -1."""
    rng = np.random.default_rng(seed)
    out = []
    for a, b, form in cons:
        noisy = [form[0]]
        for x in form[1:]:
            if isinstance(x, np.ndarray):
                keep = (x == 0.0) | (np.abs(x) == 1.0)
                x = np.where(keep, x, x + rng.uniform(-NOISE, NOISE, 3))
                # a unit direction stays exactly 1 nowhere: tilt it too
                if form[0] == "r" or len(noisy) == 1:
                    x = x + np.where(x == 0.0,
                                     rng.uniform(-NOISE, NOISE, 3), 0.0)
            noisy.append(x)
        out.append((a, b, tuple(noisy)))
    return out


@pytest.mark.parametrize("seed", NOISE_SEEDS)
def test_folded_triangle_locked_under_noise(seed):
    n, cons = _folded()
    got = solver._lock_moves_beyond_first_order(n, _noisy(cons, seed),
                                                {"k": (0, 1)})
    assert got["k"] == (False, "")


@pytest.mark.parametrize("seed", NOISE_SEEDS)
def test_folded_four_bar_moves_under_noise(seed):
    n, cons = _parallelogram()
    got = solver._lock_moves_beyond_first_order(n, _noisy(cons, seed),
                                                {"k": (0, 1)})
    assert got["k"] == (True, "")


_SLOW_CAREFUL = pytest.mark.xfail(
    strict=True, reason="a careful try alone at a reduced step closes in on "
    "the fold only linearly and reads the locked triangle as moving; the "
    "probe reaches these tries only after the full step failed")


@pytest.mark.parametrize("scale, careful", [
    pytest.param(scale, careful,
                 marks=[_SLOW_CAREFUL] if careful and scale < 1.0 else [])
    for scale, careful in solver._LOCK_PROBE_TRIES])
def test_answer_alike_at_every_step_size(monkeypatch, scale, careful):
    # a pair that moves only at second order still moves, and one locked
    # only at second order is still locked, whichever try puts it back
    monkeypatch.setattr(solver, "_LOCK_PROBE_TRIES", ((scale, careful),))
    for make, want in ((_folded, False), (_parallelogram, True)):
        n, cons = make()
        for seed in (0, 1):
            got = solver._lock_moves_beyond_first_order(
                n, _noisy(cons, seed), {"k": (0, 1)})
            assert got["k"] == (want, ""), (make.__name__, seed)


def test_update_leaves_rows_that_agree_to_the_last_bits():
    # the doubled hinge's rows differ by noise only: the update must not
    # move the parts along that difference
    n, cons = _folded()
    forms = solver._ProbeForms(_noisy(cons, 0))
    g, jac = solver._lock_probe_residual(
        forms, np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3)), 1.0)
    s = np.linalg.svd(jac, compute_uv=False)
    assert 0.0 < s[s > 1e-15].min() < 1e-11 * s[0]   # the noise direction
    rhs = np.zeros(len(g))
    rhs[np.argmax([f[0] == "r" for _, _, f in cons])] = 1e-13
    dx = solver._lstsq(jac, rhs, solver._LOCK_PROBE_UPDATE_RANK)
    assert np.max(np.abs(dx)) < 1e-10
