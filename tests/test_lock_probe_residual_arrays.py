"""The lock probe's residual on whole arrays gives what one form at a time
gives, and moving the parts keeps a zero turn exactly the identity."""

import numpy as np
import pytest
from skrobot.coordinates.math import rotation_matrix

from sw2robot.exporter.modelparts import solver


def _one_by_one(cons, rots, trans, scale):
    """The residual and Jacobian written one mate form at a time."""
    n = len(rots)
    g = np.zeros(len(cons))
    jac = np.zeros((len(cons), 6 * n))
    for i, (ia, ib, form) in enumerate(cons):
        sa, sb = slice(6 * ia, 6 * ia + 6), slice(6 * ib, 6 * ib + 6)
        if form[0] == "t":
            _, u, p = form
            ua = rots[ia] @ u
            xa = rots[ia] @ p + trans[ia]
            xb = rots[ib] @ p + trans[ib]
            g[i] = float(ua @ (xb - xa)) / scale
            jac[i, sa] = np.concatenate([np.cross(ua, xb), -ua]) / scale
            jac[i, sb] = np.concatenate([np.cross(xb, ua), ua]) / scale
        else:
            _, e, f, c0 = form
            ea = rots[ia] @ e
            fb = rots[ib] @ f
            g[i] = float(ea @ fb) - c0
            jac[i, sa] = np.concatenate([np.cross(ea, fb), np.zeros(3)])
            jac[i, sb] = np.concatenate([np.cross(fb, ea), np.zeros(3)])
    return g, jac


def _random_case(rng, n_t, n_r, n_parts=5, same_part=False):
    names = ["base", "arm", "plate", "link", "pin"][:n_parts]
    rots = np.array([rotation_matrix(rng.uniform(0, np.pi),
                                     rng.standard_normal(3))
                     for _ in names])
    trans = rng.standard_normal((len(names), 3))
    cons = []
    for _ in range(n_t):
        ia, ib = rng.integers(0, len(names), 2)
        u = rng.standard_normal(3)
        cons.append((int(ia), int(ib),
                     ("t", u / np.linalg.norm(u), rng.standard_normal(3))))
    for _ in range(n_r):
        ia, ib = rng.integers(0, len(names), 2)
        e, f = rng.standard_normal((2, 3))
        cons.append((int(ia), int(ib), ("r", e, f, float(e @ f))))
    if same_part:
        cons.append((1, 1, ("t", np.array([0.0, 0.0, 1.0]),
                            np.array([0.1, 0.2, 0.3]))))
        cons.append((2, 2, ("r", np.array([1.0, 0.0, 0.0]),
                            np.array([0.0, 1.0, 0.0]), 0.0)))
    order = rng.permutation(len(cons))
    return [cons[i] for i in order], rots, trans


@pytest.mark.parametrize("n_t, n_r", [(7, 5), (6, 0), (0, 6), (0, 0)])
@pytest.mark.parametrize("seed", range(4))
def test_residual_on_arrays_matches_one_form_at_a_time(seed, n_t, n_r):
    rng = np.random.default_rng(seed)
    cons, rots, trans = _random_case(rng, n_t, n_r,
                                     same_part=bool(n_t and n_r))
    scale = 0.37
    g, jac = solver._lock_probe_residual(solver._ProbeForms(cons),
                                         rots, trans, scale)
    g0, jac0 = _one_by_one(cons, rots, trans, scale)
    assert g.shape == g0.shape and jac.shape == jac0.shape
    size = max(1.0, float(np.max(np.abs(jac0), initial=0.0)),
               float(np.max(np.abs(g0), initial=0.0)))
    assert np.max(np.abs(g - g0), initial=0.0) <= 1e-9 * size
    assert np.max(np.abs(jac - jac0), initial=0.0) <= 1e-9 * size


def test_form_on_one_part_keeps_the_second_block():
    # a form naming one part twice: its second block is what is left
    u, p = np.array([0.0, 0.0, 1.0]), np.array([0.2, 0.0, 0.0])
    cons = [(0, 0, ("t", u, p))]
    rots = np.array([rotation_matrix(0.3, [1.0, 0.0, 0.0])])
    trans = np.array([[0.0, 0.1, 0.0]])
    _, jac = solver._lock_probe_residual(solver._ProbeForms(cons),
                                         rots, trans, 1.0)
    ua, xb = rots[0] @ u, rots[0] @ p + trans[0]
    assert np.allclose(jac[0], np.concatenate([np.cross(xb, ua), ua]))


def test_zero_turn_is_exactly_the_identity():
    rots = np.array([np.eye(3), rotation_matrix(0.4, [0.0, 1.0, 0.0])])
    trans = np.array([[0.0, 0.0, 0.0], [0.1, 0.2, 0.3]])
    before = rots.copy()
    step = np.zeros(12)
    step[3:6] = [0.5, 0.0, 0.0]
    solver._lock_probe_apply(rots, trans, step)
    assert np.array_equal(rots, before)
    assert np.array_equal(trans[0], [0.5, 0.0, 0.0])
    assert np.array_equal(trans[1], [0.1, 0.2, 0.3])
