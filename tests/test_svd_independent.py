"""The build's answer must not depend on which SVD the machine returns.

An SVD is unique only up to the sign of each singular pair and, where
singular values are equal (a null space above all), up to a rotation among
them.  Intel and AMD kernels pick differently, and the same assembly came out
with a slide's axis negated or a different copy of a part entered first.
These tests replace numpy's SVD with another valid decomposition and expect
the same output."""
from collections import OrderedDict

import numpy as np
import pytest
from test_classify_geo import X, Z, dist_planes, dup
from test_transient_global_lock import four_bar, slider_crank

from sw2robot.exporter import mate_relation
from sw2robot.exporter.jointcfg import _yaml_vec_num
from sw2robot.exporter.mass_model import _without_noise
from sw2robot.exporter.mate_relation import (
    canonical_basis,
    canonical_sign,
    classify_edge_geo,
)
from sw2robot.exporter.model import build_model

_SVD = np.linalg.svd


def _rotation(rng, k):
    q, r = np.linalg.qr(rng.standard_normal((k, k)))
    return q * np.sign(np.diag(r))


def other_machine_svd(seed):
    """An ``np.linalg.svd`` that returns another valid decomposition."""
    rng = np.random.default_rng(seed)

    def svd(a, full_matrices=True, compute_uv=True, hermitian=False):
        res = _SVD(a, full_matrices=full_matrices, compute_uv=compute_uv,
                   hermitian=hermitian)
        if not compute_uv or np.ndim(a) != 2:
            return res
        u, s, vt = (np.array(x) for x in res)
        scale = float(s[0]) if len(s) and s[0] > 0 else 1.0
        rank = int(np.sum(s > 1e-12 * scale))
        i = 0
        while i < rank:                 # equal singular values turn together
            j = i + 1
            while j < rank and abs(s[j] - s[i]) <= 1e-10 * scale:
                j += 1
            q = _rotation(rng, j - i)
            u[:, i:j] = u[:, i:j] @ q
            vt[i:j] = q.T @ vt[i:j]
            i = j
        if vt.shape[0] > rank:          # the null space turns freely
            vt[rank:] = _rotation(rng, vt.shape[0] - rank) @ vt[rank:]
        if u.shape[1] > rank:
            u[:, rank:] = u[:, rank:] @ _rotation(rng, u.shape[1] - rank)
        return u, s, vt
    return svd


@pytest.fixture
def svd_of(monkeypatch):
    """Switch numpy's SVD to the one of machine ``seed`` (None: numpy's)."""
    def use(seed):
        monkeypatch.setattr(mate_relation, "_GEOMETRY_CACHE", OrderedDict())
        monkeypatch.setattr(np.linalg, "svd",
                            _SVD if seed is None else other_machine_svd(seed))
    return use


def test_the_stand_in_svd_is_a_valid_decomposition():
    a = np.random.default_rng(3).standard_normal((5, 8))
    a[4] = a[0] + a[1]
    u, s, vt = other_machine_svd(1)(a, full_matrices=True)
    smat = np.zeros((5, 8))
    smat[:5, :5] = np.diag(s)
    assert np.allclose(u @ smat @ vt, a)
    assert np.allclose(vt @ vt.T, np.eye(8))
    _, _, vt0 = _SVD(a, full_matrices=True)
    assert not np.allclose(np.abs(vt[4:]), np.abs(vt0[4:]))


def test_canonical_basis_depends_only_on_the_span():
    rng = np.random.default_rng(0)
    basis = np.linalg.qr(rng.standard_normal((6, 3)))[0]
    turned = basis @ _rotation(rng, 3) * np.array([1.0, -1.0, 1.0])
    a, b = canonical_basis(basis), canonical_basis(turned)
    assert np.allclose(a, b, atol=1e-12)
    assert np.allclose(a.T @ a, np.eye(3))
    assert np.allclose(a @ a.T, basis @ basis.T)


def test_a_tie_for_the_leading_entry_goes_to_the_first():
    v = np.array([-1.0, 1.0, 0.0]) / np.sqrt(2.0)
    assert np.allclose(canonical_sign(v), -v)
    assert np.allclose(canonical_sign(-v), -v)
    assert np.allclose(canonical_sign([0.0, 0.0, -1.0]), [0.0, 0.0, 1.0])


@pytest.mark.parametrize("normal", [
    X, [1.0, -1.0, 0.0], [1.0, -2.0, 0.3]], ids=["axis", "tie", "slant"])
def test_a_slide_axis_does_not_depend_on_the_svd(svd_of, normal):
    normal = list(np.asarray(normal) / np.linalg.norm(normal))
    mates = dup(dist_planes([0, 0, 0], normal), dist_planes([0, 0, 0], Z))
    svd_of(None)
    jt, (_, ref), _ = classify_edge_geo(mates)
    assert jt == "prismatic"
    for seed in range(1, 9):
        svd_of(seed)
        _, (_, axis), _ = classify_edge_geo(mates)
        assert np.array_equal(axis, ref), seed


def _fingerprint(model):
    joints = [(j.name, j.jtype, j.parent, j.child,
               None if j.axis is None else tuple(np.round(j.axis, 9)),
               j.lower, j.upper, bool(j.mimic)) for j in model.joints]
    closures = sorted(tuple(sorted((c["link_a"], c["link_b"])))
                      for c in (model.loop_closures or {}).get("closures", []))
    return joints, closures


@pytest.mark.parametrize("graph", [
    lambda: slider_crank(60), lambda: slider_crank(90),
    lambda: four_bar(30), lambda: four_bar(0)],
    ids=["slider-crank", "slider-crank-stationary", "four-bar",
         "four-bar-stationary"])
def test_a_closed_loop_builds_the_same_on_any_svd(svd_of, graph):
    svd_of(None)
    ref = _fingerprint(build_model(graph()))
    for seed in range(1, 5):
        svd_of(seed)
        assert _fingerprint(build_model(graph())) == ref, seed


def test_an_axis_entry_of_negative_zero_is_written_as_zero():
    assert [_yaml_vec_num(v) for v in (-0.0, 0.0, -1.0, 0.25)] \
        == ["0", "0", "-1", "0.25"]


def test_inertial_rounding_noise_is_zero():
    info = {"mass": 0.1, "com": [0.01, 1.2e-17, -3e-19],
            "inertia": (2e-5, -2.2e-23, 4.4e-24, 3e-5, 1e-9, 4e-5),
            "method": "solidworks"}
    out = _without_noise(info)
    assert out["com"] == [0.01, 0.0, 0.0]
    assert out["inertia"] == (2e-5, 0.0, 0.0, 3e-5, 1e-9, 4e-5)
    assert info["inertia"][1] == -2.2e-23          # the input is not changed


def test_a_tiny_parts_real_values_are_kept():
    # an M1 screw: 0.03 g, moments ~1e-12 kg m^2 and real products ~1e-13,
    # its com 0.5 mm off the link origin with a real 2 nm component
    info = {"mass": 3e-5, "com": [5e-4, 2e-9, 0.0],
            "inertia": (1.2e-12, 3e-13, -2e-13, 1.1e-12, 1e-13, 4e-13),
            "method": "solidworks"}
    out = _without_noise(info)
    assert out["inertia"] == info["inertia"]
    assert out["com"] == info["com"]
    # ... while its own rounding noise still goes
    noisy = dict(info, com=[5e-4, 2e-9, 3e-20],
                 inertia=(1.2e-12, 4e-27, -2e-13, 1.1e-12, 1e-13, 4e-13))
    out = _without_noise(noisy)
    assert out["inertia"] == (1.2e-12, 0.0, -2e-13, 1.1e-12, 1e-13, 4e-13)
    assert out["com"] == [5e-4, 2e-9, 0.0]


def test_an_authored_inertial_is_left_as_written():
    info = {"mass": 0.1, "com": [1e-17, 0.0, 0.0],
            "inertia": (1.0, 1e-20, 0.0, 1.0, 0.0, 1.0), "method": "sw2urdf"}
    assert _without_noise(info) == info
