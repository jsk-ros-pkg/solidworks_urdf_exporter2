"""Every SVD of the exporter goes through ``sw2robot.exporter.linalg.svd``,
which falls back to gesvd when gesdd does not converge on a finite matrix."""

import pathlib
import re

import numpy as np
import pytest
import scipy.linalg

from sw2robot.exporter import linalg
from sw2robot.exporter.modelparts.solver import _svd_rows


def _rows():
    """Rows shaped like a global solve of three bodies (base, arm, plate),
    six columns a body, with one dependent row."""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(14, 18))
    A[-1] = A[0] + A[1]                 # a dependent row: a real nullspace
    return A


def _fail_once(monkeypatch):
    real = np.linalg.svd
    calls = []

    def fake(*a, **k):
        if not calls:
            calls.append(1)
            raise np.linalg.LinAlgError("SVD did not converge")
        return real(*a, **k)
    monkeypatch.setattr(linalg.np.linalg, "svd", fake)
    return calls


@pytest.mark.parametrize("A", [_rows(), _rows().T])
def test_gesdd_failure_falls_back_to_gesvd(monkeypatch, A):
    _fail_once(monkeypatch)
    _, s, vt = _svd_rows(A)
    _, s_ref, vt_ref = scipy.linalg.svd(
        A, full_matrices=A.shape[0] < A.shape[1], lapack_driver="gesvd")
    assert vt.shape == (A.shape[1], A.shape[1])
    np.testing.assert_allclose(s, s_ref)
    rank = int((s > 1e-8 * s[0]).sum())
    null, null_ref = vt[rank:].T, vt_ref[rank:].T
    # the same nullspace: each basis is spanned by the other
    np.testing.assert_allclose(null @ (null.T @ null_ref), null_ref,
                               atol=1e-10)
    np.testing.assert_allclose(A @ null, 0, atol=1e-10)


def test_nan_matrix_raises_without_retry(monkeypatch):
    A = _rows()
    A[2, 3] = np.nan
    monkeypatch.setattr(scipy.linalg, "svd",
                        lambda *a, **k: pytest.fail("NaN retried"))
    with pytest.raises(np.linalg.LinAlgError, match="NaN or an infinity"):
        _svd_rows(A)


def test_both_drivers_failing_raises(monkeypatch):
    def fail(*a, **k):
        raise np.linalg.LinAlgError("SVD did not converge")
    monkeypatch.setattr(linalg.np.linalg, "svd", fail)
    monkeypatch.setattr(scipy.linalg, "svd", fail)
    with pytest.raises(np.linalg.LinAlgError, match=r"gesdd .* gesvd"):
        _svd_rows(_rows())


def test_no_svd_outside_the_helper():
    root = pathlib.Path(linalg.__file__).parent
    found = [str(p.relative_to(root)) for p in root.rglob("*.py")
             if p.name != "linalg.py"
             and re.search(r"linalg\.svd\(", p.read_text(encoding="utf-8"))]
    assert found == []
