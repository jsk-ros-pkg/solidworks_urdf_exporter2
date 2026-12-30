"""The one place the exporter computes a singular value decomposition.

``numpy.linalg.svd`` calls LAPACK's gesdd (divide and conquer).  Some LAPACK
builds (Apple Accelerate among them) now and then report that gesdd did not
converge on a finite matrix.  gesvd (QR iteration) computes the same
decomposition by another algorithm, so :func:`svd` falls back to it then.
A matrix holding a NaN or an infinity is never retried: it raises.
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


def svd(A, full_matrices=True, compute_uv=True):
    """Singular value decomposition of ``A``, as :func:`numpy.linalg.svd`.

    Parameters
    ----------
    A : array_like
        ``(m, n)`` matrix.
    full_matrices : bool
        As :func:`numpy.linalg.svd`.
    compute_uv : bool
        As :func:`numpy.linalg.svd`; when false only the singular values.

    Returns
    -------
    tuple or numpy.ndarray
        ``(u, s, vt)``, or ``s`` when ``compute_uv`` is false.

    Raises
    ------
    numpy.linalg.LinAlgError
        When ``A`` holds a NaN or an infinity, or when gesdd and gesvd both
        fail to converge.
    """
    A = np.asarray(A, float)
    if not np.isfinite(A).all():
        raise np.linalg.LinAlgError(
            f"SVD of a {A.shape[0]}x{A.shape[1]} matrix holding a NaN or "
            "an infinity: the rows built for it are wrong")
    try:
        return np.linalg.svd(A, full_matrices=full_matrices,
                             compute_uv=compute_uv)
    except np.linalg.LinAlgError as first:
        import scipy.linalg

        log.debug("gesdd did not converge on a %dx%d matrix (%r); "
                  "computing it with gesvd", *A.shape, first)
        try:
            return scipy.linalg.svd(A, full_matrices=full_matrices,
                                    compute_uv=compute_uv,
                                    lapack_driver="gesvd")
        except np.linalg.LinAlgError as second:
            raise np.linalg.LinAlgError(
                f"SVD of a {A.shape[0]}x{A.shape[1]} matrix did not converge "
                f"with gesdd ({first}) nor with gesvd ({second})") from second


# A singular value of a matrix of mate rows counts as a constraint when it is
# above this part of the largest (and above _RANK_FLOOR): two rows that agree
# to the last bits of the record (the same axis stated by two mates) are one
# constraint, not two whose difference holds a motion.
_RANK_RELATIVE = 1e-8
_RANK_FLOOR = 1e-12


def rank_tol(s):
    """The smallest singular value that counts, for singular values ``s``
    (largest first) of a matrix of mate rows."""
    return max(s[0] * _RANK_RELATIVE, _RANK_FLOOR) if len(s) else _RANK_FLOOR


def lstsq(A, b, relative=_RANK_RELATIVE):
    """Least-squares solution of ``A x = b`` of smallest norm, counting the
    singular values above ``relative`` times the largest (and above
    ``_RANK_FLOOR``); by default the rank :func:`rank_tol` gives.

    :func:`numpy.linalg.lstsq` counts every singular value above machine
    precision; a direction held only by the difference of two rows that
    agree to the last bits then takes an update of its own, whose size
    follows those bits.

    Raises
    ------
    numpy.linalg.LinAlgError
        As :func:`svd`.
    """
    u, s, vt = svd(A, full_matrices=False)
    keep = s > (max(s[0] * relative, _RANK_FLOOR) if len(s) else _RANK_FLOOR)
    return vt[keep].T @ ((u[:, keep].T @ np.asarray(b, float)) / s[keep])
