"""How many independent constraints a set of mate rows holds.

A mate row is a 6-vector on a relative twist ``(wx, wy, wz, vx, vy, vz)``
about the world origin: ``[p x u, u]`` for a point held on a plane (metres
per unit motion) and ``[a, 0]`` for a kept angle (radians).  Counting its
singular values against a part of the largest mixes the two units and lets
the count depend on where the assembly sits: the moments ``p x u`` grow with
the distance from the origin.  Here every row is read about a point of the
mechanism itself, with the mechanism's own size as the unit of length, and
two rows count as one constraint when they agree to :data:`MATE_AGREE_M`.

This is the one place that decides it; the pair classifier
(:mod:`sw2robot.exporter.mate_relation`) and the global solve
(:mod:`sw2robot.exporter.modelparts.solver`) ask :func:`frame_of_forms` for the
frame and :meth:`MateFrame.nullspace` for the motions.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .linalg import rank_tol
from .linalg import svd as _svd

# How exactly two mates have to agree to count as one constraint, in metres.
# SolidWorks records positions to about 1e-8 m, and the two axes of a
# concentric pair recorded on the same shaft are off by up to about 1e-7 m;
# a real difference (two axes 0.01 mm = 1e-5 m apart) is a constraint.  1e-6
# m is ten times above that noise and ten times below such a difference.
MATE_AGREE_M = 1e-6

# The same in radians, for two kept angles.  The directions of a concentric
# pair recorded on one shaft 0.1 m long, off by 1e-7 m, differ by 1e-6 rad;
# SolidWorks records a direction to about 1e-8.  A real difference (0.01 mm
# over 0.1 m = 1e-4 rad) is a constraint.
MATE_AGREE_RAD = 1e-6

# The unit of length of a mechanism whose mate points are (nearly) one point:
# a lone concentric mate still needs a length to weigh a turn against a
# slide.  Any positive value keeps rows that are clearly independent so; a
# millimetre is below the size of any part that carries a mate.
MIN_LENGTH_M = 1e-3


def _form_points(form):
    """The points of the ``("t", u, p)`` forms in one finite mate form."""
    if form[0] == "t":
        yield np.asarray(form[2], float)
    elif form[0] == "m":
        for term in form[1]:
            sub = term[-1]
            if isinstance(sub, tuple) and sub and isinstance(sub[0], str):
                yield from _form_points(sub)


class MateFrame(NamedTuple):
    """Where and at what size a set of mate rows is read.

    Attributes
    ----------
    centre : numpy.ndarray
        Mean of the mate points (world frame).
    length : float
        Largest distance of a mate point from ``centre``, at least
        :data:`MIN_LENGTH_M`.
    """

    centre: np.ndarray
    length: float

    def _transform(self, width):
        """``(width, width)`` map from frame twists ``(w, v_c / length)`` to
        world-origin twists ``(w, v_0)``, one 6-block per body."""
        c = self.centre
        cx = np.array([[0.0, -c[2], c[1]], [c[2], 0.0, -c[0]],
                       [-c[1], c[0], 0.0]])
        block = np.eye(6)
        block[3:, :3] = cx                  # v_0 = v_c + c x w
        block[3:, 3:] *= self.length
        return np.kron(np.eye(width // 6), block)

    def weigh(self, rows):
        """``rows`` (world-origin twists) on frame twists, each in units of
        its agreement bound: a singular value below 1 is a difference of rows
        within what the record holds.

        A row with a slide part holds a point on a plane: it is scaled to
        metres per unit motion (its slide part of unit length) and divided by
        :data:`MATE_AGREE_M`.  A row without one keeps an angle: it is scaled
        to radians per radian turned and divided by :data:`MATE_AGREE_RAD`.
        """
        A = np.asarray(rows, float)
        A = A.reshape(-1, A.shape[-1]) if A.size else A.reshape(0, 6)
        width = A.shape[1]
        blocks = A.reshape(len(A), -1, 6)
        slide = np.linalg.norm(blocks[:, :, 3:], axis=(1, 2))
        turn = np.linalg.norm(blocks[:, :, :3], axis=(1, 2))
        scale = np.ones(len(A))
        moves = slide > 0.0
        scale[moves] = 1.0 / (slide[moves] * MATE_AGREE_M)
        angle = ~moves & (turn > 0.0)
        scale[angle] = 1.0 / (turn[angle] * MATE_AGREE_RAD)
        return (A @ self._transform(width)) * scale[:, None]

    def nullspace(self, rows):
        """``(rank, basis, s)`` of mate ``rows`` over world-origin twists.

        ``rank`` counts the singular values of :meth:`weigh` above 1 (and
        above :func:`linalg.rank_tol`, the floor of the arithmetic);
        ``basis`` is an orthonormal ``(width, width - rank)`` basis of the
        world-origin twists the rows leave free; ``s`` the weighed singular
        values.

        Raises
        ------
        numpy.linalg.LinAlgError
            As :func:`linalg.svd`.
        """
        A = np.asarray(rows, float)
        width = A.shape[-1]
        if not A.size:
            return 0, np.eye(width), np.zeros(0)
        W = self.weigh(A)
        _, s, vt = _svd(W, full_matrices=W.shape[0] < width)
        if vt.shape[0] < width:
            _, _, vt = _svd(W, full_matrices=True)
        rank = int((s > max(1.0, rank_tol(s))).sum())
        free = self._transform(width) @ vt[rank:].T
        if free.shape[1]:
            free, _ = np.linalg.qr(free)
        return rank, free, s

    def slides_only(self, xi):
        """Whether the free twist ``xi`` (world origin) is a slide: over a
        travel of ``length`` it turns by less than :data:`MATE_AGREE_RAD`."""
        w = np.asarray(xi[:3], float)
        v_c = np.asarray(xi[3:], float) - np.cross(self.centre, w)
        travel = float(np.linalg.norm(v_c))
        if travel == 0.0:
            return False
        turned = float(np.linalg.norm(w)) * self.length / travel
        return turned < MATE_AGREE_RAD


def frame_of_forms(forms):
    """The :class:`MateFrame` of finite mate forms (``("t", u, p)``,
    ``("r", e, f)`` or ``("m", terms)``, see
    :func:`mate_relation._mate_constraints`)."""
    pts = [p for form in forms for p in _form_points(form)]
    if not pts:
        return MateFrame(np.zeros(3), MIN_LENGTH_M)
    pts = np.asarray(pts)
    centre = pts.mean(axis=0)
    length = float(np.max(np.linalg.norm(pts - centre, axis=1)))
    return MateFrame(centre, max(length, MIN_LENGTH_M))
