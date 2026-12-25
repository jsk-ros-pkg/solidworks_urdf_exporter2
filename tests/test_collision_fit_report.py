"""fit_report asks only nearby primitives and builds each pose once: the
same numbers as testing every primitive against every other, at a cost that
grows linearly with the number of primitives."""
import numpy as np
import pytest
import trimesh

from sw2robot.exporter import collision_fit as F
from sw2robot.exporter.collision import CAPSULE, SPHERE, Primitive


def _reference_report(mesh, prims):
    """The report computed the plain way: every primitive against all."""
    def union(ps, pts):
        return np.min(np.stack([F.primitive_signed_distance(p, pts)
                                for p in ps]), axis=0)

    surface = np.vstack([np.asarray(mesh.vertices),
                         F._surface_samples(mesh, F.REPORT_SURFACE_SAMPLES)])
    uncovered = float(max(0.0, union(prims, surface).max()))
    outer = []
    for i, p in enumerate(prims):
        pts = F._surface_samples(F.primitive_mesh(p),
                                 F.REPORT_PRIMITIVE_SAMPLES)
        others = [q for j, q in enumerate(prims) if j != i]
        if others:
            pts = pts[union(others, pts) > -F.UNION_SURFACE_EPS_M]
        outer.append(pts)
    outer = np.vstack(outer)
    signed = trimesh.proximity.signed_distance(mesh, outer)
    return {"uncovered": uncovered,
            "overreach": float(max(0.0, -signed.min())),
            "count": len(prims)}


def _plate():
    return trimesh.creation.box(extents=(0.2, 0.1, 0.04))


def _mixed(n, seed):
    rng = np.random.default_rng(seed)
    prims = []
    for k in range(n):
        xyz = tuple(rng.uniform([-0.1, -0.05, -0.02], [0.1, 0.05, 0.02]))
        rpy = tuple(rng.uniform(-np.pi, np.pi, 3))
        kind = k % 4
        if kind == 0:
            prims.append(Primitive(f"base_{k}", SPHERE, xyz=xyz,
                                   radius=rng.uniform(0.005, 0.04)))
        elif kind == 1:
            prims.append(Primitive(f"arm_{k}", CAPSULE, xyz=xyz, rpy=rpy,
                                   radius=rng.uniform(0.005, 0.02),
                                   length=rng.uniform(0.01, 0.08)))
        elif kind == 2:
            prims.append(Primitive(f"plate_{k}", "box", xyz=xyz, rpy=rpy,
                                   size=tuple(rng.uniform(0.005, 0.05, 3))))
        else:
            prims.append(Primitive(f"arm_c{k}", "cylinder", xyz=xyz, rpy=rpy,
                                   radius=rng.uniform(0.005, 0.02),
                                   length=rng.uniform(0.01, 0.08)))
    return prims


@pytest.mark.parametrize("prims", [
    _mixed(1, 0), _mixed(4, 1), _mixed(40, 2), _mixed(120, 3),
    # identical, fully overlapping primitives
    [Primitive("base", SPHERE, radius=0.03)] * 2
    + [Primitive("plate", "box", size=(0.06, 0.06, 0.06))],
])
def test_report_equals_the_all_pairs_report(prims):
    mesh = _plate()
    got = F.fit_report(mesh, prims)
    want = _reference_report(mesh, prims)
    assert got["count"] == want["count"]
    assert got["uncovered"] == pytest.approx(want["uncovered"], abs=1e-9)
    assert got["overreach"] == pytest.approx(want["overreach"], abs=1e-9)


def test_report_on_fitted_spheres_equals_the_all_pairs_report():
    mesh = _plate()
    prims = F.fit_spheres(mesh, max_error=0.01)
    got = F.fit_report(mesh, prims)
    want = _reference_report(mesh, prims)
    assert got["uncovered"] == pytest.approx(want["uncovered"], abs=1e-9)
    assert got["overreach"] == pytest.approx(want["overreach"], abs=1e-9)


def _grid_of_spheres(n_side):
    """Touching spheres in a flat n_side x n_side grid."""
    r, step = 0.01, 0.015
    return [Primitive(f"base_{i}_{j}", SPHERE,
                      xyz=(i * step, j * step, 0.0), radius=r)
            for i in range(n_side) for j in range(n_side)]


def _count_evaluations(monkeypatch, prims):
    calls = {"distance": 0, "matrix": 0}
    distance = F._local_signed_distance
    matrix = Primitive.matrix

    def counted_distance(*a):
        calls["distance"] += 1
        return distance(*a)

    def counted_matrix(self):
        calls["matrix"] += 1
        return matrix(self)

    monkeypatch.setattr(F, "_local_signed_distance", counted_distance)
    monkeypatch.setattr(Primitive, "matrix", counted_matrix)
    F.fit_report(_plate(), prims)
    return calls


def test_report_cost_grows_linearly(monkeypatch):
    small = _count_evaluations(monkeypatch, _grid_of_spheres(6))
    large = _count_evaluations(monkeypatch, _grid_of_spheres(24))
    ratio = (24 * 24) / (6 * 6)          # 16 times the primitives
    # all pairs would be ratio**2 = 256 times the evaluations
    assert large["distance"] <= 1.5 * ratio * small["distance"]
    # a pose for the measurement and one for the primitive's mesh
    assert large["matrix"] <= 2 * 24 * 24
