"""The faster mirror fallback and dropped-geometry check decide as before.

``_mirror_axis_fallback`` groups the twins by part and inverts each twin's
pose once; it is compared here with the plain rule it replaced on many small
random sets of edges.  The dropped-geometry check bounds its nearest-vertex
queries by the tolerance; a part exactly at the tolerance, just inside and
just outside, reads as before."""
import copy

import numpy as np
import pytest

from sw2robot.exporter.joint_types import (
    is_single_dof,
    placeholder_origin,
    placeholder_range,
)
from sw2robot.exporter.model import Component, _mirror_axis_fallback
from sw2robot.exporter.modelparts.solver import (
    _MIRROR_LINE_TOL,
    _shared_instances,
)


def _old_rule(comps, edge_info, inherit_type=False, sources=None):
    """The rule as it was written before, every twin walked per child."""
    by_name = {c.name: c for c in comps}
    if sources is None:
        sources = {key: info["axis"] for key, info in edge_info.items()}
    axis_by_child = {ch: sources[(ch, pa)] for (ch, pa) in edge_info
                     if sources.get((ch, pa)) is not None}
    type_by_child = {ch: edge_info[(ch, pa)].get("type")
                     for (ch, pa) in edge_info
                     if sources.get((ch, pa)) is not None}
    for (child, parent), info in edge_info.items():
        if info.get("axis") is not None or info.get("declared"):
            continue
        if info.get("rigid"):
            continue
        cR = by_name.get(child)
        if cR is None or not cR.part_path or cR.is_fastener:
            continue
        pR = by_name.get(parent)
        if info.get("type") == "fixed" and pR is not None \
                and pR.part_path == cR.part_path:
            continue
        sibs = sorted((ch for ch in axis_by_child
                       if ch != child and by_name.get(ch)
                       and by_name[ch].part_path == cR.part_path),
                      key=lambda ch: (-_shared_instances(child, ch), ch))
        cands = []
        WR = np.asarray(cR.world, float)
        for s in sibs:
            try:
                T = WR @ np.linalg.inv(np.asarray(by_name[s].world, float))
            except np.linalg.LinAlgError:
                continue
            axS = axis_by_child[s]
            pt = (T @ np.append(np.asarray(axS[0], float), 1.0))[:3]
            d = T[:3, :3] @ np.asarray(axS[1], float)
            nrm = float(np.linalg.norm(d))
            if nrm > 1e-9:
                cands.append((pt, d / nrm))
        if not cands:
            continue
        p0, d0 = cands[0]
        if not all(abs(float(d0 @ d)) > 0.99 for _, d in cands):
            continue
        turns = any(type_by_child.get(s) != "prismatic" for s in sibs)
        if turns and not all(
                np.linalg.norm(np.cross(p - p0, d0)) < _MIRROR_LINE_TOL
                for p, _ in cands):
            continue
        own_type = info.get("own_type")
        if own_type is not None and any(
                is_single_dof(type_by_child.get(s))
                and type_by_child[s] != own_type for s in sibs):
            continue
        own = info.get("own_axis")
        if own is not None:
            po = np.asarray(own[0], float)
            do = np.asarray(own[1], float)
            do = do / float(np.linalg.norm(do))
            if abs(float(do @ d0)) > 0.99 and (
                    not turns
                    or np.linalg.norm(np.cross(po - p0, d0))
                    < _MIRROR_LINE_TOL):
                cands[0] = (po, do)
        info["axis"] = cands[0]
        info["mirrored_axis"] = True
        if inherit_type and not is_single_dof(info.get("type")):
            ttypes = {type_by_child[s] for s in sibs
                      if is_single_dof(type_by_child.get(s))}
            if len(ttypes) == 1:
                info["type"] = next(iter(ttypes))
                info["lower"], info["upper"] = placeholder_range(
                    info["type"])
                info["range_origin"] = placeholder_origin()
    return edge_info


def _comp(name, part, world, fastener=False):
    c = Component(name=name, link_name=name.replace("/", "_"),
                  part_path=part, is_subassembly=False, world=world,
                  fixed=False, dof=6)
    c.is_fastener = fastener
    return c


def _rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q


def _random_set(rng):
    """Copies of a few parts (`arm`, `plate`, `base`) in a few instances,
    some posed as their twins (axes agree), some flipped (agree up to sign),
    some turned (disagree), a few singular; slides and turns."""
    parts = ["arm.SLDPRT", "plate.SLDPRT", "base.SLDPRT"][:rng.randint(1, 4)]
    shared_r = _rot(rng)
    comps, edge_info, sources = [], {}, {}
    n = rng.randint(2, 9)
    for i in range(n):
        part = parts[rng.randint(len(parts))]
        name = f"inst-{rng.randint(3)}/{part.split('.')[0]}-{i}"
        w = np.eye(4)
        kind = rng.randint(4)
        w[:3, :3] = (shared_r if kind == 0
                     else -shared_r if kind == 1
                     else _rot(rng) if kind == 2 else np.zeros((3, 3)))
        w[:3, 3] = rng.choice([0.0, 0.1, 0.2], size=3)
        comps.append(_comp(name, part, w, fastener=rng.rand() < 0.05))
        info = {"type": ["revolute", "prismatic", "fixed", None,
                         "continuous"][rng.randint(5)]}
        if rng.rand() < 0.5:
            info["axis"] = (list(rng.choice([0.0, 0.01], size=3)),
                            [[0, 0, 1], [0, 0, -1], [1, 0, 0]][
                                rng.randint(3)])
        else:
            info["axis"] = None
        if rng.rand() < 0.1:
            info["rigid"] = True
        if rng.rand() < 0.1:
            info["declared"] = True
        if rng.rand() < 0.2:
            info["own_type"] = ["revolute", "prismatic"][rng.randint(2)]
        if rng.rand() < 0.3:
            info["own_axis"] = ([0.0, 0.0, 0.0], [0, 0, -1])
        parent = "base-0" if rng.rand() < 0.7 else comps[0].name
        edge_info[(name, parent)] = info
        if rng.rand() < 0.3:
            sources[(name, parent)] = ([0.0, 0.0, 0.0], [0, 0, 1])
        else:
            sources[(name, parent)] = info["axis"]
    return comps, edge_info, (sources if rng.rand() < 0.5 else None)


def _same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        ia, ib = a[key], b[key]
        assert ia.keys() == ib.keys(), key
        for k in ia:
            if k == "axis" and ia[k] is not None:
                assert np.array_equal(np.asarray(ia[k][0]),
                                      np.asarray(ib[k][0]))
                assert np.array_equal(np.asarray(ia[k][1]),
                                      np.asarray(ib[k][1]))
            else:
                assert ia[k] == ib[k], (key, k)


@pytest.mark.parametrize("inherit_type", [False, True])
def test_mirror_fallback_decides_as_the_plain_rule(inherit_type):
    rng = np.random.RandomState(7)
    changed = 0
    for _ in range(400):
        comps, edge_info, sources = _random_set(rng)
        old = _old_rule(comps, copy.deepcopy(edge_info), inherit_type,
                        copy.deepcopy(sources))
        new = _mirror_axis_fallback(comps, copy.deepcopy(edge_info),
                                    inherit_type=inherit_type,
                                    sources=copy.deepcopy(sources))
        _same(old, new)
        changed += sum(bool(i.get("mirrored_axis")) for i in new.values())
    assert changed > 50          # the sets do exercise the fallback


def test_mirror_fallback_inverts_each_twin_once(monkeypatch):
    """N mate-less copies of `arm` and M mated ones: M inversions, not N*M."""
    n_free, n_mated = 30, 20
    comps, edge_info = [], {}
    for i in range(n_free + n_mated):
        w = np.eye(4)
        w[0, 3] = 0.1 * i
        name = f"arm-{i}"
        comps.append(_comp(name, "arm.SLDPRT", w))
        edge_info[(name, "base-1")] = {
            "type": "revolute",
            "axis": ([0.1 * i, 0, 0], [0, 0, 1]) if i >= n_free else None}
    calls = []
    real_inv = np.linalg.inv
    monkeypatch.setattr(np.linalg, "inv",
                        lambda m: calls.append(1) or real_inv(m))
    _mirror_axis_fallback(comps, edge_info)
    assert len(calls) == n_mated
    assert all(edge_info[(f"arm-{i}", "base-1")].get("mirrored_axis")
               for i in range(n_free))


# ------------------------------------------- dropped geometry at the limit

_URDF = """<robot name="r">
  <link name="base_link">
    <visual><origin xyz="-1 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="package://r/meshes/base.glb"/></geometry>
    </visual>
    {extra}
  </link>
</robot>
"""


@pytest.mark.parametrize("via", ["own file", "file of no part"])
@pytest.mark.parametrize("where", ["at", "inside", "outside"])
def test_a_part_at_the_tolerance(tmp_path, via, where):
    """`plate` drawn off its place by a distance d, checked with ``tol_mm``
    at d exactly, a hair above and a hair below: it is drawn only when every
    sample lies strictly below the tolerance, as the plain distance says."""
    import trimesh
    from scipy.spatial import cKDTree

    from sw2robot.exporter.validate import warn_dropped_geometry

    (tmp_path / "meshes").mkdir()
    box = trimesh.creation.box(extents=(0.05, 0.03, 0.02))
    for name in ("base", "plate", "combo"):
        box.export(tmp_path / "meshes" / f"{name}.glb")
    dx = 5e-5
    fn = "plate" if via == "own file" else "combo"
    urdf = tmp_path / "r.urdf"
    urdf.write_text(_URDF.format(extra=(
        f'<visual><origin xyz="{dx!r} 0 0" rpy="0 0 0"/><geometry>'
        f'<mesh filename="package://r/meshes/{fn}.glb"/></geometry>'
        f'</visual>')))
    base_w, plate_w = np.eye(4), np.eye(4)
    base_w[0, 3] = -1.0
    graph = {"components": [
        {"name": "base-1", "mesh_file": "meshes/base.glb"},
        {"name": "plate-1", "mesh_file": "meshes/plate.glb"}],
        "deep_worlds": {"base-1": list(base_w.flatten()),
                        "plate-1": list(plate_w.flatten())}}
    from sw2robot.exporter.validate import _load_glb_verts
    verts = _load_glb_verts(str(tmp_path / "meshes" / "plate.glb"))
    scene = verts + np.array([dx, 0.0, 0.0])
    dist = cKDTree(scene).query(verts)[0]
    assert np.all(dist == dist.max())        # every sample at one distance
    tol_mm = dist.max() * 1000.0
    while tol_mm / 1000.0 != dist.max():
        tol_mm = np.nextafter(tol_mm, np.inf if tol_mm / 1000.0 < dist.max()
                              else -np.inf)
    tol_mm = {"at": tol_mm, "inside": np.nextafter(tol_mm, np.inf) * (1 + 1e-12),
              "outside": np.nextafter(tol_mm, -np.inf)}[where]
    expect = [] if (dist < tol_mm / 1000.0).mean() >= 0.15 else ["plate-1"]
    assert expect == ([] if where == "inside" else ["plate-1"])
    assert warn_dropped_geometry(str(tmp_path), str(urdf), graph,
                                 tol_mm=tol_mm) == expect
