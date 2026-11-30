"""sw2robot.exporter.screws and the screw-* findings of sw2robot-check.

A synthetic stack stands in for a fastened joint: a 3 mm plate with a φ3.4
clearance hole, under it a 2.5 mm block with a φ2.5 tap hole, then a solid
wall.  An M3 screw's length decides whether it holds and whether it runs into
the wall.
"""
import json
import os

import numpy as np
import pytest
import trimesh

from sw2robot.exporter import check, screws
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    MateEdge,
    MateGeo,
    SubGraph,
)

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "screws")


def _screw(length_mm):
    """ISO 7045-ish M3: head φ5.6 x 2.4 above z=0, shank down to -L."""
    head = trimesh.creation.cylinder(radius=0.0028, height=0.0024)
    head.apply_translation([0, 0, 0.0012])
    shank = trimesh.creation.cylinder(radius=0.0015, height=length_mm * 0.001)
    shank.apply_translation([0, 0, -length_mm * 0.0005])
    return trimesh.util.concatenate([head, shank])


def _ring(r_inner, top_mm, thickness_mm):
    ring = trimesh.creation.annulus(r_min=r_inner, r_max=0.006,
                                    height=thickness_mm * 0.001)
    ring.apply_translation([0, 0, -(top_mm + thickness_mm / 2) * 0.001])
    return ring


def _wall(at_mm):
    wall = trimesh.creation.box(extents=[0.012, 0.012, 0.002])
    wall.apply_translation([0, 0, -(at_mm + 1.0) * 0.001])
    return wall


def _stack(wall_at_mm):
    return {"plate": _ring(0.0017, 0.0, 3.0),
            "block": _ring(0.00125, 3.0, 2.5),
            "wall": _wall(wall_at_mm)}


def _check(length_mm, wall_at_mm, label=None):
    others = {k: np.asarray(m.triangles) for k, m in _stack(wall_at_mm).items()}
    return screws.check_screw("screw", label or f"ISO 7045 M3x{length_mm}",
                              _screw(length_mm), others)


# ------------------------------------------------------------ hole sizes
@pytest.mark.parametrize("diameters, size, roles", [
    # M2 pilot + head counterbore: reading the larger alone said M4
    ((1.7, 4.2), "M2", ["tap", "counterbore"]),
    ((2.1, 4.0), "M2", ["clearance", "counterbore"]),
    ((2.5, 3.2), "M3", ["tap", "clearance"]),
    ((2.5, 3.0), "M3", ["tap", "shank"]),
    ((2.1, 2.2), "M2", ["clearance", "clearance"]),
    # the tables cannot separate M2.5 from M2.6: name both
    ((2.05, 3.1), "M2.5/M2.6", ["tap", "clearance"]),
])
def test_classify_holes(diameters, size, roles):
    result = screws.classify_holes(diameters)
    assert result["size"] == size
    assert result["roles"] == roles


@pytest.mark.parametrize("diameters", [
    (4.0, 4.05),   # two shanks on one axis: a shaft, not a screw
    (8.0,),        # a counterbore with no hole under it
    (20.0, 20.1),  # bearing / horn seat
])
def test_not_a_screw_hole(diameters):
    assert screws.classify_holes(diameters) is None


def test_clearance_only_pair_is_ambiguous_and_unthreaded():
    result = screws.classify_holes((3.1, 3.1))
    assert result["size"] == "M2.5/M2.6/M3"
    assert not result["threaded"]


def test_hole_fits_screw():
    assert screws.hole_fits_screw(2.5, "M3")       # tap
    assert screws.hole_fits_screw(3.4, "M3")       # clearance
    assert screws.hole_fits_screw(3.0, "M3")       # drawn at the nominal size
    assert not screws.hole_fits_screw(1.7, "M3")   # an M2 pilot
    assert not screws.hole_fits_screw(4.2, "M3")   # neither hole nor head seat


# ------------------------------------------------------- length / hold
def test_measures_geometry():
    geometry = screws.measure_screw(_screw(6))
    assert abs(geometry["under_head"] - 0.006) < 1e-4
    assert abs(geometry["diameter"] - 0.003) < 1e-4
    assert np.allclose(np.abs(geometry["axis"]), [0, 0, 1], atol=1e-6)


def test_measures_a_real_cad_screw():
    # an ISO 7045 M3x4 as SolidWorks exports it (3DXML, millimetres)
    from sw2robot.exporter.ros_export import _load_mesh_metres
    mesh = _load_mesh_metres(os.path.join(FIXTURES, "ISO_7045_M3x4.3dxml"))
    geometry = screws.measure_screw(mesh)
    assert abs(geometry["under_head"] - 0.004) < 2e-4
    assert abs(geometry["diameter"] - 0.003) < 1e-4


def test_short_screw_does_not_hold():
    result = _check(4, 8.0)
    assert result["threaded_into"] == "block"
    assert result["bite_mm"] == 1.0
    assert not result["holds"]
    assert result["feasible_lengths_mm"][0] == 6


def test_long_screw_pokes_into_wall():
    result = _check(8, 6.0)
    assert result["stops"] == "pokes"
    assert result["poke_into"] == ["wall"]


def test_right_screw_passes():
    result = _check(6, 8.0)
    assert result["holds"] and result["stops"] == "ok"
    assert result["length_ok"]


def test_name_length_is_compared_with_the_mesh():
    assert not _check(6, 8.0, label="ISO 7045 M3x8")["length_ok"]


def test_headless_part_is_not_measured():
    # a rod merely named like a screw
    rod = trimesh.creation.cylinder(radius=0.002, height=0.03)
    assert screws.measure_screw(rod) is None
    assert screws.check_screw("rod", "Rod_Screw_Top", rod, {}) is None


# ---------------------------------------------------------- fewest types
def _result(name, thread, nominal, feasible):
    return {"name": name, "thread": thread, "name_thread": thread,
            "nominal_mm": nominal, "feasible_lengths_mm": feasible}


def test_fewest_types_keep_modelled_screws():
    plan = screws.choose_stock([
        _result("a", "M3", 6.0, [5, 6]),
        _result("b", "M3", 6.0, [8]),
        _result("c", "M2", 6.0, [4, 6]),
        _result("d", "M2", 6.0, []),
    ])
    assert sorted(plan["types"]) == ["M2x6", "M3x6", "M3x8"]
    assert plan["changes"] == [{"name": "b", "from": "M3x6", "to": "M3x8"}]
    assert plan["uncovered"] == ["d"]


def test_inventory_limits_the_types():
    results = [
        _result("a", "M3", 6.0, [5, 6]),
        _result("b", "M3", 6.0, [8]),
        _result("c", "M2", 6.0, [4, 6]),
    ]
    plan = screws.choose_stock(results, inventory=["m3x6", "M2x6"])
    assert sorted(plan["types"]) == ["M2x6", "M3x6"]
    assert plan["uncovered"] == ["b"]
    assert plan["changes"] == []


def test_depth_unknown_lists_assigned_positions_only():
    results = [dict(_result("a", "M3", 6.0, [6]), depth_known=True),
               dict(_result("b", "M3", 6.0, [6]), depth_known=False),
               dict(_result("c", "M3", 6.0, []), depth_known=False)]
    assert screws.choose_stock(results)["depth_unknown"] == ["b"]


@pytest.mark.parametrize("text", ["M3", "3x6", "M3x", "M3-6"])
def test_parse_type_rejects(text):
    with pytest.raises(ValueError):
        screws.parse_type(text)


def test_parse_type():
    assert screws.parse_type(" m2.5X8 ") == ("M2.5", 8.0)


# ------------------------------------------------------------ leaf walk
def test_leaf_parts_uses_deep_worlds_and_skips_hidden():
    shifted = np.eye(4)
    shifted[:3, 3] = [0.1, 0.0, 0.0]
    turned = np.eye(4)
    turned[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    servo = ComponentState(name="servo-1", link_name="servo_1",
                           part_path="C:\\lib\\servo.SLDASM",
                           is_subassembly=True,
                           world=[float(x) for x in shifted.flatten()])
    lid = _comp("lid-1", None, "C:\\lib\\lid.SLDPRT")
    sub = SubGraph(components=[_comp("horn-1", None, "C:\\lib\\horn.SLDPRT"),
                               _comp("case-1", None, "C:\\lib\\case.SLDPRT")],
                   edges=[])
    graph = GraphState(robot_name="r", source_assembly="r.SLDASM",
                       components=[servo, lid], edges=[], ground=["lid-1"],
                       subassemblies={servo.part_path: sub},
                       deep_worlds={"servo-1/horn-1":
                                    [float(x) for x in turned.flatten()]},
                       hidden=["lid-1"])
    parts, instances = screws.leaf_parts(graph)
    poses = {path: world for path, _, world in parts}
    assert sorted(poses) == ["servo-1/case-1", "servo-1/horn-1"]
    np.testing.assert_allclose(poses["servo-1/case-1"], shifted)
    np.testing.assert_allclose(poses["servo-1/horn-1"], turned)
    assert [path for path, _, _ in instances] == ["servo-1"]


# ------------------------------------------------ through sw2robot-check
def _comp(name, mesh_file, part_path):
    return ComponentState(name=name, link_name=name.replace("-", "_"),
                          part_path=part_path, mesh_file=mesh_file,
                          world=[float(x) for x in np.eye(4).flatten()])


def _concentric(a, b, diameters_mm, owners, point=(0, 0, 0)):
    return MateEdge(a=a, b=b, types=["CONCENTRIC"], mates=[MateGeo(
        type="CONCENTRIC", etypes=[4, 4], points=[list(point)] * 2,
        dirs=[[0, 0, 1]] * 2, radii=[d / 2000 for d in diameters_mm],
        owners=owners)])


def _package(tmp_path, screw_length_mm, wall_at_mm, edges=()):
    meshes = tmp_path / "meshes"
    meshes.mkdir()
    parts = dict(_stack(wall_at_mm), screw=_screw(screw_length_mm))
    comps = []
    for name, mesh in parts.items():
        mesh.export(meshes / f"{name}.stl")
        label = (f"ISO 7045 M3x{screw_length_mm}" if name == "screw"
                 else name)
        comps.append(_comp(f"{name}-1", f"meshes/{name}.stl",
                           f"C:\\lib\\{label}.SLDPRT"))
    graph = GraphState(robot_name="stack", source_assembly="stack.SLDASM",
                       components=comps, edges=list(edges),
                       ground=["plate-1"])
    graph.save(tmp_path / "graph.json")
    return str(tmp_path)


def _codes(report):
    return [f["code"] for f in report["findings"]]


def test_check_reports_a_screw_that_does_not_hold(tmp_path):
    report = check.check_package(_package(tmp_path, 4, 8.0))
    assert report["counts"]["screws"] == 1
    held = [f for f in report["findings"] if f["code"] == "screw-not-holding"]
    assert len(held) == 1
    assert held[0]["severity"] == "warning"
    assert held[0]["subjects"] == ["screw-1", "block-1"]
    # one M3x6 would do; the CAD's M3x4 changes
    plan = next(f for f in report["findings"] if f["code"] == "screw-stock-plan")
    assert plan["data"]["types"] == ["M3x6"]
    json.dumps(report, default=check._json_default)     # --json stays valid


def test_check_reports_a_screw_into_another_part(tmp_path):
    codes = _codes(check.check_package(_package(tmp_path, 8, 6.0)))
    assert "screw-pokes-through" in codes
    assert "screw-not-holding" not in codes


def test_check_passes_the_right_screw(tmp_path):
    report = check.check_package(_package(tmp_path, 6, 8.0))
    assert not [c for c in _codes(report) if c.startswith("screw-")]


def test_check_reports_a_hole_for_another_size(tmp_path):
    # the screw's M3 shank mated into an M2 pilot hole in the block
    edge = _concentric("screw-1", "block-1", [3.0, 1.7], ["screw-1", "block-1"])
    report = check.check_package(_package(tmp_path, 6, 8.0, [edge]))
    bad = [f for f in report["findings"] if f["code"] == "screw-hole-mismatch"]
    assert len(bad) == 1
    assert bad[0]["data"]["owner"] == "block-1"
    assert bad[0]["data"]["holes_suggest"] == "M2"


def test_check_sizes_holes_without_a_screw(tmp_path):
    # an M2 pilot under a counterbore, away from the modelled screw's axis
    edge = _concentric("plate-1", "block-1", [4.2, 1.7], ["plate-1", "block-1"],
                       point=(0.004, 0.0, 0.0))
    report = check.check_package(_package(tmp_path, 6, 8.0, [edge]))
    found = next(f for f in report["findings"]
                 if f["code"] == "screw-holes-unfastened")
    assert found["severity"] == "info"
    assert found["data"]["positions"][0]["size"] == "M2"


def test_stock_that_cannot_fasten_is_reported(tmp_path):
    # the M3x6 the position needs is not in the kit
    pkg = _package(tmp_path, 6, 8.0)
    report = check.check_package(pkg, stock=["M3x4"])
    found = next(f for f in report["findings"]
                 if f["code"] == "screw-stock-uncovered")
    assert found["severity"] == "warning"
    assert found["subjects"] == ["screw-1"]
    assert check.main([pkg, "--stock", "M3x4,M3x6"]) == 0


def test_no_screws_flag_skips_the_check(tmp_path):
    report = check.check_package(_package(tmp_path, 4, 8.0), screw_check=False)
    assert "screws" not in report["counts"]
    assert not [c for c in _codes(report) if c.startswith("screw-")]
