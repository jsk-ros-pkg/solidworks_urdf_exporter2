"""Per-face colours must survive every GLB the exporter writes (#15).

glTF carries per-vertex colours only.  Writing a face-coloured mesh as
``COLOR_0`` blends the colours of every vertex shared by faces of two colours,
so a two-colour part reads back with a smear of in-between colours.  These tests
paint the upper half of a sphere red and check that each GLB path gives back
exactly the two colours, the same face count and the same bounds.  No
SolidWorks needed."""
import io

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

GREY = (200, 200, 200, 255)
RED = (255, 0, 0, 255)


def _two_colour_mesh():
    m = trimesh.creation.icosphere(subdivisions=3)
    fc = np.tile(np.array(GREY, np.uint8), (len(m.faces), 1))
    fc[m.triangles_center[:, 2] > 0] = RED
    m.visual = trimesh.visual.ColorVisuals(mesh=m, face_colors=fc)
    m.units = "meter"
    return m


def _geometry_colours(g):
    """uint8 RGBA per face of one loaded geometry, from its material colour or
    its vertex / face colours."""
    if g.visual.kind == "texture":
        mat = g.visual.material
        c = getattr(mat, "baseColorFactor", None)
        if c is None:
            c = getattr(mat, "main_color", None)
        assert c is not None, "a primitive with neither colours nor a material colour"
        c = np.asarray(c)
        if c.dtype.kind == "f":
            c = np.round(c * 255)
        return np.tile(c.astype(np.uint8), (len(g.faces), 1))
    return np.asarray(g.visual.face_colors, np.uint8)


def _read_glb(data):
    """(set of RGBA colours, face count, bounds, red face count) of GLB bytes."""
    scene = trimesh.load(io.BytesIO(data), file_type="glb", force="scene")
    colours, nfaces, red, bounds = set(), 0, 0, []
    for g in scene.geometry.values():
        fc = _geometry_colours(g)
        colours.update(tuple(int(v) for v in c) for c in np.unique(fc, axis=0))
        nfaces += len(g.faces)
        red += int((fc == np.array(RED, np.uint8)).all(axis=1).sum())
        bounds.append(g.bounds)
    b = np.array(bounds)
    return colours, nfaces, np.array([b[:, 0].min(axis=0), b[:, 1].max(axis=0)]), red


def _assert_exact(data, src):
    colours, nfaces, bounds, red = _read_glb(data)
    assert colours == {GREY, RED}
    assert nfaces == len(src.faces)
    np.testing.assert_allclose(bounds, src.bounds, atol=1e-6)
    expected_red = int((np.asarray(src.visual.face_colors) ==
                        np.array(RED, np.uint8)).all(axis=1).sum())
    assert red == expected_red


def test_glb_without_finish_keeps_face_colours():
    from sw2robot.exporter.ros_export import _mesh_to_glb_bytes
    src = _two_colour_mesh()
    _assert_exact(_mesh_to_glb_bytes("part.stl", mesh=src.copy()), src)


def test_glb_with_finish_keeps_face_colours():
    from sw2robot.exporter.ros_export import _mesh_to_glb_bytes
    src = _two_colour_mesh()
    data = _mesh_to_glb_bytes("part.stl", mesh=src.copy(),
                              pbr={"metallic": 0.0, "roughness": 0.5})
    _assert_exact(data, src)


def test_multi_material_glb_loads_as_face_colours(tmp_path):
    """A GLB with one material per colour (what the exporter writes) must load
    back as the same per-face colours, so a cached GLB fed into the package
    build keeps its colours."""
    from sw2robot.exporter.pbr import glb_with_materials
    from sw2robot.exporter.ros_export import _load_mesh_metres
    src = _two_colour_mesh()
    p = tmp_path / "part.glb"
    p.write_bytes(glb_with_materials(src.copy(), 0.0, 0.5))
    loaded = _load_mesh_metres(str(p))
    assert len(loaded.faces) == len(src.faces)
    fc = np.asarray(loaded.visual.face_colors, np.uint8)
    assert {tuple(int(v) for v in c) for c in np.unique(fc, axis=0)} == {GREY, RED}
    assert int((fc == np.array(RED, np.uint8)).all(axis=1).sum()) == int(
        (np.asarray(src.visual.face_colors) == np.array(RED, np.uint8))
        .all(axis=1).sum())


def test_cached_glb_round_trip_keeps_face_colours(tmp_path):
    """Cache GLB -> package GLB, the path a composed or mirrored part takes."""
    from sw2robot.exporter.limb_mirror import mirror_mesh_file
    from sw2robot.exporter.pbr import glb_with_materials
    from sw2robot.exporter.ros_export import _load_mesh_metres, _mesh_to_glb_bytes
    src = _two_colour_mesh()
    a = tmp_path / "part.glb"
    a.write_bytes(glb_with_materials(src.copy(), 0.0, 0.5))
    b = tmp_path / "part__mirrored_xz.glb"
    assert mirror_mesh_file(str(a), str(b), (1, -1, 1)) == str(b)
    mirrored = src.copy()
    mirrored.apply_transform(np.diag([1.0, -1.0, 1.0, 1.0]))
    _assert_exact(b.read_bytes(), mirrored)
    data = _mesh_to_glb_bytes(str(b), mesh=_load_mesh_metres(str(b)),
                              pbr={"metallic": 0.0, "roughness": 0.5})
    _assert_exact(data, mirrored)
