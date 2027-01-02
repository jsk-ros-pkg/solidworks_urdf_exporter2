"""Per-face colours must survive every GLB the exporter writes (#15).

glTF carries per-vertex colours only.  Writing a face-coloured mesh as
``COLOR_0`` blends the colours of every vertex shared by faces of two colours,
so a two-colour part reads back with a smear of in-between colours.  These tests
paint the upper half of a sphere red and check that each GLB path gives back
exactly the two colours, the same face count and the same bounds.  No
SolidWorks needed."""
import io
import shutil
from pathlib import Path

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
    from sw2robot.exporter.ros_mesh import _mesh_to_glb_bytes
    src = _two_colour_mesh()
    _assert_exact(_mesh_to_glb_bytes("part.stl", mesh=src.copy()), src)


def test_glb_with_finish_keeps_face_colours():
    from sw2robot.exporter.ros_mesh import _mesh_to_glb_bytes
    src = _two_colour_mesh()
    data = _mesh_to_glb_bytes("part.stl", mesh=src.copy(),
                              pbr={"metallic": 0.0, "roughness": 0.5})
    _assert_exact(data, src)


def test_multi_material_glb_loads_as_face_colours(tmp_path):
    """A GLB with one material per colour (what the exporter writes) must load
    back as the same per-face colours, so a cached GLB fed into the package
    build keeps its colours."""
    from sw2robot.exporter.pbr import glb_with_materials
    from sw2robot.exporter.ros_mesh import _load_mesh_metres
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
    from sw2robot.exporter.ros_mesh import _load_mesh_metres, _mesh_to_glb_bytes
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


def test_default_glb_helper_preserves_uncoloured_and_vertex_meshes():
    from sw2robot.exporter.pbr import glb_pbr, mesh_to_glb

    mesh = trimesh.creation.box()
    for vertex_colors in (None, np.full((len(mesh.vertices), 4), 255)):
        if vertex_colors is not None:
            mesh.visual.vertex_colors = vertex_colors
        data = mesh_to_glb(mesh)
        assert glb_pbr(data) is None
        scene = trimesh.load(io.BytesIO(data), file_type="glb")
        visual = next(iter(scene.geometry.values())).visual
        assert visual.kind == mesh.visual.kind
        if vertex_colors is not None:
            np.testing.assert_array_equal(visual.vertex_colors, vertex_colors)


def test_glb_load_keeps_an_image_material(tmp_path):
    from PIL import Image

    from sw2robot.exporter.pbr import mesh_to_glb
    from sw2robot.exporter.ros_mesh import _load_mesh_metres

    mesh = trimesh.creation.box()
    image = Image.new("RGB", (2, 2), (20, 40, 60))
    uv = np.zeros((len(mesh.vertices), 2))
    mesh.visual = trimesh.visual.TextureVisuals(image=image, uv=uv)
    path = tmp_path / "textured.glb"
    path.write_bytes(mesh_to_glb(mesh))
    loaded = _load_mesh_metres(str(path))
    assert loaded.visual.kind == "texture"
    loaded_image = loaded.visual.material.baseColorTexture
    np.testing.assert_array_equal(np.asarray(loaded_image.convert("RGB")),
                                  np.asarray(image))


def test_editor_3dxml_cache_keeps_face_colours(tmp_path):
    from sw2robot.editor.server.meshes import _convert_3dxml_to_glb, _to_single_mesh

    source = (Path(__file__).resolve().parents[1] / "examples" / "fingertip"
              / "meshes" / "fingertip_back_1.3dxml")
    path = tmp_path / source.name
    shutil.copyfile(source, path)
    original = _to_single_mesh(trimesh.load(path))
    assert original.visual.kind == "face"
    scene = trimesh.load(_convert_3dxml_to_glb(str(path)), file_type="glb")
    actual = np.vstack([_geometry_colours(g) for g in scene.geometry.values()])
    actual_colors, actual_counts = np.unique(actual, axis=0, return_counts=True)
    expected_colors, expected_counts = np.unique(
        original.visual.face_colors, axis=0, return_counts=True)
    np.testing.assert_array_equal(actual_colors, expected_colors)
    np.testing.assert_array_equal(actual_counts, expected_counts)
    np.testing.assert_allclose(scene.bounds, original.bounds * 0.001, atol=1e-7)


def test_dae_with_a_material_per_colour_loads_with_its_colours(tmp_path):
    """The DAE the exporter writes, opened again: the same two colours."""
    from sw2robot.exporter.ros_mesh import (
        _face_rgba,
        _load_mesh_metres,
        _mesh_to_dae_bytes,
    )

    src = _two_colour_mesh()
    path = tmp_path / "part.dae"
    path.write_bytes(_mesh_to_dae_bytes("part.stl", mesh=src.copy()))
    colours = _face_rgba(_load_mesh_metres(str(path)))
    assert len(colours) == len(src.faces)
    assert {tuple(int(v) for v in c) for c in colours} == {GREY, RED}


def test_mesh_without_a_shared_corner_is_written_as_it_is():
    """Only a vertex between two colours is written twice."""
    from sw2robot.exporter.pbr import mesh_to_glb

    grey, red = trimesh.creation.box(), trimesh.creation.box()
    grey.visual.face_colors, red.visual.face_colors = GREY, RED
    red.apply_translation([2, 0, 0])
    apart = trimesh.util.concatenate([grey, red])
    assert mesh_to_glb(apart) == apart.export(file_type="glb")

    src = _two_colour_mesh()
    scene = trimesh.load(io.BytesIO(mesh_to_glb(src)), file_type="glb",
                         process=False)
    (piece,) = scene.geometry.values()
    upper = (src.visual.face_colors == RED).all(axis=1)
    border = np.intersect1d(src.faces[upper], src.faces[~upper])
    assert len(border)
    assert len(piece.vertices) == len(src.vertices) + len(border)
