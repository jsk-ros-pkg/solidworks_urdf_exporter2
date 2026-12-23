"""One build decodes each mesh file once.

The dropped-geometry check, the RViz view, the origin baking and the
conversion each loaded the same source mesh for themselves, and the spawn
height parsed a collision file again for every link naming it: on a large
assembly that decoding was most of the build.  Inside ``shared_meshes()``
every reader gets the one decoded mesh, and what it reads from it is what it
read before.
"""
import numpy as np
import pytest
import trimesh

from sw2robot.exporter import ros_export, validate
from sw2robot.exporter.ros_export import (
    _gz_spawn_z,
    _MeshCache,
    shared_mesh_metres,
    shared_meshes,
)


def _counting_decoder(monkeypatch, plain=True):
    """Make every decode a box of its own size, and record which file it was."""
    calls = []

    def decode(src):
        calls.append(str(src))
        return trimesh.creation.box(extents=(0.1, 0.2, 0.3)), plain

    monkeypatch.setattr(ros_export, "_decode_mesh_metres", decode)
    return calls


@pytest.fixture
def parts(tmp_path):
    out = {}
    for name in ("base", "arm", "plate"):
        p = tmp_path / "meshes" / f"{name}_1.3dxml"
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(name.encode() * 10)
        out[name] = str(p)
    return out


def test_every_reader_in_a_build_shares_one_decode(tmp_path, parts,
                                                   monkeypatch):
    calls = _counting_decoder(monkeypatch)
    with shared_meshes():
        for path in parts.values():
            # the dropped-geometry check, then the package's mesh cache
            verts = validate._verts_of(path, *validate._decode(path))
            cache = _MeshCache(str(tmp_path / "meshes" / ".mesh_cache"))
            size, _centroid = cache.measure(path)
            copy = cache.copy(path)
            assert size == pytest.approx(np.linalg.norm((0.1, 0.2, 0.3)))
            assert np.array_equal(verts, copy.vertices)
            assert not verts.flags.writeable
    assert sorted(calls) == sorted(parts.values())


def test_the_shared_mesh_is_not_changed_by_its_readers(tmp_path, parts,
                                                       monkeypatch):
    _counting_decoder(monkeypatch)
    with shared_meshes():
        shared, _plain = shared_mesh_metres(parts["arm"])
        before = shared.vertices.copy()
        cache = _MeshCache(str(tmp_path / "meshes" / ".mesh_cache"))
        cache.copy(parts["arm"]).apply_translation((1.0, 0.0, 0.0))
        assert np.array_equal(shared.vertices, before)


def test_meshes_are_dropped_after_the_build(parts, monkeypatch):
    calls = _counting_decoder(monkeypatch)
    with shared_meshes():
        shared_mesh_metres(parts["base"])
        with shared_meshes():              # a nested build keeps them
            shared_mesh_metres(parts["base"])
        shared_mesh_metres(parts["base"])
    assert len(calls) == 1
    with shared_meshes():
        shared_mesh_metres(parts["base"])
    assert len(calls) == 2
    shared_mesh_metres(parts["base"])      # outside a build: no sharing
    shared_mesh_metres(parts["base"])
    assert len(calls) == 4


def test_an_edited_file_is_decoded_again(parts, monkeypatch):
    calls = _counting_decoder(monkeypatch)
    with shared_meshes():
        shared_mesh_metres(parts["plate"])
        with open(parts["plate"], "ab") as f:
            f.write(b"more")
        shared_mesh_metres(parts["plate"])
    assert len(calls) == 2


def test_a_mesh_loaded_without_its_textures_is_loaded_again_by_the_check(
        parts, monkeypatch):
    # the shared decode dropped texture images; the check keeps reading the
    # file as it is, as it always did
    _counting_decoder(monkeypatch, plain=False)
    own = []

    def load_glb_verts(path):
        own.append(path)
        return np.zeros((3, 3))

    monkeypatch.setattr(validate, "_load_glb_verts", load_glb_verts)
    with shared_meshes():
        decoded, verts = validate._decode(parts["arm"])
    assert decoded is not None and own == [parts["arm"]]
    assert np.array_equal(verts, np.zeros((3, 3)))


def test_spawn_height_parses_a_shared_collision_file_once(monkeypatch):
    plate = trimesh.creation.box(extents=(0.2, 0.2, 0.02))
    stl = plate.export(file_type="stl")
    urdf = """<robot name="rb">
  <link name="base"><collision><geometry>
    <mesh filename="package://rb/meshes/plate.stl"/></geometry></collision></link>
  <link name="arm"><collision><origin xyz="0 0 -0.3"/><geometry>
    <mesh filename="package://rb/meshes/plate.stl"/></geometry></collision></link>
  <joint name="j" type="revolute"><parent link="base"/><child link="arm"/>
    <origin xyz="0 0 0.1"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
</robot>"""
    files = [("rb/urdf/rb.urdf", urdf.encode()), ("rb/meshes/plate.stl", stl)]
    expected = _gz_spawn_z(files, "rb/urdf/rb.urdf", "rb")
    loads = []
    real_load = trimesh.load

    def load(*args, **kwargs):
        loads.append(kwargs.get("file_type"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(trimesh, "load", load)
    assert _gz_spawn_z(files, "rb/urdf/rb.urdf", "rb") == expected > 0.2
    assert loads == ["stl"]


def test_the_inertia_of_a_mesh_loads_it_once(tmp_path, monkeypatch):
    from sw2robot.exporter import inertia

    plate = tmp_path / "plate.stl"
    trimesh.creation.box(extents=(0.2, 0.1, 0.02)).export(str(plate))
    loads = []
    real_load = trimesh.load

    def load(*args, **kwargs):
        loads.append(args[0])
        return real_load(*args, **kwargs)

    monkeypatch.setattr(trimesh, "load", load)
    with shared_meshes():
        props = inertia.link_inertial(str(plate), (0, 0, 0), (0, 0, 0),
                                      density=1000.0)
    assert loads == [str(plate)]
    assert props is not None
