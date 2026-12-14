"""Generated COLLADA meshes declare the URDF link-frame up axis."""

import io
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from test_ros_export import _make_pkg

from sw2robot.exporter.ros_export import (
    _mesh_to_dae_bytes,
    write_ros_description_package,
)

_NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}


def test_single_mesh_declares_z_up():
    data = _mesh_to_dae_bytes(None, mesh=trimesh.creation.box())
    assert ET.fromstring(data).findtext("c:asset/c:up_axis", namespaces=_NS) == "Z_UP"


def test_material_split_mesh_declares_z_up():
    mesh = trimesh.creation.box()
    colors = np.tile([255, 0, 0, 255], (len(mesh.faces), 1))
    colors[len(mesh.faces) // 2:] = [0, 255, 0, 255]
    mesh.visual.face_colors = colors

    root = ET.fromstring(_mesh_to_dae_bytes(None, mesh=mesh))
    assert len(root.findall("c:library_geometries/c:geometry", _NS)) == 2
    assert root.findtext("c:asset/c:up_axis", namespaces=_NS) == "Z_UP"


def test_z_up_mesh_round_trip_preserves_extents():
    extents = (0.1, 0.2, 0.6)
    mesh = trimesh.creation.box(extents=extents)
    data = _mesh_to_dae_bytes(None, mesh=mesh)

    loaded = trimesh.load(io.BytesIO(data), file_type="dae")
    np.testing.assert_allclose(loaded.extents, extents)
    assert ET.fromstring(data).findtext("c:asset/c:up_axis", namespaces=_NS) == "Z_UP"


def test_written_ros_package_meshes_declare_z_up(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    pkg_dir = _make_pkg(source)
    output = write_ros_description_package(pkg_dir, "robot", tmp_path / "output")

    meshes = list((Path(output) / "meshes").glob("*.dae"))
    assert meshes
    for mesh in meshes:
        assert ET.parse(mesh).findtext("c:asset/c:up_axis", namespaces=_NS) == "Z_UP", mesh
