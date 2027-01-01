"""The mesh part of the ROS export lives in ``ros_mesh``, once.

``ros_export`` still hands out the names scripts import from it, and they
are the very objects of ``ros_mesh`` (no second copy, one mesh-sharing
scope); ``ros_mesh`` does not import ``ros_export`` back.
"""

import ast
import pathlib

import trimesh

from sw2robot.exporter import ros_export, ros_mesh

_NAMES = (
    "GLB_CTX_FMT", "GLB_UP_AXES", "GLB_Z_TO_Y_UP", "ISAAC_CTX_FMT",
    "OBJ_CTX_FMT", "URL_STYLES", "MeshScaleError", "_CONVERT", "_CTX_FMT",
    "_DEFAULT_VISUAL_RGBA", "_MESH_CACHE_VERSION", "_MeshCache",
    "_MeshLayout", "_MeshNames", "_collada_meshes", "_decode_mesh_metres",
    "_hex_to_rgba", "_load_mesh_metres", "_mesh_to_dae_bytes",
    "_mesh_to_glb_bytes", "_mesh_to_obj_files", "_rgba_attr",
    "apply_mesh_scale", "mesh_element_matrix", "mesh_scale",
    "scaled_mesh_metres", "share_mesh", "shared_mesh_metres",
    "shared_meshes", "shared_trimesh_load",
)


def test_ros_export_hands_out_the_mesh_names_of_ros_mesh():
    for name in _NAMES:
        assert getattr(ros_export, name) is getattr(ros_mesh, name), name


def test_ros_mesh_does_not_import_ros_export():
    tree = ast.parse(pathlib.Path(ros_mesh.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert "ros_export" not in (node.module or ""), node.lineno
            assert all(a.name != "ros_export" for a in node.names), node.lineno


def test_one_sharing_scope_whichever_module_opens_it(tmp_path):
    plate = tmp_path / "plate.stl"
    trimesh.creation.box(extents=(0.1, 0.2, 0.01)).export(plate)
    with ros_export.shared_meshes():
        first = ros_mesh.shared_mesh_metres(str(plate))[0]
        assert ros_export.shared_mesh_metres(str(plate))[0] is first
    assert ros_mesh.shared_mesh_metres(str(plate))[0] is not first
