"""Package-relative paths are stored with ``/`` and read back on any OS."""

import os

from sw2robot.exporter.state import ComponentState, package_path


def _component(mesh_file):
    return ComponentState(name="a", link_name="a", world=[0.0] * 16,
                          mesh_file=mesh_file)


def test_package_path_splits_on_either_separator():
    expected = os.path.join("pkg", "meshes", "x.3dxml")
    assert package_path("pkg", "meshes/x.3dxml") == expected
    assert package_path("pkg", "meshes\\x.3dxml") == expected


def test_a_windows_mesh_file_loads_with_forward_slashes():
    """graph.json written on Windows holds ``meshes\\x.3dxml``; every reader
    that compares or joins mesh_file then sees the same string on any OS."""
    assert _component("meshes\\x.3dxml").mesh_file == "meshes/x.3dxml"
    assert _component("meshes/x.3dxml").mesh_file == "meshes/x.3dxml"
    assert _component(None).mesh_file is None
