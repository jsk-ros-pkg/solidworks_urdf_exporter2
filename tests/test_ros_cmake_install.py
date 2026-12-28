"""A ROS package's CMakeLists.txt installs exactly the directories it ships.

The list comes from the files the export wrote (``cmake_install_dirs``), so
a mesh directory other than ``meshes`` is installed, ``meshes/`` is not named
when it does not exist, and every ``package://`` file the URDF, launch and
config files name lies inside an installed directory.  No ROS is needed.
"""
import re

import pytest
from test_ros_export import _CLOSURES, _add_closure_links, _make_pkg

from sw2robot.exporter.ros_export import build_ros_description
from sw2robot.exporter.urdf_writer import CMAKE_PROGRAM_DIRS

KINDS = {
    "ros1": {"ros_version": 1},
    "ros2": {"ros_version": 2},
    "ros2_loop": {"ros_version": 2, "loop_closures": _CLOSURES},
}
MESH_DIRS = [None, "urdf/mesh", "assets/robot"]

# what the default package installs today, byte for byte
DEFAULT_INSTALL = {
    "ros1": "install(DIRECTORY urdf meshes\n",
    "ros2": "install(DIRECTORY urdf meshes launch rviz config\n",
    "ros2_loop": "install(DIRECTORY urdf meshes launch rviz config\n",
}


def _installed(cmake):
    (line,) = re.findall(r"install\(DIRECTORY ([^\n]*)\n", cmake)
    return line.split()


@pytest.mark.parametrize("mesh_dir", MESH_DIRS)
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_cmake_installs_the_directories_the_package_has(tmp_path, kind,
                                                         mesh_dir):
    pkg_dir = _make_pkg(tmp_path, robot="arm")
    if "loop_closures" in KINDS[kind]:
        _add_closure_links(pkg_dir, "arm")
    files = dict(build_ros_description(pkg_dir, "arm", mesh_dir=mesh_dir,
                                       **KINDS[kind]))
    pkg = "arm_description/"
    rels = {arc[len(pkg):]: data for arc, data in files.items()}
    cmake = rels["CMakeLists.txt"].decode()
    installed = _installed(cmake)

    tops = {rel.split("/")[0] for rel in rels if "/" in rel}
    assert set(installed) == tops - set(CMAKE_PROGRAM_DIRS)
    assert len(installed) == len(set(installed))
    if mesh_dir is None:
        assert DEFAULT_INSTALL[kind] in cmake
    else:
        assert "meshes" not in installed

    refs = set()
    for rel, data in rels.items():
        if rel.endswith((".urdf", ".xacro", ".py", ".yaml", ".rviz", ".srdf")):
            refs |= set(re.findall(r"package://arm_description/([^\"'<\s]+)",
                                   data.decode("utf-8")))
    assert refs
    for ref in refs:
        assert ref in rels, ref
        assert ref.split("/")[0] in installed, ref
