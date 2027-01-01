"""Whether an output folder is short enough for the files a run writes.

How long the output folder may be is one question about the whole run, not
about whichever file happens to be written first and fails.  It is answered
here, before SolidWorks is asked for anything and before anything is
written: :func:`run_files` names every file the run writes (with the real
robot name, and the shortest name a mesh may be cut to), and
:func:`check_run_fits` asks :func:`~.write_failure.check_room` whether each,
and the temporary file it is written through, fits in the longest path this
process can write.  When one does not, the run stops with
:class:`~.write_failure.OutputFolderTooLong`.

The names are taken from where they are made (the modules that write the
files); ``tests/test_output_room.py`` builds an example and fails when a file
is written that this check did not cover.
"""
from __future__ import annotations

import os

from .write_failure import check_room

# The longest names the caches beside the meshes give their files: a 16-digit
# hash with the format (ros_mesh._MeshCache.convert), and a 40-digit sha1
# with the measure suffix (ros_mesh._MeshCache.measure).
_HASH16 = "0" * 16
_SHA1 = "0" * 40
# The mesh formats the extraction writes into meshes/ (mesh.mesh_out_path).
_MESH_EXTS = (".3dxml", ".glb")
# The formats the mesh cache converts to (--visual-format / --collision-format).
_CACHE_EXTS = (".dae", ".stl", ".glb", ".obj", ".mtl")


def _extraction_files(pkg_dir, robot_name):
    """The files an extraction writes in ``pkg_dir`` (see
    :func:`~.export.extract`)."""
    from . import export, mesh

    meshes = os.path.join(pkg_dir, "meshes")
    files = [os.path.join(pkg_dir, export.GRAPH_FILE),
             os.path.join(pkg_dir, export.PART_FRAMES_CACHE),
             os.path.join(pkg_dir, robot_name + "_assembly.3dxml"),
             os.path.join(meshes, mesh._CACHE_MANIFEST)]
    # a mesh name is cut to fit (mesh.mesh_out_path), never below this
    files += [os.path.join(meshes, "m" * mesh.SHORTEST_CUT + ext)
              for ext in _MESH_EXTS]
    return files


def _build_files(pkg_dir, robot_name, urdf_stem):
    """The files a build reads and writes in ``pkg_dir`` (see
    :func:`~.export.build`) for the URDF ``urdf/<urdf_stem>.urdf``."""
    from . import report
    from .link_table import table_path
    from .ros_sensors import GZ_SENSORS_SIDECAR

    urdf = os.path.join(pkg_dir, "urdf", urdf_stem + ".urdf")
    # the meshes already there, which the build reads (their names were cut
    # for the folder they were extracted in, which may have been shorter)
    meshes = os.path.join(pkg_dir, "meshes")
    there = ([os.path.join(meshes, f) for f in sorted(os.listdir(meshes))
              if os.path.isfile(os.path.join(meshes, f))]
             if os.path.isdir(meshes) else [])
    return [*there, urdf, table_path(urdf),
            report.report_path(pkg_dir, urdf),
            os.path.join(pkg_dir, robot_name + ".joints.yaml"),
            os.path.join(pkg_dir, "loop_closures.yaml"),
            os.path.join(pkg_dir, "mass_only.yaml"),
            os.path.join(pkg_dir, GZ_SENSORS_SIDECAR),
            # urdf_writer.write_ros_package
            os.path.join(pkg_dir, "package.xml"),
            os.path.join(pkg_dir, "CMakeLists.txt")]


def _package_files(pkg_dir, urdf_stem, *, ros_pkg=False, ros_pkg_name=None,
                   ros_urdf_name=None, isaac=False, isaac_pkg_name=None,
                   mujoco=False, mujoco_pkg_name=None, mujoco_name=None):
    """The fixed files of the packages written beside ``pkg_dir``, and the
    mesh cache they fill.  The rest of a ROS or Isaac package (names that
    come from the links) is checked by ``ros_export._write_files`` before
    the first file of that package is written."""
    from sw2robot._cached_file import whole_path

    from . import ros_export, ros_mesh
    from .mjcf_export import mjcf_model_stem, mjcf_pkg_name

    if not (ros_pkg or isaac or mujoco):
        return []
    dest = os.path.dirname(os.path.abspath(pkg_dir))
    cache = os.path.join(pkg_dir, "meshes", ".mesh_cache")
    files = [os.path.join(cache, _HASH16 + ext) for ext in _CACHE_EXTS]
    files.append(os.path.join(
        cache, f"{_SHA1}.measure{ros_mesh._MESH_CACHE_VERSION}.json"))
    # each kept file's record of what is whole (see _cached_file.make_whole)
    files += [whole_path(f) for f in files]
    if ros_pkg:
        pkg = ros_export.ros_pkg_name(urdf_stem, ros_pkg_name)
        stem = ros_export.ros_urdf_stem(pkg, ros_urdf_name)
        files += [os.path.join(dest, pkg, "urdf", stem + ".urdf"),
                  os.path.join(dest, pkg, "package.xml"),
                  os.path.join(dest, pkg, "CMakeLists.txt")]
    if isaac:
        pkg = ros_export.isaac_pkg_name(urdf_stem, isaac_pkg_name)
        stem = ros_export.ros_urdf_stem(pkg, ros_urdf_name)
        files += [os.path.join(dest, pkg, "urdf", stem + ".urdf"),
                  os.path.join(dest, pkg, "README.md")]
    if mujoco:
        pkg = mjcf_pkg_name(urdf_stem, mujoco_pkg_name)
        files += [os.path.join(dest, pkg, "mjcf",
                               mjcf_model_stem(urdf_stem, mujoco_name)
                               + ".xml"),
                  os.path.join(dest, pkg, "README.md")]
    return files


def run_files(pkg_dir, robot_name, *, extract=False, urdf_stem=None,
              **packages):
    """The files a run writes for the robot ``robot_name`` in ``pkg_dir``:
    an extraction's (with ``extract``), then always the build's (the package
    is built after it is extracted), and the packages asked for.

    Parameters
    ----------
    pkg_dir : str
        The package folder.
    robot_name : str
        The robot's name (the graph's ``robot_name``).
    extract : bool
        Whether the run extracts the package first.
    urdf_stem : str or None
        The built URDF's stem (a variant's name); ``None``: ``robot_name``.
    **packages
        ``ros_pkg``, ``ros_pkg_name``, ``ros_urdf_name``, ``isaac``,
        ``isaac_pkg_name``, ``mujoco``, ``mujoco_pkg_name``, ``mujoco_name``
        as for :func:`~.export.build`; others are ignored.

    Returns
    -------
    list of str
    """
    keys = ("ros_pkg", "ros_pkg_name", "ros_urdf_name", "isaac",
            "isaac_pkg_name", "mujoco", "mujoco_pkg_name", "mujoco_name")
    stem = urdf_stem or robot_name
    files = _extraction_files(pkg_dir, robot_name) if extract else []
    files += _build_files(pkg_dir, robot_name, stem)
    files += _package_files(pkg_dir, stem,
                            **{k: packages[k] for k in keys if k in packages})
    return files


def check_run_fits(pkg_dir, robot_name, step, **run):
    """Raise :class:`~.write_failure.OutputFolderTooLong` unless every file
    of :func:`run_files` (``pkg_dir``, ``robot_name``, ``**run``) fits;
    ask it before the run writes anything.

    Parameters
    ----------
    pkg_dir : str
    robot_name : str
    step : str
        What the run is about to do, for the message.
    **run
        As for :func:`run_files`.
    """
    check_room(os.path.dirname(os.path.abspath(pkg_dir)),
               run_files(pkg_dir, robot_name, **run), step)
