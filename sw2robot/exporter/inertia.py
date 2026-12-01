"""sw2robot's mesh-unit convention for link inertials.

The inertial maths itself lives in :mod:`skrobot.utils.inertia`
(``mesh_mass_properties``, ``transform_inertial``, ``link_inertial_from_mesh``,
``rescale_inertial_to_mass``, ``validate_inertia``) -- call those directly.
What is sw2robot-specific, and all that remains here, is the SCALE of the
meshes we hand it, which ``graph.json`` fixes by file format
(see :mod:`sw2robot.exporter.state`):

* ``.3dxml`` -- what SolidWorks exports per part -- is **millimetres** (a servo
  body is ~32 mm) while the URDF skeleton is in metres, so it needs ``MM_TO_M``
  before density is applied; otherwise mass comes out 1e9 times too large.
* Every other format is **metres**: the composed sub-assembly ``.glb`` files
  ``mesh.py`` writes (it applies the 0.001 itself), and the ``.stl``/``.obj``
  an extractor for another CAD writes.  The ROS/MJCF export and the editor read
  meshes the same way.

scikit-robot converts a mesh that DECLARES its unit (trimesh tags every
``.3dxml`` as ``mm``) to metres by itself, so :func:`link_inertial` adds the
format's factor only to a mesh that declares none -- applying both shrinks
mass by 1e9 and inertia by 1e15, which makes a physics engine diverge.
"""

from __future__ import annotations

import functools
import os

from skrobot.utils.inertia import DEFAULT_DENSITY, link_inertial_from_mesh

MM_TO_M = 0.001

# the only mesh format graph.json stores in millimetres
MILLIMETRE_MESH_SUFFIXES = (".3dxml",)


def mesh_scale_to_metres(mesh_path):
    """Factor that turns a working mesh's coordinates into metres.

    Parameters
    ----------
    mesh_path : str
        Path of a mesh referenced from ``graph.json``.

    Returns
    -------
    float
        ``MM_TO_M`` for a ``.3dxml`` mesh, 1.0 for every other format.
    """
    if mesh_path.lower().endswith(MILLIMETRE_MESH_SUFFIXES):
        return MM_TO_M
    return 1.0


@functools.cache
def _declared_units(mesh_path, mtime):
    """Unit the file declares to trimesh (e.g. ``"mm"``), or None.

    ``mtime`` only keys the cache, so a rewritten mesh is read again."""
    import trimesh

    try:
        return trimesh.load(mesh_path, force="mesh").units
    except Exception:
        return None


def declared_units(mesh_path):
    """Unit ``mesh_path`` declares to trimesh, or None (also when unreadable)."""
    try:
        mtime = os.path.getmtime(mesh_path)
    except OSError:
        return None
    return _declared_units(mesh_path, mtime)


def link_inertial(mesh_path, visual_xyz, visual_rpy,
                  density=DEFAULT_DENSITY, scale=None):
    """Inertial for one link, in the link frame, from a sw2robot-exported mesh.

    A thin wrapper over :func:`skrobot.utils.inertia.link_inertial_from_mesh`
    that applies sw2robot's mesh-unit convention (see the module docstring).

    Parameters
    ----------
    mesh_path : str | None
        Absolute path to the link's mesh (any format trimesh can load).
    visual_xyz, visual_rpy : sequence of 3 floats
        The link's visual origin (mesh -> link), in metres / radians.
    density : float
        Material density in kg/m^3.
    scale : float | None
        Mesh-unit -> metre factor, applied after scikit-robot's own conversion
        of a declared unit.  None means 1.0 for a mesh that declares its unit
        and :func:`mesh_scale_to_metres` for one that does not.

    Returns
    -------
    dict | None
        ``{mass, com(3), inertia(ixx,ixy,ixz,iyy,iyz,izz), method}`` where
        ``method`` is one of ``"mesh"``, ``"hull"``, ``"bbox"``.  ``None`` if no
        mesh / geometry was usable (caller should keep a placeholder).
    """
    if not mesh_path:
        return None
    if scale is None:
        scale = 1.0 if declared_units(mesh_path) \
            else mesh_scale_to_metres(mesh_path)
    return link_inertial_from_mesh(mesh_path, visual_xyz, visual_rpy,
                                   density=density, scale=scale)
