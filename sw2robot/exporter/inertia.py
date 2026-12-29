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

Two more things are sw2robot's and not scikit-robot's:

* A SolidWorks part already knows its solid's volume: its mass over its
  material density.  A density override on such a part is density x that
  volume, with the solid's own centre of mass and inertia scaled to the new
  mass -- see :func:`solidworks_solid_volume` and :func:`scale_to_density`.
  No mesh is involved, so nothing is approximated.
* A mesh SolidWorks exports keeps a separate copy of each vertex per face, so
  as loaded it is never watertight and scikit-robot's
  ``mesh_mass_properties`` takes its convex hull (5 to 17 times too heavy on
  real parts).  :func:`link_inertial` merges coincident vertices first, so a
  closed mesh is integrated as the solid it is; only a mesh that is still open
  after merging falls back to the hull, which the writer reports as an
  approximation.
"""

from __future__ import annotations

import functools
import math
import os

from skrobot.utils.inertia import (
    DEFAULT_DENSITY,
    link_inertial_from_mesh,
    transform_inertial,
)

from .instance_tree import instances_subassembly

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


def mesh_to_metres(mesh, mesh_path):
    """Put a loaded mesh of ``mesh_path`` in metres, in place, and return it.

    The one rule for a mesh file's size: a unit the file declares (a
    COLLADA ``<unit meter="0.001"/>``, trimesh's ``mm`` tag on ``.3dxml``) is
    converted, and only a mesh that declares none gets its format's
    :func:`mesh_scale_to_metres`.  The result is tagged ``"meter"`` so a
    unit-aware reader does not scale it again.
    """
    if mesh.units is not None and mesh.units != "meter":
        mesh.convert_units("meter")
    elif mesh.units is None:
        scale = mesh_scale_to_metres(mesh_path)
        if scale != 1.0:
            mesh.apply_scale(scale)
    mesh.units = "meter"
    return mesh


@functools.cache
def _declared_units(mesh_path, mtime):
    """Unit the file declares to trimesh (e.g. ``"mm"``), or None.

    ``mtime`` only keys the cache, so a rewritten mesh is read again."""
    from .ros_export import shared_trimesh_load

    try:
        return shared_trimesh_load(mesh_path).units
    except Exception:
        # an unreadable mesh declares nothing; the inertial computed from it
        # below loads it again, and that load reports the failure
        return None


def declared_units(mesh_path):
    """Unit ``mesh_path`` declares to trimesh, or None (also when unreadable)."""
    try:
        mtime = os.path.getmtime(mesh_path)
    except OSError:
        return None
    return _declared_units(mesh_path, mtime)


def solidworks_solid_volume(comp):
    """Volume (m^3) of the solid behind a component's SolidWorks mass, or None.

    SolidWorks computes a part's mass as its material density times the volume
    of the solid, so the volume is the mass over that density.  It is only
    that when the mass really came from the density:

    * not a sub-assembly: an assembly has no material density of its own
      (graph.json leaves it unset, see ``model._part_material``);
    * not an "Override Mass Properties" value (``sw_mass_overridden``), which
      is a weight someone typed in, unrelated to the volume;
    * not a mass taken from a mirror copy's source (``mass_inherited_from``),
      which was computed from the SOURCE's density, not the density recorded
      for this document.

    Parameters
    ----------
    comp : object
        A component with ``sw_mass``, ``density`` (the part's SolidWorks
        material density, kg/m^3, read BEFORE any ``densities:`` override),
        ``is_subassembly``, ``sw_mass_overridden`` and ``mass_inherited_from``
        attributes.

    Returns
    -------
    float | None
        The volume in m^3, or None when it cannot be derived honestly.
    """
    if instances_subassembly(comp):
        return None
    if getattr(comp, "sw_mass_overridden", False):
        return None
    if getattr(comp, "mass_inherited_from", None):
        return None
    mass = getattr(comp, "sw_mass", None)
    density = getattr(comp, "density", None)
    if mass is None or density is None:
        return None
    mass, density = float(mass), float(density)
    if not (math.isfinite(mass) and math.isfinite(density)
            and mass > 0 and density > 0):
        return None
    return mass / density


def scale_to_density(info, volume, density, method):
    """Give an inertial the mass of ``volume`` at ``density``.

    For one solid of uniform density, changing the density multiplies the mass
    and every inertia component by the same factor and leaves the centre of
    mass where it is.

    Parameters
    ----------
    info : dict
        ``{mass, com, inertia(6), method}`` of the solid at its own density.
    volume : float
        The solid's volume in m^3.
    density : float
        The new density in kg/m^3.
    method : str
        Provenance tag for the result.

    Returns
    -------
    dict
        A new ``{mass, com, inertia, method}``; ``info`` is not modified.
    """
    mass = float(volume) * float(density)
    factor = mass / float(info["mass"])
    return {"mass": mass, "com": list(info["com"]),
            "inertia": tuple(float(v) * factor for v in info["inertia"]),
            "method": method}


@functools.cache
def _merged_solid_props(mesh_path, mtime, density, scale):
    """``(mass, com, inertia 3x3)`` of a mesh whose coincident vertices are
    merged, or None when it is still not a closed solid.

    ``mtime`` only keys the cache.  The unit handling matches scikit-robot's
    ``mesh_mass_properties``: a declared unit is converted to metres first,
    then ``scale`` is applied."""
    from .ros_export import shared_trimesh_load

    try:
        mesh = shared_trimesh_load(mesh_path)
    except Exception:
        # trimesh raises many kinds: fall back to link_inertial_from_mesh,
        # which loads the file itself and reports what is wrong with it
        return None
    if mesh is None or not len(getattr(mesh, "vertices", ())):
        return None
    mesh = mesh.copy()
    if mesh.units is not None and mesh.units != "meter":
        mesh = mesh.convert_units("meter")
    mesh.apply_scale(float(scale))
    # SolidWorks writes each face with its own vertices (and normals); only
    # positions matter to a volume integral, so merge on those alone
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    if not mesh.is_watertight:
        return None
    volume = float(mesh.volume)
    if not (math.isfinite(volume) and volume > 0):
        return None
    mesh.density = float(density)
    return (float(mesh.mass), list(mesh.center_mass),
            mesh.moment_inertia.tolist())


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

    Notes
    -----
    The mesh is integrated as a solid once its coincident vertices are merged
    (``"mesh"``).  Only a mesh that stays open after that goes to scikit-robot,
    whose convex hull / bounding box result (``"hull"`` / ``"bbox"``) is an
    approximation the writer reports as one.
    """
    if not mesh_path:
        return None
    if scale is None:
        scale = 1.0 if declared_units(mesh_path) \
            else mesh_scale_to_metres(mesh_path)
    try:
        mtime = os.path.getmtime(mesh_path)
    except OSError:
        return None
    props = _merged_solid_props(mesh_path, mtime, float(density), float(scale))
    if props is not None:
        mass, com, inertia = props
        return transform_inertial(mass, com, inertia, visual_xyz, visual_rpy,
                                  method="mesh")
    return link_inertial_from_mesh(mesh_path, visual_xyz, visual_rpy,
                                   density=density, scale=scale)
