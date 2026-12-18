"""Where a link's mass, centre of mass and inertia come from.

Every inertial the build writes is decided here: the source a link's own
part takes it from (an authored inertial, SolidWorks' mass properties, a
density times the SolidWorks solid's volume, a mesh estimate, a
placeholder), the rescale to a ``masses:`` target, and the rigid-body maths
that moves an inertial into another frame, scales it, or lumps several into
one.

:class:`MassModel` adds the parts of the sub-assembly instance tree, hidden
ones included: SolidWorks' mass properties of a sub-assembly count its hidden
parts, so a build that expands the sub-assembly counts them too, carried by
the parts it keeps (see ``model._carry_hidden_mass``).  Their geometry stays
out of the visuals and collisions.

An inertial is a dict ``{'mass', 'com', 'inertia'}`` (``'method'`` too once
:func:`link_inertial` has chosen its source): kg, the centre of mass in some
frame, and the six components ``(ixx, ixy, ixz, iyy, iyz, izz)`` of the
tensor about the centre of mass in that same frame, products as URDF's.
The maths is :mod:`skrobot.utils.inertia`'s.
"""

from __future__ import annotations

import numpy as np
from skrobot.utils.inertia import (
    DEFAULT_DENSITY,
    combine_inertials,
    rescale_inertial_to_mass,
    transform_inertial,
)

from .inertia import link_inertial as mesh_inertial
from .inertia import scale_to_density, solidworks_solid_volume
from .state import package_path

# Fallback inertial when no mesh is available / its volume is unusable.
PLACEHOLDER_INERTIAL = {
    "mass": 0.1, "com": [0.0, 0.0, 0.0],
    "inertia": (1e-4, 0.0, 0.0, 1e-4, 0.0, 1e-4), "method": "placeholder",
}


def record_inertial(record, method="solidworks"):
    """A record's SolidWorks mass properties, in its own frame.

    Parameters
    ----------
    record : object
        A component or graph record with ``sw_mass``, ``sw_com`` and
        ``sw_inertia``.
    method : str
        The provenance tag of the result.

    Returns
    -------
    dict or None
        The inertial in the frame the record's mesh is exported in; None
        when the mass is missing, or the mass is positive and the centre of
        mass or the tensor is missing.  A part that weighs nothing is a
        zero inertial.
    """
    mass = _field(record, "sw_mass")
    if mass is None or not np.isfinite(float(mass)) or float(mass) < 0.0:
        return None
    if float(mass) == 0.0:
        return {"mass": 0.0, "com": [0.0, 0.0, 0.0],
                "inertia": (0.0,) * 6, "method": method}
    com, inertia = _field(record, "sw_com"), _field(record, "sw_inertia")
    if com is None or inertia is None:
        return None
    return {"mass": float(mass), "com": [float(v) for v in com],
            "inertia": tuple(float(v) for v in inertia), "method": method}


def _field(record, key):
    if isinstance(record, dict):
        return record.get(key)
    return getattr(record, key, None)


def combine(*infos):
    """Several inertials in one frame lumped into one rigid body.

    Parameters
    ----------
    *infos : dict or None
        Inertials in the same frame.  None and massless entries are skipped.

    Returns
    -------
    dict or None
        The sum, with its tensor about the combined centre of mass and the
        inputs' ``method`` tags joined with ``'+'``; None when nothing that
        weighs anything was given.
    """
    return combine_inertials(*infos)


def in_frame(info, transform):
    """An inertial expressed in another frame.

    Parameters
    ----------
    info : dict
        The inertial, in frame ``A``.
    transform : numpy.ndarray
        4x4 pose of frame ``A`` in frame ``B``.  A reflection is allowed:
        the tensor maps as ``R I R^T`` either way.

    Returns
    -------
    dict
        The same inertial in frame ``B``, with ``info``'s ``method`` (or
        ``'given'``).
    """
    T = np.asarray(transform, float)
    R = T[:3, :3]
    com = R @ np.asarray(info["com"], float) + T[:3, 3]
    tensor = R @ _tensor(info["inertia"]) @ R.T
    return {"mass": float(info["mass"]),
            "com": [float(v) for v in com],
            "inertia": _six(tensor),
            "method": info.get("method", "given")}


def _tensor(inertia):
    """The 3x3 tensor of six components ``(ixx, ixy, ixz, iyy, iyz, izz)``."""
    ixx, ixy, ixz, iyy, iyz, izz = (float(v) for v in inertia)
    return np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])


def _six(tensor):
    """The six components of a 3x3 tensor."""
    return (float(tensor[0, 0]), float(tensor[0, 1]), float(tensor[0, 2]),
            float(tensor[1, 1]), float(tensor[1, 2]), float(tensor[2, 2]))


def scale_mass(mass, inertia, factor):
    """A mass and its tensor about the centre of mass scaled together.

    The centre of mass does not move: the body is the same shape, only
    denser.

    Parameters
    ----------
    mass : float
        kg.
    inertia : sequence of float or None
        The six tensor components.
    factor : float
        The scale.

    Returns
    -------
    tuple
        ``(mass, inertia)``, ``inertia`` a list (None stays None).
    """
    return (float(mass) * factor,
            None if inertia is None else [float(v) * factor for v in inertia])


class MassModel:
    """Mass properties of the parts of an instance tree, hidden ones included.

    Parameters
    ----------
    tree : InstanceTree
        The graph's sub-assembly instance tree.

    Notes
    -----
    A node weighs what its record's SolidWorks mass properties say.  A
    sub-assembly instance whose record has none weighs its parts, every
    one of them, hidden or not, as SolidWorks' mass properties of the
    sub-assembly would.
    """

    def __init__(self, tree):
        self.tree = tree

    def inertial(self, node):
        """Everything ``node`` stands for, in the node's own frame.

        Parameters
        ----------
        node : InstanceNode
            A part or a sub-assembly instance of :attr:`tree`.

        Returns
        -------
        dict or None
            The inertial; None when the node's record has no mass and it
            is not an instance whose every part has one.
        """
        own = record_inertial(node.record)
        if own is not None or not node.children:
            return own
        to_node = np.linalg.inv(node.world)
        parts = []
        for child in node.children:
            info = self.inertial(child)
            if info is None:
                return None
            parts.append(in_frame(info, to_node @ child.world))
        return combine(*parts) or {
            "mass": 0.0, "com": [0.0, 0.0, 0.0], "inertia": (0.0,) * 6,
            "method": "solidworks"}


def link_inertial(comp, mesh_dir, density):
    """The inertial a component's link gets, in the link frame.

    Source priority:

    0. A complete authored inertial (``comp.inertial_override``), already in
       the link frame -- currently the SW2URDF payload's own mass properties
       under ``sw2urdf_config: sw2urdf_compat``.  It states the answer
       outright, so nothing is recomputed and no density applies.
    1. SolidWorks-native mass properties (exact CAD geometry + material /
       manual override), unless the caller passed an explicit global
       ``density`` or the link carries a per-link density override -- both of
       which mean "drive the mass from this density instead".
    2. With such a density: the density times the volume of the SolidWorks
       solid (its mass over its material density), with that solid's com and
       its inertia scaled to the new mass (``solidworks_volume``).  Exact, and
       no mesh is involved.
    3. Only when SolidWorks gave no usable volume: the mesh estimate (volume x
       density via trimesh), with the part's SolidWorks material density
       winning over the global default.
    4. A small placeholder if none of these is usable.

    The weight the link carries for parts the build keeps no geometry of
    (``comp.carried_mass``, the hidden parts of an expanded sub-assembly) is
    added to that, its tag ``+hidden``.

    Finally, if the link carries a per-link target mass (``comp.mass_target``,
    the ``masses:`` override), whatever inertial the above produced is
    rescaled to that exact weight (mass + tensor scale together, com
    unchanged).

    Parameters
    ----------
    comp : Component
        The link's component; its mesh is placed in the link frame by
        ``visual_xyz`` / ``visual_rpy``.
    mesh_dir : str or None
        The package directory the mesh paths are relative to.
    density : float or None
        The build's global density override (kg/m^3).

    Returns
    -------
    dict
        ``{'mass', 'com', 'inertia', 'method'}`` in the link frame.
    """
    info = None
    # 0. an authored inertial: link-frame values to emit unchanged
    override = getattr(comp, "inertial_override", None)
    if override:
        info = {"mass": float(override["mass"]),
                "com": [float(v) for v in override["com"]],
                "inertia": tuple(float(v) for v in override["inertia"]),
                "method": "sw2urdf"}
    # 1. SolidWorks-native values (only when no density override is in force)
    if info is None and density is None and not getattr(
            comp, "density_override", False):
        # SI already (kg, metres, kg.m^2) and expressed in the part's OWN
        # frame -- the frame the mesh is exported in -- so the visual origin
        # maps them into the link frame exactly as the mesh path does, with
        # NO extra scaling.
        info = transform_inertial(
            getattr(comp, "sw_mass", None), getattr(comp, "sw_com", None),
            getattr(comp, "sw_inertia", None),
            comp.visual_xyz, comp.visual_rpy, method="solidworks")
    # per-link density: the part's SolidWorks material (or its `densities:`
    # override) wins over the global default
    d = (getattr(comp, "density", None)
         or (density if density is not None else DEFAULT_DENSITY))
    # 2. density x the SolidWorks solid's volume, with that solid's com and
    # inertia.  The volume was taken before an override replaced the density.
    if info is None:
        volume = getattr(comp, "sw_volume", None)
        if volume is None and not getattr(comp, "density_override", False):
            volume = solidworks_solid_volume(comp)
        solid = transform_inertial(
            getattr(comp, "sw_mass", None), getattr(comp, "sw_com", None),
            getattr(comp, "sw_inertia", None),
            comp.visual_xyz, comp.visual_rpy, method="solidworks")
        if volume is not None and solid is not None:
            info = scale_to_density(solid, volume, d, "solidworks_volume")
    # 3. Mesh estimate
    if info is None and comp.mesh_file and mesh_dir:
        info = mesh_inertial(
            package_path(mesh_dir, comp.mesh_file),
            comp.visual_xyz, comp.visual_rpy, density=d)
    if info is None:
        info = PLACEHOLDER_INERTIAL
    # the weight of the parts this link carries without their geometry (the
    # hidden parts of an expanded sub-assembly), in the part's own frame
    carried = getattr(comp, "carried_mass", None)
    if carried:
        info = combine(info, transform_inertial(
            carried["mass"], carried["com"], carried["inertia"],
            comp.visual_xyz, comp.visual_rpy, method="hidden"))
    # 5. per-link target mass: rescale whatever inertial we derived (SW-native,
    # mesh, or placeholder) to the exact requested weight -- see the `masses:`
    # override applied in model.build.  Mass and the full tensor scale together;
    # the com is unchanged (skrobot.utils.inertia.rescale_inertial_to_mass).
    mass_target = getattr(comp, "mass_target", None)
    if mass_target:
        info = rescale_inertial_to_mass(info, mass_target)
    return _without_noise(info)


# Below these fractions of the link's own scale an inertial's numbers are the
# rounding left by its frame transforms: a tensor entry against the largest
# principal moment, a com coordinate against the link's size (the larger of
# the com's distance from the link origin and the radius of gyration about
# the largest principal axis).  Relative, so a small part's real values,
# 1e-12 kg m^2 and less, are kept.
_COM_NOISE = 1e-12
_INERTIA_NOISE = 1e-12


def _without_noise(info):
    """``info`` with its rounding-noise com coordinates and tensor entries 0.

    A product of inertia that is zero comes out of the frame transforms as
    something like ``+-1e-23``, its sign set by the order the CPU's kernels
    add in; printed, the same link differed between machines.  An entry is
    noise only against the link's own scale (see :data:`_INERTIA_NOISE`).
    An authored inertial (``sw2urdf``) is copied, not computed, and is left
    as it is.

    Parameters
    ----------
    info : dict
        ``{'mass', 'com', 'inertia', 'method'}``.

    Returns
    -------
    dict
        A new dict with the noise set to 0.
    """
    if info.get("method") == "sw2urdf":
        return info
    tensor = [float(v) for v in info["inertia"]]
    ixx, ixy, ixz, iyy, iyz, izz = tensor
    moment = float(np.max(np.abs(np.linalg.eigvalsh(np.array(
        [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])))))
    com = [float(v) for v in info["com"]]
    mass = float(info.get("mass") or 0.0)
    gyration = float(np.sqrt(moment / mass)) if mass > 0.0 else 0.0
    size = max(float(np.linalg.norm(com)), gyration)
    return dict(
        info,
        com=[0.0 if abs(v) <= _COM_NOISE * size else v for v in com],
        inertia=tuple(0.0 if abs(v) <= _INERTIA_NOISE * moment else v
                      for v in tensor))
