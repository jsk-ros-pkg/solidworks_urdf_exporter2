"""Per-link collision geometry: the joint config's ``collision:`` mapping.

By default a link's ``<collision>`` is the same CAD mesh as its ``<visual>``.
Simulators then reduce that mesh to its convex hull, so functional concave
features (the inner arc of a hook a robot hangs from, a slot, a cradle)
disappear from the physics.  ``collision:`` replaces that per link::

    collision:
      hook_1:                       # component link name (or SolidWorks name)
        mode: coacd                 # mesh | hull | coacd | file | none
        coacd: {quality: fine, threshold: 0.05, max_convex_hull: 12}
      bracket_2:
        mode: file
        file: meshes/bracket_collision.stl   # relative to the package
      gripper_3:
        combine: replace            # primitives replace the mode (default)
        primitives:                 # or add to it: combine: add
          - {name: arc_0, type: cylinder, xyz: [0, 0.02, 0], rpy: [0, 0, 0],
             radius: 0.006, length: 0.03}
          - {name: tip, type: sphere, xyz: [0, 0.05, 0], radius: 0.008}
          - {name: shank, type: box, xyz: [0, 0, -0.02], size: [0.01, 0.01, 0.04]}
          - {name: grip, type: capsule, xyz: [0, 0, 0.01], rpy: [1.5708, 0, 0],
             radius: 0.005, length: 0.02}

Modes (the collision *source*):

``mesh``
    the CAD mesh, as the visual (the default; an export's global
    ``--collision`` mode still applies to it);
``hull``
    the CAD mesh's convex hull, one STL;
``coacd``
    a CoACD approximate convex decomposition of the CAD mesh (the optional
    ``coacd`` package), per-link ``quality`` preset with optional
    ``threshold`` / ``max_convex_hull`` overrides;
``file``
    a mesh the user supplies, relative to the package and placed like the
    visual mesh (export it from CAD in the part's own coordinates);
``none``
    no collision source.

Primitives are in the LINK frame (metres, radians, URDF ``xyz`` + extrinsic
XYZ ``rpy``).  ``cylinder`` and ``capsule`` run along their local Z axis;
a capsule's ``length`` is its straight part, between the centres of its two
end spheres (MuJoCo's convention).  URDF has no capsule, so a capsule is
written as a cylinder plus two spheres with distinct names; the MuJoCo export
turns those back into one native capsule geom.

The ``hull`` / ``coacd`` / ``file`` collisions carry a marker comment
(:data:`CONFIG_MARKER`) so an export's global ``--collision`` mode, which
converts the plain CAD-mesh collisions, leaves them as configured.

Inertia never depends on any of this: it comes from the SolidWorks mass
properties (or the visual mesh), never from the collision geometry.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import threading
from urllib.parse import quote, unquote

import numpy as np

# the joint config's top-level key
COLLISION_KEY = "collision"

MODE_MESH = "mesh"
MODE_HULL = "hull"
MODE_COACD = "coacd"
MODE_FILE = "file"
MODE_NONE = "none"
MODES = (MODE_MESH, MODE_HULL, MODE_COACD, MODE_FILE, MODE_NONE)
DEFAULT_MODE = MODE_MESH

COMBINE_REPLACE = "replace"
COMBINE_ADD = "add"
COMBINES = (COMBINE_REPLACE, COMBINE_ADD)
DEFAULT_COMBINE = COMBINE_REPLACE

BOX = "box"
CYLINDER = "cylinder"
SPHERE = "sphere"
CAPSULE = "capsule"
# primitive type -> the size keys it takes (all required)
PRIMITIVE_SIZE_KEYS = {
    BOX: ("size",),
    CYLINDER: ("radius", "length"),
    SPHERE: ("radius",),
    CAPSULE: ("radius", "length"),
}
PRIMITIVE_TYPES = tuple(PRIMITIVE_SIZE_KEYS)
_POSE_KEYS = ("xyz", "rpy")
_ALL_SIZE_KEYS = ("size", "radius", "length")
PRIMITIVE_KEYS = ("name", "type", *_POSE_KEYS, *_ALL_SIZE_KEYS)
LINK_KEYS = ("mode", "file", "coacd", "primitives", "combine")
COACD_KEYS = ("quality", "threshold", "max_convex_hull")
VECTOR_LENGTH = 3

# a primitive name is also its URDF <collision name>
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]*$")

# where the build writes the hull / CoACD collision meshes, relative to the
# package root (``file`` meshes may live anywhere inside the package)
COLLISION_MESH_DIR = "meshes/collision"
# cache of the generated parts, keyed by the source mesh content + params
COLLISION_CACHE_DIR = "meshes/.coacd_cache"

# the comment a configured (hull / coacd / file) <collision> carries
CONFIG_MARKER = "sw2robot: collision from joints.yaml"
_CAPSULE_NAME_MARKER = "sw2robot: capsule collision "

# mesh formats a ``file`` collision may use (the ones every export converts)
FILE_MESH_EXTENSIONS = (".stl", ".obj", ".dae", ".glb", ".3dxml")

# a computed coordinate (a capsule's end-sphere centre) below this is
# floating-point noise and written as exactly 0
ORIGIN_SNAP = 1e-12


class CollisionConfigError(ValueError):
    """A malformed ``collision:`` entry in the joint config."""


@dataclasses.dataclass(frozen=True)
class Primitive:
    """One collision primitive in its link's frame.

    Attributes
    ----------
    name : str
        Unique within the link; the URDF ``<collision name>``.
    type : str
        One of :data:`PRIMITIVE_TYPES`.
    xyz, rpy : tuple of float
        Pose in the link frame (metres; extrinsic XYZ radians).
    size : tuple of float or None
        Box edge lengths (metres).
    radius, length : float or None
        Cylinder / sphere / capsule dimensions (metres).  A capsule's
        ``length`` is its straight part, between its end-sphere centres.
    """

    name: str
    type: str
    xyz: tuple = (0.0, 0.0, 0.0)
    rpy: tuple = (0.0, 0.0, 0.0)
    size: tuple | None = None
    radius: float | None = None
    length: float | None = None

    def matrix(self):
        """4x4 pose of the primitive in the link frame.

        Returns
        -------
        numpy.ndarray
        """
        from skrobot.coordinates.math import rpy2homogeneous
        M = rpy2homogeneous(*self.rpy)
        M[:3, 3] = self.xyz
        return M

    def to_config(self):
        """The ``primitives:`` entry this primitive reads back from.

        Returns
        -------
        dict
        """
        out = {"name": self.name, "type": self.type,
               "xyz": [float(v) for v in self.xyz],
               "rpy": [float(v) for v in self.rpy]}
        for key in PRIMITIVE_SIZE_KEYS[self.type]:
            value = getattr(self, key)
            out[key] = ([float(v) for v in value] if key == "size"
                        else float(value))
        return out

    def moved(self, T):
        """This primitive re-expressed through the 4x4 ``T`` (new frame from
        old frame).

        Parameters
        ----------
        T : array_like
            4x4 rigid transform.

        Returns
        -------
        Primitive
        """
        from .geometry import matrix_to_xyz_rpy
        xyz, rpy = matrix_to_xyz_rpy(np.asarray(T, float) @ self.matrix())
        return dataclasses.replace(self, xyz=tuple(xyz), rpy=tuple(rpy))


@dataclasses.dataclass(frozen=True)
class CoacdParams:
    """CoACD settings of one link.

    Attributes
    ----------
    quality : str
        A scikit-robot ``COACD_PRESETS`` name.
    threshold : float or None
        Concavity threshold overriding the preset's.
    max_convex_hull : int or None
        Part-count cap overriding the preset's.
    """

    quality: str = "balanced"
    threshold: float | None = None
    max_convex_hull: int | None = None

    def overrides(self):
        """The explicit CoACD parameters (no preset values).

        Returns
        -------
        dict
        """
        out = {}
        if self.threshold is not None:
            out["threshold"] = self.threshold
        if self.max_convex_hull is not None:
            out["max_convex_hull"] = self.max_convex_hull
        return out

    def to_config(self):
        out = {"quality": self.quality}
        out.update(self.overrides())
        return out


@dataclasses.dataclass(frozen=True)
class LinkCollision:
    """The collision geometry of one link.

    Attributes
    ----------
    mode : str
        The collision source, one of :data:`MODES`.
    file : str or None
        Package-relative mesh path (``mode == 'file'``).
    coacd : CoacdParams or None
        CoACD settings (``mode == 'coacd'``).
    primitives : tuple of Primitive
    combine : str
        Whether the primitives replace the source or add to it.
    unmirrored_file_of : str or None
        Set (to the source link) on a link ``mirror_limbs`` generated from a
        link whose collision is a ``file`` mesh: that mesh cannot be
        reflected, so the generated link needs a ``collision:`` entry of its
        own, and building it without one fails.  Never read from the config.
    """

    mode: str = DEFAULT_MODE
    file: str | None = None
    coacd: CoacdParams | None = None
    primitives: tuple = ()
    combine: str = DEFAULT_COMBINE
    unmirrored_file_of: str | None = None

    def mirrored(self, S, source_link):
        """This collision on a link reflected by the local reflection ``S``
        (``mirror_limbs``): every primitive pose becomes ``S @ M @ S``, which
        is the reflected shape since each primitive is symmetric about its
        own axes.

        Parameters
        ----------
        S : array_like
            4x4 diagonal reflection.
        source_link : str
            The link reflected.

        Returns
        -------
        LinkCollision
        """
        from .geometry import matrix_to_xyz_rpy
        S = np.asarray(S, float)
        prims = []
        for p in self.primitives:
            xyz, rpy = matrix_to_xyz_rpy(S @ p.matrix() @ S)
            prims.append(dataclasses.replace(p, xyz=tuple(xyz),
                                             rpy=tuple(rpy)))
        return dataclasses.replace(
            self, primitives=tuple(prims),
            unmirrored_file_of=(source_link if self.mode == MODE_FILE
                                and self.emits_source else None))

    @property
    def emits_source(self):
        """True when the collision source (``mode``) is written."""
        if self.primitives and self.combine == COMBINE_REPLACE:
            return False
        return self.mode != MODE_NONE

    def to_config(self):
        """The ``collision:`` entry this reads back from (defaults omitted).

        Returns
        -------
        dict
        """
        out = {}
        if self.mode != DEFAULT_MODE:
            out["mode"] = self.mode
        if self.file is not None:
            out["file"] = self.file
        if self.coacd is not None:
            out["coacd"] = self.coacd.to_config()
        if self.primitives:
            out["combine"] = self.combine
            out["primitives"] = [p.to_config() for p in self.primitives]
        return out

    def moved(self, T):
        """The same collision with its primitives re-expressed through ``T``
        (the source follows the visual mesh, which the caller moves).

        Parameters
        ----------
        T : array_like
            4x4 rigid transform, new link frame from old.

        Returns
        -------
        LinkCollision
        """
        return dataclasses.replace(
            self, primitives=tuple(p.moved(T) for p in self.primitives))


# --------------------------------------------------------------- parsing
def _number(value, where, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CollisionConfigError(f"{where} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise CollisionConfigError(f"{where} must be finite, got {value!r}")
    if positive and value <= 0.0:
        raise CollisionConfigError(f"{where} must be positive, got {value!r}")
    return value


def _vector(value, where, positive=False):
    if not isinstance(value, (list, tuple)) or len(value) != VECTOR_LENGTH:
        raise CollisionConfigError(
            f"{where} must be a list of {VECTOR_LENGTH} numbers, got {value!r}")
    return tuple(_number(v, f"{where}[{i}]", positive=positive)
                 for i, v in enumerate(value))


def _check_keys(raw, allowed, where):
    if not isinstance(raw, dict):
        raise CollisionConfigError(f"{where} must be a mapping, got {raw!r}")
    unknown = sorted(str(k) for k in raw if k not in allowed)
    if unknown:
        raise CollisionConfigError(
            f"{where}: unknown key(s) {unknown}; allowed: {list(allowed)}")


def parse_primitive(raw, where):
    """A :class:`Primitive` from its config mapping.

    Parameters
    ----------
    raw : dict
    where : str
        Location for error messages.

    Returns
    -------
    Primitive

    Raises
    ------
    CollisionConfigError
    """
    _check_keys(raw, PRIMITIVE_KEYS, where)
    name = raw.get("name")
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise CollisionConfigError(
            f"{where}: name must be letters, digits, '_' or '-' (not starting "
            f"with a digit), got {name!r}")
    where = f"{where} ({name})"
    ptype = raw.get("type")
    if ptype not in PRIMITIVE_SIZE_KEYS:
        raise CollisionConfigError(
            f"{where}: type must be one of {list(PRIMITIVE_TYPES)}, "
            f"got {ptype!r}")
    wanted = PRIMITIVE_SIZE_KEYS[ptype]
    extra = sorted(k for k in _ALL_SIZE_KEYS if k in raw and k not in wanted)
    if extra:
        raise CollisionConfigError(
            f"{where}: a {ptype} takes {list(wanted)}, not {extra}")
    missing = [k for k in wanted if k not in raw]
    if missing:
        raise CollisionConfigError(f"{where}: a {ptype} needs {missing}")
    fields = {"name": name, "type": ptype}
    for key in _POSE_KEYS:
        if key in raw:
            fields[key] = _vector(raw[key], f"{where}.{key}")
    if "size" in wanted:
        fields["size"] = _vector(raw["size"], f"{where}.size", positive=True)
    if "radius" in wanted:
        fields["radius"] = _number(raw["radius"], f"{where}.radius",
                                   positive=True)
    if "length" in wanted:
        fields["length"] = _number(raw["length"], f"{where}.length",
                                   positive=True)
    return Primitive(**fields)


def _parse_coacd(raw, where):
    from skrobot.utils.convex_decomposition import COACD_PRESETS

    _check_keys(raw, COACD_KEYS, where)
    quality = raw.get("quality", CoacdParams.quality)
    if quality not in COACD_PRESETS:
        raise CollisionConfigError(
            f"{where}.quality must be one of {sorted(COACD_PRESETS)}, "
            f"got {quality!r}")
    threshold = raw.get("threshold")
    if threshold is not None:
        threshold = _number(threshold, f"{where}.threshold", positive=True)
    cap = raw.get("max_convex_hull")
    if cap is not None:
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise CollisionConfigError(
                f"{where}.max_convex_hull must be a positive integer, "
                f"got {cap!r}")
    return CoacdParams(quality=quality, threshold=threshold,
                       max_convex_hull=cap)


def _check_file(path, where):
    if not isinstance(path, str) or not path.strip():
        raise CollisionConfigError(f"{where}.file must be a path, got {path!r}")
    norm = path.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm) \
            or ".." in norm.split("/"):
        raise CollisionConfigError(
            f"{where}.file must be relative to the package and stay inside "
            f"it, got {path!r}")
    if os.path.splitext(norm)[1].lower() not in FILE_MESH_EXTENSIONS:
        raise CollisionConfigError(
            f"{where}.file must be one of {list(FILE_MESH_EXTENSIONS)}, "
            f"got {path!r}")
    return norm


def parse_link_collision(raw, where):
    """A :class:`LinkCollision` from one link's ``collision:`` mapping.

    Parameters
    ----------
    raw : dict
    where : str
        Location for error messages.

    Returns
    -------
    LinkCollision

    Raises
    ------
    CollisionConfigError
    """
    _check_keys(raw, LINK_KEYS, where)
    mode = raw.get("mode", DEFAULT_MODE)
    if mode not in MODES:
        raise CollisionConfigError(
            f"{where}.mode must be one of {list(MODES)}, got {mode!r}")
    file = None
    if mode == MODE_FILE:
        if "file" not in raw:
            raise CollisionConfigError(f"{where}: mode 'file' needs a file:")
        file = _check_file(raw["file"], where)
    elif "file" in raw:
        raise CollisionConfigError(
            f"{where}: file: is only read with mode 'file' (mode is {mode!r})")
    coacd = None
    if mode == MODE_COACD:
        coacd = _parse_coacd(raw.get("coacd") or {}, f"{where}.coacd")
    elif "coacd" in raw:
        raise CollisionConfigError(
            f"{where}: coacd: is only read with mode 'coacd' (mode is {mode!r})")
    raw_prims = raw.get("primitives")
    if raw_prims is None:
        raw_prims = []
    if not isinstance(raw_prims, list):
        raise CollisionConfigError(f"{where}.primitives must be a list")
    prims = tuple(parse_primitive(p, f"{where}.primitives[{i}]")
                  for i, p in enumerate(raw_prims))
    seen = set()
    for p in prims:
        if p.name in seen:
            raise CollisionConfigError(
                f"{where}: two primitives are named {p.name!r}")
        seen.add(p.name)
    combine = raw.get("combine", DEFAULT_COMBINE)
    if combine not in COMBINES:
        raise CollisionConfigError(
            f"{where}.combine must be one of {list(COMBINES)}, got {combine!r}")
    if "combine" in raw and not prims:
        raise CollisionConfigError(
            f"{where}: combine: needs primitives: to combine")
    if prims and combine == COMBINE_REPLACE and mode != DEFAULT_MODE:
        raise CollisionConfigError(
            f"{where}: the primitives replace the collision source, so mode "
            f"{mode!r} would never be used; drop mode: or set combine: add")
    return LinkCollision(mode=mode, file=file, coacd=coacd, primitives=prims,
                         combine=combine)


def parse_collision_config(raw):
    """``{link key: LinkCollision}`` from the joint config's ``collision:``.

    Parameters
    ----------
    raw : dict or None
        The ``collision:`` value.

    Returns
    -------
    dict

    Raises
    ------
    CollisionConfigError
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise CollisionConfigError(
            f"{COLLISION_KEY}: must be a mapping of link name -> settings")
    return {str(k): parse_link_collision(v, f"{COLLISION_KEY}.{k}")
            for k, v in raw.items()}


def unparse_collision_config(specs):
    """The ``collision:`` mapping for ``{link key: LinkCollision}``; links
    whose collision is all defaults are left out.

    Parameters
    ----------
    specs : dict

    Returns
    -------
    dict
    """
    out = {}
    for key, spec in specs.items():
        entry = spec.to_config()
        if entry:
            out[key] = entry
    return out


# ------------------------------------------------- applying to the model
def apply_collision_config(comps, config, warn=True, index=None):
    """Set ``comp.collision`` from the joint config's ``collision:``.

    Keys resolve to one link through :class:`~.linkref.LinkIndex`, like the
    other per-link settings: the link's key, its SolidWorks name, an old key,
    its URDF name or the mesh only it uses.  A key naming several links, or
    a part inside a link, applies to none.

    Parameters
    ----------
    comps : list of Component
    config : dict or None
    warn : bool
        Print the notes, and a warning for a key that names no single link.
    index : LinkIndex, optional
        The index the keys resolve in; a key resolving to a link not in
        ``comps`` is skipped.  Default: an index of ``comps``.

    Raises
    ------
    CollisionConfigError
        On a malformed entry.
    """
    if not config or not config.get(COLLISION_KEY):
        return
    from .linkref import component_index

    specs = parse_collision_config(config[COLLISION_KEY])
    if index is None:
        index = component_index(comps)
    by_ln = {c.link_name: c for c in comps}
    resolved = index.resolve_map(specs, COLLISION_KEY,
                                 report=print if warn else None)
    for key, spec in resolved.items():
        if key in by_ln:
            by_ln[key].collision = spec


# ------------------------------------------------- generated mesh parts
_cache_locks = {}
_cache_locks_guard = threading.Lock()


def _key_lock(key):
    with _cache_locks_guard:
        lock = _cache_locks.get(key)
        if lock is None:
            lock = _cache_locks[key] = threading.Lock()
        return lock


def _write_if_changed(path, data):
    try:
        with open(path, "rb") as f:
            if f.read() == data:
                return
    except OSError:
        pass
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def _hull_parts(src, cache_dir):
    """``[stl bytes]``: the convex hull of ``src``, cached by its content."""
    from .ros_export import _hull_part_stls

    with open(src, "rb") as f:
        digest = hashlib.sha1(f.read())
    digest.update(json.dumps([MODE_HULL]).encode())
    path = os.path.join(cache_dir, "hull", digest.hexdigest()[:16] + ".stl")
    with _key_lock(path):
        try:
            with open(path, "rb") as f:
                return [f.read()]
        except OSError:
            pass
        data = _hull_part_stls(src)[0]
        _write_if_changed(path, data)
        return [data]


def generated_parts(src, spec, cache_dir):
    """``[stl bytes, ...]`` (metres, the source mesh's frame) for a ``hull``
    or ``coacd`` collision of the mesh ``src``.

    Parameters
    ----------
    src : str
        Source mesh path.
    spec : LinkCollision
    cache_dir : str
        Disk cache, shared with the export's CoACD cache.

    Returns
    -------
    list of bytes

    Raises
    ------
    RuntimeError
        For ``coacd`` without the optional ``coacd`` package.
    """
    if spec.mode == MODE_HULL:
        return _hull_parts(src, cache_dir)
    if spec.mode != MODE_COACD:
        raise ValueError(f"mode {spec.mode!r} generates no mesh parts")
    from skrobot.utils.convex_decomposition import is_coacd_available

    from .ros_export import _coacd_part_stls
    if not is_coacd_available():
        raise RuntimeError(
            "collision mode 'coacd' needs the optional 'coacd' package -- "
            "install it with: pip install coacd")
    return _coacd_part_stls(src, spec.coacd.quality, cache_dir,
                            overrides=spec.coacd.overrides())


def source_mesh_refs(comp, pkg_root):
    """Package-relative mesh paths of ``comp``'s collision source.

    ``hull`` / ``coacd`` parts are written under :data:`COLLISION_MESH_DIR`
    (only when their bytes change); a ``file`` mesh must exist.

    Parameters
    ----------
    comp : Component
        With ``collision`` set and a ``mesh_file``.
    pkg_root : str
        The package directory.

    Returns
    -------
    list of str

    Raises
    ------
    FileNotFoundError
        When a ``file`` mesh or the CAD mesh is missing.
    """
    from .model import safe_name

    spec = comp.collision
    if spec.mode == MODE_FILE:
        path = os.path.join(pkg_root, *spec.file.split("/"))
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"{COLLISION_KEY}.{comp.link_name}: collision file "
                f"{spec.file!r} not found in the package ({path})")
        return [spec.file]
    src = os.path.join(pkg_root, *comp.mesh_file.replace("\\", "/").split("/"))
    if not os.path.isfile(src):
        raise FileNotFoundError(
            f"{COLLISION_KEY}.{comp.link_name}: the CAD mesh {comp.mesh_file!r} "
            f"to build the {spec.mode} collision from is missing ({src})")
    parts = generated_parts(src, spec,
                            os.path.join(pkg_root, *COLLISION_CACHE_DIR.split("/")))
    stem = safe_name(comp.link_name)
    refs = []
    for i, data in enumerate(parts):
        name = (f"{stem}_hull.stl" if spec.mode == MODE_HULL
                else f"{stem}_coacd_{i}.stl")
        rel = f"{COLLISION_MESH_DIR}/{name}"
        _write_if_changed(os.path.join(pkg_root, *rel.split("/")), data)
        refs.append(rel)
    return refs


# ------------------------------------------------------------- URDF
def urdf_shapes(prim):
    """The URDF shapes a primitive is written as.

    Parameters
    ----------
    prim : Primitive

    Returns
    -------
    list of (str, tuple, tuple, dict)
        ``(URDF geometry tag, xyz, rpy, attributes)``, the pose in the link
        frame.  The primitive's own ``rpy`` is kept as written (no matrix
        round trip, which would re-pick the angles at a gimbal lock).  A
        capsule is a cylinder plus a sphere at each end.
    """
    from .geometry import fmt_urdf_num, fmt_urdf_vec

    xyz, rpy = tuple(prim.xyz), tuple(prim.rpy)
    if prim.type == BOX:
        return [("box", xyz, rpy, {"size": fmt_urdf_vec(prim.size)})]
    if prim.type == SPHERE:
        return [("sphere", xyz, rpy, {"radius": fmt_urdf_num(prim.radius)})]
    cyl = ("cylinder", xyz, rpy, {"radius": fmt_urdf_num(prim.radius),
                                  "length": fmt_urdf_num(prim.length)})
    if prim.type == CYLINDER:
        return [cyl]
    shapes = [cyl]
    axis = prim.matrix()[:3, 2]
    for sign in (1.0, -1.0):
        end = np.asarray(xyz) + sign * 0.5 * prim.length * axis
        shapes.append(("sphere", tuple(float(v) for v in end), rpy,
                       {"radius": fmt_urdf_num(prim.radius)}))
    return shapes


def _origin_line(xyz, rpy, indent):
    from .geometry import fmt_urdf_vec

    snap = [0.0 if abs(v) < ORIGIN_SNAP else float(v) for v in xyz]
    return (f'{indent}<origin xyz="{fmt_urdf_vec(snap)}" '
            f'rpy="{fmt_urdf_vec(rpy)}"/>')


def capsule_collision_names(name, used):
    """Reserve distinct names for the cylinder and the two end spheres."""
    names = []
    for suffix in ("cyl", "s0", "s1"):
        stem = f"{name}_{suffix}"
        candidate = stem
        index = 2
        while candidate in used:
            candidate = f"{stem}_{index}"
            index += 1
        used.add(candidate)
        names.append(candidate)
    return names


def capsule_collision_comment(name):
    """Store the original capsule name for contact selectors in ROS export."""
    # XML comments cannot contain a double hyphen.
    return _CAPSULE_NAME_MARKER + quote(name, safe="").replace("-", "%2D")


def capsule_collision_alias(block):
    """Read the original capsule name from a collision part, if present."""
    import xml.etree.ElementTree as ET

    for child in block:
        if child.tag is ET.Comment and child.text:
            comment = child.text.strip()
            if comment.startswith(_CAPSULE_NAME_MARKER):
                return unquote(comment.removeprefix(_CAPSULE_NAME_MARKER))
    return None


def collision_xml_lines(comp, mesh_ref, vorigin, pkg_root):
    """The ``<collision>`` lines of one link.

    Parameters
    ----------
    comp : Component
    mesh_ref : callable
        Package-relative path -> the URDF mesh ``filename``.
    vorigin : str
        The visual ``<origin>`` line (the source meshes are placed like the
        visual).
    pkg_root : str
        The package directory.

    Returns
    -------
    list of str
    """
    spec = getattr(comp, "collision", None) or LinkCollision()
    if spec.unmirrored_file_of is not None:
        raise ValueError(
            f"{COLLISION_KEY}: link {comp.link_name!r} is the mirror_limbs copy "
            f"of {spec.unmirrored_file_of!r}, whose collision is the file "
            f"{spec.file!r}; a file mesh cannot be mirrored, so give "
            f"{comp.link_name!r} a {COLLISION_KEY}: entry of its own")
    forced = getattr(comp, "collision_name", None)
    lines = []

    def open_tag(name):
        if name:
            lines.append(f'    <collision name="{name}">')
        else:
            lines.append("    <collision>")

    def mesh_block(rel, marked):
        open_tag(forced)
        if marked:
            lines.append(f"      <!-- {CONFIG_MARKER} -->")
        lines.append(vorigin)
        lines.append("      <geometry>")
        lines.append(f'        <mesh filename="{mesh_ref(rel)}"/>')
        lines.append("      </geometry>")
        lines.append("    </collision>")

    if spec.emits_source:
        if spec.mode == MODE_MESH:
            if comp.mesh_file:
                mesh_block(comp.mesh_file, marked=False)
        elif spec.mode != MODE_FILE and not comp.mesh_file:
            raise ValueError(
                f"{COLLISION_KEY}.{comp.link_name}: mode {spec.mode!r} needs "
                "the link's CAD mesh, and the link has none")
        else:
            for rel in source_mesh_refs(comp, pkg_root):
                mesh_block(rel, marked=True)
    used_names = {forced} if forced else {
        prim.name for prim in spec.primitives if prim.type != CAPSULE
    }
    for prim in spec.primitives:
        base_name = forced or prim.name
        names = (capsule_collision_names(base_name, used_names)
                 if prim.type == CAPSULE else [base_name])
        for name, (tag, xyz, rpy, attrs) in zip(names, urdf_shapes(prim), strict=True):
            open_tag(name)
            if prim.type == CAPSULE:
                lines.append(f"      <!-- {capsule_collision_comment(base_name)} -->")
            lines.append(_origin_line(xyz, rpy, "      "))
            lines.append("      <geometry>")
            attr_text = " ".join(f'{k}="{v}"' for k, v in attrs.items())
            lines.append(f"        <{tag} {attr_text}/>")
            lines.append("      </geometry>")
            lines.append("    </collision>")
    return lines


def is_configured_collision(block):
    """True for a ``<collision>`` element the joint config's ``collision:``
    made from something other than the plain CAD mesh (it carries the
    :data:`CONFIG_MARKER` comment).

    Parameters
    ----------
    block : xml.etree.ElementTree.Element

    Returns
    -------
    bool
    """
    import xml.etree.ElementTree as ET

    return any(child.tag is ET.Comment and CONFIG_MARKER in (child.text or "")
               for child in block)
