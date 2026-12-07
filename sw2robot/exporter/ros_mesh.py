"""Mesh loading, conversion, caches and file names of the exported packages.

Split out of :mod:`sw2robot.exporter.ros_export`, which still exports every
name here: each source mesh is loaded in metres (:func:`shared_meshes` decodes
it once per build), converted to the package's formats (``.dae`` / ``.stl`` /
``.glb`` / ``.obj``) through the per-export :class:`_MeshCache`, and named
and placed by :class:`_MeshNames` / :class:`_MeshLayout`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import json
import logging
import os
import re
import threading
import xml.etree.ElementTree as ET

import numpy as np

from sw2robot._cached_file import make_whole, read_whole, write_bytes

from . import pbr as _pbr
from .inertia import mesh_to_metres

_log = logging.getLogger(__name__)

# fallback <material> colour for an STL <visual> with no per-link override (STL
# carries no colour, so without this RViz would show the link in its default grey)
_DEFAULT_VISUAL_RGBA = (191, 191, 191, 255)   # neutral light grey (~0.75)


# extensions we convert; anything else (already .dae/.stl, abs URLs) is left alone
# source mesh formats we can load + reconvert: CAD output (.3dxml mm, .glb m)
# plus the common URDF mesh formats (.stl/.dae/.obj, already in metres), so a
# URDF opened for re-export ships as a normal <name>_description package too.
_CONVERTIBLE = (".3dxml", ".glb", ".stl", ".dae", ".obj")


def _load_mesh_metres(src):
    """Load a mesh (``.3dxml`` is mm, everything else is already metres), flatten
    any scene to a single geometry, and return it pinned to metres."""
    return _decode_mesh_metres(src)[0]


class MeshScaleError(ValueError):
    """A URDF ``<mesh scale>`` that is not three finite, nonzero numbers."""


def mesh_scale(mesh_el):
    """The ``scale`` of a URDF ``<mesh>`` element: three floats, or ``None``
    when it is absent or ``1 1 1``.

    The shape of a ``<mesh>`` is its file's vertices (metres) times this
    scale, then its block's ``<origin>`` (:func:`mesh_element_matrix`); every
    reader of an element's mesh asks here.

    Raises
    ------
    MeshScaleError
        When the attribute is not three finite numbers, or one is zero (the
        mesh would be flattened and its inverse is needed to keep it in the
        URDF).
    """
    import math
    text = mesh_el.get("scale")
    if text is None:
        return None
    where = f"(<mesh filename={mesh_el.get('filename')!r}>)"
    try:
        scale = tuple(float(x) for x in text.split())
    except ValueError:
        scale = ()
    if len(scale) != 3 or not all(math.isfinite(v) for v in scale):
        raise MeshScaleError(f"mesh scale must have three finite components, "
                             f"got {text!r} {where}")
    if any(v == 0 for v in scale):
        raise MeshScaleError(f"mesh scale must be nonzero on every axis, "
                             f"got {text!r} {where}")
    return None if scale == (1.0, 1.0, 1.0) else scale


def mesh_element_matrix(mesh_el, placement):
    """4x4 that takes a ``<mesh>`` element's file vertices (metres) to where
    ``placement`` (its block's ``<origin>``, or a baked one) puts them:
    ``placement @ diag(scale)``.  A negative scale mirrors; trimesh turns
    the faces back outward when it applies such a matrix."""
    import numpy as np
    placement = np.asarray(placement, float)
    scale = mesh_scale(mesh_el)
    if scale is None:
        return placement
    return placement @ np.diag([*scale, 1.0])


def apply_mesh_scale(mesh, scale):
    """``mesh`` (changed in place) times a :func:`mesh_scale`; ``None``
    leaves it as it is."""
    if scale is not None:
        import numpy as np
        mesh.apply_transform(np.diag([*map(float, scale), 1.0]))
    return mesh


def scaled_mesh_metres(src, scale):
    """The mesh file ``src`` in metres times ``scale`` (:func:`mesh_scale`):
    the shape a ``<mesh>`` element has before its ``<origin>``.  A new mesh
    each call."""
    return apply_mesh_scale(_load_mesh_metres(src), scale)


# Meshes decoded inside shared_meshes(): (abspath, size, mtime) -> what
# _decode_mesh_metres returned.  A build reads each source in several places
# (the dropped-geometry check, the RViz view, the origin baking, the
# conversion), and decoding it again for each was most of a large build.
_shared_decoded = {}
_shared_depth = 0
_shared_guard = threading.Lock()


@contextlib.contextmanager
def shared_meshes():
    """Within this block :func:`shared_mesh_metres` decodes each mesh file once
    and hands every later caller the same mesh; the meshes are dropped when
    the outermost block ends."""
    global _shared_depth
    with _shared_guard:
        _shared_depth += 1
    try:
        yield
    finally:
        with _shared_guard:
            _shared_depth -= 1
            if not _shared_depth:
                _shared_decoded.clear()


def _shared_key(src):
    st = os.stat(src)
    return os.path.abspath(src), st.st_size, st.st_mtime_ns


def shared_mesh_metres(src):
    """``(mesh, plain)`` of :func:`_decode_mesh_metres`, decoded once inside
    :func:`shared_meshes` (outside it, every call decodes).  The mesh is
    shared by every caller: read it or ``copy()`` it, never change it."""
    if not _shared_depth:
        return _decode_mesh_metres(src)
    key = _shared_key(src)
    decoded = _shared_decoded.get(key)
    if decoded is None:
        decoded = _shared_decoded[key] = _decode_mesh_metres(src)
    return decoded


def shared_trimesh_load(path):
    """``trimesh.load(path, force="mesh")``, loaded once inside
    :func:`shared_meshes` like :func:`shared_mesh_metres`: never change it."""
    import trimesh

    if not _shared_depth:
        return trimesh.load(path, force="mesh")
    key = ("trimesh.load", *_shared_key(path))
    mesh = _shared_decoded.get(key)
    if mesh is None:
        mesh = _shared_decoded[key] = trimesh.load(path, force="mesh")
    return mesh


def share_mesh(src, decoded):
    """Keep ``decoded`` (``_decode_mesh_metres(src)`` run elsewhere, e.g. in
    a worker process) for the callers of :func:`shared_mesh_metres`."""
    if _shared_depth:
        _shared_decoded.setdefault(_shared_key(src), decoded)


def _decode_mesh_metres(src):
    """``(mesh, plain)``: the mesh :func:`_load_mesh_metres` returns, and
    whether it was loaded from the file as it is -- False when the texture
    images of a ``.3dxml`` were dropped first."""
    import trimesh

    loaded = None
    if str(src).lower().endswith(".3dxml"):
        # without its texture images, or trimesh may drop every face colour of
        # a part with a textured face (see textures.colour_only_3dxml); the
        # images are read from the original file by the glb writer
        from . import textures as _textures
        plain = _textures.colour_only_3dxml(src)
        if plain is not None:
            loaded = trimesh.load(plain, file_type="3dxml")
    loaded_plain = loaded is None
    if loaded is None:
        loaded = trimesh.load(src)
    if isinstance(loaded, trimesh.Scene):
        if len(loaded.geometry) > 1:
            # before they are joined: see restore_glb_face_colors
            _pbr.restore_glb_face_colors(loaded)
        # to_geometry() is trimesh's current single-mesh flatten; fall back to
        # the older dump() on versions that predate it
        if hasattr(loaded, "to_geometry"):
            mesh = loaded.to_geometry()
        elif hasattr(loaded, "to_mesh"):
            mesh = loaded.to_mesh()
        else:
            mesh = loaded.dump(concatenate=True)
    else:
        mesh = loaded
    return mesh_to_metres(mesh, src), loaded_plain


def _hex_to_rgba(color):
    """A colour (read by :func:`~.colorspec.color_rgba`) as a uint8
    ``[R, G, B, A]`` numpy array, or ``None`` for none or a malformed one.

    Only values that were already read reach this: a ``colors:`` entry is
    refused by :func:`~.sectioncfg.color_entries` (the config check and the
    writers' entry), and a ``<material>`` colour is written by the build.
    """
    if color is None or (isinstance(color, str) and not color):
        return None
    import numpy as np

    from .colorspec import color_rgba
    try:
        vals = color_rgba(color)
    except ValueError:
        return None
    return np.array([round(v * 255) for v in vals], dtype=np.uint8)


def _first_entry(entries, keys):
    """The first set value of ``entries`` (a ``colors:`` / ``materials:``
    mapping) under ``keys``, or None.

    Parameters
    ----------
    entries : dict
    keys : list of str
        Most specific first.

    Returns
    -------
    object or None
    """
    for key in keys:
        value = entries.get(key)
        if value:
            return value
    return None


def _drop_baked_material(block, named_materials):
    """Drop the ``<material>`` of an OBJ ``<visual>`` whose colour went to the MTL.

    A ``<texture>`` is not baked, so it stays: an inline ``<material>`` with
    one keeps the element and loses only its ``<color>``, and a name-only
    reference to a definition with one is kept as it is.

    Parameters
    ----------
    block : xml.etree.ElementTree.Element
        The ``<visual>`` element.
    named_materials : dict
        Root-level ``<material>`` definitions by name.
    """
    material = block.find("material")
    if material is None:
        return
    if material.find("texture") is not None:
        for color in material.findall("color"):
            material.remove(color)
        return
    definition = named_materials.get(material.get("name")) if not len(material) else None
    if definition is not None and definition.find("texture") is not None:
        return
    block.remove(material)


def _material_hex(block, named_materials=None):
    """The ``<material><color rgba>`` of a URDF ``<visual>`` as ``'#RRGGBBAA'``,
    or ``None`` when the block has none. Resolve named colours when a material
    lookup is provided. graph.json's per-part ``color`` reaches
    the export this way: the build writes it as that material."""
    material = block.find("material")
    if material is None:
        return None
    color = material.find("color")
    if color is None and named_materials:
        definition = named_materials.get(material.get("name"))
        if definition is not None:
            color = definition.find("color")
    if color is None or not color.get("rgba"):
        return None
    try:
        vals = [float(v) for v in color.get("rgba").split()]
    except ValueError:
        return None
    if len(vals) != 4:
        return None
    return "#" + "".join(f"{round(max(0.0, min(1.0, v)) * 255):02x}"
                         for v in vals)


def _apply_uniform_color(mesh, hex_color):
    """Repaint every face of ``mesh`` one solid colour (dropping any original
    texture/material), so a per-link override wins in every output format.  A
    falsy/invalid ``hex_color`` leaves the mesh untouched."""
    rgba = _hex_to_rgba(hex_color)
    if rgba is None:
        return mesh
    import numpy as np
    import trimesh

    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh, face_colors=np.tile(rgba, (len(mesh.faces), 1)))
    return mesh


def _baked(mesh, transform):
    """Apply a 4x4 ``<origin>`` transform into the mesh vertices (so the URDF
    origin can be set to identity -- what MuJoCo wants)."""
    if transform is not None:
        import numpy as np
        mesh.apply_transform(np.asarray(transform, float))
    return mesh


def _dae_z_up(data):
    """Patch the trimesh COLLADA asset without reserializing the mesh."""
    before, asset_start, rest = data.partition(b"<asset>")
    asset, asset_end, after = rest.partition(b"</asset>")
    asset, count = re.subn(rb"(<up_axis>)[XYZ]_UP(</up_axis>)",
                           rb"\g<1>Z_UP\2", asset)
    if not asset_start or not asset_end or count != 1:
        raise ValueError("Expected one up_axis in the trimesh COLLADA asset")
    return before + asset_start + asset + asset_end + after


def _mesh_to_dae_bytes(src, color=None, transform=None, mesh=None, pbr=None):
    """COLLADA (.dae) bytes in metres, with colours baked into materials.
    ``color`` (``'#RRGGBB'``) overrides the mesh's own colours; ``transform``
    (4x4) is baked into the vertices so the URDF origin can be zeroed.  ``mesh``
    (a preloaded, OWNED-and-mutable trimesh) skips the per-call ``trimesh.load``
    so one source loaded once can feed several conversions."""
    m = mesh if mesh is not None else _load_mesh_metres(src)
    meshes = _collada_meshes(_apply_uniform_color(_baked(m, transform), color))
    if len(meshes) == 1:
        data = meshes[0].export(file_type="dae")
    else:
        from trimesh.exchange.dae import export_collada
        data = export_collada(meshes)
    return _dae_z_up(data)


def _mesh_to_stl_bytes(src, color=None, transform=None, mesh=None, pbr=None):
    """STL bytes in metres (colour is dropped -- collision geometry needs none,
    so ``color`` is accepted for a uniform converter signature but ignored).
    ``transform`` (4x4) is baked into the vertices.  ``mesh`` (preloaded) skips
    the per-call ``trimesh.load``."""
    m = mesh if mesh is not None else _load_mesh_metres(src)
    return _baked(m, transform).export(file_type="stl")


def _mesh_to_glb_bytes(src, color=None, transform=None, mesh=None, pbr=None):
    """GLB bytes in metres, keeping the original material/texture (for
    three.js / skrobot / Isaac Sim consumers, not RViz).  ``color``
    (``'#RRGGBB'``) overrides the mesh's own colours; ``transform`` (4x4) is
    baked in.  ``mesh`` (preloaded) skips the per-call ``trimesh.load``.

    ``pbr`` -- ``{"metallic", "roughness"[, "preset"]}`` from
    :func:`pbr.resolve` -- turns the mesh into one primitive per colour, each
    with a glTF PBR material (``baseColorFactor`` = that colour, the given
    metallic / roughness), so every loader keeps both the colours and the
    finish; see :func:`pbr.glb_with_materials`.  Without it the file carries
    vertex colours and no material (which the glTF spec renders as a fully
    rough metal).

    Faces textured in SolidWorks (a ``.3dxml`` source, no ``color`` override)
    keep their image: they become primitives with a ``baseColorTexture`` and the
    part's finish (``pbr``, or the ``default`` preset when none is given) --
    see :mod:`sw2robot.exporter.textures`."""
    m = mesh if mesh is not None else _load_mesh_metres(src)
    textured = []
    if color is None and str(src).lower().endswith(".3dxml"):
        from . import textures as _textures
        patches = _textures.read_3dxml_textures(src)
        if patches:
            m, textured = _textures.split_textured(m, patches)
            for piece in textured:
                _baked(piece, transform)
    if m is not None:
        m = _apply_uniform_color(_baked(m, transform), color)
    if textured:
        finish = pbr or _pbr.resolve()
        return _pbr.glb_with_materials(m, finish["metallic"], finish["roughness"],
                                       name=finish.get("preset"), textured=textured)
    if pbr:
        return _pbr.glb_with_materials(m, pbr["metallic"], pbr["roughness"],
                                       name=pbr.get("preset"))
    return _pbr.mesh_to_glb(m)


def _obj_num(value, digits):
    """``value`` in fixed point with at most ``digits`` decimals, trailing
    zeros dropped and no ``-0`` (so equal geometry gives equal bytes)."""
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _obj_material_name(stem, rgba):
    """``<stem>_<RRGGBB>`` plus ``_a<alpha percent>`` when not opaque."""
    r, g, b, a = (int(c) for c in rgba)
    name = f"{stem}_{r:02X}{g:02X}{b:02X}"
    if a < 255:
        name += f"_a{round(a * 100 / 255)}"
    return name


def _mesh_to_obj_files(src, color=None, transform=None, mesh=None, pbr=None,
                       stem="mesh"):
    """``(obj_bytes, mtl_bytes)`` in metres: one MTL material per face colour.

    The OBJ starts with ``mtllib <stem>.mtl`` and lists its faces grouped by
    colour, one ``usemtl`` each; the MTL names every material
    ``<stem>_<RRGGBB>[_a<pct>]``, so two meshes never share a material name or
    an MTL file.  Each material writes ``Ka`` = ``Kd`` (sRGB, 0-1), ``Ks 0 0 0``
    / ``Ns 0`` (an appearance carries no usable specular term, see
    :mod:`sw2robot.exporter.pbr`), ``d`` = alpha and ``illum 1``.  A mesh with no
    colour gets the default visual grey.  Both files are UTF-8 with LF and the
    same geometry always gives the same bytes.

    trimesh's own OBJ export is not used: it writes vertex colours and no MTL,
    which most simulators ignore.  ``color`` / ``transform`` / ``mesh`` / ``pbr``
    are as in :func:`_mesh_to_dae_bytes` (``pbr`` is ignored)."""
    m = mesh if mesh is not None else _load_mesh_metres(src)
    m = _apply_uniform_color(_baked(m, transform), color)
    rgba = _face_rgba(m)
    if rgba is None or len(rgba) != len(m.faces):
        rgba = np.tile(np.array(_DEFAULT_VISUAL_RGBA, np.uint8),
                       (len(m.faces), 1))
    colours, inverse = np.unique(rgba, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)

    obj = [f"mtllib {stem}.mtl"]
    obj += ["v " + " ".join(_obj_num(float(x), 9) for x in v)
            for v in m.vertices]
    obj += ["vn " + " ".join(_obj_num(float(x), 6) for x in n)
            for n in m.vertex_normals]
    mtl = []
    names = set()
    for i, colour in enumerate(colours):
        name, n = _obj_material_name(stem, colour), 1
        while name in names:           # two alphas rounding to one percent
            n += 1
            name = f"{_obj_material_name(stem, colour)}_{n}"
        names.add(name)
        obj.append(f"usemtl {name}")
        for face in m.faces[inverse == i]:
            obj.append("f " + " ".join(f"{k + 1}//{k + 1}" for k in face))
        kd = " ".join(_obj_num(c / 255.0, 6) for c in colour[:3])
        mtl += [f"newmtl {name}", f"Ka {kd}", f"Kd {kd}", "Ks 0 0 0", "Ns 0",
                f"d {_obj_num(colour[3] / 255.0, 6)}", "illum 1", ""]
    return (("\n".join(obj) + "\n").encode("utf-8"),
            "\n".join(mtl).encode("utf-8"))


_CONVERT = {"dae": _mesh_to_dae_bytes, "stl": _mesh_to_stl_bytes,
            "glb": _mesh_to_glb_bytes, "obj": _mesh_to_obj_files}


def _convert_link_mesh(cache, parts, fmt, stem, check_cancel):
    """Put the placed parts into one file while keeping their mesh colours."""
    import trimesh

    scene = trimesh.Scene() if fmt == "glb" else None
    meshes = []
    for src, transform, color, pbr in parts:
        check_cancel()
        if scene is not None:
            data = cache.convert(src, fmt, color, transform, pbr=pbr)
            part_scene = trimesh.load_scene(io.BytesIO(data), file_type="glb")
            for node in part_scene.graph.nodes_geometry:
                matrix, geometry = part_scene.graph[node]
                scene.add_geometry(part_scene.geometry[geometry], transform=matrix)
        else:
            mesh = _baked(cache.copy(src), transform)
            if fmt != "stl":
                mesh = _apply_uniform_color(mesh, color)
                rgba = _face_rgba(mesh)
                mesh.visual.face_colors = rgba if rgba is not None else np.tile(
                    _DEFAULT_VISUAL_RGBA, (len(mesh.faces), 1))
            meshes.append(mesh)
    if scene is not None:
        return scene.export(file_type="glb")
    kwargs = {"stem": stem} if fmt == "obj" else {}
    return _CONVERT[fmt](None, mesh=trimesh.util.concatenate(meshes), **kwargs)


def _output_names(name, fmt):
    """The file names one converted mesh ``name`` occupies: an obj also
    takes ``<stem>.mtl`` beside it."""
    if fmt == "obj":
        return [name, name.rsplit(".", 1)[0] + ".mtl"]
    return [name]

# default: <visual> as colour COLLADA, <collision> as plain STL (the ROS split)
_CTX_FMT = (("visual", "dae"), ("collision", "stl"))
# a uniform GLB variant (both contexts) for native-mesh / three.js consumers
GLB_CTX_FMT = (("visual", "glb"), ("collision", "glb"))
# OBJ + MTL in both contexts: the coloured format MuJoCo, Drake, Isaac Sim's
# URDF importer and assimp-based viewers all read
OBJ_CTX_FMT = (("visual", "obj"), ("collision", "obj"))
#: turns a link frame's Z-up vertices to glTF's Y up (-90 deg about X):
#: (x, y, z) -> (x, z, -y), what a loader that turns glTF from Y up to Z up
#: undoes (see ``glb_up`` in :func:`build_ros_description`)
#: the ``glb_up`` choices
GLB_UP_AXES = ("z", "y")
GLB_Z_TO_Y_UP = np.array([[1.0, 0.0, 0.0, 0.0],
                          [0.0, 0.0, 1.0, 0.0],
                          [0.0, -1.0, 0.0, 0.0],
                          [0.0, 0.0, 0.0, 1.0]])
# Isaac Sim: PBR .glb visuals (consumed by scikit-robot urdf_to_usd; Isaac Sim 6.0
# own URDF importer drops glb materials), plain .stl collision
ISAAC_CTX_FMT = (("visual", "glb"), ("collision", "stl"))
#: how ``<mesh filename>`` is written: ``package`` (``package://<pkg>/...``,
#: ROS) or ``relative`` (``../<mesh_dir>/...`` from the URDF file, what Isaac
#: Sim's importer and most non-ROS loaders resolve without a package path)
URL_STYLES = ("package", "relative")


# bump when the converted-bytes / measurement cache layout changes (stale caches
# under a previous version are then ignored rather than mis-read)
# -- v2: glb visuals carry per-colour PBR materials instead of COLOR_0
# -- v3: faces textured in SolidWorks keep their image in the glb
# -- v4: a part with textured faces keeps its other faces' colours
# -- v5: a mesh with no colour gets the default grey in a dae, not black
# -- v6: obj entries are an .obj + .mtl pair keyed by the output stem
# -- v7: DAE assets declare the Z-up orientation of their link-frame vertices
_MESH_CACHE_VERSION = 7


# ----------------------------------------------------------- mesh cache + reuse
# The slow part of an export is per-source mesh work: trimesh's load (a 3DXML is
# a zipped XML the loader parses) plus the format conversion.  Two things speed
# it up, both here: (1) load each source ONCE and reuse it (a 'copy()' costs ~ms
# vs the ~100-200ms load -- the same source feeds the size measurement, the
# visual .dae and the collision .stl); (2) disk-cache the converted bytes + the
# geometry measurements keyed by source CONTENT, so a re-export (ros.zip then
# ros2.zip, or the same model again) skips trimesh entirely.
#
# NB the mesh path is deliberately SERIAL: trimesh's 3DXML loader and the
# COLLADA exporter are pure-Python (GIL-bound), so a thread pool over them only
# oversubscribes and runs ~2x SLOWER (measured).  CoACD is different (a
# compiled lib that releases the GIL) and IS parallelised (ros_collision).

class _MeshCache:
    """Per-export mesh cache: load each source's trimesh ONCE (the dominant
    cost), hand out cheap mutable copies for conversion, and disk-cache both the
    converted bytes and the geometry measurements (keyed by source CONTENT) under
    ``cache_dir`` so a re-export of an unchanged model needs no trimesh at all.
    Used serially within one export (the mesh path is GIL-bound, see above)."""

    def __init__(self, cache_dir):
        self._cache_dir = cache_dir
        self._meshes = {}          # abspath -> trimesh (in-memory, load-once)
        self._shas = {}            # abspath -> source content sha1 (read-once)

    def sha(self, src):
        """The source file's content sha1 (memoised) -- the disk-cache key, so an
        edited mesh invalidates its cache while a moved/renamed one still hits."""
        key = os.path.abspath(src)
        h = self._shas.get(key)
        if h is None:
            with open(src, "rb") as f:
                h = hashlib.sha1(f.read()).hexdigest()
            self._shas[key] = h
        return h

    def _ensure(self, src):
        key = os.path.abspath(src)
        m = self._meshes.get(key)
        if m is None:
            m = self._meshes[key] = shared_mesh_metres(src)[0]
        return m

    def copy(self, src):
        """An independent, mutable copy of the source mesh (each conversion bakes
        a different colour/transform, so they cannot share one object)."""
        return self._ensure(src).copy()

    def measure(self, src, scale=None):
        """``(size, centroid)`` -- ``size`` = bounding-box diagonal in metres,
        ``centroid`` a 3-vector -- of the source mesh times ``scale`` (a
        :func:`mesh_scale`), disk-cached by source content so a re-export's
        origin baking needs no trimesh load.  ``None`` if the mesh won't load."""
        import numpy as np
        scaled = "" if scale is None else hashlib.sha1(
            json.dumps([float(v) for v in scale]).encode()).hexdigest()[:12]
        path = os.path.join(
            self._cache_dir,
            f"{self.sha(src)}{'.' + scaled if scaled else ''}"
            f".measure{_MESH_CACHE_VERSION}.json")

        def read(p):
            data = read_whole(p)
            if data is None:
                return None
            d = json.loads(data.decode("utf-8"))
            return float(d[0]), np.asarray(d[1:4], float)

        made = []

        def write(tmp):
            m = self._ensure(src)
            if scale is not None:
                m = apply_mesh_scale(m.copy(), scale)
            made.append((float(np.linalg.norm(m.extents)),
                         np.asarray(m.centroid, float)))
            size, centroid = made[0]
            write_bytes(tmp, json.dumps([size, *centroid.tolist()])
                        .encode("utf-8"))

        try:
            make_whole(path, write)
        except OSError as e:
            if not made:
                return None
            # going on is right: the measurement is made, only keeping it
            # for the next export failed
            _log.warning(f"could not keep {path} in the mesh cache ({e!r})")
        except Exception:
            # the mesh won't load (trimesh raises many kinds): it is measured
            # as absent here, and its conversion reports the failure
            return None
        if made:
            return made[0]
        return read(path)

    def convert(self, src, fmt, color, transform, pbr=None, stem=None):
        """Converted mesh bytes (``_CONVERT[fmt]``), disk-cached by source content
        + conversion params so a re-export skips the trimesh re-conversion.

        ``obj`` returns ``(obj_bytes, mtl_bytes)``; its files name the MTL and
        the materials after ``stem`` (the output file stem), so ``stem`` is part
        of the cache key and both files are cached."""
        tkey = None if transform is None else tuple(
            round(float(x), 7) for x in transform.flatten())
        pkey = None if not pbr else [pbr["metallic"], pbr["roughness"],
                                     pbr.get("preset")]
        h = hashlib.sha1(self.sha(src).encode())
        h.update(json.dumps([fmt, color, tkey, pkey, _MESH_CACHE_VERSION]
                            + ([stem] if fmt == "obj" else []),
                            sort_keys=True).encode())
        base = os.path.join(self._cache_dir, h.hexdigest()[:16])
        exts = (".obj", ".mtl") if fmt == "obj" else (f".{fmt}",)

        def read():
            parts = [read_whole(base + ext) for ext in exts]
            if any(part is None for part in parts):
                return None
            return tuple(parts) if fmt == "obj" else parts[0]

        cached = read()
        if cached is not None:
            return cached
        made = []

        def converted():
            if not made:
                kwargs = {"stem": stem} if fmt == "obj" else {}
                made.append(_CONVERT[fmt](
                    src, color=color, transform=transform,
                    mesh=self.copy(src), pbr=pbr, **kwargs))
            return made[0]

        # each file is made once: a thread asking for the same conversion
        # waits for the first and reads its files
        try:
            for i, ext in enumerate(exts):
                make_whole(base + ext, lambda tmp, i=i: write_bytes(
                    tmp, converted()[i] if fmt == "obj" else converted()))
        except OSError as e:
            # going on is right: the conversion is made (below, when keeping
            # it failed before it ran), only keeping it for the next export
            # failed
            _log.warning(f"could not keep {base} in the mesh cache ({e!r})")
        if made:
            return made[0]
        cached = read()
        return cached if cached is not None else converted()


def _face_rgba(mesh):
    """Per-face uint8 RGBA of ``mesh`` (a copy), or ``None`` when it carries no
    colour.  A texture is baked to colours first and vertex colours are
    averaged per face."""
    import numpy as np
    from trimesh.visual import color as vcolor

    if getattr(mesh.visual, "kind", None) == "texture":
        mesh.visual = mesh.visual.to_color()
    kind = getattr(mesh.visual, "kind", None)
    if kind == "vertex":
        vertex_colors = np.asarray(mesh.visual.vertex_colors)
        if vertex_colors.ndim == 1:
            # a texture with no UV coordinates (a COLLADA material's one
            # diffuse colour) bakes to a single RGBA for the whole mesh
            return np.tile(vertex_colors.astype(np.uint8), (len(mesh.faces), 1))
        face_colors = vcolor.vertex_to_face_color(vertex_colors, mesh.faces)
    elif kind == "face":
        face_colors = mesh.visual.face_colors
    else:
        return None
    return np.array(face_colors, dtype=np.uint8)


def _collada_meshes(mesh):
    """Meshes to hand to trimesh's DAE writer, with texture colours baked into
    material-coloured geometry because COLLADA texture export is not supported."""
    import numpy as np

    face_colors = _face_rgba(mesh)                        # copy: clamped below
    if face_colors is None:
        # no colour at all (a plain STL): trimesh would write a material with
        # no diffuse, which COLLADA readers take as black -- use the same
        # default grey an STL <visual> gets instead
        mesh.visual.face_colors = np.tile(np.array(_DEFAULT_VISUAL_RGBA, np.uint8),
                                          (len(mesh.faces), 1))
        return [mesh]

    if len(face_colors) != len(mesh.faces):
        return [mesh]
    # A pure-black COLLADA material (diffuse 0,0,0) renders as a RED fallback in
    # RViz2/Ogre instead of black; lift near-black faces to a dark grey so black
    # CAD parts stay (almost) black rather than flashing red.  Alpha and any
    # genuinely coloured face are left untouched.
    if face_colors.shape[1] >= 3:
        black = (face_colors[:, :3] < 12).all(axis=1)
        face_colors[black, :3] = 12
    unique, inverse = np.unique(face_colors, axis=0, return_inverse=True)
    if len(unique) <= 1:
        mesh.visual.face_colors = np.tile(unique[0], (len(mesh.faces), 1))
        return [mesh]

    out = []
    for i, rgba in enumerate(unique):
        faces = np.nonzero(inverse == i)[0]
        part = mesh.submesh([faces], append=True, repair=False)
        part.visual.face_colors = np.tile(rgba, (len(part.faces), 1))
        part.units = mesh.units
        out.append(part)
    return out


def _rgba_attr(rgba):
    """uint8 ``[r,g,b,a]`` -> a URDF ``<color rgba>`` string of 0..1 floats."""
    vals = [max(0.0, min(1.0, float(c) / 255.0)) for c in rgba]
    return " ".join(f"{v:.4g}" for v in vals)


def _dae_sidecar_images(dae_path):
    """Relative sidecar image paths a COLLADA ``.dae`` references via
    ``<init_from>`` (textures), so a verbatim copy can ship them too.  Best
    effort: ``[]`` when the file does not parse as XML."""
    try:
        root = ET.parse(dae_path).getroot()
    except (OSError, ET.ParseError):
        # the .dae itself still ships verbatim; only the textures it names
        # cannot be listed, and a file that does not parse is the mesh's
        # own problem, seen when it is loaded
        return []
    out = []
    for el in root.iter():
        if not el.tag.endswith("init_from"):
            continue
        ref = (el.text or "").strip()
        if not ref:                              # COLLADA 1.5 nests <ref>
            child = next((c for c in el if c.tag.endswith("ref")), None)
            ref = (child.text or "").strip() if child is not None else ""
        ref = ref.replace("\\", "/")
        if ref.startswith("file://"):
            ref = ref[len("file://"):]
        # only relative sidecars next to the mesh; skip absolute (incl. Windows
        # drive), URL and parent-escaping refs
        if (ref and "://" not in ref and not ref.startswith("/")
                and not re.match(r"^[A-Za-z]:", ref) and ".." not in ref):
            out.append(ref)
    return out


@dataclasses.dataclass(frozen=True)
class _MeshLayout:
    """Where a package's meshes go: the package name, its mesh directory
    and the ``url_style`` the URDF names them with."""
    pkg: str
    mesh_rel: str
    url_style: str

    def url(self, name):
        """The URDF ``<mesh filename>`` of the mesh file ``name``."""
        return self.package_url(f"{self.mesh_rel}/{name}")

    def package_url(self, rel):
        """The URDF filename of the package file at ``rel`` (a path within
        the package), in the ``url_style``."""
        if self.url_style == "relative":
            return f"../{rel}"
        return f"package://{self.pkg}/{rel}"

    def arc(self, name):
        """The package archive name of the mesh file ``name``."""
        return f"{self.pkg}/{self.mesh_rel}/{name}"


class _MeshNames:
    """Hands out the package's mesh file names, each once.

    Remembers in ``used`` every name given out, with all the files its
    format writes (:func:`_output_names`), casefolded when ``casefold``
    (combined link meshes); the sidecar images of a verbatim ``.dae`` add
    their archive names there as they are."""

    def __init__(self, casefold):
        self.casefold = casefold
        self.used = set()

    def key(self, name):
        """``name`` as ``used`` holds it."""
        return name.casefold() if self.casefold else name

    def allocate(self, base, fmt):
        """``<base>.<fmt>``, or ``<base>_<i>.<fmt>`` with the first ``i`` from
        2 whose files are all free; the name is taken from then on."""
        name, i = f"{base}.{fmt}", 1
        while any(self.key(n) in self.used for n in _output_names(name, fmt)):
            i += 1
            name = f"{base}_{i}.{fmt}"
        self.used.update(self.key(n) for n in _output_names(name, fmt))
        return name
