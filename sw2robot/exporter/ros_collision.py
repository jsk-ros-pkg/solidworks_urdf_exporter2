"""Collision geometry of the exported packages.

Split out of :mod:`sw2robot.exporter.ros_export`, which still exports every
name here: CoACD, convex hull and primitive ``<collision>`` geometry, their
disk caches, the worker pool and cache warm-up of an export, and the
editor's collision preview (:func:`collision_preview_glbs`).
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import io
import json
import os
import re
import threading
import xml.etree.ElementTree as ET

import numpy as np
from skrobot.utils.convex_decomposition import (
    COACD_PRESETS,
    is_coacd_available,
)

from sw2robot._cached_file import make_once, replace_bytes
from sw2robot._text_io import open_lf

from ._coacd import convex_decomposition
from .collision import is_configured_collision
from .geometry import (
    fmt_urdf_num,
    fmt_urdf_vec,
    set_urdf_origin,
    urdf_origin_matrix,
)
from .ros_mesh import (
    mesh_scale,
    scaled_mesh_metres,
)
from .ros_progress import ExportCancelled, _report_progress
from .ros_source import _iter_sources, _own_pkg_names, _resolve_mesh

# ------------------------------------------------------------- worker pool
# CoACD is a compiled lib that releases the GIL, so unlike the serial mesh
# path (see the comment above ros_mesh._MeshCache) it IS parallelised.

def _pool_workers(n_items, max_workers=None):
    """Worker count for a CoACD pool over ``n_items``: ``cpu_count - 2`` (capped
    at 8, floored at 1), never more than the work available."""
    cap = max_workers or min(8, max(1, (os.cpu_count() or 2) - 2))
    return max(1, min(cap, n_items))


def _parallel_cancellable(func, items, should_cancel=None, max_workers=None):
    """Concurrent fan-out (thread pool) for GIL-releasing work (CoACD /
    primitive fitting).  ``func`` MUST NOT raise (catch + return a sentinel);
    results are not collected.

    Without ``should_cancel`` it simply runs every item and returns.  With one,
    it returns promptly -- raising :class:`ExportCancelled` within ~0.2 s once
    ``should_cancel`` turns true -- WITHOUT waiting for the tasks already
    running (they finish in the background, since a CoACD part can't be
    interrupted mid-run; its result is just cached), and drops the not-yet-
    started ones."""
    items = list(items)
    if not items:
        return
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    ex = ThreadPoolExecutor(max_workers=_pool_workers(len(items), max_workers))
    pending = {ex.submit(func, x) for x in items}
    try:
        while pending:
            if should_cancel and should_cancel():
                raise ExportCancelled()
            _done, pending = wait(pending, timeout=0.2,
                                  return_when=FIRST_COMPLETED)
    finally:
        # don't block on in-flight tasks when cancelling; drop unstarted ones
        ex.shutdown(wait=False, cancel_futures=True)


# ----------------------------------------------------- CoACD collision meshes
# Optionally replace each <collision>'s single (concave) mesh with a set of
# convex parts via CoACD (approximate convex decomposition).  Convex collision
# geometry is what physics engines (Gazebo/Bullet/MuJoCo) actually want; reusing
# the visual mesh works but is slow and can mis-collide on concave shapes.
#
# CoACD is an OPTIONAL dependency (the `coacd` extra) and decomposition is slow
# (tens of seconds per link), so this is opt-in and the result is cached on disk
# keyed by the source mesh content + parameters -- a re-export is then instant.
#
# The quality presets are skrobot's ``COACD_PRESETS``: measured on the
# feetech_hand parts, 'balanced' costs ~8-60 s per part and 'fine' several times
# that in exchange for a tighter fit.

# bump when the decomposition output format changes so stale caches are ignored
_COACD_CACHE_VERSION = 1


def _coacd_part_stls(src, quality, cache_dir, overrides=None, scale=None):
    """``[stl_bytes, ...]`` -- the source mesh ``src`` times ``scale`` (a
    :func:`mesh_scale`) decomposed into convex collision parts (each a
    watertight STL in metres) per the ``quality`` preset.

    ``overrides`` are explicit CoACD parameters (``threshold``,
    ``max_convex_hull``) on top of the preset -- a link's own settings from
    the joint config's ``collision:``.

    Cached under ``cache_dir/<key>/`` keyed by the source file content + params,
    so repeated exports of an unchanged mesh skip the slow CoACD run."""
    params = COACD_PRESETS[quality]
    overrides = dict(overrides or {})
    with open(src, "rb") as f:
        src_bytes = f.read()
    h = hashlib.sha1(src_bytes)
    keyed = [quality, params, _COACD_CACHE_VERSION]
    if overrides:
        keyed.append(overrides)
    if scale is not None:
        keyed.append({"scale": [float(v) for v in scale]})
    h.update(json.dumps(keyed, sort_keys=True).encode())
    key = h.hexdigest()[:16]
    part_dir = os.path.join(cache_dir, key)
    manifest = os.path.join(part_dir, "parts.json")

    def _read_cache():
        try:
            with open(manifest) as f:
                names = json.load(f)
            return [open(os.path.join(part_dir, n), "rb").read() for n in names]
        except (OSError, ValueError):
            return None         # missing/corrupt/partial -- needs a (re)build

    out = []

    def write(tmp):
        # each part is put in place whole; parts.json, the file that says the
        # parts are there, is put in place last
        parts = convex_decomposition(scaled_mesh_metres(src, scale), quality,
                                     **overrides)
        names = []
        for i, part in enumerate(parts):
            part.units = "meter"
            data = part.export(file_type="stl")
            name = f"part_{i}.stl"
            replace_bytes(os.path.join(part_dir, name), data)
            out.append(data)
            names.append(name)
        with open_lf(tmp) as f:
            json.dump(names, f)

    # one thread per key runs CoACD: when several links share ONE source mesh
    # (e.g. 5 instances of the same servo) the others wait and read its files
    make_once(manifest, write, fresh=lambda _p: _read_cache() is not None)
    return out if out else _read_cache()


def _hull_part_stls(src, scale=None):
    """``[stl_bytes]`` -- the source mesh ``src`` times ``scale`` (a
    :func:`mesh_scale`) reduced to a SINGLE watertight convex hull (one STL in
    metres). """
    hull = scaled_mesh_metres(src, scale).convex_hull
    hull.units = "meter"
    return [hull.export(file_type="stl")]


def _collision_part_stls(src, mode, quality, cache_dir, scale=None):
    """``[stl_bytes, ...]`` -- the convex collision part(s) for ``src`` per the
    selected ``mode``: ``"coacd"`` runs CoACD approximate convex decomposition
    (many parts, slow, disk-cached under ``cache_dir``); ``"hull"`` returns a
    single convex hull (fast, no optional dep).  The single-vs-many distinction
    is the only difference downstream consumers see."""
    if mode == "hull":
        return _hull_part_stls(src, scale)
    return _coacd_part_stls(src, quality, cache_dir, scale=scale)


# ------------------------------------------------ primitive collision shapes
# Optionally replace each <collision>'s mesh with a fitted URDF primitive
# (<box>/<cylinder>/<sphere>) instead of a mesh file -- the lightest collision
# geometry there is (native URDF primitives, no STL), for path planning where a
# coarse convex bound per link is enough.  The fitting lives UPSTREAM in
# scikit-robot (fit_primitive_to_mesh + primitive_params_to_origin); we only
# place the result.  scikit-robot is a core dependency, but a version predating
# the per-mesh primitive API still raises a clear error, like coacd.

# collision-mode string -> primitive_type for fit_primitive_to_mesh
# (None = auto-pick box/cylinder/sphere by voxel IoU)
_PRIMITIVE_MODES = {"primitive": None, "box": "box",
                    "cylinder": "cylinder", "sphere": "sphere"}


# every supported <collision> mode (single source of truth for the CLI + web)
COLLISION_MODES = ("copy", "hull", "coacd", *_PRIMITIVE_MODES)


# modes that produce a viewer preview / need generation (everything but 'copy')
PREVIEW_COLLISION_MODES = ("hull", "coacd", *_PRIMITIVE_MODES)


def skrobot_primitive_available():
    """True if scikit-robot exposes the per-mesh primitive-fitting API (the
    release that ships ``skrobot.utils.primitive_fitting``)."""
    import importlib.util
    try:
        return importlib.util.find_spec(
            "skrobot.utils.primitive_fitting") is not None
    except (ImportError, ValueError):
        return False


def _fit_collision_primitive(src, primitive_type, scale=None):
    """``(params, M)`` for the source mesh ``src`` times ``scale`` (a
    :func:`mesh_scale`) fitted to a URDF primitive:
    ``params`` is scikit-robot's primitive dict (type + dimensions) and ``M`` is
    the 4x4 primitive-origin transform in the mesh (source) frame.  ``oriented=
    None`` lets scikit-robot pick the tighter of an axis-aligned / oriented fit
    (and, when ``primitive_type`` is None, the best of box/cylinder/sphere) by
    voxel IoU."""
    from skrobot.coordinates.math import rpy2homogeneous
    from skrobot.utils import fit_primitive_to_mesh, primitive_params_to_origin
    mesh = scaled_mesh_metres(src, scale)
    params = fit_primitive_to_mesh(mesh, primitive_type=primitive_type,
                                   oriented=None)
    xyz, rpy = primitive_params_to_origin(params)
    M = rpy2homogeneous(*rpy)
    M[:3, 3] = xyz
    return params, M


def _primitive_geometry_el(params):
    """A URDF ``<geometry>`` element for a fitted primitive dict.  The shape's
    centre + rotation are carried by the ``<collision>``'s ``<origin>``, so the
    geometry here is axis-aligned at the origin."""
    geo = ET.Element("geometry")
    t = params["type"]
    if t == "box":
        ET.SubElement(geo, "box").set("size", fmt_urdf_vec(params["extents"]))
    elif t == "sphere":
        ET.SubElement(geo, "sphere").set("radius", fmt_urdf_num(params["radius"]))
    elif t in ("cylinder", "capsule"):
        cyl = ET.SubElement(geo, "cylinder")
        cyl.set("radius", fmt_urdf_num(params["radius"]))
        length = float(params["height"])
        if t == "capsule":            # URDF has no capsule; fold the caps in
            length += 2 * float(params["radius"])
        cyl.set("length", fmt_urdf_num(length))
    else:
        raise ValueError(f"unsupported primitive type: {t!r}")
    return geo


def _collision_preview_meshes(src, mode, quality, cache_dir, scale=None):
    """``[trimesh, ...]`` for a link's collision preview, in the frame of the
    source mesh times ``scale`` (a :func:`mesh_scale`):
    the convex STL part(s) for ``coacd``/``hull``, or the single fitted primitive
    mesh for a primitive mode."""
    import trimesh

    if mode in _PRIMITIVE_MODES:
        from skrobot.utils.primitive_fitting import create_primitive_mesh
        params, _M = _fit_collision_primitive(src, _PRIMITIVE_MODES[mode],
                                              scale)
        return [create_primitive_mesh(params)]
    return [trimesh.load(io.BytesIO(d), file_type="stl")
            for d in _collision_part_stls(src, mode, quality, cache_dir,
                                          scale)]


# a fixed high-contrast palette so adjacent convex parts read apart in the viewer.
# NO red/salmon: red is the self-collision highlight colour, so a red preview part
# (a single-part hull is always palette[0]) would read as a collision.
_COLLISION_PALETTE = (
    (55, 126, 184), (77, 175, 74), (152, 78, 163), (255, 127, 0),
    (210, 210, 40), (166, 86, 40), (247, 129, 191), (102, 194, 165),
    (141, 160, 203), (153, 153, 153),
)


def collision_preview_glbs(pkg_dir, robot_name, quality="balanced", progress=None,
                       urdf_path=None, should_cancel=None, on_start=None,
                       max_workers=None, mode="coacd", urdf_text=None):
    """Build a colour-coded convex-collision preview GLB per link under
    ``meshes/.coacd_cache/preview/`` (the convex part(s), each a distinct colour,
    the collision ``<origin>`` baked in so the GLB sits at the link frame).

    ``mode`` selects the geometry: ``"coacd"`` (default) runs CoACD approximate
    convex decomposition into many parts -- shares the on-disk part cache with
    the ROS export, so generating the preview also warms a later ``collision=
    'coacd'`` export; ``"hull"`` produces a single convex hull per link (fast,
    no optional dependency); ``"primitive"`` / ``"box"`` / ``"cylinder"`` /
    ``"sphere"`` fit a native URDF primitive per link (needs scikit-robot).

    Links are processed CONCURRENTLY in a thread pool -- CoACD releases the GIL,
    so this scales with cores (measured ~4x on a 12-core box).  ``max_workers``
    defaults to ``cpu_count - 2`` (capped at 8).

    ``on_start(link_name)`` (optional) is called when a link's decomposition
    begins -- with the pool, several links are in flight at once, so a watcher
    can track the set.  ``progress(done, total, link_name, rel_glb_or_None)`` is
    called when a link FINISHES (``done`` = links finished so far, ``rel_glb``
    the package-relative GLB path or None for links with no mesh).  Both may be
    called from worker threads; keep them quick + thread-safe.  Returns
    ``{link_name: rel_glb}`` for the links that produced one.

    ``should_cancel`` is an optional zero-arg predicate; once it returns true no
    further links are started (in-flight ones finish -- CoACD can't be
    interrupted mid-link).  Raises a clear error if CoACD is unavailable.

    ``urdf_text``, when given, is the URDF to preview instead of the file at
    ``urdf_path`` (a state the caller took, as ``build_ros_description``'s)."""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import numpy as np
    import trimesh

    if mode == "coacd":
        if quality not in COACD_PRESETS:
            raise ValueError(f"unsupported coacd_quality: {quality!r} "
                             f"(use one of {sorted(COACD_PRESETS)})")
        if not is_coacd_available():
            raise ValueError(
                "CoACD collision decomposition needs the optional 'coacd' "
                "package -- install it with: pip install coacd")
    elif mode in _PRIMITIVE_MODES:
        if not skrobot_primitive_available():
            raise ValueError(
                "primitive collision fitting needs scikit-robot with the "
                "per-mesh primitive API -- install/upgrade it with: pip install "
                "-U scikit-robot")
    elif mode != "hull":
        raise ValueError(f"unsupported collision mode: {mode!r} "
                         f"(use one of {PREVIEW_COLLISION_MODES})")
    cache_dir = os.path.join(pkg_dir, "meshes", ".coacd_cache")
    preview_dir = os.path.join(cache_dir, "preview")
    os.makedirs(preview_dir, exist_ok=True)
    own_pkgs = _own_pkg_names(pkg_dir)
    if urdf_text is not None:
        root = ET.fromstring(urdf_text)
    else:
        urdf_path = urdf_path or os.path.join(pkg_dir, "urdf", robot_name + ".urdf")
        root = ET.parse(urdf_path).getroot()
    links = root.findall("link")
    total = len(links)
    if max_workers is None:
        max_workers = max(1, min(8, (os.cpu_count() or 2) - 2))

    # resolve each link's collision mesh sources up front (cheap, no CoACD), so
    # the pool tasks are pure decomposition work
    mesh_links, plain_links = [], []
    for i, link in enumerate(links):
        name = link.get("name") or f"link{i}"
        blocks = []
        for block in link.findall("collision"):
            ms = list(block.iter("mesh"))
            if len(ms) != 1 or is_configured_collision(block):
                continue                   # `collision:` set it -- not ours
            _b, src, _e = _resolve_mesh(pkg_dir, ms[0].get("filename"),
                                        own_pkgs=own_pkgs)
            if src:
                blocks.append((src, mesh_scale(ms[0]),
                               urdf_origin_matrix(block.find("origin"))))
        (mesh_links if blocks else plain_links).append((name, blocks))

    out = {}
    lock = threading.Lock()
    state = {"done": 0}

    def _finish(name, rel):
        with lock:
            state["done"] += 1
            d = state["done"]
            if rel:
                out[name] = rel
        if progress:
            progress(d, total, name, rel)

    def _decompose(item):
        name, blocks = item
        if should_cancel and should_cancel():
            return name, None
        if on_start:
            on_start(name)
        scene = trimesh.Scene()
        part_i = 0
        for src, scale, mat in blocks:
            for part in _collision_preview_meshes(src, mode, quality, cache_dir,
                                                  scale):
                part.apply_transform(mat)
                rgb = _COLLISION_PALETTE[part_i % len(_COLLISION_PALETTE)]
                part.visual = trimesh.visual.ColorVisuals(
                    mesh=part,
                    face_colors=np.tile([*rgb, 255], (len(part.faces), 1)))
                scene.add_geometry(part)
                part_i += 1
        if not part_i:
            return name, None
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        replace_bytes(os.path.join(preview_dir, safe + ".glb"),
                      scene.export(file_type="glb"))
        return name, f"meshes/.coacd_cache/preview/{safe}.glb"

    # links without a convertible mesh just advance the counter
    for name, _blocks in plain_links:
        _finish(name, None)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_decompose, m): m for m in mesh_links}
        for fut in as_completed(futs):
            name, rel = fut.result()
            _finish(name, rel)
            if should_cancel and should_cancel():
                for f in futs:        # drop not-yet-started links (running ones
                    f.cancel()        # can't be killed; the pool waits for them)
                break
    return out


@dataclasses.dataclass(frozen=True)
class _CollisionSettings:
    """How ``<collision>`` geometry is made: the ``collision`` mode, the
    CoACD preset and the CoACD disk cache directory."""
    mode: str
    quality: str
    cache_dir: str


class _CollisionExpander:
    """Replaces each link's convertible ``<collision>`` mesh with what the
    collision mode makes of it: convex part STLs (``hull``, ``coacd``) or a
    fitted URDF primitive (``primitive``, ``box``, ...).

    Remembers the part names per (source, mode, quality, scale) in ``parts``
    and the fitted ``(params, M)`` per (source, mode, scale) in
    ``primitives``, so a source shared by several links is built once.
    Appends the part files to ``files`` and each failure to ``errors``."""

    def __init__(self, settings, pkg_dir, own_pkgs, bake, layout, names,
                 files, errors):
        self.settings = settings
        self.pkg_dir = pkg_dir
        self.own_pkgs = own_pkgs
        self.bake = bake
        self.layout = layout
        self.names = names
        self.files = files
        self.errors = errors
        self.parts = {}
        self.primitives = {}

    def expand(self, link):
        """Expand ``link``'s collisions in place as the mode asks."""
        if self.settings.mode in ("coacd", "hull"):
            self._expand_parts(link)
        elif self.settings.mode in _PRIMITIVE_MODES:
            self._expand_primitives(link)

    def _source(self, block):
        """``(mesh_el, base, src)`` of a ``<collision>`` to convert, or None:
        a configured collision, primitive, multi-mesh or external ref is
        left as it is, and a missing source is an error."""
        if is_configured_collision(block):
            return None
        meshes = list(block.iter("mesh"))
        if len(meshes) != 1:
            return None                    # primitive or multi-mesh -- leave it
        base, src, _ext = _resolve_mesh(self.pkg_dir, meshes[0].get("filename"),
                                        own_pkgs=self.own_pkgs)
        if base is None:
            return None                    # external ref -- leave as-is
        if src is None:
            self.errors.append(f"no source mesh for '{base}'")
            return None
        return meshes[0], base, src

    def _emit(self, base, src, scale):
        # build the convex collision part STL(s) for a source mesh times its
        # <mesh scale> per the selected `collision` mode; returns the emitted
        # mesh names (one per part -- a single hull, or N CoACD parts), or
        # None on error.
        s = self.settings
        key = (os.path.abspath(src), s.mode, s.quality, scale)
        if key in self.parts:
            return self.parts[key]
        try:
            blobs = _collision_part_stls(src, s.mode, s.quality,
                                         s.cache_dir, scale)
        except Exception as e:
            self.errors.append(f"{base}: {s.mode} collision failed ({e!r})")
            return None
        names = []
        for i, data in enumerate(blobs):
            # hull is one part per link, so name it for what it is; CoACD parts
            # keep their indexed names
            stem = f"{base}_collision_hull" if s.mode == "hull" \
                else f"{base}_collision_{i}"
            name = self.names.allocate(stem, "stl")
            self.files.append((self.layout.arc(name), data))
            names.append(name)
        self.parts[key] = names
        return names

    def _expand_parts(self, link):
        # replace each <collision> whose single mesh is a convertible source with
        # the convex collision part(s) (one block per part -- a single hull, or N
        # CoACD parts), preserving its <origin>.  Blocks we can't convert
        # (primitive geometry, external/missing mesh, multi-mesh) are left to the
        # normal per-mesh path, and so are the ones the joint config's
        # `collision:` set (they are already what the user asked for).
        for block in list(link.findall("collision")):
            found = self._source(block)
            if found is None:
                continue
            mesh, base, src = found
            names = self._emit(base, src, mesh_scale(mesh))
            if not names:
                continue
            m_bake = self.bake.get(id(mesh))
            idx = list(link).index(block)
            link.remove(block)
            # deep-copy the original block per part so <origin> + formatting carry
            for k, name in enumerate(names):
                nb = copy.deepcopy(block)
                if m_bake is not None:         # parts are in the source frame:
                    set_urdf_origin(nb, m_bake)  # carry the bake transform here
                part_mesh = next(nb.iter("mesh"))
                part_mesh.set("filename", self.layout.url(name))
                # the parts already carry the <mesh scale>
                part_mesh.attrib.pop("scale", None)
                link.insert(idx + k, nb)

    def _fit(self, base, src, scale):
        # fit (once per source+scale+mode) the primitive for `src` times its
        # <mesh scale>; (params, M) or None
        mode = self.settings.mode
        key = (os.path.abspath(src), mode, scale)
        if key in self.primitives:
            return self.primitives[key]
        try:
            res = _fit_collision_primitive(src, _PRIMITIVE_MODES[mode], scale)
        except Exception as e:
            self.errors.append(f"{base}: {mode} collision failed ({e!r})")
            return None
        self.primitives[key] = res
        return res

    def _expand_primitives(self, link):
        # replace each convertible <collision>'s mesh with a fitted URDF primitive
        # (<box>/<cylinder>/<sphere>), no mesh file: swap the <geometry> element
        # and set the block <origin> to the primitive pose in the link frame.
        # Blocks we can't fit (multi-mesh, external/missing, primitive already)
        # and the ones the joint config's `collision:` set are left untouched.
        for block in list(link.findall("collision")):
            found = self._source(block)
            if found is None:
                continue
            mesh, base, src = found
            res = self._fit(base, src, mesh_scale(mesh))
            if res is None:
                continue
            params, M = res
            # the primitive is fitted to the scaled mesh; place it in the link
            # frame via the bake transform (origins were zeroed) or, when origins
            # are kept, via the block's own <origin>
            m_bake = self.bake.get(id(mesh))
            base_M = m_bake if m_bake is not None \
                else urdf_origin_matrix(block.find("origin"))
            geo = block.find("geometry")
            new_geo = _primitive_geometry_el(params)
            if geo is not None:                # stdlib ElementTree: no .replace()
                gi = list(block).index(geo)
                block.remove(geo)
                block.insert(gi, new_geo)
            else:
                block.append(new_geo)
            set_urdf_origin(block, np.asarray(base_M, float) @ M)


class _WarmCounter:
    """Counts the collision sources warmed by the pool's threads, under a
    lock, and reports each to ``progress`` as ``done`` of ``total``."""

    def __init__(self, progress, total):
        self.progress = progress
        self.total = total
        self.lock = threading.Lock()
        self.done = 0

    def tick(self, item):
        with self.lock:
            self.done += 1
            done = self.done
        _report_progress(self.progress, "collision", done, self.total,
                         os.path.basename(item[0]))


def _warm_coacd(settings, counter, should_cancel, item):
    """Run CoACD on one ``(src, scale)`` to fill its disk cache."""
    if should_cancel and should_cancel():
        return                      # drain the pool fast once cancelled
    src, scale = item
    try:
        _coacd_part_stls(src, settings.quality, settings.cache_dir,
                         scale=scale)
    except Exception:
        pass                        # the real error resurfaces in _CollisionExpander._emit
    counter.tick(item)


def _warm_primitive(settings, primitives, counter, should_cancel, item):
    """Fit the primitive of one ``(src, scale)`` into ``primitives`` (changed
    in place)."""
    if should_cancel and should_cancel():
        return                      # drain the pool fast once cancelled
    src, scale = item
    key = (os.path.abspath(src), settings.mode, scale)
    if key not in primitives:
        try:
            primitives[key] = _fit_collision_primitive(
                src, _PRIMITIVE_MODES[settings.mode], scale)
        except Exception:
            pass                # the real error resurfaces in expansion
    counter.tick(item)


def _warm_collision_sources(root, pkg_dir, own_pkgs, settings, primitives,
                            progress, should_cancel):
    """Do the slow per-source collision work for every unique collision
    source in parallel, so the serial expansion is all cache hits: CoACD
    fills its disk cache, primitive fits go into ``primitives`` (changed in
    place).  'hull' is fast and not disk-cached: nothing to warm."""
    if settings.mode == "coacd":
        # CoACD is the heaviest per-mesh op (and releases the GIL)
        worker = _warm_coacd
    elif settings.mode in _PRIMITIVE_MODES:
        # primitive fitting voxelises the mesh (auto mode scores several
        # candidates by IoU) -- a few hundred ms per unique source
        worker = functools.partial(_warm_primitive, primitives=primitives)
    else:
        return
    srcs = list(set(
        _iter_sources(root, pkg_dir, own_pkgs, ("collision",),
                      skip_configured=True, scaled=True)))
    _report_progress(progress, "collision", 0, len(srcs))
    counter = _WarmCounter(progress, len(srcs))
    _parallel_cancellable(
        lambda item: worker(settings, counter=counter,
                            should_cancel=should_cancel, item=item),
        srcs, should_cancel)
