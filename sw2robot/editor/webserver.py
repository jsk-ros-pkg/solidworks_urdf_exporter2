"""Serve sw2robot.exporter module packages to the urdf-loaders web viewer.

    uv run python -m sw2robot.editor.webserver [package_dir] [--root output] [--port N]

Prototype of the sw2robot.editor web View: a static gkjohnson/urdf-loaders page
(``sw2robot/editor/web/``) + this tiny stdlib server.

Routes
    /                     the viewer page (sw2robot/editor/web/index.html)
    /api/info             current module: {"name", "urdf"}
    /api/list             packages under --root: [{"name", "path"}, ...]
    /api/open?path=P      switch the served package (package dir, a dir with
                          urdf/*.urdf, or a .urdf file path) -> /api/info JSON
    /pkg/<rel>            files from the CURRENT package dir
    /pkg/<rel>.3dxml?glb=1  the mesh converted to GLB (three.js cannot read
                          3DXML), cached next to the source as <rel>.3dxml.glb

Single-user LOCAL tool by design: /api/open accepts arbitrary local paths on
purpose (that's the file picker), so never expose this server beyond
localhost.  No third-party server deps; mesh conversion reuses trimesh which
sw2robot.exporter already requires.
"""
import argparse
import contextlib
import copy
import hashlib
import http.server
import importlib
import json
import math
import os
import posixpath
import re
import socket
import socketserver
import sys
import tempfile
import threading
import time
import urllib.parse

from sw2robot._text_io import open_lf
from sw2robot.exporter.instance_tree import find_subgraph, instanced_file
from sw2robot.exporter.jointcfg import ConfigError
from sw2robot.exporter.names import (
    config_link_index,
    config_link_keys,
    config_link_numbers,
    joint_ids_by_child,
    package_names,
    rename_inverse,
    served_link_index,
    served_urdf_path,
)

from . import vendor_fetch

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(HERE)
PROJECT_ROOT = os.path.dirname(PACKAGE_ROOT)
WEB_DIR = os.path.join(HERE, "web")

DEFAULT_PORT = 8090

# The port the running server bound (set in serve()).  The self-update relaunch
# reads this (sw2robot.editor.update._current_bound_port) to reclaim the SAME
# port, so the page that reloads after an update reconnects at the same URL.
BOUND_PORT = None


def _app_data_dir():
    """Writable base for runtime side-files (the default package root, the
    client report).  A PyInstaller-frozen exe's PROJECT_ROOT
    lives INSIDE the read-only bundle, so fall back to a stable Windows temp
    dir there; a source checkout keeps using the repo root, so the dev workflow
    is unchanged."""
    if getattr(sys, "frozen", False):
        d = os.path.join(tempfile.gettempdir(), "sw2robot")
        os.makedirs(d, exist_ok=True)
        return d
    return PROJECT_ROOT


# repo root in a checkout; %TEMP%\sw2robot in a frozen .exe
_DATA_DIR = _app_data_dir()

_VARIANT_PREVIEW_CACHE = {}
_VARIANT_PREVIEW_CACHE_LOCK = threading.Lock()
_VARIANT_PREVIEW_CACHE_MAX = 8
# (pkg_dir, served path) -> (a variant preview URDF rendered in memory, its
# emitted mass-only link names)
_VARIANT_PREVIEW_URDF = {}

# Modules the request handlers import lazily, imported once by serve()
# before the socket is bound.  Each request runs on its own thread, and
# the page's first calls arrive together: two threads that first import a
# package through two different submodules (one handler's
# ``skrobot.utils.convex_decomposition``, another's ``skrobot.utils.inertia``
# by way of urdf_writer) each take their submodule's import lock and then
# need the other's, because the package ``__init__`` imports both.  Python
# breaks that with ``_DeadlockError`` and the request answers 500.  With
# the packages imported up front, a handler's import is a dictionary
# lookup.  skrobot.planner (about a second to import) is left out: only
# the collision fit reaches it, through one submodule, so no second entry
# point races it.
_PRELOAD_MODULES = (
    "skrobot.coordinates",
    "skrobot.models",
    "skrobot.urdf",
    "skrobot.urdf.ros_config",     # a package skrobot.urdf does not import
    "skrobot.utils",
    "sw2robot.editor.autoinit",
    "sw2robot.editor.package_uri",
    "sw2robot.editor.update",
    "sw2robot.exporter.collision",
    "sw2robot.exporter.collision_fit",
    "sw2robot.exporter.export",
    "sw2robot.exporter.geometry",
    "sw2robot.exporter.jointcfg",
    "sw2robot.exporter.jointsdoc",
    "sw2robot.exporter.limb_mirror",
    "sw2robot.exporter.mjcf_export",
    "sw2robot.exporter.model",
    "sw2robot.exporter.pipeline",
    "sw2robot.exporter.ros_export",
    "sw2robot.exporter.snapshots",
    "sw2robot.exporter.state",
    "sw2robot.exporter.swcom",
    "sw2robot.exporter.validate",
    "sw2robot.exporter.variant",
)


def _preload_modules():
    """Import :data:`_PRELOAD_MODULES` on the calling thread.

    :func:`serve` calls this before it binds the socket, so no request
    thread is the first to import one of them.
    """
    for name in _PRELOAD_MODULES:
        importlib.import_module(name)


def _default_root():
    """Default package root when the user gives no ``--root``: a double-clicked
    GUI exe has no useful CWD, so write under the Windows temp data dir; in a
    source checkout keep the historical ``output`` (relative to the CWD)."""
    if getattr(sys, "frozen", False):
        d = os.path.join(_DATA_DIR, "output")
        os.makedirs(d, exist_ok=True)
        return d
    return "output"

_CTYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript",
    ".css": "text/css",
    ".urdf": "application/xml",
    ".xml": "application/xml",
    ".json": "application/json",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".stl": "model/stl",
    ".dae": "model/vnd.collada+xml",
    ".3dxml": "application/octet-stream",
    ".yaml": "text/plain; charset=utf-8",
}


def _to_single_mesh(mesh):
    import trimesh
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.to_mesh() if hasattr(mesh, "to_mesh") \
            else mesh.dump(concatenate=True)
    return mesh


def _convert_3dxml_to_glb(src):
    """3DXML (SolidWorks, mm) -> GLB (metres), cached as ``<src>.glb``."""
    cache = src + ".glb"
    if os.path.exists(cache) \
            and os.path.getmtime(cache) >= os.path.getmtime(src):
        return cache
    print(f"[sw2robot.web] converting {os.path.basename(src)} -> glb ...")
    import trimesh
    mesh = _to_single_mesh(trimesh.load(src))
    mesh.apply_scale(0.001)
    mesh.units = "meter"
    tmp = cache + ".part.glb"
    mesh.export(tmp, file_type="glb")
    os.replace(tmp, cache)
    return cache


def _preconvert_meshes(pkg_dir):
    """Convert every .3dxml in the package to its GLB cache in a background
    thread, so the page never waits per-mesh on first view."""
    def run():
        n = 0
        for dirpath, _dirs, files in os.walk(pkg_dir):
            for f in files:
                if f.lower().endswith(".3dxml"):
                    try:
                        src = os.path.join(dirpath, f)
                        if not os.path.exists(src + ".glb") \
                                or os.path.getmtime(src + ".glb") \
                                < os.path.getmtime(src):
                            _convert_3dxml_to_glb(src)
                            n += 1
                    except Exception as e:
                        print(f"[sw2robot.web] preconvert {f}: {e!r}")
        if n:
            print(f"[sw2robot.web] preconverted {n} meshes to glb")
    threading.Thread(target=run, daemon=True).start()


def _graph_origin(pkg_dir):
    """``(source CAD file, configuration)`` this package was extracted from.

    The file is None unless it is still reachable -- that is what a re-extract
    would re-open, so an unreachable one must not offer the choice.  The
    configuration is None on packages from before it was recorded; re-extracting
    those falls back to the file's saved-active one, as they were built."""
    try:
        with open(os.path.join(pkg_dir or "", "graph.json"),
                  encoding="utf-8") as f:
            g = json.load(f)
        src, cfg = g.get("source_assembly"), g.get("configuration")
    except (OSError, ValueError, TypeError):
        return None, None
    return (src if src and os.path.isfile(src) else None), cfg


# the sidecar mesh.py writes next to the meshes, recording which
# (part file, configuration) produced each one
_MESH_MANIFEST = "cache_manifest.json"


def _clear_mesh_cache(pkg_dir):
    """Invalidate the package's mesh cache; return (meshes invalidated, bytes).

    It does NOT delete the meshes -- it deletes only
    ``meshes/cache_manifest.json``, the record of which (part, configuration)
    each mesh came from.  Without a record a mesh is of unknown configuration,
    which ``mesh._cache_holds_config`` refuses to reuse, so the next extract
    re-exports every one of them from SolidWorks -- the whole point of the
    button -- while the existing meshes stay on disk.

    That difference matters: the re-extract can fail (SolidWorks busy, the
    assembly's references unresolvable), and deleting first would leave the
    user with a package that renders nothing and no way back.  This way a
    failed re-extract costs time, not data.

    graph.json (the extraction result) and <name>.joints.yaml (the user's joint
    edits) are not cache and are never touched."""
    meshes = os.path.join(pkg_dir, "meshes")
    if not os.path.isdir(meshes):
        return 0, 0
    n = size = 0
    for f in os.listdir(meshes):
        p = os.path.join(meshes, f)
        if os.path.isfile(p) and f != _MESH_MANIFEST:
            try:
                size += os.path.getsize(p)
                n += 1
            except OSError:
                pass
    manifest = os.path.join(meshes, _MESH_MANIFEST)
    try:
        os.remove(manifest)
    except FileNotFoundError:
        pass                      # already invalid; the re-extract redoes them
    except OSError as e:
        print(f"[sw2robot.web] could not invalidate the mesh cache: {e!r}")
        return 0, 0
    return n, size


def _cad_robot_name(pkg_dir):
    """The robot a CAD package builds: graph.json's ``robot_name``.

    ``build`` writes that robot to ``urdf/<robot_name>.urdf`` and a variant
    of it to ``urdf/<robot_name>_<variant>.urdf``; the editor reads its
    joint config from ``<robot_name>.joints.yaml``.

    Parameters
    ----------
    pkg_dir : str
        A package directory holding graph.json.

    Returns
    -------
    str
        The robot name.

    Raises
    ------
    ValueError
        When graph.json cannot be read or names no robot.
    """
    gj = os.path.join(pkg_dir, "graph.json")
    try:
        with open(gj, encoding="utf-8") as f:
            name = json.load(f).get("robot_name")
    except (OSError, ValueError, AttributeError) as e:
        raise ValueError(f"cannot read the robot name from {gj}: {e}") from e
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{gj} names no robot (robot_name: {name!r})")
    return name


def _resolve_package(path):
    """Accept a package dir, a dir containing urdf/, or a .urdf path; return
    ``(pkg_dir, urdf_rel)`` or raise ValueError.

    A CAD package (one with graph.json) is the robot graph.json names:
    ``urdf/<robot_name>.urdf``, whichever other URDFs (build variants)
    ``urdf/`` holds, and whether or not that one has been built yet (see
    :func:`_build_missing_base_urdf`).  Any other directory opens its
    alphabetically first URDF."""
    path = os.path.abspath(os.path.expanduser(str(path).strip().strip('"')))
    if os.path.isfile(path) and path.lower().endswith(".urdf"):
        urdf_dir = os.path.dirname(path)
        pkg = os.path.dirname(urdf_dir) \
            if os.path.basename(urdf_dir).lower() == "urdf" else urdf_dir
        return pkg, os.path.relpath(path, pkg).replace("\\", "/")
    if os.path.isdir(path):
        for sub in ("urdf", "."):
            d = os.path.normpath(os.path.join(path, sub))
            if os.path.isdir(d):
                # skip dotfiles -- e.g. the hidden .<name>.live.urdf overlay copy
                urdfs = sorted(f for f in os.listdir(d)
                               if f.lower().endswith(".urdf")
                               and not f.startswith("."))
                if urdfs:
                    if _cad_mode(path):
                        return path, posixpath.join(
                            "urdf", _cad_robot_name(path) + ".urdf")
                    rel = os.path.relpath(os.path.join(d, urdfs[0]), path)
                    return path, rel.replace("\\", "/")
        raise ValueError(f"no *.urdf under {path}")
    raise ValueError(f"not a package dir or .urdf file: {path}")


def _build_missing_base_urdf(pkg_dir, urdf_rel):
    """Build a CAD package's robot URDF when only its variants were built.

    The editor shows ``urdf_rel`` and rebuilds it on every edit, so a
    package where ``build --variant`` wrote only ``<robot>_<variant>.urdf``
    gets its robot built from its joint config before it is opened.

    Parameters
    ----------
    pkg_dir, urdf_rel : str
        :func:`_resolve_package`'s result.

    Returns
    -------
    bool
        True when the URDF was built, False when there was nothing to do
        (it exists, or the package has no CAD graph to build from).

    Raises
    ------
    ValueError
        When the build fails or does not write ``urdf_rel``.
    """
    full = os.path.join(pkg_dir, *urdf_rel.split("/"))
    if os.path.isfile(full) or not _cad_mode(pkg_dir):
        return False
    from sw2robot.exporter.export import build

    stem = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, stem + ".joints.yaml")
    config = yml if os.path.exists(yml) else None
    print(f"[sw2robot.web] {urdf_rel} has not been built; building it from "
          f"graph.json{' and ' + yml if config else ''}")
    try:
        build(pkg_dir, config_path=config, check_geometry=False)
    except Exception as e:
        raise ValueError(f"could not build {full}: {e}") from e
    if not os.path.isfile(full):
        raise ValueError(f"the build of {pkg_dir} did not write {full}")
    return True


def _dir_is_package(path):
    """True when :func:`_resolve_package` would open ``path``: a ``*.urdf``
    sits DIRECTLY in ``path/urdf/`` or in ``path`` itself.  A bare ``urdf/``
    subdirectory is not enough -- CAD folders often carry an unrelated
    ``urdf/`` tree (e.g. an old export one level deeper), and flagging them
    as packages makes the file browser open them instead of navigating."""
    for sub in ("urdf", "."):
        d = os.path.normpath(os.path.join(path, sub))
        try:
            names = os.listdir(d)
        except OSError:
            continue
        if any(n.lower().endswith(".urdf") and not n.startswith(".")
               for n in names):
            return True
    return False


# --- URDF-input editing mode -------------------------------------------------
# A package WITHOUT a graph.json is a plain URDF the user opened directly: there
# is no CAD graph to rebuild from, so edits cannot go through joints.yaml +
# build().  Instead we hold the core overlay (RobotCompilerState: per-joint and
# per-link edits) in memory and route every edit through the SAME core setters
# the headless CLI uses.  The URDF URL is served as build_urdf(state), so the
# on-disk .urdf stays the pristine base: the declarative overlay re-applies
# cleanly on every request and survives a restart via the .sw2robot.json sidecar.
# ``rev`` bumps on every edit so on-disk readers (collision / auto-limits) can
# cache against a stable (path, mtime) -- the live URDF is only rewritten when
# ``rev`` actually changed (see _um_live_urdf).
# undo/redo in URDF mode snapshot the overlay (edits + link_edits) as JSON, since
# there is no joints.yaml to snapshot (the CAD path's history mechanism).
_um = {"state": None, "rev": 0, "live_rev": -1, "undo": [], "redo": []}


def _um_close():
    """Drop the in-memory overlay (state + undo/redo + caches) when switching or
    closing a package.  The hidden .live.urdf copy is intentionally NOT deleted:
    a background collision / auto-limit worker may still be reading it, and the
    file is hidden + gitignored and overwritten on the package's next use."""
    _um.update(state=None, rev=0, live_rev=-1, undo=[], redo=[])


def _cad_mode(pkg_dir):
    """True when the package has a CAD graph (the joints.yaml + build() path);
    False for a plain URDF opened directly (the overlay path)."""
    return bool(pkg_dir) and os.path.exists(os.path.join(pkg_dir, "graph.json"))


# joints.yaml `sw2urdf_config:` values, and the two YAML spellings that arrive
# as booleans (a bare `off:` parses to False) -- kept in step with
# exporter.model.build_model, which does the same mapping.
SW2URDF_MODES = ("auto", "off", "require", "sw2urdf_compat")
_SW2URDF_BOOL = {"false": "off", "true": "auto"}


def _sw2urdf_status(pkg_dir, urdf_rel):
    """What the SW2URDF control needs: is the add-in's configuration embedded
    in this package, and which mode is selected.

    ``payload`` is True only when the CAD graph carries the add-in's own
    serialized configuration -- the sole thing ``sw2urdf_compat`` can copy the
    authored axis signs and mass properties from, and the reason the UI greys
    the control out for every other package rather than offering a mode whose
    rebuild would fail.  ``marker`` is set for an assembly that was configured
    with the add-in even when the payload could not be captured, so the UI can
    say "configured, but re-extract to migrate it" instead of staying silent.
    """
    out = {"payload": False, "marker": None, "mode": "auto"}
    if not pkg_dir or not urdf_rel:
        return out
    gj = os.path.join(pkg_dir, "graph.json")
    if os.path.exists(gj):
        from sw2robot.exporter.state import GraphState
        try:
            gs = GraphState.load(gj)
        except Exception:
            gs = None
        if gs is not None:
            out["marker"] = str(
                getattr(gs, "sw2urdf_marker", "") or "").strip() or None
            out["payload"] = bool(str(
                getattr(gs, "sw2urdf_config_xml", "") or "").strip())
    name = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, name + ".joints.yaml")
    if os.path.exists(yml):
        from sw2robot.exporter import jointcfg as _jointcfg
        try:
            cfg = _jointcfg.loads(open(yml, encoding="utf-8").read()) or {}
        except Exception:
            cfg = {}
        raw = cfg.get("sw2urdf_config") if isinstance(cfg, dict) else None
        if raw is not None:
            mode = str(raw).strip().lower()
            mode = _SW2URDF_BOOL.get(mode, mode)
            if mode in SW2URDF_MODES:
                out["mode"] = mode
    return out


def _um_load(pkg_dir, urdf_rel):
    """(Re)build the URDF-mode overlay state for the freshly-opened package and
    merge any saved sidecar edits.  Returns the state."""
    from . import core
    state = core.load_module(os.path.join(pkg_dir, urdf_rel), package_dir=pkg_dir)
    core.load_edits(state)            # restore a prior session's edits, if any
    _um["state"] = state
    _um["rev"], _um["live_rev"] = 0, -1
    _um["undo"], _um["redo"] = [], []
    return state


def _um_overlay_json(state):
    """A compact snapshot of just the editable overlay (for undo/redo)."""
    return state.model_dump_json(include={"edits", "link_edits"})


def _um_restore(snap):
    """Replace the live overlay with a snapshot's edits/link_edits."""
    from .state import JointEdit, LinkEdit
    data = json.loads(snap)
    st = _um["state"]
    st.edits = {k: JointEdit(**v) for k, v in (data.get("edits") or {}).items()}
    st.link_edits = {k: LinkEdit(**v)
                     for k, v in (data.get("link_edits") or {}).items()}
    _um_save(st)


def _um_save(state):
    from . import core
    _um["rev"] += 1                   # invalidate the live URDF / disk caches
    try:
        core.save_state(state)
    except OSError:
        pass                          # persistence is best-effort


def _um_live_urdf(pkg_dir, urdf_rel):
    """``(abs_path, rel)`` of a hidden, overlay-applied copy of the URDF kept in
    sync with the in-memory edits -- for on-disk readers that take a URDF path
    (the self-collision build, the auto-limit subprocess).  In CAD mode (or with
    no overlay) returns the package URDF itself.  Regenerated only when edits
    changed, so a caller's ``(path, mtime)`` cache key stays stable across polls;
    sits next to the base so the relative ``../meshes`` references still resolve."""
    if _cad_mode(pkg_dir) or _um["state"] is None:
        return os.path.join(pkg_dir, *urdf_rel.split("/")), urdf_rel
    from . import core
    d, base = posixpath.dirname(urdf_rel), posixpath.basename(urdf_rel)
    stem = base[:-len(".urdf")] if base.lower().endswith(".urdf") else base
    live_rel = posixpath.join(d, f".{stem}.live.urdf") if d else f".{stem}.live.urdf"
    live_path = os.path.join(pkg_dir, *live_rel.split("/"))
    if _um["live_rev"] != _um["rev"] or not os.path.exists(live_path):
        # atomic replace: an async reader (collision / auto-limits) holding this
        # path must never see a truncated file mid-rewrite.  The temp also starts
        # with '.' so a concurrent _resolve_package never picks it as the URDF.
        data = core.build_urdf(_um["state"], sanitize=False,
                               fold_mass_only=False)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(live_path) or ".",
                                   prefix=".live", suffix=".urdf")
        try:
            with open_lf(fd) as f:
                f.write(data)
            os.replace(tmp, live_path)
            _um["live_rev"] = _um["rev"]
        except OSError:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            # tolerate a transient failure (e.g. a Windows lock from a reader)
            # ONLY when a previous valid live copy remains -- it is at worst one
            # revision stale and refreshes on the next call; with no copy at all
            # there is nothing usable to hand out, so signal the failure
            if not os.path.exists(live_path):
                raise
    return live_path, live_rel


@contextlib.contextmanager
def _um_materialized(pkg_dir, urdf_rel):
    """Temporarily write the overlay-applied URDF to disk so on-disk readers (the
    ROS exporter) see URDF-mode edits, then restore the pristine base.  The
    served URDF is normally computed on the fly (disk stays pristine); export is
    the one path that reads the file directly.  A no-op in CAD mode."""
    if _cad_mode(pkg_dir) or _um["state"] is None:
        yield
        return
    from . import core
    served = os.path.join(pkg_dir, urdf_rel)
    # build the edited URDF BEFORE truncating `served` -- build_urdf reads the
    # pristine base from that same path, so opening it "w" first would empty it
    edited = core.build_urdf(_um["state"], sanitize=False)
    try:
        with open(served, encoding="utf-8") as f:
            pristine = f.read()
    except OSError:
        pristine = None
    try:
        with open_lf(served) as f:
            f.write(edited)
        yield
    finally:
        if pristine is not None:
            with open_lf(served) as f:
                f.write(pristine)


def _um_joint_by_child(state, child):
    """Map a child-link name (what the limits/types/mimic UI sends) to its joint
    name (what the overlay is keyed by); None if no joint has that child."""
    return next((j["name"] for j in state.joints if j["child_link"] == child), None)


def _rewrite_package_urls(urdf_text, urdf_rel, pkg_dir):
    """Rewrite mesh ``package://<pkg>/<rest>`` URIs so the viewer can fetch them
    from the package root (served at ``/pkg/``).  urdf-loaders resolves a mesh
    path RELATIVE to the URDF's own URL, so emit ``<../ per dir>rest`` -- e.g. a
    URDF served at ``/pkg/urdf/x.urdf`` gets ``../<rest>`` so the browser
    normalizes ``/pkg/urdf/../<rest>`` -> ``/pkg/<rest>`` (the package root).
    Layout-independent (depth derived from ``urdf_rel``).  Applied ONLY to the
    URDF served to the viewer; the on-disk file (and the ROS export) keep their
    original ``package://`` references.

    Existing files in the opened package keep the historical relative ``/pkg/``
    route.  A ref not found there falls back to a sourced ROS package and uses
    ``/ros-pkg/<name>/``.  Unresolved refs stay untouched."""
    from .package_uri import resolve_package_uri, split_package_uri

    depth = len([s for s in posixpath.dirname(urdf_rel).split("/") if s])
    prefix = "../" * depth
    root = os.path.normpath(pkg_dir)

    def repl(m):
        quote, uri = m.group(1), m.group(2)
        parts = split_package_uri(uri)
        if parts is None:
            return m.group(0)
        package, rest = parts
        local = os.path.normpath(os.path.join(root, *rest.split("/")))
        try:
            inside = os.path.commonpath([root, local]) == root
        except ValueError:
            inside = False
        if inside and os.path.isfile(local):     # a mesh ref -> file, not a dir
            return f"filename={quote}{prefix}{rest}{quote}"
        if resolve_package_uri(uri, pkg_dir):
            package = urllib.parse.quote(package, safe="")
            rest = urllib.parse.quote(rest, safe="/")
            return f"filename={quote}/ros-pkg/{package}/{rest}{quote}"
        return m.group(0)                  # not in this package -- leave as-is
    return re.sub(r"filename=([\"'])(package://[^\"']+)\1", repl, urdf_text)


def _um_colors(state):
    """``{link -> '#RRGGBB'}`` from the overlay -- the ROS exporter uses this to
    repaint converted meshes (URDF mode has no joints.yaml ``colors:`` block)."""
    return {ln: le.color for ln, le in state.link_edits.items() if le.color}


def _um_components(state, pkg_dir=None, urdf_rel=None):
    """The /api/components payload for URDF mode: links straight from the parsed
    URDF, colours from the overlay (no CAD material/density concept here).

    Masses come from the overlay-applied *live* URDF (not the pristine file on
    disk), so an inertial edit made here shows up in the same request that
    stores it -- and the total the editor sums is the mass the export carries.
    """
    # the live copy is regenerated only when the overlay changed, so this is a
    # cheap read on the common no-edit refresh
    urdf_masses = {}
    mesh_bytes, mesh_missing = {}, []
    if pkg_dir and urdf_rel:
        try:
            _, live_rel = _um_live_urdf(pkg_dir, urdf_rel)
            urdf_masses = _urdf_link_masses(pkg_dir, live_rel)
            mesh_bytes, mesh_missing = _urdf_link_mesh_bytes(pkg_dir, live_rel)
        except OSError:
            pass          # no usable live copy -> report no masses, not stale ones
    links, colors, mass_only = {}, {}, []
    for ln in state.links:
        name = ln["name"]
        le = state.link_edits.get(name)
        col = le.color if le else None
        links[name] = {"material": None, "density": None, "name": name,
                       "override": None, "color": col,
                       "current_mass": urdf_masses.get(name)}
        if col:
            colors[name] = col
        if le and le.mass_only:
            mass_only.append(name)
    return {"links": links, "excluded": [], "colors": colors,
            "mass_only": mass_only, "urdf_masses": urdf_masses,
            "urdf_mesh_bytes": mesh_bytes, "urdf_mesh_missing": mesh_missing,
            "default_mass_links": []}


def _um_set_limits(state, limits):
    from . import core
    applied, missed = [], []
    for lm in limits:
        child = lm.get("child")
        j = _um_joint_by_child(state, child)
        if not j:
            missed.append(child)
            continue
        if lm.get("continuous"):
            core.set_joint_type(state, j, "continuous")
        else:
            core.set_limits(state, j, float(lm.get("lower", 0.0)),
                            float(lm.get("upper", 0.0)))
        applied.append(child)
    _um_save(state)
    return {"applied": applied, "missed": missed}


def _um_set_physics(state, items):
    """URDF-mode: apply effort/velocity + dynamics/safety/calibration to the
    overlay (each null clears its field), mirroring _um_set_limits."""
    from . import core
    applied, missed = [], []
    # every item first: a refused one must not leave the others half-set
    for it in items:
        j = _um_joint_by_child(state, it.get("child"))
        if j:
            core.check_joint_physics(
                state, j, **{k: it.get(k) for k in _PHYS_KEYS})
    for it in items:
        child = it.get("child")
        j = _um_joint_by_child(state, child)
        if not j:
            missed.append(child)
            continue
        e = state.edit_for(j)
        v = it.get("effort")
        e.effort = None if v is None else float(v)
        v = it.get("velocity")
        e.velocity = None if v is None else float(v)
        core.set_joint_physics(state, j, **{k: it.get(k) for k in _PHYS_KEYS})
        applied.append(child)
    _um_save(state)
    return {"applied": applied, "missed": missed}


def _um_set_types(state, changes):
    from . import core
    applied, missed = [], []
    for ch in changes:
        child, t = ch.get("child"), ch.get("type")
        j = _um_joint_by_child(state, child)
        # "mass_only" is a front-end-only joint type -> fixed joint + the child
        # link flagged mass-only; any real type clears the flag.
        if not j or t not in (*core.JOINT_TYPES, "mass_only"):
            missed.append(ch)
            continue
        core.set_joint_type(state, j, "fixed" if t == "mass_only" else t)
        core.set_mass_only(state, child, t == "mass_only")
        applied.append(child)
    _um_save(state)
    if applied:
        _invalidate_preview_parts()
    return {"applied": applied, "missed": missed}


def _um_set_mimic(state, changes):
    from . import core
    applied, missed = [], []
    for ch in changes:
        child = ch.get("child")
        j = _um_joint_by_child(state, child)
        if not j:
            missed.append(child)
            continue
        jd = next((x for x in state.joints if x["name"] == j), None)
        if not ch.get("clear") and (jd is None or state.effective_type(jd)
                                    not in ("revolute", "continuous", "prismatic")):
            missed.append(child)           # a fixed joint can't follow a mimic
            continue
        try:
            if ch.get("clear"):
                core.clear_mimic(state, j)
            else:
                # the UI sends the master's CURRENT (effective) name; the overlay
                # is keyed by original names, so map it back before validating
                master = ch.get("master")
                master = next((m["name"] for m in state.joints
                               if state.effective_name(m["name"]) == master),
                              master)
                core.set_mimic(state, j, master,
                               float(ch.get("multiplier", 1.0)),
                               float(ch.get("offset", 0.0)))
        except ValueError:
            missed.append(child)
            continue
        applied.append(child)
    _um_save(state)
    return {"applied": applied, "missed": missed}


def _um_set_axis(state, joints):
    from . import core
    applied, missed = [], []
    # the UI posts CURRENT (effective) joint names; the overlay is keyed by
    # original names, so map each back before flipping (as mimic/rename do)
    by_effective = {state.effective_name(j["name"]): j["name"] for j in state.joints
                    if state.effective_type(j) != "floating"}
    for jn in joints:
        orig = by_effective.get(jn)
        if orig is None:
            missed.append(jn)
            continue
        core.reverse_direction(state, orig)  # flip axis + remap limits (self-inverse)
        applied.append(jn)
    _um_save(state)
    return {"applied": applied, "missed": missed}


def _um_set_color(state, link, color):
    from . import core
    core.set_color(state, link, color)      # raises ValueError on a bad hex
    _um_save(state)
    le = state.link_edits.get(link)
    return {"link": link, "color": le.color if le else None}


def _um_set_inertial(state, body):
    from . import core
    link = body.get("link")
    if not link:
        raise ValueError("link required")
    core.set_inertial(state, link, mass=body.get("mass"),
                      com=body.get("com"), inertia=body.get("inertia"))
    _um_save(state)
    le = state.link_edits.get(link)
    return {"link": link,
            "mass": le.mass if le else None,
            "com": le.com if le else None,
            "inertia": le.inertia if le else None}


def _um_reset_names(state):
    n = 0
    for e in state.edits.values():
        if e.rename:
            e.rename = None
            n += 1
    _um_save(state)
    return {"ok": True, "reset": n}


def _um_rename(state, kind, old, new):
    from . import core
    if kind == "link":
        raise ValueError("link rename is not yet supported in URDF-input mode")
    # joints are keyed by ORIGINAL name; the UI sends the CURRENT (effective)
    # name, so map back through the rename overlay
    orig = next((j["name"] for j in state.joints
                 if state.effective_name(j["name"]) == old), None)
    if orig is None:
        raise ValueError(f"no such joint: {old}")
    if not new:                              # empty -> reset to the original name
        if orig in state.edits:
            state.edits[orig].rename = None
    else:
        core.rename_joint(state, orig, new)
    _um_save(state)
    return {"kind": kind, "old": old, "new": new}


# Opening an assembly needs its REAL on-disk path (SolidWorks resolves the
# referenced parts relative to it), but a browser never reveals the path of a
# drag&dropped / file-dialog file -- only its name+size+bytes.  Rather than
# guess the path by walking the disk (slow, and the guessed locations are
# environment-specific), the editor opens by an actual path: the 🗄 server-side
# file browser (which lists SolidWorks' recent files for one-click access), or
# 📋 paste-a-full-path.  Both hand the server a real path; no indexing, no walk.


def _read_root_pose(cfg):
    """Current ``root_rpy`` / ``root_xyz`` / ``root_z_offset`` of a joint
    config.

    Parameters
    ----------
    cfg : dict
        The joint config, as :func:`sw2robot.exporter.jointcfg.loads`
        reads it.

    Returns
    -------
    tuple of (list of float, list of float, float)
        rpy, xyz and the z offset; zeros for a key the config lacks.
    """
    def vec(key):
        v = cfg.get(key)
        return [float(x) for x in v] if isinstance(v, list) else [0, 0, 0]

    z = cfg.get("root_z_offset")
    return vec("root_rpy"), vec("root_xyz"), float(z) if z else 0.0


# Build-and-launch one-liner (robot-compiler style).  {pkg} = ROS 2 package
# name, {zip_url} = this server's /api/export/zip URL.  Run with:
#   curl -s http://<host>/api/launch_it.sh | bash
_LAUNCH_IT_SH = r"""#!/bin/bash
set -e
G='\033[0;32m'; R='\033[0;31m'; N='\033[0m'
PKG="{pkg}"
ZIP_URL="{zip_url}"
# safety: PKG must be a plain package name (never empty, a slash or '..'), so the
# scoped removals below can only ever touch <ws>/{{src,build,install}}/$PKG
case "$PKG" in ""|*/*|*..*) echo -e "${{R}}refusing: unsafe package name${{N}}"; exit 1 ;; esac
WS="$(pwd)/${{PKG}}_ws"
echo -e "${{G}}sw2robot: build + launch ${{PKG}}${{N}}  ($WS)"
mkdir -p "$WS/src"
# replace ONLY this package (never wipe the whole workspace) -- any other
# packages or files you keep in ${{PKG}}_ws are left untouched
rm -rf "$WS/src/$PKG" "$WS/build/$PKG" "$WS/install/$PKG"
cd "$WS"
echo -e "${{G}}downloading package zip ...${{N}}"
code=$(curl -sSL -w "%{{http_code}}" -o robot.zip "$ZIP_URL")
if [ "$code" != "200" ]; then echo -e "${{R}}download failed (HTTP $code)${{N}}"; cat robot.zip; rm -f robot.zip; exit 1; fi
( cd src && unzip -oq ../robot.zip ) && rm -f robot.zip
# pick a ROS 2 distro: an already-sourced $ROS_DISTRO wins; else choose by the
# Ubuntu release (focal->foxy, jammy->humble, noble->jazzy) when that distro is
# installed, else fall back to whatever is under /opt/ros.  (Hard-coding humble
# broke `curl | bash` on any non-22.04 box -- no /opt/ros/humble there.)
ros_setup=""
if [ -n "$ROS_DISTRO" ] && [ -f "/opt/ros/$ROS_DISTRO/setup.bash" ]; then
  ros_setup="/opt/ros/$ROS_DISTRO/setup.bash"
else
  codename=$(. /etc/os-release 2>/dev/null && echo "$VERSION_CODENAME")
  case "$codename" in
    focal) cand=foxy ;;
    jammy) cand=humble ;;
    noble) cand=jazzy ;;
    *)     cand= ;;
  esac
  if [ -n "$cand" ] && [ -f "/opt/ros/$cand/setup.bash" ]; then
    ros_setup="/opt/ros/$cand/setup.bash"
  else
    for s in /opt/ros/*/setup.bash; do
      if [ -f "$s" ]; then ros_setup="$s"; break; fi
    done
  fi
fi
if [ -z "$ros_setup" ]; then
  echo -e "${{R}}no ROS 2 found under /opt/ros -- install ROS 2 (or source it) first${{N}}"; exit 1
fi
echo -e "${{G}}using ROS: $ros_setup${{N}}"
source "$ros_setup"
echo -e "${{G}}rosdep + colcon build ...${{N}}"
rosdep install --from-paths src --ignore-src -r -y 2>/dev/null || true
colcon build --symlink-install --packages-select "$PKG"
source install/setup.bash
echo -e "${{G}}launching display.launch.py ...${{N}}"
exec ros2 launch "$PKG" display.launch.py
"""


def _warn_dropped_geometry_on_export(pkg_dir):
    """Print the dropped-geometry warning for the package about to be exported.

    Best-effort by design -- it is advisory, and an export must never fail
    because an optional check could not run.  Reads the package's OWN
    joints.yaml so the ``frame_only:`` / ``mass_only:`` exemptions match what
    the build applied (see exporter.export.dropped_geometry_exempt).
    """
    try:
        import glob as _glob
        import json as _json

        from sw2robot.exporter.export import dropped_geometry_exempt
        from sw2robot.exporter.model import build_model
        from sw2robot.exporter.state import GraphState
        from sw2robot.exporter.validate import warn_dropped_geometry

        graph_path = os.path.join(pkg_dir, "graph.json")
        if not os.path.exists(graph_path):
            return                       # URDF-input mode: no CAD to compare to
        urdf = sorted(_glob.glob(os.path.join(pkg_dir, "urdf", "*.urdf")))
        if not urdf:
            return
        cfgs = sorted(_glob.glob(os.path.join(pkg_dir, "*.joints.yaml")))
        from sw2robot.exporter import jointcfg
        config = jointcfg.load(cfgs[0]) if cfgs else None
        graph = GraphState.load(graph_path)
        import contextlib
        import io as _sio
        with contextlib.redirect_stdout(_sio.StringIO()):   # model log, not ours
            model = build_model(graph, config=config,
                                meshes_dir=os.path.join(pkg_dir, "meshes"))
        with open(graph_path, encoding="utf-8") as f:
            raw = _json.load(f)
        dropped = warn_dropped_geometry(
            pkg_dir, urdf[0], raw,
            skip_components=dropped_geometry_exempt(model, raw))
        if dropped:
            print("      -> add the parent sub-assembly to the joint config's "
                  "`expand:` list to bring these parts into the exported "
                  "package.")
    except Exception as e:
        print(f"      (dropped-geometry check skipped on export: {e!r})")


def _export_mjcf_zip(pkg_dir, robot_name, pkg_name=None, mjcf_name=None,
                     colors=None, collision="copy", coacd_quality="balanced",
                     floating_base=True, armature=0.0, actuator_kp=50.0,
                     progress=None, urdf_text=None, mass_only=None,
                     loop_closures=None):
    """ZIP a MuJoCo package (MJCF + STL assets).

    Returns ``(pkg, bytes)`` like :func:`_export_zip`, so the same start /
    progress / download plumbing carries either target.  The MuJoCo builder runs
    to completion in one call rather than reporting per mesh, so progress here is
    per stage, not per file.  ``urdf_text`` / ``mass_only`` /
    ``loop_closures`` package a URDF rendered in memory (a build variant)
    instead of the on-disk one and its sidecars.
    """
    import io as _io
    import zipfile

    from sw2robot.exporter.mjcf_export import build_mjcf_package

    _warn_dropped_geometry_on_export(pkg_dir)

    stages = {"urdf": 0, "mjcf": 1, "extras": 2}

    def _stage(stage, detail=""):
        if progress:
            progress("mjcf", stages.get(stage, 0), len(stages), detail)

    pkg, files = build_mjcf_package(
        pkg_dir, robot_name, pkg_name=pkg_name, mjcf_name=mjcf_name,
        colors=colors, collision=collision, coacd_quality=coacd_quality,
        floating_base=floating_base, armature=armature,
        actuator_kp=actuator_kp, progress=_stage, urdf_text=urdf_text,
        mass_only=mass_only, loop_closures=loop_closures)

    buf = _io.BytesIO()
    n = len(files)
    if progress:
        progress("zip", 0, n)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, (arc, data) in enumerate(files):
            z.writestr(arc, data)
            if progress:
                progress("zip", i + 1, n)
    return pkg, buf.getvalue()


def _export_zip(pkg_dir, robot_name, visual_fmt="dae", collision_fmt="stl",
                ros_version=1, pkg_name=None, urdf_name=None, robot_tag=None,
                colors=None,
                collision="copy", coacd_quality="balanced",
                merge_fixed=False, mesh_dir=None, progress=None,
                should_cancel=None, urdf_text=None, mass_only=None,
                loop_closures=None, gazebo_sensors=None, materials=None,
                combine_link_meshes=False):
    """ZIP a portable ROS package (package:// URLs), named ``pkg_name`` if given
    else ``<robot_name>_description``; the URDF inside is named ``urdf_name`` if
    given, else the package name, and its ``<robot name>`` is ``robot_tag`` if
    given, else the URDF stem.

    ``visual_fmt`` (``dae`` default / ``stl`` / ``glb`` / ``obj``) and
    ``collision_fmt`` (``stl`` default / ``glb`` / ``obj``) pick the mesh format
    per context, independently.
    ``dae`` visual keeps colour as COLLADA; ``stl`` visual is colourless, so the
    per-link colour is emitted as a URDF ``<material>`` instead (RViz-friendly);
    ``glb`` keeps colour in the mesh (three.js / native-mesh consumers; not
    RViz-loadable).

    ``ros_version`` (1 = catkin, 2 = ament_cmake) selects the build files.
    ``urdf_text`` / ``mass_only`` / ``loop_closures`` / ``gazebo_sensors``
    package a URDF rendered in memory (the build's result,
    :func:`_export_params`) instead of the on-disk one and its sidecars;
    ``materials`` is the joint config's ``materials:`` (PBR finish of ``glb``
    visuals), as the CLI's ``--ros-pkg`` passes it.
    Returns ``(pkg, bytes)`` so the caller can name the download after the
    actual package."""
    if visual_fmt not in ("dae", "stl", "glb", "obj"):
        raise ValueError(f"unsupported visual mesh format: {visual_fmt}")
    if collision_fmt not in ("stl", "glb", "obj"):
        raise ValueError(f"unsupported collision mesh format: {collision_fmt}")

    # The per-edit rebuilds skip the dropped-geometry check (it re-decodes every
    # mesh -- 46.7 s of a 48.1 s rebuild on one humanoid -- to answer a question
    # only the extraction and `expand:` can change).  Run it HERE instead, on the
    # way out: shipping a package with parts silently missing is the failure it
    # exists to catch, and this is the last moment to say so.
    _warn_dropped_geometry_on_export(pkg_dir)

    import io as _io
    import zipfile

    from sw2robot.exporter.ros_export import (
        ExportCancelled,
        build_ros_description,
        ros_pkg_name,
    )
    pkg = ros_pkg_name(robot_name, pkg_name)
    ctx_fmt = (("visual", visual_fmt), ("collision", collision_fmt))
    files = build_ros_description(pkg_dir, robot_name,
                                  ros_version=ros_version,
                                  pkg_name=pkg,
                                  urdf_name=urdf_name,
                                  robot_tag=robot_tag,
                                  colors=colors,
                                  collision=collision,
                                  coacd_quality=coacd_quality,
                                  merge_fixed=merge_fixed,
                                  mesh_dir=mesh_dir,
                                  ctx_fmt=ctx_fmt,
                                  progress=progress,
                                  should_cancel=should_cancel,
                                  urdf_text=urdf_text, mass_only=mass_only,
                                  loop_closures=loop_closures,
                                  gazebo_sensors=gazebo_sensors,
                                  materials=materials,
                                  combine_link_meshes=combine_link_meshes)
    buf = _io.BytesIO()
    n = len(files)
    if progress:
        progress("zip", 0, n)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, (arc, data) in enumerate(files):
            if should_cancel and should_cancel():   # stop mid-compression
                raise ExportCancelled()
            # a node under scripts/ must extract executable (0755) so ament's
            # install(PROGRAMS) + `colcon build --symlink-install` leaves a
            # runnable libexec entry that `ros2 launch` can find
            if "/scripts/" in arc and arc.endswith(".py"):
                zi = zipfile.ZipInfo(arc)
                zi.external_attr = 0o755 << 16
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, data)
            else:
                z.writestr(arc, data)
            # DEFLATE on hundreds of mesh files takes seconds -- report per file
            # so the "package + zip" counter moves instead of sitting at 0/N
            if progress:
                progress("zip", i + 1, n)
    return pkg, buf.getvalue()


# ---- async ZIP export (observable, one at a time) ---------------------------
# The sync /api/export/zip blocks the download with no feedback; CoACD-on-export
# is minutes.  The editor instead starts /api/export/zip/start (a background job
# reporting into _prog), watches /api/progress, then fetches the finished bytes
# from /api/export/zip/download.  The sync endpoint stays for the launch_it.sh
# curl one-liner, which needs a direct URL.
_EXPORT_STAGES = ["collision", "convert meshes", "package + zip"]
# the MuJoCo export runs one URDF rebuild and one conversion instead of a
# per-mesh pass, so it reports its own, shorter set of stages
_MJCF_EXPORT_STAGES = ["build MJCF", "package + zip"]


def _export_stages(params):
    return (_MJCF_EXPORT_STAGES if params.get("target") == "mujoco"
            else _EXPORT_STAGES)
_export_out = {"data": None, "fname": None}
_export_lock = threading.Lock()
# cooperative cancel for the async export (checked between links/meshes; CoACD
# is not interruptible mid-link, so a cancel lands at the next boundary)
_export_cancel = threading.Event()


def _parse_export_query(cls, query):
    """Validate the shared /api/export/zip[/start] query params.  Returns
    ``(kwargs_for__export_zip, None)`` or ``(None, (error_str, code))``."""
    if not cls.pkg_dir:
        return None, ("no package open", 400)
    target = (query.get("target") or ["ros"])[0]
    if target not in ("ros", "mujoco"):
        return None, (f"unsupported export target: {target}", 400)
    visual_fmt = (query.get("meshes") or ["dae"])[0]
    if visual_fmt not in ("dae", "stl", "glb", "obj"):
        return None, (f"unsupported visual mesh format: {visual_fmt}", 400)
    collision_fmt = (query.get("colfmt") or ["stl"])[0]
    if collision_fmt not in ("stl", "glb", "obj"):
        return None, (f"unsupported collision mesh format: {collision_fmt}", 400)
    ros = (query.get("ros") or ["1"])[0]
    if ros not in ("1", "2"):
        return None, (f"unsupported ros version: {ros}", 400)
    from sw2robot.exporter.ros_export import COLLISION_MODES
    collision = (query.get("collision") or ["copy"])[0]
    if collision not in COLLISION_MODES:
        return None, (f"unsupported collision mode: {collision}", 400)
    cquality = (query.get("cquality") or ["balanced"])[0]
    if cquality not in ("balanced", "fine"):
        return None, (f"unsupported collision quality: {cquality}", 400)
    variant = (query.get("variant") or [""])[0].strip()
    if variant and not _cad_mode(cls.pkg_dir):
        return None, ("build variants need the CAD graph.json", 400)
    # the ROS exporter hardcodes the urdf/<robot_name>.urdf + meshes/ layout; in
    # URDF-input mode the opened file may sit elsewhere, so fail clearly instead
    # of with a confusing missing-file 500
    if not _cad_mode(cls.pkg_dir) \
            and os.path.normpath(os.path.join(cls.pkg_dir, cls.urdf_rel)) \
            != os.path.normpath(os.path.join(
                cls.pkg_dir, "urdf", cls.robot_name + ".urdf")):
        return None, ("export needs the standard <pkg>/urdf/<name>.urdf + "
                      "<pkg>/meshes/ layout; open the URDF from inside a "
                      "urdf/ folder", 400)
    if target == "mujoco":
        # the MuJoCo package has no ROS manifests and no per-context mesh
        # format to choose -- MJCF assets are always binary STL -- so only the
        # parameters that mean something there are read
        try:
            armature = float((query.get("armature") or ["0"])[0])
            kp = float((query.get("kp") or ["50"])[0])
        except ValueError:
            return None, ("armature and kp must be numbers", 400)
        return {
            "target": "mujoco", "variant": variant,
            "collision": collision, "coacd_quality": cquality,
            "pkg_name": (query.get("name") or [""])[0].strip() or None,
            "mjcf_name": (query.get("urdf") or [""])[0].strip() or None,
            "floating_base": (query.get("fixedbase") or ["0"])[0] != "1",
            "armature": armature, "actuator_kp": kp,
        }, None
    return {
        "target": "ros", "variant": variant,
        "visual_fmt": visual_fmt, "collision_fmt": collision_fmt,
        "ros_version": int(ros), "collision": collision,
        "coacd_quality": cquality,
        "merge_fixed": (query.get("mergefixed") or ["0"])[0] == "1",
        "combine_link_meshes": (query.get("combine_link_meshes") or ["0"])[0] == "1",
        "pkg_name": (query.get("name") or [""])[0].strip() or None,
        "urdf_name": (query.get("urdf") or [""])[0].strip() or None,
        "robot_tag": (query.get("robotname") or [""])[0].strip() or None,
        "mesh_dir": (query.get("meshdir") or [""])[0].strip() or None,
    }, None


def _export_gate(cls, query):
    """Block export while CAD-mode links still carry an unreviewed default
    SolidWorks mass, so a guessed weight never silently reaches the URDF.

    Bypassed with ``?ack=1`` (the client's "export anyway" after showing the
    list, and the launch_it.sh one-liner).  Returns ``(payload, code)`` to send
    back, or None to let the export proceed."""
    if (query.get("ack") or ["0"])[0] == "1":
        return None
    if not _cad_mode(cls.pkg_dir):
        return None
    flagged = _default_mass_links(cls.pkg_dir, cls.urdf_rel)
    if not flagged:
        return None
    return ({"error": f"{len(flagged)} link(s) still have a default SolidWorks "
                       "mass (no material / unset). Set a mass or density, or "
                       "acknowledge them, before export.",
             "default_mass_links": _default_mass_names(
                 cls.pkg_dir, cls.urdf_rel, flagged)}, 409)


def _export_fname(robot_name, pkg, params):
    return (f"{robot_name}_glb.zip"
            if params.get("visual_fmt") == "glb"
            and params.get("collision_fmt") == "glb"
            else f"{pkg}.zip")


def _export_target(pkg_dir, robot_name, colors, params, progress=None,
                   should_cancel=None):
    """Run whichever export ``params['target']`` names; return ``(pkg, bytes)``.

    Keeps the target choice in one place, so the sync endpoint, the async job
    and the filename all agree on it.
    """
    params = dict(params)
    target = params.pop("target", "ros")
    params.pop("variant", None)
    if target == "mujoco":
        # no should_cancel: the MuJoCo builder is a single call, with nothing to
        # interrupt between -- claiming otherwise would just ignore the request
        return _export_mjcf_zip(pkg_dir, robot_name, colors=colors,
                                progress=progress, **params)
    return _export_zip(pkg_dir, robot_name, colors=colors, progress=progress,
                       should_cancel=should_cancel, **params)


class _VariantExportError(ValueError):
    """A build variant that cannot be exported; carries the plan's issues."""

    def __init__(self, message, validation):
        super().__init__(message)
        self.validation = validation


def _export_params(pkg_dir, urdf_rel, robot_name, params):
    """``(robot name, export params)`` for what ``params`` exports.

    A CAD package is packaged from the build's result, made by the sequence
    the CLI's ``build`` (:func:`~sw2robot.exporter.pipeline.normal_output`)
    or ``build --variant`` (:func:`~sw2robot.exporter.pipeline.
    variant_output`, through the variant preview) runs, not from the files a
    rebuild left on disk; the joint config's ``materials:`` go with it, as
    the CLI's ``--ros-pkg`` passes them.  A URDF opened directly (the
    overlay) is returned unchanged.

    Parameters
    ----------
    pkg_dir, urdf_rel, robot_name : str
        The open package, its URDF and robot name.
    params : dict
        :func:`_parse_export_query`'s result; its ``variant`` names the
        variant (empty: the normal robot).

    Returns
    -------
    (str, dict)
        The robot name (a variant's is ``<robot>_<variant>``, so the package
        is named after it) and the params carrying the in-memory URDF, its
        mass-only links, its Gazebo sensors (a variant's re-placed onto its
        links), its closed-loop data and the ``materials:`` overrides.

    Raises
    ------
    _VariantExportError
        When the variant's plan has errors: nothing is packaged.
    ValueError
        When the joint config does not define the variant, as
        ``build --variant`` refuses it, or when the robot does not build
        (an invalid config, an output that fails the check).
    """
    if not _cad_mode(pkg_dir):
        return robot_name, params
    if not (params.get("variant") or ""):
        return robot_name, _normal_export_params(pkg_dir, urdf_rel, params)
    from sw2robot.exporter.state import GraphState
    from sw2robot.exporter.variant import variant_robot_name

    name = params.get("variant") or ""
    if not name:
        return robot_name, params
    _require_variant(pkg_dir, urdf_rel, name)
    graph = GraphState.load(os.path.join(pkg_dir, "graph.json"))
    stem = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, stem + ".joints.yaml")
    txt = ""
    if os.path.exists(yml):
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
    variant_robot = variant_robot_name(robot_name, name, _yaml_config(txt))
    preview = _variant_preview_cached(pkg_dir, graph, yml, txt, name,
                                      urdf_rel)
    if preview["urdf"] is None:
        errors = [i["message"] for i in preview["plan"].errors()]
        raise _VariantExportError(
            f"variant {preview['name']!r} cannot be exported: "
            + "; ".join(errors), preview["payload"]["validation"])
    out = dict(params, urdf_text=preview["urdf"],
               mass_only=set(preview["mass_only"]),
               loop_closures=preview["closures"])
    if out.get("target") != "mujoco":
        out["gazebo_sensors"] = preview["sensors"]
        out["materials"] = _yaml_config(txt).get("materials")
    return variant_robot, out


def _normal_export_params(pkg_dir, urdf_rel, params):
    """:func:`_export_params` for the normal robot of a CAD package: the
    joints.yaml built as the editor's rebuild builds it (:func:`_rebuild`)."""
    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.pipeline import normal_output
    from sw2robot.exporter.report import ignoring
    from sw2robot.exporter.ros_export import _own_pkg_names
    from sw2robot.exporter.state import GraphState

    graph = GraphState.load(os.path.join(pkg_dir, "graph.json"))
    stem = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, stem + ".joints.yaml")
    config = jointcfg.load(yml) if os.path.exists(yml) else None
    # the rebuild that made the served URDF already reported this build
    with ignoring():
        out = normal_output(graph, config,
                            urdf_path=os.path.join(pkg_dir, urdf_rel),
                            meshes_dir=os.path.join(pkg_dir, "meshes"),
                            own_pkgs=_own_pkg_names(pkg_dir))
    result = dict(params, urdf_text=out.urdf, mass_only=out.mass_only,
                  loop_closures=out.closures)
    if result.get("target") != "mujoco":
        result["gazebo_sensors"] = out.sensors
        if isinstance(config, dict):
            result["materials"] = config.get("materials")
    return result


def _run_export(pkg_dir, robot_name, urdf_rel, params, gen):
    """Background ZIP export; stashes the bytes for /api/export/zip/download.
    ``gen`` is this job's progress generation: cancelling abandons in-flight
    CoACD parts, so their late progress reports must not touch a newer job."""
    from sw2robot.exporter.ros_export import ExportCancelled
    _stage_map = {"collision": "collision", "meshes": "convert meshes",
                  "mjcf": "build MJCF", "zip": "package + zip"}

    def _bp(stage, done, total, detail=""):
        if _prog_gen() != gen:      # a newer job owns the panel; drop stale ticks
            return
        # title = the (i18n) stage name (renderProgress maps it), count in the
        # sub line; keep the bar animated (indeterminate) until the first item
        # of a stage completes, so a slow first CoACD part never looks frozen
        name = _stage_map.get(stage, stage)
        _prog_stage(name, frac=((done / total) if (total and done) else None))
        _prog_update(sub=(f"{done}/{total}" if total else (detail or "")))
    try:
        # URDF-input mode keeps the on-disk URDF pristine and serves edits live;
        # materialize them so the exporter picks them up (no-op in CAD mode)
        colors = (_read_colors(pkg_dir, urdf_rel) if _cad_mode(pkg_dir)
                  else _um_colors(_um["state"]))
        with _um_materialized(pkg_dir, urdf_rel):
            pkg, data = _export_target(pkg_dir, robot_name, colors, params,
                                       progress=_bp,
                                       should_cancel=_export_cancel.is_set)
        fname = _export_fname(robot_name, pkg, params)
        with _export_lock:
            _export_out.update(data=data, fname=fname)
        _prog_finish(result={"ready": True, "fname": fname,
                             "download": "/api/export/zip/download"})
        print(f"[sw2robot.web] export ready: {fname} ({len(data)} bytes)")
    except ExportCancelled:
        _prog_finish(cancelled=True)
        print("[sw2robot.web] export CANCELLED by user")
    except ValueError as e:
        _prog_finish(error=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        _prog_finish(error=f"{type(e).__name__}: {e}")


# --- joint/link rename overlay (joints.yaml link_names / joint_names) --------
_VALID_NAME = re.compile(r"^[A-Za-z_][0-9A-Za-z_]*$")


def _link_components(graph, cfg, pkg_dir=None):
    """The components the build makes links of: the graph's top-level ones
    plus the parts of every sub-assembly it expands, each keyed by its
    ``link_name`` (the key a URDF link is stamped with).

    Parameters
    ----------
    graph : GraphState
    cfg : dict
        The joint config (its ``exclude:`` / ``expand:`` / ``no_expand:``).
    pkg_dir : str, optional
        The package, whose meshes decide what the build decides from them
        (a copy mated through another feature of its part keeps its pose).

    Returns
    -------
    list of Component
        Top-level components first; an expanded part follows them.
    """
    import contextlib
    import io

    from sw2robot.exporter import model as _M

    with contextlib.redirect_stdout(io.StringIO()):
        built, _adjacency, _ground = _M.from_graph(
            graph, exclude=list(cfg.get("exclude") or []),
            expand=cfg.get("expand"), no_expand=cfg.get("no_expand"),
            pkg_dir=pkg_dir)
    seen = {c.link_name for c in graph.components}
    return list(graph.components) + [c for c in built
                                      if c.link_name not in seen]


def _refuse_shapeless_with_collision(pkg_dir, urdf_rel, txt, keys, which):
    """Refuse to make the links ``keys`` ``which`` (``frame_only`` or
    ``mass_only``) when a ``collision:`` entry names one: such a link has
    no geometry, and the build refuses a collision for it.

    Parameters
    ----------
    pkg_dir, urdf_rel : str
        The package and its served URDF.
    txt : str
        joints.yaml as it is now.
    keys : iterable of str
        The links' keys.
    which : str
        The setting, for the message.

    Raises
    ------
    JointsYamlRefused
        A ``collision:`` entry names one of ``keys``; nothing is written.
    """
    from sw2robot.exporter.state import GraphState

    cfg = _read_cfg(txt)
    if not cfg.get("collision"):
        return
    graph = GraphState.load(os.path.join(pkg_dir, "graph.json"))
    index = config_link_index(pkg_dir, urdf_rel, graph.components)
    busy = sorted(set(keys) & config_link_keys(index, cfg, ("collision",)))
    if busy:
        raise JointsYamlRefused([
            f"collision: link {k!r} has a collision: entry, and {which} "
            f"drops its geometry; remove the collision: entry first"
            for k in busy])


# --- joints.yaml edits ---------------------------------------------------------
# Every write goes through sw2robot.exporter.jointsdoc.JointsDoc: an edit
# splices the text inside the spans the YAML parser reports, so comments,
# alignment and every line the edit does not touch stay as they were.  The
# helpers below hold the editor's own rules on top of it; a handler parses
# the file once, applies its edits and hands ``doc.text`` to _commit_yaml.

def _parse_doc(txt):
    """The joints.yaml text ``txt`` as a
    :class:`sw2robot.exporter.jointsdoc.JointsDoc`.

    Raises
    ------
    sw2robot.exporter.jointcfg.ConfigError
        The text is not a joint config the editor can edit (not YAML, a
        repeated key, a root that is not a block mapping).
    """
    from sw2robot.exporter.jointsdoc import JointsDoc

    return JointsDoc.parse(txt)


def _read_cfg(txt):
    """The joint config of ``txt`` for a read-only panel, ``{}`` when it
    does not load (as the other ``_read_*`` helpers here do: a panel shows
    nothing for a file the editor cannot read, and an edit of that file is
    refused with the reason)."""
    from sw2robot.exporter import jointcfg as _jointcfg
    try:
        cfg = _jointcfg.loads(txt or "")
    except Exception:
        return {}
    return cfg if isinstance(cfg, dict) else {}


def _read_frame_only(pkg_dir, urdf_rel):
    """The component names listed under ``frame_only:`` in the package's
    joints.yaml; empty set when there is no package/config/block."""
    if not pkg_dir or not urdf_rel:
        return set()
    name = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, name + ".joints.yaml")
    if not os.path.exists(yml):
        return set()
    try:
        from sw2robot.exporter import jointcfg as _jointcfg
        with open(yml, encoding="utf-8") as f:
            cfg = _jointcfg.loads(f.read()) or {}
    except Exception:
        return set()
    return {str(x) for x in (cfg.get("frame_only") or [])}


def _read_colors(pkg_dir, urdf_rel):
    """``{component link name -> '#RRGGBB'}`` from the package's joints.yaml
    ``colors:`` block; empty when there is no package/config/block."""
    if not pkg_dir or not urdf_rel:
        return {}
    name = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, name + ".joints.yaml")
    if not os.path.exists(yml):
        return {}
    from sw2robot.exporter import jointcfg as _jointcfg
    try:
        cfg = _jointcfg.loads(open(yml, encoding="utf-8").read()) or {}
    except Exception:
        return {}
    colors = cfg.get("colors")
    return colors if isinstance(colors, dict) else {}


def _viewer_colors(pkg_dir, urdf_rel):
    """``{URDF link name -> '#RRGGBB'}``: the ``colors:`` block resolved to
    the links it means (see :class:`~sw2robot.exporter.linkref.LinkIndex`)
    and keyed by the name the viewer shows them under.  An entry naming no
    single link is left out, as the export leaves it out; the build reports
    it.  Without a built URDF, the block as stored."""
    raw = _read_colors(pkg_dir, urdf_rel)
    index = (served_link_index(pkg_dir, served_urdf_path(pkg_dir, urdf_rel))
             if raw else None)
    if index is None:
        return raw
    by_key = index.resolve_map(raw, "colors", report=None)
    return {name: by_key[key] for name, key in index.outputs().items()
            if key in by_key}


# SolidWorks uses this density (kg/m^3) when a part has no material assigned, so
# a mass computed from it is a silent guess -- see _default_mass_links.
_DEFAULT_SW_DENSITY = 1000.0


def _links_without_inertial(pkg_dir, urdf_rel):
    """Names of the built URDF's links that have no ``<inertial>``."""
    import xml.etree.ElementTree as ET

    try:
        root = ET.parse(os.path.join(pkg_dir, urdf_rel)).getroot()
    except (OSError, ET.ParseError):
        return []
    return [link.get("name") for link in root.findall("link")
            if link.find("inertial") is None]


def _default_mass_links(pkg_dir, urdf_rel):
    """Link names whose mass looks like an unreviewed SolidWorks *default*.

    A part with no material assigned still gets a mass from SolidWorks' default
    density (~1000 kg/m^3), which then flows into the URDF labelled as an exact
    value -- a silent error.  A link is flagged when its material is unset OR its
    density is the SW default, UNLESS the user has resolved it: a per-link mass
    (`masses:`) or density (`densities:`) override, a manual SolidWorks mass
    override (``sw_mass_overridden``), or an explicit acknowledgement
    (`mass_reviewed:`).  A mirror copy that already took its source part's mass
    properties (``mass_inherited_from``) is resolved too -- its material really
    is unset, but the weight it carries is the source's real one, not a
    default.  A sub-assembly link never carries a material of its own -- its
    SolidWorks mass is the sum of its parts' -- so it is judged by those parts
    (recursively) when their extract is available.  Returns an empty set for a
    non-CAD / missing package."""
    if not pkg_dir or not urdf_rel:
        return set()
    gj = os.path.join(pkg_dir, "graph.json")
    if not os.path.exists(gj):
        return set()
    from sw2robot.exporter.instance_tree import InstanceTree
    from sw2robot.exporter.state import GraphState
    try:
        gs = GraphState.load(gj)
    except Exception:
        return set()
    name = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, name + ".joints.yaml")
    cfg = {}
    if os.path.exists(yml):
        from sw2robot.exporter import jointcfg as _jointcfg
        try:
            cfg = _jointcfg.loads(open(yml, encoding="utf-8").read()) or {}
        except Exception:
            cfg = {}
    if not isinstance(cfg, dict):
        cfg = {}
    # override / acknowledgement keys name a link as any per-link key does
    settled = config_link_keys(
        config_link_index(pkg_dir, urdf_rel, gs.components), cfg,
        ("densities", "masses", "inertial", "mass_reviewed"))

    def _resolved(c, link):
        if link in settled:
            return True
        if getattr(c, "mass_inherited_from", None):
            return True
        return bool(getattr(c, "sw_mass_overridden", False))

    # a link generated by `mirror_limbs:` has no component here at all, so it can
    # never be flagged -- but say so explicitly rather than leaving it to the
    # fact that the loop below only walks gs.components

    def _default_mass(node):
        c = node.record
        if node.is_subassembly:
            # default only if one of its parts is (config overrides name URDF
            # links, so inside a collapsed sub-assembly only the SolidWorks-side
            # resolutions apply).  Internals that were not extracted -- or a
            # cyclic reference -- cannot be judged, so they stay flagged.
            if node.subgraph is None or not node.children:
                return True
            return any(
                _default_mass(p) for p in node.children
                if not (getattr(p.record, "mass_inherited_from", None)
                        or getattr(p.record, "sw_mass_overridden", False)))
        material_unset = not c.material
        density_default = (c.density is not None
                           and abs(c.density - _DEFAULT_SW_DENSITY) < 1.0)
        return material_unset or density_default

    # a link without an <inertial> (frame-only) carries no mass to review
    index = config_link_index(pkg_dir, urdf_rel, gs.components)
    massless = config_link_keys(
        index, {"links": _links_without_inertial(pkg_dir, urdf_rel)}, ("links",))

    # a sub-assembly the build expanded is no URDF link: its parts are, so
    # they are judged (and resolved by their own keys) one by one.  A renamed
    # part keeps its key, so the URDF's links are told by their keys
    urdf_links = set(index.outputs().values())

    def _expanded(node):
        return (node.is_subassembly and node.link_name not in urdf_links
                and any(ch.link_name in urdf_links for ch in node.children))

    flagged = set()

    def _visit(node, link):
        if _expanded(node):
            for ch in node.children:
                if ch.link_name is not None:
                    _visit(ch, ch.link_name)
            return
        if link in massless or _resolved(node.record, link):
            return
        if _default_mass(node):
            flagged.add(link)

    for node in InstanceTree(gs).roots:
        _visit(node, node.record.link_name)
    return flagged


def _default_mass_names(pkg_dir, urdf_rel, keys):
    """``keys`` (as :func:`_default_mass_links` returns them) under the names
    the built URDF gives their links, sorted: a renamed link is listed as the
    row the user sees, not by its key.  A key with no URDF name stays itself."""
    index = served_link_index(pkg_dir, served_urdf_path(pkg_dir, urdf_rel)) \
        if keys else None
    names = ({key: name for name, key in index.outputs().items()}
             if index is not None else {})
    return sorted(names.get(k, k) for k in keys)


def _urdf_link_names(pkg_dir, urdf_rel):
    """Every ``<link name=...>`` in the built URDF, in document order.

    ``_urdf_link_masses`` only reports links that HAVE an ``<inertial>``, so a
    frame-only link would vanish from the editor's per-link metadata (and with
    it the checkbox that turns it back on).  Empty on any parse failure."""
    if not pkg_dir or not urdf_rel:
        return []
    path = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(path):
        return []
    import xml.etree.ElementTree as ET
    try:
        root = ET.parse(path).getroot()
    except Exception:
        return []
    return [ln.get("name") for ln in root.findall("link") if ln.get("name")]


def _urdf_link_masses(pkg_dir, urdf_rel):
    """``{link name -> mass (kg)}`` parsed from the built URDF's ``<inertial>``.

    This is the *actual* mass each link carries in the output (after SW-native /
    density / target-mass resolution), so the editor can show the true value
    rather than the raw CAD estimate.  Empty on any parse failure."""
    if not pkg_dir or not urdf_rel:
        return {}
    path = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(path):
        return {}
    import xml.etree.ElementTree as ET
    out = {}
    try:
        root = ET.parse(path).getroot()
    except Exception:
        return {}
    for ln in root.findall("link"):
        mass = ln.find("inertial/mass")
        if mass is None:
            continue
        try:
            out[ln.get("name")] = float(mass.get("value"))
        except (TypeError, ValueError):
            pass
    return out


def _urdf_link_inertials(pkg_dir, urdf_rel):
    """``{link name -> {'com': [x, y, z], 'ixx': .., ... 'izz': ..}}`` from
    the built URDF's ``<inertial>``: what the mass editor shows next to a
    link's ``inertial:`` fields.  Empty on any parse failure."""
    if not pkg_dir or not urdf_rel:
        return {}
    path = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(path):
        return {}
    import xml.etree.ElementTree as ET
    try:
        root = ET.parse(path).getroot()
    except Exception:
        return {}
    out = {}
    for ln in root.findall("link"):
        el = ln.find("inertial")
        if el is None:
            continue
        try:
            origin = el.find("origin")
            com = [float(v) for v in (origin.get("xyz") if origin is not None
                                      else "0 0 0").split()]
            tensor = el.find("inertia")
            out[ln.get("name")] = {
                "com": com, **{k: float(tensor.get(k, 0.0)) for k in
                               ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}}
        except (AttributeError, TypeError, ValueError):
            continue
    return out


def _config_inertial_entries(index, cfg):
    """``{link key: entry}`` of the joint config's ``inertial:`` section,
    resolved as the build resolves it; an entry that is not a mapping is
    left out."""
    raw = cfg.get("inertial")
    if not isinstance(raw, dict):
        return {}
    return {key: value for key, value
            in index.resolve_map(raw, "inertial", report=None).items()
            if isinstance(value, dict)}


def _urdf_link_mesh_bytes(pkg_dir, urdf_rel):
    """On-disk size of each link's ``<visual>`` mesh files, from the built URDF.

    Returns ``({link name -> bytes}, [links with an unresolvable mesh])``.  This
    is the load / package-size cost of a link, which the viewer cannot see:
    the same triangles weigh several times more as text COLLADA than as GLB.
    A link any of whose visual meshes cannot be found is reported in the second
    list and left OUT of the sizes, rather than given a partial number that
    would rank it lighter than it is.  ``<collision>`` meshes are not counted.
    Both empty on any parse failure.
    """
    if not pkg_dir or not urdf_rel:
        return {}, []
    path = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(path):
        return {}, []
    import xml.etree.ElementTree as ET

    from .package_uri import resolve_package_uri
    try:
        root = ET.parse(path).getroot()
    except Exception:
        return {}, []
    urdf_dir = os.path.dirname(path)
    sizes, missing = {}, []
    for ln in root.findall("link"):
        name = ln.get("name")
        total, ok, any_mesh = 0, True, False
        for mesh in ln.findall("visual/geometry/mesh"):
            any_mesh = True
            fn = mesh.get("filename") or ""
            if fn.startswith("package://"):
                local = resolve_package_uri(fn, pkg_dir)
            elif fn.startswith("file://"):
                from urllib.request import url2pathname
                local = url2pathname(urllib.parse.urlsplit(fn).path)
            else:
                local = os.path.join(urdf_dir, fn) if fn else None
            if not local or not os.path.isfile(local):
                ok = False
                continue
            total += os.path.getsize(local)
        if not any_mesh:
            continue
        if ok:
            sizes[name] = total
        else:
            missing.append(name)
    return sizes, missing


# Why a joint came out the way it did, and whether the user should check it.
# The classifier's reason is emitted as a `<!-- sw2robot-note: ... -->` comment
# inside each <joint> (exporter/urdf_writer) and as a trailing comment on the
# `type:` line of joints.yaml (exporter/jointcfg.write_template).  The URDF is
# the live copy -- every build rewrites it -- while the yaml template is only
# written when the build has no --config, so its notes freeze once a package is
# configured.  Changing either format silently empties the parser below, so the
# two must move together.  A YAML round-trip is not an option: every reader
# here is yaml.safe_load, which drops comments, and ruamel is not a dependency.
_JOINT_NOTE_RE = re.compile(
    r"(?m)^\s*child:\s*(\S+)\s*$\n"
    r"\s*type:\s*(\S+)[^\n#]*#\s*(.*)$")

# Reasons worth a second pair of eyes, worst first: (substring, why).
# Everything else the classifier can say -- a clean 1-DOF rotation, an
# author-drawn reference axis, a type the config set deliberately -- is a
# statement, not a guess, and is deliberately NOT flagged.
_JOINT_ATTENTION = (
    ("under-constrained",
     "the mates leave motion the classifier could not name; welded shut"),
    ("fastener welded fixed",
     "welded because the part NAME looks like hardware"),
    ("some mates unmodelled",
     "a mate type the classifier cannot model was ignored"),
    ("mirror", "copied from a mirrored twin"),
)


def _classify_note(note):
    note = (note or "").strip()
    if not note:
        return None
    why = next((msg for key, msg in _JOINT_ATTENTION if key in note), None)
    return {"note": note, "attention": why}


def _joint_notes_from_urdf(pkg_dir, urdf_rel):
    """``{child link -> {"note", "attention"}}`` from the built URDF."""
    if not pkg_dir or not urdf_rel:
        return {}
    path = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(path):
        return {}
    import xml.etree.ElementTree as ET
    out = {}
    try:
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        root = ET.parse(path, parser=parser).getroot()
    except Exception:
        return {}
    for j in root.findall("joint"):
        child = j.find("child")
        if child is None or not child.get("link"):
            continue
        for node in j:
            if not callable(node.tag):          # comments have a callable tag
                continue
            text = (node.text or "").strip()
            if text.startswith("sw2robot-note:"):
                rec = _classify_note(text.split(":", 1)[1])
                if rec:
                    out[child.get("link")] = rec
    return out


def _joint_drives_from_urdf(pkg_dir, urdf_rel):
    """``{child link -> {"drive", "why"}}``: how likely a motor turns each
    movable joint, from the ``<!-- sw2robot-drive: class; reason -->``
    comment the build writes (exporter.model.review_joint_drives).  Empty for
    a URDF built before it existed."""
    if not pkg_dir or not urdf_rel:
        return {}
    path = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(path):
        return {}
    import xml.etree.ElementTree as ET
    try:
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        root = ET.parse(path, parser=parser).getroot()
    except Exception:
        return {}
    out = {}
    for j in root.findall("joint"):
        child = j.find("child")
        if child is None or not child.get("link"):
            continue
        for node in j:
            text = (node.text or "").strip() if callable(node.tag) else ""
            if text.startswith("sw2robot-drive:"):
                drive, _, why = text.split(":", 1)[1].partition(";")
                out[child.get("link")] = {"drive": drive.strip(),
                                          "why": why.strip()}
    return out


def _joint_reviewed_ids(yml_txt):
    """The joint ids ``joint_reviewed:`` lists.

    An entry is a joint id; an older editor wrote the child component,
    which still resolves to the one row with that child.

    Parameters
    ----------
    yml_txt : str

    Returns
    -------
    dict
        ``{joint id: [entries naming it]}``.
    """
    from sw2robot.exporter import jointcfg as _jointcfg

    try:
        cfg = _jointcfg.loads(yml_txt) or {}
    except Exception:
        return {}
    entries = cfg.get("joint_reviewed")
    if not isinstance(entries, list):
        return {}
    index = package_names(yml_txt).joint_index
    out = {}
    for e in entries:
        key = index.resolve(str(e), by_child=True)[0] or str(e)
        out.setdefault(key, []).append(e)
    return out


def _joint_notes(yml_txt):
    """The joints.yaml copy -- the fallback for packages built before the
    note was written into the URDF."""
    out = {}
    for child, _jtype, note in _JOINT_NOTE_RE.findall(yml_txt or ""):
        rec = _classify_note(note)
        if rec:
            out[child] = rec
    return out


def _read_mirror_limbs(pkg_dir, urdf_rel):
    """The joints.yaml ``mirror_limbs:`` entries, or ``[]``.

    Only well-formed entries are returned: the client uses ``root`` to decide
    which link already generates a limb, and a malformed entry would make it
    offer to "undo" something it cannot find.
    """
    if not pkg_dir or not urdf_rel:
        return []
    name = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, name + ".joints.yaml")
    if not os.path.exists(yml):
        return []
    from sw2robot.exporter import jointcfg as _jointcfg
    try:
        specs = (_jointcfg.loads(open(yml, encoding="utf-8").read())
                 or {}).get("mirror_limbs") or []
    except Exception:
        return []
    return [s for s in specs if isinstance(s, dict) and s.get("root")]


def _link_mirror_sources(pkg_dir, urdf_rel):
    """``{link name -> the link it was mirrored from}`` from the built URDF.

    A link generated by ``mirror_limbs:`` exists only in the build -- there is no
    graph.json component behind it -- so every per-link lookup in this file
    (material, SolidWorks name, default-mass flag) comes back empty for it and it
    renders as a broken extraction.  The URDF's own provenance comment is where
    that fact survives; see urdf_writer._provenance_comment.  Empty on any parse
    failure.
    """
    if not pkg_dir or not urdf_rel:
        return {}
    path = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(path):
        return {}
    import xml.etree.ElementTree as ET
    out = {}
    try:
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        root = ET.parse(path, parser=parser).getroot()
    except Exception:
        return {}
    for link in root.findall("link"):
        for node in link:
            if not callable(node.tag):          # comments have a callable tag
                continue
            m = re.search(r'mirrored_from="([^"]*)"', node.text or "")
            if m and link.get("name"):
                out[link.get("name")] = m.group(1)
    return out


def _urdf_child_joint_types(pkg_dir, urdf_rel):
    """``{child link name -> parent joint type}`` from the built URDF, so the
    mass editor can offer mass-only only on a fixed child without needing the
    client's live robot.  Empty on any parse failure."""
    if not pkg_dir or not urdf_rel:
        return {}
    path = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(path):
        return {}
    import xml.etree.ElementTree as ET
    out = {}
    try:
        root = ET.parse(path).getroot()
    except Exception:
        return {}
    for j in root.findall("joint"):
        child = j.find("child")
        if child is not None and child.get("link"):
            out[child.get("link")] = j.get("type")
    return out


def _set_number_override(doc, mapkey, key, value):
    """Set or remove ``mapkey: {key: value}``, the shape ``densities:`` and
    ``masses:`` share.

    Parameters
    ----------
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml, edited in place.
    mapkey : str
        The top-level mapping; a new one goes at the top of the file, and
        one left empty is removed.
    key : str
        The component.
    value : float or None
        The number; None (or 0) removes the entry.  Written with ``.10g``:
        the ``:g`` default of 6 significant figures silently rounded
        precise target masses.
    """
    from sw2robot.exporter.jointsdoc import format_number

    if value:
        doc.set_map_entry(mapkey, key, format_number(value, ".10g"),
                          at="start")
    else:
        doc.remove_map_entry(mapkey, key)


# --- build variants (sub-assembly mode) --------------------------------------
# The sub-assembly view is a build variant (exporter.variant): the same model
# with CAD sub-assemblies turned into single links.  Every panel row reads the
# variant's plan, and every choice is saved into the joint config's
# `variants:` section, which the normal build never reads.

def _yaml_config(txt):
    """The joint config mapping of ``txt``; ValueError when it is not one."""
    import yaml as _yaml

    from sw2robot.exporter import jointcfg as _jointcfg

    try:
        cfg = _jointcfg.loads(txt or "") or {}
    except (_yaml.YAMLError, _jointcfg.ConfigError) as e:
        raise ValueError(f"invalid joints.yaml: {e}") from e
    if not isinstance(cfg, dict):
        raise ValueError("invalid joints.yaml: document root must be a mapping")
    return cfg


def _variant_name(cfg, requested=""):
    """The variant the editor works on: the requested one, else the first
    the config defines, else the default name for a new one."""
    from sw2robot.exporter.variant import LEGACY_VARIANT_NAME, variant_names

    if requested:
        return str(requested)
    names = variant_names(cfg)
    return names[0] if names else LEGACY_VARIANT_NAME


def _editor_variant_spec(cfg, graph, name, known_links=(), source=False):
    """``name``'s settings; a variant the config does not define yet starts
    from the defaults (every sub-assembly one link).  ``source``: read
    before the expanded model is built (:func:`~sw2robot.exporter.variant.
    source_spec`)."""
    from sw2robot.exporter.variant import (
        VariantSpec,
        source_spec,
        variant_names,
        variant_spec,
    )

    if name not in variant_names(cfg):
        return VariantSpec(name=name)
    if source:
        return source_spec(cfg, name, graph)
    return variant_spec(cfg, name, graph=graph, known_links=known_links)


# ---- per-link collision geometry (`collision:`, see exporter.collision) ----
def _collision_payload(txt, pkg_dir=None, urdf_rel=None):
    """What the editor's collision panel reads: every configured link's
    entry keyed by its URDF link name, plus the choices the panel offers."""
    from skrobot.utils.convex_decomposition import COACD_PRESETS

    from sw2robot.exporter import collision as C

    cfg = _yaml_config(txt)
    raw = cfg.get(C.COLLISION_KEY) or {}
    specs = C.parse_collision_config(raw)
    display = package_names(txt, pkg_dir, urdf_rel).link_display
    links = {display(key): {"key": key, "entry": spec.to_config()}
             for key, spec in specs.items()}
    return {"links": links, "modes": list(C.MODES),
            "default_mode": C.DEFAULT_MODE, "combines": list(C.COMBINES),
            "default_combine": C.DEFAULT_COMBINE,
            "types": {k: list(v) for k, v in C.PRIMITIVE_SIZE_KEYS.items()},
            "coacd_qualities": sorted(COACD_PRESETS)}


def _set_link_collision_yaml(doc, link, entry, key=None, pkg_dir=None):
    """Set link ``link``'s ``collision:`` entry to ``entry`` (None or
    all-defaults removes it).

    ``link`` is the URDF link name; ``key`` the config key the entry already
    has, if any (it may be a SolidWorks name).  ``pkg_dir``'s built URDF
    maps ``link`` to its key (:meth:`~sw2robot.exporter.names.PackageNames.link_key`).  ``doc`` (a
    JointsDoc) is edited in place; only the entries of ``collision:`` that
    change are rewritten.  Returns ``(key, normalised entry)``;
    CollisionConfigError for a malformed entry."""
    from sw2robot.exporter import collision as C

    cfg = doc.data or {}
    raw = dict(cfg.get(C.COLLISION_KEY) or {})
    if not key or key not in raw:
        key = package_names(doc.text, pkg_dir).link_keys.get(link, link)
    normal = {}
    if entry is not None:
        normal = C.parse_link_collision(
            entry, f"{C.COLLISION_KEY}.{key}").to_config()
    if normal:
        raw[key] = normal
    else:
        raw.pop(key, None)
    doc.set_section(C.COLLISION_KEY, raw or None)
    return key, normal


def _save_variant_yaml(doc, name, spec, graph, known_links=()):
    """Set variant ``name`` to ``spec`` in ``doc`` (a JointsDoc, edited in
    place).

    Only the ``variants:`` block changes, and in it only what differs.  The
    deprecated top-level sub-assembly keys are converted into their variant
    and removed, so the file keeps only the new form."""
    from sw2robot.exporter.variant import (
        LEGACY_KEYS,
        LEGACY_VARIANT_NAME,
        VARIANTS_KEY,
        has_legacy_keys,
        migrate_legacy,
        unparse_variant,
    )

    cfg = _yaml_config(doc.text)
    raw = dict(cfg.get(VARIANTS_KEY) or {})
    if has_legacy_keys(cfg) and LEGACY_VARIANT_NAME not in raw:
        raw[LEGACY_VARIANT_NAME] = migrate_legacy(cfg, graph, known_links)
    raw[name] = unparse_variant(spec)
    for key in LEGACY_KEYS:
        doc.remove_section(key)
    doc.set_section(VARIANTS_KEY, raw)


def _subassembly_member_links(model, name):
    from sw2robot.exporter.variant import subassembly_member_links

    return subassembly_member_links(model, name)


def _canonical_tree_payload(graph, yml_txt="", meshes_dir=None):
    """The fully expanded tree and each top-level CAD sub-assembly's links,
    internal joints and boundary joints in it (the variant's source).
    ``meshes_dir`` is the package's meshes, as the variant build passes
    them: a mirrored limb is made only with them."""
    from sw2robot.exporter.variant import expanded_model

    model = expanded_model(graph, _yaml_config(yml_txt),
                           meshes_dir=meshes_dir)
    joints = [{"name": j.name, "parent": j.parent, "child": j.child,
               "type": j.jtype} for j in model.joints]
    subassemblies = []
    for c in getattr(graph, "components", []) or []:
        if not instanced_file(c):
            continue
        members = _subassembly_member_links(model, c.name)
        inside = set(members)
        subassemblies.append({
            "name": c.name, "link_name": c.link_name, "path": c.part_path,
            "member_links": members,
            "member_components": [x.name for x in model.components
                                  if x.link_name in inside],
            "internal_joints": [j for j in joints if j["parent"] in inside
                                and j["child"] in inside],
            "boundary_joints": [j for j in joints
                                if (j["parent"] in inside)
                                != (j["child"] in inside)],
        })
    subassemblies.sort(key=lambda x: x["name"])
    return {
        "base_link": model.base_link,
        "links": [{"name": c.name, "link_name": c.link_name}
                  for c in model.components],
        "joints": joints,
        "subassemblies": subassemblies,
    }


def _subassemblies_payload(rows, name, cfg):
    """The sub-assembly panel rows of variant ``name``."""
    from sw2robot.exporter.variant import variant_names

    names = variant_names(cfg)
    return {
        "variant": name,
        # the panel also lists the variant it works on before it is saved;
        # the export box offers only the ones the joint config defines
        "variants": names if name in names else [*names, name],
        "defined_variants": names,
        "subassemblies": [{
            "name": r["name"], "link_name": r["link_name"], "path": r["path"],
            "children": r["children"], "internal_edges": r["internal_edges"],
            "movable": r["movable"], "override": r["mode"],
            "mode_source": r["mode_source"], "expanded": not r["collapsed"],
            "reason": r["reason"],
        } for r in rows],
    }


# the joint config's origin kinds, in the panel's words
_FRAME_SOURCE_OF_KIND = {
    "link": "origin_link",
    "subassembly_coordinate_system": "subassembly_coordinate_system",
    "coordinate_system": "top_level_coordinate_system",
}
_KIND_OF_FRAME_SOURCE = {v: k for k, v in _FRAME_SOURCE_OF_KIND.items()}
_FRAME_ISSUES = ("invalid_origin_link", "unresolved_coordinate_frame")
_AXIS_ISSUES = ("unresolved_reference_axis", "origin_off_axis",
                "missing_axis")
_TYPE_ISSUES = ("missing_limits", "missing_axis")
_CHOICE_ISSUES = ("multiple_parents", "ambiguous_boundary",
                  "invalid_boundary_joint", "unknown_boundary_joint",
                  "stale_parent")
_LOOP_ISSUES = ("cycle", "multiple_parents", "ambiguous_boundary")


def _issue_text(plan, link, codes):
    return "; ".join(i["message"] for i in plan.issues
                     if i.get("link") == link and i["code"] in codes)


def _variant_preview(graph, yml_txt, variant="", pkg_dir=None, urdf_rel=None):
    """Plan (and, when it resolves, build) a variant for the editor.

    Returns a dict with ``payload`` (what the panels show), ``spec``,
    ``plan``, ``expanded`` (the expanded model), ``model`` (the variant
    model, or None while the plan has errors), ``urdf`` (the variant's
    URDF text, rendered in memory when ``pkg_dir`` is given, else None),
    ``mass_only`` (its emitted mass-only link names), ``sensors`` (the
    config's Gazebo sensors placed on the variant) and ``closures`` (its
    loop-closure data), all from :func:`~sw2robot.exporter.pipeline.
    variant_output`, the sequence ``build --variant`` runs.
    """
    from sw2robot.exporter.model import safe_name
    from sw2robot.exporter.pipeline import variant_output
    from sw2robot.exporter.ros_export import _own_pkg_names
    from sw2robot.exporter.variant import (
        JOINT_TYPES,
        MOVABLE,
        expanded_model,
        variant_inputs,
    )

    cfg = _yaml_config(yml_txt)
    name = _variant_name(cfg, variant)
    # as `build --variant` does: the variant's saved configuration and its
    # settings, and `mirror_limbs:` writes its reflected meshes into the
    # package (reused while fresh, as the normal build does)
    shared = cfg
    graph, cfg, meshes_dir = variant_inputs(graph, cfg, name, pkg_dir)
    expanded = expanded_model(
        graph, cfg, meshes_dir=meshes_dir,
        spec=_editor_variant_spec(cfg, graph, name, source=True),
        plane_config=shared)
    known = [c.link_name for c in expanded.components]
    spec = _editor_variant_spec(cfg, graph, name, known)
    # the sequence `build --variant` runs (exporter.pipeline), its failures
    # collected as the plan's issues for the panels
    render = bool(pkg_dir and urdf_rel)
    out = variant_output(
        graph, cfg, name, spec=spec, expanded=expanded,
        meshes_dir=meshes_dir, collect=True,
        urdf_path=(os.path.join(pkg_dir, *str(urdf_rel).split("/"))
                   if render else None),
        own_pkgs=_own_pkg_names(pkg_dir) if render else ())
    plan, expanded, model = out.plan, out.expanded, out.model
    urdf, mass_only, sensors = out.urdf, out.mass_only, out.sensors
    emitted = out.emitted

    def link_name(g):
        return emitted["links"].get(g) or safe_name(g)

    def joint_name(j):
        return emitted["joints"].get(j) or safe_name(j)

    joints = {j.name: j for j in expanded.joints}
    go = plan.group_of
    groups = plan.groups
    rows = {r["link_name"]: r for r in plan.rows if r["collapsed"]}
    top_frames = sorted(f.name for f in
                        getattr(graph, "coordinate_systems", None) or [])
    top_axes = sorted(a.name for a in
                      getattr(graph, "reference_axes", None) or [])
    subs = getattr(graph, "subassemblies", None) or {}
    instances = {c.name: c for c in getattr(graph, "components", None) or []}

    def link_spec(g):
        return spec.links.get(g)

    def configured_joint(g):
        ls = link_spec(g)
        return ls.joint if ls is not None and ls.joint is not None else None

    def boundary_type(g):
        if g in plan.joints:
            return plan.joints[g]["type"]
        js = configured_joint(g)
        b = plan.boundary.get(g)
        return (js.type if js is not None and js.type else
                joints[b].jtype if b else "fixed")

    def touches_collapsed(g):
        b = plan.boundary.get(g)
        parent = go[joints[b].parent] if b else ""
        return (groups[g]["subassembly"] is not None
                or (parent in groups
                    and groups[parent]["subassembly"] is not None)
                or len(groups[g]["members"]) > 1
                or link_spec(g) is not None)

    links_out = [{"link_name": g, "name": info["subassembly"] or g,
                  "collapsed": info["subassembly"] is not None,
                  "member_links": list(info["members"])}
                 for g, info in groups.items()]
    joints_out = []
    for g, b in plan.boundary.items():
        joints_out.append({"name": b, "parent": go[joints[b].parent],
                           "child": g, "type": boundary_type(g),
                           "source_name": b})

    # frames: every collapsed link, and any link with a saved origin
    frame_choices = []
    for g, info in groups.items():
        ls = link_spec(g)
        if info["subassembly"] is None and (ls is None or ls.origin is None):
            continue
        kind, fname = ls.origin if ls is not None and ls.origin else ("", "")
        inst = instances.get(info["subassembly"] or "")
        sub = find_subgraph(subs, inst)
        used = plan.origins.get(g)
        error = _issue_text(plan, g, _FRAME_ISSUES)
        if used is None:
            selection = "manual" if kind else "auto"
        elif g == plan.base_link and not kind:
            selection = "base_link"
        else:
            selection = "manual" if used[2] == "manual" else "auto"
        frame_choices.append({
            "subassembly": info["subassembly"] or g,
            "link_name": g,
            "configured_source": _FRAME_SOURCE_OF_KIND.get(kind, ""),
            "configured_frame_name": fname if kind != "link" else "",
            "configured_origin_link": fname if kind == "link" else "",
            "selected_origin_source": "user" if kind == "link" else "",
            "stale_origin_link": (fname if kind == "link"
                                  and fname not in info["members"] else ""),
            "selected_frame_source": (_FRAME_SOURCE_OF_KIND[used[0]]
                                      if used else ""),
            "selected_frame_name": used[1] if used else "",
            "selection": selection,
            "resolved": used is not None and not error,
            "error": error,
            "origin_links": list(info["members"]),
            "subassembly_coordinate_systems": sorted(
                f.name for f in getattr(sub, "coordinate_systems", None)
                or []),
            "top_level_coordinate_systems": top_frames,
        })
    frame_by_link = {c["link_name"]: c for c in frame_choices}

    parent_choices, driver_choices, axis_choices, type_choices = [], [], [], []
    for g, info in groups.items():
        if g == plan.base_link:
            continue
        ls = link_spec(g)
        js = configured_joint(g)
        cands = info.get("candidates", [])
        drivers = set(info.get("drivers", []))
        b = plan.boundary.get(g, "")
        parent = go[joints[b].parent] if b else ""
        by_parent = {}
        for c in cands:
            p = go[joints[c].parent]
            if p != g:
                by_parent.setdefault(p, []).append(c)
        configured_parent = ls.parent if ls is not None and ls.parent else ""
        if len(by_parent) > 1 or configured_parent:
            parent_choices.append({
                "subassembly": info["subassembly"] or g, "link_name": g,
                "selected_parent": configured_parent,
                "parents": [{"link": p, "joints": sorted(js_)}
                            for p, js_ in sorted(by_parent.items())],
            })
        source = js.source if js is not None and js.source else ""
        needs_choice = bool(_issue_text(plan, g, _CHOICE_ISSUES))
        if len(cands) > 1 or source or g in plan.promoted or needs_choice:
            driver_choices.append({
                "edge": g, "link_name": g, "parent": parent, "child": g,
                "subassembly": info["subassembly"] or "",
                "selected_driver_joint": source,
                "auto_driver_joint": "" if source else b,
                "effective_driver_joint": b,
                "requires_explicit_selection": needs_choice,
                "candidates": [{
                    "source_joint": c, "joint": c,
                    "parent": go[joints[c].parent],
                    "child": go[joints[c].child],
                    "source_parent": joints[c].parent,
                    "source_child": joints[c].child,
                    "type": joints[c].jtype,
                    "role": "driver" if c in drivers else "boundary",
                    "movable": joints[c].jtype in MOVABLE,
                } for c in cands] + ([{
                    "source_joint": source, "joint": source, "parent": "",
                    "child": "", "source_parent": "", "source_child": "",
                    "type": "", "role": "stale", "movable": False,
                }] if source and source not in cands else []),
            })
        if not b or not touches_collapsed(g):
            continue
        jtype = boundary_type(g)
        ref = js.axis_reference if js is not None and js.axis_reference \
            else ""
        applies = jtype in MOVABLE
        axis_error = _issue_text(plan, g, _AXIS_ISSUES)
        if applies or ref:
            axis_choices.append({
                "edge": g, "parent": parent, "child": g, "joint_type": jtype,
                "applies": applies,
                "configured_source": "top_level_reference_axis" if ref else "",
                "configured_axis_name": ref,
                "selected_axis_source": ("" if axis_error else
                                         "top_level_reference_axis" if ref
                                         else "normal_joint"),
                "selected_axis_name": ref or b,
                "normal_source_joint": b,
                "selection": "manual" if ref else "default",
                "resolved": not axis_error, "error": axis_error,
                "top_level_reference_axes": top_axes,
            })
        resolved = plan.joints.get(g, {})
        type_choices.append({
            "edge": g, "link_name": g, "parent": parent, "child": g,
            "source_joint": b, "source_type": joints[b].jtype,
            "configured_type": js.type if js is not None and js.type else "",
            "type": jtype, "types": list(JOINT_TYPES),
            **{k: resolved.get(k) for k in ("lower", "upper", "effort",
                                             "velocity")},
            **{f"configured_{k}": getattr(js, k) if js is not None else None
               for k in ("lower", "upper", "effort", "velocity")},
            "error": _issue_text(plan, g, _TYPE_ISSUES),
        })

    def joint_row(name):
        j = joints.get(name)
        return {"joint": name, "source_joint": name,
                "parent": go[j.parent] if j else "",
                "child": go[j.child] if j else ""}

    cycle_choices = []
    for issue in plan.issues:
        if issue["code"] not in _LOOP_ISSUES:
            continue
        cands = list(issue.get("candidates") or [])
        cycle_choices.append({
            "links": list(issue.get("links") or [issue.get("link")]),
            "joints": cands, "source_joints": cands,
            "candidates": [joint_row(c) for c in cands],
            "selected_source_joint": "", "stale": False,
        })
    for d in spec.drop_joints:
        cycle_choices.append({
            "links": [], "joints": [d], "source_joints": [d],
            "candidates": [joint_row(d)], "selected_source_joint": d,
            "stale": d not in joints,
        })

    collapsed = []
    for g, info in groups.items():
        row = rows.get(g)
        if row is None:
            continue
        inside = set(info["members"])
        frame = frame_by_link.get(g, {})
        collapsed.append({
            "name": row["name"], "link_name": g, "override": row["mode"],
            "reason": row["reason"], "path": row["path"],
            "member_links": list(info["members"]),
            "member_components": [c.name for c in expanded.components
                                  if c.link_name in inside],
            "internal_joints": [j.name for j in expanded.joints
                                if j.parent in inside and j.child in inside],
            "boundary_joint": plan.boundary.get(g, ""),
            "selected_frame_source": frame.get("selected_frame_source", ""),
            "selected_frame_name": frame.get("selected_frame_name", ""),
            "frame_selection": frame.get("selection", ""),
            "frame_error": frame.get("error", ""),
            "stale_origin_link": frame.get("stale_origin_link", ""),
        })

    issues = list(plan.issues)
    payload = {
        "variant": name,
        "base_link": plan.base_link,
        "links": links_out,
        "joints": joints_out,
        "tree_rows": _tree_rows_payload(plan.base_link, links_out, joints_out),
        "validation": {"ok": plan.ok, "issue_count": len(issues),
                       "issues": issues},
        "collapsed_subassemblies": collapsed,
        "parent_choices": parent_choices,
        "frame_choices": frame_choices,
        "driver_joint_choices": driver_choices,
        "joint_axis_choices": axis_choices,
        "joint_type_choices": type_choices,
        "cycle_break_choices": cycle_choices,
        "canonical_counts": {"links": len(expanded.components),
                             "joints": len(expanded.joints)},
        "preview_counts": {"links": len(groups),
                           "joints": len(plan.boundary)},
        "collapse_plan": {
            "ready_for_urdf": plan.ok,
            "blocking_issue_count": len(plan.errors()),
            "base_link": plan.base_link,
            "joints": [{"name": joint_name(r["name"]),
                        "parent": link_name(r["parent"]),
                        "child": link_name(r["child"]),
                        "type": r["type"], "source_joint": r["name"]}
                       for r in joints_out],
        },
    }
    payload.update(_subassemblies_payload(plan.rows, name, cfg))
    return {"payload": payload, "spec": spec, "plan": plan, "name": name,
            "sensors": sensors, "graph": graph,
            "expanded": expanded, "model": model, "urdf": urdf,
            "mass_only": mass_only, "closures": out.closures,
            "known_links": known, "config": cfg}


def _file_signature(path):
    try:
        st = os.stat(path)
        return (os.path.abspath(path), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (os.path.abspath(path), None, None)


def _variant_preview_cached(pkg_dir, graph, yml_path, yml_txt="",
                            variant="", urdf_rel=None):
    """:func:`_variant_preview` behind a small process-local cache.

    The panel, the tree and the preview robot ask for the same variant in
    quick succession; graph.json + joints.yaml content + variant name key
    the cache.  Callers get their own copy of the payload."""
    from sw2robot.exporter.snapshots import INDEX

    graph_path = os.path.join(pkg_dir, "graph.json")
    digest = hashlib.sha256((yml_txt or "").encode("utf-8")).hexdigest()
    # the index too: a variant may be built from a saved configuration
    key = (_file_signature(graph_path),
           _file_signature(os.path.join(pkg_dir, INDEX)),
           os.path.abspath(yml_path), digest,
           str(variant or ""), str(urdf_rel or ""))
    with _VARIANT_PREVIEW_CACHE_LOCK:
        cached = _VARIANT_PREVIEW_CACHE.get(key)
    if cached is None:
        cached = _variant_preview(graph, yml_txt, variant, pkg_dir=pkg_dir,
                                  urdf_rel=urdf_rel)
        with _VARIANT_PREVIEW_CACHE_LOCK:
            if len(_VARIANT_PREVIEW_CACHE) >= _VARIANT_PREVIEW_CACHE_MAX:
                _VARIANT_PREVIEW_CACHE.pop(next(iter(_VARIANT_PREVIEW_CACHE)))
            _VARIANT_PREVIEW_CACHE[key] = cached
    out = dict(cached)
    out["payload"] = copy.deepcopy(cached["payload"])
    return out


def _require_variant(pkg_dir, urdf_rel, name):
    """Check that the joint config of the package defines variant ``name``.

    Raises
    ------
    ValueError
        For a package without a CAD graph, or a name the config does not
        define (the message lists the names it does).
    """
    from sw2robot.exporter.variant import variant_names

    if not _cad_mode(pkg_dir):
        raise ValueError(f"--variant {name}: build variants need a CAD "
                         f"package (graph.json); {pkg_dir} has none")
    stem = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, stem + ".joints.yaml")
    txt = ""
    if os.path.exists(yml):
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
    names = variant_names(_yaml_config(txt))
    if name not in names:
        raise ValueError(f"--variant {name}: no variant {name!r} in {yml}; "
                         f"it defines {names}")


def _variant_preview_rel(urdf_rel, name):
    """The served (never written) path of a variant's preview URDF."""
    stem = os.path.splitext(os.path.basename(urdf_rel))[0]
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    return posixpath.join(posixpath.dirname(urdf_rel),
                          f".{stem}.{safe}.variant-preview.urdf")


# ---- variant edits: each validates against the current plan, then changes
# the parsed settings; the handler saves them all at once
def _choice_link(row):
    link = str(row.get("link") or row.get("edge") or row.get("name")
               or "").strip()
    if not link:
        raise ValueError("link required")
    return link


def _edit_link(spec, link):
    from sw2robot.exporter.variant import JointSpec, LinkSpec

    ls = spec.links.setdefault(link, LinkSpec())
    if ls.joint is None:
        ls.joint = JointSpec()
    return ls


def _tidy_spec(spec):
    """Drop empty per-link settings."""
    for link in list(spec.links):
        ls = spec.links[link]
        if ls.joint is not None and not any(
                v is not None for v in vars(ls.joint).values()):
            ls.joint = None
        if not (ls.parent or ls.origin or ls.joint):
            del spec.links[link]


def _apply_mode(spec, preview, row):
    """Set a sub-assembly's mode (the settings it strands are dropped by
    :func:`_drop_stranded_settings`)."""
    from sw2robot.exporter.variant import MODES

    name = str(row.get("name") or "").strip()
    mode = str(row.get("mode") or "").strip()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}")
    if name not in {r["name"] for r in preview["plan"].rows}:
        raise ValueError(f"no CAD sub-assembly '{name}'")
    spec.subassemblies[name] = mode


def _drop_stranded_settings(spec, preview):
    """Drop the settings an edit strands, so the variant still builds.

    An edit to one link or sub-assembly can change what another link's
    settings refer to.  A mode change removes links (a module expanded
    loses its collapsed link, a module collapsed its member links); it, or
    a new driver joint, can change a surviving link's boundary joint, make
    its origin link no member of it, or make it the variant's root.  Left
    in place, those settings name what the variant no longer has, and it
    stops building.  Only settings this edit did not set itself are
    dropped: the user's own choice is kept and reported.

    Parameters
    ----------
    spec : VariantSpec
        The variant after the edit; changed in place.
    preview : dict
        :func:`_variant_preview` of the variant before the edit.
    """
    from sw2robot.exporter.variant import LinkSpec, plan_variant

    before = preview["plan"]
    old_links = preview["spec"].links
    after = plan_variant(preview["expanded"], preview["graph"], spec,
                         preview["config"])

    def codes(plan, link):
        return {i["code"] for i in plan.issues if i.get("link") == link}

    removed = set(before.groups) - set(after.groups)
    for link in removed:
        spec.links.pop(link, None)
    for link, ls in spec.links.items():
        old = old_links.get(link, LinkSpec())
        if ls.parent in removed and ls.parent == old.parent:
            ls.parent = None
        new_codes = codes(after, link) - codes(before, link)
        if ls.joint is not None and ls.joint == old.joint and (
                before.boundary.get(link) != after.boundary.get(link)
                or "root_link_joint" in new_codes):
            ls.joint = None
        if (ls.parent is not None and ls.parent == old.parent
                and "root_link_joint" in new_codes):
            ls.parent = None
        if (ls.origin is not None and ls.origin == old.origin
                and "invalid_origin_link" in new_codes):
            ls.origin = None


def _drop_root_variant_settings(doc, graph):
    """Drop the parent and joint settings of each build variant's root link
    from ``doc`` (a JointsDoc, edited in place), after a re-root
    (``/api/set_base``).

    A link that becomes a variant's root has no parent and no boundary joint,
    so such settings fail the variant (``root_link_joint``), and the panel
    offers no row to clear them.  A variant that does not plan is left as it
    is: its own errors already say why.

    Returns
    -------
    list of str
        The ``<variant>: <link>`` entries dropped.
    """
    from sw2robot.exporter.variant import VariantError, variant_names

    dropped = []
    for name in variant_names(_yaml_config(doc.text)):
        try:
            preview = _variant_preview(graph, doc.text, name)
        except VariantError:
            continue
        root = preview["plan"].base_link
        ls = preview["spec"].links.get(root)
        if ls is None or (ls.parent is None and ls.joint is None):
            continue
        spec = copy.deepcopy(preview["spec"])
        spec.links[root].parent = None
        spec.links[root].joint = None
        _tidy_spec(spec)
        _save_variant_yaml(doc, name, spec, graph, preview["known_links"])
        dropped.append(f"{name}: {root}")
    return dropped


def _move_link_frame_settings(doc, graph, before, meshes_dir=None):
    """Re-express the poses joints.yaml gives in a link's frame after a
    re-root (``/api/set_base``) moved that frame: each ``collision:``
    primitive, each ``ports:`` entry, each ``gazebo_sensors:`` pose and
    each ``inertial:`` centre of mass and inertia.

    A link's frame sits at the joint above it, so the links between the new
    root and the old one get new frames while their parts stay where they
    are.  A pose kept as written would then sit somewhere else on the part.
    Each one is turned into the new frame, as a build variant does when it
    moves a link frame (:func:`sw2robot.exporter.variant.variant_model`).
    An entry whose key, ``parent:`` or ``link:`` would name another link
    after the re-root (the root's ``base_link`` name moves to the new root)
    is pointed at its link's key.

    Parameters
    ----------
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml after the re-root; edited in place.
    graph : sw2robot.exporter.state.GraphState
    before : dict
        The joint config before the re-root.
    meshes_dir : str, optional
        The package's meshes, as the build is given them (a mirrored limb
        and a copy mated through another feature depend on them).

    Returns
    -------
    list of str
        What was moved: ``collision <key>`` / ``port <i>`` /
        ``sensor <name>`` / ``inertial <key>``.
    """
    import io

    import numpy as np

    from sw2robot.exporter import collision as C
    from sw2robot.exporter.geometry import matrix_to_xyz_rpy
    from sw2robot.exporter.jointsdoc import Flow, format_number
    from sw2robot.exporter.linkref import model_index
    from sw2robot.exporter.model import build_model, resolve_ports
    from sw2robot.exporter.ros_export import move_gz_sensor
    from sw2robot.exporter.variant import _pose_matrix, link_frames

    after = doc.data or {}
    if not any(after.get(k) for k in (C.COLLISION_KEY, "ports",
                                      "gazebo_sensors", "inertial")):
        return []
    with contextlib.redirect_stdout(io.StringIO()):  # model log
        mb = build_model(graph, config=before, meshes_dir=meshes_dir)
        ma = build_model(graph, config=after, meshes_dir=meshes_dir)
    fb, fa = link_frames(mb), link_frames(ma)
    ib = model_index(mb, before.get("link_names"))
    ia = model_index(ma, after.get("link_names"))

    def moved(link):
        """New frame from old for ``link``, None where it did not move."""
        if link not in fb or link not in fa:
            return None
        T = np.linalg.inv(fa[link]) @ fb[link]
        return None if np.allclose(T, np.eye(4), atol=1e-12) else T

    out = []
    raw = after.get(C.COLLISION_KEY)
    if isinstance(raw, dict):
        entries, changed = {}, False
        for key, entry in raw.items():
            link = ib.match(str(key)).key
            if link not in fb:
                entries[key] = entry
                continue
            new_key = key if ia.match(str(key)).key == link else link
            T = moved(link)
            if T is not None:
                entry = C.parse_link_collision(
                    entry, f"{C.COLLISION_KEY}.{key}").moved(T).to_config()
            if T is not None or new_key != key:
                changed = True
                out.append(f"collision {key}")
            entries[new_key] = entry
        if changed:
            doc.set_section(C.COLLISION_KEY, entries)

    def fmt(v):
        return Flow([format_number(float(x), ".6g") for x in v])

    for i, port in enumerate(after.get("ports") or []):
        if not isinstance(port, dict):
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            was = resolve_ports(mb.components, [port], index=ib)
            now = resolve_ports(ma.components, [port], index=ia)
        if not was:
            continue
        link = was[0].parent_link
        T = moved(link)
        if T is not None:
            xyz, rpy = matrix_to_xyz_rpy(
                T @ _pose_matrix(was[0].xyz, was[0].rpy))
            doc.set_value(("ports", i, "xyz"), fmt(xyz))
            doc.set_value(("ports", i, "rpy"), fmt(rpy))
        if not now or now[0].parent_link != link:
            ref = "parent" if "parent" in port else "link"
            doc.set_value(("ports", i, ref), link)
        if T is not None or not now or now[0].parent_link != link:
            out.append(f"port {i}")

    sensors = after.get("gazebo_sensors")
    for i, entry in enumerate(sensors if isinstance(sensors, list) else []):
        if not isinstance(entry, dict) or entry.get("link") is None:
            continue
        # a sensor on a port's frame link rides that port, handled above
        ref = str(entry["link"])
        link = ib.match(ref).key
        if link not in fb:
            continue
        T = moved(link)
        if T is not None:
            doc.set_value(("gazebo_sensors", i, "pose"),
                          fmt(move_gz_sensor(entry, ref, T)["pose"]))
        repoint = ia.match(ref).key != link
        if repoint:
            doc.set_value(("gazebo_sensors", i, "link"), link)
        if T is not None or repoint:
            out.append(f"sensor {entry.get('name', i)}")

    raw = after.get("inertial")
    if isinstance(raw, dict):
        from sw2robot.exporter.mass_model import (
            INERTIA_FIELDS,
            link_inertial,
        )
        comp_of = {c.link_name: c for c in mb.components}
        pkg_dir = os.path.dirname(meshes_dir) if meshes_dir else None
        entries, changed = {}, False
        for key, entry in raw.items():
            link = ib.match(str(key)).key
            if link not in fb or not isinstance(entry, dict):
                entries[key] = entry
                continue
            new_key = key if ia.match(str(key)).key == link else link
            T = moved(link)
            if T is not None and ("com" in entry or any(
                    k in entry for k in INERTIA_FIELDS)):
                # the values the entry gives, the rest as built
                with contextlib.redirect_stdout(io.StringIO()):
                    info = link_inertial(comp_of[link], pkg_dir,
                                         before.get("density"))
                entry = dict(entry)
                if "com" in entry:
                    entry["com"] = fmt((T @ np.append(info["com"], 1.0))[:3])
                R = T[:3, :3]
                if any(k in entry for k in INERTIA_FIELDS) and not np.allclose(
                        R, np.eye(3), atol=1e-12):
                    # a turned frame mixes the entries: write all six
                    ixx, ixy, ixz, iyy, iyz, izz = info["inertia"]
                    tensor = R @ np.array([[ixx, ixy, ixz], [ixy, iyy, iyz],
                                           [ixz, iyz, izz]]) @ R.T
                    for k, (r, c) in zip(INERTIA_FIELDS,
                                         ((0, 0), (0, 1), (0, 2), (1, 1),
                                          (1, 2), (2, 2))):
                        entry[k] = format_number(float(tensor[r, c]), ".6g")
            if entry is not raw[key] or new_key != key:
                changed = True
                out.append(f"inertial {key}")
            entries[new_key] = entry
        if changed:
            doc.set_section("inertial", entries)
    return out


def _apply_parent(spec, preview, row):
    link = _choice_link(row)
    parent = str(row.get("parent") or "").strip()
    if parent == "auto":
        parent = ""
    choices = {c["link_name"]: c for c in preview["payload"]["parent_choices"]}
    if parent and parent not in {
            p["link"] for p in choices.get(link, {}).get("parents", [])}:
        raise ValueError(f"'{parent}' is not a parent candidate for {link}")
    _edit_link(spec, link).parent = parent or None


def _apply_frame(spec, preview, row):
    link = _choice_link(row)
    source = str(row.get("source") or "origin_link").strip()
    frame_name = str(row.get("frame_name") or row.get("origin_link")
                     or "").strip()
    if frame_name == "auto":
        frame_name = ""
    kind = _KIND_OF_FRAME_SOURCE.get(source)
    if kind is None:
        raise ValueError("unknown sub-assembly frame source")
    choice = {c["link_name"]: c
              for c in preview["payload"]["frame_choices"]}.get(link)
    if choice is None:
        raise ValueError(f"'{link}' has no coordinate-frame choice")
    allowed = {"origin_link": choice["origin_links"],
               "subassembly_coordinate_system":
                   choice["subassembly_coordinate_systems"],
               "top_level_coordinate_system":
                   choice["top_level_coordinate_systems"]}[source]
    if kind != "link" and not frame_name:
        raise ValueError("coordinate system name required")
    if frame_name and frame_name not in allowed:
        raise ValueError(f"'{frame_name}' is not a {source} candidate "
                         f"for {link}")
    _edit_link(spec, link).origin = (kind, frame_name) if frame_name else None


def _apply_driver(spec, preview, row):
    link = _choice_link(row)
    source = str(row.get("source_joint") or "").strip()
    if source == "auto":
        source = ""
    choice = {c["edge"]: c for c in
              preview["payload"]["driver_joint_choices"]}.get(link)
    if source and (choice is None or source not in {
            c["source_joint"] for c in choice["candidates"]
            if c["role"] != "stale"}):
        raise ValueError(f"'{source}' is not a boundary joint candidate "
                         f"for {link}")
    _edit_link(spec, link).joint.source = source or None


def _apply_axis(spec, preview, row):
    link = _choice_link(row)
    source = str(row.get("source") or "normal_joint").strip()
    axis_name = str(row.get("axis_name") or "").strip()
    choice = {c["edge"]: c for c in
              preview["payload"]["joint_axis_choices"]}.get(link)
    if choice is None:
        raise ValueError(f"'{link}' has no joint-axis choice")
    if source == "normal_joint":
        _edit_link(spec, link).joint.axis_reference = None
        return
    if source != "top_level_reference_axis":
        raise ValueError("unknown joint axis source")
    if not axis_name:
        raise ValueError("reference axis name required")
    if axis_name not in choice["top_level_reference_axes"]:
        raise ValueError(f"'{axis_name}' is not a top-level reference axis "
                         f"candidate for {link}")
    joint = _edit_link(spec, link).joint
    joint.axis_reference = axis_name
    joint.axis = None       # the reference axis replaces a written one


def _apply_type(spec, preview, row):
    from sw2robot.exporter.variant import JOINT_TYPES

    link = _choice_link(row)
    if link not in {c["edge"] for c in
                    preview["payload"]["joint_type_choices"]}:
        raise ValueError(f"'{link}' has no joint-type choice")
    jtype = str(row.get("type") or "").strip()
    if jtype == "auto":
        jtype = ""
    if jtype and jtype not in JOINT_TYPES:
        raise ValueError(f"joint type must be one of {list(JOINT_TYPES)}")
    joint = _edit_link(spec, link).joint
    joint.type = jtype or None
    # a limit the row leaves out is kept (the panel edits only lower and
    # upper; effort and velocity written in the joints.yaml stay); one sent
    # empty is cleared
    for key in ("lower", "upper", "effort", "velocity"):
        if key not in row:
            continue
        value = row[key]
        if value is None or value == "":
            setattr(joint, key, None)
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a number") from None
        if not math.isfinite(number):
            raise ValueError(f"{key} must be a finite number")
        setattr(joint, key, number)
    if (joint.lower is not None and joint.upper is not None
            and joint.lower > joint.upper):
        raise ValueError(f"lower {joint.lower:g} is above upper "
                         f"{joint.upper:g}")


def _apply_cycle_break(spec, preview, row):
    source = str(row.get("source_joint") or "").strip()
    previous = str(row.get("previous_source_joint") or "").strip()
    drop = bool(row.get("drop", True))
    target = source or previous
    if not target:
        raise ValueError("source_joint required")
    allowed = set(spec.drop_joints)
    for choice in preview["payload"]["cycle_break_choices"]:
        allowed.update(c["source_joint"] for c in choice["candidates"])
    if target not in allowed:
        raise ValueError(f"'{target}' is not a cycle-break candidate")
    drops = [x for x in spec.drop_joints if x not in (source, previous)]
    if drop and source:
        drops.append(source)
    spec.drop_joints = drops


# the most choices one batch may carry
_MAX_VARIANT_CHOICES = 10000
# POST endpoint -> the edit one request applies
_VARIANT_SINGLE_EDITS = {
    "/api/set_subassembly_mode": _apply_mode,
    "/api/set_subassembly_parent": _apply_parent,
    "/api/set_subassembly_driver_joint": _apply_driver,
    "/api/set_collapsed_driver_joint": _apply_driver,
    "/api/set_subassembly_cycle_break": _apply_cycle_break,
}
# set_collapsed_preview_choices: body list -> the edit each row applies
_VARIANT_BATCH_EDITS = {
    "frames": _apply_frame,
    "drivers": _apply_driver,
    "axes": _apply_axis,
    "types": _apply_type,
}
VARIANT_POSTS = (set(_VARIANT_SINGLE_EDITS)
                 | {"/api/set_subassembly_origin_link",
                    "/api/set_collapsed_preview_choices"})


def _apply_variant_body(path, spec, preview, body):
    """Apply one variant POST to ``spec`` (validated against ``preview``);
    returns the counts to report.  All rows of a batch are validated before
    the caller saves anything, so a batch applies entirely or not at all."""
    if path == "/api/set_subassembly_origin_link":
        _apply_frame(spec, preview, {**body, "source": "origin_link"})
        _drop_stranded_settings(spec, preview)
        return {}
    if path in _VARIANT_SINGLE_EDITS:
        _VARIANT_SINGLE_EDITS[path](spec, preview, body)
        _drop_stranded_settings(spec, preview)
        return {}
    lists = {key: body.get(key) or [] for key in _VARIANT_BATCH_EDITS}
    if not all(isinstance(rows, list) for rows in lists.values()):
        raise ValueError(f"{', '.join(lists)} must be lists")
    if sum(len(rows) for rows in lists.values()) > _MAX_VARIANT_CHOICES:
        raise ValueError("too many variant choices")
    for key, rows in lists.items():
        seen = set()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"each {key} choice must be a map")
            link = _choice_link(row)
            if link in seen:
                raise ValueError(f"duplicate {key} choice for '{link}'")
            seen.add(link)
            _VARIANT_BATCH_EDITS[key](spec, preview, row)
    _drop_stranded_settings(spec, preview)
    return {f"{key}_applied": len(rows) for key, rows in lists.items()}


def _tree_rows_payload(base_link, links, joints):
    """Flatten a link/joint tree into display rows for preview UIs."""
    link_info = {l["link_name"]: l for l in links}
    by_parent = {}
    child_links = set()
    for j in joints:
        by_parent.setdefault(j["parent"], []).append(j)
        child_links.add(j["child"])
    for rows in by_parent.values():
        rows.sort(key=lambda j: (j["child"], j["name"]))

    roots = []
    if base_link in link_info:
        roots.append(base_link)
    roots.extend(sorted(ln for ln in link_info
                        if ln not in child_links and ln != base_link))

    out, seen = [], set()

    def walk(link, depth, parent=None, joint=None):
        if link in seen:
            return
        seen.add(link)
        info = link_info.get(link, {})
        out.append({
            "link": link,
            "name": info.get("name", link),
            "depth": depth,
            "parent": parent,
            "joint": joint.get("name") if joint else None,
            "source_joint": joint.get("source_name") if joint else None,
            "joint_type": joint.get("type") if joint else "root",
            "collapsed": bool(info.get("collapsed")),
            "member_links": info.get("member_links", []),
            "root": joint is None,
        })
        for child_joint in by_parent.get(link, []):
            walk(child_joint["child"], depth + 1, link, child_joint)

    for root in roots:
        walk(root, 0)
    for link in sorted(link_info):
        if link not in seen:
            walk(link, 0)
    return out


def _row_by_child(doc, child, live=None):
    """The last ``joints:`` row of ``doc`` whose child is ``child`` (as the
    row spells it), or None.

    With ``live`` (the positions of the rows the build makes a joint of,
    :func:`_live_rows`), a row that is not one of them is None too: its
    parent is gone (excluded, say) and the build skips it ("did not match
    links"), so an edit saved in it would answer as applied and change
    nothing.
    """
    row = doc.row(child=child) if child else None
    if row is None or live is None:
        return row
    return row if row.index in live else None


def _live_rows(pkg_dir, yml_txt):
    """The positions in ``joints:`` of the rows the model built from
    ``pkg_dir``'s graph.json with the joints.yaml text ``yml_txt`` makes a
    joint of (``Joint.row``), or None without a graph.json (then every
    row counts)."""
    import io as _sio

    gj = os.path.join(pkg_dir, "graph.json")
    if not os.path.exists(gj):
        return None
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import GraphState

    with contextlib.redirect_stdout(_sio.StringIO()):  # model log
        model = build_model(GraphState.load(gj),
                            config=_yaml_config(yml_txt) or {},
                            meshes_dir=os.path.join(pkg_dir, "meshes"))
    return {j.row for j in model.joints if j.row is not None}


def _flip_joint_in_yaml(doc, child, joint_names, live=None):
    """Toggle ``flip_axis`` on the row whose child is ``child`` and convert
    what the file stores in the joint's + sense, so the next build
    reverses the joint: axis negated, range swapped and negated, followers'
    mimic re-signed, frame kept.  Self-inverse.

    Parameters
    ----------
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml, edited in place.
    child : str
        The row's ``child:``.
    joint_names : set of str
        The names a follower's ``mimic: joint:`` may use for this joint;
        those followers are re-signed too (see
        :meth:`~sw2robot.exporter.jointsdoc.JointsDoc.reverse_sense`).

    Returns
    -------
    bool
        Whether the row was found.

    Raises
    ------
    sw2robot.exporter.jointsdoc.JointsDocError
        A value to convert is not a plain number.
    """
    row = _row_by_child(doc, child, live)
    if row is None:
        return False
    # and every follower whose master resolves to this row (its id, the
    # pair written the other way round, a display name)
    doc.reverse_sense(row, set(joint_names) | doc.followers(row))
    doc.toggle_flip_axis(row)
    return True


class _UnsavedJointEdit(ValueError):
    """A joint edit joints.yaml has no row to keep (a joint ``mirror_limbs:``
    generates); the editor refuses it with HTTP 409, as it refuses such a
    limit, physics or mimic edit (:func:`_unsaved_joint_edits`)."""


def _flip_in_package_yaml(doc, urdf_txt, joint_name, pkg_dir=None,
                          live=None):
    """Record a flip of the served URDF's movable joint ``joint_name`` in
    ``doc`` (see :func:`_flip_joint_in_yaml`); nothing for a fixed joint or
    one the URDF does not have.  Raises :class:`_UnsavedJointEdit` for a
    movable joint that has no row to record the flip in."""
    m = re.search(r'<joint\b[^>]*\bname="' + re.escape(joint_name)
                  + r'"[^>]*>(.*?)</joint>', urdf_txt, re.DOTALL)
    if not m:
        return
    head = m.group(0)[:m.group(0).index(">") + 1]
    tm = re.search(r'\btype="([^"]*)"', head)
    cm = re.search(r'<child\b[^>]*\blink="([^"]*)"', m.group(1))
    if not cm or not tm or tm.group(1) not in ("revolute", "continuous",
                                                "prismatic", "planar"):
        return
    child = package_names(doc.text, pkg_dir).link_row_refs.get(
        cm.group(1), cm.group(1))
    key = package_names(doc.text).joint_keys.get(joint_name, joint_name)
    if not _flip_joint_in_yaml(doc, child, {joint_name, key}, live):
        # flipping only the URDF would be undone by the next rebuild
        raise _UnsavedJointEdit(f"'{joint_name}' has no joints.yaml entry "
                                f"(child '{child}'), so its flip could not "
                                f"be saved")


def _model_parts(pkg_dir, txt):
    """The names a ``base:`` can give: each part's component and link name
    in the model built from ``pkg_dir``'s graph.json with the joints.yaml
    text ``txt`` (the parts of an expanded sub-assembly included).

    Returns
    -------
    set of str
    """
    import io as _sio

    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import GraphState

    gs = GraphState.load(os.path.join(pkg_dir, "graph.json"))
    with contextlib.redirect_stdout(_sio.StringIO()):  # model log
        model = build_model(gs, config=_yaml_config(txt) or {},
                            meshes_dir=os.path.join(pkg_dir, "meshes"))
    # a mirrored limb's copy is made by the build, not a part
    parts = [c for c in model.components
             if not getattr(c, "mirrored_from", None)]
    return {c.name for c in parts} | {c.link_name for c in parts}


class _MirrorPlaneMoved(ValueError):
    """No plane of the new root frame is a mirrored limb's plane
    (:func:`_keep_mirror_planes`)."""


# /api/set_root_pose writes root_rpy / root_xyz with 6 significant digits, so
# a quarter turn comes back as 1.5708, 3.7e-6 rad off: the same plane after a
# root frame change is the same to this much
_ROOT_POSE_PLANE_ATOL = 1e-4


def _keep_mirror_planes(graph_path, before, doc, instead="keep the base",
                        atol=1e-6):
    """Keep each ``mirror_limbs:`` limb reflected through the same plane
    after a re-root (``/api/set_base``), a root frame change
    (``/api/set_root_pose``), or an edit that changes the root as a side
    effect: an SW2URDF mode (``/api/set_sw2urdf_mode``) roots the robot at
    the add-in's root link in its authored frame, and without a ``base:``
    an exclusion (``/api/set_exclude``) can move the root to another part.

    A limb is reflected through a plane of the base link's frame
    (``plane: xz | yz | xy``, :data:`sw2robot.exporter.limb_mirror.PLANES`).
    A re-root gives the robot another base link, whose frame is that part's
    own, and ``root_rpy`` / ``root_xyz`` turn and shift that frame, so the
    same name would mean another plane and the copy would move.
    Each entry gets the name of the new base link's plane that is the same
    plane in the assembly.

    Parameters
    ----------
    graph_path : str
        The package's graph.json.
    before : dict
        The joint config before the edit.
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml after the edit; edited in place.
    instead : str
        What the refusal offers besides turning the limb off.
    atol : float
        How close two reflections are to be the same plane.

    Returns
    -------
    list of str
        ``<root>: <old> -> <new>`` for each renamed plane.

    Raises
    ------
    _MirrorPlaneMoved
        When no plane of the new base link is the limb's plane.
    ValueError
        When the joints.yaml before or after the edit does not build.
    """
    import io as _sio

    import numpy as np

    from sw2robot.exporter.limb_mirror import DEFAULT_PLANE, PLANES
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import GraphState
    from sw2robot.exporter.variant import link_frames

    after = doc.data or {}
    specs = after.get("mirror_limbs") or []
    if not any(isinstance(s, dict) for s in specs):
        return []
    gs = GraphState.load(graph_path)
    with contextlib.redirect_stdout(_sio.StringIO()):  # model log
        meshes_dir = os.path.join(os.path.dirname(graph_path), "meshes")
        mb = build_model(gs, config=before, meshes_dir=meshes_dir)
        ma = build_model(gs, config=after, meshes_dir=meshes_dir)
    old = link_frames(mb)[mb.base_link]
    new = link_frames(ma)[ma.base_link]

    def reflection(frame, plane):
        """The plane ``plane`` of ``frame`` as a reflection of the
        assembly."""
        S = np.diag([*PLANES[plane], 1.0])
        return frame @ S @ np.linalg.inv(frame)

    renamed = []
    for i, spec in enumerate(specs):
        if not isinstance(spec, dict):
            continue
        plane = str(spec.get("plane") or DEFAULT_PLANE).lower()
        if plane not in PLANES:
            continue       # the build reports it and skips the limb
        want = reflection(old, plane)
        same = [p for p in sorted(PLANES)
                if np.allclose(reflection(new, p), want, atol=atol)]
        if not same:
            raise _MirrorPlaneMoved(
                f"mirror_limbs: the limb from '{spec.get('root')}' is "
                f"reflected through the base link's {plane} plane, and no "
                f"plane of the new base link '{ma.base_link}' is that "
                f"plane, so the copy would move.  Turn that mirrored limb "
                f"off first, or {instead}")
        if plane in same:
            continue
        doc.set_value(("mirror_limbs", i, "plane"), same[0])
        renamed.append(f"{spec.get('root')}: {plane} -> {same[0]}")
    return renamed


def _mirrored_limb_holding(pkg_dir, txt, link):
    """The ``mirror_limbs:`` limb (its root link) that has ``link`` in it,
    or None.

    A limb is its root and every link below it in the model built from
    ``pkg_dir``'s graph.json and the joints.yaml text ``txt``.  Making one
    of those links the root turns the limb's root row around, and the limb
    would then hang everything else of the robot below it.  This is refused
    whatever the planes: a link whose origin lies on the mirror plane keeps
    the plane (:func:`_keep_mirror_planes`), and the copy would still
    reflect the whole robot.

    Parameters
    ----------
    pkg_dir : str
    txt : str
    link : str
        A part's component or link name.

    Returns
    -------
    str or None
    """
    import io as _sio

    from sw2robot.exporter.limb_mirror import subtree_links
    from sw2robot.exporter.linkref import model_index
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import GraphState

    cfg = _yaml_config(txt)
    specs = [s for s in cfg.get("mirror_limbs") or [] if isinstance(s, dict)]
    if not specs:
        return None
    gs = GraphState.load(os.path.join(pkg_dir, "graph.json"))
    with contextlib.redirect_stdout(_sio.StringIO()):  # model log
        model = build_model(gs, config=cfg,
                            meshes_dir=os.path.join(pkg_dir, "meshes"))
    key = next((c.link_name for c in model.components
                if link in (c.name, c.link_name)), None)
    if key is None:
        return None
    index = model_index(model, cfg.get("link_names"))
    for spec in specs:
        root = index.match(str(spec.get("root"))).key
        if root and key in subtree_links(model.joints, root):
            return root
    return None


def _reroot_rows(graph_path, doc, path):
    """Reverse the rows a re-root turns around, keeping each joint.

    Each row on ``path`` goes through
    :meth:`~sw2robot.exporter.jointsdoc.JointsDoc.reverse_row`: its ends
    swap, its joint id is pinned with ``name:`` (so ``joint_names:``, a
    follower's ``mimic: joint:`` and ``joint_reviewed:`` keep their joint,
    and the URDF name stays), and its range and mimic are converted for
    ``-q`` unless the build orients the joint's axis for its child.  Which
    one applies is read from the model built from the text before the
    re-root (``Joint.axis_follows_child``).  A row whose axis the build runs
    through its child's origin (``axis_dir:`` without ``axis_point:``) gets
    the joint's point from that model written as ``axis_point:``, so the
    axis stays where it was when the child changes.

    Parameters
    ----------
    graph_path : str or None
        The package's graph.json; None outside CAD mode, where no axis is
        known to follow its child.
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml before the re-root; edited in place.
    path : list of tuple of str
        The rows to reverse, as their ``(parent, child)``.

    Returns
    -------
    tuple
        ``(reversed, converted)``: how many rows were reversed, and the
        URDF names of the joints whose stored range or mimic was turned
        around.

    Raises
    ------
    sw2robot.exporter.jointsdoc.JointsDocError
        On a value the conversion cannot edit (not a plain number), or a
        row without both ends.
    """
    import contextlib
    import io as _sio

    from sw2robot.exporter.jointref import JointIndex, pair_key

    link_of, joints, frames = {}, [], {}
    names = (doc.data or {}).get("joint_names")
    names = names if isinstance(names, dict) else {}
    display = JointIndex.from_rows((doc.data or {}).get("joints") or [],
                                   names).resolve_map(names, "joint_names",
                                                      report=None)
    if graph_path:
        from sw2robot.exporter.model import build_model
        from sw2robot.exporter.state import GraphState

        gs = GraphState.load(graph_path)
        for c in gs.components:
            link_of[c.name] = c.link_name
            link_of[c.link_name] = c.link_name
        with contextlib.redirect_stdout(_sio.StringIO()):  # model log
            model = build_model(
                gs, config=doc.data or {},
                meshes_dir=os.path.join(os.path.dirname(graph_path),
                                        "meshes"))
        joints = model.joints
        display = model.joint_names
        # where each joint is: a row whose axis runs through its child's
        # origin keeps its axis there when the child changes
        from sw2robot.exporter.variant import link_frames

        frames = link_frames(model)

    def model_joint(row):
        """The model's joint built from ``row`` (``Joint.row``), else the
        one with its id, else the one at its child's or its parent's link
        (a row end naming a sub-assembly the build expanded binds to one
        of its parts)."""
        rid = str(row.name) if row.name else pair_key(
            link_of.get(str(row.parent), str(row.parent)),
            link_of.get(str(row.child), str(row.child)))
        for want in (lambda j: j.row == row.index,
                     lambda j: j.name == rid,
                     lambda j: j.child == link_of.get(str(row.child)),
                     lambda j: j.parent == link_of.get(str(row.parent))):
            hits = [j for j in joints if want(j)]
            if len(hits) == 1:
                return hits[0]
        return None

    count, converted = 0, []
    for parent, child in path:
        row = next((r for r in doc.rows() if str(r.parent) == parent
                    and str(r.child) == child), None)
        if row is None:
            continue
        jm = model_joint(row)
        # each end as the model spells the id of a row without `name:`:
        # the identity the build decided for the row (an end naming an
        # expanded sub-assembly counts as its link, not the part bound)
        ident = jm.identity if jm is not None else None
        if (ident is not None and ident.parent is not None
                and jm.row == row.index):
            ends = {parent: ident.parent, child: ident.child}
        else:
            ends = {parent: jm.parent, child: jm.child} if jm else {}

        def key_of(a, b, ends=ends):
            return pair_key(ends.get(str(a), link_of.get(str(a), str(a))),
                            ends.get(str(b), link_of.get(str(b), str(b))))

        jid = str(row.name) if row.name else key_of(parent, child)
        stored = (("lower" in row.data or "upper" in row.data
                   or isinstance(row.data.get("mimic"), dict))
                  or bool(doc.followers(row)))
        frame = frames.get(jm.child) if jm else None
        if doc.reverse_row(row, axis_follows_child=bool(
                jm and jm.axis_follows_child), key_of=key_of,
                axis_point=None if frame is None else frame[:3, 3]) \
                and stored:
            converted.append(display.get(jid) or jid)
        count += 1
    return count, converted


def _port_names(doc):
    """``[(link name, joint name)]`` of each ``ports:`` entry of ``doc``,
    named as the URDF writer names them (``urdf_writer._port_xml``): the
    entry's ``name`` (default ``dummy_link``, ``dummy_link2``, ...) and its
    ``joint_name`` (default ``dummy_joint`` plus the link name's suffix)."""
    out = []
    for i, p in enumerate((doc.data or {}).get("ports") or []):
        p = p if isinstance(p, dict) else {}
        name = str(p.get("name") or ("dummy_link" if i == 0
                                     else f"dummy_link{i + 1}"))
        suffix = (name[len("dummy_link"):] if name.startswith("dummy_link")
                  else "_" + name)
        out.append((name, str(p.get("joint_name") or "dummy_joint" + suffix)))
    return out


def _port_named(doc, kind, name):
    """The position in ``ports:`` of the port whose link (``kind`` link) or
    joint (``kind`` joint) the URDF names ``name``, or None."""
    at = 0 if kind == "link" else 1
    return next((i for i, names in enumerate(_port_names(doc))
                 if names[at] == name), None)


def _rename_port(doc, i, kind, new):
    """Give port ``i``'s link or joint the name ``new`` (None: back to the
    default) in its ``ports:`` entry.  Renaming the link keeps the joint's
    name: a joint named after the link by default is written out first."""
    if kind == "link":
        if new is not None and not ((doc.data or {}).get("ports")[i]
                                    or {}).get("joint_name"):
            doc.set_value(("ports", i, "joint_name"), _port_names(doc)[i][1])
        key = "name"
    else:
        key = "joint_name"
    if new is None:
        if doc.has(("ports", i, key)):
            doc.delete(("ports", i, key))
    else:
        doc.set_value(("ports", i, key), new)


def _repoint_mimic_masters(doc, names):
    """Rewrite each row's ``mimic: joint:`` master found in ``names``.

    The editor stores a mimic's master by joint key, which a rename does not
    change.  An older config may still hold the master's URDF (display) name;
    this turns such a value into the key before a rename or a reset moves the
    display name away from it.  Block and flow ``mimic:`` alike; only the
    master's value is rewritten.

    Parameters
    ----------
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml, edited in place.
    names : dict
        Old master name -> new master name.

    Returns
    -------
    int
        How many masters were rewritten.
    """
    from sw2robot.exporter.jointsdoc import JOINTS_KEY

    count = 0
    if not names:
        return count
    for row in doc.rows():
        mimic = row.data.get("mimic") if row.data else None
        if not isinstance(mimic, dict):
            continue
        old = mimic.get("joint")
        if isinstance(old, str) and old in names:
            doc.set_value((JOINTS_KEY, row.index, "mimic", "joint"),
                          str(names[old]))
            count += 1
    return count


def _set_mimic_yaml(doc, child, master, multiplier, offset, clear, poly=None,
                    live=None):
    """Set or remove the ``mimic:`` of the row whose ``child:`` is the
    component ``child``.

    ``master`` is stored verbatim: give the driver's joint key
    (``parent__child``, the key ``joint_names:`` uses), which the build maps
    to the emitted name, so the reference follows the driver through a
    rename.  An existing mimic (block or flow) is updated in place; a new
    one goes after the row's ``type:`` / limits.

    Parameters
    ----------
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml, edited in place.
    child : str
        The row's ``child:``.
    master : str
        The driver's joint key.
    multiplier, offset : float
        ``q = multiplier * q_master + offset``.
    clear : bool
        Remove the row's mimic instead.
    poly : sequence of float, optional
        Polynomial coefficients, highest power first.

    Returns
    -------
    bool
        Whether the row was found.
    """
    row = _row_by_child(doc, child, live)
    if row is None:
        return False
    if clear or not master:
        doc.clear_mimic(row)
    else:
        doc.set_mimic(row, master, multiplier, offset,
                      poly=list(poly) if poly else None)
    return True


def _rot_z_to(zdir):
    """3x3 minimal (shortest-arc) rotation taking +Z onto ``unit(zdir)``: an
    already +Z-aligned vector yields identity, an antiparallel one a 180° flip
    about X.  Shared by the root align (/api/set_root_pose) and ports."""
    import numpy as np
    from skrobot.coordinates.math import rotation_matrix_from_vectors
    z = np.asarray(zdir, float)
    nz = np.linalg.norm(z)
    if nz < 1e-12:
        return np.eye(3)
    z = z / nz
    # keep the historical antiparallel choice (flip about X; skrobot would
    # pick a flip about Y) so existing port/root frames reproduce exactly
    if z[2] < -1.0 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])
    return rotation_matrix_from_vectors([0.0, 0.0, 1.0], z)


def _zdir_to_rpy(zdir):
    """``_rot_z_to`` expressed as roll/pitch/yaw, for a port's fixed-joint
    origin (+Z = outgoing connector axis)."""
    import numpy as np

    from sw2robot.exporter.geometry import matrix_to_xyz_rpy
    M = np.eye(4)
    M[:3, :3] = _rot_z_to(zdir)
    _, rpy = matrix_to_xyz_rpy(M)
    return list(rpy)


def _parse_urdf(pkg_dir, urdf_rel):
    """Parse the served URDF via the editor's one canonical parser
    (``parse_urdf_content``) -- the same code path ``core.load_module`` uses --
    so link/joint listing and root-link detection don't drift between the
    server and the rest of the editor.  Returns the parsed dict or None."""
    from skrobot.urdf.ros_config import parse_urdf_content
    try:
        with open(os.path.join(pkg_dir, urdf_rel), encoding="utf-8") as f:
            return parse_urdf_content(f.read())
    except Exception:
        return None


def _unsaved_joint_edits(pkg_dir, urdf_rel, children, what):
    """The joint edits joints.yaml has no row to keep, and why.

    The limit, physics and mimic edits keep the value in the joint's
    joints.yaml row and rebuild.  A joint without a row (one
    ``mirror_limbs:`` generates) has nowhere to keep it, so such an edit is
    refused with this message, as a flip is (:func:`_flip_in_package_yaml`).

    Parameters
    ----------
    pkg_dir, urdf_rel : str
        The package and its served URDF.
    children : list of str
        The URDF child links of the edits whose joints.yaml part found no
        row.
    what : str
        What the edit sets ("limits", "physics", "mimic").

    Returns
    -------
    dict
        ``{child: message}`` for each of ``children`` that is a joint of the
        served URDF; the others are simply not matched.
    """
    parsed = _parse_urdf(pkg_dir, urdf_rel)
    by_child = {j["child_link"]: j["name"]
                for j in (parsed or {}).get("joints", [])}
    return {c: f"'{by_child[c]}' has no joints.yaml entry (child '{c}'), "
               f"so its {what} could not be saved"
            for c in children if c in by_child}


def _joint_type_refusal(pkg_dir, urdf_rel, children, allowed, what):
    """Why an edit cannot apply to the joints of ``children``, or None.

    A range belongs to a revolute or prismatic joint and the actuator and
    physics fields to a movable one; joints.yaml would keep the value in
    the row of a joint of another type while the served URDF has no place
    for it, so the edit is refused before anything is written.

    Parameters
    ----------
    pkg_dir, urdf_rel : str
        The package and its served URDF.
    children : list of str
        The URDF child links the edit names.
    allowed : tuple of str
        The joint types the edit applies to.
    what : str
        What the edit sets ("a range", "physics").

    Returns
    -------
    str or None
        The message; None when every joint found has an allowed type
        (children with no joint are left to be reported as not matched).
    """
    parsed = _parse_urdf(pkg_dir, urdf_rel)
    by_child = {j["child_link"]: j for j in (parsed or {}).get("joints", [])}
    bad = [by_child[c] for c in children
           if c in by_child and by_child[c]["type"] not in allowed]
    if not bad:
        return None
    return "; ".join(f"'{j['name']}' is {j['type']}: {what} needs a "
                     f"{' or '.join(allowed)} joint" for j in bad)


# Optional joint physics: (urdf element, ((urdf attr, payload key), ...)) in
# write order.  Shared by the served-URDF patcher and the joints.yaml patcher so
# both agree on element names, attribute order and the cal_rising/cal_falling ->
# rising/falling mapping.  effort/velocity are handled separately (they live in
# <limit>).  The payload carries the COMPLETE desired physics for the joint:
# a null field clears that attribute (idempotent, so replays converge).
_PHYS_ELEMS = (
    ("dynamics", (("damping", "damping"), ("friction", "friction"))),
    ("safety_controller", (("soft_lower_limit", "soft_lower_limit"),
                           ("soft_upper_limit", "soft_upper_limit"),
                           ("k_position", "k_position"),
                           ("k_velocity", "k_velocity"))),
    ("calibration", (("rising", "cal_rising"), ("falling", "cal_falling"))),
)
_PHYS_KEYS = tuple(k for _tag, pairs in _PHYS_ELEMS for _attr, k in pairs)


def _set_joint_physics_yaml(doc, child, phys, live=None):
    """Make the physics of the row whose ``child:`` is ``child`` equal
    ``phys``, preserving the row's other keys and comments.

    Parameters
    ----------
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml, edited in place.
    child : str
        The row's ``child:``.
    phys : dict
        The COMPLETE desired physics in the editor's flat names
        (``effort``, ``velocity``, ``damping``, ``cal_rising`` ...; see
        :data:`_PHYS_ELEMS`).  A missing or None field removes it; an
        element (``dynamics`` ...) left without a field is removed.

    Returns
    -------
    int
        1 when the row was found, else 0.
    """
    row = _row_by_child(doc, child, live)
    if row is None:
        return 0
    keys = {k: phys.get(k) for k in ("effort", "velocity")}
    for tag, pairs in _PHYS_ELEMS:
        keys[tag] = {a: phys[k] for a, k in pairs
                     if phys.get(k) is not None} or None
    doc.set_physics(row, **keys)
    return 1


def _urdf_names(pkg_dir, urdf_rel, tag):
    """Current ``<link>``/``<joint>`` names in the served URDF (the source of
    truth for what's on screen), for the rename collision check + root detect."""
    parsed = _parse_urdf(pkg_dir, urdf_rel)
    if parsed is None:
        return []
    return [e["name"] for e in parsed["links" if tag == "link" else "joints"]]


def _urdf_root_link(pkg_dir, urdf_rel):
    """The root link name (the link that is never a joint's child)."""
    parsed = _parse_urdf(pkg_dir, urdf_rel)
    return parsed["root_link"] if parsed else None


def _list_packages(root):
    out = []
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root), key=str.lower):
        d = os.path.join(root, name)
        try:
            pkg, _rel = _resolve_package(d)
            out.append({"name": name, "path": pkg})
        except (ValueError, OSError):
            continue
    return out


# undo/redo: every persistent edit is a joints.yaml rewrite, so history is
# simply labelled snapshots of the yaml text, per package
_history = {}     # pkg_dir -> {"undo": [(label, text)], "redo": [...]}


def _hist(pkg_dir):
    return _history.setdefault(pkg_dir, {"undo": [], "redo": []})


def _snapshot(pkg_dir, yml, label):
    try:
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
    except OSError:
        return
    h = _hist(pkg_dir)
    h["undo"].append((label, txt))
    del h["undo"][:-50]
    h["redo"].clear()


class JointsYamlRefused(Exception):
    """An editor write that would have left joints.yaml broken.

    ``do_POST`` answers it with HTTP 409 and the problems; the file is left
    as it was.

    Parameters
    ----------
    problems : list of str
        The problems the write would have introduced.
    """

    def __init__(self, problems):
        super().__init__("; ".join(problems))
        self.problems = list(problems)


def _urdf_joint_names(path):
    """Joint names of the URDF at ``path``; empty when it cannot be read."""
    try:
        with open(path, encoding="utf-8") as f:
            txt = f.read()
    except OSError:
        return set()
    return set(re.findall(r'<joint\b[^>]*?\bname="([^"]*)"', txt))


def _commit_yaml(pkg_dir, yml, new_text, label, urdf_rel=None):
    """Write ``new_text`` to joints.yaml unless it adds a problem.

    The text must load without a duplicate key and pass
    :func:`sw2robot.exporter.jointcfg.validate`.  Only problems the current
    file does not already have count, so a legacy file with one stays
    editable; an edit that introduces one is refused before anything is
    written.  Otherwise the current text goes onto the undo stack
    (:func:`_snapshot`) and ``new_text`` is written.

    Parameters
    ----------
    pkg_dir : str
        The package directory (keys the undo history).
    yml : str
        Path of the joints.yaml.
    new_text : str
        The edited joints.yaml text.
    label : str
        Undo-history label of the edit.
    urdf_rel : str, optional
        The served URDF, relative to ``pkg_dir``.  Its joint names count as
        valid ``mimic`` masters (joints a mirrored limb or an expanded
        sub-assembly adds have no row of their own).

    Raises
    ------
    JointsYamlRefused
        ``new_text`` has a problem the current file does not.
    """
    _check_yaml(pkg_dir, yml, new_text, urdf_rel)
    _snapshot(pkg_dir, yml, label)
    with open_lf(yml) as f:
        f.write(new_text)


def _rebuild(pkg_dir, yml):
    """Build the package with its joints.yaml (the editor's rebuild)."""
    from sw2robot.exporter.export import build
    build(pkg_dir, config_path=yml, check_geometry=False)


def _restore_yaml(pkg_dir, yml, text, history):
    """Put back joints.yaml ``text`` and the undo/redo ``history`` an edit
    found, then rebuild so the served URDF is that file's again.

    Parameters
    ----------
    pkg_dir : str
    yml : str
    text : str
        The joints.yaml text before the edit.
    history : dict
        ``{"undo": [...], "redo": [...]}`` copied before the edit.

    Returns
    -------
    bool
        Whether the restored joints.yaml built.
    """
    with open_lf(yml) as f:
        f.write(text)
    h = _hist(pkg_dir)
    h["undo"][:] = history["undo"]
    h["redo"][:] = history["redo"]
    try:
        _rebuild(pkg_dir, yml)
    except Exception as e:
        print(f"[sw2robot.web] the restored joints.yaml did not build "
              f"either: {e!r}")
        return False
    return True


def _rebuilt_joints(pkg_dir, urdf_rel):
    """The served URDF's joints, by name and by child link.

    The edit handlers judge what they report as applied from this: the URDF
    the build made of the saved joints.yaml, never a value they wrote into
    the URDF themselves.

    Returns
    -------
    (dict, dict)
        ``{joint name: <joint> element}`` and ``{child link: <joint>
        element}``; both empty when the URDF cannot be read.
    """
    import xml.etree.ElementTree as ET

    try:
        root = ET.parse(os.path.join(pkg_dir, urdf_rel)).getroot()
    except (OSError, ET.ParseError):
        return {}, {}
    by_name, by_child = {}, {}
    for j in root.findall("joint"):
        by_name[j.get("name")] = j
        ch = j.find("child")
        if ch is not None:
            by_child[ch.get("link")] = j
    return by_name, by_child


def _urdf_num_eq(text, value):
    """Whether a URDF number attribute ``text`` is ``value`` as the writer
    rounds it (six significant digits, :func:`~sw2robot.exporter.geometry.
    fmt_urdf_num`)."""
    if text is None or value is None:
        return False
    try:
        got = float(text)
    except ValueError:
        return False
    return math.isclose(got, float(value), rel_tol=1e-5, abs_tol=1e-9)


def _limit_in_joint(joint, lower, upper, continuous):
    """Whether ``joint`` has the range an edit asked for."""
    if joint is None:
        return False
    if continuous:
        return joint.get("type") == "continuous"
    lim = joint.find("limit")
    return (lim is not None
            and _urdf_num_eq(lim.get("lower"), _saved_limit(lower))
            and _urdf_num_eq(lim.get("upper"), _saved_limit(upper)))


def _saved_limit(value):
    """``value`` as joints.yaml keeps a range bound
    (:data:`~sw2robot.exporter.jointsdoc.LIMIT_FORMAT`), which is all a rebuilt
    URDF can have of it: comparing the unrounded value would call a small
    bound (|value| < 0.5 or so) not applied."""
    from sw2robot.exporter.jointsdoc import LIMIT_FORMAT, format_number
    if value is None:
        return None
    return float(format_number(value, LIMIT_FORMAT).text)


def _physics_in_joint(joint, phys):
    """Whether ``joint`` has the physics ``phys`` asks for: every field set
    is there with its value, every optional element field cleared (None) is
    absent.  A cleared effort / velocity is the writer's default and is not
    compared."""
    if joint is None:
        return False
    lim = joint.find("limit")
    for key in ("effort", "velocity"):
        v = phys.get(key)
        if v is not None and (lim is None
                              or not _urdf_num_eq(lim.get(key), v)):
            return False
    for tag, pairs in _PHYS_ELEMS:
        el = joint.find(tag)
        for attr, key in pairs:
            v = phys.get(key)
            got = None if el is None else el.get(attr)
            if v is None:
                if got is not None:
                    return False
            elif not _urdf_num_eq(got, v):
                return False
    return True


def _mimic_in_joint(joint, master, multiplier, offset, clear):
    """Whether ``joint`` follows ``master`` as an edit asked (or, with
    ``clear``, follows nothing)."""
    if joint is None:
        return False
    m = joint.find("mimic")
    if clear:
        return m is None
    return (m is not None and m.get("joint") == master
            and _urdf_num_eq(m.get("multiplier", "1"), multiplier)
            and _urdf_num_eq(m.get("offset", "0"), offset))


def _axis_reversed(old, new):
    """Whether axis ``new`` is the non-zero axis ``old`` negated."""
    return (old is not None and new is not None and len(old) == len(new)
            and any(old)
            and all(math.isclose(a, -b, abs_tol=1e-6)
                    for a, b in zip(old, new)))


def _axis_of(joint):
    """The ``<axis xyz>`` of ``joint`` as a tuple of floats, or None."""
    ax = None if joint is None else joint.find("axis")
    if ax is None:
        return None
    try:
        return tuple(float(v) for v in ax.get("xyz", "").split())
    except ValueError:
        return None


def _commit_and_build(pkg_dir, yml, new_text, label, urdf_rel=None,
                      build=None):
    """:func:`_commit_yaml` ``new_text``, then rebuild; when the rebuild
    fails, restore the previous joints.yaml and undo/redo history.

    joints.yaml therefore always holds a config that builds (or the one it
    held before the edit): an edit the build refuses is not kept.

    Parameters
    ----------
    pkg_dir, yml, new_text, label, urdf_rel
        As for :func:`_commit_yaml`.
    build : callable, optional
        The rebuild, called with no argument; the package's plain rebuild
        by default.

    Returns
    -------
    Exception or None
        The rebuild's error, None when it built.

    Raises
    ------
    JointsYamlRefused
        As :func:`_commit_yaml`; or the build refused the edited config
        (a ``ConfigError``: a setting it cannot apply as written, such as
        excluding the part ``base:`` names) while the file before the edit
        built.  Then the edit is at fault, not the server, so it is
        answered as a refusal (HTTP 409) with the build's reason.  A
        ConfigError the file already had is returned like any other build
        error.  joints.yaml is left as it was either way.
    """
    with open(yml, encoding="utf-8") as f:
        old_text = f.read()
    h = _hist(pkg_dir)
    history = {"undo": list(h["undo"]), "redo": list(h["redo"])}
    _commit_yaml(pkg_dir, yml, new_text, label, urdf_rel)
    try:
        if build is None:
            _rebuild(pkg_dir, yml)
        else:
            build()
    except ConfigError as e:
        if _restore_yaml(pkg_dir, yml, old_text, history):
            raise JointsYamlRefused([str(e)]) from e
        return e
    except Exception as e:
        _restore_yaml(pkg_dir, yml, old_text, history)
        return e
    return None


def _check_yaml(pkg_dir, yml, new_text, urdf_rel=None):
    """Refuse ``new_text`` if it adds a problem to joints.yaml; write nothing.

    The check :func:`_commit_yaml` makes, for a handler that must know the
    edit will be kept before it changes anything else.

    Parameters
    ----------
    pkg_dir : str
        The package directory.
    yml : str
        Path of the joints.yaml.
    new_text : str
        The edited joints.yaml text.
    urdf_rel : str, optional
        The served URDF, relative to ``pkg_dir`` (see :func:`_commit_yaml`).

    Raises
    ------
    JointsYamlRefused
        ``new_text`` has a problem the current file does not.
    """
    from collections import Counter

    from sw2robot.exporter import jointcfg as _jointcfg

    known = (_urdf_joint_names(os.path.join(pkg_dir, urdf_rel))
             if urdf_rel else set())
    try:
        with open(yml, encoding="utf-8") as f:
            old_text = f.read()
    except OSError:
        old_text = None
    old = Counter(ident for ident, _ in (
        _jointcfg.text_problems(old_text, known)
        if old_text is not None else ()))
    added = []
    for ident, message in _jointcfg.text_problems(new_text, known):
        if old[ident] > 0:
            old[ident] -= 1
        else:
            added.append(message)
    if added:
        raise JointsYamlRefused(added)


# one extraction job at a time (SolidWorks is a singleton resource anyway)
_job = {"running": False, "log": [], "error": None, "package": None,
        "cancel": False, "cancelled": False}
_job_lock = threading.Lock()
# one switch between saved configurations at a time (it rewrites the package)
_configuration_lock = threading.Lock()


# ---- unified progress: ONE live view for the heavy jobs ---------------------
# Extract, ZIP export, CoACD/primitive preview and the joint-limit sweep all
# report into this single object, polled at /api/progress, so the UI shows one
# bar + a per-stage checklist + a log tail instead of three ad-hoc status feeds
# (issue #21).  The jobs are already one-at-a-time; _prog_start is the single
# global busy-guard (it also stops, say, an export starting mid-extract).
# The per-job dicts (_job / _coll_preview_job / _limjob) stay as the source of
# truth for job-specific mechanics (cancel flags, the CoACD parts map, the
# sweep pump); _prog is purely the client-facing reporting surface, and job
# results the client needs travel in _prog["result"].
_prog = {"job": None, "running": False, "done": True, "cancelled": False,
         "error": None,
         "gen": 0,          # bumped each job; lets stale reports be ignored
         "stages": [],      # [{"name": str, "state": "pending|active|done"}]
         "frac": None,      # 0..1 for a determinate bar, None = indeterminate
         "label": "", "sub": "",
         "log": [],         # full list; the client tails the last few
         "result": None}    # job-specific payload (package / results / parts)
_prog_lock = threading.Lock()
_PROG_LOG_CAP = 200


def _prog_start(job, stages, label=""):
    """Claim the shared progress object for ``job`` with a fresh ordered stage
    list (list of stage names).  Returns the new generation id, or None if a job
    is already running."""
    with _prog_lock:
        if _prog["running"]:
            return None
        _prog.update(
            job=job, running=True, done=False, cancelled=False, error=None,
            gen=_prog["gen"] + 1,
            stages=[{"name": s, "state": "pending"} for s in stages],
            frac=None, label=label, sub="", log=[], result=None)
        return _prog["gen"]


def _prog_gen():
    with _prog_lock:
        return _prog["gen"]


def _prog_stage(name, frac=None, label=None):
    """Advance to the named stage: every earlier stage -> done, this -> active,
    later ones stay pending.  Monotonic -- a stage before the current one never
    regresses the checklist (extract messages can arrive slightly out of order).
    ``frac`` sets the bar (None = indeterminate)."""
    with _prog_lock:
        names = [s["name"] for s in _prog["stages"]]
        if name in names:
            idx = names.index(name)
            cur = next((i for i, s in enumerate(_prog["stages"])
                        if s["state"] == "active"),
                       sum(1 for s in _prog["stages"] if s["state"] == "done"))
            if idx > cur:                     # advancing: clear the old detail
                _prog["sub"] = ""
            if idx >= cur:                    # never move the checklist backwards
                for i, s in enumerate(_prog["stages"]):
                    s["state"] = ("done" if i < idx
                                  else "active" if i == idx else "pending")
        _prog["label"] = label if label is not None else name
        _prog["frac"] = frac


def _prog_update(frac=None, label=None, sub=None, result=None):
    with _prog_lock:
        if frac is not None:
            _prog["frac"] = frac
        if label is not None:
            _prog["label"] = label
        if sub is not None:
            _prog["sub"] = sub
        if result is not None:
            _prog["result"] = result


def _prog_log(line):
    with _prog_lock:
        _prog["log"].append(str(line))
        del _prog["log"][:-_PROG_LOG_CAP]


def _prog_finish(error=None, result=None, cancelled=False):
    with _prog_lock:
        if error is None and not cancelled:
            for s in _prog["stages"]:
                s["state"] = "done"
            _prog["frac"] = 1.0
        if result is not None:
            _prog["result"] = result
        _prog.update(running=False, done=True, error=error,
                     cancelled=cancelled)


def _prog_snapshot():
    with _prog_lock:
        return copy.deepcopy(_prog)


# The extract pipeline reports free-text strings through one progress callback
# (core/export were built before the stage model).  Rather than restructure the
# exporter, classify those strings into stages HERE -- the server owns the
# stage/frac mapping, so the client just renders it (no more log-regex parsing).
_EXTRACT_STAGES = ["connect SolidWorks", "extract assembly",
                   "export meshes", "build package"]
_EXTRACT_MESH_RE = re.compile(r"exporting mesh (\d+)/(\d+)")


def _prog_extract_stage(msg):
    m = _EXTRACT_MESH_RE.search(msg)
    if m:
        i, n = int(m.group(1)), int(m.group(2))
        name = msg.split(": ", 1)[-1]
        # title = stage name (i18n), count + current mesh in the sub -- same
        # shape as the export/sweep panels
        _prog_stage("export meshes", frac=(i / n) if n else None)
        _prog_update(sub=f"{i}/{n}  {name}")
        return
    if msg.startswith("... still"):          # heartbeat: fill sub, keep stage
        _prog_update(sub=msg)
        return
    low = msg.lower()
    if "throwaway copy" in low or "solidworks" in low:
        _prog_stage("connect SolidWorks")
    elif low.startswith("reading ") or "sub-assembly" in low \
            or "limit mate" in low:
        _prog_stage("extract assembly")
    elif low.startswith("exporting "):
        _prog_stage("export meshes")
    elif "building urdf" in low or "reusing your joint config" in low:
        _prog_stage("build package")


class _CancelExtract(Exception):
    """Raised from the progress callback to abort the extract cooperatively
    when the user asked to cancel (via /api/extract/cancel)."""
# warm SolidWorks session kept across extractions: starting SolidWorks is
# by far the slowest stage (~1-2 min), so pay it once per server lifetime
_sw = {"sess": None}

# We prefer to ATTACH to the user's running SolidWorks (no new process). When we
# can't (no attachable instance) we spawn a private one -- and that one can leak
# if the server is hard-killed (atexit never runs).  Record each PID we spawn so
# the NEXT startup (and a clean shutdown) can reap exactly our own orphans,
# never the user's interactive SolidWorks.
#
# The record is ONE FILE PER EDITOR PROCESS (`_sw_spawned_pids.<editor pid>.txt`):
# every instance shares _DATA_DIR, and a single shared file let a second editor
# taskkill the SolidWorks a first, still-running editor was extracting in -- on
# its startup and again on its exit.  An editor now reaps only its own file, plus
# the files of editors that are no longer running.
_SW_PID_PREFIX = "_sw_spawned_pids."
_SW_PID_SUFFIX = ".txt"
_SW_PID_FILE = os.path.join(
    _DATA_DIR, f"{_SW_PID_PREFIX}{os.getpid()}{_SW_PID_SUFFIX}")
# the shared, ownerless record written up to 0.4.13; reaped at startup as
# those versions always did
_SW_PID_FILE_LEGACY = os.path.join(_DATA_DIR, "_sw_spawned_pids.txt")


def _sldworks_pids():
    """Set of PIDs of every running SLDWORKS.exe (empty on failure/non-Windows)."""
    from sw2robot.exporter.swcom import sldworks_pids
    return sldworks_pids() or set()


def _process_alive(pid):
    """Whether process ``pid`` is running.  Unknown counts as alive: wrongly
    "dead" would kill another editor's SolidWorks, wrongly "alive" only leaves
    an orphan for a later startup.

    Never ``os.kill(pid, 0)`` on Windows -- there it calls TerminateProcess."""
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True        # exists but not ours to signal (EPERM)
        return True
    import ctypes
    from ctypes import wintypes
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    ERROR_ACCESS_DENIED = 5
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL,
                                     wintypes.DWORD)
    kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE,
                                            ctypes.POINTER(wintypes.DWORD))
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        # access denied means the process exists; anything else
        # (ERROR_INVALID_PARAMETER) means there is no such process
        return ctypes.get_last_error() == ERROR_ACCESS_DENIED
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return True
        return code.value == STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def _record_spawned_pid(pid):
    try:
        with open(_SW_PID_FILE, "a", encoding="utf-8") as f:
            f.write(f"{pid}\n")
    except OSError as e:
        print(f"[sw2robot.web] could not record spawned SW pid: {e!r}")


def _reap_pid_file(path):
    """Kill every SLDWORKS.exe recorded in ``path`` that is still a live
    SLDWORKS.exe (PID-reuse safe), then delete the record."""
    try:
        with open(path, encoding="utf-8") as f:
            recorded = {int(x) for x in f.read().split() if x.strip().isdigit()}
    except OSError:
        return
    import subprocess
    for pid in recorded & _sldworks_pids():
        try:
            subprocess.run(["taskkill", "/PID", str(pid), "/F", "/T"],
                           capture_output=True, timeout=10)
            print(f"[sw2robot.web] reaped leftover spawned SolidWorks (pid {pid})")
        except Exception:
            pass
    try:
        os.remove(path)
    except OSError:
        pass


def _reap_spawned_sw():
    """Kill the SLDWORKS.exe THIS editor spawned (its own record only).  Never
    touches the user's interactive SolidWorks or another editor's instance."""
    _reap_pid_file(_SW_PID_FILE)


def _orphaned_pid_files():
    """Records whose editor is no longer running: other editors' files whose
    owner PID is dead, the legacy shared file, and our own file (at startup it
    can only be left by a dead editor that had the same PID)."""
    try:
        names = os.listdir(_DATA_DIR)
    except OSError:
        return []
    out = []
    for name in sorted(names):
        path = os.path.join(_DATA_DIR, name)
        if path == _SW_PID_FILE_LEGACY or path == _SW_PID_FILE:
            out.append(path)
            continue
        if not (name.startswith(_SW_PID_PREFIX)
                and name.endswith(_SW_PID_SUFFIX)):
            continue
        owner = name[len(_SW_PID_PREFIX):-len(_SW_PID_SUFFIX)]
        if owner.isdigit() and not _process_alive(int(owner)):
            out.append(path)
    return out


def _reap_orphaned_sw():
    """Startup clean-up: reap SolidWorks instances left by editors that were
    hard-killed before their atexit ran.  A live editor's instance is kept."""
    for path in _orphaned_pid_files():
        _reap_pid_file(path)


def _warm_sw(progress):
    sess = _sw["sess"]
    if sess is not None:
        progress("checking the warm SolidWorks session (an idle session "
                 "can take a moment to respond) ...")
        t0 = time.time()
        for attempt in (1, 2, 3):    # transient RPC-busy is not death
            # _responds() makes a REAL call, so it catches a disconnected proxy
            # (CO_E_OBJNOTCONNECTED) -- e.g. a session whose creating thread has
            # ended -- which a bare Visible read can miss.  A dead one is dropped
            # and the caller starts a fresh instance on the current thread.
            alive = sess.app is not None and sess._responds()
            if alive:
                progress(f"warm session is alive ✓ (responded in "
                         f"{time.time() - t0:.1f}s)")
                return sess
            if attempt < 3:
                time.sleep(3)
        progress("previous SolidWorks session died; starting a new one ...")
        try:
            sess.shutdown()          # avoid leaving a zombie behind
        except Exception:
            pass
        _sw["sess"] = None
    return None


def _keepalive_loop():
    """Ping the warm session once a minute while idle, so Windows doesn't
    page it out and the next extraction starts instantly.

    A single failed COM call does NOT mean the session is dead -- a busy
    RPC rejects transiently, and discarding a LIVE session both forces a
    full relaunch on the next extraction (~20 s) and leaves the old
    process behind as a zombie.  Declare death only after 3 consecutive
    failures, and then try to shut the process down for real."""
    fails = 0
    while True:
        time.sleep(60)
        sess = _sw.get("sess")
        if sess is None or _job["running"]:
            fails = 0
            continue
        from sw2robot.exporter.swcom import SolidWorksBusy, solidworks_job_lock
        alive = False
        try:
            # another process may be driving this very SolidWorks (Dispatch
            # shares it); stay out of its way and ping on a later tick
            with solidworks_job_lock(timeout=0):
                alive = sess.app is not None and sess._responds()
        except SolidWorksBusy:
            fails = 0
            continue
        except Exception:
            alive = False
        if alive:
            fails = 0
            continue
        fails += 1
        if fails < 3:
            print(f"[sw2robot.web] warm session ping failed "
                  f"({fails}/3) -- retrying before declaring it dead")
            continue
        print("[sw2robot.web] warm SolidWorks session died while idle; "
              "next extraction starts a fresh one")
        try:
            sess.shutdown()          # avoid leaving a zombie behind
        except Exception:
            pass
        _sw["sess"] = None
        fails = 0


def _shutdown_sw():
    sess = _sw.get("sess")
    if sess is not None:
        try:
            sess.shutdown()        # attach mode leaves the user's SW alone
        except Exception:
            pass
        _sw["sess"] = None
    _reap_spawned_sw()             # belt-and-suspenders: kill any we spawned


def _acquire_sw(progress):
    """The SolidWorks session to work in: the warm one, else the user's
    running instance, else a private one -- cached in ``_sw['sess']``.

    Split out of :func:`_run_extract` because listing an assembly's
    configurations needs the same session (and warms it for the extract that
    usually follows)."""
    sw = _warm_sw(progress)
    if sw is not None:
        return sw
    from sw2robot.exporter.swcom import SolidWorks
    # Reuse the user's ALREADY-RUNNING SolidWorks if we can attach to it
    # (same login session): no new process to start (instant, no ~1 min
    # cold start) and nothing to leak.  The throwaway copy is opened in
    # that instance and closed afterwards; the user's own documents are
    # never modified.
    try:
        progress("attaching to the running SolidWorks ...")
        sw = SolidWorks(attach=True)
        progress("attached to the running SolidWorks ✓ (reusing it)")
    except Exception:
        progress("no attachable SolidWorks; starting a private instance "
                 "(this can take a minute; later extractions reuse it) ...")
        # Create the COM object in THIS thread.  SolidWorks is STA-bound:
        # an instance built on another thread (e.g. a timeout worker)
        # loses its apartment when that thread ends, so OpenDoc6 then
        # fails with CO_E_OBJNOTCONNECTED ("object not connected").
        before = _sldworks_pids()
        sw = SolidWorks(visible=False)
        for pid in _sldworks_pids() - before:   # the one(s) we just spawned
            _record_spawned_pid(pid)
    _sw["sess"] = sw
    return sw


def _configurations_of(cad_path):
    """(names, source) -- the configurations ``cad_path`` offers, read WITHOUT
    loading the document (ISldWorks::GetConfigurationNames on the closed file).

    Uses the warm session when there is one, else the user's running
    SolidWorks.  It deliberately does NOT start a private instance: a picker
    must not cost the user a minute of cold start, and a COM object created on
    this short-lived request thread could not be cached anyway (see
    :func:`_acquire_sw`).  With no session reachable, returns
    ``([], "unavailable")`` and the caller falls back to the file's
    saved-active configuration.  While another job (this editor's or another
    process's) holds SolidWorks it returns ``([], "busy")`` at once instead of
    holding the request for a multi-minute extract."""
    from sw2robot.exporter.swcom import SolidWorksBusy, solidworks_job_lock

    try:
        with solidworks_job_lock(timeout=0):
            return _configurations_of_locked(cad_path)
    except SolidWorksBusy:
        return [], "busy"


def _configurations_of_locked(cad_path):
    from sw2robot.exporter.export import configuration_names
    from sw2robot.exporter.swcom import SolidWorks

    sess = _sw.get("sess")
    if sess is not None:
        try:
            if sess.app is not None and sess._responds():
                return configuration_names(cad_path, sw=sess), "warm"
        except Exception:
            pass
    try:
        own = SolidWorks(attach=True)
    except Exception:
        return [], "unavailable"
    try:
        return configuration_names(cad_path, sw=own), "attached"
    except Exception as e:
        print(f"[sw2robot.web] configuration list failed: {e!r}")
        return [], "unavailable"
    finally:
        own.shutdown()           # attach mode leaves the user's SolidWorks alone


def _run_extract(sldasm, configuration=None):
    """Background thread: SolidWorks extract + build -> module package.

    ``configuration`` -- extract THIS assembly configuration instead of the
    file's saved-active one.  Configurations can suppress whole components and
    swap a part for another length/variant, so the choice changes what comes
    out; None keeps the previous behaviour (whatever the file was saved on)."""
    def progress(msg):
        # cooperative cancel: the extract calls progress() between COM steps
        # (per phase, per mesh), so raising here aborts at the next checkpoint
        if _job.get("cancel"):
            raise _CancelExtract()
        msg = str(msg)
        _job["log"].append(msg)          # heartbeat + legacy /status still read this
        _prog_log(msg)
        _prog_extract_stage(msg)         # classify -> unified stage/frac
        print(f"[sw2robot.web] extract: {msg}")

    # COM calls (launch, first contact with an idle session, OpenDoc6
    # loading a big assembly) block with no events for tens of seconds to
    # minutes; whenever the log goes silent for 10 s, fill the silence with
    # elapsed time + the phase we are stuck in, for the WHOLE job
    hb_stop = threading.Event()

    def heartbeat():
        import subprocess
        t0 = time.time()
        real = lambda: [ln for ln in _job["log"]
                        if not ln.startswith("... still")]
        last_n, last_t = len(real()), time.time()
        while not hb_stop.wait(10.0):
            n = len(real())
            if n != last_n:               # progress flowed; stay quiet
                last_n, last_t = n, time.time()
                continue
            try:
                out = subprocess.run(
                    ["tasklist", "/FI", "IMAGENAME eq SLDWORKS.exe",
                     "/FO", "CSV", "/NH"],
                    capture_output=True, text=True, timeout=10).stdout
                detail = f"{out.count('SLDWORKS.exe')} SolidWorks " \
                         f"process(es) alive"
            except Exception:
                detail = "process count unavailable"
            phase = (real() or ["starting"])[-1]
            line = (f"... still waiting "
                    f"({int(time.time() - last_t)}s in this "
                    f"phase, {int(time.time() - t0)}s total, "
                    f"{detail}) -- phase: {phase[:70]}")
            _job["log"].append(line)
            _prog_log(line)
            _prog_update(sub=line)

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        from . import core
        progress(f"extracting {os.path.basename(sldasm)}"
                 + (f" @ configuration {configuration!r}" if configuration
                    else "")
                 + " -- this opens a throwaway COPY in a hidden SolidWorks "
                   "instance (the original is never modified)")
        from sw2robot.exporter.swcom import solidworks_job_lock

        def _cancel_check():
            if _job.get("cancel"):
                raise _CancelExtract()

        # one SolidWorks job at a time across editors / CLI runs: held from
        # BEFORE the session is acquired, so whether we spawned SolidWorks or
        # were handed another job's process is decided with nobody racing us
        # -- and that is also what makes the spawned-PID record trustworthy
        with solidworks_job_lock(progress=progress, check=_cancel_check):
            sw = _acquire_sw(progress)
            try:
                state = core.extract_and_import(
                    sldasm, out_dir=_Handler.root_dir, progress=progress,
                    sw=sw, configuration=configuration)
            except ValueError as e:
                # "no usable components" out of the USER's SolidWorks does not
                # mean the assembly is broken: a session busy with the user's
                # own documents can hand back a copy whose component tree is
                # empty.  A private instance opens it from scratch, so retry
                # there once rather than telling the user their CAD cannot be
                # read.
                if not (getattr(sw, "_attached", False)
                        and "no usable components" in str(e)):
                    raise
                progress("the running SolidWorks returned an empty assembly "
                         "(it is busy with your own documents); retrying in a "
                         "private instance ...")
                _sw["sess"] = None
                from sw2robot.exporter.swcom import SolidWorks
                before = _sldworks_pids()
                sw = SolidWorks(visible=False)
                for pid in _sldworks_pids() - before:
                    _record_spawned_pid(pid)
                _sw["sess"] = sw
                state = core.extract_and_import(
                    sldasm, out_dir=_Handler.root_dir, progress=progress,
                    sw=sw, configuration=configuration)
        _job["package"] = str(state.package_dir)
        _preconvert_meshes(str(state.package_dir))
        progress(f"done -> {state.package_dir} (SolidWorks kept warm for "
                 f"the next extraction)")
        _job["running"] = False          # clear BEFORE _prog_finish opens the
        _prog_finish(result={"package": str(state.package_dir)})   # busy-guard
    except _CancelExtract:
        # the COM sequence was aborted mid-flight, so the warm session may hold
        # a half-open doc -- tear it down so the next extraction starts clean
        _job["cancelled"] = True
        _job["log"].append("cancelled by user; resetting SolidWorks session ...")
        _prog_log("cancelled by user; resetting SolidWorks session ...")
        print("[sw2robot.web] extract CANCELLED by user")
        try:
            _shutdown_sw()
        except Exception:
            pass
        _job["log"].append("cancelled.")
        _job["running"] = False          # clear BEFORE _prog_finish (see above)
        _prog_finish(cancelled=True)
    except Exception as e:
        import traceback

        from sw2robot.exporter.swcom import SolidWorksUnavailable
        _job["error"] = f"{type(e).__name__}: {e}"
        _job["running"] = False          # clear BEFORE _prog_finish (see above)
        _prog_finish(error=f"{type(e).__name__}: {e}")
        print(f"[sw2robot.web] extract FAILED: {e!r}")
        traceback.print_exc()     # full traceback -> the exact failing line
        # Drop the cached session on anything that smells like a lost/failed
        # SolidWorks connection -- a couldn't-start/license error, a COM RPC
        # failure, or a dead instance -- so the NEXT extraction starts clean
        # and recovers the moment the license server is back (instead of
        # forever reusing a wedged session).
        if (isinstance(e, SolidWorksUnavailable)
                or "-2147417848" in repr(e) or "-2147417856" in repr(e)
                or "com_error" in type(e).__name__.lower()
                or "-21474" in repr(e)):
            _shutdown_sw()         # tear the wedged session down, then forget it
    finally:
        hb_stop.set()
        # NB: _job["running"] is cleared in each branch ABOVE, just before its
        # _prog_finish opens the shared busy-guard -- not here.  Clearing it in
        # finally would race: a new extract can claim the guard and set
        # running=True between a branch's _prog_finish and this line, and this
        # line would then wrongly clobber the new job's flag back to False.


# ---- live self-collision (autoinit.SelfCollision over the current URDF) --
# Built once per (urdf, mtime) in a background thread (~5 s: skrobot model +
# per-link convex hulls + the rest-pose baseline); a pose query is ~90 ms.
# Contacts present at the REST pose and parent/child adjacency are the
# allowed baseline -- only NEW colliding pairs are reported.
_coll_lock = threading.Lock()
_coll = {"key": None, "ctx": None, "building": False, "error": None,
         "multi_dof": {}}

# How many coordinates scikit-robot (>=0.5.4) gives a URDF planar / floating
# joint (PlanarJoint [u, v, theta], FloatingJoint [x, y, z, rx, ry, rz]).
_MULTI_DOF_JOINT_DOF = {"planar": 3, "floating": 6}


def _collision_key(pkg_dir, urdf_rel):
    # Both editor modes must use the current geometry and joint overrides.
    urdf_path, _ = _um_live_urdf(pkg_dir, urdf_rel)
    return urdf_path, os.stat(urdf_path).st_mtime_ns


def _select_collision_model(key):
    """Invalidate any previous pose context under _coll_lock when the URDF
    changed, and note its planar and floating joints for the build to check."""
    import xml.etree.ElementTree as ET

    if _coll["key"] == key:
        return
    _coll.update(key=key, ctx=None, building=False, error=None, multi_dof={})
    try:
        joints = ET.parse(key[0]).getroot().findall("joint")
        _coll["multi_dof"] = {j.get("name", ""): j.get("type") for j in joints
                              if j.get("type") in _MULTI_DOF_JOINT_DOF}
    except (OSError, ET.ParseError) as e:
        _coll["error"] = str(e)


def _set_collision_pose(joints, angles):
    """Pose the collision model: ``angles`` maps a joint name to its value, a
    list of coordinates for a planar or floating joint (scikit-robot's order).
    A joint missing from ``angles`` goes to zero; a value that does not fit
    the joint leaves it where it was."""
    import numpy as np

    for name, j in joints.items():
        value = angles.get(name)
        try:
            if j.joint_dof > 1:
                q = (np.zeros(j.joint_dof) if value is None
                     else np.asarray(value, dtype=float))
                if q.shape == (j.joint_dof,) and np.all(np.isfinite(q)):
                    j.joint_angle(q)
            else:
                j.joint_angle(float(0.0 if value is None else value))
        except Exception:
            pass


def _link_poses(robot, names):
    """``{link: 4x4 list}``: each named link's pose in the root link's frame."""
    links = {link.name: link for link in robot.link_list}
    root_inv = robot.root_link.copy_worldcoords().inverse_transformation()
    return {n: root_inv.copy_worldcoords().transform(
                links[n].copy_worldcoords()).T().tolist()
            for n in names if n in links}


def _build_collision(urdf_path, key, pkg_dir=None, multi_dof=None):
    try:
        import numpy as np
        from skrobot.models.urdf import RobotModelFromURDF

        from . import autoinit
        # skrobot (>=0.3.16) resolves package:// meshes itself (ament/rospkg +
        # the sourced ROS env), so the URDF loads directly -- no pre-resolved
        # temp copy needed.
        robot = RobotModelFromURDF(urdf_file=urdf_path)
        loaded = {j.name: j for j in robot.joint_list}
        for name, jtype in (multi_dof or {}).items():
            # scikit-robot >=0.5.4 loads both types as joints; one that did
            # not load with all its coordinates is an error, not a
            # model whose pose would quietly differ from the editor's
            dof = getattr(loaded.get(name), "joint_dof", None)
            if dof != _MULTI_DOF_JOINT_DOF[jtype]:
                raise RuntimeError(
                    f"scikit-robot loaded {jtype} joint {name!r} with "
                    f"{dof} coordinates, not {_MULTI_DOF_JOINT_DOF[jtype]}")
        meshes = autoinit.link_meshes(robot)
        # prefer the CoACD convex parts (generated via the export panel) when
        # present: accurate AND convex-fast, so no exact-mesh confirm is needed.
        # Otherwise fall back to hull broadphase + exact-mesh verification, which
        # matches the exact-mesh limit sweep (fat hulls alone light up red before
        # the joint reaches its limit).
        parts = {}
        if pkg_dir:
            preview = os.path.join(pkg_dir, "meshes", ".coacd_cache", "preview")
            # GLBs outlive the job, including late writes after cancellation.
            # Only the current job can vouch for their link frames.
            with _coll_preview_lock:
                current = [name for name in meshes if name in _coll_preview_job["parts"]]
            if current:
                parts = autoinit.load_collision_parts(preview, current)
        if parts:
            sc = autoinit.SelfCollision(robot, meshes, parts=parts)
        else:
            sc = autoinit.SelfCollision(robot, meshes, confirm=True)
        joints = {}
        for j in robot.joint_list:
            if type(j).__name__ in ("RotationalJoint", "LinearJoint"):
                try:    # widen limits: the page may preview beyond them
                    j.min_angle, j.max_angle = -4 * np.pi, 4 * np.pi
                except Exception:
                    pass
                joints[j.name] = j
            elif j.name in (multi_dof or {}):
                joints[j.name] = j
        with _coll_lock:
            if _coll["key"] == key:      # not re-targeted meanwhile
                _coll.update(ctx={"sc": sc, "joints": joints, "robot": robot},
                             building=False, error=None)
        print(f"[sw2robot.web] collision model ready: "
              f"{len(parts)} CoACD-part links + "
              f"{len(meshes) - len(parts)} hulls, "
              f"{len(sc.baseline)} baseline pairs")
    except Exception as e:
        with _coll_lock:
            if _coll["key"] == key:
                _coll.update(ctx=None, building=False, error=repr(e))
        print(f"[sw2robot.web] collision model FAILED: {e!r}")


# ---- CoACD collision-mesh generation (background, observable) ---------------
# CoACD decomposition is slow (tens of seconds per link), so run it as a
# background job that produces a colour-coded preview GLB per link as it goes;
# the client polls progress and pops each link's collision mesh into the viewer
# as it lands.  Parts are cached on disk, so a later collision='coacd' export is
# instant.  One job at a time.
_coll_preview_job = {"running": False, "done": 0, "total": 0, "current": None,
              "inflight": [], "parts": {}, "error": None, "quality": None,
              "mode": None, "cancel": False, "cancelled": False}
_coll_preview_lock = threading.Lock()


def _invalidate_preview_parts():
    """Discard baked link frames, including results still being computed.

    Keep the running guard until the worker exits: a second job would
    otherwise write the same GLB paths concurrently.
    """
    with _coll_preview_lock:
        _coll_preview_job["parts"] = {}
        if _coll_preview_job["running"]:
            _coll_preview_job.update(cancel=True, invalidated=True)
    with _coll_lock:
        _coll.update(key=None, ctx=None, building=False)


def _reset_coll_preview_job():
    with _coll_preview_lock:
        _coll_preview_job.update(running=False, done=0, total=0, current=None,
                          inflight=[], parts={}, error=None, quality=None,
                          mode=None, cancel=False, cancelled=False, invalidated=False)


def _run_coll_preview_job(pkg_dir, robot_name, urdf_rel, quality, mode="coacd"):
    from sw2robot.exporter.ros_export import collision_preview_glbs

    def _on_start(link):                  # a link's decomposition began
        with _coll_preview_lock:
            if link not in _coll_preview_job["inflight"]:
                _coll_preview_job["inflight"].append(link)
            _coll_preview_job["current"] = link
        _prog_update(sub=link)

    def _progress(done, total, link, rel):    # a link finished
        with _coll_preview_lock:
            if _coll_preview_job.get("invalidated"):
                return
            _coll_preview_job["done"] = done
            _coll_preview_job["total"] = total
            if link in _coll_preview_job["inflight"]:
                _coll_preview_job["inflight"].remove(link)
            if rel:
                _coll_preview_job["parts"][link] = "/pkg/" + rel
            parts = dict(_coll_preview_job["parts"])
        # unified progress: one stage, frac per link; the client reads
        # result.parts each poll and pops each mesh into the viewer as it lands
        _prog_stage("build collision preview",
                    frac=(done / total) if total else None,
                    label=(f"{done}/{total} links" if total else None))
        _prog_update(result={"parts": parts, "mode": mode})

    def _should_cancel():
        with _coll_preview_lock:
            return _coll_preview_job["cancel"]
    try:
        # materialise URDF-mode edits to disk for the job (no-op in CAD mode),
        # restoring the pristine base when it ends
        with _um_materialized(pkg_dir, urdf_rel):
            collision_preview_glbs(pkg_dir, robot_name, quality=quality, mode=mode,
                               progress=_progress, on_start=_on_start,
                               should_cancel=_should_cancel)
        with _coll_preview_lock:
            stopped = _coll_preview_job["cancel"]
            _coll_preview_job.update(running=False, current=None, inflight=[],
                              cancelled=stopped)
            parts = dict(_coll_preview_job["parts"])
        # the live self-collision model can now use these convex parts -- drop
        # the current one so the next /api/collision/init rebuilds with them
        with _coll_lock:
            _coll.update(key=None, ctx=None)
        _prog_finish(result={"parts": parts, "mode": mode}, cancelled=stopped)
        print(f"[sw2robot.web] collision preview "
              f"{'cancelled' if stopped else 'ready'}: "
              f"{len(parts)} links")
    except Exception as e:
        with _coll_preview_lock:
            _coll_preview_job.update(running=False, error=repr(e))
        _prog_finish(error=repr(e))
        print(f"[sw2robot.web] collision preview FAILED: {e!r}")


# ---- auto joint limits: self-collision sweep over the live collision model.
# Coarse linear scan brackets the first new self-collision, then a bisection
# refines the boundary (the user's "binary search" idea -- far fewer queries
# than fine stepping, and more precise).  One job at a time; it holds the
# collision lock while it sweeps (it mutates joint angles), so the live drag
# check pauses for its duration.
_limjob = {"running": False, "log": [], "error": None, "results": None,
           "n": 0, "total": 0, "joint": None, "phase": None, "proc": None}
_limjob_lock = threading.Lock()
# set by /api/auto_limits/cancel; the sweep runs in a subprocess, so cancelling
# just kills it (no partial result -- the user is aborting)
_limjob_cancel = threading.Event()


def _run_auto_limits(pkg_dir, urdf_rel, step_deg, max_deg,
                     margin_deg=2.0, margin_mm=2.0):
    """Run the self-collision limit sweep in a SUBPROCESS and return
    ``(results_list, error)``.  A subprocess on purpose: the sweep is CPU-bound
    and releases the GIL (numpy / fcl), so running it inside the threaded HTTP
    server makes it thrash the GIL against the browser's idle keep-alive
    threads -- the CPython convoy -- which inflated an 8 s sweep to ~90 s just
    by having a page open.  A fresh process has its own GIL and no server
    threads, so it stays at the true ~8 s (+~3 s to load the model)."""
    import importlib.util
    import subprocess
    urdf = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(urdf):
        return None, "URDF not found"
    # the sweep needs the optional self-collision extra; the default .exe build
    # ships without it (skrobot/fcl excluded to stay small).  Check up front so
    # the user gets a clear reason instead of a subprocess ImportError tail.
    if importlib.util.find_spec("skrobot") is None \
            or importlib.util.find_spec("fcl") is None:
        return None, ("auto joint limits need the self-collision extra "
                      "(skrobot + fcl), which this build does not include. "
                      "Rebuild the .exe with `build_exe.py --with-ui`, or run "
                      "from a source checkout with the `ui` extra installed.")
    # a frozen .exe has no `python -m`; re-invoke the exe itself with a sentinel
    # (webserver.main dispatches it to _autolimits_cli).  A source run uses -m.
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, "__autolimits__"]
        cwd = _DATA_DIR
    else:
        cmd = [sys.executable, "-m", "sw2robot.editor._autolimits_cli"]
        cwd = PROJECT_ROOT
    cmd += [urdf, str(step_deg), str(max_deg), str(margin_deg), str(margin_mm)]
    _t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, cwd=cwd)
    with _limjob_lock:
        _limjob["proc"] = proc          # so /api/auto_limits/cancel can kill it

    # Drain stderr LIVE in a thread: the CLI emits per-joint progress there as
    # JSON lines (stdout carries only the final results JSON).  Reading it as it
    # flows both feeds the UI progress bar via _limjob and keeps the pipe from
    # filling.  Polling is GIL-safe now -- the sweep runs in this child process,
    # not in a server thread (the whole reason it is a subprocess).
    def _pump():
        for line in proc.stderr:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                with _limjob_lock:        # non-JSON (skrobot warnings): keep a tail
                    _limjob["log"].append(line)
                    del _limjob["log"][:-50]
                _prog_log(line)
                continue
            with _limjob_lock:
                kind = ev.get("event")
                if kind == "loading":
                    _limjob["phase"] = "loading"
                elif kind == "start":
                    _limjob.update(phase="sweeping", total=ev.get("total", 0),
                                   n=0)
                elif kind == "joint":
                    _limjob.update(n=ev.get("i", 0),
                                   total=ev.get("total", _limjob["total"]),
                                   joint=ev.get("joint"))
            # mirror into the unified progress view
            if kind == "loading":
                _prog_stage("load model")
            elif kind == "start":
                _prog_stage("sweep joints")     # animated until the 1st joint
            elif kind == "joint":
                i, tot = ev.get("i", 0), ev.get("total", 0)
                # title = stage name (i18n), count + current joint in the sub
                _prog_stage("sweep joints", frac=(i / tot) if tot else None)
                _prog_update(sub=f"{i}/{tot}  {ev.get('joint') or ''}".strip())

    pump = threading.Thread(target=_pump, daemon=True)
    pump.start()
    # Drain stdout in THIS thread while the pump drains stderr -- both pipes are
    # read concurrently, so neither can fill and deadlock the child.  A watchdog
    # enforces the timeout by killing the child (which gives stdout.read() its
    # EOF); we then always wait() to reap it and join the pump after its stderr
    # hits EOF, so a stale pump can never bleed into the next job's _limjob.
    timed_out = {"v": False}

    def _watchdog():
        timed_out["v"] = True
        proc.kill()

    timer = threading.Timer(900, _watchdog)
    timer.start()
    try:
        out_txt = proc.stdout.read()
    finally:
        timer.cancel()
        proc.wait()
        pump.join(timeout=2)
        with _limjob_lock:
            _limjob["proc"] = None
    if _limjob_cancel.is_set():         # killed by /api/auto_limits/cancel
        return None, "__cancelled__"
    if timed_out["v"]:
        return None, "sweep timed out"
    if proc.returncode != 0:
        with _limjob_lock:
            tail = _limjob["log"][-3:]
        return None, "sweep failed: " + " | ".join(tail)
    try:
        out = json.loads(out_txt)["results"]
    except Exception as e:
        return None, f"bad sweep output: {e}"
    print(f"[sw2robot.web] auto_limits sweep: {time.time() - _t0:.1f}s "
          f"({len(out)} joints, subprocess)", flush=True)
    return out, None


def _set_joint_limit(doc, child, lower, upper, continuous, live=None):
    """Set the range of the row whose ``child:`` is ``child``.

    ``continuous`` sets ``type: continuous`` (its ``# mates: ...`` comment
    kept) and removes the row's ``lower:`` / ``upper:`` wherever they sit;
    otherwise the type is kept and the row gets exactly one pair (see
    :meth:`~sw2robot.exporter.jointsdoc.JointsDoc.set_limits`: a pair the
    row has is rewritten where it is, a stray single key goes).

    Parameters
    ----------
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml, edited in place.
    child : str
        The row's ``child:``.
    lower, upper : float
        The range (rad or m).
    continuous : bool
        Make the joint continuous instead.

    Returns
    -------
    int
        1 when the row was found and has a ``type:``, else 0.
    """
    row = _row_by_child(doc, child, live)
    if row is None or "type" not in row.data:
        return 0
    if continuous:
        doc.set_type(row, "continuous")
        doc.clear_limits(row)
    else:
        doc.set_limits(row, lower, upper)
    return 1


class _Handler(http.server.BaseHTTPRequestHandler):
    pkg_dir = None      # current package; set by serve()/api_open
    urdf_rel = None
    robot_name = None
    root_dir = None
    default_variant = None  # build variant the editor opens with (--variant)

    # The live collision query is 33 ms of real work but cost ~250 ms per
    # drag step: a delayed-ACK / Nagle stall on the small POST exchange.
    # Three belts: HTTP/1.1 keep-alive (the browser reuses ONE connection
    # for the whole drag instead of reopening per query -- the big win),
    # TCP_NODELAY (no Nagle hold), and a buffered wfile (headers + body
    # leave in one send() instead of two).  Every response here sets a
    # Content-Length, which keep-alive requires.
    protocol_version = "HTTP/1.1"
    wbufsize = -1

    def setup(self):
        super().setup()
        try:
            self.connection.setsockopt(
                socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    # -- build variants (the sub-assembly mode) ---------------------------
    def _variant_inputs(self):
        """``(graph, joints.yaml path, its text)`` of the open CAD package;
        ValueError when there is none."""
        from sw2robot.exporter.state import GraphState

        cls = type(self)
        if not cls.pkg_dir:
            raise ValueError("no package open")
        if not _cad_mode(cls.pkg_dir):
            raise ValueError("build variants need the CAD graph.json")
        graph = GraphState.load(os.path.join(cls.pkg_dir, "graph.json"))
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        txt = ""
        if os.path.exists(yml):
            with open(yml, encoding="utf-8") as f:
                txt = f.read()
        return graph, yml, txt

    def _variant_get(self, path, variant):
        from sw2robot.exporter.variant import (
            VariantError,
            variant_names,
            variant_robot_name,
        )

        cls = type(self)
        if path == "/api/subassemblies" and cls.pkg_dir \
                and not _cad_mode(cls.pkg_dir):
            return self._send_json({"subassemblies": [], "variants": [],
                                    "mode": "urdf"})
        try:
            graph, yml, txt = self._variant_inputs()
            if path == "/api/canonical_tree":
                payload = _canonical_tree_payload(
                    graph, txt, os.path.join(cls.pkg_dir, "meshes"))
                payload["mode"] = "cad"
                return self._send_json(payload)
            preview = _variant_preview_cached(
                cls.pkg_dir, graph, yml, txt,
                variant or cls.default_variant or "", cls.urdf_rel)
            if preview["name"] not in variant_names(preview["config"]):
                # a new variant: refuse a name whose packages would take
                # another's before the panel offers to save it
                variant_robot_name(graph.robot_name, preview["name"],
                                   preview["config"])
        except (ValueError, VariantError) as e:
            return self._send_json({"error": str(e)}, 400)
        payload = preview["payload"]
        payload["mode"] = "cad"
        if path != "/api/collapsed_preview_urdf":
            return self._send_json(payload)
        if preview["urdf"] is None:
            return self._send_json({
                "error": "the variant has unresolved errors",
                "validation": payload["validation"],
                "collapse_plan": payload["collapse_plan"]}, 400)
        rel = _variant_preview_rel(cls.urdf_rel, preview["name"])
        with _VARIANT_PREVIEW_CACHE_LOCK:
            _VARIANT_PREVIEW_URDF[(cls.pkg_dir, rel)] = (
                preview["urdf"], set(preview["mass_only"]))
        return self._send_json({
            "ok": True, "variant": preview["name"],
            "urdf": "/pkg/" + urllib.parse.quote(rel),
            "collapse_plan": payload["collapse_plan"],
            "preview_counts": payload["preview_counts"]})

    def _variant_post(self, path):
        from sw2robot.exporter.variant import (
            VariantError,
            has_legacy_keys,
            unparse_variant,
            variant_names,
            variant_robot_name,
            variant_spec,
        )

        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if not isinstance(body, dict):
            return self._send_json({"error": "body must be a JSON object"},
                                   400)
        try:
            graph, yml, txt = self._variant_inputs()
            if not os.path.exists(yml):
                raise ValueError("joints.yaml not found -- re-extract once")
            preview = _variant_preview_cached(
                cls.pkg_dir, graph, yml, txt,
                body.get("variant") or cls.default_variant or "",
                cls.urdf_rel)
            spec = copy.deepcopy(preview["spec"])
            counts = _apply_variant_body(path, spec, preview, body)
            _tidy_spec(spec)
            cfg = preview["config"]
            changed = (unparse_variant(spec) != unparse_variant(
                preview["spec"]) or preview["name"] not in variant_names(cfg)
                or has_legacy_keys(cfg))
            new_txt = txt
            if changed:
                doc = _parse_doc(txt)
                _save_variant_yaml(doc, preview["name"], spec, graph,
                                   preview["known_links"])
                new_txt = doc.text
                # refuse an edit whose variant no longer parses before
                # writing it: written, it would break every later request
                variant_spec(_yaml_config(new_txt), preview["name"], graph,
                             preview["known_links"])
                variant_robot_name(graph.robot_name, preview["name"],
                                   _yaml_config(new_txt))
                _commit_yaml(cls.pkg_dir, yml, new_txt,
                             f"variant {preview['name']}: "
                             f"{path.rsplit('/', 1)[-1]}", cls.urdf_rel)
            fresh = _variant_preview_cached(cls.pkg_dir, graph, yml, new_txt,
                                            preview["name"], cls.urdf_rel)
        except (ValueError, VariantError) as e:
            return self._send_json({"error": str(e)}, 400)
        payload = fresh["payload"]
        payload.update(counts)
        payload.update({"ok": True, "changed": changed, "rebuilt": False,
                        "mode": "cad"})
        print(f"[sw2robot.web] {path.rsplit('/', 1)[-1]}: variant "
              f"{preview['name']} (changed={changed})")
        return self._send_json(payload)

    # -- helpers ----------------------------------------------------------
    def _send_bytes(self, data, ctype, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, obj, code=200):
        self._send_bytes(json.dumps(obj).encode(), "application/json", code)

    def _send_file(self, path):
        ext = os.path.splitext(path)[1].lower()
        with open(path, "rb") as f:
            self._send_bytes(f.read(), _CTYPES.get(ext,
                                                   "application/octet-stream"))

    def _resolve(self, root, rel):
        """Join + normalise; return None on directory escape."""
        rel = posixpath.normpath(urllib.parse.unquote(rel)).lstrip("/")
        if rel.startswith(".."):
            return None
        root = os.path.normpath(root)
        full = os.path.normpath(os.path.join(root, *rel.split("/")))
        # commonpath (not startswith) so a sibling like <root>-evil can't pass
        # the containment check; matches package_uri._inside
        try:
            if os.path.commonpath([root, full]) != root:
                return None
        except ValueError:                 # different drives (Windows) -> outside
            return None
        return full

    def _info(self):
        cls = type(self)
        if not cls.urdf_rel:
            return {"name": None, "urdf": None, "mode": None}
        # 'cad' = joints.yaml + build() path; 'urdf' = direct overlay editing
        # (the frontend gates URDF-only controls such as inertial editing on this)
        from sw2robot.exporter import snapshots

        src, cfg = _graph_origin(cls.pkg_dir)   # one graph.json read, not two
        # the configurations saved for switching without SolidWorks; an
        # unreadable index keeps the model and says why the picker is gone
        warning = None
        try:
            saved = snapshots.read(cls.pkg_dir) if _cad_mode(cls.pkg_dir) else {}
        except (ValueError, OSError) as exc:
            saved = {}
            warning = f"Offline switching disabled. Cannot read {snapshots.INDEX}: {exc}"
        return {"name": cls.robot_name, "urdf": "/pkg/" + cls.urdf_rel,
                "mode": "cad" if _cad_mode(cls.pkg_dir) else "urdf",
                # what a re-extract would re-open, and on which configuration.
                # A null source disables the clear-mesh-cache control -- there
                # would be nothing to rebuild the meshes from.
                "source_assembly": src,
                "configuration": cfg,
                "offline_configurations": list(saved.get("snapshots", {})),
                "configuration_warning": warning,
                "sw2urdf": _sw2urdf_status(cls.pkg_dir, cls.urdf_rel),
                "variant": cls.default_variant}

    def _um_reply(self, fn, *args):
        """Run a URDF-mode edit and JSON-reply, turning a bad-input error into a
        400 the editor surfaces (rather than the generic 500) -- TypeError covers
        a malformed body, e.g. a null in the com/inertia arrays.  Snapshots the
        pre-edit overlay for undo, but only once the edit actually succeeds."""
        snap = (_um_overlay_json(_um["state"])
                if _um["state"] is not None else None)
        try:
            result = fn(_um["state"], *args)
        except (ValueError, TypeError) as e:
            return self._send_json({"error": str(e)}, 400)
        if snap is not None:
            _um["undo"].append(snap)
            del _um["undo"][:-50]
            _um["redo"].clear()
        return self._send_json(result)

    # -- routes -----------------------------------------------------------
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path, query = parsed.path, urllib.parse.parse_qs(parsed.query)
        cls = type(self)
        try:
            if path in ("/", "/index.html"):
                return self._send_file(os.path.join(WEB_DIR, "index.html"))
            if path == "/api/info":
                return self._send_json(self._info())
            if path == "/api/list":
                return self._send_json(_list_packages(cls.root_dir))
            if path == "/api/version":
                # current build vs the latest GitHub Release (cached; ?force=1
                # re-checks).  Drives the in-browser update banner / version chip.
                from . import update
                return self._send_json(
                    update.check_for_update(force="force" in query))
            if path == "/api/update/status":
                from . import update
                return self._send_json(update.update_status())
            if path == "/api/recent":
                from . import core
                return self._send_json(core.sw_recent_assemblies())
            if path == "/api/collision_config":
                # per-link collision geometry (`collision:`) for the panel
                if not cls.pkg_dir or not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "collision geometry is set in a CAD "
                                  "package's joints.yaml"}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                txt = open(yml, encoding="utf-8").read() \
                    if os.path.exists(yml) else ""
                try:
                    return self._send_json(_collision_payload(
                        txt, cls.pkg_dir, cls.urdf_rel))
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
            if path == "/api/root_pose":
                cls = type(self)
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                txt = open(yml, encoding="utf-8").read() \
                    if os.path.exists(yml) else ""
                cfg = _read_cfg(txt)
                rpy, xyz, z0 = _read_root_pose(cfg)
                xyz = [xyz[0], xyz[1], xyz[2] + z0]
                base = cfg.get("base")
                return self._send_json({"rpy": rpy, "xyz": xyz,
                                        "base": str(base) if base else None})
            if path == "/api/mirror_attach_suggest":
                # Where the mirrored limb's mount ALREADY is, so the panel can
                # offer it rather than making the user find the far side's
                # counterpart by eye.  Read-only and cheap (no rebuild): it
                # reads the URDF the editor is already serving.
                cls = type(self)
                link = (query.get("link") or [""])[0]
                plane = (query.get("plane") or ["xz"])[0]
                if not cls.pkg_dir or not link:
                    return self._send_json({"error": "no package/link"}, 400)
                urdf = os.path.join(cls.pkg_dir,
                                    *str(cls.urdf_rel).split("/"))
                if not os.path.exists(urdf):
                    return self._send_json({"attach_to": None})
                import xml.etree.ElementTree as _ET

                from sw2robot.exporter.geometry import urdf_link_world_poses
                from sw2robot.exporter.limb_mirror import suggest_attach
                root_el = _ET.parse(urdf).getroot()
                parent_of = {}
                for j in root_el.findall("joint"):
                    c, pa = j.find("child"), j.find("parent")
                    if c is not None and pa is not None \
                            and c.get("link") not in parent_of:
                        parent_of[c.get("link")] = pa.get("link")
                poses = urdf_link_world_poses(root_el)
                return self._send_json({
                    "attach_to": suggest_attach(poses, parent_of, link, plane)})
            if path == "/api/components":
                cls = type(self)
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):       # URDF-input mode
                    return self._send_json(_um_components(
                        _um["state"], cls.pkg_dir, cls.urdf_rel))
                from sw2robot.exporter.state import GraphState
                gs = GraphState.load(
                    os.path.join(cls.pkg_dir, "graph.json"))
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                # read joints.yaml once and reuse for every block below
                yml_txt = (open(yml, encoding="utf-8").read()
                           if os.path.exists(yml) else "")
                ycfg = _read_cfg(yml_txt)

                def _names(key):
                    v = ycfg.get(key)
                    return [str(x) for x in v] if isinstance(v, list) else []

                # each per-link key resolved to the link the build applies
                # it to
                link_index = config_link_index(
                    cls.pkg_dir, cls.urdf_rel, gs.components)
                overrides = config_link_numbers(link_index, ycfg, "densities")
                mass_overrides = config_link_numbers(
                    link_index, ycfg, "masses")
                inertial_entries = _config_inertial_entries(link_index, ycfg)
                reviewed = config_link_keys(
                    link_index, ycfg, ("mass_reviewed",))
                frame_only = config_link_keys(
                    link_index, ycfg, ("frame_only",))
                # the per-joint entries are keyed by joint id (the row's
                # `name:`, else parent__child), which a rename or a re-root
                # does not change; each link shows its parent joint's
                jid_of = joint_ids_by_child(cls.pkg_dir, cls.urdf_rel, yml_txt)
                jreviewed = set(_joint_reviewed_ids(yml_txt))
                # why each joint came out as it did + whether it is one of the
                # guesses the user should check (see _JOINT_ATTENTION).  Prefer
                # the URDF copy: the yaml one freezes once a package has a
                # config, and the editor always rebuilds with one.
                jindex = package_names(yml_txt).joint_index
                jnotes = {}
                for child, rec in _joint_notes(yml_txt).items():
                    jid = jindex.resolve(child, by_child=True)[0]
                    if jid:
                        jnotes[jid] = rec
                for child, rec in _joint_notes_from_urdf(
                        cls.pkg_dir, cls.urdf_rel).items():
                    if child in jid_of:
                        jnotes[jid_of[child]] = rec
                jdrives = _joint_drives_from_urdf(cls.pkg_dir, cls.urdf_rel)
                # `colors:` is keyed by component key (or another name of
                # the link); the viewer applies it by URDF link name
                colors = _viewer_colors(cls.pkg_dir, cls.urdf_rel)
                # the actual per-link mass in the built URDF (after density /
                # target-mass resolution) + which links still need review
                urdf_masses = _urdf_link_masses(cls.pkg_dir, cls.urdf_rel)
                urdf_inertials = _urdf_link_inertials(cls.pkg_dir,
                                                      cls.urdf_rel)
                mesh_bytes, mesh_missing = _urdf_link_mesh_bytes(
                    cls.pkg_dir, cls.urdf_rel)
                joint_types = _urdf_child_joint_types(cls.pkg_dir, cls.urdf_rel)
                default_links = _default_mass_links(cls.pkg_dir, cls.urdf_rel)
                # Key by the FINAL display link name (what the viewer/URDF uses),
                # and cover EVERY built link -- composed sub-assembly children and
                # renamed links included -- so the mass editor lists them all, not
                # just top-level graph components.  Resolve each display name back
                # through the rename map to its graph component for material etc.
                inv = package_names(yml_txt, cls.pkg_dir).link_keys
                mirror_sources = _link_mirror_sources(cls.pkg_dir, cls.urdf_rel)
                # a link built from a part of an expanded sub-assembly has
                # its own component, which the graph keeps inside the
                # sub-assembly
                comps = _link_components(gs, ycfg, cls.pkg_dir)
                by_ln = {c.link_name: c for c in comps}
                by_nm = {}
                for c in comps:
                    by_nm.setdefault(c.name, c)
                # every built link, not just the ones carrying an <inertial>:
                # a frame-only link has none and would otherwise drop out of the
                # metadata that drives its own checkbox
                names = _urdf_link_names(cls.pkg_dir, cls.urdf_rel) \
                    or list(urdf_masses) or [c.link_name for c in gs.components]
                links = {}
                for dl in names:
                    key = inv.get(dl, dl)
                    c = by_ln.get(key) or by_nm.get(key)
                    cur = urdf_masses.get(dl)
                    if cur is None and c is not None:
                        cur = c.sw_mass
                    jid = jid_of.get(dl)
                    links[dl] = {
                        "material": c.material if c else None,
                        "density": c.density if c else None,
                        "name": c.name if c else None,
                        "override": overrides.get(c.link_name) if c else None,
                        "color": colors.get(dl),
                        "sw_mass": c.sw_mass if c else None,
                        "current_mass": cur,
                        "mass": mass_overrides.get(c.link_name) if c else None,
                        # the `inertial:` entry (measured values) and the
                        # centre of mass and tensor the URDF carries now
                        "inertial": inertial_entries.get(
                            c.link_name if c else key),
                        "urdf_inertial": urdf_inertials.get(dl),
                        "mass_overridden_in_sw": bool(
                            getattr(c, "sw_mass_overridden", False)) if c else False,
                        # set when this link is a SolidWorks mirror copy whose
                        # weight was taken from the part it was mirrored from
                        "mass_inherited_from": (
                            getattr(c, "mass_inherited_from", None) if c else None),
                        # set when this LINK itself was generated by
                        # `mirror_limbs:` -- there is no CAD part behind it, so
                        # the material/name columns are empty by nature
                        "mirrored_from": mirror_sources.get(dl),
                        "default_mass": (c.link_name in default_links) if c else False,
                        "reviewed": bool(c and c.link_name in reviewed),
                        "parent_joint": joint_types.get(dl),
                        # the per-link "export this part's shape/weight" switch
                        # (off = a bare coordinate frame in the URDF)
                        "frame_only": bool(
                            key in frame_only
                            or (c and c.link_name in frame_only)),
                        # keyed by the parent joint's id, so a renamed link
                        # or a re-rooted joint keeps its note and its
                        # acknowledgement
                        "joint_note": (jnotes.get(jid) or {}).get("note"),
                        "joint_attention": (
                            None if jid in jreviewed
                            else (jnotes.get(jid) or {}).get("attention")),
                        "joint_reviewed": jid is not None
                        and jid in jreviewed,
                        # how likely a motor turns its parent joint (motor /
                        # authored / shaft / hardware / free / unknown)
                        "joint_drive": (jdrives.get(dl) or {}).get("drive"),
                        "joint_drive_why": (jdrives.get(dl) or {}).get("why")}
                excluded = _names("exclude")
                # raw colour overrides keyed by URDF/viewer link name (composed
                # sub-links like 'linkB_1__part_1' are NOT in `links`, which is
                # built per top-level component, so the viewer keys colours off
                # this map directly instead of compMeta)
                # mass-only links (final URDF link names, so they match the
                # viewer's link names directly) from the build sidecar
                from sw2robot.exporter.report import read_report
                from sw2robot.exporter.ros_export import _read_mass_only
                return self._send_json({"links": links,
                                        "excluded": excluded,
                                        "colors": colors,
                                        "default_mass_links": _default_mass_names(
                                            cls.pkg_dir, cls.urdf_rel,
                                            default_links),
                                        # actual mass of EVERY built URDF link
                                        # (incl. composed/merged sub-links that
                                        # aren't top-level graph components) so
                                        # the mass editor can list them all
                                        "urdf_masses": urdf_masses,
                                        # visual mesh file size per link, for
                                        # the heat view's "file size" metric
                                        "urdf_mesh_bytes": mesh_bytes,
                                        "urdf_mesh_missing": mesh_missing,
                                        "mass_only": sorted(
                                            _read_mass_only(cls.pkg_dir)),
                                        # the `mirror_limbs:` entries, so a link
                                        # panel can show "this limb is mirrored"
                                        # and offer to undo it
                                        "mirror_limbs": _read_mirror_limbs(
                                            cls.pkg_dir, cls.urdf_rel),
                                        # what the last build inferred or
                                        # corrected on its own
                                        "build_report": read_report(
                                            cls.pkg_dir, cls.urdf_rel)})
            if path in ("/api/subassemblies", "/api/canonical_tree",
                        "/api/collapse_preview",
                        "/api/collapsed_preview_urdf"):
                return self._variant_get(
                    path, (query.get("variant") or [""])[0])
            if path == "/api/fs":
                # tiny server-side file browser: the OS file dialog cannot
                # hand a PATH to the page, so the page browses through us
                target = (query.get("path") or [""])[0]
                if not target:
                    roots = []
                    import string
                    for d in string.ascii_uppercase:
                        if os.path.exists(f"{d}:\\"):
                            roots.append(f"{d}:\\")
                    if _Handler.root_dir and os.path.isdir(_Handler.root_dir) \
                            and _Handler.root_dir not in roots:
                        roots.append(_Handler.root_dir)
                    return self._send_json(
                        {"path": "", "parent": None,
                         "dirs": [{"name": r, "path": r, "package": False}
                                  for r in roots],
                         "files": []})
                p = os.path.abspath(target)
                if not os.path.isdir(p):
                    return self._send_json({"error": f"not a dir: {p}"},
                                           400)
                dirs, files = [], []
                try:
                    for e in sorted(os.listdir(p), key=str.lower):
                        full = os.path.join(p, e)
                        if e.startswith(("~$", ".")):
                            continue
                        if os.path.isdir(full):
                            dirs.append({"name": e, "path": full,
                                         "package": _dir_is_package(full)})
                        elif e.lower().endswith((".sldasm", ".sldprt", ".urdf")):
                            files.append({"name": e, "path": full})
                except OSError as e:
                    return self._send_json({"error": str(e)}, 400)
                parent = os.path.dirname(p.rstrip("\\/"))
                return self._send_json(
                    {"path": p,
                     "parent": parent if parent != p else None,
                     "dirs": dirs[:400], "files": files[:400]})
            if path == "/api/history":
                cls = type(self)
                if cls.pkg_dir and not _cad_mode(cls.pkg_dir):   # URDF-mode stack
                    return self._send_json(
                        {"undo": ["edit"] * len(_um["undo"]),
                         "redo": ["edit"] * len(_um["redo"])})
                h = _hist(cls.pkg_dir) if cls.pkg_dir else {"undo": [],
                                                            "redo": []}
                return self._send_json(
                    {"undo": [l for l, _t in h["undo"]],
                     "redo": [l for l, _t in h["redo"]]})
            if path == "/api/swstatus":
                from . import core
                return self._send_json(core.sw_session_status())
            if path == "/api/release_sw":
                # cleanly close the warm session (call BEFORE killing the
                # server process, which would orphan SolidWorks instead)
                had = _sw.get("sess") is not None
                _shutdown_sw()
                return self._send_json({"released": had})
            if path.startswith("/ros-pkg/"):
                from .package_uri import find_package
                rel = path[len("/ros-pkg/"):]
                package, sep, package_rel = rel.partition("/")
                root = find_package(urllib.parse.unquote(package)) if sep else None
                full = self._resolve(root, package_rel) if root else None
                if full is None or not os.path.isfile(full):
                    return self.send_error(404)
                if full.lower().endswith(".3dxml") \
                        and query.get("glb") == ["1"]:
                    return self._send_file(_convert_3dxml_to_glb(full))
                return self._send_file(full)
            if path == "/api/collision/init":
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                key = _collision_key(cls.pkg_dir, cls.urdf_rel)
                with _coll_lock:
                    _select_collision_model(key)
                    if (_coll["ctx"] is None and not _coll["building"]
                            and not _coll["error"]):
                        _coll["building"] = True
                        threading.Thread(target=_build_collision,
                                         args=(key[0], key, cls.pkg_dir,
                                               dict(_coll["multi_dof"])),
                                         daemon=True).start()
                    ready = _coll["ctx"] is not None
                    return self._send_json({
                        "ready": ready, "building": _coll["building"],
                        "error": _coll["error"],
                        "baseline": (len(_coll["ctx"]["sc"].baseline)
                                     if ready else None)})
            if path == "/api/auto_limits":
                # SUBPROCESS sweep (avoids the GIL convoy; see _run_auto_limits).
                # Started ASYNC so the page can poll /api/auto_limits/status for
                # per-joint progress while it runs (the sweep is in the child
                # process, so polling no longer thrashes its GIL).  One at a time.
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                # parse + materialize BEFORE claiming the job, so a bad step/max
                # or a live-URDF write failure can't wedge the "running" flag
                # (no worker would start to clear it)
                try:
                    step = float((query.get("step") or ["10"])[0])
                    mx = float((query.get("max") or ["360"])[0])  # ±2π
                    # backoff margins from the colliding edge: deg / mm
                    margin_deg = float((query.get("margin_deg") or ["2"])[0])
                    margin_mm = float((query.get("margin_mm") or ["2"])[0])
                except ValueError:
                    return self._send_json({"error": "bad step/max/margin"}, 400)
                # URDF-input mode: sweep the live overlay (type edits included)
                try:
                    pkg = cls.pkg_dir
                    _, rel = _um_live_urdf(cls.pkg_dir, cls.urdf_rel)
                except Exception as e:
                    return self._send_json(
                        {"error": f"could not prepare URDF: {e}"}, 500)
                with _limjob_lock:
                    if _limjob["running"]:
                        return self._send_json(
                            {"error": "a limit sweep is already running"}, 409)
                    _limjob.update(running=True, log=[], error=None,
                                   results=None, n=0, total=0, joint=None,
                                   phase="loading", proc=None)
                if not _prog_start("limits", ["load model", "sweep joints"]):
                    with _limjob_lock:
                        _limjob.update(running=False)
                    return self._send_json(
                        {"error": "a job is already running"}, 409)
                _limjob_cancel.clear()

                # NB: must NOT be named `_job` -- that shadows the module-global
                # `_job` (the extraction job) across this whole method and breaks
                # the /api/extract* handlers with an UnboundLocalError.
                def _sweep_job():
                    try:
                        results, err = _run_auto_limits(
                            pkg, rel, step, mx, margin_deg, margin_mm)
                    except Exception as e:           # never leave it "running"
                        results, err = None, f"{type(e).__name__}: {e}"
                    cancelled = err == "__cancelled__"
                    with _limjob_lock:
                        _limjob.update(results=results,
                                       error=None if cancelled else err,
                                       running=False)
                    _prog_finish(error=None if cancelled else err,
                                 cancelled=cancelled,
                                 result={"results": results})

                try:
                    threading.Thread(target=_sweep_job, daemon=True).start()
                except Exception as e:
                    # release the guard the never-started worker can't (see the
                    # export /start handler for why)
                    with _limjob_lock:
                        _limjob.update(running=False)
                    _prog_finish(error=f"{type(e).__name__}: {e}")
                    return self._send_json(
                        {"error": f"failed to start sweep: {e}"}, 500)
                return self._send_json({"started": True})
            if path == "/api/auto_limits/cancel":
                # kill the sweep subprocess (no partial result -- user aborts)
                with _limjob_lock:
                    running, proc = _limjob["running"], _limjob["proc"]
                if running:
                    _limjob_cancel.set()
                    if proc is not None:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                return self._send_json({"cancelling": running})
            if path == "/api/auto_limits/status":
                with _limjob_lock:
                    return self._send_json(
                        {"running": _limjob["running"], "n": _limjob["n"],
                         "total": _limjob["total"], "joint": _limjob["joint"],
                         "phase": _limjob["phase"], "error": _limjob["error"],
                         "results": _limjob["results"],
                         "done": not _limjob["running"]})
            if path == "/api/configurations":
                # what the assembly-configuration picker offers, before the
                # (multi-minute) extract commits to one
                target = (query.get("path") or [""])[0]
                target = os.path.abspath(os.path.expanduser(
                    target.strip().strip('"')))
                if not (os.path.isfile(target)
                        and target.lower().endswith((".sldasm", ".sldprt"))):
                    return self._send_json(
                        {"error": f"not a .sldasm/.sldprt file: {target}"}, 400)
                try:
                    names, src = _configurations_of(target)
                except Exception as e:
                    return self._send_json(
                        {"configurations": [], "source": "error",
                         "error": f"{type(e).__name__}: {e}"})
                return self._send_json({"configurations": names,
                                        "source": src})
            if path == "/api/extract":
                target = (query.get("path") or [""])[0]
                target = os.path.abspath(os.path.expanduser(
                    target.strip().strip('"')))
                if not (os.path.isfile(target)
                        and target.lower().endswith((".sldasm", ".sldprt"))):
                    return self._send_json(
                        {"error": f"not a .sldasm/.sldprt file: {target}"}, 400)
                # "" = keep the file's saved-active configuration
                cfg = (query.get("configuration") or [""])[0].strip() or None
                if not _prog_start("extract", _EXTRACT_STAGES):
                    return self._send_json(
                        {"error": "a job is already running"}, 409)
                with _job_lock:
                    _job.update(running=True, log=[], error=None,
                                package=None, cancel=False, cancelled=False)
                try:
                    threading.Thread(target=_run_extract, args=(target, cfg),
                                     daemon=True).start()
                except Exception as e:
                    # release the guard the never-started worker can't (see the
                    # export /start handler for why)
                    with _job_lock:
                        _job.update(running=False)
                    _prog_finish(error=f"{type(e).__name__}: {e}")
                    return self._send_json(
                        {"error": f"failed to start extract: {e}"}, 500)
                return self._send_json({"started": True})
            if path == "/api/progress":
                # unified live view for extract / export / collision / limits
                return self._send_json(_prog_snapshot())
            if path == "/api/extract/status":
                return self._send_json(_job)
            if path == "/api/extract/cancel":
                # cooperative: the extract thread checks _job["cancel"] at its
                # next progress() checkpoint and aborts (see _run_extract)
                running = _job["running"]
                if running:
                    _job["cancel"] = True
                return self._send_json({"cancelling": running})
            if path == "/api/open":
                target = (query.get("path") or [""])[0]
                try:
                    pkg, rel = _resolve_package(target)
                    _build_missing_base_urdf(pkg, rel)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                cls.pkg_dir, cls.urdf_rel = pkg, rel
                cls.default_variant = None
                cls.robot_name = os.path.splitext(os.path.basename(rel))[0]
                # drop the previous package's overlay + its hidden live URDF, then
                # load the new one (plain URDF -> in-memory overlay; a CAD package
                # uses the joints.yaml + build() path, no overlay)
                _um_close()
                _reset_coll_preview_job()        # drop the previous package's preview
                if not _cad_mode(pkg):
                    _um_load(pkg, rel)
                print(f"[sw2robot.web] open: {cls.robot_name} ({pkg})"
                      f"{'' if _cad_mode(pkg) else ' [urdf-input mode]'}")
                _preconvert_meshes(pkg)
                return self._send_json(self._info())
            if path == "/api/export/zip":
                # SYNCHRONOUS export: kept for the launch_it.sh curl one-liner
                # (which needs a direct URL).  The editor uses the async
                # /start + /download pair below so the build shows progress.
                # NB: deliberately OUTSIDE the shared _prog busy-guard -- the
                # one-liner is fire-and-forget and expects the zip bytes back, so
                # it can't act on a 409.  It therefore runs even while an editor
                # job holds _prog (both may then warm CoACD / the disk cache at
                # once; the cache uses atomic writes, so that is safe if slower).
                cls = type(self)
                params, err = _parse_export_query(cls, query)
                if err:
                    return self._send_json({"error": err[0]}, err[1])
                try:
                    robot_name, params = _export_params(
                        cls.pkg_dir, cls.urdf_rel, cls.robot_name, params)
                except _VariantExportError as e:
                    return self._send_json(
                        {"error": str(e), "validation": e.validation}, 400)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                gate = _export_gate(cls, query)
                if gate:
                    return self._send_json(gate[0], gate[1])
                try:
                    colors = (_read_colors(cls.pkg_dir, cls.urdf_rel)
                              if _cad_mode(cls.pkg_dir)
                              else _um_colors(_um["state"]))
                    with _um_materialized(cls.pkg_dir, cls.urdf_rel):
                        pkg, data = _export_target(cls.pkg_dir, robot_name,
                                                   colors, params)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                fname = _export_fname(robot_name, pkg, params)
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition",
                                 f'attachment; filename="{fname}"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return None
            if path == "/api/export/zip/start":
                # ASYNC export: build in a background thread reporting into _prog;
                # the client watches /api/progress then GETs /download.
                cls = type(self)
                params, err = _parse_export_query(cls, query)
                if err:
                    return self._send_json({"error": err[0]}, err[1])
                try:
                    robot_name, params = _export_params(
                        cls.pkg_dir, cls.urdf_rel, cls.robot_name, params)
                except _VariantExportError as e:
                    return self._send_json(
                        {"error": str(e), "validation": e.validation}, 400)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                gate = _export_gate(cls, query)
                if gate:
                    return self._send_json(gate[0], gate[1])
                gen = _prog_start("export", _export_stages(params))
                if gen is None:
                    return self._send_json(
                        {"error": "a job is already running"}, 409)
                _export_cancel.clear()
                with _export_lock:
                    _export_out.update(data=None, fname=None)
                try:
                    threading.Thread(
                        target=_run_export,
                        args=(cls.pkg_dir, robot_name, cls.urdf_rel,
                              params, gen),
                        daemon=True).start()
                except Exception as e:
                    # the worker never ran, so it can't release the guard --
                    # do it here, else _prog stays "running" and wedges every
                    # later job with no way back short of a restart
                    _prog_finish(error=f"{type(e).__name__}: {e}")
                    return self._send_json(
                        {"error": f"failed to start export: {e}"}, 500)
                return self._send_json({"started": True})
            if path == "/api/export/zip/cancel":
                # cooperative: _run_export checks _export_cancel between
                # links/meshes and finishes as cancelled at the next boundary
                snap = _prog_snapshot()
                running = snap["job"] == "export" and snap["running"]
                if running:
                    _export_cancel.set()
                return self._send_json({"cancelling": running})
            if path == "/api/export/zip/download":
                # single-shot: take the bytes before sending them.  Freeing
                # them only after the write let a request that arrived while
                # this thread was between the write and the free download
                # the same zip a second time.
                with _export_lock:
                    data, fname = _export_out["data"], _export_out["fname"]
                    _export_out.update(data=None, fname=None)
                if data is None:
                    return self._send_json(
                        {"error": "no finished export to download"}, 404)
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Disposition",
                                     f'attachment; filename="{fname}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    # the client went away mid-download: keep the zip for a
                    # retry, unless a newer export has replaced it meanwhile
                    with _export_lock:
                        if _export_out["data"] is None:
                            _export_out.update(data=data, fname=fname)
                    raise
                return None
            if path == "/api/launch_it.sh":
                # one-liner build+launch (robot-compiler style):
                #   curl -s http://<host>/api/launch_it.sh | bash
                # downloads the ROS 2 package zip from /api/export/zip, builds it
                # with colcon and brings up display.launch.py
                cls = type(self)
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                from sw2robot.exporter.ros_export import ros_pkg_name
                pkg_name = (query.get("name") or [""])[0].strip() or None
                pkg = ros_pkg_name(cls.robot_name, pkg_name)
                host = self.headers.get("Host") or "localhost:8090"
                # ack=1: the one-liner is fire-and-forget and can't act on the
                # default-mass gate's 409, so it always bypasses it
                zip_q = "ros=2&meshes=dae&ack=1"
                if pkg_name:
                    zip_q += "&name=" + pkg_name
                zip_url = f"http://{host}/api/export/zip?{zip_q}"
                script = _LAUNCH_IT_SH.format(pkg=pkg, zip_url=zip_url)
                body = script.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/x-shellscript")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return None
            if path == "/api/collision/preview/init":
                cls = type(self)
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                from sw2robot.exporter.ros_export import PREVIEW_COLLISION_MODES
                mode = (query.get("mode") or ["coacd"])[0]
                if mode not in PREVIEW_COLLISION_MODES:
                    return self._send_json(
                        {"error": f"unsupported collision mode: {mode}"}, 400)
                # quality only affects CoACD, but validate it regardless so a
                # malformed value is never silently accepted (and echoed back)
                # for hull
                quality = (query.get("quality") or ["balanced"])[0]
                if quality not in ("balanced", "fine"):
                    return self._send_json(
                        {"error": f"unsupported collision quality: {quality}"},
                        400)
                # same standard-layout requirement as the ZIP export: the
                # generator reads urdf/<name>.urdf + meshes/
                if not _cad_mode(cls.pkg_dir) \
                        and os.path.normpath(os.path.join(cls.pkg_dir, cls.urdf_rel)) \
                        != os.path.normpath(os.path.join(
                            cls.pkg_dir, "urdf", cls.robot_name + ".urdf")):
                    return self._send_json(
                        {"error": "collision generation needs the standard "
                         "<pkg>/urdf/<name>.urdf + <pkg>/meshes/ layout"}, 400)
                with _coll_preview_lock:
                    if _coll_preview_job["running"]:
                        return self._send_json({"error": "already running"}, 409)
                if not _prog_start("collision", ["build collision preview"]):
                    return self._send_json(
                        {"error": "a job is already running"}, 409)
                _reset_coll_preview_job()
                with _coll_preview_lock:
                    _coll_preview_job.update(running=True, quality=quality, mode=mode)
                try:
                    threading.Thread(
                        target=_run_coll_preview_job,
                        args=(cls.pkg_dir, cls.robot_name, cls.urdf_rel, quality,
                              mode),
                        daemon=True).start()
                except Exception as e:
                    # release the guard the never-started worker can't (see the
                    # export /start handler for why)
                    with _coll_preview_lock:
                        _coll_preview_job.update(running=False)
                    _prog_finish(error=f"{type(e).__name__}: {e}")
                    return self._send_json(
                        {"error": f"failed to start collision preview: {e}"}, 500)
                return self._send_json(
                    {"running": True, "quality": quality, "mode": mode})
            if path == "/api/collision/preview/cancel":
                # request stop; the job ends at the next link boundary (CoACD
                # itself is not interruptible mid-link)
                with _coll_preview_lock:
                    if _coll_preview_job["running"]:
                        _coll_preview_job["cancel"] = True
                return self._send_json({"cancelling": True})
            if path == "/api/collision/preview/status":
                with _coll_preview_lock:
                    return self._send_json(dict(_coll_preview_job))
            if path.startswith("/pkg/"):
                if not cls.pkg_dir:
                    return self.send_error(404, "no package open")
                rel = path[len("/pkg/"):]
                is_urdf = urllib.parse.unquote(rel) == cls.urdf_rel
                # ?merged=1 -> serve the fixed-joint-lumped URDF (the viewer's
                # "merge fixed" toggle uses this; mesh refs are unchanged so the
                # same meshes still resolve)
                merged = query.get("merged") == ["1"]

                def _maybe_merge(txt, mass_only=None):
                    if not merged:
                        return txt
                    import xml.etree.ElementTree as _ET

                    from skrobot.urdf import merge_fixed_links

                    from sw2robot.exporter.ros_export import _read_mass_only
                    # fold the mass-only links too, so the "merge fixed" preview
                    # matches what the export produces (build_ros_description folds
                    # them via the same sidecar; a variant's export folds the
                    # variant's own, which its preview carries).  In URDF mode
                    # there is no sidecar -> empty set -> a no-op (build_urdf
                    # already folded them above).
                    if mass_only is None:
                        mass_only = _read_mass_only(cls.pkg_dir)
                    root = _ET.fromstring(txt)
                    merge_fixed_links(root, force_merge=mass_only)
                    return _ET.tostring(root, encoding="unicode")
                # a build variant's preview, rendered in memory
                with _VARIANT_PREVIEW_CACHE_LOCK:
                    preview_urdf = _VARIANT_PREVIEW_URDF.get(
                        (cls.pkg_dir, urllib.parse.unquote(rel)))
                if preview_urdf is not None:
                    text, preview_mass_only = preview_urdf
                    return self._send_bytes(
                        _maybe_merge(text, preview_mass_only).encode("utf-8"),
                        "application/xml")
                # URDF-input mode: the URDF URL is the overlay-applied URDF,
                # computed on the fly so the on-disk file stays the pristine base
                # (decode first -- urdf_rel is decoded, but the URL may carry %20)
                if (is_urdf and _um["state"] is not None
                        and not _cad_mode(cls.pkg_dir)):
                    from . import core
                    # keep mass-only links in the editor view (geometry stripped,
                    # link + fixed joint preserved) so their joint row stays and
                    # the user can toggle the flag back off; the merged view DOES
                    # fold them, matching what the export produces
                    served = _rewrite_package_urls(
                        core.build_urdf(_um["state"], sanitize=False,
                                        fold_mass_only=merged),
                        cls.urdf_rel, cls.pkg_dir)
                    return self._send_bytes(_maybe_merge(served).encode("utf-8"),
                                            "application/xml")
                full = self._resolve(cls.pkg_dir, rel)
                if full is None or not os.path.isfile(full):
                    return self.send_error(404)
                if is_urdf and merged:
                    with open(full, encoding="utf-8") as f:
                        return self._send_bytes(
                            _maybe_merge(f.read()).encode("utf-8"),
                            "application/xml")
                if full.lower().endswith(".3dxml") \
                        and query.get("glb") == ["1"]:
                    return self._send_file(_convert_3dxml_to_glb(full))
                return self._send_file(full)
            # other static assets from sw2robot/editor/web/
            full = self._resolve(WEB_DIR, path)
            if full and os.path.isfile(full):
                return self._send_file(full)
            if path.startswith("/vendor/"):
                # three.js / urdf-loader are not in this install: say why
                print(f"[sw2robot.web] ERROR: {path} not found -- the "
                      f"vendored web libraries are missing; "
                      f"{vendor_fetch.FETCH_HINT}", file=sys.stderr)
                return self.send_error(
                    404, "vendored web library missing; "
                         + vendor_fetch.FETCH_HINT)
            return self.send_error(404)
        except BrokenPipeError:
            pass
        except Exception as e:           # surface failures to the client
            print(f"[sw2robot.web] {self.path}: {e!r}")
            try:
                self.send_error(500, str(e))
            except Exception:
                pass

    def _switch_configuration(self, body):
        """Make saved configuration ``body["configuration"]`` the package's
        active one and rebuild from its snapshot; a failed rebuild puts the
        previous selection back."""
        from sw2robot.exporter import snapshots
        from sw2robot.exporter.ros_export import _atomic_write

        cls = type(self)
        pkg = cls.pkg_dir
        with _configuration_lock:
            index = snapshots.read(pkg) if pkg and _cad_mode(pkg) else {}
            name = body.get("configuration") if isinstance(body, dict) else None
            if (not isinstance(name, str) or name not in index.get("snapshots", {})
                    or set(body) != {"configuration"}):
                return self._send_json({"error": "unknown offline configuration"}, 400)
            path = os.path.join(pkg, snapshots.INDEX)
            with open(path, "rb") as f:
                previous = f.read()
            yml = os.path.join(pkg, cls.robot_name + ".joints.yaml")
            snapshots.write(pkg, {**index, "active": name})
            done = False
            try:
                _rebuild(pkg, yml)
                done = True
            finally:
                if not done:
                    _atomic_write(path, previous)
                    snapshots.activate(pkg, index)
                    _rebuild(pkg, yml)
        return self._send_json(self._info())

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/configuration":
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError as exc:
                return self._send_json({"error": f"Invalid JSON: {exc}"}, 400)
            try:
                return self._switch_configuration(body)
            except (ValueError, OSError) as exc:
                return self._send_json({"error": str(exc)}, 500)
        try:
            if parsed.path == "/api/collision":
                _t0 = time.time()
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                angles = body.get("angles") or {}
                cls = type(self)
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                key = _collision_key(cls.pkg_dir, cls.urdf_rel)
                _t1 = time.time()
                with _coll_lock:
                    _select_collision_model(key)
                    ctx = _coll["ctx"]
                    if ctx is None:
                        return self._send_json({"ready": False})
                    _set_collision_pose(ctx["joints"], angles)
                    pairs = sorted(tuple(sorted(p))
                                   for p in ctx["sc"].new_pairs())
                    # the posed links in the root link's frame, for a
                    # caller checking that its pose is the one collided
                    poses = _link_poses(ctx["robot"],
                                        body.get("link_poses") or ())
                _t2 = time.time()
                links = sorted({l for p in pairs for l in p})
                if os.environ.get("SW2ROBOT_TIME_COLLISION"):
                    print(f"[sw2robot.web] /api/collision read={_t1-_t0:.3f}s "
                          f"compute={_t2-_t1:.3f}s", flush=True)
                return self._send_json({"ready": True, "pairs": pairs,
                                        "links": links, "link_poses": poses})
            if parsed.path == "/api/set_limits":
                # CAD mode: the range goes into joints.yaml, the package is
                # rebuilt, and a joint counts as applied when the rebuilt URDF
                # has the range; URDF mode edits the overlay.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                limits = body.get("limits") or []
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._um_reply(_um_set_limits, limits)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                linv = package_names(txt, cls.pkg_dir).link_row_refs
                doc = _parse_doc(txt)
                changed_yaml = False
                parsed_limits = [(lm.get("child"),
                                  float(lm.get("lower", 0.0)),
                                  float(lm.get("upper", 0.0)),
                                  bool(lm.get("continuous")))
                                 for lm in limits]
                refusal = _joint_type_refusal(
                    cls.pkg_dir, cls.urdf_rel,
                    [c for c, _lo, _hi, cont in parsed_limits if not cont],
                    ("revolute", "prismatic"), "a range")
                if refusal is not None:
                    return self._send_json({"error": refusal}, 409)
                no_row = []
                live = _live_rows(cls.pkg_dir, txt)
                for child, lo, hi, cont in parsed_limits:
                    ky = _set_joint_limit(doc, linv.get(child, child),
                                          lo, hi, cont, live)
                    changed_yaml = changed_yaml or bool(ky)
                    if not ky:
                        no_row.append(child)
                unsaved = _unsaved_joint_edits(cls.pkg_dir, cls.urdf_rel,
                                               no_row, "limits")
                if unsaved and not changed_yaml:
                    return self._send_json(
                        {"error": "; ".join(unsaved.values())}, 409)
                if changed_yaml:
                    err = _commit_and_build(
                        cls.pkg_dir, yml, doc.text,
                        f"limits x{len(parsed_limits) - len(no_row)}",
                        cls.urdf_rel)
                    if err is not None:
                        return self._send_json(
                            {"error": f"rebuild failed, joints.yaml not "
                                      f"changed: {err}"}, 500)
                _, by_child = _rebuilt_joints(cls.pkg_dir, cls.urdf_rel)
                applied, missed = [], []
                for child, lo, hi, cont in parsed_limits:
                    ok = child not in no_row and _limit_in_joint(
                        by_child.get(child), lo, hi, cont)
                    (applied if ok else missed).append(child)
                print(f"[sw2robot.web] set_limits: {len(applied)} applied, "
                      f"{len(missed)} not matched")
                return self._send_json({"applied": applied, "missed": missed,
                                        "not_saved": list(unsaved.values())})
            if parsed.path == "/api/set_physics":
                # effort/velocity + <dynamics>/<safety_controller>/<calibration>
                # per joint (matched by child).  Payload carries the COMPLETE
                # desired physics; a null field clears it.  CAD mode saves it to
                # joints.yaml and rebuilds (applied = in the rebuilt URDF); URDF
                # mode edits the overlay (same split as /api/set_limits).
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                items = body.get("physics") or []
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._um_reply(_um_set_physics, items)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                linv = package_names(txt, cls.pkg_dir).link_row_refs
                doc = _parse_doc(txt)
                changed_yaml = False
                refusal = _joint_type_refusal(
                    cls.pkg_dir, cls.urdf_rel,
                    [it.get("child") for it in items],
                    ("revolute", "prismatic", "continuous"), "physics")
                if refusal is not None:
                    return self._send_json({"error": refusal}, 409)
                no_row = []
                live = _live_rows(cls.pkg_dir, txt)
                for it in items:
                    child = it.get("child")
                    ky = _set_joint_physics_yaml(
                        doc, linv.get(child, child), it, live)
                    changed_yaml = changed_yaml or bool(ky)
                    if not ky:
                        no_row.append(child)
                unsaved = _unsaved_joint_edits(cls.pkg_dir, cls.urdf_rel,
                                               no_row, "physics")
                if unsaved and not changed_yaml:
                    return self._send_json(
                        {"error": "; ".join(unsaved.values())}, 409)
                if changed_yaml:
                    err = _commit_and_build(
                        cls.pkg_dir, yml, doc.text,
                        f"physics x{len(items) - len(no_row)}", cls.urdf_rel)
                    if err is not None:
                        return self._send_json(
                            {"error": f"rebuild failed, joints.yaml not "
                                      f"changed: {err}"}, 500)
                _, by_child = _rebuilt_joints(cls.pkg_dir, cls.urdf_rel)
                applied, missed = [], []
                for it in items:
                    child = it.get("child")
                    ok = child not in no_row and _physics_in_joint(
                        by_child.get(child), it)
                    (applied if ok else missed).append(child)
                print(f"[sw2robot.web] set_physics: {len(applied)} applied, "
                      f"{len(missed)} not matched")
                return self._send_json({"applied": applied, "missed": missed,
                                        "not_saved": list(unsaved.values())})
            if parsed.path == "/api/set_axis":
                # reverse one or more joints' + direction (axis negated, limits
                # swapped, mimic negated; frame kept).  joints: [<urdf joint
                # name>, ...].  Self-inverse.  CAD mode records it as
                # `flip_axis` in joints.yaml (with that file's limits / mimic
                # converted) and rebuilds; a joint counts as flipped when its
                # rebuilt axis is the old one negated.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                names = body.get("joints") or []
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._um_reply(_um_set_axis, names)
                pkg = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, pkg + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": f"{pkg}.joints.yaml not found -- a flip "
                                  f"is kept there; re-extract this package "
                                  f"once"}, 400)
                with open(yml, encoding="utf-8") as f:
                    ytxt = f.read()
                with open(os.path.join(cls.pkg_dir, cls.urdf_rel),
                          encoding="utf-8") as f:
                    utxt = f.read()
                by_name, _ = _rebuilt_joints(cls.pkg_dir, cls.urdf_rel)
                before = {jn: _axis_of(by_name.get(jn)) for jn in names}
                unsaved = []
                try:
                    ydoc = _parse_doc(ytxt)
                    live = _live_rows(cls.pkg_dir, ytxt)
                    for jn in names:
                        try:
                            _flip_in_package_yaml(ydoc, utxt, jn,
                                                  cls.pkg_dir, live)
                        except _UnsavedJointEdit as e:
                            unsaved.append(str(e))
                except Exception as e:
                    return self._send_json(
                        {"error": f"flip failed: {e}"}, 500)
                if unsaved:
                    # refused, as a limit edit on such a joint is: nothing
                    # is written, so the joints with a row are not flipped
                    # either
                    return self._send_json({"error": "; ".join(unsaved)},
                                           409)
                if ydoc.text != ytxt:
                    err = _commit_and_build(
                        cls.pkg_dir, yml, ydoc.text,
                        f"flip axis x{len(names)}", cls.urdf_rel)
                    if err is not None:
                        return self._send_json(
                            {"error": f"rebuild failed, joints.yaml not "
                                      f"changed: {err}"}, 500)
                by_name, _ = _rebuilt_joints(cls.pkg_dir, cls.urdf_rel)
                applied, missed = [], []
                for jn in names:
                    ok = _axis_reversed(before[jn],
                                        _axis_of(by_name.get(jn)))
                    (applied if ok else missed).append(jn)
                print(f"[sw2robot.web] set_axis: {len(applied)} flipped, "
                      f"{len(missed)} not matched")
                return self._send_json({"applied": applied, "missed": missed,
                                        "not_saved": []})
            if parsed.path == "/api/set_types":
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                changes = body.get("changes") or []
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._um_reply(_um_set_types, changes)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": f"{name}.joints.yaml not found -- this "
                                  f"package predates config templates; "
                                  f"re-extract it once"}, 400)
                from . import core
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                linv = package_names(txt, cls.pkg_dir).link_row_refs
                doc = _parse_doc(txt)
                applied, missed = [], []
                # "mass_only" is a front-end-only joint type: it maps to a fixed
                # joint PLUS the child component on the `mass_only:` list (weight
                # kept, geometry dropped).  Picking any real type clears it.
                accepted = (*core.JOINT_TYPES, "mass_only")
                live = _live_rows(cls.pkg_dir, txt)
                mass_add, mass_remove = set(), set()
                for ch in changes:
                    c, t = ch.get("child"), ch.get("type")
                    c = linv.get(c, c)
                    if t not in accepted or not c:
                        missed.append(ch)
                        continue
                    eff = "fixed" if t == "mass_only" else t
                    # match by CHILD only: in a spanning tree each link is
                    # a child exactly once, and the URDF renames the root
                    # link to base_link while the yaml keeps the component
                    # name -- so the parent is NOT a reliable key
                    row = _row_by_child(doc, c, live)
                    if row is not None:
                        doc.set_type(row, eff)
                        (mass_add if t == "mass_only" else mass_remove).add(c)
                    (applied if row is not None else missed).append(ch)
                if mass_add:
                    _refuse_shapeless_with_collision(
                        cls.pkg_dir, cls.urdf_rel, txt, mass_add, "mass_only")
                if mass_add or mass_remove:
                    doc.update_list("mass_only", add=sorted(mass_add),
                                    remove=sorted(mass_remove))
                if mass_add:
                    # as /api/set_mass_only: mass-only leaves frame-only
                    doc.update_list("frame_only", remove=sorted(mass_add))
                txt = doc.text
                if applied:
                    err = _commit_and_build(
                        cls.pkg_dir, yml, txt, f"joint type x{len(applied)}",
                        cls.urdf_rel)
                    if err is not None:
                        return self._send_json(
                            {"error": f"rebuild failed, joints.yaml not "
                                      f"changed: {err}"}, 500)
                    _invalidate_preview_parts()
                print(f"[sw2robot.web] set_types: {len(applied)} applied, "
                      f"{len(missed)} not matched")
                # every joint's <origin> and <axis> in the rebuilt URDF: a
                # fixed <-> movable flip can move the child's frame (the build
                # aligns a moving joint's frame with its axis), and with it
                # the origins of the joints below; the editor moves the frame
                # in its live model from these
                by_name, _ = _rebuilt_joints(cls.pkg_dir, cls.urdf_rel)
                origins = {}
                for jn, j in by_name.items():
                    o, ax = j.find("origin"), j.find("axis")
                    origins[jn] = {
                        "xyz": "0 0 0" if o is None else o.get("xyz", "0 0 0"),
                        "rpy": "0 0 0" if o is None else o.get("rpy", "0 0 0"),
                        "axis": None if ax is None else ax.get("xyz")}
                return self._send_json(
                    {"applied": [c.get("name") for c in applied],
                     "missed": [c.get("name") for c in missed],
                     "origins": origins})
            if parsed.path == "/api/set_mimic":
                # changes: [{child, master, multiplier, offset}] to link a
                # follower joint to a driver, or {child, clear: true} to unlink.
                # CAD mode saves to joints.yaml and rebuilds; a change counts as
                # applied when the rebuilt URDF has it.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                changes = body.get("changes") or []
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._um_reply(_um_set_mimic, changes)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": f"{name}.joints.yaml not found -- re-extract "
                                  f"this package once"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                linv = package_names(txt, cls.pkg_dir).link_row_refs
                # store each master by its joint key, which a later rename of
                # the master leaves alone (the build maps it to the URDF name);
                # masters an older editor stored by URDF name move over too
                from sw2robot.exporter.state import MULTI_DOF_URDF_JOINT_TYPES

                parsed_urdf = _parse_urdf(cls.pkg_dir, cls.urdf_rel)
                multi_dof = [j for j in (parsed_urdf or {}).get("joints", [])
                             if j["type"] in MULTI_DOF_URDF_JOINT_TYPES]
                multi_names = {j["name"] for j in multi_dof}
                multi_children = {j["child_link"] for j in multi_dof}
                jkeys = package_names(txt).stale_joint_displays()
                doc = _parse_doc(txt)
                n_old = _repoint_mimic_masters(doc, jkeys)
                live = _live_rows(cls.pkg_dir, txt)
                changed_yaml = bool(n_old)
                wanted = []            # (change, (master, mult, off, clear))
                no_row, saved_any = [], False
                for ch in changes:
                    child = ch.get("child")
                    master = ch.get("master")
                    clear = bool(ch.get("clear"))
                    if not child or (not clear and (
                        not master or master in multi_names or child in multi_children
                    )):
                        wanted.append((ch, None))
                        continue
                    mult = float(ch.get("multiplier", 1.0))
                    off = float(ch.get("offset", 0.0))
                    ky = _set_mimic_yaml(doc, linv.get(child, child),
                                         jkeys.get(master, master), mult,
                                         off, clear, live=live)
                    changed_yaml = changed_yaml or bool(ky)
                    if ky:
                        saved_any = True
                    else:
                        no_row.append(child)
                    wanted.append((ch, (master, mult, off, clear)))
                unsaved = _unsaved_joint_edits(cls.pkg_dir, cls.urdf_rel,
                                               no_row, "mimic")
                if unsaved and not saved_any:
                    return self._send_json(
                        {"error": "; ".join(unsaved.values())}, 409)
                if changed_yaml:
                    err = _commit_and_build(
                        cls.pkg_dir, yml, doc.text,
                        f"mimic x{len(changes) - len(no_row)}", cls.urdf_rel)
                    if err is not None:
                        return self._send_json(
                            {"error": f"rebuild failed, joints.yaml not "
                                      f"changed: {err}"}, 500)
                _, by_child = _rebuilt_joints(cls.pkg_dir, cls.urdf_rel)
                applied, missed = [], []
                for ch, want in wanted:
                    child = ch.get("child")
                    ok = (want is not None and child not in no_row
                          and _mimic_in_joint(by_child.get(child), *want))
                    (applied if ok else missed).append(ch)
                print(f"[sw2robot.web] set_mimic: {len(applied)} applied, "
                      f"{len(missed)} not matched")
                return self._send_json(
                    {"applied": [c.get("child") for c in applied],
                     "missed": [c.get("child") for c in missed],
                     "not_saved": list(unsaved.values())})
            if parsed.path == "/api/redetect_couplings":
                # Re-run the AUTO closed-loop (four-bar) detection on the cached
                # CAD graph and MERGE the resulting <mimic> couplings into the
                # existing joints.yaml -- keeping the user's types/renames/base/
                # limits.  A re-extract reuses the config (directed path) and so
                # never re-detects; this is the non-destructive way to pick the
                # couplings up on a package built before the feature existed.
                cls = type(self)
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "re-detect needs the CAD graph.json "
                                  "(re-extract this package once)"}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                gj = os.path.join(cls.pkg_dir, "graph.json")
                if not (os.path.exists(yml) and os.path.exists(gj)):
                    return self._send_json(
                        {"error": "joints.yaml / graph.json missing -- "
                                  "re-extract this package once"}, 400)

                from sw2robot.exporter import jointcfg as _jointcfg
                from sw2robot.exporter import model as _M
                from sw2robot.exporter.state import GraphState
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                cfg = _jointcfg.loads(txt) or {}
                # detect on the AUTO tree, but rooted at the user's chosen base
                # so the joint names line up with their config
                graph = GraphState.load(gj)
                comps, adjacency, _gnd = _M.from_graph(
                    graph, exclude=list(cfg.get("exclude") or []),
                    expand=cfg.get("expand"), no_expand=cfg.get("no_expand"),
                    pkg_dir=cls.pkg_dir)
                base = _M.choose_base(comps, _gnd, cfg.get("base"), adjacency)
                joints = _M.build_tree(comps, adjacency, base)
                by_name = {j.name: j for j in joints}
                doc = _parse_doc(txt)
                applied, missed, drivers = [], [], {}
                for j in joints:
                    m = j.mimic
                    if not (m and m.get("poly")):
                        continue
                    ky = _set_mimic_yaml(
                        doc, j.child, m["joint"], m.get("multiplier", 1.0),
                        m.get("offset", 0.0), False, poly=m.get("poly"))
                    # the follower's real swing (the loop constrains it)
                    if j.lower is not None and j.upper is not None:
                        _set_joint_limit(doc, j.child, j.lower, j.upper,
                                         False)
                    drivers[m["joint"]] = True
                    (applied if ky else missed).append(j.child)
                # the driver's travel is bounded by the four-bar toggle, not the
                # default +-pi -- push that limit too
                for dn in drivers:
                    dj = by_name.get(dn)
                    if dj is not None and dj.lower is not None \
                            and dj.upper is not None:
                        _set_joint_limit(doc, dj.child, dj.lower, dj.upper,
                                         False)
                txt = doc.text
                if not applied:
                    return self._send_json({"detected": 0, "applied": [],
                                            "missed": missed})
                err = _commit_and_build(
                    cls.pkg_dir, yml, txt, f"re-detect mimic x{len(applied)}",
                    cls.urdf_rel)
                if err is not None:
                    return self._send_json(
                        {"error": f"rebuild failed, joints.yaml not "
                                  f"changed: {err}"}, 500)
                print(f"[sw2robot.web] redetect_couplings: {len(applied)} "
                      f"applied, {len(missed)} not matched")
                return self._send_json(
                    {"detected": len(applied) + len(missed),
                     "applied": applied, "missed": missed})
            if parsed.path in VARIANT_POSTS:
                return self._variant_post(parsed.path)
            if parsed.path == "/api/set_base":
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                new_root = body.get("link")
                if not cls.pkg_dir or not new_root:
                    return self._send_json({"error": "no package/link"}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                # a renamed link comes back as its display name -> component
                inv = package_names(txt, cls.pkg_dir).link_row_refs
                new_root = inv.get(new_root, new_root)
                if _cad_mode(cls.pkg_dir):
                    try:
                        parts = _model_parts(cls.pkg_dir, txt)
                        limb = _mirrored_limb_holding(cls.pkg_dir, txt,
                                                      new_root)
                    except ValueError as e:
                        return self._send_json({"error": str(e)}, 400)
                    if new_root not in parts:
                        # a link the build makes without a part of its own
                        # (a mirrored copy, a port, a frame): `base:` names a
                        # part, and the build would keep the old root
                        return self._send_json(
                            {"error": f"'{body.get('link')}' is not a part "
                                      f"of the assembly (a generated link, "
                                      f"a port or a frame), so it cannot be "
                                      f"the root"}, 400)
                    if limb is not None:
                        return self._send_json(
                            {"error": f"'{body.get('link')}' is in the limb "
                                      f"mirror_limbs copies from '{limb}': "
                                      f"as the root, that limb would hold "
                                      f"the rest of the robot and the copy "
                                      f"with it.  Turn that mirrored limb "
                                      f"off first"}, 409)
                # a directed joints list must stay a tree rooted at `base:`
                # or _config_parent_map drops edges.  FIRST compute the
                # path new_root -> old_root from the original text, THEN
                # flip those entries (flipping while walking ping-pongs on
                # the entry just flipped)
                doc = _parse_doc(txt)
                up = {str(r.child): str(r.parent) for r in doc.rows()
                      if r.parent is not None and r.child is not None}
                path, cur, seen = [], new_root, set()
                while cur in up and cur not in seen:
                    seen.add(cur)
                    path.append((up[cur], cur))      # original (parent,child)
                    cur = up[cur]
                # each row keeps its joint id (pinned with `name:`) and
                # the relative motion its range allows
                graph_path = (os.path.join(cls.pkg_dir, "graph.json")
                              if _cad_mode(cls.pkg_dir) else None)
                try:
                    flips, ranges_reversed = _reroot_rows(graph_path, doc,
                                                          path)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                if flips != len(path):
                    return self._send_json(
                        {"error": f"re-root inconsistent: {flips}/"
                                  f"{len(path)} edges flipped"}, 500)
                # a commented-out `# base:` line becomes the entry
                doc.set_section("base", new_root, at="start", uncomment=True)
                # root_rpy/root_xyz were authored relative to the OLD base;
                # carrying them onto a new base puts the origin in a
                # nonsense place -- re-rooting starts from the new
                # component's own frame (undo restores the whole yaml)
                for key in ("root_rpy", "root_xyz", "root_z_offset"):
                    doc.remove_section(key)
                planes = []
                if graph_path:
                    try:
                        planes = _keep_mirror_planes(
                            graph_path, _yaml_config(txt), doc)
                    except ValueError as e:
                        return self._send_json(
                            {"error": f"{e}; joints.yaml not changed"}, 409)
                dropped, frame_moved = [], []
                if graph_path:
                    from sw2robot.exporter.state import GraphState

                    gs = GraphState.load(graph_path)
                    try:
                        frame_moved = _move_link_frame_settings(
                            doc, gs, _yaml_config(txt),
                            meshes_dir=os.path.join(
                                os.path.dirname(graph_path), "meshes"))
                    except ValueError as e:
                        return self._send_json(
                            {"error": f"re-root: {e}; joints.yaml not "
                                      f"changed"}, 400)
                    dropped = _drop_root_variant_settings(doc, gs)
                txt = doc.text
                err = _commit_and_build(
                    cls.pkg_dir, yml, txt, f"re-root to {new_root}",
                    cls.urdf_rel)
                if err is not None:
                    return self._send_json(
                        {"error": f"rebuild failed, joints.yaml not "
                                  f"changed: {err}"}, 500)
                _invalidate_preview_parts()
                print(f"[sw2robot.web] set_base: {new_root} "
                      f"({flips} edges re-rooted)")
                if ranges_reversed:
                    print("[sw2robot.web] set_base: range and mimic turned "
                          "around to keep the motion of: "
                          + ", ".join(ranges_reversed))
                if dropped:
                    print("[sw2robot.web] set_base: dropped the parent/joint "
                          "settings of variant root links: "
                          + ", ".join(dropped))
                if frame_moved:
                    print("[sw2robot.web] set_base: re-expressed in the new "
                          "link frames: " + ", ".join(frame_moved))
                if planes:
                    print("[sw2robot.web] set_base: mirror planes renamed "
                          "for the new base link: " + ", ".join(planes))
                return self._send_json({"base": new_root, "flipped": flips,
                                        "ranges_reversed": ranges_reversed,
                                        "variant_root_settings_dropped":
                                        dropped,
                                        "frame_settings_moved": frame_moved,
                                        "mirror_planes_renamed": planes})
            if parsed.path == "/api/set_root_pose":
                # click-to-align: origin at `xyz`, +Z along `zdir` (both in
                # the CURRENT root frame).  Compose with the existing
                # root_rpy/root_xyz/root_z_offset and write back.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                import numpy as np
                from skrobot.coordinates.math import rpy2homogeneous

                from sw2robot.exporter.geometry import matrix_to_xyz_rpy
                from sw2robot.exporter.jointsdoc import Flow, format_number
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                doc = _parse_doc(txt)
                rpy0, xyz0, z0 = _read_root_pose(doc.data or {})
                M_old = rpy2homogeneous(*rpy0)
                M_old[:3, 3] = (M_old[:3, :3]
                                @ (np.asarray(xyz0, float)
                                   + np.asarray([0, 0, z0], float)))
                p = np.asarray(body.get("xyz") or [0, 0, 0], float)
                zdir = body.get("zdir")
                D = np.eye(4)
                if body.get("absolute"):
                    # numeric fields: replace instead of composing.  yaml
                    # semantics: rotate first, then translate in the
                    # rotated frame (matches _finalize_tree)
                    M_old = np.eye(4)
                    D = rpy2homogeneous(*(body["absolute"].get("rpy")
                                          or [0, 0, 0]))
                    D[:3, 3] = D[:3, :3] @ np.asarray(
                        body["absolute"].get("xyz") or [0, 0, 0], float)
                    p = D[:3, 3].copy()     # the late D[:3,3]=p must not
                    zdir = None             # clobber the absolute shift
                elif body.get("rpy") is not None:
                    # +-90 deg style rotation delta about the CURRENT axes
                    D = rpy2homogeneous(*body["rpy"])
                if zdir is not None:
                    # MINIMAL rotation taking +Z onto zdir (Rodrigues), so
                    # an already-aligned normal changes nothing -- a basis
                    # built from an arbitrary 'up' would add a surprise yaw
                    # (shared with /api/add_port via _rot_z_to)
                    D[:3, :3] = _rot_z_to(zdir)
                D[:3, 3] = p
                M_new = M_old @ D
                R_new = M_new[:3, :3]
                xyz_new = R_new.T @ M_new[:3, 3]
                _, rpy_new = matrix_to_xyz_rpy(M_new)
                for key, val in (("root_rpy", rpy_new), ("root_xyz", xyz_new)):
                    doc.set_section(
                        key, Flow([format_number(x, ".6g") for x in val]),
                        at="start")
                doc.remove_section("root_z_offset")
                # a mirrored limb is reflected through a plane of the root
                # frame: turning or shifting that frame would move the copy
                # against the side it mirrors, though a root frame change
                # moves no link against another (the viewer only re-seats
                # the robot) -- name the same plane in the new frame
                planes = []
                if _cad_mode(cls.pkg_dir):
                    try:
                        planes = _keep_mirror_planes(
                            os.path.join(cls.pkg_dir, "graph.json"),
                            _yaml_config(txt), doc,
                            instead="keep the root frame",
                            atol=_ROOT_POSE_PLANE_ATOL)
                    except ValueError as e:
                        return self._send_json(
                            {"error": f"{e}; joints.yaml not changed"}, 409)
                txt = doc.text
                err = _commit_and_build(
                    cls.pkg_dir, yml, txt, "root frame change",
                    cls.urdf_rel)
                if err is not None:
                    return self._send_json(
                        {"error": f"rebuild failed, joints.yaml not "
                                  f"changed: {err}"}, 500)
                _invalidate_preview_parts()
                print(f"[sw2robot.web] set_root_pose: xyz={p.tolist()} "
                      f"zdir={zdir}")
                if planes:
                    print("[sw2robot.web] set_root_pose: mirror planes "
                          "renamed for the new root frame: "
                          + ", ".join(planes))
                return self._send_json({"rpy": list(rpy_new),
                                        "xyz": list(xyz_new),
                                        "mirror_planes_renamed": planes})
            if parsed.path == "/api/client_log":
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                out = os.path.join(_DATA_DIR, "_client_report.json")
                with open_lf(out) as f:
                    json.dump(body, f, ensure_ascii=False, indent=1)
                print(f"[sw2robot.web] CLIENT REPORT -> {out}")
                print(f"  controlsEnabled={body.get('controlsEnabled')} "
                      f"dragging={body.get('dragManipulating')} "
                      f"hover={body.get('dragHovered')} "
                      f"cover={body.get('coverPresent')} "
                      f"eaters={body.get('eventEaters')}")
                return self._send_json({"saved": out})
            if parsed.path == "/api/set_exclude":
                # exclude COMPONENT(s) from the built URDF entirely (yaml
                # `exclude:` list), or restore.  {name} or {names: [...]} (a
                # whole subtree, deleted in one rebuild); {clear: true} restores.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                names = body.get("names")
                if names is None and body.get("name") is not None:
                    names = [body.get("name")]
                names = [x for x in (names or []) if x]
                if not cls.pkg_dir or (not names and not body.get("clear")):
                    return self._send_json({"error": "no package/name"}, 400)
                pkg = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, pkg + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                linv = package_names(txt, cls.pkg_dir).link_keys    # renamed link -> component
                names = [linv.get(x, x) for x in names]
                if (_cad_mode(cls.pkg_dir) and body.get("on", True)
                        and not body.get("clear")):
                    from sw2robot.exporter.state import GraphState

                    try:
                        known = _model_parts(cls.pkg_dir, txt)
                    except ValueError as e:
                        return self._send_json({"error": str(e)}, 400)
                    gs = GraphState.load(
                        os.path.join(cls.pkg_dir, "graph.json"))
                    known |= {c.name for c in gs.components}
                    known |= {c.link_name for c in gs.components}
                    unknown = [x for x in names if x not in known]
                    if unknown:
                        # a link the build makes without a part (a mirrored
                        # copy, a port, a frame): `exclude:` names parts, so
                        # the link would stay
                        return self._send_json(
                            {"error": f"not a part of the assembly (a "
                                      f"generated link, a port or a "
                                      f"frame), so it cannot be excluded: "
                                      f"{', '.join(unknown)}"}, 400)
                commit_label = (
                    "restore excluded" if body.get("clear")
                    else (f"exclude {names[0][:30]}"
                          + (f" +{len(names) - 1}" if len(names) > 1
                             else "")))
                # a freshly created exclude: block goes at the top of the file
                doc = _parse_doc(txt)
                excluded = doc.update_list(
                    "exclude", clear=bool(body.get("clear", False)),
                    add=names if body.get("on", True) else (),
                    remove=names, at="start")
                # without a base: the root is the mate-graph hub, which an
                # exclusion can move to another part, and a mirrored limb is
                # reflected through a plane of the root frame
                planes = []
                if _cad_mode(cls.pkg_dir):
                    try:
                        planes = _keep_mirror_planes(
                            os.path.join(cls.pkg_dir, "graph.json"),
                            _yaml_config(txt), doc,
                            instead="make a part the root first")
                    except _MirrorPlaneMoved as e:
                        return self._send_json(
                            {"error": f"{e}; joints.yaml not changed"}, 409)
                    except ValueError:
                        # the edit does not build: the rebuild below
                        # refuses it with the reason, as without a mirror
                        planes = []
                txt = doc.text
                err = _commit_and_build(
                    cls.pkg_dir, yml, txt, commit_label,
                    cls.urdf_rel)
                if err is not None:
                    return self._send_json(
                        {"error": f"rebuild failed, joints.yaml not "
                                  f"changed: {err}"}, 500)
                _invalidate_preview_parts()
                print(f"[sw2robot.web] set_exclude: {names} "
                      f"on={body.get('on', True)} clear={body.get('clear')}")
                if planes:
                    print("[sw2robot.web] set_exclude: mirror planes renamed "
                          "for the new root: " + ", ".join(planes))
                return self._send_json({"excluded": excluded,
                                        "mirror_planes_renamed": planes})
            if parsed.path == "/api/set_sw2urdf_mode":
                # How much of the classic add-in's embedded configuration to
                # follow (joints.yaml `sw2urdf_config:`).  'sw2urdf_compat'
                # its OWN export -- authored axis signs and its mass/inertia --
                # and needs the serialized payload, so refuse it up front with
                # the reason rather than letting the rebuild fail deep inside.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                mode = str(body.get("mode") or "").strip().lower()
                if mode not in SW2URDF_MODES:
                    return self._send_json(
                        {"error": f"unknown mode {body.get('mode')!r}; "
                                  f"use one of {', '.join(SW2URDF_MODES)}"}, 400)
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                status = _sw2urdf_status(cls.pkg_dir, cls.urdf_rel)
                if mode == "sw2urdf_compat" and not status["payload"]:
                    return self._send_json(
                        {"error": "this package carries no embedded SW2URDF "
                                  "payload to migrate"
                                  + (" -- the assembly is add-in configured "
                                     "but the payload was not captured; "
                                     "re-extract it" if status["marker"]
                                     else ""),
                         "sw2urdf": status}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                doc = _parse_doc(txt)
                doc.set_section("sw2urdf_config", mode, at="start")
                # the add-in's configuration roots the robot at its own root
                # link, in the frame it authored, whatever base: says: a
                # mirrored limb is reflected through a plane of that frame
                planes = []
                if _cad_mode(cls.pkg_dir):
                    try:
                        planes = _keep_mirror_planes(
                            os.path.join(cls.pkg_dir, "graph.json"),
                            _yaml_config(txt), doc,
                            instead="keep the SW2URDF mode")
                    except _MirrorPlaneMoved as e:
                        return self._send_json(
                            {"error": f"{e}; joints.yaml not changed"}, 409)
                    except ValueError:
                        # the edit does not build: the rebuild below
                        # refuses it with the reason, as without a mirror
                        planes = []
                txt = doc.text
                err = _commit_and_build(
                    cls.pkg_dir, yml, txt, f"sw2urdf_config: {mode}",
                    cls.urdf_rel)
                if err is not None:
                    return self._send_json(
                        {"error": f"rebuild failed, joints.yaml not "
                                  f"changed: {err}"}, 500)
                print(f"[sw2robot.web] set_sw2urdf_mode: {mode}")
                if planes:
                    print("[sw2robot.web] set_sw2urdf_mode: mirror planes "
                          "renamed for the new root frame: "
                          + ", ".join(planes))
                return self._send_json(
                    {"sw2urdf": _sw2urdf_status(cls.pkg_dir, cls.urdf_rel),
                     "mirror_planes_renamed": planes})
            if parsed.path == "/api/set_material":
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                link = body.get("link")
                density = body.get("density")     # None = remove override
                if not cls.pkg_dir or not link:
                    return self._send_json({"error": "no package/link"}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                link = package_names(txt, cls.pkg_dir).link_keys.get(link, link)
                doc = _parse_doc(txt)
                _set_number_override(doc, "densities", link, density)
                if density:
                    # a density and a target mass are two ways to define the
                    # same weight -- keep them mutually exclusive per link
                    _set_number_override(doc, "masses", link, None)
                txt = doc.text
                err = _commit_and_build(
                    cls.pkg_dir, yml, txt, f"material of {link[:30]}",
                    cls.urdf_rel)
                if err is not None:
                    return self._send_json(
                        {"error": f"rebuild failed, joints.yaml not "
                                  f"changed: {err}"}, 500)
                print(f"[sw2robot.web] set_material: {link} -> {density}")
                return self._send_json({"link": link, "density": density})
            if parsed.path == "/api/set_masses":
                # per-link TARGET mass (kg): rescales the inertial to an exact
                # weight (issue #29).  Mirrors set_material but writes a `masses:`
                # block; mutually exclusive with a density override, so setting a
                # mass clears any `densities:` entry for the link.  None removes it.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                link = body.get("link")
                mass = body.get("mass")           # None = remove override
                if not cls.pkg_dir or not link:
                    return self._send_json({"error": "no package/link"}, 400)
                if mass is not None:
                    try:
                        mass = float(mass)
                    except (TypeError, ValueError):
                        return self._send_json(
                            {"error": f"mass {body.get('mass')!r} is not a number"},
                            400)
                    if not (mass > 0):
                        return self._send_json(
                            {"error": "mass must be positive"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "target mass is only editable in CAD mode; "
                                  "use set_inertial in URDF-input mode"}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                link = package_names(txt, cls.pkg_dir).link_keys.get(link, link)
                doc = _parse_doc(txt)
                _set_number_override(doc, "masses", link, mass)
                if mass is not None:
                    _set_number_override(doc, "densities", link, None)
                txt = doc.text
                err = _commit_and_build(
                    cls.pkg_dir, yml, txt, f"mass of {link[:30]}",
                    cls.urdf_rel)
                if err is not None:
                    return self._send_json(
                        {"error": f"rebuild failed, joints.yaml not "
                                  f"changed: {err}"}, 500)
                print(f"[sw2robot.web] set_masses: {link} -> {mass}")
                return self._send_json({"link": link, "mass": mass})
            if parsed.path == "/api/set_link_inertial":
                # the joint config's `inertial:` entry of a link: any of mass,
                # com, ixx..izz, in the link frame as the URDF writes it.
                # `inertial: null` clears the entry (back to the CAD values).
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                link = body.get("link")
                entry = body.get("inertial")
                if not cls.pkg_dir or not link:
                    return self._send_json({"error": "no package/link"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "the inertial entry is only editable in "
                                  "CAD mode; use set_inertial in URDF-input "
                                  "mode"}, 400)
                from sw2robot.exporter.jointcfg import ConfigError
                from sw2robot.exporter.jointsdoc import Flow, format_number
                from sw2robot.exporter.mass_model import parse_inertial_entry
                if entry is not None:
                    try:
                        entry = parse_inertial_entry(link, entry)
                    except ConfigError as e:
                        return self._send_json({"error": str(e)}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                link = package_names(txt, cls.pkg_dir).link_keys.get(link, link)
                doc = _parse_doc(txt)
                if entry:
                    def num(v):
                        return format_number(v, ".10g")
                    doc.set_map_entry("inertial", link, Flow({
                        k: Flow([num(x) for x in v]) if k == "com" else num(v)
                        for k, v in entry.items()}), at="start")
                else:
                    doc.remove_map_entry("inertial", link)
                txt = doc.text
                err = _commit_and_build(
                    cls.pkg_dir, yml, txt, f"inertial of {link[:30]}",
                    cls.urdf_rel)
                if err is not None:
                    return self._send_json(
                        {"error": f"rebuild failed, joints.yaml not "
                                  f"changed: {err}"}, 500)
                print(f"[sw2robot.web] set_link_inertial: {link} -> {entry}")
                return self._send_json({"link": link, "inertial": entry})
            if parsed.path == "/api/set_mass_reviewed":
                # acknowledge (or un-acknowledge) that a link's default SW mass
                # has been reviewed -- clears the export gate for it WITHOUT
                # changing any geometry, so no rebuild is needed.  Stored as a
                # `mass_reviewed:` list in joints.yaml.  {link} or {links:
                # [...]}: a list is one edit, so one undo takes it back.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                links = body.get("links")
                if links is None:
                    links = [body.get("link")]
                links = [x for x in links if x]
                on = bool(body.get("reviewed", True))
                if not cls.pkg_dir or not links:
                    return self._send_json({"error": "no package/link"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "mass review is a CAD-mode concept"}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                keys = package_names(txt, cls.pkg_dir).link_keys
                links = list(dict.fromkeys(keys.get(x, x) for x in links))
                if on:
                    from sw2robot.exporter.state import GraphState

                    gs = GraphState.load(
                        os.path.join(cls.pkg_dir, "graph.json"))
                    # the parts the build makes links of (an expanded
                    # sub-assembly's included), the ones the panel reads
                    # the mark back for
                    parts = _link_components(gs, _yaml_config(txt))
                    known = ({c.link_name for c in parts}
                             | {c.name for c in parts})
                    unknown = [x for x in links if x not in known]
                    if unknown:
                        # only a part's SolidWorks mass is judged
                        # (_default_mass_links): a mirror_limbs copy takes
                        # its source's mass, and a port has none
                        return self._send_json(
                            {"error": f"not a part of the assembly (a "
                                      f"generated link, a port or a "
                                      f"frame), so no SolidWorks mass to "
                                      f"review: "
                                      f"{', '.join(repr(x) for x in unknown)}"},
                            400)
                doc = _parse_doc(txt)
                reviewed = doc.update_list("mass_reviewed",
                                           add=links if on else (),
                                           remove=links)
                txt = doc.text
                _commit_yaml(cls.pkg_dir, yml, txt,
                             f"review mass of {links[0][:30]}"
                             + (f" +{len(links) - 1}" if len(links) > 1
                                else ""), cls.urdf_rel)
                print(f"[sw2robot.web] set_mass_reviewed: {links} on={on}")
                return self._send_json({"link": links[0], "links": links,
                                        "reviewed": on,
                                        "mass_reviewed": reviewed})
            if parsed.path == "/api/set_joint_reviewed":
                # acknowledge that one of the classifier's guesses has been
                # looked at: clears its attention badge without changing the
                # model, so no rebuild is needed.  Mirrors
                # /api/set_mass_reviewed; stored as `joint_reviewed:`.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                link = body.get("link")
                on = bool(body.get("reviewed", True))
                if not cls.pkg_dir or not link:
                    return self._send_json({"error": "no package/link"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "joint review is a CAD-mode concept"}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                # stored by the id of the link's parent joint (the browser
                # sends the link's display name), which neither a rename
                # nor a re-root changes; an entry an older editor wrote for
                # the same joint (its child component) is replaced
                jid_of = joint_ids_by_child(cls.pkg_dir, cls.urdf_rel, txt)
                jid = jid_of.get(link)
                if jid is None:
                    # the component name instead of the display name
                    inv = package_names(txt, cls.pkg_dir).link_keys
                    jid = next((v for d, v in jid_of.items()
                                if inv.get(d, d) == link), None)
                if jid is None:
                    return self._send_json(
                        {"error": f"'{link}' has no parent joint"}, 400)
                old = _joint_reviewed_ids(txt).get(jid, [])
                doc = _parse_doc(txt)
                jrev = doc.update_list("joint_reviewed",
                                       add=[jid] if on else (),
                                       remove=[*old, jid])
                txt = doc.text
                _commit_yaml(cls.pkg_dir, yml, txt,
                             f"review joint {jid[:30]}", cls.urdf_rel)
                print(f"[sw2robot.web] set_joint_reviewed: {jid} on={on}")
                return self._send_json({"link": link, "joint": jid,
                                        "reviewed": on,
                                        "joint_reviewed": jrev})
            if parsed.path == "/api/set_mass_only":
                # toggle a link's mass-only flag (keep the weight, drop the
                # geometry).  Stored in the `mass_only:` list; the build enforces
                # "fixed child only" and warns otherwise.  Rebuilds.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                link = body.get("link")
                on = bool(body.get("on", True))
                if not cls.pkg_dir or not link:
                    return self._send_json({"error": "no package/link"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "mass-only is edited via set_types in "
                                  "URDF-input mode"}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                link = package_names(txt, cls.pkg_dir).link_keys.get(link, link)
                if on:
                    _refuse_shapeless_with_collision(
                        cls.pkg_dir, cls.urdf_rel, txt, [link], "mass_only")
                doc = _parse_doc(txt)
                doc.update_list("mass_only", add=[link] if on else (),
                                remove=() if on else [link])
                if on:
                    # mass-only and frame-only are two ways to drop the
                    # shape, and the build lets frame-only win: asking for
                    # the weight back is leaving frame-only, in the same edit
                    doc.update_list("frame_only", remove=[link])
                txt = doc.text
                err = _commit_and_build(
                    cls.pkg_dir, yml, txt, f"mass-only {link[:30]}",
                    cls.urdf_rel)
                if err is not None:
                    return self._send_json(
                        {"error": f"rebuild failed, joints.yaml not "
                                  f"changed: {err}"}, 500)
                from sw2robot.exporter.ros_export import _read_mass_only
                applied = link in _read_mass_only(cls.pkg_dir)
                _invalidate_preview_parts()
                print(f"[sw2robot.web] set_mass_only: {link} on={on} "
                      f"applied={applied}")
                return self._send_json({"link": link, "on": on,
                                        "applied": applied})
            if parsed.path == "/api/set_collision":
                # one link's `collision:` entry (mode + primitives); entry
                # None clears it.  Validated, saved with an undo step, and
                # rebuilt -- a build the entry breaks (a missing file, CoACD
                # not installed) rolls the config back and says why.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                link = body.get("link")
                if not cls.pkg_dir or not link:
                    return self._send_json({"error": "no package/link"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "collision geometry is set in a CAD "
                                  "package's joints.yaml"}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    before = f.read()
                try:
                    doc = _parse_doc(before)
                    key, entry = _set_link_collision_yaml(
                        doc, link, body.get("entry"), key=body.get("key"),
                        pkg_dir=cls.pkg_dir)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                txt = doc.text
                if txt == before:
                    return self._send_json({"link": link, "key": key,
                                            "entry": entry, "changed": False})
                err = _commit_and_build(
                    cls.pkg_dir, yml, txt,
                    body.get("label") or f"collision of {link[:30]}",
                    cls.urdf_rel)
                if err is not None:
                    return self._send_json(
                        {"error": f"rebuild failed, collision of {link} not "
                                  f"changed: {err}"}, 400)
                _invalidate_preview_parts()
                print(f"[sw2robot.web] set_collision: {link} ({key}) -> {entry}")
                return self._send_json({"link": link, "key": key,
                                        "entry": entry, "changed": True})
            if parsed.path == "/api/collision/fit":
                # fit primitives to a link's mesh (or a box of it); returns
                # them for the panel to add -- nothing is saved here
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                link = body.get("link")
                if not cls.pkg_dir or not link:
                    return self._send_json({"error": "no package/link"}, 400)
                import xml.etree.ElementTree as ET

                from sw2robot.exporter import collision_fit as F
                try:
                    urdf_path = os.path.join(cls.pkg_dir, cls.urdf_rel)
                    mesh = F.link_mesh(ET.parse(urdf_path).getroot(),
                                       cls.pkg_dir, link)
                    region = body.get("region")
                    if region:
                        mesh = F.crop_to_box(mesh, region.get("center"),
                                             region.get("half_extents"))
                    taken = set(body.get("taken") or [])
                    method = body.get("method")
                    if method == "spheres":
                        prims = F.fit_spheres(
                            mesh, max_error=body.get("max_error"),
                            count=body.get("count"), taken=taken)
                    elif method == "capsules":
                        prims = F.fit_capsule_chain(
                            mesh, segments=body.get("segments"),
                            max_error=body.get("max_error"), taken=taken)
                    else:
                        return self._send_json(
                            {"error": f"method must be 'spheres' or "
                                      f"'capsules', got {method!r}"}, 400)
                    report = F.fit_report(mesh, prims)
                except (ValueError, TypeError) as e:
                    return self._send_json({"error": str(e)}, 400)
                print(f"[sw2robot.web] collision fit: {link} {method} -> "
                      f"{len(prims)} primitive(s), {report}")
                return self._send_json(
                    {"link": link, "primitives": [p.to_config() for p in prims],
                     "report": report})
            if parsed.path == "/api/set_frame_only":
                # toggle a link's frame-only flag: the link stays in the tree
                # (it may carry a joint axis) but exports as a BARE FRAME -- no
                # visual, no collision, no inertial.  For CAD-only parts whose
                # shape and weight are both fictional, e.g. a 'dummy_axis'.
                # Stored in the `frame_only:` list.  Rebuilds.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                link = body.get("link")
                on = bool(body.get("on", True))
                if not cls.pkg_dir or not link:
                    return self._send_json({"error": "no package/link"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "frame-only needs a CAD package (graph.json)"},
                        400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                link = package_names(txt, cls.pkg_dir).link_keys.get(link, link)
                if on:
                    _refuse_shapeless_with_collision(
                        cls.pkg_dir, cls.urdf_rel, txt, [link], "frame_only")
                doc = _parse_doc(txt)
                doc.update_list("frame_only", add=[link] if on else (),
                                remove=() if on else [link])
                if on:
                    # a frame has no weight either: drop a mass-only entry the
                    # build would otherwise keep in the file but ignore
                    doc.update_list("mass_only", remove=[link])
                txt = doc.text
                err = _commit_and_build(
                    cls.pkg_dir, yml, txt, f"frame-only {link[:30]}",
                    cls.urdf_rel)
                if err is not None:
                    return self._send_json(
                        {"error": f"rebuild failed, joints.yaml not "
                                  f"changed: {err}"}, 500)
                _invalidate_preview_parts()
                print(f"[sw2robot.web] set_frame_only: {link} on={on}")
                return self._send_json({"link": link, "on": on})
            if parsed.path == "/api/set_mirror_limb":
                # Generate the limb on the other side of the robot from this one
                # (`mirror_limbs:`), or drop a previously generated one.  For an
                # assembly that only models torso + one arm + one leg.
                #
                # The build is the only thing that can say whether generation
                # actually worked -- a rename that collides, a plane that does
                # not fit, a limb whose meshes cannot be written all come back as
                # a refusal there.  So capture the build's own report and, if it
                # refused, ROLL THE CONFIG BACK and hand the reason to the user:
                # a green toast over a robot that did not change is exactly the
                # kind of silent success this editor should never show.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                link = body.get("link")
                on = bool(body.get("on", True))
                plane = str(body.get("plane") or "xz").lower()
                src = (body.get("rename_from") or "").strip()
                dst = (body.get("rename_to") or "").strip()
                prefix = (body.get("prefix") or "").strip()
                attach_to = (body.get("attach_to") or "").strip()
                if not cls.pkg_dir or not link:
                    return self._send_json({"error": "no package/link"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "mirroring a limb needs a CAD package "
                                  "(graph.json)"}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                doc = _parse_doc(txt)
                comp = package_names(txt, cls.pkg_dir).link_keys.get(link, link)
                specs = _read_mirror_limbs(cls.pkg_dir, cls.urdf_rel)
                idx = next((i for i, sp in enumerate(specs)
                            if sp.get("root") in (link, comp)), None)
                if on:
                    if idx is not None:
                        return self._send_json(
                            {"error": f"'{link}' already mirrors a limb"}, 400)
                    # a prefix always yields a fresh name, so it is what a
                    # robot whose limb links carry no side marker to swap uses
                    if not prefix:
                        if not src or not dst or src == dst:
                            return self._send_json(
                                {"error": "give a prefix, or a rename_from / "
                                          "rename_to pair that differs -- the "
                                          "generated links need names of their "
                                          "own"}, 400)
                        if src not in comp:
                            return self._send_json(
                                {"error": f"'{src}' does not appear in "
                                          f"'{comp}', so the rename would leave "
                                          f"the generated links unnamed"}, 400)
                    from sw2robot.exporter.jointsdoc import Flow
                    commit_label = f"mirror limb {comp[:30]}"
                    item = {"root": comp, "plane": plane}
                    if prefix:
                        item["prefix"] = prefix
                    else:
                        item["rename"] = Flow({src: dst})
                    if attach_to:
                        item["attach_to"] = attach_to
                    doc.append_list_item("mirror_limbs", item)
                else:
                    if idx is None:
                        return self._send_json(
                            {"error": f"'{link}' does not mirror a limb"}, 400)
                    commit_label = f"un-mirror limb {comp[:30]}"
                    # the position in the list as written (specs skips
                    # malformed entries)
                    raw = doc.get(("mirror_limbs",)) or []
                    pos = next(i for i, sp in enumerate(raw)
                               if isinstance(sp, dict)
                               and sp.get("root") in (link, comp))
                    doc.remove_list_item("mirror_limbs", pos)
                txt = doc.text
                import contextlib
                import io as _io

                buf = _io.StringIO()
                refused = []

                def _build_checked():
                    # a build that refuses the limb still succeeds: treat
                    # its refusal as a failed rebuild, so the file goes back
                    with contextlib.redirect_stdout(buf):
                        _rebuild(cls.pkg_dir, yml)
                    hit = re.search(
                        r"mirror_limbs '[^']*': NOT generated -- (.*)",
                        buf.getvalue())
                    if on and hit:
                        refused.append(hit.group(1).strip())
                        raise ValueError(refused[-1])

                err = _commit_and_build(cls.pkg_dir, yml, txt, commit_label,
                                        cls.urdf_rel, build=_build_checked)
                out = buf.getvalue()
                print(out, end="")
                if refused:
                    return self._send_json({"error": refused[-1]}, 400)
                if err is not None:
                    return self._send_json(
                        {"error": f"rebuild failed, joints.yaml not "
                                  f"changed: {err}"}, 500)
                _invalidate_preview_parts()
                print(f"[sw2robot.web] set_mirror_limb: {comp} on={on} "
                      f"plane={plane} "
                      + (f"prefix={prefix}" if prefix else f"{src}->{dst}"))
                # The limb generated fine, but it may hang off a parent that a
                # joint already drives -- the copy then rides the original's
                # actuator and the robot silently has half the DOF the user
                # expected.  Pass the build's warning up so the panel can say
                # so at the moment they press the button.
                shared = re.search(
                    r"WARN: the copy hangs off the same parent as '"
                    + re.escape(comp)
                    + r"', which joint '([^']*)' drives"
                      r".*?set attach_to: (\S+)", out, re.S)
                return self._send_json({"ok": True, "link": comp, "on": on,
                                        "plane": plane,
                                        "prefix": prefix or None,
                                        "attach_to": attach_to or None,
                                        "shared_joint": (shared.group(1)
                                                         if shared else None),
                                        "suggest_attach_to": (shared.group(2)
                                                              if shared
                                                              else None),
                                        "rename": ({src: dst}
                                                   if on and not prefix
                                                   else None)})
            if parsed.path == "/api/set_color":
                # per-link visual colour override, stored as a `colors:` block in
                # joints.yaml ({component name -> '#RRGGBB'}).  The viewer paints
                # it client-side, so NO rebuild is needed here; the exporter bakes
                # it into the <visual> .dae/.glb at export time.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                link = body.get("link")
                color = body.get("color")         # None / '' removes the override
                if not cls.pkg_dir or not link:
                    return self._send_json({"error": "no package/link"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._um_reply(_um_set_color, link, color)
                norm = None
                if color:
                    h = str(color).strip().lstrip("#").lower()
                    if not re.fullmatch(r"[0-9a-f]{6}", h):
                        return self._send_json(
                            {"error": f"invalid color {color!r}: want #RRGGBB"},
                            400)
                    norm = "#" + h
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                comp = package_names(txt, cls.pkg_dir).link_keys.get(link, link)
                doc = _parse_doc(txt)
                if norm:
                    # written quoted: a bare '#...' is a YAML comment
                    doc.set_map_entry("colors", comp, norm, at="start")
                else:
                    doc.remove_map_entry("colors", comp)
                txt = doc.text
                _commit_yaml(cls.pkg_dir, yml, txt,
                             f"color of {comp[:30]}", cls.urdf_rel)
                print(f"[sw2robot.web] set_color: {comp} -> {norm}")
                return self._send_json({"link": comp, "color": norm})
            if parsed.path == "/api/set_inertial":
                # per-link inertial override (mass / com / inertia).  URDF-input
                # mode only: a CAD package derives inertia from the mesh + density
                # at build time, so it has no overlay to write to here.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "inertial editing is only available in "
                                  "URDF-input mode"}, 400)
                return self._um_reply(_um_set_inertial, body)
            if parsed.path == "/api/rename":
                # rename a link or joint to a user-chosen name.  Stored as a
                # component->display overlay in joints.yaml (link_names /
                # joint_names; the root uses root_link_name), applied at build.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                kind = body.get("kind")
                old = (body.get("old") or "").strip()
                new = (body.get("new") or "").strip()
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                # an empty `new` means "reset this name to its default"
                reset = (new == "")
                if kind not in ("link", "joint") or not old:
                    return self._send_json(
                        {"error": "kind ('link'|'joint') and old required"}, 400)
                if not reset and not _VALID_NAME.match(new):
                    return self._send_json(
                        {"error": f"invalid name '{new}' -- letters / digits / "
                                  f"underscore, not starting with a digit"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._um_reply(_um_rename, kind, old, new)
                pkg = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, pkg + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found -- re-extract once"},
                        400)
                tag = "link" if kind == "link" else "joint"
                cur = _urdf_names(cls.pkg_dir, cls.urdf_rel, tag)
                if old not in cur:
                    return self._send_json({"error": f"no {kind} '{old}'"}, 400)
                if not reset and new in cur and new != old:
                    return self._send_json(
                        {"error": f"'{new}' already names another {kind}"}, 400)
                if old == new:
                    return self._send_json(
                        {"ok": True, "kind": kind, "old": old, "new": new})
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                doc = _parse_doc(txt)
                if kind == "joint":
                    # a mimic an older editor stored by the master's URDF name
                    # would keep that name through the rename / reset; give it
                    # the joint key, which neither changes
                    _repoint_mimic_masters(doc, package_names(txt).stale_joint_displays())
                is_root = (kind == "link"
                           and old == _urdf_root_link(cls.pkg_dir, cls.urdf_rel))
                mapkey = "link_names" if kind == "link" else "joint_names"
                key = rename_inverse(_read_cfg(txt), mapkey).get(old, old)
                port = _port_named(doc, kind, old)
                if port is not None:
                    # a port's link and joint are named by its `ports:`
                    # entry, which `link_names:` / `joint_names:` do not reach
                    commit_label = (f"{'reset' if reset else 'rename'} "
                                    f"{kind} name {old}")
                    _rename_port(doc, port, kind, None if reset else new)
                elif reset:
                    commit_label = f"reset {kind} name {old}"
                    if is_root:
                        # the template's commented line stays
                        doc.remove_section("root_link_name")
                    else:
                        doc.remove_map_entry(mapkey, key)
                else:
                    commit_label = f"rename {kind} {old}->{new}"
                    if is_root:
                        # the root's display name; the template's commented
                        # `# root_link_name:` line becomes the entry
                        doc.set_section("root_link_name", new, at="start",
                                        uncomment=True)
                    else:
                        doc.set_map_entry(mapkey, key, new, at="start")
                txt = doc.text

                def _build_and_check():
                    # the rebuilt URDF must carry the new name: a rename the
                    # build does not apply is not kept
                    _rebuild(cls.pkg_dir, yml)
                    if not reset and new not in _urdf_names(
                            cls.pkg_dir, cls.urdf_rel, tag):
                        raise ValueError(f"the build did not name a {kind} "
                                         f"'{new}'")

                err = _commit_and_build(cls.pkg_dir, yml, txt, commit_label,
                                        cls.urdf_rel, build=_build_and_check)
                if err is not None:
                    return self._send_json(
                        {"error": f"rebuild failed, joints.yaml not "
                                  f"changed: {err}"}, 500)
                if kind == "link":
                    _invalidate_preview_parts()
                print(f"[sw2robot.web] "
                      f"{'reset' if reset else 'rename'} {kind}: {old}"
                      f"{'' if reset else ' -> ' + new}")
                return self._send_json(
                    {"ok": True, "kind": kind, "old": old, "new": new})
            if parsed.path == "/api/add_port":
                # click-to-add a coordinate-only link (robot-compiler dummy_link
                # port): origin at `xyz`, +Z along `zdir`, both in the clicked
                # LINK's frame.  Appended to `ports:` and auto-named by build
                # (dummy_link, dummy_link2 ...).  Mirrors /api/set_root_pose but
                # targets a link instead of the root.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                link = body.get("link")
                if not cls.pkg_dir or not link:
                    return self._send_json({"error": "no package/link"}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                doc = _parse_doc(txt)
                # the rest of joints.yaml is keyed by the COMPONENT link name;
                # reverse-map the on-screen (display) name so resolve_ports'
                # LinkIndex finds the tip link
                comp = package_names(txt, cls.pkg_dir).link_keys.get(link, link)
                # the build resolves a port's parent among the model's links
                # before it adds the ports, so a port on another port would
                # be skipped (its link is the entry's `name`, by default
                # dummy_link, dummy_link2 ...)
                ports = [p if isinstance(p, dict) else {}
                         for p in (doc.data or {}).get("ports") or []]
                port_links = {str(p.get("name") or (
                    "dummy_link" if i == 0 else f"dummy_link{i + 1}"))
                    for i, p in enumerate(ports)}
                if link in port_links or comp in port_links:
                    return self._send_json(
                        {"error": f"'{link}' is a port, not a link of the "
                                  f"assembly; add the port on the link it "
                                  f"hangs from"}, 400)
                import math

                def _vec3(v, default):
                    v = default if v is None else v
                    try:
                        v = [float(x) for x in v]
                    except (TypeError, ValueError):
                        return None
                    return v if len(v) == 3 \
                        and all(math.isfinite(x) for x in v) else None

                xyz = _vec3(body.get("xyz"), [0, 0, 0])
                if xyz is None:
                    return self._send_json(
                        {"error": "xyz must be 3 finite numbers"}, 400)
                # full orientation: prefer an explicit rpy (the gizmo sends one),
                # else derive it from the +Z direction (the click-on-face flow)
                if body.get("rpy") is not None:
                    rpy = _vec3(body.get("rpy"), None)
                    if rpy is None:
                        return self._send_json(
                            {"error": "rpy must be 3 finite numbers"}, 400)
                else:
                    zdir = _vec3(body.get("zdir"), [0, 0, 1])
                    if zdir is None:
                        return self._send_json(
                            {"error": "zdir must be 3 finite numbers"}, 400)
                    rpy = _zdir_to_rpy(zdir)
                # optional user-chosen names for the dummy_link + its fixed joint
                pname = (body.get("name") or "").strip()
                jname = (body.get("joint_name") or "").strip()
                for label, nm in (("name", pname), ("joint_name", jname)):
                    if nm and not _VALID_NAME.match(nm):
                        return self._send_json(
                            {"error": f"invalid {label} '{nm}' -- letters / "
                                      f"digits / underscore, not starting with a "
                                      f"digit"}, 400)
                from sw2robot.exporter.jointsdoc import Flow, format_number

                def fmt(v):
                    return Flow([format_number(x, ".6g") for x in v])

                item = {"parent": comp, "xyz": fmt(xyz), "rpy": fmt(rpy)}
                if pname:
                    item["name"] = pname
                if jname:
                    item["joint_name"] = jname
                doc.append_list_item("ports", item)
                txt = doc.text
                err = _commit_and_build(
                    cls.pkg_dir, yml, txt, f"add port on {comp[:30]}",
                    cls.urdf_rel)
                if err is not None:
                    return self._send_json(
                        {"error": f"rebuild failed, joints.yaml not "
                                  f"changed: {err}"}, 500)
                print(f"[sw2robot.web] add_port: parent={comp} "
                      f"name={pname or '(auto)'} xyz={xyz} rpy={rpy}")
                return self._send_json(
                    {"ok": True, "parent": comp, "name": pname,
                     "xyz": xyz, "rpy": rpy})
            if parsed.path == "/api/remove_port":
                # drop a previously-added dummy_link port by its emitted name
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                pname = body.get("name")
                if not cls.pkg_dir or not pname:
                    return self._send_json({"error": "no package/name"}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found"}, 400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                doc = _parse_doc(txt)
                ports = (doc.data or {}).get("ports") or []
                idx = None
                for i, p in enumerate(ports):
                    pn = (p or {}).get("name") or (
                        "dummy_link" if i == 0 else f"dummy_link{i + 1}")
                    if pn == pname:
                        idx = i
                        break
                if idx is None:
                    return self._send_json({"error": f"no port '{pname}'"}, 400)
                doc.remove_list_item("ports", idx)
                txt = doc.text
                err = _commit_and_build(
                    cls.pkg_dir, yml, txt, f"remove port {pname}",
                    cls.urdf_rel)
                if err is not None:
                    return self._send_json(
                        {"error": f"rebuild failed, joints.yaml not "
                                  f"changed: {err}"}, 500)
                print(f"[sw2robot.web] remove_port: {pname}")
                return self._send_json({"ok": True, "name": pname})
            if parsed.path == "/api/clear_mesh_cache":
                # wipe meshes/ so the next extract re-exports every mesh from
                # SolidWorks.  Normally unnecessary -- the cache invalidates
                # itself on a CAD edit (mtime) and on a configuration change
                # (meshes/cache_manifest.json) -- but it is the way to rule the
                # cache out when an export looks wrong.
                cls = type(self)
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if _job["running"]:
                    return self._send_json(
                        {"error": "an extraction is running"}, 409)
                src, cfg = _graph_origin(cls.pkg_dir)
                n, size = _clear_mesh_cache(cls.pkg_dir)
                print(f"[sw2robot.web] mesh cache invalidated: {n} mesh(es), "
                      f"{size} B under {cls.pkg_dir} (files kept; the "
                      f"re-extract rebuilds them)")
                return self._send_json({"ok": True, "removed": n,
                                        "bytes": size,
                                        "source_assembly": src,
                                        "configuration": cfg})
            if parsed.path == "/api/reset_names":
                # drop ALL rename overlays -> every link/joint back to default
                cls = type(self)
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._um_reply(_um_reset_names)
                pkg = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, pkg + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json({"error": "joints.yaml not found"},
                                           400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                # only the rename overlays -- root_link_name is also a module
                # config (the base_link input port), so a renamed root is reset
                # individually, not wiped here
                doc = _parse_doc(txt)
                if not (doc.has(("link_names",)) or doc.has(("joint_names",))):
                    return self._send_json({"ok": True, "reset": 0})
                _repoint_mimic_masters(doc, package_names(txt).stale_joint_displays())
                doc.remove_section("link_names")
                doc.remove_section("joint_names")
                txt = doc.text
                err = _commit_and_build(
                    cls.pkg_dir, yml, txt, "reset all names",
                    cls.urdf_rel)
                if err is not None:
                    return self._send_json(
                        {"error": f"rebuild failed, joints.yaml not "
                                  f"changed: {err}"}, 500)
                _invalidate_preview_parts()
                print("[sw2robot.web] reset all names to default")
                return self._send_json({"ok": True})
            if parsed.path in ("/api/undo", "/api/redo"):
                cls = type(self)
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                src = "undo" if parsed.path.endswith("undo") else "redo"
                dst = "redo" if src == "undo" else "undo"
                if not _cad_mode(cls.pkg_dir):       # URDF-input mode: overlay stack
                    if not _um[src]:
                        return self._send_json({"error": f"nothing to {src}"}, 400)
                    _um[dst].append(_um_overlay_json(_um["state"]))
                    _um_restore(_um[src].pop())
                    _invalidate_preview_parts()
                    return self._send_json(
                        {"done": src, "undo": len(_um["undo"]),
                         "redo": len(_um["redo"])})
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                h = _hist(cls.pkg_dir)
                if not h[src]:
                    return self._send_json({"error": f"nothing to {src}"},
                                           400)
                history = {"undo": list(h["undo"]), "redo": list(h["redo"])}
                label, snap = h[src].pop()
                with open(yml, encoding="utf-8") as f:
                    current = f.read()
                h[dst].append((label, current))
                with open_lf(yml) as f:
                    f.write(snap)
                try:
                    _rebuild(cls.pkg_dir, yml)
                except Exception as e:
                    # the step did not take: file and history as they were
                    _restore_yaml(cls.pkg_dir, yml, current, history)
                    return self._send_json(
                        {"error": f"rebuild failed, {src} not done: {e}"},
                        500)
                _invalidate_preview_parts()
                print(f"[sw2robot.web] {src}: {label}")
                return self._send_json(
                    {"done": src, "label": label,
                     "undo": len(h["undo"]), "redo": len(h["redo"])})
            if parsed.path == "/api/update/apply":
                # download the latest Release asset, swap the running binary and
                # relaunch (frozen build only).  Returns immediately; the UI
                # polls /api/update/status for progress.
                from . import update
                n = int(self.headers.get("Content-Length", 0))
                if n:
                    self.rfile.read(n)          # drain body so keep-alive survives
                return self._send_json(update.start_update())
            return self.send_error(404)
        except BrokenPipeError:
            pass
        except JointsYamlRefused as e:
            print(f"[sw2robot.web] {self.path}: joints.yaml left unchanged, "
                  f"the edit would add: {e}")
            return self._send_json(
                {"error": "the edit would leave joints.yaml broken, so it "
                          f"was not saved: {e}",
                 "problems": e.problems}, 409)
        except ConfigError as e:
            print(f"[sw2robot.web] {self.path}: joints.yaml not edited: {e}")
            return self._send_json(
                {"error": f"joints.yaml cannot be edited: {e}"}, 400)
        except Exception as e:
            print(f"[sw2robot.web] {self.path}: {e!r}")
            try:
                self.send_error(500, str(e))
            except Exception:
                pass

    def log_message(self, fmt, *args):   # quiet; errors print above
        pass


class _EditorServer(socketserver.ThreadingTCPServer):
    """The editor's HTTP server, with a listen backlog the page can fill.

    The editor page fetches about a hundred scripts at once.  socketserver's
    default backlog is 5; when it is full, Windows refuses the connection
    instead of leaving it to be retried, so on a busy machine (the accept
    thread short of CPU) a script such as i18n.js fails to load and the page
    comes up without it.
    """

    request_queue_size = 128


def _bind_free_port(handler, port, tries=20, wait_first=0.0):
    """Bind a ThreadingTCPServer on the first free port >= ``port``.

    A second editor instance (or a leftover one) would otherwise collide on the
    default port and the launch crashes with ``WinError 10048`` (address in
    use); walking forward to the next free port lets every instance just come
    up. Returns ``(httpd, bound_port)``.

    ``wait_first`` (seconds) makes a self-update relaunch RECLAIM the exact same
    port: the instance we are replacing is still mid-exit, so retry ``port`` for
    a moment before walking forward -- that way the browser tab that reloads
    after the update reconnects at the same URL instead of finding the new
    server on a drifted port."""
    last = None
    if wait_first > 0:
        deadline = time.time() + wait_first
        while time.time() < deadline:
            try:
                return _EditorServer(("", port), handler), port
            except OSError as e:
                last = e
                time.sleep(0.3)
    for p in range(port, port + tries):
        try:
            return _EditorServer(("", p), handler), p
        except OSError as e:
            last = e
    raise OSError(f"no free port in {port}..{port + tries - 1}: {last}")


class PortInUse(OSError):
    """An explicitly requested port was taken, so nothing was served."""


def _bind(handler, port, explicit, reclaim_port, wait_first=None):
    """Bind the server socket.  Returns ``(httpd, bound_port)``.

    Drifting to the next free port is what lets a SECOND instance come up
    instead of dying on WinError 10048 -- but only when nobody named a port.
    If one was named, drifting hands the caller a server on an address it never
    asked for while whatever already owns the requested one keeps answering
    there; a script that then talks to the port it asked for reaches the wrong
    server and nothing says so.  So: named port, or PortInUse.

    A self-update relaunch names the port it is reclaiming and must still
    drift -- the instance it replaces is mid-exit, hence the wait."""
    if explicit and not reclaim_port:
        try:
            return _EditorServer(("", port), handler), port
        except OSError as e:
            raise PortInUse(
                f"port {port} is already in use ({e}); nothing was served. "
                f"Something else is answering there -- stop it, pick another "
                f"--port, or omit --port to take the next free one."
            ) from e
    if wait_first is None:
        wait_first = 8.0 if reclaim_port else 0.0
    return _bind_free_port(handler, port, wait_first=wait_first)


def _report_missing_vendor():
    """Print a loud error when the page's three.js / urdf-loader are absent.

    The API keeps working without them, so the server still starts; the page
    shows the same hint when its import fails.  There is no CDN fallback.

    Returns
    -------
    list of str
        The missing files, relative to ``web/vendor/`` (empty when complete).
    """
    missing = vendor_fetch.missing_files(
        os.path.join(WEB_DIR, "vendor.json"), os.path.join(WEB_DIR, "vendor"))
    if missing:
        print(f"[sw2robot.web] ERROR: {len(missing)} vendored web library "
              f"file(s) missing under {os.path.join(WEB_DIR, 'vendor')} "
              f"(first: {missing[0]}); the editor page cannot load three.js / "
              f"urdf-loader.  Fix: {vendor_fetch.FETCH_HINT}", file=sys.stderr)
    return missing


def serve(package_dir=None, root_dir=None, port=None, open_browser=True,
          reclaim_port=False, variant=None):
    """Serve the editor.  ``port=None`` means "pick one": DEFAULT_PORT, walking
    forward if it is busy.  A number means THAT port, or PortInUse.

    ``variant`` opens ``package_dir`` with that build variant selected; a
    name the package's joint config does not define raises ValueError
    before anything is served."""
    global BOUND_PORT
    _report_missing_vendor()
    if variant:
        if not package_dir:
            raise ValueError("--variant needs a package_dir to open")
        pkg, rel = _resolve_package(package_dir)
        _require_variant(pkg, rel, variant)
    if package_dir:
        # before anything else starts: a failed build is reported, not served
        _build_missing_base_urdf(*_resolve_package(package_dir))
    explicit_port = port is not None
    if not explicit_port:
        port = DEFAULT_PORT
    import atexit
    import signal
    # before any other thread starts: a request thread that is the first to
    # import a package can deadlock against another one (_PRELOAD_MODULES)
    _preload_modules()
    # reap any private SolidWorks instance a PREVIOUS run spawned and leaked
    # (hard-killed before atexit could run) -- by recorded PID, never the user's,
    # and never one that another still-running editor owns
    _reap_orphaned_sw()
    # and reap the <exe>.old image a previous self-update left behind (it could
    # not delete itself while it was the running process)
    from . import update
    update.reap_leftovers()
    atexit.register(_shutdown_sw)     # close the warm session on exit
    # also catch Ctrl+C / termination so the spawned instance is torn down
    # rather than orphaned (atexit does not run on a signal default-kill)
    for _sig in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
        if _sig is not None:
            try:
                signal.signal(_sig, lambda *_a: (_shutdown_sw(), os._exit(0)))
            except (ValueError, OSError):
                pass            # not in main thread / unsupported -- atexit covers it
    threading.Thread(target=_keepalive_loop, daemon=True).start()
    _Handler.root_dir = os.path.abspath(root_dir or _default_root())
    if package_dir:
        pkg, rel = _resolve_package(package_dir)
        _Handler.pkg_dir, _Handler.urdf_rel = pkg, rel
        _Handler.robot_name = os.path.splitext(os.path.basename(rel))[0]
        _Handler.default_variant = variant or None
        if not _cad_mode(pkg):           # plain URDF -> overlay editing mode
            _um_load(pkg, rel)
        print(f"[sw2robot.web] serving '{_Handler.robot_name}' from {pkg}"
              f"{'' if _cad_mode(pkg) else ' [urdf-input mode]'}")
    else:
        print(f"[sw2robot.web] no package yet -- pick one in the browser "
              f"(root: {_Handler.root_dir})")
    httpd, bound = _bind(_Handler, port, explicit_port, reclaim_port)
    if bound != port:
        print(f"[sw2robot.web] port {port} busy -> using {bound}")
    port = bound
    BOUND_PORT = bound
    httpd.daemon_threads = True
    url = f"http://localhost:{port}"
    print(f"[sw2robot.web] open {url}")
    # the socket is already bound+listening here, so the page can load the
    # moment the default browser reaches it
    if open_browser:
        import webbrowser
        threading.Thread(target=webbrowser.open, args=(url,),
                         daemon=True).start()
    httpd.serve_forever()


# --- run-from-%LOCALAPPDATA% relocation (avoid self-updating inside OneDrive) -
# A self-updating single-file exe must never live in a cloud-synced folder: the
# sync client (OneDrive/Dropbox) watches the file, so the in-place swap fights
# the uploader (locks, conflict copies, a stale cloud copy rehydrating the OLD
# version).  Surface/Win11 ships with the Desktop redirected INTO OneDrive, so
# users routinely drop the exe there.  Fix: on launch, if we are a frozen exe
# sitting under a synced root, copy ourselves once to a stable, NON-synced
# install dir (%LOCALAPPDATA%\sw2robot\bin) and relaunch from there.  Every later
# self-update then rewrites that LocalAppData copy, which no sync client touches.

def _sync_roots():
    """Cloud-sync root dirs (OneDrive/Dropbox/Google Drive) a self-updating exe
    must not live in.  Best-effort; empty off Windows."""
    if sys.platform != "win32":
        return []
    roots, home = [], os.path.expanduser("~")
    for var in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        v = os.environ.get(var)
        if v:
            roots.append(v)
    try:
        for n in os.listdir(home):
            low = n.lower()
            if low.startswith("onedrive") or low in ("dropbox", "google drive",
                                                      "my drive"):
                roots.append(os.path.join(home, n))
    except OSError:
        pass
    out, seen = [], set()
    for r in roots:
        nr = os.path.normcase(os.path.normpath(r))
        if nr not in seen:
            seen.add(nr)
            out.append(nr)
    return out


def _under_any(path, roots):
    p = os.path.normcase(os.path.normpath(os.path.realpath(path)))
    for r in roots:
        try:
            if os.path.commonpath([p, r]) == r:
                return True
        except ValueError:
            pass                              # different drive -> not under it
    return False


def _install_dir():
    base = os.environ.get("LOCALAPPDATA") or os.path.join(
        os.path.expanduser("~"), "AppData", "Local")
    return os.path.join(base, "sw2robot", "bin")


def _make_start_menu_shortcut(target):
    """Best-effort Start-menu .lnk to the installed exe, so there's a fast launch
    path that doesn't go through the synced stub.  win32com is bundled on the
    Windows build (it's the SolidWorks COM glue); absent -> just skip."""
    try:
        import win32com.client
        programs = os.path.join(os.environ["APPDATA"], "Microsoft", "Windows",
                                "Start Menu", "Programs")
        os.makedirs(programs, exist_ok=True)
        sc = win32com.client.Dispatch("WScript.Shell").CreateShortcut(
            os.path.join(programs, "sw2robot-web.lnk"))
        sc.TargetPath = target
        sc.WorkingDirectory = os.path.dirname(target)
        sc.Description = "sw2robot web editor"
        sc.save()
    except Exception as e:
        print(f"[sw2robot.web] start-menu shortcut skipped: {e!r}")


def _relocate_to_install_dir():
    """If we're a frozen exe running from a cloud-synced folder, install a copy
    to %LOCALAPPDATA%\\sw2robot\\bin and relaunch it.  Returns True if it
    relaunched (caller must exit), False to keep running in place.  No-op in a
    source checkout, off Windows, when already the installed copy, or when run
    from a normal local folder (stays portable)."""
    if not getattr(sys, "frozen", False) or sys.platform != "win32":
        return False
    if "--no-relocate" in sys.argv:           # we ARE the relaunched install
        return False
    try:
        me = os.path.normcase(os.path.realpath(sys.executable))
        canonical = os.path.join(_install_dir(), "sw2robot-web.exe")
        if me == os.path.normcase(os.path.realpath(canonical)):
            return False                      # already running from the install
        if not _under_any(sys.executable, _sync_roots()):
            return False                      # local/portable run -> leave as-is
        from . import update  # reuse the detached launcher + ver parse
        bindir = os.path.dirname(canonical)
        os.makedirs(bindir, exist_ok=True)
        verfile = os.path.join(bindir, "installed-version.txt")
        old = canonical + ".old"
        try:
            if os.path.exists(old):
                os.remove(old)                # reap a prior upgrade's leftover
        except OSError:
            pass
        try:
            with open(verfile, encoding="utf-8") as f:
                installed = f.read().strip()
        except OSError:
            installed = ""
        from .. import __version__
        fresh = (not os.path.exists(canonical)
                 or update._parse_version(__version__)
                 > update._parse_version(installed))
        if fresh:
            import shutil
            tmp = canonical + ".new"
            shutil.copyfile(sys.executable, tmp)
            try:
                os.replace(tmp, canonical)
            except OSError:                   # an installed instance is running
                os.replace(canonical, old)    # rename it aside (allowed)
                os.replace(tmp, canonical)
            try:
                with open_lf(verfile) as f:
                    f.write(__version__)
            except OSError:
                pass
            _make_start_menu_shortcut(canonical)
            print(f"[sw2robot.web] installed v{__version__} -> {canonical}")
        # relaunch the install copy with the same args, flagged so it won't loop
        update._popen_detached([canonical, *sys.argv[1:], "--no-relocate"])
        print(f"[sw2robot.web] relaunching from {canonical} "
              f"(was running from a synced folder)")
        return True
    except Exception as e:
        print(f"[sw2robot.web] relocate skipped: {e!r}")
        return False


def main():
    # self-dispatch: the auto-limit sweep re-invokes this exe as a subprocess
    # (a frozen .exe has no `python -m` to call) with a sentinel first arg.
    if len(sys.argv) > 1 and sys.argv[1] == "__autolimits__":
        from ._autolimits_cli import main as _autolimits_main
        del sys.argv[1]                       # _autolimits_cli reads argv[1:]
        return _autolimits_main()

    # before anything else, move out of a OneDrive/Dropbox-synced folder so the
    # self-update never rewrites a binary the sync client is watching
    if _relocate_to_install_dir():
        return 0

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("package_dir", nargs="?", default=None)
    ap.add_argument("--root", default=None,
                    help="directory scanned for /api/list and where new "
                         "extractions are written (default: ./output in a "
                         "source checkout, %%TEMP%%\\sw2robot\\output for the "
                         "frozen .exe)")
    ap.add_argument("--port", type=int, default=None,
                    help=f"port to serve on.  Omitted, the server takes "
                         f"{DEFAULT_PORT} or the next free port after it, so a "
                         f"second instance still comes up.  Given, THAT port is "
                         f"used or the server exits -- it never moves to one "
                         f"you did not ask for")
    ap.add_argument("--no-browser", action="store_true",
                    help="do not open the editor in the default browser on "
                         "startup")
    ap.add_argument("--reclaim-port", action="store_true",
                    help=argparse.SUPPRESS)   # internal: set by the self-update
                    # relaunch so the new instance waits for the exact port the
                    # exiting old instance is about to free (see _bind_free_port)
    ap.add_argument("--no-relocate", action="store_true",
                    help=argparse.SUPPRESS)   # internal: set on the relaunch from
                    # the %LOCALAPPDATA% install copy so it doesn't re-relocate
    ap.add_argument("--variant", default=None, metavar="NAME",
                    help="open package_dir with the build variant NAME of "
                         "its joint config selected (sub-assembly panels, "
                         "variant tree and export)")
    args = ap.parse_args()
    try:
        serve(args.package_dir, root_dir=args.root, port=args.port,
              open_browser=not args.no_browser, reclaim_port=args.reclaim_port,
              variant=args.variant)
    except (PortInUse, ValueError) as e:
        raise SystemExit(f"[sw2robot.web] {e}") from None


if __name__ == "__main__":
    main()
