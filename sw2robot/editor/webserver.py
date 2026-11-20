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
import json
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

_COLLAPSE_PREVIEW_CACHE = {}
_COLLAPSE_PREVIEW_CACHE_LOCK = threading.Lock()
_COLLAPSE_PREVIEW_CACHE_MAX = 8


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


def _resolve_package(path):
    """Accept a package dir, a dir containing urdf/, or a .urdf path; return
    ``(pkg_dir, urdf_rel)`` or raise ValueError."""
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
                    rel = os.path.relpath(os.path.join(d, urdfs[0]), path)
                    return path, rel.replace("\\", "/")
        raise ValueError(f"no *.urdf under {path}")
    raise ValueError(f"not a package dir or .urdf file: {path}")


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
        import yaml as _yaml
        try:
            cfg = _yaml.safe_load(open(yml, encoding="utf-8").read()) or {}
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
            with os.fdopen(fd, "w", encoding="utf-8") as f:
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
        with open(served, "w", encoding="utf-8") as f:
            f.write(edited)
        yield
    finally:
        if pristine is not None:
            with open(served, "w", encoding="utf-8") as f:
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
    by_effective = {state.effective_name(j["name"]): j["name"] for j in state.joints}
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


def _read_root_pose(txt):
    """Current root_rpy / root_xyz / root_z_offset from joints.yaml text."""
    import re

    def vec(key, default):
        m = re.search(r"(?m)^" + key + r":\s*\[([^\]]*)\]", txt)
        return [float(x) for x in m.group(1).split(",")] if m else default

    m = re.search(r"(?m)^root_z_offset:\s*([-\d.eE]+)", txt)
    return (vec("root_rpy", [0, 0, 0]), vec("root_xyz", [0, 0, 0]),
            float(m.group(1)) if m else 0.0)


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

        from sw2robot.exporter.export import (
            build_model,
            dropped_geometry_exempt,
        )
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
            model = build_model(graph, config=config)
        with open(graph_path, encoding="utf-8") as f:
            raw = _json.load(f)
        dropped = warn_dropped_geometry(
            pkg_dir, urdf[0], raw,
            skip_components=dropped_geometry_exempt(model))
        if dropped:
            print("      -> add the parent sub-assembly to the joint config's "
                  "`expand:` list to bring these parts into the exported "
                  "package.")
    except Exception as e:
        print(f"      (dropped-geometry check skipped on export: {e!r})")


def _export_mjcf_zip(pkg_dir, robot_name, pkg_name=None, mjcf_name=None,
                     colors=None, collision="copy", coacd_quality="balanced",
                     floating_base=True, armature=0.0, actuator_kp=50.0,
                     progress=None):
    """ZIP a MuJoCo package (MJCF + STL assets).

    Returns ``(pkg, bytes)`` like :func:`_export_zip`, so the same start /
    progress / download plumbing carries either target.  The MuJoCo builder runs
    to completion in one call rather than reporting per mesh, so progress here is
    per stage, not per file.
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
        actuator_kp=actuator_kp, progress=_stage)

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
                should_cancel=None):
    """ZIP a portable ROS package (package:// URLs), named ``pkg_name`` if given
    else ``<robot_name>_description``; the URDF inside is named ``urdf_name`` if
    given, else the package name, and its ``<robot name>`` is ``robot_tag`` if
    given, else the URDF stem.

    ``visual_fmt`` (``dae`` default / ``stl`` / ``glb``) and ``collision_fmt``
    (``stl`` default / ``glb``) pick the mesh format per context, independently.
    ``dae`` visual keeps colour as COLLADA; ``stl`` visual is colourless, so the
    per-link colour is emitted as a URDF ``<material>`` instead (RViz-friendly);
    ``glb`` keeps colour in the mesh (three.js / native-mesh consumers; not
    RViz-loadable).

    ``ros_version`` (1 = catkin, 2 = ament_cmake) selects the build files.
    Returns ``(pkg, bytes)`` so the caller can name the download after the
    actual package."""
    if visual_fmt not in ("dae", "stl", "glb"):
        raise ValueError(f"unsupported visual mesh format: {visual_fmt}")
    if collision_fmt not in ("stl", "glb"):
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
                                  should_cancel=should_cancel)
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
    if visual_fmt not in ("dae", "stl", "glb"):
        return None, (f"unsupported visual mesh format: {visual_fmt}", 400)
    collision_fmt = (query.get("colfmt") or ["stl"])[0]
    if collision_fmt not in ("stl", "glb"):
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
            "target": "mujoco",
            "collision": collision, "coacd_quality": cquality,
            "pkg_name": (query.get("name") or [""])[0].strip() or None,
            "mjcf_name": (query.get("urdf") or [""])[0].strip() or None,
            "floating_base": (query.get("fixedbase") or ["0"])[0] != "1",
            "armature": armature, "actuator_kp": kp,
        }, None
    return {
        "target": "ros",
        "visual_fmt": visual_fmt, "collision_fmt": collision_fmt,
        "ros_version": int(ros), "collision": collision,
        "coacd_quality": cquality,
        "merge_fixed": (query.get("mergefixed") or ["0"])[0] == "1",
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
             "default_mass_links": sorted(flagged)}, 409)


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
    if target == "mujoco":
        # no should_cancel: the MuJoCo builder is a single call, with nothing to
        # interrupt between -- claiming otherwise would just ignore the request
        return _export_mjcf_zip(pkg_dir, robot_name, colors=colors,
                                progress=progress, **params)
    return _export_zip(pkg_dir, robot_name, colors=colors, progress=progress,
                       should_cancel=should_cancel, **params)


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


def _names_inverse(yml_txt, mapkey):
    """``{display name -> stable key}`` for a joints.yaml rename map
    (``link_names`` / ``joint_names``); empty when the map is absent.  Used to
    reverse-map an edit request's display name back to the component key the
    rest of joints.yaml is keyed by."""
    import yaml as _yaml
    try:
        cfg = _yaml.safe_load(yml_txt) or {}
    except Exception:
        return {}
    m = cfg.get(mapkey) or {}
    return {disp: key for key, disp in m.items() if disp}


def _link_names_inverse(yml_txt):
    inv = _names_inverse(yml_txt, "link_names")
    import yaml as _yaml
    try:
        cfg = _yaml.safe_load(yml_txt) or {}
    except Exception:
        return inv
    base = cfg.get("base")
    root_name = cfg.get("root_link_name", "base_link")
    if base and root_name:
        inv[root_name] = base
    return inv


def _set_yaml_list_block(txt, key, add=(), remove=(), clear=False,
                         append_if_absent=True):
    """Add/remove entries in a top-level ``key:`` list-of-strings block in a
    joints.yaml (e.g. ``mass_only:`` / ``exclude:``).  ``clear`` empties the
    block; ``append_if_absent`` puts a freshly created block at the end of the
    file (vs the start).  Returns ``(new_text, members)`` where ``members`` is
    the resulting list of names (block dropped entirely when it ends up empty).

    Items may be indented (``key:\n  - x``); new ones copy that indentation.
    A flow list (``key: [a, b]``, the style the template comment shows) is
    edited in place rather than followed by a second ``key:``."""
    import yaml as _yaml

    if txt and not txt.endswith("\n"):     # a last item with no newline
        txt += "\n"                         # would be missed by the regexes
    m = re.search(r"(?m)^" + re.escape(key) + r":\n((?:[ \t]*- .*\n)*)", txt)
    flow = None if m else re.search(
        r"(?m)^" + re.escape(key) + r":[ \t]*\[.*\n?(?:[ \t]+\S.*\n?)*", txt)
    if flow:
        try:
            items = _yaml.safe_load(flow.group(0))[key]
        except Exception:
            items = None
        if isinstance(items, list):
            old = [str(x) for x in items]
            drop = set(add) | set(remove)
            kept = [] if clear else [x for x in old if x not in drop] + list(add)
            if kept == old:
                return txt, old
            def item(x):    # keep a string a string ('on', '01' ...)
                q = _yaml_scalar(x)
                return q if _yaml.safe_load(q) == x else (
                    "'" + x.replace("'", "''") + "'")
            line = (f"{key}: [{', '.join(item(x) for x in kept)}]\n"
                    if kept else "")
            return txt[:flow.start()] + line + txt[flow.end():], kept
    block = m.group(1) if m else ""
    indent = re.match(r"[ \t]*", block).group(0)
    if clear:
        block = ""
    else:
        for nm in set(add) | set(remove):       # drop existing entries first
            block = re.sub(r"(?m)^[ \t]*- " + re.escape(nm) + r"\s*$\n?", "",
                           block)
        for nm in add:
            block += f"{indent}- {nm}\n"
    new = f"{key}:\n{block}" if block else ""
    if m:
        out = txt[:m.start()] + new + txt[m.end():]
    elif not new:
        out = txt                               # nothing to write -> no churn
    elif append_if_absent:
        out = (txt if txt.endswith("\n") or not txt else txt + "\n") + new
    else:
        out = new + txt
    members = [ln.strip()[2:].strip() for ln in block.splitlines()]
    return out, members


def _set_mass_only_members(txt, add, remove):
    """Add/remove component names in the joints.yaml ``mass_only:`` list block.
    Returns the updated text (block dropped entirely when it ends up empty)."""
    if not add and not remove:
        return txt
    return _set_yaml_list_block(txt, "mass_only", add=add, remove=remove)[0]


def _set_frame_only_members(txt, add, remove):
    """Add/remove component names in the joints.yaml ``frame_only:`` list block
    (the per-link "don't export this part's shape or weight" checkbox).
    Returns the updated text (block dropped entirely when it ends up empty)."""
    if not add and not remove:
        return txt
    return _set_yaml_list_block(txt, "frame_only", add=add, remove=remove)[0]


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
        import yaml as _yaml
        with open(yml, encoding="utf-8") as f:
            cfg = _yaml.safe_load(f) or {}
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
    import yaml as _yaml
    try:
        cfg = _yaml.safe_load(open(yml, encoding="utf-8").read()) or {}
    except Exception:
        return {}
    colors = cfg.get("colors")
    return colors if isinstance(colors, dict) else {}


# SolidWorks uses this density (kg/m^3) when a part has no material assigned, so
# a mass computed from it is a silent guess -- see _default_mass_links.
_DEFAULT_SW_DENSITY = 1000.0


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
    from sw2robot.exporter.state import GraphState
    try:
        gs = GraphState.load(gj)
    except Exception:
        return set()
    name = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, name + ".joints.yaml")
    cfg = {}
    if os.path.exists(yml):
        import yaml as _yaml
        try:
            cfg = _yaml.safe_load(open(yml, encoding="utf-8").read()) or {}
        except Exception:
            cfg = {}
    densities = cfg.get("densities") if isinstance(cfg.get("densities"), dict) else {}
    masses = cfg.get("masses") if isinstance(cfg.get("masses"), dict) else {}
    reviewed = set(cfg.get("mass_reviewed") or [])

    def _resolved(c):
        # override / acknowledgement keys may be the link name OR the SW name
        for k in (c.link_name, c.name):
            if k in densities or k in masses or k in reviewed:
                return True
        if getattr(c, "mass_inherited_from", None):
            return True
        return bool(getattr(c, "sw_mass_overridden", False))

    # a link generated by `mirror_limbs:` has no component here at all, so it can
    # never be flagged -- but say so explicitly rather than leaving it to the
    # fact that the loop below only walks gs.components

    def _default_mass(c, seen=frozenset()):
        if c.is_subassembly:
            # default only if one of its parts is (config overrides name URDF
            # links, so inside a collapsed sub-assembly only the SolidWorks-side
            # resolutions apply).  Internals that were not extracted -- or a
            # cyclic reference -- cannot be judged, so they stay flagged.
            sub = gs.subassemblies.get(c.part_path)
            if sub is None or not sub.components or c.part_path in seen:
                return True
            inner = seen | {c.part_path}
            return any(
                _default_mass(p, inner) for p in sub.components
                if not (getattr(p, "mass_inherited_from", None)
                        or getattr(p, "sw_mass_overridden", False)))
        material_unset = not c.material
        density_default = (c.density is not None
                           and abs(c.density - _DEFAULT_SW_DENSITY) < 1.0)
        return material_unset or density_default

    flagged = set()
    for c in gs.components:
        if _resolved(c):
            continue
        if _default_mass(c):
            flagged.add(c.link_name)
    return flagged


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
    import yaml as _yaml
    try:
        specs = (_yaml.safe_load(open(yml, encoding="utf-8").read())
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


def _set_number_override(txt, mapkey, key, value):
    """Add / replace / remove ``key: value`` in a numeric ``mapkey:`` block of
    joints.yaml text (the shape ``densities:`` and ``masses:`` share).

    ``value`` None (or falsy) removes the entry; the block is dropped entirely
    once empty.  A freshly created block is prepended.  Returns the new text."""
    m = re.search(r"(?m)^" + re.escape(mapkey) + r":\n((?:[ \t]+\S+:.*\n)*)", txt)
    block = m.group(1) if m else ""
    block = re.sub(r"(?m)^[ \t]+" + re.escape(key) + r":.*\n?", "", block)
    if value:
        # .10g keeps up to 10 significant figures (a `:g` default of 6 silently
        # rounded precise target masses) while avoiding trailing-zero noise
        block += f"  {key}: {float(value):.10g}\n"
    if m:
        return txt[:m.start()] \
            + (f"{mapkey}:\n{block}" if block else "") \
            + txt[m.end():]
    return (f"{mapkey}:\n{block}" + txt) if block else txt


def _subassembly_modes(yml_txt):
    """Exact per-instance modes used only by sub-assembly previews."""
    import yaml as _yaml

    try:
        cfg = _yaml.safe_load(yml_txt) or {}
        if not isinstance(cfg, dict):
            return {}
    except Exception:
        return {}
    raw = cfg.get("subassembly_modes") or {}
    if not isinstance(raw, dict):
        return {}
    valid = {"auto", "expand", "no_expand"}
    return {str(k): str(v) for k, v in raw.items() if str(v) in valid}


def _subassemblies_payload(graph, yml_txt=""):
    """Read-only summary for the editor's sub-assembly panel.

    This intentionally reports top-level CAD sub-assembly *instances* first:
    those are the units a user sees in the parent assembly and the same names
    matched by the existing ``expand:`` / ``no_expand:`` config lists.
    """
    import yaml as _yaml

    from sw2robot.exporter.model import (
        _subgraph_is_movable,
        observed_turning_pairs,
    )

    try:
        cfg = _yaml.safe_load(yml_txt) or {}
    except Exception:
        cfg = {}
    expand = [str(x).lower() for x in (cfg.get("expand") or [])]
    no_expand = [str(x).lower() for x in (cfg.get("no_expand") or [])]
    exact_modes = _subassembly_modes(yml_txt)

    subs = getattr(graph, "subassemblies", None) or {}
    fastener_rule = (cfg.get("fastener"), cfg.get("not_fastener"))
    turning = observed_turning_pairs(graph, fastener_rule) if subs else {}
    out = []
    for c in getattr(graph, "components", []) or []:
        if not (getattr(c, "is_subassembly", False) and c.part_path):
            continue
        sub = subs.get(c.part_path)
        nm = c.name.lower()
        override = exact_modes.get(c.name)
        mode_source = "saved" if override else ""
        if not override and any(s in nm for s in no_expand):
            override = "no_expand"
            mode_source = "legacy"
        elif not override and any(s in nm for s in expand):
            override = "expand"
            mode_source = "legacy"
        elif not override:
            override = "no_expand"
            mode_source = "default"
        movable = bool(sub and _subgraph_is_movable(
            sub, subs, turning=turning, part_path=c.part_path,
            fasteners=fastener_rule))
        expanded = override != "no_expand" and (
            override == "expand" or movable)
        if override == "no_expand":
            reason = "kept by default no_expand" \
                if mode_source == "default" else "kept by no_expand"
        elif override == "expand":
            reason = "forced expand"
        elif movable:
            reason = "auto-expanded: moving internals" if expanded \
                else "moving internals"
        else:
            reason = "kept rigid: no moving internals"
        out.append({
            "name": c.name,
            "link_name": c.link_name,
            "path": c.part_path,
            "children": len(sub.components) if sub else 0,
            "internal_edges": len(sub.edges) if sub else 0,
            "movable": movable,
            "override": override,
            "mode_source": mode_source,
            "expanded": expanded,
            "reason": reason,
        })
    out.sort(key=lambda x: x["name"])
    return {
        "subassemblies": out,
        "expand": cfg.get("expand") or [],
        "no_expand": cfg.get("no_expand") or [],
        "subassembly_modes": exact_modes,
    }


def _subassembly_names(graph):
    return sorted(c.name for c in (getattr(graph, "components", []) or [])
                  if getattr(c, "is_subassembly", False) and c.part_path)


def _matching_subasm_members(members, name, all_names):
    """Config list entries that affect ``name`` and no other sub-assembly.

    ``expand`` / ``no_expand`` are substring lists by design.  The web control
    writes exact CAD instance names, but older hand-authored configs may contain
    broad substrings.  The second list holds the entries that also match a
    sibling row.
    """
    lname = name.lower()
    safe, shared = [], []
    for raw in members or []:
        s = str(raw)
        key = s.lower()
        if key not in lname:
            continue
        matches = [n for n in all_names if key in n.lower()]
        (safe if len(matches) <= 1 else shared).append(s)
    return safe, shared


def _set_subassembly_mode_yaml(txt, graph, name, mode):
    """Set one exact CAD instance's preview-only sub-assembly mode."""
    import yaml as _yaml

    if mode not in ("auto", "expand", "no_expand"):
        raise ValueError("mode must be auto, expand, or no_expand")
    names = _subassembly_names(graph)
    if name not in names:
        raise ValueError(f"no CAD sub-assembly '{name}'")
    try:
        cfg = _yaml.safe_load(txt) or {}
    except Exception:
        cfg = {}
    exp = [str(x) for x in (cfg.get("expand") or [])]
    noexp = [str(x) for x in (cfg.get("no_expand") or [])]
    _, exp_shared = _matching_subasm_members(exp, name, names)
    _, noexp_shared = _matching_subasm_members(noexp, name, names)
    # Only subassembly_modes is written.  expand / no_expand are the build's
    # own rules (the exporter never reads subassembly_modes), and the preview
    # already ranks this exact mode above them, so they stay as they are.
    txt = _upsert_yaml_map(
        txt, "subassembly_modes", name, _yaml_scalar(mode))
    return txt, {
        "expand": exp,
        "no_expand": noexp,
        "subassembly_modes": _subassembly_modes(txt),
        "retained_shared_legacy_modes": sorted(
            {*exp_shared, *noexp_shared}),
    }


def _subassembly_parent_overrides(yml_txt):
    """Preview-only parent choices for collapsed CAD sub-assemblies."""
    import yaml as _yaml

    try:
        cfg = _yaml.safe_load(yml_txt) or {}
        if not isinstance(cfg, dict):
            return {}
    except Exception:
        return {}
    raw = cfg.get("subassembly_parent_overrides") or {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if v is not None}


def _set_subassembly_parent_override_yaml(txt, graph, name, parent):
    """Set/reset one preview-only collapsed sub-assembly parent choice."""
    names = _subassembly_names(graph)
    if name not in names:
        raise ValueError(f"no CAD sub-assembly '{name}'")
    if parent:
        return _upsert_yaml_map(
            txt, "subassembly_parent_overrides", name, _yaml_scalar(parent))
    return _remove_yaml_map_entry(txt, "subassembly_parent_overrides", name)


def _subassembly_origin_links(yml_txt):
    """Preview-only representative member links for collapsed sub-assemblies.

    The build/export path does not consume this yet; it only documents the
    user's intended anchor for collapsed preview diagnostics.
    """
    import yaml as _yaml

    try:
        cfg = _yaml.safe_load(yml_txt) or {}
        if not isinstance(cfg, dict):
            return {}
    except Exception:
        return {}
    raw = cfg.get("subassembly_origin_links") or {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if v is not None}


def _set_subassembly_origin_link_yaml(txt, graph, name, origin_link):
    """Set/reset one preview-only collapsed sub-assembly origin link."""
    names = _subassembly_names(graph)
    if name not in names:
        raise ValueError(f"no CAD sub-assembly '{name}'")
    if origin_link:
        return _upsert_yaml_map(
            txt, "subassembly_origin_links", name,
            _yaml_scalar(origin_link))
    return _remove_yaml_map_entry(txt, "subassembly_origin_links", name)


_SUBASSEMBLY_FRAME_SOURCES = {
    "origin_link",
    "subassembly_coordinate_system",
    "top_level_coordinate_system",
}


def _subassembly_frame_sources(yml_txt):
    """Explicit coordinate-frame source overrides by CAD instance name."""
    import yaml as _yaml

    try:
        cfg = _yaml.safe_load(yml_txt) or {}
        if not isinstance(cfg, dict):
            return {}
    except Exception:
        return {}
    raw = cfg.get("subassembly_frame_sources") or {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if v is not None}


def _subassembly_frame_names(yml_txt):
    """Named CAD coordinate system selected for each sub-assembly."""
    import yaml as _yaml

    try:
        cfg = _yaml.safe_load(yml_txt) or {}
        if not isinstance(cfg, dict):
            return {}
    except Exception:
        return {}
    raw = cfg.get("subassembly_frame_names") or {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if v is not None}


def _set_subassembly_frame_yaml(txt, graph, name, source, frame_name=""):
    """Persist one collapsed sub-assembly coordinate-frame selection.

    Representative-link selection continues to use the existing
    ``subassembly_origin_links`` map.  Coordinate-system sources use two flat
    maps so the editor can preserve comments and formatting with its existing
    targeted YAML helpers.
    """
    names = _subassembly_names(graph)
    if name not in names:
        raise ValueError(f"no CAD sub-assembly '{name}'")
    if source not in _SUBASSEMBLY_FRAME_SOURCES:
        raise ValueError("unknown sub-assembly frame source")
    if source == "origin_link":
        txt = _remove_yaml_map_entry(
            txt, "subassembly_frame_sources", name)
        txt = _remove_yaml_map_entry(txt, "subassembly_frame_names", name)
        return _set_subassembly_origin_link_yaml(
            txt, graph, name, frame_name)
    if not frame_name:
        raise ValueError("coordinate system name required")
    txt = _upsert_yaml_map(
        txt, "subassembly_frame_sources", name, _yaml_scalar(source))
    return _upsert_yaml_map(
        txt, "subassembly_frame_names", name, _yaml_scalar(frame_name))


def _subassembly_cycle_break_joints(yml_txt):
    """Preview-only source joints dropped to break collapsed-tree cycles."""
    import yaml as _yaml

    try:
        cfg = _yaml.safe_load(yml_txt) or {}
        if not isinstance(cfg, dict):
            return set()
    except Exception:
        return set()
    raw = cfg.get("subassembly_cycle_break_joints") or []
    if not isinstance(raw, list):
        return set()
    return {str(x) for x in raw if x is not None}


def _subassembly_driver_joints(yml_txt):
    """Preview-only source joints that drive collapsed CAD sub-assemblies."""
    import yaml as _yaml

    try:
        cfg = _yaml.safe_load(yml_txt) or {}
        if not isinstance(cfg, dict):
            return {}
    except Exception:
        return {}
    raw = cfg.get("subassembly_driver_joints") or {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if v is not None}


def _collapsed_driver_joints(yml_txt):
    """Preview-only source joints that drive collapsed preview edges."""
    import yaml as _yaml

    try:
        cfg = _yaml.safe_load(yml_txt) or {}
        if not isinstance(cfg, dict):
            return {}
    except Exception:
        return {}
    raw = cfg.get("collapsed_driver_joints") or {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if v is not None}


def _set_subassembly_driver_joint_yaml(txt, graph, name, source_joint):
    """Set/reset one preview-only collapsed sub-assembly driver joint."""
    names = _subassembly_names(graph)
    if name not in names:
        raise ValueError(f"no CAD sub-assembly '{name}'")
    if source_joint:
        return _upsert_yaml_map(
            txt, "subassembly_driver_joints", name,
            _yaml_scalar(source_joint))
    return _remove_yaml_map_entry(txt, "subassembly_driver_joints", name)


def _set_collapsed_driver_joint_yaml(txt, edge, source_joint):
    """Set/reset one preview-only collapsed-edge driver joint."""
    edge = str(edge or "").strip()
    if not edge:
        raise ValueError("edge required")
    if source_joint:
        return _upsert_yaml_map(
            txt, "collapsed_driver_joints", edge,
            _yaml_scalar(source_joint))
    return _remove_yaml_map_entry(txt, "collapsed_driver_joints", edge)


_COLLAPSED_JOINT_AXIS_SOURCES = {
    "normal_joint",
    "top_level_reference_axis",
}


def _collapsed_joint_axis_sources(yml_txt):
    """Explicit axis-source overrides for collapsed preview joints."""
    import yaml as _yaml

    try:
        cfg = _yaml.safe_load(yml_txt) or {}
        if not isinstance(cfg, dict):
            return {}
    except Exception:
        return {}
    raw = cfg.get("collapsed_joint_axis_sources") or {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if v is not None}


def _collapsed_joint_axis_names(yml_txt):
    """Named CAD reference-axis overrides for collapsed preview joints."""
    import yaml as _yaml

    try:
        cfg = _yaml.safe_load(yml_txt) or {}
        if not isinstance(cfg, dict):
            return {}
    except Exception:
        return {}
    raw = cfg.get("collapsed_joint_axis_names") or {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if v is not None}


def _set_collapsed_joint_axis_yaml(txt, edge, source, axis_name=""):
    """Set/reset one collapsed-edge reference-axis selection."""
    edge = str(edge or "").strip()
    if not edge:
        raise ValueError("edge required")
    if source not in _COLLAPSED_JOINT_AXIS_SOURCES:
        raise ValueError("unknown collapsed joint axis source")
    if source == "normal_joint":
        txt = _remove_yaml_map_entry(
            txt, "collapsed_joint_axis_sources", edge)
        return _remove_yaml_map_entry(
            txt, "collapsed_joint_axis_names", edge)
    if not axis_name:
        raise ValueError("reference axis name required")
    txt = _upsert_yaml_map(
        txt, "collapsed_joint_axis_sources", edge, _yaml_scalar(source))
    return _upsert_yaml_map(
        txt, "collapsed_joint_axis_names", edge, _yaml_scalar(axis_name))


def _validate_subassembly_frame_selection(choice, name, source, frame_name):
    """Validate one frame selection against an existing preview choice."""
    if choice is None:
        raise ValueError(f"'{name}' is not currently collapsed")
    candidates_key = {
        "origin_link": "origin_links",
        "subassembly_coordinate_system":
            "subassembly_coordinate_systems",
        "top_level_coordinate_system":
            "top_level_coordinate_systems",
    }.get(source)
    if candidates_key is None:
        raise ValueError("unknown sub-assembly frame source")
    allowed = set(choice.get(candidates_key) or [])
    if source != "origin_link" and not frame_name:
        raise ValueError("coordinate system name required")
    if frame_name and frame_name not in allowed:
        raise ValueError(
            f"'{frame_name}' is not a {source} candidate for {name}")


def _validate_collapsed_joint_axis_selection(
        choice, edge, source, axis_name):
    """Validate one Reference Joint axis against an existing preview edge."""
    if choice is None:
        raise ValueError(f"'{edge}' is not a collapsed edge")
    if source not in _COLLAPSED_JOINT_AXIS_SOURCES:
        raise ValueError("unknown collapsed joint axis source")
    if source != "top_level_reference_axis":
        return
    if not choice.get("applies"):
        raise ValueError(f"'{edge}' is not a movable collapsed joint")
    allowed = set(choice.get("top_level_reference_axes") or [])
    if not axis_name:
        raise ValueError("reference axis name required")
    if axis_name not in allowed:
        raise ValueError(
            f"'{axis_name}' is not a top-level reference axis candidate "
            f"for {edge}")


def _validate_collapsed_driver_selection(choice, edge, source_joint):
    """Validate one normal-joint driver for a collapsed boundary edge."""
    if choice is None:
        raise ValueError(f"'{edge}' is not a collapsed edge")
    if not source_joint:
        return
    allowed = {
        candidate.get("source_joint")
        for candidate in choice.get("candidates", [])
    }
    if source_joint not in allowed:
        raise ValueError(
            f"'{source_joint}' is not a driver joint candidate for {edge}")


def _set_subassembly_cycle_break_joint_yaml(
        txt, source_joint, drop, previous_source_joint=""):
    """Set/reset one preview-only source joint dropped for cycle breaking."""
    source_joint = str(source_joint or "").strip()
    previous_source_joint = str(previous_source_joint or "").strip()
    target = source_joint or previous_source_joint
    if not target:
        raise ValueError("source_joint required")
    remove = [x for x in (previous_source_joint, source_joint) if x]
    add = [source_joint] if drop and source_joint else []
    new_txt, _members = _set_yaml_list_block(
        txt, "subassembly_cycle_break_joints", add=add, remove=remove)
    return new_txt


def _canonical_tree_payload(graph, yml_txt=""):
    """Fully-expanded tree plus CAD sub-assembly membership.

    This is a read-only planning payload for the sub-assembly collapse work:
    always expand CAD sub-assemblies, keep the user's directed tree edits where
    possible, and report which expanded links/joints belong to each top-level
    CAD sub-assembly instance.
    """
    import yaml as _yaml

    from sw2robot.exporter import model as _M

    try:
        cfg = _yaml.safe_load(yml_txt) or {}
        if not isinstance(cfg, dict):
            cfg = {}
    except Exception:
        cfg = {}
    full_cfg = dict(cfg)
    full_cfg["expand"] = [""]       # substring override: force every subasm
    full_cfg["no_expand"] = []
    model = _M.build_model(graph, config=full_cfg)

    import numpy as _np

    def anchor_world(component):
        from skrobot.coordinates.math import rpy2homogeneous

        visual = rpy2homogeneous(*component.visual_rpy)
        visual[:3, 3] = _np.asarray(component.visual_xyz, float)
        return component.world @ _np.linalg.inv(visual)

    anchors = {c.link_name: anchor_world(c) for c in model.components}
    base_anchor = anchors.get(model.base_link, _np.eye(4))
    root_from_cad = _np.linalg.inv(base_anchor)
    link_frames = {
        name: [float(x) for x in (root_from_cad @ frame).flatten()]
        for name, frame in anchors.items()
    }
    links = [{"name": c.name, "link_name": c.link_name}
             for c in model.components]
    joints = [{"name": j.name, "parent": j.parent, "child": j.child,
               "type": j.jtype}
              for j in model.joints]
    link_to_name = {c.link_name: c.name for c in model.components}
    link_by_name = {c.name: c.link_name for c in model.components}

    subassemblies = []
    for c in getattr(graph, "components", []) or []:
        if not (getattr(c, "is_subassembly", False) and c.part_path):
            continue
        prefix = c.name + "/"
        member_names = sorted(n for n in link_by_name if n.startswith(prefix))
        member_links = [link_by_name[n] for n in member_names]
        member_set = set(member_links)
        internal, boundary = [], []
        for j in joints:
            p_in = j["parent"] in member_set
            c_in = j["child"] in member_set
            if p_in and c_in:
                internal.append(j)
            elif p_in or c_in:
                boundary.append(j)
        subassemblies.append({
            "name": c.name,
            "link_name": c.link_name,
            "path": c.part_path,
            "member_components": member_names,
            "member_links": member_links,
            "internal_joints": internal,
            "boundary_joints": boundary,
        })
    subassemblies.sort(key=lambda x: x["name"])
    return {
        "base_link": model.base_link,
        "links": links,
        "joints": joints,
        "subassemblies": subassemblies,
        "link_to_component": link_to_name,
        "link_frames": link_frames,
        "root_from_cad": [float(x) for x in root_from_cad.flatten()],
    }


def _current_tree_payload(graph, yml_txt=""):
    """Tree from the current joints.yaml modes, used as normal-robot hints."""
    import yaml as _yaml

    from sw2robot.exporter import model as _M

    try:
        cfg = _yaml.safe_load(yml_txt) or {}
        if not isinstance(cfg, dict):
            cfg = {}
    except Exception:
        cfg = {}
    model = _M.build_model(graph, config=cfg)
    return {
        "base_link": model.base_link,
        "links": [{"name": c.name, "link_name": c.link_name}
                  for c in model.components],
        "joints": [{"name": j.name, "parent": j.parent, "child": j.child,
                    "type": j.jtype}
                   for j in model.joints],
    }


def _current_urdf_joints(pkg_dir, urdf_rel):
    """Read normal-robot joints from the current URDF without rebuilding."""
    import xml.etree.ElementTree as _ET

    if not pkg_dir or not urdf_rel:
        return []
    path = os.path.join(pkg_dir, *str(urdf_rel).split("/"))
    if not os.path.exists(path):
        return []
    try:
        root = _ET.parse(path).getroot()
    except Exception:
        return []
    joints = []
    for joint in root.findall("joint"):
        name = joint.get("name") or ""
        parent = joint.find("parent")
        child = joint.find("child")
        if not name or parent is None or child is None:
            continue
        joints.append({
            "name": name,
            "parent": parent.get("link") or "",
            "child": child.get("link") or "",
            "type": joint.get("type") or "fixed",
        })
    return joints


def _collapse_preview_payload(graph, yml_txt="", current_joints=None):
    """Preview the tree after applying current sub-assembly collapse modes.

    No URDF is rebuilt here.  The payload is the canonical expanded tree with
    links belonging to each currently-collapsed CAD sub-assembly replaced by
    that sub-assembly's own link.
    """
    canonical = _canonical_tree_payload(graph, yml_txt)
    if current_joints is None:
        current_joints = _current_tree_payload(graph, yml_txt)["joints"]
    states = _subassemblies_payload(graph, yml_txt)
    parent_overrides = _subassembly_parent_overrides(yml_txt)
    origin_links = _subassembly_origin_links(yml_txt)
    frame_sources = _subassembly_frame_sources(yml_txt)
    frame_names = _subassembly_frame_names(yml_txt)
    cycle_break_joints = _subassembly_cycle_break_joints(yml_txt)
    driver_joints = _subassembly_driver_joints(yml_txt)
    edge_driver_joints = _collapsed_driver_joints(yml_txt)
    axis_sources = _collapsed_joint_axis_sources(yml_txt)
    axis_names = _collapsed_joint_axis_names(yml_txt)
    by_sub = {s["name"]: s for s in canonical["subassemblies"]}
    canonical_base = canonical["base_link"]
    collapse_link = {}
    collapsed = []
    for row in states["subassemblies"]:
        if row.get("expanded", True):
            continue
        sub = by_sub.get(row["name"])
        if not sub or not sub["member_links"]:
            continue
        configured_origin = origin_links.get(row["name"], "")
        selected_origin = configured_origin
        origin_source = "user" if selected_origin else ""
        if canonical_base in sub["member_links"]:
            selected_origin = canonical_base
            origin_source = "canonical_base"
        info = {
            "name": row["name"],
            "link_name": row["link_name"],
            "override": row["override"],
            "reason": row["reason"],
            "path": row["path"],
            "member_links": sub["member_links"],
            "member_components": sub["member_components"],
            "internal_joints": sub["internal_joints"],
            "boundary_joints": sub["boundary_joints"],
            "selected_parent": "",
            "selected_origin_link": selected_origin,
            "selected_origin_source": origin_source,
            "configured_origin_link": configured_origin,
            "selected_driver_joint": driver_joints.get(row["name"], ""),
        }
        collapsed.append(info)
        for link in sub["member_links"]:
            collapse_link[link] = row["link_name"]

    parent_choices = _collapse_parent_choices(
        collapsed, collapse_link, parent_overrides)
    selected_parent_by_subassembly = {
        c.get("subassembly"): c.get("selected_parent", "")
        for c in parent_choices
    }
    for sub in collapsed:
        sub["selected_parent"] = selected_parent_by_subassembly.get(
            sub["name"], "")
    group_choices = _collapse_group_choices(collapsed, origin_links)
    origin_choice_by_subassembly = {
        c.get("subassembly"): c
        for c in group_choices
    }
    for sub in collapsed:
        choice = origin_choice_by_subassembly.get(sub["name"], {})
        sub["selected_origin_link"] = choice.get("selected_origin_link", "")
        sub["selected_origin_source"] = choice.get(
            "selected_origin_source", "")
        stale = choice.get("stale_origin_link", "")
        if stale:
            sub["stale_origin_link"] = stale

    frame_choices = _collapse_frame_choices(
        graph, collapsed, canonical, frame_sources, frame_names)
    frame_choice_by_subassembly = {
        choice.get("subassembly"): choice for choice in frame_choices
    }
    for sub in collapsed:
        choice = frame_choice_by_subassembly.get(sub["name"], {})
        sub.update({
            "configured_frame_source": choice.get("configured_source", ""),
            "configured_frame_name": choice.get("configured_frame_name", ""),
            "selected_frame_source": choice.get("selected_frame_source", ""),
            "selected_frame_name": choice.get("selected_frame_name", ""),
            "selected_frame_transform": choice.get(
                "selected_frame_transform", ""),
            "frame_selection": choice.get("selection", ""),
            "frame_resolved": choice.get("resolved", False),
            "frame_error": choice.get("error", ""),
        })

    links = []
    inserted = set()
    for link in canonical["links"]:
        ln = link["link_name"]
        repl = collapse_link.get(ln)
        if repl:
            if repl not in inserted:
                sub = next(s for s in collapsed if s["link_name"] == repl)
                links.append({
                    "name": sub["name"],
                    "link_name": repl,
                    "collapsed": True,
                    "member_links": sub["member_links"],
                })
                inserted.add(repl)
            continue
        links.append({**link, "collapsed": False})

    selected_by_link = {
        c["link_name"]: c.get("selected_parent", "")
        for c in parent_choices
        if c.get("selected_parent")
    }
    joints, dropped, dropped_parent_override = [], [], []
    for j in canonical["joints"]:
        parent = collapse_link.get(j["parent"], j["parent"])
        child = collapse_link.get(j["child"], j["child"])
        out = {**j, "source_name": j["name"],
               "parent": parent, "child": child}
        collapsed_endpoint = parent != j["parent"] or child != j["child"]
        if parent == child:
            out["decision"] = "dropped_internal_to_collapsed_subassembly"
            dropped.append(out)
            continue
        selected = selected_by_link.get(child)
        if selected and parent != selected:
            out["decision"] = "dropped_parent_override"
            dropped_parent_override.append(out)
            continue
        out["name"] = f"{parent}__{child}"
        out["decision"] = "kept_boundary" if collapsed_endpoint \
            else "kept_expanded"
        joints.append(out)

    base = collapse_link.get(canonical["base_link"], canonical["base_link"])
    dropped_cycle_joints = []
    if cycle_break_joints:
        kept = []
        for j in joints:
            if _joint_source_name(j) in cycle_break_joints:
                j["decision"] = "dropped_cycle_break"
                dropped_cycle_joints.append(j)
            else:
                kept.append(j)
        joints = kept
    cycle_break_choices = _collapse_cycle_break_choices(
        base, links, joints, cycle_break_joints)

    driver_choices = _collapse_driver_joint_choices(
        joints, current_joints, collapsed, collapse_link,
        edge_driver_joints, driver_joints)
    axis_choices = _collapse_joint_axis_choices(
        graph, joints, canonical, driver_choices, axis_sources, axis_names)

    validation = _validate_collapsed_tree(base, links, joints, collapsed,
                                          collapse_link)
    validation = _add_frame_validation(validation, frame_choices)
    validation = _add_joint_axis_validation(validation, axis_choices)
    collapse_plan = _collapse_plan_payload(
        base, links, joints, collapsed, collapse_link, dropped,
        dropped_parent_override, dropped_cycle_joints, validation,
        driver_choices, axis_choices)
    return {
        "base_link": base,
        "links": links,
        "joints": joints,
        "tree_rows": _tree_rows_from_collapse_plan(collapse_plan),
        "collapse_plan": collapse_plan,
        "validation": validation,
        "dropped_internal_joints": dropped,
        "dropped_cycle_joints": dropped_cycle_joints,
        "collapsed_subassemblies": collapsed,
        "parent_choices": parent_choices,
        "group_choices": group_choices,
        "frame_choices": frame_choices,
        "driver_joint_choices": driver_choices,
        "joint_axis_choices": axis_choices,
        "cycle_break_choices": cycle_break_choices,
        "canonical_counts": {
            "links": len(canonical["links"]),
            "joints": len(canonical["joints"]),
        },
        "preview_counts": {
            "links": len(collapse_plan["links"]),
            "joints": len(collapse_plan["joints"]),
        },
    }


def _file_signature(path):
    try:
        st = os.stat(path)
        return (os.path.abspath(path), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (os.path.abspath(path), None, None)


def _collapse_preview_cache_key(pkg_dir, yml_path, yml_txt, urdf_rel=None):
    graph_path = os.path.join(pkg_dir, "graph.json")
    digest = hashlib.sha256((yml_txt or "").encode("utf-8")).hexdigest()
    urdf_path = os.path.join(pkg_dir, *str(urdf_rel).split("/")) \
        if urdf_rel else ""
    return (_file_signature(graph_path), os.path.abspath(yml_path), digest,
            _file_signature(urdf_path) if urdf_path else None)


def _collapse_preview_payload_cached(pkg_dir, graph, yml_path, yml_txt="",
                                     urdf_rel=None):
    """Cached collapse preview for HTTP calls that repeat the same input.

    The canonical expanded tree is the expensive part.  The preview panel,
    right-hand subassembly tree, and collapsed robot preview can all request it
    in quick succession with identical graph/yaml input, so keep a tiny
    process-local cache keyed by graph.json + joints.yaml content.
    """
    key = _collapse_preview_cache_key(pkg_dir, yml_path, yml_txt, urdf_rel)
    with _COLLAPSE_PREVIEW_CACHE_LOCK:
        cached = _COLLAPSE_PREVIEW_CACHE.get(key)
        if cached is not None:
            return copy.deepcopy(cached)
    current_joints = _current_urdf_joints(pkg_dir, urdf_rel) \
        if urdf_rel else None
    payload = _collapse_preview_payload(
        graph, yml_txt, current_joints=current_joints)
    with _COLLAPSE_PREVIEW_CACHE_LOCK:
        if len(_COLLAPSE_PREVIEW_CACHE) >= _COLLAPSE_PREVIEW_CACHE_MAX:
            _COLLAPSE_PREVIEW_CACHE.pop(next(iter(_COLLAPSE_PREVIEW_CACHE)))
        _COLLAPSE_PREVIEW_CACHE[key] = copy.deepcopy(payload)
    return payload


def _collapse_parent_choices(collapsed, collapse_link, parent_overrides):
    """List attach-parent candidates for collapsed sub-assemblies.

    The candidates are computed before any override is applied so the UI can
    still change an existing choice after it resolves the validation warning.
    """
    choices = []
    for sub in collapsed:
        by_parent = {}
        link_name = sub.get("link_name")
        for j in sub.get("boundary_joints") or []:
            parent = collapse_link.get(j["parent"], j["parent"])
            child = collapse_link.get(j["child"], j["child"])
            if child == link_name and parent != child:
                by_parent.setdefault(parent, []).append(j.get("name"))
        raw_selected = parent_overrides.get(sub.get("name"), "")
        selected = raw_selected if raw_selected in by_parent else ""
        if len(by_parent) <= 1 and not selected:
            continue
        choices.append({
            "subassembly": sub.get("name"),
            "link_name": link_name,
            "selected_parent": selected,
            "parents": [
                {"link": p, "joints": sorted(x for x in js if x)}
                for p, js in sorted(by_parent.items())
            ],
        })
    return choices


def _subassembly_member_groups(sub):
    """Connected components of a collapsed sub-assembly's expanded members."""
    members = list(sub.get("member_links") or [])
    if not members:
        return []
    member_set = set(members)
    internal_adj = {m: set() for m in members}
    for j in sub.get("internal_joints") or []:
        p, c = j.get("parent"), j.get("child")
        if p in member_set and c in member_set:
            internal_adj[p].add(c)
            internal_adj[c].add(p)
    comps = []
    todo = set(members)
    while todo:
        start = todo.pop()
        comp = [start]
        q = [start]
        while q:
            cur = q.pop()
            for nxt in internal_adj.get(cur, ()):
                if nxt in todo:
                    todo.remove(nxt)
                    comp.append(nxt)
                    q.append(nxt)
        comps.append(sorted(comp))
    comps.sort(key=lambda x: (x[0] if x else "", len(x)))
    return comps


def _collapse_group_choices(collapsed, origin_links):
    """List origin link candidates for disconnected collapsed member groups."""
    choices = []
    for sub in collapsed:
        groups = _subassembly_member_groups(sub)
        members = set(sub.get("member_links") or [])
        configured = origin_links.get(sub.get("name"), "")
        effective = sub.get("selected_origin_link", "")
        stale = (
            configured
            if configured and configured not in members
            else "")
        if (sub.get("selected_origin_source") == "canonical_base"
                and effective in members):
            selected = effective
            source = "canonical_base"
        elif configured in members:
            selected = configured
            source = "user"
        else:
            selected = ""
            source = ""
        if len(groups) <= 1 and not selected and not stale:
            continue
        choices.append({
            "subassembly": sub.get("name"),
            "link_name": sub.get("link_name"),
            "selected_origin_link": selected,
            "selected_origin_source": source,
            "configured_origin_link": configured,
            "stale_origin_link": stale,
            "groups": [
                {"origin_link": g[0], "links": g, "size": len(g)}
                for g in groups
            ],
        })
    return choices


def _collapse_frame_choices(graph, collapsed, canonical, frame_sources,
                            frame_names):
    """Resolve Option 1-3 frame choices into expanded-URDF root poses."""
    import numpy as _np

    root_from_cad_raw = canonical.get("root_from_cad") or []
    root_from_cad = _np.asarray(root_from_cad_raw, float).reshape(4, 4) \
        if len(root_from_cad_raw) == 16 else _np.eye(4)
    link_frames = canonical.get("link_frames") or {}
    top_frames = {
        frame.name: frame
        for frame in (getattr(graph, "coordinate_systems", None) or [])
    }
    graph_components = {
        component.name: component
        for component in (getattr(graph, "components", None) or [])
    }
    graph_subassemblies = getattr(graph, "subassemblies", None) or {}
    choices = []

    for sub in collapsed:
        name = sub.get("name", "")
        source = frame_sources.get(name, "origin_link")
        configured_source = frame_sources.get(name, "")
        configured_frame = frame_names.get(name, "")
        member_links = list(sub.get("member_links") or [])
        component = graph_components.get(name)
        subgraph = graph_subassemblies.get(
            getattr(component, "part_path", None)) if component else None
        local_frames = {
            frame.name: frame
            for frame in (
                getattr(subgraph, "coordinate_systems", None) or [])
        }

        selected_name = ""
        selected_transform = []
        selection = "manual" if configured_source else "default"
        error = ""
        if source == "origin_link":
            selected_name = sub.get("selected_origin_link") or \
                (member_links[0] if member_links else "")
            raw = link_frames.get(selected_name) or []
            if len(raw) == 16:
                selected_transform = [float(x) for x in raw]
            else:
                error = f"representative link '{selected_name}' is unavailable"
            origin_source = sub.get("selected_origin_source", "")
            if origin_source == "canonical_base":
                selection = "base_link"
            elif origin_source == "user":
                selection = "manual"
            else:
                selection = "auto"
        elif source == "subassembly_coordinate_system":
            selected_name = configured_frame
            frame = local_frames.get(selected_name)
            if not selected_name:
                error = "no sub-assembly coordinate system is selected"
            elif frame is None:
                error = (f"sub-assembly coordinate system "
                         f"'{selected_name}' is unavailable")
            elif component is None:
                error = f"CAD sub-assembly instance '{name}' is unavailable"
            else:
                cad_from_frame = component.world_matrix() @ \
                    frame.document_from_frame_matrix()
                selected_transform = [
                    float(x) for x in
                    (root_from_cad @ cad_from_frame).flatten()
                ]
        elif source == "top_level_coordinate_system":
            selected_name = configured_frame
            frame = top_frames.get(selected_name)
            if not selected_name:
                error = "no top-level coordinate system is selected"
            elif frame is None:
                error = (f"top-level coordinate system "
                         f"'{selected_name}' is unavailable")
            else:
                selected_transform = [
                    float(x) for x in
                    (root_from_cad @
                     frame.document_from_frame_matrix()).flatten()
                ]
        else:
            error = f"unknown coordinate-frame source '{source}'"

        choices.append({
            "subassembly": name,
            "link_name": sub.get("link_name", ""),
            "configured_source": configured_source,
            "configured_frame_name": configured_frame,
            "selected_frame_source": source if not error else "",
            "selected_frame_name": selected_name,
            "selected_frame_transform": selected_transform,
            "selection": selection,
            "resolved": not error and len(selected_transform) == 16,
            "error": error,
            "origin_links": member_links,
            "configured_origin_link": sub.get("configured_origin_link", ""),
            "selected_origin_source": sub.get("selected_origin_source", ""),
            "stale_origin_link": sub.get("stale_origin_link", ""),
            "subassembly_coordinate_systems": sorted(local_frames),
            "top_level_coordinate_systems": sorted(top_frames),
        })
    return choices


def _add_frame_validation(validation, frame_choices):
    """Add unresolved selected CAD frames to collapsed-tree validation."""
    issues = list(validation.get("issues") or [])
    for choice in frame_choices:
        if choice.get("resolved"):
            continue
        issues.append({
            "severity": "error",
            "code": "unresolved_coordinate_frame",
            "subassembly": choice.get("subassembly"),
            "link": choice.get("link_name"),
            "frame_source": choice.get("configured_source") or
                            "origin_link",
            "frame_name": choice.get("configured_frame_name") or
                          choice.get("selected_frame_name"),
            "message": choice.get("error") or
                       "the selected coordinate frame could not be resolved",
        })
    return {
        "ok": not any(issue.get("severity") == "error" for issue in issues),
        "issue_count": len(issues),
        "issues": issues,
    }


def _collapse_joint_axis_choices(graph, joints, canonical, driver_choices,
                                 axis_sources, axis_names):
    """Resolve optional official-Exporter-style Reference Joint axes.

    The default path remains the final axis of the selected normal driver
    joint.  A top-level ``RefAxis`` selection contributes only a direction,
    matching the official SolidWorks URDF Exporter; the collapsed link frame
    continues to determine the joint origin.
    """
    import numpy as _np

    root_from_cad_raw = canonical.get("root_from_cad") or []
    root_from_cad = _np.asarray(root_from_cad_raw, float).reshape(4, 4) \
        if len(root_from_cad_raw) == 16 else _np.eye(4)
    top_axes = {
        axis.name: axis
        for axis in (getattr(graph, "reference_axes", None) or [])
    }
    joints_by_edge = {}
    for joint in joints:
        if joint.get("decision") != "kept_boundary":
            continue
        edge = joint.get("name") or \
            f"{joint.get('parent')}__{joint.get('child')}"
        joints_by_edge.setdefault(edge, joint)
    choices = []
    movable_types = {"revolute", "continuous", "prismatic"}
    for driver in driver_choices or []:
        edge = driver.get("edge", "")
        joint = joints_by_edge.get(edge, {})
        effective_driver = driver.get("effective_driver_joint", "")
        effective_candidate = next((
            candidate for candidate in (driver.get("candidates") or [])
            if candidate.get("source_joint") == effective_driver
        ), None)
        effective_type = (effective_candidate or {}).get("type") or \
            joint.get("type") or "fixed"
        applies = bool(
            effective_driver and effective_type in movable_types)
        configured_source = axis_sources.get(edge, "")
        configured_name = axis_names.get(edge, "")
        source = configured_source or "normal_joint"
        selected_name = ""
        selected_direction = []
        error = ""

        if source == "normal_joint":
            selected_name = effective_driver or \
                _joint_source_name(joint) or edge
        elif source == "top_level_reference_axis":
            selected_name = configured_name
            axis = top_axes.get(selected_name)
            if not selected_name:
                error = "no top-level reference axis is selected"
            elif axis is None:
                error = (f"top-level reference axis "
                         f"'{selected_name}' is unavailable")
            elif applies:
                direction = root_from_cad[:3, :3] @ _np.asarray(
                    axis.document_direction, float)
                norm = float(_np.linalg.norm(direction))
                if norm <= 1e-12:
                    error = (f"top-level reference axis "
                             f"'{selected_name}' has no direction")
                else:
                    selected_direction = [
                        float(x) for x in direction / norm
                    ]
        else:
            error = f"unknown collapsed joint axis source '{source}'"

        choices.append({
            "edge": edge,
            "parent": driver.get("parent") or joint.get("parent", ""),
            "child": driver.get("child") or joint.get("child", ""),
            "joint_type": effective_type,
            "applies": applies,
            "configured_source": configured_source,
            "configured_axis_name": configured_name,
            "selected_axis_source": source if not error else "",
            "selected_axis_name": selected_name,
            "selected_axis_direction": selected_direction,
            "normal_source_joint": effective_driver or
                                   _joint_source_name(joint),
            "selection": "manual" if configured_source else "default",
            "resolved": not error,
            "error": error,
            "top_level_reference_axes": sorted(top_axes),
        })
    return choices


def _add_joint_axis_validation(validation, axis_choices):
    """Block collapsed URDF output only for unresolved active axis choices."""
    issues = list(validation.get("issues") or [])
    for choice in axis_choices:
        if not choice.get("applies") or choice.get("resolved"):
            continue
        issues.append({
            "severity": "error",
            "code": "unresolved_reference_axis",
            "joint": choice.get("edge"),
            "parent": choice.get("parent"),
            "child": choice.get("child"),
            "axis_source": choice.get("configured_source") or
                           "normal_joint",
            "axis_name": choice.get("configured_axis_name") or
                         choice.get("selected_axis_name"),
            "message": choice.get("error") or
                       "the selected reference axis could not be resolved",
        })
    return {
        "ok": not any(issue.get("severity") == "error" for issue in issues),
        "issue_count": len(issues),
        "issues": issues,
    }


def _collapse_driver_joint_choices(joints, current_joints, collapsed,
                                   collapse_link, edge_driver_joints,
                                   legacy_driver_joints=None):
    """List source-joint candidates that can drive collapsed preview edges.

    A CAD sub-assembly defines the collapsed *link*, but motion belongs to a
    parent->child edge in the collapsed tree.  Only offer joints that already
    exist in the normal/current robot because their axes match the working UI.
    """
    edge_driver_joints = edge_driver_joints or {}
    legacy_driver_joints = legacy_driver_joints or {}
    role_order = {
        "normal_exact_edge": 0,
        "normal_near_parent_child": 1,
        "legacy_subassembly": 2,
        "stale": 9,
    }
    sub_by_link = {s.get("link_name"): s for s in collapsed}
    edge_rows = {}
    for row in joints:
        if row.get("decision") != "kept_boundary":
            continue
        edge = row.get("name") or f"{row.get('parent')}__{row.get('child')}"
        edge_rows.setdefault(edge, {
            "edge": edge,
            "parent": row.get("parent"),
            "child": row.get("child"),
            "rows": [],
        })["rows"].append(row)
    choices = []

    def folded_endpoint(link):
        return collapse_link.get(link, link)

    def link_tokens(*names):
        out = set()
        for name in names:
            s = str(name or "")
            if s:
                out.add(s)
                out.add(s.replace("__", "_"))
        return out

    def contains_link_token(value, token):
        """Match a link token without accepting partial identifier words."""
        value = str(value or "")
        variants = {str(token or "")}
        variants.add(str(token or "").replace("__", "_"))
        return any(
            variant and re.search(
                rf"(?<![A-Za-z0-9]){re.escape(variant)}(?![A-Za-z0-9])",
                value)
            for variant in variants
        )

    for edge, edge_info in edge_rows.items():
        parent = edge_info.get("parent")
        child = edge_info.get("child")
        collapsed_child = sub_by_link.get(child, {})
        legacy = legacy_driver_joints.get(
            collapsed_child.get("name", "")) if collapsed_child else ""
        selected = edge_driver_joints.get(edge, "") or legacy or ""
        seen = set()
        candidates = []
        parent_tokens = link_tokens(parent)
        child_tokens = link_tokens(child, *collapsed_child.get("member_links", []))

        def add_candidate(joint, role, source_kind):
            source = _joint_source_name(joint)
            if not source or source in seen:
                return
            seen.add(source)
            folded_parent = folded_endpoint(joint.get("parent"))
            folded_child = folded_endpoint(joint.get("child"))
            jtype = joint.get("type") or "fixed"
            candidates.append({
                "source_joint": source,
                "joint": joint.get("name"),
                "parent": folded_parent,
                "child": folded_child,
                "source_parent": joint.get("parent"),
                "source_child": joint.get("child"),
                "type": jtype,
                "role": role,
                "source_kind": source_kind,
                "movable": jtype not in ("fixed", ""),
            })

        for joint in current_joints or []:
            source_parent = str(joint.get("parent") or "")
            source_child = str(joint.get("child") or "")
            source = _joint_source_name(joint)
            if source_parent == parent and source_child == child:
                add_candidate(joint, "normal_exact_edge", "normal")
                continue
            source_fields = (source, source_parent, source_child)
            near_child = any(
                contains_link_token(value, token)
                for token in child_tokens for value in source_fields)
            near_parent = any(
                contains_link_token(value, token)
                for token in parent_tokens for value in source_fields)
            if near_child and near_parent:
                add_candidate(joint, "normal_near_parent_child", "normal")

        if legacy and legacy in seen:
            for cand in candidates:
                if cand.get("source_joint") == legacy:
                    cand["role"] = "legacy_subassembly"
                    break

        if selected and selected not in seen:
            candidates.append({
                "source_joint": selected,
                "joint": selected,
                "parent": "",
                "child": "",
                "source_parent": "",
                "source_child": "",
                "type": "",
                "role": "stale",
                "source_kind": "",
                "movable": False,
            })

        candidates.sort(key=lambda c: (
            role_order.get(c.get("role"), 8),
            0 if c.get("movable") else 1,
            c.get("source_joint") or "",
        ))
        auto = next((c.get("source_joint") for c in candidates
                     if c.get("role") == "normal_exact_edge"
                     and c.get("movable")), "")
        if not auto:
            auto = next((c.get("source_joint") for c in candidates
                         if c.get("role") == "normal_exact_edge"), "")
        selected_is_valid = any(
            c.get("source_joint") == selected and c.get("role") != "stale"
            for c in candidates)
        effective = selected if selected_is_valid else (
            auto if not selected else "")
        requires_explicit_selection = bool(
            not effective and
            any(c.get("role") != "stale" for c in candidates))
        choices.append({
            "edge": edge,
            "parent": parent,
            "child": child,
            "subassembly": collapsed_child.get("name", ""),
            "link_name": child,
            "selected_driver_joint": selected,
            "auto_driver_joint": auto,
            "effective_driver_joint": effective,
            "requires_explicit_selection": requires_explicit_selection,
            "candidates": candidates,
        })
    return choices


def _joint_source_name(joint):
    return str(joint.get("source_name") or joint.get("name") or "")


def _directed_cycle_reports(base_link, links, joints):
    """Return directed cycles with the preview joints that form them."""
    link_names = {l["link_name"] for l in links}
    by_parent = {}
    for j in joints:
        by_parent.setdefault(j.get("parent"), []).append(j)
    for rows in by_parent.values():
        rows.sort(key=lambda j: (j.get("child", ""), j.get("name", "")))

    reports, seen_cycles, colour = [], set(), {}
    stack_links, stack_edges = [], []

    def add_cycle(child, back_edge):
        try:
            i = stack_links.index(child)
        except ValueError:
            return
        cycle_links = [*stack_links[i:], child]
        cycle_edges = [*stack_edges[i:], back_edge]
        key = tuple(_joint_source_name(j) for j in cycle_edges)
        if key in seen_cycles:
            return
        seen_cycles.add(key)
        candidates = [{
            "joint": j.get("name"),
            "source_joint": _joint_source_name(j),
            "parent": j.get("parent"),
            "child": j.get("child"),
        } for j in cycle_edges]
        reports.append({
            "links": cycle_links,
            "joints": [j.get("name") for j in cycle_edges],
            "source_joints": [_joint_source_name(j) for j in cycle_edges],
            "candidates": candidates,
        })

    def dfs(node):
        colour[node] = "gray"
        stack_links.append(node)
        for j in by_parent.get(node, []):
            child = j.get("child")
            if child not in link_names:
                continue
            if colour.get(child) == "gray":
                add_cycle(child, j)
            elif colour.get(child) != "black":
                stack_edges.append(j)
                dfs(child)
                stack_edges.pop()
        stack_links.pop()
        colour[node] = "black"

    roots = [base_link] if base_link in link_names else []
    roots.extend(sorted(link_names - set(roots)))
    for root in roots:
        if colour.get(root) is None:
            dfs(root)
    return reports


def _collapse_cycle_break_choices(base_link, links, joints, selected_sources):
    """List preview source-joint candidates that can break active cycles."""
    selected_sources = set(selected_sources or [])
    choices = []
    active_sources = set()
    for cycle in _directed_cycle_reports(base_link, links, joints):
        candidates = cycle.get("candidates", [])
        for c in candidates:
            if c.get("source_joint"):
                active_sources.add(c["source_joint"])
        selected = next((c.get("source_joint") for c in candidates
                         if c.get("source_joint") in selected_sources), "")
        choices.append({
            **cycle,
            "selected_source_joint": selected,
            "stale": False,
        })
    for source in sorted(selected_sources - active_sources):
        choices.append({
            "links": [],
            "joints": [],
            "source_joints": [source],
            "selected_source_joint": source,
            "stale": True,
            "candidates": [{
                "joint": source,
                "source_joint": source,
                "parent": "",
                "child": "",
            }],
        })
    return choices


def _validate_collapsed_tree(base_link, links, joints, collapsed,
                             collapse_link=None):
    """Report structural hazards in a collapsed preview tree."""
    collapse_link = collapse_link or {}
    issues = []
    link_names = {row.get("link_name") for row in links
                  if row.get("link_name")}

    children = {j.get("child") for j in joints
                if j.get("child") in link_names}
    roots = sorted(link_names - children)
    if base_link not in link_names:
        issues.append({
            "severity": "error",
            "code": "invalid_base_link",
            "base_link": base_link,
            "message": f"collapsed tree base link {base_link} does not exist",
        })
    if roots != [base_link]:
        issues.append({
            "severity": "error",
            "code": "invalid_roots",
            "base_link": base_link,
            "roots": roots,
            "message": (
                "collapsed tree must have exactly one root matching "
                f"base_link; found {len(roots)} root(s)"),
        })

    reachable = set()
    if base_link in link_names:
        by_parent = {}
        for joint in joints:
            parent = joint.get("parent")
            child = joint.get("child")
            if parent in link_names and child in link_names:
                by_parent.setdefault(parent, []).append(child)
        todo = [base_link]
        while todo:
            link = todo.pop()
            if link in reachable:
                continue
            reachable.add(link)
            todo.extend(by_parent.get(link, []))
    unreachable = sorted(link_names - reachable)
    if unreachable:
        issues.append({
            "severity": "error",
            "code": "unreachable_links",
            "base_link": base_link,
            "links": unreachable,
            "message": (
                f"{len(unreachable)} collapsed tree link(s) are not reachable "
                f"from {base_link}"),
        })

    incoming = {}
    for j in joints:
        incoming.setdefault(j["child"], []).append(j)
    for child, rows in sorted(incoming.items()):
        parents = sorted({j["parent"] for j in rows})
        if len(parents) > 1:
            issues.append({
                "severity": "warning",
                "code": "multiple_parents",
                "link": child,
                "parents": parents,
                "joints": [j.get("name") for j in rows],
                "source_joints": [j.get("source_name") for j in rows],
                "message": (
                    f"{child} has {len(parents)} parent candidates after "
                    "sub-assembly collapse"),
            })

    for cycle in _directed_cycle_reports(base_link, links, joints):
        issues.append({
            "severity": "error",
            "code": "cycle",
            "links": cycle["links"],
            "joints": cycle["joints"],
            "source_joints": cycle["source_joints"],
            "candidates": cycle["candidates"],
            "message": "collapsed tree contains a directed cycle",
        })

    for sub in collapsed:
        comps = _subassembly_member_groups(sub)
        stale_origin_link = sub.get("stale_origin_link")
        if stale_origin_link:
            issues.append({
                "severity": "warning",
                "code": "invalid_origin_link",
                "subassembly": sub.get("name"),
                "link": sub.get("link_name"),
                "origin_link": stale_origin_link,
                "components": comps,
                "message": (
                    f"{sub.get('name')} uses stale origin link "
                    f"{stale_origin_link}"),
            })
        selected_origin_link = sub.get("selected_origin_link")
        explicit_frame_source = sub.get("selected_frame_source") in {
            "subassembly_coordinate_system",
            "top_level_coordinate_system",
        }
        resolved_explicit_frame = bool(
            explicit_frame_source and sub.get("frame_resolved"))
        if len(comps) <= 1:
            continue
        if selected_origin_link or resolved_explicit_frame:
            frame_name = sub.get("selected_frame_name", "")
            resolution = (
                f"framed at {frame_name}"
                if resolved_explicit_frame
                else f"anchored at {selected_origin_link}"
            )
            issues.append({
                "severity": "info",
                "code": "disconnected_members",
                "subassembly": sub.get("name"),
                "link": sub.get("link_name"),
                "origin_link": selected_origin_link,
                "frame_source": sub.get("selected_frame_source", ""),
                "frame_name": frame_name,
                "components": comps,
                "message": (
                    f"{sub.get('name')} maps to {len(comps)} disconnected "
                    f"member groups; {resolution}"),
            })
        else:
            issues.append({
                "severity": "warning",
                "code": "disconnected_members",
                "subassembly": sub.get("name"),
                "link": sub.get("link_name"),
                "components": comps,
                "message": (
                    f"{sub.get('name')} maps to {len(comps)} disconnected "
                    "member groups in the expanded tree"),
            })

        incoming_boundary = []
        selected_parent = sub.get("selected_parent")
        for j in sub.get("boundary_joints") or []:
            parent = collapse_link.get(j["parent"], j["parent"])
            child = collapse_link.get(j["child"], j["child"])
            if selected_parent and parent != selected_parent:
                continue
            if child == sub.get("link_name") and parent != child:
                incoming_boundary.append({
                    "parent": parent,
                    "joint": j.get("name"),
                })
        parents = sorted({x["parent"] for x in incoming_boundary})
        if len(parents) > 1:
            issues.append({
                "severity": "warning",
                "code": "multiple_boundary_parents",
                "subassembly": sub.get("name"),
                "link": sub.get("link_name"),
                "parents": parents,
                "joints": [x["joint"] for x in incoming_boundary],
                "message": (
                    f"{sub.get('name')} has {len(parents)} external parent "
                    "candidates after collapse"),
            })

    return {
        "ok": not any(i["severity"] == "error" for i in issues),
        "issue_count": len(issues),
        "issues": issues,
    }


def _collapse_plan_payload(base_link, links, joints, collapsed, collapse_link,
                           dropped_internal, dropped_parent_override,
                           dropped_cycle, validation, driver_choices=None,
                           axis_choices=None):
    """Stable preview IR shared by the UI and future collapsed URDF output."""
    sub_by_link = {s.get("link_name"): s for s in collapsed}
    driver_by_sub = {
        c.get("subassembly"): c for c in (driver_choices or [])
    }
    driver_by_edge = {}
    for choice in driver_choices or []:
        edge = choice.get("edge")
        candidates = {
            c.get("source_joint"): c for c in choice.get("candidates", [])
        }
        selected = choice.get("selected_driver_joint") or ""
        driver = candidates.get(selected) if selected else None
        if driver and driver.get("role") == "stale":
            driver = None
        if not selected:
            auto = choice.get("auto_driver_joint") or ""
            auto_candidate = candidates.get(auto)
            if auto_candidate and \
                    auto_candidate.get("role") == "normal_exact_edge":
                selected = auto
                driver = auto_candidate
        if edge and selected and driver:
            driver_by_edge[edge] = {
                **driver,
                "source_joint": selected,
            }
    axis_by_edge = {
        choice.get("edge"): choice for choice in (axis_choices or [])
        if choice.get("edge")
    }

    def plan_link(row):
        link = row.get("link_name")
        sub = sub_by_link.get(link, {})
        collapsed_row = bool(row.get("collapsed"))
        return {
            "link": link,
            "name": row.get("name", link),
            "kind": "collapsed_subassembly" if collapsed_row
                    else "expanded_link",
            "source_subassembly": sub.get("name", "") if collapsed_row else "",
            "member_links": list(row.get("member_links") or []),
            "member_components": list(sub.get("member_components") or []),
            "selected_parent": sub.get("selected_parent", ""),
            "selected_origin_link": sub.get("selected_origin_link", ""),
            "selected_origin_source": sub.get("selected_origin_source", ""),
            "configured_origin_link": sub.get("configured_origin_link", ""),
            "configured_frame_source": sub.get(
                "configured_frame_source", ""),
            "configured_frame_name": sub.get("configured_frame_name", ""),
            "selected_frame_source": sub.get("selected_frame_source", ""),
            "selected_frame_name": sub.get("selected_frame_name", ""),
            "selected_frame_transform": list(
                sub.get("selected_frame_transform") or []),
            "frame_selection": sub.get("frame_selection", ""),
            "selected_driver_joint": sub.get("selected_driver_joint", ""),
        }

    def plan_joint(row, decision=None):
        out = {
            "name": row.get("name"),
            "parent": row.get("parent"),
            "child": row.get("child"),
            "type": row.get("type"),
            "source_joint": _joint_source_name(row),
            "decision": decision or row.get("decision", ""),
        }
        driver = driver_by_edge.get(out["name"])
        if driver:
            out.update({
                "driver_source_joint": driver.get("source_joint", ""),
                "driver_role": driver.get("role", ""),
                "driver_source_kind": driver.get("source_kind", ""),
                "driver_type": driver.get("type", ""),
            })
        axis = axis_by_edge.get(out["name"])
        if axis:
            out.update({
                "configured_axis_source": axis.get(
                    "configured_source", ""),
                "configured_axis_name": axis.get(
                    "configured_axis_name", ""),
                "selected_axis_source": axis.get(
                    "selected_axis_source", ""),
                "selected_axis_name": axis.get("selected_axis_name", ""),
                "selected_axis_direction": list(
                    axis.get("selected_axis_direction") or []),
                "axis_selection": axis.get("selection", ""),
                "axis_resolved": axis.get("resolved", False),
            })
        return out

    dropped_joints = []
    for row in dropped_internal:
        dropped_joints.append(plan_joint(
            row, "dropped_internal_to_collapsed_subassembly"))
    for row in dropped_parent_override:
        dropped_joints.append(plan_joint(row, "dropped_parent_override"))
    for row in dropped_cycle:
        dropped_joints.append(plan_joint(row, "dropped_cycle_break"))

    planned_joints = []
    seen_boundary_edges = set()
    for row in joints:
        edge = (row.get("parent"), row.get("child"))
        if row.get("decision") == "kept_boundary":
            if edge in seen_boundary_edges:
                dropped_joints.append(plan_joint(
                    row, "dropped_duplicate_boundary"))
                continue
            seen_boundary_edges.add(edge)
        planned_joints.append(plan_joint(row))

    blocking_issue_count = sum(
        issue.get("severity") != "info"
        for issue in (validation.get("issues") or []))

    return {
        "version": 1,
        "base_link": base_link,
        "ready_for_urdf": blocking_issue_count == 0,
        "blocking_issue_count": blocking_issue_count,
        "links": [plan_link(row) for row in links],
        "joints": planned_joints,
        "dropped_joints": dropped_joints,
        "collapsed_subassemblies": [{
            "name": s.get("name"),
            "link": s.get("link_name"),
            "member_links": list(s.get("member_links") or []),
            "member_components": list(s.get("member_components") or []),
            "selected_parent": s.get("selected_parent", ""),
            "selected_origin_link": s.get("selected_origin_link", ""),
            "selected_origin_source": s.get("selected_origin_source", ""),
            "configured_origin_link": s.get("configured_origin_link", ""),
            "configured_frame_source": s.get(
                "configured_frame_source", ""),
            "configured_frame_name": s.get("configured_frame_name", ""),
            "selected_frame_source": s.get("selected_frame_source", ""),
            "selected_frame_name": s.get("selected_frame_name", ""),
            "selected_frame_transform": list(
                s.get("selected_frame_transform") or []),
            "frame_selection": s.get("frame_selection", ""),
            "selected_driver_joint": s.get("selected_driver_joint", ""),
            "auto_driver_joint": driver_by_sub.get(
                s.get("name"), {}).get("auto_driver_joint", ""),
            "driver_joint_candidates": driver_by_sub.get(
                s.get("name"), {}).get("candidates", []),
        } for s in collapsed],
        "driver_joint_choices": list(driver_choices or []),
        "joint_axis_choices": list(axis_choices or []),
        "link_replacements": [
            {"source_link": src, "collapsed_link": dst}
            for src, dst in sorted(collapse_link.items())
        ],
    }


def _tree_rows_from_collapse_plan(plan):
    """Flatten a collapse plan into the existing preview tree row shape."""
    links = [{
        "link_name": row.get("link"),
        "name": row.get("name"),
        "collapsed": row.get("kind") == "collapsed_subassembly",
        "member_links": row.get("member_links") or [],
    } for row in plan.get("links", [])]
    joints = [{
        "name": row.get("name"),
        "parent": row.get("parent"),
        "child": row.get("child"),
        "type": row.get("type"),
        "source_name": row.get("source_joint"),
    } for row in plan.get("joints", [])]
    return _tree_rows_payload(plan.get("base_link"), links, joints)


def _urdf_vec(s, n=3):
    vals = [float(x) for x in str(s or "").split()]
    return vals if len(vals) == n else [0.0] * n


def _urdf_origin_matrix(elem):
    """The served URDF's ``<origin>`` parser -- non-strict, because the editor
    also opens URDFs sw2robot did not write, and one hand-typed ``xyz="0 0"``
    must not abort a load that the user could still fix in the editor."""
    from sw2robot.exporter.geometry import urdf_origin_matrix

    return urdf_origin_matrix(elem, strict=False)


def _set_urdf_origin(elem, T):
    """Write ``elem``'s ``<origin>`` from a 4x4 -- the exporter's writer, so an
    edited URDF is formatted exactly like a freshly exported one."""
    from sw2robot.exporter.geometry import set_urdf_origin

    set_urdf_origin(elem, T)


def _set_urdf_axis(joint, axis):
    import xml.etree.ElementTree as _ET

    import numpy as _np

    from sw2robot.exporter.geometry import fmt_urdf_vec

    if axis is None:
        return
    axis = _np.asarray(axis, float)
    n = float(_np.linalg.norm(axis))
    if n <= 1e-12:
        return
    axis = axis / n
    elem = joint.find("axis")
    if elem is None:
        elem = _ET.Element("axis")
        insert_at = 3
        joint.insert(min(insert_at, len(list(joint))), elem)
    elem.set("xyz", fmt_urdf_vec(axis))


def _collapse_plan_name_map(plan, link_elems):
    """Map plan link names to the current URDF names where they differ."""
    names = set(link_elems)
    mapping = {}
    base = plan.get("base_link")
    if base and base not in names and "base_link" in names:
        mapping[base] = "base_link"
    return mapping


def _urdf_root_link_names(root):
    links = {ln.get("name") for ln in root.findall("link") if ln.get("name")}
    child_links = set()
    for j in root.findall("joint"):
        c = j.find("child")
        child = c.get("link") if c is not None else ""
        if child:
            child_links.add(child)
    return sorted(links - child_links)


def _collapsed_preview_urdf_text(urdf_text, plan, robot_name=None,
                                 driver_urdf_text=None, source_names=None):
    """Build a dry-run URDF from a collapse_plan without touching normal export.

    This is intentionally conservative: it preserves the current URDF's mesh
    elements and rewires only the links/joints selected by the preview plan.

    ``source_names`` maps the plan's component link / joint names to the names
    the source URDFs were written with (write_urdf's ``emitted_names``): those
    carry the package's ``link_names`` / ``joint_names`` renames, the plan does
    not.  It is used only to find links and joints; the output keeps the
    plan's names.
    """
    import copy as _copy
    import xml.etree.ElementTree as _ET

    import numpy as _np
    from skrobot.coordinates.math import matrix_relative

    if not plan.get("ready_for_urdf"):
        raise ValueError("collapse plan is not ready for URDF output")
    root = _ET.fromstring(urdf_text)
    driver_root = _ET.fromstring(driver_urdf_text) \
        if driver_urdf_text else root
    if robot_name:
        root.set("name", robot_name)
    link_elems = {ln.get("name"): ln for ln in root.findall("link")
                  if ln.get("name")}
    joint_elems = {j.get("name"): j for j in root.findall("joint")
                   if j.get("name")}
    driver_joint_elems = {
        j.get("name"): j for j in driver_root.findall("joint")
        if j.get("name")
    }
    name_map = _collapse_plan_name_map(plan, link_elems)
    source_roots = _urdf_root_link_names(root)
    source_root = source_roots[0] if len(source_roots) == 1 else ""
    if source_root:
        for plan_link in plan.get("links") or []:
            if plan_link.get("selected_origin_source") != "canonical_base":
                continue
            selected = plan_link.get("selected_origin_link")
            if selected and selected not in link_elems:
                name_map[selected] = source_root

    def nm(name):
        return name_map.get(name, name)

    source_links = (source_names or {}).get("links") or {}
    source_joints = (source_names or {}).get("joints") or {}

    def src_link(name):
        return source_links.get(name) or nm(name)

    def src_joint(name):
        return source_joints.get(name) or name

    from sw2robot.exporter.geometry import urdf_link_world_poses
    link_poses = urdf_link_world_poses(root)
    driver_link_poses = urdf_link_world_poses(driver_root)

    def source_joint_elem(source, fallback_name=""):
        if source in driver_joint_elems:
            return driver_joint_elems[source], driver_link_poses
        if source in joint_elems:
            return joint_elems[source], link_poses
        if fallback_name in driver_joint_elems:
            return driver_joint_elems[fallback_name], driver_link_poses
        if fallback_name in joint_elems:
            return joint_elems[fallback_name], link_poses
        return None, link_poses

    def collapsed_pose(plan_link):
        selected_frame = list(
            plan_link.get("selected_frame_transform") or [])
        if len(selected_frame) == 16:
            from skrobot.coordinates.math import orthonormalize_rotation_matrix
            M = _np.asarray(selected_frame, float).reshape(4, 4)
            # downstream origin math (matrix_relative) takes the rigid
            # inverse (R^T), so a scaled/sheared plan matrix would silently
            # produce wrong origins -- absorb float drift, reject real scale
            R_fixed = orthonormalize_rotation_matrix(M[:3, :3])
            if _np.abs(R_fixed - M[:3, :3]).max() > 1e-6:
                raise ValueError(
                    "selected_frame_transform must be a rigid transform; "
                    f"its rotation block has scale/shear (link "
                    f"{plan_link.get('link')!r})")
            M[:3, :3] = R_fixed
            return M
        selected = plan_link.get("selected_origin_link")
        candidates = ([selected] if selected else []) + \
            list(plan_link.get("member_links") or [])
        for cand in candidates:
            mapped = src_link(cand)
            if mapped in link_poses:
                return link_poses[mapped]
        return link_poses.get(src_link(plan_link.get("link")), _np.eye(4))

    plan_links = list(plan.get("links") or [])
    out_root = _ET.Element("robot", {"name": root.get("name") or "robot"})
    out_poses = {}
    for plan_link in plan_links:
        link_name = nm(plan_link.get("link"))
        src = link_elems.get(src_link(plan_link.get("link")))
        out_link = _copy.deepcopy(src) if src is not None \
            else _ET.Element("link", {"name": link_name})
        out_link.set("name", link_name)
        if plan_link.get("kind") == "collapsed_subassembly":
            out_poses[link_name] = collapsed_pose(plan_link)
            for child in list(out_link):
                if child.tag in ("visual", "collision", "inertial"):
                    out_link.remove(child)
            target_T = out_poses[link_name]
            for member in plan_link.get("member_links") or []:
                member_name = src_link(member)
                member_el = link_elems.get(member_name)
                member_T = link_poses.get(member_name)
                if member_el is None or member_T is None:
                    continue
                for child in member_el:
                    if child.tag not in ("visual", "collision"):
                        continue
                    moved = _copy.deepcopy(child)
                    old_origin = moved.find("origin")
                    visual_T = _urdf_origin_matrix(old_origin)
                    _set_urdf_origin(
                        moved, matrix_relative(target_T, member_T @ visual_T))
                    out_link.append(moved)
        else:
            out_poses[link_name] = link_poses.get(
                src_link(plan_link.get("link")), _np.eye(4))
        out_root.append(out_link)

    used_joint_names = set()
    for row in plan.get("joints") or []:
        raw = row.get("source_joint") or row.get("name")
        canonical = src_joint(raw)
        source = row.get("driver_source_joint") or canonical
        if source == canonical != raw and canonical in joint_elems:
            # a renamed joint's name is the one the expanded source was
            # written with; the normal URDF may use it for another joint
            src, src_link_poses = joint_elems[canonical], link_poses
        else:
            src, src_link_poses = source_joint_elem(source, row.get("name"))
        joint = _copy.deepcopy(src) if src is not None else _ET.Element("joint")
        desired_name = row.get("name") or source or ""
        i, base_name = 1, desired_name
        while desired_name in used_joint_names:
            i += 1
            desired_name = f"{base_name}_{i}"
        used_joint_names.add(desired_name)
        joint.set("name", desired_name)
        joint.set("type", row.get("driver_type") or row.get("type") or
                  joint.get("type") or "fixed")
        parent = nm(row.get("parent"))
        child = nm(row.get("child"))
        pe = joint.find("parent")
        if pe is None:
            pe = _ET.Element("parent")
            joint.insert(1, pe)
        pe.set("link", parent)
        ce = joint.find("child")
        if ce is None:
            ce = _ET.Element("child")
            joint.insert(2, ce)
        ce.set("link", child)
        parent_T = out_poses.get(parent, link_poses.get(parent, _np.eye(4)))
        child_T = out_poses.get(child, link_poses.get(child, _np.eye(4)))
        _set_urdf_origin(joint, matrix_relative(parent_T, child_T))
        axis_elem = joint.find("axis")
        src_child = ""
        if src is not None:
            src_ce = src.find("child")
            src_child = src_ce.get("link") if src_ce is not None else ""
        src_child_T = src_link_poses.get(src_child)
        selected_axis = list(row.get("selected_axis_direction") or [])
        if len(selected_axis) == 3 and joint.get("type") in (
                "revolute", "continuous", "prismatic"):
            # Reference Joint axes are stored in the expanded URDF root frame.
            # The official SolidWorks exporter expresses the selected RefAxis
            # in the selected Reference Coordinate System, which is the child
            # joint frame here.
            world_axis = _np.asarray(selected_axis, float)
            _set_urdf_axis(joint, child_T[:3, :3].T @ world_axis)
        elif axis_elem is not None and src_child_T is not None:
            axis = _np.asarray(_urdf_vec(axis_elem.get("xyz"), 3), float)
            # Both source URDFs describe the zero pose with their root at the
            # identity, so their link poses share one world frame.  Convert the
            # normal joint axis through that frame into the collapsed child.
            world_axis = src_child_T[:3, :3] @ axis
            _set_urdf_axis(joint, child_T[:3, :3].T @ world_axis)
        out_root.append(joint)

    try:
        _ET.indent(out_root, space="  ")
    except AttributeError:
        pass
    return '<?xml version="1.0"?>\n' + \
        _ET.tostring(out_root, encoding="unicode") + "\n"


def _expanded_preview_source_urdf_text(pkg_dir, urdf_rel, graph, yml_txt,
                                       source_names=None):
    """Build an all-expanded temporary URDF for collapsed-preview meshes.

    ``source_names``, when a dict, receives write_urdf's ``emitted_names``."""
    import tempfile as _tempfile

    import yaml as _yaml

    from sw2robot.exporter import model as _M
    from sw2robot.exporter.urdf_writer import write_urdf

    try:
        cfg = _yaml.safe_load(yml_txt) or {}
    except _yaml.YAMLError as e:
        raise ValueError(f"invalid joints.yaml: {e}") from e
    if not isinstance(cfg, dict):
        raise ValueError("invalid joints.yaml: document root must be a mapping")
    full_cfg = dict(cfg)
    full_cfg["expand"] = [""]
    full_cfg["no_expand"] = []
    model = _M.build_model(graph, config=full_cfg)

    stem = os.path.splitext(os.path.basename(urdf_rel))[0]
    urdf_dir = os.path.join(pkg_dir, *posixpath.dirname(urdf_rel).split("/"))
    os.makedirs(urdf_dir, exist_ok=True)
    kwargs = {}
    if cfg.get("density") is not None:
        kwargs["density"] = float(cfg.get("density"))
    kwargs["link_overrides"] = cfg.get("link_names") or {}
    kwargs["joint_overrides"] = cfg.get("joint_names") or {}
    fd, src_path = _tempfile.mkstemp(
        prefix=f".{stem}.", suffix=".expanded-preview-source.urdf",
        dir=urdf_dir)
    os.close(fd)
    try:
        write_urdf(model, src_path, emitted_names=source_names, **kwargs)
        with open(src_path, encoding="utf-8") as f:
            return f.read()
    finally:
        try:
            os.unlink(src_path)
        except FileNotFoundError:
            pass


def _collapsed_preview_mesh_report(urdf_text, plan, source_names=None):
    import xml.etree.ElementTree as _ET

    root = _ET.fromstring(urdf_text)
    link_elems = {ln.get("name"): ln for ln in root.findall("link")
                  if ln.get("name")}
    source_links = (source_names or {}).get("links") or {}
    report = []
    for row in plan.get("links") or []:
        if row.get("kind") != "collapsed_subassembly":
            continue
        members = list(row.get("member_links") or [])
        missing = [m for m in members
                   if (source_links.get(m) or m) not in link_elems]
        visual = 0
        collision = 0
        for member in members:
            elem = link_elems.get(source_links.get(member) or member)
            if elem is None:
                continue
            visual += len(elem.findall("visual"))
            collision += len(elem.findall("collision"))
        report.append({
            "link": row.get("link"),
            "source_subassembly": row.get("source_subassembly", ""),
            "members": len(members),
            "missing_links": missing[:20],
            "missing_count": len(missing),
            "visuals": visual,
            "collisions": collision,
        })
    return report


def _write_collapsed_preview_urdf(pkg_dir, urdf_rel, plan,
                                  graph=None, yml_txt=""):
    """Write a hidden dry-run collapsed URDF and return (abs_path, rel_path)."""
    stem = os.path.splitext(os.path.basename(urdf_rel))[0]
    out_rel = posixpath.join(posixpath.dirname(urdf_rel),
                             f".{stem}.collapsed-preview.urdf")
    in_path = os.path.join(pkg_dir, *urdf_rel.split("/"))
    out_path = os.path.join(pkg_dir, *out_rel.split("/"))
    driver_text = None
    if os.path.exists(in_path):
        with open(in_path, encoding="utf-8") as f:
            driver_text = f.read()
    source_names = {}
    if graph is not None:
        text = _expanded_preview_source_urdf_text(
            pkg_dir, urdf_rel, graph, yml_txt, source_names=source_names)
    else:
        text = driver_text
    if text is None:
        raise FileNotFoundError(in_path)
    out_text = _collapsed_preview_urdf_text(
        text, plan, robot_name=f"{stem}_collapsed_preview",
        driver_urdf_text=driver_text, source_names=source_names)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(out_text)
    os.replace(tmp, out_path)
    return out_path, out_rel, _collapsed_preview_mesh_report(
        text, plan, source_names=source_names)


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


def _yaml_key_re(key):
    """Regex for ``key`` as a mapping key spelled plain, single- or
    double-quoted, so an entry is found however it was written."""
    key = str(key)
    forms = (key, "'" + key.replace("'", "''") + "'",
             '"' + key.replace("\\", "\\\\").replace('"', '\\"') + '"')
    return "(?:" + "|".join(re.escape(f) for f in forms) + ")"


def _upsert_yaml_map(txt, mapkey, key, value):
    """Set ``mapkey: {key: value}`` (block style) in joints.yaml text, replacing
    any existing entry for ``key`` and creating the map if needed.  ``key`` is
    quoted when it needs it (a CAD name like ``Assembly #2-1``)."""
    line = f"  {_yaml_scalar(key)}: {value}"
    block = re.compile(r"(?m)^" + re.escape(mapkey) + r":\n((?:[ \t]+\S.*\n?)*)")
    m = block.search(txt)
    if m:
        body = re.sub(r"(?m)^[ \t]+" + _yaml_key_re(key) + r":.*\n?", "",
                      m.group(1))
        if body and not body.endswith("\n"):
            body += "\n"
        return txt[:m.start()] + f"{mapkey}:\n{body}{line}\n" + txt[m.end():]
    return f"{mapkey}:\n{line}\n" + txt


def _set_root_link_name(txt, value):
    """Set the top-level ``root_link_name:`` (the root link's display name)."""
    if re.search(r"(?m)^#?\s*root_link_name:", txt):
        return re.sub(r"(?m)^#?\s*root_link_name:.*$",
                      f"root_link_name: {value}", txt, count=1)
    return f"root_link_name: {value}\n" + txt


def _clear_root_link_name(txt):
    """Drop the active ``root_link_name:`` override so the root reverts to the
    build default (``base_link``).  Leaves any commented template line."""
    return re.sub(r"(?m)^root_link_name:.*$\n?", "", txt)


def _remove_yaml_map_entry(txt, mapkey, key):
    """Remove ``mapkey: {key: ...}`` from joints.yaml text (reverting that one
    name to its default); drop the whole block if it becomes empty."""
    block = re.compile(r"(?m)^" + re.escape(mapkey) + r":\n((?:[ \t]+\S.*\n?)*)")
    m = block.search(txt)
    if not m:
        return txt
    body = re.sub(r"(?m)^[ \t]+" + _yaml_key_re(key) + r":.*\n?", "",
                  m.group(1))
    if body.strip():
        return txt[:m.start()] + f"{mapkey}:\n{body}" + txt[m.end():]
    return txt[:m.start()] + txt[m.end():]


def _remove_yaml_block(txt, mapkey):
    """Remove an entire ``mapkey:`` block (reset every name under it)."""
    return re.sub(r"(?m)^" + re.escape(mapkey) + r":\n(?:[ \t]+\S.*\n?)*", "",
                  txt)


def _yaml_entry_span(lines, child):
    """``(start, end)`` line span of the LAST ``- parent:`` entry of a
    joints.yaml whose ``child:`` is ``child``, or None.  The entry ends at the
    next entry or at the first key indented no deeper than its ``-``."""
    starts = [i for i, ln in enumerate(lines)
              if re.match(r"^\s*-\s*parent:", ln)]
    cre = re.compile(r"^\s*child:\s*" + re.escape(child) + r"\s*(#.*)?$")
    for k in range(len(starts) - 1, -1, -1):
        s = starts[k]
        col = len(lines[s]) - len(lines[s].lstrip())
        end = starts[k + 1] if k + 1 < len(starts) else len(lines)
        for idx in range(s + 1, end):                 # stop at a dedented key
            ln = lines[idx]
            if ln.strip() == "":
                continue
            ind = len(ln) - len(ln.lstrip())
            if ind <= col and not ln.lstrip().startswith("-"):
                end = idx
                break
        if any(cre.match(x) for x in lines[s:end]):
            return s, end
    return None


def _negate_scalar(text):
    """``-x`` of a yaml number, by editing its text so flipping twice gives
    back exactly what was written (no reformatting, no lost digits).  Zero
    toggles to ``-0`` and back the same way, for the same reason; only an
    explicit leading ``+`` does not come back (``+2`` -> ``-2`` -> ``2``)."""
    t = text.strip()
    if t.startswith("-"):
        return t[1:]
    if t.startswith("+"):
        return "-" + t[1:]
    return "-" + t


def _flip_joint_in_yaml(txt, child, joint_names):
    """Toggle ``flip_axis`` on the joints.yaml entry whose child is ``child``
    and convert what that file stores in the joint's + sense, so the next
    build reproduces what :func:`_flip_axis_in_urdf` does to the served URDF:
    ``lower``/``upper`` swapped and negated, the joint's own ``mimic``
    multiplier / offset / poly negated, and the ``mimic`` of every joint that
    follows it re-signed (multiplier negated; ``poly`` coefficient of x^k
    times (-1)^k).  ``joint_names`` are the names a follower may use for this
    joint.  Self-inverse.  Returns ``(new_txt, applied)``; raises ValueError
    on a ``mimic`` written in flow style, which this line-based edit cannot
    convert."""
    import yaml as _yaml
    lines = txt.split("\n")
    span = _yaml_entry_span(lines, child)
    if span is None:
        return txt, False
    cfg = _yaml.safe_load(txt) or {}
    num = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"

    def edit_mimic(s, end, follower_of_flipped):
        """Re-sign the mimic block inside lines[s:end] in place."""
        mi = next((i for i in range(s, end)
                   if re.match(r"^\s*mimic:", lines[i])), None)
        if mi is None:
            return
        if not re.match(r"^\s*mimic:\s*(#.*)?$", lines[mi]):
            raise ValueError(f"mimic of '{child}' is in flow style; write it "
                             f"as a block to flip this joint")
        mind = len(lines[mi]) - len(lines[mi].lstrip())
        for i in range(mi + 1, end):
            ln = lines[i]
            if ln.strip() and len(ln) - len(ln.lstrip()) <= mind:
                break
            m = re.match(r"^(\s*)(multiplier|offset):(\s*)" + num + r"(.*)$",
                         ln)
            if m and (m.group(2) == "multiplier" or not follower_of_flipped):
                lines[i] = (f"{m.group(1)}{m.group(2)}:{m.group(3)}"
                            f"{_negate_scalar(m.group(4))}{m.group(5)}")
                continue
            m = re.match(r"^(\s*poly:\s*\[)([^\]]*)(\].*)$", ln)
            if m:
                n = len(re.findall(num, m.group(2)))
                k = iter(range(n))

                def resign(tok):
                    # highest power first (numpy.polyval order): x^k is at
                    # index n-1-k; a flipped driver re-signs the odd powers
                    i_c = next(k)
                    odd = (n - 1 - i_c) % 2
                    return (_negate_scalar(tok.group(0))
                            if (not follower_of_flipped) or odd
                            else tok.group(0))
                lines[i] = m.group(1) + re.sub(num, resign, m.group(2)) \
                    + m.group(3)

    s, end = span
    # lower/upper: values swapped and negated (keys stay in place)
    rows = {m.group(2): (i, m) for i in range(s, end)
            for m in [re.match(r"^(\s*)(lower|upper):(\s*)" + num + r"(.*)$",
                               lines[i])] if m}
    if "lower" in rows and "upper" in rows:
        (li, lm), (ui, um) = rows["lower"], rows["upper"]
        lines[li] = (f"{lm.group(1)}lower:{lm.group(3)}"
                     f"{_negate_scalar(um.group(4))}{lm.group(5)}")
        lines[ui] = (f"{um.group(1)}upper:{um.group(3)}"
                     f"{_negate_scalar(lm.group(4))}{um.group(5)}")
    else:
        for key, (i, m) in rows.items():
            other = "upper" if key == "lower" else "lower"
            lines[i] = (f"{m.group(1)}{other}:{m.group(3)}"
                        f"{_negate_scalar(m.group(4))}{m.group(5)}")
    edit_mimic(s, end, follower_of_flipped=False)
    # flip_axis: drop it when present, else add it as the entry's last key
    fi = next((i for i in range(s, end)
               if re.match(r"^\s*flip_axis:", lines[i])), None)
    if fi is not None:
        del lines[fi]
    else:
        ci = next(i for i in range(s, end)
                  if re.match(r"^\s*child:", lines[i]))
        ind = lines[ci][:len(lines[ci]) - len(lines[ci].lstrip())]
        last = max(i for i in range(s, end) if lines[i].strip())
        lines.insert(last + 1, f"{ind}flip_axis: true")
    # followers of this joint
    names = {n for n in joint_names if n}
    for entry in cfg.get("joints") or []:
        mm = entry.get("mimic") if isinstance(entry, dict) else None
        if (isinstance(mm, dict) and mm.get("joint") in names
                and str(entry.get("child")) != child):
            fspan = _yaml_entry_span(lines, str(entry.get("child")))
            if fspan is not None:
                edit_mimic(*fspan, follower_of_flipped=True)
    return "\n".join(lines), True


def _flip_in_package_yaml(yml_txt, urdf_txt, joint_name):
    """joints.yaml text with the movable joint ``joint_name`` of the served
    URDF flipped (see :func:`_flip_joint_in_yaml`); unchanged for a fixed
    joint or one the URDF does not have.  Raises ValueError for a movable
    joint that has no entry to record the flip in."""
    m = re.search(r'<joint\b[^>]*\bname="' + re.escape(joint_name)
                  + r'"[^>]*>(.*?)</joint>', urdf_txt, re.DOTALL)
    if not m:
        return yml_txt
    head = m.group(0)[:m.group(0).index(">") + 1]
    tm = re.search(r'\btype="([^"]*)"', head)
    cm = re.search(r'<child\b[^>]*\blink="([^"]*)"', m.group(1))
    if not cm or not tm or tm.group(1) not in ("revolute", "continuous",
                                                "prismatic"):
        return yml_txt
    child = _link_names_inverse(yml_txt).get(cm.group(1), cm.group(1))
    key = _names_inverse(yml_txt, "joint_names").get(joint_name, joint_name)
    new_txt, applied = _flip_joint_in_yaml(yml_txt, child, {joint_name, key})
    if not applied:
        # flipping only the URDF would be undone by the next rebuild
        raise ValueError(f"'{joint_name}' has no joints.yaml entry (child "
                         f"'{child}'), so its flip could not be saved")
    return new_txt


def _set_mimic_yaml(txt, child, master, multiplier, offset, clear, poly=None):
    """Add / replace / remove the ``mimic:`` block of the joints.yaml entry whose
    ``child:`` is the component ``child``.  ``master`` is the driver joint's URDF
    name (stored verbatim -- urdf_writer's name remap is the identity on an
    already-emitted name).  Returns ``(new_txt, applied)``.

    Line-based on purpose: it tolerates a mimic block placed anywhere inside the
    entry and any sibling keys (lower/upper/axis...), and preserves the file's
    reference comments -- unlike a YAML round-trip."""
    lines = txt.split("\n")
    span = _yaml_entry_span(lines, child)
    if span is not None:
        s, end = span
        entry = lines[s:end]
        type_i = next((i for i, x in enumerate(entry)
                       if re.match(r"^\s*type:", x)), None)
        key_ind = (entry[type_i][:len(entry[type_i])
                                 - len(entry[type_i].lstrip())]
                   if type_i is not None else "    ")
        # drop any existing mimic: block (mimic line + deeper-indented children)
        cleaned, i2 = [], 0
        while i2 < len(entry):
            x = entry[i2]
            if re.match(r"^\s*mimic:\s*(#.*)?$", x):
                mind = len(x) - len(x.lstrip())
                i2 += 1
                while i2 < len(entry):
                    y = entry[i2]
                    yind = len(y) - len(y.lstrip())
                    if y.strip() == "" or yind > mind:
                        i2 += 1
                    else:
                        break
                continue
            cleaned.append(x)
            i2 += 1
        if not clear and master:
            block = [f"{key_ind}mimic:",
                     f"{key_ind}  joint: {master}",
                     f"{key_ind}  multiplier: {float(multiplier):g}",
                     f"{key_ind}  offset: {float(offset):g}"]
            if poly:
                pj = ", ".join(repr(float(x)) for x in poly)
                block.append(f"{key_ind}  poly: [{pj}]")
            ti = next((i for i, x in enumerate(cleaned)
                       if re.match(r"^\s*type:", x)), len(cleaned) - 1)
            cleaned = cleaned[:ti + 1] + block + cleaned[ti + 1:]
        lines[s:end] = cleaned
        return "\n".join(lines), True
    return txt, False


def _yaml_scalar(s):
    """Render ``s`` as a yaml plain scalar, single-quoting it when it carries
    characters (spaces, ``:`` ...) that would otherwise break a plain scalar."""
    s = str(s)
    if s and re.match(r"^[A-Za-z0-9_./-]+$", s):
        return s
    return "'" + s.replace("'", "''") + "'"


def _append_yaml_list_item(txt, listkey, item_lines):
    """Append a block-style list item under ``listkey:`` in joints.yaml text,
    creating the list when absent.  ``item_lines`` are this item's
    ``key: value`` strings -- the first becomes ``- key: value``, the rest are
    indented continuation lines."""
    body = "  - " + "\n    ".join(item_lines) + "\n"
    block = re.compile(r"(?m)^" + re.escape(listkey) + r":\n((?:[ \t]+\S.*\n?)*)")
    m = block.search(txt)
    if m:
        existing = m.group(1)
        if existing and not existing.endswith("\n"):
            existing += "\n"
        return txt[:m.start()] + f"{listkey}:\n{existing}{body}" + txt[m.end():]
    if txt and not txt.endswith("\n"):
        txt += "\n"
    return txt + f"{listkey}:\n{body}"


def _remove_yaml_list_item(txt, listkey, idx):
    """Remove the ``idx``-th (0-based) item from a block-style ``listkey:``
    list; drop the whole block if it becomes empty."""
    block = re.compile(r"(?m)^" + re.escape(listkey) + r":\n((?:[ \t]+\S.*\n?)*)")
    m = block.search(txt)
    if not m:
        return txt
    items = [p for p in re.split(r"(?m)^(?=[ \t]*-\s)", m.group(1)) if p.strip()]
    if idx < 0 or idx >= len(items):
        return txt
    del items[idx]
    if items:
        return txt[:m.start()] + f"{listkey}:\n{''.join(items)}" + txt[m.end():]
    return txt[:m.start()] + txt[m.end():]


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


def _rename_in_urdf(pkg_dir, urdf_rel, kind, old, new):
    """Apply a cosmetic link/joint rename DIRECTLY in the served URDF -- rewrite
    just the name and its references, no full rebuild.

    A rename is purely a display change: the kinematics, meshes and inertias are
    untouched, so re-running the whole build (which recomputes every link's
    convex-hull inertia) just to change a string is slow.  joints.yaml already
    carries the rename overlay, so a later full build reproduces the same names;
    this only makes the IMMEDIATE update instant.  Targets the exact ``name="..."``
    / ``link="..."`` attributes (quote-delimited) so it never hits a substring."""
    import re
    path = os.path.join(pkg_dir, urdf_rel)
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    o = re.escape(old)
    if kind == "link":
        pats = [rf'(<link\s+name="){o}(")',
                rf'(<(?:parent|child)\s+link="){o}(")']
    else:
        pats = [rf'(<joint\s+name="){o}(")',
                rf'(<mimic\s+joint="){o}(")']
    n = 0
    for pat in pats:
        txt, k = re.subn(pat, lambda m: m.group(1) + new + m.group(2), txt)
        n += k
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    return n


def _fmt_num(v):
    """Compact URDF numeric attribute -- no ``-0.0``, trims trailing zeros."""
    from sw2robot.exporter.geometry import fmt_urdf_num

    return fmt_urdf_num(v)


def _flip_axis_in_urdf(pkg_dir, urdf_rel, joint_name):
    """Reverse one joint's rotation/translation SENSE directly in the served
    URDF: negate its ``<axis xyz>``, swap+negate ``<limit lower/upper>`` (the
    physical range is preserved -- only the command sign flips), and negate any
    ``<mimic multiplier/offset>``.  The joint ORIGIN is untouched so the frame
    does not move.  Self-inverse (flip twice = original).  Returns the number of
    axes flipped (0 when the joint has none -- e.g. fixed)."""
    import re
    path = os.path.join(pkg_dir, urdf_rel)
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    jpat = re.compile(
        r'(<joint\b[^>]*\bname="' + re.escape(joint_name)
        + r'"[^>]*>)(.*?)(</joint>)', re.DOTALL)
    m = jpat.search(txt)
    if not m:
        return 0
    head, body, tail = m.group(1), m.group(2), m.group(3)

    def neg_vec(s):
        out = []
        for tok in s.split():
            try:
                out.append(_fmt_num(-float(tok)))
            except ValueError:
                return s
        return " ".join(out)

    axm = re.search(r'<axis\b[^>]*\bxyz="([^"]*)"', body)
    if axm is None:
        return 0                                  # no axis -> nothing to flip
    try:
        if not any(float(x) for x in axm.group(1).split()):
            return 0                              # zero axis (fixed) -> skip
    except ValueError:
        return 0
    body, na = re.subn(
        r'(<axis\b[^>]*\bxyz=")([^"]*)(")',
        lambda mm: mm.group(1) + neg_vec(mm.group(2)) + mm.group(3), body)

    def lim_repl(mm):                             # lower' = -upper, upper' = -lower
        seg = mm.group(0)
        lo = re.search(r'\blower="([^"]*)"', seg)
        hi = re.search(r'\bupper="([^"]*)"', seg)
        if lo and hi:
            lov, hiv = float(lo.group(1)), float(hi.group(1))
            seg = re.sub(r'\blower="[^"]*"', f'lower="{_fmt_num(-hiv)}"', seg)
            seg = re.sub(r'\bupper="[^"]*"', f'upper="{_fmt_num(-lov)}"', seg)
        elif lo:
            seg = re.sub(r'\blower="[^"]*"',
                         f'lower="{_fmt_num(-float(lo.group(1)))}"', seg)
        elif hi:
            seg = re.sub(r'\bupper="[^"]*"',
                         f'upper="{_fmt_num(-float(hi.group(1)))}"', seg)
        return seg
    body = re.sub(r'<limit\b[^>]*?>', lim_repl, body)

    def mim_repl(mm):                             # follower stays in phase: negate both
        # this joint is itself a FOLLOWER (q_f' = -q_f for its reversed axis):
        # q_f = M*q_d + off  ->  q_f' = (-M)*q_d + (-off), so negate both
        seg = mm.group(0)
        for attr in ("multiplier", "offset"):
            a = re.search(rf'\b{attr}="([^"]*)"', seg)
            if a:
                seg = re.sub(rf'\b{attr}="[^"]*"',
                             f'{attr}="{_fmt_num(-float(a.group(1)))}"', seg)
        return seg
    body = re.sub(r'<mimic\b[^>]*?>', mim_repl, body)

    full = txt[:m.start()] + head + body + tail + txt[m.end():]

    # this joint may also be the DRIVER that OTHER joints mimic -- their
    # <mimic joint="this"> tags live in THEIR blocks, not here, so flipping this
    # joint's axis must negate each follower's multiplier (offset unchanged):
    # q_f = M*q_d + off, and after q_d -> -q_d', q_f = (-M)*q_d' + off.
    def drv_repl(mm):
        seg = mm.group(0)
        a = re.search(r'\bmultiplier="([^"]*)"', seg)
        if a:
            seg = re.sub(r'\bmultiplier="[^"]*"',
                         f'multiplier="{_fmt_num(-float(a.group(1)))}"', seg)
        return seg
    full = re.sub(
        r'<mimic\b[^>]*\bjoint="' + re.escape(joint_name) + r'"[^>]*>',
        drv_repl, full)

    with open(path, "w", encoding="utf-8") as f:
        f.write(full)
    return na


def _set_attr_in_tag(seg, attr, val):
    """Set/replace one attribute in a single (self-closing) tag string."""
    import re
    if re.search(rf'\b{attr}="', seg):
        return re.sub(rf'\b{attr}="[^"]*"', f'{attr}="{val}"', seg)
    return re.sub(r'\s*/?>\s*$', f' {attr}="{val}"/>', seg, count=1)


def _edit_joint_block(pkg_dir, urdf_rel, child, edit):
    """Find the ``<joint>`` whose child link is ``child`` in the served URDF and
    rewrite its (head, body) via ``edit(head, body) -> (head, body)`` IN PLACE --
    the same instant, build-skipping pattern as :func:`_flip_axis_in_urdf` /
    :func:`_rename_in_urdf`, but matched by child link (what the limits/mimic UI
    sends).  Comments + formatting are preserved (regex, not an XML round-trip).
    Returns True if a joint was edited."""
    import re
    parsed = _parse_urdf(pkg_dir, urdf_rel)
    if not parsed:
        return False
    jname = next((j["name"] for j in parsed["joints"]
                  if j["child_link"] == child), None)
    if jname is None:
        return False
    path = os.path.join(pkg_dir, urdf_rel)
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    jpat = re.compile(
        r'(<joint\b[^>]*\bname="' + re.escape(jname) + r'"[^>]*>)(.*?)(</joint>)',
        re.DOTALL)
    m = jpat.search(txt)
    if not m:
        return False
    head, body = edit(m.group(1), m.group(2))
    if head is None:
        return False                     # edit declined (e.g. wrong joint type)
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt[:m.start()] + head + body + m.group(3) + txt[m.end():])
    return True


def _append_into_body(body, line):
    """Insert ``line`` (an indented element + newline) just before the body's
    trailing indentation (the run before ``</joint>``)."""
    import re
    cut = re.search(r'[ \t]*$', body).start()
    return body[:cut] + line + body[cut:]


def _body_indent(body):
    import re
    m = re.search(r'\n([ \t]+)<', body)
    return m.group(1) if m else "    "


def _set_limit_in_urdf(pkg_dir, urdf_rel, child, lower, upper, continuous):
    """Set a joint's ``<limit>`` (or make it continuous) directly in the served
    URDF, found by child link.  Skips the inertia-recomputing build (joints.yaml
    still persists the value).  Returns True if applied."""
    import re

    def edit(head, body):
        if continuous:
            head = re.sub(r'(\btype=")[^"]*(")', r'\1continuous\2', head)
            # continuous carries no lower/upper -- drop them, keep effort/velocity
            body = re.sub(
                r'<limit\b[^>]*?>',
                lambda mm: re.sub(r'\s*\b(?:lower|upper)="[^"]*"', '', mm.group(0)),
                body)
            return head, body
        tm = re.search(r'\btype="([^"]*)"', head)
        if tm and tm.group(1) not in ("revolute", "prismatic"):
            return None, None            # a limit only applies to revolute/prismatic
        lo, hi = _fmt_num(lower), _fmt_num(upper)
        lm = re.search(r'<limit\b[^>]*?>', body)
        if lm:
            seg = _set_attr_in_tag(lm.group(0), "lower", lo)
            seg = _set_attr_in_tag(seg, "upper", hi)
            body = body[:lm.start()] + seg + body[lm.end():]
        else:
            pad = _body_indent(body)
            body = _append_into_body(
                body, f'{pad}<limit lower="{lo}" upper="{hi}" '
                      f'effort="10" velocity="3.14"/>\n')
        return head, body

    return _edit_joint_block(pkg_dir, urdf_rel, child, edit)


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


def _set_physics_in_urdf(pkg_dir, urdf_rel, child, phys):
    """Bake effort/velocity + ``<dynamics>``/``<safety_controller>``/
    ``<calibration>`` into the served URDF joint (matched by child), rebuilding
    each element from ``phys`` so a cleared field drops it.  Build-skipping;
    joints.yaml still persists the values.  Returns True if the joint was found."""
    import re

    def edit(head, body):
        eff, vel = phys.get("effort"), phys.get("velocity")
        lm = re.search(r'<limit\b[^>]*?>', body)
        if lm is not None and (eff is not None or vel is not None):
            seg = lm.group(0)
            if eff is not None:
                seg = _set_attr_in_tag(seg, "effort", _fmt_num(float(eff)))
            if vel is not None:
                seg = _set_attr_in_tag(seg, "velocity", _fmt_num(float(vel)))
            body = body[:lm.start()] + seg + body[lm.end():]
        for tag, pairs in _PHYS_ELEMS:
            body = re.sub(rf'[ \t]*<{tag}\b[^>]*?>[ \t]*\n?', '', body)  # drop old
            attrs = [(a, _fmt_num(float(phys[k]))) for a, k in pairs
                     if phys.get(k) is not None]
            if attrs:
                pad = _body_indent(body)
                rendered = " ".join(f'{a}="{v}"' for a, v in attrs)
                body = _append_into_body(body, f'{pad}<{tag} {rendered}/>\n')
        return head, body

    return _edit_joint_block(pkg_dir, urdf_rel, child, edit)


def _phys_yaml_lines(phys, indent):
    """joints.yaml lines (at ``indent``) for the physics carried in ``phys``."""
    out = []
    if phys.get("effort") is not None:
        out.append(f"{indent}effort:   {float(phys['effort']):g}")
    if phys.get("velocity") is not None:
        out.append(f"{indent}velocity: {float(phys['velocity']):g}")
    for tag, pairs in _PHYS_ELEMS:
        parts = [f"{a}: {float(phys[k]):g}" for a, k in pairs
                 if phys.get(k) is not None]
        if parts:
            out.append(f"{indent}{tag}: {{{', '.join(parts)}}}")
    return out


def _set_joint_physics_yaml(txt, child, phys):
    """Replace the physics lines of the joint whose ``child`` matches, preserving
    the block's other lines / comments.  Returns (text, n_changed).  Operates
    line-by-line: joints.yaml physics are single-line leaves (effort/velocity) or
    flow-mapping (dynamics/safety_controller/calibration), never nested."""
    import re
    lines = txt.split("\n")
    starts = [i for i, l in enumerate(lines)
              if re.match(r'\s*-\s*parent:', l)]
    if not starts:
        return txt, 0
    phys_key = re.compile(
        r'\s*(effort|velocity|dynamics|safety_controller|calibration)\s*:')
    for bi, s in enumerate(starts):
        # block = [s, e): up to the next joint entry, or the first line that
        # leaves the list (a top-level comment / unindented content) / EOF
        e = starts[bi + 1] if bi + 1 < len(starts) else len(lines)
        for k in range(s + 1, e):
            lk = lines[k]
            if lk.strip() and not lk.startswith(" ") and not lk.startswith("\t"):
                e = k
                break
            if re.match(r'\s*#', lk) and not lk.startswith(("    ", "\t")):
                e = k
                break
        block = lines[s:e]
        cm = next((re.match(r'(\s*)child:\s*(\S+)', bl) for bl in block
                   if re.match(r'\s*child:\s*\S+', bl)), None)
        if not cm or cm.group(2) != child:
            continue
        indent = cm.group(1)                 # child:/type: sit at this indent
        kept = [bl for bl in block if not phys_key.match(bl)]
        # drop trailing blank lines inside the block, re-add after physics
        tail = []
        while kept and not kept[-1].strip():
            tail.insert(0, kept.pop())
        new_block = kept + _phys_yaml_lines(phys, indent) + tail
        lines[s:e] = new_block
        return "\n".join(lines), 1
    return txt, 0


def _set_mimic_in_urdf(pkg_dir, urdf_rel, child, master, multiplier, offset, clear):
    """Add / replace / remove a joint's ``<mimic>`` directly in the served URDF,
    found by child link (build-skipping; joints.yaml still persists it).  Returns
    True if the joint was found."""
    import re

    def edit(head, body):
        body = re.sub(r'[ \t]*<mimic\b[^>]*?>[ \t]*\n?', '', body)  # drop existing
        if not clear and master:
            pad = _body_indent(body)
            body = _append_into_body(
                body, f'{pad}<mimic joint="{master}" '
                      f'multiplier="{_fmt_num(multiplier)}" '
                      f'offset="{_fmt_num(offset)}"/>\n')
        return head, body

    return _edit_joint_block(pkg_dir, urdf_rel, child, edit)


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


# one extraction job at a time (SolidWorks is a singleton resource anyway)
_job = {"running": False, "log": [], "error": None, "package": None,
        "cancel": False, "cancelled": False}
_job_lock = threading.Lock()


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
_coll = {"key": None, "ctx": None, "building": False, "error": None}


def _build_collision(urdf_path, key, pkg_dir=None):
    try:
        import numpy as np
        from skrobot.models.urdf import RobotModelFromURDF

        from . import autoinit
        # skrobot (>=0.3.16) resolves package:// meshes itself (ament/rospkg +
        # the sourced ROS env), so the URDF loads directly -- no pre-resolved
        # temp copy needed.
        robot = RobotModelFromURDF(urdf_file=urdf_path)
        meshes = autoinit.link_meshes(robot)
        # prefer the CoACD convex parts (generated via the export panel) when
        # present: accurate AND convex-fast, so no exact-mesh confirm is needed.
        # Otherwise fall back to hull broadphase + exact-mesh verification, which
        # matches the exact-mesh limit sweep (fat hulls alone light up red before
        # the joint reaches its limit).
        parts = {}
        if pkg_dir:
            preview = os.path.join(pkg_dir, "meshes", ".coacd_cache", "preview")
            parts = autoinit.load_collision_parts(preview, list(meshes))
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
        with _coll_lock:
            if _coll["key"] == key:      # not re-targeted meanwhile
                _coll.update(ctx={"sc": sc, "joints": joints},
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


def _reset_coll_preview_job():
    with _coll_preview_lock:
        _coll_preview_job.update(running=False, done=0, total=0, current=None,
                          inflight=[], parts={}, error=None, quality=None,
                          mode=None, cancel=False, cancelled=False)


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


def _set_joint_limit(txt, child, lower, upper, continuous):
    """Edit one joint block in joints.yaml (matched by CHILD), preserving the
    inline ``# mates: ...`` comment.  continuous → set type + drop limits;
    else keep the type and write/replace lower/upper.  Returns (text, n)."""
    import re
    pat = re.compile(
        r"(- parent:\s*\S+\n)(\s*)child:(\s*)" + re.escape(child) +
        r"\s*\n(\s*)type:(\s*)(\S+)([^\n]*)\n"
        r"((?:[ \t]*(?:lower|upper):[^\n]*\n)*)")

    def repl(m):
        parent_l, ci, cs, ti, ts, typ, comment, _existing = m.groups()
        if continuous:
            return (f"{parent_l}{ci}child:{cs}{child}\n"
                    f"{ti}type:{ts}continuous{comment}\n")
        return (f"{parent_l}{ci}child:{cs}{child}\n"
                f"{ti}type:{ts}{typ}{comment}\n"
                f"{ti}lower: {lower:.5f}\n{ti}upper: {upper:.5f}\n")

    return pat.subn(repl, txt)


class _Handler(http.server.BaseHTTPRequestHandler):
    pkg_dir = None      # current package; set by serve()/api_open
    urdf_rel = None
    robot_name = None
    root_dir = None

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
        src, cfg = _graph_origin(cls.pkg_dir)   # one graph.json read, not two
        return {"name": cls.robot_name, "urdf": "/pkg/" + cls.urdf_rel,
                "mode": "cad" if _cad_mode(cls.pkg_dir) else "urdf",
                # what a re-extract would re-open, and on which configuration.
                # A null source disables the clear-mesh-cache control -- there
                # would be nothing to rebuild the meshes from.
                "source_assembly": src,
                "configuration": cfg,
                "sw2urdf": _sw2urdf_status(cls.pkg_dir, cls.urdf_rel)}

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
            if path == "/api/root_pose":
                cls = type(self)
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                txt = open(yml, encoding="utf-8").read() \
                    if os.path.exists(yml) else ""
                rpy, xyz, z0 = _read_root_pose(txt)
                xyz = [xyz[0], xyz[1], xyz[2] + z0]
                m = re.search(r"(?m)^base:\s*(\S+)", txt)
                return self._send_json({"rpy": rpy, "xyz": xyz,
                                        "base": m.group(1) if m else None})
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
                overrides = {}
                mass_overrides = {}
                if yml_txt:
                    m = re.search(r"(?m)^densities:\n((?:[ \t]+\S+:.*\n)*)",
                                  yml_txt)
                    if m:
                        for ln in m.group(1).splitlines():
                            k, _, v = ln.strip().partition(":")
                            try:
                                overrides[k] = float(v)
                            except ValueError:
                                pass
                    m = re.search(r"(?m)^masses:\n((?:[ \t]+\S+:.*\n)*)", yml_txt)
                    if m:
                        for ln in m.group(1).splitlines():
                            k, _, v = ln.strip().partition(":")
                            try:
                                mass_overrides[k] = float(v)
                            except ValueError:
                                pass
                reviewed = set()
                jreviewed = set()
                if yml_txt:
                    _, reviewed_list = _set_yaml_list_block(
                        yml_txt, "mass_reviewed")
                    reviewed = set(reviewed_list)
                    _, jr = _set_yaml_list_block(yml_txt, "joint_reviewed")
                    jreviewed = set(jr)
                # why each joint came out as it did + whether it is one of the
                # guesses the user should check (see _JOINT_ATTENTION).  Prefer
                # the URDF copy: the yaml one freezes once a package has a
                # config, and the editor always rebuilds with one.
                jnotes = dict(_joint_notes(yml_txt))
                jnotes.update(_joint_notes_from_urdf(cls.pkg_dir, cls.urdf_rel))
                colors = _read_colors(cls.pkg_dir, cls.urdf_rel)
                # the actual per-link mass in the built URDF (after density /
                # target-mass resolution) + which links still need review
                urdf_masses = _urdf_link_masses(cls.pkg_dir, cls.urdf_rel)
                mesh_bytes, mesh_missing = _urdf_link_mesh_bytes(
                    cls.pkg_dir, cls.urdf_rel)
                joint_types = _urdf_child_joint_types(cls.pkg_dir, cls.urdf_rel)
                default_links = _default_mass_links(cls.pkg_dir, cls.urdf_rel)
                # Key by the FINAL display link name (what the viewer/URDF uses),
                # and cover EVERY built link -- composed sub-assembly children and
                # renamed links included -- so the mass editor lists them all, not
                # just top-level graph components.  Resolve each display name back
                # through the rename map to its graph component for material etc.
                inv = _link_names_inverse(yml_txt)     # display name -> component key
                # links exported as a bare frame (no shape, no weight)
                frame_only = _read_frame_only(cls.pkg_dir, cls.urdf_rel)
                mirror_sources = _link_mirror_sources(cls.pkg_dir, cls.urdf_rel)
                by_ln = {c.link_name: c for c in gs.components}
                by_nm = {c.name: c for c in gs.components}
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
                    links[dl] = {
                        "material": c.material if c else None,
                        "density": c.density if c else None,
                        "name": c.name if c else None,
                        "override": overrides.get(c.link_name) if c else None,
                        "color": colors.get(c.link_name) if c else colors.get(dl),
                        "sw_mass": c.sw_mass if c else None,
                        "current_mass": cur,
                        "mass": mass_overrides.get(c.link_name) if c else None,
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
                        "reviewed": bool(c and (c.link_name in reviewed
                                                or c.name in reviewed)),
                        "parent_joint": joint_types.get(dl),
                        # the per-link "export this part's shape/weight" switch
                        # (off = a bare coordinate frame in the URDF)
                        "frame_only": bool(
                            key in frame_only
                            or (c and (c.link_name in frame_only
                                       or c.name in frame_only))),
                        # keyed by the COMPONENT name joints.yaml uses, so a
                        # renamed link keeps its note and its acknowledgement
                        "joint_note": (jnotes.get(key) or {}).get("note"),
                        "joint_attention": (
                            None if key in jreviewed
                            else (jnotes.get(key) or {}).get("attention")),
                        "joint_reviewed": key in jreviewed}
                excluded = []
                if yml_txt:
                    m = re.search(r"(?m)^exclude:\n((?:- .*\n)*)", yml_txt)
                    if m:
                        excluded = [ln[2:].strip()
                                    for ln in m.group(1).splitlines()]
                # raw colour overrides keyed by URDF/viewer link name (composed
                # sub-links like 'linkB_1__part_1' are NOT in `links`, which is
                # built per top-level component, so the viewer keys colours off
                # this map directly instead of compMeta)
                # mass-only links (final URDF link names, so they match the
                # viewer's link names directly) from the build sidecar
                from sw2robot.exporter.ros_export import _read_mass_only
                return self._send_json({"links": links,
                                        "excluded": excluded,
                                        "colors": colors,
                                        "default_mass_links": sorted(default_links),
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
                                            cls.pkg_dir, cls.urdf_rel)})
            if path == "/api/subassemblies":
                cls = type(self)
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json({"subassemblies": [],
                                            "expand": [], "no_expand": [],
                                            "mode": "urdf"})
                from sw2robot.exporter.state import GraphState
                gs = GraphState.load(os.path.join(cls.pkg_dir, "graph.json"))
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                txt = open(yml, encoding="utf-8").read() \
                    if os.path.exists(yml) else ""
                payload = _subassemblies_payload(gs, txt)
                payload["mode"] = "cad"
                return self._send_json(payload)
            if path == "/api/canonical_tree":
                cls = type(self)
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "canonical tree needs the CAD graph.json"},
                        400)
                from sw2robot.exporter.state import GraphState
                gs = GraphState.load(os.path.join(cls.pkg_dir, "graph.json"))
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                txt = open(yml, encoding="utf-8").read() \
                    if os.path.exists(yml) else ""
                payload = _canonical_tree_payload(gs, txt)
                payload["mode"] = "cad"
                return self._send_json(payload)
            if path == "/api/collapse_preview":
                cls = type(self)
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "collapse preview needs the CAD graph.json"},
                        400)
                from sw2robot.exporter.state import GraphState
                gs = GraphState.load(os.path.join(cls.pkg_dir, "graph.json"))
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                txt = open(yml, encoding="utf-8").read() \
                    if os.path.exists(yml) else ""
                payload = _collapse_preview_payload_cached(
                    cls.pkg_dir, gs, yml, txt, cls.urdf_rel)
                payload["mode"] = "cad"
                return self._send_json(payload)
            if path == "/api/collapsed_preview_urdf":
                cls = type(self)
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "collapsed preview URDF needs the CAD "
                                  "graph.json"},
                        400)
                from sw2robot.exporter.state import GraphState
                gs = GraphState.load(os.path.join(cls.pkg_dir, "graph.json"))
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                txt = open(yml, encoding="utf-8").read() \
                    if os.path.exists(yml) else ""
                preview = _collapse_preview_payload_cached(
                    cls.pkg_dir, gs, yml, txt, cls.urdf_rel)
                plan = preview.get("collapse_plan") or {}
                if not plan.get("ready_for_urdf"):
                    return self._send_json({
                        "error": "collapse plan has unresolved validation "
                                 "issues",
                        "validation": preview.get("validation"),
                        "collapse_plan": plan,
                    }, 400)
                try:
                    out_path, out_rel, mesh_report = \
                        _write_collapsed_preview_urdf(
                            cls.pkg_dir, cls.urdf_rel, plan,
                            graph=gs, yml_txt=txt)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                except Exception as e:
                    return self._send_json({"error": repr(e)}, 500)
                return self._send_json({
                    "ok": True,
                    "preview_only": True,
                    "rebuilt": False,
                    "path": out_path,
                    "urdf": "/pkg/" + out_rel,
                    "collapse_plan": plan,
                    "mesh_report": mesh_report,
                    "preview_counts": preview.get("preview_counts"),
                })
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
                # URDF-input mode: collide against the live overlay (type/axis
                # edits included), not the pristine on-disk base
                urdf_path, _ = _um_live_urdf(cls.pkg_dir, cls.urdf_rel)
                key = (urdf_path, os.path.getmtime(urdf_path))
                with _coll_lock:
                    if _coll["key"] != key or (
                            _coll["ctx"] is None and not _coll["building"]
                            and not _coll["error"]):
                        _coll.update(key=key, ctx=None, building=True,
                                     error=None)
                        threading.Thread(target=_build_collision,
                                         args=(urdf_path, key, cls.pkg_dir),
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
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                cls.pkg_dir, cls.urdf_rel = pkg, rel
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
                gate = _export_gate(cls, query)
                if gate:
                    return self._send_json(gate[0], gate[1])
                try:
                    colors = (_read_colors(cls.pkg_dir, cls.urdf_rel)
                              if _cad_mode(cls.pkg_dir)
                              else _um_colors(_um["state"]))
                    with _um_materialized(cls.pkg_dir, cls.urdf_rel):
                        pkg, data = _export_target(cls.pkg_dir, cls.robot_name,
                                                   colors, params)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                fname = _export_fname(cls.robot_name, pkg, params)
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
                        args=(cls.pkg_dir, cls.robot_name, cls.urdf_rel,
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
                with _export_lock:
                    data, fname = _export_out["data"], _export_out["fname"]
                if data is None:
                    return self._send_json(
                        {"error": "no finished export to download"}, 404)
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition",
                                 f'attachment; filename="{fname}"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                with _export_lock:               # single-shot: free the bytes
                    _export_out.update(data=None, fname=None)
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

                def _maybe_merge(txt):
                    if not merged:
                        return txt
                    import xml.etree.ElementTree as _ET

                    from skrobot.urdf import merge_fixed_links

                    from sw2robot.exporter.ros_export import _read_mass_only
                    # fold the mass-only links too, so the "merge fixed" preview
                    # matches what the export produces (build_ros_description folds
                    # them via the same sidecar).  In URDF mode there is no sidecar
                    # -> empty set -> a no-op (build_urdf already folded them above).
                    root = _ET.fromstring(txt)
                    merge_fixed_links(
                        root, force_merge=_read_mass_only(cls.pkg_dir))
                    return _ET.tostring(root, encoding="unicode")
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
            return self.send_error(404)
        except BrokenPipeError:
            pass
        except Exception as e:           # surface failures to the client
            print(f"[sw2robot.web] {self.path}: {e!r}")
            try:
                self.send_error(500, str(e))
            except Exception:
                pass

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        try:
            if parsed.path == "/api/collision":
                _t0 = time.time()
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                angles = body.get("angles") or {}
                _t1 = time.time()
                with _coll_lock:
                    ctx = _coll["ctx"]
                    if ctx is None:
                        return self._send_json({"ready": False})
                    for name, j in ctx["joints"].items():
                        try:
                            j.joint_angle(float(angles.get(name, 0.0)))
                        except Exception:
                            pass
                    pairs = sorted(tuple(sorted(p))
                                   for p in ctx["sc"].new_pairs())
                _t2 = time.time()
                links = sorted({l for p in pairs for l in p})
                if os.environ.get("SW2ROBOT_TIME_COLLISION"):
                    print(f"[sw2robot.web] /api/collision read={_t1-_t0:.3f}s "
                          f"compute={_t2-_t1:.3f}s", flush=True)
                return self._send_json({"ready": True, "pairs": pairs,
                                        "links": links})
            if parsed.path == "/api/set_limits":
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
                linv = _link_names_inverse(txt)   # display -> component
                applied, missed = [], []
                changed_yaml = False
                for lm in limits:
                    child = lm.get("child")
                    lo = float(lm.get("lower", 0.0))
                    hi = float(lm.get("upper", 0.0))
                    cont = bool(lm.get("continuous"))
                    # persist to joints.yaml (survives re-extract / undo) ...
                    txt, ky = _set_joint_limit(txt, linv.get(child, child),
                                               lo, hi, cont)
                    changed_yaml = changed_yaml or bool(ky)
                    # ... but apply it INSTANTLY by editing the served URDF in
                    # place, skipping the inertia-recomputing full build()
                    ok = _set_limit_in_urdf(cls.pkg_dir, cls.urdf_rel,
                                            child, lo, hi, cont)
                    (applied if ok else missed).append(child)
                if changed_yaml:
                    _snapshot(cls.pkg_dir, yml, f"limits x{len(applied)}")
                    with open(yml, "w", encoding="utf-8") as f:
                        f.write(txt)
                print(f"[sw2robot.web] set_limits: {len(applied)} applied, "
                      f"{len(missed)} not matched")
                return self._send_json({"applied": applied, "missed": missed})
            if parsed.path == "/api/set_physics":
                # effort/velocity + <dynamics>/<safety_controller>/<calibration>
                # per joint (matched by child).  Payload carries the COMPLETE
                # desired physics; a null field clears it.  CAD mode persists to
                # joints.yaml + patches the served URDF in place; URDF mode edits
                # the overlay (same split as /api/set_limits).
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
                linv = _link_names_inverse(txt)   # display -> component
                applied, missed = [], []
                changed_yaml = False
                for it in items:
                    child = it.get("child")
                    txt, ky = _set_joint_physics_yaml(
                        txt, linv.get(child, child), it)
                    changed_yaml = changed_yaml or bool(ky)
                    ok = _set_physics_in_urdf(cls.pkg_dir, cls.urdf_rel,
                                              child, it)
                    (applied if ok else missed).append(child)
                if changed_yaml:
                    _snapshot(cls.pkg_dir, yml, f"physics x{len(applied)}")
                    with open(yml, "w", encoding="utf-8") as f:
                        f.write(txt)
                print(f"[sw2robot.web] set_physics: {len(applied)} applied, "
                      f"{len(missed)} not matched")
                return self._send_json({"applied": applied, "missed": missed})
            if parsed.path == "/api/set_axis":
                # reverse one or more joints' + direction directly in the served
                # URDF (axis negated, limits swapped, mimic negated; frame kept).
                # joints: [<urdf joint name>, ...].  Self-inverse; no rebuild, so
                # it works on any loaded URDF and the export reads it as-is.
                # A package also records it as `flip_axis` in joints.yaml (with
                # that file's limits / mimic converted), or the next rebuild --
                # a joint-type change, a re-extract -- would quietly undo it.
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
                ytxt = None
                if os.path.exists(yml):
                    with open(yml, encoding="utf-8") as f:
                        ytxt = f.read()
                with open(os.path.join(cls.pkg_dir, cls.urdf_rel),
                          encoding="utf-8") as f:
                    utxt = f.read()
                # every yaml edit first: one that cannot be made must stop the
                # request before the URDF is touched, not half-way through it
                new_ytxt = ytxt
                if ytxt is not None:
                    try:
                        for jn in names:
                            new_ytxt = _flip_in_package_yaml(new_ytxt, utxt, jn)
                    except Exception as e:
                        return self._send_json(
                            {"error": f"flip failed: {e}"}, 500)
                applied, missed = [], []
                urdf_path = os.path.join(cls.pkg_dir, cls.urdf_rel)
                for jn in names:
                    try:
                        k = _flip_axis_in_urdf(cls.pkg_dir, cls.urdf_rel, jn)
                    except Exception as e:
                        # all or nothing: put back the joints flipped so far
                        with open(urdf_path, "w", encoding="utf-8") as f:
                            f.write(utxt)
                        return self._send_json(
                            {"error": f"flip failed: {e}"}, 500)
                    (applied if k else missed).append(jn)
                if new_ytxt is not None and new_ytxt != ytxt:
                    _snapshot(cls.pkg_dir, yml, f"flip axis x{len(applied)}")
                    with open(yml, "w", encoding="utf-8") as f:
                        f.write(new_ytxt)
                # a package without joints.yaml cannot keep a flip: say so
                not_saved = applied if ytxt is None else []
                if not_saved:
                    print(f"[sw2robot.web] set_axis: WARNING no {pkg}.joints.yaml"
                          f" -- {len(not_saved)} flip(s) are in the URDF only "
                          f"and the next rebuild will undo them")
                print(f"[sw2robot.web] set_axis: {len(applied)} flipped, "
                      f"{len(missed)} not matched")
                return self._send_json({"applied": applied, "missed": missed,
                                        "not_saved": not_saved})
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
                linv = _link_names_inverse(txt)   # display -> component
                applied, missed = [], []
                # "mass_only" is a front-end-only joint type: it maps to a fixed
                # joint PLUS the child component on the `mass_only:` list (weight
                # kept, geometry dropped).  Picking any real type clears it.
                accepted = (*core.JOINT_TYPES, "mass_only")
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
                    pat = re.compile(
                        r"(- parent:\s*\S+\s*\n\s*child:\s*" + re.escape(c)
                        + r"\s*\n\s*type:\s*)\S+")
                    txt, k = pat.subn(r"\g<1>" + eff, txt)
                    if k:
                        (mass_add if t == "mass_only" else mass_remove).add(c)
                    (applied if k else missed).append(ch)
                txt = _set_mass_only_members(txt, mass_add, mass_remove)
                if applied:
                    _snapshot(cls.pkg_dir, yml,
                              f"joint type x{len(applied)}")
                    with open(yml, "w", encoding="utf-8") as f:
                        f.write(txt)
                    from sw2robot.exporter.export import build
                    try:
                        build(cls.pkg_dir, config_path=yml, check_geometry=False)
                    except Exception as e:
                        return self._send_json(
                            {"error": f"rebuild failed: {e}"}, 500)
                print(f"[sw2robot.web] set_types: {len(applied)} applied, "
                      f"{len(missed)} not matched")
                return self._send_json(
                    {"applied": [c.get("name") for c in applied],
                     "missed": [c.get("name") for c in missed]})
            if parsed.path == "/api/set_mimic":
                # changes: [{child, master, multiplier, offset}] to link a
                # follower joint to a driver, or {child, clear: true} to unlink.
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
                linv = _link_names_inverse(txt)   # display -> component
                applied, missed = [], []
                changed_yaml = False
                for ch in changes:
                    child = ch.get("child")
                    master = ch.get("master")
                    clear = bool(ch.get("clear"))
                    if not child or (not clear and not master):
                        missed.append(ch)
                        continue
                    mult = float(ch.get("multiplier", 1.0))
                    off = float(ch.get("offset", 0.0))
                    # persist to joints.yaml ...
                    txt, ky = _set_mimic_yaml(txt, linv.get(child, child),
                                              master, mult, off, clear)
                    changed_yaml = changed_yaml or bool(ky)
                    # ... and apply instantly in the served URDF (no rebuild)
                    ok = _set_mimic_in_urdf(cls.pkg_dir, cls.urdf_rel, child,
                                            master, mult, off, clear)
                    (applied if ok else missed).append(ch)
                if changed_yaml:
                    _snapshot(cls.pkg_dir, yml, f"mimic x{len(applied)}")
                    with open(yml, "w", encoding="utf-8") as f:
                        f.write(txt)
                print(f"[sw2robot.web] set_mimic: {len(applied)} applied, "
                      f"{len(missed)} not matched")
                return self._send_json(
                    {"applied": [c.get("child") for c in applied],
                     "missed": [c.get("child") for c in missed]})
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
                import yaml as _yaml

                from sw2robot.exporter import model as _M
                from sw2robot.exporter.state import GraphState
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                cfg = _yaml.safe_load(txt) or {}
                # detect on the AUTO tree, but rooted at the user's chosen base
                # so the joint names line up with their config
                graph = GraphState.load(gj)
                comps, adjacency, _gnd = _M.from_graph(
                    graph, exclude=list(cfg.get("exclude") or []),
                    expand=cfg.get("expand"), no_expand=cfg.get("no_expand"))
                base = _M.choose_base(comps, _gnd, cfg.get("base"), adjacency)
                joints = _M.build_tree(comps, adjacency, base)
                by_name = {j.name: j for j in joints}
                applied, missed, drivers = [], [], {}
                for j in joints:
                    m = j.mimic
                    if not (m and m.get("poly")):
                        continue
                    txt, ky = _set_mimic_yaml(
                        txt, j.child, m["joint"], m.get("multiplier", 1.0),
                        m.get("offset", 0.0), False, poly=m.get("poly"))
                    # the follower's real swing (the loop constrains it)
                    if j.lower is not None and j.upper is not None:
                        txt, _ = _set_joint_limit(txt, j.child, j.lower,
                                                  j.upper, False)
                    drivers[m["joint"]] = True
                    (applied if ky else missed).append(j.child)
                # the driver's travel is bounded by the four-bar toggle, not the
                # default +-pi -- push that limit too
                for dn in drivers:
                    dj = by_name.get(dn)
                    if dj is not None and dj.lower is not None \
                            and dj.upper is not None:
                        txt, _ = _set_joint_limit(txt, dj.child, dj.lower,
                                                  dj.upper, False)
                if not applied:
                    return self._send_json({"detected": 0, "applied": [],
                                            "missed": missed})
                _snapshot(cls.pkg_dir, yml, f"re-detect mimic x{len(applied)}")
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                from sw2robot.exporter.export import build
                try:
                    build(cls.pkg_dir, config_path=yml, check_geometry=False)
                except Exception as e:
                    return self._send_json(
                        {"error": f"rebuild failed: {e}"}, 500)
                print(f"[sw2robot.web] redetect_couplings: {len(applied)} "
                      f"applied, {len(missed)} not matched")
                return self._send_json(
                    {"detected": len(applied) + len(missed),
                     "applied": applied, "missed": missed})
            if parsed.path == "/api/set_subassembly_mode":
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                name_in = (body.get("name") or "").strip()
                mode = (body.get("mode") or "").strip()
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "sub-assembly modes need the CAD graph.json"},
                        400)
                if not name_in:
                    return self._send_json({"error": "name required"}, 400)
                from sw2robot.exporter.state import GraphState
                graph = GraphState.load(os.path.join(cls.pkg_dir, "graph.json"))
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found -- re-extract once"},
                        400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                try:
                    txt, members = _set_subassembly_mode_yaml(
                        txt, graph, name_in, mode)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                _snapshot(cls.pkg_dir, yml,
                          f"sub-assembly {name_in} -> {mode}")
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                payload = _subassemblies_payload(graph, txt)
                payload.update({"ok": True, "name": name_in, "mode": mode,
                                "preview_only": True, "rebuilt": False,
                                **members})
                print(f"[sw2robot.web] set_subassembly_mode: "
                      f"{name_in} -> {mode} (preview only)")
                return self._send_json(payload)
            if parsed.path == "/api/set_subassembly_parent":
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                name_in = (body.get("name") or "").strip()
                parent = (body.get("parent") or "").strip()
                if parent == "auto":
                    parent = ""
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "sub-assembly parent choices need the CAD "
                                  "graph.json"},
                        400)
                if not name_in:
                    return self._send_json({"error": "name required"}, 400)
                from sw2robot.exporter.state import GraphState
                graph = GraphState.load(os.path.join(cls.pkg_dir, "graph.json"))
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found -- re-extract once"},
                        400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                try:
                    preview = _collapse_preview_payload_cached(
                        cls.pkg_dir, graph, yml, txt, cls.urdf_rel)
                    choices = {
                        c.get("subassembly"): c
                        for c in preview.get("parent_choices", [])
                    }
                    if parent:
                        allowed = {
                            p.get("link")
                            for p in choices.get(name_in, {}).get("parents", [])
                        }
                        if parent not in allowed:
                            return self._send_json(
                                {"error": f"'{parent}' is not a parent "
                                          f"candidate for {name_in}"},
                                400)
                    txt = _set_subassembly_parent_override_yaml(
                        txt, graph, name_in, parent)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                label = parent or "auto"
                _snapshot(cls.pkg_dir, yml,
                          f"sub-assembly parent {name_in} -> {label}")
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                payload = _collapse_preview_payload_cached(
                    cls.pkg_dir, graph, yml, txt, cls.urdf_rel)
                payload.update({"ok": True, "name": name_in,
                                "parent": parent, "preview_only": True,
                                "rebuilt": False})
                print(f"[sw2robot.web] set_subassembly_parent: "
                      f"{name_in} -> {label} (preview only)")
                return self._send_json(payload)
            if parsed.path == "/api/set_subassembly_origin_link":
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                name_in = (body.get("name") or "").strip()
                origin_link = (body.get("origin_link") or "").strip()
                if origin_link == "auto":
                    origin_link = ""
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "sub-assembly origin links need the CAD "
                                  "graph.json"},
                        400)
                if not name_in:
                    return self._send_json({"error": "name required"}, 400)
                from sw2robot.exporter.state import GraphState
                graph = GraphState.load(os.path.join(cls.pkg_dir, "graph.json"))
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found -- re-extract once"},
                        400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                try:
                    preview = _collapse_preview_payload_cached(
                        cls.pkg_dir, graph, yml, txt, cls.urdf_rel)
                    choices = {
                        c.get("subassembly"): c
                        for c in preview.get("group_choices", [])
                    }
                    if origin_link:
                        allowed = {
                            link
                            for group in choices.get(name_in, {}).get("groups", [])
                            for link in group.get("links", [])
                        }
                        if origin_link not in allowed:
                            return self._send_json(
                                {"error": f"'{origin_link}' is not a member "
                                          f"origin link candidate for {name_in}"},
                                400)
                    txt = _set_subassembly_origin_link_yaml(
                        txt, graph, name_in, origin_link)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                label = origin_link or "auto"
                _snapshot(cls.pkg_dir, yml,
                          f"sub-assembly origin link {name_in} -> {label}")
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                payload = _collapse_preview_payload_cached(
                    cls.pkg_dir, graph, yml, txt, cls.urdf_rel)
                payload.update({"ok": True, "name": name_in,
                                "origin_link": origin_link,
                                "preview_only": True,
                                "rebuilt": False})
                print(f"[sw2robot.web] set_subassembly_origin_link: "
                      f"{name_in} -> {label} (preview only)")
                return self._send_json(payload)
            if parsed.path == "/api/set_subassembly_driver_joint":
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                name_in = (body.get("name") or "").strip()
                source_joint = (body.get("source_joint") or "").strip()
                if source_joint == "auto":
                    source_joint = ""
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "sub-assembly driver joints need the CAD "
                                  "graph.json"},
                        400)
                if not name_in:
                    return self._send_json({"error": "name required"}, 400)
                from sw2robot.exporter.state import GraphState
                graph = GraphState.load(os.path.join(cls.pkg_dir, "graph.json"))
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found -- re-extract once"},
                        400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                try:
                    preview = _collapse_preview_payload_cached(
                        cls.pkg_dir, graph, yml, txt, cls.urdf_rel)
                    choices = {
                        c.get("subassembly"): c
                        for c in preview.get("driver_joint_choices", [])
                    }
                    if source_joint:
                        allowed = {
                            c.get("source_joint")
                            for c in choices.get(name_in, {}).get(
                                "candidates", [])
                        }
                        if source_joint not in allowed:
                            return self._send_json(
                                {"error": f"'{source_joint}' is not a driver "
                                          f"joint candidate for {name_in}"},
                                400)
                    txt = _set_subassembly_driver_joint_yaml(
                        txt, graph, name_in, source_joint)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                label = source_joint or "auto"
                _snapshot(cls.pkg_dir, yml,
                          f"sub-assembly driver joint {name_in} -> {label}")
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                payload = _collapse_preview_payload_cached(
                    cls.pkg_dir, graph, yml, txt, cls.urdf_rel)
                payload.update({"ok": True, "name": name_in,
                                "source_joint": source_joint,
                                "preview_only": True,
                                "rebuilt": False})
                print(f"[sw2robot.web] set_subassembly_driver_joint: "
                      f"{name_in} -> {label} (preview only)")
                return self._send_json(payload)
            if parsed.path == "/api/set_collapsed_driver_joint":
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                edge = (body.get("edge") or "").strip()
                source_joint = (body.get("source_joint") or "").strip()
                if source_joint == "auto":
                    source_joint = ""
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "collapsed driver joints need the CAD "
                                  "graph.json"},
                        400)
                if not edge:
                    return self._send_json({"error": "edge required"}, 400)
                from sw2robot.exporter.state import GraphState
                graph = GraphState.load(os.path.join(cls.pkg_dir, "graph.json"))
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found -- re-extract once"},
                        400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                try:
                    preview = _collapse_preview_payload_cached(
                        cls.pkg_dir, graph, yml, txt, cls.urdf_rel)
                    choices = {
                        c.get("edge"): c
                        for c in preview.get("driver_joint_choices", [])
                    }
                    _validate_collapsed_driver_selection(
                        choices.get(edge), edge, source_joint)
                    txt = _set_collapsed_driver_joint_yaml(
                        txt, edge, source_joint)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                label = source_joint or "auto"
                _snapshot(cls.pkg_dir, yml,
                          f"collapsed driver joint {edge} -> {label}")
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                payload = _collapse_preview_payload_cached(
                    cls.pkg_dir, graph, yml, txt, cls.urdf_rel)
                payload.update({"ok": True, "edge": edge,
                                "source_joint": source_joint,
                                "preview_only": True,
                                "rebuilt": False})
                print(f"[sw2robot.web] set_collapsed_driver_joint: "
                      f"{edge} -> {label} (preview only)")
                return self._send_json(payload)
            if parsed.path == "/api/set_collapsed_preview_choices":
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                frames = body.get("frames") or []
                drivers = body.get("drivers") or []
                axes = body.get("axes") or []
                if (not isinstance(frames, list)
                        or not isinstance(drivers, list)
                        or not isinstance(axes, list)):
                    return self._send_json(
                        {"error": "frames, drivers, and axes must be lists"},
                        400)
                if len(frames) + len(drivers) + len(axes) > 10000:
                    return self._send_json(
                        {"error": "too many collapsed preview choices"}, 400)
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "collapsed coordinate choices need the CAD "
                                  "graph.json"}, 400)
                from sw2robot.exporter.state import GraphState
                graph = GraphState.load(os.path.join(cls.pkg_dir, "graph.json"))
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found -- re-extract once"},
                        400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                try:
                    # The panel was built from this same payload, so this is
                    # normally a cache hit.  Validate every staged selection
                    # before changing the YAML, then rebuild the collapse
                    # payload once after all choices have been applied.
                    preview = _collapse_preview_payload_cached(
                        cls.pkg_dir, graph, yml, txt, cls.urdf_rel)
                    frame_choices = {
                        choice.get("subassembly"): choice
                        for choice in preview.get("frame_choices", [])
                    }
                    driver_choices = {
                        choice.get("edge"): choice
                        for choice in preview.get("driver_joint_choices", [])
                    }
                    axis_choices = {
                        choice.get("edge"): choice
                        for choice in preview.get("joint_axis_choices", [])
                    }
                    next_txt = txt
                    seen_frames = set()
                    for row in frames:
                        if not isinstance(row, dict):
                            raise ValueError("each frame choice must be a map")
                        name_in = str(row.get("name") or "").strip()
                        source = str(
                            row.get("source") or "origin_link").strip()
                        frame_name = str(
                            row.get("frame_name") or "").strip()
                        if not name_in:
                            raise ValueError("frame choice name required")
                        if name_in in seen_frames:
                            raise ValueError(
                                f"duplicate frame choice for '{name_in}'")
                        seen_frames.add(name_in)
                        _validate_subassembly_frame_selection(
                            frame_choices.get(name_in), name_in, source,
                            frame_name)
                        next_txt = _set_subassembly_frame_yaml(
                            next_txt, graph, name_in, source, frame_name)
                    seen_drivers = set()
                    for row in drivers:
                        if not isinstance(row, dict):
                            raise ValueError(
                                "each driver choice must be a map")
                        edge = str(row.get("edge") or "").strip()
                        source_joint = str(
                            row.get("source_joint") or "").strip()
                        if not edge:
                            raise ValueError("driver choice edge required")
                        if edge in seen_drivers:
                            raise ValueError(
                                f"duplicate driver choice for '{edge}'")
                        seen_drivers.add(edge)
                        _validate_collapsed_driver_selection(
                            driver_choices.get(edge), edge, source_joint)
                        next_txt = _set_collapsed_driver_joint_yaml(
                            next_txt, edge, source_joint)
                    seen_axes = set()
                    for row in axes:
                        if not isinstance(row, dict):
                            raise ValueError("each axis choice must be a map")
                        edge = str(row.get("edge") or "").strip()
                        source = str(
                            row.get("source") or "normal_joint").strip()
                        axis_name = str(
                            row.get("axis_name") or "").strip()
                        if not edge:
                            raise ValueError("axis choice edge required")
                        if edge in seen_axes:
                            raise ValueError(
                                f"duplicate axis choice for '{edge}'")
                        seen_axes.add(edge)
                        _validate_collapsed_joint_axis_selection(
                            axis_choices.get(edge), edge, source, axis_name)
                        next_txt = _set_collapsed_joint_axis_yaml(
                            next_txt, edge, source, axis_name)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)

                changed = next_txt != txt
                if changed:
                    _snapshot(
                        cls.pkg_dir, yml,
                        f"collapsed preview choices: {len(frames)} "
                        f"frame(s), {len(drivers)} driver(s), "
                        f"{len(axes)} axis/axes")
                    with open(yml, "w", encoding="utf-8") as f:
                        f.write(next_txt)
                payload = _collapse_preview_payload_cached(
                    cls.pkg_dir, graph, yml, next_txt, cls.urdf_rel)
                payload.update({
                    "ok": True,
                    "frames_applied": len(frames),
                    "drivers_applied": len(drivers),
                    "axes_applied": len(axes),
                    "changed": changed,
                    "preview_only": True,
                    "rebuilt": False,
                })
                print("[sw2robot.web] set_collapsed_preview_choices: "
                      f"{len(frames)} frame(s), {len(drivers)} driver(s), "
                      f"{len(axes)} axis/axes "
                      f"(changed={changed}, preview only)")
                return self._send_json(payload)
            if parsed.path == "/api/set_subassembly_cycle_break":
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                source_joint = (body.get("source_joint") or "").strip()
                previous_source_joint = (
                    body.get("previous_source_joint") or "").strip()
                drop = bool(body.get("drop", True))
                target = source_joint or previous_source_joint
                if not cls.pkg_dir:
                    return self._send_json({"error": "no package open"}, 400)
                if not _cad_mode(cls.pkg_dir):
                    return self._send_json(
                        {"error": "sub-assembly cycle breaks need the CAD "
                                  "graph.json"},
                        400)
                if not target:
                    return self._send_json(
                        {"error": "source_joint required"}, 400)
                from sw2robot.exporter.state import GraphState
                graph = GraphState.load(os.path.join(cls.pkg_dir, "graph.json"))
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                if not os.path.exists(yml):
                    return self._send_json(
                        {"error": "joints.yaml not found -- re-extract once"},
                        400)
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                try:
                    preview = _collapse_preview_payload_cached(
                        cls.pkg_dir, graph, yml, txt, cls.urdf_rel)
                    selected = _subassembly_cycle_break_joints(txt)
                    allowed = set(selected)
                    for choice in preview.get("cycle_break_choices", []):
                        for cand in choice.get("candidates", []):
                            if cand.get("source_joint"):
                                allowed.add(cand["source_joint"])
                    if target not in allowed:
                        return self._send_json(
                            {"error": f"'{target}' is not a cycle-break "
                                      "candidate"},
                            400)
                    txt = _set_subassembly_cycle_break_joint_yaml(
                        txt, source_joint, drop, previous_source_joint)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                label = source_joint if drop else "auto"
                _snapshot(cls.pkg_dir, yml,
                          f"sub-assembly cycle break {target} -> {label}")
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                payload = _collapse_preview_payload_cached(
                    cls.pkg_dir, graph, yml, txt, cls.urdf_rel)
                payload.update({"ok": True, "source_joint": source_joint,
                                "previous_source_joint": previous_source_joint,
                                "drop": drop, "preview_only": True,
                                "rebuilt": False})
                print(f"[sw2robot.web] set_subassembly_cycle_break: "
                      f"{target} -> {label} (preview only)")
                return self._send_json(payload)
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
                new_root = _link_names_inverse(txt).get(new_root, new_root)
                # a directed joints list must stay a tree rooted at `base:`
                # or _config_parent_map drops edges.  FIRST compute the
                # path new_root -> old_root from the original text, THEN
                # flip those entries (flipping while walking ping-pongs on
                # the entry just flipped)
                entry = re.compile(
                    r"- parent:(\s*)(\S+)(\s*\n\s*child:\s*)(\S+)")
                up = {m.group(4): m.group(2) for m in entry.finditer(txt)}
                path, cur, seen = [], new_root, set()
                while cur in up and cur not in seen:
                    seen.add(cur)
                    path.append((up[cur], cur))      # original (parent,child)
                    cur = up[cur]
                flips = 0
                for parent, child in path:
                    pat = re.compile(
                        r"- parent:(\s*)" + re.escape(parent)
                        + r"(\s*\n\s*child:\s*)" + re.escape(child)
                        + r"(?=\s)")
                    txt, k = pat.subn(
                        lambda m, p=parent, c=child:
                        f"- parent:{m.group(1)}{c}{m.group(2)}{p}",
                        txt, count=1)
                    flips += k
                if flips != len(path):
                    return self._send_json(
                        {"error": f"re-root inconsistent: {flips}/"
                                  f"{len(path)} edges flipped"}, 500)
                if re.search(r"(?m)^base:", txt):
                    txt = re.sub(r"(?m)^base:.*$", f"base: {new_root}", txt,
                                 count=1)
                elif re.search(r"(?m)^#\s*base:", txt):
                    txt = re.sub(r"(?m)^#\s*base:.*$", f"base: {new_root}",
                                 txt, count=1)
                else:
                    txt = f"base: {new_root}\n" + txt
                # root_rpy/root_xyz were authored relative to the OLD base;
                # carrying them onto a new base puts the origin in a
                # nonsense place -- re-rooting starts from the new
                # component's own frame (undo restores the whole yaml)
                txt = re.sub(r"(?m)^root_(rpy|xyz|z_offset):.*$\n?", "", txt)
                _snapshot(cls.pkg_dir, yml, f"re-root to {new_root}")
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                from sw2robot.exporter.export import build
                try:
                    build(cls.pkg_dir, config_path=yml, check_geometry=False)
                except Exception as e:
                    return self._send_json(
                        {"error": f"rebuild failed: {e}"}, 500)
                print(f"[sw2robot.web] set_base: {new_root} "
                      f"({flips} edges re-rooted)")
                return self._send_json({"base": new_root, "flipped": flips})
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
                with open(yml, encoding="utf-8") as f:
                    txt = f.read()
                rpy0, xyz0, z0 = _read_root_pose(txt)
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
                fmt = lambda v: "[" + ", ".join(f"{x:.6g}" for x in v) + "]"
                for key, val in (("root_rpy", fmt(rpy_new)),
                                 ("root_xyz", fmt(xyz_new))):
                    if re.search(r"(?m)^" + key + r":", txt):
                        txt = re.sub(r"(?m)^" + key + r":.*$",
                                     f"{key}: {val}", txt, count=1)
                    else:
                        txt = f"{key}: {val}\n" + txt
                txt = re.sub(r"(?m)^root_z_offset:.*$\n?", "", txt)
                _snapshot(cls.pkg_dir, yml, "root frame change")
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                from sw2robot.exporter.export import build
                try:
                    build(cls.pkg_dir, config_path=yml, check_geometry=False)
                except Exception as e:
                    return self._send_json(
                        {"error": f"rebuild failed: {e}"}, 500)
                print(f"[sw2robot.web] set_root_pose: xyz={p.tolist()} "
                      f"zdir={zdir}")
                return self._send_json({"rpy": list(rpy_new),
                                        "xyz": list(xyz_new)})
            if parsed.path == "/api/client_log":
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                out = os.path.join(_DATA_DIR, "_client_report.json")
                with open(out, "w", encoding="utf-8") as f:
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
                linv = _link_names_inverse(txt)    # renamed link -> component
                names = [linv.get(x, x) for x in names]
                _snapshot(cls.pkg_dir, yml,
                          "restore excluded" if body.get("clear")
                          else (f"exclude {names[0][:30]}"
                                + (f" +{len(names) - 1}" if len(names) > 1
                                   else "")))
                # a freshly created exclude: block goes at the top of the file
                txt, excluded = _set_yaml_list_block(
                    txt, "exclude", clear=body.get("clear", False),
                    add=names if body.get("on", True) else (),
                    remove=names, append_if_absent=False)
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                from sw2robot.exporter.export import build
                try:
                    build(cls.pkg_dir, config_path=yml, check_geometry=False)
                except Exception as e:
                    return self._send_json(
                        {"error": f"rebuild failed: {e}"}, 500)
                print(f"[sw2robot.web] set_exclude: {names} "
                      f"on={body.get('on', True)} clear={body.get('clear')}")
                return self._send_json({"excluded": excluded})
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
                key = "sw2urdf_config"
                if re.search(r"(?m)^" + key + r":", txt):
                    txt = re.sub(r"(?m)^" + key + r":.*$", f"{key}: {mode}",
                                 txt, count=1)
                else:
                    txt = f"{key}: {mode}\n" + txt
                _snapshot(cls.pkg_dir, yml, f"sw2urdf_config: {mode}")
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                from sw2robot.exporter.export import build
                try:
                    build(cls.pkg_dir, config_path=yml, check_geometry=False)
                except Exception as e:
                    return self._send_json(
                        {"error": f"rebuild failed: {e}"}, 500)
                print(f"[sw2robot.web] set_sw2urdf_mode: {mode}")
                return self._send_json(
                    {"sw2urdf": _sw2urdf_status(cls.pkg_dir, cls.urdf_rel)})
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
                link = _link_names_inverse(txt).get(link, link)
                _snapshot(cls.pkg_dir, yml, f"material of {link[:30]}")
                txt = _set_number_override(txt, "densities", link, density)
                if density:
                    # a density and a target mass are two ways to define the
                    # same weight -- keep them mutually exclusive per link
                    txt = _set_number_override(txt, "masses", link, None)
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                from sw2robot.exporter.export import build
                try:
                    build(cls.pkg_dir, config_path=yml, check_geometry=False)
                except Exception as e:
                    return self._send_json(
                        {"error": f"rebuild failed: {e}"}, 500)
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
                link = _link_names_inverse(txt).get(link, link)
                _snapshot(cls.pkg_dir, yml, f"mass of {link[:30]}")
                txt = _set_number_override(txt, "masses", link, mass)
                if mass is not None:
                    txt = _set_number_override(txt, "densities", link, None)
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                from sw2robot.exporter.export import build
                try:
                    build(cls.pkg_dir, config_path=yml, check_geometry=False)
                except Exception as e:
                    return self._send_json(
                        {"error": f"rebuild failed: {e}"}, 500)
                print(f"[sw2robot.web] set_masses: {link} -> {mass}")
                return self._send_json({"link": link, "mass": mass})
            if parsed.path == "/api/set_mass_reviewed":
                # acknowledge (or un-acknowledge) that a link's default SW mass
                # has been reviewed -- clears the export gate for it WITHOUT
                # changing any geometry, so no rebuild is needed.  Stored as a
                # `mass_reviewed:` list block in joints.yaml.
                cls = type(self)
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                link = body.get("link")
                on = bool(body.get("reviewed", True))
                if not cls.pkg_dir or not link:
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
                link = _link_names_inverse(txt).get(link, link)
                _snapshot(cls.pkg_dir, yml, f"review mass of {link[:30]}")
                txt, reviewed = _set_yaml_list_block(
                    txt, "mass_reviewed",
                    add=[link] if on else (), remove=[link])
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                print(f"[sw2robot.web] set_mass_reviewed: {link} on={on}")
                return self._send_json({"link": link, "reviewed": on,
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
                # joints.yaml keys off the COMPONENT name; the browser sends
                # the display name, which differs after a rename
                link = _link_names_inverse(txt).get(link, link)
                _snapshot(cls.pkg_dir, yml, f"review joint of {link[:30]}")
                txt, jrev = _set_yaml_list_block(
                    txt, "joint_reviewed",
                    add=[link] if on else (), remove=[link])
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                print(f"[sw2robot.web] set_joint_reviewed: {link} on={on}")
                return self._send_json({"link": link, "reviewed": on,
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
                link = _link_names_inverse(txt).get(link, link)
                _snapshot(cls.pkg_dir, yml, f"mass-only {link[:30]}")
                txt = _set_mass_only_members(
                    txt, {link} if on else set(), set() if on else {link})
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                from sw2robot.exporter.export import build
                try:
                    build(cls.pkg_dir, config_path=yml, check_geometry=False)
                except Exception as e:
                    return self._send_json(
                        {"error": f"rebuild failed: {e}"}, 500)
                from sw2robot.exporter.ros_export import _read_mass_only
                applied = link in _read_mass_only(cls.pkg_dir)
                print(f"[sw2robot.web] set_mass_only: {link} on={on} "
                      f"applied={applied}")
                return self._send_json({"link": link, "on": on,
                                        "applied": applied})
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
                link = _link_names_inverse(txt).get(link, link)
                _snapshot(cls.pkg_dir, yml, f"frame-only {link[:30]}")
                txt = _set_frame_only_members(
                    txt, {link} if on else set(), set() if on else {link})
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                from sw2robot.exporter.export import build
                try:
                    build(cls.pkg_dir, config_path=yml, check_geometry=False)
                except Exception as e:
                    return self._send_json(
                        {"error": f"rebuild failed: {e}"}, 500)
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
                if re.search(r"(?m)^mirror_limbs:[ \t]*\S", txt):
                    return self._send_json(
                        {"error": "mirror_limbs: is in inline/flow style; "
                                  "reformat it to a block list first"}, 400)
                comp = _link_names_inverse(txt).get(link, link)
                specs = _read_mirror_limbs(cls.pkg_dir, cls.urdf_rel)
                idx = next((i for i, sp in enumerate(specs)
                            if sp.get("root") in (link, comp)), None)
                before = txt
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
                    _snapshot(cls.pkg_dir, yml, f"mirror limb {comp[:30]}")
                    item = [f"root: {_yaml_scalar(comp)}",
                            f"plane: {_yaml_scalar(plane)}"]
                    item.append(f"prefix: {_yaml_scalar(prefix)}" if prefix
                                else f"rename: {{{_yaml_scalar(src)}: "
                                     f"{_yaml_scalar(dst)}}}")
                    if attach_to:
                        item.append(f"attach_to: {_yaml_scalar(attach_to)}")
                    txt = _append_yaml_list_item(txt, "mirror_limbs", item)
                else:
                    if idx is None:
                        return self._send_json(
                            {"error": f"'{link}' does not mirror a limb"}, 400)
                    _snapshot(cls.pkg_dir, yml,
                              f"un-mirror limb {comp[:30]}")
                    txt = _remove_yaml_list_item(txt, "mirror_limbs", idx)
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                import contextlib
                import io as _io

                from sw2robot.exporter.export import build
                buf = _io.StringIO()
                try:
                    with contextlib.redirect_stdout(buf):
                        build(cls.pkg_dir, config_path=yml, check_geometry=False)
                except Exception as e:
                    with open(yml, "w", encoding="utf-8") as f:
                        f.write(before)
                    print(buf.getvalue(), end="")
                    return self._send_json(
                        {"error": f"rebuild failed: {e}"}, 500)
                out = buf.getvalue()
                print(out, end="")
                refusal = re.search(
                    r"mirror_limbs '[^']*': NOT generated -- (.*)", out)
                if on and refusal:
                    with open(yml, "w", encoding="utf-8") as f:
                        f.write(before)
                    with contextlib.redirect_stdout(_io.StringIO()):
                        build(cls.pkg_dir, config_path=yml, check_geometry=False)
                    return self._send_json(
                        {"error": refusal.group(1).strip()}, 400)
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
                comp = _link_names_inverse(txt).get(link, link)
                _snapshot(cls.pkg_dir, yml, f"color of {comp[:30]}")
                m = re.search(r"(?m)^colors:\n((?:[ \t]+\S+:.*\n)*)", txt)
                block = m.group(1) if m else ""
                pat = re.compile(r"(?m)^[ \t]+" + re.escape(comp) + r":.*\n?")
                block = pat.sub("", block)
                if norm:
                    # quote: a bare '#...' is a YAML comment
                    block += f"  {comp}: '{norm}'\n"
                if m:
                    txt = txt[:m.start()] \
                        + (f"colors:\n{block}" if block else "") \
                        + txt[m.end():]
                elif block:
                    txt = f"colors:\n{block}" + txt
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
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
                is_root = (kind == "link"
                           and old == _urdf_root_link(cls.pkg_dir, cls.urdf_rel))
                if reset:
                    _snapshot(cls.pkg_dir, yml, f"reset {kind} name {old}")
                    if is_root:
                        txt = _clear_root_link_name(txt)
                    else:
                        mapkey = "link_names" if kind == "link" else "joint_names"
                        key = _names_inverse(txt, mapkey).get(old, old)
                        txt = _remove_yaml_map_entry(txt, mapkey, key)
                else:
                    _snapshot(cls.pkg_dir, yml, f"rename {kind} {old}->{new}")
                    if is_root:
                        txt = _set_root_link_name(txt, new)   # root display name
                    else:
                        mapkey = "link_names" if kind == "link" else "joint_names"
                        key = _names_inverse(txt, mapkey).get(old, old)
                        txt = _upsert_yaml_map(txt, mapkey, key, new)
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                try:
                    if reset:
                        # reset needs the DEFAULT name back, which only the full
                        # build knows -- rare, so a rebuild is fine here
                        from sw2robot.exporter.export import build
                        build(cls.pkg_dir, config_path=yml, check_geometry=False)
                    else:
                        # the common path: rewrite the name in the URDF in place
                        # (instant) instead of a full inertia-recomputing rebuild
                        _rename_in_urdf(cls.pkg_dir, cls.urdf_rel, kind, old, new)
                except Exception as e:
                    return self._send_json(
                        {"error": f"rebuild failed: {e}"}, 500)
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
                # the block-list helpers only understand a block-style `ports:`
                # (what the exporter and this endpoint emit); refuse to edit a
                # hand-written flow-style list rather than append a 2nd key
                if re.search(r"(?m)^ports:[ \t]*\S", txt):
                    return self._send_json(
                        {"error": "ports: is in inline/flow style; reformat it "
                                  "to a block list before adding ports"}, 400)
                # the rest of joints.yaml is keyed by the COMPONENT link name;
                # reverse-map the on-screen (display) name so resolve_ports'
                # _match_component finds the tip link
                comp = _link_names_inverse(txt).get(link, link)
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
                fmt = lambda v: "[" + ", ".join(f"{x:.6g}" for x in v) + "]"
                _snapshot(cls.pkg_dir, yml, f"add port on {comp[:30]}")
                item = [f"parent: {_yaml_scalar(comp)}",
                        f"xyz: {fmt(xyz)}", f"rpy: {fmt(rpy)}"]
                if pname:
                    item.append(f"name: {_yaml_scalar(pname)}")
                if jname:
                    item.append(f"joint_name: {_yaml_scalar(jname)}")
                txt = _append_yaml_list_item(txt, "ports", item)
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                from sw2robot.exporter.export import build
                try:
                    build(cls.pkg_dir, config_path=yml, check_geometry=False)
                except Exception as e:
                    return self._send_json(
                        {"error": f"rebuild failed: {e}"}, 500)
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
                import yaml as _yaml
                try:
                    ports = (_yaml.safe_load(txt) or {}).get("ports") or []
                except Exception:
                    ports = []
                idx = None
                for i, p in enumerate(ports):
                    pn = (p or {}).get("name") or (
                        "dummy_link" if i == 0 else f"dummy_link{i + 1}")
                    if pn == pname:
                        idx = i
                        break
                if idx is None:
                    return self._send_json({"error": f"no port '{pname}'"}, 400)
                _snapshot(cls.pkg_dir, yml, f"remove port {pname}")
                txt = _remove_yaml_list_item(txt, "ports", idx)
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                from sw2robot.exporter.export import build
                try:
                    build(cls.pkg_dir, config_path=yml, check_geometry=False)
                except Exception as e:
                    return self._send_json(
                        {"error": f"rebuild failed: {e}"}, 500)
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
                if not re.search(r"(?m)^(link_names|joint_names):", txt):
                    return self._send_json({"ok": True, "reset": 0})
                _snapshot(cls.pkg_dir, yml, "reset all names")
                txt = _remove_yaml_block(txt, "link_names")
                txt = _remove_yaml_block(txt, "joint_names")
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(txt)
                from sw2robot.exporter.export import build
                try:
                    build(cls.pkg_dir, config_path=yml, check_geometry=False)
                except Exception as e:
                    return self._send_json(
                        {"error": f"rebuild failed: {e}"}, 500)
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
                    return self._send_json(
                        {"done": src, "undo": len(_um["undo"]),
                         "redo": len(_um["redo"])})
                name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
                yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
                h = _hist(cls.pkg_dir)
                if not h[src]:
                    return self._send_json({"error": f"nothing to {src}"},
                                           400)
                label, snap = h[src].pop()
                try:
                    with open(yml, encoding="utf-8") as f:
                        h[dst].append((label, f.read()))
                except OSError:
                    pass
                with open(yml, "w", encoding="utf-8") as f:
                    f.write(snap)
                from sw2robot.exporter.export import build
                try:
                    build(cls.pkg_dir, config_path=yml, check_geometry=False)
                except Exception as e:
                    return self._send_json(
                        {"error": f"rebuild failed: {e}"}, 500)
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
        except Exception as e:
            print(f"[sw2robot.web] {self.path}: {e!r}")
            try:
                self.send_error(500, str(e))
            except Exception:
                pass

    def log_message(self, fmt, *args):   # quiet; errors print above
        pass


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
                return socketserver.ThreadingTCPServer(("", port), handler), port
            except OSError as e:
                last = e
                time.sleep(0.3)
    for p in range(port, port + tries):
        try:
            return socketserver.ThreadingTCPServer(("", p), handler), p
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
            return socketserver.ThreadingTCPServer(("", port), handler), port
        except OSError as e:
            raise PortInUse(
                f"port {port} is already in use ({e}); nothing was served. "
                f"Something else is answering there -- stop it, pick another "
                f"--port, or omit --port to take the next free one."
            ) from e
    if wait_first is None:
        wait_first = 8.0 if reclaim_port else 0.0
    return _bind_free_port(handler, port, wait_first=wait_first)


def serve(package_dir=None, root_dir=None, port=None, open_browser=True,
          reclaim_port=False):
    """Serve the editor.  ``port=None`` means "pick one": DEFAULT_PORT, walking
    forward if it is busy.  A number means THAT port, or PortInUse."""
    global BOUND_PORT
    explicit_port = port is not None
    if not explicit_port:
        port = DEFAULT_PORT
    import atexit
    import signal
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
                with open(verfile, "w", encoding="utf-8") as f:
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
    args = ap.parse_args()
    try:
        serve(args.package_dir, root_dir=args.root, port=args.port,
              open_browser=not args.no_browser, reclaim_port=args.reclaim_port)
    except PortInUse as e:
        raise SystemExit(f"[sw2robot.web] {e}") from None


if __name__ == "__main__":
    main()
