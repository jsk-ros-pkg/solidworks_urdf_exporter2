"""Convert CAD meshes to what the page can read."""
import logging
import os
import threading

from ..._cached_file import make_once

logger = logging.getLogger(__name__)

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


def _glb_is_current(src):
    """Whether ``<src>.glb`` exists and is not older than ``src``."""
    cache = src + ".glb"
    return os.path.exists(cache) \
        and os.path.getmtime(cache) >= os.path.getmtime(src)


def _convert_3dxml_to_glb(src):
    """3DXML (SolidWorks, mm) -> GLB (metres), cached as ``<src>.glb``.

    The page's request and the background conversion may ask for one file at
    once: it is converted once and both get the whole file."""
    def write(tmp):
        print(f"[sw2robot.web] converting {os.path.basename(src)} -> glb ...")
        import trimesh
        mesh = _to_single_mesh(trimesh.load(src))
        mesh.apply_scale(0.001)
        mesh.units = "meter"
        mesh.export(tmp, file_type="glb")

    return make_once(src + ".glb", write,
                     fresh=lambda _cache: _glb_is_current(src))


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
                        if not _glb_is_current(src):
                            _convert_3dxml_to_glb(src)
                            n += 1
                    except Exception as e:
                        logger.warning(f"[sw2robot.web] preconvert {f}: {e!r}")
        if n:
            print(f"[sw2robot.web] preconverted {n} meshes to glb")
    threading.Thread(target=run, daemon=True).start()
