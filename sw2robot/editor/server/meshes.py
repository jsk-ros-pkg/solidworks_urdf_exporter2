"""Convert CAD meshes to what the page can read."""
import logging
import os
import threading

from ..._cached_file import make_keyed, write_bytes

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


# what the conversion below writes: raise it when it changes the result, so
# a ``.glb`` of an earlier conversion is made again
_GLB_VERSION = 1
_GLB_INPUTS = ("3dxml->glb", _GLB_VERSION)


def _convert_3dxml_to_glb(src, made=None):
    """3DXML (SolidWorks, mm) -> GLB (metres), cached as ``<src>.glb``.

    The page's request and the background conversion may ask for one file at
    once: it is converted once and both get the whole file.  The cache is
    used again only while ``src``'s content and the conversion are the same
    (:func:`~sw2robot._cached_file.make_keyed`), not by comparing times: a
    source replaced by an older file (another saved configuration put back)
    has an older time than the cache of the one before."""
    def write(tmp):
        print(f"[sw2robot.web] converting {os.path.basename(src)} -> glb ...")
        import trimesh

        from sw2robot.exporter.pbr import mesh_to_glb
        mesh = _to_single_mesh(trimesh.load(src))
        mesh.apply_scale(0.001)
        mesh.units = "meter"
        write_bytes(tmp, mesh_to_glb(mesh))
        if made is not None:
            made.append(src)

    return make_keyed(src + ".glb", write, sources=[src], values=_GLB_INPUTS)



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
                        made = []
                        _convert_3dxml_to_glb(src, made)
                        n += len(made)
                    except Exception as e:
                        logger.warning(f"[sw2robot.web] preconvert {f}: {e!r}")
        if n:
            print(f"[sw2robot.web] preconverted {n} meshes to glb")
    threading.Thread(target=run, daemon=True).start()
