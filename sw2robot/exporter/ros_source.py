"""Resolving the file references of the source package.

Split out of :mod:`sw2robot.exporter.ros_export`, which still exports every
name here: a URDF ``package://`` or relative reference to a file of the
package being exported, and the mesh sources of its ``<visual>`` /
``<collision>`` blocks.
"""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET

from .collision import is_configured_collision
from .package_file import PackageFileError
from .ros_mesh import _CONVERTIBLE, mesh_scale


def _own_pkg_names(pkg_dir):
    """The names by which the opened package may refer to its OWN meshes: the
    ROS manifest ``<name>`` (authoritative) plus the directory basename (a
    fallback / second accepted alias).  A ``package://<name>/...`` ref counts as
    ours only when ``<name>`` is one of these."""
    names = {os.path.basename(os.path.normpath(pkg_dir))}
    mani = os.path.join(pkg_dir, "package.xml")
    try:
        n = ET.parse(mani).getroot().findtext("name")
    except FileNotFoundError:
        return names
    except (OSError, ET.ParseError) as e:
        # without the manifest's name, refs to our own meshes would be
        # taken for another package's
        raise PackageFileError(mani, e) from e
    if n and n.strip():
        names.add(n.strip())
    return names


def _resolve_package_file(pkg_dir, ref, own_pkgs=None):
    """``(rel, source_path)`` for a file ref of the opened package's own, or
    ``(None, None)`` when the ref points outside it; ``rel`` is the path
    within the package (``/``-separated) and ``source_path`` the file on disk.

    Resolve the ref to a path-within-the-package, preserving subdirectories:
      - package://<pkg>/<rest>      -> <rest>  (a URDF opened for re-export)
      - relative '../meshes/x.dae'  -> 'meshes/x.dae'  (the CAD working URDF)
    Other schemes (http://, file://) are external -- left untouched.  A
    ``package://<pkg>`` ref is only treated as ours when ``<pkg>`` is in
    ``own_pkgs`` (the opened package's names); a ref to ANOTHER ROS package is an
    external dependency and is left as-is even if a same-named file happens to
    exist here.  The one place that decides which refs of a URDF name the
    package's own files: meshes (:func:`_resolve_mesh`) and material textures
    (:func:`_ship_textures`) both ask it.
    """
    if not ref:
        return None, None
    ref = ref.replace("\\", "/")           # tolerate Windows-style separators
    root = os.path.normpath(pkg_dir)
    if "://" in ref:
        if not ref.startswith("package://"):
            return None, None
        ref_pkg, _, rel = ref.split("://", 1)[1].partition("/")
        if own_pkgs is not None and ref_pkg not in own_pkgs:
            return None, None              # another package's file -- leave it
        base_dir = root                    # package:// is relative to the pkg root
    else:
        if ref.startswith("/") or re.match(r"^[A-Za-z]:", ref):
            return None, None              # absolute path -> external, leave it
        rel = ref                          # keep '../' so the escape check is real
        base_dir = os.path.join(root, "urdf")   # the CAD/working URDF lives here
    src = os.path.normpath(os.path.join(base_dir, *rel.split("/")))
    try:
        escapes = os.path.commonpath([root, src]) != root
    except ValueError:                     # different drive (Windows) -> external
        escapes = True
    if escapes:
        return None, None                  # a '..' escaping the package -> external
    return os.path.relpath(src, root).replace(os.sep, "/"), src


def _resolve_mesh(pkg_dir, ref, own_pkgs=None):
    """``(base, source_path, ext)`` for a URDF mesh ref, or ``(None, ...)`` when it
    is not one of our convertible meshes; ``source_path`` is None if the file is
    missing.  Which refs are ours is :func:`_resolve_package_file`'s answer.
    """
    rel, src = _resolve_package_file(pkg_dir, ref, own_pkgs=own_pkgs)
    if rel is None:
        return None, None, None
    base, ext = os.path.splitext(os.path.basename(rel))
    if ext.lower() not in _CONVERTIBLE:
        return None, None, None
    if not os.path.exists(src):
        # the URDF may name one extension while only the other was produced
        # (a sub-assembly composed to .glb, say); accept whichever exists
        stem = os.path.splitext(src)[0]
        for alt_ext in _CONVERTIBLE:
            if os.path.exists(stem + alt_ext):
                src = stem + alt_ext
                break
        else:
            # external refs were already returned above; reaching here means an
            # OWN mesh (relative, or package:// matching own_pkg) is missing -- a
            # real error the caller surfaces as 'no source mesh'
            return base, None, ext
    return base, src, ext


def _iter_sources(root, pkg_dir, own_pkgs, contexts, skip_configured=False,
                  scaled=False):
    """Yield the resolved source-mesh path for every convertible ``<mesh>`` under
    the given URDF ``contexts`` (``'visual'`` / ``'collision'``) -- used to warm
    the mesh cache (load + measure + convert) in parallel before the serial
    passes.  External/missing refs are skipped (they have no local source), and
    with ``skip_configured`` so are the collisions the joint config's
    ``collision:`` set (a global collision mode leaves those alone).  With
    ``scaled``, each item is ``(src, mesh_scale(mesh))`` instead."""
    for link in root.findall("link"):
        for ctx in contexts:
            for block in link.findall(ctx):
                if skip_configured and is_configured_collision(block):
                    continue
                for mesh in block.iter("mesh"):
                    _b, src, _e = _resolve_mesh(pkg_dir, mesh.get("filename"),
                                                own_pkgs=own_pkgs)
                    if src is not None:
                        yield (src, mesh_scale(mesh)) if scaled else src
