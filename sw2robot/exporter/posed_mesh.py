"""The shape of a sub-assembly kept whole, with its parts where the robot
has them.

The extract writes one mesh per (file, configuration), and a sub-assembly's
shows its parts where its own document puts them.  A flexible instance poses
them elsewhere in the robot: a bent arm kept whole would be drawn straight,
while :class:`~.mass_model.MassModel` weighs it bent.

:func:`pose_whole_instances` gives such an instance a mesh of its own, made
from its parts' meshes at the poses of
:meth:`~.instance_tree.InstanceNode.placed_parts`.  It replaces the
component's ``mesh_file``, so everything made from that file (the visual, the
collision shapes, the ROS, MuJoCo and Isaac packages, a mirrored limb) shows
the parts where they are.  An instance whose parts sit where its document
puts them keeps the file's mesh.

When the shape cannot be made, the file's mesh stays and the build report
says why.
"""

from __future__ import annotations

import hashlib
import os
import posixpath
import re

import numpy as np

from sw2robot._cached_file import make_once, write_bytes

from . import report
from .instance_tree import instances_subassembly
from .state import package_path
from .write_failure import raise_if_not_written

# A part is drawn elsewhere when a matrix entry of its pose (metres, and
# rotation-matrix entries) differs by more than this from its document's.
# Finer differences are below what the meshes' tessellation shows.
SHAPE_TOL = 1e-4

# A part posed farther than this from its instance (m) has no pose a robot's
# sub-assembly can have: the CAD lost it (an unsolved part flung away).
MAX_REACH = 50.0

_POSED = "__posed_"
_DIGEST_CHARS = 10
_POSED_STEM = re.compile(rf"(.+){_POSED}[0-9a-f]{{{_DIGEST_CHARS}}}")


def file_mesh_stem(stem):
    """The name of the extract's mesh that a posed mesh stands in for.

    Parameters
    ----------
    stem : str
        A mesh file's base name without its extension.

    Returns
    -------
    str
        ``stem`` without the suffix :func:`pose_whole_instances` adds; any
        other name is returned as it is.
    """
    match = _POSED_STEM.fullmatch(stem)
    return match.group(1) if match else stem


def _why_not(node, parts, tree, mass):
    """Why the instance's shape cannot be made from its parts, or None."""
    far = max(parts, key=lambda p: np.linalg.norm(p.posed[:3, 3]))
    distance = float(np.linalg.norm(far.posed[:3, 3]))
    if distance > MAX_REACH:
        return (f"the CAD poses its part '{far.node.path}' {distance:.4g} m "
                "away from it")
    if mass.unmatched(node) and not tree.in_recorded_configuration(node):
        return ("its file is used in several configurations and its "
                "SolidWorks mass properties match no arrangement of the "
                "parts the extract recorded for the file, so they are "
                "another configuration's; extract the assembly again to "
                "record each configuration")
    missing = [p.node.path for p in parts
               if not p.mesh_file and p.node.record_mass != 0.0]
    if missing:
        return (f"{len(missing)} of its parts have no mesh ("
                + ", ".join(repr(path) for path in missing[:3])
                + (", ..." if len(missing) > 3 else "") + ")")
    return None


class _Unreadable(Exception):
    """A part's mesh file that no reader takes."""


class _PartMeshes:
    """The part meshes of one package, each read once."""

    def __init__(self, pkg_dir):
        self.pkg_dir = pkg_dir
        self._meshes = {}
        self._digests = {}

    def path(self, mesh_file):
        return package_path(self.pkg_dir, mesh_file)

    def digest(self, mesh_file):
        """The SHA-256 of the file's bytes."""
        if mesh_file not in self._digests:
            try:
                with open(self.path(mesh_file), "rb") as f:
                    self._digests[mesh_file] = hashlib.file_digest(
                        f, "sha256").digest()
            except OSError as e:
                # a read, not a write: it must not stop the build as an
                # output that could not be written
                raise _Unreadable(
                    f"the mesh {mesh_file!r} of one of its parts cannot be "
                    f"read ({type(e).__name__}: {e})") from e
        return self._digests[mesh_file]

    def placed(self, part):
        """A copy of the part's mesh (metres) at its pose in the instance."""
        from .ros_export import _load_mesh_metres

        if part.mesh_file not in self._meshes:
            try:
                self._meshes[part.mesh_file] = _load_mesh_metres(
                    self.path(part.mesh_file))
            except Exception as e:      # each format's reader has its own
                raise _Unreadable(
                    f"the mesh of its part '{part.node.name}' cannot be read "
                    f"({type(e).__name__}: {e})") from e
        mesh = self._meshes[part.mesh_file].copy()
        mesh.apply_transform(part.posed)
        return mesh


def _posed_mesh(mesh_file, parts, meshes, meshes_dir):
    """Write (or reuse) the mesh of ``parts`` at their poses.

    The name holds a digest of every part mesh's bytes and pose, so
    instances posed alike share one file and a re-extracted part or another
    pose never reuses it.

    Returns
    -------
    str
        The mesh, relative to the package.
    """
    import trimesh

    from .mesh import mesh_out_path

    key = hashlib.sha256()
    for part in parts:
        key.update(meshes.digest(part.mesh_file))
        # + 0.0: a rounded -0.0 is 0.0
        key.update((np.round(part.posed, 9) + 0.0).astype("<f8").tobytes())
    stem = posixpath.splitext(posixpath.basename(
        mesh_file.replace("\\", "/")))[0]
    out = mesh_out_path(
        meshes_dir, f"{stem}{_POSED}{key.hexdigest()[:_DIGEST_CHARS]}", ".glb")
    def write(tmp):
        whole = trimesh.util.concatenate(
            [meshes.placed(p) for p in parts])
        whole.units = "meter"
        write_bytes(tmp, whole.export(file_type="glb"))

    make_once(out, write)
    return posixpath.join("meshes", os.path.basename(out))


def pose_whole_instances(comps, tree, mass, meshes_dir):
    """Draw each sub-assembly kept whole with its parts where the robot has
    them.

    An opposite-hand configuration keeps its file's mesh: that mesh is
    exported in the configuration, and the graph's parts, those of the
    configuration it mirrors, only look posed apart (see
    :meth:`~.mass_model.MassModel.opposite_hand`).  One nested in an
    instance that has moved is placed as a whole for the same reason.

    The parts the robot hides are left out, unless it hides them all.

    Parameters
    ----------
    comps : list of Component
        The build's components; ``mesh_file`` of a kept-whole instance
        posed apart from its document changes in place.
    tree : InstanceTree
        The graph's instance tree.
    mass : MassModel
        Mass properties of that tree.
    meshes_dir : str
        The package's ``meshes`` folder; the shapes are written there.
    """
    meshes = _PartMeshes(os.path.dirname(meshes_dir))
    for c in comps:
        if not instances_subassembly(c) or c.frame_only or not c.mesh_file:
            continue
        node = tree.find(c.name)
        if node is None or not node.children or mass.opposite_hand(node):
            continue
        placed = node.placed_parts(whole=mass.opposite_hand)
        # a shown instance whose parts are all hidden is still drawn, from
        # every part: the graph does not tell which of them its own document
        # hides, and so leaves out of the file's mesh
        parts = [p for p in placed if not p.hidden] or placed
        moved = [p for p in parts if p.mesh_file and p.moved(SHAPE_TOL)]
        if not moved:
            continue
        why = _why_not(node, parts, tree, mass)
        if why is None:
            drawn = [p for p in parts if p.mesh_file]
            try:
                c.mesh_file = _posed_mesh(c.mesh_file, drawn, meshes,
                                          meshes_dir)
            except _Unreadable as e:
                why = str(e)
            except OSError as e:
                # a shape that cannot be written stops the build, as any
                # output file does (see write_failure)
                raise_if_not_written(e, "posing a sub-assembly mesh",
                                     meshes_dir)
                raise
        if why is not None:
            report.note(
                "cad",
                f"sub-assembly '{c.name}' is drawn as its own document has "
                f"it, though the robot poses {len(moved)} of its parts "
                f"elsewhere: {why}", subject=c.link_name)
            continue
        print(f"      sub-assembly '{c.name}' is posed apart from its "
              f"document; kept whole, {len(moved)} of its {len(parts)} parts "
              "are drawn where the robot has them")
