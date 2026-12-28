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
puts them keeps the file's mesh, less the parts the robot hides or
``exclude:`` takes out.

When the shape cannot be made, the file's mesh stays and the build report
says why.
"""

from __future__ import annotations

import hashlib
import os
import posixpath
import re
from dataclasses import dataclass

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


def file_digest(path):
    """The SHA-256 of the file's bytes (``bytes``); raises ``OSError``."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


def derived_mesh_path(meshes_dir, source_mesh, tag, key):
    """Where a ``.glb`` made from the mesh ``source_mesh`` goes:
    ``meshes_dir/<source stem><tag><digest>.glb``.

    This is THE name of a mesh derived from another one: ``key`` (a hashlib
    object) holds the source's content and everything else the result
    depends on, so a different source (another saved configuration, a CAD
    edit) gets its own file and a file once made is never stale."""
    from .mesh import mesh_out_path

    stem = posixpath.splitext(posixpath.basename(
        str(source_mesh).replace("\\", "/")))[0]
    return mesh_out_path(
        meshes_dir, f"{stem}{tag}{key.hexdigest()[:_DIGEST_CHARS]}", ".glb")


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
    return _other_configuration(node, tree, mass) or _no_mesh(parts)


def _other_configuration(node, tree, mass):
    """Why the parts recorded for the instance's file may be those of
    another configuration, or None."""
    if mass.unmatched(node) and not tree.in_recorded_configuration(node):
        return ("its file is used in several configurations and its "
                "SolidWorks mass properties match no arrangement of the "
                "parts the extract recorded for the file, so they are "
                "another configuration's; extract the assembly again to "
                "record each configuration")
    return None


def _no_mesh(parts):
    """Which of ``parts`` weigh something but have no mesh, or None."""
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
                self._digests[mesh_file] = file_digest(self.path(mesh_file))
            except OSError as e:
                # a read, not a write: it must not stop the build as an
                # output that could not be written
                raise _Unreadable(
                    f"the mesh {mesh_file!r} of one of its parts cannot be "
                    f"read ({type(e).__name__}: {e})") from e
        return self._digests[mesh_file]

    def _read(self, mesh_file, what):
        """The mesh (metres) of the file, read once."""
        from .ros_export import _load_mesh_metres

        if mesh_file not in self._meshes:
            try:
                self._meshes[mesh_file] = _load_mesh_metres(
                    self.path(mesh_file))
            except Exception as e:      # each format's reader has its own
                raise _Unreadable(
                    f"{what} cannot be read ({type(e).__name__}: {e})") from e
        return self._meshes[mesh_file]

    def placed(self, part, pose=None):
        """A copy of the part's mesh (metres) at its pose in the instance,
        or at ``pose``."""
        mesh = self._read(part.mesh_file,
                          f"the mesh of its part '{part.node.name}'").copy()
        mesh.apply_transform(part.posed if pose is None else pose)
        return mesh

    def whole(self, mesh_file):
        """The mesh (metres) of a kept-whole instance's file, as read."""
        return self._read(mesh_file, f"its file's mesh {mesh_file!r}")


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

    key = hashlib.sha256()
    for part in parts:
        key.update(meshes.digest(part.mesh_file))
        # + 0.0: a rounded -0.0 is 0.0
        key.update((np.round(part.posed, 9) + 0.0).astype("<f8").tobytes())
    out = derived_mesh_path(meshes_dir, mesh_file, _POSED, key)
    def write(tmp):
        whole = trimesh.util.concatenate(
            [meshes.placed(p) for p in parts])
        whole.units = "meter"
        write_bytes(tmp, whole.export(file_type="glb"))

    make_once(out, write)
    return posixpath.join("meshes", os.path.basename(out))


# A vertex of a part's mesh, placed in the instance, is one of the
# file's mesh when it lies this close (m).  The file's mesh and the part
# meshes are the same tessellation; this only absorbs the rounding of the
# poses and of the units (a .3dxml is in mm).
MATCH_TOL = 1e-5


class _PartlyFound(Exception):
    """A part to leave out only some of whose triangles the file's mesh has."""


def _corner_ids(vertices):
    """An id per vertex, alike for vertices at one point."""
    return np.unique(np.round(vertices, 12) + 0.0, axis=0,
                     return_inverse=True)[1].reshape(-1)


def _rows(keys):
    """Each row of an int array as one comparable value."""
    keys = np.ascontiguousarray(keys, dtype="<i8")
    return keys.view(np.dtype((np.void, keys.itemsize * keys.shape[1]))
                     ).reshape(-1)


class _Triangles:
    """The triangles of a file's mesh, to find those of its parts in.

    Triangles are compared by their corners, in any order.  Each triangle of
    a part takes one triangle of the mesh, one facing the same way first, so
    two parts sharing a coincident triangle each find theirs.
    """

    def __init__(self, whole):
        from scipy.spatial import cKDTree

        self.whole = whole
        ids = _corner_ids(whole.vertices)
        self._corners = cKDTree(
            np.asarray(whole.vertices)[np.unique(ids, return_index=True)[1]])
        self._rows = _rows(np.sort(ids[whole.faces], axis=1))
        self.taken = np.zeros(len(whole.faces), dtype=bool)

    def take(self, part):
        """Find and take the triangles of ``part`` (same frame and unit).

        Degenerate triangles of ``part`` (two corners at one point) are not
        looked for.

        Returns
        -------
        found : numpy.ndarray of int
            The faces of the file's mesh that are ``part``'s triangles.
        total : int
            How many triangles of ``part`` were looked for.
        """
        own = _corner_ids(part.vertices)[part.faces]
        proper = ((own[:, 0] != own[:, 1]) & (own[:, 1] != own[:, 2])
                  & (own[:, 0] != own[:, 2]))
        distance, nearest = self._corners.query(
            part.vertices, distance_upper_bound=MATCH_TOL)
        nearest = np.where(np.isfinite(distance), nearest, -1)
        keys = np.sort(nearest[part.faces], axis=1)
        looked = np.flatnonzero(proper & (keys[:, 0] >= 0))
        rows = _rows(keys[looked])
        candidates = {}
        for face in np.flatnonzero(np.isin(self._rows, rows) & ~self.taken):
            candidates.setdefault(self._rows[face].tobytes(),
                                  []).append(face)
        normals = self.whole.face_normals
        part_normals = part.face_normals
        found = []
        for face, row in zip(looked, rows):
            faces = candidates.get(row.tobytes())
            if not faces:
                continue
            same = [i for i, f in enumerate(faces)
                    if normals[f] @ part_normals[face] > 0]
            found.append(faces.pop(same[0] if same else 0))
        found = np.asarray(found, dtype=int)
        self.taken[found] = True
        return found, int(proper.sum())


def _file_mesh_without(c, gone, meshes, meshes_dir):
    """The file's mesh of a kept-whole instance none of whose shown parts
    moved, less the triangles of the parts the shape leaves out.

    The file's mesh is what the sub-assembly's own document shows, which the
    graph does not always tell (a part that document hides is in no list).
    So the shape is not made again from the shown parts: the triangles of
    each part in ``gone`` (one the robot hides, or one ``exclude:`` takes
    out), placed where the document has the part, are taken out of the
    file's mesh, and everything else, with its colours, stays.

    Returns
    -------
    str
        The mesh, relative to the package: ``c.mesh_file`` itself when no
        such triangles are in it (its own document hides the parts too),
        else a new one without them.

    Raises
    ------
    _PartlyFound
        When only some of a part's triangles are in the file's mesh
        (another tessellation or configuration), or a part with mass has no
        mesh to look for: what the file's mesh holds of it cannot be told
        apart from the rest.
    _Unreadable
        When the file's mesh or the mesh of a part in ``gone`` cannot be
        read.
    """
    missing = _no_mesh(gone)
    if missing:
        raise _PartlyFound(missing)
    triangles = _Triangles(meshes.whole(c.mesh_file))
    partly = []
    for part in gone:
        if not part.mesh_file:
            continue
        found, total = triangles.take(meshes.placed(part, part.document))
        if 0 < len(found) < total:
            partly.append(f"'{part.node.path}' ({len(found)} of its {total} "
                          "triangles)")
    if partly:
        raise _PartlyFound(
            "the file's mesh holds only some of the triangles of its part(s) "
             + ", ".join(partly))
    removed = triangles.taken
    if not removed.any():
        return c.mesh_file

    key = hashlib.sha256(meshes.digest(c.mesh_file))
    key.update(np.flatnonzero(removed).astype("<i8").tobytes())
    out = derived_mesh_path(meshes_dir, c.mesh_file, _POSED, key)

    def write(tmp):
        kept = triangles.whole.copy()
        kept.update_faces(~removed)
        kept.remove_unreferenced_vertices()
        kept.units = "meter"
        write_bytes(tmp, kept.export(file_type="glb"))

    make_once(out, write)
    return posixpath.join("meshes", os.path.basename(out))


@dataclass(frozen=True)
class DrawnParts:
    """How the shape of a kept-whole instance is made.

    Attributes
    ----------
    parts : list of PlacedPart
        The parts it shows.  A shown instance whose parts are all hidden is
        still drawn, from every part: the graph does not tell which of them
        its own document hides, and so leaves out of the file's mesh.
    moved : list of PlacedPart
        Those of ``parts`` with a mesh that the robot poses apart from the
        documents.
    hidden : list of PlacedPart
        The parts the robot hides, left out of the shape.
    excluded : list of PlacedPart
        The parts ``exclude:`` takes out.
    """

    parts: list
    moved: list
    hidden: list
    excluded: list

    @property
    def gone(self):
        """list of PlacedPart : Every part the shape leaves out."""
        return self.hidden + self.excluded

    @property
    def as_file(self):
        """bool : The file's mesh is the shape as it is."""
        return not self.moved and not self.gone


def drawn_parts(node, mass, left_out=()):
    """Which parts a kept-whole instance shows, which of them the robot
    poses apart, and which it leaves out.

    The one decision how the instance's shape is made: the file's mesh as it
    is when it shows every part and none of them moved; the file's mesh less
    the triangles of the parts left out (see :func:`_file_mesh_without`)
    when no shown part moved; else made from the parts shown.

    Parameters
    ----------
    node : InstanceNode
        The instance.
    mass : MassModel
        Mass properties of its tree.
    left_out : collection of str, optional
        Instance paths ``exclude:`` takes out of it.

    Returns
    -------
    DrawnParts
    """
    placed = node.placed_parts(whole=mass.opposite_hand, left_out=left_out)
    kept = {p.node.path for p in placed}
    excluded = ([p for p in node.placed_parts(whole=mass.opposite_hand)
                 if p.node.path not in kept]
                if node.topmost(left_out) else [])
    hidden = [p for p in placed if p.hidden]
    if len(hidden) == len(placed):
        hidden = []
    parts = [p for p in placed if not p.hidden] if hidden else placed
    moved = [p for p in parts if p.mesh_file and p.moved(SHAPE_TOL)]
    return DrawnParts(parts, moved, hidden, excluded)


def why_not_without(node, left_out, tree, mass):
    """Why the parts ``exclude:`` names cannot be taken out of a kept-whole
    instance's shape and mass, or None.

    Parameters
    ----------
    node : InstanceNode
        The instance.
    left_out : collection of str
        Instance paths to take out of it.
    tree : InstanceTree
        The graph's instance tree.
    mass : MassModel
        Mass properties of that tree.

    Returns
    -------
    str or None
    """
    drawn = drawn_parts(node, mass, left_out)
    if drawn.moved:
        return _why_not(node, drawn.parts, tree, mass)
    return (_other_configuration(node, tree, mass)
            or _no_mesh(drawn.excluded))


def pose_whole_instances(comps, tree, mass, meshes_dir, left_out=frozenset()):
    """Draw each sub-assembly kept whole with its parts where the robot has
    them.

    An opposite-hand configuration keeps its file's mesh: that mesh is
    exported in the configuration, and the graph's parts, those of the
    configuration it mirrors, only look posed apart (see
    :meth:`~.mass_model.MassModel.opposite_hand`).  One nested in an
    instance that has moved is placed as a whole for the same reason.

    The parts the robot hides are left out, unless it hides them all, and so
    are the parts ``exclude:`` takes out, whether or not a shown part moved
    (see :func:`drawn_parts`).  When none moved, they are taken out of the
    file's mesh (see :func:`_file_mesh_without`).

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
    left_out : collection of str, optional
        Instance paths ``exclude:`` takes out of instances kept whole
        (``modelparts.expand.parts_left_out``); such an instance is drawn
        without them.
    """
    meshes = _PartMeshes(os.path.dirname(meshes_dir))
    for c in comps:
        if not instances_subassembly(c) or c.frame_only or not c.mesh_file:
            continue
        node = tree.find(c.name)
        if node is None or not node.children or mass.opposite_hand(node):
            continue
        drawn = drawn_parts(node, mass, left_out)
        if drawn.as_file:
            continue
        apart = " and ".join(
            f"{verb} {len(some)} of its parts{where}" for verb, some, where in (
                ("poses", drawn.moved, " elsewhere"),
                ("hides", drawn.hidden, ""),
                ("leaves out", drawn.excluded, " (exclude:)")) if some)
        file_mesh = c.mesh_file
        why = (_why_not(node, drawn.parts, tree, mass) if drawn.moved
               else None)
        if why is None:
            try:
                c.mesh_file = (
                    _posed_mesh(c.mesh_file,
                                [p for p in drawn.parts if p.mesh_file],
                                meshes, meshes_dir)
                    if drawn.moved else
                    _file_mesh_without(c, drawn.gone, meshes, meshes_dir))
            except (_Unreadable, _PartlyFound) as e:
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
                f"it, though the robot {apart}: {why}", subject=c.link_name)
            continue
        if not drawn.moved:
            if c.mesh_file != file_mesh:
                print(f"      sub-assembly '{c.name}': the robot {apart}; "
                      "kept whole, they are taken out of its file's mesh")
            continue
        print(f"      sub-assembly '{c.name}' is drawn apart from its "
              f"document (the robot {apart}); kept whole, its "
              f"{len(drawn.parts)} shown parts are drawn where the robot has "
              "them")
