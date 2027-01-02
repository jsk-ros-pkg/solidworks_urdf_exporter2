"""One walk of a graph's sub-assembly instance tree.

A ``graph.json`` lists the top-level components and, per sub-assembly file,
that file's own components (``subassemblies``).  The parts of the robot are
the nodes of the tree those form: a top-level component, the components of the
sub-assembly it instances, theirs, and so on.  Each node is named by its full
nested path (``"leg-1/servo-2/horn-1"``) and posed either by the extract's
as-posed ``deep_worlds`` transform or, where the graph has none, by composing
the instance chain.

:class:`InstanceTree` walks that tree once and keeps, for every node, its
path, parent, record, local and world transform, hidden flags and the link
names an expanded build gives it.  It only reads the graph.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np


def _field(record, key, default=None):
    """A field of a graph record, whether a pydantic model or a plain dict.

    Parameters
    ----------
    record : pydantic.BaseModel or Mapping
        A ``GraphState``, ``SubGraph`` or ``ComponentState``, or the same
        record as loaded from ``graph.json`` with :func:`json.load`.
    key : str
        The field name.
    default : object
        Returned when the field is missing or None.

    Returns
    -------
    object
        The field's value, or ``default``.
    """
    if isinstance(record, Mapping):
        value = record.get(key)
    else:
        value = getattr(record, key, None)
    return default if value is None else value


def _matrix(values):
    return np.array(values, float).reshape(4, 4)


def instances_subassembly(record):
    """Whether a component instances a sub-assembly file.

    The one reading of a component's sub-assembly flag, for every record
    the tree is built from and for the build's own components (an extract
    in progress, or a build's link list) that have no tree yet.

    Parameters
    ----------
    record : object or Mapping
        A ``ComponentState``, its ``graph.json`` dict, or a build
        ``Component``.

    Returns
    -------
    bool
        The record is flagged ``is_subassembly``.
    """
    return bool(_field(record, "is_subassembly", False))


def instanced_file(record):
    """The sub-assembly file a component instances.

    Parameters
    ----------
    record : object or Mapping
        As for :func:`instances_subassembly`.

    Returns
    -------
    str or None
        The record's ``part_path`` when it is flagged a sub-assembly and
        names a file; None for a part, or an instance with no file.
    """
    path = _field(record, "part_path")
    return path if path and instances_subassembly(record) else None


# between a file and a configuration in a ``subassemblies`` key; no Windows
# file name can hold it
_CONFIGURATION_MARK = "|"


def subgraph_key(part_path, configuration=None):
    """The ``subassemblies`` key of a file's internals in a configuration.

    Parameters
    ----------
    part_path : str
    configuration : str, optional
        None for the configuration of the file's first instance, the one an
        extract stores under the path alone.

    Returns
    -------
    str
    """
    if not configuration:
        return part_path
    return f"{part_path}{_CONFIGURATION_MARK}{configuration}"


def split_subgraph_key(key):
    """The file and the configuration a :func:`subgraph_key` names.

    Parameters
    ----------
    key : str

    Returns
    -------
    tuple
        ``(part_path, configuration)``; the configuration is None for a key
        that is the path alone.
    """
    part_path, _mark, configuration = key.partition(_CONFIGURATION_MARK)
    return part_path, configuration or None


def subgraph_key_of(subassemblies, record):
    """The ``subassemblies`` key holding a component's internals.

    Parameters
    ----------
    subassemblies : Mapping
        The graph's ``subassemblies``, or another mapping with its keys.
    record : object or Mapping
        Anything with a ``part_path`` and a ``configuration``.

    Returns
    -------
    str or None
        The key of the component's own configuration when there is one, else
        its file's; None when neither is a key.
    """
    part_path = _field(record, "part_path")
    if not part_path:
        return None
    own = subgraph_key(part_path, _field(record, "configuration"))
    if own in subassemblies:
        return own
    return part_path if part_path in subassemblies else None


def find_subgraph(subassemblies, record):
    """The internals of the file a component instances, in the component's
    configuration.

    Parameters
    ----------
    subassemblies : Mapping
        The graph's ``subassemblies``.
    record : object or Mapping
        Anything with a ``part_path`` and a ``configuration``.

    Returns
    -------
    SubGraph or dict or None
        An extract that did not read this configuration (an older one) gives
        the one it read; None when it read none.
    """
    key = subgraph_key_of(subassemblies, record)
    return None if key is None else subassemblies[key]


def _origin_of(level):
    """The level's recorded origin mates as :class:`OriginMates`, or None."""
    origin = _field(level, "origin")
    if origin is None:
        return None
    from .state import OriginMates
    if isinstance(origin, Mapping):
        origin = OriginMates.model_validate(origin)
    return origin


def origin_held(level):
    """The parts one assembly level's recorded origin mates hold rigidly.

    The level's origin is analysed as a body of its own: a part's mates to
    it go through the same mate analysis as those between two parts, and
    the part is held when that analysis leaves it no motion (one plane mate
    leaves three).  Mates the analysis does not model hold nothing.  A part
    with a limit mate to the origin moves along it, so it is not held.  A
    part with a mate to a component the level does not list
    (``unresolved``) is not held by that mate: see :func:`origin_unread`.

    Parameters
    ----------
    level : GraphState or SubGraph or dict
        The top-level graph or one sub-assembly's sub-graph.

    Returns
    -------
    frozenset of str or None
        The held parts' names; None when the level has no recorded origin
        mates (older extracts), where ``ground`` is all there is.
    """
    origin = _origin_of(level)
    if origin is None:
        return None
    # lazy: the instance tree is read by much that needs no mate analysis
    from .mate_relation import mate_relation
    from .modelparts.records import _edge_rec
    held = set()
    for e in origin.edges:
        basis = mate_relation(_edge_rec(e, level=level)).basis
        if basis is not None and basis.shape[1] == 0:
            held.add(e.a)
    limited = {n for lj in origin.limit_joints for n in (lj.a, lj.b)}
    return frozenset(held - limited)


def origin_unread(level):
    """The parts of one level that count as mated to the assembly itself
    only through a mate that was not read.

    These are the parts ``unresolved`` names (a mate to a component the
    level does not list) that the recorded origin mates do not hold
    (:func:`origin_held`) and that have no limit mate to the origin.  They
    are treated as ``ground`` treated them before the origin mates were
    recorded: each can hold its level (:func:`level_anchors`), but none is
    locked over the mates of a pair (see :func:`origin_locked`).

    Parameters
    ----------
    level : GraphState or SubGraph or dict
        The top-level graph or one sub-assembly's sub-graph.

    Returns
    -------
    frozenset of str
        Their names; empty when the level has no recorded origin mates.
    """
    origin = _origin_of(level)
    if origin is None:
        return frozenset()
    limited = {n for lj in origin.limit_joints for n in (lj.a, lj.b)}
    return frozenset(origin.unresolved) - limited - origin_held(level)


def origin_locked(level):
    """The parts of one level that are rigid with its origin, and so
    locked together over any mates they have: the parts the recorded origin
    mates hold (:func:`origin_held`) and those Fixed in SolidWorks.

    Parameters
    ----------
    level : GraphState or SubGraph or dict
        The top-level graph or one sub-assembly's sub-graph.

    Returns
    -------
    tuple of str or None
        Their names, in the level's component order; None when the level
        has no recorded origin mates, where nothing is locked this way.
    """
    held = origin_held(level)
    if held is None:
        return None
    return tuple(
        _field(record, "name", "")
        for record in _field(level, "components", ())
        if _field(record, "name", "") in held
        or _field(record, "fixed", False))


def holding_first(level, names):
    """Parts that hold one assembly level, in the order the build takes
    them: the Fixed ones first, then the others, each in the level's
    component order.

    The one order for "which of the parts holding a level comes first"
    (:meth:`InstanceView.holders`, the host of the origin's mates in
    ``modelparts.expand._join_origin``).  Neither the names nor where the
    assembly stands in the world choose.

    Parameters
    ----------
    level : GraphState or SubGraph or dict
        The top-level graph or one sub-assembly's sub-graph.
    names : iterable of str
        Component names of the level.

    Returns
    -------
    list of str
        ``names`` in that order; a name the level does not list comes last.
    """
    records = list(_field(level, "components", ()) or ())
    order = {_field(cs, "name", ""): i for i, cs in enumerate(records)}
    fixed = {_field(cs, "name", "") for cs in records
             if _field(cs, "fixed", False)}
    return sorted(names, key=lambda n: (n not in fixed,
                                        order.get(n, len(order))))


def level_anchors(level):
    """The parts that hold one assembly level in place.

    A part holds its assembly when it is mated to the assembly itself (the
    level's ``ground``, or, where the extract recorded the mates to the
    origin, the parts :func:`origin_held` says they hold and those
    :func:`origin_unread` names) or Fixed in SolidWorks (``fixed`` on its
    record;
    SolidWorks fixes the first part placed in an assembly, so many
    sub-assemblies record their bracket this way and leave ``ground``
    empty).  All count alike here.  Where the origin mates were recorded
    and none of these is found, the parts mated to the origin hold the
    level, as they do where the origin mates were not recorded: those
    ``ground`` names.  For a sub-assembly these are the parts the rest of
    the unit moves relative to: an expanded instance hangs from them, and a
    build that keeps it whole gives its link their frame.  Which of them are
    locked together is :func:`origin_locked`'s answer, not this one: an
    anchor no mate holds is locked to nothing.

    Parameters
    ----------
    level : GraphState or SubGraph or dict
        The top-level graph or one sub-assembly's sub-graph.

    Returns
    -------
    tuple of str
        The holding components' names, in the level's component order.
    """
    def in_order(ground):
        return tuple(
            _field(record, "name", "")
            for record in _field(level, "components", ())
            if _field(record, "name", "") in ground
            or _field(record, "fixed", False))

    held = origin_held(level)
    if held is not None:
        anchors = in_order(held | origin_unread(level))
        if anchors:
            return anchors
    return in_order(set(_field(level, "ground", ())))


# Two poses of a part are the same when no entry of their matrices (metres,
# and rotation-matrix entries) differs by more than this: the as-posed worlds
# are composed in floating point.
POSE_TOL = 1e-7


@dataclass(frozen=True, eq=False)
class PlacedPart:
    """Where one part of a sub-assembly instance sits in the instance.

    Attributes
    ----------
    node : InstanceNode
        The part (or the nested instance) in the tree: its file, its
        configuration and its record.
    document : numpy.ndarray
        4x4 pose in the instance's frame that the sub-assembly documents
        put it at.
    posed : numpy.ndarray
        4x4 pose in the instance's frame that the robot has it at.  A
        flexible instance poses its parts apart from its document.
    """

    node: InstanceNode
    document: np.ndarray
    posed: np.ndarray

    @property
    def part_path(self):
        """str or None : The file the part is."""
        return self.node.part_path

    @property
    def configuration(self):
        """str or None : The configuration of that file it references."""
        return self.node.configuration

    @property
    def mesh_file(self):
        """str or None : Its mesh, relative to the package, in its own
        frame."""
        return _field(self.node.record, "mesh_file")

    @property
    def hidden(self):
        """bool : It, or an instance it sits in, is hidden."""
        return self.node.effective_hidden

    def moved(self, tol=POSE_TOL):
        """Whether the robot has the part elsewhere than its documents do.

        Parameters
        ----------
        tol : float
            Largest difference of a matrix entry that is no move.

        Returns
        -------
        bool
        """
        return bool(np.abs(self.posed - self.document).max() > tol)


@dataclass(eq=False)
class InstanceNode:
    """One component of the instance tree, at any depth.

    Attributes
    ----------
    path : str
        Full nested Name2 (``"leg-1/servo-2"``): the stable id of the part.
        It is the same whether or not a build expands the instances above it.
    name : str
        The component's own Name2, the last segment of ``path``.
    parent : InstanceNode or None
        The sub-assembly instance this node sits in; None at the top level.
    depth : int
        0 for a top-level component, 1 for its children, and so on.
    record : ComponentState or dict
        The component's record, of the type the graph was given in.
    deep_world : list of float or None
        The 16 row-major values ``deep_worlds`` holds for ``path``, or None
        when the graph has none.
    hidden : bool
        The path is listed in the graph's ``hidden``.
    effective_hidden : bool
        The node or any node above it is hidden.
    link_stem : str
        The link name an expanded build gives the node, before the ``_N``
        suffix that tells repeated names apart: the record's ``link_name``
        at the top level, ``safe_name(f"{parent.link_stem}__{link_name}")``
        below it.
    link_name : str or None
        The link name ``_expand_one`` gives the node when every sub-assembly
        instance with a visible part is expanded, ``_N`` suffix included;
        the record's ``link_name`` at the top level.  None for a node that
        build drops (hidden, or under a hidden instance) or never reaches
        (under an instance not flagged ``is_subassembly``).
    subgraph : SubGraph or dict or None
        The internals the tree descended into: set for a sub-assembly
        instance whose sub-graph the graph holds, None for a part, for an
        instance with no extracted internals and for a cyclic reference.
    cyclic : bool
        The node instances a sub-assembly it already sits in; its
        internals are not walked.
    children : list of InstanceNode
        The nodes of ``subgraph``, in the sub-graph's order.

    Notes
    -----
    ``local`` and ``world`` are computed on first use, so a reader that only
    needs paths and records pays nothing for the transforms.
    """

    path: str
    name: str
    parent: InstanceNode | None
    depth: int
    record: object
    deep_world: list[float] | None
    hidden: bool
    effective_hidden: bool
    link_stem: str
    link_name: str | None = None
    subgraph: object = None
    cyclic: bool = False
    children: list[InstanceNode] = field(default_factory=list)

    @cached_property
    def local(self):
        """numpy.ndarray : 4x4 pose of the component in its parent's
        document frame, the record's ``world`` (for a top-level component,
        the root frame)."""
        return _matrix(_field(self.record, "world"))

    @cached_property
    def world(self):
        """numpy.ndarray : 4x4 pose in the root frame: ``deep_worlds[path]``
        when the graph has it, else the parent's ``world`` composed with
        ``local``."""
        if self.deep_world is not None:
            return _matrix(self.deep_world)
        parent_world = self.parent.world if self.parent is not None \
            else np.eye(4)
        return parent_world @ self.local

    @property
    def posed(self):
        """bool : ``world`` is the extract's as-posed ``deep_worlds``."""
        return self.deep_world is not None

    @property
    def part_id(self):
        """str : The stable id of the part, its full nested path."""
        return self.path

    @property
    def part_path(self):
        """str or None : The file the component instances."""
        return _field(self.record, "part_path")

    @property
    def record_mass(self):
        """float or None : The record's SolidWorks mass (kg)."""
        return _field(self.record, "sw_mass")

    @property
    def configuration(self):
        """str or None : The configuration of the file it references."""
        return _field(self.record, "configuration")

    @property
    def is_subassembly(self):
        """bool : The record is flagged as a sub-assembly instance."""
        return instances_subassembly(self.record)

    @property
    def instanced_file(self):
        """str or None : The sub-assembly file the node instances (see
        :func:`instanced_file`)."""
        return instanced_file(self.record)

    @property
    def is_instance(self):
        """bool : The tree walked this node's internals."""
        return self.subgraph is not None

    def placements(self):
        """Where each of the node's own children sits in it.

        Returns
        -------
        list of PlacedPart
            In the sub-graph's order, hidden children included; empty for a
            part.
        """
        if not self.children:
            return []
        to_node = np.linalg.inv(self.world)
        return [PlacedPart(child, child.local, to_node @ child.world)
                for child in self.children]

    def topmost(self, paths):
        """The nodes below this one whose path is in ``paths``, none of
        them inside another, in pre-order.

        Parameters
        ----------
        paths : collection of str
            Full instance paths.

        Returns
        -------
        list of InstanceNode
        """
        out = []

        def walk(node):
            for child in node.children:
                if child.path in paths:
                    out.append(child)
                else:
                    walk(child)

        if paths:
            walk(self)
        return out

    def placed_parts(self, whole=None, left_out=()):
        """Which parts a kept-whole instance stands for, in which
        configuration, and where each sits in the instance.

        The one list its shape and its mass are made from.

        Parameters
        ----------
        whole : callable, optional
            ``whole(node)``: whether a nested instance is listed as one
            part instead of its own parts.
        left_out : collection of str, optional
            Instance paths ``exclude:`` takes out of the instance (see
            ``modelparts.expand.parts_left_out``): they and what lies
            inside them are not listed.

        Returns
        -------
        list of PlacedPart
            The leaves below the node in pre-order, hidden ones included: a
            part, or an instance whose internals the graph does not hold.
            Empty for a part.
        """
        to_node = np.linalg.inv(self.world)
        out = []

        def walk(node, document):
            for child in node.children:
                if child.path in left_out:
                    continue
                pose = document @ child.local
                if child.children and not (whole is not None
                                           and whole(child)):
                    walk(child, pose)
                else:
                    out.append(PlacedPart(child, pose,
                                          to_node @ child.world))

        walk(self, np.eye(4))
        return out


@dataclass(eq=False)
class InstanceView:
    """One sub-assembly instance, as a build that expands it sees it.

    Built once per instance by :meth:`InstanceTree.view`, so the hidden
    parts, the per-child poses and the parts holding the unit are read the
    same way by every caller.

    Attributes
    ----------
    node : InstanceNode
        The instance in the tree.
    subgraph : SubGraph or dict
        The internals of the file it instances.
    hidden : frozenset of str
        Names (within ``subgraph``) of the children listed hidden.
    anchors : tuple of str
        Names of the children that hold the unit (see
        :func:`level_anchors`), in the sub-graph's component order.
    deep : dict
        Child name -> the 16 ``deep_worlds`` values posing it, for the
        children the graph has an as-posed world for.
    colors : dict
        Child name -> the appearance ``deep_colors`` records for it (an RGBA,
        or None for none), for the children it records.
    """

    node: InstanceNode
    subgraph: object
    hidden: frozenset
    anchors: tuple
    deep: dict
    colors: dict

    @property
    def path(self):
        """str : The instance's full nested path."""
        return self.node.path

    @property
    def world(self):
        """numpy.ndarray : The instance's posed world (see
        :attr:`InstanceNode.world`)."""
        return self.node.world

    @property
    def components(self):
        """list : The child records, in the sub-graph's order."""
        return list(_field(self.subgraph, "components", ()))

    def is_anchor(self, name):
        """Whether child ``name`` holds the unit.

        Parameters
        ----------
        name : str
            A child's name within the sub-graph.

        Returns
        -------
        bool
            The child is in :attr:`anchors`.
        """
        return name in self.anchors

    def child_world(self, name, local, instance_world):
        """The world pose of child ``name``.

        Parameters
        ----------
        name : str
            A child's name within the sub-graph.
        local : numpy.ndarray
            4x4 pose of the child in the sub-assembly's frame.
        instance_world : numpy.ndarray
            4x4 pose the build has for the instance itself.

        Returns
        -------
        numpy.ndarray
            The extract's as-posed world for the child when the graph has
            one (a flexible sub-assembly poses its children per instance),
            else ``instance_world @ local``.
        """
        if name in self.deep:
            return _matrix(self.deep[name])
        return instance_world @ local

    def mate_end(self, side, owner, local, world):
        """The part that owns one end of a mate read in this document, and
        its two poses.

        A mate of this document names, on each side, the child ``side``;
        the face it holds belongs to ``owner``, which may sit deeper, inside
        a nested sub-assembly that poses it differently in the robot than in
        its document.  The one answer every reader of a mate end takes.

        Parameters
        ----------
        side : str
            The child of this document the mate is filed under.
        owner : str or None
            The owner's path from this document (``"servo-1/horn-1"``), as
            the extract recorded it; None or empty when it did not.
        local, world : numpy.ndarray
            4x4 poses of ``side`` in this document and in the robot.

        Returns
        -------
        path : str
            The owner's path from this document; ``side`` when ``owner`` is
            not recorded or is not found below ``side``.
        saved : numpy.ndarray
            4x4 pose of the owner in this document.
        posed : numpy.ndarray
            4x4 pose of the owner in the robot: the extract's as-posed
            world where the graph has one, else composed from ``world``.
        """
        if not owner or not owner.startswith(side + "/"):
            return side, local, world
        node = next((n for n in self.node.children if n.name == side), None)
        if node is None:
            return side, local, world
        saved, posed = local, world
        for name in owner.split("/")[1:]:
            node = next((n for n in node.children if n.name == name), None)
            if node is None:
                return side, local, world
            saved = saved @ node.local
            posed = node.world if node.posed else posed @ node.local
        return owner, saved, posed

    def holders(self):
        """The children that hold the unit (:attr:`anchors`), the Fixed
        ones first, then those its origin holds, each in component order.

        The one answer to "which child holds this unit" for an expanded
        instance: a lock on the whole unit, its ground and its weld when it
        is solved rigid all hang on the first of them.

        Returns
        -------
        list of str
            Names within the sub-graph; empty when the CAD states none.
        """
        return holding_first(self.subgraph, self.anchors)

    def rigid_holder(self, name, keep, rigid):
        """The part that holds child ``name`` rigidly through hidden children.

        A breadth-first walk from ``name`` over the sub-graph's edges,
        each node's edges in the sub-graph's order, along the edges
        ``rigid`` accepts only and through hidden children only.

        Parameters
        ----------
        name : str
            A child's name within the sub-graph.
        keep : collection of str
            Names of the children that can hold it.
        rigid : callable
            ``rigid(edge)``: whether a mate edge holds its two parts
            together.

        Returns
        -------
        tuple
            ``(holder, edge)``: the first child of ``keep`` reached and the
            edge the walk reached it by (its mates say which part inside
            the holder takes the hold), or ``(None, None)`` when a rigid
            walk through hidden children reaches none.
        """
        edges = list(_field(self.subgraph, "edges", ()) or ())
        seen, todo = {name}, deque([name])
        while todo:
            node = todo.popleft()
            for edge in edges:
                a, b = _field(edge, "a"), _field(edge, "b")
                if node not in (a, b) or a == b:
                    continue
                other = b if a == node else a
                if other in seen or not rigid(edge):
                    continue
                if other in keep:
                    return other, edge
                seen.add(other)
                if other in self.hidden:
                    todo.append(other)
        return None, None


class InstanceTree:
    """The sub-assembly instance tree of a graph, walked once.

    Parameters
    ----------
    graph : GraphState or dict
        The extracted graph, as a model or as loaded from ``graph.json``.
    descend_unflagged : bool
        Walk into a component whose ``part_path`` names a known sub-graph
        even when it is not flagged ``is_subassembly``.  The build only
        expands flagged instances; some readers resolve any path.
    pose_roots : bool
        Pose a top-level component by ``deep_worlds`` too, as every level
        below it.  False takes the record's saved ``world`` at the top level
        and composes from there.

    Notes
    -----
    Nodes are kept in depth-first pre-order, the order a recursive walk of
    ``components`` then each sub-graph's ``components`` visits them.  A
    sub-assembly that (through a corrupt graph) contains itself is walked
    once: the instance that would repeat it is marked ``cyclic``.
    """

    def __init__(self, graph, descend_unflagged=False, pose_roots=True):
        from .name_index import expanded_link_name, unique_link

        self._expanded_link_name = expanded_link_name
        self._unique_link = unique_link
        self.descend_unflagged = descend_unflagged
        self.pose_roots = pose_roots
        self._subs = _field(graph, "subassemblies", {})
        self._deep = _field(graph, "deep_worlds", {})
        self._colors = _field(graph, "deep_colors", None) or {}
        self._hidden = set(_field(graph, "hidden", ()))
        self._configurations = None
        self.nodes = []
        self.roots = []
        for record in _field(graph, "components", ()):
            self.roots.append(self._walk(record, None, frozenset()))
        self._name_expanded()

    @property
    def posed_worlds(self):
        """dict : Full nested path -> the 16 row-major values of the
        extract's as-posed world, for every path the graph captured one for
        (in the graph's order; hidden paths and paths the tree does not
        reach included).  Empty when the extract captured none."""
        return self._deep

    def _walk(self, record, parent, branch):
        name = _field(record, "name", "")
        path = f"{parent.path}/{name}" if parent is not None else name
        hidden = path in self._hidden
        link = _field(record, "link_name", "")
        if parent is None:
            stem = link
        else:
            stem = self._expanded_link_name(parent.link_stem, link)
        node = InstanceNode(
            path=path, name=name, parent=parent,
            depth=0 if parent is None else parent.depth + 1,
            record=record,
            deep_world=(self._deep.get(path)
                        if parent is not None or self.pose_roots else None),
            hidden=hidden,
            effective_hidden=hidden or (parent is not None
                                        and parent.effective_hidden),
            link_stem=stem)
        self.nodes.append(node)
        part_path = _field(record, "part_path")
        flagged = instances_subassembly(record)
        sub = None
        if part_path and (flagged or self.descend_unflagged):
            sub = find_subgraph(self._subs, record)
        if sub is not None and part_path in branch:
            node.cyclic = True
        elif sub is not None:
            node.subgraph = sub
            inner = branch | {part_path}
            for child in _field(sub, "components", ()):
                node.children.append(self._walk(child, node, inner))
        return node

    def _name_expanded(self):
        """Give each node the link name ``_expand_one`` would.

        The build expands one instance at a time, the first in its component
        list, and appends the instance's children to the end of that list;
        a child's name is ``safe_name(f"{instance link}__{child link}")``,
        suffixed ``_2``, ``_3`` ... while it clashes with a link name still
        in the list (the instance's own included).  Hidden children are
        skipped, and an instance whose parts are all hidden is kept whole.
        """
        current = Counter()
        queue = deque()
        for node in self.roots:
            if node.hidden:
                continue
            node.link_name = node.link_stem
            current[node.link_name] += 1
            queue.append(node)
        while queue:
            inst = queue.popleft()
            visible = [c for c in inst.children if not c.hidden]
            if not (inst.is_subassembly and visible):
                continue
            used = {name for name, count in current.items() if count > 0}
            for child in visible:
                child.link_name = self._unique_link(
                    self._expanded_link_name(
                        inst.link_name, _field(child.record, 'link_name', '')),
                    used)
            current[inst.link_name] -= 1
            for child in visible:
                current[child.link_name] += 1
                queue.append(child)

    def __iter__(self) -> Iterator[InstanceNode]:
        return iter(self.nodes)

    def __len__(self):
        return len(self.nodes)

    def find(self, path):
        """The node at ``path``, walked down one name at a time.

        Parameters
        ----------
        path : str
            A full nested Name2.

        Returns
        -------
        InstanceNode or None
            At each level the first component of that name; None when a
            segment names no component, or the path runs past a part.
        """
        level, node = self.roots, None
        for name in path.split("/"):
            node = next((n for n in level if n.name == name), None)
            if node is None:
                return None
            level = node.children
        return node

    def view(self, path):
        """The :class:`InstanceView` of the sub-assembly instance at ``path``.

        Parameters
        ----------
        path : str
            The instance's full nested path.

        Returns
        -------
        InstanceView or None
            None when ``path`` names no node, or a node whose file has no
            sub-graph in the graph.  A ``cyclic`` instance is viewed too:
            its own children are read, only the tree does not walk them.
        """
        node = self.find(path)
        if node is None:
            return None
        sub = node.subgraph
        if sub is None:
            sub = find_subgraph(self._subs, node)
        if sub is None:
            return None
        names = [_field(cs, "name", "") for cs in _field(sub, "components", ())]
        return InstanceView(
            node=node, subgraph=sub,
            hidden=frozenset(n for n in names
                             if f"{path}/{n}" in self._hidden),
            anchors=level_anchors(sub),
            deep={n: self._deep[f"{path}/{n}"] for n in names
                  if f"{path}/{n}" in self._deep},
            colors={n: self._colors[f"{path}/{n}"] for n in names
                    if f"{path}/{n}" in self._colors})

    def subgraph_key(self, node):
        """The ``subassemblies`` key of ``node``'s internals (see
        :func:`subgraph_key_of`)."""
        return subgraph_key_of(self._subs, node)

    def in_recorded_configuration(self, node):
        """Whether the graph's internals of ``node`` are its own.

        Parameters
        ----------
        node : InstanceNode
            A sub-assembly instance.

        Returns
        -------
        bool
            False when they were read in another configuration of its file,
            or in an unrecorded one while the file's instances reference
            several.
        """
        recorded = _field(node.subgraph, "configuration")
        if recorded is not None:
            return recorded == node.configuration
        return len(self.configurations(node.part_path)) < 2

    def configurations(self, part_path):
        """The configurations the tree's instances of a file reference.

        Parameters
        ----------
        part_path : str

        Returns
        -------
        frozenset of (str or None)
        """
        if self._configurations is None:
            self._configurations = {}
            for node in self.nodes:
                self._configurations.setdefault(
                    node.part_path, set()).add(node.configuration)
        return frozenset(self._configurations.get(part_path, ()))

    def visible(self):
        """Every node neither hidden nor under a hidden instance.

        Returns
        -------
        list of InstanceNode
            In pre-order.
        """
        return [n for n in self.nodes if not n.effective_hidden]
