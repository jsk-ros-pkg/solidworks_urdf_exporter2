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
    def is_subassembly(self):
        """bool : The record is flagged as a sub-assembly instance."""
        return bool(_field(self.record, "is_subassembly", False))

    @property
    def is_instance(self):
        """bool : The tree walked this node's internals."""
        return self.subgraph is not None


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
        from .model import safe_name

        self._safe_name = safe_name
        self.descend_unflagged = descend_unflagged
        self.pose_roots = pose_roots
        self._subs = _field(graph, "subassemblies", {})
        self._deep = _field(graph, "deep_worlds", {})
        self._hidden = set(_field(graph, "hidden", ()))
        self.nodes = []
        self.roots = []
        for record in _field(graph, "components", ()):
            self.roots.append(self._walk(record, None, frozenset()))
        self._name_expanded()

    def _walk(self, record, parent, branch):
        name = _field(record, "name", "")
        path = f"{parent.path}/{name}" if parent is not None else name
        hidden = path in self._hidden
        link = _field(record, "link_name", "")
        if parent is None:
            stem = link
        else:
            stem = self._safe_name(f"{parent.link_stem}__{link}")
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
        flagged = bool(_field(record, "is_subassembly", False))
        sub = None
        if part_path and (flagged or self.descend_unflagged):
            sub = self._subs.get(part_path)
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
                base = self._safe_name(
                    f"{inst.link_name}__{_field(child.record, 'link_name', '')}")
                name, i = base, 1
                while name in used:
                    i += 1
                    name = f"{base}_{i}"
                used.add(name)
                child.link_name = name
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

    def visible(self):
        """Every node neither hidden nor under a hidden instance.

        Returns
        -------
        list of InstanceNode
            In pre-order.
        """
        return [n for n in self.nodes if not n.effective_hidden]
