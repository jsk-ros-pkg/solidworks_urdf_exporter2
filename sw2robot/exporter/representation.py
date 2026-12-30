"""Whether a build keeps a sub-assembly instance whole or expands it.

A sub-assembly instance becomes one link (kept whole) or one link per part
(expanded).  The answer depends on the joint config (``expand:`` and
``no_expand:``, a build variant's per-instance modes), on the links an
embedded SW2URDF configuration holds, on what the graph holds of the
instance's file, and, when nothing names the instance, on whether anything
inside it moves (and, when the joint config asks for it, on whether
SolidWorks solves it as rigid).

:class:`RepresentationPolicy` gives that answer for an
:class:`~.instance_tree.InstanceNode`, with the rule that decided it, as a
:class:`Representation`.  The build's expansion, the SW2URDF route and the
build variants read it, so the same instance gets the same answer and the
same reason in each.  It only reads the graph.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from .instance_tree import InstanceTree, _field, find_subgraph
from .jointcfg import HONOR_LOCK_ROTATION, HONOR_SOLVE_AS_RIGID, honors
from .name_index import rule_matches, within

# the rule that decided a representation (Representation.reason)
FRAME_ONLY = "frame_only"
HELD_PART_INSIDE = "held_part_inside"
NO_EXPAND = "no_expand"
HELD = "held"
NO_INTERNALS = "no_internals"
NO_LOADED_PARTS = "no_loaded_parts"
EXPAND = "expand"
MOVES = "moves"
RIGID = "rigid"
SOLVED_RIGID = "solved_rigid"
REASONS = (FRAME_ONLY, HELD_PART_INSIDE, NO_EXPAND, HELD, NO_INTERNALS,
           NO_LOADED_PARTS, EXPAND, SOLVED_RIGID, MOVES, RIGID)

# IComponent2.Solving as the graph records it (state.SolvingMode)
_SOLVE_RIGID = "rigid"

# the modes a build variant gives an instance (variant.MODES)
MODE_AUTO = "auto"
MODE_EXPAND = "expand"
MODE_NO_EXPAND = "no_expand"


def _mate_rules(config):
    """The joint config's rules for what moves inside an instance.

    Parameters
    ----------
    config : dict or None
        The joint config.

    Returns
    -------
    dict
        ``min_radius``, ``use_limit_joints``, ``fasteners``,
        ``solve_as_rigid`` and ``lock_rotation`` for
        :class:`RepresentationPolicy`.

    Raises
    ------
    ConfigError
        When ``honor_solve_as_rigid:`` or ``honor_lock_rotation:`` is not
        true or false.
    """
    config = config if isinstance(config, Mapping) else {}
    return {"min_radius": config.get("strict_min_radius"),
            "use_limit_joints": config.get("use_limit_joints", True),
            "fasteners": (config.get("fastener"), config.get("not_fastener")),
            "solve_as_rigid": honors(config, HONOR_SOLVE_AS_RIGID),
            "lock_rotation": honors(config, HONOR_LOCK_ROTATION)}


@dataclass(frozen=True)
class Representation:
    """How a build represents one sub-assembly instance.

    Attributes
    ----------
    expand : bool
        True: one link per part.  False: the instance is one link.
    reason : str
        The rule that decided, one of :data:`REASONS`:

        - ``frame_only``: the instance is a frame-only link (a hidden
          instance kept as a joint anchor);
        - ``held_part_inside``: an embedded SW2URDF configuration holds a
          part inside it as a link of its own, so it is expanded to expose
          that part, whatever ``no_expand`` says;
        - ``no_expand``: the config keeps it whole;
        - ``held``: an embedded SW2URDF configuration holds it as a link of
          its own, and no ``expand:`` names it;
        - ``no_internals``: the graph has no sub-graph for its file;
        - ``no_loaded_parts``: every part of it is suppressed or missing;
        - ``expand``: the config expands it;
        - ``solved_rigid``: nothing names it, the joint config sets
          ``honor_solve_as_rigid: true`` and SolidWorks solves it, or an
          instance above it, as rigid (:meth:`RepresentationPolicy.
          solves_rigid`);
        - ``moves``: nothing names it and a mate inside it moves;
        - ``rigid``: nothing names it and nothing inside it moves.
    """

    expand: bool
    reason: str

    @property
    def whole(self):
        """bool : The instance is one link."""
        return not self.expand


@dataclass(eq=False)
class RepresentationPolicy:
    """The rules that keep a sub-assembly instance whole or expand it.

    The rules are tried in this order, and the first that applies decides:

    1. a frame-only instance is kept whole;
    2. an instance with a sub-graph that holds, at any depth, an instance
       ``hold`` lists is expanded, so the held instance can be a link of its
       own (:meth:`no_expand_overridden` lists where this overrides rule 3);
    3. an instance ``no_expand`` names, or whose mode is ``no_expand``, is
       kept whole;
    4. an instance ``hold`` lists is kept whole unless ``expand`` names it;
    5. an instance whose file has no sub-graph is kept whole;
    6. an instance whose parts are all hidden is kept whole;
    7. an instance ``expand`` names, or whose mode is ``expand``, is
       expanded;
    8. with ``solve_as_rigid``, an instance SolidWorks solves as rigid
       (:meth:`solves_rigid`) is kept whole;
    9. otherwise the instance is expanded when a mate inside it moves
       (:meth:`moves_inside`), and kept whole when none does.

    Parameters
    ----------
    graph : GraphState
        The extracted graph.
    expand, no_expand : sequence of str
        Case-insensitive substrings of an instance's full nested path: the
        joint config's ``expand:`` / ``no_expand:``.
    hold : iterable of str
        Exact instance paths (case-insensitive) kept whole unless
        ``expand`` names them: the links of an embedded SW2URDF
        configuration.  A path inside a sub-assembly also expands every
        instance above it (rule 2).
    min_radius : float or None
        The joint config's ``strict_min_radius:`` (see
        :func:`~.mate_relation.strict_min_radius`).
    use_limit_joints : bool
        A limit mate inside an instance counts as a moving mate.
    fasteners : tuple or None
        The ``(fastener, not_fastener)`` rule (None: off).  It decides which
        small bosses inside an instance count as bearings.
    solve_as_rigid : bool
        Apply SolidWorks' Solve as Rigid (the joint config's
        ``honor_solve_as_rigid:``): an instance SolidWorks solves as rigid
        is kept whole unless something names it, nothing inside a nested
        rigid one moves, and an expanded rigid one is welded (see
        :meth:`solves_rigid`).  Off by default: sub-assemblies are rigid by
        default in SolidWorks, and many keep a mechanism inside one that
        was never made flexible.
    lock_rotation : bool
        Apply the Lock rotation of concentric mates (the joint config's
        ``honor_lock_rotation:``, see
        :func:`~.mate_relation.mate_records`).  Off by default: the option
        is often ticked only to hold a part's displayed angle.
    tree : InstanceTree, optional
        The graph's instance tree; built when not given.
    modes : Mapping of str to str
        A build variant's mode per instance (exact full nested path):
        ``auto``, ``expand`` or ``no_expand``.
    default : str
        The mode of an instance ``modes`` does not list.
    """

    graph: object
    expand: tuple = ()
    no_expand: tuple = ()
    hold: frozenset = frozenset()
    min_radius: float | None = None
    use_limit_joints: bool = True
    fasteners: tuple | None = (None, None)
    solve_as_rigid: bool = False
    lock_rotation: bool = False
    tree: InstanceTree | None = None
    modes: Mapping = field(default_factory=dict)
    default: str = MODE_AUTO
    _movable: dict = field(default_factory=dict, repr=False)
    _turning: dict | None = field(default=None, repr=False)

    def __post_init__(self):
        self.expand = tuple(str(s).lower() for s in self.expand or ())
        self.no_expand = tuple(str(s).lower() for s in self.no_expand or ())
        if self.tree is None:
            self.tree = InstanceTree(self.graph)
        self._ancestors = held_part_ancestors(self.tree, self.hold or ())
        self.hold = frozenset(str(s).lower() for s in self.hold or ())
        self._subs = _field(self.graph, "subassemblies", {})
        self._deep_solving = _field(self.graph, "deep_solving", None) or {}
        self._hidden = set(_field(self.graph, "hidden", ()))

    @classmethod
    def from_config(cls, graph, config, hold=None, tree=None):
        """The policy a build with joint config ``config`` follows.

        Parameters
        ----------
        graph : GraphState
            The extracted graph.
        config : dict or None
            The joint config: its ``expand:``, ``no_expand:``,
            ``strict_min_radius:``, ``use_limit_joints:``, ``fastener:``,
            ``not_fastener:``, ``honor_solve_as_rigid:`` and
            ``honor_lock_rotation:``.
        hold : iterable of str, optional
            As for the class.
        tree : InstanceTree, optional
            As for the class.

        Returns
        -------
        RepresentationPolicy
        """
        config = config if isinstance(config, Mapping) else {}
        return cls(graph, expand=config.get("expand") or (),
                   no_expand=config.get("no_expand") or (), hold=hold or (),
                   tree=tree, **_mate_rules(config))

    @classmethod
    def for_variant(cls, graph, config, modes, default, hold=None,
                    tree=None):
        """The policy a build variant follows.

        A variant names its instances by mode, so the joint config's
        ``expand:`` / ``no_expand:`` lists do not apply; what moves inside an
        instance is judged by the config's rules, and an instance an
        embedded SW2URDF configuration holds is kept whole unless its mode
        is ``expand``, as in the normal build.

        Parameters
        ----------
        graph : GraphState
            The extracted graph.
        config : dict or None
            The joint config: its ``strict_min_radius:``,
            ``use_limit_joints:``, ``fastener:``, ``not_fastener:``,
            ``honor_solve_as_rigid:`` and ``honor_lock_rotation:``.
        modes : Mapping of str to str
            The variant's mode per instance.
        default : str
            The variant's mode of the instances it does not list.
        hold : iterable of str, optional
            As for the class: the normal build's
            (``RobotModel.sw2urdf_hold``).
        tree : InstanceTree, optional
            As for the class.

        Returns
        -------
        RepresentationPolicy
        """
        return cls(graph, hold=hold or (), tree=tree, modes=dict(modes or {}),
                   default=default, **_mate_rules(config))

    @classmethod
    def for_variant_source(cls, graph, config, modes, default, hold=None,
                           tree=None):
        """The policy of the model a build variant is collapsed from.

        Every instance is expanded, except one an embedded SW2URDF
        configuration holds whose variant mode is not ``expand``: that one
        is kept whole, as the normal build keeps it, so the tree the variant
        is planned on is not built through the parts of an instance the
        variant then has to keep as one link.

        Parameters
        ----------
        graph, config, modes, default, hold, tree
            As for :meth:`for_variant`.

        Returns
        -------
        RepresentationPolicy
        """
        variant = cls.for_variant(graph, config, modes, default, hold=hold,
                                  tree=tree)
        held = {node.path: MODE_AUTO for node in variant.tree
                if variant.holds(node.path)}
        return cls(graph, hold=held, tree=variant.tree, modes=held,
                   default=MODE_EXPAND, **_mate_rules(config))

    def mode(self, path):
        """str : The variant mode of the instance at ``path``."""
        return self.modes.get(path) or self.default

    @property
    def turning(self):
        """dict : :func:`~.model.observed_turning_pairs` of the graph, read
        once."""
        if self._turning is None:
            from .model import observed_turning_pairs

            self._turning = observed_turning_pairs(self.graph, self.fasteners)
        return self._turning

    def node(self, path):
        """The instance-tree node at ``path``.

        Raises
        ------
        RuntimeError
            When the tree has no node at ``path``.
        """
        node = self.tree.find(path)
        if node is None:
            raise RuntimeError(
                f"sub-assembly instance {path!r} is not in the graph's "
                "instance tree")
        return node

    def names_expand(self, path):
        """bool : ``expand`` names the instance at ``path``, or its mode is
        ``expand``."""
        return (rule_matches("expand", self.expand, path)
                or self.mode(path) == MODE_EXPAND)

    def names_no_expand(self, path):
        """bool : ``no_expand`` names the instance at ``path``, or its mode
        is ``no_expand``."""
        return (rule_matches("no_expand", self.no_expand, path)
                or self.mode(path) == MODE_NO_EXPAND)

    def holds(self, path):
        """bool : ``hold`` keeps the instance at ``path`` whole."""
        return (rule_matches("sw2urdf_hold", self.hold, path)
                and not self.names_expand(path))

    def no_expand_overridden(self):
        """Instances ``no_expand`` keeps whole that rule 2 expands instead.

        Returns
        -------
        list of str
            Full nested paths, sorted: each names an instance ``no_expand``
            (or a ``no_expand`` mode) asks to keep whole, while a part inside
            it is held as a link of its own.
        """
        return sorted(path for path in self._ancestors
                      if self.names_no_expand(path)
                      and self.subgraph(self.node(path)) is not None)

    def subgraph(self, node):
        """The sub-graph of ``node``'s file, or None when the graph has
        none."""
        return find_subgraph(self._subs, node)

    def loaded_parts(self, node):
        """bool : Some part of ``node``'s sub-graph is neither suppressed
        nor missing (not listed in the graph's ``hidden``)."""
        sub = self.subgraph(node)
        return sub is not None and not all(
            f"{node.path}/{_field(cs, 'name', '')}" in self._hidden
            for cs in _field(sub, "components", ()))

    def solves_rigid(self, node):
        """Whether the build applies SolidWorks' Solve as Rigid to ``node``.

        True only with :attr:`solve_as_rigid`, when SolidWorks solves the
        instance, or an instance above it, as rigid: nothing inside a rigid
        sub-assembly moves in its parent assembly, whatever its mates say.
        An instance whose mode was not recorded (an older extract, a part)
        is not rigid.

        Parameters
        ----------
        node : InstanceNode or str
            The instance, or its full nested path.

        Returns
        -------
        bool
        """
        if not self.solve_as_rigid:
            return False
        if isinstance(node, str):
            node = self.node(node)
        while node is not None:
            if self.solving(node) == _SOLVE_RIGID:
                return True
            node = node.parent
        return False

    def solving(self, node):
        """The Solve as mode SolidWorks solves ``node`` with, or None.

        A nested instance's mode is the one the graph recorded in the root
        assembly (``deep_solving``): the assembly that places an instance
        can set it apart from the default its parent document saves.  Else
        it is the mode its own record holds.

        Parameters
        ----------
        node : InstanceNode
            The instance.

        Returns
        -------
        str or None
            ``"rigid"``, ``"flexible"``, or None when it was not recorded.
        """
        return (self._deep_solving.get(node.path)
                or _field(node.record, "solving"))

    def moves_inside(self, node):
        """Whether a mate inside ``node``'s file, at any depth, moves.

        The mates are judged as the build judges the mates of an expanded
        instance (:func:`~.model._subgraph_is_movable`): in strict mode, with
        this policy's radius cut-off, limit mates and fastener rule, and
        with :attr:`lock_rotation` the CAD's Lock rotation.  With
        :attr:`solve_as_rigid`, a sub-assembly inside it that SolidWorks
        solves as rigid moves nothing, and the answer is kept per instance
        (the root assembly can set a nested instance's mode); otherwise it
        is kept per file and configuration.

        Returns
        -------
        bool
            False when the graph has no sub-graph for the file.
        """
        file_key = self.tree.subgraph_key(node)
        # with Solve as Rigid applied, what moves depends on the nested
        # instances' modes, which differ per instance
        key = node.path if self.solve_as_rigid else file_key
        if key not in self._movable:
            sub = self.subgraph(node)
            if sub is None:
                self._movable[key] = False
            else:
                from .model import _subgraph_is_movable

                self._movable[key] = _subgraph_is_movable(
                    sub, self._subs, min_radius=self.min_radius,
                    use_limit_joints=self.use_limit_joints,
                    turning=self.turning, part_path=file_key,
                    fasteners=self.fasteners, solving=self.solve_as_rigid,
                    lock_rotation=self.lock_rotation, instance=node.path,
                    deep_solving=self._deep_solving)
        return self._movable[key]

    def decide(self, node, frame_only=False):
        """Keep the instance at ``node`` whole, or expand it, and why.

        Parameters
        ----------
        node : InstanceNode or str
            The instance, or its full nested path.
        frame_only : bool
            The instance is a frame-only link (a hidden instance the build
            keeps as a joint anchor).

        Returns
        -------
        Representation
        """
        if frame_only:
            return Representation(False, FRAME_ONLY)
        if isinstance(node, str):
            node = self.node(node)
        if node.path in self._ancestors and self.subgraph(node) is not None:
            return Representation(True, HELD_PART_INSIDE)
        if self.names_no_expand(node.path):
            return Representation(False, NO_EXPAND)
        if self.holds(node.path):
            return Representation(False, HELD)
        if self.subgraph(node) is None:
            return Representation(False, NO_INTERNALS)
        if not self.loaded_parts(node):
            return Representation(False, NO_LOADED_PARTS)
        if self.names_expand(node.path):
            return Representation(True, EXPAND)
        if self.solves_rigid(node):
            return Representation(False, SOLVED_RIGID)
        if self.moves_inside(node):
            return Representation(True, MOVES)
        return Representation(False, RIGID)

    def why_whole(self, node):
        """Why the build keeps the instance at ``node`` whole, in words.

        The words follow :meth:`decide`'s reason; for an instance kept
        whole because nothing inside it moves while ``lock_rotation`` is
        on, they say whether that switch is what holds it.

        Parameters
        ----------
        node : InstanceNode or str
            An instance :meth:`decide` keeps whole.

        Returns
        -------
        str
        """
        if isinstance(node, str):
            node = self.node(node)
        reason = self.decide(node).reason
        if reason == NO_EXPAND:
            if rule_matches("no_expand", self.no_expand, node.path):
                return "no_expand: names it"
            return "the variant's mode for it is no_expand"
        if reason == SOLVED_RIGID:
            return ("honor_solve_as_rigid: true, and SolidWorks solves it, "
                    "or a sub-assembly it sits in, as rigid")
        if reason == RIGID and self.lock_rotation:
            free = RepresentationPolicy(
                self.graph, hold=(), tree=self.tree,
                min_radius=self.min_radius,
                use_limit_joints=self.use_limit_joints,
                fasteners=self.fasteners, solve_as_rigid=self.solve_as_rigid,
                lock_rotation=False)
            free._turning = self._turning
            if free.moves_inside(node):
                return ("honor_lock_rotation: true, and the Lock rotation of "
                        "its concentric mates holds every mate inside it")
        return _WHOLE_WHY.get(reason, reason)


# the words of RepresentationPolicy.why_whole for the other reasons
_WHOLE_WHY = {
    FRAME_ONLY: "it is hidden in the CAD and kept as a frame",
    HELD: "an SW2URDF link holds it",
    NO_INTERNALS: "the graph holds none of its parts",
    NO_LOADED_PARTS: "every part of it is suppressed or missing",
    RIGID: "no mate inside it moves",
}


def held_part_ancestors(tree, hold):
    """The instances above each held instance.

    Parameters
    ----------
    tree : InstanceTree
        The graph's instance tree.
    hold : iterable of str
        Exact instance paths held as links of their own (the SW2URDF links).
        A path the tree has no node for has no ancestors.

    Returns
    -------
    set of str
        The full nested path of every instance that holds a held instance
        at any depth below it.
    """
    out = set()
    for path in hold:
        node = tree.find(str(path))
        parent = node.parent if node is not None else None
        while parent is not None:
            out.add(parent.path)
            parent = parent.parent
    return out


def parts_exposed_by_hold(tree, hold):
    """Parts that expanding the ancestors of held instances turns into links.

    Expanding an instance to expose a held part inside it (rule 2 of
    :class:`RepresentationPolicy`) also splices in that part's siblings.
    The ones no held path covers get links of their own, named by the
    build and joined by inferred joints.

    Parameters
    ----------
    tree : InstanceTree
        The graph's instance tree.
    hold : iterable of str
        Exact instance paths held as links of their own.

    Returns
    -------
    list of InstanceNode
        The visible children of every expanded ancestor that are neither
        held, inside a held instance, nor themselves an ancestor of one, in
        tree order.
    """
    hold = [str(path) for path in hold]
    opened = held_part_ancestors(tree, hold)
    return [child for node in tree
            if node.path in opened and node.subgraph is not None
            for child in node.children
            if not child.effective_hidden and child.path not in opened
            and not any(within(child.path, path) for path in hold)]
