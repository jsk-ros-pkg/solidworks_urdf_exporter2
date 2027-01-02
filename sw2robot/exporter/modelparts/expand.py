"""Sub-assembly expansion: hidden anchors, movable sub-assemblies, expanding instances."""

from __future__ import annotations

import itertools

import numpy as np

from .. import report as _report
from ..instance_tree import (
    InstanceTree,
    holding_first,
    instances_subassembly,
    level_anchors,
    origin_locked,
    origin_unread,
    subgraph_key_of,
)
from ..limb_mirror import _reflection, reflect_own_frame
from ..linalg import rank_tol
from ..linalg import svd as _svd
from ..mass_model import MassModel, in_frame, scale_mass, shifted_mass
from ..mate_relation import (
    _COUPLING_MATES,
    mate_axis_line,
    mate_relation,
    own_mirror_plane,
    shared_by_three,
)
from ..name_index import NameIndex, below, expanded_link_name, unique_link
from ..representation import NO_LOADED_PARTS, RepresentationPolicy
from ..rigid_groups import whole_instance_inertial
from ..state import ORIGIN, edge_ends
from .com_parts import _instances
from .hardware import is_fastener_part
from .limits import _limit_spec, _posed_limit_offset
from .mass import (
    _carry_hidden_mass,
    _keep_overridden_mass,
    _pass_carried_mass,
    _pins_rigidly,
)
from .records import (
    _SYNTHETIC_LOCK,
    _edge_rec,
    _lock_record,
    is_bodiless,
    make_component,
)
from .solver import name_bodies
from .ties import pick_min


def _path_to_held(start, allowed, neighbors, held):
    """The shortest mate chain from ``start`` to a held part, or None.

    Walks breadth-first from ``start`` through ``allowed`` parts only.

    Parameters
    ----------
    start : str
        Where the walk starts.
    allowed : set of str
        Parts the chain may pass through.
    neighbors : dict
        Part name -> set of part names it shares a mate with.
    held : set of str
        Fixed or grounded part names; the chain ends at an allowed one.

    Returns
    -------
    list of str or None
        The parts from ``start`` to the held part, both included, or None
        when no such chain exists.
    """
    previous = {start: None}
    queue = [start]
    for node in queue:
        if node in held:
            chain = []
            while node is not None:
                chain.append(node)
                node = previous[node]
            return chain[::-1]
        for other in sorted(neighbors.get(node, ())):
            if other in previous or other not in allowed:
                continue
            previous[other] = node
            queue.append(other)
    return None


def _level_records(level, names, lock_rotation):
    """``record(edge)``: the record of one of a level's mate edges
    (:func:`~.records._edge_rec`), its mates between three parts read by the
    rigid bodies of the level (:func:`~.solver.name_bodies`).

    Every question asked of a level's edges before the build has its own
    pairs -- does a unit move, which hidden parts hold something -- reads
    them here."""
    edges = [e for e in level.edges
             if e.a in names and e.b in names and e.a != e.b]
    records = {}
    if any(shared_by_three(m) for e in edges for m in e.mates or ()):
        records = {frozenset((e.a, e.b)): _edge_rec(e, lock_rotation, level)
                   for e in edges}
    name = name_bodies(records,
                       [[c.name for c in level.components if c.fixed]])

    def record(edge):
        rec = _edge_rec(edge, lock_rotation, level)
        name(rec["mates"])
        return rec

    return record


def _edge_relation(graph, names, *, strict=False, min_radius=None,
                   hardware=None, fasteners=None, turning=(),
                   weld_fasteners=False, lock_rotation=False):
    """How the build classifies the mate edges of one assembly level.

    Parameters
    ----------
    graph : GraphState or SubGraph
        The assembly level the edges are in.
    names : set of str
        Component names taking part in the build at this level.
    strict, min_radius, hardware, fasteners, turning, weld_fasteners, \
lock_rotation
        As for :func:`_hidden_anchors`.

    Returns
    -------
    callable
        ``relation(edge)``: the :class:`MateRelation` of one of the level's
        mate edges, with strict mode, the bearing evidence and fastener
        welding applied as the build applies them.
    """
    welded = set()
    if weld_fasteners and fasteners is not None:
        welded = _hardware_names(graph, fasteners) & names
    record = _level_records(graph, names, lock_rotation)

    def relation(edge):
        rec = record(edge)
        if strict:
            rec["strict"] = True
            rec["strict_min_radius"] = min_radius
            _bearing_evidence(rec, frozenset((edge.a, edge.b)), hardware,
                              fasteners, turning)
        if welded & {edge.a, edge.b}:
            rec["fastener"] = True
        return mate_relation(rec)

    return relation


def sw2urdf_hidden_links(links, prefix=None):
    """The names, at one assembly level, of the components the SW2URDF
    add-in configured as links.

    ``links`` holds full instance paths (``"arm-1"``, ``"arm-1/plate-1"``);
    ``prefix`` is the path of the expanded instance whose children are
    asked for (None: the top level).  :func:`_hidden_anchors` keeps the
    hidden ones.
    """
    if prefix is None:
        return {n for n in links if "/" not in n}
    head = prefix + "/"
    return {n[len(head):] for n in links
            if n.startswith(head) and "/" not in n[len(head):]}


def _hidden_anchors(graph, names, hidden, use_limit_joints, *, strict=False,
                    min_radius=None, hardware=None, fasteners=None,
                    turning=(), weld_fasteners=False, lock_rotation=False,
                    links=frozenset(), carriers=()):
    """Hidden parts to keep as frame-only links because visible parts hang on
    them, or because the add-in's link tree names them as links.

    A hidden part is still in the assembly: SolidWorks solves its mates and
    only does not draw it.  Dropping it drops its mates, so a visible part
    held through it -- turning on a hidden pin, sliding in a hidden slot,
    bolted to a hidden bracket -- comes loose, and the build re-attaches it
    with a guessed joint.  So every group of visible parts that no longer
    reaches a fixed or grounded part through visible parts (and the hidden
    parts already kept) keeps the hidden parts on its shortest mate chain to
    one, as links without geometry.  Parts that only move on a hidden part do
    not hold it.

    A chain that holds the group rigidly (every edge on it, from the last
    visible part of the group on, classifies fixed, the way the build
    classifies it -- strict mode inside sub-assemblies, fastener welding,
    bearing evidence) carries nothing the group's own part could not: that
    part is locked to the fixed part at the chain's end instead, so it keeps
    its pose and frame without the empty links in between.  Only the fixed
    part itself is kept when it is hidden.  And when no visible part is fixed
    or grounded and the visible parts form one group that the chain holds
    rigidly, that group simply becomes the root.  Every other hidden part is
    dropped, so assemblies with many hidden parts do not gain empty links.

    Parameters
    ----------
    graph : GraphState or SubGraph
        Components, mate edges, ground and limit joints of one assembly level.
    names : set of str
        Component names taking part in the build at this level.
    hidden : set of str
        Hidden component names at this level.
    use_limit_joints : bool
        Whether limit mates count as mates (moving ones) between their parts.
    strict : bool
        Classify edges in strict mode (sub-assembly internals).
    min_radius : float or None
        Fastener radius cut-off for strict mode.
    hardware : set of str or None
        Fastener children of a sub-assembly, for the bearing evidence.
    fasteners : tuple or None
        ``(extra, keep)`` fastener rule for :func:`is_fastener_part`.
    turning : collection of frozenset
        Pairs a placed instance shows turning (strict mode only).
    weld_fasteners : bool
        Whether the build welds edges touching a fastener part fixed.
    lock_rotation : bool
        Apply the CAD's Lock rotation of concentric mates (see
        :func:`~.mate_relation.mate_records`).
    links : collection of str
        Component names at this level that the SW2URDF add-in configured as
        links (see :func:`sw2urdf_hidden_links`).  A hidden one is always
        kept: the add-in authored it as a link with its joint, whatever
        visible parts need.
    carriers : collection of str
        Parts of this level that own a mate of an outer level (see
        :func:`_outer_carriers`).  A hidden one is kept, and held as a
        visible part is: the outer joint hangs on it.  One that holds the
        level is not when a visible part holds it too.

    Returns
    -------
    anchors : set of str
        Hidden part names to keep as frame-only links.  At a level with no
        fixed or grounded part nothing holds anything, and none is kept.
    locks : set of frozenset
        Pairs ``{visible part, fixed part}`` a rigid hidden chain held
        together; the caller adds a LOCK edge for each (see
        :func:`_lock_record`).
    """
    hidden = hidden & names
    if not hidden:
        return set(), set()

    visible = names - hidden
    held = set(level_anchors(graph)) & names
    authored = hidden & set(links)
    carried = set(carriers) & hidden
    if visible & held:
        # a hidden part holding the level stands as the level's visible
        # holders do: the outer mates go to those (see _expand_one)
        carried -= held
    relation = _edge_relation(
        graph, names, strict=strict, min_radius=min_radius,
        hardware=hardware, fasteners=fasteners, turning=turning,
        weld_fasteners=weld_fasteners, lock_rotation=lock_rotation)

    def movable(edge):
        return relation(edge).movable

    neighbors = {}
    edges = {}
    moving = set()

    def link(a, b):
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)

    if use_limit_joints:
        for limit in getattr(graph, "limit_joints", None) or []:
            if limit.a in names and limit.b in names and limit.a != limit.b:
                link(limit.a, limit.b)
                moving.add(frozenset((limit.a, limit.b)))
    for edge in graph.edges:
        if edge.a not in names or edge.b not in names or edge.a == edge.b:
            continue
        # a coupling mate (gear, rack) relates two motions, it holds nothing
        if edge.types and all(t in _COUPLING_MATES for t in edge.types):
            continue
        link(edge.a, edge.b)
        edges.setdefault(frozenset((edge.a, edge.b)), []).append(edge)

    def rigid(chain):
        for a, b in itertools.pairwise(chain):
            key = frozenset((a, b))
            if key in moving or any(movable(e) for e in edges.get(key, ())):
                return False
        return True

    def group(v, shown):
        seen, todo = {v}, [v]
        for node in todo:
            for other in neighbors.get(node, ()):
                if other in shown and other not in seen:
                    seen.add(other)
                    todo.append(other)
        return seen

    anchors = authored | carried
    locks = set()
    changed = True
    while changed:
        changed = False
        shown = visible | anchors
        loose = [v for v in sorted((visible | carried) - held)
                 if not _path_to_held(v, shown, neighbors, held)]
        for v in loose:
            chain = _path_to_held(v, names, neighbors, held)
            if chain is None:
                continue
            members = group(v, shown)
            if (not visible & held and members >= visible
                    and rigid(chain)):
                continue                  # the visible parts become the root
            entry = max(i for i, n in enumerate(chain) if n in members)
            if rigid(chain[entry:]):
                # the group sits rigidly on the fixed part: lock it there
                # rather than keep the empty links in between
                end = chain[-1]
                locks.add(frozenset((chain[entry], end)))
                link(chain[entry], end)
                if end in hidden:
                    anchors.add(end)
                changed = True
                break
            new = {n for n in chain if n in hidden} - anchors
            if new:
                anchors |= new
                changed = True
                break
    coupling, unread = _coupling_hidden(
        names, hidden - anchors, visible | anchors, held, edges, moving,
        locks, relation)
    anchors |= coupling
    for name in sorted(unread):
        _report.note("cad", f"hidden part '{name}' is left out, but its mates "
                     "to the shown parts could not be read: if it closes a "
                     "loop, the shown parts move more freely than in the "
                     "CAD; show it or exclude it", subject=name)
    return anchors, locks


def _pair_rows(relation, pair_edges):
    """The first-order constraint rows the build's reading of one pair's
    edges puts on the twist of one end relative to the other.

    Rows are over ``(wx, wy, wz, vx, vy, vz)`` at the level's origin.  A
    fixed edge holds all six; a hinge or slide with an axis holds all but
    its one motion.  An edge whose motion has no axis holds nothing here.

    Returns
    -------
    rows : list of numpy.ndarray
        Each a ``(k, 6)`` block.
    unread : bool
        Some edge moves but its motion could not be read.
    """
    rows, unread = [], False
    for edge in pair_edges:
        rel = relation(edge)
        jtype, axis, _note = rel.joint
        if jtype == "fixed":
            rows.append(np.eye(6))
            continue
        if not rel.movable or axis is None:
            unread = True
            continue
        point = np.asarray(axis[0], float)
        d = np.asarray(axis[1], float)
        d = d / np.linalg.norm(d)
        twist = (np.concatenate([np.zeros(3), d]) if jtype == "prismatic"
                 else np.concatenate([d, np.cross(point, d)]))
        twist /= np.linalg.norm(twist)
        _, _, vt = _svd(twist[None, :])
        rows.append(vt[1:])
    return rows, unread


def _shown_mobility(parts, shown, held, pair_rows):
    """How many independent first-order motions the ``shown`` parts have
    relative to the held parts (or to one another when none is held), with
    the mates of ``parts`` only.

    Parts every edge between them holds fixed are taken as one body first,
    so a robot of many bolted parts solves a small system.
    """
    group = {n: n for n in parts}

    def find(n):
        while group[n] != n:
            group[n] = group[group[n]]
            n = group[n]
        return n

    inside = {k: r for k, r in pair_rows.items()
              if k[0] in parts and k[1] in parts}
    for (a, b), rows in inside.items():
        if any(len(r) == 6 for r in rows):
            group[find(a)] = find(b)
    ground = {find(n) for n in held & parts}
    if not ground:
        ground = {find(min(shown & parts))}
    for g in ground:
        group[g] = find(min(ground))
    ground = find(min(ground))
    free = sorted({find(n) for n in parts} - {ground})
    seen_bodies = sorted({find(n) for n in shown & parts} - {ground})
    if not seen_bodies:
        return 0
    col = {n: 6 * i for i, n in enumerate(free)}
    width = 6 * len(free)
    blocks = []
    for (a, b), rows in inside.items():
        ga, gb = find(a), find(b)
        if ga == gb:
            continue
        for r in rows:
            block = np.zeros((len(r), width))
            if ga in col:
                block[:, col[ga]:col[ga] + 6] -= r
            if gb in col:
                block[:, col[gb]:col[gb] + 6] += r
            blocks.append(block)
    if blocks:
        _, s, vt = _svd(np.vstack(blocks))
        rank = int((s > rank_tol(s)).sum())
        null = vt[rank:].T
    else:
        null = np.eye(width)
    if null.shape[1] == 0:
        return 0
    seen = null[[col[n] + k for n in seen_bodies for k in range(6)]]
    s = _svd(seen, compute_uv=False)
    return int((s > rank_tol(s)).sum()) if s[0] > 1e-9 else 0


def _coupling_hidden(names, dropped, shown, held, edges, moving, locks,
                     relation):
    """Hidden parts the shown parts' motion needs, though nothing hangs on
    them: the part that closes a loop.

    A hidden part is still in the assembly.  When the shown parts can move
    in a way they cannot with it there -- a hidden coupler of a four-bar, a
    hidden axle two shown bars turn on --, dropping it gives the robot a
    motion the CAD does not have.  This compares the shown parts' first-order
    mobility (from the mates, as the build reads each pair) with every part
    in the assembly and without each hidden one, and keeps those whose
    removal changes it.  A hidden part that meets one rigid group of shown
    parts only (a screw, a cover, a part on its own hinge) cannot change it
    and is not tried.

    Parameters
    ----------
    names : set of str
        Every part of the level taking part in the build.
    dropped : set of str
        Hidden parts not kept so far.
    shown : set of str
        The shown parts and the hidden ones kept.
    held : set of str
        Fixed or grounded parts.
    edges : dict
        Pair -> its mate edges (coupling mates left out).
    moving : set of frozenset
        Pairs a limit mate makes move.
    locks : set of frozenset
        Pairs a rigid hidden chain locks together.
    relation : callable
        ``relation(edge)`` as the build classifies it.

    Returns
    -------
    keep : set of str
        Hidden parts to keep as frame-only links.
    unread : set of str
        Dropped hidden parts meeting two or more groups of shown parts
        through a mate whose motion could not be read.
    """
    if not dropped or len(shown) < 2:
        return set(), set()
    pair_rows, unread_pairs = {}, set()
    for key in set(edges) | set(locks) | set(moving):
        a, b = sorted(key)
        rows, unread = _pair_rows(relation, edges.get(key, ()))
        if key in locks:
            rows.append(np.eye(6))
        if unread or (key in moving and not rows):
            unread_pairs.add(key)
        pair_rows[(a, b)] = rows

    # rigid groups: parts every edge between them holds fixed
    group = {n: n for n in names}

    def find(n):
        while group[n] != n:
            group[n] = group[group[n]]
            n = group[n]
        return n

    for (a, b), rows in pair_rows.items():
        if any(len(r) == 6 for r in rows):
            group[find(a)] = find(b)
    for h in held & names:
        group[find(h)] = find(min(held & names))

    neighbors = {}
    for a, b in pair_rows:
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)

    tried, unread = set(), set()
    seen = set()
    for start in sorted(dropped):
        if start in seen:
            continue
        # the hidden parts joined to ``start`` through hidden parts, and the
        # rigid groups of shown parts they meet
        cluster, todo, meets = {start}, [start], set()
        for n in todo:
            for o in neighbors.get(n, ()):
                if o in dropped and o not in cluster:
                    cluster.add(o)
                    todo.append(o)
                elif o in shown:
                    meets.add(find(o))
        seen |= cluster
        if len(meets) < 2:
            continue
        tried |= cluster
        if any(key in unread_pairs for key in map(frozenset, pair_rows)
               if key & cluster):
            unread |= cluster

    if not tried:
        return set(), unread
    parts = set(names) - (dropped - tried)
    target = _shown_mobility(parts, shown, held, pair_rows)
    keep = set()
    for h in sorted(tried):
        if _shown_mobility(parts - {h}, shown, held, pair_rows) > target:
            keep.add(h)
        else:
            parts.discard(h)
    return keep, unread - keep


def _outer_carriers(unit, adjacency, limit_specs=None):
    """The children of instance ``unit`` that carry a mate of an outer level.

    The mates to the instance, and the limit mates collected so far, name
    the part that owns each face by its full path; the child of ``unit``
    on that path owns the mate, wherever it sits below.  It carries the
    outer pair when the mates it owns there hold the pair rigidly (see
    :func:`~.mass._pins_rigidly`: a part bolted to a servo's horn), or it
    owns an end of a limit mate.  Mates that leave the pair a motion (a
    shaft turning in a bearing) or only align faces move the same on the
    part it sits on, and carry nothing.

    Parameters
    ----------
    unit : str
        The instance's build name.
    adjacency : dict
        The build's pairs.
    limit_specs : list of dict or None
        The limit mates collected so far (``a_owner``/``b_owner``).

    Returns
    -------
    set of str
        Child names within the instance's sub-graph.
    """
    pre = unit + "/"

    def child(owner):
        return owner[len(pre):].split("/")[0] \
            if owner and owner.startswith(pre) else None

    carriers = set()
    for key, rec in adjacency.items():
        if unit not in key:
            continue
        mates_of = {}
        for g in rec.get("mates", []):
            for c in {child(o) for o in g.get("owners", [])} - {None}:
                mates_of.setdefault(c, []).append(g)
        # only a part the outer mates hold rigidly carries what the part it
        # sits on cannot: a hinge or slide on it (a shaft in a hidden
        # bearing) moves the same on that part
        carriers |= {c for c, gs in mates_of.items() if _pins_rigidly(gs)}
    return carriers | {child(s.get(k)) for s in limit_specs or ()
                       for k in ("a_owner", "b_owner")} - {None}


def _lock_on_top(adjacency, key):
    """Hold the pair ``key`` rigid on top of the mates it has: a LOCK is
    added to its record (a new record when it has none), except where a
    LOCK, a limit-mate joint or a CAD reference axis already decides it."""
    rec = adjacency.setdefault(key, _lock_record())
    if "LOCK" not in rec["types"] and not (
            rec.get("limit_joint") or rec.get("reference_axis")):
        lock = _lock_record()
        rec["types"] = [*rec["types"], *lock["types"]]
        rec["mates"] = [*(rec.get("mates") or []), *lock["mates"]]


def _join_origin(level, adjacency, kept, world_of, rec_of):
    """Fold one assembly level's origin body into the build's pairs.

    The origin is a body of its own: the parts rigid with it (see
    :func:`~.instance_tree.origin_locked`: held by their recorded mates to
    it, or Fixed) are locked to one of them, the host, on top of their own
    mates, and a part that moves on the origin gets its mates to the origin
    on its pair with the host, where the pair analysis reads them as it
    reads any other.  The origin never becomes a link.  When nothing is
    rigid with it, the origin is free and its mates constrain nothing: they
    are left out, with a note.

    A part whose only tie to the origin is a mate that was not read (see
    :func:`~.instance_tree.origin_unread`) is locked to nothing here: it
    is returned for the caller to treat as ``ground`` was treated before
    the origin mates were recorded.

    Parameters
    ----------
    level : GraphState or SubGraph
        The level, with recorded ``origin`` mates.
    adjacency : dict
        The build's pairs; changed in place.
    kept : dict
        ``{level name: build name}`` of the level's parts in the build.
    world_of : dict
        ``{level name: 4x4 world}`` of the same parts.
    rec_of : callable
        ``rec_of(edge, host)``: the build record of one origin edge, its
        geometry mapped to the world with the host's frame.

    Returns
    -------
    host : str or None
        The level name of the host; None when nothing is rigid with the
        origin.
    limit_joints : list of LimitJoint
        The limit mates to the origin of the parts kept, the origin side
        named after the host; empty when nothing is rigid with the origin.
    unread : list of str
        The level names of the kept parts :func:`origin_unread` names,
        Fixed ones first, then in component order (see
        :func:`~.instance_tree.holding_first`).
    """
    # Fixed parts first, then the component order (see holding_first): not
    # the place in the world, which turning the whole assembly changes
    held = holding_first(level, (n for n in origin_locked(level)
                                 if n in kept))
    unread = holding_first(level, (n for n in origin_unread(level)
                                   if n in kept))
    if unread:
        print(f"        anchors as ground named them, locked to nothing: "
              f"{unread[:4]} (a mate to a component this assembly does not "
              "list)")
    edges = [e for e in level.origin.edges if e.a in kept and e.a not in held]
    limits = [lj for lj in level.origin.limit_joints
              if (lj.b if lj.a == ORIGIN else lj.a) in kept]
    if not held:
        if edges or limits:
            print(f"        {len(edges) + len(limits)} part(s) mated to the "
                  "assembly origin, which nothing holds: those mates are "
                  "left out")
        return None, [], unread
    # the host only names the pairs: every held part is locked to it
    host = held[0]
    for n in held:
        if n != host:
            _lock_on_top(adjacency, frozenset((kept[host], kept[n])))
    for e in edges:
        rec = rec_of(e, host)
        key = frozenset((kept[e.a], kept[host]))
        have = adjacency.get(key)
        if have is None:
            adjacency[key] = rec
            continue
        have["types"] = [*have["types"], *rec["types"]]
        have["mates"] = [*(have.get("mates") or []), *rec["mates"]]
        if have.get("axis") is None:
            have["axis"] = rec.get("axis")
    return host, [lj.model_copy(update={
        "a": host if lj.a == ORIGIN else lj.a,
        "b": host if lj.b == ORIGIN else lj.b}) for lj in limits], unread


def _inner_pairs(sub, kept, world_of, rec_of, locks=()):
    """The pairs the mates inside one sub-assembly give an expanded instance.

    The one place that turns a sub-assembly's own mates into the build's
    pairs: its mate edges, its origin (see :func:`_join_origin`), the parts
    its ``ground`` lists locked together (with recorded origin mates, only
    the ones tied to the origin by a mate that was not read), and the parts
    a rigid hidden chain holds on a fixed part (see :func:`_hidden_anchors`).
    The build of an expanded instance (:func:`_expand_one`) and the decision
    whether a sub-assembly moves (:func:`_subgraph_is_movable`) both read
    them, so a slide the build holds still is not taken for a moving one.

    Parameters
    ----------
    sub : SubGraph
        The sub-assembly's internals.
    kept : dict
        ``{child name: build name}`` of the children taking part.
    world_of : dict
        ``{child name: 4x4 world}`` of the same children.
    rec_of : callable
        ``rec_of(edge, *frame)``: the build record of one mate edge, its
        geometry mapped with the frame of the first of the children
        ``frame`` the build has a frame for.
    locks : collection of frozenset
        Child-name pairs a rigid hidden chain holds together.

    Returns
    -------
    adjacency : dict
        ``frozenset((a, b)) -> record`` of the build names.
    origin_limits : list of LimitJoint
        The limit mates to the sub-assembly's origin (see
        :func:`_join_origin`).
    """
    adjacency = {}
    for e in sub.edges:
        if e.a in kept and e.b in kept:
            adjacency[frozenset((kept[e.a], kept[e.b]))] = rec_of(e, e.a, e.b)
    origin_limits = []
    if getattr(sub, "origin", None) is not None:
        _host, origin_limits, unread = _join_origin(
            sub, adjacency, kept, world_of,
            lambda e, host: rec_of(e, host, e.a))
        grounded = [kept[g] for g in unread]
    else:
        grounded = [kept[g] for g in sub.ground if g in kept]
    # a LOCK record, not just a type string, so the global solve sees its
    # rows: otherwise grounded parts stay free there
    for i in range(1, len(grounded)):
        adjacency.setdefault(frozenset((grounded[0], grounded[i])),
                             _lock_record())
    for pair in locks:
        adjacency.setdefault(frozenset(kept[n] for n in pair), _lock_record())
    return adjacency, origin_limits


def _lock_fixed_together(fixed, adjacency):
    """Lock the parts Fixed in one document together.

    Two parts FIXED in a sub-assembly document cannot move against each other
    whatever else joins them: the lock goes on top of their mates, which
    alone may make them a hinge.  One without any pair stays out: it only
    makes the global solve larger, and the tree hangs it from the others (see
    :func:`_fixed_host`).

    Parameters
    ----------
    fixed : iterable of str
        Build names of the parts Fixed in the document.
    adjacency : dict
        The pairs; changed in place.
    """
    mated = {n for key in adjacency for n in key}
    fixed = sorted(n for n in fixed if n in mated)
    for other in fixed[1:]:
        _lock_on_top(adjacency, frozenset((fixed[0], other)))


def _lock_mate_less_children(comps, adjacency, ground):
    """Fix each mate-less island of expanded sub-assembly children to the
    child fixed to the frame of the sub-assembly that holds it.

    A child with no mate at all (a component-pattern instance, typically),
    or a group of children mated only to each other, keeps its saved place in
    the sub-assembly, so it moves with the unit -- not with the robot's base,
    where the tree would otherwise weld a mate-less island.  The island hangs
    from its own frame-fixed child when it has one.  Runs after the limit
    mates are attached, so a part a limit mate moves is not mate-less.
    """
    names = [c.name for c in comps]
    by_name = {c.name: c for c in comps}
    nbrs = {n: set() for n in names}
    for key in adjacency:
        if len(key) == 2 and all(n in nbrs for n in key):
            a, b = edge_ends(key)
            nbrs[a].add(b)
            nbrs[b].add(a)
    anchor_of = {inst: [c.name for c in held]
                 for inst, held in NameIndex(comps).frame_anchors().items()}
    islands, island_of = [], {}
    for n in names:
        if n in island_of:
            continue
        island, todo = set(), [n]
        while todo:
            m = todo.pop()
            if m in island:
                continue
            island.add(m)
            todo.extend(nbrs[m] - island)
        for m in island:
            island_of[m] = len(islands)
        islands.append(island)

    def up(prefix):
        return prefix.rsplit("/", 1)[0] if "/" in prefix else ""

    def hub_for(island, prefix):
        # only a frame-fixed child (a unit can fix several): hanging a unit's
        # fixed part from one of its MOVING parts (a slider) would make the
        # fixed part ride it
        return next((a for a in anchor_of.get(prefix, ())
                     if a not in island), None)

    for island in islands:
        if any("/" not in m or m in ground for m in island):
            continue
        prefix = min((m.rsplit("/", 1)[0] for m in island), key=len)
        while prefix and not all(below(m, prefix) for m in island):
            prefix = up(prefix)
        anchor = None
        while prefix:
            anchor = hub_for(island, prefix)
            if anchor is not None:
                break
            prefix = up(prefix)
        if anchor is None:
            continue
        member = min(island, key=lambda m: (not by_name[m].sub_anchor,
                                            m.count("/"), m))
        # what the CAD left unsaid is kept on the lock, so the build can
        # say it once the tree is built (mateless.report_unstated_riders)
        # and a force_fixed: row can name the part it rides
        # (assemble.apply_force_fixed)
        adjacency[frozenset((anchor, member))] = {
            "types": ["LOCK"], "axis": None, "mate_less_lock": True,
            "mate_less_island": tuple(sorted(island)),
            "mate_less_of": prefix,
            "mate_less_others": tuple(a for a in anchor_of[prefix]
                                      if a != anchor and a not in island),
            _SYNTHETIC_LOCK: True,
            "mates": [{"type": "LOCK", "etypes": [], "points": [],
                       "dirs": [], "radii": [], "owners": []}]}


# --------------------------------------------------------------------
# Build-time sub-assembly expansion.
#
# A sub-assembly is one rigid link by default.  But some hide real joints
# (a servo unit whose horn turns, a gripper with sliding fingers): for
# those the extracted internals (GraphState.subassemblies) are spliced
# into the parent -- children become components (instance transform
# composed), internal mates become edges, and the top-level mates that
# touched the instance are re-attached to the child that actually owns
# the mated face.
# --------------------------------------------------------------------

def _transform_rec(rec, T):
    """Adjacency record with all geometry mapped through 4x4 ``T``."""
    R = T[:3, :3]
    out = {"types": list(rec["types"]), "axis": None, "mates": []}
    if rec.get("axis") is not None:
        p, d = rec["axis"]
        out["axis"] = (R @ np.asarray(p, float) + T[:3, 3],
                       R @ np.asarray(d, float))
    for g in rec.get("mates", []):
        g2 = dict(g)
        g2["points"] = [list(R @ np.asarray(p, float) + T[:3, 3])
                        for p in g.get("points", [])]
        g2["dirs"] = [list(R @ np.asarray(d, float))
                      for d in g.get("dirs", [])]
        out["mates"].append(g2)
    return out


def _turned_about_axis(rel_saved, rel_posed, axis, min_angle=1e-3,
                       tol=1e-4):
    """Is ``rel_posed`` ``rel_saved`` turned about ``axis``, and nothing else?

    Parameters
    ----------
    rel_saved, rel_posed : numpy.ndarray
        4x4 pose of one part in the frame of the other, as the sub-assembly
        document saved it and as one placed instance shows it.
    axis : tuple of numpy.ndarray
        ``(point, unit direction)`` of the mate axis in that same frame.
    min_angle : float
        Turns smaller than this (radians) are solver noise, not motion.
    tol : float
        Allowed drift of the axis under the motion (metres for the point,
        unit length for the direction).

    Returns
    -------
    bool
        True when the two poses differ by a rotation of at least
        ``min_angle`` that leaves the axis line where it is.
    """
    delta = rel_posed @ np.linalg.inv(rel_saved)
    rot = delta[:3, :3]
    cos = float(np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0))
    if np.arccos(cos) < min_angle:
        return False
    pt, d = axis
    moved_pt = rot @ pt + delta[:3, 3]
    return bool(np.linalg.norm(moved_pt - pt) < tol
                and np.linalg.norm(rot @ d - d) < tol)


def _hardware_names(sub, fasteners):
    """Names of the fastener parts directly inside ``sub``.

    Parameters
    ----------
    sub : SubGraph
        A sub-assembly's internals.
    fasteners : tuple or None
        ``(extra, keep)`` for :func:`is_fastener_part`; None names none.

    Returns
    -------
    set of str
        Child names that are screws, nuts, washers or pins.
    """
    if fasteners is None:
        return set()
    return {cs.name for cs in sub.components
            if is_fastener_part(cs.name, cs.part_path, extra=fasteners[0],
                                keep=fasteners[1])}


def _bearing_evidence(rec, pair, hardware, fasteners, turning):
    """Stamp the radius cut-off's two exemptions onto a sub-assembly edge.

    ``turns_in_cad``: a placed instance shows the pair turned (see
    :func:`observed_turning_pairs`).  ``hardware_free``: the fastener rule
    is on and neither part is a fastener, so a small boss is not a screw.
    """
    rec["turns_in_cad"] = pair in turning
    rec["hardware_free"] = fasteners is not None and not (pair & hardware)


def observed_turning_pairs(graph, fasteners=(None, None)):
    """Sub-assembly mate pairs the CAD itself shows turning about their axis.

    When a placed instance (``deep_worlds``) poses a pair inside a
    sub-assembly at a different angle about its concentric mate than the
    saved sub-assembly does -- a servo whose horn sits at a different angle
    in each instance -- that axis has been seen to rotate.  It is a bearing,
    so it is not welded by the fastener radius cut-off
    (:func:`strict_min_radius`) however small its boss is.

    Parameters
    ----------
    graph : GraphState
        The extracted graph.
    fasteners : tuple or None
        ``(extra, keep)`` for :func:`is_fastener_part` (the config's
        ``fastener:`` / ``not_fastener:``).  A pair with a fastener in it is
        no evidence -- a screw spins in its hole from one instance to the
        next.  None counts every pair.

    Returns
    -------
    dict
        The sub-assembly's key in ``graph.subassemblies`` -> set of ``frozenset((a, b))``
        child-name pairs observed turning.
    """
    subs = getattr(graph, "subassemblies", None) or {}
    tree = InstanceTree(graph)
    deep = tree.posed_worlds
    out = {}
    if not deep:
        return out
    for part_path, instances in _instances(graph, tree)[0].items():
        sub = subs.get(part_path)
        if sub is None:
            continue
        local = {cs.name: cs.world_matrix() for cs in sub.components}
        hardware = _hardware_names(sub, fasteners)
        found = set()
        for e in sub.edges:
            if e.a not in local or e.b not in local \
                    or e.a in hardware or e.b in hardware:
                continue
            axis = mate_relation(_edge_rec(e)).concentric_axis
            if axis is None:
                continue
            inv_a = np.linalg.inv(local[e.a])
            rel_saved = inv_a @ local[e.b]
            axis_a = (inv_a[:3, :3] @ axis[0] + inv_a[:3, 3],
                      inv_a[:3, :3] @ axis[1])
            for path, _world in instances:
                wa = deep.get(f"{path}/{e.a}")
                wb = deep.get(f"{path}/{e.b}")
                if wa is None or wb is None:
                    continue
                rel_posed = (np.linalg.inv(np.array(wa, float).reshape(4, 4))
                             @ np.array(wb, float).reshape(4, 4))
                if _turned_about_axis(rel_saved, rel_posed, axis_a):
                    found.add(frozenset((e.a, e.b)))
                    break
        if found:
            out[part_path] = found
    return out


def _slides_free_inside(sub, rec_of):
    """Does the solve of ``sub``'s own pairs free a joint its edges weld?

    An edge that leaves only a slide along its concentric axis classifies
    fixed on its own; the assembly-wide solve
    (:func:`~.solver._demote_globally_locked`) is what makes it prismatic
    when nothing else holds it.  The expansion decision asks that same
    solve, on the pairs an expanded instance of ``sub`` gives the build
    (:func:`_inner_pairs`, the parts Fixed in the document locked
    together), so a free rod expands whatever stops its turn, and a slide
    the origin, the ground or a Fixed part holds does not.  Hidden parts
    are counted: SolidWorks solves their mates, and which ones are hidden
    is a matter of each instance.  The mates outside the sub-assembly are
    not known here; the build's own solve judges them once expanded.

    Parameters
    ----------
    sub : SubGraph
        The sub-assembly's internals.
    rec_of : callable
        ``rec_of(edge, *frame)``: the record the build makes of one of its
        mate edges (see :func:`_inner_pairs`).

    Returns
    -------
    bool
    """
    if not sub.edges:
        return False
    kept = {cs.name: cs.name for cs in sub.components}
    world_of = {cs.name: cs.world_matrix() for cs in sub.components}
    adjacency, _limits = _inner_pairs(sub, kept, world_of, rec_of)
    _lock_fixed_together((cs.name for cs in sub.components if cs.fixed),
                         adjacency)
    edge = {k: mate_relation(rec).joint for k, rec in adjacency.items()}
    welded = {k for k, j in edge.items() if j[0] == "fixed"}
    if not welded:
        return False
    from .solver import _demote_globally_locked
    with _report.ignoring():
        _demote_globally_locked(sub.components, adjacency, edge)
    return any(edge[k][0] != "fixed" for k in welded)


def _subgraph_is_movable(sub, subs, _seen=None, min_radius=None,
                         use_limit_joints=True, turning=None,
                         part_path=None, fasteners=None, solving=False,
                         lock_rotation=False, instance=None,
                         deep_solving=None):
    """Does any internal mate edge -- at ANY nesting depth -- classify as a
    movable joint?  Internal edges are judged in strict mode (sub-assembly
    fastener heuristics).  Recurses so a rigid wrapper around a moving unit
    still expands.  A limit mate inside counts as movable: its plain
    DISTANCE/ANGLE edge alone classifies fixed.

    ``turning`` is :func:`observed_turning_pairs`' result and ``part_path``
    the key of ``sub`` in it; ``fasteners`` is the ``(extra, keep)`` fastener
    rule (None: off).  Together they decide which small bosses are exempt
    from the fastener radius cut-off (see :func:`classify_edge_auto`).
    With ``solving``, a nested sub-assembly SolidWorks solves as rigid is
    not looked into: nothing in it moves in its parent.  Its mode is the one
    ``deep_solving`` (``GraphState.deep_solving``) records for it under
    ``instance``, the full nested path of ``sub``'s instance, else the
    default its parent document saves.  ``lock_rotation``
    applies the CAD's Lock rotation of concentric mates (see
    :func:`~.mate_relation.mate_records`)."""
    _seen = _seen if _seen is not None else set()
    turning = turning or {}
    if use_limit_joints and getattr(sub, "limit_joints", None):
        return True
    seen_turning = turning.get(part_path, ())
    hardware = _hardware_names(sub, fasteners)

    record = _level_records(sub, {cs.name for cs in sub.components},
                            lock_rotation)

    def rec_of(e, *_frame):
        # the sub-assembly's own frame: no mapping
        rec = record(e)
        rec["strict"] = True
        rec["strict_min_radius"] = min_radius
        _bearing_evidence(rec, frozenset((e.a, e.b)), hardware, fasteners,
                          seen_turning)
        return rec

    def moves(e):
        return mate_relation(rec_of(e)).movable

    if any(moves(e) for e in sub.edges):
        return True
    if _slides_free_inside(sub, rec_of):
        return True
    # a part moving on the origin moves against the parts rigid with it
    # (see _join_origin); with none, the origin's mates are left out
    origin = getattr(sub, "origin", None)
    held = set(origin_locked(sub)) if origin is not None else set()
    if held and ((use_limit_joints and origin.limit_joints) or any(
            moves(e) for e in origin.edges if e.a not in held)):
        return True
    for cs in sub.components:
        p = subgraph_key_of(subs, cs) if instances_subassembly(cs) else None
        if solving:
            child = f"{instance}/{cs.name}" if instance else None
            mode = (deep_solving or {}).get(child) or getattr(cs, "solving",
                                                              None)
            if mode == "rigid":
                continue
            # nested modes differ per instance: guard the walk by the files
            # on this branch only, not by every file seen so far
            if p and p in subs and p not in _seen:
                if _subgraph_is_movable(subs[p], subs, _seen | {p},
                                        min_radius, use_limit_joints,
                                        turning, p, fasteners, solving,
                                        lock_rotation, child, deep_solving):
                    return True
            continue
        if p and p in subs and p not in _seen:
            _seen.add(p)
            if _subgraph_is_movable(subs[p], subs, _seen, min_radius,
                                    use_limit_joints, turning, p,
                                    fasteners, solving, lock_rotation):
                return True
    return False


def _own_reflections(inst, view, mass):
    """``{child name: signs}`` of an expanded opposite-hand instance's
    children (:meth:`~..mass_model.MassModel.own_reflection`); empty, said
    in the report, when a child fits no reflection of its own frame's axes,
    and its children are then placed as recorded."""
    out = {}
    for kid in view.node.children:
        try:
            signs = mass.own_reflection(kid)
        except ValueError as e:
            _report.note("cad", f"sub-assembly '{inst.name}': {e}; its parts "
                         "are placed turned, not reflected",
                         subject=inst.link_name)
            return {}
        if signs is not None:
            out[kid.name] = signs
    return out


def _expand_one(inst, view, comps, adjacency, ground, min_radius=None,
                use_limit_joints=True, limit_specs=None, turning=None,
                fasteners=None, weld_fasteners=True, mass=None, rigid=False,
                lock_rotation=False, opposite_hand=False, beyond=False,
                hidden_links=frozenset(), hidden_out=None):
    """Splice the internals of sub-assembly instance ``inst`` into the build.

    Parameters
    ----------
    inst : Component
        The instance, a component of ``comps``.
    view : InstanceView
        The same instance in the graph's instance tree: its sub-graph,
        hidden children, as-posed child worlds and the children holding it.
    comps, adjacency, ground
        The build so far.
    min_radius, use_limit_joints, limit_specs, turning, fasteners, \
weld_fasteners
        As for :func:`_expand_subassemblies`.
    mass : MassModel, optional
        Mass properties of the instance tree: the hidden children's weight
        is carried by the parts kept (see :func:`_carry_hidden_mass`).
        None leaves it out.
    rigid : bool
        SolidWorks solves the instance as rigid: every child is welded
        where it sits, whatever the mates inside say, and no hidden child
        is kept as a joint anchor.  The mates to parts outside still make
        joints.
    lock_rotation : bool
        Apply the CAD's Lock rotation of concentric mates (see
        :func:`~.mate_relation.mate_records`).
    opposite_hand : bool
        The instance is an opposite-hand configuration (see
        :meth:`~.mass_model.MassModel.opposite_hand`).
    beyond : bool
        The instance's Override Mass Properties record says more than its
        parts (see :meth:`~.mass_model.MassModel.holds_beyond`).
    hidden_out : list, optional
        Receives the instance path of every hidden child dropped.

    Returns
    -------
    tuple
        The new ``(comps, adjacency, ground)``.
    """
    sub = view.subgraph
    T = inst.world
    turning = turning or set()
    hardware = _hardware_names(sub, fasteners)
    names = {cs.name for cs in sub.components}
    links = sw2urdf_hidden_links(hidden_links, inst.name)
    supports, locks = set(view.hidden) & links, set()
    if not rigid:
        supports, locks = _hidden_anchors(
            sub, names, set(view.hidden), use_limit_joints, strict=True,
            min_radius=min_radius, hardware=hardware, fasteners=fasteners,
            turning=turning, weld_fasteners=weld_fasteners,
            lock_rotation=lock_rotation, links=links,
            carriers=_outer_carriers(inst.name, adjacency, limit_specs))
    print(f"      expanding sub-assembly '{inst.name}' "
          f"({len(sub.components)} children"
          + (", solved as rigid: welded" if rigid else "") + ")")
    used_links = {c.link_name for c in comps}
    own = _own_reflections(inst, view, mass) if opposite_hand else {}
    children, name_map, local_of, world_of = [], {}, {}, {}
    child_of, dropped = {}, []
    flexible = 0
    kid_nodes = {n.name: n for n in view.node.children}
    for cs in sub.components:
        gname = f"{inst.name}/{cs.name}"
        if cs.name in view.hidden and cs.name not in supports:
            dropped.append(cs)
            if hidden_out is not None:
                hidden_out.append(gname)
            continue
        ln = unique_link(expanded_link_name(inst.link_name, cs.link_name),
                         used_links)
        local = cs.world_matrix()
        # a FLEXIBLE sub-assembly poses its internals differently per
        # instance: prefer the actual as-posed world captured from the root
        world = view.child_world(cs.name, local, T)
        if cs.name in view.deep and not np.allclose(world, T @ local,
                                                    atol=1e-6):
            flexible += 1
        kid = kid_nodes.get(cs.name)
        empty = is_bodiless(cs, kid.subgraph if kid is not None else None)
        children.append(make_component(
            cs, name=gname, link_name=ln, world=world, nested=True,
            sub_anchor=view.is_anchor(cs.name),
            hidden_support=cs.name in supports, bodiless=empty))
        # an appearance set on the instance covers everything inside it; else
        # the one this child has in this instance, which the record shared by
        # every instance of the file cannot say
        children[-1].color = (inst.color if inst.color is not None
                              else view.colors.get(cs.name, cs.color))
        children[-1].instance_links = {**inst.instance_links,
                                       inst.name: inst.link_name}
        if children[-1].sub_anchor:
            children[-1].frame_anchor_of = (inst.name,) + (
                tuple(inst.frame_anchor_of) if inst.sub_anchor else ())
            children[-1].frame_anchor_worlds = {
                inst.name: np.asarray(T, float).copy(),
                **(inst.frame_anchor_worlds if inst.sub_anchor else {})}
        if cs.fixed:
            children[-1].fixed_in = (inst.name, *inst.fixed_in)
        if cs.name in own:
            # the part there is the opposite-hand copy of the one recorded
            reflect_own_frame(children[-1], children[-1], own[cs.name])
            children[-1].own_reflection = own[cs.name]
        name_map[cs.name] = gname
        local_of[cs.name] = local
        # where the part the graph records is in the robot: mates on its
        # faces move with it
        world_of[cs.name] = world @ _reflection(own.get(cs.name, (1, 1, 1)))
        child_of[cs.name] = children[-1]
    if flexible:
        print(f"        ({flexible} children re-posed from the live "
              f"instance state -- flexible sub-assembly)")
    relation = _edge_relation(
        sub, names, strict=True, min_radius=min_radius, hardware=hardware,
        fasteners=fasteners, turning=turning, weld_fasteners=weld_fasteners,
        lock_rotation=lock_rotation)
    if mass is not None:
        _carry_hidden_mass(inst, view, mass, child_of, dropped, relation,
                           own)
    _keep_overridden_mass(
        inst, children, {name_map[n]: pose for n, pose in local_of.items()},
        opposite_hand, beyond)
    if inst.carried_mass:
        _pass_carried_mass(inst, view, child_of, relation)
    child_names = set(name_map.values())
    child_of_name = {c.name: c for c in children}

    # internal edges -> world frame, instance-global names; classified in
    # strict mode (fastener-radius heuristics) at build time.  The mate
    # geometry is stored in the sub-assembly's SAVED frame; for a flexible
    # instance the joint moved with its child, so map sub-frame -> world
    # through the part that owns the mate's face, which may sit deeper than
    # the child it is filed under (see InstanceView.mate_end):
    #     M = world_actual(owner) @ inv(local(owner))
    def end(side, owner):
        if side not in local_of:
            return None
        return view.mate_end(side, owner, local_of[side], world_of[side])

    def sub_to_world(*ends):
        for e in ends:
            if e is None:
                continue
            try:
                return e[2] @ np.linalg.inv(e[1])
            except np.linalg.LinAlgError:
                continue    # no usable frame for this owner: try the other
        return T

    def mate_to_world(owners, sides):
        # through the part owning the mate's face on the first of ``sides``
        # the build has a frame for
        return sub_to_world(*(
            end(side, next((o for o in owners if o and (
                o == side or o.startswith(side + "/"))), None))
            for side in sides))

    def internal_rec(e, *frame):
        raw = _edge_rec(e, lock_rotation, sub, say=True)
        # each mate moves with the part that owns its faces: two mates of
        # one edge can belong to different parts of a nested unit (its case
        # and its turned horn), so one frame for the whole edge misplaces
        # the other's.  The edge's axis is its concentric mate's.
        axis_mate = next((g for g in raw["mates"]
                          if g.get("type") == "CONCENTRIC"),
                         raw["mates"][0] if raw["mates"] else {})
        rec = _transform_rec({**raw, "mates": []}, mate_to_world(
            axis_mate.get("owners", []), frame))
        rec["mates"] = [
            _transform_rec({"types": [g["type"]], "mates": [g]},
                           mate_to_world(g.get("owners", []), frame))
            ["mates"][0] for g in raw["mates"]]
        rec["strict"] = True
        rec["strict_min_radius"] = min_radius
        _bearing_evidence(rec, frozenset((e.a, e.b)), hardware, fasteners,
                          turning)
        for g in rec["mates"]:
            g["owners"] = [f"{inst.name}/{o}" if o else ""
                           for o in g.get("owners", [])]
        return rec

    # the mates inside, the origin's (the parts it holds are locked
    # together, its mates to the others go on their pair with a held part),
    # the grounded parts and the rigid hidden chains: see _inner_pairs.
    # Solved as rigid, every child is welded where it sits instead
    origin_limits = []
    # the children holding the unit: Fixed or held by its origin
    held = [name_map[n] for n in view.holders() if n in name_map]
    if rigid:
        # every child is welded to the one holding the unit; the pairs its
        # mates join keep their own records beside the weld, for a joints:
        # row that makes one move (records.row_record)
        inner, _ = _inner_pairs(sub, name_map, world_of, internal_rec)
        for key, rec in inner.items():
            a, b = sorted(key)
            child_of_name[a].welded_over[b] = rec
            child_of_name[b].welded_over[a] = rec
        if children:
            anchor = (held or [children[0].name])[0]
            for c in children:
                if c.name != anchor:
                    adjacency.setdefault(frozenset((anchor, c.name)),
                                         _lock_record())
    else:
        inner, origin_limits = _inner_pairs(sub, name_map, world_of,
                                            internal_rec, locks)
        adjacency.update(inner)

    # limit mates authored inside the sub-assembly: same sub-frame -> world
    # mapping as its edges, so the slide/hinge axis follows a flexible pose.
    # Collected, not attached: a side may sit in a nested sub-assembly that
    # is expanded later (see from_graph)
    n_lim = 0
    sub_limits = [*(getattr(sub, "limit_joints", None) or []), *origin_limits]
    for lj in (sub_limits if use_limit_joints and not rigid else []):
        if lj.a not in name_map or lj.b not in name_map:
            continue
        end_a = end(lj.a, getattr(lj, "a_owner", None))
        end_b = end(lj.b, getattr(lj, "b_owner", None))
        spec = _limit_spec(lj, inst.name + "/", sub_to_world(end_a, end_b))
        # the stops count from the sub-assembly document's pose; URDF
        # position 0 is this instance's pose (#504), both of the parts
        # the mate's faces belong to
        offset, off_axis = _posed_limit_offset(
            lj, end_a[1], end_b[1], end_a[2], end_b[2])
        unit, scale = ("deg", np.degrees(1.0)) if lj.type == "revolute" \
            else ("mm", 1000.0)
        label = f"limit mate {spec['a']!r} <-> {spec['b']!r}"
        if off_axis > 1e-4:
            _report.note("cad", f"{label}: this flexible instance moves the "
                         "pair off the joint axis by "
                         f"{off_axis * scale:.3g} "
                         f"{unit}; its range counts from the motion along "
                         "the axis only", subject=spec["a"])
        if abs(offset) > 1e-6:
            spec["lower"] = lj.lower - offset
            spec["upper"] = lj.upper - offset
            print(f"        {label}: range measured from the pose in the "
                  f"robot ({offset * scale:+.4g} {unit} from the "
                  "sub-assembly document)")
            if not spec["lower"] - 1e-6 <= 0.0 <= spec["upper"] + 1e-6:
                _report.note("cad", f"{label}: the pose in the robot is "
                             "outside the mate's stops "
                             f"[{spec['lower'] * scale:.4g}, "
                             f"{spec['upper'] * scale:.4g}] {unit}; "
                             "range kept as measured", subject=spec["a"])
        if limit_specs is not None:
            limit_specs.append(spec)
        n_lim += 1
    if n_lim:
        print(f"        {n_lim} limit-mate joint(s) inside "
              f"(SolidWorks sliders/hinges)")

    # the children holding the unit the expansion leaves out (hidden)
    held_out = {n for n in view.holders() if n not in name_map}

    def child_of_owner(owner):
        # inst.name itself may contain '/' once expansion nests, so match
        # by prefix, not by first path segment
        pre = inst.name + "/"
        if owner and owner.startswith(pre):
            tail = owner[len(pre):].split("/")[0]
            cand = pre + tail
            if cand in child_names:
                return cand
            if tail in held_out and held:
                # a hidden part holding the unit stands as the unit does
                return held[0]
        return None

    def nearest_child(point):
        return pick_min(children, lambda c: float(np.linalg.norm(
            c.world[:3, 3] - np.asarray(point, float)))).name

    def regroup(rec):
        # a record on the whole unit -> its mates per child they belong to
        groups, leftovers = {}, []
        for g in rec.get("mates", []):
            target = None
            for o in g.get("owners", []):
                target = child_of_owner(o)
                if target:
                    break
            if target is None and g.get("type") == "LOCK" \
                    and not g.get("owners"):
                # a lock the build put on the whole unit holds the child
                # that holds the unit, not one that moves inside
                target = held[0] if held else None
            (groups.setdefault(target, []) if target else leftovers) \
                .append(g)
        if leftovers:
            if groups:
                tgt = max(groups, key=lambda t: len(groups[t]))
            else:
                pts = [p for g in leftovers for p in g.get("points", [])]
                tgt = nearest_child(np.mean(np.asarray(pts, float), axis=0)
                                    if pts else inst.world[:3, 3])
            groups.setdefault(tgt, []).extend(leftovers)
        return groups

    def add_mates(rec2, gs):
        for g in gs:
            rec2["types"].append(g["type"])
            rec2["mates"].append(g)
            if rec2["axis"] is None and g["type"] == "CONCENTRIC":
                rec2["axis"] = mate_axis_line(g)

    # top-level edges that touched the collapsed instance -> per-child edges
    for key in [k for k in list(adjacency) if inst.name in k]:
        rec = adjacency.pop(key)
        others = [x for x in key if x != inst.name]
        if not others:
            continue
        other = others[0]
        for tgt, gs in regroup(rec).items():
            add_mates(adjacency.setdefault(
                frozenset((tgt, other)),
                {"types": [], "axis": None, "mates": []}), gs)
    # the welded pairs of a rigid unit the instance sat in, alike
    for c in comps:
        rec = c.welded_over.pop(inst.name, None)
        if rec is None:
            continue
        for tgt, gs in regroup(rec).items():
            rec2 = c.welded_over.setdefault(
                tgt, {"types": [], "axis": None, "mates": []})
            child_of_name[tgt].welded_over[c.name] = rec2
            add_mates(rec2, gs)

    # a mate between three parts names all of them, on whichever pair it is
    # filed: the unit's own plane stays with the child that holds the unit,
    # or no part of the build would own it
    holder = None
    for rec in adjacency.values():
        for g in rec.get("mates") or ():
            owners = g.get("owners") or ()
            if len(owners) > 2 and inst.name in owners:
                holder = holder or (
                    held or [nearest_child(inst.world[:3, 3])])[0]
                g["owners"] = own_mirror_plane(
                    g, lambda o: o == inst.name, holder)

    # The parts FIXED in the sub-assembly document (`ground` lists only those
    # mated to its origin) are locked together (see _lock_fixed_together).
    # Done once the outside mates are on the children, which may be the only
    # ones a fixed part has.
    comps = [c for c in comps if c.name != inst.name] + children
    for unit in (inst.name, *inst.fixed_in):
        _lock_fixed_together((c.name for c in comps if unit in c.fixed_in),
                             adjacency)

    if inst.name in ground:
        # the instance was grounded as a whole; what stays put inside it is
        # the child fixed to its frame, which need not be the nearest one
        ground.discard(inst.name)
        ground.update(held or [nearest_child(inst.world[:3, 3])])
    return comps, adjacency, ground


def _named_inside(node, exclude):
    """The topmost nodes below ``node`` an ``exclude:`` entry names."""
    out = []

    def walk(n):
        for child in n.children:
            if exclude.names(child.path, child.link_name or child.link_stem):
                out.append(child)
            else:
                walk(child)

    walk(node)
    return out


def _why_not_left_out(comp, node, cut, tree, mass):
    """Why the parts ``cut`` cannot be taken out of the kept-whole
    ``node``, or None."""
    from ..posed_mesh import why_not_without

    if comp.inertial_override:
        return "its link's inertial is given as a whole"
    whole = [n for n in [node, *node.topmost(cut)]
             if any(mass.opposite_hand(up) for up in _up_to(n, node))]
    if whole:
        return ("it is an opposite-hand configuration, whose parts the "
                "graph holds as the configuration it mirrors")
    if mass.without(node, cut) is None:
        return ("a part left in has no known mass, or nothing left "
                "weighs anything")
    if not comp.mesh_file:
        return "it has no mesh to draw it from"
    return why_not_without(node, cut, tree, mass)


def _up_to(n, top):
    """``n`` and the instances it sits in, up to ``top`` included."""
    out = []
    while n is not None:
        out.append(n)
        if n is top:
            break
        n = n.parent
    return out


def parts_left_out(comps, tree, mass, exclude):
    """The parts inside the sub-assemblies kept whole that ``exclude:``
    takes out.

    The one place that decides which parts a kept-whole link is made of:
    its mass (:func:`_weigh_whole_instances`), its shape
    (:func:`~..posed_mesh.pose_whole_instances`) and the build's list of
    excluded parts read what this returns.  A part is taken out the way a
    hidden one is left out of the shape: the instance is weighed from the
    other parts and drawn without it.  Where that cannot be done, the entry is
    reported, naming the parts it keeps.

    Parameters
    ----------
    comps : list of Component
        The build's components after expansion.
    tree : InstanceTree
        The graph's instance tree.
    mass : MassModel
        Mass properties of that tree.
    exclude : ExcludeList
        The ``exclude:`` entries.

    Returns
    -------
    left : list of InstanceNode
        The topmost nodes taken out, in the components' order.
    whole : list of str
        Components every part of which is taken out: the build removes
        them as a whole.
    """
    left, whole = [], []
    if not exclude:
        return left, whole
    for c in comps:
        if (not instances_subassembly(c) or c.frame_only
                or exclude.names(c.name, c.link_name)):
            continue
        node = tree.find(c.name)
        if node is None or not node.children:
            continue
        named = _named_inside(node, exclude)
        if not named:
            continue
        cut = frozenset(n.path for n in named)
        if not node.placed_parts(left_out=cut):
            whole.append(c.name)
            continue
        why = _why_not_left_out(c, node, cut, tree, mass)
        if why is not None:
            _report.note(
                "cad",
                f"exclude: keeps {', '.join(repr(n.path) for n in named)} "
                f"in sub-assembly '{c.name}', kept whole: {why}",
                subject=c.link_name)
            continue
        left.extend(named)
    return left, whole


def _weigh_whole_instances(comps, tree, mass, left_out=frozenset()):
    """Weigh each sub-assembly kept whole as its parts sit in the robot.

    The extract reads a sub-assembly's mass properties from its document,
    with its parts where that document puts them.  Two kinds of instance
    kept whole need more than that record:

    * a record with no ``sw_mass`` (reading it failed): the link would fall
      back to a mesh estimate or a placeholder, while the same instance
      expanded weighs its parts.  SolidWorks' mass properties of a
      sub-assembly are its parts' (hidden ones included), so when every
      part has a SolidWorks mass the instance takes their total, centre of
      mass and inertia, at the parts' poses in it;
    * a flexible instance, whose parts the robot poses apart from the
      document: the record's centre of mass and tensor belong to the
      document's pose, so the parts' share moves to where they are.  An
      opposite-hand configuration, whose parts only look posed apart
      because the graph describes the configuration it mirrors, keeps its
      record; so does a record that matches no arrangement of its parts.
      Both are noted.

    Both are :class:`~.mass_model.MassModel`'s; an instance kept whole
    inside an expanded one is weighed the same way, so expanding an
    instance or keeping it whole leaves its weight where it was.

    An instance that ``exclude:`` takes parts out of
    (:func:`parts_left_out`) weighs the rest
    (:meth:`~.mass_model.MassModel.without`).

    Parameters
    ----------
    comps : list of Component
        The build's components; a kept-whole instance's ``sw_mass``,
        ``sw_com`` and ``sw_inertia`` change in place.
    tree : InstanceTree
        The graph's instance tree.
    mass : MassModel
        Mass properties of that tree.
    left_out : collection of str, optional
        The instance paths :func:`parts_left_out` takes out.
    """
    for c in comps:
        if (not instances_subassembly(c) or c.frame_only
                or c.inertial_override):
            continue
        node = tree.find(c.name)
        if node is None or not node.children:
            continue
        cut = node.topmost(left_out)
        if cut:
            info = in_frame(mass.without(node, left_out),
                            np.linalg.inv(c.world) @ node.world)
            _set_whole_inertial(c, info)
            print(f"      sub-assembly '{c.name}' kept whole without the "
                  f"{len(cut)} parts exclude: takes out: {c.sw_mass:.6g} kg")
            continue
        unweighed = c.sw_mass is None
        if not unweighed and mass.mirrored(node):
            print(f"      sub-assembly '{c.name}' is an opposite-hand "
                  "configuration: its parts sit where its document puts "
                  "them, so it keeps its SolidWorks mass properties")
            continue
        if not unweighed and mass.unmatched(node):
            print(f"      sub-assembly '{c.name}' is posed apart from its "
                  "document, but its SolidWorks mass properties match no "
                  "arrangement of its parts; kept whole, it keeps them as "
                  "recorded")
            continue
        if not unweighed and not mass.moved(node):
            continue
        info = whole_instance_inertial(node, mass, c.world)
        if info is None or not info["mass"] > 0:
            continue
        before = None if unweighed else np.asarray(c.sw_com, float)
        _set_whole_inertial(c, info)
        if unweighed:
            print(f"      sub-assembly '{c.name}' has no SolidWorks mass; kept "
                  f"whole, it weighs its parts: {c.sw_mass:.6g} kg")
            continue
        shift = np.linalg.norm(np.asarray(c.sw_com) - before) * 1000
        kept = (", its tensor kept: the record disagrees with its parts"
                if info.get("method", "").endswith("+posed-com") else "")
        print(f"      sub-assembly '{c.name}' is posed apart from its "
              f"document; kept whole, its centre of mass moves {shift:.3g} mm "
              f"with its parts{kept}")


def _set_whole_inertial(comp, info):
    """Give a kept-whole instance the inertial weighed from its parts.

    The tree's records are SolidWorks' own; an instance inside an expanded
    one with Override Mass Properties was scaled to its share of that
    override (``comp.mass_scale``, see :func:`._keep_overridden_mass`), as
    its parts would be had it been expanded too, and given its share of an
    overridden centre of mass and tensor (``comp.mass_shift``), so the
    inertial weighed from its parts is scaled and moved alike.
    """
    m, inertia = scale_mass(info["mass"], info["inertia"], comp.mass_scale)
    info = dict(info, mass=m, inertia=inertia)
    if comp.mass_shift is not None:
        info = shifted_mass(info, *comp.mass_shift)
    comp.sw_mass, comp.sw_com = info["mass"], list(info["com"])
    comp.sw_inertia = list(info["inertia"])


def _expand_subassemblies(graph, comps, adjacency, ground,
                          expand=None, no_expand=None,
                          force_no_expand=None, min_radius=None,
                          use_limit_joints=True, limit_specs=None,
                          fasteners=(None, None), weld_fasteners=True,
                          hidden_mass=True, policy=None, exclude=None,
                          left_out=None, whole_out=None,
                          hidden_links=frozenset(), hidden_out=None):
    """Expand the instances ``policy`` expands.  The limit mates inside them
    are appended to ``limit_specs`` for :func:`from_graph` to attach.
    ``hidden_mass`` keeps the weight of an expanded instance's hidden parts
    (see :func:`_carry_hidden_mass`).  ``exclude``, an
    :class:`~..name_index.ExcludeList`, takes parts out of the instances
    kept whole: the nodes taken out are appended to ``left_out`` and the
    names of instances left with no part to ``whole_out`` (see
    :func:`parts_left_out`).  ``hidden_out`` receives the instance path of
    every hidden child an expansion drops.

    ``policy`` is the :class:`~.representation.RepresentationPolicy` that
    keeps each instance whole or expands it.  Without one, it is made from
    ``expand``/``no_expand`` (case-insensitive substrings from the joint
    config), ``force_no_expand`` (an exact-name hold list used by
    auto-applied SW2URDF link components; explicit ``expand`` still wins),
    ``min_radius``, ``use_limit_joints`` and ``fasteners``.  The expansion
    itself reads ``min_radius``, ``use_limit_joints`` and ``fasteners`` from
    the policy.
    """
    subs = getattr(graph, "subassemblies", None) or {}
    if not subs:
        return comps, adjacency, ground
    if policy is None:
        policy = RepresentationPolicy(
            graph, expand=expand or (), no_expand=no_expand or (),
            hold=force_no_expand or (), min_radius=min_radius,
            use_limit_joints=use_limit_joints, fasteners=fasteners)
    min_radius = policy.min_radius
    use_limit_joints = policy.use_limit_joints
    fasteners = policy.fasteners
    turning = policy.turning
    empty_noted = set()

    def want(inst):
        rep = policy.decide(inst.name, frame_only=inst.frame_only)
        if rep.reason == NO_LOADED_PARTS and inst.name not in empty_noted:
            # every part suppressed, or its file missing
            empty_noted.add(inst.name)
            print(f"      sub-assembly '{inst.name}' has no loaded parts "
                  "(suppressed or missing in the CAD); kept whole")
        return rep.expand

    tree = policy.tree
    mass = MassModel(tree)
    while True:
        inst = next((c for c in comps
                     if instances_subassembly(c) and want(c)), None)
        if inst is None:
            left, whole = parts_left_out(comps, tree, mass, exclude)
            if left_out is not None:
                left_out.extend(left)
            if whole_out is not None:
                whole_out.extend(whole)
            _weigh_whole_instances(comps, tree, mass,
                                   frozenset(n.path for n in left))
            return comps, adjacency, ground
        view = tree.view(inst.name)
        if view is None or view.node.part_path != inst.part_path:
            raise RuntimeError(
                f"sub-assembly instance {inst.name!r} is not in the graph's "
                "instance tree")
        comps, adjacency, ground = _expand_one(
            inst, view, comps, adjacency, ground, min_radius=min_radius,
            use_limit_joints=use_limit_joints, limit_specs=limit_specs,
            turning=turning.get(tree.subgraph_key(view.node)),
            fasteners=fasteners,
            weld_fasteners=weld_fasteners,
            mass=mass if hidden_mass else None,
            opposite_hand=mass.opposite_hand(view.node),
            beyond=mass.holds_beyond(view.node),
            rigid=policy.solves_rigid(view.node),
            lock_rotation=policy.lock_rotation, hidden_links=hidden_links,
            hidden_out=hidden_out)
