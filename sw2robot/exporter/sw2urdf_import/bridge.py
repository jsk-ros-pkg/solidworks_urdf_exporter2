"""Turn a parsed SW2URDF payload into a link/joint mapping.

The payload states the configuration outright, so this route infers nothing:
it resolves each payload link to the component(s) it names -- at any depth:
a part inside a sub-assembly binds to that part, and the build expands the
sub-assemblies on its path -- each joint to
the named RefAxis / CoordSys features, and mirrors limits when the axis sign
is normalised.  Everything it cannot resolve is reported and refused rather
than guessed -- except a stale component entry of a link (an instance renamed
or replaced since the configuration was saved), which is reported and
dropped as long as another entry of that link still resolves.

A link with no component is a frame.  As a leaf it becomes a port; as the
root, or with children, it becomes a frame-only link of the tree, keyed by
:func:`._common.frame_link_key` wherever the mapping is keyed by component.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .. import report
from ..instance_tree import InstanceTree, find_subgraph
from ..joint_types import at_most_one_dof, is_single_dof
from ..jointcfg import CALIBRATION_RANGE, SAFETY_RANGE, turned_range
from ..name_index import below, within
from ._common import (
    _SCOPED_COORDSYS_RE,
    _component_translation,
    _coord_matrix,
    _direction_problem,
    _field,
    _normalize_axis_direction,
    _point_line_distance,
    _unit,
    _warn,
    frame_link_key,
)


def _payload_component_path(pid_value, pid_names=None):
    """The instance path a payload PID entry names (``"body-1/plate-2"``).

    Parameters
    ----------
    pid_value : str
        The name stored in the PID (``"body-1@robot/plate-2@body"``).
    pid_names : mapping of str to str, optional
        Stored PID name -> the component SolidWorks resolved it to at
        extract time (``"body-1/plate-2"``).  Without an entry the name
        stored in the PID is used, each segment cut at its ``@``.

    Returns
    -------
    str
        The full nested instance path; ``""`` when a segment is empty.
    """
    text = str(pid_value or "").strip()
    resolved = (pid_names or {}).get(text)
    if resolved:
        parts = str(resolved).split("/")
    else:
        parts = [seg.split("@", 1)[0] for seg in text.split("/")]
    if any(not seg.strip() for seg in parts):
        return ""
    return "/".join(seg.strip() for seg in parts)


def _nested_components(tree):
    """Every instance a payload link can bind to, by full nested path.

    Parameters
    ----------
    tree : InstanceTree
        The graph's instance tree, top-level components posed by their
        record's ``world`` (``pose_roots=False``), as the expansion poses
        them.

    Returns
    -------
    dict
        Path -> the record of a top-level component (hidden ones included,
        as the top-level route always took them), or a ``name`` /
        ``part_path`` / ``world`` dict for a visible nested instance, its
        ``world`` the one the expansion gives it.
    """
    return {node.path: node.record if node.parent is None else
            {"name": node.path, "part_path": node.part_path,
             "world": node.world.ravel().tolist()}
            for node in tree if node.parent is None or not node.effective_hidden}


def _deepest_node(tree, path):
    """The deepest node of ``tree`` on instance path ``path``.

    Parameters
    ----------
    tree : InstanceTree
        The instance tree.
    path : str
        A full nested instance path.

    Returns
    -------
    InstanceNode or None
        The node of the longest prefix of ``path`` the tree has; None when
        not even its first segment names a top-level component.
    """
    level, node = tree.roots, None
    for name in path.split("/"):
        step = next((n for n in level if n.name == name), None)
        if step is None:
            break
        node, level = step, step.children
    return node


def _ancestors(node):
    """The instances above ``node``, nearest first.

    Parameters
    ----------
    node : InstanceNode
        A node of an instance tree.

    Returns
    -------
    list of InstanceNode
    """
    out = []
    while node.parent is not None:
        node = node.parent
        out.append(node)
    return out


def _payload_float(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    # NaN / inf state no value; the joints.yaml refuses them, so they must
    # not be carried into one
    return number if math.isfinite(number) else None


def _ordered_limits(joint_rec):
    """Put the add-in's ``lower``/``upper`` of ``joint_rec`` in order.

    The one place the add-in's limits are read: everything later (URDF,
    joints.yaml, editor, mirrored or turned joints) sees the ordered pair,
    so it is reported here once per joint and nowhere else.
    """
    lo = joint_rec.get("lower")
    up = joint_rec.get("upper")
    if lo is None or up is None or lo <= up:
        return
    name = joint_rec.get("name")
    report.note("corrected",
                f"joint {name!r}: the SW2URDF add-in's limits are the wrong "
                f"way round (lower {lo:g}, upper {up:g}); using lower "
                f"{up:g}, upper {lo:g}", subject=name)
    joint_rec["lower"], joint_rec["upper"] = up, lo


def _payload_number_dict(data, numeric_keys, text_keys=()):
    if not isinstance(data, dict):
        return None
    out = {}
    for key in text_keys:
        raw = data.get(key)
        if raw is None:
            continue
        text = str(raw).strip()
        if text:
            out[key] = text
    for key in numeric_keys:
        val = _payload_float(data.get(key))
        if val is not None:
            out[key] = val
    return out or None


def _payload_world_axis(direction, axis_xyz, child_origin, joint_name):
    """The reference axis line with the sign the add-in authored.

    A SolidWorks reference axis is an undirected line: its stored vector
    may point either way.  The payload records the sign SW2URDF actually
    exported, in the JOINT frame -- which in URDF is the child link frame.
    Rotating it into the document frame with the child's authored anchor
    makes the two comparable, so the line keeps its (exact) geometry and
    only its sign is taken from the payload.  This is the one place that
    decides which way the add-in's joint coordinate runs.

    Parameters
    ----------
    direction : array_like
        Unit axis direction in the document frame, from the RefAxis feature.
    axis_xyz : sequence | None
        The payload's ``axis`` triple, in the joint frame.
    child_origin : numpy.ndarray
        4x4 document-frame pose of the child link's authored frame.
    joint_name : str
        Joint name, for messages.

    Returns
    -------
    numpy.ndarray | None
        Unit direction along the add-in's axis, or None (warned) when the
        payload gives no usable sign.
    """
    dn = _unit(direction)
    if dn is None:
        return None
    payload_axis = None
    if axis_xyz is not None:
        try:
            payload_axis = _unit(axis_xyz)
        except (TypeError, ValueError):
            payload_axis = None     # warned about just below
    if payload_axis is None:
        _warn(f"SW2URDF config: joint {joint_name!r} has no payload axis to "
              "take a sign from; using the reference axis's stored direction "
              "with canonical sign normalisation")
        return None

    world_axis = np.asarray(child_origin, float)[:3, :3] @ payload_axis
    world_axis = _unit(world_axis)
    if world_axis is None:
        _warn(f"SW2URDF config: joint {joint_name!r} payload axis degenerates "
              "under the child anchor rotation; using the reference axis's "
              "stored direction with canonical sign normalisation")
        return None

    dot = float(np.dot(dn, world_axis))
    if abs(dot) < 0.9998:      # ~1.1 deg -- the two should be the same line
        _warn(f"SW2URDF config: joint {joint_name!r} payload axis and reference "
              f"axis disagree by {np.degrees(np.arccos(min(1.0, abs(dot)))):.3f} "
              "deg; keeping the reference axis geometry with the payload sign")
    if dot < 0.0:
        dn = -dn
    # Snap float noise (and negative zeros) so the URDF text stays clean.
    dn[np.abs(dn) < 1e-12] = 0.0
    return dn


def _oriented_joint_axis(direction, axis_xyz, child_origin, joint_name, compat):
    """The written axis of a payload joint and whether it is ``flipped``.

    ``flipped`` means the written axis is OPPOSITE to the add-in's authored
    axis, so the add-in's limits, safety, calibration and mimic values must
    be mirrored (see :func:`_mirror_flipped_joints`).  Compat mode keeps the
    add-in's sign; the default mode turns it to sw2robot's canonical sign.
    Either way the comparison is against the payload axis, never against the
    reference axis's stored vector, whose sign carries no meaning.
    """
    authored = _payload_world_axis(direction, axis_xyz, child_origin,
                                   joint_name)
    if authored is None:
        # No authored sign to compare with: the old route's behaviour,
        # already warned about above.
        return _normalize_axis_direction(direction)
    if compat:
        return authored, False
    return _normalize_axis_direction(authored)


def _payload_parts(payload):
    """The root record and the link records of ``payload``, checked.

    Returns
    -------
    tuple or None
        ``(root_payload, link_payloads)``; None, with a warning, when the
        payload is not a dict with a dict ``root`` and a list ``links``.
    """
    if not isinstance(payload, dict):
        _warn("payload step 1 failed: parsed payload is not a dict")
        return None
    root_payload = payload.get("root")
    link_payloads = payload.get("links")
    if not isinstance(root_payload, dict) or not isinstance(link_payloads, list):
        _warn("payload step 1 failed: payload must contain dict root and list links")
        return None
    return root_payload, link_payloads


def _link_name(rec, key="link_name"):
    """The stripped name ``rec`` holds under ``key`` (``""`` when none)."""
    return str(rec.get(key) or "").strip()


class _ComponentPaths:
    """Binds payload PID entries to instances of the assembly.

    It remembers the paths it already warned about rebinding, so each such
    warning is given once per path however often the entry is looked up.

    Attributes
    ----------
    tree : InstanceTree
        The graph's instance tree.
    component_by_name : dict
        :func:`_nested_components` of ``tree``: every instance a link can
        bind to, by path.
    """

    def __init__(self, tree, pid_names=None, keep_whole=()):
        self.tree = tree
        self.component_by_name = _nested_components(tree)
        self._pid_names = pid_names
        self._keep_whole = keep_whole
        self._rebound = set()

    def has(self, path):
        """Whether ``path`` names an instance a link can bind to."""
        return path in self.component_by_name

    def path(self, pid_value):
        """The instance a PID entry binds to.

        Parameters
        ----------
        pid_value : str
            A payload PID entry.

        Returns
        -------
        str
            The instance path the entry names when the tree has it visible.
            A hidden instance, or a path into a sub-assembly whose parts the
            graph does not carry, binds to the deepest visible instance
            above it, and a warning says so (once per path).  A path the
            tree cannot place (no such top-level component, no such child
            in an extracted sub-assembly) is returned unchanged, for the
            caller to report as unresolved.
        """
        path = _payload_component_path(pid_value, self._pid_names)
        whole = next((w for w in self._keep_whole if below(path, w)), None)
        if whole is not None:
            if path not in self._rebound:
                self._rebound.add(path)
                _warn(f"payload step 1 warning: {path!r} lies inside "
                      f"{whole!r}, which the joint config names as a joint "
                      f"end; bound to {whole!r}, kept whole")
            return whole
        if not path or path in self.component_by_name:
            return path
        node = _deepest_node(self.tree, path)
        if node is None or (node.path != path and node.subgraph is not None):
            return path
        if node.path == path or node.effective_hidden:
            hidden = next(n for n in (node, *_ancestors(node)) if n.hidden)
            why = f"{hidden.path!r} is hidden"
        elif node.is_subassembly:
            why = f"{node.path!r} has no extracted parts"
        else:
            why = f"{node.path!r} is not extracted as a sub-assembly"
        while node.parent is not None and node.effective_hidden:
            node = node.parent
        if path not in self._rebound:
            self._rebound.add(path)
            _warn(f"payload step 1 warning: {path!r} cannot be a link of its "
                  f"own ({why}); bound to {node.path!r}")
        return node.path


def _named_by_link(records, paths):
    """What each payload link names, resolved to existing instances.

    Parameters
    ----------
    records : sequence
        The root record and the link records (non-dicts are skipped).
    paths : _ComponentPaths

    Returns
    -------
    dict
        Link name -> set of the instance paths its entries bind to.
    """
    named = {}
    for rec in records:
        if isinstance(rec, dict):
            named.setdefault(_link_name(rec), set()).update(
                path for path in map(paths.path, rec.get("components") or [])
                if paths.has(path))
    return named


def _stale_ancestor(paths, named_by_link, payload_link_name, name):
    """The instance a stale nested entry could bind to, and what blocks it.

    Parameters
    ----------
    paths : _ComponentPaths
    named_by_link : dict
        :func:`_named_by_link`.
    payload_link_name : str
        The link the entry belongs to.
    name : str
        The entry's instance path, which names no instance.

    Returns
    -------
    tuple
        ``(ancestor, others)``: the nearest existing ancestor of ``name``
        (None when not even its first segment exists), and the components
        other links name that lie inside that ancestor or hold it, sorted --
        binding there would share them.
    """
    node = _deepest_node(paths.tree, name) if name else None
    while (node is not None and node.parent is not None
           and not paths.has(node.path)):
        node = node.parent
    if node is None or not paths.has(node.path):
        return None, []
    others = sorted({path for link, named in named_by_link.items()
                     if link != payload_link_name for path in named
                     if within(path, node.path) or within(node.path, path)})
    return node.path, others


def _resolve_component(paths, named_by_link, payload_link_name, pid_values,
                       main_pid=None):
    """(main_component, member_components) for one payload link.

    SW2URDF allows selecting SEVERAL loose components for one link; the MAIN
    one (SWMainComponentPID, mirrored as the first PID entry) anchors the
    joint tree and the rest ride along as rigid members.

    An entry naming no instance of the assembly (a part renamed or replaced
    after the configuration was saved, a top-level component the graph does
    not carry) is dropped with a warning.  When no entry of the link
    resolves, each stale nested entry binds to its nearest existing ancestor
    instead, with a warning, unless that ancestor overlaps a component
    another link names (:func:`_stale_ancestor`); the link fails only when no
    entry can be bound.

    Parameters
    ----------
    paths : _ComponentPaths
    named_by_link : dict
        :func:`_named_by_link`.
    payload_link_name : str
        The link's name, for the messages.
    pid_values : sequence of str
        The link's PID entries.
    main_pid : str, optional
        The entry of its main component.

    Returns
    -------
    tuple
        ``(main, members)``: the main component's path and the paths of the
        other components; ``(None, [])`` when nothing resolves.
    """
    candidates = []
    unresolved = []
    for pid_value in pid_values or []:
        name = paths.path(pid_value)
        if not paths.has(name):
            unresolved.append((pid_value, name))
        elif name not in candidates:
            candidates.append(name)
    if unresolved and candidates:
        _warn(f"payload step 1 warning: link {payload_link_name!r} "
              "drops unresolved component references "
              f"{[pid for pid, _name in unresolved]!r} (no such instance "
              "in the assembly); its other components stay")
    if not candidates:
        for _pid, name in unresolved:
            ancestor, others = _stale_ancestor(paths, named_by_link,
                                               payload_link_name, name)
            if ancestor is None:
                continue
            if others:
                _warn(f"payload step 1 warning: link "
                      f"{payload_link_name!r} names {name!r}, which the "
                      "assembly no longer has; not bound to its nearest "
                      f"existing ancestor {ancestor!r}, which overlaps "
                      f"{others!r}, already another link's")
                continue
            _warn(f"payload step 1 warning: link {payload_link_name!r} "
                  f"names {name!r}, which the assembly no longer has; "
                  f"bound to its nearest existing ancestor {ancestor!r}")
            if ancestor not in candidates:
                candidates.append(ancestor)
    # Naming a whole instance already includes its descendants.
    matches = [name for name in candidates
               if not any(below(name, other) for other in candidates)]
    if not matches:
        _warn("payload step 1 failed: link "
              f"{payload_link_name!r} resolved to zero components "
              f"from PIDs {[pid for pid, _name in unresolved]!r}")
        return None, []
    main = None
    if main_pid:
        main_name = paths.path(main_pid)
        if main_name in matches:
            main = main_name
        elif not paths.has(main_name):
            _warn(f"payload step 1 warning: link {payload_link_name!r} "
                  f"has unresolved main component {main_pid!r}; using first member")
    if main is None:
        main = matches[0]
        if len(matches) > 1:
            _warn("payload step 1 warning: link "
                  f"{payload_link_name!r} has {len(matches)} member "
                  "components and no resolvable main; using first PID "
                  f"entry {main!r}")
    members = [name for name in matches if name != main]
    return main, members


@dataclass(frozen=True)
class _CoordFrames:
    """Where a payload CoordSys or reference axis name can be found.

    Attributes
    ----------
    coord_by_name : dict
        Top-level coordinate systems by name.
    component_by_name : dict
        Instances by path (:attr:`_ComponentPaths.component_by_name`).
    subassemblies : mapping or None
        The graph's ``subassemblies``; an instance's internals are looked
        up with :func:`find_subgraph`, in the instance's configuration.
    part_coordinate_systems : mapping or None
        Coordinate systems of each part document, by part path.
    axis_by_name : dict
        Top-level reference axes by name.
    part_reference_axes : mapping or None
        Reference axes of each part document, by part path.
    tree : InstanceTree or None
        The graph's instance tree; needed to resolve a scoped axis.
    """

    coord_by_name: dict
    component_by_name: dict
    subassemblies: object = None
    part_coordinate_systems: object = None
    axis_by_name: dict = field(default_factory=dict)
    part_reference_axes: object = None
    tree: InstanceTree | None = None


def _scoped_features(frames, scoped_name, sub_field, by_part,
                     own_configuration=False):
    """The features a scoped ``"<name> <component path>"`` reference names.

    Parameters
    ----------
    frames : _CoordFrames
    scoped_name : str
        The reference; the component may be at any depth
        (``"<name> <module-1/rotor-1>"``).
    sub_field : str
        The :class:`SubGraph` field holding such features of a sub-assembly
        document.
    by_part : mapping or None
        Such features of each part document, by part path.
    own_configuration : bool, optional
        Read a NESTED sub-assembly in the configuration its instance
        references.  False, for coordinate systems, reads its file's first
        one, as every export so far has.

    Returns
    -------
    tuple
        ``(world, found)``: the component's 4x4 world transform and the
        features of that name in its document, in its own frame;
        ``(None, [])`` when the name is not scoped or names no instance.
    """
    m = _SCOPED_COORDSYS_RE.match(scoped_name)
    component = (frames.component_by_name.get(m.group(2).strip())
                 if m else None)
    if component is None:
        return None, []
    # a nested instance's entry carries no configuration; its record does
    record = (frames.tree.find(m.group(2).strip()).record
              if own_configuration else component)
    sub = find_subgraph(frames.subassemblies or {}, record)
    local = (_field(sub, sub_field, None)
             or (by_part or {}).get(_field(component, "part_path")))
    world = np.asarray(_field(component, "world"), float).reshape(4, 4)
    return world, [f for f in local or []
                   if str(_field(f, "name")) == m.group(1)]


def _resolve_coordsys_matrix(frames, coordsys_name):
    """Document-frame 4x4 for a payload CoordSys reference, or None.

    Tries, in order: exact top-level name; a scoped ``"<name> <component-N>"``
    reference -- the component at any depth (``"<name> <module-1/rotor-1>"``)
    -- resolved through the coordinate systems of that component's
    sub-assembly or part document (composed with the component's world
    transform); the bare name at top level.

    Parameters
    ----------
    frames : _CoordFrames
    coordsys_name : str
    """
    coord = frames.coord_by_name.get(coordsys_name)
    if coord is not None:
        return _coord_matrix(coord)
    world, found = _scoped_features(frames, coordsys_name,
                                    "coordinate_systems",
                                    frames.part_coordinate_systems)
    if found:
        return world @ _coord_matrix(found[0])
    m = _SCOPED_COORDSYS_RE.match(coordsys_name)
    coord = frames.coord_by_name.get(m.group(1)) if m else None
    return None if coord is None else _coord_matrix(coord)


def _resolve_reference_axis(frames, axis_name):
    """The reference axis a payload joint names, or None when not found.

    Tries the exact top-level name, then a scoped ``"<name> <component
    path>"`` reference through that component's sub-assembly or part
    document.  Unlike a CoordSys, a scoped axis is never looked up by its
    bare name at top level: that would be another axis, and a joint turning
    about the wrong line is worse than the missing-axis warning.

    Parameters
    ----------
    frames : _CoordFrames
    axis_name : str

    Returns
    -------
    tuple or None
        ``(axis, world)``: the axis in its document's frame, and that
        document's 4x4 pose; the pose is None for a top-level axis, already
        in the document frame.
    """
    axis = frames.axis_by_name.get(axis_name)
    if axis is not None:
        return axis, None
    world, found = _scoped_features(frames, axis_name, "reference_axes",
                                    frames.part_reference_axes,
                                    own_configuration=True)
    if any(axis != found[0] for axis in found[1:]):
        _warn(f"payload step 3 warning: reference axis {axis_name!r} names "
              f"{len(found)} different axes of that component; none is used")
        return None
    return (found[0], world) if found else None


def _origin_from_coordsys(frames, component_name, coordsys_name,
                          axis_point=None, context="link"):
    """A link's document-frame origin: its CoordSys, else the axis point,
    else the component's translation (each fallback warned).

    Returns
    -------
    tuple
        ``(matrix, origin_name)``; ``origin_name`` is None on a fallback.
    """
    if coordsys_name:
        mat = _resolve_coordsys_matrix(frames, coordsys_name)
        if mat is not None:
            return mat, coordsys_name
        _warn("payload step 2 warning: CoordSys "
              f"{coordsys_name!r} for {context} is missing; "
              "falling back to axis point")
    if axis_point is not None:
        mat = np.eye(4)
        mat[:3, 3] = np.asarray(axis_point, float)
        return mat, None
    _warn("payload step 2 warning: "
          f"{context} has no CoordSys and no axis point; "
          "falling back to component translation")
    mat = np.eye(4)
    component = frames.component_by_name.get(component_name)
    if component is not None:
        mat[:3, 3] = _component_translation(component)
    return mat, None


@dataclass
class _LinkAssignment:
    """The component each payload link binds to, built by
    :func:`_assign_links` and only read afterwards.

    Attributes
    ----------
    root_component : str
    root_members : list
        The root link's other components.
    link_to_component : dict
        Link name -> main component (or frame key), in payload order.
    members_by_component : dict
        Main component -> the link's other components.
    frame_components : dict
        Frame key -> link name of each component-less link of the tree.
    frame_links : list
        Records of component-less leaf links (ports).
    ordered_links : list
        Records of the non-root links of the tree, in payload order.
    """

    root_component: str
    root_members: list
    link_to_component: dict
    members_by_component: dict
    frame_components: dict = field(default_factory=dict)
    frame_links: list = field(default_factory=list)
    ordered_links: list = field(default_factory=list)


def _keep_frame_link(assigned, rec, link_name, parent_names):
    """Keep a component-less link: a port if a leaf, else a tree frame.

    Appends ``rec`` to ``assigned.frame_links``, or binds the link to its
    frame key in ``assigned`` (``frame_components``, ``link_to_component``,
    ``members_by_component``, ``ordered_links``).

    Parameters
    ----------
    assigned : _LinkAssignment
    rec : dict
        The payload link record.
    link_name : str
        The link's name.
    parent_names : set of str
        The links some link names as its parent.
    """
    if link_name not in parent_names:
        assigned.frame_links.append(rec)
        return
    key = frame_link_key(link_name)
    assigned.frame_components[key] = link_name
    assigned.link_to_component[link_name] = key
    assigned.members_by_component[key] = []
    assigned.ordered_links.append(rec)


def _fixed_link_pids(paths, named_by_link, child_link_name, pids, claimed):
    """The entries a FIXED link keeps, other links' parts left to them.

    A fixed accessory link can name a component another link already holds,
    or a part inside one (a holder listed in both; a sensor inside the
    sub-assembly its mount link holds whole).  Such a part stays with the
    link that took it first, and a link left with none becomes a frame.
    Only across a FIXED joint, where nothing moves either way.

    Parameters
    ----------
    paths : _ComponentPaths
    named_by_link : dict
        :func:`_named_by_link`.
    child_link_name : str
    pids : list of str
        The link's PID entries.
    claimed : set of str
        Every component the links before it hold.

    Returns
    -------
    list of str or None
        The entries left; None when the link is to be emitted as a frame.
    """
    def holder(pid):
        # the first claimed instance (sorted) that holds the entry's
        # instance or lies inside it
        name = paths.path(pid)
        if not paths.has(name):
            return None
        return next((c for c in sorted(claimed)
                     if within(name, c) or within(c, name)), None)

    taken = sorted({holder(p) for p in pids} - {None})
    if taken:
        pids = [p for p in pids if holder(p) is None]
        stale = [p for p in pids if not paths.has(paths.path(p))]
        if stale and len(stale) == len(pids):
            # what is left names nothing: it cannot claim an ancestor that
            # the parts it overlaps already sit in
            _warn("payload step 1 warning: fixed link "
                  f"{child_link_name!r} drops unresolved component "
                  f"references {stale!r} (no such instance in the "
                  "assembly)")
            pids = []
        if not pids:
            _warn("payload step 1 warning: fixed link "
                  f"{child_link_name!r} overlaps {taken!r}, "
                  "already another link's; emitted as a frame")
            return None
        _warn("payload step 1 warning: fixed link "
              f"{child_link_name!r} also lists parts of {taken!r}, "
              "already another link's; they stay there")
    if not any(paths.has(paths.path(p)) for p in pids):
        # every entry is stale: one whose nearest ancestor another link
        # reaches into cannot claim it (shared components)
        found = [_stale_ancestor(paths, named_by_link, child_link_name,
                                 paths.path(p)) for p in pids]
        blocked = sorted({a for a, others in found
                          if a is not None and others})
        if blocked and all(a is None or others for a, others in found):
            _warn("payload step 1 warning: fixed link "
                  f"{child_link_name!r} drops unresolved component "
                  f"references {pids!r} (no such instance in the "
                  "assembly)")
            _warn("payload step 1 warning: fixed link "
                  f"{child_link_name!r} lies inside {blocked!r}, "
                  "already another link's; emitted as a frame")
            return None
    return pids


def _assign_links(paths, named_by_link, root_payload, root_link_name,
                  link_payloads):
    """Bind every payload link to its component(s), in payload order.

    Returns
    -------
    _LinkAssignment or None
        None, with a warning, when a link record is malformed or duplicated,
        or a link resolves to no component or to two.
    """
    # Links named as a parent: a component-less one among them cannot be a
    # port (a port is a leaf), so it becomes a frame-only link of the tree.
    parent_names = {_link_name(rec, "parent_link_name")
                    for rec in link_payloads if isinstance(rec, dict)}
    frame_components = {}
    if root_payload.get("components"):
        root_component, root_members = _resolve_component(
            paths, named_by_link, root_link_name,
            root_payload.get("components") or [],
            root_payload.get("main_component"))
        if root_component is None:
            return None
    else:
        root_component, root_members = frame_link_key(root_link_name), []
        frame_components[root_component] = root_link_name
    assigned = _LinkAssignment(
        root_component=root_component,
        root_members=root_members,
        link_to_component={root_link_name: root_component},
        members_by_component={root_component: root_members},
        frame_components=frame_components)

    seen_links = {root_link_name}
    for rec in link_payloads:
        if not isinstance(rec, dict):
            _warn("payload step 1 failed: non-dict entry in payload links list")
            return None
        child_link_name = _link_name(rec)
        parent_link_name = _link_name(rec, "parent_link_name")
        if not child_link_name or not parent_link_name:
            _warn("payload step 1 failed: payload link entry is missing "
                  "link_name or parent_link_name")
            return None
        if child_link_name in seen_links:
            _warn(f"payload step 1 failed: duplicate link name {child_link_name!r}")
            return None
        seen_links.add(child_link_name)
        if not (rec.get("components") or []):
            # SW2URDF lets a link carry NO component: a pure coordinate frame
            # (a connector, a grouping frame).  Keep it as a frame rather
            # than failing the whole route.
            _keep_frame_link(assigned, rec, child_link_name, parent_names)
            continue
        pids = list(rec.get("components") or [])
        joint_type = str((rec.get("joint") or {}).get("type") or "").strip()
        if joint_type == "fixed":
            claimed = set(assigned.link_to_component.values())
            for members in assigned.members_by_component.values():
                claimed.update(members)
            pids = _fixed_link_pids(paths, named_by_link, child_link_name,
                                    pids, claimed)
            if pids is None:
                _keep_frame_link(assigned, rec, child_link_name, parent_names)
                continue
        child_component, child_members = _resolve_component(
            paths, named_by_link, child_link_name, pids,
            rec.get("main_component"))
        if child_component is None:
            return None
        assigned.members_by_component[child_component] = child_members
        if (child_link_name in assigned.link_to_component and
                assigned.link_to_component[child_link_name] != child_component):
            _warn("payload step 1 failed: payload link "
                  f"{child_link_name!r} maps to multiple components")
            return None
        assigned.link_to_component[child_link_name] = child_component
        assigned.ordered_links.append(rec)
    return assigned


def _shared_components(link_to_component, members_by_component):
    """The components more than one link holds.

    The payload's links must PARTITION the components: a component shared
    between links (gear-train / transmission-style configs encode couplings
    this way) cannot become a URDF tree.  A link holding a sub-assembly whole
    also holds every part inside it.

    Returns
    -------
    dict
        Component -> sorted names of the links (or owners) holding it, for
        each component held more than once; empty for a partition.
    """
    usage = {}
    for link_name, comp in link_to_component.items():
        usage.setdefault(comp, set()).add(link_name)
    for comp, members in members_by_component.items():
        owner = next((ln for ln, c in link_to_component.items() if c == comp),
                     None)
        for member in members:
            usage.setdefault(member, set()).add(owner or comp)
    for comp in list(usage):
        for owner in [o for o in usage if below(comp, o)]:
            usage[comp] = usage[comp] | usage[owner]
    return {c: sorted(ls) for c, ls in usage.items() if len(ls) > 1}


def _unique_joint_name(used_names, name, link_name):
    """``name``, or ``name_2``, ``name_3``... when already used.

    URDF joint names must be unique; the add-in lets several joints share
    one ("fixed" for every accessory), and the build keys joints by name.
    Adds the name chosen to ``used_names``.
    """
    cand, i = name, 1
    while cand in used_names:
        i += 1
        cand = f"{name}_{i}"
    if cand != name:
        _warn(f"payload step 3 warning: joint name {name!r} is used more "
              f"than once; the joint to {link_name!r} is named {cand!r}")
    used_names.add(cand)
    return cand



def _joint_axis(joint, joint_name, joint_type, frames):
    """The joint's axis: the named RefAxis, else the payload's axis triple.

    Returns
    -------
    tuple or None
        ``(axis_point, axis_direction)``: the RefAxis point and direction in
        the document frame; ``(None, direction)`` for the payload's triple,
        still in the joint frame; ``(None, None)`` for a joint with no axis
        that needs none.  None, with a warning, when the RefAxis is
        degenerate or a movable joint has no usable axis.
    """
    axis_name = str(joint.get("axis_name") or "").strip() or None
    axis_point = None
    axis_direction = None
    if axis_name:
        resolved = _resolve_reference_axis(frames, axis_name)
        if resolved is not None:
            axis_feature, world = resolved
            problem = _direction_problem(
                _field(axis_feature, "document_direction"))
            if problem is not None:
                _warn("payload step 3 failed: reference axis "
                      f"{axis_name!r} has a {problem}")
                return None
            axis_point = np.asarray(
                _field(axis_feature, "document_point"), float).copy()
            axis_direction = _unit(_field(axis_feature, "document_direction"))
            if world is not None:
                axis_point = world[:3, :3] @ axis_point + world[:3, 3]
                axis_direction = _unit(world[:3, :3] @ axis_direction)
        else:
            # a name with a component path: the axis is drawn in that file,
            # and part files are not scanned by default
            hint = ("; an axis drawn in a part file is read by extracting "
                    "with --part-frames"
                    if _SCOPED_COORDSYS_RE.match(axis_name) else "")
            _warn("payload step 3 warning: reference axis "
                  f"{axis_name!r} is missing; falling back to payload axis "
                  f"(joint-frame values){hint}")
    if axis_direction is None:
        axis_xyz = joint.get("axis_xyz")
        problem = "no axis data"
        if axis_xyz is not None:
            problem = _direction_problem(axis_xyz)
            if problem is None:
                axis_direction = _unit(axis_xyz)
        if axis_direction is None and is_single_dof(joint_type):
            _warn("payload step 3 failed: movable joint "
                  f"{joint_name!r} has no usable axis data ({problem})")
            return None
    return axis_point, axis_direction


def _joint_values(joint_rec, joint, joint_name):
    """Copy the payload's limit, dynamics, mimic, safety and calibration.

    Writes them into ``joint_rec``, limits put in order.
    """
    limit = _payload_number_dict(
        joint.get("limit"), ("lower", "upper", "effort", "velocity"))
    if limit:
        for key in ("lower", "upper", "effort", "velocity"):
            if key in limit:
                joint_rec[key] = limit[key]
        _ordered_limits(joint_rec)

    dynamics = _payload_number_dict(joint.get("dynamics"),
                                    ("damping", "friction"))
    mimic = _payload_number_dict(joint.get("mimic"),
                                 ("multiplier", "offset"),
                                 text_keys=("joint",))
    if mimic and "joint" not in mimic:
        # the add-in keeps a Mimic element with a multiplier and an offset
        # but no master; <mimic> requires joint=, so there is no joint to
        # follow and nothing to write
        _warn(f"joint {joint_name!r}: the mimic names no joint "
              "(only multiplier/offset are set); it is ignored and the "
              "joint moves on its own -- set the mimic joint in the "
              "SW2URDF config to couple it")
        mimic = None
    safety = _payload_number_dict(
        joint.get("safety"),
        ("soft_lower_limit", "soft_upper_limit", "k_position", "k_velocity"),
    )
    calibration = _payload_number_dict(joint.get("calibration"),
                                       ("rising", "falling"))
    if dynamics:
        joint_rec["dynamics"] = dynamics
    if mimic:
        joint_rec["mimic"] = mimic
    if safety:
        joint_rec["safety"] = safety
    if calibration:
        joint_rec["calibration"] = calibration


def _payload_joint(rec, assigned, frames, links, used_names,
                   compat=False, tolerance=1e-5):
    """The joint to one non-root link, and that link's entry.

    Adds the child's entry to ``links`` (or checks it against the one there)
    and the joint's name to ``used_names``.

    Returns
    -------
    dict or None
        The joint record; None, with a warning, when its ends cannot be
        resolved, collapse, or the child's entry conflicts.
    """
    child_link_name = _link_name(rec)
    parent_link_name = _link_name(rec, "parent_link_name")
    child_component = assigned.link_to_component.get(child_link_name)
    parent_component = assigned.link_to_component.get(parent_link_name)
    if child_component is None or parent_component is None:
        _warn("payload step 3 failed: could not resolve parent/child "
              f"components for {parent_link_name!r}->{child_link_name!r}")
        return None
    if child_component == parent_component:
        _warn("payload step 3 failed: parent/child collapse to same "
              f"component {child_component!r}")
        return None
    if child_component == assigned.root_component:
        _warn("payload step 3 failed: root component cannot be a non-root child")
        return None

    joint = rec.get("joint") or {}
    joint_name = str(joint.get("name") or "").strip()
    if not joint_name:
        _warn("payload step 3 warning: missing joint name for "
              f"{parent_link_name!r}->{child_link_name!r}; using fallback")
        joint_name = f"{parent_link_name}__{child_link_name}"
    joint_name = _unique_joint_name(used_names, joint_name, child_link_name)

    joint_type = str(joint.get("type") or "revolute").strip().lower()
    if not at_most_one_dof(joint_type):
        _warn("payload step 3 warning: unknown joint type "
              f"{joint_type!r} for {joint_name!r}; using 'fixed'")
        joint_type = "fixed"

    coordsys_name = str(joint.get("coordsys_name") or "").strip() or None
    axis = _joint_axis(joint, joint_name, joint_type, frames)
    if axis is None:
        return None
    axis_point, axis_direction = axis

    if (child_component in assigned.frame_components and not coordsys_name
            and axis_point is None and parent_component in links):
        # a frame link with nothing to place it sits on its parent
        _warn("payload step 2 warning: "
              f"frame link {child_link_name!r} has no CoordSys and no "
              "axis point; falling back to its parent's origin")
        origin = np.array(links[parent_component]["origin"], float)
        origin_name = None
    else:
        origin, origin_name = _origin_from_coordsys(
            frames, child_component, coordsys_name, axis_point=axis_point,
            context=f"link {child_link_name!r}")

    if child_component in links:
        prev = links[child_component]
        if prev["link_name"] != child_link_name:
            _warn("payload step 2 failed: component "
                  f"{child_component!r} is assigned to multiple payload links")
            return None
        prev_origin = np.asarray(prev["origin"][:3, 3], float)
        cur_origin = np.asarray(origin[:3, 3], float)
        if float(np.linalg.norm(prev_origin - cur_origin)) > tolerance:
            _warn("payload step 2 failed: conflicting origins for component "
                  f"{child_component!r}")
            return None
    else:
        links[child_component] = {
            "link_name": child_link_name,
            "origin_name": origin_name,
            "origin": origin,
            "extra_components": list(
                assigned.members_by_component.get(child_component) or []),
            "inertial": rec.get("inertial") if compat else None,
        }

    if axis_direction is not None and axis_point is None:
        axis_point = np.asarray(origin[:3, 3], float)
        # The saved fallback direction is expressed in this joint frame.
        axis_direction = origin[:3, :3] @ axis_direction

    joint_rec = {
        "name": joint_name,
        "type": joint_type,
        "parent": parent_component,
        "child": child_component,
    }
    if axis_direction is not None and axis_point is not None:
        axis_direction, flipped = _oriented_joint_axis(
            axis_direction, joint.get("axis_xyz"), origin, joint_name, compat)
        child_origin = np.asarray(origin[:3, 3], float)
        joint_rec.update({
            "axis_point": np.asarray(axis_point, float).copy(),
            "axis_direction": axis_direction,
            "axis_origin_distance": _point_line_distance(
                child_origin, axis_point, axis_direction),
            "flipped": bool(flipped),
        })
    _joint_values(joint_rec, joint, joint_name)
    return joint_rec


def _mirror_flipped_joints(joints):
    """Mirror the payload values of each joint whose axis sign was turned.

    A joint is ``flipped`` when its written axis is opposite to the add-in's
    authored axis (decided once, in :func:`_oriented_joint_axis`).  That NEGATES the
    joint coordinate, so every payload
    quantity expressed in that coordinate must be mirrored (the old add-in
    kept the raw sign and never needed this).  Changes the limits, safety,
    calibration and mimic of ``joints`` in place.
    """
    flipped_by_name = {j["name"]: bool(j.get("flipped")) for j in joints}
    for j in joints:
        s_self = -1.0 if j.get("flipped") else 1.0
        if s_self < 0:
            lo = j.get("lower")
            up = j.get("upper")
            if lo is not None or up is not None:
                # +0.0 snaps IEEE negative zero so URDF text never shows -0
                j["lower"] = (-up + 0.0) if up is not None else None
                j["upper"] = (-lo + 0.0) if lo is not None else None
            if isinstance(j.get("safety"), dict):
                j["safety"] = turned_range(j["safety"], SAFETY_RANGE)
            if isinstance(j.get("calibration"), dict):
                j["calibration"] = turned_range(j["calibration"],
                                                CALIBRATION_RANGE)
        mimic = j.get("mimic")
        if isinstance(mimic, dict) and mimic.get("joint"):
            s_driver = -1.0 if flipped_by_name.get(mimic["joint"]) else 1.0
            if s_self * s_driver < 0:
                mimic["multiplier"] = -float(mimic.get("multiplier", 1.0))
            if s_self < 0 and mimic.get("offset") is not None:
                mimic["offset"] = -float(mimic["offset"])


def _is_tree(joints, links, root_component):
    """Whether ``joints`` join ``links`` into one tree from the root.

    Warns and returns False on a joint count mismatch, a link with two
    parents, or a link the root does not reach.
    """
    if len(joints) != len(links) - 1:
        _warn("payload step 4 failed: joint count mismatch, got "
              f"{len(joints)} for {len(links)} links")
        return False
    parent_of = {}
    for joint in joints:
        child = joint["child"]
        if child in parent_of:
            _warn("payload step 4 failed: duplicate child in payload joints: "
                  f"{child!r}")
            return False
        parent_of[child] = joint["parent"]
    children_of = {}
    for child, parent in parent_of.items():
        children_of.setdefault(parent, []).append(child)
    seen = {root_component}
    queue = [root_component]
    while queue:
        cur = queue.pop()
        for child in children_of.get(cur, []):
            if child in seen:
                continue
            seen.add(child)
            queue.append(child)
    if seen != set(links):
        _warn("payload step 4 failed: some payload links are not reachable "
              f"from root {root_component!r}: {sorted(set(links) - seen)!r}")
        return False
    return True


def _port_frames(frame_links, link_payloads, link_to_component, frames,
                 used_names):
    """The component-less leaf links, as ports on their parent.

    Adds each port's joint name to ``used_names``.

    Returns
    -------
    list of dict or None
        None, with a warning, when such a link has children or hangs off an
        unknown parent.
    """
    frame_out = []
    for rec in frame_links:
        name = _link_name(rec)
        parent_name = _link_name(rec, "parent_link_name")
        if any(_link_name(other, "parent_link_name") == name
               for other in link_payloads):
            _warn("payload step 3 failed: frame link "
                  f"{name!r} has children; cannot express as a port")
            return None
        parent_component = link_to_component.get(parent_name)
        if parent_component is None:
            _warn("payload step 3 failed: frame link "
                  f"{name!r} hangs off unknown parent {parent_name!r}")
            return None
        joint = rec.get("joint") or {}
        coordsys_name = str(joint.get("coordsys_name") or "").strip() or None
        origin, _origin_name = _origin_from_coordsys(
            frames, parent_component, coordsys_name, axis_point=None,
            context=f"frame link {name!r}")
        frame_out.append({
            "link_name": name,
            "parent_component": parent_component,
            "origin": origin,
            "joint_name": _unique_joint_name(
                used_names, str(joint.get("name") or "").strip(), name)
            if str(joint.get("name") or "").strip() else "",
        })
    return frame_out


def reconstruct_sw2urdf_config_from_payload(payload, components,
                                            coordinate_systems, reference_axes,
                                            tolerance=1e-5,
                                            subassemblies=None,
                                            compat=False,
                                            pid_names=None,
                                            part_coordinate_systems=None,
                                            tree=None,
                                            keep_whole=(),
                                            part_reference_axes=None):
    """Reconstruct SW2URDF mapping from parsed SW2URDF payload data.

    Parameters
    ----------
    payload : dict
        Parsed payload returned by ``parse_sw2urdf_payload``.
    components : sequence
        Top-level components with ``name``.
    coordinate_systems : sequence
        Top-level coordinate systems with ``name`` and
        ``document_from_frame``.
    reference_axes : sequence
        Top-level reference axes with ``name``, ``document_point``,
        ``document_direction``.
    tolerance : float, optional
        Distance tolerance for duplicate-origin sanity checks.
    subassemblies : mapping, optional
        ``{part_path: SubGraph}`` from ``GraphState.subassemblies``.  The
        add-in may reference a CoordSys that lives INSIDE a link
        sub-assembly, in which case the payload scopes its name as
        ``"<name> <component-N>"``; those are resolved through the owning
        component's sub-assembly and composed into the document frame.
    compat : bool, optional
        Reproduce the add-in's own output rather than sw2robot's conventions:
        keep the authored axis SIGN (no canonical normalisation, so limits
        need no mirroring) and carry each link's payload ``inertial`` through
        for the caller to apply.
    pid_names : mapping, optional
        ``GraphState.sw2urdf_pid_names``: the component each stored PID
        name resolves to now.  A component renamed or replaced after the
        configuration was saved is matched through it.
    part_coordinate_systems : mapping, optional
        ``GraphState.part_coordinate_systems``: coordinate systems drawn in
        each part document, by part path.
    tree : InstanceTree, optional
        The graph's instance tree, built with ``pose_roots=False`` (its
        hidden paths and as-posed ``deep_worlds`` included).  Without it the
        tree is built from ``components`` and ``subassemblies`` alone: no
        instance is hidden and nested poses are composed.
    keep_whole : collection of str, optional
        Instance paths a user joint config names as joint ends: a link
        naming a component inside one binds to the instance itself, which
        stays whole, with a warning.
    part_reference_axes : mapping, optional
        ``GraphState.part_reference_axes``: reference axes drawn in each part
        document, by part path.  With each sub-assembly's ``reference_axes``
        these resolve a joint axis scoped as ``"<axis> <component path>"``.

    A link naming a component inside a sub-assembly is keyed by its instance
    path (``"module-1/rotor-1"``); the caller expands the sub-assemblies on
    that path.  A path to a hidden instance, or into a sub-assembly whose
    parts the graph does not carry, binds to the deepest visible instance
    above it, with a warning.  A PID entry naming no instance at all is
    dropped with a warning (see :func:`_resolve_component`); a link fails
    only when none of its entries resolves.

    Returns
    -------
    dict | None
        Mapping with keys ``links``, ``root_link``, ``joints`` when
        reconstruction succeeds, else None.
    """
    parts = _payload_parts(payload)
    if parts is None:
        return None
    root_payload, link_payloads = parts

    if tree is None:
        tree = InstanceTree({"components": components or [],
                             "subassemblies": subassemblies or {}},
                            pose_roots=False)
    paths = _ComponentPaths(tree, pid_names, keep_whole)
    frames = _CoordFrames(
        coord_by_name={str(_field(coord, "name")): coord
                       for coord in (coordinate_systems or [])},
        component_by_name=paths.component_by_name,
        subassemblies=subassemblies,
        part_coordinate_systems=part_coordinate_systems,
        axis_by_name={str(_field(axis, "name")): axis
                      for axis in (reference_axes or [])},
        part_reference_axes=part_reference_axes,
        tree=tree)
    # what each payload link names, resolved: a stale entry must not bind to
    # an ancestor that holds, or lies inside, another link's component
    named_by_link = _named_by_link([root_payload, *link_payloads], paths)

    root_link_name = _link_name(root_payload)
    if not root_link_name:
        _warn("payload step 1 failed: root link_name is empty")
        return None
    assigned = _assign_links(paths, named_by_link, root_payload,
                             root_link_name, link_payloads)
    if assigned is None:
        return None
    root_component = assigned.root_component
    shared = _shared_components(assigned.link_to_component,
                                assigned.members_by_component)
    if shared:
        _warn("payload step 1 failed: components shared between links "
              f"(not a tree partition; transmission-style config?): {shared!r}")
        return None

    root_origin, root_origin_name = _origin_from_coordsys(
        frames, root_component,
        str(root_payload.get("coordsys_name") or "").strip() or None,
        axis_point=None, context=f"root link {root_link_name!r}")
    links = {
        root_component: {
            "link_name": root_link_name,
            "origin_name": root_origin_name,
            "origin": root_origin,
            "extra_components": list(assigned.root_members),
            "inertial": root_payload.get("inertial") if compat else None,
        }
    }
    used_joint_names = set()
    joints = []
    for rec in assigned.ordered_links:
        joint_rec = _payload_joint(rec, assigned, frames, links,
                                   used_joint_names, compat, tolerance)
        if joint_rec is None:
            return None
        joints.append(joint_rec)
    _mirror_flipped_joints(joints)
    if not _is_tree(joints, links, root_component):
        return None

    frame_out = _port_frames(assigned.frame_links, link_payloads,
                             assigned.link_to_component, frames,
                             used_joint_names)
    if frame_out is None:
        return None
    if frame_out:
        frame_names = {_link_name(r) for r in assigned.frame_links}
        print(f"      SW2URDF config: {len(frame_out)} component-less frame "
              "link(s) emitted as ports: " + ", ".join(sorted(frame_names)))
    frame_components = assigned.frame_components
    if frame_components:
        print(f"      SW2URDF config: {len(frame_components)} component-less "
              "link(s) kept as frame-only links of the tree: "
              + ", ".join(sorted(frame_components.values())))

    return {
        "links": links,
        "root_link": root_component,
        "joints": joints,
        "frame_links": frame_out,
        # key -> link name of each frame-only link in ``links``
        "frame_components": frame_components,
    }
