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

import numpy as np

from .. import report
from ..instance_tree import InstanceTree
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


def _orient_axis_to_payload(direction, axis_xyz, child_origin, joint_name):
    """Give ``direction`` the sign the add-in authored, instead of normalising.

    A SolidWorks reference axis is an undirected line, so the route's default
    is to pick a canonical sign (largest component positive).  The payload,
    though, records the sign SW2URDF actually exported, in the JOINT frame --
    which in URDF is the child link frame.  Rotating it into the document
    frame with the child's authored anchor makes the two comparable, so the
    RefAxis line keeps its (exact) geometry and only its sign is taken from
    the payload.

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
    (numpy.ndarray, bool)
        Oriented direction and the ``flipped`` flag (always False here: the
        sign now MATCHES the payload, so its limits need no mirroring).
    """
    dn = _unit(direction)
    if dn is None:
        return np.asarray(direction, float), False
    payload_axis = None
    if axis_xyz is not None:
        try:
            payload_axis = _unit(axis_xyz)
        except (TypeError, ValueError):
            payload_axis = None     # warned about just below
    if payload_axis is None:
        _warn(f"sw2urdf_compat: joint {joint_name!r} has no payload axis to take a "
              "sign from; falling back to canonical sign normalisation")
        return _normalize_axis_direction(direction)

    world_axis = np.asarray(child_origin, float)[:3, :3] @ payload_axis
    world_axis = _unit(world_axis)
    if world_axis is None:
        _warn(f"sw2urdf_compat: joint {joint_name!r} payload axis degenerates under "
              "the child anchor rotation; falling back to canonical sign")
        return _normalize_axis_direction(direction)

    dot = float(np.dot(dn, world_axis))
    if abs(dot) < 0.9998:      # ~1.1 deg -- the two should be the same line
        _warn(f"sw2urdf_compat: joint {joint_name!r} payload axis and reference axis "
              f"disagree by {np.degrees(np.arccos(min(1.0, abs(dot)))):.3f} "
              "deg; keeping the reference axis geometry with the payload sign")
    if dot < 0.0:
        dn = -dn
    # Snap float noise (and negative zeros) so the URDF text stays clean.
    dn[np.abs(dn) < 1e-12] = 0.0
    return dn, False


def reconstruct_sw2urdf_config_from_payload(payload, components,
                                            coordinate_systems, reference_axes,
                                            tolerance=1e-5,
                                            subassemblies=None,
                                            compat=False,
                                            pid_names=None,
                                            part_coordinate_systems=None,
                                            tree=None,
                                            keep_whole=()):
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

    A link naming a component inside a sub-assembly is keyed by its instance
    path (``"module-1/rotor-1"``); the caller expands the sub-assemblies on
    that path.  A path to a hidden instance, or into a sub-assembly whose
    parts the graph does not carry, binds to the deepest visible instance
    above it, with a warning.  A PID entry naming no instance at all is
    dropped with a warning (see ``resolve_component``); a link fails only
    when none of its entries resolves.

    Returns
    -------
    dict | None
        Mapping with keys ``links``, ``root_link``, ``joints`` when
        reconstruction succeeds, else None.
    """
    if not isinstance(payload, dict):
        _warn("payload step 1 failed: parsed payload is not a dict")
        return None

    root_payload = payload.get("root")
    link_payloads = payload.get("links")
    if not isinstance(root_payload, dict) or not isinstance(link_payloads, list):
        _warn("payload step 1 failed: payload must contain dict root and list links")
        return None

    if tree is None:
        tree = InstanceTree({"components": components or [],
                             "subassemblies": subassemblies or {}},
                            pose_roots=False)
    component_by_name = _nested_components(tree)
    rebound = set()

    def component_path(pid_value):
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
        path = _payload_component_path(pid_value, pid_names)
        whole = next((w for w in keep_whole if below(path, w)), None)
        if whole is not None:
            if path not in rebound:
                rebound.add(path)
                _warn(f"payload step 1 warning: {path!r} lies inside "
                      f"{whole!r}, which the joint config names as a joint "
                      f"end; bound to {whole!r}, kept whole")
            return whole
        if not path or path in component_by_name:
            return path
        node = _deepest_node(tree, path)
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
        if path not in rebound:
            rebound.add(path)
            _warn(f"payload step 1 warning: {path!r} cannot be a link of its "
                  f"own ({why}); bound to {node.path!r}")
        return node.path

    coord_by_name = {
        str(_field(coord, "name")): coord
        for coord in (coordinate_systems or [])
    }
    axis_by_name = {
        str(_field(axis, "name")): axis
        for axis in (reference_axes or [])
    }

    # what each payload link names, resolved: a stale entry must not bind to
    # an ancestor that holds, or lies inside, another link's component
    named_by_link = {}
    for rec in [root_payload, *link_payloads]:
        if isinstance(rec, dict):
            named_by_link.setdefault(
                str(rec.get("link_name") or "").strip(), set()).update(
                    path for path in map(component_path,
                                         rec.get("components") or [])
                    if path in component_by_name)

    def stale_ancestor(payload_link_name, name):
        """The instance a stale nested entry could bind to, and what blocks it.

        Parameters
        ----------
        payload_link_name : str
            The link the entry belongs to.
        name : str
            The entry's instance path, which names no instance.

        Returns
        -------
        tuple
            ``(ancestor, others)``: the nearest existing ancestor of
            ``name`` (None when not even its first segment exists), and the
            components other links name that lie inside that ancestor or
            hold it, sorted -- binding there would share them.
        """
        node = _deepest_node(tree, name) if name else None
        while (node is not None and node.parent is not None
               and node.path not in component_by_name):
            node = node.parent
        if node is None or node.path not in component_by_name:
            return None, []
        others = sorted({path for link, paths in named_by_link.items()
                         if link != payload_link_name for path in paths
                         if within(path, node.path)
                         or within(node.path, path)})
        return node.path, others

    def resolve_component(payload_link_name, pid_values, main_pid=None):
        """(main_component, member_components) for one payload link.

        SW2URDF allows selecting SEVERAL loose components for one link; the
        MAIN one (SWMainComponentPID, mirrored as the first PID entry)
        anchors the joint tree and the rest ride along as rigid members.

        An entry naming no instance of the assembly (a part renamed or
        replaced after the configuration was saved, a top-level component
        the graph does not carry) is dropped with a warning.  When no entry
        of the link resolves, each stale nested entry binds to its nearest
        existing ancestor instead, with a warning, unless that ancestor
        overlaps a component another link names (``stale_ancestor``); the
        link fails only when no entry can be bound.

        Parameters
        ----------
        payload_link_name : str
            The link's name, for the messages.
        pid_values : sequence of str
            The link's PID entries.
        main_pid : str, optional
            The entry of its main component.

        Returns
        -------
        tuple
            ``(main, members)``: the main component's path and the paths of
            the other components; ``(None, [])`` when nothing resolves.
        """
        candidates = []
        unresolved = []
        for pid_value in pid_values or []:
            name = component_path(pid_value)
            if name not in component_by_name:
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
                ancestor, others = stale_ancestor(payload_link_name, name)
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
            main_name = component_path(main_pid)
            if main_name in matches:
                main = main_name
            elif main_name not in component_by_name:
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

    def resolve_coordsys_matrix(coordsys_name):
        """Document-frame 4x4 for a payload CoordSys reference, or None.

        Tries, in order: exact top-level name; a scoped
        ``"<name> <component-N>"`` reference -- the component at any depth
        (``"<name> <module-1/rotor-1>"``) -- resolved through the
        coordinate systems of that component's sub-assembly or part document
        (composed with the component's world transform); the bare name at
        top level.
        """
        coord = coord_by_name.get(coordsys_name)
        if coord is not None:
            return _coord_matrix(coord)
        m = _SCOPED_COORDSYS_RE.match(coordsys_name)
        if m:
            base = m.group(1)
            component = component_by_name.get(m.group(2).strip())
            if component is not None:
                part_path = _field(component, "part_path")
                sub = (subassemblies or {}).get(part_path)
                frames = (_field(sub, "coordinate_systems", None)
                          or (part_coordinate_systems or {}).get(part_path))
                for cs in frames or []:
                    if str(_field(cs, "name")) == base:
                        world = np.asarray(
                            _field(component, "world"), float).reshape(4, 4)
                        return world @ _coord_matrix(cs)
            coord = coord_by_name.get(base)
            if coord is not None:
                return _coord_matrix(coord)
        return None

    def origin_from_coordsys(component_name, coordsys_name, axis_point=None,
                             context="link"):
        if coordsys_name:
            mat = resolve_coordsys_matrix(coordsys_name)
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
        component = component_by_name.get(component_name)
        if component is not None:
            mat[:3, 3] = _component_translation(component)
        return mat, None

    root_link_name = str(root_payload.get("link_name") or "").strip()
    if not root_link_name:
        _warn("payload step 1 failed: root link_name is empty")
        return None

    # Links named as a parent: a component-less one among them cannot be a
    # port (a port is a leaf), so it becomes a frame-only link of the tree.
    parent_names = {str(rec.get("parent_link_name") or "").strip()
                    for rec in link_payloads if isinstance(rec, dict)}
    frame_components = {}

    if root_payload.get("components"):
        root_component, root_members = resolve_component(
            root_link_name,
            root_payload.get("components") or [],
            root_payload.get("main_component"))
        if root_component is None:
            return None
    else:
        root_component, root_members = frame_link_key(root_link_name), []
        frame_components[root_component] = root_link_name

    link_to_component = {root_link_name: root_component}
    members_by_component = {root_component: root_members}
    frame_links = []
    ordered_links = []

    def frame_link(rec, link_name):
        """Keep a component-less link: a port if a leaf, else a tree frame.

        Parameters
        ----------
        rec : dict
            The payload link record.
        link_name : str
            The link's name.
        """
        if link_name not in parent_names:
            frame_links.append(rec)
            return
        key = frame_link_key(link_name)
        frame_components[key] = link_name
        link_to_component[link_name] = key
        members_by_component[key] = []
        ordered_links.append(rec)

    seen_links = {root_link_name}
    for rec in link_payloads:
        if not isinstance(rec, dict):
            _warn("payload step 1 failed: non-dict entry in payload links list")
            return None
        child_link_name = str(rec.get("link_name") or "").strip()
        parent_link_name = str(rec.get("parent_link_name") or "").strip()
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
            # (NejiNeji's `dummy_link` connector, a grouping frame).  Keep it
            # as a frame rather than failing the whole route.
            frame_link(rec, child_link_name)
            continue
        pids = list(rec.get("components") or [])
        joint_type = str((rec.get("joint") or {}).get("type") or "").strip()
        if joint_type == "fixed":
            # A fixed accessory link can name a component another link
            # already holds, or a part inside one (a holder listed in both; a
            # sensor inside the sub-assembly its mount link holds whole).
            # Such a part stays with the link that took it first, and a link
            # left with none becomes a frame.  Only across a FIXED joint,
            # where nothing moves either way.
            claimed = set(link_to_component.values())
            for members in members_by_component.values():
                claimed.update(members)

            def holder(pid):
                """The claimed instance a PID entry overlaps, or None.

                Parameters
                ----------
                pid : str
                    A payload PID entry.

                Returns
                -------
                str or None
                    The first claimed instance (sorted) that holds the
                    entry's instance or lies inside it.
                """
                name = component_path(pid)
                if name not in component_by_name:
                    return None
                return next((c for c in sorted(claimed)
                             if within(name, c) or within(c, name)),
                            None)

            taken = sorted({holder(p) for p in pids} - {None})
            if taken:
                pids = [p for p in pids if holder(p) is None]
                stale = [p for p in pids
                         if component_path(p) not in component_by_name]
                if stale and len(stale) == len(pids):
                    # what is left names nothing: it cannot claim an
                    # ancestor that the parts it overlaps already sit in
                    _warn("payload step 1 warning: fixed link "
                          f"{child_link_name!r} drops unresolved component "
                          f"references {stale!r} (no such instance in the "
                          "assembly)")
                    pids = []
                if not pids:
                    _warn("payload step 1 warning: fixed link "
                          f"{child_link_name!r} overlaps {taken!r}, "
                          "already another link's; emitted as a frame")
                    frame_link(rec, child_link_name)
                    continue
                _warn("payload step 1 warning: fixed link "
                      f"{child_link_name!r} also lists parts of {taken!r}, "
                      "already another link's; they stay there")
            if not any(component_path(p) in component_by_name for p in pids):
                # every entry is stale: one whose nearest ancestor another
                # link reaches into cannot claim it (shared components)
                found = [stale_ancestor(child_link_name, component_path(p))
                         for p in pids]
                blocked = sorted({a for a, others in found
                                  if a is not None and others})
                if blocked and all(a is None or others
                                   for a, others in found):
                    _warn("payload step 1 warning: fixed link "
                          f"{child_link_name!r} drops unresolved component "
                          f"references {pids!r} (no such instance in the "
                          "assembly)")
                    _warn("payload step 1 warning: fixed link "
                          f"{child_link_name!r} lies inside {blocked!r}, "
                          "already another link's; emitted as a frame")
                    frame_link(rec, child_link_name)
                    continue
        child_component, child_members = resolve_component(
            child_link_name,
            pids,
            rec.get("main_component"))
        if child_component is None:
            return None
        members_by_component[child_component] = child_members
        if (child_link_name in link_to_component and
                link_to_component[child_link_name] != child_component):
            _warn("payload step 1 failed: payload link "
                  f"{child_link_name!r} maps to multiple components")
            return None
        link_to_component[child_link_name] = child_component
        ordered_links.append(rec)

    # The payload's links must PARTITION the components: a component shared
    # between links (gear-train / transmission-style configs encode couplings
    # this way) cannot become a URDF tree.
    usage = {}
    for link_name, comp in link_to_component.items():
        usage.setdefault(comp, set()).add(link_name)
    for comp, members in members_by_component.items():
        owner = next((ln for ln, c in link_to_component.items() if c == comp),
                     None)
        for member in members:
            usage.setdefault(member, set()).add(owner or comp)
    # a link holding a sub-assembly whole also holds every part inside it
    for comp in list(usage):
        for owner in [o for o in usage if below(comp, o)]:
            usage[comp] = usage[comp] | usage[owner]
    shared = {c: sorted(ls) for c, ls in usage.items() if len(ls) > 1}
    if shared:
        _warn("payload step 1 failed: components shared between links "
              f"(not a tree partition; transmission-style config?): {shared!r}")
        return None

    root_coordsys_name = str(root_payload.get("coordsys_name") or "").strip() or None
    root_origin, root_origin_name = origin_from_coordsys(
        root_component,
        root_coordsys_name,
        axis_point=None,
        context=f"root link {root_link_name!r}",
    )
    links = {
        root_component: {
            "link_name": root_link_name,
            "origin_name": root_origin_name,
            "origin": root_origin,
            "extra_components": list(root_members),
            "inertial": root_payload.get("inertial") if compat else None,
        }
    }

    # URDF joint names must be unique; the add-in lets several joints share
    # one ("fixed" for every accessory), and the build keys joints by name.
    used_joint_names = set()

    def unique_joint_name(name, link_name):
        cand, i = name, 1
        while cand in used_joint_names:
            i += 1
            cand = f"{name}_{i}"
        if cand != name:
            _warn(f"payload step 3 warning: joint name {name!r} is used more "
                  f"than once; the joint to {link_name!r} is named {cand!r}")
        used_joint_names.add(cand)
        return cand

    joints = []
    for rec in ordered_links:
        child_link_name = str(rec.get("link_name") or "").strip()
        parent_link_name = str(rec.get("parent_link_name") or "").strip()
        child_component = link_to_component.get(child_link_name)
        parent_component = link_to_component.get(parent_link_name)
        if child_component is None or parent_component is None:
            _warn("payload step 3 failed: could not resolve parent/child "
                  f"components for {parent_link_name!r}->{child_link_name!r}")
            return None
        if child_component == parent_component:
            _warn("payload step 3 failed: parent/child collapse to same "
                  f"component {child_component!r}")
            return None
        if child_component == root_component:
            _warn("payload step 3 failed: root component cannot be a non-root child")
            return None

        joint = rec.get("joint") or {}
        joint_name = str(joint.get("name") or "").strip()
        if not joint_name:
            _warn("payload step 3 warning: missing joint name for "
                  f"{parent_link_name!r}->{child_link_name!r}; using fallback")
            joint_name = f"{parent_link_name}__{child_link_name}"
        joint_name = unique_joint_name(joint_name, child_link_name)

        joint_type = str(joint.get("type") or "revolute").strip().lower()
        if not at_most_one_dof(joint_type):
            _warn("payload step 3 warning: unknown joint type "
                  f"{joint_type!r} for {joint_name!r}; using 'fixed'")
            joint_type = "fixed"

        axis_name = str(joint.get("axis_name") or "").strip() or None
        coordsys_name = str(joint.get("coordsys_name") or "").strip() or None

        axis_point = None
        axis_direction = None
        if axis_name:
            axis_feature = axis_by_name.get(axis_name)
            if axis_feature is not None:
                problem = _direction_problem(
                    _field(axis_feature, "document_direction"))
                if problem is not None:
                    _warn("payload step 3 failed: reference axis "
                          f"{axis_name!r} has a {problem}")
                    return None
                axis_point = np.asarray(
                    _field(axis_feature, "document_point"), float).copy()
                axis_direction = _unit(
                    _field(axis_feature, "document_direction"))
            else:
                _warn("payload step 3 warning: reference axis "
                      f"{axis_name!r} is missing; falling back to payload axis "
                      "(joint-frame values)")

        if axis_direction is None:
            axis_xyz = joint.get("axis_xyz")
            problem = "no axis data"
            if axis_xyz is not None:
                problem = _direction_problem(axis_xyz)
                if problem is None:
                    axis_direction = _unit(axis_xyz)
            if axis_direction is None:
                if is_single_dof(joint_type):
                    _warn("payload step 3 failed: movable joint "
                          f"{joint_name!r} has no usable axis data "
                          f"({problem})")
                    return None

        if (child_component in frame_components and not coordsys_name
                and axis_point is None and parent_component in links):
            # a frame link with nothing to place it sits on its parent
            _warn("payload step 2 warning: "
                  f"frame link {child_link_name!r} has no CoordSys and no "
                  "axis point; falling back to its parent's origin")
            origin = np.array(links[parent_component]["origin"], float)
            origin_name = None
        else:
            origin, origin_name = origin_from_coordsys(
                child_component,
                coordsys_name,
                axis_point=axis_point,
                context=f"link {child_link_name!r}",
            )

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
                    members_by_component.get(child_component) or []),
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
            if compat:
                axis_direction, flipped = _orient_axis_to_payload(
                    axis_direction, joint.get("axis_xyz"), origin, joint_name)
            else:
                axis_direction, flipped = _normalize_axis_direction(axis_direction)
            child_origin = np.asarray(origin[:3, 3], float)
            joint_rec.update({
                "axis_point": np.asarray(axis_point, float).copy(),
                "axis_direction": axis_direction,
                "axis_origin_distance": _point_line_distance(
                    child_origin, axis_point, axis_direction),
                "flipped": bool(flipped),
            })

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
            # the add-in keeps a Mimic element with a multiplier and an
            # offset but no master; <mimic> requires joint=, so there is no
            # joint to follow and nothing to write
            _warn(f"joint {joint_name!r}: the mimic names no joint "
                  "(only multiplier/offset are set); it is ignored and the "
                  "joint moves on its own -- set the mimic joint in the "
                  "SW2URDF config to couple it")
            mimic = None
        safety = _payload_number_dict(
            joint.get("safety"),
            ("soft_lower_limit", "soft_upper_limit",
             "k_position", "k_velocity"),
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

        joints.append(joint_rec)

    # Axis sign normalization NEGATES the joint coordinate, so every
    # payload quantity expressed in that coordinate must be mirrored
    # (the old add-in kept the raw sign and never needed this).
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

    if len(joints) != len(links) - 1:
        _warn("payload step 4 failed: joint count mismatch, got "
              f"{len(joints)} for {len(links)} links")
        return None

    parent_of = {}
    for joint in joints:
        child = joint["child"]
        if child in parent_of:
            _warn("payload step 4 failed: duplicate child in payload joints: "
                  f"{child!r}")
            return None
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
        return None

    frame_out = []
    frame_names = {str(r.get("link_name") or "").strip() for r in frame_links}
    for rec in frame_links:
        name = str(rec.get("link_name") or "").strip()
        parent_name = str(rec.get("parent_link_name") or "").strip()
        if any(str(other.get("parent_link_name") or "").strip() == name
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
        origin, _origin_name = origin_from_coordsys(
            parent_component, coordsys_name, axis_point=None,
            context=f"frame link {name!r}")
        frame_out.append({
            "link_name": name,
            "parent_component": parent_component,
            "origin": origin,
            "joint_name": unique_joint_name(
                str(joint.get("name") or "").strip(), name)
            if str(joint.get("name") or "").strip() else "",
        })
    if frame_out:
        print(f"      SW2URDF config: {len(frame_out)} component-less frame "
              "link(s) emitted as ports: "
              + ", ".join(sorted(frame_names)))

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
