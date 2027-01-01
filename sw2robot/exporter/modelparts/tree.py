"""Joints and the automatic tree: declared and directed joints, ports, the
base, and the parent map chosen from the mates.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import pickle
import sys
import threading
from collections import OrderedDict

import numpy as np

from .. import configschema
from .. import report as _report
from ..joint_types import (
    RANGE_DECLARED,
    RANGE_LIMIT_MATE,
    RANGE_NONE,
    is_single_dof,
    placeholder_origin,
    placeholder_range,
    range_end,
    range_origin,
)
from ..jointcfg import ConfigError
from ..jointref import JointIdentity, row_id
from ..linkref import (
    LEFT_OUT_WHY,
    left_out_stops,
    report_left_out,
    unknown_line,
    unknown_stops,
)
from ..mate_relation import (
    MERGED_INTO,
    MERGED_JOINT,
    _classify_geometry,
    _edge_is_weak,
    _geometry,
    _motion_in_basis,
    _owning_end,
    holds_no_pair,
    in_bodies,
    mate_relation,
    motion_margin,
    shared_by_three,
)
from ..name_index import (
    NameIndex,
    instance_link,
    names_cad_part,
    shared_instance_depth,
)
from ..sectioncfg import port_name
from ..state import edge_ends, is_grounded
from .hardware import on_motor_axis
from .records import (
    Port,
    _cad_lock,
    _config_error,
    legacy_link_aliases,
    safe_name,
)
from .solver import (
    _demote_coaxial_duplicates,
    _demote_globally_locked,
    _mirror_axis_fallback,
    _warn_held_hinges,
    _welds_keeping_hinges,
)
from .ties import pick_max, pick_min

# How many part names a binding error lists before it only counts the rest.
_LISTED_CANDIDATES = 8


def _listed(names):
    """``names`` joined for a message, the tail past a few only counted."""
    shown = ", ".join(names[:_LISTED_CANDIDATES])
    rest = len(names) - _LISTED_CANDIDATES
    return shown + (f" and {rest} more" if rest > 0 else "")


def _bind_expanded(comps, members, others, adjacency, movable, ref,
                   other_ref, index=None):
    """Pick the member of an expanded sub-assembly a joint row means.

    The row's joint is the mate that carries the sub-assembly to the row's
    other end, so the member mated to that end is the one the joint binds to
    (a servo horn, not the first-listed screw).  For a movable row the mate
    must carry an axis.

    A build that keeps the sub-assembly whole reads one mate edge to it,
    made of the mates of all its parts, so it can find a joint no one
    part's mates show.  The binding reads the parts as that build did:

    - A movable row none of whose parts has a mate with an axis to the other
      end, while their mates taken together leave one (a hinge held by a
      face on one part and a point on another), binds to the part holding
      the sub-assembly's frame if that part is mated, else to the first
      mated part, and keeps the axis of all the mates.
    - A fixed row with no mate at all (the kept-whole build fixed a part
      with no mates where it stands) binds to the part holding the
      sub-assembly's frame (:meth:`~.name_index.NameIndex.expanded_anchor`), which is where the
      kept-whole link's frame was.

    Parameters
    ----------
    comps : list of Component
        The model's components.
    members : list of str
        Name2 of the expanded sub-assembly's components.
    others : list of str
        Name2 candidates for the row's other end.
    adjacency : dict
        ``frozenset((a, b)) -> mate edge record``.
    movable : bool
        Whether the row's type is revolute / continuous / prismatic.
    ref, other_ref : str
        The row's references, for the warnings.
    index : NameIndex, optional
        The index of ``comps`` the caller holds; made here when None.

    Returns
    -------
    tuple
        ``(member, axis)``.  ``member`` is the chosen member, None when the
        row's other end is no part of this model.  ``axis`` is the
        ``(point, direction)`` the mates of all the parts leave free, when
        the joint is found only from them together; else None.

    Raises
    ------
    ConfigError
        When no part can be told from the mates; the message names the
        parts mated to the other end, if any.
    """
    if index is None:
        index = NameIndex(comps)
    other_set = set(others)
    hits, mated, together = [], [], []
    for m in members:
        if m in other_set:
            continue
        recs = [rec for rec in (adjacency.get(frozenset((m, o)))
                                for o in others) if rec is not None]
        if not recs:
            continue
        mated.append(m)
        for rec in recs:
            together.extend(rec.get("mates") or [])
        if not movable or any(mate_relation(rec).has_axis for rec in recs):
            hits.append(m)
    if not others:
        # the other end is no part of this model (excluded, or a name the
        # row check reports): nothing to bind against
        return None, None
    axis = None
    if not hits and movable and mated:
        axis = mate_relation({"types": [g["type"] for g in together],
                              "axis": None, "mates": together}).free_axis
        if axis is not None:
            anchor = index.expanded_anchor(ref)
            held = anchor.name if anchor is not None else None
            hits = [held] if held in mated else mated[:1]
            _report.note(
                "inferred",
                f"joint config '{ref}' names an expanded sub-assembly whose "
                f"parts carry the joint to '{other_ref}' only together "
                f"({_listed(mated)}); using '{hits[0]}' with the axis of "
                "all their mates -- name the part in joints.yaml to choose "
                "another")
            return hits[0], axis
    if not hits and not movable:
        anchor = index.expanded_anchor(ref)
        if anchor is not None and anchor.name in members:
            _report.note(
                "inferred",
                f"joint config '{ref}' names an expanded sub-assembly with "
                f"no part mated to '{other_ref}'; fixing it at "
                f"'{anchor.name}', which holds the sub-assembly's frame -- "
                "name the part in joints.yaml to choose another")
            return anchor.name, None
        held = _rigid_whole(comps, members, adjacency)
        if held is not None:
            _report.note(
                "inferred",
                f"joint config '{ref}' names an expanded sub-assembly with "
                f"no part mated to '{other_ref}' and none holding its frame; "
                f"fixing it at '{held}': the mates inside hold all its "
                f"{len(members)} parts rigid to one another, so fixing any "
                "of them fixes the whole sub-assembly where it stands, as "
                "the build that kept it whole did -- name the part in "
                "joints.yaml to choose another")
            return held, None
    if not hits and movable:
        locks = [(m, o) for m in mated for o in others
                 if _cad_lock(adjacency.get(frozenset((m, o))) or {})]
        if locks:
            raise _config_error(
                f"joint config '{ref}' makes a movable joint to "
                f"'{other_ref}', but a LOCK mate holds "
                + "; ".join(f"'{m}' and '{o}'" for m, o in locks)
                + " rigid in the CAD, so no mate gives the joint an axis -- "
                "remove the row, make it fixed, or give an explicit axis_dir "
                "to override the LOCK on purpose")
    if not hits:
        need = "a mate with an axis" if movable else "a mate"
        why = ""
        if mated:
            why = (f" (mated to it, but with no axis even together: "
                   f"{_listed(mated)})")
        elif not movable:
            why = " and none holds its frame"
        raise _config_error(
            f"joint config '{ref}' names an expanded sub-assembly, and none "
            f"of its {len(members)} parts has {need} to '{other_ref}'{why} "
            "-- name the part in the joint config")
    if len(hits) > 1:
        _report.note(
            "inferred",
            f"joint config '{ref}' names an expanded "
              f"sub-assembly with {len(hits)} parts mated to '{other_ref}' "
              f"({', '.join(hits)}); using '{hits[0]}' -- name the part "
              "in joints.yaml to choose another")
    return hits[0], None


def _rigid_whole(comps, members, adjacency):
    """The member of an expanded sub-assembly that stands for all of it,
    when its own mates hold every member rigid to the others; else None.

    Each mate edge between two members counts as the build infers it
    (:attr:`~.mate_relation.MateRelation.jtype`): only ``fixed`` joins.
    When the members are one rigid body, fixing any one of them places
    every part as the kept-whole link did; the part chosen is the first
    that is no standard hardware, by name (the order of
    :meth:`~.name_index.NameIndex.expanded_anchor`).  When they are not
    (a part moves inside, or nothing ties two of them), which part holds
    the sub-assembly changes the robot, and nothing here can tell.
    """
    group = {m: m for m in members}

    def root(m):
        while group[m] != m:
            group[m] = group[group[m]]
            m = group[m]
        return m

    for key, rec in adjacency.items():
        if len(key) != 2 or not all(m in group for m in key):
            continue
        a, b = edge_ends(key)
        if root(a) != root(b) and mate_relation(rec).jtype == "fixed":
            group[root(a)] = root(b)
    if len({root(m) for m in members}) != 1:
        return None
    by_name = {c.name: c for c in comps}
    return min(members, key=lambda m: (bool(by_name[m].is_fastener), m))


def _num(v):
    """Coerce a YAML scalar to float, or None if absent / unparseable."""
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _subdict(src, keys):
    """Pull ``keys`` out of mapping ``src`` as floats; None if none are present."""
    if not isinstance(src, dict):
        return None
    d = {k: _num(src.get(k)) for k in keys if _num(src.get(k)) is not None}
    return d or None


# URDF joint-physics sub-elements and their attribute names, in write order:
# the keys the one description of a row gives them
_DYNAMICS_KEYS = configschema.DYNAMICS
_SAFETY_KEYS = configschema.SAFETY
_CALIBRATION_KEYS = configschema.CALIBRATION


def physics_from_cfg(j):
    """Extract optional joint-physics from a joints.yaml ``joints`` entry.

    Returns ``{effort, velocity, dynamics, safety, calibration}`` with any
    unset field left as None, so a plain config entry adds nothing.  Accepts
    ``safety_controller`` (the URDF spelling) or ``safety`` as an alias.

    Raises ValueError for a ``safety_controller`` URDF cannot hold (see
    :func:`sw2robot.exporter.jointcfg.safety_problem`)."""
    from sw2robot.exporter.jointcfg import safety_problem

    message = safety_problem(_subdict(j.get("safety_controller")
                                      or j.get("safety"), _SAFETY_KEYS))
    if message is not None:
        ends = (j.get("parent"), j.get("child")) if "parent" in j \
            else tuple(j.get("between") or ("?", "?"))
        raise ValueError(f"joints.yaml row {ends[0]} -> {ends[1]}: "
                         f"{message}")
    return {
        "effort": _num(j.get("effort")),
        "velocity": _num(j.get("velocity")),
        "dynamics": _subdict(j.get("dynamics"), _DYNAMICS_KEYS),
        "safety": _subdict(j.get("safety_controller") or j.get("safety"),
                           _SAFETY_KEYS),
        "calibration": _subdict(j.get("calibration"), _CALIBRATION_KEYS),
    }


def resolve_directed(comps, joints_cfg, adjacency=None, row_index=None,
                     cad_names=None, problems=None, cad_instances=None):
    """Config 'joints' -> ordered list of directed edges.

    Each entry uses ``parent``/``child`` (preferred, defines the kinematic
    chain) or legacy ``between: [parent, child]``.  Returns dicts with resolved
    component Name2 plus type/limits/axis overrides.

    An end naming a sub-assembly this build expanded (a row written by a build
    that kept it whole) binds to the part whose mate carries the joint to the
    row's other end -- see ``_bind_expanded``.  ``adjacency`` supplies those
    mates; without it such an end resolves by substring, as any other name.

    ``row_index`` (``{id(row): position in the config's joints: list}``)
    tags each edge with the row it came from (``"row"``), so a built joint
    can be traced back to the row that made it.

    ``cad_names`` (:func:`~.name_index.cad_part_names`) makes a row naming no part of the
    CAD graph at all (a misspelt or stale name) a ``ConfigError``.  A row
    naming a part of the graph that this model does not hold (excluded,
    dropped by a variant) is skipped either way: that part's joints are
    what removing it removes.

    ``cad_instances`` (:func:`~.name_index.cad_instance_names`): an end
    that is the full name of an instance of the CAD is no part moved into
    a sub-assembly (:meth:`~.name_index.NameIndex.moved_parts`).

    Each edge carries the row's joint identity (``"id"``, a
    :class:`~.jointref.JointIdentity`): the row's ``name:``, else its ends
    as the links they resolve to, in the row's direction.  An end naming
    an expanded sub-assembly counts as the link that sub-assembly has when
    it is kept whole (:func:`~.name_index.instance_link`), not as the part it binds
    to: the joint has one id whether the build expands it or not.

    ``problems`` (a list) takes the ``ConfigError`` of each row that cannot
    be resolved, and the row is left out; without it the first one is
    raised.  A caller that reports every problem of the settings at once
    (:func:`~sw2robot.exporter.pipeline.variant_output` for the editor)
    passes it; a build stops on the first."""
    out = []
    index = NameIndex(comps,
                      legacy_link_aliases(comps) if joints_cfg else {},
                      cad_instances=cad_instances)
    by_name = {c.name: c for c in comps}
    for j in joints_cfg or []:
        try:
            edge = _resolve_row(j, comps, index, by_name, adjacency,
                                row_index, cad_names)
        except ConfigError as e:
            if problems is None:
                raise
            problems.append(e)
            continue
        if edge is not None:
            out.append(edge)
    return out


def _resolve_row(j, comps, index, by_name, adjacency, row_index, cad_names):
    """One ``joints:`` row of :func:`resolve_directed` as a directed edge,
    or None when the row makes no joint (skipped, or both ends one part).

    Raises
    ------
    ConfigError
        The row cannot be resolved as written."""
    if "parent" in j and "child" in j:
        pa, ca = j["parent"], j["child"]
    elif j.get("between") and len(j["between"]) == 2:
        pa, ca = j["between"][0], j["between"][1]
    else:
        return None
    np_ = index.match_part(pa) or index.collapsed_anchor(pa)
    nc = index.match_part(ca) or index.collapsed_anchor(ca)
    # an end bound to a part of an expanded sub-assembly keeps the link
    # name the sub-assembly has kept whole, so the joint keeps its id
    p_link = c_link = None
    p_axis = c_axis = None
    if adjacency is not None:
        # a row that states its own axis needs only a mate, not one
        # with an axis
        movable = (is_single_dof(j.get("type", "fixed"))
                   and j.get("axis_dir") is None)
        p_cands, p_exp = index.row_end(pa)
        c_cands, c_exp = index.row_end(ca)
        if p_exp:
            bound, p_axis = _bind_expanded(comps, p_cands, c_cands,
                                           adjacency, movable, pa, ca,
                                           index)
            np_ = bound or np_
            p_link = instance_link(by_name.get(bound), pa)
            if p_axis is None:
                # a joint found only from all the parts' mates binds
                # the other end against all of them too
                p_cands = [np_] if np_ else p_cands
        if c_exp:
            bound, c_axis = _bind_expanded(comps, c_cands, p_cands,
                                           adjacency, movable, ca, pa,
                                           index)
            nc = bound or nc
            c_link = instance_link(by_name.get(bound), ca)
    if np_ and nc and np_ == nc:
        return None
    if not (np_ and nc):
        unknown = [r for r, n in ((pa, np_), (ca, nc))
                   if not n and cad_names is not None
                   and not names_cad_part(r, cad_names)]
        subject = f"row '{pa}->{ca}'"
        if unknown:
            message = unknown_line(
                "joints", subject,
                " and ".join(repr(r) for r in unknown)
                + ", which is no part of the assembly")
            if unknown_stops("joints"):
                raise _config_error(message)
            print("      WARN: " + message)
            return None
        report_left_out("joints", subject + ": a part it names", "",
                        LEFT_OUT_WHY)
        return None
    return {"name": j.get("name"),
            "id": JointIdentity(p_link or by_name[np_].link_name,
                                c_link or by_name[nc].link_name,
                                j.get("name") or None,
                                written=row_id(j)),
            "row": (row_index or {}).get(id(j)),
            "parent": np_, "child": nc,
            "type": j.get("type", "fixed"),
            "lower": j.get("lower"), "upper": j.get("upper"),
            "axis_point": j.get("axis_point"),
            "axis_dir": j.get("axis_dir"),
            "bound_axis": p_axis if p_axis is not None else c_axis,
            "flip_axis": bool(j.get("flip_axis")),
            "mimic": j.get("mimic"),
            **physics_from_cfg(j)}


def resolve_ports(comps, ports_cfg, index=None, deferred=None,
                  positions=None, cad_names=None, mirror_specs=None):
    """Config ``ports`` -> ``list[Port]`` (robot-compiler output connectors).

    Each entry: ``parent`` = the tip link the port hangs off, resolved
    through :class:`~.linkref.LinkIndex` like a per-link key (the link's
    key, SolidWorks name, old key, URDF name or the mesh only it uses);
    ``xyz``/``rpy`` = the dummy_link origin in that link's frame (+Z =
    outgoing connector axis); ``name`` (optional, defaults to
    ``dummy_link``, ``dummy_link2`` ...).

    A ``parent`` naming no link at all, but contained in a link's name, is
    still accepted for now -- the old rule -- with a warning naming the link
    to write instead.  One naming several links, or none, is a
    ``ConfigError``; with ``cad_names`` (:func:`~.name_index.cad_part_names`), one naming
    a part of the CAD graph this model does not hold (excluded), or a link
    this build splits (:func:`~.name_index.names_split_link`: an expanded
    sub-assembly or a mirrored copy of one, which a variant places), is
    skipped.

    Parameters
    ----------
    comps : list of Component
    ports_cfg : list of dict or None
    index : LinkIndex, optional
        Default: an index of ``comps`` (no URDF names).
    deferred : list, optional
        When given, an entry whose parent names no link of ``comps`` is
        appended here as ``(position, entry)`` (the entry with its default
        name written in) instead of being warned about and skipped: the
        caller resolves it again once more links exist, e.g. the links a
        ``mirror_limbs:`` entry generates.
    positions : list, optional
        When given, the position in ``ports_cfg`` of each returned port is
        appended here.
    cad_names : set of str, optional
    mirror_specs : list of dict, optional
        The config's ``mirror_limbs:`` entries, for
        :func:`~.name_index.names_split_link`.

    Returns
    -------
    list of Port
    """
    from ..linkref import component_index

    if not ports_cfg:
        return []
    if index is None:
        index = component_index(comps)
    keys = {c.link_name for c in comps}
    out = []
    for i, p in enumerate(ports_cfg):
        ref = p.get("parent") or p.get("link")
        parent_link = None
        unknown = False
        why = "names no link of the model"
        if ref:
            match = index.match(ref)
            if match.key in keys:
                parent_link = match.key
                if match.note:
                    print(f"note: ports: {match.note}")
            elif match.how == "none":
                hits = NameIndex(comps).substring_links(str(ref))
                unknown = not hits
                if hits:
                    parent_link = hits[0]
                    others = (f" (also in {', '.join(hits[1:])})"
                              if len(hits) > 1 else "")
                    _report.note("migration", f"port parent '{ref}' names no link; "
                          f"it is part of the name of link '{parent_link}'"
                          f"{others}, used for now -- write "
                          f"'{parent_link}' (a partial name will stop "
                          "matching in a later release)")
            else:
                why = match.note
        name = port_name(p, i)
        if parent_link is None and unknown and deferred is not None:
            deferred.append((i, {**p, "name": name}))
            continue
        if parent_link is None:
            if ref and why == "names no link of the model":
                found = dataclasses.replace(
                    index, cad_names=cad_names).presence(
                        ref, keys, mirror_specs)
                if found.state == "left_out":
                    report_left_out("ports", f"parent '{ref}'", "port",
                                    found.why)
                    continue
                if not unknown_stops("ports"):
                    print("      WARN: " + unknown_line(
                        "ports", f"parent '{ref}'"))
                    continue
            raise _config_error(
                f"ports: parent '{ref}': {why} -- fix the port's parent in "
                "the joint config")
        if positions is not None:
            positions.append(i)
        out.append(Port(name=name, parent_link=parent_link,
                        xyz=list(p.get("xyz", [0.0, 0.0, 0.0])),
                        rpy=list(p.get("rpy", [0.0, 0.0, 0.0])),
                        joint_name=p.get("joint_name") or "", entry=i))
    return out


def choose_base(comps, ground, base_hint=None, adjacency=None,
                cad_names=None):
    """Pick the base/root component.

    If ``base_hint`` (a case-insensitive substring) matches a component name or
    link name, that wins -- the auto heuristic below is unreliable when the only
    assembly-grounded component is a manipulated object (e.g. a workpiece mated
    to the origin) rather than the structural frame.

    Auto pick: the mate-graph HUB -- the part the most components bolt to.  The
    CAD ground set is unreliable (the designer often fixes a convenient arm part
    near the origin, NOT the frame), and the part nearest the arbitrary CAD
    origin is just as arbitrary; the frame everything attaches to is the
    highest-degree node.  Ties break toward a grounded/fixed part, then the part
    nearest the assembly centroid.  (Falls back to grounded/centroid when no
    adjacency is supplied.)  Standard hardware is never picked while any other
    part is left: a screw mated into many parts is a hub of the mate graph,
    but the robot is not built from it.

    ``cad_names`` (:func:`~.name_index.cad_part_names`) lets a ``base_hint`` naming a part
    of the assembly that ``comps`` does not hold (excluded) say so when it
    stops the build."""
    if base_hint:
        found = NameIndex(comps).base(base_hint)
        if found is not None:
            return found
        if cad_names and names_cad_part(base_hint, cad_names):
            if left_out_stops("base"):
                raise _config_error(
                    f"base '{base_hint}' names a part this build excludes "
                    "-- the robot cannot be rooted at it; choose another "
                    "base in the joint config (or --base), or keep the "
                    "part")
            report_left_out("base", f"'{base_hint}'", "", LEFT_OUT_WHY)
        else:
            message = unknown_line("base", f"'{base_hint}'",
                                   "the base in the joint config or --base")
            if unknown_stops("base"):
                raise _config_error(message)
            print("      WARN: " + message)

    deg = {c.name: 0 for c in comps}
    for key in (adjacency or ()):
        for n in key:
            if n in deg:
                deg[n] += 1
    pts = np.array([np.asarray(c.world, float)[:3, 3] for c in comps], float)
    centroid = pts.mean(axis=0) if len(pts) else np.zeros(3)

    def score(c):
        p = np.asarray(c.world, float)[:3, 3]
        return (deg[c.name], is_grounded(c, ground),
                -float(np.sum((p - centroid) ** 2)))
    pool = [c for c in comps if not c.is_fastener] or comps
    return pick_max(pool, score)


# Two joint axes are one when their directions agree to this (1 - |cos|), and
# for a hinge each point lies this close (m) to the other line.
_SAME_JOINT_DIR_TOL = 1e-6
_SAME_JOINT_OFFSET_TOL = 1e-4


def _same_joint(j1, j2):
    """Whether two ``(jtype, axis, note)`` joints move the same way.

    Parameters
    ----------
    j1, j2 : tuple
        ``(jtype, axis, note)``; ``axis`` is ``(point, direction)`` or None.

    Returns
    -------
    bool
        True for one type about (revolute) or along (prismatic) one axis.
    """
    if j1[0] != j2[0] or j1[1] is None or j2[1] is None:
        return False
    p1, d1 = (np.asarray(v, float) for v in j1[1])
    p2, d2 = (np.asarray(v, float) for v in j2[1])
    d1 = d1 / np.linalg.norm(d1)
    d2 = d2 / np.linalg.norm(d2)
    if abs(float(d1 @ d2)) < 1.0 - _SAME_JOINT_DIR_TOL:
        return False
    if j1[0] == "prismatic":
        return True
    return float(np.linalg.norm(np.cross(p2 - p1, d1))) \
        <= _SAME_JOINT_OFFSET_TOL


# The smallest constraint of a set of mates over its largest (see
# motion_margin) above which the set's one motion counts as clear enough to
# turn edges that each read fixed into one moving joint.
_MERGE_FIXED_MARGIN = 1e-3


def _merge_group_edges(edge, adjacency, tied, open_fixed, motions):
    """Read the edges between one pair of rigid groups as one relation.

    The tree builder joins rigid groups (parts the ``tied`` edges hold
    together) by movable edges, and takes one edge per pair of groups; each
    is classified from its own mates.  When several edges join the same two
    groups, each sees only part of what holds the groups: a rod on a
    concentric pair turns and slides, and the flat on another part of the
    rod, held parallel to another part of the body, is what stops the turn.
    Read alone, the concentric pair is a hinge and the slide's limit mate a
    loop closure.

    For every pair of groups joined by two or more edges, or by one and a
    mate between three parts that is filed elsewhere, the mates of all of
    them are analysed as one set (a
    limit mate's own rows left out, as the global solve leaves them out:
    they set the range, not the motion).  When that set leaves exactly one
    motion and some movable edge has a different joint, the pair becomes one
    joint:

    - with one limit mate among the edges whose motion is that one motion,
      the limit mate's edge carries it, with its range;
    - without one, the edge with the most concentric mates carries the joint
      the set classifies to, when that joint moves.

    When every edge reads fixed and none is a limit mate, every edge must
    be fixed only for want of mates (in ``open_fixed``): one fixed by a
    decision -- a lock mate, a fastener, ``force_fixed``, a coaxial support
    bearing, the global lock -- leaves the pair as it is.  The set must
    then leave its one motion clearly (:func:`motion_margin` at least
    :data:`_MERGE_FIXED_MARGIN`), and the assembly as a whole, every mate
    counted, must let the joint move (``motions``): the pair's own mates
    leaving a motion is not enough.  When it does not, or when that cannot
    be told, the pair stays fixed and the build report says why.  Then the
    other edges are all marked merged.

    The other movable edges are marked as merged into it, so they make no
    joint and no loop closure.  Anything else -- more than one motion left,
    none, a declared joint or a CAD reference axis among the edges, an edge
    without mate geometry -- leaves the edges as they are.

    Parameters
    ----------
    edge : dict
        ``frozenset((a, b)) -> (jtype, axis, note)``; updated in place.
    adjacency : dict
        ``frozenset((a, b)) -> mate record``; the merged edges' records get
        :data:`MERGED_JOINT` or :data:`MERGED_INTO`.
    tied : set of frozenset
        The edges that hold parts together into rigid groups.
    open_fixed : set of frozenset
        The edges fixed only because their own mates leave more than one
        motion, and that no step has decided since (see
        :func:`read_group_relations`).
    motions : AssemblyMotions
        What the whole assembly lets two parts do (see
        :func:`_demote_globally_locked`).

    Returns
    -------
    int
        The number of pairs of groups read as one joint.
    """
    root = {n: n for key in edge for n in key}

    def find(n):
        while root[n] != n:
            root[n] = root[root[n]]
            n = root[n]
        return n
    for key in tied:
        if key in edge:
            a, b = edge_ends(key)
            root[find(a)] = find(b)

    def group_of(owner):
        part = _owning_end(owner, root)
        return part and find(part)
    # a mate between three parts is one between two groups when two of the
    # parts are in one of them, whichever pair it is filed under
    shared, filed = {}, {}
    for key in edge:
        rec = adjacency.get(key, {})
        if rec.get("limit_joint"):
            continue
        for m in filter(shared_by_three, rec.get("mates") or ()):
            groups = frozenset(group_of(o) for o in m["owners"])
            if len(groups) == 2 and all(groups):
                shared.setdefault(groups, []).append(in_bodies(m, group_of))
                filed.setdefault(groups, set()).add(key)
    between = {}
    for key in edge:
        a, b = edge_ends(key)
        ga, gb = find(a), find(b)
        if ga != gb:
            between.setdefault(frozenset((ga, gb)), []).append(key)
    merged = 0
    for groups, keys in between.items():
        read = sorted({*keys, *filed.get(groups, ())},
                      key=lambda k: tuple(sorted(k)))
        if len(read) < 2:
            continue
        keys = sorted(keys, key=lambda k: tuple(sorted(k)))
        recs = {k: adjacency.get(k, {}) for k in keys}
        movable = [k for k in keys if is_single_dof(edge[k][0])]
        limits = [k for k in keys if recs[k].get("limit_joint")]
        if not (movable or limits) and not open_fixed.issuperset(
                k for k in keys if not holds_no_pair(recs[k])):
            continue                  # some edge is fixed by a decision
        if any(rec.get("reference_axis")
               or (rec.get("limit_joint") or {}).get("declared")
               or rec.get("force_fixed") for rec in recs.values()):
            continue
        if len(limits) > 1:
            continue
        mates, readable = list(shared.get(groups, ())), True
        for k in keys:
            rec = recs[k]
            if rec.get("limit_joint") or holds_no_pair(rec):
                continue
            ms = [m for m in rec.get("mates") or [] if not shared_by_three(m)]
            if not ms and rec.get("mates"):
                continue              # only shared ones, read above
            if not ms or _geometry(ms) is None:
                readable = False
                break
            mates.extend(ms)
        if not readable or not mates:
            continue
        geo = _geometry(mates)
        if geo is None or geo.basis.shape[1] != 1:
            continue
        if not (movable or limits) \
                and motion_margin(mates) < _MERGE_FIXED_MARGIN:
            continue                  # one motion, but not clearly one
        if limits:
            carrier = limits[0]
            joint = edge[carrier]
            if not is_single_dof(joint[0]) or joint[1] is None \
                    or not _motion_in_basis(geo.basis, joint[0], joint[1]):
                continue
        else:
            joint = _classify_geometry(geo)
            if not is_single_dof(joint[0]) or joint[1] is None:
                continue
            carrier = max(movable or keys, key=lambda k: (
                _same_joint(edge[k], joint),
                sum(1 for t in recs[k].get("types") or []
                    if t == "CONCENTRIC"),
                len(recs[k].get("types") or [])))
        if movable and all(_same_joint(edge[k], joint) for k in movable):
            continue                  # every movable edge already says so
        if not (movable or limits):
            # the pair's own mates leave the motion; the assembly must too
            moves, why = motions.joint_moves(*edge_ends(carrier), *joint[:2])
            if not moves:
                _report.note(
                    "inferred",
                    f"{' -- '.join(sorted(carrier))}: the mates of the "
                    f"{len(read)} edges between their rigid groups leave one "
                    f"{joint[0]} motion, but {why}; kept fixed")
                continue
        if not limits:
            joint = (joint[0], joint[1],
                     f"{joint[2]}; merged: the mates of the {len(read)} "
                     f"edges between the same two rigid groups")
            recs[carrier][MERGED_JOINT] = joint
            edge[carrier] = joint
        into = tuple(sorted(carrier))
        for k in movable if movable or limits else keys:
            if k != carrier:
                recs[k][MERGED_INTO] = into
                edge[k] = mate_relation(recs[k]).joint
        merged += 1
        _report.say(f"      merged mates: the {len(read)} edges between the rigid "
                    f"groups of {' -- '.join(into)} leave one motion -> one "
                    f"{joint[0]} on that edge (mates: "
                    + "; ".join(f"{' -- '.join(sorted(k))}: "
                                f"{', '.join(adjacency.get(k, {}).get('types') or []) or '-'}"
                                for k in read) + ")")
    return merged


# What read_group_relations worked out, by the digest of everything it reads
# (see _relations_key): a rebuild with the same mates -- every edit in the
# editor -- reuses it instead of solving the whole assembly again.
_RELATIONS_KEEP = 8
_relations = OrderedDict()
_relations_lock = threading.Lock()


def _exporter_settings():
    """The exporter's module settings (``_GLOBAL_SOLVE_MAX_BODIES``, the
    tolerances, ...) as they are now: a solve read with other settings is
    another answer."""
    out = []
    for name, mod in sorted(sys.modules.items()):
        if mod is None or not name.startswith("sw2robot.exporter"):
            continue
        for var, value in sorted(vars(mod).items()):
            if var.strip("_").isupper() and isinstance(
                    value, (bool, int, float, str, tuple, frozenset)):
                out.append((name, var, value))
    return out


def _relations_key(comps, adjacency):
    """The digest of what :func:`read_group_relations` reads: the names,
    part files and grounding of ``comps``, every mate record as it is, and the exporter's
    settings."""
    parts = sorted((c.name, c.part_path, c.grounded) for c in comps)
    records = sorted(((tuple(sorted(k)), rec) for k, rec in adjacency.items()),
                     key=lambda kr: kr[0])
    return hashlib.sha256(pickle.dumps(
        (parts, records, _exporter_settings()), protocol=4)).digest()


def read_group_relations(comps, adjacency):
    """The relations between rigid groups (:func:`_read_group_relations`),
    worked out once for the same components and mate records.

    A stored answer is used only when the digest of every input is the same;
    the records it wrote, its console lines and the build notes it took are
    given again, so the build reads, prints and reports exactly what a fresh
    process would.
    """
    key = _relations_key(comps, adjacency)
    with _relations_lock:
        kept = _relations.get(key)
        if kept is not None:
            _relations.move_to_end(key)
    if kept is None:
        before = {k: pickle.dumps(rec, protocol=4)
                  for k, rec in adjacency.items()}
        # The solve prints its lines as it makes them (report.say) and they
        # are kept here; sys.stdout, which other threads share, is left as
        # it is.
        with _report.collecting() as notes, _report.keeping_lines() as log:
            result = _read_group_relations(comps, adjacency)
        written = {k: copy.deepcopy(rec) for k, rec in adjacency.items()
                   if before.get(k) != pickle.dumps(rec, protocol=4)}
        kept = (copy.deepcopy(result), written, list(notes), list(log))
        with _relations_lock:
            _relations[key] = kept
            while len(_relations) > _RELATIONS_KEEP:
                _relations.popitem(last=False)
        _report.record(notes, echo=False)    # their lines were printed
        return result
    result, written, notes, log = kept
    for line in log:
        _report.say(line)
    for k, rec in written.items():
        if k in adjacency:
            adjacency[k].clear()
            adjacency[k].update(copy.deepcopy(rec))
        else:
            adjacency[k] = copy.deepcopy(rec)
    _report.record(notes, echo=False)
    return copy.deepcopy(result)


def _read_group_relations(comps, adjacency):
    """Decide once how the edges between the parts' rigid groups move.

    The automatic tree, a tree a config's rows give and the loop closures
    all read the edges between two rigid groups from what this decides:
    :func:`_merge_group_edges` writes it onto ``adjacency``
    (:data:`MERGED_JOINT`, :data:`MERGED_INTO`), where :func:`mate_relation`
    reads it.  Running it again on the records it wrote changes nothing, so
    a rebuild from the generated rows reads the same relations.

    Parameters
    ----------
    comps : list
        The components.
    adjacency : dict
        ``frozenset((a, b)) -> mate record``; updated in place.

    Returns
    -------
    edge : dict
        ``frozenset((a, b)) -> (jtype, axis, note)`` of every edge between
        two of ``comps``, after the global lock check and the merge.
    rigid, forced, locked : set of frozenset
        The edges held rigid (global solve or a confident classification),
        the ``force_fixed`` edges and the LOCK edges.
    support : dict
        What :func:`_demote_coaxial_duplicates` returned.
    motions : AssemblyMotions
        What the whole assembly lets two parts do (see
        :func:`_demote_globally_locked`).
    held, held_hinges
        The slides the whole assembly's mates lock, made fixed, with the
        ``(joint_type, axis)`` their own mates gave them, and the hinges
        those mates hold still, which stay movable (see
        :func:`_fix_slides_the_mates_hold`).
    """
    names = {c.name for c in comps}
    edge, relation = {}, {}
    for key, rec in adjacency.items():
        a, b = edge_ends(key)
        if a in names and b in names:
            relation[key] = mate_relation(rec)
            edge[key] = relation[key].joint
    rigid, motions, held, held_hinges = _demote_globally_locked(
        comps, adjacency, edge, {c.name for c in comps if c.grounded})
    # A fixed edge the classifier is CONFIDENT about (a bolted/fastener mount, an
    # explicit weld, a fully-constrained pair) is rigid STRUCTURE even when the
    # global twist solve left it a spurious slide (an unmodelled face contact
    # behind a bolt's concentric).  Treat it as backbone so a bolted sub-frame
    # (e.g. the rail holder on the body) stays grouped with its parent instead of
    # being entered through a joint from the far side.  "under-constrained" stays
    # weak -- that one really is a low-confidence guess.
    # (a locked slide is decided below, by _welds_keeping_hinges)
    for key, (jt, _ax, note) in edge.items():
        if jt == "fixed" and key not in rigid and key not in held and any(
                s in (note or "") for s in
                ("fastener", "axial slide", "fully constrained",
                 "force_fixed", "welded")):
            rigid.add(key)
    support = _demote_coaxial_duplicates(edge, adjacency)
    forced = {key for key, rec in adjacency.items()
              if rec.get("force_fixed") and key in edge}
    # Synthetic LOCK edges tie a sub-assembly's grounded children (fixed to its
    # frame) rigidly together.  They carry no mate geometry, so the global twist
    # solve cannot see them as rigid and they fall to the weak tier -- then a
    # grounded part reachable ALSO through a revolute joint (a wheel unit fixed
    # to the movebase frame but spun by its motor) gets attached through the
    # joint, inverting the hierarchy.  Treat a LOCK as the rigid tie it is.
    locked = {key for key, rec in adjacency.items()
              if key in edge and "LOCK" in (rec.get("types") or [])}
    # a slide the mates lock welds its parts only where no hinge is lost
    rigid |= _welds_keeping_hinges(edge, held, rigid | forced | locked)
    # Every step above that decides an edge (the global lock, an idle
    # spinner's weld, a stilled hinge, a coaxial support bearing) writes a
    # new joint for it, so an edge still holding the tuple its own mates gave
    # is undecided.  Of those, the ones welded only for want of mates are
    # what the merge may read together; any other fixed edge is an answer.
    open_fixed = {key for key, rel in relation.items()
                  if edge[key] is rel.joint and rel.fixed_for_want_of_mates}
    if rigid:
        _merge_group_edges(edge, adjacency, rigid | forced | locked,
                           open_fixed, motions)
    return edge, rigid, forced, locked, support, motions, held, held_hinges


def _auto_parent_map(comps, adjacency, base, drive_axes=(), quiet=False):
    """Spanning forest rooted at base -> (parent_of, edge_info).

    Three-tier BFS.  Tier 0: edges the GLOBAL solve proves rigid (zero
    relative motion in every assembly-wide mode) -- these define the rigid
    groups, so a frame bolted to the base never gets parented through a
    support bearing.  Tier 1: movable edges (the real joints between rigid
    groups); a redundant coaxial bearing of the same physical hinge then
    falls out naturally as a loop closure.  Tier 2: weak edges (alignment
    leftovers, couplings) as a last resort.  On graphs without mate
    geometry every edge is tier 0 and the traversal is the plain sorted
    BFS it always was.

    Of the edges a tier offers, a movable one on a motor's axis
    (``drive_axes``, :func:`~.hardware.motor_axes`) is taken first, so the
    hinge a motor turns stays in the tree and a closed loop is cut at a free
    hinge instead.

    edge_info[(child,parent)] = {type, axis:(pt,dir)|None, lower, upper}.

    ``quiet``: say nothing -- the configured tree asks this tree where
    the parts no row names hang (``config_tree._unlisted_parents``), and
    its notes are about a tree that is not built."""
    say = (lambda *_a, **_k: None) if quiet else print
    edge, rigid, forced, locked, support, motions, held, held_hinges = \
        read_group_relations(comps, adjacency)
    neighbors = {c.name: [] for c in comps}
    for key in edge:
        a, b = edge_ends(key)
        neighbors[a].append(b)
        neighbors[b].append(a)
    weak = set()
    for key, rec in adjacency.items():
        if key in edge and _edge_is_weak(edge[key], rec):
            weak.add(key)
    # A FIXED edge whose BOTH ends are independently driven (each carries its
    # own movable joint) is a loop closure / alignment tie -- e.g. two motorised
    # mecanum wheels barrel-mated to each other -- never a structural parent.
    # Defer it below everything so each part attaches through its OWN joint and
    # the redundant tie is dropped as a loop closure, instead of one wheel being
    # parented to the other and stealing its motor into its subtree.
    driven = set()
    for key, (jt, ax, _note) in edge.items():
        if is_single_dof(jt) and ax is not None:
            driven.update(key)
    # ... but a GLOBALLY-RIGID fixed edge is structure, not a loop closure, even
    # when both ends also carry a movable joint: the bed plate is fixed to the
    # bed carriage while each separately slides, so this edge keeps the two in
    # ONE rigid group instead of being split across the tree.
    loop_closure = {key for key, (jt, _ax, _n) in edge.items()
                    if jt == "fixed" and key not in rigid
                    and all(n in driven for n in key)}

    # An author-drawn reference axis is an explicit statement that these two
    # bodies MOVE relative to each other.  Without this the BFS often reaches
    # both ends first through a chain of rigid edges and the authored joint
    # degenerates into a loop closure instead of becoming a tree edge.
    authored = {key for key, rec in adjacency.items()
                if rec.get("reference_axis") and key in edge}

    def tier(key):
        if key in authored:
            return 0
        if key in forced or key in locked:
            return 0
        if key in loop_closure:
            return 3
        if rigid:
            if key in rigid:
                return 0
            return 1 if is_single_dof(edge[key][0]) else 2
        return 1 if key in weak else 0

    by_name = {c.name: c for c in comps}

    def motor_edge(key):
        jt, ax, _note = edge[key]
        return is_single_dof(jt) and on_motor_axis(ax, drive_axes)

    def dist(name):
        # the distance itself, not its square: the tie band of pick_min is
        # then a length everywhere
        return float(np.linalg.norm(by_name[name].world[:3, 3]))

    visited = {base.name}
    parent_of = {}
    mate_less = set()        # names attached by the no-mate fallback (untrusted)

    def bfs_within(max_tier, roots):
        queue = list(roots)
        while queue:
            cur = queue.pop(0)
            for nb in _pref_sorted(cur, neighbors[cur]):
                if nb not in visited \
                        and tier(frozenset((cur, nb))) <= max_tier:
                    visited.add(nb)
                    parent_of[nb] = cur
                    queue.append(nb)

    def _inst(name):
        return name.rsplit("/", 1)[0] if "/" in name else None

    def _edge_pref(cur, nb):
        """Higher = more natural parent: prefer the SAME expanded
        sub-assembly instance (a bearing inside linkB stays in linkB's
        branch instead of jumping to whatever cross-instance alignment
        happens to sort first), then the mate-richer edge."""
        rec = adjacency.get(frozenset((cur, nb)), {})
        types = rec.get("types") or []
        same = _inst(cur) is not None and _inst(cur) == _inst(nb)
        return (1 if same else 0,
                sum(1 for t in types if t == "CONCENTRIC"),
                len(types))

    def _pref_sorted(cur, nbs):
        # best preference first; alphabetical for ties (deterministic, and
        # matches the old plain-sorted behaviour when no preference applies)
        return sorted(nbs, key=lambda nb: (
            tuple(-x for x in _edge_pref(cur, nb)), nb))

    def _twin_parent_parts(root):
        """Parent PARTS of ``root``'s mated twins (other instances of the same
        part placed through REAL mates) -- the connection(s) the mirror copy can
        reuse."""
        rp = by_name[root].part_path
        if not rp:
            return set()
        out = set()
        for c in comps:
            if (c.name != root and c.part_path == rp
                    and c.name in visited and c.name not in mate_less
                    and c.name in parent_of):
                par = by_name.get(parent_of[c.name])
                if par is not None and par.part_path:
                    out.add(par.part_path)
        return out

    def host_key(name, root):
        offset = by_name[name].world[:3, 3] - by_name[root].world[:3, 3]
        # A fixed edge can still ride a movable ancestor. Prefer a host
        # known to be fixed to the base when the geometry is tied.
        current = name
        # A mate-less link may inherit a movable joint during finalization.
        while current in parent_of and current not in mate_less:
            parent = parent_of[current]
            if is_single_dof(tree_edge(current, parent)[0]):
                break
            current = parent
        distance = float(np.sqrt(np.sum(offset ** 2)))
        # Copies of one sub-assembly often share an origin, so a part sits
        # exactly as far from the matching part of every copy. Keep it in
        # its own copy: the deepest shared instance path wins a tie.
        return (distance, -shared_instance_depth(name, root), name not in visited,
                current != base.name, name)

    def _twin_host(root):
        """Mirror/copy rule for a mate-less part: SolidWorks 'Mirror Components'
        and pattern copies carry NO mates, so a mirrored part (e.g. the right
        gripper finger) reaches here with nothing to connect to and the plain
        nearest-component fallback wrongly bolts it to whatever sits closest --
        often a SIBLING copy, not its real mount.  The SAME part is mated on the
        original side, so reuse that: attach ``root`` to the nearest instance of
        a twin's parent PART -- i.e. connect the copy exactly like its mirror
        original.  When the part is used under several different parents (3 arm
        instances on different mounts), disambiguate by geometry: take the
        parent-part whose nearest instance is closest to ``root``.  Commit only
        if that instance is already placed; otherwise (the same-side parent is
        not reached yet) defer, so the rule never crosses sides."""
        parent_parts = _twin_parent_parts(root)
        host = pick_min((c.name for c in comps if c.part_path in parent_parts),
                        lambda name: host_key(name, root))
        return host if host in visited else None

    def _fixed_host(root):
        """The placed part the CAD fixes in the same sub-assembly as ``root``
        (the innermost such one, the nearest part in it), or None."""
        for unit in by_name[root].fixed_in:
            there = [n for n in visited if unit in by_name[n].fixed_in]
            if there:
                return pick_min(there, lambda name: host_key(name, root))
        return None

    def _depth(name):
        d = 0
        while name in parent_of and d <= len(comps):
            name = parent_of[name]
            d += 1
        return d

    def _twin_depth(root):
        """Depth in the mated (original) tree of ``root``'s shallowest twin --
        how far the limb's anchor is from the base.  Big when ``root`` has no
        mated twin (a true island), so those order by distance instead.  The
        base itself counts (a part whose twin IS the root is the limb anchor)."""
        rp = by_name[root].part_path
        if not rp:
            return 1 << 30
        ds = [_depth(c.name) for c in comps
              if c.name != root and c.part_path == rp
              and c.name in visited and c.name not in mate_less
              and (c.name in parent_of or c.name == base.name)]
        return min(ds) if ds else (1 << 30)

    def tree_edge(child, parent):
        key = frozenset((child, parent))
        jt, ax, note = edge.get(key, ("fixed", None, None))
        limit = adjacency.get(key, {}).get("limit_joint")
        if (by_name[child].is_fastener or by_name[parent].is_fastener) \
                and not (limit and limit.get("declared")):
            return "fixed", None, "fastener welded fixed"
        return jt, ax, note

    while True:
        bfs_within(0, [base.name, *sorted(parent_of)])
        # attach ONE component over the lowest-tier edge available --
        # picking the BEST such edge (instance affinity, mate richness),
        # then resume rigid expansion from it
        attached = False
        for want in (1, 2, 3):
            cands = [(cur, nb) for cur in visited
                     for nb in neighbors[cur]
                     if nb not in visited
                     and tier(frozenset((cur, nb))) <= want]
            if cands:
                cands.sort(key=lambda e: (
                    not motor_edge(frozenset(e)),
                    tuple(-x for x in _edge_pref(*e)), e[0], e[1]))
                cur, nb = cands[0]
                visited.add(nb)
                parent_of[nb] = cur
                attached = True
                break
        if attached:
            continue
        rem = [c.name for c in comps if c.name not in visited]
        if not rem:
            break
        # mate-less / disconnected island.  PREFER the mirror/copy rule: among
        # the unplaced parts attach any whose mated twin's connection can be
        # mirrored NOW (its same-side parent is already placed).  Doing these
        # first lets a whole mirrored limb cascade in tree order -- shoulder
        # before elbow before wrist -- instead of a child being reached before
        # its parent and welding to whatever sits closest.
        # A part fixed in its sub-assembly comes before that: the CAD itself
        # says what it stays still against.
        held = [(r, _fixed_host(r)) for r in rem]
        held = [(r, h) for r, h in held if h is not None]
        mirrorable = [(r, _twin_host(r)) for r in rem] if not held else []
        mirrorable = [(r, h) for r, h in mirrorable if h is not None]
        if held:
            root, host = pick_min(held, lambda rh: (dist(rh[0]), rh[0]))
            say(f"      note: '{root}' has no usable mates; it is fixed in "
                f"its sub-assembly, so attaching it to '{host}', fixed "
                "there too")
        elif mirrorable:
            root, host = pick_min(mirrorable,
                                  lambda rh: (dist(rh[0]), rh[0]))
            say(f"      note: '{root}' has no mates; mirroring its mated "
                f"twin's connection -> '{host}'")
        else:
            # Nothing can mirror yet -> a whole mirrored limb is waiting on its
            # own anchor (the part whose twin sits highest in the original tree,
            # e.g. the one whose twin is the root).  Break the deadlock THERE:
            # attach the leftover with the SHALLOWEST twin nearest-component, so
            # once it lands everything below it mirrors in tree order.  Distance
            # to base breaks ties and orders true islands with no twin.
            # Within an expanded sub-assembly that has no outside mates, start
            # from the child fixed to its frame: hanging the unit from a MOVING
            # child (the arm of a hinge) inverts the joint in the world.
            root = pick_min(rem, lambda r: (_twin_depth(r),
                                            not by_name[r].sub_anchor,
                                            dist(r), r))
            if _twin_depth(root) < (1 << 30):
                host = pick_min(visited, lambda name: host_key(name, root))
                say(f"      note: '{root}' has no usable mates; anchoring "
                    f"its mirrored limb on the nearest component '{host}'")
            else:
                # A true island: no mates and no mated twin, so nothing says it
                # moves with anything.  Weld it to the BASE -- never to whatever
                # sits closest, which may be a moving link (a slider, an arm)
                # the part would then ride along with.
                host = base.name
                say(f"      note: '{root}' has no usable mates; attaching it "
                    f"FIXED to the base '{host}'")
        parent_of[root] = host
        visited.add(root)
        mate_less.add(root)

    edge_info = {}
    for child, parent in parent_of.items():
        # a fastener welds rigidly to its host -- never a hinge, even when it was
        # attached mate-less (nearest/twin) and would otherwise default-then-
        # inherit a movable axis from the mirror fallback below
        jt, ax, note = tree_edge(child, parent)
        rec = adjacency.get(frozenset((child, parent)), {})
        own = support.get(frozenset((child, parent)))
        lj = rec.get("limit_joint")
        declared = bool(lj and lj.get("declared"))
        lo, hi = placeholder_range(jt)
        origin = placeholder_origin()
        # a SolidWorks limit mate carries the real axis + travel range; orient it
        # parent -> child so the slider moves the way it does in SolidWorks
        if lj and jt == lj["type"]:
            ax, llo, lhi = _oriented_limit(lj, by_name[child], by_name[parent])
            stated = limit_joint_end(lj)
            # a declared joint may leave its range open: keep the default then
            origin = range_origin(RANGE_NONE if llo is None else stated,
                                  RANGE_NONE if lhi is None else stated)
            lo = lo if llo is None else llo
            hi = hi if lhi is None else lhi
        edge_info[(child, parent)] = {"type": jt, "axis": ax, "note": note,
                                      "lower": lo, "upper": hi,
                                      "range_origin": origin,
                                      "limit_source": (
                                          f"limit mate {lj.get('mate') or ''}"
                                          .strip()
                                          if lj and jt == lj["type"]
                                          else None),
                                      "axis_follows_child": bool(
                                          lj and jt == lj["type"]
                                          and lj.get("ref")),
                                      "rigid": frozenset((child, parent))
                                      in rigid,
                                      "own_axis": own[1] if own else None,
                                      "own_type": own[0] if own else None}
        if declared and lj.get("name"):
            edge_info[(child, parent)]["name"] = safe_name(lj["name"])
        if declared and jt == lj["type"]:
            edge_info[(child, parent)].update(_declared_physics(lj))
        # a declared joint (movable, or welded by declaration) is the source's
        # word: the mirror fallback below must not retype or re-axis it
        if declared or rec.get("declared_note"):
            edge_info[(child, parent)]["declared"] = True
    # mate-less mirror/pattern copies inherit the joint (type + reflected axis)
    # of their mated twin, so the right gripper finger is a revolute like the
    # left one instead of a dead fixed link
    _mirror_axis_fallback(comps, edge_info, inherit_type=True,
                          motions=motions, roles={
                              pair: held[frozenset(pair)] for pair in edge_info
                              if frozenset(pair) in held})
    if not quiet:
        _warn_held_hinges(held_hinges, edge_info)
    return parent_of, edge_info


def limit_joint_end(lj):
    """The range_end a limit-joint record ``lj`` gives: its declared joint,
    else its limit mate (with the mate's name)."""
    if lj.get("declared"):
        return range_end(RANGE_DECLARED)
    return range_end(RANGE_LIMIT_MATE, lj.get("mate"))


def _oriented_limit(lj, child_comp, parent_comp):
    """(axis, lower, upper) for a limit-mate joint, oriented for the tree CHILD.

    The extracted axis is oriented so the reference component ``lj['ref']``
    (=mate side ``a``) moving +axis GROWS the mate distance, and lower/upper are
    that growing travel.  In the URDF the joint moves the CHILD: if the child IS
    the reference, +axis already grows the distance; if it's the other side, its
    + motion shrinks it, so flip the axis -- then ``joint > 0`` always travels
    toward the maximum, matching the SolidWorks slider."""
    pt, d = lj["axis"]
    d = np.asarray(d, float)
    if lj.get("ref") and child_comp.name != lj["ref"]:
        d = -d
    return (np.asarray(pt, float), d), lj["lower"], lj["upper"]


def _declared_mimic(dj):
    """A declared joint's ``mimic`` as a joint config row spells it, the
    master named by the id its declared name becomes; None without one."""
    if dj.mimic is None:
        return None
    return {"joint": safe_name(dj.mimic.joint),
            "multiplier": dj.mimic.multiplier, "offset": dj.mimic.offset}


def _declared_physics(lj):
    """The ``effort``/``velocity``/``mimic`` a declared joint's limit-joint
    record carries, as ``edge_info`` keys; empty for any other record."""
    if not (lj and lj.get("declared")):
        return {}
    return {k: lj[k] for k in ("effort", "velocity", "mimic")
            if lj.get(k) is not None}


def apply_declared_joints(comps, adjacency, declared):
    """Write ``GraphState.joints`` into the adjacency so the tree uses them.

    A single-DOF joint becomes the edge's ``limit_joint`` record (the same slot
    a SolidWorks limit mate fills, with ``ref`` = the declared child, so the
    axis flips if the tree roots the pair the other way).  A fixed joint welds
    the edge.  A multi-DOF joint cannot be a URDF joint: it is welded too, and
    the build says so rather than dropping it quietly.

    Returns the number of joints applied."""
    names = {c.name for c in comps}
    n = 0
    for dj in declared:
        label = dj.name or f"{dj.parent}--{dj.child}"
        missing = [x for x in (dj.parent, dj.child) if x not in names]
        if missing:
            _report.note("cad", f"declared joint {label!r} names "
                  f"{', '.join(map(repr, missing))}, not in the model; skipped")
            continue
        rec = adjacency.setdefault(frozenset((dj.parent, dj.child)),
                                   {"types": [], "axis": None, "mates": []})
        note = f"declared by {dj.source}" + (
            f" ({dj.source_type})" if dj.source_type else "")
        if is_single_dof(dj.type):
            d = np.asarray(dj.axis_dir, float)
            d = d / np.linalg.norm(d)
            pt = (np.asarray(dj.axis_point, float) if dj.axis_point is not None
                  else next(c for c in comps
                            if c.name == dj.child).world[:3, 3].copy())
            rec.pop("force_fixed", None)
            rec["limit_joint"] = {
                "type": dj.type, "ref": dj.child, "axis": (pt, d),
                "lower": dj.lower, "upper": dj.upper,
                "declared": True, "name": dj.name, "note": note,
                "effort": dj.effort, "velocity": dj.velocity,
                "mimic": _declared_mimic(dj)}
        else:
            rec.pop("limit_joint", None)
            rec["force_fixed"] = True
            if dj.type != "fixed":
                _report.note("corrected", f"declared joint {label!r} is {dj.type}; "
                      "URDF has no such joint, so it is exported FIXED")
            rec["declared_note"] = f"{note}: {dj.type}"
        n += 1
    if n:
        print(f"      declared joints: {n}")
    return n
