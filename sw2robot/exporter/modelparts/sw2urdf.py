"""The SW2URDF add-in: frames, links, inertials and rows read from its data."""

from __future__ import annotations

import numpy as np
from skrobot.coordinates.math import rpy2homogeneous

from ..joint_types import (
    MOVABLE_JOINT_TYPES,
    MULTI_DOF_URDF_JOINT_TYPES,
    RANGE_SW2URDF,
    range_end,
)
from ..jointcfg import SOURCE_VALUES, row_range_origin, turned_range
from ..mate_relation import mate_relation
from ..name_index import below, within
from ..rigid_groups import SW2URDF as SW2URDF_GROUP
from ..rigid_groups import (
    RigidGroup,
    expanded_sw2urdf_group,
    fixed_rows,
    sw2urdf_groups,
)
from ..sw2urdf_import._common import _normalize_axis_direction
from .config_tree import _same_axis
from .records import Component, safe_name
from .tree import resolve_directed


def _excluded(name, link_name, exclude):
    """True if an ``exclude`` entry matches a component's SolidWorks ``name`` OR
    its (sanitised) URDF ``link_name``.  The editor's Delete may send either form
    -- the raw component name (``vial_phi30_all.SLDPRT-2/vial_phi30-1``) or the
    link name (``vial_phi30_all_SLDPRT_2__vial_phi30_1``) -- and the two differ
    by '.'/'/'/'-' vs '_', so matching only the component name silently missed
    links whose Delete fell back to the link name.  ``exclude`` is an
    :class:`~.name_index.ExcludeList`: an entry that is the full name of an
    instance names that instance only (and what lies inside it)."""
    return exclude.names(name, link_name)


def frame_link_component(name, link_name, world):
    """A link with no geometry and no mass: only a coordinate frame.

    Unlike a port it is a link of the tree, so it can be the root or have
    children.

    Parameters
    ----------
    name : str
        Component-name key of the frame.
    link_name : str
        URDF link name.
    world : array_like
        The frame's 4x4 pose in the assembly (16 values or a 4x4 array).

    Returns
    -------
    Component
        A ``frame_only`` component with no part, mass or degrees of freedom.
    """
    return Component(
        name=name, link_name=link_name, part_path=None,
        is_subassembly=False,
        world=np.array(world, float).reshape(4, 4),
        fixed=False, dof=0, frame_only=True)


def _sw2urdf_frame_components(sw2cfg, link_names):
    """Frame-only components for the SW2URDF links that carry no component.

    Parameters
    ----------
    sw2cfg : dict
        The reconstructed SW2URDF mapping; its ``frame_components`` maps each
        frame key to its link name and ``links`` holds each key's origin.
    link_names : dict
        Component-name key -> sanitised link name.

    Returns
    -------
    list of Component
        One frame-only component per component-less link, sorted by key.
    """
    out = []
    for key in sorted(sw2cfg.get("frame_components") or {}):
        rec = sw2cfg["links"][key]
        out.append(frame_link_component(
            key, link_names.get(key) or safe_name(rec["link_name"]),
            rec["origin"]))
    return out


def _sw2urdf_sanitized_link_names(swcfg, graph_components=None,
                                  opened=(), exposed=None):
    """Return component -> sanitised link name for a SW2URDF mapping.

    Parameters
    ----------
    swcfg : dict
        The reconstructed SW2URDF mapping.
    graph_components : sequence of ComponentState, optional
        The top-level components.
    opened : collection of str, optional
        Instances expanded to expose a part an SW2URDF link names
        (:func:`~.representation.held_part_ancestors`): they no longer
        occupy their own link name.
    exposed : mapping of str to str, optional
        Instance path -> link name of each part that expansion exposes and
        no SW2URDF link lists (:func:`~.representation.parts_exposed_by_hold`).

    Returns
    -------
    dict
        Component key -> sanitised link name.

    Raises
    ------
    ValueError
        On any post-sanitisation collision: among the SW2URDF links
        themselves, against the link name of a non-SW2URDF top-level
        component or of an exposed part, or between two sanitised joint
        names.
    """
    used = {}
    out = {}
    for comp_name, rec in sorted(swcfg["links"].items()):
        ln = safe_name(rec["link_name"])
        prev = used.get(ln)
        if prev is not None and prev != comp_name:
            raise ValueError(
                f"sanitised SW2URDF link name collision: {comp_name!r} and "
                f"{prev!r} -> {ln!r}"
            )
        used[ln] = comp_name
        out[comp_name] = ln
    others = [(c.name, getattr(c, "link_name", None) or c.name)
              for c in graph_components or []
              if c.name not in swcfg["links"] and c.name not in opened]
    others += sorted((exposed or {}).items())
    for name, link in others:
        other = safe_name(link)
        if other in used:
            raise ValueError(
                f"SW2URDF link name {other!r} collides with non-SW2URDF "
                f"component {name!r}")
    jused = {}
    for j in swcfg["joints"]:
        jn = safe_name(str(j["name"]))
        if jn in jused and jused[jn] != j["name"]:
            raise ValueError(
                f"sanitised SW2URDF joint name collision: {j['name']!r} and "
                f"{jused[jn]!r} -> {jn!r}")
        jused[jn] = j["name"]
    return out


def _apply_sw2urdf_inertials(comps, swcfg):
    """Give each configured link the ``<inertial>`` the add-in itself computed.

    SW2URDF stores mass, centre of mass and inertia tensor -- taken from the
    CAD geometry and materials, expressed in the link frame -- in the same
    payload that holds the link tree, and writes exactly those numbers into
    the URDF it exports.  Reusing them is the whole point of the
    ``sw2urdf_compat`` migration: a link the add-in configured is usually a
    whole sub-assembly, which sw2robot keeps unexpanded and therefore has no
    SolidWorks-native mass properties for, so its own estimate falls back to a
    convex hull at a default density and can be off by a factor of several.

    Two cases are refused rather than approximated, each named on stdout:
    a link with no inertial block in the payload, and a link that bundles
    extra components -- sw2robot emits those as separate fixed child links
    carrying their own inertials, so copying the add-in's whole-link value
    onto the main component would double-count them.

    Parameters
    ----------
    comps : list of Component
        Components of the model being built; mutated in place.
    swcfg : dict
        Mapping from the payload route, whose link records carry ``inertial``.
    """
    by_name = {c.name: c for c in comps}
    riders = {g.link: g.riders for g in sw2urdf_groups(swcfg)}
    applied = 0
    skipped = []
    for comp_name, rec in sorted(swcfg["links"].items()):
        comp = by_name.get(comp_name)
        if comp is None:
            continue
        label = rec.get("link_name") or comp_name
        inertial = rec.get("inertial")
        if not inertial:
            skipped.append(f"{label} (no inertial in the payload)")
            continue
        members = riders[comp_name]
        if members:
            skipped.append(
                f"{label} (bundles {len(members)} extra component(s) that stay "
                "separate links here -- copying would double-count them)")
            continue
        ixx, ixy, ixz, iyy, iyz, izz = (float(v) for v in inertial["inertia"])
        tensor = np.array([[ixx, ixy, ixz],
                           [ixy, iyy, iyz],
                           [ixz, iyz, izz]], float)
        rpy = np.asarray(inertial.get("rpy") or [0.0, 0.0, 0.0], float)
        if np.any(np.abs(rpy) > 1e-12):
            # A URDF tensor is expressed in the inertial ORIGIN's frame, and
            # the writer always emits rpy="0 0 0", so rotate it into the link
            # frame instead of silently dropping the orientation.
            R = rpy2homogeneous(*rpy)[:3, :3]
            tensor = R @ tensor @ R.T
        comp.inertial_override = {
            "mass": float(inertial["mass"]),
            "com": [float(v) for v in inertial["com"]],
            "inertia": (tensor[0, 0], tensor[0, 1], tensor[0, 2],
                        tensor[1, 1], tensor[1, 2], tensor[2, 2]),
        }
        if comp.hidden_support:
            # a hidden part the add-in made a link: its geometry stays
            # undrawn, as for every hidden part, but it carries the mass the
            # add-in computed for it instead of being a bare frame
            comp.frame_only = False
        applied += 1
    print(f"      SW2URDF config: {applied} link inertial(s) copied from "
          "the payload")
    for msg in skipped:
        print(f"      !!! SW2URDF compat inertial skipped: {msg}")


def _sw2urdf_print_mapping(swcfg, route="name"):
    """Print a compact SW2URDF mapping summary."""
    links = swcfg["links"]
    root = swcfg["root_link"]
    if route == "name":
        print("      SW2URDF config: applied")
    else:
        print(f"      SW2URDF config: applied ({route} route)")
    print(f"        links: {len(links)}, joints: {len(swcfg['joints'])}, "
          f"root: {links[root]['link_name']} ({root})")
    for j in swcfg["joints"]:
        if j.get("axis_direction") is None:
            # a configured FIXED joint needs no axis
            print("        - {}: {} -> {}  ({}, no axis)".format(
                j["name"], j["parent"], j["child"],
                j.get("type", "fixed")))
            continue
        p = np.asarray(j["axis_point"], float)
        d = np.asarray(j["axis_direction"], float)
        print("        - {}: {} -> {}  axis_point=[{:.6g}, {:.6g}, {:.6g}] "
              "axis_dir=[{:.6g}, {:.6g}, {:.6g}]  origin_dist={:.3e}m  "
              "flip={}".format(
                  j["name"], j["parent"], j["child"],
                  float(p[0]), float(p[1]), float(p[2]),
                  float(d[0]), float(d[1]), float(d[2]),
                  float(j["axis_origin_distance"]),
                  "yes" if j.get("flipped") else "no"))


def _sw2urdf_directed_joints(swcfg):
    """SW2URDF mapping -> directed config entries for ``_config_parent_map``."""
    out = []
    for j in swcfg["joints"]:
        child_origin = np.asarray(
            swcfg["links"][j["child"]]["origin"][:3, 3], float)
        # a configured FIXED joint may carry no axis at all
        axis_dir = j.get("axis_direction")
        if axis_dir is not None:
            axis_dir = [float(x) for x in np.asarray(axis_dir, float)]
        out.append({
            "name": safe_name(str(j["name"])),
            "parent": j["parent"],
            "child": j["child"],
            # the payload route carries the full joint spec; the name and
            # geometric routes only ever produce bare revolute entries
            "type": j.get("type", "revolute"),
            # the add-in's own range is a source of the joint, as a limit
            # mate is: an end a joints.yaml row leaves out is the add-in's,
            # one it restates keeps this origin
            # (config_tree._row_range, jointcfg.row_range_origin)
            "known_ranges": [{"lower": j.get("lower"),
                              "upper": j.get("upper"),
                              "origin": range_end(RANGE_SW2URDF),
                              "source": "SW2URDF config"}],
            "axis_point": [float(x) for x in child_origin],
            "axis_dir": axis_dir,
            # what the add-in states; a joints.yaml row over it decides
            # (jointcfg.over_source)
            "source": {k: j.get(k) for k in SOURCE_VALUES},
            "dynamics": j.get("dynamics"),
            "safety": j.get("safety"),
            "calibration": j.get("calibration"),
            "restated": _normalised_restatement(j, axis_dir),
        })
    # SW2URDF links may bundle several loose components; the main one carries
    # the joint tree and the rest ride along as rigid FIXED children.
    for group in sorted(sw2urdf_groups(swcfg), key=lambda g: g.link):
        out.extend(fixed_rows(group))
    return out


def _normalised_restatement(joint, axis_dir):
    """What a build that normalised the sign of SW2URDF ``joint`` wrote.

    Outside ``sw2urdf_compat`` the build gives a SW2URDF axis the canonical
    sign (largest component positive, ``_normalize_axis_direction``) and
    turns the range with it; the joints.yaml template it writes restates
    those values.  Under ``sw2urdf_compat`` the joint keeps the authored
    sign, so such a row would turn it back although nobody asked for it.

    Returns
    -------
    dict or None
        ``{"axis_dir": the canonical sign, "range": the range turned}``,
        None when the joint's sign is already the canonical one (nothing a
        build wrote can then differ from it).
    """
    if axis_dir is None:
        return None
    canonical, turned = _normalize_axis_direction(axis_dir)
    if not turned:
        return None
    return {"axis_dir": [float(x) for x in canonical],
            "range": turned_range({"lower": joint.get("lower"),
                                   "upper": joint.get("upper")},
                                  ("lower", "upper"))}


def _restated_keys(row, entry):
    """The keys of joints.yaml ``row`` that only restate what a build
    normalising the sign of SW2URDF ``entry`` wrote
    (:func:`_normalised_restatement`), not a choice of the row's own.

    An ``axis_dir`` on the entry's line with the canonical sign, and a
    range whose ends are both that build's turned range (compared as
    :func:`~..jointcfg.row_range_origin` compares them; a row with
    ``flip_axis`` states its range in the flipped sense, so it is its own).
    A person turns a joint with ``flip_axis: true`` (the editor's flip),
    which this never takes away.
    """
    restated = entry.get("restated")
    if not restated:
        return ()
    keys = []
    row_dir = row.get("axis_dir")
    if row_dir is not None and _same_axis(
            (None, row_dir), (None, restated["axis_dir"]), entry["type"]):
        keys.append("axis_dir")
    if not row.get("flip_axis"):
        lo, up = row.get("lower"), row.get("upper")
        origin = row_range_origin(lo, up, [dict(
            restated["range"], origin=range_end(RANGE_SW2URDF))])
        if lo is not None and up is not None and all(
                origin[end]["source"] == RANGE_SW2URDF
                for end in ("lower", "upper")):
            keys.extend(("lower", "upper"))
    return tuple(keys)


def _sw2urdf_rebind_expanded(comps, directed, adjacency, sw2cfg=None,
                             rows=(), problems=None):
    """Move SW2URDF joints off components this build expanded.

    A SW2URDF link names a top-level component.  When that component is a
    sub-assembly the build expanded, the name is gone from ``comps`` and the
    joint would be dropped, leaving every joint fixed.  Bind each such end the
    way a joints.yaml row naming an expanded sub-assembly binds: to the part
    whose mate carries the joint to the other end (``resolve_directed``).

    Parameters
    ----------
    comps : list of Component
        The model's components after expansion.
    directed : list of dict
        ``_sw2urdf_directed_joints`` entries.
    adjacency : dict
        ``frozenset((a, b)) -> mate edge record``.
    sw2cfg : dict, optional
        The SW2URDF mapping, to find the joints.yaml ``rows`` restating an
        entry (:func:`_sw2urdf_claim_rows`).
    rows : list of dict
        The config's ``joints:`` rows.  A SW2URDF joint with no axis of its
        own binds to a part whose mate carries one; when no part's does, the
        ``axis_dir`` of the row restating it is the joint's axis (the build
        that kept the link whole wrote it there), so a part mated to the
        other end is enough, as for any row that states its axis.
    problems : list, optional
        As for :func:`resolve_directed`.

    Returns
    -------
    directed : list of dict
        The entries, each end renamed to the part it binds to.  An entry
        whose end binds to nothing is dropped with the resolver's warning.
    bound : dict
        ``{expanded component: part}``, the part that carries the SW2URDF
        link, preferring the part that receives the link's own joint.
    """
    names = {c.name for c in comps}
    out, as_child, as_parent = [], {}, {}
    for d in directed:
        if d["parent"] in names and d["child"] in names:
            out.append(d)
            continue
        found = []
        hit = resolve_directed(comps, [d], adjacency, problems=found)
        stated = _restating_row(sw2cfg, rows, d) if found else None
        if stated is not None and stated.get("axis_dir") is not None:
            hit = resolve_directed(comps,
                                   [dict(d, axis_dir=stated["axis_dir"])],
                                   adjacency, problems=problems)
        elif found:
            if problems is None:
                raise found[0]
            problems.extend(found)
        if not hit:
            continue
        new = dict(d, parent=hit[0]["parent"], child=hit[0]["child"])
        if d["child"] not in names:
            as_child.setdefault(d["child"], new["child"])
        if d["parent"] not in names:
            as_parent.setdefault(d["parent"], new["parent"])
        out.append(new)
    return out, {**as_parent, **as_child}


def _sw2urdf_rigid_members(comps, sw2cfg, sw2_directed, bound):
    """Fixed rows holding each expanded SW2URDF link together.

    A SW2URDF link is rigid: every component listed under it -- a whole
    sub-assembly included -- moves as one.  Expanded, that sub-assembly's
    parts would otherwise be placed by their mates one by one, and a part
    mated across a joint (a motor seated on the next link's bearing, a plate
    bolted to the motor that turns it) lands on the wrong side of it.

    Parameters
    ----------
    comps : list of Component
        The model's components.
    sw2cfg : dict
        The SW2URDF mapping.
    sw2_directed : list of dict
        Its directed rows after :func:`_sw2urdf_rebind_expanded`.
    bound : dict
        Expanded component -> the part its joint rows were bound to.

    Returns
    -------
    list of dict
        One fixed row per member part, from the part the link's joint
        enters (the root link: the part its children hang from).
    """
    order = [c.name for c in comps]
    names = set(order)
    children = {d["child"] for d in sw2_directed}
    rows = []
    for comp in sorted(sw2cfg["links"]):
        if comp in names or comp not in bound:
            continue
        rows.extend(fixed_rows(expanded_sw2urdf_group(
            comp, bound[comp], order, exclude=children)))
    return rows


def _sw2urdf_joint_end_instances(tree, rows, payload):
    """Sub-assembly instances a user joint config names as joint ends.

    A joints.yaml row naming an instance (by instance path or link name)
    was written against a build that kept it whole.  An SW2URDF link naming
    a part inside it binds to the whole instance instead of expanding it
    (``keep_whole`` of :func:`reconstruct_sw2urdf_config_from_payload`).

    Parameters
    ----------
    tree : InstanceTree
        The graph's instance tree.
    rows : list of dict or None
        The config's ``joints:`` rows.
    payload : dict
        The parsed SW2URDF payload: a row end naming one of its links names
        that link, not an instance.

    Returns
    -------
    list of str
        Paths of visible instances with a sub-graph that a row names, sorted.
    """
    ends = {str(row.get(key)) for row in rows or ()
            for key in ("parent", "child") if row.get(key)}
    records = [payload.get("root"), *(payload.get("links") or [])]
    ends -= {str(rec.get("link_name") or "").strip() for rec in records
             if isinstance(rec, dict)}
    return sorted(node.path for node in tree
                  if node.subgraph is not None and not node.effective_hidden
                  and (node.path in ends or node.link_name in ends))


def _sw2urdf_holders(swcfg):
    """Each component an SW2URDF link lists -> that link's main component.

    Parameters
    ----------
    swcfg : dict
        The SW2URDF mapping.

    Returns
    -------
    dict
        Main and extra components alike, keyed by instance path.
    """
    return {member: group.link for group in sw2urdf_groups(swcfg)
            for member in group.members}


def _sw2urdf_rigid_roots(swcfg):
    """Each SW2URDF link -> the topmost link it reaches over fixed joints.

    Links with one root move as one body.

    Parameters
    ----------
    swcfg : dict
        The SW2URDF mapping: ``joints`` with ``parent`` / ``child`` main
        components and ``type``.

    Returns
    -------
    dict
        Main component -> main component of its rigid root.
    """
    fixed_parent = {j["child"]: j["parent"] for j in swcfg["joints"]
                    if j.get("type") == "fixed"}
    out = {}
    for main in swcfg["links"]:
        root, seen = main, {main}
        while root in fixed_parent and fixed_parent[root] not in seen:
            root = fixed_parent[root]
            seen.add(root)
        out[main] = root
    return out


def _sw2urdf_one_body(swcfg, links):
    """The first of ``links`` in mapping order, when they move as one.

    Parameters
    ----------
    swcfg : dict
        The SW2URDF mapping.
    links : iterable of str
        Main components of SW2URDF links.

    Returns
    -------
    str or None
        None when ``links`` is empty or its links move apart.
    """
    roots = _sw2urdf_rigid_roots(swcfg)
    order = {main: i for i, main in enumerate(swcfg["links"])}
    links = sorted(set(links), key=order.get)
    if links and len({roots[link] for link in links}) == 1:
        return links[0]
    return None


def _sw2urdf_exposed_carriers(swcfg, exposed):
    """The SW2URDF link each part exposed next to a nested link rides.

    Expanding a sub-assembly to expose a part an SW2URDF link names also
    exposes that part's siblings no link lists (see
    :func:`~.representation.parts_exposed_by_hold`).  Kept whole, the
    sub-assembly rode the link that held it; exposed, each sibling rides the
    link holding the rest of its sub-assembly, as the parts of a link's
    expanded sub-assembly ride it (:func:`_sw2urdf_rigid_members`).

    The rest of an exposed part's sub-assembly is every instance an SW2URDF
    link lists (a main or an extra component) below the part's parent
    instance.  When the links listing them all move as one -- each joined to
    the others by fixed joints of the mapping -- the part rides the first of
    them in mapping order.  When they move apart there is no one link the
    sub-assembly rides: :func:`_sw2urdf_rigid_mate_riders` may still place
    the part by its own mates.

    Parameters
    ----------
    swcfg : dict
        The SW2URDF mapping: ``links`` keyed by main component, ``joints``
        with ``parent`` / ``child`` main components and ``type``.
    exposed : sequence of InstanceNode
        The exposed parts, each a child of an expanded instance.

    Returns
    -------
    riders : dict
        Exposed part path -> main component of the link it rides.
    unplaced : list of str
        Exposed part paths the links of their sub-assembly cannot place.
    """
    holder = _sw2urdf_holders(swcfg)
    riders, unplaced = {}, []
    for node in exposed:
        scope = node.parent.path
        link = _sw2urdf_one_body(swcfg, (
            main for member, main in holder.items() if below(member, scope)))
        if link is not None:
            riders[node.path] = link
        else:
            unplaced.append(node.path)
    return riders, unplaced


def _sw2urdf_rigid_mate_riders(swcfg, unplaced, riders, comps, adjacency):
    """Place exposed parts by the siblings they are rigidly mated to.

    An exposed part in a sub-assembly that SW2URDF links moving apart share
    (the ``unplaced`` of :func:`_sw2urdf_exposed_carriers`) rides the link of
    the siblings it is rigidly mated to -- a fixed mate set, a welded
    fastener or a ``force_fixed:`` pair -- when those links move as one.
    Only mates to instances of the same sub-assembly count, so no parent is
    taken from outside it; a part placed this way counts as its link's for
    the parts mated to it in turn.

    Parameters
    ----------
    swcfg : dict
        The SW2URDF mapping.
    unplaced : sequence of str
        Exposed part paths no link of their sub-assembly placed.
    riders : dict
        Exposed part path -> main component of the link it rides, already.
    comps : list of Component
        The model's components.
    adjacency : dict
        ``frozenset((a, b)) -> mate edge record``.

    Returns
    -------
    dict
        Exposed part path -> main component of the link it rides, for the
        parts of ``unplaced`` placed here.
    """
    holder = {**_sw2urdf_holders(swcfg), **riders}
    names = {c.name for c in comps}
    placed = {}
    todo = [path for path in unplaced if path in names]
    progress = True
    while todo and progress:
        progress = False
        for path in list(todo):
            scope = path.rsplit("/", 1)[0]
            links = []
            for key, rec in adjacency.items():
                if path not in key or len(key) != 2:
                    continue
                other = next(n for n in key if n != path)
                if not below(other, scope):
                    continue
                if not (rec.get("fastener") or rec.get("force_fixed")
                        or mate_relation(rec).jtype == "fixed"):
                    continue
                links.extend(main for member, main in holder.items()
                             if within(other, member))
            link = _sw2urdf_one_body(swcfg, links)
            if link is None:
                continue
            placed[path] = holder[path] = link
            todo.remove(path)
            progress = True
    return placed


def _sw2urdf_frame_carriers(swcfg, bound, comps, joints, opened):
    """Where CAD frames drawn in parts of expanded instances hang.

    While an instance an SW2URDF link reaches into was kept whole, every
    frame drawn in its parts hung off the first link (in mapping order)
    naming a part of it.  Expanded for the nested links, a part has a link
    of its own -- a nested link, a listed member, a rider, a welded
    fastener -- and its frames would be named after that.  A part whose
    link reaches an SW2URDF link over fixed joints hangs its frames off the
    first link, in mapping order, of that link's rigid body that names a
    part of the same top-level instance, so they keep their names.

    Parameters
    ----------
    swcfg : dict
        The SW2URDF mapping.
    bound : dict
        Expanded SW2URDF component -> the part its joint rows were bound to.
    comps : list of Component
        The model's components, their link names applied.
    joints : list of Joint
        The built joints.
    opened : collection of str
        Instances expanded to expose a part an SW2URDF link names
        (:func:`~.representation.held_part_ancestors`).

    Returns
    -------
    dict
        Component -> the component whose link its frames hang off; only
        components below ``opened`` that hang elsewhere than their own link.
    """
    link_of = {c.name: c.link_name for c in comps}
    main_of_link = {link_of[bound.get(main, main)]: main
                    for main in swcfg["links"]
                    if bound.get(main, main) in link_of}
    fixed_parent = {j.child: j.parent for j in joints if j.jtype == "fixed"}
    members = {}
    for member, main in _sw2urdf_holders(swcfg).items():
        members.setdefault(main, []).append(member)
    roots = _sw2urdf_rigid_roots(swcfg)
    out = {}
    for c in comps:
        if not any(below(c.name, path) for path in opened):
            continue
        link, seen = c.link_name, {c.link_name}
        while link not in main_of_link and fixed_parent.get(link) not in (
                None, *seen):
            link = fixed_parent[link]
            seen.add(link)
        if link not in main_of_link:
            continue
        main = main_of_link[link]
        top = c.name.split("/", 1)[0]
        first = next((m for m in swcfg["links"] if roots[m] == roots[main]
                      and any(within(x, top) for x in members.get(m, ()))),
                     main)
        carrier = bound.get(first, first)
        if carrier != c.name and carrier in link_of:
            out[c.name] = carrier
    return out


def _sw2urdf_exposed_rows(comps, riders, bound, adjacency):
    """Fixed rows holding each exposed part to the link it rides.

    Parameters
    ----------
    comps : list of Component
        The model's components.
    riders : dict
        Exposed part path -> main component of the SW2URDF link it rides
        (:func:`_sw2urdf_exposed_carriers`).
    bound : dict
        Expanded SW2URDF component -> the part its joint rows were bound to.
    adjacency : dict
        ``frozenset((a, b)) -> mate edge record``.

    Returns
    -------
    list of dict
        One fixed row per exposed part, from the part that carries its link.
        An exposed part the build expanded binds as a joint row naming it
        would (:func:`_sw2urdf_rebind_expanded`); one that binds to nothing
        is dropped with the resolver's warning.
    """
    rows = []
    for path, main in riders.items():
        carrier = bound.get(main, main)
        rows.extend(fixed_rows(RigidGroup(
            link=main, carrier=carrier, members=(carrier, path),
            kind=SW2URDF_GROUP, folded=False)))
    rows, _bound = _sw2urdf_rebind_expanded(comps, rows, adjacency)
    return rows


def _alias_pairs(sw2cfg, parent, child):
    """Every ``(parent, child)`` spelling of a SW2URDF joint's ends a
    joints.yaml row may use: each end by component or by its SW2URDF link
    name."""
    def aliases(comp):
        rec = sw2cfg["links"].get(comp) or {}
        return (str(comp), str(rec.get("link_name") or comp))

    return [(p, c) for p in aliases(parent) for c in aliases(child)]


def _restating_row(sw2cfg, rows, entry):
    """The joints.yaml row restating SW2URDF ``entry`` (a named joint, ends
    named by component), or None; the rule of :func:`_sw2urdf_claim_rows`."""
    if sw2cfg is None or not entry.get("name"):
        return None
    pairs = set(_alias_pairs(sw2cfg, entry["parent"], entry["child"]))
    return next((r for r in rows
                 if (str(r.get("parent")), str(r.get("child"))) in pairs),
                None)


def _sw2urdf_claim_rows(sw2cfg, sw2_raw, sw2_directed, rows, row_index=None):
    """Split joints.yaml rows into those restating a SW2URDF joint and the rest.

    Parameters
    ----------
    sw2cfg : dict
        The SW2URDF mapping (its ``links`` carry each link's name).
    sw2_raw : list of dict
        The SW2URDF directed rows, ends named by component.
    sw2_directed : list of dict
        The same rows after :func:`_sw2urdf_rebind_expanded`.
    rows : list of dict
        The config's ``joints:`` rows.
    row_index : dict, optional
        ``{id(row): position in the config's joints: list}``, as for
        :func:`resolve_directed`: each claimed row is tagged with its
        position (``"row"``), so the joint it makes is traced back to it
        like any other row's.

    Returns
    -------
    claimed : list of dict
        Rows naming both ends of a SW2URDF joint -- by component or by the
        SW2URDF link name -- with the ends that joint was bound to and the
        row's position.
    rest : list of dict
        Every other row, unchanged.
    """
    # named joints only: the unnamed rows tie a link's extra components on
    by_name = {d["name"]: d for d in sw2_directed if d.get("name")}
    bound = {(r["parent"], r["child"]): by_name[r["name"]]
             for r in sw2_raw if r.get("name") in by_name}
    keys = {}
    for (parent, child), new in bound.items():
        for pair in _alias_pairs(sw2cfg, parent, child):
            keys.setdefault(pair, new)
    claimed, rest = [], []
    for row in rows:
        new = keys.get((str(row.get("parent")), str(row.get("child"))))
        if new is None:
            rest.append(row)
        else:
            claimed.append(dict(row, parent=new["parent"],
                                child=new["child"],
                                row=(row_index or {}).get(id(row))))
    return claimed, rest


def _joint_type_summary(joints):
    """``"2 revolute, 0 prismatic, 5 fixed"`` for the build log.

    Continuous joints get their own count, shown when there are any: counted
    with the fixed ones they made a robot of wheels or endless servos read
    as if nothing moved.
    """
    count = {t: sum(1 for j in joints if j.jtype == t)
             for t in MOVABLE_JOINT_TYPES}
    parts = [f"{count['revolute']} revolute"]
    if count["continuous"]:
        parts.append(f"{count['continuous']} continuous")
    parts.append(f"{count['prismatic']} prismatic")
    parts.extend(f"{count[t]} {t}" for t in MULTI_DOF_URDF_JOINT_TYPES if count[t])
    parts.append(f"{len(joints) - sum(count.values())} fixed")
    return ", ".join(parts)


def _sw2urdf_merge_directed(sw2_directed, user_directed):
    """Merge user ``joints:`` entries onto the SW2URDF directed tree.

    The generated joints.yaml snapshots the applied tree, so a user entry
    repeating a configured joint (same child, parent and type) contributes
    only its explicit overrides; an entry that RE-WIRES a configured child
    replaces that joint.  Returns ``(directed, replaced_names)``.

    A value of the entry that only restates what a build normalising the
    SW2URDF sign wrote (:func:`_restated_keys`) is not an override: the
    joint keeps the sign and range of the mode in effect, also when the
    entry changes only the joint's type and so replaces it.  The joints are
    named once in the log.
    """
    by_child = {d["child"]: dict(d) for d in sw2_directed}
    extra, replaced, restating = [], [], []
    for u in user_directed:
        s = by_child.get(u["child"])
        if s is None:
            extra.append(u)
            continue
        same_pair = u["parent"] == s["parent"]
        skip = _restated_keys(u, s) if same_pair else ()
        if skip:
            restating.append(f"{s['name']} ({', '.join(skip)})")
        if same_pair and u.get("type") == s.get("type"):
            for k, v in u.items():
                if k in ("parent", "child", "type", *skip) or v is None:
                    continue
                s[k] = v
        else:
            replaced.append(s["name"])
            # a restated range is left to the add-in's, as above
            by_child[u["child"]] = dict(
                {k: v for k, v in u.items() if k not in skip},
                **{k: s[k] for k in skip if k in s},
                **({"known_ranges": s["known_ranges"]}
                   if "lower" in skip else {}))
    if restating:
        # an older template and a hand-typed value look the same here; the
        # log names each joint so a turn someone typed is not lost unseen
        print("      SW2URDF config: the add-in's sign kept over the "
              "normalised one joints.yaml restates: "
              + ", ".join(restating)
              + " (to turn a joint, set flip_axis: true on its row)")
    ordered = [by_child[d["child"]] for d in sw2_directed]
    return ordered + extra, replaced
