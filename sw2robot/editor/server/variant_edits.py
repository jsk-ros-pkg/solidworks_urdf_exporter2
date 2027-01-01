"""Apply one edit of a variant to its entry in joints.yaml."""
import contextlib
import copy
import math
import os

from sw2robot.exporter import sectioncfg
from sw2robot.exporter.namecfg import names_section

from .variants import (
    _KIND_OF_FRAME_SOURCE,
    _save_variant_yaml,
    _variant_preview,
)
from .yamldoc import (
    _yaml_config,
)


# ---- variant edits: each validates against the current plan, then changes
# the parsed settings; the handler saves them all at once
def _choice_link(row):
    link = str(row.get("link") or row.get("edge") or row.get("name")
               or "").strip()
    if not link:
        raise ValueError("link required")
    return link


def _edit_link(spec, link):
    from sw2robot.exporter.variant import JointSpec, LinkSpec

    ls = spec.links.setdefault(link, LinkSpec())
    if ls.joint is None:
        ls.joint = JointSpec()
    return ls


def _tidy_spec(spec):
    """Drop empty per-link settings."""
    for link in list(spec.links):
        ls = spec.links[link]
        if ls.joint is not None and not any(
                v is not None for v in vars(ls.joint).values()):
            ls.joint = None
        if not (ls.parent or ls.origin or ls.joint):
            del spec.links[link]


def _apply_mode(spec, preview, row):
    """Set a sub-assembly's mode (the settings it strands are dropped by
    :func:`_drop_stranded_settings`)."""
    from sw2robot.exporter.variant import MODES

    name = str(row.get("name") or "").strip()
    mode = str(row.get("mode") or "").strip()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}")
    if name not in {r["name"] for r in preview["plan"].rows}:
        raise ValueError(f"no CAD sub-assembly '{name}'")
    spec.subassemblies[name] = mode


def _drop_stranded_settings(spec, preview):
    """Drop the settings an edit strands, so the variant still builds.

    An edit to one link or sub-assembly can change what another link's
    settings refer to.  A mode change removes links (a module expanded
    loses its collapsed link, a module collapsed its member links); it, or
    a new driver joint, can change a surviving link's boundary joint, make
    its origin link no member of it, or make it the variant's root.  Left
    in place, those settings name what the variant no longer has, and it
    stops building.  Only settings this edit did not set itself are
    dropped: the user's own choice is kept and reported.

    Parameters
    ----------
    spec : VariantSpec
        The variant after the edit; changed in place.
    preview : dict
        :func:`_variant_preview` of the variant before the edit.
    """
    from sw2robot.exporter.variant import LinkSpec, plan_variant

    before = preview["plan"]
    old_links = preview["spec"].links
    after = plan_variant(preview["expanded"], preview["graph"], spec,
                         preview["config"])

    def codes(plan, link):
        return {i["code"] for i in plan.issues if i.get("link") == link}

    # a link whose parts the normal robot excludes is not removed by the
    # edit: its settings wait for the parts to come back
    removed = before.links_without_exclude - after.links_without_exclude
    for link in removed:
        spec.links.pop(link, None)
    for link, ls in spec.links.items():
        old = old_links.get(link, LinkSpec())
        if ls.parent in removed and ls.parent == old.parent:
            ls.parent = None
        new_codes = codes(after, link) - codes(before, link)
        if ls.joint is not None and ls.joint == old.joint and (
                before.boundary.get(link) != after.boundary.get(link)
                or "root_link_joint" in new_codes):
            ls.joint = None
        if (ls.parent is not None and ls.parent == old.parent
                and "root_link_joint" in new_codes):
            ls.parent = None
        if (ls.origin is not None and ls.origin == old.origin
                and "invalid_origin_link" in new_codes):
            ls.origin = None


def _drop_root_variant_settings(doc, graph):
    """Drop the parent and joint settings of each build variant's root link
    from ``doc`` (a JointsDoc, edited in place), after a re-root
    (``/api/set_base``).

    A link that becomes a variant's root has no parent and no boundary joint,
    so such settings fail the variant (``root_link_joint``), and the panel
    offers no row to clear them.  A variant that does not plan is left as it
    is: its own errors already say why.

    Returns
    -------
    list of str
        The ``<variant>: <link>`` entries dropped.
    """
    from sw2robot.exporter.variant import VariantError, variant_names

    dropped = []
    for name in variant_names(_yaml_config(doc.text)):
        try:
            preview = _variant_preview(graph, doc.text, name)
        except VariantError:
            continue
        root = preview["plan"].base_link
        ls = preview["spec"].links.get(root)
        if ls is None or (ls.parent is None and ls.joint is None):
            continue
        spec = copy.deepcopy(preview["spec"])
        spec.links[root].parent = None
        spec.links[root].joint = None
        _tidy_spec(spec)
        _save_variant_yaml(doc, name, spec, graph, preview["known_links"])
        dropped.append(f"{name}: {root}")
    return dropped


def _frame_models(graph, before, after, meshes_dir=None):
    """The normal robot's model of the joint config ``before`` and
    ``after`` an edit, built quietly: what :func:`_move_link_frame_settings`
    and :func:`~.commit.follow_edit` compare."""
    import io

    from sw2robot.exporter.model import build_model

    with contextlib.redirect_stdout(io.StringIO()):  # model log
        return (build_model(graph, config=before, meshes_dir=meshes_dir),
                build_model(graph, config=after, meshes_dir=meshes_dir))


def _move_link_frame_settings(doc, graph, before, meshes_dir=None,
                              models=None):
    """Re-express the poses joints.yaml gives in a link's frame after a
    re-root (``/api/set_base``) moved that frame: each ``collision:``
    primitive, each ``ports:`` entry, each ``gazebo_sensors:`` pose and
    each ``inertial:`` centre of mass and inertia.

    A link's frame sits at the joint above it, so the links between the new
    root and the old one get new frames while their parts stay where they
    are.  A pose kept as written would then sit somewhere else on the part.
    Each one is turned into the new frame, as a build variant does when it
    moves a link frame (:func:`sw2robot.exporter.variant.variant_model`).
    An entry whose key, ``parent:`` or ``link:`` would name another link
    after the re-root (the root's ``base_link`` name moves to the new root)
    is pointed at its link's key.

    Parameters
    ----------
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml after the re-root; edited in place.
    graph : sw2robot.exporter.state.GraphState
    before : dict
        The joint config before the re-root.
    meshes_dir : str, optional
        The package's meshes, as the build is given them (a mirrored limb
        and a copy mated through another feature depend on them).
    models : callable, optional
        Returns ``(model before, model after)``; :func:`_frame_models` of
        ``before`` and ``doc`` by default.  Called only when ``doc`` holds
        a pose to move.

    Returns
    -------
    list of str
        What was moved: ``collision <key>`` / ``port <i>`` /
        ``sensor <name>`` / ``inertial <key>``.
    """
    import io

    import numpy as np

    from sw2robot.exporter import collision as C
    from sw2robot.exporter.geometry import matrix_to_xyz_rpy
    from sw2robot.exporter.jointsdoc import Flow, format_number
    from sw2robot.exporter.linkref import model_index
    from sw2robot.exporter.model import resolve_ports
    from sw2robot.exporter.ros_sensors import move_gz_sensor
    from sw2robot.exporter.variant import _pose_matrix, link_frames

    after = doc.data or {}
    if not any(after.get(k) for k in (C.COLLISION_KEY, "ports",
                                      "gazebo_sensors", "inertial")):
        return []
    mb, ma = (models() if models is not None
              else _frame_models(graph, before, after, meshes_dir))
    fb, fa = link_frames(mb), link_frames(ma)
    ib = model_index(mb, names_section(before, "link_names"))
    ia = model_index(ma, names_section(after, "link_names"))

    def moved(link):
        """New frame from old for ``link``, None where it did not move."""
        if link not in fb or link not in fa:
            return None
        T = np.linalg.inv(fa[link]) @ fb[link]
        return None if np.allclose(T, np.eye(4), atol=1e-12) else T

    out = []
    raw = after.get(C.COLLISION_KEY)
    if isinstance(raw, dict):
        entries, changed = {}, False
        for key, entry in raw.items():
            link = ib.match(str(key)).key
            if link not in fb:
                entries[key] = entry
                continue
            new_key = key if ia.match(str(key)).key == link else link
            T = moved(link)
            if T is not None:
                entry = C.parse_link_collision(
                    entry, f"{C.COLLISION_KEY}.{key}").moved(T).to_config()
            if T is not None or new_key != key:
                changed = True
                out.append(f"collision {key}")
            entries[new_key] = entry
        if changed:
            doc.set_section(C.COLLISION_KEY, entries)

    def fmt(v):
        return Flow([format_number(float(x), ".6g") for x in v])

    for i, port in enumerate(after.get("ports") or []):
        if not isinstance(port, dict):
            continue
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                was = resolve_ports(mb.components, [port], index=ib)
        except ValueError:
            # its link is no link of the robot before the edit (its part
            # was excluded): the pose is in no frame that moved, and the
            # build of after reports the port if it is still wrong
            continue
        if not was or was[0].parent_link not in fa:
            # no frame before, or its part is excluded now: the entry
            # stays as written, for when the part comes back
            continue
        link = was[0].parent_link
        with contextlib.redirect_stdout(io.StringIO()):
            now = resolve_ports(ma.components, [port], index=ia)
        T = moved(link)
        if T is not None:
            xyz, rpy = matrix_to_xyz_rpy(
                T @ _pose_matrix(was[0].xyz, was[0].rpy))
            doc.set_value(("ports", i, "xyz"), fmt(xyz))
            doc.set_value(("ports", i, "rpy"), fmt(rpy))
        if not now or now[0].parent_link != link:
            ref = "parent" if "parent" in port else "link"
            doc.set_value(("ports", i, ref), link)
        if T is not None or not now or now[0].parent_link != link:
            out.append(f"port {i}")

    sensors = after.get("gazebo_sensors")
    for i, entry in enumerate(sensors if isinstance(sensors, list) else []):
        if not isinstance(entry, dict) or entry.get("link") is None:
            continue
        # a sensor on a port's frame link rides that port, handled above
        ref = str(entry["link"])
        link = ib.match(ref).key
        if link not in fb:
            continue
        T = moved(link)
        if T is not None:
            doc.set_value(("gazebo_sensors", i, "pose"),
                          fmt(move_gz_sensor(entry, ref, T)["pose"]))
        repoint = ia.match(ref).key != link
        if repoint:
            doc.set_value(("gazebo_sensors", i, "link"), link)
        if T is not None or repoint:
            out.append(f"sensor {entry.get('name', i)}")

    raw = sectioncfg.link_map(after, sectioncfg.INERTIAL)
    if raw:
        from sw2robot.exporter.mass_model import (
            INERTIA_FIELDS,
            link_inertial,
        )
        comp_of = {c.link_name: c for c in mb.components}
        pkg_dir = os.path.dirname(meshes_dir) if meshes_dir else None
        entries, changed = {}, False
        for key, entry in raw.items():
            link = ib.match(str(key)).key
            if link not in fb or not isinstance(entry, dict):
                entries[key] = entry
                continue
            new_key = key if ia.match(str(key)).key == link else link
            T = moved(link)
            if T is not None and ("com" in entry or any(
                    k in entry for k in INERTIA_FIELDS)):
                # the values the entry gives, the rest as built
                with contextlib.redirect_stdout(io.StringIO()):
                    info = link_inertial(comp_of[link], pkg_dir,
                                         before.get("density"))
                entry = dict(entry)
                if "com" in entry:
                    entry["com"] = fmt((T @ np.append(info["com"], 1.0))[:3])
                R = T[:3, :3]
                if any(k in entry for k in INERTIA_FIELDS) and not np.allclose(
                        R, np.eye(3), atol=1e-12):
                    # a turned frame mixes the entries: write all six
                    ixx, ixy, ixz, iyy, iyz, izz = info["inertia"]
                    tensor = R @ np.array([[ixx, ixy, ixz], [ixy, iyy, iyz],
                                           [ixz, iyz, izz]]) @ R.T
                    for k, (r, c) in zip(INERTIA_FIELDS,
                                         ((0, 0), (0, 1), (0, 2), (1, 1),
                                          (1, 2), (2, 2))):
                        entry[k] = format_number(float(tensor[r, c]), ".6g")
            if entry is not raw[key] or new_key != key:
                changed = True
                out.append(f"inertial {key}")
            entries[new_key] = entry
        if changed:
            doc.set_section("inertial", entries)
    return out


def _apply_parent(spec, preview, row):
    link = _choice_link(row)
    parent = str(row.get("parent") or "").strip()
    if parent == "auto":
        parent = ""
    choices = {c["link_name"]: c for c in preview["payload"]["parent_choices"]}
    if parent and parent not in {
            p["link"] for p in choices.get(link, {}).get("parents", [])}:
        raise ValueError(f"'{parent}' is not a parent candidate for {link}")
    _edit_link(spec, link).parent = parent or None


def _apply_frame(spec, preview, row):
    link = _choice_link(row)
    source = str(row.get("source") or "origin_link").strip()
    frame_name = str(row.get("frame_name") or row.get("origin_link")
                     or "").strip()
    if frame_name == "auto":
        frame_name = ""
    kind = _KIND_OF_FRAME_SOURCE.get(source)
    if kind is None:
        raise ValueError("unknown sub-assembly frame source")
    choice = {c["link_name"]: c
              for c in preview["payload"]["frame_choices"]}.get(link)
    if choice is None:
        raise ValueError(f"'{link}' has no coordinate-frame choice")
    allowed = {"origin_link": choice["origin_links"],
               "subassembly_coordinate_system":
                   choice["subassembly_coordinate_systems"],
               "top_level_coordinate_system":
                   choice["top_level_coordinate_systems"]}[source]
    if kind != "link" and not frame_name:
        raise ValueError("coordinate system name required")
    if frame_name and frame_name not in allowed:
        raise ValueError(f"'{frame_name}' is not a {source} candidate "
                         f"for {link}")
    _edit_link(spec, link).origin = (kind, frame_name) if frame_name else None


def _apply_driver(spec, preview, row):
    link = _choice_link(row)
    source = str(row.get("source_joint") or "").strip()
    if source == "auto":
        source = ""
    choice = {c["edge"]: c for c in
              preview["payload"]["driver_joint_choices"]}.get(link)
    if source and (choice is None or source not in {
            c["source_joint"] for c in choice["candidates"]
            if c["role"] != "stale"}):
        raise ValueError(f"'{source}' is not a boundary joint candidate "
                         f"for {link}")
    _edit_link(spec, link).joint.source = source or None


def _apply_axis(spec, preview, row):
    link = _choice_link(row)
    source = str(row.get("source") or "normal_joint").strip()
    axis_name = str(row.get("axis_name") or "").strip()
    choice = {c["edge"]: c for c in
              preview["payload"]["joint_axis_choices"]}.get(link)
    if choice is None:
        raise ValueError(f"'{link}' has no joint-axis choice")
    if source == "normal_joint":
        _edit_link(spec, link).joint.axis_reference = None
        return
    if source != "top_level_reference_axis":
        raise ValueError("unknown joint axis source")
    if not axis_name:
        raise ValueError("reference axis name required")
    if axis_name not in choice["top_level_reference_axes"]:
        raise ValueError(f"'{axis_name}' is not a top-level reference axis "
                         f"candidate for {link}")
    joint = _edit_link(spec, link).joint
    joint.axis_reference = axis_name
    joint.axis = None       # the reference axis replaces a written one


def _apply_type(spec, preview, row):
    from sw2robot.exporter.jointcfg import (
        limit_problem,
        stated_limit_problem,
    )
    from sw2robot.exporter.variant import JOINT_TYPES

    link = _choice_link(row)
    if link not in {c["edge"] for c in
                    preview["payload"]["joint_type_choices"]}:
        raise ValueError(f"'{link}' has no joint-type choice")
    jtype = str(row.get("type") or "").strip()
    if jtype == "auto":
        jtype = ""
    if jtype and jtype not in JOINT_TYPES:
        raise ValueError(f"joint type must be one of {list(JOINT_TYPES)}")
    joint = _edit_link(spec, link).joint
    joint.type = jtype or None
    # a limit the row leaves out is kept (the panel edits only lower and
    # upper; effort and velocity written in the joints.yaml stay); one sent
    # empty is cleared
    for key in ("lower", "upper", "effort", "velocity"):
        if key not in row:
            continue
        value = row[key]
        if value is None or value == "":
            setattr(joint, key, None)
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a number") from None
        if not math.isfinite(number):
            raise ValueError(f"{key} must be a finite number")
        setattr(joint, key, number)
    # what the row sends is typed now; a 0 the variant file already has
    # states nothing (jointcfg.blank_limits) and does not stop the edit
    problem = (limit_problem(joint.lower, joint.upper, joint.effort,
                             joint.velocity)
               or stated_limit_problem(**{
                   k: getattr(joint, k) for k in ("effort", "velocity")
                   if k in row}))
    if problem is not None:
        raise ValueError(problem)


def _apply_cycle_break(spec, preview, row):
    source = str(row.get("source_joint") or "").strip()
    previous = str(row.get("previous_source_joint") or "").strip()
    drop = bool(row.get("drop", True))
    target = source or previous
    if not target:
        raise ValueError("source_joint required")
    allowed = set(spec.drop_joints)
    for choice in preview["payload"]["cycle_break_choices"]:
        allowed.update(c["source_joint"] for c in choice["candidates"])
    if target not in allowed:
        raise ValueError(f"'{target}' is not a cycle-break candidate")
    drops = [x for x in spec.drop_joints if x not in (source, previous)]
    if drop and source:
        drops.append(source)
    spec.drop_joints = drops


# the most choices one batch may carry
_MAX_VARIANT_CHOICES = 10000


# POST endpoint -> the edit one request applies
_VARIANT_SINGLE_EDITS = {
    "/api/set_subassembly_mode": _apply_mode,
    "/api/set_subassembly_parent": _apply_parent,
    "/api/set_subassembly_driver_joint": _apply_driver,
    "/api/set_collapsed_driver_joint": _apply_driver,
    "/api/set_subassembly_cycle_break": _apply_cycle_break,
}


# set_collapsed_preview_choices: body list -> the edit each row applies
_VARIANT_BATCH_EDITS = {
    "frames": _apply_frame,
    "drivers": _apply_driver,
    "axes": _apply_axis,
    "types": _apply_type,
}


VARIANT_POSTS = (set(_VARIANT_SINGLE_EDITS)
                 | {"/api/set_subassembly_origin_link",
                    "/api/set_collapsed_preview_choices"})


def _apply_variant_body(path, spec, preview, body):
    """Apply one variant POST to ``spec`` (validated against ``preview``);
    returns the counts to report.  All rows of a batch are validated before
    the caller saves anything, so a batch applies entirely or not at all."""
    if path == "/api/set_subassembly_origin_link":
        _apply_frame(spec, preview, {**body, "source": "origin_link"})
        _drop_stranded_settings(spec, preview)
        return {}
    if path in _VARIANT_SINGLE_EDITS:
        _VARIANT_SINGLE_EDITS[path](spec, preview, body)
        _drop_stranded_settings(spec, preview)
        return {}
    lists = {key: body.get(key) or [] for key in _VARIANT_BATCH_EDITS}
    if not all(isinstance(rows, list) for rows in lists.values()):
        raise ValueError(f"{', '.join(lists)} must be lists")
    if sum(len(rows) for rows in lists.values()) > _MAX_VARIANT_CHOICES:
        raise ValueError("too many variant choices")
    for key, rows in lists.items():
        seen = set()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"each {key} choice must be a map")
            link = _choice_link(row)
            if link in seen:
                raise ValueError(f"duplicate {key} choice for '{link}'")
            seen.add(link)
            _VARIANT_BATCH_EDITS[key](spec, preview, row)
    _drop_stranded_settings(spec, preview)
    return {f"{key}_applied": len(rows) for key, rows in lists.items()}
