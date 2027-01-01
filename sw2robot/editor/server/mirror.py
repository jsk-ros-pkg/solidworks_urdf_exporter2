"""Mirrored limbs and the change of the base link."""
import contextlib
import os

from sw2robot.exporter.jointcfg import CAD_SETTING_KEYS, LEGACY_VARIANT_KEYS
from sw2robot.exporter.modelparts.config_tree import LINK_SECTIONS
from sw2robot.exporter.namecfg import name_map, names_section, shown_name
from sw2robot.exporter.sectioncfg import joint_rows_as_written

from .yamldoc import (
    _yaml_config,
)


class _MirrorPlaneMoved(ValueError):
    """No plane of the new root frame is a mirrored limb's plane
    (:func:`_keep_mirror_planes`)."""


# /api/set_root_pose writes root_rpy / root_xyz with 6 significant digits, so
# a quarter turn comes back as 1.5708, 3.7e-6 rad off: the same plane after a
# root frame change is the same to this much
_ROOT_POSE_PLANE_ATOL = 1e-4


def _keep_mirror_planes(graph_path, before, doc, instead="keep the base",
                        atol=1e-6):
    """Keep each ``mirror_limbs:`` limb reflected through the same plane
    after a re-root (``/api/set_base``), a root frame change
    (``/api/set_root_pose``), or an edit that changes the root as a side
    effect: an SW2URDF mode (``/api/set_sw2urdf_mode``) roots the robot at
    the add-in's root link in its authored frame, and without a ``base:``
    an exclusion (``/api/set_exclude``) can move the root to another part.

    A limb is reflected through a plane of the base link's frame
    (``plane: xz | yz | xy``, :data:`sw2robot.exporter.limb_mirror.PLANES`).
    A re-root gives the robot another base link, whose frame is that part's
    own, and ``root_rpy`` / ``root_xyz`` turn and shift that frame, so the
    same name would mean another plane and the copy would move.
    Each entry gets the name of the new base link's plane that is the same
    plane in the assembly.

    Parameters
    ----------
    graph_path : str
        The package's graph.json.
    before : dict
        The joint config before the edit.
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml after the edit; edited in place.
    instead : str
        What the refusal offers besides turning the limb off.
    atol : float
        How close two reflections are to be the same plane.

    Returns
    -------
    list of str
        ``<root>: <old> -> <new>`` for each renamed plane.

    Raises
    ------
    _MirrorPlaneMoved
        When no plane of the new base link is the limb's plane.
    ValueError
        When the joints.yaml before or after the edit does not build.
    """
    import io as _sio

    import numpy as np

    from sw2robot.exporter.limb_mirror import DEFAULT_PLANE, PLANES
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import GraphState
    from sw2robot.exporter.variant import link_frames

    after = doc.data or {}
    specs = after.get("mirror_limbs") or []
    if not any(isinstance(s, dict) for s in specs):
        return []
    gs = GraphState.load(graph_path)
    with contextlib.redirect_stdout(_sio.StringIO()):  # model log
        meshes_dir = os.path.join(os.path.dirname(graph_path), "meshes")
        mb = build_model(gs, config=before, meshes_dir=meshes_dir)
        ma = build_model(gs, config=after, meshes_dir=meshes_dir)
    old = link_frames(mb)[mb.base_link]
    new = link_frames(ma)[ma.base_link]

    def reflection(frame, plane):
        """The plane ``plane`` of ``frame`` as a reflection of the
        assembly."""
        S = np.diag([*PLANES[plane], 1.0])
        return frame @ S @ np.linalg.inv(frame)

    renamed = []
    for i, spec in enumerate(specs):
        if not isinstance(spec, dict):
            continue
        plane = str(spec.get("plane") or DEFAULT_PLANE).lower()
        if plane not in PLANES:
            continue       # the build reports it and skips the limb
        want = reflection(old, plane)
        same = [p for p in sorted(PLANES)
                if np.allclose(reflection(new, p), want, atol=atol)]
        if not same:
            raise _MirrorPlaneMoved(
                f"mirror_limbs: the limb from '{spec.get('root')}' is "
                f"reflected through the base link's {plane} plane, and no "
                f"plane of the new base link '{ma.base_link}' is that "
                f"plane, so the copy would move.  Turn that mirrored limb "
                f"off first, or {instead}")
        if plane in same:
            continue
        doc.set_value(("mirror_limbs", i, "plane"), same[0])
        renamed.append(f"{spec.get('root')}: {plane} -> {same[0]}")
    return renamed


def _mirrored_limb_holding(pkg_dir, txt, link):
    """The ``mirror_limbs:`` limb (its root link) that has ``link`` in it,
    or None.

    A limb is its root and every link below it in the model built from
    ``pkg_dir``'s graph.json and the joints.yaml text ``txt``.  Making one
    of those links the root turns the limb's root row around, and the limb
    would then hang everything else of the robot below it.  This is refused
    whatever the planes: a link whose origin lies on the mirror plane keeps
    the plane (:func:`_keep_mirror_planes`), and the copy would still
    reflect the whole robot.

    Parameters
    ----------
    pkg_dir : str
    txt : str
    link : str
        A part's component or link name.

    Returns
    -------
    str or None
    """
    import io as _sio

    from sw2robot.exporter.limb_mirror import subtree_links
    from sw2robot.exporter.linkref import model_index
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import GraphState

    cfg = _yaml_config(txt)
    specs = [s for s in cfg.get("mirror_limbs") or [] if isinstance(s, dict)]
    if not specs:
        return None
    gs = GraphState.load(os.path.join(pkg_dir, "graph.json"))
    with contextlib.redirect_stdout(_sio.StringIO()):  # model log
        model = build_model(gs, config=cfg,
                            meshes_dir=os.path.join(pkg_dir, "meshes"))
    key = next((c.link_name for c in model.components
                if link in (c.name, c.link_name)), None)
    if key is None:
        return None
    index = model_index(model, names_section(cfg, "link_names"))
    for spec in specs:
        root = index.match(str(spec.get("root"))).key
        if root and key in subtree_links(model.joints, root):
            return root
    return None


def _reroot_rows(graph_path, doc, path):
    """Reverse the rows a re-root turns around, keeping each joint.

    Each row on ``path`` goes through
    :meth:`~sw2robot.exporter.jointsdoc.JointsDoc.reverse_row`: its ends
    swap, its joint id is pinned with ``name:`` (so ``joint_names:``, a
    follower's ``mimic: joint:`` and ``joint_reviewed:`` keep their joint,
    and the URDF name stays), and its range and mimic are converted for
    ``-q`` unless the build orients the joint's axis for its child.  Which
    one applies is read from the model built from the text before the
    re-root (``Joint.axis_follows_child``).  A row whose axis the build runs
    through its child's origin (``axis_dir:`` without ``axis_point:``) gets
    the joint's point from that model written as ``axis_point:``, so the
    axis stays where it was when the child changes.

    Parameters
    ----------
    graph_path : str or None
        The package's graph.json; None outside CAD mode, where no axis is
        known to follow its child.
    doc : sw2robot.exporter.jointsdoc.JointsDoc
        The joints.yaml before the re-root; edited in place.
    path : list of tuple of str
        The rows to reverse, as their ``(parent, child)``.

    Returns
    -------
    tuple
        ``(reversed, converted)``: how many rows were reversed, and the
        URDF names of the joints whose stored range or mimic was turned
        around.

    Raises
    ------
    sw2robot.exporter.jointsdoc.JointsDocError
        On a value the conversion cannot edit (not a plain number), or a
        row without both ends.
    """
    import contextlib
    import io as _sio

    from sw2robot.exporter.jointref import JointIndex, pair_key

    link_of, joints, frames = {}, [], {}
    names = name_map(doc.data, "joint_names")
    display = JointIndex.from_rows(joint_rows_as_written(doc.data),
                                   names).resolve_map(names, "joint_names",
                                                      report=None)
    if graph_path:
        from sw2robot.exporter.model import build_model
        from sw2robot.exporter.state import GraphState

        gs = GraphState.load(graph_path)
        for c in gs.components:
            link_of[c.name] = c.link_name
            link_of[c.link_name] = c.link_name
        with contextlib.redirect_stdout(_sio.StringIO()):  # model log
            model = build_model(
                gs, config=doc.data or {},
                meshes_dir=os.path.join(os.path.dirname(graph_path),
                                        "meshes"))
        joints = model.joints
        display = model.joint_names
        # where each joint is: a row whose axis runs through its child's
        # origin keeps its axis there when the child changes
        from sw2robot.exporter.variant import link_frames

        frames = link_frames(model)

    def model_joint(row):
        """The model's joint built from ``row`` (``Joint.row``), else the
        one with its id, else the one at its child's or its parent's link
        (a row end naming a sub-assembly the build expanded binds to one
        of its parts)."""
        rid = str(row.name) if row.name else pair_key(
            link_of.get(str(row.parent), str(row.parent)),
            link_of.get(str(row.child), str(row.child)))
        for want in (lambda j: j.row == row.index,
                     lambda j: j.name == rid,
                     lambda j: j.child == link_of.get(str(row.child)),
                     lambda j: j.parent == link_of.get(str(row.parent))):
            hits = [j for j in joints if want(j)]
            if len(hits) == 1:
                return hits[0]
        return None

    count, converted = 0, []
    for parent, child in path:
        row = next((r for r in doc.rows() if str(r.parent) == parent
                    and str(r.child) == child), None)
        if row is None:
            continue
        jm = model_joint(row)
        # each end as the model spells the id of a row without `name:`:
        # the identity the build decided for the row (an end naming an
        # expanded sub-assembly counts as its link, not the part bound)
        ident = jm.identity if jm is not None else None
        if (ident is not None and ident.parent is not None
                and jm.row == row.index):
            ends = {parent: ident.parent, child: ident.child}
        else:
            ends = {parent: jm.parent, child: jm.child} if jm else {}

        def key_of(a, b, ends=ends):
            return pair_key(ends.get(str(a), link_of.get(str(a), str(a))),
                            ends.get(str(b), link_of.get(str(b), str(b))))

        jid = str(row.name) if row.name else key_of(parent, child)
        stored = (("lower" in row.data or "upper" in row.data
                   or isinstance(row.data.get("mimic"), dict))
                  or bool(doc.followers(row)))
        frame = frames.get(jm.child) if jm else None
        if doc.reverse_row(row, axis_follows_child=bool(
                jm and jm.axis_follows_child), key_of=key_of,
                axis_point=None if frame is None else frame[:3, 3]) \
                and stored:
            converted.append(display.get(jid) or jid)
        count += 1
    return count, converted


#: How each joints.yaml section that can name a ``mirror_limbs:`` copy names
#: it: ``"link"`` / ``"joint"`` (a mapping keyed by, or a list of, link or
#: joint references), or the field of each list entry that holds the link
#: (``ports:``' ``parent``).  The per-link sections are the build's own
#: table (:data:`~sw2robot.exporter.modelparts.config_tree.LINK_SECTIONS`);
#: :func:`limb_copy_settings` reads only this.
LIMB_SETTING_SECTIONS = {
    **dict.fromkeys(LINK_SECTIONS, "link"),
    "link_names": "link",
    "mass_reviewed": "link",
    "joint_names": "joint",
    "joint_reviewed": "joint",
    "actuators": "joint",
    "not_actuator": "joint",
    "ports": "parent",
    "gazebo_sensors": "link",
}

#: The top-level keys of joints.yaml (``TOP_LEVEL_KEYS``) that never name a
#: generated link or joint: they name CAD parts, ``joints:`` rows, the root,
#: or hold one value for the whole robot.  Every key is in exactly one of
#: this and :data:`LIMB_SETTING_SECTIONS` (tests/test_mirror_limb_editor.py).
NO_LIMB_SETTING_SECTIONS = (
    "base", "joints", "mirror_limbs", "variants", *LEGACY_VARIANT_KEYS,
    "world_link", "root_link_name", "root_rpy", "root_xyz", "root_z_offset",
    "up_axis", "coordinate_system_links", "density", "expand", "no_expand",
    "strict_min_radius", "use_limit_joints", "weld_fasteners", "hidden_mass",
    *CAD_SETTING_KEYS, "fastener", "not_fastener", "use_declared_joints",
    "force_fixed", "exclude", "reference_axes", "axis_joints",
    "actuated_joints_only", "sw2urdf_config", "cad_ranges_in_rows",
)


def limb_copy_settings(cfg, robot, ref):
    """The joints.yaml entries that belong to what the ``mirror_limbs:``
    entry rooted at ``ref`` generates in ``robot`` (the served robot,
    :func:`~.commit.limb_copies`): ``[(section, key)]``, ``key`` the
    mapping key or the list position.  Nothing of the source limb or of
    another link is in it.

    Parameters
    ----------
    cfg : dict
        The joint config.
    robot : Robot
    ref : str
        The entry's ``root``.

    Returns
    -------
    list of tuple
    """
    from .commit import limb_copies

    owned = limb_copies(robot, ref)
    return settings_naming(
        cfg, {n for kind, n in owned if kind == "link"},
        {n for kind, n in owned if kind == "joint"}, robot)


def settings_naming(cfg, links, joints=(), robot=None):
    """The joints.yaml entries of :data:`LIMB_SETTING_SECTIONS` that name
    one of the URDF links ``links`` or joints ``joints``: ``[(section,
    key)]``, ``key`` the mapping key or the list position.

    Parameters
    ----------
    cfg : dict
        The joint config.
    links, joints : set of str
        URDF names.
    robot : Robot, optional
        The served robot, to resolve a link reference written as a key or
        SolidWorks name; without it only the URDF name itself matches.

    Returns
    -------
    list of tuple
    """
    links, joints = set(links), set(joints)

    def names(how, entry):
        if how == "joint":
            # a joint entry is keyed by the default name; after a rename
            # the served URDF has the joint_names: one
            return isinstance(entry, str) and (
                entry in joints
                or shown_name(cfg, "joint_names", entry) in joints)
        if isinstance(entry, dict):
            entry = entry.get(how)
        if not isinstance(entry, str):
            return False
        return entry in links or (
            robot is not None and robot.link_of(entry) in links)

    out = []
    for section, how in LIMB_SETTING_SECTIONS.items():
        raw = cfg.get(section) if isinstance(cfg, dict) else None
        if isinstance(raw, dict):
            out += [(section, k) for k in raw if names(how, k)]
        elif isinstance(raw, list):
            out += [(section, i) for i, e in enumerate(raw)
                    if names(how, e)]
    return out


def drop_limb_copy_settings(doc, robot, ref):
    """Remove :func:`limb_copy_settings` from ``doc``; returns them."""
    found = limb_copy_settings(doc.data, robot, ref)
    for section, key in reversed(found):
        if isinstance(key, int):
            doc.remove_list_item(section, key)
        else:
            doc.remove_map_entry(section, key)
    return found


def mirror_limbs_for_page(specs, robot):
    """The ``mirror_limbs:`` entries ``specs`` as the page compares them
    with what it shows: each with ``link``, the URDF name its ``root``
    reaches in the served ``robot`` (None when it reaches none), and
    ``links``, the names of the links it generates there
    (:func:`~.commit.limb_copies`)."""
    from .commit import limb_copies

    return [{**s, "link": robot.link_of(s["root"]),
             "links": sorted(n for kind, n in limb_copies(robot, s["root"])
                             if kind == "link" and n in robot.mirror_of)}
            for s in specs]
