"""The tree from the ``joints:`` rows: row axes, reference checks, the
config tree, finalizing it and build_tree.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from skrobot.coordinates.math import (
    matrix_relative,
    rotation_translation2matrix,
    rpy2homogeneous,
)

from .. import report as _report
from ..geometry import matrix_to_xyz_rpy
from ..joint_types import (
    RANGE_CONFIG,
    RANGE_LIMIT_MATE,
    has_range,
    is_placeholder_end,
    is_rotary,
    is_single_dof,
    placeholder_range,
    range_end,
    takes_axis,
    turned_origin,
)
from ..jointcfg import (
    CALIBRATION_RANGE,
    SAFETY_RANGE,
    blank_limits,
    blank_limits_note,
    over_source,
    row_range_origin,
    turned_range,
)
from ..jointref import JointIdentity
from ..linkref import keyed_link_sections, unknown_line, unknown_stops
from ..mass_model import in_frame
from ..mate_relation import (
    _BEARING_RADIAL_TOL,
    _ET_PLANE,
    JointAxes,
    _mate_entities,
    mate_relation,
)
from ..name_index import (
    NameIndex,
    names_cad_part,
    names_split_joint,
)
from ..namecfg import name_map
from ..sectioncfg import joint_rows
from ..state import edge_ends
from .hardware import motor_axes
from .limits import _axis_cos, _carried_limit_misfit, _contact_point_on_axis
from .loops import (
    _auto_loop_mimic,
    _auto_mimic,
    _collect_loop_closures,
    _edge_joint_id,
    _parent_chain,
)
from .records import Joint, _cad_lock, _config_error, row_record
from .solver import _mirror_axis_fallback, _warn_held_hinges
from .ties import clearly_below, pick_min
from .tree import (
    _auto_parent_map,
    _declared_physics,
    _oriented_limit,
    limit_joint_end,
    read_group_relations,
)


def _planar_mate_axis(rec):
    # A coincident plane pair allows planar motion even when the classifier
    # cannot return a single screw axis for its three-dimensional nullspace.
    for mate in rec.get("mates") or ():
        if mate.get("type") not in ("COINCIDENT", "DISTANCE"):
            continue
        entities = _mate_entities(mate)
        if len(entities) == 2 and all(
            kind == _ET_PLANE and point is not None and normal is not None
            for kind, point, normal in entities
        ):
            _, point, normal = entities[0]
            if abs(float(normal @ entities[1][2])) >= 1.0 - 1e-6:
                return point, normal
    return None


# How far (m) a joints.yaml ``axis_point:`` written without ``axis_dir:`` may
# sit from the hinge line the mates give: a point typed to the millimetre.
AXIS_POINT_TOL = 5e-4


def _rounded(v):
    """A vector for a message: micrometre digits, no negative zeros."""
    return [round(float(x), 6) + 0.0 for x in v]


def _row_axis_point(d, ax, jtype, child, parent):
    """The axis of a row that writes ``axis_point:`` but no ``axis_dir:``.

    The point is the joint origin and the direction stays the mates'.  A
    hinge turns about one line, so the point must lie on it (within
    :data:`AXIS_POINT_TOL`, then placed on it exactly); a point further off
    would make a joint that turns about a line no mate allows, and is
    refused rather than used.  A slide moves along a direction, so any point
    serves.

    Parameters
    ----------
    d : dict
        The row.
    ax : tuple or None
        ``(point, direction)`` from the mates.
    jtype : str
    child, parent : str
        The ends, for the message.

    Returns
    -------
    tuple
        ``(point, direction)``.

    Raises
    ------
    ConfigError
        When the mates give no axis, or a hinge's point is off its line.
    """
    point = np.asarray(d["axis_point"], float)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise _config_error(
            f"{parent}->{child}: axis_point must be [x, y, z], got "
            f"{d['axis_point']!r}")
    if ax is None:
        raise _config_error(
            f"{parent}->{child}: axis_point is set but the mates give this "
            f"{jtype} joint no axis; add axis_dir: [x, y, z] to the row")
    line_point, direction = (np.asarray(v, float) for v in ax)
    if jtype != "prismatic":
        unit = direction / np.linalg.norm(direction)
        off = point - line_point
        distance = float(np.linalg.norm(off - (off @ unit) * unit))
        if distance > AXIS_POINT_TOL:
            raise _config_error(
                f"{parent}->{child}: axis_point {_rounded(point)} is "
                f"{distance * 1000:.3g} mm off the hinge axis the mates give "
                f"(through {_rounded(line_point)} along {_rounded(unit)}); "
                "put the point on that line, or add axis_dir: to set the "
                "axis yourself")
        # the rounding a typed point carries is taken off, so the joint
        # turns about the mates' line exactly
        point = line_point + (off @ unit) * unit
    return point, direction


def _row_axis(rec, jtype, child, parent):
    """The axis a joints.yaml row with no ``axis_dir`` gets from its edge.

    Parameters
    ----------
    rec : dict
        The pair's mate edge record.
    jtype : str
        The row's joint type.
    child, parent : Component
        The row's ends.

    Returns
    -------
    tuple or None
        ``(point, direction)`` in the document frame, or None when the
        edge gives no axis.
    """
    lj = rec.get("limit_joint")
    if lj and jtype == lj["type"]:
        # a SolidWorks LimitDistance/LimitAngle mate is authoritative -- use
        # its CAD axis (the joints.yaml the editor rebuilds from stores the
        # TYPE but not the axis, so without this the limit joint silently
        # falls back to the world +Z default), oriented parent -> child
        ax, _lo, _hi = _oriented_limit(lj, child, parent)
        return ax
    ra = rec.get("reference_axis")
    if ra and is_rotary(jtype):
        # a CAD reference axis assigned via axis_joints says where the hinge
        # is; the mates' first concentric may be a screw hole off that line
        return ra["axis"]
    # No CONCENTRIC mate axis -- e.g. a MIRRORED part whose hinge is
    # constrained by an ANGLE + coincident-plane mate set rather than a
    # concentric cylinder: the rotation axis the full mate geometry leaves
    # free (the twist nullspace), the same way the auto classifier reads it,
    # so the configured revolute keeps its axis instead of silently
    # degrading to fixed.
    return mate_relation(rec).mate_axis


def _same_axis(a, b, jtype):
    """Whether two ``(point, direction)`` axes make the same joint.

    The direction must agree in sign (it sets which way the joint value
    runs).  A turning joint's line must also pass through the same place; a
    slide's point is its child frame's origin, so it must be the same point.
    """
    if a is None or b is None:
        return False
    da = np.asarray(a[1], float)
    db = np.asarray(b[1], float)
    na, nb = np.linalg.norm(da), np.linalg.norm(db)
    if na < 1e-12 or nb < 1e-12:
        return False
    da, db = da / na, db / nb
    if float(da @ db) < 1.0 - 1e-6:
        return False
    if a[0] is None or b[0] is None:
        return a[0] is None and b[0] is None
    off = np.asarray(b[0], float) - np.asarray(a[0], float)
    if jtype == "prismatic":
        return float(np.linalg.norm(off)) < 1e-6
    return float(np.linalg.norm(np.cross(off, da))) < 1e-6


def _rows_toward_base(directed, base):
    """``directed`` with the rows from ``base`` up to their root turned
    around, so the base is the root of the tree they make.

    The rows define the tree from the root they were written for; a base
    chosen otherwise (``base:`` edited by hand, ``build --base``) is the
    child of a row.  Each row on the path from it up is read the other way
    round -- what the editor's make-root writes into the file
    (JointsDoc.reverse_row) -- instead of being dropped, which fixed the
    part above the base to it and lost the joint.

    Parameters
    ----------
    directed : list of dict
        :func:`resolve_directed`'s rows (component names).
    base : str
        The base component's name.

    Returns
    -------
    list of dict
        The rows; a turned one is a copy with ``parent`` / ``child``
        swapped and ``reversed: True``.
    """
    parent_row = {}
    for i, d in enumerate(directed):
        parent_row[d["child"]] = i          # the loop keeps the last row too
    path, node, seen = [], base, {base}
    while node in parent_row:
        i = parent_row[node]
        path.append(i)
        node = directed[i]["parent"]
        if node in seen:                    # a cycle: reported by the caller
            break
        seen.add(node)
    if not path:
        return directed
    out = list(directed)
    for i in path:
        d = dict(directed[i])
        d["parent"], d["child"] = d["child"], d["parent"]
        d["reversed"] = True
        out[i] = d
    return out


def _negated_mimic(mimic, follower):
    """``mimic`` for a joint value turned to ``-q``, as
    JointsDoc.reverse_sense rewrites it.

    Parameters
    ----------
    mimic : dict or None
        A row's ``mimic:`` (``multiplier`` / ``offset`` / ``poly``, highest
        power first; ``over``, a range of the master's).
    follower : bool
        Whether the master's value turned (``q_f = f(-q_m)``: the
        multiplier and the odd powers change sign) rather than the joint's
        own (``-q_f = f(q_m)``: every term does).

    Returns
    -------
    dict or None
        A new dict; anything else is returned as given.
    """
    if not isinstance(mimic, dict):
        return mimic
    out = dict(mimic)
    for k in ("multiplier", "offset"):
        if out.get(k) is not None and (k == "multiplier" or not follower):
            out[k] = -out[k]
    poly = out.get("poly")
    if isinstance(poly, list):
        n = len(poly)
        out["poly"] = [-c if not follower or (n - 1 - i) % 2 else c
                       for i, c in enumerate(poly)]
    # the master range a computed range was worked out over (jointcfg
    # write_template) is the master's: it turns with the master's value
    over = out.get("over")
    if follower and isinstance(over, list) and len(over) == 2:
        out["over"] = [-over[1], -over[0]]
    return out


def _resign_reversed_followers(joints):
    """Convert each mimic of a joint whose value turned to ``-q`` (a row
    :func:`_rows_toward_base` read the other way round) for that.

    Parameters
    ----------
    joints : list of Joint
        The model's joints, their ``mimic`` resolved to the master's id
        (:func:`resolve_mimic_masters`); a converted ``mimic`` is replaced.
    """
    turned = {j.name for j in joints if j.sense_reversed}
    for j in joints:
        if j.mimic and str(j.mimic.get("joint")) in turned:
            j.mimic = _negated_mimic(j.mimic, follower=True)


def _row_range(lo, up, known, flip):
    """A joints.yaml row's range, the ends it leaves out the CAD's.

    The one place a row's range meets what the CAD gives its pair (a limit
    mate, a declared joint, an SW2URDF configuration): an end the row
    states is the row's (its origin the source's when it restates that
    source's value, :func:`~..jointcfg.row_range_origin`); an end it leaves
    out is the first source's that gives one, so a range the template
    wrote as a comment (:func:`~..jointcfg.template_range_ends`) follows
    the CAD.

    Parameters
    ----------
    lo, up : float or None
        The row's ends, in the joint's sense (None: left out).
    known : list of dict
        What the sources give, in the joint's sense and unflipped:
        ``lower``, ``upper``, ``origin`` (a range_end) and optionally
        ``source`` (its log text).
    flip : bool
        The row has ``flip_axis``: its values are in the flipped sense.

    Returns
    -------
    lower, upper : float or None
    origin : dict
        The :func:`~..joint_types.range_origin`.
    filled : list of str
        The ``source`` texts of the sources an end was taken from.

    A row with ``flip_axis`` that states an end takes the others in the
    flipped sense as well, so its range is all in one sense and the flip
    leaves it (``limits_given``); one that states none takes the
    sources' range as it is, and the flip turns it.
    """
    row_sense = ([turned_range(k, ("lower", "upper")) for k in known]
                 if flip else list(known))
    origin = row_range_origin(lo, up, row_sense)
    own = lo is not None or up is not None
    fill_from = row_sense if (flip and own) else known
    values, filled = {"lower": lo, "upper": up}, []
    for end in ("lower", "upper"):
        if values[end] is not None:
            continue
        k = next((k for k in fill_from if k.get(end) is not None), None)
        if k is None:
            continue
        values[end], origin[end] = k[end], dict(k["origin"])
        if k.get("source") and k["source"] not in filled:
            filled.append(k["source"])
    return values["lower"], values["upper"], origin, filled


def _say_older_range(name, row_ends, flip, known, say):
    """Warn of a row of an older joints.yaml whose range is not the CAD's.

    Such a file restated every range the CAD gave (it has no
    :data:`~..jointcfg.CAD_RANGES_KEY`), so a value that differs from the
    CAD's may be an edit or a range since changed in the CAD; the row's
    value is kept, and the line names the joint, both ranges and how to
    take the CAD's.
    """
    lo, up = row_ends
    if lo is None and up is None:
        return
    if flip:
        known = [turned_range(k, ("lower", "upper")) for k in known]
    for k in known:
        differs = [end for end, own in (("lower", lo), ("upper", up))
                   if own is not None and k.get(end) is not None
                   and row_range_origin(
                       own if end == "lower" else None,
                       own if end == "upper" else None,
                       [k])[end]["source"] == RANGE_CONFIG]
        if not differs:
            continue

        def show(a, b):
            return "[" + ", ".join("-" if x is None else f"{float(x):g}"
                                   for x in (a, b)) + "]"
        say(f"      warning: joint '{name}': joints.yaml gives the range "
            f"{show(lo, up)}, {k.get('source') or 'the CAD'} gives "
            f"{show(k.get('lower'), k.get('upper'))}; the file's is kept "
            "(it was written before ranges the CAD gives were left to "
            "the CAD) -- to take the CAD's, delete the row's lower:/upper: "
            "or rebuild with --fresh-config")
        return


def _config_parent_map(comps, adjacency, base, directed):
    """Build parent_of + edge_info from an explicit directed joint list.

    The config defines the kinematic chain.  Axis geometry for a revolute edge
    comes from the config (axis_point/axis_dir) or, failing that, the concentric
    mate between the two components.  Components not mentioned are fixed to
    their parent (:func:`_unlisted_parents`) so the URDF stays a connected
    tree.

    A base no row names (``base:`` edited by hand, or the editor's make-root
    on such a part) is held where its mates hold it: on the first part a row
    names that its rigid mate bonds reach (:func:`_bond_chain`, the bonds
    :func:`_unlisted_riders` hangs unlisted parts on).  The rows are turned
    around toward that part, as toward a base a row names
    (:func:`_rows_toward_base`), and the bonded parts between carry it on
    fixed joints -- the tree the normal base gives, re-rooted at the new
    base.  Without that, the old root was fixed to the new base directly,
    so the joints between them no longer moved anything relative to it."""
    names = {c.name for c in comps}
    named = {n for d in directed for n in (d["child"], d["parent"])} & names
    chain = None
    if named and base.name not in named:
        probe = _config_tree(comps, adjacency, base, directed, (),
                             say=_quiet, riders=False)
        chain = _bond_chain(comps, adjacency, base.name, named, *probe)
    return _config_tree(comps, adjacency, base, directed, chain or ())


# the sections of the joint config keyed by link references, as the one
# table of what a section does with an absent part says
LINK_SECTIONS = keyed_link_sections()


def check_link_refs(config, index, cad_names, not_generated=(), comps=()):
    """Stop the build on a per-link entry that names no link and no part.

    A key of a per-link section (:data:`LINK_SECTIONS`) resolves through
    ``index`` (the built model's links, the mirrored ones included).  One
    naming nothing there that names a part of the CAD graph (excluded,
    dropped by a variant) or a link this build splits (a sub-assembly it
    expands, or a mirrored copy of one; a variant checks those against its
    normal build) is a setting for a link this
    build does not make, and is left alone; one naming no part at all (a misspelt or stale name)
    is a ``ConfigError``: its setting would otherwise be dropped with a
    warning line.

    Parameters
    ----------
    config : dict
        The joint config.
    index : LinkIndex
        The built model's links (:func:`~.linkref.model_index`).
    cad_names : set of str
        :func:`cad_part_names` of the graph.
    not_generated : sequence of dict, optional
        The ``mirror_limbs:`` entries this build did not generate
        (:func:`~.limb_mirror.mirror_limbs` reports with ``skip``).  An entry
        naming a link one of them would have made names nothing because of
        that entry, so the error says why each was not generated.
    comps : sequence of Component, optional
        The built components, for a link this build splits
        (:func:`~.name_index.names_split_link`).

    Raises
    ------
    ConfigError
        One line per unknown key, then why each entry of ``not_generated``
        was not generated.
    """
    bad = []
    for section in LINK_SECTIONS:
        raw = config.get(section)
        if isinstance(raw, dict):
            refs = list(raw)
        elif isinstance(raw, (list, tuple)):
            refs = list(raw)
        else:
            continue
        for ref in refs:
            if index.match(ref).how != "none":
                continue
            found = dataclasses.replace(
                index, cad_names=cad_names, components=list(comps),
                mirror_specs=config.get("mirror_limbs")).report_absent(
                    ref, section, stops=unknown_stops(section))
            if found.state == "unknown" and unknown_stops(section):
                bad.append(unknown_line(section, f"'{ref}'"))
    if bad:
        bad += [f"mirror_limbs '{r.get('root')}' was not generated -- "
                f"{r['skip']}" for r in not_generated]
        raise _config_error("; ".join(bad))


def check_pattern_refs(config, comps, excluded, cad_names, expand=True):
    """Say each entry of a name-pattern section that names nothing this
    build holds (:meth:`~.linkref.LinkIndex.report_patterns`): left out
    here, or named nowhere in the CAD.

    ``fastener:`` / ``not_fastener:`` are matched as
    :func:`~.hardware.is_fastener_part` matches them, ``expand:`` /
    ``no_expand:`` against the instance paths (:data:`RULES`) of the
    components and of the sub-assemblies they were expanded from.

    Parameters
    ----------
    config : dict
        The joint config.
    comps : sequence of Component
        The components the build made from the graph.
    excluded : iterable of str
        The instance paths and link keys ``exclude:`` removed.
    cad_names : set of str
        :func:`cad_part_names` of the graph.
    expand : bool, optional
        The build follows ``expand:`` / ``no_expand:`` (not a variant's
        modes).

    Raises
    ------
    ConfigError
        For an entry naming nothing in the CAD, in a section that stops the
        build on one (:func:`~.linkref.unknown_stops`).
    """
    from ..linkref import LinkIndex
    from ..name_index import rule_matches
    from .hardware import fastener_entry_matches, fastener_hay

    index = LinkIndex(excluded=set(excluded), cad_names=cad_names)
    hays = [fastener_hay(c.name, c.part_path) for c in comps]
    bad = []
    for section in ("fastener", "not_fastener"):
        bad += index.report_patterns(section, config.get(section), hays,
                                     fastener_entry_matches)
    if expand:
        paths = {str(c.name) for c in comps}
        for c in comps:
            paths.update(c.instance_links)
        for section in ("expand", "no_expand"):
            bad += index.report_patterns(
                section, config.get(section), paths,
                lambda p, n, s=section: rule_matches(s, [p], n))
    if bad:
        raise _config_error("; ".join(bad))


def _names_part_pair(ref, cad_names):
    """Whether joint id ``ref`` spells ``parent__child`` of two parts of the
    CAD graph (a joint of a part this build excludes or a variant drops).

    Either end may be a sub-assembly's expanded key (``sub__part``), so an
    end also counts when its last ``__`` segment names a part.

    Parameters
    ----------
    ref : str
    cad_names : set of str
        :func:`cad_part_names` of the graph.

    Returns
    -------
    bool
    """
    def names_end(end):
        return bool(end) and (names_cad_part(end, cad_names)
                              or names_cad_part(end.split("__")[-1],
                                                 cad_names))

    ref = str(ref)
    start = ref.find("__")
    while start >= 0:
        if names_end(ref[:start]) and names_end(ref[start + 2:]):
            return True
        start = ref.find("__", start + 1)
    return False


def check_joint_refs(config, model_index, cad_names, comps=()):
    """Stop the build on a per-joint entry that names no joint and no row,
    or several joints.

    A key of ``joint_names:`` and a mimic's ``joint:`` resolve through
    ``model_index`` (the built model's joints).  One naming nothing there
    that names a ``joints:`` row (its parts excluded or dropped) or spells
    the ``parent__child`` of two parts of the CAD graph is a setting for a
    joint this build does not make, and is left alone (a mimic of it is
    dropped by :func:`resolve_mimic_masters`); one naming nothing at all (a
    misspelt or stale name) is a ``ConfigError``: its setting would
    otherwise be dropped quietly (``joint_names:``) or written as a
    ``<mimic>`` of a missing joint.  One naming several joints (a pair
    written the other way round by two rows) is a ``ConfigError`` too.

    The ``mirror_limbs:`` copy of such a joint, or of any joint of a limb
    whose root this build splits, names a joint of the normal build that
    this build does not make either (:func:`~.name_index.names_split_joint`,
    the one place that decides it), and is left alone as well: a variant
    builds from this model and checks it there.  So is the copy of a joint
    this build does not make for any other reason (a row it left out, as a
    variant's expanded model leaves out a row it cannot place and reports
    that problem instead): the copy is not made here under that name either.

    Parameters
    ----------
    config : dict
        The joint config.
    model_index : JointIndex
        The built model's joints (:meth:`~.jointref.JointIndex.from_joints`).
    cad_names : set of str
        :func:`cad_part_names` of the graph.
    comps : sequence of Component, optional
        The built components, for a joint this build does not make because
        it splits a link (:func:`~.name_index.names_split_joint`).

    Returns
    -------
    list of tuple
        ``(where, ref)`` for each reference left alone because it names a
        joint this build does not make as it splits a link
        (``RobotModel.split_joint_refs``).

    Raises
    ------
    ConfigError
        One line per unknown reference.
    """
    from ..jointref import JointIndex
    from ..limb_mirror import mirror_joint_source_names

    names = name_map(config, "joint_names")
    rows = joint_rows(config)
    row_index = JointIndex.from_rows(rows, names)

    def names_unmade(ref):
        # a joint the config names that this build does not make: a row
        # left out (its parts excluded or dropped, or a row this model
        # could not place) or a pair of CAD parts
        return (row_index.match(ref).how != "none"
                or _names_part_pair(ref, cad_names))

    mirror_specs = config.get("mirror_limbs")
    specs = [s for s in mirror_specs or [] if isinstance(s, dict)]

    def names_joint(ref):
        return model_index.match(ref).how != "none" or names_unmade(ref)

    def names_unmade_copy(ref):
        # the `mirror_limbs:` copy of a joint this build does not make is
        # not made here either (under that name), whatever made the source
        # go missing; a misspelt copy names no source and stays refused
        return any(model_index.match(src).how == "none" and names_unmade(src)
                   for spec in specs
                   for src in mirror_joint_source_names(spec, ref))

    keys = [c.link_name for c in comps]

    split = []

    def problem(ref, where):
        m = model_index.match(ref)
        if m.how == "ambiguous":
            return m.note
        if names_joint(ref):
            return None
        if names_split_joint(ref, names_joint, keys, comps, mirror_specs,
                             cad_names):
            split.append((where, str(ref)))
            return None
        if names_unmade_copy(ref):
            return None
        return f"'{ref}' names no joint and no joints: row"

    bad = []
    for ref in names:
        why = problem(ref, "joint_names")
        if why:
            bad.append(f"joint_names: {why} -- fix or remove the entry")
    from ..jointref import row_id
    for row in rows:
        mimic = row.get("mimic") if isinstance(row, dict) else None
        if isinstance(mimic, dict) and mimic.get("joint"):
            where = f"joint '{row_id(row)}' mimic"
            why = problem(mimic["joint"], where)
            if why:
                bad.append(f"{where}: {why} -- fix the mimic's `joint:`")
    if bad:
        raise _config_error("; ".join(bad))
    return split


def _quiet(*_args, **_kwargs):
    """A ``print`` that says nothing (a probe build's notes)."""


def _bond_chain(comps, adjacency, start, named, parent_of, edge_info):
    """The rigid mate bonds from ``start`` to the nearest part a row names.

    Parameters
    ----------
    comps : list of Component
    adjacency : dict
        ``frozenset((a, b))`` -> adjacency record.
    start : str
        A component no ``joints:`` row names.
    named : set of str
        The components the rows name.
    parent_of, edge_info : dict
        The configured joints alone (``_config_tree(..., riders=False)``):
        their axes tell a bearing from a bond, and their pairs are no bonds.

    Returns
    -------
    list of str or None
        ``[start, ..., part a row names]`` through parts no row names
        (breadth first, names sorted), or None when the bonds reach none.
    """
    bonds, _pins, _keyed = _mate_bonds(comps, adjacency, start, parent_of,
                                       edge_info)
    came = {start: None}
    queue = [start]
    while queue:
        u = queue.pop(0)
        for m in sorted(bonds.get(u, ())):
            if m in came:
                continue
            came[m] = u
            if m in named:
                path = [m]
                while came[path[-1]] is not None:
                    path.append(came[path[-1]])
                return path[::-1]
            queue.append(m)
    return None


def _directed_identity(d, by_name):
    """The :class:`~.jointref.JointIdentity` of one directed edge.

    Parameters
    ----------
    d : dict
        A directed edge: a :func:`resolve_directed` row, which carries the
        identity its row decided (``"id"``), or an edge no ``joints:`` row
        made (a SW2URDF joint, a tie of a SW2URDF link's members).
    by_name : dict
        Component name -> Component.

    Returns
    -------
    JointIdentity
        The row's identity; for an edge without one, its ``name`` and its
        ends as links in the direction it was given (an edge turned toward
        the base, ``reversed``, is read back the other way round).
    """
    identity = d.get("id")
    if identity is not None:
        return identity
    parent, child = d["parent"], d["child"]
    if d.get("reversed"):
        parent, child = child, parent
    return JointIdentity(by_name[parent].link_name, by_name[child].link_name,
                         d.get("name") or None)


def _config_tree(comps, adjacency, base, directed, chain, say=print,
                 riders=True):
    """:func:`_config_parent_map` for a base held by ``chain`` (``[base,
    ..., part a row names]``, bonded parts on fixed joints; empty for a
    base a row names or none); ``say`` prints its notes.  Without
    ``riders`` only the configured joints are returned (no part a row does
    not name is placed)."""
    names = {c.name for c in comps}
    by_name = {c.name: c for c in comps}
    parent_of = {}
    edge_info = {}
    top = chain[-1] if chain else base.name
    blank = []      # (joint, keys, where) a file gives an effort/velocity of 0
    for lower, upper in zip(chain[1:], chain):
        parent_of[lower] = upper
        # the id the normal tree gives it (where ``lower`` holds ``upper``),
        # as a row turned around keeps its own: joint_names: keys it so
        identity = JointIdentity(by_name[lower].link_name,
                                 by_name[upper].link_name)
        edge_info[(lower, upper)] = {
            "type": "fixed", "axis": None, "lower": None, "upper": None,
            "name": identity.key, "identity": identity}
    directed = _rows_toward_base(directed, top)
    for d in directed:
        child, parent = d["child"], d["parent"]
        if child not in names or parent not in names:
            continue
        if child == top:
            # turned toward the top (_rows_toward_base), a row still into
            # it closes a loop of rows
            if say is not _quiet:
                _report.note(
                    "corrected",
                    f"joint config '{parent}->{child}' closes a cycle "
                    f"({child} is the root of the rows); skipped")
            continue
        # a row turned around to reach the base (_rows_toward_base): its
        # child as written, through whose origin a default axis runs
        row_child = parent if d.get("reversed") else child
        if child in _parent_chain(parent_of, parent):
            # two entries that resolve to opposite directions between the
            # same components -- e.g. both ends of a sub-assembly kept whole
            # -- would make the parent pointers loop; the first one stands
            if say is not _quiet:
                _report.note(
                    "corrected",
                    f"joint config '{parent}->{child}' closes a cycle "
                    f"({child} is already an ancestor of {parent}); "
                    "skipped")
            continue
        jtype = d.get("type", "fixed")
        rec = row_record(adjacency, by_name[child], by_name[parent], jtype)
        lj = rec.get("limit_joint")
        ax = None
        if d.get("axis_dir"):
            # explicit direction wins; a point is optional (default: child origin)
            pt = (np.asarray(d["axis_point"], float) if d.get("axis_point")
                  else by_name[row_child].world[:3, 3].copy())
            ax = (pt, np.asarray(d["axis_dir"], float))
        else:
            ax = _row_axis(rec, jtype, by_name[child], by_name[parent])
            if ax is None:
                # an end bound to an expanded sub-assembly whose parts
                # carry the joint only together (_bind_expanded)
                ax = d.get("bound_axis")
            if d.get("axis_point") and is_single_dof(jtype):
                ax = _row_axis_point(d, ax, jtype, child, parent)
        if is_single_dof(jtype) and _cad_lock(rec):
            _say_lock_override(d, jtype, ax, parent, child, say)
        if jtype == "planar":
            if ax is None:
                ax = _planar_mate_axis(rec)
            point, normal = ax if ax is not None else (
                by_name[child].world[:3, 3], np.array([0.0, 0.0, 1.0]))
            normal = np.asarray(normal, float)
            norm = float(np.linalg.norm(normal))
            if normal.shape != (3,) or not np.isfinite(norm) or norm <= 1e-12:
                raise ValueError(f"{parent}->{child}: planar axis_dir needs a finite non-zero 3-vector")
            if point is None:
                point = by_name[child].world[:3, 3]
            ax = (point, normal / norm)
        elif jtype == "floating":
            ax = None
        follows_child = bool(not d.get("axis_dir") and lj
                             and jtype == lj["type"] and lj.get("ref"))
        parent_of[child] = parent
        lo = d.get("lower"); up = d.get("upper")
        # the ranges other sources give this pair, in the row's sense: an
        # end of the row that restates one keeps its origin
        # (jointcfg.row_range_origin)
        known = list(d.get("known_ranges") or ())
        mimic = d.get("mimic")
        # what the SW2URDF add-in states for this joint, in the row's sense
        source = dict(d.get("source") or {})
        safety, calibration = d.get("safety"), d.get("calibration")
        # turned around with the axis kept, the same motion is at -q: the
        # row's values are converted as the editor's make-root converts
        # them in the file (JointsDoc.reverse_sense; the followers' mimic
        # in _resign_reversed_followers), unless the axis turns with the
        # ends (a limit mate's, oriented for the child)
        sense_reversed = bool(d.get("reversed") and not follows_child)
        if sense_reversed:
            lo, up = (None if up is None else -up,
                      None if lo is None else -lo)
            known = [turned_range(k, ("lower", "upper")) for k in known]
            mimic = _negated_mimic(mimic, follower=False)
            source["mimic"] = _negated_mimic(source.get("mimic"),
                                             follower=False)
            safety = turned_range(safety, SAFETY_RANGE)
            calibration = turned_range(calibration, CALIBRATION_RANGE)
        own_range = lo is not None or up is not None
        limit_source = "joint config" if own_range else None
        declared = {}
        # a limit carried here from an excluded part is checked against this
        # joint's axis by _carry_limits, like one from a folded part
        pair_limit = bool(lj and jtype == lj["type"] and not lj.get("carried"))
        if pair_limit:
            _, olo, ohi = _oriented_limit(lj, by_name[child], by_name[parent])
            known.append({"lower": olo, "upper": ohi,
                          "origin": limit_joint_end(lj),
                          "source": f"limit mate {lj.get('mate') or ''}"
                          .strip()})
            # a declared joint's actuator limits and mimic fill what the row
            # leaves out, as its range does
            declared = _declared_physics(lj)
        row_ends = (lo, up)
        lo, up, origin, filled = _row_range(
            lo, up, known, bool(d.get("flip_axis")))
        if filled:
            limit_source = " + ".join(
                (["joint config"] if own_range else []) + filled)

        # the row's effort / velocity / mimic, else the source's
        stated_values, source_stated = over_source(
            {"effort": d.get("effort"), "velocity": d.get("velocity"),
             "mimic": mimic}, source, declared)
        effort, velocity = stated_values["effort"], stated_values["velocity"]
        # each file's 0 (jointcfg.blank_limits), a source's only where the
        # row gives no value of its own
        row_zeros = blank_limits(d)
        source_zeros = tuple(k for k in blank_limits(source)
                             if d.get(k) is None or k in row_zeros)
        mimic = stated_values["mimic"]
        # Carry the classifier's reason through even though the CONFIG decided
        # the type: the editor uses it to flag the joints a human should still
        # look at, and without it a configured build (which is every build once
        # a package has a joints.yaml) reports nothing at all.  Say so when the
        # config disagrees -- that is the user's own decision, not a guess.
        note = None
        if rec:
            try:
                inferred, _iax, inote = mate_relation(rec).joint
            except Exception as e:      # any failure of the inference
                # the config decides the type anyway; the note says the
                # inference could not run instead of saying nothing
                inferred = None
                inote = f"inference failed ({type(e).__name__}: {e})"
            note = inote
            if inferred and inferred != jtype:
                note = ((note + "; ") if note else "") + \
                    f"config sets {jtype} (inference said {inferred})"
        # the joint keeps the id its row spells, also when the row is turned
        # around (as the editor's JointsDoc.reverse_row pins it), so
        # joint_names:, a mimic of it and the URDF name stay with it
        identity = _directed_identity(d, by_name)
        name = d.get("name") or identity.key
        if d.get("older_ranges") and say is not _quiet:
            _say_older_range(name, row_ends, bool(d.get("flip_axis")),
                             known, say)
        blank.extend((name, zeros, where) for where, zeros in
                     (("row", row_zeros), ("source", source_zeros)) if zeros)
        edge_info[(child, parent)] = {
            "name": name,
            "identity": identity,
            "reversed": bool(d.get("reversed")),
            "type": jtype, "axis": ax, "note": note,
            "axis_follows_child": follows_child,
            "row": d.get("row"),
            # a point the user wrote is where the frame goes, verbatim
            "axis_point_given": bool(d.get("axis_point") and (
                d.get("axis_dir") or is_single_dof(jtype))),
            "flip_axis": bool(d.get("flip_axis")),
            "limits_given": (d.get("lower") is not None
                             or d.get("upper") is not None),
            "limit_source": limit_source,
            "range_origin": origin,
            "lower": placeholder_range(jtype)[0] if lo is None else lo,
            "upper": placeholder_range(jtype)[1] if up is None else up,
            "mimic": mimic,
            "sense_reversed": sense_reversed,
            "effort": effort, "velocity": velocity,
            "source_stated": source_stated,
            "dynamics": d.get("dynamics"), "safety": safety,
            "calibration": calibration}
    if blank and say is not _quiet:
        _report.note("inferred", blank_limits_note(blank))
    # Mirror / sibling fallback: a joint whose child got no axis (a SolidWorks
    # mirror-feature copy, or a wheel mated only by coincident planes) inherits
    # its mated twin's axis.  The config already supplies the joint TYPE here, so
    # only the axis is filled (inherit_type left off).  A twin lends the
    # axis its mates give even when its row keeps none (a floating row), so
    # that its type does not decide whether the others move.
    _mirror_axis_fallback(comps, edge_info, sources={
        (ch, pa): _lent_axis(row_record(adjacency, by_name[ch], by_name[pa],
                                        info["type"]),
                             info, by_name[ch], by_name[pa])
        for (ch, pa), info in edge_info.items()})
    # A movable joint the user asked for that STILL has no axis -- no CAD mate
    # (or a fully-constrained DISTANCE-locked one) and no mirror twin -- defaults
    # to world +Z through the child origin, so flipping a joint to prismatic /
    # revolute actually MOVES instead of silently snapping back to fixed.  Point
    # it with axis_dir (e.g. [0,1,0]).  EXCEPT a part whose same-part twin DID
    # resolve an axis: that one was left axis-less on purpose (ambiguous mirror).
    # The evidence is another instance's; the child's own mates are not.
    axed_by_part = {}
    for (ch, pa), info in edge_info.items():
        if by_name.get(ch) and by_name[ch].part_path and _cad_gave_axis(
                row_record(adjacency, by_name[ch], by_name[pa],
                           info["type"]), info):
            axed_by_part.setdefault(by_name[ch].part_path, set()).add(ch)
    for (child, parent), info in edge_info.items():
        if is_single_dof(info["type"]) and info.get("axis") is None:
            cp = by_name[child].part_path
            if cp and axed_by_part.get(cp, set()) - {child}:
                continue                      # ambiguous mirror twin -- leave it
            # through the child the row names (turned around: the parent)
            at = by_name[parent if info.get("reversed") else child]
            info["axis"] = (at.world[:3, 3].copy(),
                            np.array([0.0, 0.0, 1.0]))
            # said once the carried limits are in: one may give the axis
            info["axis_defaulted"] = True
    # flip_axis: reverse the joint's + direction (the editor's `f`).  Applied
    # to the axis itself, last, so every consumer -- the URDF <axis>, the
    # loop-closure relay -- sees one direction.  Limits and mimic written in
    # the config are already in the flipped sense (the editor converts them
    # when it toggles the flag); travel the build derived itself (a limit
    # mate, the +/-pi default) is converted here.
    for info in edge_info.values():
        if info.get("flip_axis") and info.get("axis") is not None:
            pt, ax_dir = info["axis"]
            info["axis"] = (pt, -np.asarray(ax_dir, float))
            if not info.get("limits_given"):
                info["lower"], info["upper"] = -info["upper"], -info["lower"]
                info["range_origin"] = turned_origin(info.get("range_origin"))
    if not riders:
        _say_defaulted_axes(edge_info, say)
        return parent_of, edge_info
    # a part no row names is fixed to its parent (_unlisted_parents)
    for name, parent in _unlisted_parents(comps, adjacency, base, parent_of,
                                          edge_info, say).items():
        parent_of[name] = parent
        edge_info[(name, parent)] = {"type": "fixed", "axis": None,
                                     "lower": None, "upper": None}
    _carry_limits(adjacency, parent_of, edge_info, by_name, say=say)
    _say_defaulted_axes(edge_info, say)
    return parent_of, edge_info


def _lent_axis(rec, info, child, parent):
    """The axis a configured edge's child lends its same-part twins in
    :func:`_mirror_axis_fallback`: the edge's own axis, else -- when the
    CAD gave it one (:func:`_cad_gave_axis`) and the row keeps none, as a
    floating row does -- the axis the mates give (:func:`_row_axis`).

    Parameters
    ----------
    rec : dict
        The pair's mate edge record.
    info : dict
        The edge's ``edge_info`` entry.
    child, parent : Component
        The edge's ends.

    Returns
    -------
    tuple or None
        ``(point, direction)``, or None when the child lends no axis.
    """
    if info.get("axis") is not None:
        return info["axis"]
    if not _cad_gave_axis(rec, info):
        return None
    return _row_axis(rec, info["type"], child, parent)


def _cad_gave_axis(rec, info):
    """Whether the CAD gave this edge's child an axis.

    The one test of "a same-part twin got its axis from the CAD", which
    makes an axis-less twin an ambiguous mirror copy left without the +Z
    default.  It is a fact of the pair's mates: a limit mate or declared
    joint, a CAD reference axis, the concentric mate axis or the axis the
    mate geometry leaves free (:attr:`MateRelation.has_axis`, the sources
    :func:`_row_axis` reads) -- whatever the row's type, so that an edit of
    one twin's type cannot turn the other twin's joint fixed or movable.
    Nothing of the row counts: not the type, not a direction the user
    wrote in ``axis_dir`` (a twin with a CAD axis and an ``axis_dir`` still
    counts), not a planar joint's normal (often the invented +Z), not the
    axis a row bound to an expanded sub-assembly got (its parts' mates are
    read for a movable row only).

    An axis the child inherited from its own same-part twin through
    :func:`_mirror_axis_fallback` counts as from the CAD too: it is that
    part's axis carried into this pose.

    Parameters
    ----------
    rec : dict
        The pair's mate edge record (empty when the pair has no mate).
    info : dict
        The edge's ``edge_info`` entry of the configured tree.

    Returns
    -------
    bool
    """
    return bool(info.get("mirrored_axis")) or (
        bool(rec) and mate_relation(rec).has_axis)


def _say_lock_override(d, jtype, ax, parent, child, say):
    """Stop or warn on a movable row across a pair a CAD LOCK mate holds.

    The LOCK leaves the pair no motion, so its mates give no axis: without
    an ``axis_dir`` the joint would turn or slide about the world +Z
    default, which nothing in the CAD says.  With one, or with an axis from
    the pair's other mates, the row overrides the LOCK, and the build says
    so in the report.

    Parameters
    ----------
    d : dict
        The row.
    jtype : str
        Its movable joint type.
    ax : tuple or None
        The axis the row got so far.
    parent, child : str
        The ends, as the tree has them.
    say : callable
        The tree's ``print``; :func:`_quiet` in a probe build.

    Raises
    ------
    ConfigError
        When the row has no axis of its own and the mates give none.
    """
    if d.get("reversed"):
        parent, child = child, parent
    held = (f"joint config '{parent}->{child}' makes a {jtype} joint, but a "
            f"LOCK mate holds '{parent}' and '{child}' rigid in the CAD")
    if ax is None:
        raise _config_error(
            f"{held}, so no mate gives the joint an axis -- remove the row, "
            "make it fixed, or give an explicit axis_dir to override the "
            "LOCK on purpose")
    if say is _quiet:
        return
    source = ("the row's axis_dir" if d.get("axis_dir")
              else "the axis of the pair's other mates")
    _report.note("cad", f"{held}; the LOCK is overridden: the joint takes "
                 f"{source}", subject=f"{parent}->{child}")


def _say_defaulted_axes(edge_info, say):
    """Note each configured movable joint left on the world +Z default.

    Parameters
    ----------
    edge_info : dict
        The tree's joints (``axis_defaulted`` marks the default).
    say : callable
        Prints a line.
    """
    for (child, parent), info in edge_info.items():
        if info.get("axis_defaulted"):
            say(f"      note: {parent}->{child} {info['type']}: no CAD axis, "
                f"defaulting to world +Z (set axis_dir to change)")


def _carry_limits(adjacency, parent_of, edge_info, by_name, say=print):
    """Give movable joints the limit mates between their links.

    A limit mate between two components reaches the joint that now joins the
    links holding them: one side was excluded and moved to its rigid host
    (see :func:`_attach_limit_joints`), or was folded by fixed joints into the
    link of a joint's parent or child (#72), as parts screwed on either side
    of a slide are in the automatic tree too (#686).  The joint takes the
    travel when its type matches and its axis is parallel to the mate's
    (:func:`_carried_limit_misfit`); a reversed axis flips the sign.  A joint
    with limits in the config keeps them.  Each carried limit is logged with
    its source.

    Parameters
    ----------
    adjacency : dict
        The mate graph (its ``limit_joint`` records).
    parent_of : dict
        Child component name -> parent component name.
    edge_info : dict
        ``(child, parent)`` -> joint info; updated in place.
    by_name : dict
        Component name -> Component.
    say : callable
        Prints a line.
    """
    def link_of(name):
        seen = set()
        while name in parent_of and name not in seen:
            seen.add(name)
            info = edge_info.get((name, parent_of[name]))
            if info is None or info["type"] != "fixed":
                break
            name = parent_of[name]
        return name

    limits = sorted(((tuple(sorted(key)), rec["limit_joint"])
                     for key, rec in adjacency.items()
                     if len(key) == 2 and rec.get("limit_joint")
                     and rec["limit_joint"].get("lower") is not None
                     and rec["limit_joint"].get("upper") is not None),
                    key=lambda kv: kv[0])
    for (child, parent), info in sorted(edge_info.items()):
        if not has_range(info["type"]):
            continue
        # a row's own range (no limit mate of the pair) keeps its values; an
        # end that is the carried mate's, as the build wrote it, is the
        # mate's restated (jointcfg.row_range_origin)
        restated = info.get("limit_source") == "joint config"
        # a joint whose only range is its own pair's limit mate meets the
        # carried ones; a range a person wrote in joints.yaml wins
        own_mate = (bool(info.get("limit_source"))
                    and not restated and not info.get("limits_given")
                    and str(info["limit_source"]).startswith("limit mate"))
        if info.get("limit_source") and not restated and not own_mate:
            continue
        pl = link_of(parent)
        found = []
        for pair, lj in limits:
            links = [link_of(x) for x in pair]
            if set(links) != {child, pl} or child == pl:
                continue
            if own_mate and set(pair) == {child, parent}:
                continue    # the joint's own mate, already its range
            mate = lj.get("mate") or " <-> ".join(pair)
            if lj["type"] != info["type"]:
                if not restated:
                    say(f"      note: {parent}->{child}: limit mate {mate} "
                        f"is {lj['type']}, the joint is {info['type']}; "
                        "not carried")
                continue
            side = links.index(child)
            (pt, d), lo, up = _oriented_limit(lj, by_name[pair[side]],
                                              by_name[pair[1 - side]])
            if restated and (info.get("axis") is None
                             or info.get("axis_defaulted")):
                continue
            if info.get("axis") is None or info.get("axis_defaulted"):
                info["axis"] = (pt, -d if info.get("flip_axis") else d)
                info.pop("axis_defaulted", None)
            why = _carried_limit_misfit(lj["type"], d, info["type"],
                                        info["axis"])
            if why:
                if not restated:
                    say(f"      note: {parent}->{child}: limit mate {mate} "
                        f"{why}; not carried")
                continue
            lo, up = float(lo), float(up)
            reversed_axis = _axis_cos(info["axis"][1], d) < 0
            if reversed_axis:
                lo, up = -up, -lo
            via = f"; {lj['carried']}" if lj.get("carried") else ""
            found.append({"lower": lo, "upper": up, "mate": mate,
                          "origin": range_end(RANGE_LIMIT_MATE, mate),
                          "source": (f"limit mate {mate} carried"
                                     f"{' (axis reversed)' if reversed_axis else ''}"
                                     f"{via}")})
        if not found:
            continue
        if restated:
            known = [{k: f[k] for k in ("lower", "upper", "origin")}
                     for f in found]
            stated = row_range_origin(info["lower"], info["upper"], known)
            for end in ("lower", "upper"):
                if info["range_origin"][end]["source"] == RANGE_CONFIG:
                    info["range_origin"][end] = stated[end]
                elif is_placeholder_end(info["range_origin"], end):
                    # an end the row leaves to the CAD (the template
                    # writes a carried mate's end as a comment): where
                    # every carried mate allows, as _meet_limits meets them
                    pick = max if end == "lower" else min
                    f = pick(found, key=lambda f: f[end])
                    info[end] = float(f[end])
                    info["range_origin"][end] = dict(f["origin"])
            continue
        _meet_limits(parent, child, info, found, own_mate, say)


def _meet_limits(parent, child, info, found, own_mate, say):
    """Set ``info``'s range to the intersection of its limit mates.

    Every limit mate on a joint holds in SolidWorks at once, so the joint
    moves only where all allow: the highest lower end and the lowest upper
    end, each end keeping the origin of the mate it came from.  The joint's
    own pair's mate (``own_mate``) comes first, then the carried ones in
    ``found`` (name order); one that has nothing in common with the range
    met so far is warned about, naming the mates, and left out, so the
    joint's own range stays.

    Parameters
    ----------
    parent, child : str
        The joint's ends, for the log.
    info : dict
        The joint's info; ``lower``, ``upper``, ``range_origin`` and
        ``limit_source`` are updated in place.
    found : list of dict
        The carried mates: ``lower``, ``upper``, ``mate``, ``origin`` (a
        range_end) and ``source`` (its log text).
    own_mate : bool
        Whether ``info`` already holds its own pair's limit mate.
    say : callable
        Prints a line.
    """
    ends = {"lower": None, "upper": None}
    origin = {"lower": None, "upper": None}
    sources, names = [], []
    if own_mate:
        own_origin = info.get("range_origin") or {}
        for end in ("lower", "upper"):
            o = own_origin.get(end) or {}
            if o.get("source") == RANGE_LIMIT_MATE:
                ends[end], origin[end] = float(info[end]), dict(o)
        sources.append(info["limit_source"])
        names.append(info["limit_source"])
    for f in found:
        lo = f["lower"] if ends["lower"] is None else max(ends["lower"],
                                                          f["lower"])
        up = f["upper"] if ends["upper"] is None else min(ends["upper"],
                                                          f["upper"])
        if lo > up:
            say(f"      warning: {parent}->{child}: limit mate {f['mate']} "
                f"({f['lower']} .. {f['upper']}) has nothing in common with "
                f"{' + '.join(names)} ({ends['lower']} .. {ends['upper']}); "
                "not carried")
            continue
        for end, value in (("lower", lo), ("upper", up)):
            if ends[end] is None or value != ends[end]:
                origin[end] = dict(f["origin"])
            ends[end] = value
        sources.append(f["source"])
        names.append(f"limit mate {f['mate']}")
    if len(sources) == (1 if own_mate else 0):
        return
    for end in ("lower", "upper"):
        if ends[end] is not None:
            info[end] = ends[end]
            info["range_origin"][end] = origin[end]
    info["limit_source"] = " + ".join(sources)
    say(f"      limits {parent}->{child}: {info['lower']} .. "
        f"{info['upper']} from {info['limit_source']}")

# How far (metres) along a hinge's axis, from the axis point it was given, an
# unmated part on that axis is still its pin: a hinge is a few centimetres
# wide, while the axis line runs on through the rest of the robot.
_PIN_REACH = 0.05


def _mate_bonds(comps, adjacency, base_name, parent_of, edge_info):
    """The rigid mate bonds :func:`_unlisted_riders` walks, and the pins.

    A bond is a mate pair that is no configured joint, with a mate that
    pins a position (no orientation-only or coupling mate alone) and not
    only a configured hinge's bearing -- or any pair a fastener joins.  A
    pin (see :func:`_unlisted_riders`) has no bond.  A pair on a hinge's
    axis whose mates lock the turn (a keyed pulley, see
    :meth:`~.mate_relation.MateRelation.locks_turn`) is no bearing but a
    keyed bond, which the walk takes only for parts no bond placed.

    Parameters
    ----------
    comps : list of Component
    adjacency : dict
        ``frozenset((a, b))`` -> adjacency record.
    base_name : str
        The root's name (never a pin).
    parent_of : dict
        child -> parent of the configured joints.
    edge_info : dict
        ``(child, parent)`` -> joint info of the configured joints.

    Returns
    -------
    tuple of (dict, dict, dict)
        ``{name: [bonded names]}``, ``{pin name: its hinge's parent}`` and
        ``{name: [keyed names]}``.
    """
    names = {c.name for c in comps}
    # made once: every pair below is tested against all of them
    axes = JointAxes(info["axis"] for info in edge_info.values()
                     if is_rotary(info["type"])
                     and info.get("axis") is not None)
    listed = {frozenset(k) for k in edge_info}
    by_name = {c.name: c for c in comps}
    hinges = [(parent, info["axis"]) for (_child, parent), info
              in sorted(edge_info.items())
              if is_rotary(info["type"])
              and info.get("axis") is not None]

    def hinge_of(name):
        """The parent of the configured hinge whose axis ``name`` sits on."""
        if name in parent_of or name == base_name:
            return None
        p = by_name[name].world[:3, 3]
        for parent, (q, d) in hinges:
            d = np.asarray(d, float) / np.linalg.norm(d)
            v = p - np.asarray(q, float)
            along = float(v @ d)
            if (not clearly_below(_PIN_REACH, abs(along))
                    and not clearly_below(_BEARING_RADIAL_TOL,
                                  float(np.linalg.norm(v - along * d)))):
                return parent
        return None

    # a part held by nothing but one LOCK to its sub-assembly's ground (the
    # ground is LOCKed to every other fixed part, so it never qualifies)
    holds = {}
    for key, rec in adjacency.items():
        if len(key) != 2 or not key <= names:
            continue
        lock = set(rec.get("types") or []) == {"LOCK"}
        for n in key:
            holds.setdefault(n, []).append(lock)
    pins, keyed = {}, {}
    for n, kinds in holds.items():
        if kinds == [True]:
            parent = hinge_of(n)
            if parent is not None:
                pins[n] = parent
    bonds = {}
    for key, rec in adjacency.items():
        if len(key) != 2 or key in listed or not key <= names:
            continue
        if key & pins.keys():
            continue
        a, b = edge_ends(key)
        if not rec.get("fastener"):
            relation = mate_relation(rec)
            if not relation.positional:
                continue
            if relation.is_bearing_of(axes):
                if relation.locks_turn():
                    keyed.setdefault(a, []).append(b)
                    keyed.setdefault(b, []).append(a)
                continue
        bonds.setdefault(a, []).append(b)
        bonds.setdefault(b, []).append(a)
    return bonds, pins, keyed


def _unlisted_riders(comps, adjacency, base, parent_of, edge_info):
    """Parents for unlisted parts that ride a configured movable joint.

    A config may list only the joints that move -- each servo's case -> horn
    -- and leave the bolted parts out.  Fixing those to the base gives a star:
    the horn turns alone and the leg it carries stays put.  Instead, walk from
    the base through the configured edges and the rigid mate bonds (any mate
    pair except orientation-only ones and the configured joints' own
    bearings); an unlisted part reached only after crossing a configured
    movable joint is fixed to the part it was reached from.  Parts reached
    without crossing one keep the base, as before.

    A part with no mate at all, only fixed in place in its sub-assembly (a
    single LOCK to that sub-assembly's ground, which names the ground, not
    what holds the part), is a hinge's pin when it sits on a configured
    hinge's axis next to the hinge, and rides the hinge's parent side.
    Bearings are never walked: a frame tube that a shaft runs through sits on
    the shaft's axis too and must not turn with it, and the parts of a servo
    modelled as a sub-assembly carry the chain through their own mates.

    A hidden part kept only to hold visible parts (see
    :func:`_hidden_anchors`) that nothing above reaches rides the parts it
    is mated to, bearings included, when every one of them rides a
    configured movable joint (see :func:`_supports_ride_their_parts`).

    Parameters
    ----------
    comps : list of Component
        All components.
    adjacency : dict
        ``frozenset((a, b))`` -> adjacency record.
    base : Component
        The root.
    parent_of : dict
        child -> parent of the configured joints.
    edge_info : dict
        ``(child, parent)`` -> joint info of the configured joints.

    Returns
    -------
    dict
        unlisted component name -> its new parent.
    """
    names = {c.name for c in comps}
    kids = {}
    for child, parent in parent_of.items():
        kids.setdefault(parent, []).append(child)
    bonds, pins, keyed = _mate_bonds(comps, adjacency, base.name, parent_of,
                                     edge_info)

    seen = {base.name, *pins}
    rides = {base.name: False}
    found = {}

    def walk(queue, links=bonds):
        while queue:
            u = queue.pop(0)
            for c in sorted(kids.get(u, ())):
                if c in seen:
                    continue
                seen.add(c)
                info = edge_info.get((c, u)) or {}
                rides[c] = rides[u] or info.get("type") != "fixed"
                queue.append(c)
            for m in sorted(links.get(u, ())):
                if m in seen or m in parent_of or m == base.name:
                    continue
                seen.add(m)
                rides[m] = rides[u]
                if rides[m]:
                    found[m] = u
                queue.append(m)

    walk([base.name])
    if keyed:
        # a part keyed onto a configured hinge's axis (its bore on the axis,
        # its turn locked by a key or a flat) rides what it is keyed to, when
        # no other bond placed it: a CAD that locks a hinge at its saved
        # angle keys the hinge's own bearings too, and those must not carry
        # the turning side onto the fixed one
        links = {n: sorted({*bonds.get(n, ()), *keyed.get(n, ())})
                 for n in {*bonds, *keyed}}
        walk(sorted(n for n in seen if n in rides), links)
    # a hidden support no row names waits until the rest is placed
    supports = {c.name for c in comps
                if c.hidden_support and c.name != base.name
                and c.name not in parent_of and c.name not in kids}

    def from_roots(roots):
        for root in sorted(roots):
            if root not in seen:
                seen.add(root)
                rides[root] = False
                walk([root])

    # a configured joint whose parent the base does not reach still carries
    # what its child holds
    from_roots(n for n in names if n != base.name and n not in parent_of
               and n not in supports)
    _supports_ride_their_parts(comps, adjacency, supports, seen, rides,
                               found, walk)
    from_roots(supports)
    # a pin rides its hinge's parent side
    for n, parent in sorted(pins.items()):
        if rides.get(parent):
            found[n] = parent
    return found


def _unlisted_parents(comps, adjacency, base, parent_of, edge_info,
                      say=print):
    """The parent each part no ``joints:`` row names is fixed to.

    joints.yaml is the kinematic tree, so such a part does not move; it is
    fixed to its parent, the part the CAD hangs it on.  That is the part
    :func:`_unlisted_riders` reaches it from across a configured movable
    joint (a bolted bracket rides the horn it is screwed to), else its
    parent in the tree the build makes without a config
    (:func:`~.tree._auto_parent_map`) when the CAD lets the part move
    against it, so that a part added to the CAD after joints.yaml was
    written hangs where the CAD puts it and not on the base.  A part rigid
    in the CAD that the walk does not carry is fixed to the base.  A part
    the CAD connects to nothing stays on the base, and so
    does one whose automatic joint moves and whose automatic parent moves
    in the configured tree: nothing rigid carries it (bearings are never
    walked, as in :func:`_unlisted_riders`).

    A parent is taken only once it hangs in the tree itself (the base, a
    row's child, or a part already placed here), so a parent never ends
    below its child; a part whose automatic parent does not hang yet takes
    the nearest automatic ancestor that does, and the base when none does.

    The build says how many parts no row names and, for each one the CAD
    lets move against its automatic parent, that motion and how to keep it.

    Parameters
    ----------
    comps : list of Component
    adjacency : dict
        ``frozenset((a, b))`` -> adjacency record.
    base : Component
        The root.
    parent_of : dict
        child -> parent of the configured joints.
    edge_info : dict
        ``(child, parent)`` -> joint info of the configured joints.
    say : callable
        Prints a line.

    Returns
    -------
    dict
        unlisted component name -> its parent.
    """
    unlisted = [c.name for c in comps
                if c.name != base.name and c.name not in parent_of]
    if not unlisted:
        return {}
    riders = _unlisted_riders(comps, adjacency, base, parent_of, edge_info)
    # the automatic tree is rooted at the base; a part list without it (a
    # partial tree a caller probes) has none, and its parts keep the base
    auto_parent, auto_info = (
        _auto_parent_map(comps, adjacency, base, quiet=True)
        if any(c.name == base.name for c in comps) else ({}, {}))
    placed = {}

    def hangs(name):
        seen = set()
        while name != base.name:
            if name in seen:
                return False
            seen.add(name)
            name = parent_of.get(name) or placed.get(name)
            if name is None:
                return False
        return True

    def settle(pick):
        changed = True
        while changed:
            changed = False
            for n in unlisted:
                if n in placed:
                    continue
                p = pick(n)
                if p is not None and hangs(p):
                    placed[n] = p
                    changed = True

    def ancestor(n):
        seen = {n}
        p = auto_parent.get(n)
        while p is not None and p not in seen:
            if hangs(p):
                return p
            seen.add(p)
            p = auto_parent.get(p)
        return None

    def moves(name):
        """Whether ``name`` turns or slides against the base in the tree
        so far (a configured movable joint on its way down)."""
        seen = set()
        while name != base.name and name not in seen:
            seen.add(name)
            p = parent_of.get(name)
            if p is not None and (edge_info.get((name, p)) or {}).get(
                    "type", "fixed") != "fixed":
                return True
            name = p or placed.get(name)
            if name is None:
                return False
        return False

    def cad_parent(n):
        p = auto_parent.get(n, base.name)
        if not hangs(p):
            return None                       # asked again once it hangs
        jointed = (auto_info.get((n, p)) or {}).get("type",
                                                    "fixed") != "fixed"
        if jointed and moves(p):
            # joined to a moving link only by a joint no row keeps (a tube
            # a driven shaft turns in): nothing carries it, as the walk
            # that never crosses a bearing says too
            return base.name
        # a part rigid in the CAD keeps what the walk gave it (the base);
        # one the CAD lets move hangs where its joint is, so that a row (or
        # the editor's edit) for it joins the CAD's parts
        return p if jointed else base.name

    settle(lambda n: riders.get(n) or cad_parent(n))
    settle(ancestor)
    for n in unlisted:
        placed.setdefault(n, base.name)
    _say_unlisted(unlisted, riders, placed, auto_parent, auto_info, say)
    # in the parts' order, not the order they were placed in: the joints are
    # written in it
    return {n: placed[n] for n in unlisted}


def _say_unlisted(unlisted, riders, placed, auto_parent, auto_info, say):
    """Tell which parts no row names and which of them the CAD moves.

    One line for them all (screws and brackets rigid in the CAD need no
    line each), then one warning per part whose joint in the automatic
    tree moves: its type, between which parts, and what to do.

    Parameters
    ----------
    unlisted : list of str
        The parts no row names.
    riders : dict
        Those :func:`_unlisted_riders` hung on a moving part.
    placed : dict
        part -> the parent it is fixed to.
    auto_parent, auto_info : dict
        The automatic tree (:func:`~.tree._auto_parent_map`).
    say : callable
        Prints a line.
    """
    if say is _quiet:
        return
    shown = ", ".join(sorted(unlisted)[:5])
    more = f", ... ({len(unlisted) - 5} more)" if len(unlisted) > 5 else ""
    say(f"      config: {len(unlisted)} part(s) no joints.yaml row names "
        f"do not move ({shown}{more}); "
        f"{len(riders)} of them ride a configured joint through their mates")
    for n in sorted(unlisted):
        p = auto_parent.get(n)
        jtype = (auto_info.get((n, p)) or {}).get("type")
        if p is None or jtype in (None, "fixed"):
            continue
        _report.note(
            "cad", f"'{n}' has no joints.yaml row, but the CAD makes it a "
            f"{jtype} joint {p}->{n}; it is built fixed to '{placed[n]}' -- "
            f"add a row (parent: {p}, child: {n}, type: {jtype}) or set its "
            "type in the editor to let it move", subject=n)


def _supports_ride_their_parts(comps, adjacency, supports, seen, rides,
                               found, walk):
    """Hang hidden supports on the moving parts they hold.

    A hidden part is kept as a frame only because visible parts hang on it
    (:func:`_hidden_anchors`), so a config written before it was kept has
    no row for it, and the parts it holds often turn on it -- a bearing on
    a hidden axle -- so no rigid bond reaches it.  Fixed to the base, a
    support of parts deep in a moving chain turns their mates into loop
    closures across the whole chain, and becomes the part of its
    sub-assembly closest to the base, which a frame drawn in the
    sub-assembly then lands on.  It has no geometry of its own to stay
    put with, so it rides the part it is mated to (the nearest one, by
    origin), but only when every part it is mated to rides a configured
    movable joint: one part on the base side keeps it on the base.  A
    support whose parts are other supports waits for them.

    Parameters
    ----------
    comps : list of Component
        All components.
    adjacency : dict
        ``frozenset((a, b))`` -> adjacency record.
    supports : set of str
        Hidden supports no row names.
    seen, rides, found : set, dict, dict
        :func:`_unlisted_riders`' walk state: placed parts, whether each
        rides a movable joint, and unlisted part -> new parent (updated).
    walk : callable
        :func:`_unlisted_riders`' walk, to carry what a support holds.
    """
    by_name = {c.name: c for c in comps}
    mated = {}
    for key, rec in adjacency.items():
        if len(key) != 2 or not key & supports or not key <= by_name.keys():
            continue
        if not rec.get("fastener") and not mate_relation(rec).positional:
            continue
        a, b = edge_ends(key)
        mated.setdefault(a, set()).add(b)
        mated.setdefault(b, set()).add(a)
    changed = True
    while changed:
        changed = False
        for n in sorted(supports - seen):
            others = mated.get(n)
            if not others or not all(rides.get(m) for m in others):
                continue
            at = by_name[n].world[:3, 3]
            found[n] = pick_min(others, lambda m: (float(np.linalg.norm(
                by_name[m].world[:3, 3] - at)), m))
            seen.add(n)
            rides[n] = True
            walk([n])
            changed = True


_VALID_UP_AXES = ("y", "z")


def _up_axis_matrix(up_axis):
    """The root re-orientation for ``up_axis``: ``z`` turns SolidWorks Y-up
    into Z-up (RPY (-pi/2, 0, 0), as SW2URDF does for "Z is up"); ``y`` keeps
    the CAD frame."""
    return rpy2homogeneous(-np.pi / 2, 0, 0) if up_axis == "z" else np.eye(4)


def _root_turn(up_axis="y", root_rpy=None, root_xyz=None, root_z_offset=0.0):
    """The root frame in the base component's frame: ``up_axis``, then
    ``root_rpy``, then ``root_xyz`` and ``root_z_offset`` in the turned
    frame.

    Returns
    -------
    numpy.ndarray
        4x4.
    """
    turn = _up_axis_matrix(up_axis)
    if root_rpy:
        turn = turn @ rpy2homogeneous(*root_rpy)
    if root_xyz:
        # full origin shift in the (already re-oriented) root frame --
        # the generalisation of root_z_offset, used by the web editor's
        # click-to-align
        T = np.eye(4)
        T[:3, 3] = np.asarray(root_xyz, float)
        turn = turn @ T
    if root_z_offset:
        # slide the root origin along its (already-reoriented) +Z, e.g. onto
        # the connector / protrusion plane so Z=0 sits on that face.
        T = np.eye(4)
        T[2, 3] = root_z_offset
        turn = turn @ T
    return turn


def _root_anchor(base, anchor_frames=None, up_axis="y", root_rpy=None,
                 root_xyz=None, root_z_offset=0.0):
    """The frame of the URDF's root link, in the assembly frame.

    The root is anchored at the base component's own frame, or at the frame
    a SW2URDF config states for it (its CoordSys), honoured verbatim --
    position AND orientation -- so the tree comes out in the frames the
    human authored, the way the classic add-in wrote them.  The root keys
    (:func:`_root_turn`) then turn and shift it.

    Parameters
    ----------
    base : Component
        The root's component.
    anchor_frames : dict, optional
        ``{component name: 4x4}`` authored link frames.
    up_axis, root_rpy, root_xyz, root_z_offset
        The root keys of the joint config.

    Returns
    -------
    numpy.ndarray
        4x4.
    """
    frame = (anchor_frames or {}).get(base.name)
    frame = base.world if frame is None else np.asarray(frame, float)
    return frame @ _root_turn(up_axis, root_rpy, root_xyz, root_z_offset)


def _config_root_turn(config):
    """:func:`_root_turn` of the root keys of joint config ``config``."""
    cfg = config or {}
    up_axis = str(cfg.get("up_axis", "y")).lower()
    if up_axis not in _VALID_UP_AXES:
        raise ValueError(f"up_axis must be 'y' or 'z', got {up_axis!r}")
    return _root_turn(up_axis, cfg.get("root_rpy"), cfg.get("root_xyz"),
                      cfg.get("root_z_offset", 0.0))


def _mirror_plane_frame(comps, config, base_hint, root_anchor):
    """The frame the ``mirror_limbs:`` planes are planes of, in the root
    link's frame; None when it is the root link's frame.

    A plane is a plane of the root frame the joint config's ``base:`` and
    root keys (``up_axis``, ``root_rpy``, ``root_xyz``, ``root_z_offset``)
    give the normal build.  A build rooted elsewhere -- ``--base`` naming
    another part, or a build variant whose ``settings:`` replace those keys
    -- has another root frame, and the same plane of it would put the copy
    somewhere else against the limb it mirrors.

    Parameters
    ----------
    comps : list of Component
    config : dict or None
        The joint config the planes were written for: the normal build's,
        without a variant's ``settings:``.
    base_hint : str or None
        The base this build was asked for (``--base``, else the config's).
    root_anchor : numpy.ndarray
        The root link's frame (4x4, CAD world).

    Returns
    -------
    numpy.ndarray or None
        4x4.

    Raises
    ------
    ConfigError
        When the config's ``base:`` names no part of this build (an excluded
        part, with ``--base`` naming another): the planes have no frame.
    """
    ref = (config or {}).get("base") or base_hint
    found = NameIndex(comps).base_frame(ref) if ref else None
    if found is None:
        if not ref:
            return None
        raise _config_error(
            f"mirror_limbs: its planes are planes of the root frame of base "
            f"{ref!r}, which this build does not have -- build with that "
            "base, or root the config at a part this build keeps")
    frame = (np.linalg.inv(root_anchor) @ found[1]
             @ _config_root_turn(config))
    if np.allclose(frame, np.eye(4), atol=1e-9):
        return None
    return frame


def _finalize_tree(comps, adjacency, base, parent_of, edge_info, root_rpy=None,
                   root_z_offset=0.0, root_xyz=None, anchor_frames=None,
                   anchors_out=None, up_axis="y"):
    """Compute anchors, visual origins and Joint objects from a parent map.

    ``anchors_out`` -- if given -- is updated with the ``{component name: 4x4}``
    anchor frames, the frames every URDF origin on this tree is expressed in
    (callers that place extra frames, e.g. CAD coordinate systems, need them)."""
    by_name = {c.name: c for c in comps}

    # anchor: revolute links anchor a world-aligned frame on the rotation axis;
    # everything else anchors its own component frame.
    # The BASE link (root) is anchored at the base COMPONENT's own frame, so the
    # URDF root coordinate system IS that part's coordinate system (e.g. the
    # screwlock connector = "from_coords" per the NejiNeji convention).  Its
    # mesh then sits at the root origin (visual origin = identity).
    # `up_axis: z` turns it Z-up first; an optional root_rpy then re-orients
    # the root frame (e.g. to put the connector axis on +Z per the convention).
    # The other links of a SW2URDF config are anchored at their authored
    # frames too; links without one keep the world-aligned-on-axis convention.
    anchor_frames = anchor_frames or {}
    anchor = {base.name: _root_anchor(base, anchor_frames, up_axis, root_rpy,
                                      root_xyz, root_z_offset)}
    if getattr(base, "inertial_override", None):
        # an authored inertial is stated in the base's frame before the root
        # keys turn and shift it; it follows them as the visual and joints do
        info = in_frame(base.inertial_override, np.linalg.inv(_root_turn(
            up_axis, root_rpy, root_xyz, root_z_offset)))
        base.inertial_override = {k: info[k]
                                  for k in ("mass", "com", "inertia")}
    for child, parent in parent_of.items():
        info = edge_info.get((child, parent), {"type": "fixed", "axis": None})
        if child in anchor_frames:
            anchor[child] = np.asarray(anchor_frames[child], float).copy()
            continue
        if takes_axis(info["type"]) \
                and info.get("axis") is not None:
            pt, d = info["axis"]
            # The SolidWorks concentric-mate axis point (verified to match SW
            # exactly), only slid ALONG the axis onto the contact plane when
            # a perpendicular coincident mate gives one.  Not projected onto
            # the part origin -- that is misleading for parts whose origin is
            # off their geometry.  An axis_point from the joint config is
            # used as written.
            if (is_rotary(info["type"])
                    and not info.get("axis_point_given")):
                pt = _contact_point_on_axis(
                    row_record(adjacency, by_name[child], by_name[parent],
                               info["type"]), pt, d)
            anchor[child] = rotation_translation2matrix(
                np.eye(3), np.asarray(pt, float))
        else:
            anchor[child] = by_name[child].world.copy()

    if anchors_out is not None:
        anchors_out.update(anchor)

    for c in comps:
        rel = matrix_relative(anchor[c.name], c.world)
        c.visual_xyz, c.visual_rpy = matrix_to_xyz_rpy(rel)

    joints = []
    for child, parent in parent_of.items():
        ch = by_name[child]; pa = by_name[parent]
        rel = matrix_relative(anchor[parent], anchor[child])
        xyz, rpy = matrix_to_xyz_rpy(rel)
        info = edge_info.get((child, parent), {"type": "fixed", "axis": None})
        rec = row_record(adjacency, ch, pa, info["type"])
        jtype = info["type"]
        axis = lower = upper = origin = sw_pt = sw_dir = None
        axis_for_config = False
        if takes_axis(jtype):
            if info.get("axis") is None:
                _report.note("corrected", f"{jtype} {pa.link_name}->{ch.link_name} "
                      f"has no axis; using fixed")
                jtype = "fixed"
            else:
                # an axis the pair's own edge would not give back (a
                # closed-loop slide, a sign the inference flipped): the
                # joints.yaml template must carry it, or reading it back
                # loses or turns the joint.  A CAD reference axis counts
                # only through axis_joints:, which the template does not
                # write, so the row is judged without it
                mates_rec = {k: v for k, v in rec.items()
                             if k != "reference_axis"}
                axis_for_config = not _same_axis(
                    _row_axis(mates_rec, jtype, ch, pa), info["axis"], jtype)
                pt, d = info["axis"]
                d = np.asarray(d, float)
                sw_dir = [round(float(x), 8) for x in d]
                # URDF expresses <axis> in the CHILD (joint) frame.  With the
                # world-aligned anchors that is the document frame verbatim,
                # but an authored CoordSys anchor is rotated -- map into it.
                d_local = anchor[child][:3, :3].T @ d
                axis = [round(float(x), 8) for x in d_local]
                if jtype != "planar":
                    lower = info.get("lower"); upper = info.get("upper")
                    origin = info.get("range_origin")
                sw_pt = [round(float(x), 8) for x in np.asarray(pt, float)]
        if jtype == "fixed":
            # write the WOULD-BE axis (best concentric/mate line) even for
            # fixed joints: URDF consumers ignore <axis> on fixed, but the
            # web editor uses it to show a ghost axis on hover, so "this
            # could rotate here if you un-fix it" stays visible
            cand = info.get("axis") or rec.get("axis")
            if cand is None:
                for g in rec.get("mates") or []:
                    if g.get("dirs"):
                        cand = (None, g["dirs"][0])
                        break
            if cand is not None and cand[1] is not None:
                d = np.asarray(cand[1], float)
                n = float(np.linalg.norm(d))
                if n > 1e-9:
                    # joint axes are expressed in the CHILD anchor frame
                    d_local = anchor[child][:3, :3].T @ (d / n)
                    axis = [round(float(x), 8) for x in d_local]
        # physics sub-elements are meaningful only on movable joints; a joint
        # the config pinned to fixed drops them (URDF ignores them there anyway)
        movable = is_single_dof(jtype)
        joint_name = _edge_joint_id(info, pa.link_name, ch.link_name)
        identity = (info.get("identity")
                    or JointIdentity(pa.link_name, ch.link_name,
                                     info.get("name") or None))
        joints.append(Joint(
            name=joint_name,
            parent=pa.link_name, child=ch.link_name, jtype=jtype,
            xyz=xyz, rpy=rpy, axis=axis, lower=lower, upper=upper,
            range_origin=origin if has_range(jtype) else None,
            computed_over=(info.get("computed_over") if has_range(jtype)
                           else None),
            swings=info.get("swings") if movable else None,
            effort=info.get("effort") if movable else None,
            velocity=info.get("velocity") if movable else None,
            dynamics=info.get("dynamics") if movable else None,
            safety=info.get("safety") if movable else None,
            calibration=info.get("calibration") if movable else None,
            mate_types=rec.get("types", []),
            # a follower that is no one coordinate is reported and its
            # mimic dropped once, for every joint (resolve_mimic_masters)
            mimic=info.get("mimic"),
            source_stated=tuple(info.get("source_stated") or ()),
            sw_axis_point=sw_pt, sw_axis_dir=sw_dir,
            axis_follows_child=bool(info.get("axis_follows_child")),
            sense_reversed=bool(info.get("sense_reversed")),
            row=info.get("row"),
            identity=identity,
            former_names=_written_id(identity, joint_name),
            axis_for_config=axis_for_config,
            config_axis_point=([round(float(x), 9)
                                for x in anchor[child][:3, 3]]
                               if axis_for_config else None),
            geo_note=info.get("note")))
    return joints


def _written_id(identity, joint_name):
    """``Joint.former_names`` of a joint a row made: the row's id as
    written, when its ends now resolve to other links
    (:attr:`~..jointref.JointIdentity.written`), so a ``joint_names:`` key
    written under it still names the joint."""
    written = getattr(identity, "written", None)
    return (written,) if written and written != joint_name else ()


def build_tree(comps, adjacency, base, directed=None, root_rpy=None,
               root_z_offset=0.0, root_xyz=None, closures_out=None,
               anchor_frames=None, anchors_out=None, up_axis="y",
               motors=None):
    """``motors``: what a motor is, as ``assemble.actuator_names`` reads
    it from the config (the keywords of
    :func:`~.hardware.is_actuator_part`); the automatic tree keeps the
    hinges motors turn."""
    if directed:
        # the relations between rigid groups the automatic tree reads, so
        # the rows and the loop closures see the same joints it built
        held_hinges = read_group_relations(comps, adjacency)[-1]
        parent_of, edge_info = _config_parent_map(comps, adjacency, base,
                                                  directed)
        _warn_held_hinges(held_hinges, edge_info)
        # the rows state the couplings; how the four-bars' followers swing
        # is still the linkage's (couple_mimic_ranges)
        _auto_loop_mimic(comps, adjacency, parent_of, edge_info, base,
                         rebuild=True)
    else:
        drive_axes = motor_axes(comps, adjacency, **(motors or {}))
        parent_of, edge_info = _auto_parent_map(comps, adjacency, base,
                                                drive_axes)
        _auto_mimic(comps, adjacency, parent_of, edge_info)
        _auto_loop_mimic(comps, adjacency, parent_of, edge_info, base,
                         drive_axes)
        # a limit mate between parts screwed on either side of a joint gives
        # that joint its travel, as in a configured tree
        _carry_limits(adjacency, parent_of, edge_info,
                      {c.name: c for c in comps})
    # closed-loop data for the runtime-IK relay (hinge in base_link frame, so use
    # the SAME base anchor the URDF root is built on, incl. any root re-orient)
    if closures_out is not None:
        base_anchor = _root_anchor(base, anchor_frames, up_axis, root_rpy,
                                   root_xyz, root_z_offset)
        saved = base.world
        try:
            base.world = base_anchor
            lc = _collect_loop_closures(comps, adjacency, parent_of,
                                        edge_info, base)
        finally:
            base.world = saved
        if lc:
            closures_out.append(lc)
    return _finalize_tree(comps, adjacency, base, parent_of, edge_info,
                          root_rpy=root_rpy, root_z_offset=root_z_offset,
                          root_xyz=root_xyz, anchor_frames=anchor_frames,
                          anchors_out=anchors_out, up_axis=up_axis)
