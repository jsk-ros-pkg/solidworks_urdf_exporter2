"""Joint configuration: a YAML the user edits to pin down the real kinematics.

Auto mate-based detection can only guess (a concentric mate might be a hinge, a
bolt circle, a bearing or a servo output -- indistinguishable from mates alone).
So ``export`` writes a template listing every mate-connected pair with its mate
types and a suggested joint type; edit it and re-run with ``--config``.

The ``joints`` list IS the kinematic tree: each entry's ``parent``/``child``
defines an edge (child moves relative to parent).  Re-wire ``parent``/``child``
to fix the chain (e.g. make the arm a child of the servo horn so it follows the
horn), and set ``type`` per edge.  Components not listed are attached to the
base with a fixed joint.

Format::

    base: KHFS5                       # base/root link (name or substring)
    joints:
      - parent: KRS3300_scale_12
        child:  small_diameter_hornB_2
        type:   revolute              # fixed | revolute | prismatic | continuous | planar | floating
        # lower: -1.57                 # optional limits (rad/m)
        # upper:  1.57
        # axis_point: [x, y, z]        # optional: override world axis point
        # axis_dir:   [x, y, z]        # optional: world axis / planar normal
        # flip_axis: true              # optional: reverse the + direction (the
        #                              # editor's `f`; lower/upper and mimic
        #                              # here are then in the flipped sense)

A planar joint allows two in-plane translations and rotation about its normal.
Use ``axis_dir`` for a document-frame normal. It defaults to the CAD mate axis
or a coincident/distance plane normal when available, and to document +Z
otherwise. ``axis_point`` sets the plane origin when supplied with the normal.
A floating joint has six coordinates and uses the child frame. Neither type
uses scalar limits, mimic or actuators. The web viewer offers individual pose
inputs for their coordinates, in scikit-robot's order: planar ``[u, v, theta]``
moves along x and y turned by the shortest rotation taking z onto the normal
(a half turn about x for a -z normal), then turns about the normal; floating
``[x, y, z, rx, ry, rz]`` translates in the joint frame, then turns about the
moved x, y, then z axes (R = Rx Ry Rz, not URDF rpy order).

ROS 2 descriptions preserve both joint types. KDL-based robot_state_publisher
does not publish their motion: planar is static and floating is skipped.
Scalar ros2_control controllers
exclude them, and the generated Gazebo launch reports them as unsupported by
URDF-to-SDF spawning. The sensor bridge configuration remains available.
MuJoCo package conversion reports an error for these joints instead of
welding them. MuJoCo's separate floating-base option still applies to the root.

The root pose composes the ``up_axis`` rotation first, then ``root_rpy``
(radians), then ``root_xyz`` and ``root_z_offset`` (metres in the rotated
frame). ``up_axis: z`` turns SolidWorks Y-up into URDF Z-up; the default
``y`` keeps the CAD frame.

Rename links / joints in the emitted URDF (the web editor writes these when you
rename in the viewer).  Keyed by the COMPONENT link name / the ``parent__child``
joint name; the value is the display name (sanitised on write).  Non-ASCII
names are transliterated (擋板模組 -> DangBanMoZu) and clashes get _2, _3;
old c_... keys of non-ASCII parts still work and print a note::

    link_names:
      fingertip_back_1: distal          # <link name="distal"> + refs follow
    joint_names:
      fingertip_front_2__fingertip_back_1: distal_joint

Build the half of a symmetric robot that was never modelled: an assembly of
torso + one arm + one leg becomes a whole robot, by reflecting each limb through
the base link's sagittal plane (links, joints, inertials and meshes)::

    mirror_limbs:
      - root: right_arm_0             # the link the limb hangs from
        plane: xz                    # base_link plane: xz (default) | yz | xy
        rename: {right: left}         # substring substitution for the new names

Joint limits carry over unchanged and the axis sign is set so that driving the
generated joint and its twin to the SAME q gives a mirror-symmetric pose.  The
generated links are exact reflections and have no CAD behind them, so anything
genuinely asymmetric on that side (a cable tray, a one-sided gripper) is NOT
modelled; each generated link is listed in the build log.

Build variants: coarser robots from the same model, each collapsed CAD
sub-assembly one link (see :mod:`sw2robot.exporter.variant`; built with
``--variant NAME``, never read by the normal build)::

    variants:
      modules:
        default: no_expand              # auto | expand | no_expand
        subassemblies: {arm-1: expand}
        links:
          leg_left_1:
            origin: {link: leg_left_1__thigh_1}
            joint: {type: revolute, lower: -1.57, upper: 1.57}
        drop_joints: []

Two SolidWorks settings the extraction records are applied only when the
config asks for them; both are off by default::

    honor_solve_as_rigid: true   # a sub-assembly SolidWorks solves as rigid
                                 # is kept whole unless expand: names it;
                                 # expanded, its parts are welded in place
    honor_lock_rotation: true    # a concentric mate with Lock rotation
                                 # does not turn

Sub-assemblies are rigid by default in SolidWorks, and Lock rotation is often
ticked only to hold a part's displayed angle (a servo horn), so reading either
by default would drop joints.  A graph.json extracted before these settings
were recorded cannot honour them: the build refuses the switch and asks for a
re-extraction.

Module interface (robot-compiler / NejiNeji).  The emitted URDF renames the root
link to ``base_link`` (= input port / ``from_coords``); override or disable::

    root_link_name: base_link          # set falsy ('') to keep the part's name

Declare output ports (``to_coords``) -- each becomes an empty ``dummy_link`` on a
fixed joint that robot-compiler picks up as a connectable port::

    ports:
      - parent: linkB_2                # tip link the connector hangs off
        xyz: [0, 0, 0.05]              # dummy_link origin in that link's frame
        rpy: [0, 0, 0]                 # orient so +Z = outgoing connector axis
        # name: dummy_link             # optional (auto: dummy_link, dummy_link2..)
"""

from __future__ import annotations

import collections
import copy
import re
import threading

import yaml

from sw2robot._cached_file import replace_text

from .geometry import fmt_joint_num
from .joint_types import (
    RANGE_COMPUTED,
    RANGE_CONFIG,
    RANGE_DECLARED,
    RANGE_LIMIT_MATE,
    RANGE_NONE,
    RANGE_SW2URDF,
    URDF_JOINT_TYPES,
    has_range,
    is_placeholder_end,
    range_origin,
)
from .jointref import JointIndex, pair_key, row_id
from .namecfg import name_map
from .sectioncfg import check_sections, joint_rows_as_written


def _yaml_joint_num(value):
    """Preserve joint scalars with YAML's exponent syntax."""
    text = fmt_joint_num(value)
    mantissa, exponent_separator, exponent = text.partition("e")
    if exponent_separator and "." not in mantissa:
        return f"{mantissa}.0e{exponent}"
    return text


#: The joint values a source the build reads besides joints.yaml can state
#: for a joint (a joint declared in a GraphBuilder graph, the SW2URDF
#: add-in's configuration).  A joints.yaml row that leaves one out (no key,
#: or null) takes the source's; ``mimic: false`` (or ``{}``) says the joint
#: follows nothing although the source states a mimic.
SOURCE_VALUES = ("effort", "velocity", "mimic")


def _no_mimic(value):
    """Whether a ``mimic:`` value says "no mimic" (``false`` or ``{}``)."""
    return value is False or (isinstance(value, dict) and not value)


#: The :data:`SOURCE_VALUES` that are actuator limits.  A 0 for one of them
#: in a file states nothing: the SW2URDF add-in writes 0 for a field left
#: blank, older builds copied that 0 into the joints.yaml they wrote, and a
#: joint that can never move (gz sim's force limit 0) or one with unlimited
#: force (MuJoCo) is not what it means.
ACTUATOR_LIMITS = ("effort", "velocity")


def blank_limits(values):
    """The :data:`ACTUATOR_LIMITS` that ``values`` gives as 0, in order.

    The one rule for a 0 read from a file (the SW2URDF add-in's
    configuration, a joints.yaml row, a variant's ``joint:``): it states
    nothing, so the joint takes what it would take without the key
    (:func:`over_source`; a variant joint the source joint's), and the
    build names these joints once in its log (:func:`blank_limits_note`).
    A value somebody types in the editor is held to
    :func:`stated_limit_problem` instead.

    Parameters
    ----------
    values : dict or None
        The values a file gives a joint (None: nothing).

    Returns
    -------
    tuple of str
    """
    if not values:
        return ()
    return tuple(k for k in ACTUATOR_LIMITS
                 if values.get(k) is not None and float(values[k]) == 0)


#: Where a :func:`blank_limits` 0 was read, as the log names it.
BLANK_FROM = {"source": "the SW2URDF add-in", "row": "joints.yaml",
              "variant": "a variant"}


def blank_limits_note(blank):
    """The one log line naming the joints whose 0 states nothing.

    Parameters
    ----------
    blank : list of (str, tuple of str, str)
        ``(joint, keys, where)`` for each joint and file a
        :func:`blank_limits` 0 was read from; ``where`` a key of
        :data:`BLANK_FROM`.

    Returns
    -------
    str or None
        The line, None when ``blank`` is empty.
    """
    if not blank:
        return None
    # one entry per joint, the files that give it the same keys together
    joints = {}
    for name, keys, where in blank:
        joints.setdefault(name, {}).setdefault(tuple(keys), []).append(
            BLANK_FROM[where])
    return ("effort/velocity 0 states no actuator limit (the SW2URDF "
            "add-in writes it for a field left blank), so the joint takes "
            "the value it has without it (the source's, else the default): "
            + ", ".join(f"{name} (" + "; ".join(
                f"{'/'.join(keys)} in {' and '.join(wheres)}"
                for keys, wheres in by_keys.items()) + ")"
                for name, by_keys in joints.items()))


def over_source(row, *sources):
    """The :data:`SOURCE_VALUES` of a joint: the row's, else the first
    source's that states one; and which of them the sources state.

    The one place that decides both, for the build (a row over a declared
    joint or a SW2URDF joint) and, through the ``source`` of a joint in
    the link table, for the editor (an unlink writes ``mimic: false`` only
    when the source states a mimic).

    Parameters
    ----------
    row : dict
        The values the joints.yaml row gives (None: not given).
    *sources : dict
        What each source states, first wins (None: not stated).

    Returns
    -------
    values : dict
        ``{key: value}`` for each of :data:`SOURCE_VALUES`; a ``mimic``
        that says "no mimic" is None.
    stated : tuple of str
        The keys a source states, in :data:`SOURCE_VALUES` order.

    A 0 for an actuator limit, in the row or a source, states nothing
    (:func:`blank_limits`).
    """
    values, stated = {}, []
    for key in SOURCE_VALUES:
        given = [s.get(key) for s in sources if s
                 and s.get(key) is not None
                 and key not in blank_limits(s)
                 and not (key == "mimic" and _no_mimic(s.get(key)))]
        if given:
            stated.append(key)
        own = None if key in blank_limits(row) else row.get(key)
        values[key] = own if own is not None else (given[0] if given
                                                   else None)
    if _no_mimic(values["mimic"]):
        values["mimic"] = None
    return values, tuple(stated)


def row_range_origin(lower, upper, known=()):
    """Where each end of a joints.yaml row's range comes from.

    The build writes the range a limit mate, a declared joint or an SW2URDF
    add-in configuration gives into the row (:func:`write_template`), and
    reads that row back on the next build: an end whose value is the one
    such a source gives for it is that source's, restated, not a person's.

    Parameters
    ----------
    lower, upper : float or None
        The row's values, None for an end it leaves out.
    known : iterable of dict
        The ranges the other sources give the row's pair, each
        ``{"lower": float or None, "upper": float or None, "origin":
        range_end}``, oriented and turned as the row's values are, and
        optionally ``"tol"``: a range the build works out again (a
        computed one, :func:`~.modelparts.loops.couple_mimic_ranges`)
        matches within that absolute tolerance rather than as written.
        The first that matches an end wins.

    Returns
    -------
    dict
        A :func:`~.joint_types.range_origin`: ``"none"`` for an end the row
        leaves out; the ``origin`` of a known range whose value for that end
        is the row's, compared as this module writes them
        (``_yaml_joint_num``); ``"config"`` for any other value.
    """
    known = list(known)

    def end_origin(end, value):
        if value is None:
            return RANGE_NONE
        text = _yaml_joint_num(value)

        def matches(k):
            if k.get(end) is None:
                return False
            if k.get("tol") is not None:
                return abs(float(value) - float(k[end])) <= k["tol"]
            return _yaml_joint_num(k[end]) == text
        return next((k["origin"] for k in known if matches(k)), RANGE_CONFIG)

    return range_origin(end_origin("lower", lower),
                        end_origin("upper", upper))


#: The range sources every build reads from the CAD again: a limit mate, a
#: declared joint, an SW2URDF add-in configuration.  An end one of them
#: gives is the CAD's; the joints.yaml template names it in a comment, not
#: as a ``lower:``/``upper:`` of the row, so it follows a change in the CAD
#: (:func:`template_range_ends`).
CAD_RANGE_SOURCES = (RANGE_LIMIT_MATE, RANGE_DECLARED, RANGE_SW2URDF)

#: The top-level key the template writes (as ``false``): its rows restate no
#: range end a :data:`CAD_RANGE_SOURCES` source gives, so a row's
#: ``lower``/``upper`` is always its own.  A file without it is an older
#: template's, whose rows wrote every end (:func:`restates_cad_ranges`).
CAD_RANGES_KEY = "cad_ranges_in_rows"


def restates_cad_ranges(cfg):
    """Whether the rows of joints.yaml ``cfg`` may restate a CAD range.

    An older template wrote every end of a joint's range into its row,
    the CAD's too; a row's value that is not the CAD's present one is then
    either an edit or a CAD range since changed, and nothing says which.
    A template that writes :data:`CAD_RANGES_KEY` ``false`` restates none.

    Parameters
    ----------
    cfg : dict or None
        The loaded config.

    Returns
    -------
    bool
    """
    return isinstance(cfg, dict) and cfg.get(CAD_RANGES_KEY) is not False


def template_range_ends(origin):
    """How the joints.yaml template writes each end of a joint's range.

    The one place that decides it.  An end a CAD source gives
    (:data:`CAD_RANGE_SOURCES`) is read from the CAD on the next build, and
    an end nothing gives is the placeholder: both are comments, so the row
    holds no value that would win over the CAD after the CAD changes.  Any
    other end (a person's, a range computed over the row's own values, a
    slide whose range has no other home) is the row's value.

    Parameters
    ----------
    origin : dict or None
        The joint's :func:`~.joint_types.range_origin` (None: not known,
        every end is the row's).

    Returns
    -------
    dict
        ``{"lower": kind, "upper": kind}``, ``kind`` one of ``"value"``,
        ``"cad"``, ``"placeholder"``.
    """
    out = {}
    for end in ("lower", "upper"):
        if is_placeholder_end(origin, end):
            out[end] = "placeholder"
        elif ((origin or {}).get(end) or {}).get("source") \
                in CAD_RANGE_SOURCES:
            out[end] = "cad"
        else:
            out[end] = "value"
    return out


def _cad_end_text(end_origin):
    """The CAD source of a range end, as the template's comment names it."""
    source = (end_origin or {}).get("source")
    if source == RANGE_LIMIT_MATE:
        mate = end_origin.get("mate")
        return f"limit mate {mate}" if mate else "a limit mate"
    if source == RANGE_DECLARED:
        return "the joint the CAD declares"
    return "the SW2URDF configuration"


def _yaml_vec_num(value):
    """One axis point or direction entry: ``%.9g``, with negative zero as 0.

    A zero a negated direction carries prints as ``-0``, and which zeros come
    out negative depends on the arithmetic that made them, so the same joint
    wrote different text on different machines.
    """
    value = float(value)
    return "0" if value == 0.0 else f"{value:.9g}"


def _inline_map(d, keys):
    """A YAML flow-mapping ``{k: v, ...}`` for present float keys, or ''."""
    if not isinstance(d, dict):
        return ""
    parts = [f"{k}: {_yaml_joint_num(d[k])}" for k in keys
             if d.get(k) is not None]
    return "{" + ", ".join(parts) + "}" if parts else ""


def _physics_yaml_lines(j):
    """joints.yaml lines for a joint's optional actuator/physics fields."""
    lines = []
    eff = getattr(j, "effort", None)
    vel = getattr(j, "velocity", None)
    if eff is not None:
        lines.append(f"    effort:   {_yaml_joint_num(eff)}")
    if vel is not None:
        lines.append(f"    velocity: {_yaml_joint_num(vel)}")
    dyn = _inline_map(getattr(j, "dynamics", None), ("damping", "friction"))
    if dyn:
        lines.append(f"    dynamics: {dyn}")
    saf = _inline_map(getattr(j, "safety", None),
                      ("soft_lower_limit", "soft_upper_limit",
                       "k_position", "k_velocity"))
    if saf:
        lines.append(f"    safety_controller: {saf}")
    cal = _inline_map(getattr(j, "calibration", None), ("rising", "falling"))
    if cal:
        lines.append(f"    calibration: {cal}")
    return lines


# The top-level keys a build's own arguments may set (export.build's
# ``exclude``, ``world_link``, ``density``): the template writes each one the
# build was given, so a rebuild from it makes the same robot.  Which command-
# line option feeds which key is export.CLI_OPTIONS.
TEMPLATE_SETTINGS = ("exclude", "world_link", "density")


def _settings_yaml_lines(settings):
    """The ``key: value`` lines of the given :data:`TEMPLATE_SETTINGS`.

    A setting that is None (not given) writes nothing, so a build without
    any writes the template it always wrote.
    """
    unknown = set(settings or ()) - set(TEMPLATE_SETTINGS)
    if unknown:
        raise ValueError(f"not a template setting: {sorted(unknown)}")
    lines = []
    for key in TEMPLATE_SETTINGS:
        value = (settings or {}).get(key)
        if value is None:
            continue
        if isinstance(value, tuple):
            value = list(value)
        text = yaml.safe_dump({key: value}, default_flow_style=False,
                              allow_unicode=True, width=float("inf"))
        lines.extend(text.rstrip("\n").split("\n"))
    return lines


def write_template(model, path, settings=None):
    """Write the joint config of ``model`` to ``path``.

    ``settings`` maps keys of :data:`TEMPLATE_SETTINGS` to what the build
    was told (None: not told, nothing written).
    """
    head = _settings_yaml_lines(settings)
    lines = [
        "# Joint config -- this IS the kinematic tree.  Edit parent/child to",
        "# re-wire the chain and 'type' per edge, then re-run:",
        "#   uv run python -m sw2robot.exporter.export <asm> --config this_file.yaml",
        "# type: fixed | revolute | prismatic | continuous | planar | floating",
        "# Sub-assemblies with moving internals expand automatically;",
        "# override with  expand: [name-substr]  /  no_expand: [name-substr]",
        "# Embedded SW2URDF CoordSys/RefAxis config auto-applies when present;",
        "# set sw2urdf_config: off | require  to disable or enforce it, or",
        "#   sw2urdf_config: sw2urdf_compat  to migrate the add-in's OWN output --",
        "#   authored axis signs and its mass/inertia, instead of re-deriving",
        "# A CAD-only part (a dummy axis) can stay in the tree but export as a",
        "# bare frame -- no visual, no collision, no inertial:",
        "#   frame_only: [<part or link name>, ...]   (editor: the row checkbox)",
        "# Named SolidWorks coordinate systems become frame-only links (an",
        "# empty dummy_link on a fixed joint -- no visual/collision/inertial),",
        "# on the part/sub-assembly they were drawn in.  Turn off or pick:",
        "#   coordinate_system_links: off | all | [<CoordSys name>, ...]",
        "# Gazebo sensors for the ROS 2 export's gz_sim.launch.py, each on a",
        "# URDF link (a coordinate-system link puts one exactly where drawn);",
        "# type: imu | contact, topic default /<name>, update_rate default 100:",
        "#   gazebo_sensors:",
        "#     - {name: body_imu, type: imu, link: base_link}",
        "#     - {name: foot_contact, type: contact, link: foot, update_rate: 50}",
        "#   optional pose: [x, y, z, roll, pitch, yaw] in the link's frame",
        "#   (a turned IMU gets its own frame link <name>_frame to report in);",
        "#   a contact sensor's collisions: [<URDF collision name>, ...]",
        "# Per-link <collision> geometry (default: the CAD mesh, as the visual;",
        "# inertia never depends on it).  mode: mesh | hull | coacd | file | none",
        "# plus primitives (link frame, m/rad) that replace or add to it:",
        "#   collision:",
        "#     <link>: {mode: coacd, coacd: {quality: fine, threshold: 0.05}}",
        "#     <link>: {mode: file, file: meshes/<part>_collision.stl}",
        "#     <link>:",
        "#       combine: replace            # or add",
        "#       primitives:",
        "#         - {name: arc_0, type: cylinder, xyz: [0, 0, 0], rpy: [0, 0, 0],",
        "#            radius: 0.01, length: 0.03}   # box: size [x, y, z];",
        "#           # sphere: radius; capsule: radius + length (along local Z)",
        "# Model only half a symmetric robot and generate the rest -- links,",
        "# joints, inertials and meshes reflected through a base_link plane",
        "# (same q on both sides = mirror pose; limits carry over unchanged):",
        "#   mirror_limbs:",
        "#     - {root: right_arm_0, plane: xz, rename: {right: left}}",
        "# Build variants (--variant NAME): the same model with CAD",
        "# sub-assemblies as single links; the normal build ignores them:",
        "#   variants:",
        "#     modules: {default: no_expand, subassemblies: {arm-1: expand}}",
        "# A CAD reference axis can define ONE joint the mates do not show:",
        "#   axis_joints: [{axis: <RefAxis name>, parent: <part>, child: <part>}]",
        "#   (the pair may have no mate at all -- a forgotten constraint)",
        "# Optional per-joint actuator/physics (movable joints only):",
        "#   effort: 5   velocity: 2   dynamics: {damping: 0.1, friction: 0.0}",
        "#   safety_controller: {soft_lower_limit: -1, soft_upper_limit: 1,"
        " k_position: 100, k_velocity: 10}   calibration: {rising: 0.0}",
        f"base: {model.base_link}",
        *head,
        "# a range the CAD gives is a comment in its row, read from the CAD",
        "# on each build; a lower:/upper: written in a row overrides it",
        f"{CAD_RANGES_KEY}: false",
        "joints:",
    ]
    for j in model.joints:
        hint = (" # mates: " + ", ".join(j.mate_types)) if j.mate_types else ""
        if getattr(j, "geo_note", None):
            hint += (" | " if hint else " # ") + j.geo_note
        lines.append(f"  - parent: {j.parent}")
        lines.append(f"    child:  {j.child}")
        lines.append(f"    type:   {j.jtype}{hint}")
        # a joint named apart from its ends (a declared joint's name): the
        # row keeps it, or a rebuild from this file names the joint
        # parent__child and a mimic of the name finds no joint
        ident = getattr(j, "identity", None)
        if ident is not None and ident.name:
            lines.append(f"    name:   {ident.name}")
        # round-trip the travel range so re-running --config keeps it -- a joint
        # WITHOUT a SolidWorks limit mate (a promoted concentric slide) has no
        # other home for its limits, so omitting them here silently reset it to
        # the default on the next build.  continuous joints have no endpoints.
        # An end nothing gives (no limit mate, no row value) is only the
        # placeholder the URDF needs: it is left out, so the next build
        # still knows it is none and a limit mate added later can fill it.
        # An end a CAD source gives is a comment too: the next build reads
        # it from the CAD again, so a changed limit mate is followed; only a
        # value in the row wins over the CAD (template_range_ends).
        if has_range(j.jtype) \
                and j.lower is not None and j.upper is not None:
            origin = getattr(j, "range_origin", None)
            kinds = template_range_ends(origin)
            open_ends = [end for end in ("lower", "upper")
                         if kinds[end] == "placeholder"]
            if open_ends:
                lines.append(f"    # {' and '.join(open_ends)}: the CAD "
                             "gives no range (the URDF has a placeholder)")
            for end in ("lower", "upper"):
                value = _yaml_joint_num(getattr(j, end))
                if kinds[end] == "cad":
                    lines.append(
                        f"    # {end}: {value}   # from "
                        f"{_cad_end_text(origin[end])}, read from the CAD "
                        "on each build; a value here overrides it")
                elif kinds[end] == "value":
                    lines.append(f"    {end}: {value}")
        # round-trip an axis the pair's mates do not give back (a slide found
        # by the closed-loop analysis, say): without it the joint reads back
        # with no axis and silently becomes fixed.  Assembly frame, metres.
        if getattr(j, "axis_for_config", False) and j.sw_axis_dir is not None:
            if j.config_axis_point is not None:
                pt = ", ".join(_yaml_vec_num(x) for x in j.config_axis_point)
                lines.append(f"    axis_point: [{pt}]")
            d = ", ".join(_yaml_vec_num(x) for x in j.sw_axis_dir)
            lines.append(f"    axis_dir: [{d}]")
        # round-trip the mimic coupling: a config rebuild (the editor's path)
        # takes the directed branch, which does NOT re-run the auto four-bar /
        # gear detection -- so without this the auto-detected <mimic> (and its
        # cubic ``poly`` for the ROS 2 loop relay) silently vanishes on the next
        # build.  Loader: resolve_directed reads this dict back verbatim.
        m = getattr(j, "mimic", None)
        if m and m.get("joint"):
            lines.append("    mimic:")
            lines.append(f"      joint: {m['joint']}")
            lines.append(f"      multiplier: {_yaml_joint_num(m.get('multiplier', 1.0))}")
            lines.append(f"      offset: {_yaml_joint_num(m.get('offset', 0.0))}")
            if m.get("poly"):
                poly = ", ".join(repr(float(x) + 0.0) for x in m["poly"])
                lines.append(f"      poly: [{poly}]")
            # the master range the build computed this row's range over:
            # read back, the range is still the build's, worked out again
            # when the master's range is edited
            # (modelparts.loops._restated_computed_ends)
            over = getattr(j, "computed_over", None)
            if over is not None and any(
                    (o or {}).get("source") == RANGE_COMPUTED
                    for o in (getattr(j, "range_origin", None)
                              or {}).values()):
                lines.append(f"      over: [{_yaml_joint_num(over[0])}, "
                             f"{_yaml_joint_num(over[1])}]")
        elif "mimic" in getattr(j, "source_stated", ()):
            # the source states a mimic this joint does not follow: a row
            # without the key would take it back (over_source)
            lines.append("    mimic: false")
        # round-trip optional joint physics so editor / hand edits survive a
        # rebuild and a re-extract (the editor rebuilds from this config, which
        # would otherwise drop these -- same reasoning as limits/mimic above).
        lines.extend(_physics_yaml_lines(j))
    # robot-compiler module interface (root is emitted as base_link by default)
    lines.append("")
    lines.append("# --- robot-compiler module interface (optional) ---")
    lines.append("# up_axis: z   # z turns SolidWorks Y-up into URDF Z-up; "
                 "y (default) keeps the CAD frame")
    lines.append("# root_link_name: base_link   # input port; '' keeps the part name")
    lines.append("# ports:                       # output connectors (-> dummy_link)")
    lines.append("#   - parent: <tip link>       # xyz/rpy in that link's frame,")
    lines.append("#     xyz: [0, 0, 0]           # +Z = outgoing connector axis")
    lines.append("#     rpy: [0, 0, 0]")
    # reference: every mate-connected pair, so the chain can be re-wired
    lines.append("")
    lines.append("# --- all mate-connected pairs (for reference; re-wire above) ---")
    for e in sorted(model.detected_edges, key=lambda x: x["between"]):
        a, b = e["between"]
        lines.append(f"#   {a}  <->  {b}   ({', '.join(e['mates'])})")
    replace_text(path, "\n".join(lines) + "\n")
    return path


class ConfigError(ValueError):
    """A joints.yaml that cannot be read as written (e.g. a duplicate key)."""


# the joint types a ``joints:`` row (and a variant's ``joint:``) may set
JOINT_TYPES = URDF_JOINT_TYPES

# Switches that apply a SolidWorks setting the extraction records but the
# build ignores by default (see the module docstring).
HONOR_SOLVE_AS_RIGID = "honor_solve_as_rigid"
HONOR_LOCK_ROTATION = "honor_lock_rotation"
CAD_SETTING_KEYS = (HONOR_SOLVE_AS_RIGID, HONOR_LOCK_ROTATION)


def cad_setting_problems(cfg):
    """One message per CAD-setting switch of ``cfg`` that is not a boolean.

    Parameters
    ----------
    cfg : dict
        The loaded config.

    Returns
    -------
    list of str
    """
    if not isinstance(cfg, dict):
        return []
    return [f"{key}: {cfg[key]!r} is not true or false"
            for key in CAD_SETTING_KEYS
            if key in cfg and cfg[key] is not None
            and not isinstance(cfg[key], bool)]


def honors(cfg, key):
    """Whether ``cfg`` turns the CAD-setting switch ``key`` on.

    Parameters
    ----------
    cfg : dict or None
        The loaded config.
    key : str
        One of :data:`CAD_SETTING_KEYS`.

    Returns
    -------
    bool
        False when the key is absent or null.

    Raises
    ------
    ConfigError
        When the value is not true or false.
    """
    if not isinstance(cfg, dict):
        return False
    value = cfg.get(key)
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ConfigError(f"joints.yaml: {key}: {value!r} is not true or "
                          "false")
    return value


def limit_problem(lower=None, upper=None, effort=None, velocity=None):
    """What is wrong with a joint's ``<limit>`` numbers, or None.

    The one rule every reader of a joint's limits and the output gate
    (:func:`~.output_gate.model_problems`) hold them to: ``lower`` not above
    ``upper`` (equal is a joint with no travel, allowed), ``effort`` and
    ``velocity`` not negative (0 is allowed).  A value that is None is not
    checked.

    Parameters
    ----------
    lower, upper, effort, velocity : float or None

    Returns
    -------
    str or None
        The problem, naming the value and what to change; None when the
        numbers hold.
    """
    if lower is not None and upper is not None and lower > upper:
        return (f"lower {lower:g} is above upper {upper:g}; make lower at "
                "most upper")
    for key, value in (("effort", effort), ("velocity", velocity)):
        if value is not None and value < 0:
            return f"{key} {value:g} is negative; make it 0 or more"
    return None


def stated_limit_problem(lower=None, upper=None, effort=None, velocity=None):
    """What is wrong with ``<limit>`` numbers somebody types for a joint
    in the editor, or None.

    :func:`limit_problem`, and an ``effort`` or ``velocity`` of 0 is
    refused too: a stated actuator limit is greater than 0, as a joint
    declared in code (:class:`~.state.DeclaredJoint`) holds it.  A 0 read
    from a file states nothing instead (:func:`blank_limits`): older builds
    wrote the add-in's 0 into joints.yaml, and such a package keeps
    building.

    Parameters
    ----------
    lower, upper, effort, velocity : float or None

    Returns
    -------
    str or None
    """
    problem = limit_problem(lower, upper, effort, velocity)
    if problem is not None:
        return problem
    for key, value in (("effort", effort), ("velocity", velocity)):
        if value is not None and value == 0:
            return (f"{key} 0 is no actuator limit; give a value greater "
                    "than 0, or leave it out for the default")
    return None


def row_value_problems(row):
    """What is wrong with the values of one ``joints:`` row the URDF
    cannot carry; ``[]`` when nothing is.

    A row's ``type`` must be one of :data:`JOINT_TYPES` (it is written into
    ``<joint type=>`` as given, and urdfdom refuses any other), and its
    ``lower`` / ``upper`` / ``effort`` / ``velocity``, when given, must be
    finite numbers that keep :func:`limit_problem` -- the checks a
    variant's ``joint:`` (:mod:`sw2robot.exporter.variant`) makes.  An
    ``effort`` or ``velocity`` of 0 passes: it states nothing
    (:func:`blank_limits`).  Part of :func:`~.configschema.problems`.

    Parameters
    ----------
    row : object
        A ``joints:`` entry (one that is not a mapping has no problem
        here, as the build skips it).

    Returns
    -------
    list of str
        Each naming the row and the value.
    """
    import math

    if not isinstance(row, dict):
        return []
    ends = _row_ends(row)
    where = (f"joints row {ends[0]} -> {ends[1]}" if ends
             else f"joints row {row!r}")
    out = []
    jtype = row.get("type")
    if jtype is not None and jtype not in JOINT_TYPES:
        out.append(f"{where}: type must be one of {list(JOINT_TYPES)}, "
                   f"not {jtype!r}")
    limits = {}
    for key in ("lower", "upper", "effort", "velocity"):
        value = row.get(key)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            out.append(f"{where}: {key} must be a number, not {value!r}")
            continue
        if not math.isfinite(number):
            out.append(f"{where}: {key} must be a finite number, "
                       f"not {value!r}")
            continue
        limits[key] = number
    problem = limit_problem(**limits)
    if problem is not None:
        out.append(f"{where}: {problem}")
    return out


def check_row_values(rows):
    """Raise :class:`ConfigError` for the first :func:`row_value_problems`
    of ``rows`` (the config's ``joints:`` entries).

    Parameters
    ----------
    rows : list

    Raises
    ------
    ConfigError
        Naming the row and the value.
    """
    for row in rows or []:
        problems = row_value_problems(row)
        if problems:
            raise ConfigError(problems[0])


# The older form of build variants: one coarse model, read as a variant
# ``collapsed`` (sw2robot.exporter.variant.LEGACY_KEYS).
LEGACY_VARIANT_KEYS = (
    "subassembly_modes",
    "subassembly_parent_overrides",
    "subassembly_origin_links",
    "subassembly_frame_sources",
    "subassembly_frame_names",
    "subassembly_driver_joints",
    "collapsed_driver_joints",
    "collapsed_joint_axis_sources",
    "collapsed_joint_axis_names",
    "subassembly_cycle_break_joints",
)

# Every top-level key of a joints.yaml and what reads it: the one list a
# config is checked against (:func:`unknown_key_problems`).  A key no reader
# knows -- a typo, a key in the wrong place -- would otherwise be ignored
# without a word.
TOP_LEVEL_KEYS = {
    # the tree (model.resolve_directed, model.build_model)
    "base": "root part",
    "joints": "the joint rows",
    # names (export.build, model.build_model, variant)
    "link_names": "link display names",
    "joint_names": "joint display names",
    "joint_reviewed": "joints marked reviewed in the editor",
    # generated and coarser models (limb_mirror, variant)
    "mirror_limbs": "limbs to build by reflection",
    "variants": "build variants (--variant NAME)",
    **dict.fromkeys(LEGACY_VARIANT_KEYS, "older build-variant form"),
    # the root and its frame (model.build_model, export.world_link_kwargs)
    "world_link": "a world link at the CAD origin or a coordinate system",
    "root_link_name": "the root link's URDF name",
    "root_rpy": "root orientation",
    "root_xyz": "root position",
    "root_z_offset": "root height",
    "up_axis": "the CAD up axis",
    # frames (model.resolve_ports, model.build_model)
    "ports": "output ports",
    "coordinate_system_links": "CAD coordinate systems as links",
    # per-link settings (variant.LINK_SETTING_KEYS, editor)
    "colors": "link colours",
    "materials": "link PBR materials",
    "densities": "per-link density",
    "masses": "per-link target mass",
    "inertial": "per-link measured mass, centre of mass and inertia",
    "mass_only": "links kept for their mass only",
    "frame_only": "links kept as frames only",
    "mass_reviewed": "masses marked reviewed in the editor",
    "collision": "collision shapes",
    "density": "default density",
    # ROS output (export.build)
    "gazebo_sensors": "Gazebo sensors",
    # reading the extracted graph (model.build_model)
    "expand": "sub-assemblies to expand",
    "no_expand": "sub-assemblies to keep whole",
    "strict_min_radius": "fastener size limit",
    "use_limit_joints": "limit mates as joints",
    "weld_fasteners": "fasteners welded to what they hold",
    "hidden_mass": "hidden parts' mass counted in expanded sub-assemblies",
    HONOR_SOLVE_AS_RIGID: "SolidWorks' Solve as Rigid applied",
    HONOR_LOCK_ROTATION: "concentric mates' Lock rotation applied",
    "fastener": "parts to treat as fasteners",
    "not_fastener": "parts never treated as fasteners",
    "use_declared_joints": "joints declared in the CAD",
    "force_fixed": "pairs forced fixed",
    "exclude": "parts left out",
    "reference_axes": "CAD reference axes",
    "axis_joints": "joints defined by reference axes",
    "actuators": "actuated joints",
    "not_actuator": "joints never actuated",
    "actuated_joints_only": "keep only actuated joints movable",
    "sw2urdf_config": "an embedded SW2URDF configuration",
    CAD_RANGES_KEY: "whether rows restate the CAD's ranges (older files)",
}

# How alike (difflib ratio) a known key must be to be offered for an unknown
# one, and to be offered before a row key the unknown one spells out.
_CLOSE = 0.6
_VERY_CLOSE = 0.75

# Keys of a ``joints:`` row, offered when one is written at the top level.
ROW_KEYS = ("parent", "child", "between", "type", "lower", "upper",
            "axis_point", "axis_dir", "flip_axis", "mimic", "name")


def unknown_key_problems(cfg):
    """One message per top-level key of ``cfg`` that no reader knows.

    Each names the key and, when one is close, the known key it may stand
    for (a row key written at the top level is said to belong in a row).

    Parameters
    ----------
    cfg : dict
        The loaded config.

    Returns
    -------
    list of str
    """
    import difflib

    if not isinstance(cfg, dict):
        return []
    out = []
    for key in cfg:
        if key in TOP_LEVEL_KEYS:
            continue
        text = str(key)
        hint = ""
        close = difflib.get_close_matches(text, list(TOP_LEVEL_KEYS), n=1,
                                          cutoff=_CLOSE)
        # a row key spelled out in the name (``mimic_joint``), or close to
        # it, belongs in a row -- unless a top-level key is closer still
        row = [k for k in ROW_KEYS if k in text.split("_")] or \
            difflib.get_close_matches(text, ROW_KEYS, n=1, cutoff=_CLOSE)
        if close and (not row or difflib.SequenceMatcher(
                None, text, close[0]).ratio() >= _VERY_CLOSE):
            hint = f"; did you mean {close[0]!r}?"
        elif row and row[0] == text:
            hint = "; it is a key of a joints: row, not of the top level"
        elif row:
            hint = (f"; did you mean {row[0]!r}, a key of a joints: row "
                    "(not of the top level)?")
        out.append(f"unknown top-level key {text!r}{hint}")
    return out


# YAML's merge key: its value is folded into the mapping, so it may repeat a
# key on purpose (the mapping's own entry overrides the merged one)
_MERGE_TAG = "tag:yaml.org,2002:merge"


class _RefuseDuplicates:
    """Constructor mixin refusing a mapping that repeats a key.

    PyYAML keeps the last of two equal keys without a word, so a row holding
    ``lower:`` twice loads as if the first were never there.  This raises
    :class:`ConfigError` naming the key and both lines instead.
    """

    def _duplicate_key(self, key, first_line, second_line):
        raise ConfigError(f"duplicate key {key!r} at lines {first_line} "
                          f"and {second_line}")

    def construct_mapping(self, node, deep=False):
        if isinstance(node, yaml.MappingNode):
            seen = {}
            for key_node, _ in node.value:
                if key_node.tag == _MERGE_TAG:
                    continue
                key = self.construct_object(key_node, deep=True)
                try:
                    hash(key)
                except TypeError:
                    continue        # the base class reports unhashable keys
                line = key_node.start_mark.line + 1
                if key in seen:
                    self._duplicate_key(key, seen[key], line)
                else:
                    seen[key] = line
        return super().construct_mapping(node, deep=deep)


class _Collecting:
    """Mixin recording every duplicate key, raising none."""

    def __init__(self, stream):
        super().__init__(stream)
        self.duplicates = []

    def _duplicate_key(self, key, first_line, second_line):
        self.duplicates.append((key, first_line, second_line))


class StrictLoader(_RefuseDuplicates, yaml.SafeLoader):
    """``yaml.SafeLoader`` that refuses a mapping repeating a key
    (:class:`ConfigError` naming the key and both lines)."""


class _CollectingLoader(_Collecting, StrictLoader):
    """:class:`StrictLoader` that records every duplicate key, raising none."""


# libyaml's loader, where PyYAML was built with it: the same nodes, marks
# and data as the Python one, about ten times faster (tests/test_yaml_loaders)
if hasattr(yaml, "CSafeLoader"):
    class _CStrictLoader(_RefuseDuplicates, yaml.CSafeLoader):
        """:class:`StrictLoader` on libyaml."""

    class _CCollectingLoader(_Collecting, _CStrictLoader):
        """:class:`_CollectingLoader` on libyaml."""
else:                                                   # pragma: no cover
    _CStrictLoader = _CCollectingLoader = None


_READ_DIFFERENTLY = re.compile("[\t\ufeff\ud800-\udfff]")


def _libyaml_reads_alike(text):
    """Whether libyaml reads ``text`` as the Python loader does.

    It takes a tab after ``key:`` that the Python loader refuses, it
    counts its marks after a byte order mark one character early, wherever
    the mark is, and it cannot be given half of a surrogate pair (a
    ``UnicodeEncodeError``, no ``yaml.YAMLError``); such a text is left to
    the Python loader.
    """
    return _READ_DIFFERENTLY.search(text) is None


def read_yaml(text, step, collecting=False):
    """Run ``step(loader)`` on a loader reading joints.yaml ``text``.

    Every reader of a joints.yaml goes through here, so they all read it
    the same way: with libyaml where PyYAML has it and it reads ``text``
    as the Python loader does, else with the Python loader.  When libyaml
    finds a syntax error the Python loader reads the text again, so the
    error the user sees has the Python loader's wording and snippet (and
    a text only libyaml refuses is still read).

    Parameters
    ----------
    text : str
        The text (a whole joints.yaml, or a part of one).
    step : callable
        ``step(loader) -> object``, e.g. ``lambda l: l.get_single_node()``.
    collecting : bool
        Record duplicate keys in ``loader.duplicates`` instead of raising.

    Returns
    -------
    tuple
        ``(step's result, the loader)``; the loader is disposed.

    Raises
    ------
    ConfigError
        A mapping repeats a key (not ``collecting``).
    yaml.YAMLError
        The text is not valid YAML.
    """
    fast = _CCollectingLoader if collecting else _CStrictLoader
    if fast is not None and _libyaml_reads_alike(text):
        loader = fast(text)
        try:
            return step(loader), loader
        except yaml.YAMLError:
            # not an answer: the Python loader below reads the text again
            # and raises its own error, worded as users know it
            pass
        finally:
            loader.dispose()
    loader = (_CollectingLoader if collecting else StrictLoader)(text)
    try:
        return step(loader), loader
    finally:
        loader.dispose()


def compose(text):
    """The node tree of joints.yaml ``text`` (:func:`yaml.compose`), read
    by :func:`read_yaml`; None for an empty document.

    A plain scalar's ``style`` is ``None`` from the Python loader and
    ``""`` from libyaml; both are false.

    Raises
    ------
    yaml.YAMLError
        The text is not valid YAML.
    """
    return read_yaml(text, lambda loader: loader.get_single_node())[0]


def loads(text):
    """Parse joints.yaml text, refusing a duplicate key.

    Parameters
    ----------
    text : str
        The joints.yaml text.

    Returns
    -------
    dict
        The config; ``{}`` for an empty document.

    Raises
    ------
    ConfigError
        A mapping repeats a key.
    yaml.YAMLError
        The text is not valid YAML.

    Notes
    -----
    One edit reads the same text many times (the page's checks, the build,
    the variant preview); the parse of each recent text is kept, and every
    caller gets its own deep copy of it, so a caller that changes the config
    changes no other's.  A text that does not parse is parsed again each
    time, so each caller gets its own error.
    """
    with _PARSED_LOCK:
        parsed = _PARSED.get(text)
        if parsed is not None:
            _PARSED.move_to_end(text)
    if parsed is None:
        parsed = read_yaml(
            text, lambda loader: loader.get_single_data())[0] or {}
        with _PARSED_LOCK:
            _PARSED[text] = parsed
            while len(_PARSED) > _PARSED_MAX:
                _PARSED.popitem(last=False)
    return copy.deepcopy(parsed)


# loads(): text -> its parsed config, the most recent last
_PARSED = collections.OrderedDict()
_PARSED_MAX = 8
_PARSED_LOCK = threading.Lock()


def load(path):
    """Read a joints.yaml file, refusing a duplicate key.

    Parameters
    ----------
    path : str
        Path of the joints.yaml.

    Returns
    -------
    dict
        The config; ``{}`` for an empty file.

    Raises
    ------
    ConfigError
        A mapping repeats a key.
    """
    with open(path, encoding="utf-8") as f:
        return loads(f.read())


def merge_settings(shared, override):
    """``shared`` joint settings with ``override`` laid over them.

    A mapping in both merges key by key, recursively; a list or a scalar
    replaces the shared value whole (a ``joints:`` list is one tree, not
    rows to append).

    Parameters
    ----------
    shared : dict
        The settings every build reads.
    override : dict
        The settings one build replaces.

    Returns
    -------
    dict
        A new mapping; neither argument is changed.
    """
    merged = dict(shared)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(shared.get(key), dict):
            value = merge_settings(shared[key], value)
        merged[key] = value
    return merged


def _row_ends(row):
    """``(parent, child)`` of a ``joints:`` row, or None for a malformed one.

    Accepts exactly the shapes :func:`sw2robot.exporter.model.resolve_directed`
    reads: ``parent`` + ``child``, or the legacy ``between: [parent, child]``.
    """
    if not isinstance(row, dict):
        return None
    if "parent" in row and "child" in row:
        return row["parent"], row["child"]
    between = row.get("between")
    if isinstance(between, (list, tuple)) and len(between) == 2:
        return between[0], between[1]
    return None


#: The (low, high) key pairs of a joint's values in its own coordinate that
#: turn into each other, negated, when that coordinate turns to ``-q``.
SAFETY_RANGE = ("soft_lower_limit", "soft_upper_limit")
CALIBRATION_RANGE = ("falling", "rising")
#: A joints.yaml row's mappings holding such a pair (``safety`` is the
#: alias :func:`~sw2robot.exporter.model.physics_from_cfg` accepts).
SENSE_RANGES = (("safety_controller", SAFETY_RANGE),
                ("safety", SAFETY_RANGE),
                ("calibration", CALIBRATION_RANGE))


def turned_range(values, keys):
    """``values`` for the joint coordinate turned to ``-q``.

    Parameters
    ----------
    values : dict or None
        A joint's ``safety`` or ``calibration``.
    keys : tuple of str
        The two of its keys that turn into each other, negated
        (:data:`SAFETY_RANGE`, :data:`CALIBRATION_RANGE`); ``k_position``
        and ``k_velocity`` stay as they are.

    Returns
    -------
    dict or None
        A new dict, its other keys as they were; None stays None.
    """
    if not values:
        return values
    out = dict(values)
    a, b = keys
    for here, other in ((a, b), (b, a)):
        out.pop(here, None)
        if values.get(other) is not None:
            # + 0.0: a zero is written 0, never -0
            out[here] = -values[other] + 0.0
    return out


def safety_problem(safety):
    """Why a joint's ``safety_controller`` values make no valid URDF, or None.

    URDF requires ``k_velocity`` on every ``<safety_controller>`` (urdfdom
    refuses the file without it: ``joint safety: no k_velocity``), so soft
    limits or ``k_position`` given without it are a problem; no value at
    all is none.

    Parameters
    ----------
    safety : dict or None
        ``soft_lower_limit``, ``soft_upper_limit``, ``k_position``,
        ``k_velocity``; a missing or None value is not set.

    Returns
    -------
    str or None
    """
    if not isinstance(safety, dict):
        return None
    given = sorted(k for k, v in safety.items() if v is not None)
    if not given or "k_velocity" in given:
        return None
    return (f"safety_controller has {', '.join(given)} but no k_velocity, "
            f"which URDF requires (set k_velocity, or clear the "
            f"safety_controller)")


def validate(cfg, known_joints=None):
    """Structural problems of a joints.yaml config; empty when there are none.

    Reports :func:`~.configschema.problems` (the shape of every section,
    the keys and values of its entries, every top-level key, a child or a
    joint name in two rows: what the build refuses), and what makes the
    joint tree or a mimic reference ill-defined besides:

    - ``base`` is never a child;
    - the joint keys are unique (a row's ``name:`` if it has one, else
      ``parent__child``);
    - every ``mimic: {joint: ...}`` names a joint: a joint key of a row, a key
      of ``joint_names:``, a ``joint_names:`` display name owned by exactly one
      key (as :func:`sw2robot.exporter.model.resolve_mimic_masters` maps it),
      a row's pair written the other way round (see
      :class:`sw2robot.exporter.jointref.JointIndex`), or one of
      ``known_joints``;
    - a row's ``safety_controller`` has ``k_velocity`` whenever it has a
      value (see :func:`safety_problem`);
    - each key of ``joint_names:`` and each item of ``joint_reviewed:``
      names at most one joint, and no two of them in one section name the
      same joint (``a__b`` and ``b__a`` for one row, say).

    A ``joint_names:`` key that matches no row is not a problem: fixed joints
    the build adds for unlisted parts, and keys an older editor wrote, have
    one legitimately.

    Parameters
    ----------
    cfg : dict
        The loaded config (see :func:`loads`).
    known_joints : iterable of str, optional
        Joint names of the built model (e.g. those of the URDF the config
        produced).  A mimic may name a joint that no row lists -- one that
        ``mirror_limbs:`` generated, or a row end bound inside an expanded
        sub-assembly -- and only the build knows those; without this, such a
        master is reported.

    Returns
    -------
    list of str
        One message per problem.
    """
    if not isinstance(cfg, dict):
        return [f"the top level must be a mapping, got {type(cfg).__name__}"]
    try:
        check_sections(cfg)
    except ConfigError as e:
        # a section of the wrong shape: the one problem the rest cannot
        # be checked past
        return [str(e)]
    from .configschema import problems as schema_problems

    # the file as the one description holds it: keys, values, rows
    problems = schema_problems(cfg)
    rows = joint_rows_as_written(cfg)
    joint_names = name_map(cfg, "joint_names")
    children = set()
    keys = set()
    for row in rows:
        ends = _row_ends(row)
        if ends is not None:
            children.add(str(ends[1]))
            keys.add(row_id(row))
    base = cfg.get("base")
    if base is not None and str(base) in children:
        problems.append(f"base {str(base)!r} is the child of a joints row")
    owners = {}
    for key, display in joint_names.items():
        if display:
            owners.setdefault(str(display), []).append(str(key))
    masters = set(keys) | {str(k) for k in joint_names}
    masters |= {d for d, ks in owners.items() if len(ks) == 1}
    masters |= {str(j) for j in (known_joints or ())}
    index = JointIndex.from_rows(rows, joint_names)
    for row in rows:
        if not isinstance(row, dict):
            continue
        mimic = row.get("mimic")
        if not isinstance(mimic, dict) or not mimic.get("joint"):
            continue
        master = str(mimic["joint"])
        if master not in masters and index.match(master).how != "pair":
            ends = _row_ends(row)
            follower = (pair_key(*ends) if ends else repr(row))
            problems.append(f"joint {follower!r} mimics {master!r}, which "
                            f"names no joint")
    for row in rows:
        if not isinstance(row, dict):
            continue
        message = safety_problem(row.get("safety_controller")
                                 or row.get("safety"))
        if message is not None:
            ends = _row_ends(row)
            row_key = (pair_key(*ends) if ends else repr(row))
            problems.append(f"joint {row_key!r}: {message}")
    problems += index.section_problems(joint_names, "joint_names")
    reviewed = cfg.get("joint_reviewed")
    if isinstance(reviewed, list):
        problems += index.section_problems(reviewed, "joint_reviewed",
                                           by_child=True)
    return problems


def text_problems(text, known_joints=None):
    """Every problem of joints.yaml text: duplicate keys, syntax, structure.

    Parameters
    ----------
    text : str
        The joints.yaml text.
    known_joints : iterable of str, optional
        Passed to :func:`validate`.

    Returns
    -------
    list of tuple of str
        ``(ident, message)`` per problem.  ``ident`` leaves out line numbers,
        so the same problem compares equal in two versions of a file whose
        lines moved; ``message`` is what to show.
    """
    try:
        cfg, loader = read_yaml(text, lambda ld: ld.get_single_data(),
                                collecting=True)
    except yaml.YAMLError as e:
        return [("yaml syntax error", f"not valid YAML: {e}")]
    cfg = cfg or {}
    out = [(f"duplicate key {key!r}",
            f"duplicate key {key!r} at lines {first} and {second}")
           for key, first, second in loader.duplicates]
    out += [(m, m) for m in validate(cfg, known_joints)]
    return out
