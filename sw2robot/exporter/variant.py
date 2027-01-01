"""Build variants: coarser robots built from the same model.

A *variant* takes the fully expanded model (every CAD sub-assembly expanded)
and turns groups of its links into single rigid links.  Each collapsed CAD
sub-assembly becomes one link named after the sub-assembly instance; links
outside every collapsed sub-assembly stay as they are.  Nothing is
re-derived: the expanded model's joints, frames, inertial sources and names
are reused, joints inside a group disappear, and the URDF writer folds every
group into one link with skrobot's ``merge_fixed_links`` (which combines
visuals, collisions and inertials).

The joint into a variant link (its *boundary joint*) is the expanded model's
own joint across the group boundary.  When the only joint across a boundary
is a rigid mount (a servo horn screwed to the next module), the movable joint
that drives the mount inside the parent group is taken instead, and the
parts it moves join the child group: the horn then turns with the module it
carries, as it does in the CAD.

Variants are configured in joints.yaml and never change the normal build::

    variants:
      modules:                          # variant name
        default: no_expand              # mode of sub-assemblies not listed
        subassemblies:                  # CAD instance name -> mode
          body_servo-1: no_expand       #   no_expand: one link
          arm-1: expand                 #   expand: keep its parts as links
          gripper-1: auto               #   auto: one link unless it moves inside
        links:                          # variant link name -> settings
          leg_left_1:
            parent: base_link_group     # pick the parent among several
            origin: {link: leg_left_1__leg_link1_2}
            #   or {subassembly_coordinate_system: <frame of the sub-assembly>}
            #   or {coordinate_system: <frame of the top assembly>}
            joint:                      # the boundary joint into this link
              source: <expanded joint name>   # when detection is ambiguous
              type: revolute            # fixed | revolute | continuous | prismatic
              lower: -1.57              # limits / effort / velocity override
              upper: 1.57
              axis_reference: <top-level reference axis>   # or axis: [x, y, z]
        drop_joints: [<expanded joint name>]   # break a loop
        configuration: <SolidWorks configuration>   # build from its snapshot
        settings:                       # joint-config keys replaced for this
          joint_names: {...}            #   variant (mappings merge, lists
          joints: [...]                 #   and scalars replace)

A variant naming a ``configuration`` is built from that SolidWorks
configuration's saved snapshot (an extraction with
``--all-configurations``, see :mod:`~.snapshots`) instead of the package's
active configuration: a configuration can suppress components the normal
build has.  ``settings`` replaces joint-config keys for the variant alone
(:func:`~.jointcfg.merge_settings`), e.g. the joint names or limits of the
configuration it is built from.  Both apply to the expanded model the
variant is collapsed from, so its sub-assembly modes work as for any
variant; a robot without sub-assemblies builds the same links either way.

Names: links and joints are named as in the expanded model (internal names,
before ``link_names`` / ``joint_names`` renames), and a collapsed
sub-assembly's link is named like the sub-assembly's own link.  The renames
then apply to the variant's output exactly as to the normal build's.
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field, replace

import numpy as np
from skrobot.coordinates.math import (
    orthonormalize_rotation_matrix,
    rpy2homogeneous,
)

from . import report as _report
from . import representation
from .geometry import matrix_to_xyz_rpy
from .instance_tree import find_subgraph, instanced_file, level_anchors
from .joint_types import (
    RANGE_CONFIG,
    has_range,
    is_movable,
    is_rotary,
    is_single_dof,
    range_end,
    takes_axis,
)
from .jointcfg import (
    CALIBRATION_RANGE,
    JOINT_TYPES,
    LEGACY_VARIANT_KEYS,
    SAFETY_RANGE,
    blank_limits,
    blank_limits_note,
    limit_problem,
    turned_range,
)
from .mass_model import in_frame
from .model import UNDRIVEN, _negated_mimic
from .name_index import below, rule_matches, within
from .namecfg import name_map, names_section
from .representation import RepresentationPolicy
from .rigid_groups import lumped_links, variant_group

VARIANTS_KEY = "variants"
# the variant the deprecated top-level sub-assembly keys are read as
LEGACY_VARIANT_NAME = "collapsed"
LEGACY_KEYS = LEGACY_VARIANT_KEYS

MODES = ("auto", "expand", "no_expand")
DEFAULT_MODE = "no_expand"
ORIGIN_KINDS = ("link", "subassembly_coordinate_system", "coordinate_system")
# two joints move about (or along) one line within these (metres, |cos|)
_COAXIAL_TOL = 2e-3
_COAXIAL_PARALLEL = 0.999

# the joint config's per-link settings, each key resolved to one link by
# linkref.LinkIndex (model.apply_link_overrides, collision, ros_export)
LINK_SETTING_KEYS = ("densities", "masses", "inertial", "mass_only",
                     "frame_only",
                     "collision", "colors", "materials")
# those a variant link's own name answers to as well (pbr.part_keys)
VARIANT_LINK_SETTING_KEYS = ("colors", "materials")
# the parts a folded-link error lists before "... (N more)"
_PARTS_SHOWN = 6

_VARIANT_KEYS = ("default", "subassemblies", "links", "drop_joints",
                 "configuration", "settings")
_LINK_KEYS = ("parent", "origin", "joint")
_JOINT_KEYS = ("source", "type", "lower", "upper", "effort", "velocity",
               "axis", "axis_reference")

# a rotary joint turns about the line through its child link's origin, so the
# variant link's origin must lie on the joint axis (metres)
ON_AXIS_TOLERANCE = 1e-6
# a CAD frame whose rotation block deviates more than this from a rotation
# is scaled or sheared, not just carrying float drift
RIGID_TOLERANCE = 1e-6
# a direction shorter than this has no usable direction
_MIN_NORM = 1e-12


class VariantError(ValueError):
    """A variant that cannot be built: bad settings or an unresolvable plan."""


# --------------------------------------------------------------- schema
@dataclass
class JointSpec:
    """Settings for the boundary joint into one variant link."""

    source: str | None = None
    type: str | None = None
    lower: float | None = None
    upper: float | None = None
    effort: float | None = None
    velocity: float | None = None
    axis: list | None = None
    axis_reference: str | None = None


@dataclass
class LinkSpec:
    """Settings for one variant link."""

    parent: str | None = None
    origin: tuple | None = None          # (kind, name) with kind in ORIGIN_KINDS
    joint: JointSpec | None = None


@dataclass
class VariantSpec:
    """A parsed ``variants:`` entry."""

    name: str
    default: str = DEFAULT_MODE
    subassemblies: dict = field(default_factory=dict)
    links: dict = field(default_factory=dict)
    drop_joints: list = field(default_factory=list)
    # the SolidWorks configuration it is built from (None: the active one)
    configuration: str | None = None
    # joint-config keys it replaces (jointcfg.merge_settings)
    settings: dict = field(default_factory=dict)


def _migration_note(message):
    """A ``FutureWarning`` for a setting in an older form, also recorded in
    the build report (:mod:`sw2robot.exporter.report`)."""
    from . import report
    warnings.warn(message, FutureWarning, stacklevel=3)
    report.note("migration", message, echo=False)


def _where(name, *path):
    return "variants." + ".".join([str(name), *[str(p) for p in path]])


def _require_map(value, where):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise VariantError(f"{where} must be a mapping")
    return value


def _variants_map(config):
    """The ``variants:`` mapping of ``config``, its names checked.

    A name YAML reads as something other than a string (``2024:``,
    ``on:``) is refused: looked up as the string the user passes, it would
    never match.

    Raises
    ------
    VariantError
        When ``variants:`` is no mapping or a name is not a string.
    """
    raw = _require_map(config.get(VARIANTS_KEY), VARIANTS_KEY)
    for key in raw:
        if not isinstance(key, str):
            raise VariantError(
                f"{VARIANTS_KEY}: the name {key!r} is read as "
                f"{type(key).__name__}, not text; quote the name in the "
                "joints.yaml")
    return raw


def _check_keys(raw, allowed, where):
    unknown = sorted(str(k) for k in raw if k not in allowed)
    if unknown:
        raise VariantError(f"{where}: unknown key(s) {unknown}; "
                           f"use {list(allowed)}")


def _number(value, where):
    if value is None:
        return None
    if isinstance(value, bool):
        raise VariantError(f"{where} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise VariantError(f"{where} must be a number") from None
    if not np.isfinite(number):
        raise VariantError(f"{where} must be a finite number")
    return number


def _parse_mode(value, where):
    # YAML reads a bare `off`/`no` as False; modes are words, never booleans
    mode = str(value).strip() if value is not None else ""
    if mode not in MODES:
        raise VariantError(f"{where} must be one of {list(MODES)}, "
                           f"not {value!r}")
    return mode


def _parse_origin(raw, where):
    if raw is None:
        return None
    if not isinstance(raw, dict) or len(raw) != 1:
        raise VariantError(
            f"{where} must be a mapping with exactly one of "
            f"{list(ORIGIN_KINDS)}")
    kind, name = next(iter(raw.items()))
    if kind not in ORIGIN_KINDS:
        raise VariantError(f"{where}: unknown origin kind {kind!r}; "
                           f"use one of {list(ORIGIN_KINDS)}")
    if not name:
        raise VariantError(f"{where}.{kind} needs a name")
    return (str(kind), str(name))


def _parse_joint(raw, where):
    if raw is None:
        return None
    raw = _require_map(raw, where)
    _check_keys(raw, _JOINT_KEYS, where)
    jtype = raw.get("type")
    if jtype is not None and jtype not in JOINT_TYPES:
        raise VariantError(f"{where}.type must be one of {list(JOINT_TYPES)}, "
                           f"not {jtype!r}")
    axis = raw.get("axis")
    if axis is not None:
        if not isinstance(axis, (list, tuple)) or len(axis) != 3:
            raise VariantError(f"{where}.axis must be [x, y, z]")
        axis = [_number(v, f"{where}.axis") for v in axis]
        if float(np.linalg.norm(axis)) <= _MIN_NORM:
            raise VariantError(f"{where}.axis has no direction")
    if axis is not None and raw.get("axis_reference"):
        raise VariantError(f"{where}: set axis or axis_reference, not both")
    spec = JointSpec(
        source=str(raw["source"]) if raw.get("source") else None,
        type=jtype,
        lower=_number(raw.get("lower"), f"{where}.lower"),
        upper=_number(raw.get("upper"), f"{where}.upper"),
        effort=_number(raw.get("effort"), f"{where}.effort"),
        velocity=_number(raw.get("velocity"), f"{where}.velocity"),
        axis=axis,
        axis_reference=(str(raw["axis_reference"])
                        if raw.get("axis_reference") else None))
    # an effort or velocity of 0 passes: it states nothing (blank_limits)
    problem = limit_problem(spec.lower, spec.upper, spec.effort,
                            spec.velocity)
    if problem is not None:
        raise VariantError(f"{where}: {problem}")
    return spec


def parse_variant(name, raw):
    """Validate one ``variants:`` entry.

    Parameters
    ----------
    name : str
        The variant name (the key under ``variants:``).
    raw : dict or None
        Its settings as loaded from YAML.

    Returns
    -------
    VariantSpec

    Raises
    ------
    VariantError
        On any malformed setting.
    """
    name = str(name)
    if not name:
        raise VariantError("a variant needs a name")
    raw = _require_map(raw, _where(name))
    _check_keys(raw, _VARIANT_KEYS, _where(name))
    spec = VariantSpec(name=name)
    if raw.get("default") is not None:
        spec.default = _parse_mode(raw["default"], _where(name, "default"))
    subs = _require_map(raw.get("subassemblies"), _where(name, "subassemblies"))
    for sub, mode in subs.items():
        spec.subassemblies[str(sub)] = _parse_mode(
            mode, _where(name, "subassemblies", sub))
    links = _require_map(raw.get("links"), _where(name, "links"))
    for link, lraw in links.items():
        where = _where(name, "links", link)
        lraw = _require_map(lraw, where)
        _check_keys(lraw, _LINK_KEYS, where)
        spec.links[str(link)] = LinkSpec(
            parent=str(lraw["parent"]) if lraw.get("parent") else None,
            origin=_parse_origin(lraw.get("origin"), where + ".origin"),
            joint=_parse_joint(lraw.get("joint"), where + ".joint"))
    drops = raw.get("drop_joints") or []
    if not isinstance(drops, list):
        raise VariantError(f"{_where(name, 'drop_joints')} must be a list")
    spec.drop_joints = [str(x) for x in drops if x is not None]
    spec.configuration = _parse_configuration(raw.get("configuration"),
                                              _where(name, "configuration"))
    spec.settings = _parse_settings(raw.get("settings"),
                                    _where(name, "settings"))
    return spec


def _parse_configuration(value, where):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise VariantError(f"{where} must be a SolidWorks configuration name; "
                           "quote a name YAML reads as a number or a boolean")
    return value


def _parse_settings(value, where):
    from .jointcfg import unknown_key_problems

    settings = _require_map(value, where)
    if VARIANTS_KEY in settings:
        raise VariantError(f"{where} cannot hold {VARIANTS_KEY}:")
    problems = unknown_key_problems(settings)
    if problems:
        raise VariantError(f"{where}: " + "; ".join(
            p.replace("top-level key", "key") for p in problems))
    return dict(settings)


def unparse_variant(spec):
    """The ``variants:`` entry (a plain dict) for ``spec``, minimal form."""
    out = {}
    if spec.default != DEFAULT_MODE:
        out["default"] = spec.default
    if spec.subassemblies:
        out["subassemblies"] = dict(spec.subassemblies)
    links = {}
    for link, ls in spec.links.items():
        entry = {}
        if ls.parent:
            entry["parent"] = ls.parent
        if ls.origin:
            entry["origin"] = {ls.origin[0]: ls.origin[1]}
        if ls.joint is not None:
            joint = {k: getattr(ls.joint, k) for k in _JOINT_KEYS
                     if getattr(ls.joint, k) is not None}
            if joint:
                entry["joint"] = joint
        if entry:
            links[link] = entry
    if links:
        out["links"] = links
    if spec.drop_joints:
        out["drop_joints"] = list(spec.drop_joints)
    if spec.configuration is not None:
        out["configuration"] = spec.configuration
    if spec.settings:
        out["settings"] = copy.deepcopy(spec.settings)
    return out


def has_legacy_keys(config):
    """True when ``config`` carries any deprecated top-level sub-assembly key."""
    return isinstance(config, dict) and any(
        config.get(k) is not None for k in LEGACY_KEYS)


def variant_names(config):
    """Names of the variants ``config`` defines, in file order.

    A config that still uses the deprecated top-level sub-assembly keys has
    one more, :data:`LEGACY_VARIANT_NAME`, unless ``variants:`` already
    defines it.
    """
    if not isinstance(config, dict):
        return []
    names = list(_variants_map(config))
    if has_legacy_keys(config) and LEGACY_VARIANT_NAME not in names:
        names.append(LEGACY_VARIANT_NAME)
    return names


# characters a Windows file name cannot hold; a variant's name is part of its
# URDF's file name, so a name holding one is refused on every platform
_FILE_NAME_FORBIDDEN = '<>:"/\\|?*'


def _package_names(robot_name):
    """The default package names a build of ``robot_name`` writes (ROS,
    Isaac Sim and MuJoCo), lowercased: a case-insensitive file system
    holds ``Foo_mjcf`` and ``foo_mjcf`` in one directory."""
    from .mjcf_export import mjcf_pkg_name
    from .ros_export import ros_pkg_name

    return {ros_pkg_name(robot_name),
            ros_pkg_name(robot_name + "_isaac"),
            mjcf_pkg_name(robot_name).lower()}


def variant_robot_name(robot_name, name, config=None):
    """The robot name variant ``name`` is built and packaged under.

    The variant's URDF is ``urdf/<robot>_<name>.urdf`` and its packages are
    named after ``<robot>_<name>``, sanitised the way every package name is
    (:func:`~sw2robot.exporter.ros_export.ros_pkg_name`,
    :func:`~sw2robot.exporter.mjcf_export.mjcf_pkg_name`).  Sanitising drops
    every character but ASCII letters, digits and ``_``, so ``モジュール``
    would leave ``<robot>`` alone and overwrite the normal robot's packages;
    such a name is refused here, the one place a variant's name becomes a
    file or package name.  So is a name the URDF's file name cannot carry on
    Windows (:data:`_FILE_NAME_FORBIDDEN`, a control character, a trailing
    ``.`` or space), on every platform, so a joint config builds the same
    everywhere; ``&`` and ``'`` are fine, the URDF escapes them.

    Parameters
    ----------
    robot_name : str
        The normal robot's name.
    name : str
        The variant name.
    config : dict, optional
        The joint config; its other variants must not share a package name
        with this one.

    Returns
    -------
    str
        ``<robot_name>_<name>``.

    Raises
    ------
    VariantError
        When ``name`` holds a character a Windows file name cannot (a path
        separator among them) or ends with ``.`` or a space, has no ASCII
        letter or digit,
        or its packages would take the normal robot's or another variant's
        names.
    """
    name = str(name)
    rule = ("a variant name needs ASCII letters or digits (a-z, 0-9) that "
            "set its package names apart; rename the variant")
    bad = sorted({c for c in name
                  if c in _FILE_NAME_FORBIDDEN or ord(c) < 32})
    if bad:
        shown = ", ".join(repr(c) for c in bad)
        raise VariantError(
            f"variant {name!r}: a variant name cannot hold {shown}, since "
            f"it names the file urdf/<robot>_<name>.urdf and a file name "
            f"(on Windows) cannot hold {_FILE_NAME_FORBIDDEN} or a control "
            f"character; rename the variant")
    if name.endswith((".", " ")):
        raise VariantError(
            f"variant {name!r}: a variant name cannot end with '.' or ' ', "
            f"since it names the file urdf/<robot>_<name>.urdf and Windows "
            f"drops them from a file name; rename the variant")
    stem = f"{robot_name}_{name}"
    own = _package_names(stem)
    clash = own & _package_names(robot_name)
    if not any(c.isascii() and c.isalnum() for c in name):
        raise VariantError(
            f"variant {name!r} has no ASCII letter or digit, so its "
            f"packages would take the normal robot's names "
            f"({', '.join(sorted(clash))}); {rule}")
    if clash:
        raise VariantError(
            f"variant {name!r}: its packages would be named "
            f"{', '.join(sorted(clash))}, which the normal robot "
            f"{robot_name!r} writes; {rule}")
    for other in variant_names(config):
        if other == name:
            continue
        clash = own & _package_names(f"{robot_name}_{other}")
        if clash:
            raise VariantError(
                f"variant {name!r}: its packages would be named "
                f"{', '.join(sorted(clash))}, like variant {other!r}'s; "
                f"{rule}")
    return stem


def _split_edge(edge, known_links):
    """``parent__child`` -> (parent, child) using the known link names; link
    names contain ``__`` themselves, so only a split into two known names
    counts."""
    parts = str(edge).split("__")
    for i in range(1, len(parts)):
        parent = "__".join(parts[:i])
        child = "__".join(parts[i:])
        if parent in known_links and child in known_links:
            return parent, child
    return None


def migrate_legacy(config, graph, known_links=()):
    """The ``variants:`` entry equivalent to the deprecated top-level keys.

    Parameters
    ----------
    config : dict
        A joint config carrying some of :data:`LEGACY_KEYS`.
    graph : GraphState
        The CAD graph: the old keys fell back to the top-level ``expand:`` /
        ``no_expand:`` substring lists for sub-assemblies they did not name,
        which is resolved here into explicit per-instance modes.
    known_links : iterable of str
        Link names of the expanded model and of the sub-assembly links, used
        to split the old ``parent__child`` edge keys.

    Returns
    -------
    dict
        Raw settings for a :data:`LEGACY_VARIANT_NAME` variant.
    """
    known = set(known_links)
    subs = {}
    for c in getattr(graph, "components", None) or []:
        if instanced_file(c):
            subs[c.name] = c.link_name
            known.add(c.link_name)
    modes = {str(k): str(v) for k, v in
             (config.get("subassembly_modes") or {}).items()
             if str(v) in MODES}
    expand = [str(x) for x in config.get("expand") or []]
    no_expand = [str(x) for x in config.get("no_expand") or []]
    for name in subs:
        if name in modes:
            continue
        if rule_matches("legacy_no_expand", no_expand, name):
            continue                        # same as the default
        if rule_matches("legacy_expand", expand, name):
            modes[name] = "expand"
    links = {}

    def entry(link):
        return links.setdefault(link, {})

    for name, parent in (config.get("subassembly_parent_overrides")
                         or {}).items():
        if parent and name in subs:
            entry(subs[name])["parent"] = str(parent)
    sources = config.get("subassembly_frame_sources") or {}
    frame_names = config.get("subassembly_frame_names") or {}
    for name, origin in (config.get("subassembly_origin_links") or {}).items():
        if origin and name in subs and not sources.get(name):
            entry(subs[name])["origin"] = {"link": str(origin)}
    kind_of = {"subassembly_coordinate_system": "subassembly_coordinate_system",
               "top_level_coordinate_system": "coordinate_system"}
    for name, source in sources.items():
        kind = kind_of.get(str(source))
        frame = frame_names.get(name)
        if kind and frame and name in subs:
            entry(subs[name])["origin"] = {kind: str(frame)}
    renamed = {str(v): str(k) for k, v in
               name_map(config, "joint_names").items()}

    def internal(joint):
        return renamed.get(str(joint), str(joint))

    for name, joint in (config.get("subassembly_driver_joints")
                        or {}).items():
        if joint and name in subs:
            entry(subs[name]).setdefault("joint", {})["source"] = \
                internal(joint)
    for edge, joint in (config.get("collapsed_driver_joints") or {}).items():
        pair = _split_edge(edge, known)
        if joint and pair:
            entry(pair[1]).setdefault("joint", {})["source"] = internal(joint)
    axis_sources = config.get("collapsed_joint_axis_sources") or {}
    axis_names = config.get("collapsed_joint_axis_names") or {}
    for edge, source in axis_sources.items():
        pair = _split_edge(edge, known)
        axis = axis_names.get(edge)
        if str(source) == "top_level_reference_axis" and axis and pair:
            entry(pair[1]).setdefault("joint", {})["axis_reference"] = \
                str(axis)
    out = {}
    if modes:
        out["subassemblies"] = modes
    if links:
        out["links"] = links
    drops = [internal(x) for x in
             config.get("subassembly_cycle_break_joints") or [] if x]
    if drops:
        out["drop_joints"] = drops
    return out


def variant_spec(config, name, graph=None, known_links=()):
    """The parsed settings of variant ``name`` in ``config``.

    The deprecated top-level sub-assembly keys are read as the variant
    :data:`LEGACY_VARIANT_NAME` (with a one-line deprecation warning) when
    ``variants:`` does not define that name itself.

    Raises
    ------
    VariantError
        When ``config`` defines no variant ``name`` or its settings are
        malformed.
    """
    config = config if isinstance(config, dict) else {}
    raw = _variants_map(config)
    if name in raw:
        if name == LEGACY_VARIANT_NAME and has_legacy_keys(config):
            _migration_note(
                "joints.yaml: the top-level sub-assembly keys are ignored "
                f"because variants.{name} is defined")
        return parse_variant(name, raw[name])
    if name == LEGACY_VARIANT_NAME and has_legacy_keys(config):
        if graph is None:
            raise VariantError(
                "reading the deprecated sub-assembly keys needs the CAD graph")
        present = [k for k in LEGACY_KEYS if config.get(k) is not None]
        _migration_note(
            f"joints.yaml: {', '.join(present)} are deprecated; read as "
            f"variants.{LEGACY_VARIANT_NAME} (the editor saves that form)")
        return parse_variant(name, migrate_legacy(config, graph, known_links))
    known = variant_names(config)
    raise VariantError(f"no variant {name!r} in the joint config; "
                       f"it defines {known}")


# --------------------------------------------------------------- grouping
# the sub-assembly panel's words for a Representation's reason
_ROW_REASONS = {
    representation.NO_EXPAND: "one link (no_expand)",
    representation.EXPAND: "expanded (expand)",
    representation.MOVES: "expanded (auto: moves inside)",
    representation.RIGID: "one link (auto: rigid inside)",
    representation.SOLVED_RIGID: "one link (auto: solved as rigid in CAD)",
    representation.FRAME_ONLY: "one link (hidden in the CAD)",
    representation.NO_INTERNALS: "one link (no parts extracted)",
    representation.NO_LOADED_PARTS: "one link (no loaded parts)",
    representation.HELD: "one link (SW2URDF link)",
    representation.HELD_PART_INSIDE: "expanded (SW2URDF link inside)",
}


def subassembly_rows(graph, spec, config=None, hold=None):
    """Which top-level CAD sub-assemblies the variant collapses, and why.

    Parameters
    ----------
    graph : GraphState
        The CAD graph.
    spec : VariantSpec
        The variant settings.
    config : dict, optional
        The joint config (the rules for what moves inside an instance).
    hold : iterable of str, optional
        The instances an embedded SW2URDF configuration holds
        (``RobotModel.sw2urdf_hold`` of the expanded model).

    Returns
    -------
    list of dict
        One row per sub-assembly instance, sorted by name, with ``name``,
        ``link_name``, ``path``, ``children``, ``internal_edges``,
        ``movable``, ``mode`` (effective), ``mode_source`` (``saved`` |
        ``default``), ``collapsed`` and ``reason``.

    Notes
    -----
    The variant keeps an instance whole or expands it by the
    :class:`~.representation.RepresentationPolicy` of the normal build, with
    the variant's modes in place of ``expand:`` / ``no_expand:``.  An
    instance the expanded model could not expand (hidden, no parts
    extracted, every part suppressed) is one link whatever its mode.
    An instance ``hold`` lists is one link unless its mode is ``expand``.
    """
    config = config if isinstance(config, dict) else {}
    subs = getattr(graph, "subassemblies", None) or {}
    policy = RepresentationPolicy.for_variant(graph, config,
                                              spec.subassemblies, spec.default,
                                              hold=hold)
    names = {node.name for node in policy.tree.roots if node.instanced_file}
    out = []
    for c in getattr(graph, "components", None) or []:
        if c.name not in names:
            continue
        sub = find_subgraph(subs, c)
        mode = spec.subassemblies.get(c.name)
        source = "saved" if mode else "default"
        mode = mode or spec.default
        node = policy.node(c.name)
        rep = policy.decide(node, frame_only=node.hidden)
        out.append({
            "name": c.name, "link_name": c.link_name, "path": c.part_path,
            "children": len(sub.components) if sub else 0,
            "internal_edges": len(sub.edges) if sub else 0,
            "movable": policy.moves_inside(node), "mode": mode,
            "mode_source": source, "collapsed": rep.whole,
            "reason": _ROW_REASONS[rep.reason],
        })
    out.sort(key=lambda r: r["name"])
    return out


def unknown_subassemblies(graph, spec):
    """Names in ``spec.subassemblies`` that are no top-level CAD
    sub-assembly of ``graph``."""
    names = {c.name for c in getattr(graph, "components", None) or []
             if instanced_file(c)}
    return sorted(set(spec.subassemblies) - names)


def expanded_config(config):
    """``config`` with every sub-assembly expanded (the variant's source)."""
    cfg = dict(config) if isinstance(config, dict) else {}
    cfg["expand"] = [""]            # substring of every name
    cfg["no_expand"] = []
    return cfg


def expanded_model(graph, config=None, meshes_dir=None, base_hint=None,
                   exclude=None, spec=None, plane_config=None, problems=None):
    """The model with every CAD sub-assembly expanded.

    ``base_hint`` / ``exclude`` / ``meshes_dir`` are passed to
    :func:`~sw2robot.exporter.model.build_model` as for the normal build.
    With ``spec`` (a :class:`VariantSpec`) it is the model that variant is
    collapsed from: an instance an embedded SW2URDF configuration holds is
    kept whole, as in the normal build, unless the variant's mode for it is
    ``expand`` (:meth:`~.representation.RepresentationPolicy.
    for_variant_source`).  ``plane_config`` is the joint config without
    the variant's ``settings:`` (what :func:`variant_inputs` was given): the
    ``mirror_limbs:`` planes are planes of its root frame, whatever root the
    variant's settings give it.  ``problems`` (a list) takes the
    ``ConfigError`` of each ``joints:`` row the expanded model cannot place,
    the row left out; without it the first one is raised.
    """
    from .model import build_model

    modes = None if spec is None else (spec.subassemblies, spec.default)
    return build_model(graph, base_hint=base_hint,
                       config=expanded_config(config), exclude=exclude,
                       meshes_dir=meshes_dir, variant_modes=modes,
                       plane_config=plane_config, variant_source=True,
                       problems=problems)


def source_spec(config, name, graph=None):
    """Variant ``name``'s settings, read before its expanded model is built.

    The sub-assembly modes, which is what :func:`expanded_model` reads, do
    not depend on the expanded model's link names; the read that has them
    (:func:`variant_spec`) comes after and is the one that notes deprecated
    keys, so this one records nothing.

    Raises
    ------
    VariantError
        As :func:`variant_spec`.
    """
    from . import report

    with warnings.catch_warnings(), report.ignoring():
        warnings.simplefilter("ignore", FutureWarning)
        return variant_spec(config, name, graph=graph)


def variant_inputs(graph, config, name, pkg_dir=None):
    """What variant ``name`` is built from: its graph, its joint config and
    its meshes folder.

    The graph is the package's own unless the variant names a
    ``configuration`` other than the one the package holds; that one's saved
    snapshot is read then (:mod:`~.snapshots`), its mesh paths made relative
    to the package so the URDF written into ``urdf/`` finds them; what the
    build writes (mirrored limbs, collision meshes) still goes into the
    package's ``meshes/``.  The joint
    config has the variant's ``settings`` merged over the shared settings
    (:func:`~.jointcfg.merge_settings`).  A name ``config`` does not define
    (a variant the editor has not saved yet) reads as one with neither.

    Parameters
    ----------
    graph : GraphState
        The package's graph (its active configuration).
    config : dict or None
        The joint config.
    name : str
        The variant.
    pkg_dir : str, optional
        The package; needed for a variant that names a configuration.

    Returns
    -------
    (GraphState, dict, str or None)
        The graph, the joint config and the package's meshes folder (None
        without ``pkg_dir``).

    Raises
    ------
    VariantError
        When the variant's settings are malformed, or it names a
        configuration the package has no snapshot of.
    """
    import os

    from . import snapshots
    from .jointcfg import merge_settings

    cfg = config if isinstance(config, dict) else {}
    meshes_dir = os.path.join(pkg_dir, "meshes") if pkg_dir else None
    raw = _variants_map(cfg).get(name)
    if raw is None:
        return graph, config, meshes_dir
    raw = _require_map(raw, _where(name))
    settings = _parse_settings(raw.get("settings"), _where(name, "settings"))
    wanted = _parse_configuration(raw.get("configuration"),
                                  _where(name, "configuration"))
    if settings:
        config = merge_settings(cfg, settings)
    if wanted is None or wanted == getattr(graph, "configuration", None):
        return graph, config, meshes_dir
    where = _where(name, "configuration")
    if not pkg_dir:
        raise VariantError(f"{where}: {wanted!r} is read from the package's "
                           "saved configurations; build it from the package")
    try:
        index = snapshots.read(pkg_dir)
    except ValueError as e:
        raise VariantError(f"{where}: {e}") from e
    if not index:
        raise VariantError(
            f"{where}: the package has no saved configurations; extract it "
            f"with --all-configurations to build from {wanted!r}")
    try:
        snapshot = snapshots.load_state(pkg_dir, index, wanted)
    except ValueError as e:
        raise VariantError(f"{where}: {e}") from e
    return snapshot, config, meshes_dir


def check_inputs(graph, config, spec):
    """Refuse to build ``spec`` from inputs :func:`variant_inputs` did not
    resolve: the package's own graph or the shared settings would build a
    variant that only looks like the one asked for.

    Raises
    ------
    VariantError
    """
    from .jointcfg import merge_settings

    if (spec.configuration is not None
            and spec.configuration != getattr(graph, "configuration", None)):
        raise VariantError(
            f"{_where(spec.name, 'configuration')}: built from "
            f"{getattr(graph, 'configuration', None)!r} instead of "
            f"{spec.configuration!r}; resolve it with variant_inputs")
    cfg = config if isinstance(config, dict) else {}
    if spec.settings and merge_settings(cfg, spec.settings) != cfg:
        raise VariantError(
            f"{_where(spec.name, 'settings')}: not merged into the joint "
            "config; resolve it with variant_inputs")


def _pose_matrix(xyz, rpy):
    """4x4 from a URDF ``xyz`` / ``rpy`` pair."""
    M = rpy2homogeneous(*[float(v) for v in rpy])
    M[:3, 3] = [float(v) for v in xyz]
    return M


def _visual_matrix(comp):
    return _pose_matrix(comp.visual_xyz, comp.visual_rpy)


def _rigid(M, what):
    M = np.array(M, float).reshape(4, 4)
    R = orthonormalize_rotation_matrix(M[:3, :3])
    if np.abs(R - M[:3, :3]).max() > RIGID_TOLERANCE:
        raise VariantError(f"{what} is not a rigid transform (its rotation "
                           f"block is scaled or sheared)")
    M[:3, :3] = R
    return M


def link_frames(model):
    """World (CAD assembly) frame of every link at the zero joint position.

    The base link's frame comes from its component (assembly pose and mesh
    origin); every other frame follows from the joint origins, so the frames
    are exactly the ones the written URDF describes.
    """
    comps = {c.link_name: c for c in model.components}
    base = comps[model.base_link]
    frames = {model.base_link:
              base.world @ np.linalg.inv(_visual_matrix(base))}
    children = {}
    for j in model.joints:
        children.setdefault(j.parent, []).append(j)
    stack = [model.base_link]
    while stack:
        link = stack.pop()
        for j in children.get(link, ()):
            frames[j.child] = frames[link] @ _pose_matrix(j.xyz, j.rpy)
            stack.append(j.child)
    return frames


def _subtree(start, children):
    seen, stack = [], [start]
    while stack:
        link = stack.pop()
        seen.append(link)
        stack.extend(j.child for j in children.get(link, ()))
    return seen


def _tree_order(model, children):
    """Joints in breadth-first order from the base link."""
    out, queue = [], [model.base_link]
    while queue:
        link = queue.pop(0)
        for j in children.get(link, ()):
            out.append(j)
            queue.append(j.child)
    return out


# --------------------------------------------------------------- plan
@dataclass
class VariantPlan:
    """How the expanded model's links map onto a variant's links.

    ``group_of`` maps every expanded link to its variant link; ``groups``
    holds, per variant link, ``members`` (expanded links), ``subassembly``
    (the collapsed CAD instance name, or None), ``entry`` (the member the
    boundary joint enters), ``candidates`` (expanded joints that could be
    the boundary joint) and ``drivers`` (those of them that are movable
    joints inside the parent group driving a mount).  ``boundary`` maps a variant link to its boundary
    joint's expanded name, ``promoted`` lists the variant links whose
    boundary joint was taken from inside the parent group, ``cut`` lists
    joints left out because another joint enters the same link, and
    ``frames`` holds each variant link's world frame.  ``excluded_links`` is
    :func:`excluded_link_names`.  ``issues`` are dicts
    with ``severity`` (``error`` | ``warning`` | ``info``), ``code`` and
    ``message``; any error makes the plan unbuildable.
    """

    spec: VariantSpec
    base_link: str
    group_of: dict
    groups: dict
    boundary: dict = field(default_factory=dict)
    promoted: dict = field(default_factory=dict)
    cut: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    frames: dict = field(default_factory=dict)
    link_world: dict = field(default_factory=dict)
    origins: dict = field(default_factory=dict)
    joints: dict = field(default_factory=dict)
    issues: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    excluded_links: dict = field(default_factory=dict)

    @property
    def links_without_exclude(self):
        """The variant links there would be were nothing excluded in the
        normal robot (:func:`excluded_link_names`)."""
        return _links_without_exclude(self.groups, self.excluded_links)

    @property
    def ok(self):
        return not any(i["severity"] == "error" for i in self.issues)

    def errors(self):
        return [i for i in self.issues if i["severity"] == "error"]


def _issue(plan, severity, code, message, **extra):
    plan.issues.append({"severity": severity, "code": code,
                        "message": message, **extra})


def subassembly_member_links(model, name):
    """Links of ``model`` built from the parts of CAD sub-assembly ``name``.

    A ``mirror_limbs:`` copy keeps the instance name of the part it was
    copied from (plus ``__mirrored``), but it is no part of that
    sub-assembly: it belongs to its own, mirrored limb.
    """
    return [c.link_name for c in model.components
            if below(c.name, name)
            and getattr(c, "mirrored_from", None) is None]


def _folds_opened(row):
    """Whether the variant folds the riders of a sub-assembly it opened.

    An instance opened for an SW2URDF link inside it (``held_part_inside``)
    is expanded whatever its mode.  Its parts no SW2URDF link lists ride
    the links on fixed rows; the variant folds them into those links when
    its mode would have kept the instance whole: ``no_expand``, or
    ``auto`` with nothing moving inside it.
    """
    if row["reason"] != _ROW_REASONS[representation.HELD_PART_INSIDE]:
        return False
    if row["mode"] == representation.MODE_NO_EXPAND:
        return True
    return row["mode"] == representation.MODE_AUTO and not row["movable"]


def _opened_riders(model, name):
    """The links of sub-assembly ``name`` that ride an SW2URDF link.

    Parameters
    ----------
    model : RobotModel
        The expanded model.
    name : str
        A sub-assembly instance opened for an SW2URDF link inside it.

    Returns
    -------
    dict
        Link -> the SW2URDF link it rides: a link of a part no SW2URDF link
        holds, joined to a link inside ``name`` that one holds by fixed
        joints through such parts alone.
    """
    hold = [str(path).lower() for path in model.sw2urdf_hold]
    members = set(subassembly_member_links(model, name))
    comp_by_link = {c.link_name: c for c in model.components}
    parent_joint = {j.child: j for j in model.joints}

    def held(link):
        path = comp_by_link[link].name.lower()
        return any(within(path, h) for h in hold)

    out = {}
    for m in sorted(members):
        if held(m):
            continue
        link = m
        while True:
            j = parent_joint.get(link)
            if j is None or is_movable(j.jtype) or j.parent not in members:
                break
            if held(j.parent):
                out[m] = j.parent
                break
            link = j.parent
    return out


def normal_link_parts(expanded, normal, link):
    """The components of ``expanded`` that the normal build's ``link`` is.

    A link of the normal build is one part, or a CAD sub-assembly the normal
    build keeps whole; the expanded model has that part, or the
    sub-assembly's parts (instance names under its own).  A ``mirror_limbs:``
    copy keeps the instance name of the part it was copied from (plus
    ``__mirrored``), so instance names alone mix a limb with its copies: a
    copy is matched to a copy made by the same ``mirror_limbs:`` entry from
    a part of the link the normal copy was made from.

    Parameters
    ----------
    expanded : RobotModel
    normal : RobotModel
    link : str
        A component link name of ``normal``.

    Returns
    -------
    list of Component
    """
    x_comps = {c.link_name: c for c in expanded.components}
    n_comps = {c.link_name: c for c in normal.components}

    def made_of(part, comp):
        p_src = getattr(part, "mirrored_from", None)
        n_src = getattr(comp, "mirrored_from", None)
        if n_src is None:
            return p_src is None and within(part.name, comp.name)
        return (p_src is not None
                and getattr(part, "mirror_spec", None)
                == getattr(comp, "mirror_spec", None)
                and p_src in x_comps and n_src in n_comps
                and made_of(x_comps[p_src], n_comps[n_src]))

    comp = n_comps[link]
    return [c for c in expanded.components if made_of(c, comp)]


def normal_link_group(expanded, normal, plan, link, what):
    """The parts of the normal build's ``link`` and the one variant link
    they all fold into.

    Parameters
    ----------
    expanded, normal : RobotModel
    plan : VariantPlan
    link : str
        A component link name of ``normal`` (:func:`normal_link_parts`).
    what : str
        The setting placed on ``link``, for the error.

    Returns
    -------
    tuple
        ``(parts, group)``: the Components of ``expanded`` and their
        variant link.

    Raises
    ------
    VariantError
        When the variant splits ``link`` over several links (or none).
    """
    parts = normal_link_parts(expanded, normal, link)
    groups = sorted({plan.group_of[c.link_name] for c in parts})
    if not groups:
        raise VariantError(
            f"{what} is on {link!r}, a link of the normal build none of "
            "whose parts this variant makes (such as a mirror_limbs: copy "
            "in a limb whose root the variant splits); put it on a link "
            "of the variant, or keep that sub-assembly whole in this "
            "variant")
    if len(groups) != 1:
        raise VariantError(
            f"{what} is on {link!r}, which this variant splits over "
            f"{groups}; put it on one of their parts")
    return parts, groups[0]


def _setting_names(config, key):
    """The link names under the per-link setting ``key`` of ``config``.

    Parameters
    ----------
    config : dict or None
    key : str
        One of :data:`LINK_SETTING_KEYS`.

    Returns
    -------
    list of str
        The mapping's keys, or the list's entries; empty when unset.
    """
    value = config.get(key) if isinstance(config, dict) else None
    if isinstance(value, dict):
        return [str(k) for k in value]
    if isinstance(value, (list, tuple)):
        return [str(k) for k in value]
    return []


def quiet_normal_model(graph, config=None, meshes_dir=None,
                       base_hint=None, exclude=None):
    """The normal build's model, its notes kept quiet (the normal build
    shows them itself; repeated beside a variant they read as its own).

    Parameters are passed to :func:`~sw2robot.exporter.model.build_model`
    as for the normal build.

    Returns
    -------
    RobotModel
    """
    import contextlib
    import io

    from . import report
    from .model import build_model

    with contextlib.redirect_stdout(io.StringIO()), report.ignoring():
        return build_model(graph, base_hint=base_hint, config=config,
                           exclude=exclude, meshes_dir=meshes_dir)


def _check_link_settings(plan, model, graph, config, normal_model=None):
    """An error for each per-link setting the variant would silently drop.

    The per-link settings (:data:`LINK_SETTING_KEYS`) are applied to the
    expanded model, so a key naming a link the normal build folds -- a CAD
    sub-assembly it keeps whole, e.g. a nested one -- matches nothing there,
    and the variant would be built without it (another mass, colour or
    collision than the normal build).  A setting on a whole sub-assembly
    cannot be split among its parts without guessing, so it is an error
    unless every part the variant has instead carries its own entry under
    the same key.  A key that matches no link of the normal build either is
    left to the normal build's warning: it is not a variant problem.

    Parameters
    ----------
    plan : VariantPlan
        Its groups set; the errors are appended to ``plan.issues``.
    model : RobotModel
        The expanded model.
    graph : GraphState
    config : dict or None
        The joint config.
    normal_model : callable, optional
        Returns the normal build's RobotModel; called only when some key
        matches no link of the expanded model.  Default: the normal build of
        ``graph`` with ``config``.
    """
    from .linkref import model_index

    link_names = names_section(config, "link_names")
    index = model_index(model, link_names)
    pending = []
    for key in LINK_SETTING_KEYS:
        entries = _setting_names(config, key)
        own = set(plan.groups) if key in VARIANT_LINK_SETTING_KEYS else set()
        found = {k: index.match(k).key for k in entries}
        keys = {v for v in found.values() if v is not None}
        pending.extend((key, k, keys) for k in entries
                       if found[k] is None and k not in own)
    if not pending:
        return
    normal = (normal_model() if normal_model is not None
              else quiet_normal_model(graph, config))
    normal_index = model_index(normal, link_names)
    by_key = {c.link_name: c for c in normal.components}
    for key, k, entries in pending:
        comp = by_key.get(normal_index.match(k).key)
        if comp is None:
            continue                    # no link of the normal build either
        parts = [c for c in model.components if below(c.name, comp.name)
                 and getattr(c, "mirrored_from", None) is None]
        if parts and all(c.link_name in entries for c in parts):
            continue                    # the variant's parts are set one by one
        if parts:
            shown = ", ".join(c.link_name for c in parts[:_PARTS_SHOWN])
            more = len(parts) - _PARTS_SHOWN
            if more > 0:
                shown += f", ... ({more} more)"
            missing = [c.link_name for c in parts
                       if c.link_name not in entries]
            message = (
                f"{key}: {k!r} names a link the normal build folds (CAD "
                f"sub-assembly {comp.name!r} kept whole as one link); this "
                f"variant is built from its {len(parts)} parts ({shown}), and "
                "a setting on the whole cannot be split among them.  Key it "
                f"by those parts instead -- give each its own {key}: entry "
                f"({len(missing)} have none) -- or remove it; the normal "
                "build only warns that the part names match no link")
        else:
            missing = []
            message = (f"{key}: {k!r} names a link of the normal build that "
                       "this variant's expanded model does not have, so the "
                       "setting would be lost; key it by a link of the "
                       "expanded model instead")
        _issue(plan, "error", "folded_link_setting", message, key=key,
               link=k, parts=[c.link_name for c in parts], missing=missing)


def excluded_link_names(model, graph, rows):
    """The links of a variant that only the normal robot's ``exclude:``
    removes.

    Parameters
    ----------
    model : RobotModel
        The expanded model, built with the normal robot's ``exclude:``
        (``model.excluded`` holds the instance paths it removed).
    graph : GraphState
        The CAD graph.
    rows : list of dict
        :func:`subassembly_rows` of the variant.

    Returns
    -------
    dict
        Name -> the variant link it would be part of, for every name that
        would be a link of the expanded model or of the variant if nothing
        were excluded, and one of whose parts is excluded: an excluded
        part's link (itself, or the link of the sub-assembly the variant
        collapses it into) and each collapsed sub-assembly's link (itself).
        A name absent from the plan's groups but mapped to itself is a
        variant link whose parts are all excluded.  A sub-assembly the
        variant expands is no link of it, excluded or not.
    """
    excluded = set(getattr(model, "excluded", ()))
    if not excluded:
        return {}
    key_of = dict(zip(getattr(model, "excluded", ()),
                      getattr(model, "excluded_keys", ())))
    collapsed = [r for r in rows if r["collapsed"]]
    from .instance_tree import InstanceTree

    out = {}
    for node in InstanceTree(graph):
        if node.link_name is None or any(c.link_name for c in node.children):
            continue                    # dropped, or no part of its own
        up = node
        while up is not None and up.path not in excluded:
            up = up.parent
        if up is None:
            continue
        link = key_of.get(node.path, node.link_name)
        row = next((r for r in collapsed if within(node.path, r["name"])),
                   None)
        group = link if row is None else row["link_name"]
        out.setdefault(link, group)
        out.setdefault(group, group)
    return out


def _links_without_exclude(groups, gone):
    """``groups``' links and those only ``exclude:`` removes (``gone``,
    :func:`excluded_link_names`)."""
    return set(groups) | {name for name, g in gone.items() if name == g}


def _set_aside_excluded(spec, gone, groups):
    """``spec`` without the settings that name what only ``exclude:``
    removes (:func:`excluded_link_names`), and what was set aside.

    The settings of a variant link whose parts are all excluded, a
    ``parent:`` naming such a link, and an ``origin: {link: ...}`` naming an
    excluded part of a link that stays are left out of the build; they
    stay in the file.  Returns the spec and ``(message, issue fields)``
    pairs, one per setting left out.
    """
    whole = _links_without_exclude(groups, gone)

    def removed(name):
        return name in whole and name not in groups

    links, notes = {}, []
    for link, ls in spec.links.items():
        if removed(link):
            notes.append((f"settings for {link!r} not applied",
                          {"link": link}))
            continue
        if ls.parent and removed(ls.parent):
            notes.append((f"{link}: parent {ls.parent!r} not applied",
                          {"link": link, "parent": ls.parent}))
            ls = replace(ls, parent=None)
        if (ls.origin is not None and ls.origin[0] == "link"
                and gone.get(ls.origin[1]) == link
                and ls.origin[1] != link):
            notes.append((f"{link}: origin link {ls.origin[1]!r} not "
                          "applied", {"link": link,
                                      "origin_link": ls.origin[1]}))
            ls = replace(ls, origin=None)
        links[link] = ls
    if not notes:
        return spec, notes
    return replace(spec, links=links), notes


def _alias_links(spec, alias):
    """``spec`` with its per-link settings keyed by ``alias``'s targets.

    A sub-assembly an SW2URDF link names is kept whole under that link's
    name; settings saved under the sub-assembly's own link name (as the
    variant once named it) apply to it.  Returns the spec and the
    ``(old key, link)`` pairs dropped because both keys are set.
    """
    links, both = {}, []
    for key in sorted(spec.links, key=lambda k: k in alias):
        name = alias.get(key, key)
        if name in links:
            both.append((key, name))
            continue
        links[name] = spec.links[key]
    if not any(k in alias for k in spec.links):
        return spec, both
    return replace(spec, links=links), both


def plan_variant(model, graph, spec, config=None, normal_model=None):
    """Plan variant ``spec`` on the expanded ``model``.

    Parameters
    ----------
    model : RobotModel
        Built with every sub-assembly expanded (:func:`expanded_model`).
    graph : GraphState
        The CAD graph (sub-assembly instances, coordinate systems, axes).
    spec : VariantSpec
        The variant settings.
    config : dict, optional
        The joint config (fastener rules for ``auto``, the per-link
        settings checked by :func:`_check_link_settings`).
    normal_model : callable, optional
        Returns the normal build's RobotModel; called only when a per-link
        setting matches no link of ``model``.  Default: the normal build of
        ``graph`` with ``config``.

    Returns
    -------
    VariantPlan
        Never raises for an unresolvable tree: the problems are listed in
        ``plan.issues`` so an editor can show them.  Malformed names in the
        settings are issues too.
    """
    rows = subassembly_rows(graph, spec, config, hold=model.sw2urdf_hold)
    links = [c.link_name for c in model.components]
    comp_by_link = {c.link_name: c for c in model.components}
    group_of = {link: link for link in links}
    groups = {}
    whole = {}
    for row in rows:
        if not row["collapsed"]:
            continue
        members = subassembly_member_links(model, row["name"])
        if not members:
            # kept whole by the expanded model (an SW2URDF link is the
            # instance itself): one link, under the SW2URDF link's name
            link = next((c.link_name for c in model.components
                         if c.name == row["name"]), None)
            if link is not None:
                whole[link] = row
            continue
        name = row["link_name"]
        if name in group_of and group_of[name] == name and name not in members:
            raise VariantError(
                f"variant link {name!r} (sub-assembly {row['name']!r}) "
                f"clashes with a link of the expanded model")
        groups[name] = {"subassembly": row["name"], "members": members}
        for m in members:
            group_of[m] = name
    for link in links:
        if group_of[link] == link:
            groups[link] = {"subassembly": None, "members": [link]}
    alias = {}
    for link, row in whole.items():
        groups[link]["subassembly"] = row["name"]
        if row["link_name"] != link:
            alias[row["link_name"]] = link
    spec, both = _alias_links(spec, alias)
    for row in rows:
        if not _folds_opened(row):
            continue
        riding = _opened_riders(model, row["name"])
        for m, carrier in riding.items():
            if group_of[m] != m or group_of[carrier] != carrier:
                continue
            del groups[m]
            group_of[m] = carrier
            groups[carrier]["members"].append(m)
    # settings that name a link whose parts the normal robot excludes are
    # kept in the file (bringing the parts back brings them back) but not
    # applied; a name that is no link at all stays an error below
    gone = excluded_link_names(model, graph, rows)
    spec, set_aside = _set_aside_excluded(spec, gone, groups)
    plan = VariantPlan(spec=spec, base_link=group_of[model.base_link],
                       group_of=group_of, groups=groups, rows=rows,
                       excluded_links=gone)
    for message, extra in set_aside:
        _issue(plan, "info", "excluded_link_settings",
               f"{_where(spec.name, 'links')}: {message}, its parts are "
               "excluded", **extra)
    for key, link in both:
        _issue(plan, "error", "duplicate_link_setting",
               f"{_where(spec.name, 'links')} has settings for both {key!r} "
               f"and {link!r}, which name one link", link=link, key=key)
    for name in unknown_subassemblies(graph, spec):
        _issue(plan, "error", "unknown_subassembly",
               f"{_where(spec.name, 'subassemblies')} names {name!r}, which "
               "is no CAD sub-assembly of the top assembly", subassembly=name)
    for row in rows:
        # only a mode the variant saves for the instance: its default
        # no_expand names no instance in particular
        if (row["reason"] == _ROW_REASONS[representation.HELD_PART_INSIDE]
                and row["mode"] == representation.MODE_NO_EXPAND
                and row["mode_source"] == "saved"):
            _issue(plan, "warning", "no_expand_overridden",
                   f"{_where(spec.name, 'subassemblies', row['name'])} is "
                   "no_expand, but an SW2URDF link names a part inside it; "
                   "it is expanded so that link keeps its part",
                   subassembly=row["name"])
    _check_link_settings(plan, model, graph, config, normal_model)
    for where, ref in getattr(model, "split_joint_refs", ()):
        _issue(plan, "error", "unmade_joint_setting",
               f"{where}: {ref!r} names a joint of the normal build that "
               "this variant does not make (a mirror_limbs: copy in a limb "
               "whose root the variant splits), so the setting would be "
               "lost; remove it, or keep that sub-assembly whole in this "
               "variant", key=where, joint=ref)

    joints = {j.name: j for j in model.joints}
    children = {}
    parent_joint = {}
    for j in model.joints:
        children.setdefault(j.parent, []).append(j)
        parent_joint[j.child] = j
    order = _tree_order(model, children)
    # a joint reference may name a row's pair written the other way round
    # (the row was reversed after the reference was written)
    from .jointref import JointIndex
    jindex = JointIndex.from_joints(model.joints)

    def joint_ref(ref):
        key, _note = jindex.resolve(ref)
        return key if key is not None else ref

    for name in spec.drop_joints:
        name = joint_ref(name)
        if name in joints:
            plan.dropped.append(name)
        else:
            _issue(plan, "error", "unknown_drop_joint",
                   f"drop_joints names {name!r}, which is no joint of the "
                   "expanded model", joint=name)
    dropped = set(plan.dropped)
    for link in spec.links:
        if link not in groups:
            _issue(plan, "error", "unknown_link",
                   f"settings for {link!r}, which is no link of this "
                   "variant", link=link)

    # ``{group: joints entering it}`` in ``order``, made from ``group_of``
    # when first asked; every later write of ``group_of`` goes through
    # regroup(), which drops it (``dropped`` and ``order`` stay as they are)
    entering = {}

    def crossing_into(g):
        if not entering:
            entering[None] = []
            for j in order:
                c = group_of[j.child]
                if j.name not in dropped and group_of[j.parent] != c:
                    entering.setdefault(c, []).append(j)
        return list(entering.get(g, ()))

    def regroup(link, g):
        group_of[link] = g
        entering.clear()

    def drivers_above(j):
        """Movable joints above ``j`` inside its parent group, nearest first."""
        group = group_of[j.parent]
        out, link = [], j.parent
        while link in parent_joint:
            up = parent_joint[link]
            if up.name in dropped or group_of[up.parent] != group:
                break
            if is_movable(up.jtype):
                out.append(up)
            link = up.parent
        return out

    def chain_up(link):
        """``[link, its parent, ...]`` up to the root of the expanded tree."""
        out = [link]
        while out[-1] in parent_joint:
            out.append(parent_joint[out[-1]].parent)
        return out

    def path_between(a, b):
        """The joints on the expanded tree's path between links, or None."""
        above_a = chain_up(a)
        seen = set(above_a)
        path_b = []
        for link in chain_up(b):
            if link in seen:
                meet = link
                break
            path_b.append(link)
        else:
            return None
        return [parent_joint[x]
                for x in above_a[:above_a.index(meet)] + path_b]

    def rigidly_joined(a, b):
        """No movable joint on the expanded tree's path between links."""
        path = path_between(a, b)
        return path is not None and all(not is_movable(j.jtype)
                                        for j in path)

    frames = {}

    def world_axis(j):
        if not frames:
            frames.update(link_frames(model))
        F = frames[j.child]
        d = F[:3, :3] @ np.asarray(j.axis, float)
        return F[:3, 3], d / np.linalg.norm(d)

    def same_motion(j, k):
        """``j`` and ``k`` turn about (or slide along) one line."""
        if (j.axis is None or k.axis is None or not is_single_dof(j.jtype)
                or not is_single_dof(k.jtype)
                or is_rotary(j.jtype) != is_rotary(k.jtype)):
            return False
        pj, dj = world_axis(j)
        pk, dk = world_axis(k)
        if abs(float(dj @ dk)) < _COAXIAL_PARALLEL:
            return False
        return (not is_rotary(j.jtype)
                or _distance_to_line(pk, pj, dj) <= _COAXIAL_TOL)

    def held_by_one_mount(cands):
        """Entries a fixed one nearest the root already settles.

        ``g`` fixed to that parent moves with it, so another entry adds
        nothing when it is a joint on the line of every joint between the
        two parents (it repeats their motion), when nothing between them
        moves (it cannot move), or when no motor turns it or any joint
        between them (``g`` holds those still).  Returns ``(chosen,
        repeating, locked)``, or None when an entry would move ``g`` some
        other way or hold still a joint a motor may turn.
        """
        fixed = [k for k in cands if not is_movable(k.jtype)]
        if not fixed:
            return None
        chosen = min(fixed, key=lambda k: len(chain_up(k.parent)))
        repeating, locked = [], {}
        for k in cands:
            if k is chosen:
                continue
            path = path_between(chosen.parent, k.parent)
            if path is None:
                return None
            moving = [j for j in path if is_movable(j.jtype)]
            if is_movable(k.jtype):
                if not moving:
                    locked[k.name] = k
                    continue
                if all(same_motion(j, k) for j in moving):
                    repeating.append(k)
                    continue
                moving.append(k)
            if any(j.drive not in UNDRIVEN for j in moving):
                return None
            locked.update((j.name, j) for j in moving)
        return chosen, repeating, list(locked.values())

    def carries(driver, g):
        """Mount joints into ``g`` hanging below ``driver`` in its group."""
        group = group_of[driver.child]
        below = {x for x in _subtree(driver.child, children)
                 if group_of[x] == group}
        return [j for j in crossing_into(g) if j.parent in below]

    def promote(driver, g):
        group = group_of[driver.child]
        for x in _subtree(driver.child, children):
            if group_of[x] == group:
                regroup(x, g)
                groups[group]["members"].remove(x)
                groups[g]["members"].append(x)
        plan.promoted[g] = driver.name

    # candidates for the editor: crossing joints and the movable joints that
    # could drive a mount, before anything moves between groups
    for g in groups:
        cands, drivers = [], []
        for j in crossing_into(g):
            cands.append(j.name)
            if not is_movable(j.jtype):
                drivers.extend(d.name for d in drivers_above(j))
        groups[g]["candidates"] = list(dict.fromkeys(cands + drivers))
        groups[g]["drivers"] = list(dict.fromkeys(drivers))

    # a module mounted by the moving side of its own joint (a servo module
    # whose horn is bolted to the part before it) turns on that joint: the
    # mounted side stays with the parent and the joint enters the module
    entered = [g for g in dict.fromkeys(group_of[j.child] for j in order)
               if g != plan.base_link]
    for g in entered:
        found = _own_joint_mount(groups[g], crossing_into(g), group_of,
                                 children, parent_joint, dropped, model,
                                 graph)
        if found is None:
            continue
        driver, mounted, parent = found
        ls = spec.links.get(g)
        if ls is not None and ls.joint is not None and ls.joint.source:
            if joint_ref(ls.joint.source) != driver.name:
                continue
        elif ls is not None and ls.parent and ls.parent != parent:
            continue
        for x in mounted:
            regroup(x, parent)
            groups[g]["members"].remove(x)
            groups[parent]["members"].append(x)
        groups[g]["candidates"] = list(dict.fromkeys(
            groups[g]["candidates"] + [driver.name]))
        _issue(plan, "info", "own_joint_mount",
               f"{g} is mounted by {', '.join(mounted)}, the moving side of "
               f"its own {driver.name!r}: that joint enters {g} and the "
               f"mounted side stays with {parent}", link=g,
               joint=driver.name, links=list(mounted))

    # explicit boundary joints first: they decide which parts move
    for g in sorted(spec.links):
        js = spec.links[g].joint
        if g not in groups or js is None or not js.source:
            continue
        s = joints.get(joint_ref(js.source))
        if s is None:
            _issue(plan, "error", "unknown_boundary_joint",
                   f"{g}: boundary joint {js.source!r} is no joint of the "
                   "expanded model", link=g, joint=js.source)
            continue
        if s.name in dropped:
            _issue(plan, "error", "dropped_boundary_joint",
                   f"{g}: boundary joint {s.name!r} is also in drop_joints",
                   link=g, joint=s.name)
            continue
        a, b = group_of[s.parent], group_of[s.child]
        if b == g and a != g:
            continue
        if a == b and a != g and carries(s, g):
            promote(s, g)
            continue
        _issue(plan, "error", "invalid_boundary_joint",
               f"{g}: {s.name!r} neither enters {g} nor carries a mount of "
               f"{g} inside its parent", link=g, joint=s.name)

    # a boundary crossed only by rigid mounts takes the movable joint that
    # drives the mount from inside the parent group
    explicit = {g for g, ls in spec.links.items()
                if ls.joint is not None and ls.joint.source}
    for j in order:
        a, b = group_of[j.parent], group_of[j.child]
        if (a == b or j.name in dropped or b in explicit
                or b == plan.base_link or is_movable(j.jtype)):
            continue
        ls = spec.links.get(b)
        if ls is not None and ls.parent and ls.parent != a:
            continue
        crossing = [k for k in crossing_into(b) if group_of[k.parent] == a]
        if any(is_movable(k.jtype) for k in crossing):
            continue
        above = drivers_above(j)
        if above:
            promote(above[0], b)

    # one boundary joint per variant link
    for g in groups:
        incoming = crossing_into(g)
        if g == plan.base_link:
            for k in incoming:
                plan.cut.append(k.name)
                if is_movable(k.jtype):
                    _issue(plan, "error", "cycle",
                           f"{k.name!r} ({k.jtype}) enters the root link "
                           f"{g}; list it in drop_joints",
                           link=g, candidates=[k.name])
                else:
                    _issue(plan, "info", "cut_into_root",
                           f"fixed joint {k.name!r} into the root link {g} "
                           "is left out", link=g, joint=k.name)
            groups[g]["entry"] = model.base_link
            ls = spec.links.get(g)
            if ls is not None and (ls.parent or ls.joint is not None):
                _issue(plan, "error", "root_link_joint",
                       f"{g} is the root link: it has no parent or "
                       "boundary joint to set", link=g)
            continue
        ls = spec.links.get(g) or LinkSpec()
        chosen = None
        if ls.joint is not None and ls.joint.source:
            chosen = next((k for k in incoming
                           if k.name == joint_ref(ls.joint.source)), None)
            if chosen is None:
                chosen = next((k for k in incoming
                               if k.name == plan.promoted.get(g)), None)
            if chosen is None:
                continue                        # reported above
        else:
            cands = incoming
            if ls.parent:
                cands = [k for k in incoming
                         if group_of[k.parent] == ls.parent]
                if not cands:
                    _issue(plan, "error", "stale_parent",
                           f"{g}: parent {ls.parent!r} is no parent "
                           "candidate", link=g, parent=ls.parent,
                           parents=sorted({group_of[k.parent]
                                           for k in incoming}))
                    continue
            if not cands:
                _issue(plan, "error", "unreachable_links",
                       f"{g} is not reachable from {plan.base_link}",
                       link=g, links=[g])
                continue
            parents = sorted({group_of[k.parent] for k in cands})
            all_fixed = all(not is_movable(k.jtype) for k in cands)
            if len(cands) == 1 or (len(parents) == 1 and all_fixed):
                chosen = cands[0]
            elif all_fixed and all(rigidly_joined(cands[0].parent, k.parent)
                                   for k in cands[1:]):
                # the parents move as one body, so which one holds g cannot
                # change the motion: take the one nearest the root
                chosen = min(cands, key=lambda k: len(chain_up(k.parent)))
                _issue(plan, "info", "rigid_parents",
                       f"{g} is fixed to {len(parents)} links that move as "
                       f"one body ({', '.join(parents)}); "
                       f"{group_of[chosen.parent]} is its parent",
                       link=g, parents=parents,
                       candidates=[k.name for k in cands])
            elif (not all_fixed
                  and any(not is_movable(k.jtype) for k in cands)
                  and all(rigidly_joined(cands[0].parent, k.parent)
                          for k in cands[1:])):
                # g is fixed to a body that also holds the other side of each
                # movable joint into g, so none of them can move: take the
                # fixed joint nearest the root, as for rigid parents
                chosen = min((k for k in cands if not is_movable(k.jtype)),
                             key=lambda k: len(chain_up(k.parent)))
                locked = [k.name for k in cands if is_movable(k.jtype)]
                _issue(plan, "warning", "locked_joint",
                       f"{g} is fixed to {group_of[chosen.parent]}, which "
                       f"moves as one body with the other side of "
                       f"{', '.join(map(repr, locked))}; "
                       f"{'that joint' if len(locked) == 1 else 'those joints'}"
                       f" cannot move and {group_of[chosen.parent]} is its "
                       "parent",
                       link=g, parents=parents, joints=locked,
                       candidates=[k.name for k in cands])
            elif held_by_one_mount(cands) is not None:
                chosen, repeating, locked = held_by_one_mount(cands)
                at = group_of[chosen.parent]
                for k in repeating:
                    _issue(plan, "info", "repeated_joint",
                           f"{g} is fixed to {at}; {k.name!r} ({k.jtype}) "
                           "into it moves on the line of the joints "
                           f"between {at} and {group_of[k.parent]} and "
                           "adds no motion", link=g, joint=k.name,
                           candidates=[c.name for c in cands])
                if locked:
                    names = [j.name for j in locked]
                    _issue(plan, "warning", "locked_undriven",
                           f"{g} is fixed to {len(parents)} links "
                           f"({', '.join(parents)}), which holds "
                           f"{', '.join(map(repr, names))} still: no motor "
                           f"turns {'it' if len(names) == 1 else 'them'}; "
                           f"{at} is its parent", link=g, parents=parents,
                           joints=names, candidates=[c.name for c in cands])
            else:
                _issue(plan, "error",
                       "multiple_parents" if len(parents) > 1
                       else "ambiguous_boundary",
                       f"{g} is entered by {len(cands)} joints "
                       f"({_entries_by_parent(cands, group_of)}); choose "
                       "its parent or boundary joint",
                       link=g, parents=parents,
                       candidates=[k.name for k in cands])
                continue
        plan.boundary[g] = chosen.name
        groups[g]["entry"] = chosen.child
        for k in incoming:
            if k is not chosen:
                plan.cut.append(k.name)
                _issue(plan, "warning" if is_movable(k.jtype) else "info",
                       "cut", f"{k.name!r} ({k.jtype}) into {g} is left out; "
                       f"{chosen.name!r} is its boundary joint",
                       link=g, joint=k.name)
    if not plan.ok:
        return plan

    # the boundary joints must form one tree rooted at the base link
    parent_of = {g: group_of[joints[n].parent] for g, n in plan.boundary.items()}
    reported = set()
    for g in parent_of:
        path, node = [], g
        while node in parent_of and node not in path:
            path.append(node)
            node = parent_of[node]
        if node in path and node not in reported:
            loop = path[path.index(node):]
            reported.update(loop)
            _issue(plan, "error", "cycle",
                   f"the boundary joints of {', '.join(loop)} form a loop; "
                   "choose another boundary joint or drop one",
                   links=loop, candidates=[plan.boundary[x] for x in loop])
    if not plan.ok:
        return plan

    _plan_frames(plan, model, graph, comp_by_link)
    if plan.ok:
        _plan_joints(plan, model, graph, joints)
    return plan


def _ground_links(model, graph, name):
    """Links of the parts CAD sub-assembly ``name`` holds fixed.

    A part is held fixed when it is mated to the sub-assembly itself (its
    ``ground``) or Fixed in SolidWorks (``fixed`` on the component; SolidWorks
    fixes the first part placed in an assembly, so most modules record their
    bracket this way and leave ``ground`` empty).  Both count alike and every
    such part is taken: the rule is :func:`~.instance_tree.level_anchors`,
    the one the expansion takes the sub-assembly's anchors by, so the normal
    build and a variant agree on what the module is held by.  Whether
    several of them point at one joint is for the caller to decide.

    Parameters
    ----------
    model : RobotModel
        The expanded model.
    graph : GraphState
        The CAD graph.
    name : str
        The sub-assembly's instance name.

    Returns
    -------
    set of str
        The links of the parts listed as the sub-assembly's ground or Fixed
        in it (such a part that is itself a sub-assembly gives all its
        parts); empty when the graph records none.
    """
    inst = _instance(graph, name)
    sub = find_subgraph(getattr(graph, "subassemblies", None) or {}, inst)
    ground = level_anchors(sub) if sub is not None else ()
    out = set()
    for c in model.components:
        if getattr(c, "mirrored_from", None) is not None:
            continue
        for part in ground:
            if within(c.name, f"{name}/{part}"):
                out.add(c.link_name)
    return out


def _own_joint_mount(group, incoming, group_of, children, parent_joint,
                     dropped, model, graph):
    """The own joint a collapsed sub-assembly is mounted across, if any.

    A servo module (a bracket fixed to a servo's case) whose horn is bolted
    to the part before it is entered by a fixed joint into the horn, while
    the module's fixed part sits beyond the servo's own joint.  Collapsed as
    it stands, the module would freeze its servo and a later module's mount
    would take that servo as its own driver, shifting every link by one.

    Parameters
    ----------
    group : dict
        The variant link's group (``subassembly``, ``members``).
    incoming : list of Joint
        The expanded joints entering the group.
    group_of : dict
        Expanded link to variant link.
    children : dict
        Expanded link to the joints below it.
    parent_joint : dict
        Expanded link to the joint above it.
    dropped : set of str
        Joints the variant drops.
    model : RobotModel
        The expanded model.
    graph : GraphState
        The CAD graph.

    Returns
    -------
    tuple of (Joint, list of str, str) or None
        The joint that should enter the group, the members on its mounted
        side (they belong with the parent) and the parent variant link; None
        unless every entry is fixed and from one parent link, exactly one
        movable joint of the group lies between the entries and the
        sub-assembly's fixed parts, every entry is on its mounted side, and
        nothing on that side moves.
    """
    name = group["subassembly"]
    if (name is None or not incoming
            or any(is_movable(j.jtype) for j in incoming)):
        return None
    parents = {group_of[j.parent] for j in incoming}
    if len(parents) != 1:
        return None
    g = group_of[incoming[0].child]
    ground = _ground_links(model, graph, name) & set(group["members"])
    if not ground:
        return None
    movers = {}
    for link in ground:
        while link in parent_joint and group_of[link] == g:
            up = parent_joint[link]
            if group_of[up.parent] != g:
                break
            if is_movable(up.jtype):
                movers[up.name] = up
            link = up.parent
    if len(movers) != 1:
        return None
    (driver,) = movers.values()
    if driver.name in dropped:
        return None
    below = {x for x in _subtree(driver.child, children) if group_of[x] == g}
    mounted = [x for x in group["members"] if x not in below]
    if not mounted or any(j.child not in mounted for j in incoming):
        return None
    for x in mounted:
        up = parent_joint.get(x)
        if up is not None and up.parent in mounted and is_movable(up.jtype):
            return None
    return driver, mounted, parents.pop()


def _entries_by_parent(cands, group_of):
    """``cands`` listed per parent link: ``"plate: a, b (fixed); arm: c
    (revolute)"``, so many screws into one link read as one choice."""
    by = {}
    for k in cands:
        by.setdefault(group_of[k.parent], []).append(k)
    parts = []
    for parent, ks in by.items():
        types = ", ".join(sorted({k.jtype for k in ks}))
        parts.append(f"from {parent}: {', '.join(k.name for k in ks)} "
                     f"({types})")
    return "; ".join(parts)


def _instance(graph, name):
    return next((c for c in getattr(graph, "components", None) or []
                 if c.name == name), None)


def _plan_frames(plan, model, graph, comp_by_link):
    W = link_frames(model)
    plan.link_world = W
    top = {f.name: f for f in getattr(graph, "coordinate_systems", None) or []}
    subs = getattr(graph, "subassemblies", None) or {}
    for g, info in plan.groups.items():
        ls = plan.spec.links.get(g) or LinkSpec()
        entry = info["entry"]
        origin = ls.origin
        if origin is None:
            plan.frames[g] = W[entry]
            plan.origins[g] = ("link", entry, "auto")
            continue
        kind, name = origin
        if kind == "link":
            if name not in info["members"]:
                _issue(plan, "error", "invalid_origin_link",
                       f"{g}: origin link {name!r} is not one of its links",
                       link=g, origin_link=name)
                continue
            plan.frames[g] = W[name]
        elif kind == "subassembly_coordinate_system":
            inst = _instance(graph, info["subassembly"] or "")
            sub = find_subgraph(subs, inst)
            frame = next((f for f in (getattr(sub, "coordinate_systems", None)
                                      or []) if f.name == name), None)
            if frame is None:
                _issue(plan, "error", "unresolved_coordinate_frame",
                       f"{g}: no coordinate system {name!r} in its "
                       "sub-assembly", link=g, frame_name=name)
                continue
            plan.frames[g] = _rigid(
                inst.world_matrix() @ frame.document_from_frame_matrix(),
                f"coordinate system {name!r}")
        else:
            frame = top.get(name)
            if frame is None:
                _issue(plan, "error", "unresolved_coordinate_frame",
                       f"{g}: no top-level coordinate system {name!r}",
                       link=g, frame_name=name)
                continue
            plan.frames[g] = _rigid(frame.document_from_frame_matrix(),
                                    f"coordinate system {name!r}")
        plan.origins[g] = (kind, name, "manual")


def _distance_to_line(point, line_point, direction):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    v = np.asarray(point, float) - np.asarray(line_point, float)
    return float(np.linalg.norm(v - d * float(v @ d)))


def _plan_joints(plan, model, graph, joints):
    """Type, axis and limits of every boundary joint, in variant frames."""
    W = plan.link_world
    axes = {a.name: a for a in getattr(graph, "reference_axes", None) or []}
    for g, name in plan.boundary.items():
        src = joints[name]
        ls = plan.spec.links.get(g) or LinkSpec()
        js = ls.joint or JointSpec()
        jtype = js.type or src.jtype
        F = plan.frames[g]
        out = {"source": name, "type": jtype, "axis": None,
               "lower": None, "upper": None, "effort": None,
               "velocity": None, "axis_source": None, "reversed": False}
        plan.joints[g] = out
        if not takes_axis(jtype):
            continue
        line = None
        if js.axis_reference:
            ref = axes.get(js.axis_reference)
            if ref is None:
                _issue(plan, "error", "unresolved_reference_axis",
                       f"{g}: no top-level reference axis "
                       f"{js.axis_reference!r}", link=g,
                       axis_name=js.axis_reference)
                continue
            direction = np.asarray(ref.document_direction, float)
            line = np.asarray(ref.document_point, float)
            out["axis_source"] = ("reference_axis", js.axis_reference)
        elif js.axis is not None:
            direction = F[:3, :3] @ np.asarray(js.axis, float)
            out["axis_source"] = ("axis", None)
        elif takes_axis(src.jtype) and src.axis is not None:
            direction = W[src.child][:3, :3] @ np.asarray(src.axis, float)
            line = W[src.child][:3, 3]
            out["axis_source"] = ("joint", name)
        else:
            _issue(plan, "error", "missing_axis",
                   f"{g}: a {jtype} joint from the {src.jtype} joint "
                   f"{name!r} needs axis_reference or axis",
                   link=g, joint=name)
            continue
        norm = float(np.linalg.norm(direction))
        if norm <= _MIN_NORM:
            _issue(plan, "error", "unresolved_reference_axis",
                   f"{g}: the joint axis has no direction", link=g)
            continue
        direction = direction / norm
        if is_rotary(jtype) and line is not None:
            off = _distance_to_line(F[:3, 3], line, direction)
            if off > ON_AXIS_TOLERANCE:
                _issue(plan, "error", "origin_off_axis",
                       f"{g}: its origin is {off * 1000:.3f} mm off the axis "
                       f"of {jtype} joint {name!r}; pick an origin on the "
                       "axis", link=g, joint=name, distance=off)
                continue
        out["axis"] = [float(x) for x in F[:3, :3].T @ direction]
        if jtype == "planar":
            continue
        same = src.jtype == jtype
        # an axis set against the source joint's turns its range around: a
        # limit taken from the source is then the other one, negated
        flipped = (same and src.axis is not None
                   and float(direction @ (W[src.child][:3, :3]
                                          @ np.asarray(src.axis, float)))
                   < 0.0)
        out["reversed"] = flipped
        src_origin = src.range_origin or {}
        out["range_origin"] = {}
        # a 0 the variant gives states nothing: the source joint's applies
        out["blank"] = blank_limits({"effort": js.effort,
                                     "velocity": js.velocity})
        for key in ("lower", "upper", "effort", "velocity"):
            value = None if key in out["blank"] else getattr(js, key)
            end = range_end(RANGE_CONFIG) if value is not None else None
            if value is None and (same or key in ("effort", "velocity")) \
                    and is_single_dof(src.jtype):
                if flipped and key in ("lower", "upper"):
                    other_key = "upper" if key == "lower" else "lower"
                    other = getattr(src, other_key)
                    value = None if other is None else -other
                    end = src_origin.get(other_key)
                else:
                    value = getattr(src, key)
                    end = src_origin.get(key)
            out[key] = value
            if key in ("lower", "upper") and end is not None:
                out["range_origin"][key] = dict(end)
        if has_range(jtype) and (out["lower"] is None
                                  or out["upper"] is None):
            _issue(plan, "error", "missing_limits",
                   f"{g}: a {jtype} joint needs lower and upper limits",
                   link=g, joint=name)
        elif (has_range(jtype)
              and limit_problem(out["lower"], out["upper"]) is not None):
            # one limit configured, the other taken from the source joint
            _issue(plan, "error", "inverted_limits",
                   f"{g}: {limit_problem(out['lower'], out['upper'])}",
                   link=g, joint=name)
        if jtype == "continuous":
            out["lower"] = out["upper"] = None


# --------------------------------------------------------------- model
# the <mimic> values URDF assumes when the joint config leaves them out
_URDF_MIMIC_DEFAULTS = {"multiplier": 1.0, "offset": 0.0}


def _turned_mimic(mimic, own, master):
    """A ``<mimic>`` for a follower and master whose coordinates the variant
    may have turned to ``-q`` (an axis set against the source joint's).

    Parameters
    ----------
    mimic : dict
        The source joint's ``mimic``.
    own, master : bool
        Whether the follower's (master's) coordinate is turned.

    Returns
    -------
    dict
        A new dict when anything turned, else ``mimic``.
    """
    if not (own or master):
        return mimic
    out = {**_URDF_MIMIC_DEFAULTS, **mimic}
    if own:
        out = _negated_mimic(out, follower=False)
    if master:
        out = _negated_mimic(out, follower=True)
    # + 0.0: a zero is written 0, never -0
    for key in _URDF_MIMIC_DEFAULTS:
        out[key] = out[key] + 0.0
    if isinstance(out.get("poly"), list):
        out["poly"] = [c + 0.0 for c in out["poly"]]
    return out


def _carrier(plan, model, g, comp_by_link):
    """The member whose component becomes the variant link."""
    info = plan.groups[g]
    if g in info["members"]:
        return g                # a link that grew keeps its own component
    order = [info["entry"]] + [m for m in info["members"]
                               if m != info["entry"]]
    for m in order:
        c = comp_by_link[m]
        if not (c.mass_only or c.frame_only):
            return m
    return info["entry"]


def variant_model(model, plan, name=None, joint_names=None):
    """The variant as a :class:`RobotModel` every exporter accepts.

    Each variant link is one component (the *carrier*) placed in the variant
    link's frame; the group's other members hang from it on fixed joints and
    are listed in ``lumped_links``, which the URDF writer folds into the
    carrier with ``merge_fixed_links`` (combining visuals, collisions and
    inertials).

    Parameters
    ----------
    model : RobotModel
        The expanded model.
    plan : VariantPlan
        The variant's plan.
    name : str, optional
        The variant model's name.
    joint_names : dict, optional
        The config's ``joint_names`` renames (internal name -> new name).  A
        ``<mimic>`` may name its master by either name; it is dropped only
        when the variant freezes that master.

    Raises
    ------
    VariantError
        When the plan has errors.
    """
    from .model import RobotModel

    if not plan.ok:
        raise VariantError(
            f"variant {plan.spec.name!r} cannot be built:\n  - "
            + "\n  - ".join(i["message"] for i in plan.errors()))
    W = plan.link_world
    comp_by_link = {c.link_name: c for c in model.components}
    carrier = {g: _carrier(plan, model, g, comp_by_link) for g in plan.groups}
    groups = [variant_group(g, info["members"], carrier[g])
              for g, info in plan.groups.items()]
    comps, joints = [], []
    for c in model.components:
        g = plan.group_of[c.link_name]
        F = plan.frames[g]
        multi = len(plan.groups[g]["members"]) > 1
        if carrier[g] != c.link_name:
            nc = copy.deepcopy(c)
            nc.collision_name = c.link_name
            comps.append(nc)
            continue
        nc = copy.deepcopy(c)
        nc.link_name = g
        if multi:
            # folded collisions keep the part they came from
            nc.collision_name = c.link_name
        if multi:
            nc.mass_only = False        # a whole link, never folded away
        # re-express the mesh (and everything placed by it) in the new frame
        T = np.linalg.inv(F) @ W[c.link_name]
        if multi or g != c.link_name or not np.allclose(T, np.eye(4)):
            # an `inertial:` entry is written for its own link and frame,
            # which this link is not
            if c.inertial_entry:
                print(f"      variant: link '{c.link_name}' is moved or "
                      f"merged in this variant; its `inertial:` entry is "
                      f"not used in this variant")
            nc.inertial_entry = None
        if not np.allclose(T, np.eye(4)):
            nc.visual_xyz, nc.visual_rpy = matrix_to_xyz_rpy(
                T @ _visual_matrix(c))
            if c.collision is not None:
                # collision primitives are in the link frame, which moves
                nc.collision = c.collision.moved(T)
            if c.inertial_override:
                info = in_frame(c.inertial_override, T)
                nc.inertial_override = {k: info[k] for k in
                                        ("mass", "com", "inertia")}
        comps.append(nc)
    for group in groups:
        g = group.link
        for m in group.riders:
            xyz, rpy = matrix_to_xyz_rpy(np.linalg.inv(plan.frames[g]) @ W[m])
            joints.append(_fixed_joint(f"{g}__lump__{m}", g, m, xyz, rpy))
    lumped = lumped_links(groups, {m: m for m in comp_by_link})
    movable = {plan.boundary[g] for g, j in plan.joints.items()
               if is_single_dof(j["type"])}
    # the source joints whose coordinate the variant turns to -q
    turned = {plan.boundary[g] for g, j in plan.joints.items()
              if j["reversed"]}
    internal = {str(v): str(k) for k, v in (joint_names or {}).items()}
    blank = []
    for src in _tree_order(model, _children_of(model)):
        g = plan.group_of[src.child]
        if plan.boundary.get(g) != src.name:
            continue
        p = plan.group_of[src.parent]
        spec = plan.joints[g]
        if spec.get("blank"):
            blank.append((src.name, spec["blank"], "variant"))
        xyz, rpy = matrix_to_xyz_rpy(
            np.linalg.inv(plan.frames[p]) @ plan.frames[g])
        mimic = src.mimic if is_single_dof(spec["type"]) else None
        master = str(mimic.get("joint")) if mimic else None
        if mimic and internal.get(master, master) not in movable:
            print(f"      variant: {src.name} no longer mimics "
                  f"{mimic.get('joint')!r}, which this variant freezes")
            mimic = None
        if mimic:
            mimic = _turned_mimic(mimic, spec["reversed"],
                                  internal.get(master, master) in turned)
        movable_src = (is_single_dof(src.jtype)
                       and is_single_dof(spec["type"]))
        safety = src.safety if movable_src else None
        calibration = src.calibration if movable_src else None
        if spec["reversed"]:
            safety = turned_range(safety, SAFETY_RANGE)
            calibration = turned_range(calibration, CALIBRATION_RANGE)
        joints.append(replace(
            src, parent=p, child=g, jtype=spec["type"],
            xyz=list(xyz), rpy=list(rpy), axis=spec["axis"],
            lower=spec["lower"], upper=spec["upper"],
            range_origin=(spec.get("range_origin") or None
                          if has_range(spec["type"]) else None),
            effort=spec["effort"], velocity=spec["velocity"],
            dynamics=src.dynamics if movable_src else None,
            safety=safety, calibration=calibration,
            mimic=mimic, sw_axis_point=None, sw_axis_dir=None))
    if blank:
        _report.note("inferred", blank_limits_note(blank))
    ports = []
    for p in model.ports:
        g = plan.group_of.get(p.parent_link, p.parent_link)
        if g not in plan.frames:
            ports.append(copy.deepcopy(p))
            continue
        T = (np.linalg.inv(plan.frames[g]) @ W[p.parent_link]
             @ _pose_matrix(p.xyz, p.rpy))
        xyz, rpy = matrix_to_xyz_rpy(T)
        ports.append(replace(p, parent_link=g, xyz=list(xyz), rpy=list(rpy)))
    for link in model.lumped_links:
        if plan.group_of.get(link, link) == link and link not in lumped:
            lumped.append(link)
    closures = _variant_loop_closures(model, plan, movable)
    root_link_name = model.root_link_name
    if root_link_name == model.base_link:
        root_link_name = plan.base_link
    return RobotModel(
        name=name or model.name, components=comps, joints=joints,
        base_link=plan.base_link, detected_edges=[], ports=ports,
        root_link_name=root_link_name, loop_closures=closures,
        lumped_links=lumped, up_axis=model.up_axis,
        joint_names=dict(joint_names or {}),
        excluded=list(model.excluded),
        excluded_keys=list(model.excluded_keys),
        left_out=list(model.left_out),
        base_named=model.base_named)


def _variant_loop_closures(model, plan, movable):
    """The expanded model's closed-loop data, re-expressed for the variant.

    A loop whose two ends fall in different variant links is kept, its
    hinge point and axis re-expressed in the variant's base link frame and
    its joints narrowed to those the variant still moves.  A loop that
    closes inside one variant link is redundant there (that link is rigid),
    and is dropped with a build note.

    Returns
    -------
    dict or None
        ``{closures, dependent, independent}`` as in
        :attr:`RobotModel.loop_closures`, or None when no loop survives.
    """
    from .model import loop_closure_link_keys, loop_closure_link_name

    lc = model.loop_closures
    if not lc:
        return None
    internal = loop_closure_link_keys(model)
    W = plan.link_world
    to_base = (np.linalg.inv(plan.frames[plan.base_link])
               @ W[model.base_link])

    def variant_name(group):
        return loop_closure_link_name(group, plan.base_link)

    closures = []
    for closure in lc.get("closures") or []:
        ends = [internal.get(closure[k]) for k in ("link_a", "link_b")]
        if None in ends:
            raise VariantError(
                f"closed loop between {closure['link_a']!r} and "
                f"{closure['link_b']!r} names a link the model does not have")
        ga, gb = (plan.group_of[e] for e in ends)
        if ga == gb:
            print(f"      variant: the closed loop between "
                  f"{closure['link_a']} and {closure['link_b']} closes inside "
                  f"{ga}, which is rigid; it is redundant there and dropped")
            continue
        point = to_base @ np.append(np.asarray(closure["point"], float), 1.0)
        axis = to_base[:3, :3] @ np.asarray(closure["axis"], float)
        # the rest (the cut joint's ``type``) is carried as it is
        closures.append(dict(closure, link_a=variant_name(ga),
                             link_b=variant_name(gb),
                             point=[round(float(x), 8) for x in point[:3]],
                             axis=[round(float(x), 8) for x in axis]))
    if not closures:
        return None
    dependent = sorted(j for j in lc.get("dependent") or [] if j in movable)
    independent = sorted(j for j in lc.get("independent") or []
                         if j in movable)
    if not dependent:
        print("      variant: the closed loops it keeps have no joint left "
              "to solve (the variant freezes them); the loop data is "
              "dropped")
        return None
    return {"closures": closures, "dependent": dependent,
            "independent": independent}


def variant_gz_sensors(entries, normal, expanded, plan, model,
                       link_overrides=None):
    """The joint config's ``gazebo_sensors:`` re-placed onto the variant.

    A sensor on a link the variant folds into a bigger link moves onto that
    variant link, keeping its name; its ``pose`` becomes the sensor's frame
    in the variant link: the folded link's pose there composed with the
    sensor's own pose.  A contact sensor then reports only the collisions
    that came from the parts of its link.  Sensors on links the variant
    keeps as they are stay unchanged.

    Parameters
    ----------
    entries : list of dict
        The ``gazebo_sensors:`` entries; their ``link`` is a URDF link name
        of the normal build, or another name of the link
        (:class:`~.linkref.LinkIndex`).
    normal : RobotModel
        The normal build's model (where the sensor links are).
    expanded : RobotModel
        The expanded model the variant was planned on.
    plan : VariantPlan
        The variant's plan.
    model : RobotModel
        The variant model.
    link_overrides : dict, optional
        The config's ``link_names`` renames.

    Returns
    -------
    list of dict

    Raises
    ------
    VariantError
        For a sensor whose link the variant splits over several links, or a
        contact sensor whose link has no collision left to report.
    """
    from .linkref import model_index
    from .names import emitted_link_names
    from .ros_sensors import move_gz_sensor

    if not entries:
        return []
    normal_index = model_index(normal, link_overrides)
    # {URDF name of the normal build: link key}
    source = normal_index.outputs()
    variant_names = emitted_link_names(model, link_overrides)
    normal_comps = {c.link_name: c for c in normal.components}
    normal_frames = link_frames(normal)
    out = []
    for entry in entries:
        entry = dict(entry)
        ref = str(entry.get("link"))
        link = source.get(ref)
        if link is None:
            # a link's key or another name of it; place_sensor_frames
            # reports one that names no single link
            link = normal_index.match(ref).key
            if link in normal_comps:
                entry["link"] = normal_index.entries[link].output
        if link not in normal_comps:
            out.append(entry)           # a frame link, or not the model's
            continue
        parts, group = normal_link_group(
            expanded, normal, plan, link,
            f"gazebo_sensors: {entry.get('name')!r}")
        T = np.linalg.inv(plan.frames[group]) @ normal_frames[link]
        # a contact sensor on a link other parts are folded into (even one
        # that keeps its name and frame, as the root does) still has to
        # leave their collisions out
        folded = (entry.get("type") == "contact"
                  and len(plan.groups[group]["members"]) > 1)
        kept = (variant_names.get(group) == entry.get("link")
                and np.allclose(T, np.eye(4)))
        if kept and not folded:
            out.append(entry)
            continue
        solid = None
        if folded:
            solid = [c.link_name for c in parts if c.mesh_file
                     and not c.frame_only and not c.mass_only]
            if not solid:
                raise VariantError(
                    f"gazebo_sensors: contact sensor {entry.get('name')!r} is "
                    f"on {link!r}, which has no collision to report once "
                    f"folded into {group!r}")
        out.append(move_gz_sensor(entry, variant_names[group], T, solid))
    return out


def variant_ports(expanded, plan, config, normal_model):
    """The expanded model's ports, with those on a folded link re-placed
    and the CAD coordinate systems named as the normal build names them.

    A ``ports:`` entry names a link of the normal build.  When that link is
    a CAD sub-assembly the normal build keeps whole, the expanded model has
    no link of that name, and resolving the name there would land on
    whichever part's name contains it (a screw), its ``xyz`` / ``rpy`` then
    applied in that part's frame.  Such a port is resolved in the normal
    build instead and re-expressed in one of the sub-assembly's expanded
    parts, so its world pose is the normal build's.

    A coordinate system whose name repeats is named after the link it sits
    on (:func:`~.model.coordinate_system_ports`): in the normal build a
    sub-assembly it keeps whole, in the expanded model the part the frame
    was drawn on.  The frame link takes the normal build's name, so a
    reference to it (a ``gazebo_sensors:`` entry, a TF lookup) finds the
    same frame in both.

    Parameters
    ----------
    expanded : RobotModel
        The expanded model the variant was planned on.
    plan : VariantPlan
        The variant's plan.
    config : dict or None
        The joint config.
    normal_model : callable
        Returns the normal build's RobotModel; called only when some port
        names no link of the expanded model, or some frame link is named
        after the link it sits on.

    Returns
    -------
    list of Port
        The ports to build the variant from.

    Raises
    ------
    VariantError
        For a port whose link the variant splits over several links.
    """
    return _normal_frame_names(
        _refolded_ports(expanded, plan, config, normal_model), normal_model)


def _normal_frame_names(ports, normal_model):
    """``ports`` with each CAD coordinate system's frame link renamed to the
    name the normal build gives the same frame.

    The frame is the same one when its owning component's instance path and
    its own name are (``Port.cad_frame``); a frame that is not exactly once
    in each build keeps its name.

    Parameters
    ----------
    ports : list of Port
        The expanded model's ports.
    normal_model : callable
        Returns the normal build's RobotModel; called only when some frame
        link is named after the link it sits on.

    Returns
    -------
    list of Port
    """
    renamed = [p for p in ports if p.cad_frame and p.name != p.cad_frame[1]]
    if not renamed:
        return list(ports)

    def once(items):
        seen = {}
        for p in items:
            if p.cad_frame:
                seen.setdefault(p.cad_frame, []).append(p)
        return {key: found[0] for key, found in seen.items()
                if len(found) == 1}

    normal = once(normal_model().ports)
    mine = once(ports)
    names = {}
    for key, port in mine.items():
        if key in normal:
            names[id(port)] = normal[key].name
    taken = {p.name for p in ports if id(p) not in names}
    clash = sorted(set(names.values()) & taken)
    if clash:
        raise VariantError(
            f"coordinate systems: the variant would name frame link(s) "
            f"{clash} as the normal build does, and it already has a link of "
            "that name")
    return [replace(p, name=names[id(p)]) if id(p) in names else p
            for p in ports]


def _refolded_ports(expanded, plan, config, normal_model):
    """The expanded model's ports, with those on a folded link re-placed
    (see :func:`variant_ports`)."""
    from .linkref import model_index
    from .model import Port
    from .sectioncfg import port_name

    cfg = config if isinstance(config, dict) else {}
    entries = cfg.get("ports")
    if not entries:
        return list(expanded.ports)
    # a parent the expanded model resolves to one of its links (as
    # resolve_ports does) is that link's; anything else, a substring
    # included, is resolved in the normal build
    index = model_index(expanded, names_section(cfg, "link_names"))
    folded = []
    for i, p in enumerate(entries):
        ref = p.get("parent") or p.get("link")
        if ref and index.match(ref).key is None:
            # the port's name as resolve_ports gives it
            folded.append(port_name(p, i))
    if not folded:
        return list(expanded.ports)
    normal = normal_model()
    normal_ports = {p.name: p for p in normal.ports}
    normal_comps = {c.link_name: c for c in normal.components}
    normal_frames = link_frames(normal)
    W = plan.link_world
    placed = {}
    for name in folded:
        port = normal_ports.get(name)
        if port is None or port.parent_link not in normal_comps:
            continue                    # the normal build warned already
        link = port.parent_link
        parts, _group = normal_link_group(expanded, normal, plan, link,
                                          f"ports: {name!r}")
        m = parts[0].link_name
        xyz, rpy = matrix_to_xyz_rpy(
            np.linalg.inv(W[m]) @ normal_frames[link]
            @ _pose_matrix(port.xyz, port.rpy))
        placed[name] = Port(name=name, parent_link=m, xyz=list(xyz),
                            rpy=list(rpy), joint_name=port.joint_name)
    out = [placed.pop(p.name, p) for p in expanded.ports]
    return out + list(placed.values())


def _children_of(model):
    children = {}
    for j in model.joints:
        children.setdefault(j.parent, []).append(j)
    return children


def _fixed_joint(name, parent, child, xyz, rpy):
    from .model import Joint

    return Joint(name=name, parent=parent, child=child, jtype="fixed",
                 xyz=list(xyz), rpy=list(rpy))


def build_variant(graph, config, name, meshes_dir=None, model=None,
                  normal_model=None):
    """Plan and build variant ``name`` of the joint config ``config``.

    Parameters
    ----------
    graph : GraphState
    config : dict
        The joint config (``variants:`` and the normal build's settings).
    name : str
        The variant to build.
    meshes_dir : str, optional
        Passed to the model build (``mirror_limbs:`` writes meshes there).
    model : RobotModel, optional
        An already built expanded model to reuse.
    normal_model : callable, optional
        Returns the normal build's RobotModel, for the per-link settings
        check of :func:`plan_variant` (called only when it is needed).

    Returns
    -------
    (RobotModel, VariantPlan)

    Raises
    ------
    VariantError
        On an unknown variant, malformed settings or an unresolvable plan.

    See Also
    --------
    sw2robot.exporter.pipeline.variant_output : the whole sequence (this is
        its model, without Gazebo sensors and URDF).
    """
    from .pipeline import variant_output

    out = variant_output(graph, config, name, meshes_dir=meshes_dir,
                         expanded=model, normal_model=normal_model,
                         place_sensors=False)
    return out.model, out.plan
