"""Extract a link/joint model from a SolidWorks assembly document.

Policy: one top-level component = one URDF link.  The link tree is a spanning
tree over the mate-connectivity graph rooted at a base component.

Joint type per tree edge is inferred from the mates connecting the two links:
a **CONCENTRIC** mate (shared cylinder axis) makes the edge **revolute** about
that axis; otherwise the edge is **fixed**.  (This family of assemblies is fully
constrained -- closed loops -- so ``GetRemainingDOFs`` yields no movable DOF;
the concentric-axis heuristic recovers the intended hinges.)

Frames: each link gets an *anchor* frame.  Revolute links anchor a world-aligned
frame on the rotation axis (so the URDF joint rotates the part about the real
hinge line); other links anchor their own component frame.  The mesh is placed
back with the link's ``<visual>`` origin.
"""

from __future__ import annotations

import importlib.resources
import itertools
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np
from anyascii import anyascii
from skrobot.coordinates.math import (
    matrix_relative,
    rotation_matrix,
    rotation_translation2matrix,
    rpy2homogeneous,
)

from . import report as _report
from .geometry import matrix_to_xyz_rpy, transform_to_matrix
from .inertia import solidworks_solid_volume
from .instance_tree import (
    InstanceTree,
    instanced_file,
    instances_subassembly,
    level_anchors,
    split_subgraph_key,
    subgraph_key,
    subgraph_key_of,
)
from .jointcfg import CALIBRATION_RANGE, SAFETY_RANGE, turned_range
from .jointcfg import ConfigError as _ConfigError
from .jointref import JointIdentity, pair_key
from .mass_model import (
    MassModel,
    combine,
    in_frame,
    record_inertial,
    scale_mass,
)
from .mate_relation import (
    _BEARING_RADIAL_TOL,
    _COUPLING_MATES,
    _ET_CIRCLE,
    _ET_CYL,
    _ET_LINE,
    _ET_PLANE,
    _ORIENTATION_ONLY_MATES,
    MERGED_INTO,
    MERGED_JOINT,
    RIGID,
    _classify_geometry,
    _dedup_geo,
    _edge_is_weak,
    _geometry,
    _mate_constraints,
    _mate_entities,
    _perp_basis,
    canonical_basis,
    canonical_sign,
    classify_edge,
    mate_records,
    mate_relation,
)
from .mate_relation import _STRICT_MIN_RADIUS as _STRICT_MIN_RADIUS
from .mate_relation import classify_edge_auto as classify_edge_auto
from .mate_relation import classify_edge_geo as classify_edge_geo
from .mate_relation import mate_motion_basis as mate_motion_basis
from .mate_relation import strict_min_radius as strict_min_radius
from .name_index import (
    ExcludeList,
    NameIndex,
    below,
    cad_part_names,
    expanded_link_name,
    instance_link,
    instance_names,
    names_cad_part,
    names_expanded,
    shared_instance_depth,
    unique_link,
    within,
)
from .representation import (
    NO_LOADED_PARTS,
    RepresentationPolicy,
    held_part_ancestors,
    parts_exposed_by_hold,
)
from .rigid_groups import SW2URDF as SW2URDF_GROUP
from .rigid_groups import (
    RigidGroup,
    expanded_sw2urdf_group,
    fixed_rows,
    lumped_links,
    sw2urdf_groups,
    whole_instance_inertial,
)
from .state import (
    SW_MATE_TYPES,
    ComponentState,
    CoordinateSystemState,
    GraphState,
    LimitJoint,
    MateEdge,
    MateGeo,
    ReferenceAxisState,
    SourceInfo,
    SubGraph,
)
from .sw2urdf_import import (
    detect_sw2urdf_reference_geometry,
    parse_sw2urdf_payload,
    reconstruct_sw2urdf_config,
    reconstruct_sw2urdf_config_from_payload,
    reconstruct_sw2urdf_config_geometric,
)
from .sw2urdf_import._common import _axis_line
from .swcom import as_iface, raise_if_dead, safe_call, safe_prop

MATE_TYPES = SW_MATE_TYPES
CONCENTRIC = 1
LOCK = 16
# Two parts whose distances to 'Origin_global' differ by no more than this are a
# tie, so neither is taken as the base from the SW2URDF marker.
SW2URDF_BASE_TIE_TOLERANCE = 1e-5


def safe_name(raw):
    return _ascii_name(anyascii(str(raw)))


def legacy_safe_name(raw):
    """Apply the ASCII-only naming rule used by older exports."""
    return _ascii_name(raw)


def _ascii_name(raw):
    s = re.sub(r"[^0-9A-Za-z_]+", "_", raw)
    s = s.strip("_")
    if not s or s[0].isdigit():
        s = "c_" + s
    return s


def unique_name(base, used, *, case_sensitive=True):
    """Allocate and reserve a name in traversal order.

    Parameters
    ----------
    base : str
        The name to use when it is still free.
    used : set of str
        Names (or case-folded names) already taken; the allocated name is
        added to it.
    case_sensitive : bool, optional
        Compare names as written (the default, so ``Arm_1`` and ``arm_1``
        are distinct link names).  ``False`` compares them case-folded; use
        it only for names that become file names, which collide on a
        case-insensitive file system such as Windows'.

    Returns
    -------
    str
        ``base``, or ``base_2``, ``base_3`` ... for the first free one.
    """
    def key(name):
        return name if case_sensitive else name.casefold()

    name, suffix = base, 2
    while key(name) in used:
        name = f"{base}_{suffix}"
        suffix += 1
    used.add(key(name))
    return name


# Standard-hardware nomenclature, matched (case-insensitively) against BOTH a
# part's containing library FOLDER and its own name.  A bolt threaded into a
# tapped hole shows up as a concentric mate, which the joint classifier would
# otherwise read as a hinge -- so every screw/nut/washer/pin spawns a spurious
# revolute (and, mate-less mirror copies inherit one from a twin).  CAD does not
# expose a clean "I am a fastener" flag here (these are an in-house purchased-
# parts library, not SolidWorks Toolbox, and the threads are modelled geometry,
# not cosmetic-thread features), so we key off the catalogue naming that the
# library does carry.  The words, per language (EN, TR, Chinese, JP), live in
# data/fastener_words.json; the size pattern (M3x6, FS-M3) is the unambiguous
# fastener tell.
# 'screw'/'pin' are bounded so they fire on the hardware noun but NOT on
# compound part names that merely contain them -- NejiNeji's "screwlock" /
# "ScrewRing" connectors and "Pinion" gears are structural, not fasteners.
# 'washer' is not bounded on the left ("lockwasher", "springwasher" are
# hardware) but skips "dishwasher": an appliance whose door and racks move.
# 'pin' is a part, not a pin COUNT ("40 pin", "2-pin") or an electrical pin
# header / connector / socket.  'vida' is Turkish for screw.
_FASTENER_WORDS_FILE = "fastener_words.json"
# the context a word entry may ask for just before / just after it
_WORD_BEFORE = {
    "letter": r"(?<![a-z])",
    "alnum": r"(?<![a-z0-9])",
    "count": r"(?<![a-z0-9])(?<![0-9][\s_-])",
    "digit": r"(?<!\d)",
    "separator": r"[\s_-]",
}
_WORD_AFTER = {
    "letter": r"(?![a-z])",
    "word": r"\b",
}
# a space inside a word stands for any run of separators
_WORD_GAP = r"[\s_-]*"


def _word_text(word):
    """The regex for one word, a space in it matching any run of separators."""
    return _WORD_GAP.join(re.escape(part) for part in word.split(" "))


def _word_pattern(entry):
    """The regex for one entry of ``data/fastener_words.json``.

    Parameters
    ----------
    entry : str or dict
        A bare word, matched anywhere, or a dict with ``word`` and the
        optional ``before`` / ``after`` (keys of ``_WORD_BEFORE`` /
        ``_WORD_AFTER``) and ``not_preceded_by`` / ``not_followed_by`` (lists
        of words that veto the match there).

    Returns
    -------
    str
        The regex, without flags.
    """
    if isinstance(entry, str):
        return _word_text(entry)
    unknown = set(entry) - {"word", "before", "after",
                            "not_preceded_by", "not_followed_by"}
    if unknown:
        raise ValueError(f"unknown keys {sorted(unknown)} in word entry {entry}")
    parts = []
    if "before" in entry:
        parts.append(_WORD_BEFORE[entry["before"]])
    parts += [f"(?<!{_word_text(w)})" for w in entry.get("not_preceded_by", ())]
    parts.append(_word_text(entry["word"]))
    if "after" in entry:
        parts.append(_WORD_AFTER[entry["after"]])
    vetoes = entry.get("not_followed_by", ())
    if vetoes:
        parts.append("(?!" + "|".join(_word_text(w) for w in vetoes) + ")")
    return "".join(parts)


def _load_word_patterns(path=None):
    """Compile the per-language word lists of ``data/fastener_words.json``.

    Parameters
    ----------
    path : str or None
        The JSON file; None reads the one shipped in the package.

    Returns
    -------
    dict of str to re.Pattern
        One case-insensitive pattern per list ("fastener", "motion_screw"),
        matching any word of any language in it.
    """
    if path is None:
        text = (importlib.resources.files(__package__) / "data"
                / _FASTENER_WORDS_FILE).read_text(encoding="utf-8")
    else:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    data = json.loads(text)
    return {
        kind: re.compile(
            "|".join(_word_pattern(e) for words in by_lang.values()
                     for e in words),
            re.IGNORECASE)
        for kind, by_lang in data.items() if not kind.startswith("_")}


_WORD_PATTERNS = _load_word_patterns()
_FASTENER_WORD = _WORD_PATTERNS["fastener"]
# e.g. M3x6, M3X8, FS-M3, M4x10 -- a metric size designation, the strongest
# tell.  chr(0xD7) = the full-width multiplication sign some catalogues use
_FASTENER_SIZE = re.compile(
    r"(?i)(?<![a-z0-9])(?:fs[\s_-]*)?m\d+(?:\.\d+)?\s*[x"
    + chr(0xD7) + r"]\s*\d+")
# Asian catalogue code: head letter (P pan, K countersunk, T truss) + end letter
# (A pointed self-tapping, B blunt self-tapping, M machine) + d x L, as servo
# kits list their screws ("PA2x6", "PM2x4", "KB3*8").  Source:
# https://www.ekinsun.com/custom-fasteners/fastener-types-chart/
_FASTENER_CATALOG_CODE = re.compile(
    r"(?i)(?<![a-z0-9])[pkt][abm]\d+(?:\.\d+)?\s*[x*" + chr(0xD7) + r"]\s*\d+")
# MISUMI catalogue numbers used as the part name: CB<d>-<L> socket head cap
# screw, SCB the stainless one ("SCB2.5-6", saved as "SCB2_5_6"), LBNR / SLBNR
# hex nut, CBSS / CBSTS (stainless) the extra-low-head cap screw.  Matched
# as the WHOLE name (an instance suffix "-1" allowed), so a
# board or bracket that merely starts with "CB" stays a part.  Sources:
# https://us.misumi-ec.com/vona2/detail/110100141750/ (CB),
# https://us.misumi-ec.com/vona2/detail/110300239250/ (SCB),
# https://uk.misumi-ec.com/vona2/detail/110300250630/ (SLBNR),
# https://uk.misumi-ec.com/vona2/detail/110302603510/ (CBSS, CBSTS)
# MSSF / MSSFS (stainless) hex-socket set screws, flat end ("MSSF2_3"):
# https://us.misumi-ec.com/vona2/detail/110302679970/ (MSSF)
# A 3D-printed copy of one may carry its material after the code
# ("CB3_8_pla", "SLBNR3_pla"); only a print material is accepted there.
_PRINT_MATERIAL = r"(?:[-_](?:pla|abs|petg|asa|tpu|nylon|pa12|resin))?"
_FASTENER_MISUMI_CODE = re.compile(
    r"(?i)(?:^|[/\\])(?:s?cb(?:ss|sts)?\d+(?:[._]\d+)?[-_]\d+|s?lbnr\d+(?:[._]\d+)?"
    r"|mssfs?\d+(?:[._]\d+)?[-_]\d+)"
    + _PRINT_MATERIAL + r"(?:-\d+)?$")
# MISUMI parts that sit still once assembled though their mates leave them
# free: CIMRS shim rings, threaded on a shaft with only a concentric mate, and
# HBLFSN / HBLFSSW reversing frame brackets, mated to slide in an extrusion
# slot until their bolts are tightened.  The code starts the name (a mirrored
# copy may carry the "ﾐﾗｰ" / "ミラー" prefix); what follows is its size and
# option ("CIMRS4-9-0.2", "HBLFSN6_SEP_3", "HBLFSSW6-SET.stp").  Sources:
# https://us.misumi-ec.com/vona2/detail/110302677870/ (CIMRS),
# https://th.misumi-ec.com/en/vona2/detail/110300442340/ (HBLFSN6),
# https://th.misumi-ec.com/en/vona2/detail/110311296629/ (HBLFSSW6)
_FIXED_MISUMI_CODE = re.compile(
    r"(?i)(?:^|[/\\])(?:ﾐﾗｰ|ミラー)?(?:cimrs|hblfs(?:n|sw))\d+(?![0-9a-z])")
# a bare metric thread call-out used as a stand-alone library folder (e.g. "M3")
_FASTENER_FOLDER_BARE = re.compile(r"(?i)^(?:fs[\s_-]*)?m\d+(?:[\s_-]\w+)*$")
# The size pattern above only fires on the "M4x8" form, but purchased-hardware
# catalogue numbers often carry the thread as a plain delimited field instead
# ("SSFJW8-31-M4-N4"), which would otherwise spawn a spurious revolute per screw.
# Require the WHOLE token to be M<digits>, so longer codes that merely START
# with M ("MB080xxxxxxDNx00", "MRA080BC055DSE00", "MAGNET") are left alone.
# A part of an expanded sub-assembly is named "<instance>/<part>", so the
# token may also start the name's last segment ("unit-1/M3-10-spacer-2").
# A metric thread is at most two digits (M1.6 ... M64); a longer number is a
# model code ("M2006", a geared motor), not a thread.
_FASTENER_THREAD_TOKEN = re.compile(
    r"(?i)(?:^|[\s_/\\-])m\d{1,2}(?:\.\d+)?(?=[\s_-]|$)")
# A lead / ball / feed screw is the DRIVEN shaft of a linear axis, not
# hardware: it spins in its bearings and that rotation is a real motion.  The
# bare 'screw' noun (and its M8x300-style size) would weld it, so these
# compound names in the PART name veto the match.  Not the folder: a library
# folder named "BallScrew" may still hold the bolts that mount it.  The
# Chinese words cover the lead screw or screw rod (丝杠, 絲桿, 螺杆, 螺絲桿 ...)
# with the nut that rides it.  The words live in data/fastener_words.json.
_MOTION_SCREW = _WORD_PATTERNS["motion_screw"]


def is_fastener_part(name, part_path, extra=None, keep=None):
    """True if ``name``/``part_path`` looks like standard fastener hardware.

    ``extra`` -- additional case-insensitive substrings that also mark a
    fastener (config ``fastener:``); ``keep`` -- substrings that VETO the match
    (config ``not_fastener:``), so a wrongly-caught part stays a real link."""
    hay_name = name or ""
    # part_path is captured on Windows (backslash separators) but the build runs
    # on any OS, so split on BOTH separators rather than os.path (which only
    # honours the host's) -- otherwise the library folder is unreadable on Linux
    folder = ""
    if part_path:
        segs = [s for s in re.split(r"[\\/]+", part_path) if s]
        folder = segs[-2] if len(segs) >= 2 else ""
    hay = f"{folder}/{hay_name}"
    low = hay.lower()
    if keep and any(k.lower() in low for k in keep):
        return False
    if extra and any(e.lower() in low for e in extra):
        return True
    if _MOTION_SCREW.search(hay_name):
        return False
    if (_FASTENER_WORD.search(hay) or _FASTENER_SIZE.search(hay)
            or _FASTENER_CATALOG_CODE.search(hay)
            or _FASTENER_THREAD_TOKEN.search(hay_name)
            or _FASTENER_MISUMI_CODE.search(hay_name)
            or _FIXED_MISUMI_CODE.search(hay_name)):
        return True
    # a leaf part sitting directly in a folder whose whole name is a thread
    # call-out ("Bolt/", "M3/") -- folder is the library category, very reliable
    if folder and _FASTENER_FOLDER_BARE.match(folder):
        return True
    return False


# Motors and servos by catalogue name: Robstride, Dynamixel (XL/XM/XC/XH/XD
# + three digits, MX-), and any brushless motor named by its KV rating.  The
# bare word "motor" counts too, unless the part is a mount or a speed
# controller named after one ("motor_mount", "esc_t_motor_air_40A").
_SERVO_NAME = r"robstride|dynamixel|(?<![a-z])(?:x[lmchd]|mx)[\s_-]?\d{3}"
_SERVO_ASSEMBLY = re.compile(
    r"(?i)(?:x[lmchd]|mx)[\s_,.-]?(?:x[lmchd][\s_,.-]?)?\d{3}[\w,.\s-]{0,16}"
    r"|(?:robstride|dynamixel)[\w,.\s-]{0,16}")
_ACTUATOR_NAME = re.compile(
    r"(?i)" + _SERVO_NAME + r"|(?<![a-z0-9])kv\d{3,}"
    r"|(?<![a-z])motor(?![\s_-]*(?:mount|holder|bracket|base|plate|cover|cap|box))")
# A T-Motor speed controller is named by its current rating ("F35A", "air_40A"),
# and its propellers by the brand ("T-motor-CFProp-15x5"): neither is a motor.
_NOT_ACTUATOR_NAME = re.compile(
    r"(?i)(?<![a-z])esc(?![a-z])|horn|prop|blade|(?<![a-z0-9])(?:f|air[\s_-]?)\d+a(?![a-z0-9])")
# the drive classes of joints no motor turns (Joint.drive)
UNDRIVEN = ("shaft", "hardware", "free")
# a joint counts as on a motor's axis within these (metres, |cos|)
_ACTUATED_AXIS_TOL = 2e-3
_ACTUATED_PARALLEL = 0.999


def is_actuator_part(name, extra=None, keep=None):
    """True if component ``name`` looks like a motor or servo.

    ``extra`` -- substrings that also mark one (config ``actuators:``);
    ``keep`` -- substrings that veto the match (config ``not_actuator:``).
    """
    path = (name or "").split("/")
    own = path[-1]
    low = own.lower()
    if keep and any(k.lower() in low for k in keep):
        return False
    if extra and any(e.lower() in low for e in extra):
        return True
    if _NOT_ACTUATOR_NAME.search(own):
        return False
    # a servo modelled as an assembly (its case and horn as parts): the case
    # is named for the servo only through the sub-assembly that holds it.
    # That sub-assembly must be the servo itself ("XL,XC-330.stp-1"), not a
    # module that merely mounts one ("gimbal_xh430_module-1").
    return bool(_ACTUATOR_NAME.search(own)
                or (len(path) > 1 and _SERVO_ASSEMBLY.fullmatch(path[-2])))


def _on_line(point, direction, line):
    """True if the axis ``(point, direction)`` lies on ``line`` (point, dir)."""
    lp, ld = (np.asarray(v, float) for v in line)
    d = np.asarray(direction, float)
    nd, nl = float(np.linalg.norm(d)), float(np.linalg.norm(ld))
    if nd < 1e-9 or nl < 1e-9:
        return False
    d, ld = d / nd, ld / nl
    if abs(float(d @ ld)) < _ACTUATED_PARALLEL:
        return False
    v = np.asarray(point, float) - lp
    return float(np.linalg.norm(v - ld * float(v @ ld))) <= _ACTUATED_AXIS_TOL


# Pulleys, gears and sprockets carry a motor's turn to another shaft
# ("HTPB50S3M060": a 50-tooth S3M pulley).  Idlers and tensioners only guide
# a belt, and a cap, holder or belt ("S3M219", "60S3M276U") is not a shaft.
_TRANSMISSION_NAME = re.compile(
    r"(?i)pulley|pully|gear|sprocket|htp[bm]\d|(?<=\d)s\dm\d")
_NOT_TRANSMISSION_NAME = re.compile(r"(?i)idler|tensioner|cap|holder|belt|htbn")
# a timing belt: wraps the pulleys, so it lies on their axis, but is no link
# ("S3M219"; MISUMI HTBN "HTBN171S3M-60", whose code also names its pitch)
_BELT_NAME = re.compile(r"(?i)belt|htbn\d|(?<![a-z0-9])s\dm\d+(?![a-z])")
# a belt or gear pair joins two parallel shafts at most this far apart (metres)
_TRANSMISSION_REACH = 0.3


def _mate_lines(comps, adjacency, names):
    """``(point, direction, link)`` for each mate axis on a part in ``names``.

    Adjacency is keyed by component name, which an expanded assembly can
    repeat; of the parts so named, the axis goes to the one nearest it.
    """
    named = {}
    for c in comps:
        if c.name in names:
            named.setdefault(c.name, []).append(c)
    out = []
    for key, rec in adjacency.items():
        if rec.get("axis") is None:
            continue
        p, d = rec["axis"]
        here = np.asarray(p, float)
        for n in key:
            if named.get(n):
                c = min(named[n], key=lambda c: float(
                    np.linalg.norm(np.asarray(c.world)[:3, 3] - here)))
                out.append((p, d, c.link_name))
    return out


def _transmission_lines(comps, adjacency, actuators, lines):
    """The shafts a motor turns through pulleys and gears.

    A pulley or gear is driven when it sits on a motor axis, touches a motor,
    or is named for one ("servo_pulley"); a parallel one within
    ``_TRANSMISSION_REACH`` of a driven one is then taken to share its belt or
    mesh with it.  Belts are rarely mated, so the coupling is read from where
    the parts are, not from mates.  Returns ``(point, direction, part)`` for
    the axes of the driven parts' mates, ``part`` being the pulley's or
    gear's link name.
    """
    names = {c.name for c in comps
             if _TRANSMISSION_NAME.search(c.name.split("/")[-1])
             and not _NOT_TRANSMISSION_NAME.search(c.name.split("/")[-1])}
    if not names:
        return []
    parts = {c.link_name: c for c in comps if c.name in names}
    axes = {n: [] for n in parts}
    for p, d, link in _mate_lines(comps, adjacency, names):
        axes[link].append((p, d))
    touches = {c.link_name for c in comps if c.name in names
               and any(c.name in key and any(m in actuators for m in key
                                             if m != c.name)
                       for key in adjacency)}
    lines = list(lines)
    found = []
    # ``lines`` only grows, and a part found on a shaft is driven and never
    # asked again, so each part only needs the lines added since it was last
    # asked; asking it about every line again made this cubic in the parts
    checked = {}

    def on_shaft(n):
        start, checked[n] = checked.get(n, 0), len(lines)
        return any(_on_line(p, d, ln[:2])
                   for ln in lines[start:] for p, d in axes[n])

    driven = {n for n in parts
              if axes[n] and (n in touches or on_shaft(n)
                              or re.search(r"(?i)servo|motor",
                                           parts[n].name.split("/")[-1]))}
    todo = list(driven)
    while todo:
        n = todo.pop()
        # every driven part keeps its own axes, even on a line another part
        # already gave: which driver a joint goes to is decided by distance
        new = [(p, d, n) for p, d in axes[n]]
        lines += new
        found += new
        here = np.asarray(parts[n].world)[:3, 3]
        dirs = [np.asarray(d, float) / np.linalg.norm(d) for _, d in axes[n]]
        for m in parts:
            if m in driven or not axes[m]:
                continue
            near = (np.linalg.norm(np.asarray(parts[m].world)[:3, 3] - here)
                    <= _TRANSMISSION_REACH)
            parallel = any(
                abs(float(np.asarray(d, float) @ e)) / np.linalg.norm(d)
                >= _ACTUATED_PARALLEL for _, d in axes[m] for e in dirs)
            if (near and parallel) or on_shaft(m):
                driven.add(m)
                todo.append(m)
    return found


def _fix_joint(j):
    j.jtype, j.lower, j.upper = "fixed", None, None
    j.effort = j.velocity = j.dynamics = j.safety = j.calibration = None
    j.mimic = None


def _actuated_decisions(joints, comps, adjacency, extra=None, keep=None,
                        authored=()):
    """Which movable joints a motor turns: ``({joint: (class, reason)},
    n_motors, n_axes)``, the classes as ``review_joint_drives`` lists them.

    A motor's axes are those of its mates that carry one (the output shaft
    and its bearings) and of the movable joints on the motor itself; to these
    come the shafts it turns through pulleys and gears
    (``_transmission_lines``).  Each axis belongs to the motor, pulley or
    gear it came from, its *driver*.  A movable joint off every axis is
    ``free``: a spacer or clamp left free by its mates turns about no motor
    (so is one driven by a wire or air; list its parts under ``actuators:``).

    A driver turns one joint in each direction it has (``motor``).  The
    others on it -- the motor body free in its mount while the horn turns
    the next link, a clamp or bearing on the shaft a pulley turns -- are
    ``shaft``.  The one that turns is, of the joints that do not carry a
    motor driver on their moving side (the horn's link, not the servo body;
    the propeller, not the motor can), the one that moves the most parts.  A
    joint on several drivers' axes (left and right hips on one line) goes to
    the driver nearest it.  A belt or a fastener is ``hardware``; a joint
    without a recorded world axis is ``unknown``, and one named in
    ``authored`` (an SW2URDF configuration defines it) is ``authored``.
    """
    movable = ("revolute", "continuous", "prismatic")
    actuators = {c.name for c in comps
                 if is_actuator_part(c.name, extra=extra, keep=keep)}
    motor_links = {c.link_name for c in comps if c.name in actuators}
    by_link = {c.link_name: c for c in comps}
    # Drivers are named by LINK: an expanded assembly can hold several parts
    # of one component name (four servos all "XL330-1", one per arm module).
    # the horn of a servo modelled as an assembly turns on its output shaft:
    # its mates give that axis though the horn is not the motor
    horns = {c.name for c in comps
             if len(c.name.split("/")) > 1
             and _SERVO_ASSEMBLY.fullmatch(c.name.split("/")[-2])}
    lines = [(p, d, ln) for p, d, ln in
             _mate_lines(comps, adjacency, actuators | horns)]
    # a motor mated only by faces (a propeller seated by two tangent mates)
    # has no mate axis; the joint the tree gives the motor itself carries it
    for j in joints:
        if j.jtype not in movable or j.sw_axis_dir is None:
            continue
        for end in (j.parent, j.child):
            if end in motor_links:
                lines.append((j.sw_axis_point, j.sw_axis_dir, end))
    lines += _transmission_lines(comps, adjacency, actuators, lines)

    children = {}
    for j in joints:
        children.setdefault(j.parent, []).append(j.child)

    def subtree(link):
        out, todo = set(), [link]
        while todo:
            n = todo.pop()
            if n not in out:
                out.add(n)
                todo += children.get(n, [])
        return out

    def where(link):
        return np.asarray(by_link[link].world)[:3, 3]

    decisions = {}
    groups = {}
    for j in joints:
        if j.jtype not in movable:
            continue
        if j.name in authored:
            decisions[j.name] = ("authored", "defined by the SW2URDF "
                                 "configuration")
            continue
        if j.sw_axis_dir is None:
            decisions[j.name] = ("unknown", "no recorded axis")
            continue
        drivers = {ln[2] for ln in lines
                   if _on_line(j.sw_axis_point, j.sw_axis_dir, ln[:2])}
        child = by_link.get(j.child)
        if child is not None and _BELT_NAME.search(child.name.split("/")[-1]):
            decisions[j.name] = ("hardware", "a belt")
            continue
        if child is not None and getattr(child, "is_fastener", False):
            # a set screw in a pulley's hub lies on its shaft, and turns
            # with it
            decisions[j.name] = ("hardware", "a fastener")
            continue
        if not drivers:
            decisions[j.name] = ("free", "no motor on its axis")
            continue
        pt = np.asarray(j.sw_axis_point, float)
        driver = min(sorted(drivers),
                     key=lambda n: float(np.linalg.norm(where(n) - pt)))
        # one group per driver and DIRECTION: a gimbal joint whose child is
        # the rotor's motor turns about another axis than the rotor does.
        # Parallel axes stay one group -- a motor's or pulley's mounting
        # screws are parallel to its shaft and turn nothing.
        same = groups.setdefault(driver, [])
        d = np.asarray(j.sw_axis_dir, float)
        for g in same:
            e = np.asarray(g[0].sw_axis_dir, float)
            if abs(float(d @ e)) >= _ACTUATED_PARALLEL * float(
                    np.linalg.norm(d) * np.linalg.norm(e)):
                g.append(j)
                break
        else:
            same.append([j])
    for driver, js in ((d, g) for d, gs in groups.items() for g in gs):
        kind = "a motor" if driver in motor_links else "a pulley or gear"
        moving = {j.name: subtree(j.child) for j in js}
        carries = {j.name: driver in motor_links and driver in moving[j.name]
                   for j in js}
        best = min(js, key=lambda j: (carries[j.name], -len(moving[j.name]),
                                      j.name))
        for j in js:
            decisions[j.name] = (
                ("motor", f"turned by {kind} ({driver})") if j is best
                else ("shaft", f"rides with {best.name}"))
    return decisions, len(actuators), len(lines)


def review_joint_drives(joints, comps, adjacency, extra=None, keep=None,
                        authored=()):
    """Tag every movable joint with how likely a motor turns it.

    Sets ``Joint.drive`` to one of ``motor`` (on a motor's axis, or a shaft
    it turns through pulleys or gears), ``authored`` (an SW2URDF joint),
    ``shaft`` (on a driven axis, but another joint there is the one that
    turns), ``hardware`` (a belt or fastener), ``free`` (no motor on its
    axis: most often hardware the mates leave free) or ``unknown`` (no axis
    recorded), and ``Joint.drive_note`` to the reason.  Changes nothing
    else; ``keep_actuated_joints`` acts on the same decisions.
    """
    decisions, _, _ = _actuated_decisions(joints, comps, adjacency,
                                          extra=extra, keep=keep,
                                          authored=authored)
    for j in joints:
        j.drive, j.drive_note = decisions.get(j.name, (None, None))
    return decisions


def keep_actuated_joints(joints, comps, adjacency, extra=None, keep=None,
                         authored=()):
    """Fix every movable joint that no motor turns (config
    ``actuated_joints_only: true``).  See ``_actuated_decisions`` for which
    joints those are.  Returns the names of the joints made fixed."""
    decisions, n_motors, n_lines = _actuated_decisions(
        joints, comps, adjacency, extra=extra, keep=keep, authored=authored)
    undriven = {n for n, (cls, _) in decisions.items() if cls in UNDRIVEN}
    # a <mimic> follower of a joint that stays (a four-bar's other hinges,
    # moved by the crank's motor through the linkage) is driven too
    by_name = {j.name: j for j in joints}
    changed = True
    while changed:
        changed = False
        for n in sorted(undriven):
            master = (by_name[n].mimic or {}).get("joint")
            if master in by_name and master not in undriven:
                undriven.discard(n)
                changed = True
    fixed = []
    for j in joints:
        cls, why = decisions.get(j.name, (None, None))
        if j.name in undriven:
            _fix_joint(j)
            fixed.append((j.name, why))
    kept = sum(j.jtype in ("revolute", "continuous", "prismatic")
               for j in joints)
    print(f"      actuated joints only: {n_motors} motor(s), "
          f"{n_lines} driven axis/axes; {kept} movable joint(s) kept, "
          f"{len(fixed)} fixed")
    # every one, so a real joint fixed by mistake can be found and listed
    # under actuators:
    for name, why in fixed:
        print(f"        fixed ({why}): {name}")
    return [n for n, _ in fixed]


def _sw_mass_props(mp):
    """(mass, com3, inertia6) of a part from its SolidWorks ``IMassProperty``.

    The inertia tensor is taken ABOUT THE CENTRE OF MASS, in the part's own
    coordinate axes (the frame the mesh is exported in), in SI units (kg, m,
    kg.m^2).  We reconstruct it from the principal moments + principal axes,
    both of which the classic ``IMassProperty`` exposes::

        I_part = R^T @ diag(Px, Py, Pz) @ R

    where ``R``'s rows are the three principal-axis unit vectors expressed in
    the part frame (SolidWorks returns them as three consecutive triples).
    Returns ``(mass, com, None)`` when a valid mass/COM exist but no inertia
    tensor can be marshalled (mass/COM are kept -- the mass editor uses them --
    and the inertia falls back to the mesh estimate downstream), and
    ``(None, None, None)`` only when even mass/COM are unavailable/degenerate."""
    # Force SI output if this build's interface exposes the toggle
    # (IMassProperty2); the classic IMassProperty is already SI, so the
    # attribute is simply absent and this is a no-op.
    try:
        mp.UseSystemUnits = True
    except Exception:
        pass

    def _arr(names, n):
        # SolidWorks' typelib spells these "Principle*" (sic); some builds
        # expose only that name and some the corrected "Principal*" -- try
        # each, as a property first, then as a no/one-arg method (the getter
        # marshals as a method on certain pywin32/typelib combinations).
        for name in names if isinstance(names, tuple) else (names,):
            v = safe_prop(mp, name)
            if v is None:
                for args in ((), (0,)):
                    try:
                        v = getattr(mp, name)(*args)
                        break
                    except Exception:
                        v = None
            try:
                vals = [float(x) for x in v]
            except (TypeError, ValueError):
                continue
            if len(vals) == n:
                return vals
        return None

    def _axis(k):
        for name in ("PrincipalAxesOfInertia", "PrincipleAxesOfInertia"):
            try:
                vals = [float(x) for x in getattr(mp, name)(k)]
            except Exception:
                continue
            if len(vals) == 3:
                return vals
        return None

    try:
        mass = safe_prop(mp, "Mass")
        mass = float(mass) if mass is not None else None
    except (TypeError, ValueError):
        mass = None
    com = _arr("CenterOfMass", 3)
    if not (mass and mass > 0 and com and np.all(np.isfinite(com))):
        return None, None, None
    com = [float(x) for x in com]
    pm = _arr(("PrincipalMomentsOfInertia", "PrincipleMomentsOfInertia"), 3)
    pax = _arr(("PrincipalAxesOfInertia", "PrincipleAxesOfInertia",
                "IGetPrincipleAxesOfInertia"), 9)
    if pax is None:
        # SolidWorks 2024's late binding gives one axis per call
        # (PrincipleAxesOfInertia(k), k = 0..2), not all nine at once
        rows = [_axis(k) for k in range(3)]
        if all(r is not None for r in rows):
            pax = [x for r in rows for x in r]
    if pm and pax and np.all(np.isfinite(pm)) and np.all(np.isfinite(pax)):
        R = np.asarray(pax, float).reshape(3, 3)  # rows = principal axes (part frame)
        I = R.T @ np.diag(pm) @ R                   # tensor about COM, part axes
        inertia6 = (float(I[0, 0]), float(I[0, 1]), float(I[0, 2]),
                    float(I[1, 1]), float(I[1, 2]), float(I[2, 2]))
        return mass, com, inertia6
    # 9-element tensor about the COM, straight from the API -- some builds
    # give this where the principal decomposition is not marshallable
    t9 = _arr(("MomentOfInertia", "GetMomentOfInertia"), 9)
    if t9 and np.all(np.isfinite(t9)):
        I = np.asarray(t9, float).reshape(3, 3)
        # SolidWorks' products are +int xy dm, URDF's (and the tensor the
        # principal path builds) -int xy dm: off the diagonal it is negated
        inertia6 = (float(I[0, 0]), -float(I[0, 1]), -float(I[0, 2]),
                    float(I[1, 1]), -float(I[1, 2]), float(I[2, 2]))
        return mass, com, inertia6
    # no usable tensor: keep mass + COM (the mass editor / rescale still use
    # them); the inertia falls back to the mesh estimate downstream
    return mass, com, None


def _sw_mass_overridden(mp):
    """Did the user manually override mass properties on this part in the
    SolidWorks "Override Mass Properties" dialog?

    When true, the reported ``Mass`` is a deliberate user value rather than the
    material/geometry default, so the mass editor must not flag it as unset.
    The override booleans live on different interface versions under different
    names, so probe each defensively (``safe_prop`` returns None on a missing
    attribute); any one being set counts as an override."""
    return any(bool(safe_prop(mp, a)) for a in (
        "OverrideMass", "OverrideCenterOfMass", "OverrideMomentsOfInertia"))


def _read_part_props(md, is_assembly=False):
    """``(material, density, sw_dict|None)`` read straight from a component's doc.

    ``md`` is an ``IModelDoc2`` of the component -- a ``.SLDPRT``, or a
    ``.SLDASM`` when the link is a sub-assembly (``is_assembly``).  ``sw_dict``
    is ``{"mass","com","inertia"}`` in that document's own frame (SI, the frame
    its mesh is exported in) or None when the SolidWorks-native mass properties
    are unavailable.  All lookups are best-effort: any failure just leaves that
    field None."""
    material = density = appearance = None
    if not is_assembly:
        material, density = _part_material(md)
        appearance = _part_appearance(md)
    return material, density, _sw_props_of(md), appearance


def _part_appearance(md):
    """The SolidWorks APPEARANCE of a part (its ``.p2m``), as the path under
    the ``materials`` library folder (``metal/aluminum/satin finish
    aluminum``), or None.

    Read with ``IModelDocExtension.GetRenderMaterials2(swThisDisplayState)``;
    the first appearance is the part-level one on every part checked (a
    part-only colour comes back as ``color.p2m``, which :mod:`pbr` treats as
    "unknown finish").  The appearance is the one thing that tells a PBR
    renderer chrome from ABS -- see :mod:`sw2robot.exporter.pbr`.
    Best-effort: any COM failure leaves it None."""
    try:
        ext = as_iface(md, "IModelDoc2").Extension
        ext = as_iface(ext, "IModelDocExtension")
        mats = ext.GetRenderMaterials2(1, None)        # swThisDisplayState
    except Exception:
        return None
    if not mats:
        return None
    for mat in mats:
        try:
            name = getattr(mat, "FileName", None)
        except Exception:
            name = None
        if not name:
            continue
        name = str(name).replace("\\", "/")
        marker = "/materials/"
        i = name.lower().rfind(marker)
        if i >= 0:
            name = name[i + len(marker):]
        if name.lower().endswith(".p2m"):
            name = name[:-4]
        return name
    return None


def _part_material(md):
    """``(material name, density)`` of a PART, or ``(None, None)``.

    Assemblies are deliberately excluded: an assembly's ``Density`` is just its
    total mass over its total volume -- 123 kg/m3 for one real torso, because a
    zero-density envelope body inflates the volume -- which is meaningless as a
    material and actively harmful if it ever reached the mesh-estimate fallback.
    The MASS of an assembly is read all the same; only this is part-only."""
    material = density = None
    try:
        pd = as_iface(md, "IPartDoc")
        res = pd.GetMaterialPropertyName2("", "")
        if isinstance(res, (tuple, list)):
            res = next((x for x in res if x), None)
        material = str(res) if res else None
    except Exception:
        pass
    try:
        mp = _mass_property(md)
        d = getattr(mp, "Density", None)
        if d and d > 1.0:               # kg/m^3
            density = float(d)
    except Exception:
        pass
    return material, density


def _mass_property(md):
    """``IMassProperty`` of a document (part OR assembly)."""
    mdoc = as_iface(md, "IModelDoc2")
    ext = as_iface(mdoc.Extension, "IModelDocExtension")
    mp = ext.CreateMassProperty
    return mp() if callable(mp) else mp


def _sw_props_of(md):
    """``{"mass","com","inertia"[, "overridden"]}`` in the DOCUMENT's own frame,
    or None.

    ``CreateMassProperty`` works the same on an assembly document as on a part,
    and returns the assembly's totals in ITS own coordinate system -- which is
    the frame that sub-assembly's mesh is exported in, exactly as for a part.
    That matters because a link is very often a sub-assembly: on one humanoid
    every one of its 21 links was, so skipping them left every link with no
    SolidWorks mass at all and the whole robot fell back to convex-hull
    estimates (one 12.36 kg torso came out as 37.51 kg, and drifted between runs
    with the meshes it was derived from)."""
    try:
        mp = _mass_property(md)
        mass, com, inertia6 = _sw_mass_props(mp)
        sw = None
        if mass is not None:
            sw = {"mass": mass, "com": com, "inertia": inertia6}
        # a manual SW mass-properties override means the mass is a deliberate
        # value, not the material/geometry default -- the mass editor must not
        # flag it (see _sw_mass_overridden)
        if _sw_mass_overridden(mp):
            sw = (sw or {})
            sw["overridden"] = True
        return sw
    except Exception:
        return None


@dataclass
class Component:
    name: str
    link_name: str
    part_path: str | None
    is_subassembly: bool
    world: np.ndarray            # 4x4 component local->world (assembled pose)
    fixed: bool
    dof: int
    mesh_file: str | None = None
    visual_xyz: list = field(default_factory=lambda: [0, 0, 0])
    visual_rpy: list = field(default_factory=lambda: [0, 0, 0])
    material: str | None = None      # SolidWorks material name
    density: float | None = None     # kg/m^3 from that material
    # the SolidWorks appearance (.p2m under the materials library, e.g.
    # 'metal/aluminum/satin finish aluminum'); what the PBR export keys on
    appearance: str | None = None
    # one RGBA (0..1) for the part when its mesh has no colour (graph.json
    # ``color``); written as the URDF <visual> <material>
    color: list | None = None
    # the SolidWorks configuration this INSTANCE references.  Two instances of
    # one part file can reference different configurations with different
    # geometry (a length-configured tube: '180cm_shoulder_L120' vs
    # '180cm_wrist_L75') -- sharing one mesh/mass across them renders both as
    # the same variant, so exports must key on (part_path, configuration)
    configuration: str | None = None
    # a sub-assembly's SolidWorks Solve as mode in its parent assembly
    # ("rigid" / "flexible"); recorded in graph.json, None for a part
    solving: str | None = None
    # SolidWorks-native mass properties (part-local frame, SI), preferred over
    # the mesh estimate when present -- see skrobot.utils.inertia.transform_inertial
    sw_mass: float | None = None              # kg
    sw_com: list | None = None                # centre of mass [x,y,z] (m)
    sw_inertia: list | None = None            # (ixx,ixy,ixz,iyy,iyz,izz) about COM
    # True when the user manually overrode mass properties in SolidWorks'
    # "Override Mass Properties" dialog: the sw_mass is then a deliberate value,
    # not the material/geometry default -- so the mass editor must not flag it.
    sw_mass_overridden: bool = False
    # basename(s) of the part file this component's mass properties were taken
    # from because it is a SolidWorks MIRROR COPY that lost its source's
    # per-body materials / mass override -- see exporter.mirror.  Provenance
    # only: the values themselves are already in sw_mass/sw_com/sw_inertia.
    mass_inherited_from: str | None = None
    # name of the EXPANDED sub-assembly instance whose SolidWorks "Override
    # Mass Properties" value this part's sw_mass/sw_inertia were scaled to
    # keep -- see _keep_overridden_mass.  Provenance only, like
    # mass_inherited_from: the scaled values are already in sw_mass/sw_inertia.
    mass_scaled_to: str | None = None
    # the graph's link_name of a component an SW2URDF add-in configuration
    # renamed to one of its own links (``base_link``): the editor reads the
    # component back by it.  None when the link keeps the component's key.
    component_key: str | None = None
    # link_name this component was generated from by reflecting a whole limb
    # through the robot's sagittal plane (config `mirror_limbs:`, see
    # exporter.limb_mirror).  Set only on GENERATED links -- they have no CAD
    # behind them, so nothing downstream should treat them as extracted parts.
    mirrored_from: str | None = None
    # index of the `mirror_limbs:` entry that generated this component (one
    # limb may be mirrored by several entries); None unless mirrored_from is
    mirror_spec: int | None = None
    # set when a per-link density override (config / web editor) should drive
    # the inertial, overriding the SolidWorks-native values
    density_override: bool = False
    # volume (m^3) of the solid behind sw_mass, taken from the SolidWorks
    # mass and material density before a density override replaces the latter
    # (see inertia.solidworks_solid_volume); None when it cannot be derived
    sw_volume: float | None = None
    # per-link target mass (kg): the inertial is rescaled to this exact weight
    # (config `masses:` / the web editor), mutually exclusive with a density
    # override -- see skrobot.utils.inertia.rescale_inertial_to_mass
    mass_target: float | None = None
    # a complete <inertial> to emit as-is, already in the LINK frame:
    # {'mass': kg, 'com': [x,y,z], 'inertia': (ixx,ixy,ixz,iyy,iyz,izz)}.
    # Set by `sw2urdf_config: sw2urdf_compat` from the add-in's own payload so
    # migrated URDF keeps SW2URDF's physics instead of a mesh estimate.
    inertial_override: dict | None = None
    # the joint config's `inertial:` entry: any of 'mass', 'com' and the six
    # tensor entries 'ixx'..'izz', in the link frame as the URDF writes it.
    # Its fields replace the computed ones last (mass_model.link_inertial).
    inertial_entry: dict | None = None
    # standard hardware (screw/bolt/nut/washer/pin): weld it FIXED to whatever it
    # fastens and never let it be a tree parent -- see is_fastener_part
    is_fastener: bool = False
    # a child of an EXPANDED sub-assembly that is fixed to that sub-assembly's
    # own frame (Fix, or mated to its origin): the part the rest of the unit
    # moves relative to.  When the unit has no mates outside, the tree hangs it
    # from here -- not from whichever child sits nearest -- see _expand_one
    sub_anchor: bool = False
    # the expanded instances whose frame this child is fixed to: its own
    # sub-assembly, and each enclosing one whose frame-fixed child was the
    # sub-assembly this child came from -- see _lock_mate_less_children
    frame_anchor_of: tuple = ()
    # the expanded sub-assemblies this part is Fixed in (SolidWorks' own
    # flag, not a mate to the origin), innermost first: parts that share one
    # cannot move against each other
    fixed_in: tuple = ()
    # the CAD world frame of each of those instances (path -> 4x4), the
    # frame a build keeping the instance whole gives its link
    frame_anchor_worlds: dict = field(default_factory=dict)
    # the expanded instances this part sits in (path -> the link name the
    # instance had while it was kept whole), set by _expand_one: a joints:
    # row naming one of them keeps the id it has when the instance is kept
    # whole (resolve_directed)
    instance_links: dict = field(default_factory=dict)
    # mass-only: emit <inertial> but no <visual>/<collision>, and lump the
    # inertial into the fixed parent on export (config `mass_only:` / the editor)
    mass_only: bool = False
    # frame-only: emit the link as a bare coordinate frame -- no <visual>, no
    # <collision>, no <inertial>.  For a part that exists in CAD only to carry a
    # frame or an axis (a 'dummy_axis'), whose shape AND weight are fictional.
    # Unlike mass_only this is allowed on a movable link: the point is that the
    # part is not real, so there is no honest mass to keep.
    # (config `frame_only:` / the editor's per-link checkbox)
    frame_only: bool = False
    # a hidden part kept (frame-only) only because visible parts hang on it
    # -- see _hidden_anchors; a config row never asked for it
    hidden_support: bool = False
    # a child of an expanded sub-assembly with nothing that weighs or can be
    # drawn -- see is_bodiless; build_model makes it frame-only when it sits
    # on a fixed joint
    bodiless: bool = False
    # the weight this link carries for parts the build keeps no geometry of:
    # the hidden parts of an expanded sub-assembly (see _carry_hidden_mass),
    # one inertial {'mass', 'com', 'inertia'} in this component's own (mesh)
    # frame, added to its own by mass_model.link_inertial
    carried_mass: dict | None = None
    # the same weight piece by piece, as ``(inertial, owners)``: ``owners``
    # are the full instance paths inside this component the hidden part's
    # mates land on, so expanding this component hands each piece to the
    # part holding it (see _pass_carried_mass); () when nothing says
    carried_pieces: list | None = None
    # a ``name`` for this link's <collision> elements: set on the parts of a
    # build variant's link, so each folded collision still says which part it
    # came from (a Gazebo contact sensor on that part selects them by it)
    collision_name: str | None = None
    # the link's collision geometry from the joint config's ``collision:``
    # (a sw2robot.exporter.collision.LinkCollision); None = the CAD mesh, as
    # the visual.  It never feeds the inertial.
    collision: object | None = None


def make_component(record, *, name, link_name, world, nested=False,
                   sub_anchor=False, hidden_support=False, bodiless=False):
    """The :class:`Component` a graph record becomes in a build.

    Every place that turns an extracted ``ComponentState`` into a build
    component goes through here, so a field the graph gains reaches every
    level alike.

    Parameters
    ----------
    record : ComponentState
        The component's graph record, top-level or inside a sub-assembly.
    name : str
        The component's name in the build: its Name2 at the top level, the
        full nested path (``"leg-1/servo-2"``) for a child of an expanded
        sub-assembly.
    link_name : str
        The link name the build gives it.
    world : numpy.ndarray
        4x4 pose in the root frame.
    nested : bool
        The record is a child of an expanded sub-assembly instance.  Its
        ``fixed`` and ``dof`` then describe how it sits in that
        sub-assembly, not in the robot, so neither is kept: being fixed to
        the sub-assembly's frame is ``sub_anchor`` instead.
    sub_anchor : bool
        The child holds its expanded sub-assembly (see
        :attr:`InstanceView.anchors`).  Only for ``nested``.
    hidden_support : bool
        A hidden part kept, without geometry, because visible parts hang on
        it (see :func:`_hidden_anchors`): it becomes ``frame_only``.
    bodiless : bool
        The record has nothing that weighs or can be drawn (see
        :func:`is_bodiless`); :func:`_frame_bodiless` decides, once the
        joints are known, whether it becomes ``frame_only``.

    Returns
    -------
    Component
        A new component.
    """
    return Component(
        name=name, link_name=link_name, part_path=record.part_path,
        is_subassembly=record.is_subassembly, world=world,
        fixed=False if nested else record.fixed,
        dof=None if nested else record.dof,
        mesh_file=record.mesh_file,
        material=record.material, density=record.density,
        appearance=getattr(record, "appearance", None),
        color=getattr(record, "color", None),
        sw_mass=record.sw_mass, sw_com=record.sw_com,
        sw_inertia=record.sw_inertia,
        sw_mass_overridden=getattr(record, "sw_mass_overridden", False),
        mass_inherited_from=getattr(record, "mass_inherited_from", None),
        mass_target=getattr(record, "mass_target", None),
        mass_only=getattr(record, "mass_only", False),
        frame_only=hidden_support,
        hidden_support=hidden_support,
        bodiless=bodiless,
        sub_anchor=sub_anchor,
        configuration=getattr(record, "configuration", None))


def is_bodiless(record, subgraph):
    """Whether a sub-assembly's child stands for nothing with a body.

    A child with no SolidWorks mass, no mesh and no parts of its own (an
    empty sub-assembly, one whose internals were not extracted, a part that
    holds only sketches or reference geometry) has no shape and no weight:
    SolidWorks weighs it at nothing in the mass of the sub-assembly around
    it.  Expanding that sub-assembly keeps the child as a bare frame (see
    :func:`_frame_bodiless`), so the expanded links weigh what the instance
    kept whole weighs, rather than giving it a made-up inertial.

    Parameters
    ----------
    record : ComponentState
        The component's graph record.
    subgraph : SubGraph or None
        The sub-graph of the file the child instances (see
        :attr:`~.instance_tree.InstanceNode.subgraph`); None for a part, or
        when the graph has none.

    Returns
    -------
    bool
    """
    if record.sw_mass is not None or record.mesh_file:
        return False
    return not (subgraph is not None and subgraph.components)


def _frame_bodiless(comps, joints):
    """Make each bodiless child on a fixed joint a bare frame.

    A child :func:`is_bodiless` flags weighs nothing in SolidWorks.  On a
    fixed joint it becomes ``frame_only``: no inertial, visual or collision.
    One on a movable joint keeps the placeholder inertial, as a simulator
    needs some mass on a moving body.  One the config gives a mass, a
    collision or ``mass_only:`` keeps what it was given, and one that
    carries the weight of hidden parts keeps that weight.

    Parameters
    ----------
    comps : list of Component
        The build's components; changed in place.
    joints : list of Joint
        The tree's joints.
    """
    parent_jtype = {j.child: j.jtype for j in joints}
    framed = []
    for c in comps:
        if (not c.bodiless or c.frame_only or c.mass_only
                or c.mass_target is not None or c.inertial_override
                or getattr(c, "inertial_entry", None)
                or c.collision is not None or c.carried_mass
                or parent_jtype.get(c.link_name) != "fixed"):
            continue
        c.frame_only = True
        framed.append(c.link_name)
    if framed:
        print(f"      {len(framed)} link(s) with no SolidWorks mass, no mesh "
              f"and no parts kept as bare frames: {', '.join(framed)}")


@dataclass
class Joint:
    name: str
    parent: str
    child: str
    jtype: str
    xyz: list = field(default_factory=lambda: [0, 0, 0])
    rpy: list = field(default_factory=lambda: [0, 0, 0])
    axis: list | None = None
    lower: float | None = None
    upper: float | None = None
    # actuator limits: None -> the URDF writer's defaults (effort 10, velocity 3.14)
    effort: float | None = None
    velocity: float | None = None
    # optional URDF joint physics (set via joints.yaml or the editor overlay);
    # each is None when unset so the element is simply omitted:
    #   dynamics    -> <dynamics damping= friction=>
    #   safety      -> <safety_controller soft_lower_limit= soft_upper_limit=
    #                                     k_position= k_velocity=>
    #   calibration -> <calibration rising= falling=>
    dynamics: dict | None = None
    safety: dict | None = None
    calibration: dict | None = None
    mate_types: list = field(default_factory=list)
    # mimic coupling (closed-loop / geared): {joint, multiplier, offset}
    mimic: dict | None = None
    # debug: the SolidWorks concentric-axis line in WORLD coords (revolute only)
    sw_axis_point: list | None = None
    sw_axis_dir: list | None = None
    # the axis is not what the pair's edge gives a joints.yaml row, so the
    # template writes it (axis_point/axis_dir) to read back the same joint;
    # the point is the joint origin actually used, in WORLD coords
    axis_for_config: bool = False
    config_axis_point: list | None = None
    # human-readable reason from the geometric classifier (template comment)
    geo_note: str | None = None
    # how likely a motor turns this movable joint (review_joint_drives):
    # motor / authored / shaft / hardware / free / unknown, and why
    drive: str | None = None
    drive_note: str | None = None
    # the build turns the axis around when the row's parent and child are
    # swapped (a limit mate's axis, oriented for the child: _oriented_limit),
    # so the joint value keeps its motion without converting the row; see
    # JointsDoc.reverse_row
    axis_follows_child: bool = False
    # a row the build read the other way round to reach the base
    # (_rows_toward_base) with its axis kept: the joint value is the row's
    # turned to -q, and its range and mimic were converted for that
    sense_reversed: bool = False
    # the position in the config's joints: list of the row this joint was
    # built from; None for a joint no row made
    row: int | None = None
    # who the joint is (jointref.JointIdentity): its row's name, or the
    # ends its id is spelt from, in the row's direction -- for a row into an
    # expanded sub-assembly, that sub-assembly's link, not the part the
    # joint binds to; ``name`` is its key.  None for a joint built without
    # build_tree
    identity: JointIdentity | None = None


@dataclass
class Port:
    """An output connection port (robot-compiler / NejiNeji ``to_coords``).

    Emitted as an empty ``dummy_link`` attached by a fixed joint to a tip link.
    ``xyz``/``rpy`` are in ``parent_link``'s frame; the port's +Z should point
    along the outgoing connector axis (robot-compiler auto-aligns on +Z).
    ``parent_link`` holds the component link name; the URDF writer remaps it if
    it is the root (-> ``base_link``)."""
    name: str
    parent_link: str
    xyz: list = field(default_factory=lambda: [0, 0, 0])
    rpy: list = field(default_factory=lambda: [0, 0, 0])
    # optional explicit fixed-joint name; the URDF writer auto-derives one from
    # ``name`` when this is empty.
    joint_name: str = ""
    # a CAD coordinate system's frame (coordinate_system_ports): the
    # instance path of the component that owns it and the frame's own link
    # name, the same whichever sub-assemblies a build expands; empty for
    # any other port
    cad_frame: tuple = ()


@dataclass
class RobotModel:
    name: str
    components: list
    joints: list
    base_link: str
    detected_edges: list = field(default_factory=list)
    # robot-compiler module interface: output ports + the URDF name the root
    # link is written as (the convention is ``base_link`` = input port).
    ports: list = field(default_factory=list)
    root_link_name: str = "base_link"
    # closed-loop (four-bar / parallel) data for the runtime-IK relay:
    # {closures:[{link_a,link_b,point,axis}], dependent:[...], independent:[...]}
    loop_closures: dict | None = None
    # link names an SW2URDF config declares as members of their parent link
    # (several loose components per link): the writer lumps them so the URDF
    # has the link granularity the config author intended.
    lumped_links: list = field(default_factory=list)
    # the joint config's `up_axis:` ("y": the CAD frame, "z": turned Z-up)
    up_axis: str = "y"
    # the config's `joint_names:` keyed by joint id (jointref.JointIndex):
    # a key naming a reversed row's pair is moved to the row's id
    joint_names: dict = field(default_factory=dict)
    # instance paths of the components ``exclude:`` removed from the model
    # (top-level ones and parts of expanded sub-assemblies); everything at or
    # below them is absent on purpose
    excluded: list = field(default_factory=list)
    # the instances an embedded SW2URDF configuration holds as links of
    # their own (RepresentationPolicy's ``hold``): a build variant keeps
    # them whole as the normal build does
    sw2urdf_hold: frozenset = frozenset()


_NOTED_SHADOWED_LEGACY_KEYS = set()


def legacy_link_aliases(comps):
    """Map old ASCII-only link keys of non-ASCII parts to their components.

    Before non-ASCII names were transliterated, ``座標系1-3`` became
    ``c_1_3``.  Such old keys keep resolving to their part.  Parts named in
    ASCII have no alias: their link name never changed.

    An old key that is also the current name of another part cannot be an
    alias -- the current name wins -- and a note says so once, so a config
    written before the change does not silently land on the other part.

    Parameters
    ----------
    comps : list of Component
        The components, in extraction order (the order old suffixes were
        allocated in).

    Returns
    -------
    dict
        ``{old key: Component}`` for the unambiguous old keys.
    """
    current = {}
    for c in comps:
        for name in (c.name, c.link_name):
            current.setdefault(name, c)
    used, aliases = set(), {}
    for comp in comps:
        old = unique_name(legacy_safe_name(comp.name), used)
        if old == comp.link_name or str(comp.name).isascii():
            continue
        owner = current.get(old)
        if owner is None:
            aliases[old] = comp
        elif owner is not comp:
            key = (old, comp.name, owner.name)
            if key not in _NOTED_SHADOWED_LEGACY_KEYS:
                _NOTED_SHADOWED_LEGACY_KEYS.add(key)
                print(f"note: '{old}' was the old link name of part "
                      f"'{comp.name}' (now '{comp.link_name}'), but it is "
                      f"now the link name of part '{owner.name}'; a config "
                      f"key '{old}' refers to '{owner.name}'.  Use "
                      f"'{comp.link_name}' for '{comp.name}'.")
    return aliases


def _note_legacy_link(comp, old):
    if not isinstance(comp, Component):
        return
    noted = getattr(comp, "_noted_legacy_links", None)
    if noted is None:
        noted = comp._noted_legacy_links = set()
    if old not in noted:
        print(f"note: joints.yaml key '{old}' is the old name of link "
              f"'{comp.link_name}'; use '{comp.link_name}'")
        noted.add(old)


# How many part names a binding error lists before it only counts the rest.
_LISTED_CANDIDATES = 8


def _listed(names):
    """``names`` joined for a message, the tail past a few only counted."""
    shown = ", ".join(names[:_LISTED_CANDIDATES])
    rest = len(names) - _LISTED_CANDIDATES
    return shown + (f" and {rest} more" if rest > 0 else "")


def _bind_expanded(comps, members, others, adjacency, movable, ref,
                   other_ref):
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
            anchor = NameIndex(comps).expanded_anchor(ref)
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
        anchor = NameIndex(comps).expanded_anchor(ref)
        if anchor is not None and anchor.name in members:
            _report.note(
                "inferred",
                f"joint config '{ref}' names an expanded sub-assembly with "
                f"no part mated to '{other_ref}'; fixing it at "
                f"'{anchor.name}', which holds the sub-assembly's frame -- "
                "name the part in joints.yaml to choose another")
            return anchor.name, None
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


# URDF joint-physics sub-elements and their attribute names, in write order.
_DYNAMICS_KEYS = ("damping", "friction")
_SAFETY_KEYS = ("soft_lower_limit", "soft_upper_limit", "k_position", "k_velocity")
_CALIBRATION_KEYS = ("rising", "falling")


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
                     cad_names=None):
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

    Each edge carries the row's joint identity (``"id"``, a
    :class:`~.jointref.JointIdentity`): the row's ``name:``, else its ends
    as the links they resolve to, in the row's direction.  An end naming
    an expanded sub-assembly counts as the link that sub-assembly has when
    it is kept whole (:func:`~.name_index.instance_link`), not as the part it binds
    to: the joint has one id whether the build expands it or not."""
    out = []
    index = NameIndex(comps,
                      legacy_link_aliases(comps) if joints_cfg else {})
    by_name = {c.name: c for c in comps}
    for j in joints_cfg or []:
        if "parent" in j and "child" in j:
            pa, ca = j["parent"], j["child"]
        elif j.get("between") and len(j["between"]) == 2:
            pa, ca = j["between"][0], j["between"][1]
        else:
            continue
        np_ = index.match_part(pa) or index.collapsed_anchor(pa)
        nc = index.match_part(ca) or index.collapsed_anchor(ca)
        # an end bound to a part of an expanded sub-assembly keeps the link
        # name the sub-assembly has kept whole, so the joint keeps its id
        p_link = c_link = None
        p_axis = c_axis = None
        if adjacency is not None:
            # a row that states its own axis needs only a mate, not one
            # with an axis
            movable = (j.get("type", "fixed") in _MOVABLE_TYPES
                       and j.get("axis_dir") is None)
            p_cands, p_exp = index.row_end(pa)
            c_cands, c_exp = index.row_end(ca)
            if p_exp:
                bound, p_axis = _bind_expanded(comps, p_cands, c_cands,
                                               adjacency, movable, pa, ca)
                np_ = bound or np_
                p_link = instance_link(by_name.get(bound), pa)
                if p_axis is None:
                    # a joint found only from all the parts' mates binds
                    # the other end against all of them too
                    p_cands = [np_] if np_ else p_cands
            if c_exp:
                bound, c_axis = _bind_expanded(comps, c_cands, p_cands,
                                               adjacency, movable, ca, pa)
                nc = bound or nc
                c_link = instance_link(by_name.get(bound), ca)
        if np_ and nc and np_ == nc:
            continue
        if not (np_ and nc):
            unknown = [r for r, n in ((pa, np_), (ca, nc))
                       if not n and cad_names is not None
                       and not names_cad_part(r, cad_names)]
            if unknown:
                raise _config_error(
                    f"joint config row '{pa}->{ca}' names "
                    + " and ".join(repr(r) for r in unknown)
                    + ", which is no part of the assembly -- fix or remove "
                    "the row")
            print(f"      joint config row '{pa}->{ca}': a part it names is "
                  "not in this model; skipped")
            continue
        out.append({"name": j.get("name"),
                    "id": JointIdentity(p_link or by_name[np_].link_name,
                                        c_link or by_name[nc].link_name,
                                        j.get("name") or None),
                    "row": (row_index or {}).get(id(j)),
                    "parent": np_, "child": nc,
                    "type": j.get("type", "fixed"),
                    "lower": j.get("lower"), "upper": j.get("upper"),
                    "axis_point": j.get("axis_point"),
                    "axis_dir": j.get("axis_dir"),
                    "bound_axis": p_axis if p_axis is not None else c_axis,
                    "flip_axis": bool(j.get("flip_axis")),
                    "mimic": j.get("mimic"),
                    **physics_from_cfg(j)})
    return out


def resolve_ports(comps, ports_cfg, index=None, deferred=None,
                  positions=None, cad_names=None):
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
    a part of the CAD graph this model does not hold (excluded) is skipped.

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

    Returns
    -------
    list of Port
    """
    from .linkref import component_index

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
        name = p.get("name") or ("dummy_link" if i == 0 else f"dummy_link{i + 1}")
        if parent_link is None and unknown and deferred is not None:
            deferred.append((i, {**p, "name": name}))
            continue
        if parent_link is None:
            if (ref and why == "names no link of the model"
                    and cad_names is not None
                    and names_cad_part(ref, cad_names)):
                print(f"      ports: parent '{ref}' is not in this model; "
                      "port skipped")
                continue
            raise _config_error(
                f"ports: parent '{ref}': {why} -- fix the port's parent in "
                "the joint config")
        if positions is not None:
            positions.append(i)
        out.append(Port(name=name, parent_link=parent_link,
                        xyz=list(p.get("xyz", [0.0, 0.0, 0.0])),
                        rpy=list(p.get("rpy", [0.0, 0.0, 0.0])),
                        joint_name=p.get("joint_name") or ""))
    return out


def _top_level(full_name):
    return full_name.split("/")[0] if full_name else full_name


# ------------------------------------------------------------------ CAD frames
# A named SolidWorks coordinate system is the designer's own statement of "this
# spot, in this orientation, matters" -- a sensor mount, a tool point, a mating
# face.  Emit each one as a frame-only link (no visual/collision/inertial): the
# same empty ``dummy_link`` on a fixed joint the editor's end-coords tool and
# the SW2URDF component-less links already produce.

def _instances(graph, tree=None):
    """``(sub-assemblies, nested parts)``: both ``{path: [(name, world)]}``,
    the first keyed as the graph's ``subassemblies`` (a file's other
    configurations apart, see :func:`~.instance_tree.subgraph_key_of`), the
    second the parts INSIDE sub-assemblies at every depth
    (``a-1/b-1/c-1``), posed the same way.  Hidden components are listed
    too: a frame authored in one still has a place.  A frame authored in a
    sub-assembly document belongs to every instance of that sub-assembly, so
    each instance gets its own copy of the frame.  Poses use the as-posed
    ``deep_worlds`` transform when the extract captured one (a flexible
    instance poses its internals its own way), else compose the instance
    chain.  ``tree`` is the graph's :class:`InstanceTree` when the caller
    already walked it."""
    out, parts = {}, {}
    tree = tree if tree is not None else InstanceTree(graph)
    for node in tree:
        if not node.instanced_file:
            if node.parent is not None and node.part_path:
                parts.setdefault(node.part_path, []).append(
                    (node.path, node.world))
            continue
        out.setdefault(tree.subgraph_key(node) or node.part_path, []).append(
            (node.path, node.world))
    return out, parts


def _document_world_posed_by(tree, inst_path, inst_world, owner):
    """The root pose of a sub-assembly document as its owner part sits.

    A frame drawn in a sub-assembly document on one of its parts belongs to
    that part.  A flexible instance can pose the part away from where the
    sub-assembly's own file has it, so the frame follows the part's posed
    world, not the instance's: the document is placed where the part's
    posed world puts it, given the part's pose in the file.

    Parameters
    ----------
    tree : InstanceTree
        The graph's instance tree.
    inst_path : str
        The sub-assembly instance's full nested path.
    inst_world : numpy.ndarray
        4x4 root pose of the instance.
    owner : str or None
        The frame's ``owner_component``, a path within the sub-assembly
        document; None when the frame was built on the document's own
        origin or planes.

    Returns
    -------
    numpy.ndarray
        4x4 root pose of the document frame: ``inst_world`` when the frame
        has no owner, or no node of the tree is that owner, else the owner's
        posed world composed with the inverse of its pose in the file (equal
        to ``inst_world`` when the part sits at its file pose).
    """
    if not owner:
        return inst_world
    inst = tree.find(inst_path)
    node = tree.find(f"{inst_path}/{owner}")
    if inst is None or node is None:
        return inst_world
    in_file = np.eye(4)
    cur = node
    while cur is not inst:
        in_file = cur.local @ in_file
        cur = cur.parent
    return node.world @ np.linalg.inv(in_file)


def _frame_link_name(cad_name):
    """A URDF link name for a coordinate system named in CAD.

    Preserve the coordinate-system convention for labels without ASCII
    letters. For example, the Japanese label '座標系1' becomes 'coord1'."""
    raw = str(cad_name or "")
    if not re.search(r"[A-Za-z]", raw):
        digits = re.sub(r"[^0-9]", "", raw)
        return f"coord{digits}" if digits else "coord"
    return safe_name(raw)


def _link_depths(joints, base_link):
    """``{link name: hops from the base}`` over the built joint tree."""
    parent_of = {j.child: j.parent for j in joints}
    depth = {base_link: 0}

    def depth_of(link):
        chain = []
        cur = link
        guard = 0
        while cur not in depth and cur in parent_of and guard < 10000:
            chain.append(cur)
            cur = parent_of[cur]
            guard += 1
        d = depth.get(cur, 0)
        for name in reversed(chain):
            d += 1
            depth[name] = d
        return depth.get(link, d)

    for j in joints:
        depth_of(j.child)
    return depth


def coordinate_system_ports(graph, comps, joints, anchors, base,
                            mode="auto", consumed=(), carried=None):
    """Named CAD coordinate systems -> ``Port`` (frame-only ``dummy_link``).

    Three sources, each with an unambiguous owner:

    * a frame in a PART document travels with that part -- every instance of
      the part gets one, on that instance's link (a part inside a sub-assembly
      kept as one rigid link puts it on that sub-assembly's link);
    * a frame in a SUB-ASSEMBLY document travels with that sub-assembly -- one
      per instance -- or, when built on one of its parts (``owner_component``),
      with that part as the instance poses it (a flexible instance may turn the
      part away from the sub-assembly file's pose);
    * a frame in the TOP-LEVEL assembly hangs off the component its origin
      selection was built on (``owner_component``), falling back to the base
      link when it was built on the assembly's own origin/planes.

    When the owning component was expanded into its children (so its own link
    no longer exists), the frame lands on the child link closest to the base.

    ``mode``: ``'auto'`` (default, every frame except those an SW2URDF config
    already consumed as a link anchor), ``'all'``, ``'off'``, or an explicit
    list of coordinate-system names (a listed name the assembly has no frame
    of is reported, as a misspelt mode is).  ``consumed`` is that SW2URDF anchor-name
    set.  ``anchors`` maps component name -> the 4x4 frame its URDF origins are
    expressed in (see :func:`_finalize_tree`).  ``carried`` maps a component
    fixed to another one where it sits to that one: its frames hang off that
    one's link (:func:`_sw2urdf_frame_carriers`).

    A frame keeps its own name when no other frame has it; frames sharing a
    name are prefixed with the link they hang off."""
    wanted = None
    if isinstance(mode, (list, tuple, set)):
        wanted = {str(m) for m in mode}
        mode = "select"
    else:
        mode = str(mode).strip().lower()
        # YAML reads a bare `off:` as False and `on:`/`yes:` as True
        mode = {"false": "off", "true": "auto", "": "auto"}.get(mode, mode)
        if mode == "select":
            # `select` is what a list of names means; the word alone names no
            # frame, and guessing `auto` or `off` would make frames the config
            # did not ask for, or drop the ones it meant to keep
            raise _config_error(
                "coordinate_system_links: 'select' needs the names of the "
                "coordinate systems to keep -- write them as a list "
                "(coordinate_system_links: [<CoordSys name>, ...]), or use "
                "auto, all or off")
        if mode not in ("auto", "all", "off"):
            raise _config_error(
                f"coordinate_system_links: {mode!r} is not one of auto, "
                "all, off or a list of coordinate system names")
    if mode == "off":
        return []
    consumed = {str(c) for c in (consumed or ())}

    def selected(name):
        if mode == "select":
            return name in wanted
        if mode == "auto":
            return name not in consumed
        return True

    by_name = {c.name: c for c in comps}
    depth = _link_depths(joints, base.link_name)

    def owner_link(owner):
        """The surviving link an owning component maps to (name, or None):
        the owner itself, else the child closest to the base when it was
        expanded, else the same for its parent, and so on up the path."""
        steps = owner.split("/")
        for k in range(len(steps), 0, -1):
            name = "/".join(steps[:k])
            if name in by_name:
                return name
            kids = [c.name for c in comps if below(c.name, name)]
            if kids:
                return min(kids, key=lambda n: (
                    depth.get(by_name[n].link_name, 10 ** 6), n))
        return None

    # (owner component name, frame, world 4x4 of the owning DOCUMENT)
    todo = []
    for cs in getattr(graph, "coordinate_systems", None) or []:
        todo.append((cs.owner_component or base.name, cs, np.eye(4)))
    tree = InstanceTree(graph)
    sub_instances, nested_parts = _instances(graph, tree)
    for path, frames in sorted(
            (getattr(graph, "part_coordinate_systems", None) or {}).items()):
        for c in comps:
            if c.part_path == path:
                for cs in frames:
                    todo.append((c.name, cs, c.world))
        # a part inside a sub-assembly that was NOT expanded is no component of
        # its own: its frames ride on the link of its nearest enclosing
        # sub-assembly that is one, posed through the instance chain
        for inst_name, inst_world in nested_parts.get(path, []):
            if inst_name in by_name:
                continue
            for cs in frames:
                todo.append((inst_name, cs, inst_world))
    for path, sub in sorted(
            (getattr(graph, "subassemblies", None) or {}).items()):
        frames = getattr(sub, "coordinate_systems", None) or []
        for inst_name, inst_world in sub_instances.get(path, []):
            for cs in frames:
                owner = (f"{inst_name}/{cs.owner_component}"
                         if cs.owner_component else inst_name)
                todo.append((owner, cs, _document_world_posed_by(
                    tree, inst_name, inst_world, cs.owner_component)))

    out = []
    skipped = []
    for owner, cs, doc_world in todo:
        if not selected(cs.name):
            continue
        link_owner = owner_link(owner)
        link_owner = (carried or {}).get(link_owner, link_owner)
        if link_owner is None or link_owner not in anchors:
            skipped.append(cs.name)
            continue
        world = np.asarray(doc_world, float) @ cs.document_from_frame_matrix()
        xyz, rpy = matrix_to_xyz_rpy(matrix_relative(anchors[link_owner],
                                                     world))
        out.append((by_name[link_owner].link_name, _frame_link_name(cs.name),
                    list(xyz), list(rpy), owner))
    if skipped:
        _report.note("cad", f"{len(skipped)} coordinate system(s) hang off a "
              f"component that is not in the model; skipped: "
              + ", ".join(sorted(set(skipped))))
    if mode == "select":
        unknown = sorted(wanted - {cs.name for _owner, cs, _w in todo})
        if unknown:
            known = sorted({cs.name for _owner, cs, _w in todo})
            raise _config_error(
                f"coordinate_system_links names {len(unknown)} coordinate "
                f"system(s) the assembly does not have: "
                + ", ".join(repr(n) for n in unknown)
                + f" (it has {known}) -- fix the name in the joint config")

    # a frame name repeated across instances (or documents) is disambiguated by
    # its link, so every dummy_link keeps a name that says where it sits.
    # Frames sharing a link and a name are numbered in the order they were
    # collected above -- by part document, then the graph's component order
    # -- which ``carried`` leaves alone: it moves a frame to another link,
    # never ahead of or behind another frame.
    order = {id(row): i for i, row in enumerate(out)}
    out.sort(key=lambda r: (r[0], r[1], order[id(r)]))
    counts = {}
    for _link, name, _xyz, _rpy, _owner in out:
        counts[name] = counts.get(name, 0) + 1
    ports, used = [], set()
    for link, name, xyz, rpy, owner in out:
        final = name if counts[name] == 1 else safe_name(f"{link}_{name}")
        stem, i = final, 1
        while final in used:
            i += 1
            final = f"{stem}_{i}"
        used.add(final)
        ports.append(Port(name=final, parent_link=link, xyz=xyz, rpy=rpy,
                          cad_frame=(owner, name)))
    return ports


def _props_key(path, config):
    """What a document's mass properties belong to.  The CONFIGURATION is in
    it: mass, centre of mass and inertia are per-configuration."""
    return (path.lower(), config or None)


def _props_of(comp):
    """A component's record as :func:`_read_part_props` gives it."""
    sw = None if comp.sw_mass is None else {
        "mass": comp.sw_mass, "com": comp.sw_com, "inertia": comp.sw_inertia,
        "overridden": comp.sw_mass_overridden}
    return comp.material, comp.density, sw, comp.appearance


def extract_components(doc, exclude=None, progress=None,
                       part_coordinate_systems_out=None,
                       part_frames_scanned=None, known_props=None):
    """``progress(link_name)`` -- if given -- is called as each component is
    about to be read (its material/mass-property lookup is the per-part cost),
    so a UI can show WHICH part the (multi-minute) load is on, not just a stage.

    ``part_coordinate_systems_out`` -- if given -- is filled with
    ``{part_path: [CoordinateSystemState, ...]}`` for the parts that define a
    coordinate system.  It rides along with the mass-property read, which
    already opens each unique part document once, so it costs one extra feature
    walk per part file and no extra document loads.

    ``part_frames_scanned`` -- if given -- maps ``lower-cased part path -> the
    path as SolidWorks reported it`` for every part whose feature tree has
    already been walked, SHARED across every document of one extraction (the
    caller may also pre-seed it from a disk cache).  Pass it whenever
    ``part_coordinate_systems_out`` is passed: without it the already-done test
    falls back to ``path in part_coordinate_systems_out``, which only records
    parts that HAVE a coordinate system, so every part without one -- almost all
    of them -- is re-walked in each document and each referenced configuration
    it appears in.

    ``known_props`` -- ``{_props_key(path, configuration): _props_of(...)}`` of
    documents read before: they are not shown in that configuration and read
    again."""
    raw = list(safe_call(doc, "GetComponents", True) or [])
    # an entry naming a top-level instance exactly is that instance only
    exclude = ExcludeList.of(exclude, {
        str(n).lower() for n in (
            safe_prop(as_iface(c, "IComponent2"), "Name2")
            for c in (raw if exclude else ())) if n})
    comps = []
    used = set()
    n_skipped = 0
    n_excluded = 0
    # (part_path, configuration) -> (material name, density kg/m^3, mass props).
    # The CONFIGURATION belongs in the key: mass, centre of mass and inertia are
    # per-configuration (a part saved on 'variant_b' weighs 18.7 g where the
    # 'Default' the assembly references weighs 10.2 g), and the shared document
    # opens on the file's saved-active config, not this instance's.
    matcache = dict(known_props or {})

    def _material_of(ct, path, config, is_asm=False):
        from .mesh import _show_config  # lazy: mesh imports model back

        key = _props_key(path, config)
        if key in matcache:
            return matcache[key]
        props = (None, None, None, None)
        md = None
        try:
            md = safe_call(ct, "GetModelDoc2")
            if md is not None:
                # read on the config this INSTANCE references, not on whatever
                # the shared doc happens to show
                _show_config(md, config)
                props = _read_part_props(md, is_assembly=is_asm)
        except Exception as e:
            raise_if_dead(e, "reading mass properties", path)
        # Walking a part's feature tree is by far the most expensive thing in an
        # extraction: measured 121 s of a 410 s run on a 62-part assembly (4514
        # features, ~1.25 s per FeatureManager.GetFeatures plus ~10 ms per
        # GetTypeName2), and it found zero coordinate systems.  So do it at most
        # once per part FILE -- see part_frames_scanned on why the results dict
        # is not a sufficient already-done marker.
        if (md is not None and not is_asm
                and part_coordinate_systems_out is not None):
            scan_key = (path or "").lower()
            done = (scan_key in part_frames_scanned
                    if part_frames_scanned is not None
                    else path in part_coordinate_systems_out)
            if not done:
                if part_frames_scanned is not None:
                    part_frames_scanned[scan_key] = path
                try:
                    frames = extract_coordinate_systems(md)
                except Exception as e:
                    raise_if_dead(e, "reading coordinate systems", path)
                    print(f"      WARN: coordinate systems of "
                          f"{os.path.basename(path)} could not be read: {e!r}")
                    frames = []
                if frames:
                    part_coordinate_systems_out[path] = frames
        matcache[key] = props
        return props
    for c in raw:
        ct = as_iface(c, "IComponent2")
        name = safe_prop(ct, "Name2")
        state = safe_call(ct, "GetSuppression")
        if not name or state == 0:
            n_skipped += 1
            # name a dropped part so a missing link (e.g. a suppressed finger)
            # is diagnosable instead of silently vanishing from the tree
            print(f"      skip component: name={name!r} "
                  f"suppression={state} (0=suppressed)")
            continue
        if exclude.names(name):
            n_excluded += 1
            continue
        path = safe_prop(ct, "GetPathName")
        is_asm = bool(path and path.lower().endswith(".sldasm"))
        tdata = safe_prop(ct, "Transform2")
        try:
            world = transform_to_matrix(tdata.ArrayData)
        except Exception:
            world = np.eye(4)
        fixed = bool(safe_call(ct, "IsFixed"))
        try:
            dof = ct.GetRemainingDOFs()[0]
        except Exception:
            dof = None
        ln = unique_name(safe_name(name), used)
        if progress:
            progress(ln)
        cfg = safe_prop(ct, "ReferencedConfiguration") or None
        material = density = appearance = None
        sw = None
        # A LINK IS OFTEN A SUB-ASSEMBLY, so read its mass too -- see
        # _sw_props_of.  Only the material/density lookup stays part-only.
        if path:
            material, density, sw, appearance = _material_of(ct, path, cfg, is_asm)
        sw = sw or {}
        comps.append(Component(name=name, link_name=ln, part_path=path,
                               is_subassembly=is_asm, world=world,
                               fixed=fixed, dof=dof,
                               material=material, density=density,
                               appearance=appearance,
                               sw_mass=sw.get("mass"), sw_com=sw.get("com"),
                               sw_inertia=sw.get("inertia"),
                               sw_mass_overridden=sw.get("overridden", False),
                               configuration=cfg,
                               solving=(_component_solving(ct) if is_asm
                                        else None)))
    if n_skipped or n_excluded:
        print(f"      (skipped {n_skipped} suppressed/unnamed, "
              f"excluded {n_excluded} components)")
    # Deterministic order so the spanning tree / base choice are reproducible
    # regardless of the order SolidWorks happens to return components in.
    comps.sort(key=lambda c: c.name)
    return comps


def _entity_axis_world(me):
    """World (point, unit-dir) of a concentric mate entity's axis, or None.

    ``IMateEntity2.EntityParams`` returns ``[px,py,pz, dx,dy,dz, radius, ...]``
    ALREADY IN ASSEMBLY (world) COORDINATES -- do NOT apply the component's
    Transform2 (that double-transforms it; verified by the fact that the two
    entities of a concentric mate are only co-axial in world when used raw)."""
    ep = safe_prop(me, "EntityParams")
    if not ep or not hasattr(ep, "__iter__"):
        return None
    vals = list(ep)
    if len(vals) < 6:
        return None
    p = np.asarray(vals[0:3], float)
    d = np.asarray(vals[3:6], float)
    n = np.linalg.norm(d)
    if n < 1e-9:
        return None
    return (p, d / n)


# swComponentSolvingOption_e
_SOLVING_MODES = {0: "rigid", 1: "flexible"}


def _component_solving(component):
    """A sub-assembly occurrence's Solve as mode, or None.

    Parameters
    ----------
    component : IComponent2
        The occurrence.

    Returns
    -------
    str or None
        ``"rigid"`` or ``"flexible"``; None when SolidWorks does not say.
    """
    return _SOLVING_MODES.get(_com_int(safe_prop(component, "Solving")))


def _mate_key(owners, points, dirs):
    """A mate's identity within one document: its entities' components and
    world geometry, rounded, in a fixed order.  The same mate read through
    a component's ``GetMates`` and through its feature gets the same key."""
    return tuple(sorted(
        (owner or "", tuple(round(float(v), 7) for v in point),
         tuple(round(float(v), 7) for v in direction))
        for owner, point, direction in zip(owners, points, dirs)))


def _concentric_lock_rotations(doc):
    """The Lock rotation option of every concentric mate of ``doc``.

    The ``IMate2`` that ``IComponent2.GetMates`` returns has no feature to
    read the option from, so the mate features are walked instead and
    matched to those mates by :func:`_mate_key`.

    Parameters
    ----------
    doc : IModelDoc2
        An assembly.

    Returns
    -------
    dict
        :func:`_mate_key` -> bool, for each concentric mate whose option
        could be read.
    """
    out = {}
    feat = safe_call(doc, "FirstFeature")
    guard = 0
    while feat is not None and guard < 100000:
        guard += 1
        fi = as_iface(feat, "IFeature")
        if safe_call(fi, "GetTypeName2") == "MateGroup":
            sub = safe_call(fi, "GetFirstSubFeature")
            while sub is not None:
                sfi = as_iface(sub, "IFeature")
                if safe_call(sfi, "GetTypeName2") == "MateConcentric":
                    data = as_iface(safe_call(sfi, "GetDefinition"),
                                    "IConcentricMateFeatureData")
                    locked = _com_int(safe_prop(data, "LockRotation"))
                    mate = as_iface(safe_call(sfi, "GetSpecificFeature2"),
                                    "IMate2")
                    if locked is not None and mate is not None:
                        owners, points, dirs = [], [], []
                        for i in range(safe_call(mate, "GetMateEntityCount")
                                       or 0):
                            me = as_iface(safe_call(mate, "MateEntity", i),
                                          "IMateEntity2")
                            rc = as_iface(safe_prop(me, "ReferenceComponent"),
                                          "IComponent2")
                            eg = _entity_geo(me)
                            if eg is not None:
                                owners.append(safe_prop(rc, "Name2")
                                              if rc else "")
                                points.append(eg[1])
                                dirs.append(eg[2])
                        out[_mate_key(owners, points, dirs)] = bool(locked)
                sub = safe_call(sfi, "GetNextSubFeature")
            break
        feat = safe_call(fi, "GetNextFeature")
    return out


def _com_int(v):
    """Coerce a SolidWorks enum property to ``int`` (or None).

    A typed interface returns these as plain ints, but when ``as_iface`` could
    not wrap the object (some entities marshal late-bound) the same property
    comes back as a win32com ``VARIANT`` -- ``int(VARIANT)`` then raises and
    aborts the whole extract.  Pull the value out of the VARIANT instead."""
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        inner = getattr(v, "value", None)
        try:
            return int(inner) if inner is not None else None
        except (TypeError, ValueError):
            return None


def _entity_geo(me):
    """(etype, point, dir, radius) of one mate entity in WORLD coords.

    Same EntityParams layout as :func:`_entity_axis_world` but keeps the
    entity even when the direction is degenerate (e.g. point entities), so
    the geometric classifier sees every constraint.  Returns None only when
    EntityParams itself is unavailable."""
    etype = safe_prop(me, "ReferenceType")     # swMateEntityType_e
    ep = safe_prop(me, "EntityParams")
    if not ep or not hasattr(ep, "__iter__"):
        return None
    vals = list(ep)
    if len(vals) < 3:
        return None
    p = [float(x) for x in vals[0:3]]
    d = [0.0, 0.0, 0.0]
    if len(vals) >= 6:
        dv = np.asarray(vals[3:6], float)
        n = np.linalg.norm(dv)
        if n > 1e-9:
            d = [float(x) for x in dv / n]
    radius = float(vals[6]) if len(vals) >= 7 else None
    return (_com_int(etype), p, d, radius)


# --- DOF-folder mode ---------------------------------------------------------
# When the assembly organizes its mates into a FeatureManager folder named
# DOF_FOLDER_NAME (default "dof"), ONLY the mates inside that folder are treated
# as actuated joints; every other mate is welded fixed.  This lets the CAD author
# mark the real degrees of freedom explicitly instead of the exporter guessing
# (which over-detects bearings / covers / linkage internals and, worse, picks a
# spanning tree that breaks how parts move).  Folder name is configurable so the
# convention can change later without code edits.
DOF_FOLDER_NAME = os.environ.get("SW2URDF_DOF_FOLDER", "dof")
_DOF_ACTIVE = False        # set by extract_graph when the top assembly has one


def _mate_edge(sfi, name_set):
    """``(edge, mate_type_name)`` a mate FEATURE connects, or ``(None, None)``."""
    m2 = as_iface(safe_call(sfi, "GetSpecificFeature2"), "IMate2")
    if m2 is None:
        return None, None
    mtype = _com_int(safe_prop(m2, "Type"))
    mname = MATE_TYPES.get(mtype, str(mtype))
    ne = safe_call(m2, "GetMateEntityCount") or 0
    tops = []
    for i in range(ne):
        me = as_iface(safe_call(m2, "MateEntity", i), "IMateEntity2")
        if me is None:
            continue
        rc = as_iface(safe_prop(me, "ReferenceComponent"), "IComponent2")
        rn = safe_prop(rc, "Name2") if rc else None
        top = _top_level(rn) if rn else None
        if top in name_set:
            tops.append(top)
    real = list(dict.fromkeys(tops))
    return (frozenset((real[0], real[1])), mname) if len(real) >= 2 else (None, None)


def read_dof_edges(doc, name_set, folder_name=None):
    """``(found, edges)``: whether a mate folder named ``folder_name`` exists in
    this doc's MateGroup, and the set of top-level component-pair edges the mates
    inside it connect.  Folders are flat markers in the feature list -- a folder
    START feature (its Name equals the folder name) and a separate '...EndTag___'
    FtrFolder that closes the most-recently-opened folder -- so we track a stack."""
    folder_name = folder_name or DOF_FOLDER_NAME
    found = False
    edges = {}                                    # frozenset(edge) -> set(mate types)
    feat = safe_call(doc, "FirstFeature")
    guard = 0
    while feat is not None and guard < 100000:
        guard += 1
        fi = as_iface(feat, "IFeature")
        if safe_call(fi, "GetTypeName2") == "MateGroup":
            stack = []
            sub = safe_call(fi, "GetFirstSubFeature")
            while sub is not None:
                sfi = as_iface(sub, "IFeature")
                tn = safe_call(sfi, "GetTypeName2")
                nm = safe_prop(sfi, "Name") or ""
                if tn == "FtrFolder":
                    if "EndTag" in nm:            # closes the innermost open folder
                        if stack:
                            stack.pop()
                    else:                         # a folder START
                        stack.append(nm)
                        if nm == folder_name:
                            found = True
                elif folder_name in stack:        # a mate inside the dof folder
                    e, mt = _mate_edge(sfi, name_set)
                    if e is not None:
                        edges.setdefault(e, set()).add(mt)
                sub = safe_call(sfi, "GetNextSubFeature")
        feat = safe_call(fi, "GetNextFeature")
    return found, edges


def _apply_dof_filter(doc, comps, adjacency):
    """DOF-folder mode (armed when the TOP assembly has a 'dof' mate folder): weld
    every edge that is NOT a dof-folder joint.  A sub-assembly with no dof folder
    of its own becomes fully rigid (all edges fixed) -- its internals are not robot
    DOFs -- while one that HAS a dof folder keeps only those mates as joints."""
    if not _DOF_ACTIVE:
        return
    name_set = {c.name for c in comps}
    _found, dof_e = read_dof_edges(doc, name_set)
    n = 0
    for key, rec in adjacency.items():
        if key in dof_e:
            # This edge IS a marked DOF.  The dof-folder mate is the LOCK that
            # pins the joint at its assembled angle (suppress it in SolidWorks and
            # the joint swings free).  Keep ONLY the CONCENTRIC mate (which gives
            # the free-rotation axis); dropping the parallel/coincident/symmetric
            # mates is essential -- when this edge is expanded they would otherwise
            # become FIXED cross-links that bridge the two rigid halves and let the
            # tree pull the distal parts back onto the proximal side.
            rec["mates"] = [g for g in rec.get("mates", []) if g.get("type") == "CONCENTRIC"]
            rec["types"] = [t for t in rec.get("types", []) if t == "CONCENTRIC"]
            rec.pop("force_fixed", None)
        else:
            rec["force_fixed"] = True
            n += 1
    if adjacency:
        print(f"      DOF-folder '{DOF_FOLDER_NAME}': {len(dof_e)} joint edge(s) kept, "
              f"{n} other edge(s) welded fixed")


def build_mate_graph(doc, comps):
    """Adjacency over top-level component names.

    Returns ``(adjacency, ground)`` where ``adjacency[frozenset({a,b})]`` is a
    dict ``{types: [...], axis: (point,dir) | None}`` and ``ground`` is the set
    of components mated to the assembly itself."""
    name_set = {c.name for c in comps}
    adjacency = {}
    ground = set()
    raw = list(safe_call(doc, "GetComponents", True) or [])
    locks = _concentric_lock_rotations(doc)
    mate_count = {}        # own_name -> number of mates GetMates returned
    unresolved = {}        # own_name -> {entity refs that are not known comps}
    # No mate de-duplication: each mate is returned by GetMates of BOTH its
    # components, so it is processed ~twice -- harmless for presence-based
    # classification, and far safer than de-duping by COM pointer address
    # (which is not a stable identity and was dropping concentric mates,
    # flipping hinges to fixed between runs).
    for c in raw:
        ct = as_iface(c, "IComponent2")
        own_name = safe_prop(ct, "Name2")
        _mates = list(safe_call(ct, "GetMates") or [])
        mate_count[own_name] = mate_count.get(own_name, 0) + len(_mates)
        for m in _mates:
            mate = as_iface(m, "IMate2")
            mtype = _com_int(safe_prop(mate, "Type"))
            mname = MATE_TYPES.get(mtype, str(mtype))
            ne = safe_call(mate, "GetMateEntityCount") or 0
            tops = []
            axis = None
            geo = {"type": mname, "etypes": [], "points": [], "dirs": [],
                   "radii": [], "owners": []}
            for i in range(ne):
                me = as_iface(safe_call(mate, "MateEntity", i), "IMateEntity2")
                rc = as_iface(safe_prop(me, "ReferenceComponent"), "IComponent2")
                rn = safe_prop(rc, "Name2") if rc else None
                top = _top_level(rn) if rn else None
                if top in name_set:
                    tops.append(top)
                else:
                    tops.append("__ground__")
                    if rn:        # record what this entity resolved to
                        unresolved.setdefault(own_name, set()).add(rn)
                if mtype == CONCENTRIC and axis is None:
                    axis = _entity_axis_world(me)
                eg = _entity_geo(me)
                if eg is not None:
                    et, p, d, r = eg
                    geo["etypes"].append(et)
                    geo["points"].append(p)
                    geo["dirs"].append(d)
                    geo["radii"].append(r)
                    geo["owners"].append(rn or "")
            if mtype == CONCENTRIC:
                locked = locks.get(_mate_key(geo["owners"], geo["points"],
                                             geo["dirs"]))
                if locked is not None:
                    geo["lock_rotation"] = locked
            real = list(dict.fromkeys(t for t in tops if t != "__ground__"))
            # An entity's ReferenceComponent can resolve to the ASSEMBLY
            # itself even though the geometry belongs to the component whose
            # GetMates returned this mate (seen on screw_body: connectors
            # mated onto servo outputs reported 'screw_body_module' as the
            # owner and the whole mate was silently dropped).  GetMates
            # guarantees own_name participates -- substitute it.
            if "__ground__" in tops and own_name in name_set \
                    and own_name not in real:
                real.append(own_name)
                k = tops.index("__ground__")
                tops[k] = own_name
                if len(geo["owners"]) > k:
                    geo["owners"][k] = own_name
            if "__ground__" in tops:
                ground.update(real)
            for i in range(len(real)):
                for j in range(i + 1, len(real)):
                    key = frozenset((real[i], real[j]))
                    rec = adjacency.setdefault(key, {"types": [], "axis": None,
                                                     "mates": []})
                    rec["types"].append(mname)
                    rec.setdefault("mates", []).append(geo)
                    if mtype == CONCENTRIC and axis is not None \
                            and rec["axis"] is None:
                        rec["axis"] = axis
    # Diagnostics: a top-level component with no mate edge attaches as FIXED and
    # cannot become a joint.  The usual cause is a MIRRORED sub-assembly instance
    # whose mate entities resolve to the mirror SOURCE (or internal parts) rather
    # than the instance, so every mate drops to ground.  Surface it so a
    # re-extraction shows whether GetMates returned nothing (mirror feature
    # carries no mates -> mirror the sibling) or returned mates that resolved to
    # unknown components (an extraction name-resolution gap we can fix).
    incident = set()
    for key in adjacency:
        incident.update(key)
    for c in comps:
        if c.name in incident or c.name in ground:
            continue
        seen = mate_count.get(c.name, 0)
        refs = sorted(unresolved.get(c.name, ()))[:4]
        print(f"      WARN: '{c.name}' has NO mate edge "
              f"({seen} mates from GetMates"
              + (f"; entities resolved to {refs}" if refs else "")
              + ") -> attaches FIXED")
    _apply_dof_filter(doc, comps, adjacency)
    return adjacency, ground


def _limit_joint_from_feature(sfi, name_set):
    """A LimitDistance/LimitAngle mate FEATURE -> a joint spec, or None.

    A SolidWorks *limit* mate (a DISTANCE/ANGLE mate with min != max) is a real
    slider / hinge -- it lets the part travel between min..max.  Our geometric
    classifier only sees a plain DISTANCE/ANGLE constraint and over-fixes it, so
    we read the feature data: which two components, the axis, and the min/max
    travel (which become the URDF joint limits, relative to the assembled pose)."""
    mate2 = as_iface(safe_call(sfi, "GetSpecificFeature2"), "IMate2")
    if mate2 is None:
        return None
    mtype = _com_int(safe_prop(mate2, "Type"))
    if mtype not in (5, 6):                       # 5=DISTANCE, 6=ANGLE
        return None
    defn = safe_call(sfi, "GetDefinition")
    if defn is None:
        return None
    if mtype == 5:
        d = as_iface(defn, "IDistanceMateFeatureData")
        lo = safe_prop(d, "MinimumDistance")
        hi = safe_prop(d, "MaximumDistance")
        cur = safe_prop(d, "Distance")
        jtype = "prismatic"
    else:
        d = as_iface(defn, "IAngleMateFeatureData")
        lo = safe_prop(d, "MinimumAngle")
        hi = safe_prop(d, "MaximumAngle")
        cur = safe_prop(d, "Angle")
        jtype = "revolute"
    try:
        lo, hi, cur = float(lo), float(hi), float(cur)
    except (TypeError, ValueError):
        return None
    if not (hi - lo) > 1e-9:                       # min==max -> a fixed mate
        return None

    ne = safe_call(mate2, "GetMateEntityCount") or 0
    ents = []                              # [(top_name, full_name, geo)]
    for i in range(ne):
        me = as_iface(safe_call(mate2, "MateEntity", i), "IMateEntity2")
        rc = as_iface(safe_prop(me, "ReferenceComponent"), "IComponent2")
        rn = safe_prop(rc, "Name2") if rc else None
        ents.append((_top_level(rn) if rn else None, rn, _entity_geo(me)))
    pair = list(dict.fromkeys(t for t, _, _ in ents if t in name_set))
    if len(pair) != 2:
        return None
    geo_of, owner_of = {}, {}              # top component -> its entity geo / part
    for top, rn, geo in ents:
        if top in pair and geo is not None:
            geo_of.setdefault(top, geo)
            owner_of.setdefault(top, rn)
    ga, gb = geo_of.get(pair[0]), geo_of.get(pair[1])
    if ga is None or gb is None:
        return None
    pa, pb = np.asarray(ga[1], float), np.asarray(gb[1], float)
    na, nb = np.asarray(ga[2], float), np.asarray(gb[2], float)
    pt = pa
    if jtype == "prismatic":
        # face normal = slide axis, ORIENTED so component `a` (=pair[0]) moving
        # +axis grows the mate distance -- the build flips it when `a` is the
        # tree CHILD's parent.  Without this the travel reads the wrong way.
        axis = na.copy()
        if float((pa - pb) @ na) < 0:
            axis = -axis
    else:
        # a hinge rotates about the intersection line of the two faces,
        # ORIENTED so component `a` turning +axis grows the mate angle.
        # Turning na about cross(na, nb) moves it toward nb: that closes an
        # angle saved below 180 deg and opens one saved past it (there the
        # unsigned angle between the normals is 360 deg - angle).
        axis = np.cross(na, nb)
        if np.linalg.norm(axis) < 1e-9:
            axis = na.copy()
        elif cur < np.pi:
            axis = -axis
    n = float(np.linalg.norm(axis))
    if n < 1e-9:
        return None
    axis = axis / n
    # URDF joint position 0 == the assembled pose (current distance/angle)
    if jtype == "prismatic":
        lower, upper = _limit_distance_travel(lo, hi, cur)
    else:
        lower, upper = lo - cur, hi - cur
    return {"a": pair[0], "b": pair[1], "type": jtype,
            "axis_point": [float(x) for x in pt],
            "axis_dir": [float(x) for x in axis],
            "lower": lower, "upper": upper,
            "a_owner": owner_of.get(pair[0]), "b_owner": owner_of.get(pair[1])}


def _limit_distance_travel(lo, hi, cur):
    """``(lower, upper)`` joint travel of a limit DISTANCE mate, from the
    assembled pose.

    The mate bounds the UNSIGNED distance: ``min <= |d| <= max``, ``d`` the
    signed offset along the extracted axis, which points the way ``d`` grows
    from its assembled value ``cur`` (>= 0).  With ``min > 0`` the part cannot
    pass through ``d = 0``, so it stays on its side: ``d`` in ``[min, max]``.
    With ``min == 0`` nothing stops it crossing, and ``d`` spans ``[-max, max]``
    -- reading that as ``[0, max]`` would forbid half the travel."""
    d_lo = -hi if lo <= 1e-9 else lo
    return d_lo - cur, hi - cur


SW_MATE_HINGE = 22            # swMateType_e.swMateHINGE
SW_HINGE_ANGLE_ENTITIES = 2   # swHingeMateEntityType_e: the angle faces


def _face_normal_world(face):
    """``(top-level Name2, full Name2, world unit normal)`` of a planar face
    selected in a mate, or None.

    ``IFace2.Normal`` is in the part's own frame; the owning component's
    ``Transform2`` takes it to the assembly."""
    comp = as_iface(safe_call(as_iface(face, "IEntity"), "GetComponent"),
                    "IComponent2")
    name = safe_prop(comp, "Name2") if comp is not None else None
    normal = safe_prop(as_iface(face, "IFace2"), "Normal")
    tdata = safe_prop(comp, "Transform2") if comp is not None else None
    if not name or normal is None or tdata is None:
        return None
    try:
        n = transform_to_matrix(tdata.ArrayData)[:3, :3] @ np.asarray(
            list(normal)[:3], float)
    except Exception:
        return None
    norm = float(np.linalg.norm(n))
    if norm < 1e-9:
        return None
    return _top_level(name), name, n / norm


def _hinge_joint_from_feature(sfi, name_set):
    """A Hinge mate FEATURE with angle limits -> a revolute joint spec, or None.

    A Hinge's pin already makes a revolute joint; with *Specify angle limits*
    on, its own angle, maximum and minimum bound it the way a LimitAngle
    between the same two faces does.  ``IHingeMateFeatureData`` holds the
    saved ``Angle`` and the limits ``MaxVal`` / ``MinVal`` as offsets from it,
    ``AngleSelection`` says whether the limits are on, and
    ``EntitiesToMate(2)`` gives the two angle faces.  The axis is the pin's,
    ORIENTED as :func:`_limit_joint_from_feature` orients a LimitAngle's, so
    component ``a`` (the first face's) turning +axis grows the mate angle.
    A hinge without limits gives None and stays free; one whose limits cannot
    be read gives None with a warning."""
    mate2 = as_iface(safe_call(sfi, "GetSpecificFeature2"), "IMate2")
    if mate2 is None or _com_int(safe_prop(mate2, "Type")) != SW_MATE_HINGE:
        return None
    label = safe_prop(sfi, "Name") or "Hinge"
    d = as_iface(safe_call(sfi, "GetDefinition"), "IHingeMateFeatureData")
    on = safe_prop(d, "AngleSelection") if d is not None else None
    if on is None:
        print(f"      WARN: hinge mate {label!a}: its definition could "
              "not be read; its angle limits are not applied")
        return None
    if not on:
        return None
    try:
        cur = float(safe_prop(d, "Angle"))
        lo = cur + float(safe_prop(d, "MaxVal"))
        hi = cur + float(safe_prop(d, "MinVal"))
    except (TypeError, ValueError):
        print(f"      WARN: hinge mate {label!a}: its angle limits could "
              "not be read; they are not applied")
        return None
    if not (hi - lo) > 1e-9:
        print(f"      WARN: hinge mate {label!a}: its angle limits give "
              f"an empty range [{lo:.4f}, {hi:.4f}] rad; they are not applied")
        return None
    faces = [_face_normal_world(f) for f in
             (safe_call(d, "EntitiesToMate", SW_HINGE_ANGLE_ENTITIES) or ())]
    pins = []
    for i in range(safe_call(mate2, "GetMateEntityCount") or 0):
        geo = _entity_geo(as_iface(safe_call(mate2, "MateEntity", i),
                                   "IMateEntity2"))
        if geo is not None and geo[0] in _AXIS_ENTITY_TYPES:
            pins.append(geo)
    if (len(faces) != 2 or any(f is None for f in faces)
            or faces[0][0] == faces[1][0]
            or not {faces[0][0], faces[1][0]} <= name_set or not pins):
        print(f"      WARN: hinge mate {label!a}: its angle faces or pin "
              "could not be read; its angle limits are not applied")
        return None
    (a, a_owner, na), (b, b_owner, nb) = faces
    # the LimitAngle orientation (see _limit_joint_from_feature) gives the
    # sense; the pin gives the line.  Faces parallel at the saved pose leave
    # the sense open.
    turn = np.cross(na, nb)
    if cur < np.pi:
        turn = -turn
    axis = np.asarray(pins[0][2], float)
    s = float(turn @ axis)
    if abs(s) < 1e-6:
        print(f"      WARN: hinge mate {label!a}: its angle faces are "
              "parallel at the saved pose, so the sense of its angle is "
              "unknown; its angle limits are not applied")
        return None
    axis = axis if s > 0 else -axis
    return {"a": a, "b": b, "type": "revolute",
            "axis_point": [float(x) for x in pins[0][1]],
            "axis_dir": [float(x) for x in axis],
            "lower": lo - cur, "upper": hi - cur,
            "a_owner": a_owner, "b_owner": b_owner}


SW_MATE_WIDTH = 11            # swMateType_e.swMateWIDTH
SW_MATE_WIDTH_FREE = 1        # swMateWidthOptions_e.swMateWidth_Free


def _width_joint_from_feature(sfi, name_set):
    """A free WIDTH mate FEATURE -> a prismatic joint spec, or None.

    A free width mate keeps a tab (two parallel faces on one component)
    between two parallel faces on another, and leaves it free to slide
    between them: those faces are the joint's end stops.  Along the face
    normal, with the outer faces at ``a0 < a1`` and the tab faces at
    ``b0 < b1``, the tab can move ``[a0 - b0, a1 - b1]`` from the assembled
    pose.  The outer pair is the one with the wider span, so the reading does
    not depend on the order the API lists the width/tab selections in.
    ``a`` is the tab's component (its +axis motion is the joint value), ``b``
    the outer one.  Centred / dimensioned / percent width mates hold the tab
    in place and give no joint."""
    mate2 = as_iface(safe_call(sfi, "GetSpecificFeature2"), "IMate2")
    if mate2 is None:
        return None
    if _com_int(safe_prop(mate2, "Type")) != SW_MATE_WIDTH:
        return None
    data = as_iface(safe_call(sfi, "GetDefinition"), "IWidthMateFeatureData")
    if _com_int(safe_prop(data, "ConstraintType")) != SW_MATE_WIDTH_FREE:
        return None
    ne = safe_call(mate2, "GetMateEntityCount") or 0
    if ne != 4:
        return None
    sides = {}                             # top component -> [(full name, geo)]
    for i in range(ne):
        me = as_iface(safe_call(mate2, "MateEntity", i), "IMateEntity2")
        rc = as_iface(safe_prop(me, "ReferenceComponent"), "IComponent2")
        rn = safe_prop(rc, "Name2") if rc else None
        top = _top_level(rn) if rn else None
        geo = _entity_geo(me)
        if top not in name_set or geo is None:
            return None
        sides.setdefault(top, []).append((rn, geo))
    if len(sides) != 2 or any(len(v) != 2 for v in sides.values()):
        return None
    axis = np.asarray(next(iter(sides.values()))[0][1][2], float)
    n = float(np.linalg.norm(axis))
    if n < 1e-9:
        return None
    axis = axis / n
    for ents in sides.values():
        for _rn, geo in ents:
            if abs(float(np.asarray(geo[2], float) @ axis)) < 1.0 - 1e-6:
                return None                # faces not parallel: not a slide

    def span(top):
        return sorted(float(np.asarray(g[1], float) @ axis)
                      for _rn, g in sides[top])
    outer, tab = sorted(sides, key=lambda t: span(t)[1] - span(t)[0],
                        reverse=True)
    (a0, a1), (b0, b1) = span(outer), span(tab)
    lower, upper = a0 - b0, a1 - b1
    if not (upper - lower) > 1e-9:
        return None
    return {"a": tab, "b": outer, "type": "prismatic",
            "axis_point": [float(x) for x in sides[tab][0][1][1]],
            "axis_dir": [float(x) for x in axis],
            "lower": lower, "upper": upper,
            "a_owner": sides[tab][0][0], "b_owner": sides[outer][0][0]}


def _merge_width_travel(specs, widths):
    """Fold free width mate joints into the limit joints on the same pair.

    A limit DISTANCE mate on the same pair and axis bounds the same motion,
    so the joint travel is the intersection of the two ranges (a 0..100 m
    position helper then no longer hides the width mate's real end stops).
    Each width joint replaces the prismatic specs it merged with."""
    out = list(specs)
    for w in widths:
        wd = np.asarray(w["axis_dir"], float)
        lo, hi = w["lower"], w["upper"]
        keep = []
        for s in out:
            if s["type"] == "prismatic" and {s["a"], s["b"]} == {w["a"], w["b"]}:
                c = float(np.asarray(s["axis_dir"], float) @ wd)
                if abs(c) > 1.0 - 1e-6:
                    sign = (1.0 if c > 0 else -1.0) * (1.0 if s["a"] == w["a"]
                                                       else -1.0)
                    s_lo, s_hi = sorted((sign * s["lower"], sign * s["upper"]))
                    n_lo, n_hi = max(lo, s_lo), min(hi, s_hi)
                    if n_hi - n_lo > 1e-9:
                        lo, hi = n_lo, n_hi
                    else:
                        _report.note("corrected", f"limit mate {s['a']!r} <-> "
                              f"{s['b']!r} [{s_lo:.3f}, {s_hi:.3f}] does not "
                              f"overlap the width mate travel [{lo:.3f}, "
                              f"{hi:.3f}]; using the width mate")
                    continue
            keep.append(s)
        out = [*keep, dict(w, lower=lo, upper=hi)]
    return out


# A limit bound closer to zero than this (metres or radians) is floating-point
# noise from subtracting face positions, not a real travel (#86).
_LIMIT_ZERO_TOL = 1e-12


def _snap_limit_noise(spec):
    """Set a limit spec's ``lower``/``upper`` within ``_LIMIT_ZERO_TOL`` of zero
    to exactly 0, so identical slides store identical limits."""
    for key in ("lower", "upper"):
        v = spec.get(key)
        if v is not None and abs(v) < _LIMIT_ZERO_TOL:
            spec[key] = 0.0
    return spec


def extract_limit_joints(doc, comps):
    """Walk the assembly's mate features -> explicit limit-mate joints.

    These ARE the assembly's real DOFs (SolidWorks LimitDistance/LimitAngle
    mates, and free width mates whose faces are a slide's end stops).
    Returned as ``[{a,b,type,axis_point,axis_dir,lower,upper}]`` with
    ``a``/``b`` top-level component Name2; the build uses them to override the
    over-constrained geometric classification on those edges."""
    name_set = {c.name for c in comps}
    out, widths = [], []
    feat = safe_call(doc, "FirstFeature")
    guard = 0
    while feat is not None and guard < 100000:
        guard += 1
        fi = as_iface(feat, "IFeature")
        if safe_call(fi, "GetTypeName2") == "MateGroup":
            sub = safe_call(fi, "GetFirstSubFeature")
            while sub is not None:
                sfi = as_iface(sub, "IFeature")
                try:
                    spec = (_limit_joint_from_feature(sfi, name_set)
                            or _hinge_joint_from_feature(sfi, name_set))
                    width = (None if spec else
                             _width_joint_from_feature(sfi, name_set))
                except Exception as e:
                    spec = width = None
                    print(f"      WARN: limit-mate read failed: {e!r}")
                if spec:
                    out.append(spec)
                if width:
                    widths.append(width)
                sub = safe_call(sfi, "GetNextSubFeature")
        feat = safe_call(fi, "GetNextFeature")
    out = _merge_width_travel(out, widths)
    for spec in out:
        _snap_limit_noise(spec)
        print("      limit joint: {} {} <-> {} [{:.3f}, {:.3f}]"
              .format(spec["type"], ascii(spec["a"]),
                      ascii(spec["b"]), spec["lower"], spec["upper"]))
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
            raise _config_error(
                f"base '{base_hint}' names a part this build excludes -- "
                "the robot cannot be rooted at it; choose another base in "
                "the joint config (or --base), or keep the part")
        raise _config_error(
            f"base '{base_hint}' names no part of the model -- fix the "
            "base in the joint config (or --base)")

    deg = {c.name: 0 for c in comps}
    for key in (adjacency or ()):
        for n in key:
            if n in deg:
                deg[n] += 1
    pts = np.array([np.asarray(c.world, float)[:3, 3] for c in comps], float)
    centroid = pts.mean(axis=0) if len(pts) else np.zeros(3)

    def score(c):
        p = np.asarray(c.world, float)[:3, 3]
        return (deg[c.name], bool(c.fixed) or c.name in ground,
                -float(np.sum((p - centroid) ** 2)))
    pool = [c for c in comps if not c.is_fastener] or comps
    return max(pool, key=score)


def _contact_point_on_axis(rec, pt, d):
    """``pt`` slid along the axis ``d`` onto the edge's contact plane.

    SolidWorks reports a concentric mate's point wherever the cylinder
    SURFACE has its origin -- for two hip axles extruded from one sketch, the
    same end of the line for the left and the right leg -- so used verbatim
    it can put a joint frame on the far side of the robot.  A COINCIDENT mate
    between two planes perpendicular to the axis marks where the parts
    actually meet; the point is moved there (the nearest such plane, if
    several).  Kinematics are unchanged: the point only moves along the axis.
    Without such a plane ``pt`` is returned as is.
    """
    d = np.asarray(d, float)
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        return pt
    d = d / n
    pt = np.asarray(pt, float)
    best = None
    for m in _dedup_geo(rec.get("mates") or []):
        if m.get("type") != "COINCIDENT":
            continue
        ents = _mate_entities(m)
        if len(ents) != 2 or any(et != _ET_PLANE or nd is None
                                 for et, _p, nd in ents):
            continue
        if any(abs(float(nd @ d)) < 1.0 - 1e-6 for _et, _p, nd in ents):
            continue
        t = float((ents[0][1] - pt) @ d)
        if best is None or abs(t) < abs(best):
            best = t
    return pt if best is None else pt + best * d


def _attach_limit_joint(adjacency, a, b, jtype, ax_pt, ax_dir, lower, upper):
    """Mark the ``a``--``b`` edge as a limit-mate joint (see
    :func:`extract_limit_joints`); ``a`` is the mate's reference component,
    the one whose motion along +axis grows the mate distance/angle."""
    rec = adjacency.setdefault(frozenset((a, b)),
                               {"types": [], "axis": None, "mates": []})
    if jtype == "revolute":
        # a LimitAngle mate fixes the travel but its plane point is NOT on the
        # rotation axis -- the hinge is the concentric/cylinder mate on the
        # same pair.  Pivoting about the angle-plane point swings the part
        # around an offset centre (the screen hinge was ~5 cm off); use the
        # concentric axis line so it rotates in place.  Keep the limit's
        # direction SIGN (lower/upper + ref are relative to it).
        cax = mate_relation(rec).concentric_axis
        if cax is not None:
            cp, cd = cax
            n = np.linalg.norm(ax_dir) or 1.0
            if abs(float(cd @ (ax_dir / n))) > 0.99:
                ax_pt = cp
                ax_dir = cd if float(cd @ ax_dir) >= 0 else -cd
    rec["limit_joint"] = {
        "type": jtype, "ref": a,
        "axis": (ax_pt, ax_dir),
        "lower": float(lower), "upper": float(upper)}
    return rec


def _rigid_host(name, avoid, names, dropped, adjacency, skip=()):
    """The kept component an excluded part ``name`` is rigidly held by.

    Walks rigid mate edges (``dropped`` holds the edges removed with the
    excluded parts) from ``name`` through other excluded parts until a kept
    component is reached.  ``avoid`` -- the limit mate's other side -- is
    never a host: that edge is the joint itself.  Edges in ``skip`` (every
    limit mate's pair) are never walked: before its limit is attached such
    an edge can read as fixed.  None when nothing holds it.
    """
    seen = {name}
    frontier = [name]
    edges = list(dropped.items()) + list(adjacency.items())
    while frontier:
        nxt = []
        for cur in frontier:
            hosts = []
            for key, rec in edges:
                if cur not in key or len(key) != 2 or key in skip:
                    continue
                (other,) = key - {cur}
                if other in seen or other == avoid:
                    continue
                if mate_relation(rec).jtype != "fixed":
                    continue
                seen.add(other)
                if other in names:
                    hosts.append(other)
                else:
                    nxt.append(other)
            if hosts:
                return sorted(hosts)[0]
        frontier = nxt
    return None


def _held_by_nothing(name, names, dropped, adjacency, skip=()):
    """True when no mate at all links excluded part ``name`` -- through other
    excluded parts -- to a kept component (a mate-less pattern copy, say).
    Such a part stays where it was placed, so it is held with the base."""
    seen = {name}
    frontier = [name]
    edges = list(dropped.items()) + list(adjacency.items())
    while frontier:
        nxt = []
        for cur in frontier:
            for key, _rec in edges:
                if cur not in key or len(key) != 2 or key in skip:
                    continue
                (other,) = key - {cur}
                if other in names:
                    return False
                if other not in seen:
                    seen.add(other)
                    nxt.append(other)
        frontier = nxt
    return True


def _axis_cos(u, v):
    """The cosine between two directions; 0 when either is zero.

    Parameters
    ----------
    u, v : array_like
        Directions (any length).

    Returns
    -------
    float
    """
    u, v = np.asarray(u, float), np.asarray(v, float)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return float(u @ v) / (nu * nv) if nu and nv else 0.0


def _carried_limit_misfit(spec_type, spec_dir, jtype, axis):
    """Why a carried limit mate does not fit a joint, or None when it does.

    Parameters
    ----------
    spec_type : str
        The limit mate's joint type.
    spec_dir : array_like
        The limit mate's axis direction.
    jtype : str
        The joint's type.
    axis : tuple or None
        The joint's ``(point, direction)``.

    Returns
    -------
    str or None
        The mismatch, for a note; None when the types agree and the axes are
        parallel (either sense).
    """
    if jtype != spec_type:
        return f"is {spec_type}, the joint is {jtype}"
    if axis is None or abs(_axis_cos(axis[1], spec_dir)) < _CARRY_PARALLEL_COS:
        return "axis is not parallel to the joint axis"
    return None


def _auto_carry_misfit(adjacency, a, b, spec):
    """Why the automatic tree must not take limit ``spec`` on ``a``--``b``.

    Without a joints config nothing but the pair's own mates says which joint
    replaces the excluded part, so a carried limit only gives its travel to a
    joint those mates already make, of its type and on a parallel axis (the
    check :func:`_carry_limits` makes against a configured joint).

    Parameters
    ----------
    adjacency : dict
        The mate graph.
    a, b : str
        The pair the limit would be carried to.
    spec : dict
        The limit mate (see :func:`_limit_spec`).

    Returns
    -------
    str or None
        The reason, for a note; None when the limit fits.
    """
    rec = adjacency.get(frozenset((a, b)))
    if rec is None:
        return "no mate of their own joins them"
    jtype, axis, _note = mate_relation(rec).joint
    return _carried_limit_misfit(spec["type"], spec["axis_dir"], jtype, axis)


def attach_base_held_limits(adjacency, base, pending, check=False):
    """Attach the limit mates whose excluded side nothing holds (see
    :func:`_attach_limit_joints`) to the pair of their kept side and the
    ``base``, once the base is known.

    Parameters
    ----------
    adjacency : dict
        The mate graph.
    base : Component
        The tree's base.
    pending : list of tuple
        ``(spec, kept side, excluded side)``.
    check : bool
        The tree is automatic: attach a limit only where it fits the pair's
        own joint (:func:`_auto_carry_misfit`).  Otherwise it is marked
        ``carried`` and the configured tree checks type and axis before using
        it (:func:`_carry_limits`).

    Returns
    -------
    int
        How many were attached.
    """
    n = 0
    for s, kept, gone in pending:
        if kept == base.name:
            continue
        if adjacency.get(frozenset((kept, base.name)), {}).get("limit_joint"):
            print(f"      WARN: limit mate {s['a']!r} <-> {s['b']!r} not "
                  f"carried to {kept!r} <-> {base.name!r}: that pair has "
                  "its own limit")
            continue
        why = _auto_carry_misfit(adjacency, kept, base.name, s) \
            if check else None
        if why:
            print(f"      note: limit mate {s['a']!r} <-> {s['b']!r} not "
                  f"carried to {kept!r} <-> {base.name!r}: {why}")
            continue
        # the mate's reference side keeps its role: the base stands in for
        # the excluded side
        rec = _attach_limit_joint(adjacency, kept, base.name, s["type"],
                                  np.asarray(s["axis_point"], float),
                                  np.asarray(s["axis_dir"], float),
                                  s["lower"], s["upper"])
        lj = rec["limit_joint"]
        if s["a"] == gone:
            lj["ref"] = base.name
        lj["mate"] = f"{s['a']} <-> {s['b']}"
        lj["carried"] = f"{gone} is excluded and held by no mate, so by the base"
        n += 1
    return n


def _attach_limit_joints(comps, adjacency, specs, dropped=None,
                         base_held_out=None, fixed=(), check_carried=False):
    """Attach limit-mate ``specs`` (see :func:`from_graph`) to the edges
    between the components they land on, AFTER every expansion: a side whose
    instance was expanded moves to the child that owns its mated face.

    A side that was excluded moves to the kept component it is rigidly held
    by (``dropped`` holds the mate edges removed with the excluded parts), and
    the limit is marked ``carried`` so the configured tree checks its type and
    axis before using it (#72); with ``check_carried`` (an automatic tree) it
    is carried only where it fits the pair's own joint
    (:func:`_auto_carry_misfit`).  An excluded part that no mate links to a
    kept part at all and that ``fixed`` lists (fixed in the CAD, so it stays
    where the base holds it) goes to ``base_held_out`` as ``(spec, kept side,
    excluded side)``, for :func:`attach_base_held_limits` once the base is
    chosen.  A mate-less part that is not fixed is held by nothing known, and
    its limit is not applied.

    Returns how many were attached; a mate that cannot be placed is reported,
    never dropped silently."""
    index = NameIndex(comps)
    names = index.names
    dropped = dropped or {}
    limit_pairs = {frozenset((s["a"], s["b"])) for s in specs}
    n = 0
    for s in specs:
        # a side lands on its component while the build still has it, else
        # on the deepest component its owner (full Name2) lies in
        a = index.holder(s.get("a_owner"), top=s["a"])
        b = index.holder(s.get("b_owner"), top=s["b"])
        carried = None
        if (a is None) != (b is None):
            gone, kept = (s["a"], b) if a is None else (s["b"], a)
            if not any(within(m, gone) for m in names):
                host = _rigid_host(gone, kept, names, dropped, adjacency,
                                   skip=limit_pairs)
                if host is None and base_held_out is not None \
                        and gone in fixed \
                        and _held_by_nothing(gone, names, dropped, adjacency,
                                             skip=limit_pairs):
                    base_held_out.append((s, kept, gone))
                    continue
                if host is None or host == kept:
                    print(f"      WARN: limit mate {s['a']!r} <-> {s['b']!r} "
                          f"not applied: {gone!r} is excluded and no kept "
                          f"part holds it rigidly")
                    continue
                carried = f"{gone} is excluded, held by {host}"
                a, b = (host, b) if a is None else (a, host)
                why = _auto_carry_misfit(adjacency, a, b, s) \
                    if check_carried else None
                if why:
                    print(f"      note: limit mate {s['a']!r} <-> {s['b']!r} "
                          f"not carried to {a!r} <-> {b!r}: {why}")
                    continue
        if a is None or b is None or a == b:
            gone = [x for x, got in ((s["a"], a), (s["b"], b)) if got is None]
            if gone and all(any(within(m, x) for m in names) for x in gone):
                _report.note("cad", f"limit mate {s['a']!r} <-> {s['b']!r} not "
                      f"applied: {', '.join(map(repr, gone))} was expanded "
                      f"and this graph.json does not record which part the "
                      f"mate holds -- re-extract to apply it")
            continue
        if carried and adjacency.get(frozenset((a, b)), {}).get("limit_joint"):
            print(f"      WARN: limit mate {s['a']!r} <-> {s['b']!r} not "
                  f"carried to {a!r} <-> {b!r} ({carried}): that pair has "
                  f"its own limit")
            continue
        rec = _attach_limit_joint(adjacency, a, b, s["type"],
                                  np.asarray(s["axis_point"], float),
                                  np.asarray(s["axis_dir"], float),
                                  s["lower"], s["upper"])
        rec["limit_joint"]["mate"] = f"{s['a']} <-> {s['b']}"
        if carried:
            rec["limit_joint"]["carried"] = carried
        n += 1
    return n


def _limit_spec(lj, prefix="", T=None):
    """A LimitJoint as a :func:`_attach_limit_joints` spec, its names under
    ``prefix`` (an expanded instance) and its geometry mapped through ``T``."""
    pt = np.asarray(lj.axis_point, float)
    d = np.asarray(lj.axis_dir, float)
    if T is not None:
        pt = T[:3, :3] @ pt + T[:3, 3]
        d = T[:3, :3] @ d
    a_owner = getattr(lj, "a_owner", None)
    b_owner = getattr(lj, "b_owner", None)
    return {"a": prefix + lj.a, "b": prefix + lj.b, "type": lj.type,
            "axis_point": pt, "axis_dir": d,
            "lower": lj.lower, "upper": lj.upper,
            "a_owner": prefix + a_owner if a_owner else None,
            "b_owner": prefix + b_owner if b_owner else None}


def _posed_limit_offset(lj, saved_a, saved_b, posed_a, posed_b):
    """How far a limit mate's sides moved between the sub-assembly document
    and a flexible instance of it, in the mate's own travel.

    A limit mate inside a sub-assembly is read in that sub-assembly's
    document: its ``lower``/``upper`` count from the angle or distance there.
    A flexible instance poses the parts differently, and URDF position 0 is
    the pose in the robot, so the range must count from that pose instead:
    subtract this offset from both stops.

    Parameters
    ----------
    lj : LimitJoint
        The limit mate, its axis in the sub-assembly document's frame; side
        ``a`` moving +axis relative to side ``b`` grows the travel.
    saved_a, saved_b : numpy.ndarray
        4x4 poses of sides ``a`` and ``b`` in the sub-assembly document.
    posed_a, posed_b : numpy.ndarray
        4x4 poses of sides ``a`` and ``b`` in the robot.

    Returns
    -------
    offset : float
        The turn of ``a`` about the axis (radians, revolute) or its shift
        along it (metres, prismatic), relative to ``b``.  A turn is taken
        modulo a full turn as the one nearest the stops.
    off_axis : float
        How much of the relative motion the joint cannot make: the tilt of
        the axis (radians) for a revolute, the shift across the axis
        (metres) for a prismatic.  Zero when the instance only moved the
        joint.
    """
    rel_saved = np.linalg.inv(saved_b) @ saved_a
    rel_posed = np.linalg.inv(posed_b) @ posed_a
    inv_b = np.linalg.inv(saved_b)
    d = inv_b[:3, :3] @ np.asarray(lj.axis_dir, float)
    d = d / np.linalg.norm(d)
    if lj.type == "prismatic":
        p = inv_b[:3, :3] @ np.asarray(lj.axis_point, float) + inv_b[:3, 3]
        p_on_a = np.linalg.inv(rel_saved) @ np.append(p, 1.0)
        shift = (rel_posed @ p_on_a)[:3] - p
        along = float(shift @ d)
        return along, float(np.linalg.norm(shift - along * d))
    rot = (rel_posed @ np.linalg.inv(rel_saved))[:3, :3]
    sin = 0.5 * float(np.array([rot[2, 1] - rot[1, 2],
                                rot[0, 2] - rot[2, 0],
                                rot[1, 0] - rot[0, 1]]) @ d)
    cos = 0.5 * (float(np.trace(rot)) - 1.0)
    turn = float(np.arctan2(sin, cos))
    tilt = float(np.arccos(np.clip(float((rot @ d) @ d), -1.0, 1.0)))
    full = 2.0 * np.pi

    def miss(t):
        return max(lj.lower - t, t - lj.upper, 0.0)
    turn = min((turn + k * full for k in range(-2, 3)),
               key=lambda t: (miss(t), abs(t - turn)))
    return turn, tilt


def _axis_translation_is_free(rel, d, tol=1e-4):
    """True if the relative-twist nullspace ``rel`` (6 x k: rows wx,wy,wz,
    vx,vy,vz) can realise a PURE translation along unit ``d`` (zero rotation).

    Used to second-guess the single-edge axial-slide weld with the assembly-
    wide solve: if the two bodies can still slide freely along the concentric
    axis once EVERY mate in the assembly is accounted for, that slide is a real
    linear guide (the printer's Z gantry on its rails), not a bolt's unmodelled
    face contact -- exactly what SolidWorks lets you drag."""
    if rel.shape[1] == 0:
        return False
    d = np.asarray(d, float)
    nd = float(np.linalg.norm(d))
    if nd < 1e-9:
        return False
    target = np.concatenate([np.zeros(3), d / nd])
    Q, _ = np.linalg.qr(rel)                  # orthonormal basis of col-space
    resid = target - Q @ (Q.T @ target)
    return float(np.linalg.norm(resid)) < tol


# A pair the linearised assembly cannot move may still move: at a stationary
# pose of a closed loop (a slider-crank with its crank square to the slide, a
# four-bar with its crank along the frame) its relative motion is second
# order.  _lock_moves_beyond_first_order steps the assembly a finite amount
# along each first-order motion, puts the mates back together, and looks.
# The step: the largest turn of any part (rad), or its largest shift as a
# fraction of the mechanism's size.
_LOCK_PROBE_STEP = 0.05
# A pair that turned or shifted (same units) more than this times step**2
# moves; one that moved less than _LOCK_PROBE_STILL under every step is locked.
# In between, the probe cannot tell.
_LOCK_PROBE_MOVES = 1e-2
_LOCK_PROBE_STILL = 1e-7
# Largest mate residual (rad, or fraction of the size) of a re-solved pose,
# and the Gauss-Newton iterations allowed to reach it.
_LOCK_PROBE_RESIDUAL = 1e-10
_LOCK_PROBE_ITERS = 30
# Times a careful Gauss-Newton update is halved when it does not lower the
# residual.
# Near a pose where the mates' Jacobian loses rank, the full update can throw
# the parts far off; whether it does then hangs on the last bits of the
# least-squares solution, which differ between machines.
_LOCK_PROBE_HALVINGS = 20
# How a step is tried, in turn, until the mates are put back together: the
# fraction of _LOCK_PROBE_STEP, and whether each update must lower the
# residual.  Plain Gauss-Newton first: it may pass through a larger residual
# on its way to the mates, which a careful update would stop short of.
_LOCK_PROBE_TRIES = ((1.0, False), (1.0, True), (0.5, True), (0.25, True),
                     (0.125, True))
# More first-order motions than this and the probe is not run (cost bound).
# Welded fasteners ride their holder in the probe, so a screw spinning in its
# hole is not one of them.
_LOCK_PROBE_MAX_MODES = 48
# Work the probe may spend on its linear algebra, in rows * columns**2 of the
# matrices it factors (about 1e9 a second on one core).  A probe whose steps,
# each taking all _LOCK_PROBE_ITERS iterations, would pass it is not run; one
# that passes it anyway stops and cannot tell the pairs it has not seen move.
_LOCK_PROBE_MAX_COST = 1e11
# Random combinations of the motions stepped along besides each motion alone,
# so a pair moved only by a cross term of two motions is still seen.
_LOCK_PROBE_MIXES = 4


def _lock_probe_residual(cons, rots, trans, scale):
    """Residuals and Jacobian of the finite mate forms at the given poses.

    Parameters
    ----------
    cons : list of tuple
        ``(ia, ib, form)`` with ``form`` from :func:`_mate_constraints`
        (``("r", e, f, c0)`` for a direction pair, its saved value ``c0``).
    rots, trans : numpy.ndarray
        ``(n, 3, 3)`` rotations and ``(n, 3)`` translations of each part,
        relative to its saved pose.
    scale : float
        Length that makes translation residuals dimensionless.

    Returns
    -------
    g : numpy.ndarray
        ``(m,)`` residuals, zero at the saved pose.
    jac : numpy.ndarray
        ``(m, 6n)`` derivative of ``g`` with respect to a world twist
        ``(omega, v)`` applied to each part.
    """
    n = len(rots)
    g = np.zeros(len(cons))
    jac = np.zeros((len(cons), 6 * n))
    for i, (ia, ib, form) in enumerate(cons):
        sa, sb = slice(6 * ia, 6 * ia + 6), slice(6 * ib, 6 * ib + 6)
        if form[0] == "t":
            _, u, p = form
            ua = rots[ia] @ u
            xa = rots[ia] @ p + trans[ia]
            xb = rots[ib] @ p + trans[ib]
            g[i] = float(ua @ (xb - xa)) / scale
            jac[i, sa] = np.concatenate([np.cross(ua, xb), -ua]) / scale
            jac[i, sb] = np.concatenate([np.cross(xb, ua), ua]) / scale
        else:
            _, e, f, c0 = form
            ea = rots[ia] @ e
            fb = rots[ib] @ f
            g[i] = float(ea @ fb) - c0
            jac[i, sa] = np.concatenate([np.cross(ea, fb), np.zeros(3)])
            jac[i, sb] = np.concatenate([np.cross(fb, ea), np.zeros(3)])
    return g, jac


def _lock_probe_apply(rots, trans, step):
    """Move each part by the world twist in ``step`` (6n,), in place."""
    for i in range(len(rots)):
        w = step[6 * i:6 * i + 3]
        th = float(np.linalg.norm(w))
        rot = rotation_matrix(th, w) if th > 0.0 else np.eye(3)
        rots[i] = rot @ rots[i]
        trans[i] = rot @ trans[i] + step[6 * i + 3:6 * i + 6]


def _lock_probe_hold_welded(cons, welded):
    """The mate forms with each welded fastener riding its holder.

    A part the build welds as a fastener moves with the part it is welded
    to, so the probe need not solve for it: its mates with another part
    become mates of its holder with that part, and its mates with the holder
    hold anyway.

    Parameters
    ----------
    cons : list of tuple
        ``(ia, ib, form)`` finite mate forms (see
        :func:`_lock_moves_beyond_first_order`).
    welded : set of int
        Parts welded as fasteners on every mate pair.

    Returns
    -------
    list of tuple
        The forms between parts that are not welded fasteners.  A welded
        part is held by the first part that is not one, reached through
        mates in index order; a cluster of welded parts mated to nothing
        else is left out.
    """
    if not welded:
        return list(cons)
    near = {}
    for ia, ib, _ in cons:
        near.setdefault(ia, set()).add(ib)
        near.setdefault(ib, set()).add(ia)
    holder = {i: i for i in sorted(near) if i not in welded}
    frontier = list(holder)
    while frontier:
        nxt = []
        for i in frontier:
            for j in sorted(near[i]):
                if j not in holder:
                    holder[j] = holder[i]
                    nxt.append(j)
        frontier = nxt
    out = []
    for ia, ib, form in cons:
        ha, hb = holder.get(ia), holder.get(ib)
        if ha is None or hb is None or ha == hb:
            continue
        out.append((ha, hb, form))
    return out


# A pair whose own mates hold all six freedoms is one body.  Smallest singular
# value of its unit rows (lengths over the spread of its mate points) that
# counts as holding one: two directions a hair apart must not.
_LOCK_PROBE_HOLDS = 1e-3


def _lock_probe_rigid_bodies(cons):
    """The body each part belongs to once the pairs that the mates between
    them hold in all six freedoms are one body.

    Six independent rows leave a pair no motion of any order, so the probe
    loses nothing by solving for the body alone.  A body formed this way can
    hold a part that none of its members holds by itself.

    Parameters
    ----------
    cons : list of tuple
        ``(ia, ib, form)`` finite mate forms (see
        :func:`_lock_moves_beyond_first_order`).

    Returns
    -------
    dict
        Part index -> index of the part standing for its body, for every
        part in ``cons``.
    """
    body = {i: i for ia, ib, _ in cons for i in (ia, ib)}
    loose = {}                          # pair -> how many forms did not hold it
    while True:
        between = {}
        for ia, ib, form in cons:
            a, b = body[ia], body[ib]
            if a != b:
                between.setdefault((min(a, b), max(a, b)), []).append(form)
        joined = {}
        for (a, b), forms in sorted(between.items()):
            if len(forms) < 6 or a in joined or b in joined \
                    or loose.get((a, b)) == len(forms):
                continue
            pts = np.array([f[2] for f in forms if f[0] == "t"])
            if len(pts) < 3:
                continue                # nothing holds all three shifts
            centre = pts.mean(axis=0)
            spread = float(np.max(np.linalg.norm(pts - centre, axis=1)))
            spread = spread if spread > 1e-9 else 1.0
            rows = [np.concatenate([np.cross((f[2] - centre) / spread, f[1]),
                                    f[1]]) if f[0] == "t"
                    else np.concatenate([np.cross(f[1], f[2]), np.zeros(3)])
                    for f in forms]
            held = np.linalg.svd(np.array(rows), compute_uv=False)
            if held[-1] > _LOCK_PROBE_HOLDS:
                joined[a] = joined[b] = a
            else:
                loose[(a, b)] = len(forms)
        if not joined:
            return body
        body = {i: joined.get(b, b) for i, b in body.items()}


def _lock_moves_beyond_first_order(n, cons, pairs, welded=frozenset()):
    """Tell a pair locked by the assembly from one that only stops at the
    saved pose.

    Each pair in ``pairs`` has no relative motion in the nullspace of the
    linearised mates.  That holds both for a pair the assembly locks and for
    a pair at a stationary pose of a closed loop, which moves on both sides
    of it.  Step the parts a finite amount along each first-order motion of
    the assembly (and a few mixes of them), restore the mates by
    Gauss-Newton, and measure how far each pair moved relative to itself.

    The ``welded`` parts ride the part they are welded to
    (:func:`_lock_probe_hold_welded`): the build welds them, so their own
    motions (a screw spinning in its hole) cannot move a pair, and they add
    nothing to solve.  Parts whose own mates hold them together are solved
    as one body (:func:`_lock_probe_rigid_bodies`).  The linear algebra
    stops at :data:`_LOCK_PROBE_MAX_COST`; a factorisation that fails is
    reported.

    Parameters
    ----------
    n : int
        Number of parts; ``cons`` index them.
    cons : list of tuple
        ``(ia, ib, form)``: every finite mate form of the assembly-wide
        system (see :func:`_mate_constraints`), the form's first part ``ia``.
    pairs : dict
        ``key -> (ia, ib)`` for the pairs to judge.
    welded : set of int
        Parts the build welds as fasteners on every mate pair; none of them
        may be a part of a pair.

    Returns
    -------
    dict
        ``key -> (moves, why)``: ``moves`` is True when a step moves the
        pair, False when no step does, None when the probe cannot tell;
        ``why`` says why for None, else is empty.
    """
    cons = _lock_probe_hold_welded(cons, welded)
    body = _lock_probe_rigid_bodies(cons)
    own_pts = {key: [f[2] for a, b, f in cons if f[0] == "t"
                     and {a, b} == set(pair)] for key, pair in pairs.items()}
    cons = [(body[a], body[b], f) for a, b, f in cons if body[a] != body[b]]
    pairs = {key: (body.get(a, a), body.get(b, b))
             for key, (a, b) in pairs.items()}
    still = {key: (False, "") for key, (a, b) in pairs.items() if a == b}
    pairs = {key: pair for key, pair in pairs.items() if key not in still}
    if not pairs:
        return still
    return {**still, **_lock_probe_steps(n, cons, pairs, own_pts)}


def _lock_probe_steps(n, cons, pairs, own_pts):
    """The stepping of :func:`_lock_moves_beyond_first_order`, on bodies.

    Parameters
    ----------
    n : int
        Number of bodies ``cons`` and ``pairs`` may index.
    cons : list of tuple
        ``(ia, ib, form)`` finite mate forms between bodies.
    pairs : dict
        ``key -> (ia, ib)``, two bodies, for the pairs to judge.
    own_pts : dict
        ``key ->`` the mate points of the pair itself, where its shift is
        measured.

    Returns
    -------
    dict
        ``key -> (moves, why)`` as in :func:`_lock_moves_beyond_first_order`.
    """
    # Only the parts tied by mates to a pair matter.
    root = list(range(n))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    for ia, ib, _ in cons:
        root[find(ia)] = find(ib)
    groups = {find(ia) for ia, _ in pairs.values()} | \
        {find(ib) for _, ib in pairs.values()}
    keep = [i for i in range(n) if find(i) in groups]
    sub = {i: j for j, i in enumerate(keep)}
    m = len(keep)
    pts = [form[2] for ia, _, form in cons if form[0] == "t" and ia in sub]
    centre = np.mean(pts, axis=0) if pts else np.zeros(3)
    size = max((float(np.linalg.norm(p - centre)) for p in pts), default=0.0)
    size = size if size > 1e-9 else 1.0
    local = []
    for ia, ib, form in cons:
        if ia not in sub:
            continue
        if form[0] == "t":
            local.append((sub[ia], sub[ib], ("t", form[1], form[2] - centre)))
        else:
            local.append((sub[ia], sub[ib],
                          ("r", form[1], form[2], float(form[1] @ form[2]))))
    pair_pt = {key: np.mean(own_pts[key], axis=0) - centre if own_pts[key]
               else np.zeros(3) for key in pairs}

    # one factorisation of the mate Jacobian, in rows * columns**2
    factor_cost = float(len(local)) * (6.0 * m) ** 2
    if factor_cost > _LOCK_PROBE_MAX_COST:
        why = (f"{m} parts and {len(local)} mate rows are more than the "
               f"probe's cost bound allows to solve")
        return dict.fromkeys(pairs, (None, why))
    eye = [np.eye(3) for _ in range(m)]
    zero = [np.zeros(3) for _ in range(m)]
    _, jac0 = _lock_probe_residual(local, eye, zero, size)
    try:
        _, s, vt = np.linalg.svd(jac0, full_matrices=True)
    except np.linalg.LinAlgError as e:
        return dict.fromkeys(pairs, (None, f"the first-order motions could "
                                           f"not be found ({e})"))
    spent = factor_cost
    tol = max(s[0] * 1e-8, 1e-12) if len(s) else 1e-12
    null = vt[int((s > tol).sum()):].T
    # drop the motions of the whole group as one body
    rigid = np.zeros((6 * m, 6))
    for i in range(m):
        rigid[6 * i:6 * i + 6, :] = np.eye(6) / np.sqrt(m)
    inner = null - rigid @ (rigid.T @ null)
    if inner.size:
        u_in, s_in, _ = np.linalg.svd(inner, full_matrices=False)
        # the probe steps along each column and along mixes of them: the
        # columns must not depend on which basis the machine's SVD returned
        modes = canonical_basis(u_in[:, s_in > 1e-6])
    else:
        modes = np.zeros((6 * m, 0))
    k = modes.shape[1]
    if k == 0:
        return dict.fromkeys(pairs, (False, ""))
    if k > _LOCK_PROBE_MAX_MODES:
        why = (f"{k} first-order motions, more than the "
               f"{_LOCK_PROBE_MAX_MODES} the probe steps along")
        return dict.fromkeys(pairs, (None, why))
    dirs = [modes[:, j] for j in range(k)]
    if k > 1:
        rng = np.random.default_rng(0)
        dirs += [modes @ rng.standard_normal(k)
                 for _ in range(_LOCK_PROBE_MIXES)]
    steps = [(d, sign) for d in dirs for sign in (1.0, -1.0)]
    over_budget_why = (f"re-solving {m} parts and {len(local)} mate rows "
                       f"along {len(steps)} steps is more than the probe's "
                       f"cost bound allows")
    # give up before the first step when every step taking its full
    # iterations would pass the bound; the running count below is a backstop
    if spent + len(steps) * _LOCK_PROBE_ITERS * factor_cost \
            > _LOCK_PROBE_MAX_COST:
        return dict.fromkeys(pairs, (None, over_budget_why))
    moved = dict.fromkeys(pairs, 0.0)
    unsolved = 0
    failed = []                         # why a re-solve broke off
    over_budget = False
    for d, sign in steps:
        mag = max(max(float(np.linalg.norm(d[6 * i:6 * i + 3])),
                      float(np.linalg.norm(d[6 * i + 3:6 * i + 6])) / size)
                  for i in range(m))
        # a step the mates cannot be put back from (Gauss-Newton stalls
        # short of them where the loop is near a singular pose) is taken
        # again, smaller; what the pair moves then is scaled up as the
        # square of the step, the order of a motion the first-order
        # solve does not see
        for scale, careful in _LOCK_PROBE_TRIES:
            step = scale * sign * _LOCK_PROBE_STEP * d / mag
            rots, trans = list(eye), list(zero)
            _lock_probe_apply(rots, trans, step)
            solved = False
            g, jac = _lock_probe_residual(local, rots, trans, size)
            for _ in range(_LOCK_PROBE_ITERS):
                if float(np.max(np.abs(g))) < _LOCK_PROBE_RESIDUAL:
                    solved = True
                    break
                if spent + factor_cost > _LOCK_PROBE_MAX_COST:
                    over_budget = True
                    break
                spent += factor_cost
                try:
                    dx = np.linalg.lstsq(jac, -g, rcond=None)[0]
                except np.linalg.LinAlgError as e:
                    failed.append(str(e))
                    break
                if not careful:
                    _lock_probe_apply(rots, trans, dx)
                    g, jac = _lock_probe_residual(local, rots, trans, size)
                    continue
                # take the update, or the largest half of it that lowers
                # the residual; none does only where Gauss-Newton stalls
                before = float(g @ g)
                for _half in range(_LOCK_PROBE_HALVINGS + 1):
                    r2, t2 = list(rots), list(trans)
                    _lock_probe_apply(r2, t2, dx)
                    g2, jac2 = _lock_probe_residual(local, r2, t2, size)
                    if float(g2 @ g2) < before:
                        break
                    dx = 0.5 * dx
                else:
                    break
                rots, trans, g, jac = r2, t2, g2, jac2
            if solved or over_budget or failed:
                break
        if over_budget:
            break
        if not solved:
            unsolved += 1
            continue
        for key, (ia, ib) in pairs.items():
            ja, jb = sub[ia], sub[ib]
            rel = rots[ja].T @ rots[jb]
            turn = 0.5 * float(np.linalg.norm(
                [rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0],
                 rel[1, 0] - rel[0, 1]]))
            if float(np.trace(rel)) < 1.0:       # past a quarter turn
                turn = 1.0
            p = pair_pt[key]
            shift = float(np.linalg.norm(
                (rots[jb] @ p + trans[jb]) - (rots[ja] @ p + trans[ja])))
            moved[key] = max(moved[key], turn / scale ** 2,
                             shift / size / scale ** 2)
    out = {}
    moves_at = _LOCK_PROBE_MOVES * _LOCK_PROBE_STEP ** 2
    for key in pairs:
        if moved[key] > moves_at:
            out[key] = (True, "")
        elif over_budget:
            out[key] = (None, over_budget_why)
        elif failed:
            out[key] = (None, f"the least-squares re-solve failed in "
                              f"{len(failed)} of {len(steps)} steps "
                              f"({failed[0]})")
        elif unsolved:
            out[key] = (None, f"the mates could not be put back together "
                              f"after {unsolved} of {len(steps)} steps")
        elif moved[key] < _LOCK_PROBE_STILL:
            out[key] = (False, "")
        else:
            out[key] = (None, f"a step of {_LOCK_PROBE_STEP:g} moved the pair "
                              f"by {moved[key]:.2e}, too little to call it "
                              f"free and too much to call it locked")
    return out


# Two hinge axes are one line when their directions agree to this (1 - |cos|)
# and each point lies this close (m) to the other line.
_SPIN_AXIS_DIR_TOL = 1e-6
_SPIN_AXIS_OFFSET_TOL = 1e-4


def _weld_idle_spinners(edge, adjacency, idx, A, N, cons, row_keys, welded,
                        rigid, fasteners=frozenset()):
    """Fix the hinges of a part that only spins between parts held together.

    A round standoff meets the frame and the plate by a pin-like pair each,
    so both of its edges are pairwise hinges about its own axis.  When the
    assembly holds the frame and the plate together (several standoffs at
    separate axes), the standoff's spin moves nothing else, yet the tree can
    reach the plate only through those hinges and hangs it behind a joint
    that cannot turn.  A part qualifies when

    - every edge it has, but those to welded fasteners, is a hinge
      (revolute or continuous), and all of them turn about one line;
    - it joins at least two parts, and no motion moves any of them relative
      to another -- in the whole assembly to first order, and with only the
      mates that hold them on its axis (the movable edges that are neither
      a spinner's nor a hinge parallel to it left out) both to first order
      and under the finite probe of :func:`_lock_moves_beyond_first_order`;
    - those parts are not already joined by edges that are not movable, so
      its hinges are the only way the tree can reach one from the other.

    A wheel on an axle bolted to the frame is joined to both, but the axle
    and the frame are bolted together, so it keeps its hinge; a hinge pin
    joins two leaves that turn relative to each other, so it does too; and
    so does an actuator between a frame and a link held still only by a
    loop through hinges about another axis.

    Parameters
    ----------
    edge : dict
        ``frozenset((a, b)) -> (joint_type, axis, note)``; updated in place.
    adjacency : dict
        ``frozenset((a, b)) -> mate record``.
    idx : dict
        Part name -> its index in ``N`` and ``cons``.
    A : numpy.ndarray
        ``(m, 6n)`` linearised mate rows of the assembly.
    N : numpy.ndarray
        ``(6n, k)`` first-order motions of the assembly.
    cons : list of tuple
        The finite mate forms of the rows of ``A`` (see
        :func:`_lock_moves_beyond_first_order`).
    row_keys : list of frozenset
        The edge each row of ``A`` comes from.
    welded : set of int
        Parts the build welds as fasteners on every pair.
    rigid : set of frozenset
        Edges the global solve holds rigid; the fixed hinges are added.
    fasteners : set of str
        The same parts as ``welded``, by name: one may share the number of
        the part it is welded to, or be outside this system.

    Returns
    -------
    int
        The number of parts whose hinges were fixed.
    """
    if len(set(idx.values())) < 3:
        return 0                         # nothing to spin between
    near = {}
    for key in edge:
        a, b = tuple(key)
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    # parts joined by edges that are not movable
    root = {n: n for n in near}

    def find(n):
        while root[n] != n:
            root[n] = root[root[n]]
            n = root[n]
        return n
    for key, (jt, _ax, _note) in edge.items():
        if jt not in _MOVABLE_TYPES:
            a, b = tuple(key)
            root[find(a)] = find(b)

    def motion(n):
        return N[6 * idx[n]:6 * idx[n] + 6, :]

    spinners = {}                     # part -> the parts it joins
    pairs = {}                        # (part, i, j) -> pair of part indices
    for x in sorted(idx):
        if idx[x] in welded or x in fasteners:
            continue
        held, line = [], None
        for y in near.get(x, ()):
            key = frozenset((x, y))
            jt, ax, _note = edge[key]
            if jt == "fixed" and y in fasteners:
                continue
            if y not in idx:
                break                    # it joins another system as well
            if jt == "fixed" and idx[y] in welded:
                continue
            rec = adjacency.get(key, {})
            if jt not in ("revolute", "continuous") or ax is None \
                    or rec.get("limit_joint") or rec.get("reference_axis"):
                break
            p = np.asarray(ax[0], float)
            d = np.asarray(ax[1], float)
            d = d / np.linalg.norm(d)
            if line is None:
                line = (p, d)
            elif abs(float(d @ line[1])) < 1.0 - _SPIN_AXIS_DIR_TOL \
                    or np.linalg.norm(np.cross(p - line[0], line[1])) \
                    > _SPIN_AXIS_OFFSET_TOL:
                break
            held.append(y)
        else:
            if len(held) < 2 or len({find(y) for y in held}) < 2:
                continue
            if any(np.linalg.norm(motion(u) - motion(v)) >= 1e-6
                   for i, u in enumerate(held) for v in held[i + 1:]):
                continue
            spinners[x] = held
            for i, u in enumerate(held):
                for v in held[i + 1:]:
                    pairs[(x, u, v)] = (idx[u], idx[v])
    if not spinners:
        return 0
    # Lock the parts a spinner joins only by what holds them on its axis.  A
    # loop through hinges about another axis (a leg closed by a pose mate
    # from the foot to the frame) freezes them in the full system, yet it is
    # a mechanism, not a mount: re-solve without the movable edges that are
    # neither a spinner's nor turn about an axis parallel to the spinner's.
    spin_edges = {frozenset((x, y)) for x, held in spinners.items()
                  for y in held}
    groups = []                       # (axis direction, spinners on it)
    for x in spinners:
        d = np.asarray(edge[frozenset((x, spinners[x][0]))][1][1], float)
        d = d / np.linalg.norm(d)
        for gd, members in groups:
            if abs(float(d @ gd)) >= 1.0 - _SPIN_AXIS_DIR_TOL:
                members.append(x)
                break
        else:
            groups.append((d, [x]))
    locked = set()
    for d, members in groups:
        keep = []
        for i, key in enumerate(row_keys):
            jt, ax, _note = edge.get(key, ("fixed", None, None))
            if jt in _MOVABLE_TYPES and key not in spin_edges:
                if jt == "prismatic" or ax is None:
                    continue
                e = np.asarray(ax[1], float)
                if abs(float(d @ e)) < \
                        (1.0 - _SPIN_AXIS_DIR_TOL) * np.linalg.norm(e):
                    continue
            keep.append(i)
        if not keep:
            continue
        _, s, vt = _svd_rows(A[keep])
        tol = max(s[0] * 1e-8, 1e-12) if len(s) else 1e-12
        n_red = vt[int((s > tol).sum()):].T
        sub = {k: v for k, v in pairs.items() if k[0] in members
               and np.linalg.norm(n_red[6 * v[0]:6 * v[0] + 6, :]
                                  - n_red[6 * v[1]:6 * v[1] + 6, :]) < 1e-6}
        if not sub:
            continue
        judged = {i for pair in sub.values() for i in pair}
        verdict = _lock_moves_beyond_first_order(
            len(idx), [cons[i] for i in keep], sub, set(welded) - judged)
        locked |= {k for k, (moves, _why) in verdict.items()
                   if moves is False}
    count = 0
    for x, held in spinners.items():
        if any(k not in locked for k in pairs if k[0] == x):
            continue
        for y in held:
            key = frozenset((x, y))
            _jt, _ax, note = edge[key]
            edge[key] = ("fixed", None,
                         (note or "geo:") + "; only spins about its own axis "
                         "between parts the assembly holds together -> fixed")
            rigid.add(key)
        count += 1
    return count


# Mate entities that carry an axis line: a line, a circle, a cylinder.
_AXIS_ENTITY_TYPES = (_ET_LINE, _ET_CIRCLE, _ET_CYL)

# A pair's relative motion in the global solve counts a direction as one of
# its own when the singular value along it passes this; the same cut the lock
# probe takes its modes at.
_RELATIVE_MOTION_TOL = 1e-6


def _relative_motion_span(rel):
    """Orthonormal basis of the relative twists a pair can make.

    Parameters
    ----------
    rel : numpy.ndarray
        ``(6, k)`` relative twist of the pair (rows wx, wy, wz, vx, vy, vz)
        in each of the assembly's first-order motions.

    Returns
    -------
    numpy.ndarray
        ``(6, r)`` orthonormal basis of the span of ``rel``'s columns, ``r``
        its rank; :func:`canonical_basis`, so it does not depend on which
        basis the machine's SVD returned.
    """
    if rel.shape[1] == 0:
        return np.zeros((6, 0))
    u, s, _ = np.linalg.svd(rel, full_matrices=False)
    return canonical_basis(u[:, s > _RELATIVE_MOTION_TOL])


def _twist_in_span(basis, xi):
    """True when the relative twist ``xi`` is one of the motions of ``basis``.

    Parameters
    ----------
    basis : numpy.ndarray
        ``(6, r)`` orthonormal basis (see :func:`_relative_motion_span`).
    xi : numpy.ndarray
        ``(6,)`` twist (rows wx, wy, wz, vx, vy, vz).

    Returns
    -------
    bool
        True when ``xi`` lies in the span, to the tolerance the pairwise
        classifier uses for a free axis.
    """
    r = xi - basis @ (basis.T @ xi)
    return float(np.linalg.norm(r)) < 1e-6 * float(np.linalg.norm(xi))


def _round_axis_mates(geo):
    """True when every concentric mate of ``geo`` pairs two round axes.

    A concentric mate between spheres (or points) pins a centre, not a line:
    the direction it is read with is a placeholder, and the turn and slide
    "along" it are not motions of the mate.

    Parameters
    ----------
    geo : _Geometry
        The twist analysis of one pair's mates.

    Returns
    -------
    bool
        True when the pair has a concentric mate and every entity of every
        one is a line, a circle or a cylinder.
    """
    conc = [m for m in geo.recs if m.get("type") in ("CONCENTRIC", "HINGE")]
    return bool(conc) and all(
        m.get("etypes") and all(et in _AXIS_ENTITY_TYPES for et in m["etypes"])
        for m in conc)


def _slide_turn_blocked_hinges(edge, adjacency, idx, A, N, cons, row_keys,
                               held_out, welded, rigid):
    """Settle a hinge the assembly does not let turn by whether it slides.

    A pair held only by a concentric mate is a hinge to the pairwise
    classifier: alone it can turn about the axis and slide along it.  The
    rest of the assembly may take the turn away (a carriage on two parallel
    round rods, each bore concentric to its rod, cannot turn about one rod
    without leaving the other).  Then the slide decides:

    - the slide is free with every mate of the assembly counted, the ones
      the global solve leaves out included (``held_out``): the slide is the
      joint -> prismatic;
    - those left-out mates hold the slide (two plates screwed together: each
      screw hole concentric to the other, the faces in contact by a mate
      the solve leaves out as a resting contact), and no finite step of the
      assembly moves the pair: nothing moves it -> fixed.

    The solve leaves those mates out so that they cannot lock a joint that
    turns; here the turn is gone without them, so they only judge the slide.
    An edge whose turn the assembly allows stays a hinge, whether or not it
    can slide too; so does one that can do neither but still moves some
    other way.

    Only an edge whose own mates say both motions are there is judged: its
    mates are all modelled (no unmodelled or coupling mate that could hold
    the slide), they are in the global system, every concentric mate pairs
    two round axes, and on their own they leave both the turn about and the
    slide along the hinge axis.

    Parameters
    ----------
    edge : dict
        ``frozenset((a, b)) -> (joint_type, axis, note)``; updated in place.
    adjacency : dict
        ``frozenset((a, b)) -> mate record``.
    idx : dict
        Part name -> its index in ``N``.
    A : numpy.ndarray
        ``(m, 6n)`` linearised mate rows of the global system.
    N : numpy.ndarray
        ``(6n, k)`` first-order motions of the assembly.
    cons : list of tuple
        The finite mate forms of the rows of ``A`` (see
        :func:`_lock_moves_beyond_first_order`).
    row_keys : list of frozenset
        The edge each row of the global system comes from.
    held_out : list of tuple
        ``(row, finite form)`` of every mate of the edges the global system
        leaves out (see :func:`_demote_globally_locked`); ``cons``' part
        indices.
    welded : set of int
        Parts the build welds as fasteners on every pair.
    rigid : set of frozenset
        Edges the global solve holds rigid; the fixed hinges are added.

    Returns
    -------
    tuple of int
        The number of hinges made prismatic, and the number fixed.
    """
    in_system = set(row_keys)
    slides = {}                     # key -> (p, d, slide twist, note)
    for key in sorted(edge, key=lambda k: tuple(sorted(k))):
        jt, ax, note = edge[key]
        if jt not in ("revolute", "continuous") or ax is None:
            continue
        if key not in in_system:
            continue                # the global solve never saw its mates
        rec = adjacency.get(key, {})
        if rec.get("limit_joint") or rec.get("reference_axis"):
            continue                # authoritative: the author said hinge
        geo = mate_relation(rec).geometry
        if geo is None or geo.flags or not _round_axis_mates(geo):
            continue
        a, b = tuple(key)
        if a not in idx or b not in idx:
            continue
        p = np.asarray(ax[0], float)
        d = np.asarray(ax[1], float)
        d = d / np.linalg.norm(d)
        turn = np.concatenate([d, -np.cross(d, p)])
        slide = np.concatenate([np.zeros(3), d])
        if not (_twist_in_span(geo.basis, turn)
                and _twist_in_span(geo.basis, slide)):
            continue                # its own mates do not leave both
        rel = N[6 * idx[b]:6 * idx[b] + 6, :] - N[6 * idx[a]:6 * idx[a] + 6, :]
        basis = _relative_motion_span(rel)
        if _twist_in_span(basis, turn) or not _twist_in_span(basis, slide):
            continue
        slides[key] = (p, d, slide, note)
    if not slides:
        return 0, 0
    # the same motions with the left-out mates counted
    if held_out:
        _, s, vt = _svd_rows(np.vstack([A] + [r for r, _ in held_out]))
        tol = max(s[0] * 1e-8, 1e-12)
        n_all = vt[int((s > tol).sum()):].T
    else:
        n_all = N
    held = {}
    n_slide = 0
    for key, (p, d, slide, note) in slides.items():
        a, b = tuple(key)
        rel = n_all[6 * idx[b]:6 * idx[b] + 6, :] \
            - n_all[6 * idx[a]:6 * idx[a] + 6, :]
        if _twist_in_span(_relative_motion_span(rel), slide):
            edge[key] = ("prismatic", (p, d),
                         (note or "geo:") + "; the assembly blocks the turn "
                         "about the axis and leaves the slide along it "
                         "-> prismatic")
            n_slide += 1
        elif np.linalg.norm(rel) < 1e-6:
            held[key] = (idx[a], idx[b])
    # a pair with no first-order motion may still move a finite step (a
    # closed loop at a stationary pose): only one no step moves is fixed
    verdict = {}
    if held:
        judged = {i for pair in held.values() for i in pair}
        verdict = _lock_moves_beyond_first_order(
            len(idx), list(cons) + [c for _, c in held_out], held,
            set(welded) - judged)
    n_fixed = 0
    for key in sorted(held, key=lambda k: tuple(sorted(k))):
        moves, why = verdict[key]
        if moves:
            continue
        if moves is None:
            print(f"      global solve: cannot tell whether "
                  f"{' -- '.join(sorted(key))} is locked or only stops at "
                  f"the saved pose ({why}); treating it as locked")
        edge[key] = ("fixed", None,
                     (slides[key][3] or "geo:") + "; the assembly blocks "
                     "the turn about the axis, and the mates the global "
                     "solve leaves out hold the slide along it -> fixed")
        rigid.add(key)
        n_fixed += 1
    return n_slide, n_fixed


# The global solve factors a matrix of six columns a body: the most bodies it
# takes on, to keep builds bounded.
_GLOBAL_SOLVE_MAX_BODIES = 400


def _svd_rows(A):
    """Singular values and ALL right singular vectors of ``A``.

    Parameters
    ----------
    A : numpy.ndarray
        ``(m, n)`` matrix.

    Returns
    -------
    tuple
        As :func:`numpy.linalg.svd`, ``vt`` always ``(n, n)``.  A matrix with
        more rows than columns is not given its ``(m, m)`` left vectors,
        which nothing reads and which a large assembly cannot hold.
    """
    if not len(A):
        return None, np.zeros(0), np.eye(A.shape[1])
    return np.linalg.svd(A, full_matrices=A.shape[0] < A.shape[1])


def _global_solve_bodies(idx, forms):
    """Number the parts of a large assembly by the body they belong to.

    Parts whose own mates hold them together cannot move against each other,
    so the global solve loses no motion by giving them one set of columns.  A
    screw is not one with the part it is welded to: it may spin in its hole,
    and the solve must see that it holds no turn.

    Parameters
    ----------
    idx : dict
        Part name -> its own number.
    forms : dict
        Edge -> ``(row, finite form)`` of each mate in the global system.

    Returns
    -------
    dict
        Part name -> the number of its body.
    """
    cons = []
    for key, own in forms.items():
        a, b = tuple(key)
        cons += [(idx[a], idx[b], form) for _, form in own]
    body = _lock_probe_rigid_bodies(cons)
    return {n: body.get(i, i) for n, i in idx.items()}


def _blocks(pairs):
    """Split a graph where a single node holds two sides together.

    Parameters
    ----------
    pairs : iterable of tuple
        ``(a, b)`` edges between sortable nodes, ``a != b``.

    Returns
    -------
    list of list
        The nodes of each biconnected component, sorted; two components share
        at most one node, and the ends of every edge share one component.
    """
    near = {}
    for a, b in pairs:
        near.setdefault(a, set()).add(b)
        near.setdefault(b, set()).add(a)
    order, low, out = {}, {}, []
    for start in sorted(near):
        if start in order:
            continue
        order[start] = low[start] = len(order)
        path, passed = [(start, None, iter(sorted(near[start])))], [start]
        while path:
            node, parent, rest = path[-1]
            for nb in rest:
                if nb == parent:
                    continue
                if nb in order:
                    low[node] = min(low[node], order[nb])
                    continue
                order[nb] = low[nb] = len(order)
                passed.append(nb)
                path.append((nb, node, iter(sorted(near[nb]))))
                break
            else:
                path.pop()
                if parent is None:
                    continue
                low[parent] = min(low[parent], low[node])
                if low[node] >= order[parent]:
                    cut = passed.index(node)
                    out.append(sorted([parent, *passed[cut:]]))
                    del passed[cut:]
    return out


def _globally_locked(note):
    """The joint of a pair that moves by its own mates but not in the assembly."""
    return ("fixed", None,
            (note or "geo:") + "; globally locked (pairwise "
            "free, but no assembly-wide motion moves this "
            "pair -- matches the SolidWorks drag solve)")


def _global_solve_systems(body, adjacency, edge):
    """Cut a large assembly into systems that can be solved one by one.

    Two sides that meet in a single body put no condition on each other, so
    the motions of each side are those it has alone.

    Parameters
    ----------
    body : dict
        Part name -> the number of its body.
    adjacency : dict
        ``frozenset((a, b)) -> mate record``.
    edge : dict
        ``frozenset((a, b)) -> (joint_type, axis, note)``.

    Returns
    -------
    tuple of list
        ``(part name -> number, edges)`` of the systems to solve, and
        ``(number of parts, number of bodies, edges)`` of those with too many
        bodies.
    """
    between = {}
    for key in edge:
        a, b = (body[n] for n in key)
        rec = adjacency.get(key, {})
        if a != b and not (rec.get("limit_joint") or rec.get("reference_axis")):
            between.setdefault((min(a, b), max(a, b)), []).append(key)
    members = {}
    for n in sorted(body):
        members.setdefault(body[n], []).append(n)
    inside = {}                              # body -> the systems it is in
    blocks = _blocks(between)
    for i, block in enumerate(blocks):
        for b in block:
            inside.setdefault(b, set()).add(i)
    keys_of = [[] for _ in blocks]
    for (a, b), keys in between.items():
        keys_of[min(inside[a] & inside[b])].extend(keys)
    systems, skipped = [], []
    for block, keys in zip(blocks, keys_of):
        part = {n: i for i, b in enumerate(block) for n in members[b]}
        if len(block) > _GLOBAL_SOLVE_MAX_BODIES:
            skipped.append((len(part), len(block), keys))
        else:
            systems.append((part, keys))
    return systems, skipped


def _solve_globally(idx, keys, forms, out_forms, welded, adjacency, edge,
                    rigid, count):
    """Judge the edges of one system by the motions it has as a whole.

    Parameters
    ----------
    idx : dict
        Part name -> the number of its body in this system.
    keys : list of frozenset
        The edges to judge.
    forms, out_forms : dict
        Edge -> ``(row, finite form)`` of each of its mates: the mates of the
        assembly, and those left out of the solve.
    welded : set of str
        Parts the build welds as fasteners on every pair.
    adjacency : dict
        ``frozenset((a, b)) -> mate record``.
    edge : dict
        ``frozenset((a, b)) -> (joint_type, axis, note)``; updated in place.
    rigid : set of frozenset
        The edges that cannot move; added to.
    count : dict
        How many edges each rule changed; added to.
    """
    n_body = len(set(idx.values()))
    fasteners = welded
    loose = {idx[n] for n in idx if n not in welded}
    welded = {n for n in welded if n in idx and idx[n] not in loose}

    def system(group):
        """The rows of the whole system, and their finite forms."""
        for key in keys:
            a, b = tuple(key)
            for r6, form in group.get(key, ()):
                row = np.zeros(6 * n_body)
                row[6 * idx[a]:6 * idx[a] + 6] = -r6
                row[6 * idx[b]:6 * idx[b] + 6] = r6
                yield key, row, (idx[a], idx[b], form)
    solved = list(system(forms))
    held_out = [(row, con) for _, row, con in system(out_forms)]
    row_keys = [key for key, _, _ in solved]
    cons = [con for _, _, con in solved]     # finite forms of the rows
    A = np.asarray([row for _, row, _ in solved]).reshape(-1, 6 * n_body)
    _, s, vt = _svd_rows(A)
    tol = max(s[0] * 1e-8, 1e-12) if len(s) else 1e-12
    rank = int((s > tol).sum())
    N = vt[rank:].T                          # (6n) x k, includes 6 rigid modes
    candidates = {}
    for key in keys:
        a, b = tuple(key)
        arec = adjacency.get(key, {})
        if arec.get("limit_joint") or arec.get("reference_axis"):
            continue                # authoritative: a limit mate or an
                                    # author-drawn reference axis
        rel = N[6 * idx[b]:6 * idx[b] + 6, :] - N[6 * idx[a]:6 * idx[a] + 6, :]
        if np.linalg.norm(rel) < 1e-6:
            if edge[key][0] in _MOVABLE_TYPES:
                candidates[key] = (idx[a], idx[b])
            else:
                rigid.add(key)
    # The nullspace above is first order: a pair at a stationary pose of a
    # closed loop has no first-order motion either, yet moves on both sides
    # of it.  Only a pair that a finite step of the assembly leaves still is
    # locked.
    judged = {i for pair in candidates.values() for i in pair}
    welded_idx = {idx[n] for n in welded if n in idx} - judged
    verdict = _lock_moves_beyond_first_order(
        n_body, cons, candidates, welded_idx) if candidates else {}
    for key in candidates:
        moves, why = verdict[key]
        if moves:
            count["stationary"] += 1
            continue
        if moves is None:
            print(f"      global solve: cannot tell whether "
                  f"{' -- '.join(sorted(key))} is locked or only stops at "
                  f"the saved pose ({why}); treating it as locked")
        rigid.add(key)
        edge[key] = _globally_locked(edge[key][2])
        count["demoted"] += 1
    spun = _weld_idle_spinners(edge, adjacency, idx, A, N, cons, row_keys,
                               {idx[n] for n in welded if n in idx}, rigid,
                               fasteners)
    count["spun"] += spun
    slides, stilled = _slide_turn_blocked_hinges(
        edge, adjacency, idx, A, N, cons, row_keys, held_out,
        {idx[n] for n in welded if n in idx}, rigid)
    count["slides"] += slides
    count["stilled"] += stilled
    # The reverse of demotion: classify_edge_geo welds a lone concentric-axis
    # slide to fixed because, edge-on-its-own, it cannot tell a linear guide
    # from a bolt's unmodelled face contact.  The assembly-wide solve CAN -- if
    # the pair still slides freely along that axis with EVERY mate accounted
    # for, it is a real prismatic (the Z gantry rides its rails), so promote it
    # back.  Tagged fasteners never reach here (their edge is already "fastener
    # welded fixed", a different note), so this won't resurrect the bolt forest.
    for key in keys:
        jt, _ax, note = edge[key]
        if jt != "fixed" or not note or "only axial slide" not in note:
            continue
        if key in rigid:
            continue                          # global solve says it's locked
        a, b = tuple(key)
        if a not in idx or b not in idx:
            continue
        cax = mate_relation(adjacency.get(key, {})).concentric_axis
        if cax is None:
            continue
        rel = N[6 * idx[b]:6 * idx[b] + 6, :] - N[6 * idx[a]:6 * idx[a] + 6, :]
        if not _axis_translation_is_free(rel, cax[1]):
            continue
        edge[key] = ("prismatic", cax,
                     "geo: concentric slide the global solve proves FREE "
                     "(linear guide, not a fastener) -> prismatic")
        count["promoted"] += 1


def _demote_globally_locked(comps, adjacency, edge):
    """Replicate SolidWorks' GLOBAL drag solve.

    Pairwise mates can leave a rotation free while other paths through the
    assembly lock it (a cover hinge-mated to its twin but ALSO pinned to the
    frame on a different axis can rotate about neither).  Build the whole-
    assembly constraint system -- 6-DOF twist per component, every mate of
    every edge contributing rows on the RELATIVE twist of its pair -- and
    keep a movable edge only if the system's nullspace contains a motion in
    which that pair actually moves relative to each other."""
    names = sorted({n for key in edge for n in key})
    if not names:
        return
    idx = {n: i for i, n in enumerate(names)}
    path_of = {c.name: c.part_path for c in comps}
    # parts the build welds as fasteners on every pair they are mated in:
    # their own motions (a screw spinning in its hole) cannot move a pair
    mated, held = set(), set()
    for key, rec in adjacency.items():
        mated |= key
        if not mate_relation(rec).welded_fastener:
            held |= key
    welded = mated - held
    forms = {}                    # edge -> (its row of 6, finite form)
    # the same of the edges left out below as clocking mates or
    # resting contacts: SolidWorks counts them, so they still judge a slide
    # the rest of the assembly leaves a hinge (_slide_turn_blocked_hinges)
    out_forms = {}
    for key, rec in adjacency.items():
        a, b = tuple(key)
        if a not in idx or b not in idx:
            continue
        # a SolidWorks limit mate IS a slider/hinge -- its DISTANCE/ANGLE mate
        # rows would (over-)constrain the global system and falsely lock the
        # mechanism, so keep them out (and never demote it, below).  An edge
        # the designer drew a reference axis across is the same kind of
        # statement, made by hand: the mates there are known to be incomplete.
        if rec.get("limit_joint") or rec.get("reference_axis"):
            continue
        # CLOCKING mates encode a display pose, not structure, yet they
        # really do freeze the mechanism in SolidWorks.  Two shapes:
        #  - pure-alignment between two instances of the SAME part (wheel
        #    faces kept parallel) without any concentric;
        #  - orientation-only edges (PARALLEL/ANGLE and nothing else) --
        #    they carry no position at all, only a chosen pose (a hinge
        #    arm held parallel to the cover).
        # Keep both out of the global system so they cannot lock joints.
        types = set(rec.get("types") or [])
        left_out = False
        if path_of.get(a) and path_of.get(a) == path_of.get(b) \
                and "CONCENTRIC" not in types:
            left_out = True
        if types and types <= {"PARALLEL", "ANGLE"}:
            left_out = True
        # pure plane-on-plane edges (COINCIDENT and nothing else) BETWEEN
        # different sub-assembly instances are resting contacts, not
        # structure; through a loop they freeze real hinges (vial gripper:
        # the stopper ring resting on linkB welded the A<->B hinge).
        # WITHIN one instance a plane stack is deliberate construction
        # (mechanum's battery box spacers) and must keep its rows.
        if types and types <= {"COINCIDENT"}:
            inst_a = a.rsplit("/", 1)[0] if "/" in a else None
            inst_b = b.rsplit("/", 1)[0] if "/" in b else None
            if inst_a != inst_b:
                left_out = True
        try:
            recs = _dedup_geo(rec.get("mates") or [])
        except Exception:
            continue
        axes, flags = [], set()
        for m in recs:
            for r6, form in _mate_constraints(m, axes, flags):
                (out_forms if left_out else forms).setdefault(
                    key, []).append((r6, form))
    if not forms:
        return
    # (part -> number, edges to judge) of each system solved by itself
    systems = [(idx, list(edge))]
    rigid = set()
    demoted = 0
    if len(names) > _GLOBAL_SOLVE_MAX_BODIES:
        body = _global_solve_bodies(idx, forms)
        for key in edge:
            a, b = tuple(key)
            arec = adjacency.get(key, {})
            if body[a] != body[b] or arec.get("limit_joint") \
                    or arec.get("reference_axis"):
                continue
            rigid.add(key)
            if edge[key][0] in _MOVABLE_TYPES:
                edge[key] = _globally_locked(edge[key][2])
                demoted += 1
        systems, skipped = _global_solve_systems(body, adjacency, edge)
        for parts, n_body, keys in skipped:
            # nothing is proven here: what the pair's own mates say stands
            rigid.update(k for k in keys if edge[k][0] not in _MOVABLE_TYPES
                         and not _edge_is_weak(
                             edge[k], adjacency.get(k, {}).get("types")))
            print(f"      WARNING: global solve skipped for {parts} parts: "
                  f"they make {n_body} bodies in one loop, more than the "
                  f"{_GLOBAL_SOLVE_MAX_BODIES} it solves; a joint the rest "
                  f"of the assembly locks may stay movable")
    count = {"demoted": demoted, "stationary": 0, "spun": 0, "slides": 0,
             "stilled": 0, "promoted": 0}
    for part, keys in systems:
        _solve_globally(part, keys, forms, out_forms, welded, adjacency, edge,
                        rigid, count)
    if count["spun"]:
        print(f"      global solve: {count['spun']} part(s) only spin about "
              f"their own axis between parts the assembly holds together "
              f"-> fixed")
    if count["slides"]:
        print(f"      global solve: {count['slides']} hinge(s) cannot turn in "
              f"the assembly, only slide along their axis -> prismatic")
    if count["stilled"]:
        print(f"      global solve: {count['stilled']} hinge(s) can neither "
              f"turn nor slide once the mates the solve leaves out are "
              f"counted -> fixed")
    if count["demoted"]:
        print(f"      global solve: {count['demoted']} pairwise-movable "
              f"edge(s) are locked by the rest of the assembly")
    if count["stationary"]:
        print(f"      global solve: {count['stationary']} pairwise-movable "
              f"edge(s) only stop at the saved pose and move on either side "
              f"of it -> kept movable")
    promoted = count["promoted"]
    if promoted:
        print(f"      global solve: {promoted} concentric slide(s) are FREE in "
              f"the assembly -> prismatic (linear guide, not a fastener)")
        # Two PARALLEL promoted slides off a common frame part, whose moving
        # ends are directly tied, are one carriage on twin rails (the gantry's
        # two rail holders): only ONE is the real DOF.  Weld the tie between
        # them rigid so the spanning tree keeps the carriage in one group and
        # drops the second rail as a loop closure -- otherwise the second
        # holder is a phantom slider that floats off when the gantry moves.
        prom = [k for k in edge if "linear guide" in (edge[k][2] or "")]
        welded = 0
        for i in range(len(prom)):
            for j in range(i + 1, len(prom)):
                k1, k2 = prom[i], prom[j]
                common = k1 & k2
                if len(common) != 1:
                    continue
                frame = next(iter(common))
                c1 = next(iter(k1 - {frame}))
                c2 = next(iter(k2 - {frame}))
                d1 = np.asarray(edge[k1][1][1], float)
                d2 = np.asarray(edge[k2][1][1], float)
                if abs(float(d1 @ d2)) < 0.999:
                    continue                  # not the same rail direction
                tie = frozenset((c1, c2))
                if tie in edge and edge[tie][0] == "fixed" and tie not in rigid:
                    rigid.add(tie)
                    welded += 1
        if welded:
            print(f"      global solve: {welded} twin-rail tie(s) welded "
                  f"rigid (one carriage, one slide DOF)")
    return rigid


def _demote_coaxial_duplicates(edge, adjacency):
    """Within ONE expanded sub-assembly instance, several mate pairs can ride
    the same physical axis (output bearing + far-side flange of a servo).
    Only one of them is the joint; the rest are support bearings -- left
    movable they add phantom DOF and half the unit (servo body included)
    spins.  Keep the largest-radius edge per axis line, fix the others.

    Returns {key: (the joint type, the axis) it had} for the edges it
    fixed."""
    demoted = {}

    def prefix(name):
        return name.rsplit("/", 1)[0] if "/" in name else None

    def radius_of(key):
        radii = [r for m in adjacency.get(key, {}).get("mates", [])
                 if m.get("type") == "CONCENTRIC"
                 for r in (m.get("radii") or []) if r]
        return max(radii) if radii else 0.0

    groups = {}
    for key, (jt, ax, _note) in edge.items():
        if jt not in _MOVABLE_TYPES or ax is None:
            continue
        prefs = {prefix(n) for n in key}
        if len(prefs) != 1 or None in prefs:
            continue                      # only inside one expanded instance
        groups.setdefault(next(iter(prefs)), []).append(key)

    for _pref, keys in groups.items():
        keys.sort(key=lambda k: (-radius_of(k), sorted(k)))
        kept = []
        for key in keys:
            jt, ax, note = edge[key]
            p = np.asarray(ax[0], float)
            d = np.asarray(ax[1], float)
            dup = any(abs(float(d @ kd)) > 1.0 - 1e-6
                      and np.linalg.norm(np.cross(p - kp, kd)) < 1e-4
                      for kp, kd in kept)
            if dup:
                edge[key] = ("fixed", None,
                             (note or "geo:") + "; coaxial support bearing "
                             "of an existing joint -> fixed")
                demoted[key] = (jt, ax)
            else:
                kept.append((p, d))
    return demoted


# Mirror twins whose reflected axes pass farther apart than this (m) turn
# about different lines of the part.
_MIRROR_LINE_TOL = 1e-4


def _shared_instances(a, b):
    """How many enclosing sub-assembly instances the component names ``a``
    and ``b`` (``inst-1/inner-2/part-1``) have in common."""
    pa, pb = a.split("/")[:-1], b.split("/")[:-1]
    n = 0
    for x, y in zip(pa, pb):
        if x != y:
            break
        n += 1
    return n


def _mirror_axis_fallback(comps, edge_info, inherit_type=False):
    """Give a mate-less child the joint of its mated twin.

    A SolidWorks mirror-feature copy or pattern copy carries no mates, so its
    edge reaches here with no axis (and, in the auto tree, no joint type).  But
    the SAME part is a real joint on the original side: the axis is a feature of
    that part, identical in the part's own frame, so reflect each twin's axis
    into this child's pose -- ``ax = W_child . W_twin^-1 . ax_twin`` -- and
    accept it when every same-part twin AGREES up to sign -- and, for a turn,
    on the axis LINE too (four identical wheels share one spin axis; a part
    used in unrelated roles, or turning about a different line in each, stays
    ambiguous and is left untouched).  The nearest twin gives the sign.  With
    ``inherit_type`` the twin's joint TYPE is copied too
    (the auto tree has no mate to type the copy, so a mirrored revolute would
    otherwise weld as a fixed link)."""
    by_name = {c.name: c for c in comps}
    axis_by_child = {ch: info["axis"] for (ch, _pa), info in edge_info.items()
                     if info.get("axis") is not None}
    type_by_child = {ch: info.get("type") for (ch, _pa), info in
                     edge_info.items() if info.get("axis") is not None}
    for (child, parent), info in edge_info.items():
        if info.get("axis") is not None or info.get("declared"):
            continue
        # the child's OWN mates hold it rigid (a bolted mount, a fully
        # constrained pair): that is evidence, where the twin is only an
        # analogy -- the same part bolted here and hinged elsewhere is two
        # roles, not a mirror copy
        if info.get("rigid"):
            continue
        cR = by_name.get(child)
        if cR is None or not cR.part_path:
            continue
        if cR.is_fastener:
            continue          # hardware welds fixed -- no twin spin axis to copy
        # a part RIGIDLY fixed onto its OWN same-part twin rides that twin's
        # joint (the gantry's two rail holders are one carriage on one slide);
        # inheriting a second copy of the joint here would double the DOF and
        # the part would float off when the real joint moves -- leave it fixed.
        pR = by_name.get(parent)
        if info.get("type") == "fixed" and pR is not None \
                and pR.part_path == cR.part_path:
            continue
        # the nearest twin first: the one sharing the most of the child's
        # instance path (the other finger of the same gripper), then by name.
        # Twins that agree only up to sign give the sign of the first, so
        # their order must not depend on which other instances are
        # expanded; dict order did, and keeping one sub-assembly whole
        # turned joints in another one around.
        sibs = sorted((ch for ch in axis_by_child
                       if ch != child and by_name.get(ch)
                       and by_name[ch].part_path == cR.part_path),
                      key=lambda ch: (-_shared_instances(child, ch), ch))
        cands = []
        WR = np.asarray(cR.world, float)
        for s in sibs:
            try:
                T = WR @ np.linalg.inv(np.asarray(by_name[s].world, float))
            except np.linalg.LinAlgError:
                continue
            axS = axis_by_child[s]
            pt = (T @ np.append(np.asarray(axS[0], float), 1.0))[:3]
            d = T[:3, :3] @ np.asarray(axS[1], float)
            nrm = float(np.linalg.norm(d))
            if nrm > 1e-9:
                cands.append((pt, d / nrm))
        if not cands:
            continue
        p0, d0 = cands[0]
        if not all(abs(float(d0 @ d)) > 0.99 for _, d in cands):
            continue                      # siblings disagree -> truly ambiguous
        # a turn is about a LINE: twins turning about different lines of the
        # part (the same bracket hinged at either end) do not say which one
        # this copy turns about.  A slide's position does not matter.
        turns = any(type_by_child.get(s) != "prismatic" for s in sibs)
        if turns and not all(
                np.linalg.norm(np.cross(p - p0, d0)) < _MIRROR_LINE_TOL
                for p, _ in cands):
            continue
        # a support bearing's own mates gave it its joint type too: a twin
        # moving another way (a slide where it turns) is another role, not a
        # copy of this joint
        own_type = info.get("own_type")
        if own_type is not None and any(
                type_by_child.get(s) in _MOVABLE_TYPES
                and type_by_child[s] != own_type for s in sibs):
            continue
        # a support bearing fixed by _demote_coaxial_duplicates still has the
        # axis its own mates gave it.  When the twins turn about that same
        # line, the sign is its own: the first twin's sign changes when
        # another instance is kept whole and that twin goes with it.
        own = info.get("own_axis")
        if own is not None:
            po = np.asarray(own[0], float)
            do = np.asarray(own[1], float)
            do = do / float(np.linalg.norm(do))
            if abs(float(do @ d0)) > 0.99 and (
                    not turns
                    or np.linalg.norm(np.cross(po - p0, d0))
                    < _MIRROR_LINE_TOL):
                cands[0] = (po, do)
        info["axis"] = cands[0]
        info["mirrored_axis"] = True
        if inherit_type and info.get("type") not in _MOVABLE_TYPES:
            ttypes = {type_by_child[s] for s in sibs
                      if type_by_child.get(s) in _MOVABLE_TYPES}
            if len(ttypes) == 1:
                info["type"] = next(iter(ttypes))
                info["lower"], info["upper"] = (
                    (-0.05, 0.05) if info["type"] == "prismatic"
                    else (-3.141592, 3.141592))
    return edge_info


def apply_reference_axis_overrides(comps, adjacency, reference_axes,
                                   assignments):
    """Let a CAD reference axis define ONE joint.

    Designers draw a reference axis exactly where the mates say least -- a
    joint whose constraints were never modelled.  The SW2URDF import routes
    already read these axes, but only as part of an all-or-nothing
    reconstruction of the WHOLE tree, which needs the add-in's naming or its
    payload; when any part of that fails, the axes are extracted and then
    ignored.  This is the partial form: one axis overrides one pair's verdict
    and every other edge keeps its inferred one.

    Which pair an axis belongs to has to be SAID, via ``axis_joints`` in the
    joint config::

        axis_joints:
          - {axis: knee_axis, parent: thigh-1, child: calf-1}

    The pair may have no mate at all -- the case where the constraint was
    forgotten outright, which is what a hand-drawn axis is usually for.
    Deriving the pair from the axis geometry is deliberately not attempted:
    an axis through a clevis passes through fork, pin and fork alike, so the
    geometry does not identify the joint.  That is also why the official
    add-in has the user assign each axis to a joint in a dialog.

    Returns the number of edges overridden.
    """
    axes = list(reference_axes or [])
    if not axes:
        return 0
    index = NameIndex(comps)

    applied, notes = 0, []
    for entry in (assignments or []):
        entry = entry or {}
        name = str(entry.get("axis") or "").strip()
        pa = index.pair_end(str(entry.get("parent") or "").strip())
        ch = index.pair_end(str(entry.get("child") or "").strip())
        if not name or pa is None or ch is None:
            notes.append(f"axis_joints entry {entry!r} names an unknown "
                         "axis/parent/child")
            continue
        if pa == ch:
            # a 1-element frozenset is not an edge key: every consumer does
            # `a, b = tuple(key)` and would raise
            notes.append(f"axis_joints entry for {name!r} has the same parent "
                         "and child")
            continue
        line = next((_axis_line(ax) for ax in axes
                     if str(getattr(ax, "name", "")) == name), None)
        if line is None:
            notes.append(f"axis {name!r} is not a reference axis in this "
                         "extract (or its direction is degenerate)")
            continue
        key = frozenset((pa, ch))
        rec = adjacency.setdefault(key, {"types": [], "axis": None,
                                         "mates": []})
        rec["reference_axis"] = {"name": name, "axis": line}
        # a part locked to its sub-assembly only for having no mate now has
        # the joint its author drew: the lock must not compete with it
        for other in [k for k, r in adjacency.items()
                      if r.get("mate_less_lock") and k != key and k & key]:
            del adjacency[other]
        applied += 1
    if applied:
        print(f"      reference axes: {applied} joint(s) taken from "
              "author-drawn CAD reference axes")
    for msg in notes:
        _report.note("inferred", f"{msg}")
    # an axis nobody claimed is a hint the author left in the CAD: say it is
    # there rather than dropping it silently
    used = {str((e or {}).get("axis") or "").strip()
            for e in (assignments or [])}
    idle = sorted(str(getattr(ax, "name", "?")) for ax in axes
                  if str(getattr(ax, "name", "")) not in used)
    if idle:
        print(f"      note: {len(idle)} CAD reference axis/axes define no "
              "joint; assign one with axis_joints "
              "[{axis: <name>, parent: <part>, child: <part>}]: "
              + ", ".join(repr(x) for x in idle[:6])
              + (" ..." if len(idle) > 6 else ""))
    return applied


# Two mate-less hosts this close (metres) to a part count as equally near.
# Mirrored or patterned CAD positions agree only to the last few bits of a
# float (~1e-12 m), far below any real modelling offset, so an exact float
# comparison would let that noise -- not the tie-break -- pick the host.
_HOST_TIE_DISTANCE = 1e-9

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


def _motion_in_basis(basis, jtype, axis, tol=1e-6):
    """Whether the free-motion ``basis`` holds the motion of a joint.

    Parameters
    ----------
    basis : numpy.ndarray
        ``(6, k)`` orthonormal free relative twists (wx, wy, wz, vx, vy, vz).
    jtype : str
        ``revolute``, ``continuous`` or ``prismatic``.
    axis : tuple
        ``(point, direction)``.
    tol : float
        Relative residual below which the motion counts as free.

    Returns
    -------
    bool
    """
    p = np.asarray(axis[0], float)
    d = np.asarray(axis[1], float)
    d = d / np.linalg.norm(d)
    if jtype == "prismatic":
        xi = np.concatenate([np.zeros(3), d])
    else:
        xi = np.concatenate([d, -np.cross(d, p)])
    r = xi - basis @ (basis.T @ xi)
    return float(np.linalg.norm(r)) < tol * float(np.linalg.norm(xi))


def _merge_group_edges(edge, adjacency, tied):
    """Read the edges between one pair of rigid groups as one relation.

    The tree builder joins rigid groups (parts the ``tied`` edges hold
    together) by movable edges, and takes one edge per pair of groups; each
    is classified from its own mates.  When several edges join the same two
    groups, each sees only part of what holds the groups: a rod on a
    concentric pair turns and slides, and the flat on another part of the
    rod, held parallel to another part of the body, is what stops the turn.
    Read alone, the concentric pair is a hinge and the slide's limit mate a
    loop closure.

    For every pair of groups joined by two or more edges, one of them movable
    or a limit mate, the mates of all of them are analysed as one set (a
    limit mate's own rows left out, as the global solve leaves them out:
    they set the range, not the motion).  When that set leaves exactly one
    motion and some movable edge has a different joint, the pair becomes one
    joint:

    - with one limit mate among the edges whose motion is that one motion,
      the limit mate's edge carries it, with its range;
    - without one, the edge with the most concentric mates carries the joint
      the set classifies to, when that joint moves.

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
            a, b = tuple(key)
            root[find(a)] = find(b)
    between = {}
    for key in edge:
        a, b = tuple(key)
        ga, gb = find(a), find(b)
        if ga != gb:
            between.setdefault(frozenset((ga, gb)), []).append(key)
    merged = 0
    for keys in between.values():
        if len(keys) < 2:
            continue
        keys = sorted(keys, key=lambda k: tuple(sorted(k)))
        recs = {k: adjacency.get(k, {}) for k in keys}
        movable = [k for k in keys if edge[k][0] in _MOVABLE_TYPES]
        limits = [k for k in keys if recs[k].get("limit_joint")]
        if not (movable or limits):
            continue
        if any(rec.get("reference_axis")
               or (rec.get("limit_joint") or {}).get("declared")
               or rec.get("force_fixed") for rec in recs.values()):
            continue
        if len(limits) > 1:
            continue
        mates, readable = [], True
        for k in keys:
            rec = recs[k]
            types = rec.get("types") or []
            if rec.get("limit_joint") or (
                    types and all(t in _COUPLING_MATES for t in types)):
                continue
            ms = rec.get("mates") or []
            if not ms or _geometry(ms) is None:
                readable = False
                break
            mates.extend(ms)
        if not readable or not mates:
            continue
        geo = _geometry(mates)
        if geo is None or geo.basis.shape[1] != 1:
            continue
        if limits:
            carrier = limits[0]
            joint = edge[carrier]
            if joint[0] not in _MOVABLE_TYPES or joint[1] is None \
                    or not _motion_in_basis(geo.basis, joint[0], joint[1]):
                continue
        else:
            joint = _classify_geometry(geo)
            if joint[0] not in _MOVABLE_TYPES or joint[1] is None:
                continue
            carrier = max(movable, key=lambda k: (
                _same_joint(edge[k], joint),
                sum(1 for t in recs[k].get("types") or []
                    if t == "CONCENTRIC"),
                len(recs[k].get("types") or [])))
        if all(_same_joint(edge[k], joint) for k in movable):
            continue                  # every movable edge already says so
        if not limits:
            joint = (joint[0], joint[1],
                     f"{joint[2]}; merged: the mates of the {len(keys)} "
                     f"edges between the same two rigid groups")
            recs[carrier][MERGED_JOINT] = joint
            edge[carrier] = joint
        into = tuple(sorted(carrier))
        for k in movable:
            if k != carrier:
                recs[k][MERGED_INTO] = into
                edge[k] = mate_relation(recs[k]).joint
        merged += 1
        print(f"      merged mates: the {len(keys)} edges between the rigid "
              f"groups of {' -- '.join(into)} leave one motion -> one "
              f"{joint[0]} on that edge")
    return merged


def _auto_parent_map(comps, adjacency, base):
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

    edge_info[(child,parent)] = {type, axis:(pt,dir)|None, lower, upper}."""
    neighbors = {c.name: [] for c in comps}
    edge = {}
    for key, rec in adjacency.items():
        a, b = tuple(key)
        if a not in neighbors or b not in neighbors:
            continue
        edge[key] = mate_relation(rec).joint
        neighbors[a].append(b)
        neighbors[b].append(a)
    rigid = _demote_globally_locked(comps, adjacency, edge) or set()
    # A fixed edge the classifier is CONFIDENT about (a bolted/fastener mount, an
    # explicit weld, a fully-constrained pair) is rigid STRUCTURE even when the
    # global twist solve left it a spurious slide (an unmodelled face contact
    # behind a bolt's concentric).  Treat it as backbone so a bolted sub-frame
    # (e.g. the rail holder on the body) stays grouped with its parent instead of
    # being entered through a joint from the far side.  "under-constrained" stays
    # weak -- that one really is a low-confidence guess.
    for key, (jt, _ax, note) in edge.items():
        if jt == "fixed" and key not in rigid and any(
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
    if rigid:
        _merge_group_edges(edge, adjacency, rigid | forced | locked)
    weak = set()
    for key, rec in adjacency.items():
        if key in edge and _edge_is_weak(edge[key], rec.get("types")):
            weak.add(key)
    # A FIXED edge whose BOTH ends are independently driven (each carries its
    # own movable joint) is a loop closure / alignment tie -- e.g. two motorised
    # mecanum wheels barrel-mated to each other -- never a structural parent.
    # Defer it below everything so each part attaches through its OWN joint and
    # the redundant tie is dropped as a loop closure, instead of one wheel being
    # parented to the other and stealing its motor into its subtree.
    driven = set()
    for key, (jt, ax, _note) in edge.items():
        if jt in _MOVABLE_TYPES and ax is not None:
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
            return 1 if edge[key][0] in _MOVABLE_TYPES else 2
        return 1 if key in weak else 0

    by_name = {c.name: c for c in comps}

    def dist2(name):
        t = by_name[name].world[:3, 3]
        return float(t @ t)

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
            if tree_edge(current, parent)[0] in _MOVABLE_TYPES:
                break
            current = parent
        distance = float(np.sqrt(np.sum(offset ** 2)))
        # Copies of one sub-assembly often share an origin, so a part sits
        # exactly as far from the matching part of every copy. Keep it in
        # its own copy: the deepest shared instance path wins a tie.
        return (round(distance / _HOST_TIE_DISTANCE),
                -shared_instance_depth(name, root), name not in visited,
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
        host = min((c.name for c in comps if c.part_path in parent_parts),
                   key=lambda name: host_key(name, root), default=None)
        return host if host in visited else None

    def _fixed_host(root):
        """The placed part the CAD fixes in the same sub-assembly as ``root``
        (the innermost such one, the nearest part in it), or None."""
        for unit in by_name[root].fixed_in:
            there = [n for n in visited if unit in by_name[n].fixed_in]
            if there:
                return min(there, key=lambda name: host_key(name, root))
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
            root, host = min(held, key=lambda rh: (dist2(rh[0]), rh[0]))
            print(f"      note: '{root}' has no usable mates; it is fixed in "
                  f"its sub-assembly, so attaching it to '{host}', fixed "
                  "there too")
        elif mirrorable:
            root, host = min(mirrorable, key=lambda rh: (dist2(rh[0]), rh[0]))
            print(f"      note: '{root}' has no mates; mirroring its mated "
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
            root = min(rem, key=lambda r: (_twin_depth(r),
                                           not by_name[r].sub_anchor,
                                           dist2(r), r))
            if _twin_depth(root) < (1 << 30):
                host = min(visited, key=lambda name: host_key(name, root))
                print(f"      note: '{root}' has no usable mates; anchoring "
                      f"its mirrored limb on the nearest component '{host}'")
            else:
                # A true island: no mates and no mated twin, so nothing says it
                # moves with anything.  Weld it to the BASE -- never to whatever
                # sits closest, which may be a moving link (a slider, an arm)
                # the part would then ride along with.
                host = base.name
                print(f"      note: '{root}' has no usable mates; attaching it "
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
        lo, hi = (-0.05, 0.05) if jt == "prismatic" else (-3.141592, 3.141592)
        # a SolidWorks limit mate carries the real axis + travel range; orient it
        # parent -> child so the slider moves the way it does in SolidWorks
        if lj and jt == lj["type"]:
            ax, llo, lhi = _oriented_limit(lj, by_name[child], by_name[parent])
            # a declared joint may leave its range open: keep the default then
            lo = lo if llo is None else llo
            hi = hi if lhi is None else lhi
        edge_info[(child, parent)] = {"type": jt, "axis": ax, "note": note,
                                      "lower": lo, "upper": hi,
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
    _mirror_axis_fallback(comps, edge_info, inherit_type=True)
    return parent_of, edge_info


_MOVABLE_TYPES = ("revolute", "continuous", "prismatic")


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
        if dj.type in _MOVABLE_TYPES:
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


def _auto_mimic(comps, adjacency, parent_of, edge_info):
    """Couple joints that a RACKPINION/GEAR mate ties to a common component.

    A dual-rack gripper mates BOTH racks to the same pinion; each rack's
    nearest movable tree ancestor is one prismatic jaw joint.  Their absolute
    motions are equal and opposite, so the follower mimics the master with
    multiplier -1 (independent jaws) or -2 (jaw2 is a tree CHILD of jaw1, so
    its joint value is relative to jaw1).  Only prismatic pairs are coupled;
    gear ratios for revolute pairs need tooth/radius data we don't trust yet."""
    link_of = {c.name: c.link_name for c in comps}

    def movable_anchor(name):
        cur = name
        for par in _parent_chain(parent_of, name):
            info = edge_info.get((cur, par))
            if info and info["type"] in _MOVABLE_TYPES:
                return (cur, par)
            cur = par
        return None

    def ancestors(name):
        return _parent_chain(parent_of, name)

    partners = {}
    for key, rec in adjacency.items():
        if not (set(rec.get("types") or []) & _COUPLING_MATES):
            continue
        a, b = tuple(key)
        partners.setdefault(a, set()).add(b)
        partners.setdefault(b, set()).add(a)

    for common, parts in sorted((k, v) for k, v in partners.items()):
        if len(parts) != 2:
            continue
        q1, q2 = sorted(parts)
        j1, j2 = movable_anchor(q1), movable_anchor(q2)
        if not j1 or not j2 or j1 == j2:
            continue
        i1, i2 = edge_info[j1], edge_info[j2]
        if i1["type"] != "prismatic" or i2["type"] != "prismatic":
            continue
        if i1.get("axis") is None or i2.get("axis") is None:
            continue
        a1 = np.asarray(i1["axis"][1], float)
        a2 = np.asarray(i2["axis"][1], float)
        dot = float(a1 @ a2)
        if abs(dot) < 0.999:                  # racks must share the slide axis
            continue
        if j1[0] in ancestors(j2[0]):
            master, follower, mult = j1, j2, -2.0 * dot
        elif j2[0] in ancestors(j1[0]):
            master, follower, mult = j2, j1, -2.0 * dot
        else:
            master, follower, mult = j1, j2, -1.0 * dot
        fi = edge_info[follower]
        if fi.get("mimic"):
            continue
        mname = pair_key(link_of[master[1]], link_of[master[0]])
        fi["mimic"] = {"joint": mname, "multiplier": round(mult, 6),
                       "offset": 0.0}
        # the follower must be able to reach multiplier x the master's whole
        # range, otherwise it clamps mid-stroke and the coupling freezes
        mi = edge_info[master]
        fi["lower"], fi["upper"] = sorted((mult * mi["lower"],
                                           mult * mi["upper"]))
        note = fi.get("note") or "geo:"
        fi["note"] = note + (f"; mimic {mname} x{round(mult, 3)} "
                             f"(dual rack on {link_of.get(common, common)})")


def _circle_isect(c0, r0, c1, r1, branch):
    """One intersection of circles (c0,r0)/(c1,r1) in the plane, or None.

    ``branch`` (+1/-1) picks which of the two; the caller fixes it once to the
    assembled pose so the four-bar tracks the same configuration as it sweeps."""
    d = np.linalg.norm(c1 - c0)
    if d < 1e-12 or d > r0 + r1 or d < abs(r0 - r1):
        return None
    a = (r0 * r0 - r1 * r1 + d * d) / (2 * d)
    h2 = r0 * r0 - a * a
    if h2 < 0:
        return None
    m = c0 + a * (c1 - c0) / d
    perp = np.array([-(c1 - c0)[1], (c1 - c0)[0]]) / d
    return m + branch * np.sqrt(h2) * perp


def _unwrap_near(a, ref):
    """``a`` plus the multiple of 2 pi that puts it nearest ``ref``."""
    return float(ref + (a - ref + np.pi) % (2.0 * np.pi) - np.pi)


class _FourBarTrack:
    """A four-bar's coupler and output as its driver turns, followed
    continuously from the saved pose.

    Two things jump if each driver value is solved on its own:

    * the coupler-output pin is one of the two intersections of the coupler
      and output circles, and a fixed side of the line between their centres
      stays on the linkage's assembly only until a change point (a
      parallelogram whose bars go collinear with the ground), where the two
      intersections meet and the same side continues as the *crossed*
      assembly;
    * a member's angle read with ``arctan2`` jumps by 2 pi where it crosses
      +-pi (a parallelogram's coupler sits there whenever it points from the
      driver's side towards the other ground pivot).

    The track steps out from the saved pose, takes at each step the
    intersection nearest the pin's path extrapolated from the last two
    steps, and carries each member's angle on from the previous step.
    """

    STEP = np.radians(0.5)

    def __init__(self, pd, pe, l_in, l_cpl, l_out, phi0, pi, po):
        self.pd, self.pe = pd, pe
        self.l_in, self.l_cpl, self.l_out, self.phi0 = l_in, l_cpl, l_out, phi0
        po = np.asarray(po, float)
        home = (po, float(np.arctan2(*(po - pi)[::-1])),
                float(np.arctan2(*(po - pe)[::-1])))
        # (pin, coupler angle, output angle) at k * STEP from the saved pose,
        # per direction; None where the circles stop meeting (a toggle)
        self.path = {1.0: [home], -1.0: [home]}

    def _next(self, dphi, prev, prev2, frac=1.0):
        pi_ = self.pd + self.l_in * np.array([np.cos(self.phi0 + dphi),
                                              np.sin(self.phi0 + dphi)])
        cands = [p for p in (_circle_isect(pi_, self.l_cpl, self.pe,
                                           self.l_out, br) for br in (1, -1))
                 if p is not None]
        if not cands:
            return None
        guess = (prev[0] if prev2 is None
                 else prev[0] + frac * (prev[0] - prev2[0]))
        pin = min(cands, key=lambda p: float(np.linalg.norm(p - guess)))
        return (pin,
                _unwrap_near(np.arctan2(*(pin - pi_)[::-1]), prev[1]),
                _unwrap_near(np.arctan2(*(pin - self.pe)[::-1]), prev[2]))

    def state(self, dphi):
        """``(pin, coupler angle, output angle)`` at driver ``dphi`` from the
        saved pose (angles continuous from the saved ones), or None past a
        toggle."""
        sign = 1.0 if dphi >= 0 else -1.0
        steps = abs(float(dphi)) / self.STEP
        n = int(steps)
        path = self.path[sign]
        while len(path) <= n and path[-1] is not None:
            k = len(path)
            path.append(self._next(sign * k * self.STEP, path[-1],
                                   path[-2] if k >= 2 else None))
        if len(path) <= n or path[n] is None:
            return None
        frac = steps - n
        if frac < 1e-12:
            return path[n]
        return self._next(dphi, path[n], path[n - 1] if n >= 1 else None,
                          frac)


# The four-bar coupling poly: samples over the driver's arc, the largest
# follower error (rad) it may leave, and the highest degree tried for it.
_LOOP_FIT_SAMPLES = 81
_LOOP_FIT_TOL = 1e-6
_LOOP_FIT_MAX_DEG = 13


def _fit_through_origin(q, f, tol=_LOOP_FIT_TOL, max_deg=_LOOP_FIT_MAX_DEG):
    """Least-squares polynomial ``f(q)`` with ``f(0) = 0``, coefficients
    highest power first (``numpy.polyval`` order), constant term 0.

    The saved pose is a pose of the loop (driver 0, follower 0), so the
    coupling passes through it exactly.  The degree rises from 3 until the
    fit leaves at most ``tol`` at every sample (or reaches ``max_deg``)."""
    q, f = np.asarray(q, float), np.asarray(f, float)
    best = None
    for deg in range(3, min(max_deg, len(q) - 1) + 1):
        a = np.stack([q ** k for k in range(deg, 0, -1)], axis=1)
        c, *_ = np.linalg.lstsq(a, f, rcond=None)
        coeffs = [round(float(x), 8) for x in c] + [0.0]
        err = float(np.max(np.abs(np.polyval(coeffs, q) - f)))
        if best is None or err < best[0]:
            best = (err, coeffs)
        if err <= tol:
            break
    return best[1]


def _auto_loop_mimic(comps, adjacency, parent_of, edge_info, base):
    """Couple the passive joints of a closed-loop *planar four-bar* to its driver.

    A SolidWorks closed linkage (a needle-holder pantograph, a parallel-jaw
    gripper, ...) is fully constrained: four revolute hinges about parallel axes
    around one loop, so only ONE joint is really free.  The spanning tree keeps
    three of the four hinges as independent revolute joints and drops the fourth
    as a loop closure; with no coupling those three move independently and the
    linkage flies apart.  Detect the four-bar, keep the most crank-like grounded
    hinge as the driver, and ``<mimic>`` the other two tree hinges to it with the
    multiplier read off the linkage geometry.

    The ratio is exact only for a parallelogram, but a general four-bar's
    velocity ratio is near-constant over a wide travel, so a least-squares
    linear fit over a +-25 deg sweep tracks it closely -- far better than the
    frozen/free joints we would emit otherwise."""
    link_of = {c.name: c.link_name for c in comps}

    # rigid groups: union components joined by a FIXED tree edge, so a hinge
    # whose far link is bolted to the base reads as a hinge to GROUND.
    uf = {c.name: c.name for c in comps}

    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    movable_tree = {}
    for child, par in parent_of.items():
        info = edge_info.get((child, par), {})
        if info.get("type") in _MOVABLE_TYPES and info.get("axis") is not None:
            movable_tree[(child, par)] = info
        else:
            uf[find(child)] = find(par)

    tree_pairs = {frozenset((c, p)) for c, p in parent_of.items()}
    # the groups CAD holds still: a loop's ground bar, whichever part the
    # tree is rooted at
    fixed_groups = {find(c.name) for c in comps if c.fixed}

    def root_path(n):
        return [n, *_parent_chain(parent_of, n)]

    for key, rec in adjacency.items():
        if key in tree_pairs:
            continue
        jt, ax, _note = mate_relation(rec).joint
        if jt not in _MOVABLE_TYPES or ax is None:
            continue                          # only a movable loop closure
        # The ends in name order: which end comes first sets the way round
        # the ring is walked, so the first hinge's axis sign and the plane
        # basis, and with them the last digits of the fitted coupling.
        a, b = sorted(key)
        if not (_in_tree(parent_of, base, a)
                and _in_tree(parent_of, base, b)):
            continue
        # fundamental cycle: tree paths to the root, cut at their LCA
        pa, pb = root_path(a), root_path(b)
        sb = set(pb)
        lca = next((x for x in pa if x in sb), None)
        if lca is None:
            continue
        ring = pa[:pa.index(lca) + 1] + list(reversed(pb[:pb.index(lca)]))
        # the four real hinges around the loop, in ring order
        hinges = []
        for u, v in zip(ring, ring[1:] + ring[:1]):
            if (u, v) in movable_tree:
                info, tedge = movable_tree[(u, v)], (u, v)
            elif (v, u) in movable_tree:
                info, tedge = movable_tree[(v, u)], (v, u)
            elif frozenset((u, v)) == key:
                info, tedge = {"axis": ax, "type": jt}, None  # the closure
            else:
                continue                              # fixed edge -> collapses
            pt, d = info["axis"]
            hinges.append({"pt": np.asarray(pt, float),
                           "d": np.asarray(d, float),
                           "type": info.get("type"),
                           "tedge": tedge, "gu": find(u), "gv": find(v),
                           "names": tuple(sorted((link_of[u], link_of[v])))})
        groups = []
        for n in ring:
            g = find(n)
            if not groups or groups[-1] != g:
                groups.append(g)
        if groups and groups[0] == groups[-1]:
            groups.pop()
        # the loop's GROUND bar: the one group of the loop CAD holds fixed,
        # so the same hinge drives the linkage whichever part is the root.
        # With none (or more than one) it is the group where the loop's two
        # branches rejoin the tree toward the root (the LCA) -- not
        # necessarily the URDF root, so the four-bar is still found when the
        # part is rooted elsewhere (e.g. at a module-mount connector reached
        # through an extra joint)
        held = [g for g in groups if g in fixed_groups]
        ground = held[0] if len(held) == 1 else find(lca)
        # one 1-DOF loop = 4 distinct rigid groups, 4 hinges (3 tree + closure)
        if len(groups) != 4 or len(hinges) != 4:
            continue
        if sum(1 for h in hinges if h["tedge"] is None) != 1:
            continue
        # a four-bar of hinges: a slide in the loop (a slider-crank) moves
        # by a length, which a turn's multiplier does not give
        if any(h["type"] not in ("revolute", "continuous") for h in hinges):
            continue
        if ground not in groups:
            continue                          # a free-floating loop -- skip
        # all hinge axes must be parallel (a planar single-DOF linkage)
        # the common axis, signed from itself rather than from whichever
        # hinge the ring starts at
        n_hat = canonical_sign(hinges[0]["d"]
                               / (np.linalg.norm(hinges[0]["d"]) or 1.0))
        if any(abs(abs(h["d"] @ n_hat /
                       (np.linalg.norm(h["d"]) or 1.0)) - 1.0) > 1e-3
               for h in hinges):
            continue
        # planar basis perpendicular to the common axis; project pivots to 2D
        e1, e2 = _perp_basis(n_hat)
        for h in hinges:
            h["p2"] = np.array([h["pt"] @ e1, h["pt"] @ e2])
        ground_h = [h for h in hinges if ground in (h["gu"], h["gv"])]
        if len(ground_h) != 2:
            continue                          # ground must be one contiguous bar
        drivers = [h for h in ground_h if h["tedge"] is not None]
        if not drivers:
            continue                          # both ground pivots dropped (rare)

        def moving_group(h):
            return h["gu"] if h["gv"] == ground else h["gv"]

        def moving_bar(h):
            gm = moving_group(h)
            h2 = next((x for x in hinges
                       if x is not h and gm in (x["gu"], x["gv"])), None)
            return (np.linalg.norm(h["p2"] - h2["p2"])
                    if h2 is not None else float("inf"))
        # driver = the most crank-like grounded hinge: the shorter its moving
        # bar, the more it swings per unit linkage travel, so it is the natural
        # input (and the best-conditioned to drive).  Ties by the names of the
        # links it joins, not by the tree around it.
        driver = min(drivers, key=lambda h: (round(moving_bar(h), 9),
                                             h["names"]))
        other_ground = next(h for h in ground_h if h is not driver)
        g_in = moving_group(driver)
        g_out = moving_group(other_ground)
        g_cpl = next((g for g in groups
                      if g not in (ground, g_in, g_out)), None)
        if g_cpl is None or g_in == g_out:
            continue
        # the two non-ground hinges: one input<->coupler, one coupler<->output
        h_ic = next((h for h in hinges
                     if {h["gu"], h["gv"]} == {g_in, g_cpl}), None)
        h_oc = next((h for h in hinges
                     if {h["gu"], h["gv"]} == {g_out, g_cpl}), None)
        if h_ic is None or h_oc is None:
            continue

        Pd, Pe = driver["p2"], other_ground["p2"]
        Pi, Po = h_ic["p2"], h_oc["p2"]
        L_in = np.linalg.norm(Pi - Pd)
        L_cpl = np.linalg.norm(Po - Pi)
        L_out = np.linalg.norm(Po - Pe)
        if min(L_in, L_cpl, L_out) < 1e-6:
            continue
        phi0 = np.arctan2(*(Pi - Pd)[::-1])
        branch = None
        for br in (+1, -1):
            test = _circle_isect(Pi, L_cpl, Pe, L_out, br)
            if test is not None and np.linalg.norm(test - Po) < 1e-6:
                branch = br
                break
        if branch is None:
            continue

        cpl0 = np.arctan2((Po - Pi)[1], (Po - Pi)[0])
        out0 = np.arctan2((Po - Pe)[1], (Po - Pe)[0])
        track = _FourBarTrack(Pd, Pe, L_in, L_cpl, L_out, phi0, Pi, Po)

        def solve(dphi):
            """Group rotations {ground:0, in, coupler, out} at driver += dphi."""
            st = track.state(dphi)
            if st is None:
                return None
            return {ground: 0.0, g_in: float(dphi), g_cpl: st[1] - cpl0,
                    g_out: st[2] - out0}

        def jval(h, dth):
            c, p = h["tedge"]
            s = 1.0 if (h["d"] @ n_hat) >= 0 else -1.0
            return s * (dth[find(c)] - dth[find(p)])

        # The loop itself bounds how far the driver can turn: a non-Grashof
        # four-bar binds at a TOGGLE (coupler & output go collinear) where
        # solve() has no solution.  Walk out from the home pose in each
        # direction until it binds -> the reachable driver arc.  This is the
        # real servo travel; the default +-pi is physically unreachable.
        # driver value q = sdrv * dphi: the hinge axis's sign against the
        # common axis, and which way the tree edge crosses the hinge (the
        # moving bar may be the joint's parent when the root is a loop part)
        sdrv = ((1.0 if (driver["d"] @ n_hat) >= 0 else -1.0)
                * (1.0 if find(driver["tedge"][0]) == g_in else -1.0))
        followers = [h for h in (h_ic, h_oc, other_ground)
                     if h is not driver and h["tedge"] is not None]
        # the linkage's own hinges, whichever of them the tree kept: the
        # gearing that bounds the driver is read off all three, so the cut
        # does not move the driver's ends
        passive = [h for h in hinges if h is not driver]
        step = np.radians(0.5)
        d0, d1, dm1 = solve(0.0), solve(step), solve(-step)
        # one side may bind within a step (saved at a toggle); the other
        # side still drives it
        if d0 is None or (d1 is None and dm1 is None) or not followers:
            continue

        def frate(da, db):
            return max((abs((da[h["gu"]] - da[h["gv"]])
                            - (db[h["gu"]] - db[h["gv"]])) / step
                        for h in passive), default=0.0)
        # near a toggle the follower velocity ratio diverges; bound the usable
        # arc to where it stays well-conditioned (<= 4x the home gearing) so the
        # driver gets a real, drivable limit and the coupling fit stays accurate
        # driver arc and its home gearing, read both ways from the home pose:
        # which way is "+" follows the reported sign of a hinge axis
        home_rate = max(frate(d, d0) for d in (d1, dm1) if d is not None)
        rate_cap = max(4.0 * home_rate, 3.0)

        def reach(direction):
            prev, d, last = d0, 0.0, 0.0
            while d < np.radians(178):
                d += step
                cur = solve(direction * d)
                if cur is None or frate(cur, prev) > rate_cap:
                    break
                last, prev = direction * d, cur
            return last
        hi_phi, lo_phi = reach(+1), reach(-1)

        # One toggle can be far (the input rocker can swing most of a turn the
        # "long way", which collisions we don't model would block anyway, and
        # over which the linear/cubic coupling is meaningless), so each side is
        # capped at 60 deg: a change-point linkage (parallelogram) keeps one
        # clean assembly branch only over a limited swing, and 60 deg is a
        # safe, well-conditioned default (a CAD limit-mate can widen it).
        # Each side keeps its own extent: a linkage saved close to one toggle
        # still swings the other way, and cutting that side down to the near
        # toggle would leave no arc and the loop uncoupled.
        def side(extent):
            extent = min(extent, np.radians(60.0))
            return extent - min(np.radians(3.0), 0.08 * extent)  # off the toggle
        hi_phi, lo_phi = side(hi_phi), -side(-lo_phi)
        if hi_phi - lo_phi < np.radians(1):
            continue                       # locked / degenerate -- not drivable

        mname = (f"{link_of[driver['tedge'][1]]}__"
                 f"{link_of[driver['tedge'][0]]}")
        di = edge_info[driver["tedge"]]
        # driver value q = sdrv * dphi.  Intersect the linkage arc with any
        # existing range (a SolidWorks limit-mate servo stop) so a real, tighter
        # CAD limit still wins.
        geo_lo, geo_hi = sorted((sdrv * lo_phi, sdrv * hi_phi))
        d_lo = geo_lo if di.get("lower") is None else max(geo_lo, di["lower"])
        d_hi = geo_hi if di.get("upper") is None else min(geo_hi, di["upper"])
        if d_hi - d_lo < np.radians(1):      # CAD limit disjoint -- keep linkage
            d_lo, d_hi = geo_lo, geo_hi
        di["lower"], di["upper"] = round(d_lo, 6), round(d_hi, 6)

        # sample the coupling over the REACHABLE range -> the poly fits the real
        # travel and each follower's limit is its actual swing (not mult*pi)
        qs = np.linspace(d_lo, d_hi, _LOOP_FIT_SAMPLES)
        dths = [(q, solve(q / sdrv)) for q in qs]
        dths = [(q, d) for q, d in dths if d is not None]
        if len(dths) < 4:
            continue
        qa = np.array([q for q, _ in dths])
        n_set = 0
        for follower in (h_ic, h_oc, other_ground):
            if follower is driver or follower["tedge"] is None:
                continue
            fi = edge_info[follower["tedge"]]
            if fi.get("mimic"):
                continue
            qf = np.array([jval(follower, d) for _, d in dths])
            den = float(qa @ qa)
            if den < 1e-12:
                continue
            mult = float(qa @ qf) / den
            # a polynomial captures the four-bar's nonlinearity that the
            # linear URDF <mimic> cannot (a consumer can drive the follower by
            # this poly for an exact loop); highest-degree coeff first,
            # numpy.polyval order
            poly = _fit_through_origin(qa, qf)
            fi["mimic"] = {"joint": mname, "multiplier": round(mult, 6),
                           "offset": 0.0, "poly": poly}
            # the follower's real limit is the span it actually sweeps over the
            # driver's reachable arc
            fi["lower"], fi["upper"] = (round(float(qf.min()), 6),
                                        round(float(qf.max()), 6))
            note = fi.get("note") or "geo:"
            fi["note"] = note + (f"; mimic {mname} x{round(mult, 3)} "
                                 f"(four-bar loop closure)")
            n_set += 1
        if n_set:
            print(f"      four-bar loop: driver {link_of[driver['tedge'][1]]}"
                  f"->{link_of[driver['tedge'][0]]} "
                  f"range [{round(np.degrees(d_lo))},{round(np.degrees(d_hi))}] deg"
                  f", {n_set} mimic follower(s)")


def _edge_joint_id(info, parent_link, child_link):
    """The id of the joint a tree edge becomes.

    Parameters
    ----------
    info : dict
        The edge's ``edge_info`` entry; its ``name`` is the id a row (or a
        declared joint) decided.
    parent_link, child_link : str
        The link names the edge joins.

    Returns
    -------
    str
        ``name``; for a joint no row names (an unlisted part, an inferred
        joint), the pair of links it joins.
    """
    return info.get("name") or JointIdentity(parent_link, child_link).key


# the name a loop closure gives the model's root link, whatever the URDF
# calls it (``root_link_name:``)
CLOSURE_ROOT_LINK = "base_link"


def loop_closure_link_name(link_name, base_link):
    """The name :attr:`RobotModel.loop_closures` gives a link.

    These are the model's own names, not the URDF's: ``link_names:`` and
    ``root_link_name:`` are applied when the closures are written out
    (:func:`~.export._loop_closures_cfg`).

    Parameters
    ----------
    link_name : str
        The link's name in the model.
    base_link : str
        The model's root link.

    Returns
    -------
    str
        :data:`CLOSURE_ROOT_LINK` for the root, else the sanitised name.
    """
    return (CLOSURE_ROOT_LINK if link_name == base_link
            else safe_name(link_name))


def loop_closure_link_keys(model):
    """``{closure link name: model link name}`` for the links of ``model``.

    The inverse of :func:`loop_closure_link_name` over the model's links.

    Parameters
    ----------
    model : RobotModel

    Returns
    -------
    dict
    """
    keys = {safe_name(c.link_name): c.link_name for c in model.components}
    keys[CLOSURE_ROOT_LINK] = model.base_link
    return keys


def _collect_loop_closures(comps, adjacency, parent_of, edge_info, base):
    """General closed-loop data for the runtime-IK relay.

    For every dropped (non-tree) movable edge -- a loop the spanning tree had to
    cut -- record the two links it rejoined plus the hinge point/axis in
    base_link frame, and split the loop's movable joints into DRIVEN
    (independent) vs SOLVED (dependent).  The relay closes each loop numerically
    with skrobot FK, so NO four-bar-specific geometry is needed here: this works
    for any single-DOF-per-loop linkage (planar or spatial, revolute or
    prismatic).  Returns ``None`` when the assembly has no closed loop.

    Dependents are the loop joints carrying a ``<mimic>`` (the four-bar pass
    already chose those); on a loop the four-bar pass skipped, the joint nearest
    the root drives and the rest are solved."""
    link_of = {c.name: c.link_name for c in comps}
    wb_inv = np.linalg.inv(base.world)        # SW world -> base_link frame

    uf = {c.name: c.name for c in comps}

    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    movable_tree = {}
    for child, par in parent_of.items():
        info = edge_info.get((child, par), {})
        if info.get("type") in _MOVABLE_TYPES and info.get("axis") is not None:
            movable_tree[(child, par)] = info
        else:
            uf[find(child)] = find(par)
    tree_pairs = {frozenset((c, p)) for c, p in parent_of.items()}

    def root_path(n):
        return [n, *_parent_chain(parent_of, n)]

    def jname(te):                            # the joint's id in the model
        c, p = te
        return _edge_joint_id(edge_info[te], link_of[p], link_of[c])

    def lname(comp):
        return loop_closure_link_name(link_of[comp], base.link_name)

    def link_of_comp(name):                   # up through fixed joints
        seen = set()
        while name in parent_of and name not in seen:
            seen.add(name)
            if (name, parent_of[name]) in movable_tree:
                break
            name = parent_of[name]
        return name

    def limits_a_joint(lj, a, b):
        """The limit mate on ``a``--``b`` is the travel of the tree joint
        between their links (see :func:`_carry_limits`): no loop."""
        la, lb = link_of_comp(a), link_of_comp(b)
        for c, other in ((la, lb), (lb, la)):
            info = movable_tree.get((c, parent_of.get(c)))
            if info is None or link_of_comp(parent_of[c]) != other:
                continue
            if _carried_limit_misfit(lj["type"], lj["axis"][1], info["type"],
                                     info["axis"]) is None:
                return True
        return False

    closures, dependent = [], set()
    for key, rec in adjacency.items():
        if key in tree_pairs:
            continue
        if len(key) == 2 and rec.get("limit_joint") \
                and limits_a_joint(rec["limit_joint"], *sorted(key)):
            continue
        jt, ax, _n = mate_relation(rec).joint
        if jt not in _MOVABLE_TYPES or ax is None:
            continue
        # ``key`` is a frozenset, iterated in string-hash order (which
        # changes from process to process): sort for a stable link_a / link_b
        a, b = sorted(key)
        if not (_in_tree(parent_of, base, a)
                and _in_tree(parent_of, base, b)):
            continue
        pa, pb = root_path(a), root_path(b)
        sb = set(pb)
        lca = next((x for x in pa if x in sb), None)
        if lca is None:
            continue
        ring = pa[:pa.index(lca) + 1] + list(reversed(pb[:pb.index(lca)]))
        cyc = []
        for u, v in zip(ring, ring[1:] + ring[:1]):
            if (u, v) in movable_tree:
                cyc.append((u, v))
            elif (v, u) in movable_tree:
                cyc.append((v, u))
        if not cyc:
            continue
        mimic_deps = [te for te in cyc if edge_info[te].get("mimic")]
        if mimic_deps:
            dependent.update(jname(te) for te in mimic_deps)
        else:                                 # general loop: nearest-root drives
            driver = min(cyc, key=lambda te: (len(root_path(te[0])), jname(te)))
            dependent.update(jname(te) for te in cyc if te != driver)
        pt, d = ax
        p_b = (wb_inv @ np.append(np.asarray(pt, float), 1.0))[:3]
        d_b = wb_inv[:3, :3] @ np.asarray(d, float)
        closures.append({"link_a": lname(a), "link_b": lname(b),
                         "point": [round(float(x), 8) for x in p_b],
                         "axis": [round(float(x), 8) for x in d_b]})
    if not closures:
        return None
    movable_all = {jname(te) for te in movable_tree}
    return {"closures": closures, "dependent": sorted(dependent),
            "independent": sorted(movable_all - dependent)}


def _in_tree(parent_of, base, name):
    """Whether ``name`` is in the joint tree: a part with a parent, or the
    root itself, which has none.

    A loop the tree cuts at the root (its dropped hinge on the root part) is
    a loop like any other: which hinge the tree leaves out depends only on
    the order it adds the parts in, down to their names.
    """
    return name in parent_of or name == base.name


def _parent_chain(parent_of, name):
    """Ancestors of ``name`` in ``parent_of``, nearest first.

    Raises
    ------
    ValueError
        If the parent pointers loop: walking them would never reach a root.
    """
    out, seen = [], {name}
    while name in parent_of:
        name = parent_of[name]
        if name in seen:
            raise ValueError(
                f"the joint tree has a cycle through {name!r}; check the "
                "parent/child directions in the joint config")
        seen.add(name)
        out.append(name)
    return out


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
    if ra and jtype in ("revolute", "continuous"):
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
        power first).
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


def _config_parent_map(comps, adjacency, base, directed):
    """Build parent_of + edge_info from an explicit directed joint list.

    The config defines the kinematic chain.  Axis geometry for a revolute edge
    comes from the config (axis_point/axis_dir) or, failing that, the concentric
    mate between the two components.  Components not mentioned are attached to
    the base with a fixed joint so the URDF stays a connected tree.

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


# the per-link sections of the joint config that change the built links
LINK_SECTIONS = ("densities", "masses", "inertial", "mass_only",
                 "frame_only", "colors", "materials", "collision")


def check_link_refs(config, index, cad_names, not_generated=()):
    """Stop the build on a per-link entry that names no link and no part.

    A key of a per-link section (:data:`LINK_SECTIONS`) resolves through
    ``index`` (the built model's links, the mirrored ones included).  One
    naming nothing there that names a part of the CAD graph (excluded,
    dropped by a variant) or a sub-assembly this build expands (a variant
    checks those against its normal build) is a setting for a link this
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
            if (index.match(ref).how == "none"
                    and not names_cad_part(ref, cad_names)
                    and not names_expanded(ref, index.entries)):
                bad.append(f"{section}: '{ref}' names no link and no part of "
                           "the assembly -- fix or remove the entry")
    if bad:
        bad += [f"mirror_limbs '{r.get('root')}' was not generated -- "
                f"{r['skip']}" for r in not_generated]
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


def check_joint_refs(config, model_index, cad_names):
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

    Parameters
    ----------
    config : dict
        The joint config.
    model_index : JointIndex
        The built model's joints (:meth:`~.jointref.JointIndex.from_joints`).
    cad_names : set of str
        :func:`cad_part_names` of the graph.

    Raises
    ------
    ConfigError
        One line per unknown reference.
    """
    from .jointref import JointIndex

    names = config.get("joint_names")
    names = names if isinstance(names, dict) else {}
    rows = config.get("joints")
    rows = rows if isinstance(rows, list) else []
    row_index = JointIndex.from_rows(rows, names)

    def problem(ref):
        m = model_index.match(ref)
        if m.how == "ambiguous":
            return m.note
        if (m.how == "none" and row_index.match(ref).how == "none"
                and not _names_part_pair(ref, cad_names)):
            return f"'{ref}' names no joint and no joints: row"
        return None

    bad = []
    for ref in names:
        why = problem(ref)
        if why:
            bad.append(f"joint_names: {why} -- fix or remove the entry")
    from .jointref import row_id
    for row in rows:
        mimic = row.get("mimic") if isinstance(row, dict) else None
        if isinstance(mimic, dict) and mimic.get("joint"):
            why = problem(mimic["joint"])
            if why:
                bad.append(f"joint '{row_id(row)}' mimic: {why} -- fix the "
                           "mimic's `joint:`")
    if bad:
        raise _config_error("; ".join(bad))


def _config_error(message):
    """The ``ConfigError`` for a joint config setting the build cannot apply
    as written: it stops the build instead of being skipped with a warning
    (:mod:`sw2robot.exporter.report` holds what the build decides itself)."""
    return _ConfigError(message)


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
        rec = adjacency.get(frozenset((child, parent)), {})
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
            if d.get("axis_point") and jtype in _MOVABLE_TYPES:
                ax = _row_axis_point(d, ax, jtype, child, parent)
        if jtype in _MOVABLE_TYPES and _cad_lock(rec):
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
        mimic = d.get("mimic")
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
            mimic = _negated_mimic(mimic, follower=False)
            safety = turned_range(safety, SAFETY_RANGE)
            calibration = turned_range(calibration, CALIBRATION_RANGE)
        limit_source = ("joint config" if lo is not None or up is not None
                        else None)
        effort, velocity = d.get("effort"), d.get("velocity")
        # a limit carried here from an excluded part is checked against this
        # joint's axis by _carry_limits, like one from a folded part
        if lj and jtype == lj["type"] and not lj.get("carried"):
            _, olo, ohi = _oriented_limit(lj, by_name[child], by_name[parent])
            if lo is None or up is None:
                limit_source = (("joint config + " if limit_source else "")
                                + f"limit mate {lj.get('mate') or ''}".strip())
            lo = olo if lo is None else lo
            up = ohi if up is None else up
            # a declared joint's actuator limits and mimic fill what the row
            # leaves out, as its range does
            declared = _declared_physics(lj)
            effort = declared.get("effort") if effort is None else effort
            velocity = declared.get("velocity") if velocity is None \
                else velocity
            mimic = declared.get("mimic") if mimic is None else mimic
        # Carry the classifier's reason through even though the CONFIG decided
        # the type: the editor uses it to flag the joints a human should still
        # look at, and without it a configured build (which is every build once
        # a package has a joints.yaml) reports nothing at all.  Say so when the
        # config disagrees -- that is the user's own decision, not a guess.
        note = None
        if rec:
            try:
                inferred, _iax, inote = mate_relation(rec).joint
            except Exception:
                inferred, inote = None, None
            note = inote
            if inferred and inferred != jtype:
                note = ((note + "; ") if note else "") + \
                    f"config sets {jtype} (inference said {inferred})"
        # the joint keeps the id its row spells, also when the row is turned
        # around (as the editor's JointsDoc.reverse_row pins it), so
        # joint_names:, a mimic of it and the URDF name stay with it
        identity = _directed_identity(d, by_name)
        name = d.get("name") or identity.key
        edge_info[(child, parent)] = {
            "name": name,
            "identity": identity,
            "reversed": bool(d.get("reversed")),
            "type": jtype, "axis": ax, "note": note,
            "axis_follows_child": follows_child,
            "row": d.get("row"),
            # a point the user wrote is where the frame goes, verbatim
            "axis_point_given": bool(d.get("axis_point") and (
                d.get("axis_dir") or jtype in _MOVABLE_TYPES)),
            "flip_axis": bool(d.get("flip_axis")),
            "limits_given": (d.get("lower") is not None
                             or d.get("upper") is not None),
            "limit_source": limit_source,
            "lower": -3.141592 if lo is None else lo,
            "upper": 3.141592 if up is None else up,
            "mimic": mimic,
            "sense_reversed": sense_reversed,
            "effort": effort, "velocity": velocity,
            "dynamics": d.get("dynamics"), "safety": safety,
            "calibration": calibration}
    # Mirror / sibling fallback: a joint whose child got no axis (a SolidWorks
    # mirror-feature copy, or a wheel mated only by coincident planes) inherits
    # its mated twin's axis.  The config already supplies the joint TYPE here, so
    # only the axis is filled (inherit_type left off).
    _mirror_axis_fallback(comps, edge_info)
    # A movable joint the user asked for that STILL has no axis -- no CAD mate
    # (or a fully-constrained DISTANCE-locked one) and no mirror twin -- defaults
    # to world +Z through the child origin, so flipping a joint to prismatic /
    # revolute actually MOVES instead of silently snapping back to fixed.  Point
    # it with axis_dir (e.g. [0,1,0]).  EXCEPT a part whose same-part twin DID
    # resolve an axis: that one was left axis-less on purpose (ambiguous mirror).
    axed_parts = {by_name[ch].part_path
                  for (ch, _pa), info in edge_info.items()
                  if info.get("axis") is not None and by_name.get(ch)
                  and by_name[ch].part_path}
    for (child, parent), info in edge_info.items():
        if info["type"] in _MOVABLE_TYPES and info.get("axis") is None:
            cp = by_name[child].part_path
            if cp and cp in axed_parts:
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
    if not riders:
        _say_defaulted_axes(edge_info, say)
        return parent_of, edge_info
    # anything unlisted rides the configured joint its rigid mates hang it
    # on; the rest is fixed to base
    riders = _unlisted_riders(comps, adjacency, base, parent_of, edge_info)
    if riders:
        say(f"      config: {len(riders)} unlisted part(s) ride a configured "
              "joint through their mates (not fixed to the base)")
    for c in comps:
        if c.name != base.name and c.name not in parent_of:
            parent = riders.get(c.name, base.name)
            parent_of[c.name] = parent
            edge_info[(c.name, parent)] = {"type": "fixed", "axis": None,
                                           "lower": None, "upper": None}
    _carry_limits(adjacency, parent_of, edge_info, by_name, say=say)
    _say_defaulted_axes(edge_info, say)
    return parent_of, edge_info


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


# |cos| between a joint's axis and a limit mate's axis for them to count as
# parallel.  A hand-typed axis_dir has about 6 digits, so allow ~0.8 degrees.
_CARRY_PARALLEL_COS = 0.9999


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
        if info["type"] not in _MOVABLE_TYPES or info["type"] == "continuous":
            continue
        if info.get("limit_source"):
            continue
        pl = link_of(parent)
        for pair, lj in limits:
            links = [link_of(x) for x in pair]
            if set(links) != {child, pl} or child == pl:
                continue
            mate = lj.get("mate") or " <-> ".join(pair)
            if lj["type"] != info["type"]:
                say(f"      note: {parent}->{child}: limit mate {mate} "
                    f"is {lj['type']}, the joint is {info['type']}; "
                    "not carried")
                continue
            side = links.index(child)
            (pt, d), lo, up = _oriented_limit(lj, by_name[pair[side]],
                                              by_name[pair[1 - side]])
            if info.get("axis") is None or info.get("axis_defaulted"):
                info["axis"] = (pt, -d if info.get("flip_axis") else d)
                info.pop("axis_defaulted", None)
            why = _carried_limit_misfit(lj["type"], d, info["type"],
                                        info["axis"])
            if why:
                say(f"      note: {parent}->{child}: limit mate {mate} "
                    f"{why}; not carried")
                continue
            lo, up = float(lo), float(up)
            reversed_axis = _axis_cos(info["axis"][1], d) < 0
            if reversed_axis:
                lo, up = -up, -lo
            info["lower"], info["upper"] = lo, up
            via = f"; {lj['carried']}" if lj.get("carried") else ""
            info["limit_source"] = (
                f"limit mate {mate} carried"
                f"{' (axis reversed)' if reversed_axis else ''}{via}")
            say(f"      limits {parent}->{child}: {lo} .. {up} from "
                f"{info['limit_source']}")
            break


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
    axes = [info["axis"] for info in edge_info.values()
            if info["type"] in ("revolute", "continuous")
            and info.get("axis") is not None]
    listed = {frozenset(k) for k in edge_info}
    by_name = {c.name: c for c in comps}
    hinges = [(parent, info["axis"]) for (_child, parent), info
              in sorted(edge_info.items())
              if info["type"] in ("revolute", "continuous")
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
            if (abs(along) <= _PIN_REACH
                    and np.linalg.norm(v - along * d) <= _BEARING_RADIAL_TOL):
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
        a, b = sorted(key)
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
        a, b = sorted(key)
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
            found[n] = min(others, key=lambda m: (float(np.linalg.norm(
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
    for child, parent in parent_of.items():
        info = edge_info.get((child, parent), {"type": "fixed", "axis": None})
        if child in anchor_frames:
            anchor[child] = np.asarray(anchor_frames[child], float).copy()
            continue
        if info["type"] in (*_MOVABLE_TYPES, "planar") \
                and info.get("axis") is not None:
            pt, d = info["axis"]
            # The SolidWorks concentric-mate axis point (verified to match SW
            # exactly), only slid ALONG the axis onto the contact plane when
            # a perpendicular coincident mate gives one.  Not projected onto
            # the part origin -- that is misleading for parts whose origin is
            # off their geometry.  An axis_point from the joint config is
            # used as written.
            if (info["type"] in ("revolute", "continuous")
                    and not info.get("axis_point_given")):
                pt = _contact_point_on_axis(
                    adjacency.get(frozenset((child, parent)), {}), pt, d)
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
        rec = adjacency.get(frozenset((child, parent)), {})
        jtype = info["type"]
        axis = lower = upper = sw_pt = sw_dir = None
        axis_for_config = False
        if jtype in (*_MOVABLE_TYPES, "planar"):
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
        movable = jtype in ("revolute", "continuous", "prismatic")
        joint_name = _edge_joint_id(info, pa.link_name, ch.link_name)
        joints.append(Joint(
            name=joint_name,
            parent=pa.link_name, child=ch.link_name, jtype=jtype,
            xyz=xyz, rpy=rpy, axis=axis, lower=lower, upper=upper,
            effort=info.get("effort") if movable else None,
            velocity=info.get("velocity") if movable else None,
            dynamics=info.get("dynamics") if movable else None,
            safety=info.get("safety") if movable else None,
            calibration=info.get("calibration") if movable else None,
            mate_types=rec.get("types", []),
            mimic=info.get("mimic") if jtype not in ("planar", "floating") else None,
            sw_axis_point=sw_pt, sw_axis_dir=sw_dir,
            axis_follows_child=bool(info.get("axis_follows_child")),
            sense_reversed=bool(info.get("sense_reversed")),
            row=info.get("row"),
            identity=(info.get("identity")
                      or JointIdentity(pa.link_name, ch.link_name,
                                       info.get("name") or None)),
            axis_for_config=axis_for_config,
            config_axis_point=([round(float(x), 9)
                                for x in anchor[child][:3, 3]]
                               if axis_for_config else None),
            geo_note=info.get("note")))
    return joints


def build_tree(comps, adjacency, base, directed=None, root_rpy=None,
               root_z_offset=0.0, root_xyz=None, closures_out=None,
               anchor_frames=None, anchors_out=None, up_axis="y"):
    if directed:
        parent_of, edge_info = _config_parent_map(comps, adjacency, base,
                                                  directed)
    else:
        parent_of, edge_info = _auto_parent_map(comps, adjacency, base)
        _auto_mimic(comps, adjacency, parent_of, edge_info)
        _auto_loop_mimic(comps, adjacency, parent_of, edge_info, base)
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


# ====================================================================
# Extraction (SolidWorks, slow) <-> serializable GraphState
# ====================================================================

def extract_graph(doc, robot_name, source_assembly, progress=None,
                  part_coordinate_systems_out=None,
                  part_frames_scanned=None):
    """SolidWorks -> internal (comps, adjacency, ground).

    Extracts ALL (non-suppressed) components and their mate graph.  Exclusion
    of parts is a BUILD-time decision, so nothing is excluded here.  Mesh files
    are filled in later (by mesh.export_meshes) before serializing.
    ``progress(link_name)`` is forwarded per component (see
    :func:`extract_components`), as are ``part_coordinate_systems_out`` and
    ``part_frames_scanned``."""
    comps = extract_components(
        doc, progress=progress,
        part_coordinate_systems_out=part_coordinate_systems_out,
        part_frames_scanned=part_frames_scanned)
    # DOF-folder mode: if the top assembly marks its real joints in a 'dof' mate
    # folder, switch on the whitelist for this whole extraction (top + subgraphs).
    global _DOF_ACTIVE
    _DOF_ACTIVE, _ = read_dof_edges(doc, {c.name for c in comps})
    if _DOF_ACTIVE:
        print(f"      DOF-folder mode ON (mate folder '{DOF_FOLDER_NAME}'): only "
              f"its mates become joints; everything else is welded fixed")
    adjacency, ground = build_mate_graph(doc, comps)
    mated = set()
    for key in adjacency:
        mated.update(key)
    for c in comps:
        if c.name not in mated and c.name not in ground:
            print(f"      WARN: '{c.name}' has NO mates in the top-level "
                  f"assembly -- the build welds it FIXED to the base unless "
                  f"it is a mirror/pattern copy of a mated part "
                  f"(check for suppressed/lightweight mates)")
    _warn_unsolved_mates(comps, adjacency)
    return comps, adjacency, ground


def _document_features(doc):
    """Return every feature owned by ``doc``, with a legacy fallback.

    ``FeatureManager.GetFeatures(False)`` is also what the official
    SolidWorks URDF Exporter uses to populate its reference-geometry lists.  A
    few test doubles and older COM wrappers do not expose FeatureManager, so
    retain the top-level linked-list traversal as a fallback.
    """
    manager = as_iface(safe_prop(doc, "FeatureManager"), "IFeatureManager")
    features = safe_call(manager, "GetFeatures", False) if manager else None
    if features is not None:
        return [as_iface(feature, "IFeature") for feature in list(features)]

    out = []
    feat = safe_call(doc, "FirstFeature")
    guard = 0
    while feat is not None and guard < 100000:
        guard += 1
        fi = as_iface(feat, "IFeature")
        out.append(fi)
        feat = safe_call(fi, "GetNextFeature")
    return out


def _sw2urdf_attribute_string(attribute, parameter_name):
    """String value of one attribute parameter, or None."""
    parameter_obj = safe_call(attribute, "GetParameter", parameter_name)
    parameter = as_iface(parameter_obj, "IParameter")
    value = safe_call(parameter, "GetStringValue")
    if isinstance(value, (tuple, list)):
        value = next((x for x in value if x), None)
    if value is None:
        return None
    try:
        return str(value)
    except Exception:
        return None


def _sw2urdf_attribute_payload_xml(attribute):
    """Best-effort extraction of the SW2URDF attribute payload XML."""
    return _sw2urdf_attribute_string(attribute, "data")


def _version_key(text):
    """Sort key for a dotted version string; unreadable versions sort first."""
    try:
        return tuple(int(part) for part in str(text).strip().split("."))
    except ValueError:
        return ()


# The SW2URDF attribute names, in the order the add-in looks them up
# (ConfigurationSerialization.cs).
_SW2URDF_ATTRIBUTE_NAMES = (
    "URDF Export Configuration (v1.4)",
    "URDF Export Configuration (v1.3)",
    "URDF Export Configuration",
)


def _find_sw2urdf_attribute(features):
    """Return ``(marker, payload_xml)`` for the attribute the add-in reads.

    Like the add-in, only ``Attribute`` features are looked at and they are
    matched by the attribute's own name, not the feature's: the add-in's
    feature-tree folder carries the attribute name, and the attribute feature
    itself need not.  An assembly can keep several of these attributes (the
    add-in leaves the old entry when it saves in a newer format); the first
    name found in ``_SW2URDF_ATTRIBUTE_NAMES`` order wins.
    """
    found = {}
    unnamed = []
    for fi in features:
        if safe_call(fi, "GetTypeName2") != "Attribute":
            continue
        attribute = as_iface(
            safe_call(fi, "GetSpecificFeature2"), "IAttribute")
        name = str(safe_call(attribute, "GetName") or "")
        if name in _SW2URDF_ATTRIBUTE_NAMES:
            found.setdefault(name, attribute)
        else:
            unnamed.append(attribute)
    for name in _SW2URDF_ATTRIBUTE_NAMES:
        if name in found:
            payload = _sw2urdf_attribute_payload_xml(found[name])
            if payload is None:
                print("      WARN: SW2URDF marker found but attribute payload "
                      "could not be read")
            return name, payload
    return _find_sw2urdf_attribute_by_parameters(unnamed)


def _find_sw2urdf_attribute_by_parameters(attributes):
    """Fallback for an add-in attribute whose own name is generic.

    An assembly saved by the add-in can keep the configuration in an
    attribute named ``Default``; only its feature-tree folder carries the
    configuration name.  Such an attribute is recognised by the parameters
    the add-in writes: ``data`` and ``exporterVersion``.  The highest
    ``exporterVersion`` wins, and the marker is the name the add-in would
    have given that version.
    """
    best = None
    for attribute in attributes:
        version = _sw2urdf_attribute_string(attribute, "exporterVersion")
        if version is None:
            continue
        payload = _sw2urdf_attribute_payload_xml(attribute)
        if not payload:
            continue
        key = _version_key(version)
        if best is None or key > best[0]:
            best = (key, version.strip(), payload)
    if best is None:
        return None, None
    _key, version, payload = best
    marker = f"URDF Export Configuration (v{version})"
    if marker not in _SW2URDF_ATTRIBUTE_NAMES:
        marker = _SW2URDF_ATTRIBUTE_NAMES[-1]
    return marker, payload


def extract_sw2urdf_attribute(doc):
    """Return ``(marker, payload_xml)`` for the SW2URDF attribute feature.

    ``(None, None)`` when the document carries no ``URDF Export
    Configuration`` attribute.  Kept separate from the frame readers so the
    frame-refresh path can update the marker without going through them.
    """
    return _find_sw2urdf_attribute(_document_features(doc))


def resolve_sw2urdf_pids(doc, payload_xml):
    """{stored PID name: current component Name2} for the SW2URDF payload.

    The add-in finds a link's components by persistent ID, which survives a
    rename or a component replaced in place; the name recorded inside the ID
    does not.  Each ID is resolved here through SolidWorks, as the add-in
    does, so the build can match the component the ID means now.  An ID
    SolidWorks cannot resolve is left out (the stored name is used, and the
    build says when that fails).
    """
    if not payload_xml:
        return {}
    import pythoncom
    import win32com.client.dynamic
    from win32com.client import VARIANT

    from .sw2urdf_import import component_pid_blobs

    # Late-bound on purpose: the typed IModelDocExtension wrapper turns the
    # out ErrorCode into a return value and rejects the by-reference VARIANT
    # the late-bound call needs ("Parameter not optional" without it).
    extension = safe_prop(doc, "Extension")
    if extension is None:
        return {}
    ole = getattr(extension, "_oleobj_", None)
    if ole is not None:
        extension = win32com.client.dynamic.Dispatch(ole)
    out = {}
    unresolved = 0
    failure = None
    for raw, names in component_pid_blobs(payload_xml):
        if not names:
            continue
        err = VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, 0)
        try:
            obj = extension.GetObjectByPersistReference3(
                VARIANT(pythoncom.VT_ARRAY | pythoncom.VT_UI1, raw), err)
        except Exception as exc:
            obj = None
            failure = failure or exc
        current = safe_prop(obj, "Name2") if obj is not None else None
        if not current:
            unresolved += 1
            continue
        for name in names:
            out[name] = str(current)
    renamed = sorted((k, v) for k, v in out.items()
                     if k.split("@", 1)[0] != v.split("/", 1)[0])
    if renamed:
        print(f"      SW2URDF: {len(renamed)} component(s) renamed or replaced "
              "since the configuration was saved: "
              + ", ".join(f"{k.split('@', 1)[0]} -> {v}" for k, v in renamed[:8])
              + (" ..." if len(renamed) > 8 else ""))
    if unresolved:
        print(f"      WARN: SW2URDF: {unresolved} component ID(s) in the "
              "configuration resolve to no component; their stored names "
              "are used" + (f" (SolidWorks: {failure!r})" if failure else ""))
    return out


def extract_reference_geometry(doc):
    """Return reference geometry and SW2URDF marker data in one feature walk.

    Returns
    -------
    tuple
        ``(coordinate_systems, reference_axes, sw2urdf_marker,
        sw2urdf_config_xml)``.
    """
    coordinate_systems = []
    reference_axes = []
    features = _document_features(doc)
    sw2urdf_marker, sw2urdf_config_xml = _find_sw2urdf_attribute(features)

    extension = as_iface(
        safe_prop(doc, "Extension"), "IModelDocExtension")
    for fi in features:
        name = str(safe_prop(fi, "Name") or "")
        kind = safe_call(fi, "GetTypeName2")
        if kind == "CoordSys":
            data = None
            accessed = False
            try:
                transform = safe_call(
                    extension, "GetCoordinateSystemTransformByName", name)
                data = as_iface(safe_call(fi, "GetDefinition"),
                                "ICoordinateSystemFeatureData")
                if data is not None:
                    # SolidWorks' examples access the feature selections before
                    # reading Transform (and OriginEntity needs them too).  Some
                    # releases return the transform without this call, but use
                    # the documented path here.
                    accessed = bool(safe_call(
                        data, "AccessSelections", doc, None))
                if transform is None and data is not None:
                    transform = safe_prop(data, "Transform")
                if transform is None:
                    raise ValueError("coordinate system has no Transform")
                document_from_frame = transform_to_matrix(transform.ArrayData)
                coordinate_systems.append(CoordinateSystemState(
                    name=name,
                    document_from_frame=[
                        float(x) for x in document_from_frame.flatten()
                    ],
                    owner_component=(_coordsys_owner_component(data, doc)
                                     if accessed else None)))
            except Exception as e:
                print(f"      WARN: coordinate system {name!r} could not be "
                      f"read: {e!r}")
            finally:
                if accessed:
                    safe_call(data, "ReleaseSelectionAccess")
        elif kind == "RefAxis":
            try:
                axis = as_iface(safe_call(fi, "GetSpecificFeature2"), "IRefAxis")
                params = np.asarray(
                    list(safe_call(axis, "GetRefAxisParams") or []), float)
                if params.size < 6:
                    raise ValueError("reference axis has no start/end points")
                start = params[:3]
                end = params[3:6]
                direction = start - end
                norm = float(np.linalg.norm(direction))
                if norm <= 1e-12:
                    raise ValueError("reference axis direction is degenerate")
                reference_axes.append(ReferenceAxisState(
                    name=name,
                    document_point=[float(x) for x in start],
                    document_direction=[float(x) for x in direction / norm],
                ))
            except Exception as e:
                print(f"      WARN: reference axis {name!r} could not be "
                      f"read: {e!r}")

    if coordinate_systems:
        print("      coordinate systems: " +
              ", ".join(repr(c.name) for c in coordinate_systems))
    if reference_axes:
        print("      reference axes: " +
              ", ".join(repr(axis.name) for axis in reference_axes))
    if sw2urdf_marker is not None:
        print(f"      SW2URDF marker: {sw2urdf_marker!r}")
    return (coordinate_systems, reference_axes,
            sw2urdf_marker, sw2urdf_config_xml)


def _coordsys_owner_component(data, doc):
    """Name2 of the component the coordinate system's ORIGIN selection belongs
    to, or None.

    In an assembly a coordinate system is normally built on a component's
    vertex/edge, and ``IEntity.GetComponent`` names that component -- which is
    the link the frame is meant to travel with.  A frame built on the
    assembly's own origin/planes has no owning component (returns None), and so
    does every frame in a part document (the part itself is the owner).
    Requires ``AccessSelections`` to have been called on ``data`` already.
    """
    try:
        entity = safe_prop(data, "OriginEntity")
        if entity is None:
            return None
        comp = safe_call(as_iface(entity, "IEntity"), "GetComponent")
        if comp is None:
            return None
        name = safe_prop(as_iface(comp, "IComponent2"), "Name2")
        return str(name) if name else None
    except Exception as e:
        print(f"      WARN: coordinate system owner lookup failed: {e!r}")
        return None


def extract_coordinate_systems(doc, owners=False):
    """Return named ``CoordSys`` features in the owning document frame.

    Use the same ``GetCoordinateSystemTransformByName`` result as the official
    SolidWorks URDF Exporter and store it in the same column-vector convention
    as ``ComponentState.world``.  Keeping both sources in one CAD-frame
    convention lets the existing root-relative transform path handle them.

    ``ICoordinateSystemFeatureData.Transform`` is retained as a fallback for
    COM wrappers that do not expose ``IModelDocExtension``.

    ``owners=True`` (ASSEMBLY documents only) additionally records WHICH
    component each frame's origin was built on -- the link an assembly-level
    frame belongs to (see :func:`_coordsys_owner_component`).  It costs an
    ``AccessSelections`` round trip per frame, so the transform-only fast path
    stays the default: in a PART document the part itself is the owner, and
    there is nothing to look up.
    """
    out = []
    extension = as_iface(
        safe_prop(doc, "Extension"), "IModelDocExtension")
    for fi in _document_features(doc):
        if safe_call(fi, "GetTypeName2") == "CoordSys":
            name = safe_prop(fi, "Name") or ""
            data = None
            accessed = False
            try:
                transform = safe_call(
                    extension, "GetCoordinateSystemTransformByName", name)
                if transform is None or owners:
                    data = as_iface(safe_call(fi, "GetDefinition"),
                                    "ICoordinateSystemFeatureData")
                    # SolidWorks' examples access the feature selections before
                    # reading Transform (and OriginEntity needs them too).  Some
                    # releases return the transform without this call, but use
                    # the documented path here.
                    accessed = bool(safe_call(
                        data, "AccessSelections", doc, None))
                if transform is None and data is not None:
                    transform = safe_prop(data, "Transform")
                if transform is None:
                    raise ValueError("coordinate system has no Transform")
                document_from_frame = transform_to_matrix(transform.ArrayData)
                out.append(CoordinateSystemState(
                    name=str(name),
                    document_from_frame=[
                        float(x) for x in document_from_frame.flatten()
                    ],
                    owner_component=(_coordsys_owner_component(data, doc)
                                     if accessed else None)))
            except Exception as e:
                print(f"      WARN: coordinate system {name!r} could not be "
                      f"read: {e!r}")
            finally:
                if accessed:
                    safe_call(data, "ReleaseSelectionAccess")
    if out:
        print("      coordinate systems: " +
              ", ".join(repr(c.name) for c in out))
    return out


def extract_reference_axes(doc):
    """Return named top-level ``RefAxis`` features in the document frame.

    ``IRefAxis.GetRefAxisParams`` returns ``start + end``.  The official
    SolidWorks URDF Exporter computes ``start - end`` before localizing the
    vector into the selected reference coordinate system, so preserve that
    direction convention for compatible collapsed-joint output.
    """
    out = []
    for fi in _document_features(doc):
        if safe_call(fi, "GetTypeName2") != "RefAxis":
            continue
        name = str(safe_prop(fi, "Name") or "")
        try:
            axis = as_iface(safe_call(fi, "GetSpecificFeature2"), "IRefAxis")
            params = np.asarray(
                list(safe_call(axis, "GetRefAxisParams") or []), float)
            if params.size < 6:
                raise ValueError("reference axis has no start/end points")
            start = params[:3]
            end = params[3:6]
            direction = start - end
            norm = float(np.linalg.norm(direction))
            if norm <= 1e-12:
                raise ValueError("reference axis direction is degenerate")
            out.append(ReferenceAxisState(
                name=name,
                document_point=[float(x) for x in start],
                document_direction=[float(x) for x in direction / norm],
            ))
        except Exception as e:
            print(f"      WARN: reference axis {name!r} could not be "
                  f"read: {e!r}")
    if out:
        print("      reference axes: " +
              ", ".join(repr(axis.name) for axis in out))
    return out


def extract_part_graph(doc, robot_name, part_path):
    """A single ``.SLDPRT`` -> the same ``(comps, adjacency, ground)`` triple
    ``extract_graph`` returns, but with exactly ONE component and no mates.

    A lone part has no assembly structure to infer a kinematic tree from, so the
    result is a trivial one-link robot: the part itself, at the identity pose in
    its own frame, carrying its SolidWorks-native mass/COM/inertia.  The build
    then emits a 1-link, 0-joint URDF -- useful for a static prop / environment
    object / single rigid body you want in a simulator with an accurate inertial.
    ``adjacency`` is empty and the sole component is its own ground (the base)."""
    # _read_part_props guards every COM call in try/except, so pass the raw doc
    # straight in -- an unguarded as_iface() here would import win32com and blow
    # up the cross-platform unit test on macOS/Linux (there is no SolidWorks).
    material, density, sw, appearance = _read_part_props(doc)
    sw = sw or {}
    ln = safe_name(os.path.splitext(os.path.basename(part_path))[0])
    comp = Component(
        name=ln, link_name=ln, part_path=part_path,
        is_subassembly=False, world=np.eye(4), fixed=True, dof=0,
        material=material, density=density, appearance=appearance,
        sw_mass=sw.get("mass"), sw_com=sw.get("com"),
        sw_inertia=sw.get("inertia"))
    return [comp], {}, [comp.name]


def _axis_meets_own_part(comp, point, direction, radius, pkg_dir, cache):
    """Whether a mate axis passes through ``comp``'s own mesh in its saved pose.

    A CONCENTRIC entity is a cylinder face of its owner part, so wherever the
    part really sits, the mate's axis runs through the part.  If, in the saved
    pose, the axis crosses the part's mesh bounds (padded by the hole
    radius), some feature of the part is on the axis: the pose is consistent
    with the mate.

    Parameters
    ----------
    comp : Component
        The mate's owner instance.
    point, direction : array_like
        The mate axis in world coordinates.
    radius : float | None
        The entity's cylinder radius (m).
    pkg_dir : str | None
        The package directory ``comp.mesh_file`` is relative to.
    cache : dict
        Loaded meshes by ``mesh_file``, shared between calls.

    Returns
    -------
    bool | None
        None when the part has no readable mesh.
    """
    if pkg_dir is None or not comp.mesh_file:
        return None
    from .screws import _load_mesh

    try:
        mesh = _load_mesh(pkg_dir, comp.mesh_file, cache)
    except Exception as e:
        print(f"      WARN: could not read {comp.mesh_file!r} to check "
              f"'{comp.name}' against its mate axis ({e!r})")
        cache[comp.mesh_file] = None
        return None
    if mesh is None or not len(getattr(mesh, "vertices", ())):
        return None
    inv = np.linalg.inv(np.asarray(comp.world, float))
    p = inv[:3, :3] @ np.asarray(point, float) + inv[:3, 3]
    d = inv[:3, :3] @ np.asarray(direction, float)
    pad = max(float(radius or 0.0), _OWN_PART_PAD)
    lo = np.asarray(mesh.bounds[0], float) - pad
    hi = np.asarray(mesh.bounds[1], float) + pad
    # the infinite line p + t d against the box, one slab per axis
    t_in, t_out = -np.inf, np.inf
    for k in range(3):
        if abs(d[k]) < 1e-12:
            if p[k] < lo[k] or p[k] > hi[k]:
                return False
            continue
        t1, t2 = sorted(((lo[k] - p[k]) / d[k], (hi[k] - p[k]) / d[k]))
        t_in, t_out = max(t_in, t1), min(t_out, t2)
    return bool(t_in <= t_out)


# how far outside its mesh bounds a mate axis may pass and still count as
# going through the part (m): tessellation, and a hole at the very edge
_OWN_PART_PAD = 0.001


def _warn_unsolved_mates(comps, adjacency, pkg_dir=None):
    """Flag components whose saved pose ignores a CONCENTRIC mate.

    SolidWorks keeps the mate's entity axis at the SOLVED location even when
    the mate is suppressed/erroring, while the component transform stays at
    the last-dragged position.  Distance from a part's origin to a mate axis
    is meaningless in absolute terms (a long arm is mated at its tip), so
    compare INSTANCES of the same part in the same mate pattern: when some
    sit on their axis and a sibling sits decimetres off, the sibling's mate
    is not being solved.

    Instances of one part can also be mated through DIFFERENT features (two
    levers pinned one through each end), which looks the same.  With
    ``pkg_dir`` the outlier's own mesh decides: when the mate axis passes
    through the part in its saved pose (see :func:`_axis_meets_own_part`),
    a feature of the part sits on the axis and the instance is not flagged.

    Only a mate a component owns itself is judged.  A mate owned by a part
    inside a sub-assembly instance measures that part, which sits anywhere
    in the instance: the instance origin's distance to the axis says
    nothing about whether the mate is solved, and moving the instance would
    move every part in it."""
    pos = {c.name: c.world[:3, 3] for c in comps}
    by_name = {c.name: c for c in comps}
    meshes = {}
    path_of = {c.name: c.part_path for c in comps}
    # (owner part_path, partner part_path) -> [(owner instance, offset)]
    pattern = {}
    for key, rec in adjacency.items():
        a, b = tuple(key)
        for g in rec.get("mates", []):
            if g.get("type") != "CONCENTRIC":
                continue
            radii = list(g.get("radii") or [])
            for i, (owner, p, d) in enumerate(zip(g.get("owners", []),
                                                  g.get("points", []),
                                                  g.get("dirs", []))):
                radius = radii[i] if i < len(radii) else None
                top = _top_level(owner) if owner else None
                if top not in pos or owner != top:
                    continue
                dvec = np.asarray(d, float)
                if np.linalg.norm(dvec) < 1e-9:
                    continue
                off = float(np.linalg.norm(np.cross(
                    pos[top] - np.asarray(p, float), dvec)))
                partner = b if top == a else a
                sig = (path_of.get(top), path_of.get(partner))
                per = pattern.setdefault(sig, {})
                # ONE representative value per owner INSTANCE: its smallest
                # offset.  A single instance legitimately carries several
                # mates at different distances (a cover bolted to two
                # boards) -- comparing those against each other mis-fires.
                if top not in per or off < per[top][0]:
                    per[top] = (off, p, d, radius)
    flagged = {}
    for _sig, per in pattern.items():
        if len(per) < 2:               # needs at least two DISTINCT instances
            continue
        best = min(off for off, _, _, _ in per.values())
        for top, (off, p, d, radius) in per.items():
            if top in flagged:
                continue
            if off > max(10 * best, 0.02) and off - best > 0.02:
                if _axis_meets_own_part(by_name[top], p, d, radius, pkg_dir,
                                        meshes):
                    print(f"      note: '{top}' sits {off*1000:.0f} mm off "
                          f"its CONCENTRIC mate axis while a sibling "
                          f"instance sits at {best*1000:.0f} mm, but the "
                          f"axis runs through its own part -- mated through "
                          f"another feature; keeping its pose")
                    continue
                flagged[top] = (off, best, p, d)
                print(f"      WARN: '{top}' sits {off*1000:.0f} mm off its "
                      f"CONCENTRIC mate axis while a sibling instance sits "
                      f"at {best*1000:.0f} mm -- this mate is likely "
                      f"SUPPRESSED or erroring in SolidWorks; the exported "
                      f"pose is the dragged position")
    return flagged


def _snap_unsolved_mates(comps, adjacency, pkg_dir=None):
    """Repair components whose saved pose ignores their CONCENTRIC mate.

    The mate's entity data remembers the SOLVED location while the saved
    transform is the dragged one (see :func:`_warn_unsolved_mates`).  The
    sibling instances both detect the outlier and license the fix: they show
    at what distance from the mate axis this part family is supposed to sit,
    so translate the outlier perpendicular to the axis until it matches.
    Rotation about the axis is left untouched."""
    flagged = _warn_unsolved_mates(comps, adjacency, pkg_dir=pkg_dir)
    if not flagged:
        return
    by_name = {c.name: c for c in comps}
    # original positions of every OTHER instance of each part, for the
    # collapse guard below (snapshot before any moves)
    same_part_pos = {}
    for c in comps:
        same_part_pos.setdefault(c.part_path, []).append(
            (c.name, c.world[:3, 3].copy()))
    for top, (off, best, p, d) in flagged.items():
        c = by_name.get(top)
        if c is None:
            continue
        pos = c.world[:3, 3]
        p = np.asarray(p, float)
        d = np.asarray(d, float)
        v = p - pos
        perp = v - d * float(d @ v)          # shortest path onto the axis
        if np.linalg.norm(perp) < 1e-12:
            continue
        move = perp * (1.0 - best / max(off, 1e-12))
        new_pos = pos + move
        # GUARD: the snap must not stack this part onto a SIBLING instance.
        # The same part is sometimes used in different roles (e.g. a finger
        # part as both the proximal AND the middle phalanx); the proximal one
        # legitimately sits the inter-joint distance off the shared mate axis,
        # so the "sibling sits at 0 mm" outlier test mis-fires and would snap
        # it right on top of its neighbour.  A genuine suppressed-mate repair
        # snaps to an EMPTY axis location, never onto another instance -- so if
        # the target coincides with a sibling, keep the exported pose instead.
        clash = min((float(np.linalg.norm(new_pos - q))
                     for nm, q in same_part_pos.get(c.part_path, [])
                     if nm != top), default=np.inf)
        if clash < 0.003:                    # 3 mm: a clear overlap, not a repair
            print(f"      skipped auto-correct of '{top}': snapping "
                  f"{np.linalg.norm(move)*1000:.1f} mm would stack it on a "
                  f"sibling instance (same part in a different role) -- "
                  f"keeping the exported pose")
            continue
        c.world[:3, 3] = new_pos
        print(f"      auto-corrected '{top}': moved {np.linalg.norm(move)*1000:.1f} mm "
              f"onto its mate-solved axis (matching sibling instances)")


def _component_states(comps):
    return [ComponentState(
            name=c.name, link_name=c.link_name, part_path=c.part_path,
            is_subassembly=c.is_subassembly,
            world=[float(x) for x in c.world.flatten()],
            fixed=c.fixed, dof=c.dof, mesh_file=c.mesh_file,
            material=c.material, density=c.density,
            appearance=getattr(c, "appearance", None),
            color=getattr(c, "color", None),
            sw_mass=c.sw_mass, sw_com=c.sw_com, sw_inertia=c.sw_inertia,
            sw_mass_overridden=c.sw_mass_overridden,
            mass_inherited_from=getattr(c, "mass_inherited_from", None),
            mass_target=c.mass_target,
            configuration=getattr(c, "configuration", None),
            solving=getattr(c, "solving", None))
            for c in comps]


def _mate_edges(adjacency):
    edges = []
    for key, rec in adjacency.items():
        a, b = tuple(key)
        ax = rec.get("axis")
        mates = [MateGeo(**g) for g in rec.get("mates", [])] or None
        edges.append(MateEdge(
            a=a, b=b, types=list(rec.get("types", [])),
            axis_point=([float(x) for x in ax[0]] if ax is not None else None),
            axis_dir=([float(x) for x in ax[1]] if ax is not None else None),
            mates=mates, force_fixed=bool(rec.get("force_fixed", False))))
    return edges


def to_graph_state(comps, adjacency, ground, robot_name, source_assembly,
                   assembly_mesh=None, subassemblies=None, deep_worlds=None,
                   hidden=None, limit_joints=None, coordinate_systems=None,
                   subassembly_coordinate_systems=None, reference_axes=None,
                   sw2urdf_marker=None, sw2urdf_config_xml=None,
                   part_coordinate_systems=None, configuration=None,
                   configurations=None, subassembly_limit_joints=None,
                   deep_solving=None, subassembly_configurations=None):
    subs = {}
    for path, (scomps, sadj, sground) in (subassemblies or {}).items():
        subs[path] = SubGraph(configuration=(subassembly_configurations or {})
                              .get(path),
                              components=_component_states(scomps),
                              edges=_mate_edges(sadj),
                              ground=sorted(sground),
                              coordinate_systems=list(
                                  (subassembly_coordinate_systems or {})
                                  .get(path, [])),
                              limit_joints=[
                                  LimitJoint(**j) for j in
                                  (subassembly_limit_joints or {})
                                  .get(path, [])])
    return GraphState(robot_name=robot_name, source_assembly=source_assembly,
                      components=_component_states(comps),
                      edges=_mate_edges(adjacency), ground=sorted(ground),
                      assembly_mesh=assembly_mesh,
                      coordinate_systems=list(coordinate_systems or []),
                      part_coordinate_systems={
                          k: list(v) for k, v in
                          (part_coordinate_systems or {}).items() if v},
                      reference_axes=list(reference_axes or []),
                      sw2urdf_marker=sw2urdf_marker,
                      sw2urdf_config_xml=sw2urdf_config_xml,
                      subassemblies=subs,
                      deep_worlds=deep_worlds or {}, hidden=hidden or [],
                      deep_solving=deep_solving or {},
                      limit_joints=[LimitJoint(**j) for j in
                                    (limit_joints or [])],
                      configuration=configuration,
                      configurations=list(configurations or []),
                      source=_solidworks_source())


def _solidworks_source():
    from .. import __version__
    return SourceInfo(cad="solidworks", extractor=f"sw2robot {__version__}")


def capture_deep_worlds(doc, solving_out=None):
    """(worlds, hidden): full Name2 -> 16-float ROOT-frame transform for
    EVERY component at every depth (GetComponents(False) returns the
    flattened tree), plus the names of components that are HIDDEN.  Records
    the AS-POSED state, so flexible sub-assembly instances keep their own
    internal poses.  Hidden components are omitted from the build, like
    SolidWorks omits them from rendering, except a hidden part a visible
    part's only joint hangs on: that one is kept as a frame-only link (see
    :func:`_hidden_anchors`).

    ``solving_out``, a dict, receives the Solve as mode of every NESTED
    sub-assembly as the root assembly solves it (see
    ``GraphState.deep_solving``): an assembly can set an instance it places
    apart from the default in the instance's parent document."""
    out, hidden = {}, []
    for c in list(safe_call(doc, "GetComponents", False) or []):
        ct = as_iface(c, "IComponent2")
        name = safe_prop(ct, "Name2")
        if not name:
            continue
        if solving_out is not None and "/" in name and str(
                safe_prop(ct, "GetPathName") or "").lower().endswith(".sldasm"):
            mode = _component_solving(ct)
            if mode is not None:
                solving_out[name] = mode
        if not safe_prop(ct, "Visible"):
            hidden.append(name)
        td = safe_prop(ct, "Transform2")
        try:
            world = transform_to_matrix(td.ArrayData)
        except Exception:
            continue
        out[name] = [float(x) for x in world.flatten()]
    if hidden:
        print(f"      {len(hidden)} HIDDEN components recorded")
    return out, hidden


def _subgraph_doc(ct, path, sw, opened_docs):
    """The document of a sub-assembly: the one the parent resolved, else a
    throwaway copy (added to ``opened_docs``); None, with a warning, when
    there is neither."""
    md = safe_call(ct, "GetModelDoc2") if ct is not None else None
    if md is None and sw is not None:
        try:
            md = sw.open_copy(path)
            opened_docs.append(md)
        except Exception as e:
            raise_if_dead(e, "opening a sub-assembly", path)
            print(f"      WARN: cannot open sub-assembly "
                  f"{os.path.basename(path)}: {e!r}")
            return None
    if md is None:
        print(f"      WARN: no document for sub-assembly "
              f"{os.path.basename(path)}; internals not extracted")
    return md


def _show_subgraph_config(md, path, cfg):
    """Show the configuration an instance references; whether it was asked
    for without an error.

    The file may be SAVED on a different one, where the children reference
    other configs of their own parts (a hinge clevis plate becomes a 22 mm
    spacer) or are suppressed -- reading the saved-active state then extracts
    the wrong internals."""
    try:
        as_iface(md, "IModelDoc2").ShowConfiguration2(cfg)
    except Exception as e:
        raise_if_dead(e, f"switching to configuration {cfg!r}", path)
        print(f"      WARN: could not switch {os.path.basename(path)} to "
              f"configuration {cfg!r}: {e!r}")
        return False
    return True


def _read_subgraph(md, key, out, progress=None, coordinate_systems_out=None,
                   part_coordinate_systems_out=None, part_frames_scanned=None,
                   limit_joints_out=None, known_props=None):
    """Read the internals ``md`` shows into ``out[key]``; return the
    sub-assemblies among them, as ``(part_path, component, configuration)``."""
    path, config = split_subgraph_key(key)
    subcomps = extract_components(
        md, progress=progress,
        part_coordinate_systems_out=part_coordinate_systems_out,
        part_frames_scanned=part_frames_scanned, known_props=known_props)
    subadj, subground = build_mate_graph(md, subcomps)
    out[key] = (subcomps, subadj, subground)
    if coordinate_systems_out is not None:
        coordinate_systems_out[key] = extract_coordinate_systems(
            md, owners=True)
    if limit_joints_out is not None:
        limit_joints_out[key] = extract_limit_joints(md, subcomps)
    print(f"      sub-assembly {os.path.basename(path)}"
          f"{f' ({config})' if config else ''}: "
          f"{len(subcomps)} children, {len(subadj)} internal mate pairs")
    live = {}
    for c in list(safe_call(md, "GetComponents", True) or []):
        ct = as_iface(c, "IComponent2")
        live[safe_prop(ct, "Name2")] = ct
    return [(sc.part_path, live.get(sc.name),
             getattr(sc, "configuration", None))
            for sc in subcomps if instanced_file(sc)]


def extract_subgraphs(doc, comps, sw=None, progress=None,
                      coordinate_systems_out=None,
                      part_coordinate_systems_out=None,
                      part_frames_scanned=None,
                      limit_joints_out=None, configurations_out=None,
                      others_out=None):
    """{part_path: (comps, adjacency, ground)} for every unique sub-assembly
    appearing in ``comps``, RECURSIVELY (each sub-assembly's own internals in
    its own local frame), each in the configuration its first instance
    references.  Prefers the in-memory doc the parent resolved;
    falls back to opening a throwaway copy.  ``progress(link_name)`` is
    forwarded per child component (see :func:`extract_components`) so the load
    indicator shows which part is being read.  ``limit_joints_out``, when
    given, receives ``{part_path: [limit joint spec, ...]}`` for the limit
    mates authored inside each sub-assembly (see :func:`extract_limit_joints`);
    ``configurations_out`` receives ``{part_path: configuration}``, and
    ``others_out`` the ``(part_path, component, configuration)`` of each
    instance in another configuration, for
    :func:`extract_other_configurations`."""
    live = {}
    for c in list(safe_call(doc, "GetComponents", True) or []):
        ct = as_iface(c, "IComponent2")
        live[safe_prop(ct, "Name2")] = ct

    out = {}
    out_cfg = {}
    opened_docs = []
    work = [(c.part_path, live.get(c.name),
             getattr(c, "configuration", None))
            for c in comps if instanced_file(c)]
    while work:
        path, ct, cfg = work.pop(0)
        if not path:
            continue
        if path in out:
            if (others_out is not None and cfg and out_cfg.get(path)
                    and out_cfg[path] != cfg):
                others_out.append((path, ct, cfg))
            continue
        md = _subgraph_doc(ct, path, sw, opened_docs)
        if md is None:
            continue
        if cfg and _show_subgraph_config(md, path, cfg):
            out_cfg[path] = cfg
        work += _read_subgraph(
            md, path, out, progress=progress,
            coordinate_systems_out=coordinate_systems_out,
            part_coordinate_systems_out=part_coordinate_systems_out,
            part_frames_scanned=part_frames_scanned,
            limit_joints_out=limit_joints_out)
    if sw is not None:
        for md in opened_docs:
            sw.close_doc(md)
    if configurations_out is not None:
        configurations_out.update(out_cfg)
    return out


def extract_other_configurations(others, subgraphs, configurations, on_read,
                                 sw=None, comps=(), progress=None,
                                 coordinate_systems_out=None,
                                 part_coordinate_systems_out=None,
                                 part_frames_scanned=None,
                                 limit_joints_out=None):
    """Add to ``subgraphs`` the internals in each further configuration an
    instance references: the children's configurations, poses and suppression
    differ between them.

    Run it when everything else has been read AND exported.  Showing a
    configuration again after another one can rebuild a part without some of
    its features, so what was read in the first configuration must not need it
    again.  For the same reason each configuration is finished (``on_read``
    exports its meshes) before the next one is shown, and a file whose record
    is known in a configuration is not read in it again.

    Parameters
    ----------
    others : list of tuple
        ``others_out`` of :func:`extract_subgraphs`.
    subgraphs : dict
        Its result; gets ``{key: (comps, adjacency, ground)}`` with the keys
        of :func:`~.instance_tree.subgraph_key`.
    configurations : dict
        Its ``configurations_out``; gets the configuration of each new key.
    on_read : callable
        Called with each new key once ``subgraphs`` holds it, and with the
        components in it whose record was read for it.
    sw : SolidWorks, optional
        Opens a copy of a file whose document the parent does not give.
    comps : list of Component
        The top-level components, whose records are known too.
    progress, coordinate_systems_out, part_coordinate_systems_out, \
    part_frames_scanned, limit_joints_out
        As for :func:`extract_subgraphs`.
    """
    from .mesh import active_config  # lazy: mesh imports model back

    known = {}

    def remember(components):
        for c in components:
            if c.part_path:
                known.setdefault(_props_key(c.part_path, c.configuration), c)

    remember(comps)
    for scomps, _adj, _ground in subgraphs.values():
        remember(scomps)
    opened_docs = []
    unread = set()          # keys whose configuration could not be shown
    work = list(others)
    while work:
        path, ct, cfg = work.pop(0)
        if not path or (path in subgraphs
                        and (not cfg or configurations.get(path) in (None, cfg))):
            continue
        # a file met only inside another configuration has no first one yet
        key = subgraph_key(path, cfg) if path in subgraphs else path
        if key in subgraphs or key in unread:
            continue
        md = _subgraph_doc(ct, path, sw, opened_docs)
        if md is None:
            unread.add(key)
            continue
        if cfg:
            shown = _show_subgraph_config(md, path, cfg)
            if key != path and not (shown and active_config(md) == str(cfg)):
                # internals read now would be another configuration's
                unread.add(key)
                print(f"      WARN: {os.path.basename(path)} does not show "
                      f"its configuration {cfg!r}; its instances in it get "
                      f"the internals of {configurations[path]!r}")
                continue
            if shown:
                configurations[key] = cfg
        work += _read_subgraph(
            md, key, subgraphs, progress=progress,
            coordinate_systems_out=coordinate_systems_out,
            part_coordinate_systems_out=part_coordinate_systems_out,
            part_frames_scanned=part_frames_scanned,
            limit_joints_out=limit_joints_out,
            known_props={k: _props_of(c) for k, c in known.items()})
        scomps = subgraphs[key][0]
        fresh = []
        for c in scomps:
            same = known.get(_props_key(c.part_path, c.configuration)) \
                if c.part_path else None
            if same is None:
                fresh.append(c)
            else:
                c.mass_inherited_from = same.mass_inherited_from
        on_read(key, fresh)
        remember(scomps)
    if sw is not None:
        for md in opened_docs:
            sw.close_doc(md)


def _edge_rec(e, lock_rotation=False):
    """MateEdge -> internal adjacency record.

    ``lock_rotation`` applies the CAD's Lock rotation of its concentric
    mates (joint config ``honor_lock_rotation:``, see
    :func:`~.mate_relation.mate_records`)."""
    ax = None
    if e.axis_point and e.axis_dir:
        ax = (np.asarray(e.axis_point, float), np.asarray(e.axis_dir, float))
    return {"types": list(e.types), "axis": ax,
            "mates": mate_records(e.mates, lock_rotation),
            "force_fixed": bool(getattr(e, "force_fixed", False))}


# The key that marks a LOCK record the build made (see _lock_record), not one
# read from a LOCK mate in the CAD (see _cad_lock).
_SYNTHETIC_LOCK = "synthetic_lock"


def _lock_record():
    """Adjacency record of a synthetic LOCK between two parts.  It carries a
    mate record, not just a type string, so the global twist solve sees its
    rows."""
    return {"types": ["LOCK"], "axis": None, _SYNTHETIC_LOCK: True,
            "mates": [{"type": "LOCK", "etypes": [], "points": [],
                       "dirs": [], "radii": [], "owners": []}]}


def _cad_lock(rec):
    """Whether a LOCK mate of the CAD holds a pair (not one the build made).

    Parameters
    ----------
    rec : dict
        The pair's adjacency record.

    Returns
    -------
    bool
    """
    return "LOCK" in (rec.get("types") or []) and not rec.get(_SYNTHETIC_LOCK)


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
            "lower": j.get("lower"),
            "upper": j.get("upper"),
            "axis_point": [float(x) for x in child_origin],
            "axis_dir": axis_dir,
            "mimic": j.get("mimic"),
            "effort": j.get("effort"),
            "velocity": j.get("velocity"),
            "dynamics": j.get("dynamics"),
            "safety": j.get("safety"),
            "calibration": j.get("calibration"),
        })
    # SW2URDF links may bundle several loose components; the main one carries
    # the joint tree and the rest ride along as rigid FIXED children.
    for group in sorted(sw2urdf_groups(swcfg), key=lambda g: g.link):
        out.extend(fixed_rows(group))
    return out


def _sw2urdf_rebind_expanded(comps, directed, adjacency):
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
        hit = resolve_directed(comps, [d], adjacency)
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
    def aliases(comp):
        rec = sw2cfg["links"].get(comp) or {}
        return {str(comp), str(rec.get("link_name") or comp)}

    # named joints only: the unnamed rows tie a link's extra components on
    by_name = {d["name"]: d for d in sw2_directed if d.get("name")}
    bound = {(r["parent"], r["child"]): by_name[r["name"]]
             for r in sw2_raw if r.get("name") in by_name}
    keys = {}
    for (parent, child), new in bound.items():
        for p in aliases(parent):
            for c in aliases(child):
                keys.setdefault((p, c), new)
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
             for t in (*_MOVABLE_TYPES, "planar", "floating")}
    parts = [f"{count['revolute']} revolute"]
    if count["continuous"]:
        parts.append(f"{count['continuous']} continuous")
    parts.append(f"{count['prismatic']} prismatic")
    parts.extend(f"{count[t]} {t}" for t in ("planar", "floating") if count[t])
    parts.append(f"{len(joints) - sum(count.values())} fixed")
    return ", ".join(parts)


def _sw2urdf_merge_directed(sw2_directed, user_directed):
    """Merge user ``joints:`` entries onto the SW2URDF directed tree.

    The generated joints.yaml snapshots the applied tree, so a user entry
    repeating a configured joint (same child, parent and type) contributes
    only its explicit overrides; an entry that RE-WIRES a configured child
    replaces that joint.  Returns ``(directed, replaced_names)``.
    """
    by_child = {d["child"]: dict(d) for d in sw2_directed}
    extra, replaced = [], []
    for u in user_directed:
        s = by_child.get(u["child"])
        if s is None:
            extra.append(u)
            continue
        if u["parent"] == s["parent"] and u.get("type") == s.get("type"):
            for k, v in u.items():
                if k in ("parent", "child", "type") or v is None:
                    continue
                s[k] = v
        else:
            replaced.append(s["name"])
            by_child[u["child"]] = u
    ordered = [by_child[d["child"]] for d in sw2_directed]
    return ordered + extra, replaced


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

    def relation(edge):
        rec = _edge_rec(edge, lock_rotation)
        if strict:
            rec["strict"] = True
            rec["strict_min_radius"] = min_radius
            _bearing_evidence(rec, frozenset((edge.a, edge.b)), hardware,
                              fasteners, turning)
        if welded & {edge.a, edge.b}:
            rec["fastener"] = True
        return mate_relation(rec)

    return relation


def _hidden_anchors(graph, names, hidden, use_limit_joints, *, strict=False,
                    min_radius=None, hardware=None, fasteners=None,
                    turning=(), weld_fasteners=False, lock_rotation=False):
    """Hidden parts to keep as frame-only links because visible parts hang on
    them.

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

    anchors = set()
    locks = set()
    changed = True
    while changed:
        changed = False
        shown = visible | anchors
        loose = [v for v in sorted(visible - held)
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
    return anchors, locks


def from_graph(graph, exclude=None, expand=None, no_expand=None,
               strict_min_radius_cfg=None,
               force_no_expand=None, use_limit_joints=True,
               fasteners=(None, None), weld_fasteners=True, pkg_dir=None,
               hidden_mass=True, policy=None, base_held_out=None,
               check_carried=False, excluded_out=None):
    """GraphState -> (comps, adjacency, ground), applying ``exclude`` and
    expanding sub-assemblies whose internals move (see
    :func:`_expand_subassemblies`).  ``use_limit_joints`` turns the
    LimitDistance/LimitAngle mates -- top-level and inside expanded
    sub-assemblies -- into the slider/hinge on their edge.  ``fasteners``
    is passed to :func:`observed_turning_pairs`.  ``weld_fasteners`` says
    whether the build welds fastener mates fixed, which decides whether a
    hidden fastener can anchor a joint (see :func:`_hidden_anchors`).
    ``pkg_dir`` is the package the meshes are in: the unsolved-mate repair
    reads a part's mesh to tell a copy mated through another feature from
    one whose mate is not solved (see :func:`_warn_unsolved_mates`).
    ``hidden_mass`` counts the weight of an expanded sub-assembly's hidden
    parts, as its SolidWorks mass properties do (see
    :func:`_carry_hidden_mass`).  ``policy`` is the
    :class:`~.representation.RepresentationPolicy` that keeps each
    sub-assembly instance whole or expands it; when it is given,
    ``expand``, ``no_expand``, ``strict_min_radius_cfg`` and
    ``force_no_expand`` are not read. ``base_held_out``
    collects limit mates whose excluded side no mate holds (see
    :func:`_attach_limit_joints`); ``check_carried`` (the tree is
    automatic) carries a limit from an excluded part only onto a joint it
    fits.  ``excluded_out``, a list, receives the instance path of every
    component ``exclude`` removed."""
    exclude = ExcludeList.of(exclude, instance_names(graph))
    if excluded_out is None:
        excluded_out = []
    included = []
    for cs in graph.components:
        if _excluded(cs.name, cs.link_name, exclude):
            excluded_out.append(cs.name)
        else:
            included.append(cs)
    names = {cs.name for cs in included}
    lock_rotation = policy is not None and policy.lock_rotation
    hidden = names.intersection(getattr(graph, "hidden", None) or [])
    anchors, locks = _hidden_anchors(graph, names, hidden, use_limit_joints,
                                     fasteners=fasteners,
                                     weld_fasteners=weld_fasteners,
                                     lock_rotation=lock_rotation)
    if hidden:
        print(f"      excluding {len(hidden - anchors)} hidden top-level components, "
              f"keeping {len(anchors)} as frame-only joint anchors")
    comps = []
    for cs in included:
        if cs.name in hidden and cs.name not in anchors:
            continue
        comps.append(make_component(
            cs, name=cs.name, link_name=cs.link_name,
            world=cs.world_matrix(), hidden_support=cs.name in anchors))
    names = {c.name for c in comps}
    adjacency = {}
    # edges of excluded parts: a limit mate on one is carried to the kept part
    # that holds it (see _attach_limit_joints)
    dropped = {}
    for e in graph.edges:
        if e.a not in names or e.b not in names:
            if exclude:
                dropped[frozenset((e.a, e.b))] = _edge_rec(e, lock_rotation)
            continue
        adjacency[frozenset((e.a, e.b))] = _edge_rec(e, lock_rotation)
    for pair in locks:
        adjacency.setdefault(pair, _lock_record())
    ground = {g for g in graph.ground if g in names}
    _snap_unsolved_mates(comps, adjacency, pkg_dir=pkg_dir)
    limit_specs = []
    comps, adjacency, ground = _expand_subassemblies(
        graph, comps, adjacency, ground, expand=expand, no_expand=no_expand,
        force_no_expand=force_no_expand, min_radius=strict_min_radius_cfg,
        use_limit_joints=use_limit_joints, limit_specs=limit_specs,
        fasteners=fasteners, weld_fasteners=weld_fasteners,
        hidden_mass=hidden_mass, policy=policy)
    if exclude:
        # Apply `exclude` AGAIN after expansion: the filter at the top of this
        # function only sees top-level graph.components, so a part excluded from
        # INSIDE an expanded sub-assembly (e.g. the editor's Delete on a
        # palm_1__* child) would otherwise be spliced back in here.  Prune the
        # matching components and any adjacency edge / ground entry that
        # referenced them.
        keep = {c.name for c in comps
                if not _excluded(c.name, c.link_name, exclude)}
        excluded_out.extend(c.name for c in comps if c.name not in keep)
        comps = [c for c in comps if c.name in keep]
        dropped.update({k: v for k, v in adjacency.items()
                        if not all(n in keep for n in k)})
        adjacency = {k: v for k, v in adjacency.items()
                     if all(n in keep for n in k)}
        ground = {g for g in ground if g in keep}
    # SolidWorks LimitDistance/LimitAngle mates ARE the assembly's real DOFs:
    # promote their edges to prismatic/revolute with the CAD axis + travel,
    # overriding the (over-constrained) geometric classification.  Only now,
    # after every expansion, is it known which part each side landed on.
    if use_limit_joints:
        limit_specs = [_limit_spec(lj) for lj in
                       getattr(graph, "limit_joints", None) or []] + limit_specs
        n_lim = _attach_limit_joints(
            comps, adjacency, limit_specs, dropped=dropped,
            base_held_out=base_held_out,
            fixed={cs.name for cs in graph.components if cs.fixed},
            check_carried=check_carried)
        if n_lim:
            print(f"      limit-mate joints: {n_lim} "
                  f"(SolidWorks sliders/hinges)")
    _lock_mate_less_children(comps, adjacency, ground)
    return comps, adjacency, ground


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
            a, b = tuple(key)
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
        adjacency[frozenset((anchor, member))] = {
            "types": ["LOCK"], "axis": None, "mate_less_lock": True,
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
    for e in sub.edges:
        rec = _edge_rec(e, lock_rotation)
        rec["strict"] = True
        rec["strict_min_radius"] = min_radius
        _bearing_evidence(rec, frozenset((e.a, e.b)), hardware, fasteners,
                          seen_turning)
        if mate_relation(rec).movable:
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


def _keep_overridden_mass(inst, children):
    """Scale an expanded sub-assembly's parts to its overridden mass.

    A sub-assembly whose parts carry no real material (a bought servo) is
    weighed by typing its catalogue mass into SolidWorks' "Override Mass
    Properties" on the sub-assembly, and the extract records that as the
    instance's ``sw_mass`` with ``sw_mass_overridden``.  Expanding the
    instance replaces it with its parts, each with its own SolidWorks mass,
    so the typed value would be lost.  Instead every part that carries an
    inertial is scaled by one factor so they sum to the override: the mass
    and the inertia tensor about the centre of mass scale together, the
    centre of mass stays.  The proportions between the parts are SolidWorks'
    own.

    * A part with zero mass stays zero; the others carry the override.
    * A frame-only joint anchor (a hidden part kept for its frame) has no
      inertial, so it takes no share.  Hidden parts weigh on the parts that
      carry them (see :func:`_carry_hidden_mass`), and that carried weight
      is counted and scaled with its carrier's own.
    * A nested sub-assembly is scaled like a part and marked overridden, so
      when it is expanded in turn its parts share the scaled value: an
      override on the outer instance wins, and one inside it keeps its
      proportion of the outer total.  Only the outer instance gets a note.
    * The solid's volume is taken before scaling, so a ``densities:``
      override on a scaled part still uses the real solid.  A ``masses:`` or
      ``densities:`` override in the joint config is applied later and
      replaces the scaled value of that part, as it replaces any SolidWorks
      mass.
    * When a part has no SolidWorks mass at all, or the parts weigh nothing,
      no factor reproduces the override: the parts are left as they are and
      the build report says the override is not kept.

    Parameters
    ----------
    inst : Component
        The sub-assembly instance being expanded.
    children : list of Component
        The parts that replace it; changed in place.
    """
    if not inst.sw_mass_overridden or inst.sw_mass is None:
        return
    override = float(inst.sw_mass)
    carrying = [c for c in children if not (c.frame_only or c.bodiless)]
    if not carrying:
        return
    unknown = [c.name for c in carrying if c.sw_mass is None]
    total = sum(float(c.sw_mass) for c in carrying if c.sw_mass is not None)
    total += sum(float(c.carried_mass["mass"]) for c in carrying
                 if c.carried_mass)
    if unknown or not total > 0:
        why = (f"{len(unknown)} of its parts have no SolidWorks mass "
               f"({', '.join(repr(n) for n in unknown)})" if unknown
               else "its parts weigh nothing in SolidWorks")
        _report.note(
            "cad",
            f"sub-assembly '{inst.name}' is set to {override:.6g} kg in "
            f"SolidWorks (Override Mass Properties), but {why}, so its "
            f"expanded parts cannot keep that mass -- set the parts' "
            f"`masses:` in the joint config, or keep it whole with "
            f"`no_expand:`",
            subject=inst.link_name)
        return
    factor = override / total
    origin = inst.mass_scaled_to or inst.name
    for c in carrying:
        if c.sw_volume is None:
            c.sw_volume = solidworks_solid_volume(c)
        c.sw_mass, c.sw_inertia = scale_mass(c.sw_mass, c.sw_inertia, factor)
        if c.carried_mass:
            mass, inertia = scale_mass(c.carried_mass["mass"],
                                       c.carried_mass["inertia"], factor)
            c.carried_mass = dict(c.carried_mass, mass=mass,
                                  inertia=tuple(inertia))
        pieces = []
        for piece, owners in c.carried_pieces or ():
            mass, inertia = scale_mass(piece["mass"], piece["inertia"],
                                       factor)
            pieces.append((dict(piece, mass=mass, inertia=tuple(inertia)),
                           owners))
        c.carried_pieces = pieces or c.carried_pieces
        c.sw_mass_overridden = True
        c.mass_scaled_to = origin
    if inst.mass_scaled_to is None and abs(factor - 1.0) > 1e-9:
        _report.note(
            "corrected",
            f"sub-assembly '{inst.name}' is set to {override:.6g} kg in "
            f"SolidWorks (Override Mass Properties); its "
            f"{len(carrying)} expanded parts weigh {total:.6g} kg, so each "
            f"part's mass and inertia are scaled by {factor:.6g} to keep "
            f"the override",
            subject=inst.link_name)


def _weight_carriers(view, child_of):
    """The kept children of an expanded instance that can carry weight.

    Parameters
    ----------
    view : InstanceView
        The instance in the graph's instance tree.
    child_of : dict
        Child name within the sub-graph -> the component replacing it.

    Returns
    -------
    tuple
        ``(names, held)``: the names of the kept children that are not
        frame-only, in the sub-graph's order, and the first of them holding
        the unit (else the first of them; None when there is none).
    """
    names = [cs.name for cs in view.components
             if cs.name in child_of and not child_of[cs.name].frame_only]
    held = next((n for n in names if child_of[n].sub_anchor),
                names[0] if names else None)
    return names, held


def _holds_rigidly(edge, relation):
    """Whether a mate edge holds its two parts on each other.

    It does when the build makes it fixed and its mates pin a position and
    fix the pair (:data:`~.mate_relation.RIGID`) without the
    orientation-only mates (PARALLEL, PERPENDICULAR, ANGLE), or it is a
    fastener the build welds or a joint the config forces fixed.

    Parameters
    ----------
    edge : MateEdge
        One of a sub-graph's edges.
    relation : callable
        ``relation(edge)``: the :class:`MateRelation` the build gives it
        (see :func:`_edge_relation`).

    Returns
    -------
    bool
        The edge holds its parts together.
    """
    # a coupling mate (gear, rack) relates two motions, it holds nothing
    if edge.types and all(t in _COUPLING_MATES for t in edge.types):
        return False
    rel = relation(edge)
    if rel.jtype != "fixed" or not rel.positional:
        return False
    # "fixed" is also what the build falls back to for mates it does not
    # see moving (PARALLEL only, a face on a face); only mates that fix
    # the pair, or a fastener the build welds, hold one part on the other
    if rel.rec.get("fastener") or rel.rec.get("force_fixed"):
        return True
    # and they must fix it without the orientation-only mates: PARALLEL
    # or ANGLE posing a hinge (the links of a drag chain) holds nothing
    pinning = [m for m in rel.rec.get("mates") or []
               if m.get("type") not in _ORIENTATION_ONLY_MATES]
    return mate_relation({
        "types": [m.get("type") for m in pinning],
        "mates": pinning}).dof == RIGID


def _weight_holder(view, name, carriers, relation):
    """The kept child carrying the weight of child ``name``, and its mates.

    ``name`` itself when it is kept to carry weight; else the first kept
    child (in the sub-graph's edge order) it is mated to; else the first
    kept child holding it rigidly through hidden children (see
    :meth:`~.instance_tree.InstanceView.rigid_holder` and
    :func:`_holds_rigidly`).

    Parameters
    ----------
    view : InstanceView
        The expanded instance in the graph's instance tree.
    name : str
        A child's name within the sub-graph.
    carriers : collection of str
        The kept children that can carry weight.
    relation : callable
        As for :func:`_holds_rigidly`.

    Returns
    -------
    tuple
        ``(holder, edges)``: the carrying child and the edges it holds
        ``name`` (or the last hidden child on the way) by; ``(None, [])``
        when nothing holds it.
    """
    if name in carriers:
        return name, []
    edges = list(getattr(view.subgraph, "edges", None) or [])
    mated = [e.b if e.a == name else e.a for e in edges
             if name in (e.a, e.b)]
    holder = next((n for n in mated if n in carriers), None)
    if holder is not None:
        return holder, [e for e in edges if {e.a, e.b} == {name, holder}]
    holder, edge = view.rigid_holder(
        name, carriers, lambda e: _holds_rigidly(e, relation))
    return holder, [] if edge is None else [edge]


def _owners_inside(edges, holder, prefix, relation):
    """The instance paths inside ``holder`` that mates of ``edges`` land on.

    Only edges that hold the part in place say where it is fastened: when
    any of them is one the build reads as moving (a housing on a bore,
    turning or sliding), its mates do not tell which side holds it and no
    owner is given.  Orientation-only mates (PARALLEL, PERPENDICULAR,
    ANGLE) align faces of any part and are not read, so the place does not
    depend on their order among the mates.

    Parameters
    ----------
    edges : list of MateEdge
        Edges of one sub-graph.
    holder : str
        A child's name within that sub-graph.
    prefix : str
        The expanded instance's name and ``'/'``: makes the owners, which
        a sub-graph records relative to itself, full instance paths.
    relation : callable
        ``relation(edge)``: the :class:`MateRelation` the build gives one
        of the sub-graph's edges (see :func:`_edge_relation`).

    Returns
    -------
    tuple of str
        The positional mates' owners below ``holder``, in mate order, each
        once; () when an edge moves or there is no edge.
    """
    if not edges or any(relation(e).jtype != "fixed" for e in edges):
        return ()
    inside = holder + "/"
    return tuple(dict.fromkeys(
        prefix + owner for e in edges for g in e.mates or ()
        if g.type not in _ORIENTATION_ONLY_MATES
        for owner in g.owners or () if owner.startswith(inside)))


def _pass_carried_mass(inst, view, child_of, relation):
    """Hand the weight an expanded instance carried on to its parts.

    A kept sub-assembly can carry hidden parts of the sub-assembly around it
    (see :func:`_carry_hidden_mass`); expanding it in turn passes each
    piece of that weight, unchanged and at the same place, to the part its
    mates land on (``Component.carried_pieces``): that part when it is
    kept, else the part carrying it as :func:`_weight_holder` finds one.
    A piece whose mates name no part of it, or a part nothing holds, goes
    to the part holding the unit, as all of it did before the pieces were
    kept apart.

    Parameters
    ----------
    inst : Component
        The sub-assembly instance being expanded, with ``carried_mass``.
    view : InstanceView
        The instance in the graph's instance tree.
    child_of : dict
        Child name within the sub-graph -> the component replacing it.
    relation : callable
        ``relation(edge)``: the :class:`MateRelation` the build gives one
        of the sub-graph's edges (see :func:`_edge_relation`).
    """
    carriers, held = _weight_carriers(view, child_of)
    if held is None:
        print(f"        {inst.carried_mass['mass']:.6g} kg of hidden parts "
              f"carried by '{inst.name}' left without weight: no part of it "
              "is kept to carry it")
        return
    prefix = inst.name + "/"
    pieces = inst.carried_pieces or [(inst.carried_mass, ())]
    groups = {}
    for piece, owners in pieces:
        target, passed = held, ()
        for owner in owners:
            if not owner.startswith(prefix):
                continue
            child = owner[len(prefix):].split("/")[0]
            holder, edges = _weight_holder(view, child, carriers, relation)
            if holder is None:
                continue
            target = holder
            passed = (owners if holder == child
                      else _owners_inside(edges, holder, prefix, relation))
            break
        groups.setdefault(target, []).append((piece, passed))
    for target, items in groups.items():
        carrier = child_of[target]
        to_carrier = np.linalg.inv(carrier.world) @ inst.world
        # all of it on one part: the lumped weight, as it always was
        whole = (inst.carried_mass if len(groups) == 1
                 else combine(*(piece for piece, _owners in items)))
        carrier.carried_mass = combine(carrier.carried_mass,
                                       in_frame(whole, to_carrier))
        carrier.carried_pieces = [
            *(carrier.carried_pieces or ()),
            *((in_frame(piece, to_carrier), owners)
              for piece, owners in items)]


def _carry_hidden_mass(inst, view, mass, child_of, dropped, relation):
    """Put the weight of an expanded sub-assembly's hidden parts on its parts.

    SolidWorks' mass properties of a sub-assembly count its hidden parts, so
    the instance kept whole weighs them.  Expanded, a hidden part is left
    out, or kept as a frame without geometry or weight when visible parts
    hang on it (see :func:`_hidden_anchors`); either way its weight would be
    lost.  Each hidden part's weight is carried instead by one part the
    expansion keeps, at the hidden part's own pose: the total mass and the
    centre of mass stay those of the whole sub-assembly, and nothing hidden
    is drawn or collides.

    The carrier is the first kept part (in the sub-assembly's edge order)
    the hidden part is mated to.  A hidden part mated to no kept part rides
    the first kept part that holds it rigidly through other hidden parts
    (see :meth:`~.instance_tree.InstanceView.rigid_holder`): a lid screwed
    to a hidden shell on a turning horn moves with the horn.  An edge holds
    rigidly when the build makes it fixed and its mates pin a position and
    fix the pair (:data:`~.mate_relation.RIGID`) without the
    orientation-only mates (PARALLEL, PERPENDICULAR, ANGLE), or it is a
    fastener the build welds or a joint the config forces fixed; mates that
    only align faces or leave a swing (PARALLEL, TANGENT, a face on a face,
    a hinge an ANGLE mate poses) do not (see :func:`_holds_rigidly`).  When
    nothing holds it rigidly, the part holding the unit carries it, else the
    first kept part.  A carrier that is a sub-assembly kept for now also
    records which of its parts the mates land on, so expanding it later
    puts the weight there (see :func:`_pass_carried_mass`).  A hidden
    sub-assembly weighs what its record says, or its parts' total (see
    :class:`~.mass_model.MassModel`).  A hidden part with no SolidWorks mass
    is not counted, as it is not in the kept-whole mass either.

    Parameters
    ----------
    inst : Component
        The sub-assembly instance being expanded.
    view : InstanceView
        The instance in the graph's instance tree.
    mass : MassModel
        Mass properties of that tree.
    child_of : dict
        Child name within the sub-graph -> the component replacing it; a
        carrier's ``carried_mass`` and ``carried_pieces`` change in place.
    dropped : list of ComponentState
        The hidden children the expansion leaves out.
    relation : callable
        ``relation(edge)``: the :class:`MateRelation` the build gives one
        of the sub-graph's edges (see :func:`_edge_relation`).
    """
    hidden = [(cs, view.child_world(cs.name, cs.world_matrix(), inst.world))
              for cs in dropped]
    hidden += [(cs, child_of[cs.name].world) for cs in view.components
               if cs.name in child_of and child_of[cs.name].hidden_support]
    if not hidden:
        return
    carriers, held = _weight_carriers(view, child_of)
    if held is None:
        print(f"        {len(hidden)} hidden part(s) left without weight: "
              "no part of the sub-assembly is kept to carry it")
        return
    nodes = {node.name: node for node in view.node.children}
    total, count = 0.0, 0
    for cs, world in hidden:
        node = nodes.get(cs.name)
        info = (mass.inertial(node) if node is not None
                else record_inertial(cs))
        if info is None or not info["mass"] > 0:
            continue
        name, held_by = _weight_holder(view, cs.name, carriers, relation)
        carrier = child_of[name if name is not None else held]
        moved = in_frame(dict(info, method="hidden"),
                         np.linalg.inv(carrier.world) @ world)
        carrier.carried_mass = combine(carrier.carried_mass, moved)
        # which part inside the carrier holds it, for when the carrier is
        # a sub-assembly expanded in turn (see _pass_carried_mass)
        owners = (_owners_inside(held_by, name, inst.name + "/", relation)
                  if name is not None else ())
        carrier.carried_pieces = [*(carrier.carried_pieces or ()),
                                  (moved, owners)]
        total += info["mass"]
        count += 1
    if count:
        print(f"        {count} hidden part(s), {total:.6g} kg, weigh on the "
              "parts they are mated to")


def _expand_one(inst, view, comps, adjacency, ground, min_radius=None,
                use_limit_joints=True, limit_specs=None, turning=None,
                fasteners=None, weld_fasteners=True, mass=None, rigid=False,
                lock_rotation=False):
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
    supports, locks = set(), set()
    if not rigid:
        supports, locks = _hidden_anchors(
            sub, names, set(view.hidden), use_limit_joints, strict=True,
            min_radius=min_radius, hardware=hardware, fasteners=fasteners,
            turning=turning, weld_fasteners=weld_fasteners,
            lock_rotation=lock_rotation)
    print(f"      expanding sub-assembly '{inst.name}' "
          f"({len(sub.components)} children"
          + (", solved as rigid: welded" if rigid else "") + ")")
    used_links = {c.link_name for c in comps}
    children, name_map, local_of, world_of = [], {}, {}, {}
    child_of, dropped = {}, []
    flexible = 0
    kid_nodes = {n.name: n for n in view.node.children}
    for cs in sub.components:
        gname = f"{inst.name}/{cs.name}"
        if cs.name in view.hidden and cs.name not in supports:
            dropped.append(cs)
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
        name_map[cs.name] = gname
        local_of[cs.name] = local
        world_of[cs.name] = world
        child_of[cs.name] = children[-1]
    if flexible:
        print(f"        ({flexible} children re-posed from the live "
              f"instance state -- flexible sub-assembly)")
    relation = _edge_relation(
        sub, names, strict=True, min_radius=min_radius, hardware=hardware,
        fasteners=fasteners, turning=turning, weld_fasteners=weld_fasteners,
        lock_rotation=lock_rotation)
    if mass is not None:
        _carry_hidden_mass(inst, view, mass, child_of, dropped, relation)
    _keep_overridden_mass(inst, children)
    if inst.carried_mass:
        _pass_carried_mass(inst, view, child_of, relation)
    child_names = set(name_map.values())

    # internal edges -> world frame, instance-global names; classified in
    # strict mode (fastener-radius heuristics) at build time.  The mate
    # geometry is stored in the sub-assembly's SAVED frame; for a flexible
    # instance the joint moved with its child, so map sub-frame -> world
    # through one owning child:  M = world_actual(child) @ inv(local(child))
    def sub_to_world(a, b):
        for owner in (a, b):
            try:
                return world_of[owner] @ np.linalg.inv(local_of[owner])
            except Exception:
                continue
        return T

    for e in (() if rigid else sub.edges):
        if e.a not in name_map or e.b not in name_map:
            continue
        rec = _transform_rec(_edge_rec(e, lock_rotation),
                             sub_to_world(e.a, e.b))
        rec["strict"] = True
        rec["strict_min_radius"] = min_radius
        _bearing_evidence(rec, frozenset((e.a, e.b)), hardware, fasteners,
                          turning)
        for g in rec["mates"]:
            g["owners"] = [f"{inst.name}/{o}" if o else ""
                           for o in g.get("owners", [])]
        adjacency[frozenset((name_map[e.a], name_map[e.b]))] = rec

    # limit mates authored inside the sub-assembly: same sub-frame -> world
    # mapping as its edges, so the slide/hinge axis follows a flexible pose.
    # Collected, not attached: a side may sit in a nested sub-assembly that
    # is expanded later (see from_graph)
    n_lim = 0
    sub_limits = getattr(sub, "limit_joints", None) or []
    for lj in (sub_limits if use_limit_joints and not rigid else []):
        if lj.a not in name_map or lj.b not in name_map:
            continue
        spec = _limit_spec(lj, inst.name + "/", sub_to_world(lj.a, lj.b))
        # the stops count from the sub-assembly document's pose; URDF
        # position 0 is this instance's pose (#504)
        offset, off_axis = _posed_limit_offset(
            lj, local_of[lj.a], local_of[lj.b], world_of[lj.a],
            world_of[lj.b])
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

    # children mated to the sub-assembly ORIGIN are rigid w.r.t. each other.
    # The synthetic LOCK needs a mate RECORD (not just a type string) so the
    # global twist solve sees its rows -- otherwise grounded electronics
    # (RasPi PCB + headers) stay "free" globally despite being grounded.
    grounded = [name_map[g] for g in sub.ground if g in name_map]
    if rigid and children:
        # weld every child where it sits, the ones no mate holds included
        anchor = next((c.name for c in children if c.sub_anchor),
                      children[0].name)
        grounded = [anchor] + [c.name for c in children if c.name != anchor]
    for i in range(1, len(grounded)):
        key = frozenset((grounded[0], grounded[i]))
        adjacency.setdefault(key, _lock_record())
    # a part a rigid hidden chain held on a fixed part (see _hidden_anchors)
    for pair in locks:
        adjacency.setdefault(frozenset(name_map[n] for n in pair),
                             _lock_record())

    def child_of_owner(owner):
        # inst.name itself may contain '/' once expansion nests, so match
        # by prefix, not by first path segment
        pre = inst.name + "/"
        if owner and owner.startswith(pre):
            tail = owner[len(pre):].split("/")[0]
            cand = pre + tail
            if cand in child_names:
                return cand
        return None

    def nearest_child(point):
        return min(children, key=lambda c: float(
            np.sum((c.world[:3, 3] - np.asarray(point, float)) ** 2))).name

    # top-level edges that touched the collapsed instance -> per-child edges
    for key in [k for k in list(adjacency) if inst.name in k]:
        rec = adjacency.pop(key)
        others = [x for x in key if x != inst.name]
        if not others:
            continue
        other = others[0]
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
                # that is fixed in it, not one that moves inside
                target = min((c.name for c in children if c.fixed_in),
                             default=None)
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
        for tgt, gs in groups.items():
            rec2 = adjacency.setdefault(
                frozenset((tgt, other)),
                {"types": [], "axis": None, "mates": []})
            for g in gs:
                rec2["types"].append(g["type"])
                rec2["mates"].append(g)
                if rec2["axis"] is None and g["type"] == "CONCENTRIC" \
                        and g.get("dirs"):
                    d = np.asarray(g["dirs"][0], float)
                    if np.linalg.norm(d) > 1e-9:
                        rec2["axis"] = (np.asarray(g["points"][0], float), d)

    # Two parts FIXED in the sub-assembly document (`ground` lists only those
    # mated to its origin) cannot move against each other whatever else joins
    # them: the lock goes on top of their mates, which alone may make them a
    # hinge.  Done once the outside mates are on the children, which may be
    # the only ones a fixed part has.  One without any mate stays out: it
    # only makes the global solve larger, and the tree hangs it from the
    # others (see _fixed_host).
    comps = [c for c in comps if c.name != inst.name] + children
    mated = {n for key in adjacency for n in key}
    for unit in (inst.name, *inst.fixed_in):
        fixed = sorted(c.name for c in comps
                       if unit in c.fixed_in and c.name in mated)
        for other in fixed[1:]:
            rec = adjacency.setdefault(frozenset((fixed[0], other)),
                                       _lock_record())
            if "LOCK" not in rec["types"] and not (
                    rec.get("limit_joint") or rec.get("reference_axis")):
                lock = _lock_record()
                rec["types"] = [*rec["types"], *lock["types"]]
                rec["mates"] = [*(rec.get("mates") or []), *lock["mates"]]

    if inst.name in ground:
        # the instance was grounded as a whole; what stays put inside it is
        # the child fixed to its frame, which need not be the nearest one
        ground.discard(inst.name)
        held = [name_map[n] for n in view.anchors if n in name_map]
        ground.update(held or [nearest_child(inst.world[:3, 3])])
    return comps, adjacency, ground


def _weigh_whole_instances(comps, tree, mass):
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

    Parameters
    ----------
    comps : list of Component
        The build's components; a kept-whole instance's ``sw_mass``,
        ``sw_com`` and ``sw_inertia`` change in place.
    tree : InstanceTree
        The graph's instance tree.
    mass : MassModel
        Mass properties of that tree.
    """
    for c in comps:
        if (not instances_subassembly(c) or c.frame_only
                or c.inertial_override):
            continue
        node = tree.find(c.name)
        if node is None or not node.children:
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
        c.sw_mass, c.sw_com = info["mass"], list(info["com"])
        c.sw_inertia = list(info["inertia"])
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


def _expand_subassemblies(graph, comps, adjacency, ground,
                          expand=None, no_expand=None,
                          force_no_expand=None, min_radius=None,
                          use_limit_joints=True, limit_specs=None,
                          fasteners=(None, None), weld_fasteners=True,
                          hidden_mass=True, policy=None):
    """Expand the instances ``policy`` expands.  The limit mates inside them
    are appended to ``limit_specs`` for :func:`from_graph` to attach.
    ``hidden_mass`` keeps the weight of an expanded instance's hidden parts
    (see :func:`_carry_hidden_mass`).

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
            _weigh_whole_instances(comps, tree, mass)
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
            rigid=policy.solves_rigid(view.node),
            lock_rotation=policy.lock_rotation)


# ====================================================================
# Build (no SolidWorks): GraphState + config -> RobotModel
# ====================================================================

def apply_link_overrides(comps, config, warn=True, index=None):
    """Apply the per-link config overrides to ``comps``.

    The sections are ``densities:``, ``masses:``, ``inertial:``,
    ``mass_only:``,
    ``frame_only:`` and ``collision:``.  Each key resolves to one link
    through :class:`~.linkref.LinkIndex`, as ``colors:`` does: the link's
    key, its SolidWorks name, an old key, its URDF name or the mesh only it
    uses.  A key naming several links (a shared mesh) or a part inside a
    link applies to none, with a warning.

    Factored out because it runs TWICE: once over the extracted components,
    and again over the links ``mirror_limbs`` generates, which do not exist
    yet on the first pass.  Without the second pass a mass or a frame-only
    tick the web editor writes for a generated link is accepted and silently
    does nothing -- the editor cannot tell a generated link from a real one.

    Parameters
    ----------
    comps : list of Component
        The components to set.
    config : dict or None
        The joint config.
    warn : bool
        Print the notes and warnings; False on the second pass, where most
        keys name a link set on the first.
    index : LinkIndex, optional
        The index the keys resolve in; a key resolving to a link not in
        ``comps`` is skipped.  Default: an index of ``comps`` alone, which
        knows no URDF names.
    """
    from .linkref import component_index

    report = print if warn else None

    def warn_(msg):
        if warn:
            print(msg)

    if index is None:
        index = component_index(comps)
    by_ln = {c.link_name: c for c in comps}

    def section_map(name):
        raw = config.get(name) if config else None
        if not raw:
            return {}
        if not isinstance(raw, dict):
            raise _config_error(
                f"{name}: expected a mapping of link to value, got "
                f"{type(raw).__name__}")
        return {key: value for key, value
                in index.resolve_map(raw, name, report=report).items()
                if key in by_ln}

    def section_list(name):
        raw = config.get(name) if config else None
        if not raw:
            return []
        if not isinstance(raw, (list, tuple)):
            raise _config_error(
                f"{name}: expected a list of links, got {type(raw).__name__}")
        return [key for key in index.resolve_keys(raw, name, report=report)
                if key in by_ln]

    # per-link density overrides (kg/m^3) -- the web editor's material
    # setting; wins over the part's SolidWorks material
    for key, v in section_map("densities").items():
        c = by_ln[key]
        # the solid's volume is SolidWorks mass / SolidWorks density,
        # so take it while ``density`` is still the CAD material's
        # (once: a second pass sees the overridden density)
        if not c.density_override and c.sw_volume is None:
            c.sw_volume = solidworks_solid_volume(c)
        c.density = float(v)
        # explicit density => mass is this density x the solid's
        # volume, not the SolidWorks value computed with the CAD
        # material (see urdf_writer._inertial_xml)
        c.density_override = True

    # per-link target mass (kg) -- the web editor's direct-weight setting.
    # Mutually exclusive with a density override: a target mass rescales the
    # inertial to an exact weight, so clear any density override on the same
    # link (mass wins).  Consumed in urdf_writer._inertial_xml via
    # skrobot.utils.inertia.rescale_inertial_to_mass.
    for key, v in section_map("masses").items():
        c = by_ln[key]
        try:
            m = float(v)
        except (TypeError, ValueError):
            raise _config_error(
                f"masses: '{key}' -> {v!r} is not a number") from None
        if not (m > 0):
            raise _config_error(f"masses: '{key}' -> {m} is not positive")
        c.mass_target = m
        c.density_override = False   # mass wins over any density override

    # per-link measured inertial -- the mass editor's fields.  Its fields
    # replace the computed ones in mass_model.link_inertial; it wins over a
    # `masses:` entry on the same link, which is dropped with a warning.
    from .mass_model import parse_inertial_entry
    masses = section_map("masses")
    for key, v in section_map("inertial").items():
        c = by_ln[key]
        c.inertial_entry = parse_inertial_entry(key, v)
        if key in masses:
            c.mass_target = None
            print(f"      WARNING: link '{key}' has both an `inertial:` and "
                  f"a `masses:` entry; `inertial:` wins and the `masses:` "
                  f"entry ({masses[key]}) is ignored")

    # mass-only links: keep the weight, drop the geometry.  The only-fixed
    # check happens in build_model, once the tree (and so each part's joint)
    # is known.
    for key in section_list("mass_only"):
        by_ln[key].mass_only = True

    # frame-only links: a CAD-only part (dummy axis / locator) whose shape
    # and weight are both fictional -- keep the frame, drop everything else.
    # No only-fixed check, a dummy part is just as fictional when it sits on
    # a revolute joint.
    for key in section_list("frame_only"):
        c = by_ln[key]
        c.frame_only = True
        # a frame carries no weight: drop any mass/density override that
        # would otherwise fight the empty <inertial>
        c.mass_target = None
        c.mass_only = False

    # per-link collision geometry (`collision:`); a malformed entry raises
    from .collision import apply_collision_config
    apply_collision_config(comps, config, warn=warn, index=index)


def resolve_mimic_masters(joints, joint_names=None, index=None):
    """Point every ``mimic`` at its master's joint id.

    A joint config names a mimic's master by joint id (the row's ``name:``,
    else ``parent__child``: the key ``joint_names:`` uses), and the URDF
    writer maps that id to the emitted name, so the reference follows the
    master through a rename.  Other references resolve through
    :class:`~.jointref.JointIndex`: the row's pair written the other way
    round (a row reversed after the mimic was written; with a note), and a
    ``joint_names:`` display name of exactly one joint (the form an older
    editor wrote).  A master that names no joint of the model (its parts
    are left out of this build) is reported and the mimic dropped.  A master that is a fixed joint is reported and the mimic
    dropped: the follower then moves on its own, as in a variant that
    freezes the master.

    Parameters
    ----------
    joints : list of Joint
        The model's joints; a resolved ``mimic`` dict is replaced, not
        mutated in place.
    joint_names : dict, optional
        The config's ``joint_names:`` renames (joint id -> display name).
    index : JointIndex, optional
        The index of ``joints`` with ``joint_names``; built when omitted.

    Returns
    -------
    list of tuple of str
        ``(follower, master)`` for each mimic whose master names no joint.
    """
    if index is None:
        from .jointref import JointIndex
        index = JointIndex.from_joints(joints, joint_names)
    dangling = []
    by_id = {j.name: j for j in joints}
    for j in joints:
        mimic = getattr(j, "mimic", None)
        if not mimic or not mimic.get("joint"):
            continue
        master = str(mimic["joint"])
        m = index.match(master)
        if m.key is not None:
            if m.how != "key":
                if m.note:
                    print(f"      note: joint '{j.name}' mimic: {m.note}")
                j.mimic = dict(mimic, joint=m.key)
            target = by_id.get(m.key)
            if target is not None and target.jtype not in _MOVABLE_TYPES:
                # a variant drops a mimic of a joint it freezes the same way
                # (variant.variant_model); the editor refuses such a master
                why = ("never moves" if target.jtype == "fixed" else
                       "has several coordinates a scalar mimic cannot "
                       "follow")
                _report.note(
                    "corrected",
                    f"joint '{j.name}' mimics '{master}', "
                      f"which is a {target.jtype} joint and {why}; "
                      f"its <mimic> is dropped -- name a moving joint in "
                      f"the mimic's `joint:` in the joint config",
                    subject=j.name)
                j.mimic = None
            continue
        dangling.append((j.name, master))
        why = (m.note if m.how == "ambiguous" else
               "a joint this build does not make")
        # a master that names nothing at all stops the build first
        # (check_joint_refs); one whose parts this build leaves out is
        # dropped like a frozen master, so no <mimic> names a missing joint
        _report.note(
            "corrected",
            f"joint '{j.name}' mimics '{master}', which names no joint of "
            f"this model ({why}); its <mimic> is dropped and it moves on "
            f"its own -- fix the mimic's `joint:` in the joint config",
            subject=j.name)
        j.mimic = None
    _drop_mimic_cycles(joints)
    return dangling


def _drop_mimic_cycles(joints):
    """Report and drop every mimic on a cycle of mimic masters.

    A joint that mimics itself, or a ring of joints each mimicking the next,
    has no joint that moves on its own to follow; the editor refuses a joint
    mimicking itself (``editor.core.set_mimic``).  Each joint on such a ring
    is reported and its ``mimic`` dropped, so every one moves on its own.
    A chain that ends in a free joint is left alone.

    Parameters
    ----------
    joints : list of Joint
        The model's joints, mimic masters already resolved to joint ids.

    Returns
    -------
    list of list of str
        The joint ids of each ring dropped, in mimic order.
    """
    master_of = {}
    for j in joints:
        mimic = getattr(j, "mimic", None)
        if mimic and mimic.get("joint"):
            master_of[j.name] = str(mimic["joint"])
    by_id = {j.name: j for j in joints}
    rings = []
    done = set()
    for start in master_of:
        path = []
        on_path = {}
        cur = start
        while cur in master_of and cur not in done and cur not in on_path:
            on_path[cur] = len(path)
            path.append(cur)
            cur = master_of[cur]
        if cur in on_path:
            rings.append(path[on_path[cur]:])
        done.update(path)
    for ring in rings:
        loop = " -> ".join([*ring, ring[0]])
        _report.note(
            "corrected",
            f"mimic masters form a cycle ({loop}); no joint "
              f"on it moves on its own, so the <mimic> of "
              f"{', '.join(repr(r) for r in ring)} is dropped -- name a "
              f"joint off the cycle in the mimic's `joint:` in the joint "
              f"config")
        for jid in ring:
            by_id[jid].mimic = None
    return rings


def _config_link_index(comps, config, base_link, root_link_name):
    """The :class:`~.linkref.LinkIndex` of ``comps`` with their URDF names.

    Parameters
    ----------
    comps : list of Component
    config : dict or None
        The joint config (its ``link_names:``).
    base_link : str
        The root component's link name.
    root_link_name : str
        The root link's emitted name; empty keeps ``base_link``.

    Returns
    -------
    LinkIndex
    """
    from .linkref import component_index
    from .names import component_output_names

    outputs = component_output_names(
        comps, base_link, root_link_name or base_link,
        (config or {}).get("link_names") or {})
    return component_index(comps, outputs)


def _check_cad_settings_recorded(graph, config):
    """Refuse a CAD-setting switch the graph has nothing to apply from.

    ``honor_solve_as_rigid:`` reads each sub-assembly's recorded Solve as
    mode and ``honor_lock_rotation:`` each concentric mate's recorded Lock
    rotation.  A graph extracted before they were recorded (or by an
    extractor that does not record them) has none: turning the switch on
    would change nothing while looking applied, so the build stops and
    asks for a re-extraction.  When only some are missing (SolidWorks did
    not say for those), the build notes them and reads them as flexible /
    free to turn.

    Parameters
    ----------
    graph : GraphState
        The extracted graph.
    config : dict or None
        The joint config.

    Raises
    ------
    ConfigError
        When a switch is on and the graph records the setting nowhere.
    """
    from .jointcfg import HONOR_LOCK_ROTATION, HONOR_SOLVE_AS_RIGID, honors

    levels = [graph, *(getattr(graph, "subassemblies", None) or {}).values()]
    checks = []
    if honors(config, HONOR_SOLVE_AS_RIGID):
        checks.append((HONOR_SOLVE_AS_RIGID, "sub-assembly's Solve as mode",
                       "sub-assemblies", "read as flexible",
                       [cs.solving for level in levels
                        for cs in level.components if cs.is_subassembly]))
    if honors(config, HONOR_LOCK_ROTATION):
        checks.append((HONOR_LOCK_ROTATION,
                       "concentric mate's Lock rotation",
                       "concentric mates", "read as free to turn",
                       [m.lock_rotation for level in levels
                        for e in level.edges for m in e.mates or ()
                        if m.type == "CONCENTRIC"]))
    for key, what, plural, unknown, values in checks:
        missing = sum(v is None for v in values)
        if values and missing == len(values):
            raise _config_error(
                f"{key}: graph.json records no {what} (it was extracted "
                "before sw2robot recorded it, or by an extractor that does "
                "not); re-extract the assembly, or remove the setting")
        if missing:
            _report.note("cad", f"{key}: {missing} of {len(values)} "
                         f"{plural} have no recorded setting; {unknown}",
                         subject=key)


def build_model(graph, robot_name=None, base_hint=None, config=None,
                exclude=None, meshes_dir=None, variant_modes=None,
                plane_config=None, variant_source=False):
    # `variant_modes`: a build variant's ``(modes, default)`` when this is
    # the model the variant is collapsed from; its sub-assemblies follow
    # RepresentationPolicy.for_variant_source in place of `expand:` /
    # `no_expand:`
    # `plane_config`: the joint config whose root frame the `mirror_limbs:`
    # planes are planes of, when `config` is a variant's with its
    # `settings:` merged in (see _mirror_plane_frame); `config` otherwise
    # `variant_source`: this is the fully expanded model a build variant is
    # collapsed from (variant.expanded_model), which roots in the normal
    # build's root frame
    from .jointcfg import check_keys

    # a top-level key no reader knows (a typo, a row key out of its row)
    # would be ignored without a word: refuse it, naming it
    check_keys(config)
    _check_cad_settings_recorded(graph, config)
    robot_name = robot_name or graph.robot_name
    exclude = list(exclude or [])
    if config and config.get("exclude"):
        exclude += list(config["exclude"])

    sw2_mode = "auto"
    if config and config.get("sw2urdf_config") is not None:
        sw2_mode = str(config.get("sw2urdf_config")).strip().lower() or "auto"
    # YAML reads a bare `off:` as the boolean False (and `on:`/`yes:` as True),
    # so `sw2urdf_config: off` -- the spelling the generated joints.yaml
    # documents -- arrived here as 'false', was rejected as unknown, and the
    # embedded config stayed applied.
    sw2_mode = {"false": "off", "true": "auto"}.get(sw2_mode, sw2_mode)
    if sw2_mode not in ("auto", "off", "require", "sw2urdf_compat"):
        raise _config_error(
            f"sw2urdf_config: {sw2_mode!r} is not one of auto, off, require, "
            "sw2urdf_compat")
    # 'sw2urdf_compat' migrates the add-in's OWN output: it only has meaning
    # payload route (the other routes reconstruct from geometry and have no
    # authored sign or inertial to copy), so it implies 'require'.
    sw2_compat = sw2_mode == "sw2urdf_compat"

    sw2_present = detect_sw2urdf_reference_geometry(
        graph.components,
        graph.coordinate_systems,
        graph.reference_axes,
    )
    sw2_marker = str(getattr(graph, "sw2urdf_marker", "") or "").strip() or None
    sw2_payload_xml = str(
        getattr(graph, "sw2urdf_config_xml", "") or "").strip() or None
    sw2cfg = None
    sw2_link_names = None
    sw2_force_no_expand = None
    # exposed part path -> main component of the SW2URDF link it rides
    sw2_exposed_riders = {}
    # exposed parts no link of their sub-assembly places
    sw2_unplaced = []
    # instances expanded to expose a part an SW2URDF link names
    sw2_opened = set()
    sw2_route = None
    if sw2_compat and not sw2_payload_xml:
        raise RuntimeError(
            "sw2urdf_config=sw2urdf_compat needs the add-in's embedded configuration "
            "payload, and this graph.json carries none -- re-extract the "
            "assembly, or use 'auto' to reconstruct from the reference geometry")
    if sw2_mode != "off":
        if sw2_payload_xml:
            payload = parse_sw2urdf_payload(sw2_payload_xml)
            if payload is not None:
                payload_tree = InstanceTree(graph, pose_roots=False)
                sw2cfg = reconstruct_sw2urdf_config_from_payload(
                    payload,
                    graph.components,
                    graph.coordinate_systems,
                    graph.reference_axes,
                    subassemblies=getattr(graph, "subassemblies", None),
                    compat=sw2_compat,
                    pid_names=getattr(graph, "sw2urdf_pid_names", None),
                    part_coordinate_systems=getattr(
                        graph, "part_coordinate_systems", None),
                    tree=payload_tree,
                    keep_whole=_sw2urdf_joint_end_instances(
                        payload_tree, (config or {}).get("joints"), payload),
                )
            if sw2cfg is not None:
                sw2_route = "payload"
            elif sw2_compat:
                raise RuntimeError(
                    "sw2urdf_config=sw2urdf_compat but the embedded SW2URDF "
                    "could not be reconstructed (see the warnings above); the "
                    "other routes cannot reproduce the add-in's own output")
            else:
                print("      !!! SW2URDF payload route failed; "
                      "trying other routes")
    if sw2_mode != "off" and sw2cfg is None:
        sw2cfg = reconstruct_sw2urdf_config(
            graph.components,
            graph.coordinate_systems,
            graph.reference_axes,
            graph.edges,
            graph.ground,
        )
        if sw2cfg is not None:
            sw2_route = "name"
        if sw2cfg is None and sw2_marker is not None:
            print("      !!! SW2URDF marker found; name route failed, "
                  "trying geometric reconstruction")
            sw2cfg = reconstruct_sw2urdf_config_geometric(
                graph.components,
                graph.coordinate_systems,
                graph.reference_axes,
                graph.edges,
                graph.ground,
            )
            if sw2cfg is not None:
                sw2_route = "geometric"
    # post-processing runs for whichever route produced the mapping
    if sw2_mode != "off":
        if sw2cfg is None:
            if sw2_mode == "require":
                if sw2_marker is not None:
                    raise RuntimeError(
                        "sw2urdf_config=require but the embedded SW2URDF "
                        "mapping could not be reconstructed by any route")
                raise RuntimeError(
                    "sw2urdf_config=require but embedded SW2URDF mapping "
                    "could not be reconstructed")
            if sw2_marker is not None:
                print("      !!! SW2URDF marker found but reconstruction "
                      "failed in every applicable route; falling back to "
                      "normal mate inference")
            elif sw2_present:
                print("      !!! SW2URDF config detected but reconstruction "
                      "failed; falling back to normal mate inference")
        else:
            sw2_force_no_expand = set()
            for group in sw2urdf_groups(sw2cfg):
                sw2_force_no_expand.update(group.members)
            held_tree = InstanceTree(graph)
            exposed = parts_exposed_by_hold(held_tree, sw2_force_no_expand)
            sw2_opened = held_part_ancestors(held_tree, sw2_force_no_expand)
            try:
                sw2_link_names = _sw2urdf_sanitized_link_names(
                    sw2cfg, graph.components,
                    opened=sw2_opened,
                    exposed={node.path: node.link_name for node in exposed
                             if node.link_name})
            except ValueError as e:
                if sw2_mode in ("require", "sw2urdf_compat"):
                    raise RuntimeError(
                        f"sw2urdf_config={sw2_mode} but " + str(e)) from e
                print("      !!! SW2URDF config warning: "
                      f"{e}; falling back to normal mate inference")
                sw2cfg = None
                sw2_link_names = None
                sw2_force_no_expand = None
                sw2_opened = set()
            if sw2cfg is not None:
                _sw2urdf_print_mapping(sw2cfg, route=sw2_route or "name")
                sw2_exposed_riders, sw2_unplaced = _sw2urdf_exposed_carriers(
                    sw2cfg, exposed)
                if sw2_exposed_riders:
                    print("      !!! SW2URDF config: expanding sub-assemblies "
                          "for the parts SW2URDF links name inside them "
                          "exposes parts no SW2URDF link lists; each rides, "
                          "fixed where it sits, the link that holds the rest "
                          "of its sub-assembly: "
                          + ", ".join(f"{path!r} -> "
                                      f"{sw2cfg['links'][main]['link_name']!r}"
                                      for path, main
                                      in sw2_exposed_riders.items()))

    # Which sub-assemblies are kept whole: the config's `expand:` /
    # `no_expand:`, the SW2URDF links held above, and otherwise whether
    # anything inside moves.  `strict_min_radius:` (metres) moves the
    # fastener/bearing cut-off that welds a small free axis inside a
    # sub-assembly.  A robot built from hobby servos needs it: the default
    # 3 mm reads their 2.4 mm horn boss as a screw.
    if variant_modes is None:
        policy = RepresentationPolicy.from_config(graph, config,
                                                  hold=sw2_force_no_expand)
    else:
        policy = RepresentationPolicy.for_variant_source(
            graph, config, *variant_modes, hold=sw2_force_no_expand)
    overridden = sorted(name for name in sw2_force_no_expand or ()
                        if policy.names_expand(name))
    if overridden:
        print("      SW2URDF config: user `expand:` override "
              "keeps expansion for: "
              + ", ".join(repr(x) for x in overridden))
    overridden = policy.no_expand_overridden()
    if overridden:
        print("      !!! SW2URDF config: user `no_expand:` is overridden; "
              "SW2URDF links name parts inside, so these stay expanded: "
              + ", ".join(repr(x) for x in overridden))

    # SolidWorks LimitDistance/LimitAngle mates ARE the assembly's real DOFs
    # (see from_graph).  On by default; `use_limit_joints: false` falls back to
    # pure geometry, for the mates inside sub-assemblies too.
    use_limit_joints = policy.use_limit_joints
    weld = True if config is None else config.get("weld_fasteners", True)
    # which parts are fasteners also decides which small bosses may be
    # bearings, whether or not the fasteners are welded afterwards
    fastener_rule = policy.fasteners

    base_held = []         # limit mates on excluded parts that nothing holds
    # without joint rows or an SW2URDF tree the tree is automatic: a limit
    # carried from an excluded part must fit the joint the mates make
    automatic_tree = not (config or {}).get("joints") and sw2cfg is None
    excluded = []      # instance paths ``exclude`` removed
    comps, adjacency, ground = from_graph(
        graph, exclude=exclude, policy=policy,
        use_limit_joints=use_limit_joints, fasteners=fastener_rule,
        weld_fasteners=weld,
        pkg_dir=os.path.dirname(meshes_dir) if meshes_dir else None,
        hidden_mass=config is None or config.get("hidden_mass", True),
        base_held_out=base_held, check_carried=automatic_tree,
        excluded_out=excluded)

    if sw2cfg is not None and sw2_link_names is not None:
        # links the configuration defines by a coordinate system alone
        comps = comps + _sw2urdf_frame_components(sw2cfg, sw2_link_names)
        for c in comps:
            ln = sw2_link_names.get(c.name)
            if ln:
                if ln != c.link_name:
                    c.component_key = c.link_name
                c.link_name = ln

    # the names a joint config may use for a part of the assembly: an
    # SW2URDF add-in link names its component too, excluded or not (the
    # first build wrote its rows under those names)
    cad_names = cad_part_names(graph)
    if sw2_link_names:
        cad_names = cad_names | {
            str(ln).lower() for ln in sw2_link_names.values() if ln}

    if sw2_compat and sw2cfg is not None:
        _apply_sw2urdf_inertials(comps, sw2cfg)

    # Joints the source DECLARED (a CAD joint feature, a user, an agent) are
    # taken as given for their pair; only the remaining pairs are inferred.
    # `use_declared_joints: false` ignores them and infers everything.
    if config is None or config.get("use_declared_joints", True):
        apply_declared_joints(comps, adjacency,
                              getattr(graph, "joints", None) or [])

    # Standard hardware (screws/nuts/washers/pins) welds RIGIDLY to whatever it
    # fastens: tag it so its concentric-into-tapped-hole mate is never read as a
    # hinge.  On by default; `weld_fasteners: false` keeps the old behaviour,
    # `fastener:`/`not_fastener:` tune the match.
    if weld:
        extra = config.get("fastener") if config else None
        keep = config.get("not_fastener") if config else None
        fastener_names = set()
        for c in comps:
            if is_fastener_part(c.name, c.part_path, extra=extra, keep=keep):
                c.is_fastener = True
                fastener_names.add(c.name)
        if fastener_names:
            for key, rec in adjacency.items():
                if any(n in fastener_names for n in key):
                    rec["fastener"] = True
            print(f"      fasteners welded fixed: {len(fastener_names)} "
                  f"parts (screws/nuts/washers/pins)")

    # CAD reference axes as a PER-JOINT override: `axis_joints:` says which
    # pair each axis belongs to.  Skipped when an SW2URDF route already
    # supplied the tree (its axes come from the same features, via the
    # author's own mapping).
    ra_mode = str((config or {}).get("reference_axes") or "auto").strip().lower()
    # YAML reads a bare `off:` as the boolean False
    ra_mode = {"false": "off", "true": "auto"}.get(ra_mode, ra_mode)
    if ra_mode not in ("auto", "off"):
        raise _config_error(
            f"reference_axes: {ra_mode!r} is not one of auto, off")
    if ra_mode != "off" and sw2cfg is None:
        apply_reference_axis_overrides(
            comps, adjacency, graph.reference_axes,
            (config or {}).get("axis_joints"))

    if config and config.get("force_fixed"):
        # weld these edges and REBUILD the auto tree around them (editing a
        # type in the joints list keeps the old tree shape; this re-routes)
        index = NameIndex(comps)
        for pair in config["force_fixed"]:
            a, b = index.pair_end(str(pair[0])), index.pair_end(str(pair[1]))
            if a is not None and a == b and any(
                    index.pair_end(str(end), holder=False) != a
                    for end in pair):
                # both ends are parts of one sub-assembly kept whole: the
                # weld holds inside one link
                print(f"      force_fixed: {pair[0]} -- {pair[1]} skipped: "
                      f"both ends lie in '{a}', which this build keeps "
                      "whole")
                continue
            key = frozenset((a, b)) if a and b else None
            gone = [str(end) for end, got in zip(pair, (a, b))
                    if got is None and names_cad_part(end, cad_names)]
            if key in adjacency:
                adjacency[key]["force_fixed"] = True
                print(f"      force_fixed: {pair[0]} -- {pair[1]}")
            elif gone:
                # a part of the assembly this model does not hold (excluded),
                # or a sub-assembly it expands: the weld names no part of
                # the model, and is skipped as a joint row naming it is
                expanded = [g for g in gone if index.expanded_members(g)]
                if expanded:
                    print(f"      force_fixed: {pair[0]} -- {pair[1]} "
                          f"skipped: {', '.join(repr(g) for g in expanded)} "
                          "names a sub-assembly this build expands -- name "
                          "one of its parts")
                else:
                    print(f"      force_fixed: {pair[0]} -- {pair[1]} "
                          f"skipped: {', '.join(repr(g) for g in gone)} is "
                          "not in this model (excluded)")
            else:
                raise _config_error(
                    f"force_fixed: {pair} is no mated pair of parts of the "
                    "model -- fix or remove the entry")

    directed = None
    root_rpy = None
    ports = []
    root_link_name = "base_link"
    user_rows = list((config or {}).get("joints") or [])
    if user_rows:
        from .jointcfg import check_row_values

        check_row_values(user_rows)
    row_index = {id(r): i for i, r in enumerate(user_rows)}
    if config:
        base_hint = base_hint or config.get("base")
        if sw2cfg is None:
            directed = resolve_directed(comps, user_rows, adjacency,
                                        row_index=row_index,
                                        cad_names=cad_names)
        root_rpy = config.get("root_rpy")
        if "root_link_name" in config:
            # falsy -> keep the component's own link name (no rename)
            root_link_name = config.get("root_link_name") or ""

    sw2_bound = {}
    if sw2cfg is not None:
        # a SW2URDF link names a component this build expanded (a variant,
        # or a user `expand:`): its joints move to the parts that carry them
        sw2_raw = _sw2urdf_directed_joints(sw2cfg)
        sw2_directed, sw2_bound = _sw2urdf_rebind_expanded(
            comps, sw2_raw, adjacency)
        # a joints.yaml row restating a SW2URDF joint (the generated template
        # names its links) takes the parts that joint was bound to; resolved
        # on its own it could land on another part of an expanded link
        claimed, user_rows = _sw2urdf_claim_rows(
            sw2cfg, sw2_raw, sw2_directed, user_rows, row_index)
        sw2_directed = sw2_directed + _sw2urdf_rigid_members(
            comps, sw2cfg, sw2_directed, sw2_bound)
        # parts exposed next to a nested link ride the link that holds the
        # rest of their sub-assembly, as they did while it was kept whole
        mated = _sw2urdf_rigid_mate_riders(
            sw2cfg, sw2_unplaced, sw2_exposed_riders, comps, adjacency)
        if mated:
            print("      !!! SW2URDF config: parts exposed in a sub-assembly "
                  "that links moving apart share ride the link of the "
                  "siblings they are rigidly mated to: "
                  + ", ".join(f"{path!r} -> "
                              f"{sw2cfg['links'][main]['link_name']!r}"
                              for path, main in mated.items()))
        unplaced = [path for path in sw2_unplaced if path not in mated]
        if unplaced:
            print("      !!! SW2URDF config: expanding sub-assemblies for the "
                  "parts SW2URDF links name inside them exposes parts no "
                  "SW2URDF link lists, in a sub-assembly links that move "
                  "apart share, mated rigidly to none of them; each becomes "
                  "a link of its own on an inferred joint: "
                  + ", ".join(repr(path) for path in unplaced))
        rider_rows = _sw2urdf_exposed_rows(
            comps, {**sw2_exposed_riders, **mated}, sw2_bound, adjacency)
        sw2_directed = sw2_directed + rider_rows
        if config:
            directed = claimed + resolve_directed(
                comps, user_rows, adjacency, row_index=row_index,
                cad_names=cad_names)
        # component-less config links become ports (empty dummy links); their
        # pose is the authored frame expressed in the parent link's anchor
        for fl in sw2cfg.get("frame_links") or []:
            parent_comp = fl["parent_component"]
            parent_rec = sw2cfg["links"].get(parent_comp) or {}
            parent_anchor = np.asarray(
                parent_rec.get("origin", np.eye(4)), float).reshape(4, 4)
            rel = matrix_relative(parent_anchor,
                                  np.asarray(fl["origin"], float))
            xyz, rpy = matrix_to_xyz_rpy(rel)
            parent_comp = sw2_bound.get(parent_comp, parent_comp)
            parent_link = next((c.link_name for c in comps
                                if c.name == parent_comp), None)
            if parent_link is None:
                _report.note("cad", f"frame link {fl['link_name']!r} parent "
                      f"{parent_comp!r} is not in the model; skipping")
                continue
            ports.append(Port(name=safe_name(fl["link_name"]),
                              parent_link=parent_link,
                              xyz=list(xyz), rpy=list(rpy),
                              joint_name=safe_name(fl["joint_name"] or "")))
        base_hint = sw2_bound.get(sw2cfg["root_link"], sw2cfg["root_link"])
        directed, replaced = _sw2urdf_merge_directed(
            sw2_directed, directed or [])
        print("      SW2URDF config: using directed revolute tree "
              f"({len(directed)} joints)")
    base_hint = base_hint or getattr(graph, "base", None)
    if not base_hint and sw2_mode != "off" and sw2_marker and sw2cfg is None:
        fixed_components = [c for c in comps if c.fixed]
        if len(fixed_components) == 1:
            base_hint = fixed_components[0].name
        else:
            origin = next((cs for cs in graph.coordinate_systems
                           if cs.name == "Origin_global"), None)
            if origin is not None:
                point = origin.document_from_frame_matrix()[:3, 3]
                distances = sorted((np.linalg.norm(c.world[:3, 3] - point), c.name)
                                   for c in comps)
                if distances and (len(distances) == 1
                                  or distances[1][0] - distances[0][0]
                                      > SW2URDF_BASE_TIE_TOLERANCE):
                    base_hint = distances[0][1]
        if base_hint:
            print(f"      base from SW2URDF marker: {base_hint} (authored tree not used)")
    root_z_offset = (config.get("root_z_offset", 0.0) if config else 0.0)
    root_xyz = (config.get("root_xyz") if config else None)

    base = choose_base(comps, ground, base_hint, adjacency,
                       cad_names=cad_names)
    print(f"      base link: {base.link_name}")
    if base_held:
        attach_base_held_limits(adjacency, base, base_held,
                                check=automatic_tree)
    # the per-link sections and the ports name links as the URDF will (the
    # root's `base_link`, a `link_names:` rename), so they are resolved once
    # the root is known
    link_index = _config_link_index(comps, config, base.link_name,
                                    root_link_name)
    apply_link_overrides(comps, config, index=link_index)
    # a port on a link no part makes yet (a mirrored limb's) waits for
    # mirror_limbs below; the config's ports come before the SW2URDF frame
    # links
    deferred_ports, port_positions = [], []
    if config:
        ports = resolve_ports(comps, config.get("ports"), index=link_index,
                              deferred=deferred_ports,
                              positions=port_positions,
                              cad_names=cad_names) + ports
    closures_out = []
    # authored link frames (CoordSys) -> anchors, so the URDF comes out in
    # the frames the SW2URDF config declares
    anchor_frames = None
    if sw2cfg is not None:
        anchor_frames = {sw2_bound.get(comp, comp): rec["origin"]
                         for comp, rec in sw2cfg["links"].items()
                         if rec.get("origin_name")}
        if anchor_frames:
            print(f"      SW2URDF config: {len(anchor_frames)} authored link "
                  "frame(s) used as anchors")
    # a build variant's source model whose base names a sub-assembly the
    # normal build keeps whole roots at the part it is fixed by -- in the
    # sub-assembly's own frame, the normal build's root frame, which that
    # part need not sit at.  A build whose own `expand:` opens the base
    # sub-assembly has no other build to agree with and keeps the part's
    # frame.
    if sw2cfg is None and base_hint and variant_source:
        found = NameIndex(comps).base_frame(base_hint)
        if found is not None and found[0] is base and not np.allclose(
                found[1], base.world, atol=1e-12):
            anchor_frames = {**(anchor_frames or {}), base.name: found[1]}
            print(f"      root frame: that of sub-assembly '{base_hint}', "
                  f"which {base.link_name} is fixed in")
    up_axis = str((config or {}).get("up_axis", "y")).lower()
    if up_axis not in _VALID_UP_AXES:
        raise ValueError(f"up_axis must be 'y' or 'z', got {up_axis!r}")
    if up_axis == "z":
        print("      up_axis: z (root frame turned from SolidWorks Y-up to Z-up)")
    anchors = {}
    joints = build_tree(comps, adjacency, base, directed=directed,
                        root_rpy=root_rpy, root_z_offset=root_z_offset,
                        root_xyz=root_xyz, closures_out=closures_out,
                        anchor_frames=anchor_frames, anchors_out=anchors,
                        up_axis=up_axis)

    # Named CAD coordinate systems -> frame-only links.  Done here, not with the
    # config ports above, because the pose is expressed in the owning link's
    # ANCHOR frame -- which only exists once the tree is built.
    cs_mode = "auto"
    if config and config.get("coordinate_system_links") is not None:
        cs_mode = config.get("coordinate_system_links")
    consumed = set()
    if sw2cfg is not None:
        consumed = {rec.get("origin_name") for rec in sw2cfg["links"].values()
                    if rec.get("origin_name")}
    taken = {p.name for p in ports} | {e["name"] for _i, e in deferred_ports}
    cad_ports = [p for p in coordinate_system_ports(
        graph, comps, joints, anchors, base, mode=cs_mode, consumed=consumed,
        carried=(_sw2urdf_frame_carriers(sw2cfg, sw2_bound, comps, joints,
                                         sw2_opened)
                 if sw2cfg is not None else None))
        if p.name not in taken]
    if cad_ports:
        print(f"      CAD coordinate systems: {len(cad_ports)} frame-only "
              f"link(s) -- " + ", ".join(f"{p.name} on {p.parent_link}"
                                         for p in cad_ports))
        ports = list(ports) + cad_ports

    # a joint the SW2URDF configuration defines was authored, not inferred
    # from mates: it stays as the author set it
    authored = ({safe_name(str(j["name"])) for j in sw2cfg["joints"]
                 if j.get("name")} if sw2cfg is not None else set())
    # every movable joint is tagged with how likely a motor turns it, for
    # the editor to list the likely ones first; nothing changes unless
    # actuated_joints_only asks for it
    review_joint_drives(joints, comps, adjacency,
                        extra=(config or {}).get("actuators"),
                        keep=(config or {}).get("not_actuator"),
                        authored=authored)
    if config and config.get("actuated_joints_only"):
        made_fixed = set(keep_actuated_joints(
            joints, comps, adjacency, extra=config.get("actuators"),
            keep=config.get("not_actuator"), authored=authored))
        # the relay can move no fixed joint: name none in the closures
        for lc in closures_out:
            for side in ("dependent", "independent"):
                lc[side] = [n for n in lc[side] if n not in made_fixed]

    print(f"      joint types: {_joint_type_summary(joints)}")

    # mass-only is valid only on a FIXED child (its inertial lumps into the fixed
    # parent on export); a movable or root link must keep its geometry, so clear
    # the flag there and say why rather than emit an invisible movable link.
    if any(c.mass_only for c in comps):
        parent_jtype = {j.child: j.jtype for j in joints}
        for c in comps:
            if c.mass_only and parent_jtype.get(c.link_name) != "fixed":
                why = ("it is the base link" if c.link_name == base.link_name
                       else f"its joint is '{parent_jtype.get(c.link_name)}', "
                            f"not fixed")
                _report.note(
                    "corrected",
                    f"mass_only ignored for '{c.link_name}': {why}",
                    subject=c.link_name)
                c.mass_only = False
    _frame_bodiless(comps, joints)

    name2link = {c.name: c.link_name for c in comps}
    detected = []
    for key, rec in adjacency.items():
        # ``key`` is a frozenset: its iteration order follows the string
        # hash, which differs between processes -- sort for a stable pair
        a, b = sorted(key)
        if a in name2link and b in name2link:
            jt, ax = classify_edge(rec.get("types", []), rec.get("axis"))
            detected.append({"between": [name2link[a], name2link[b]],
                             "mates": rec.get("types", []), "suggested": jt})
    # carry the meshes so the URDF writer can reference them
    for c in comps:
        if c.mesh_file is None:
            for cs in graph.components:
                if cs.name == c.name:
                    c.mesh_file = cs.mesh_file
                    break
    if meshes_dir:
        from .posed_mesh import pose_whole_instances

        pose_whole_instances(comps, policy.tree, MassModel(policy.tree),
                             meshes_dir)
    n_ports = ", ".join(p.name for p in ports)
    if ports:
        print(f"      output ports: {n_ports}")
    lumped = []
    if sw2cfg is not None:
        lumped = lumped_links(sw2urdf_groups(sw2cfg),
                              {c.name: c.link_name for c in comps})
    model = RobotModel(name=robot_name, components=comps, joints=joints,
                       detected_edges=detected, base_link=base.link_name,
                       ports=ports,
                       root_link_name=root_link_name or base.link_name,
                       loop_closures=closures_out[0] if closures_out else None,
                       lumped_links=lumped, up_axis=up_axis,
                       sw2urdf_hold=frozenset(sw2_force_no_expand or ()),
                       excluded=excluded)
    # `mirror_limbs:` builds the side that was never modelled.  It runs HERE --
    # after the tree exists, because reflecting a limb needs its link frames --
    # and its output then goes back through the per-link overrides, so a mass or
    # a frame-only tick set on a generated link behaves exactly as it does on an
    # extracted one.  (It used to run in export.build(), after the overrides had
    # already been applied, where those edits were accepted and silently lost.)
    if config and config.get("link_names"):
        from .names import emitted_names

        # two links asked for one name: refuse it now, before a mirror_limbs
        # entry or a per-link entry that names one of them stops on what the
        # clash led to (the URDF writer checks again with every link)
        emitted_names(model, [], config["link_names"], {})
    not_generated = []
    if config and config.get("mirror_limbs"):
        from .limb_mirror import mirror_limbs, print_limb_report

        # an SW2URDF configuration roots the robot itself, whatever base:
        planes_of = config if plane_config is None else plane_config
        plane_frame = None if sw2cfg is not None else _mirror_plane_frame(
            comps, planes_of, base_hint, anchors[base.name])
        if plane_frame is not None:
            print(f"      mirror_limbs: planes of the normal build's root "
                  f"frame (base '{planes_of.get('base') or base_hint}'), "
                  f"not of this build's root '{base.link_name}'")
        before = len(model.components)
        limb_reports = mirror_limbs(
            model, config["mirror_limbs"], meshes_dir=meshes_dir,
            link_overrides=config.get("link_names"), frame=plane_frame,
            joint_names=config.get("joint_names"),
            config_ports=len(port_positions))
        print_limb_report(limb_reports)
        not_generated = [r for r in limb_reports if r.get("skip")]
        generated = model.components[before:]
        if generated:
            from .linkref import model_index
            apply_link_overrides(
                generated, config, warn=False,
                index=model_index(model, config.get("link_names")))
    if deferred_ports:
        # the ports waiting for a generated link, in the config's order
        from .linkref import model_index

        index = model_index(model, (config or {}).get("link_names"))
        placed = list(zip(port_positions, model.ports))
        for i, entry in deferred_ports:
            late = resolve_ports(model.components, [entry], index=index,
                                 cad_names=cad_names)
            placed += [(i, p) for p in late]
        placed.sort(key=lambda ip: ip[0])
        model.ports = ([p for _i, p in placed]
                       + model.ports[len(port_positions):])
    joint_names = (config or {}).get("joint_names")
    joint_names = joint_names if isinstance(joint_names, dict) else {}
    from .jointref import JointIndex
    jindex = JointIndex.from_joints(model.joints, joint_names)
    if config:
        check_joint_refs(config, jindex, cad_names)
    model.joint_names = jindex.resolve_map(joint_names, "joint_names",
                                           keep_unknown=True)
    resolve_mimic_masters(model.joints, joint_names, index=jindex)
    _resign_reversed_followers(model.joints)
    if config:
        from .linkref import model_index
        check_link_refs(config, model_index(model, config.get("link_names")),
                        cad_names, not_generated)
    return model
