"""Fasteners, actuators and transmissions: which parts are hardware and
which joints are driven.
"""

from __future__ import annotations

import re

import numpy as np

from ..fastener_words import _load_word_patterns
from ..joint_types import is_single_dof
from .ties import clearly_below, pick_min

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
# One word of a hardware-library folder name that is not a fastener word: a
# thread size ("M3", "FS-M3", "M3x6"), a standard and its number ("ISO",
# "4762", "DIN912", "GB/T70") or a bare number.  A folder counts as a library
# only when EVERY word of its name is a fastener word or one of these
# (_is_library_folder); any other word ("robot", "sorter") makes it a project
# folder, which says nothing about the parts in it.
_LIBRARY_FOLDER_TOKEN = re.compile(
    r"(?i)(?:fs)?m\d+(?:\.\d+)?(?:[x*" + chr(0xD7) + r"]\d+(?:\.\d+)?)?"
    r"|(?:iso|din|jis|gb|gbt|ansi|asme|en)?\d+(?:\.\d+)?")
# a standard's name says "library" by itself; "FS" only prefixes a size
_LIBRARY_STANDARD = re.compile(r"(?i)iso|din|jis|gb|gbt|ansi|asme")
_LIBRARY_PREFIX = re.compile(r"(?i)fs")
_LIBRARY_FOLDER_SPLIT = re.compile(r"[\s_.,/()\[\]-]+")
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


def fastener_hay(name, part_path):
    """What ``fastener:`` / ``not_fastener:`` entries are matched in:
    ``<library folder>/<name>``.

    Parameters
    ----------
    name : str or None
        The component name.
    part_path : str or None
        Its part file.

    Returns
    -------
    str
    """
    return f"{_library_folder(part_path)}/{name or ''}"


def _library_folder(part_path):
    """The folder a part file sits in, ``""`` without one."""
    # part_path is captured on Windows (backslash separators) but the build runs
    # on any OS, so split on BOTH separators rather than os.path (which only
    # honours the host's) -- otherwise the library folder is unreadable on Linux
    if not part_path:
        return ""
    segs = [s for s in re.split(r"[\\/]+", part_path) if s]
    return segs[-2] if len(segs) >= 2 else ""


def _is_library_folder(folder):
    """Whether a folder's WHOLE name says it is a hardware library: made up
    of nothing but fastener words, thread sizes and standard numbers
    ("Bolt", "Screws", "M3", "M3 screws", "ISO 4762", "ボルト").

    A name with any other word in it ("screw_robot", "pin_sorter") is a
    project folder and says nothing about its parts.
    """
    tokens = [t for t in _LIBRARY_FOLDER_SPLIT.split(folder or "") if t]
    told = False
    for tok in tokens:
        if _LIBRARY_STANDARD.fullmatch(tok):
            told = True
            continue
        if _LIBRARY_PREFIX.fullmatch(tok):
            continue
        if _LIBRARY_FOLDER_TOKEN.fullmatch(tok):
            told = told or not tok.isdigit()
            continue
        # the word alone, or its plural ("Screws", "Nuts", "Washers"); padded
        # so the words that ask for a separator before them still match
        if any(m and m.start() <= 1 and m.end() == len(stem) + 1
               for stem in (tok, tok[:-1], tok[:-2])
               if stem
               for m in [_FASTENER_WORD.search(f" {stem} ")]):
            told = True
            continue
        return False
    return told


def fastener_reason(name, part_path, extra=None, keep=None):
    """Why ``name``/``part_path`` is taken for standard fastener hardware.

    The one place that decides it; :func:`is_fastener_part` asks it.

    Parameters
    ----------
    name, part_path : str or None
        The component name and its part file.
    extra, keep : list of str, optional
        Config ``fastener:`` / ``not_fastener:`` entries.

    Returns
    -------
    str or None
        ``"name"`` (its own name), ``"folder"`` (its file sits in a
        hardware-library folder), ``"fastener:"`` (a config entry), or None
        when it is not a fastener.
    """
    hay_name = name or ""
    folder = _library_folder(part_path)
    low = fastener_hay(name, part_path).lower()
    if keep and any(fastener_entry_matches(k, low) for k in keep):
        return None
    if extra and any(fastener_entry_matches(e, low) for e in extra):
        return "fastener:"
    if _MOTION_SCREW.search(hay_name):
        return None
    if (_FASTENER_WORD.search(hay_name) or _FASTENER_SIZE.search(hay_name)
            or _FASTENER_CATALOG_CODE.search(hay_name)
            or _FASTENER_THREAD_TOKEN.search(hay_name)
            or _FASTENER_MISUMI_CODE.search(hay_name)
            or _FIXED_MISUMI_CODE.search(hay_name)):
        return "name"
    # a part in a folder whose whole name is a hardware-library category
    # ("Bolt/", "M3/", "Screws ISO/"); a word of the folder alone is no tell
    if folder and _is_library_folder(folder):
        return "folder"
    return None


def fastener_entry_matches(entry, hay):
    """Whether a ``fastener:`` / ``not_fastener:`` entry names ``hay``
    (:func:`fastener_hay`): a substring of it, any case.

    Parameters
    ----------
    entry, hay : str

    Returns
    -------
    bool
    """
    return str(entry).lower() in hay.lower()


def is_fastener_part(name, part_path, extra=None, keep=None):
    """True if ``name``/``part_path`` looks like standard fastener hardware.

    ``extra`` -- additional case-insensitive substrings that also mark a
    fastener (config ``fastener:``); ``keep`` -- substrings that VETO the match
    (config ``not_fastener:``), so a wrongly-caught part stays a real link.
    See :func:`fastener_reason`, which decides it."""
    return fastener_reason(name, part_path, extra, keep) is not None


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
    if keep and any(fastener_entry_matches(k, low) for k in keep):
        return False
    if extra and any(fastener_entry_matches(e, low) for e in extra):
        return True
    if _NOT_ACTUATOR_NAME.search(own):
        return False
    # a servo modelled as an assembly (its case and horn as parts): the case
    # is named for the servo only through the sub-assembly that holds it.
    # That sub-assembly must be the servo itself ("XL,XC-330.stp-1"), not a
    # module that merely mounts one ("gimbal_xh430_module-1").
    return bool(_ACTUATOR_NAME.search(own)
                or (len(path) > 1 and _SERVO_ASSEMBLY.fullmatch(path[-2])))


def _unit_axis(point, direction):
    """``(point, unit direction)`` as arrays, or None for a zero direction.

    The per-axis half of :func:`_on_line`: made once per axis, it is
    compared by :func:`_axes_on_line` with the same operations in the same
    order as before, so the answer does not change by rounding.
    """
    d = np.asarray(direction, float)
    nd = float(np.linalg.norm(d))
    if nd < 1e-9:
        return None
    return np.asarray(point, float), d / nd


def _axes_on_line(axis, line):
    """:func:`_on_line` of two :func:`_unit_axis` results."""
    if axis is None or line is None:
        return False
    p, d = axis
    lp, ld = line
    if abs(float(d @ ld)) < _ACTUATED_PARALLEL:
        return False
    v = p - lp
    return not clearly_below(_ACTUATED_AXIS_TOL,
                             float(np.linalg.norm(v - ld * float(v @ ld))))


def _on_line(point, direction, line):
    """True if the axis ``(point, direction)`` lies on ``line`` (point, dir)."""
    return _axes_on_line(_unit_axis(point, direction), _unit_axis(*line))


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
                c = pick_min(named[n], lambda c: float(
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

    # each axis made a unit vector once: ``units[i]`` is ``lines[i]``'s,
    # extended as ``lines`` grows; ``axis_units[n]`` are part n's axes
    units = []
    axis_units = {n: [_unit_axis(p, d) for p, d in axes[n]] for n in axes}

    def on_shaft(n):
        start, checked[n] = checked.get(n, 0), len(lines)
        units.extend(_unit_axis(*ln[:2]) for ln in lines[len(units):])
        return any(_axes_on_line(a, u)
                   for u in units[start:] for a in axis_units[n])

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
            near = not clearly_below(_TRANSMISSION_REACH, float(
                np.linalg.norm(np.asarray(parts[m].world)[:3, 3] - here)))
            parallel = any(
                abs(float(np.asarray(d, float) @ e)) / np.linalg.norm(d)
                >= _ACTUATED_PARALLEL for _, d in axes[m] for e in dirs)
            if (near and parallel) or on_shaft(m):
                driven.add(m)
                todo.append(m)
    return found


def _fix_joint(j):
    j.jtype, j.lower, j.upper, j.range_origin = "fixed", None, None, None
    j.effort = j.velocity = j.dynamics = j.safety = j.calibration = None
    j.mimic = None


def _motor_mate_lines(comps, adjacency, extra=None, keep=None):
    """``(actuator names, mate axes)``: the parts that are motors, and the
    axis of each of their mates as ``(point, direction, link)``."""
    actuators = {c.name for c in comps
                 if is_actuator_part(c.name, extra=extra, keep=keep)}
    # Drivers are named by LINK: an expanded assembly can hold several parts
    # of one component name (four servos all "XL330-1", one per arm module).
    # the horn of a servo modelled as an assembly turns on its output shaft:
    # its mates give that axis though the horn is not the motor
    horns = {c.name for c in comps
             if len(c.name.split("/")) > 1
             and _SERVO_ASSEMBLY.fullmatch(c.name.split("/")[-2])}
    return actuators, list(_mate_lines(comps, adjacency, actuators | horns))


def motor_axes(comps, adjacency, extra=None, keep=None):
    """The axes a motor turns, read from the mates alone (before there is a
    tree): each motor's mate axes and the shafts it turns through pulleys
    and gears, as ``_unit_axis`` pairs for :func:`on_motor_axis`.  These are
    the axes ``_actuated_decisions`` starts from, so the tree and a
    four-bar's driver keep the hinge ``review_joint_drives`` later calls
    ``motor``.  ``extra``/``keep`` as for :func:`is_actuator_part`."""
    actuators, lines = _motor_mate_lines(comps, adjacency, extra, keep)
    lines += _transmission_lines(comps, adjacency, actuators, lines)
    return [u for u in (_unit_axis(p, d) for p, d, _ln in lines)
            if u is not None]


def on_motor_axis(axis, axes):
    """True if ``axis`` ``(point, direction)`` lies on one of ``axes``
    (:func:`motor_axes`)."""
    if axis is None or not axes:
        return False
    unit = _unit_axis(*axis)
    return any(_axes_on_line(unit, u) for u in axes)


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
    actuators, lines = _motor_mate_lines(comps, adjacency, extra, keep)
    motor_links = {c.link_name for c in comps if c.name in actuators}
    by_link = {c.link_name: c for c in comps}
    # a motor mated only by faces (a propeller seated by two tangent mates)
    # has no mate axis; the joint the tree gives the motor itself carries it
    for j in joints:
        if not is_single_dof(j.jtype) or j.sw_axis_dir is None:
            continue
        for end in (j.parent, j.child):
            if end in motor_links:
                lines.append((j.sw_axis_point, j.sw_axis_dir, end))
    lines += _transmission_lines(comps, adjacency, actuators, lines)
    line_units = [_unit_axis(*ln[:2]) for ln in lines]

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
        if not is_single_dof(j.jtype):
            continue
        if j.name in authored:
            decisions[j.name] = ("authored", "defined by the SW2URDF "
                                 "configuration")
            continue
        if j.sw_axis_dir is None:
            decisions[j.name] = ("unknown", "no recorded axis")
            continue
        axis = _unit_axis(j.sw_axis_point, j.sw_axis_dir)
        drivers = {ln[2] for ln, u in zip(lines, line_units)
                   if _axes_on_line(axis, u)}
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
    kept = sum(is_single_dof(j.jtype) for j in joints)
    print(f"      actuated joints only: {n_motors} motor(s), "
          f"{n_lines} driven axis/axes; {kept} movable joint(s) kept, "
          f"{len(fixed)} fixed")
    # every one, so a real joint fixed by mistake can be found and listed
    # under actuators:
    for name, why in fixed:
        print(f"        fixed ({why}): {name}")
    return [n for n, _ in fixed]
