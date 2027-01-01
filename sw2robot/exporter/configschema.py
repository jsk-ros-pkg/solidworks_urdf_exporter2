"""The one description of a joints.yaml, and the one check against it.

Every section of the file, its shape, the keys of its entries and the kind
of every value is written down here (:data:`TOP_LEVEL`, :data:`ROW`,
:data:`PORT`, :data:`MIRROR_LIMB`).  :func:`problems` holds a loaded config
to it and gives every problem of the file at once; :func:`check` raises them
together as one :class:`~.jointcfg.ConfigError`.  The build
(:func:`~.modelparts.assemble.build_model`: the command line,
sw2robot-check, the editor's rebuild and the MCP server) calls
:func:`check`; the editor's commit check (:func:`~.jointcfg.validate`)
reports :func:`problems`.  The earlier partial checks are parts of this one:
the shape of the list and mapping sections stays with
:func:`~.sectioncfg.check_sections`, the top-level keys with
:func:`~.jointcfg.unknown_key_problems`, a row's type and limits with
:func:`~.jointcfg.row_value_problems`, the CAD switches with
:func:`~.jointcfg.cad_setting_problems`.

A section whose own reader already refuses an unknown key or a wrong value,
naming it (``collision:``, ``variants:``, ``gazebo_sensors:`` ...), is
described as :data:`OWN_READER`: its reader is where its entries are
checked, and checking them here too would be a second copy of that rule.

A number may be written in quotes everywhere a number goes (``'1.57'``);
:func:`check` turns such a text into the float, in place, so every reader
gets a number.  A text holding several numbers (``'0 0 1'``) is refused
wherever a list of numbers goes.
"""

from __future__ import annotations

import difflib
import math

#: What a value must be, by name; each kind is one checker below.
NUMBER = "number"
VECTOR3 = "list of three numbers"
BOOL = "true or false"
NAME = "a name"
MAPPING = "a mapping"
NUMBERS = "list of numbers"
MIMIC = "mimic"
ANY = "any"
NAME_OR_FALSE = "a name, or false"
#: A row's type and limits: :func:`~.jointcfg.row_value_problems` says
#: what is wrong with one; a quoted number is turned into the float.
ROW_VALUE = "row value"

#: The sections whose own reader checks their entries (see module doc).
OWN_READER = "checked by its own reader"

#: A ``joints:`` row's nested mappings and their keys, in URDF write order.
DYNAMICS = ("damping", "friction")
SAFETY = ("soft_lower_limit", "soft_upper_limit", "k_position", "k_velocity")
CALIBRATION = ("rising", "falling")
MIMIC_KEYS = {"joint": NAME, "multiplier": NUMBER, "offset": NUMBER,
              "poly": NUMBERS,
              # the master's range a computed range was worked out over
              "over": NUMBERS}

#: The keys of a ``joints:`` row and the kind of each value.
ROW = {
    "parent": NAME,
    "child": NAME,
    "between": "parent and child",      # the old form: [parent, child]
    "type": ROW_VALUE,                  # one of jointcfg.JOINT_TYPES
    "name": NAME,
    "lower": ROW_VALUE,
    "upper": ROW_VALUE,
    "axis_point": VECTOR3,
    "axis_dir": VECTOR3,
    "flip_axis": BOOL,
    "mimic": MIMIC,
    "effort": ROW_VALUE,
    "velocity": ROW_VALUE,
    "dynamics": dict.fromkeys(DYNAMICS, NUMBER),
    "safety_controller": dict.fromkeys(SAFETY, NUMBER),
    "safety": dict.fromkeys(SAFETY, NUMBER),    # alias of safety_controller
    "calibration": dict.fromkeys(CALIBRATION, NUMBER),
}

#: Row keys that files in use hold and nobody reads: a note names each, no
#: error, so such a file keeps building as before.
OLD_ROW_KEYS = {"axis": "the axis is axis_dir: (document frame)"}

#: The keys of a ``ports:`` entry.
PORT = {"parent": NAME, "link": NAME, "xyz": VECTOR3, "rpy": VECTOR3,
        "name": NAME, "joint_name": NAME}

#: The keys of a ``mirror_limbs:`` entry.
MIRROR_LIMB = {"root": NAME, "plane": NAME, "rename": MAPPING,
               "prefix": NAME, "attach_to": NAME}

#: Each top-level key and what its value is: a kind, ``[entry keys]`` for a
#: list of mappings, or :data:`OWN_READER`.  The keys are exactly
#: :data:`~.jointcfg.TOP_LEVEL_KEYS` (tests/test_config_schema.py).
TOP_LEVEL = {
    "base": NAME,
    "joints": [ROW],
    "ports": [PORT],
    "mirror_limbs": [MIRROR_LIMB],
    "root_rpy": VECTOR3,
    "root_xyz": VECTOR3,
    "root_z_offset": NUMBER,
    "root_link_name": NAME_OR_FALSE,    # falsy keeps the part's name
    "up_axis": NAME,
    "density": NUMBER,
    "cad_ranges_in_rows": BOOL,
    # the shape of these is sectioncfg.check_sections'; their entries are
    # link or part names the build resolves
    "link_names": OWN_READER, "joint_names": OWN_READER,
    "colors": OWN_READER, "frame_only": OWN_READER,
    "mass_only": OWN_READER, "exclude": OWN_READER,
    # honor_*: jointcfg.cad_setting_problems
    "honor_solve_as_rigid": OWN_READER, "honor_lock_rotation": OWN_READER,
}


#: The other ways to write a switch: a number, or the word in quotes.
_BOOL_TEXTS = {"1": True, "true": True, "0": False, "false": False}


def _top_level():
    from .jointcfg import TOP_LEVEL_KEYS
    return {key: TOP_LEVEL.get(key, OWN_READER) for key in TOP_LEVEL_KEYS}


def _number(value):
    """``(ok, float or the value)``: a number, or a text holding one."""
    if isinstance(value, bool):
        return False, value
    if isinstance(value, (int, float)):
        return math.isfinite(value), value
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return False, value
        return math.isfinite(number), number
    return False, value


def _is_name(value):
    return isinstance(value, (str, int, float)) and not isinstance(value,
                                                                   bool)


def _nearest(key, known, nested=None):
    """``"; did you mean 'x'?"``, ``"; it belongs under 'dynamics:'"`` or
    ''."""
    text = str(key)
    for owner, keys in (nested or {}).items():
        if text in keys:
            return f"; it belongs under '{owner}:'"
    known = [str(k) for k in known]
    close = difflib.get_close_matches(text, known, n=1, cutoff=0.6) or [
        k for k in known if len(text) >= 3 and k.startswith(text)][:1]
    if close:
        return f"; did you mean {close[0]!r}?"
    for owner, keys in (nested or {}).items():
        close = difflib.get_close_matches(text, keys, n=1, cutoff=0.75)
        if close:
            return f"; did you mean {close[0]!r} under '{owner}:'?"
    return ""


class _Checker:
    """Walks a config, collecting problems and turning quoted numbers into
    floats in place."""

    def __init__(self):
        self.problems = []
        self.notes = []

    def say(self, where, text):
        self.problems.append(f"{where}: {text}")

    def value(self, where, holder, key, kind):
        """Check ``holder[key]`` against ``kind``; None is always unset."""
        value = holder[key]
        if value is None or kind in (ANY, OWN_READER):
            return
        at = f"{where}: {key}" if where else str(key)
        if isinstance(kind, dict):
            self.mapping(at, value, kind)
        elif kind == NUMBER:
            ok, number = _number(value)
            if not ok:
                self.say(at, f"{value!r} is not a number")
            elif number is not value:
                holder[key] = number
        elif kind in (VECTOR3, NUMBERS):
            if isinstance(value, tuple):        # a config made in Python
                value = holder[key] = list(value)
            if not isinstance(value, list) or (kind == VECTOR3
                                               and len(value) != 3):
                self.say(at, f"{value!r} is not a {kind} ([x, y, z])"
                         if kind == VECTOR3 else
                         f"{value!r} is not a {kind}")
                return
            for i in range(len(value)):
                ok, number = _number(value[i])
                if not ok:
                    self.say(at, f"{value[i]!r} in {value!r} is not a "
                             "number")
                elif number is not value[i]:
                    value[i] = number
        elif kind == BOOL:
            text = str(value).lower()
            if text in _BOOL_TEXTS:             # 1, or 'true' in quotes
                holder[key] = _BOOL_TEXTS[text]
            elif not isinstance(value, bool):
                self.say(at, f"{value!r} is not true or false")
        elif kind == ROW_VALUE:
            ok, number = _number(value)
            if ok and number is not value:
                holder[key] = number
        elif kind in (NAME, NAME_OR_FALSE):
            if not (_is_name(value)
                    or (kind == NAME_OR_FALSE and value is False)):
                self.say(at, f"{value!r} is not a name")
        elif kind == MAPPING:
            if not isinstance(value, dict):
                self.say(at, f"{value!r} is not a mapping")
        elif kind == MIMIC:
            if value is False:
                return
            self.mapping(at, value, MIMIC_KEYS)
        elif kind == "parent and child":
            if not (isinstance(value, list) and len(value) == 2
                    and all(_is_name(v) for v in value)):
                self.say(at, f"{value!r} is not [parent, child]")
        else:                                           # pragma: no cover
            raise AssertionError(f"no checker for {kind!r}")

    def mapping(self, where, value, keys, nested=None, old=None):
        """Check a mapping's keys and values against ``keys``; a key of
        ``old`` (key -> what to write instead) is a note."""
        if not isinstance(value, dict):
            self.say(where, f"expected a mapping, got "
                     f"{type(value).__name__} {value!r}")
            return
        for key in list(value):
            if key in (old or {}):
                self.notes.append(f"{where}: {key!r} is not read; "
                                  f"{old[key]}")
                continue
            if key not in keys:
                self.say(where, f"unknown key {key!r}"
                         + _nearest(key, keys, nested))
                continue
            self.value(where, value, key, keys[key])

    def entries(self, section, value, keys):
        """A list section of mappings, each checked against ``keys``."""
        if not isinstance(value, list):
            self.say(section, f"expected a list of entries (- {{...}}), "
                     f"got {type(value).__name__} {value!r}")
            return
        for i, entry in enumerate(value):
            self.mapping(f"{section} entry {i + 1}", entry, keys)


def _row_where(row, i):
    from .jointcfg import _row_ends
    ends = _row_ends(row)
    return (f"joints row {ends[0]} -> {ends[1]}" if ends
            else f"joints row {i + 1}")


def _rows(checker, rows):
    """The ``joints:`` rows: keys, values, two rows for one child or with
    one joint name."""
    from .jointcfg import _row_ends, row_value_problems
    from .jointref import row_id

    nested = {k: v for k, v in ROW.items() if isinstance(v, dict)}
    by_child, by_key = {}, {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        where = _row_where(row, i)
        problems_before = len(checker.problems)
        checker.mapping(where, row, ROW, nested, OLD_ROW_KEYS)
        checker.problems += row_value_problems(row)
        ends = _row_ends(row)
        if ends is None:
            if len(checker.problems) == problems_before:
                checker.problems.append(
                    f"joints row {row!r} names no parent and child (needs "
                    "parent: + child:, or between: [a, b])")
            continue
        if not all(_is_name(e) for e in ends):
            continue
        by_child.setdefault(str(ends[1]), []).append(row)
        by_key.setdefault(row_id(row), []).append(row)
    twice = set()
    for child, same in by_child.items():
        distinct = [r for k, r in enumerate(same) if r not in same[:k]]
        if len(distinct) > 1:
            twice.update(map(id, same))
            parents = ", ".join(str(_row_ends(r)[0]) for r in distinct)
            checker.say("joints", f"child {child!r} appears in "
                        f"{len(distinct)} joints rows, under {parents} (a "
                        "link has one parent joint)")
        elif len(same) > 1:
            checker.notes.append(
                f"joints: the row for child {child!r} is written "
                f"{len(same)} times alike; one is read")
    for key, same in by_key.items():
        distinct = [r for k, r in enumerate(same) if r not in same[:k]]
        if len(distinct) > 1 and not all(id(r) in twice for r in distinct):
            rows_text = ", ".join(_row_where(r, 0).removeprefix("joints row ")
                                  for r in distinct)
            checker.say("joints", f"joint key {key!r} is used by "
                        f"{len(distinct)} joints rows ({rows_text}); a joint "
                        "name names one joint")


def problems(cfg, notes=None):
    """Every problem of the loaded config ``cfg``, one message each.

    Quoted numbers are turned into floats in ``cfg`` as they are checked.
    The shape of the sections :func:`~.sectioncfg.check_sections` reads is
    checked first; a section of the wrong shape is the one problem given,
    as the rest is not read past it.

    Parameters
    ----------
    cfg : dict or None
    notes : list, optional
        Takes a line for what is no problem but is said (a row written
        twice alike).

    Returns
    -------
    list of str
    """
    from .jointcfg import (
        ConfigError,
        cad_setting_problems,
        unknown_key_problems,
    )
    from .sectioncfg import check_sections

    if not cfg:
        return []
    if not isinstance(cfg, dict):
        return [f"the top level must be a mapping, got "
                f"{type(cfg).__name__}"]
    try:
        check_sections(cfg)
    except ConfigError as e:
        return [str(e)]
    checker = _Checker()
    checker.problems += unknown_key_problems(cfg)
    for key, kind in _top_level().items():
        if key not in cfg or cfg[key] is None:
            continue
        if kind == [ROW]:
            _rows(checker, cfg[key])
        elif isinstance(kind, list):
            checker.entries(key, cfg[key], kind[0])
        else:
            checker.value("", cfg, key, kind)
    checker.problems += cad_setting_problems(cfg)
    if notes is not None:
        notes += checker.notes
    return checker.problems


def check(cfg):
    """Raise every problem of ``cfg`` (:func:`problems`) as one
    :class:`~.jointcfg.ConfigError`; print its notes.  Quoted numbers are
    floats in ``cfg`` afterwards.

    Parameters
    ----------
    cfg : dict or None
    """
    from .jointcfg import ConfigError
    from .sectioncfg import check_sections

    # a section of the wrong shape is raised as its reader words it
    check_sections(cfg)
    notes = []
    found = problems(cfg, notes)
    if found:
        raise ConfigError("joints.yaml: " + "; ".join(found))
    for line in notes:
        print(f"note: {line}")
