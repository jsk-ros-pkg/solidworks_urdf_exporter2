"""What a joint edit request means, decided once for both kinds of package.

The joint edits that a CAD package and a plain URDF both take are saved
two ways: into joints.yaml and a rebuild (routes_joints.py), or into the
overlay of a plain URDF (urdf_mode.py).  What a request asks -- which joint
an item names, which value a field not sent keeps, which type a range
gives, which item is missed -- is decided here, from the request and the
joints of the URDF the editor serves.  Nothing here knows joints.yaml or
the overlay; the writers of each side take a :class:`Decided` and look up
their own row or entry.

``served`` is always ``(by_name, by_child)`` of the served URDF's
``<joint>`` elements (:func:`commit._joints_of`).
"""
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from sw2robot.exporter.joint_types import can_mimic, is_editor_type, takes_axis

from .joint_values import _PHYS_ELEMS, _PHYS_KEYS, _range_type, _requested_limit


class BadRequest(ValueError):
    """A request that breaks what an edit request may hold (a field of the
    wrong type, a number that is not finite); the message names the field
    and what was expected.  Refused with a 400 before anything is looked
    up, built or changed (:func:`check_request`)."""


@dataclass(frozen=True)
class Field:
    """What one field of an edit request may hold (None: not sent).

    Attributes
    ----------
    what : str
        The words of what is expected, for the refusal.
    ok : callable
        ``ok(value)``: whether a sent value is of that kind.
    each : dict, optional
        For a list of objects: the fields of each item.
    fields : dict, optional
        For an object: its fields.
    null : bool
        Whether a null is taken as the field not sent; False for a field
        whose edit has no meaning for null.
    """
    what: str
    ok: Callable[[Any], bool]
    each: dict | None = None
    fields: dict | None = None
    null: bool = True


def _is_number(v):
    """A finite JSON number; true / false are no numbers, and neither is an
    integer too large for a float."""
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


#: A string (a name as sent: a link, a joint, a colour, a kind).
TEXT = Field("a string", lambda v: isinstance(v, str))
#: A finite number.
NUMBER = Field("a finite number", _is_number)
#: A finite number, not null (a field not sent keeps its default).
SOME_NUMBER = Field("a finite number", _is_number, null=False)
#: true or false.
FLAG = Field("true or false", lambda v: isinstance(v, bool))
#: A list of strings.
TEXTS = Field("a list of strings", lambda v: isinstance(v, list)
              and all(isinstance(x, str) for x in v))


def vector(n):
    """A list of ``n`` finite numbers."""
    return Field(f"a list of {n} finite numbers",
                 lambda v: isinstance(v, list) and len(v) == n
                 and all(_is_number(x) for x in v))


def items(spec):
    """A list of objects, each with the fields ``spec``."""
    return Field("a list of objects", lambda v: isinstance(v, list)
                 and all(isinstance(x, dict) for x in v), each=spec)


def obj(spec=None):
    """An object with the fields ``spec`` (its other fields are left to
    the edit that reads it)."""
    return Field("an object", lambda v: isinstance(v, dict),
                 fields=spec or {})


def check_request(body, spec, at=""):
    """Refuse ``body`` unless every field of ``spec`` it sends is of the
    kind :class:`Field` says; a field not sent or null is the edit's own
    business (unless :attr:`Field.null` is False), as is a field ``spec``
    does not name.  Nothing is looked up:
    the request alone is checked, all of it, before an edit is applied.

    Raises
    ------
    BadRequest
        The body (or an item of it) is not an object, or a field is of the
        wrong kind; the message names the field.
    """
    if not isinstance(body, dict):
        raise BadRequest(f"{at or 'the request'} must be a JSON object, "
                         f"not {_shown(body)}")
    for name, f in spec.items():
        v = body.get(name)
        path = f"{at}.{name}" if at else name
        if v is None and (f.null or name not in body):
            continue
        if v is None or not f.ok(v):
            raise BadRequest(f"'{path}' must be {f.what}, not {_shown(v)}")
        if f.each is not None:
            for i, x in enumerate(v):
                check_request(x, f.each, f"{path}[{i}]")
        if f.fields is not None:
            check_request(v, f.fields, path)


def _shown(v):
    """``v`` as JSON names it, short."""
    import json
    try:
        text = json.dumps(v)
    except ValueError:              # NaN / Infinity as Python reads them
        text = repr(v)
    return text if len(text) <= 40 else text[:37] + "..."


#: The joint used by an item: the child link the page sends.
_CHILD = {"child": TEXT}

#: What each joint edit request may hold (:func:`check_request`), for both
#: kinds of package.
JOINT_REQUESTS = {
    "set_limits": {"sweep": FLAG, "limits": items({
        **_CHILD, "lower": NUMBER, "upper": NUMBER, "continuous": FLAG})},
    "set_physics": {"physics": items({
        **_CHILD, **dict.fromkeys(
            (*_PHYS_KEYS, "effort", "velocity"), NUMBER)})},
    "set_axis": {"joints": TEXTS},
    "set_types": {"changes": items({**_CHILD, "type": TEXT,
                                    "name": TEXT})},
    "set_mimic": {"changes": items({
        **_CHILD, "master": TEXT, "multiplier": SOME_NUMBER,
        "offset": SOME_NUMBER,
        "clear": FLAG})},
    "redetect_couplings": {},
    "set_joint_reviewed": {"link": TEXT, "reviewed": FLAG},
}


@dataclass
class Decided:
    """One item of a request, decided.

    Attributes
    ----------
    item : Any
        The item as the request sent it (the reply names it).
    key : str or None
        The served child link the item names (the joint name for a flip).
    values : dict
        The new values; what they are depends on the edit.
    missed : bool
        The item asks for nothing an edit can do; nothing is written.  An
        item naming a child the served URDF does not have is not missed
        here: each writer looks up its own row or entry (a CAD package
        also finds a row by its component's name).
    """
    item: Any
    key: Any
    values: dict = field(default_factory=dict)
    missed: bool = False


def decide_limits(items, served, sweep=False):
    """The ranges a set_limits request asks for.

    ``values``: ``lower``, ``upper``, ``continuous`` and ``type`` (the type
    the range makes the joint, None when it keeps its own).  A bound not
    sent is the served joint's (:func:`_requested_limit`); a range found by
    the sweep turns a continuous joint revolute (:func:`_range_type`).

    Raises
    ------
    ValueError
        A bound is neither sent nor served.
    """
    by_child = served[1]
    out = []
    for lm in items:
        child = lm.get("child")
        joint = by_child.get(child)
        cont = bool(lm.get("continuous"))
        lo, hi = (0.0, 0.0) if cont else _requested_limit(lm, joint)
        have = joint.get("type") if joint is not None else None
        new_type = None
        if not cont and _range_type(have, sweep) != have:
            new_type = _range_type(have, sweep)
        out.append(Decided(lm, child, {"lower": lo, "upper": hi,
                                       "continuous": cont, "type": new_type}))
    return out


def decide_physics(items, served):
    """The physics a set_physics request asks for.

    ``values``: the fields sent (a None clears one).  ``kept``: of the
    optional elements, the served value of each field not sent -- what the
    joint keeps of it."""
    by_child = served[1]
    out = []
    for it in items:
        child = it.get("child")
        joint = by_child.get(child)
        kept = {}
        for tag, pairs in _PHYS_ELEMS:
            el = None if joint is None else joint.find(tag)
            for attr, k in pairs:
                if k not in it and el is not None and el.get(attr) is not None:
                    kept[k] = float(el.get(attr))
        sent = {k: it[k] for k in (*_PHYS_KEYS, "effort", "velocity")
                if k in it}
        out.append(Decided(it, child, {"sent": sent, "kept": kept}))
    return out


def decide_types(changes):
    """The types a set_types request asks for.

    ``values``: ``type`` (the URDF type) and ``mass_only`` ("mass_only" is
    a type of the page only: a fixed joint whose child keeps its weight
    and drops its geometry; any other type clears it).  An item without a
    child or a type the editor offers is missed."""
    out = []
    for ch in changes:
        child, t = ch.get("child"), ch.get("type")
        ok = is_editor_type(t) and bool(child)
        out.append(Decided(ch, child, {
            "type": "fixed" if t == "mass_only" else t,
            "mass_only": t == "mass_only"}, missed=not ok))
    return out


def type_reply(decided, served):
    """The ``applied`` / ``missed`` entries of a set_types reply, the same
    on both kinds of package: ``{"child": ..., "name": ...}`` per item, the
    child link it names and the joint's name -- as sent, else the served
    joint's of that child; no ``name`` when there is neither.  The page
    shows ``name`` (else ``child``) of a missed item."""
    by_child = served[1]
    out = []
    for d in decided:
        item = d.item if isinstance(d.item, dict) else {}
        name = item.get("name")
        joint = by_child.get(d.key) if isinstance(d.key, str) else None
        if not name and joint is not None:
            name = joint.get("name")
        out.append({"child": d.key, **({"name": name} if name else {})})
    return out


def decide_mimic(changes, served):
    """The couplings a set_mimic request asks for.

    ``values``: ``master`` (as sent), ``multiplier`` (1 when not sent),
    ``offset`` (0 when not sent) and ``clear``.  A joint that is not one
    scalar (fixed, planar, floating) neither follows nor leads a mimic: an
    item that would make it is missed, as is one without a child or a
    master.  A master the served URDF does not name is left to the writer
    (a CAD package also takes a joint's key)."""
    by_name, by_child = served
    out = []
    for ch in changes:
        child, master = ch.get("child"), ch.get("master")
        clear = bool(ch.get("clear"))
        joint = by_child.get(child)
        lead = by_name.get(master)
        missed = (not child
                  or (not clear and (
                      not master
                      or (joint is not None
                          and not can_mimic(joint.get("type")))
                      or (lead is not None
                          and not can_mimic(lead.get("type"))))))
        values = {"master": master, "clear": clear}
        if not missed:
            values["multiplier"] = float(ch.get("multiplier", 1.0))
            values["offset"] = float(ch.get("offset", 0.0))
        out.append(Decided(ch, child, values, missed=missed))
    return out


def decide_axis(joints, served):
    """The joints a set_axis request flips, by served name; one the served
    URDF does not have, or that has no axis (fixed, floating), is missed."""
    by_name = served[0]
    return [Decided(jn, jn, missed=by_name.get(jn) is None
                    or not takes_axis(by_name[jn].get("type")))
            for jn in joints]
