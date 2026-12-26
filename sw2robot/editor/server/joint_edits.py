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
from dataclasses import dataclass, field
from typing import Any

from sw2robot.exporter.joint_types import can_mimic, is_editor_type, takes_axis

from .joint_values import _PHYS_ELEMS, _PHYS_KEYS, _range_type, _requested_limit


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
