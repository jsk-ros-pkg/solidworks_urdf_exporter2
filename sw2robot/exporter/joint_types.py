"""What each joint type is, written once.

Every other module -- the exporter, the editor's server and, through the
generated ``editor/web/joint-types.js``, the page -- asks this one instead of
writing its own list of joint types.  It imports nothing from the package, so
anything can import it without a cycle.

A question is asked by name (:func:`is_movable`, :func:`has_range`, ...).  A
type this module does not know answers every question with ``False`` (and
:func:`dof` with ``None``).
"""

from __future__ import annotations

import json
from typing import Literal, NamedTuple


class JointTypeFacts(NamedTuple):
    dof: int             # how many coordinates the joint's position has
    has_range: bool      # its <limit> carries a lower/upper travel range
    takes_axis: bool     # it has an <axis> (a planar joint's is its normal)
    turns: bool          # one of its coordinates is a turn about that axis
    editor_only: bool    # the editor offers it, URDF has no such type


# The URDF joint types, in the order the joint config lists them, then the
# editor's own: a link kept for its mass only (a fixed joint underneath).
FACTS: dict[str, JointTypeFacts] = {
    "fixed":      JointTypeFacts(0, False, False, False, False),
    "revolute":   JointTypeFacts(1, True,  True,  True,  False),
    "continuous": JointTypeFacts(1, False, True,  True,  False),
    "prismatic":  JointTypeFacts(1, True,  True,  False, False),
    "planar":     JointTypeFacts(3, False, True,  True,  False),
    "floating":   JointTypeFacts(6, False, False, False, False),
    "mass_only":  JointTypeFacts(0, False, False, False, True),
}

# The joint types the CAD graph (graph.json) may declare: URDF's, plus the
# multi-DOF ones a CAD joint can be.  URDF cannot express cylindrical or ball;
# the build keeps them FIXED and says so.
JointType = Literal["fixed", "revolute", "continuous", "prismatic",
                    "cylindrical", "planar", "ball", "floating"]

MASS_ONLY = "mass_only"
URDF_JOINT_TYPES = tuple(t for t, f in FACTS.items() if not f.editor_only)
EDITOR_JOINT_TYPES = tuple(FACTS)
SINGLE_DOF_JOINT_TYPES = tuple(t for t in URDF_JOINT_TYPES if FACTS[t].dof == 1)
MULTI_DOF_URDF_JOINT_TYPES = tuple(t for t in URDF_JOINT_TYPES
                                   if FACTS[t].dof > 1)
MOVABLE_JOINT_TYPES = tuple(t for t in URDF_JOINT_TYPES if FACTS[t].dof > 0)


def _fact(jtype, name, default=False):
    facts = FACTS.get(jtype) if isinstance(jtype, str) else None
    return default if facts is None else getattr(facts, name)


def is_urdf_type(jtype) -> bool:
    """``jtype`` is a type a URDF <joint> can have."""
    return jtype in URDF_JOINT_TYPES


def is_editor_type(jtype) -> bool:
    """``jtype`` is a type the editor accepts for a joint (URDF's + mass_only)."""
    return jtype in EDITOR_JOINT_TYPES


def is_editor_only(jtype) -> bool:
    """``jtype`` is the editor's own (``mass_only``), not a URDF type."""
    return _fact(jtype, "editor_only")


def dof(jtype) -> int | None:
    """How many coordinates a URDF joint of ``jtype`` has (None: no such type)."""
    return FACTS[jtype].dof if is_urdf_type(jtype) else None


def is_movable(jtype) -> bool:
    """A URDF joint of ``jtype`` moves: one degree of freedom or several."""
    return (dof(jtype) or 0) > 0


def is_single_dof(jtype) -> bool:
    """A URDF joint of ``jtype`` moves along one coordinate (revolute etc.)."""
    return dof(jtype) == 1


def is_multi_dof(jtype) -> bool:
    """A URDF joint of ``jtype`` has several coordinates (planar, floating)."""
    return (dof(jtype) or 0) > 1


def at_most_one_dof(jtype) -> bool:
    """A URDF joint of ``jtype`` is fixed or moves along one coordinate."""
    return dof(jtype) in (0, 1)


def has_range(jtype) -> bool:
    """URDF wants a <limit> with lower/upper on a joint of ``jtype``."""
    return _fact(jtype, "has_range")


# The range a joint gets when nothing gives it one (no limit mate, no
# declared range, no row value): URDF needs numbers on a revolute and a
# prismatic joint, so the build writes these, but they say nothing about the
# joint.  This is the one place that decides them; ask placeholder_range.
PLACEHOLDER_RANGES = {"revolute": (-3.141592, 3.141592),
                      "prismatic": (-0.05, 0.05)}

# Where one end of a joint's range comes from (RangeEnd.source):
RANGE_LIMIT_MATE = "limit_mate"   # a SolidWorks limit mate (``mate``: its name)
RANGE_DECLARED = "declared"       # a joint the CAD graph declares
RANGE_SW2URDF = "sw2urdf"         # an SW2URDF add-in configuration saved
                                  # in the CAD (modelparts/sw2urdf.py)
RANGE_CONFIG = "config"           # stated in the joint config (joints.yaml)
RANGE_COMPUTED = "computed"       # worked out by the build (closed loops,
                                  # a mimic follower's reach)
RANGE_NONE = "none"               # nothing gives one: the value is the
                                  # placeholder (placeholder_range)
RANGE_SOURCES = (RANGE_LIMIT_MATE, RANGE_DECLARED, RANGE_SW2URDF,
                 RANGE_CONFIG, RANGE_COMPUTED, RANGE_NONE)


def placeholder_range(jtype) -> tuple[float, float]:
    """``(lower, upper)`` a joint of ``jtype`` gets when nothing gives it a
    range: +-0.05 m for a slide, +-3.141592 rad otherwise (a type without a
    range never writes it)."""
    return PLACEHOLDER_RANGES.get(jtype, PLACEHOLDER_RANGES["revolute"])


def range_end(source, mate=None) -> dict:
    """Where one end of a joint's range comes from, as the build carries it
    and ``<urdf stem>.links.json`` records it: ``{"source": one of
    RANGE_SOURCES}``, with ``"mate"`` for a limit mate's name."""
    if source not in RANGE_SOURCES:
        raise ValueError(f"unknown range source {source!r}")
    out = {"source": source}
    if source == RANGE_LIMIT_MATE and mate:
        out["mate"] = str(mate)
    return out


def range_origin(lower, upper=None) -> dict:
    """``{"lower": range_end, "upper": range_end}``; ``upper`` defaults to
    ``lower``.  Each argument is a range_end dict or a source name."""
    def end(x):
        return dict(x) if isinstance(x, dict) else range_end(x)
    return {"lower": end(lower), "upper": end(lower if upper is None
                                              else upper)}


def placeholder_origin() -> dict:
    """The range origin of a joint that has only the placeholder range."""
    return range_origin(RANGE_NONE)


def turned_origin(origin):
    """``origin`` for the range negated and swapped (the joint's sense
    turned around): each end's origin goes with its value."""
    if not origin:
        return origin
    return {"lower": origin["upper"], "upper": origin["lower"]}


def is_placeholder_end(origin, end) -> bool:
    """The ``end`` (``"lower"``/``"upper"``) of a joint with range ``origin``
    is only the placeholder: nothing states it."""
    return bool(origin) and (origin.get(end) or {}).get(
        "source") == RANGE_NONE


def takes_axis(jtype) -> bool:
    """A joint of ``jtype`` has an <axis> (a planar joint's plane normal)."""
    return _fact(jtype, "takes_axis")


def turns(jtype) -> bool:
    """A joint of ``jtype`` turns about its axis (revolute, continuous, planar)."""
    return _fact(jtype, "turns")


def is_rotary(jtype) -> bool:
    """A joint of ``jtype`` is one turn about a line (revolute, continuous)."""
    return turns(jtype) and is_single_dof(jtype)


# URDF: "<axis> (optional: defaults to (1,0,0))".  Every reader of a joint
# without an <axis>, and every edit that writes one in, asks this.
URDF_DEFAULT_AXIS = (1.0, 0.0, 0.0)


def urdf_axis_xyz(joint_el):
    """The axis of URDF ``<joint>`` element ``joint_el`` as three floats:
    its ``<axis xyz>``, or the URDF default when it has none."""
    ax = joint_el.find("axis")
    xyz = None if ax is None else ax.get("xyz")
    if xyz is None:
        return URDF_DEFAULT_AXIS
    return tuple(float(v) for v in xyz.split())


def can_mimic(jtype) -> bool:
    """A joint of ``jtype`` can be a mimic follower or master: one scalar."""
    return is_single_dof(jtype)


# ---- the page's copy ------------------------------------------------------
# editor/web/joint-types.js is made from FACTS by page_module() and checked
# against it by tests/test_joint_types.py; regenerate it with
#   python -m sw2robot.exporter.joint_types > sw2robot/editor/web/joint-types.js

def retype_drops(jtype):
    """The elements a joint loses when an edit makes it ``jtype``.

    A type without a range loses its ``<limit>``; one of several degrees
    of freedom its ``<mimic>`` and physics.  The ``<axis>`` goes only where
    the URDF has none for the type (floating): a fixed joint keeps the axis
    it had, as the CAD build writes it, so a joint made fixed and back
    turns about the same axis."""
    drops = []
    if not has_range(jtype):
        drops.append("limit")
    if not takes_axis(jtype) and jtype != "fixed":
        drops.append("axis")
    if is_multi_dof(jtype):
        drops.extend(("mimic", "dynamics", "safety_controller",
                      "calibration"))
    return tuple(drops)


def page_module() -> str:
    """The ES module the page imports: FACTS and the same questions."""
    table = json.dumps({t: f._asdict() for t, f in FACTS.items()}, indent=2)
    return f"""\
// GENERATED from sw2robot/exporter/joint_types.py -- do not edit by hand.
// Regenerate: python -m sw2robot.exporter.joint_types > sw2robot/editor/web/joint-types.js
// What each joint type is; ask these instead of writing a list of types.
const FACTS = {table};
// URDF: <axis> defaults to (1,0,0); a joint without one turns about x.
export const URDF_DEFAULT_AXIS = {json.dumps(list(URDF_DEFAULT_AXIS))};

const fact = (t, name) => (Object.hasOwn(FACTS, t) ? FACTS[t][name] : false);
export const EDITOR_JOINT_TYPES = Object.keys(FACTS);
export const URDF_JOINT_TYPES = EDITOR_JOINT_TYPES.filter(t => !FACTS[t].editor_only);
export const isUrdfType = t => URDF_JOINT_TYPES.includes(t);
export const isEditorType = t => EDITOR_JOINT_TYPES.includes(t);
export const isEditorOnly = t => fact(t, 'editor_only');
export const dof = t => (isUrdfType(t) ? FACTS[t].dof : null);
export const isMovable = t => (dof(t) ?? 0) > 0;
export const isSingleDof = t => dof(t) === 1;
export const isMultiDof = t => (dof(t) ?? 0) > 1;
export const atMostOneDof = t => dof(t) === 0 || dof(t) === 1;
export const hasRange = t => fact(t, 'has_range');
export const takesAxis = t => fact(t, 'takes_axis');
export const turns = t => fact(t, 'turns');
export const isRotary = t => turns(t) && isSingleDof(t);
export const canMimic = t => isSingleDof(t);
"""


if __name__ == "__main__":
    import sys

    sys.stdout.write(page_module())
