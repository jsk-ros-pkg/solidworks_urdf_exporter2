"""What a link or name edit request means, decided once for both kinds of package.

set_color, set_inertial, rename, reset_names and mass-only are saved two
ways: into joints.yaml and a rebuild (routes_links.py, routes_robot.py,
routes_joints.py), or into the overlay of a plain URDF (urdf_mode.py).
Which link or joint a request names, what is refused and with which
message, what a field not sent or null means, which names are taken or not
allowed and what is left unchanged is decided here, from the request and
what the editor serves.  Nothing here knows joints.yaml or the overlay; the
writers of each side take a :class:`Decided` and look up their own entry
(a CAD package also names a link by its component's key).

The two sides do not offer the same edits;
:data:`SIDES` holds what is each side's, so that a writer holds none of it.
Their replies have one shape (:func:`rename_reply`,
:func:`reset_names_reply`).  tests/test_link_edit_parity.py lists where the
two sides differ.

The rules of a name live here (:func:`rename_request`,
:func:`decide_rename`); what characters a name may have is
:func:`sw2robot.editor.core.name_is_valid`, which the headless setters ask
too.
"""
from sw2robot.editor.core import hex_color, inertial_values, name_is_valid

from .joint_edits import (
    FLAG,
    NUMBER,
    TEXT,
    TEXTS,
    Decided,
    obj,
    vector,
)

#: The refusals of a rename, the same on both sides.
RENAME_REFUSALS = {
    "unknown": "no {kind} '{old}'",
    "taken": "'{new}' already names another {kind}",
}

#: What is particular to each side: the kinds it renames, and the words of
#: refusing a kind it does not.  ``cad`` is a CAD package, ``overlay`` a
#: plain URDF.
SIDES = {
    "cad": {
        "renames": ("link", "joint"),
        "no_rename": "",
    },
    "overlay": {
        "renames": ("link", "joint"),
        "no_rename": "",
    },
}


_LINK = {"link": TEXT}
_VEC3 = vector(3)

#: What each link, robot and collision edit request may hold
#: (:func:`joint_edits.check_request`), for both kinds of package.  An
#: object sent whole (a collision entry, an inertial entry) is checked
#: by the parser of that entry.
LINK_REQUESTS = {
    "set_exclude": {"name": TEXT, "names": TEXTS, "on": FLAG,
                    "clear": FLAG},
    "set_material": {**_LINK, "links": TEXTS, "density": NUMBER},
    "set_masses": {**_LINK, "mass": NUMBER},
    "set_link_inertial": {**_LINK, "inertial": obj()},
    "set_mass_reviewed": {**_LINK, "links": TEXTS, "reviewed": FLAG},
    "set_mass_only": {**_LINK, "on": FLAG},
    "set_frame_only": {**_LINK, "on": FLAG},
    "set_mirror_limb": {**_LINK, "on": FLAG, "plane": TEXT,
                        "rename_from": TEXT, "rename_to": TEXT,
                        "prefix": TEXT, "attach_to": TEXT},
    "set_color": {**_LINK, "color": TEXT},
    "set_inertial": {**_LINK, "mass": NUMBER, "com": _VEC3,
                     "inertia": vector(6)},
    "set_collision": {**_LINK, "entry": obj(), "key": TEXT, "label": TEXT,
                      "base": obj()},
    "set_base": _LINK,
    "set_root_pose": {"xyz": _VEC3, "zdir": _VEC3, "rpy": _VEC3,
                      "absolute": obj({"xyz": _VEC3, "rpy": _VEC3})},
    "rename": {"kind": TEXT, "old": TEXT, "new": TEXT},
    "add_port": {**_LINK, "name": TEXT, "joint_name": TEXT, "xyz": _VEC3,
                 "rpy": _VEC3, "zdir": _VEC3},
    "remove_port": {"name": TEXT},
    "reset_names": {},
}


def invalid_name_message(name, what="name"):
    """The refusal of a name :func:`core.name_is_valid` does not take."""
    return (f"invalid {what} '{name}' -- letters / digits / underscore, "
            f"not starting with a digit")


def rename_request(body):
    """``(kind, old, new)`` of a rename request, stripped; an empty ``new``
    is a reset to the default name.

    Raises
    ------
    ValueError
        No kind the editor renames, no old name, or a new name
        :func:`core.name_is_valid` does not take.
    """
    kind = body.get("kind")
    old = (body.get("old") or "").strip()
    new = (body.get("new") or "").strip()
    if kind not in ("link", "joint") or not old:
        raise ValueError("kind ('link'|'joint') and old required")
    if new != "" and not name_is_valid(new):
        raise ValueError(invalid_name_message(new))
    return kind, old, new


def decide_rename(body, names, side):
    """What a rename request asks of ``side`` (a key of :data:`SIDES`).

    ``names`` is ``{served name: key}`` of the request's kind: the names of
    that kind the editor serves, each with what the side keys it by.

    ``key`` is the key of the old name; ``values``: ``kind``, ``old``,
    ``new``, ``reset`` (an empty new name: back to the default) and
    ``unchanged`` (the new name is the old one: nothing to write).

    Raises
    ------
    ValueError
        As :func:`rename_request`; a kind the side does not rename; an old
        name the editor does not serve; a new name another one has.
    """
    kind, old, new = rename_request(body)
    words = SIDES[side]
    if kind not in words["renames"]:
        raise ValueError(words["no_rename"])
    if old not in names:
        raise ValueError(RENAME_REFUSALS["unknown"].format(kind=kind,
                                                           old=old))
    reset = new == ""
    if not reset and new != old and new in names:
        raise ValueError(RENAME_REFUSALS["taken"].format(new=new,
                                                         kind=kind))
    return Decided(body, names[old], {"kind": kind, "old": old, "new": new,
                                      "reset": reset,
                                      "unchanged": new == old})


def rename_reply(d, still_names=()):
    """The reply of a kept (or unchanged) rename ``d`` of
    :func:`decide_rename`, the same on both sides.  ``still_names`` (when
    any) are the places the rename could not follow, as
    :func:`sw2robot.editor.core.rename_in_urdf` reports them."""
    v = d.values
    out = {"ok": True, "kind": v["kind"], "old": v["old"], "new": v["new"]}
    if still_names:
        out["still_names"] = list(still_names)
    return out


def reset_names_reply(d):
    """The reply of a reset_names ``d`` of :func:`decide_reset_names`: the
    number of renames dropped, the same on both sides."""
    return {"ok": True, "reset": d.values["count"]}


def decide_reset_names(renamed):
    """What a reset_names request drops: every rename back to its default.

    ``renamed`` is ``{"link": ..., "joint": ...}``, each the side's
    renames ``{key: name}`` (None when the side keeps none of that kind).
    ``values``: ``gone_keys`` the keys whose rename is dropped, ``gone``
    the names a rename gave that are no default name too (both by kind)
    and ``count`` the renames dropped; ``missed`` when the side keeps no
    renames at all."""
    kept = {tag: v for tag, v in renamed.items() if v is not None}
    gone = {tag: {str(n) for n in (v or {}).values()}
            - {str(k) for k in (v or {})} for tag, v in renamed.items()}
    keys = {tag: list(v or {}) for tag, v in renamed.items()}
    return Decided(None, None, {"gone": gone, "gone_keys": keys,
                                "count": sum(len(v or {})
                                             for v in kept.values())},
                   missed=not kept)


def decide_color(body, links, knows=None):
    """The colour a set_color request asks for a link.

    ``key`` is the link as sent; ``values["color"]`` the colour as
    ``'#rrggbb'``, None to remove the override (a colour null, empty or
    not sent).  The link is refused before the colour, on both sides.

    ``links`` are the links the editor serves; None when the side also
    takes other names of a link and only its build tells which (a CAD
    package: its build refuses a name that reaches no link).  Such a side
    gives ``knows(link)``: whether, before a build, the name may reach a
    link or a part.  A colour that is refused anyway is refused as an
    unknown link first when ``knows`` says no; a good colour is left to
    the build.

    Raises
    ------
    ValueError
        A link not in ``links`` (or, with a malformed colour, one
        ``knows`` does not know), then a colour that is not six hex digits.
    """
    link = body.get("link")
    unknown = f"no such link: {link}"
    if links is not None and link not in links:
        raise ValueError(unknown)
    try:
        color = hex_color(body.get("color"))
    except ValueError:
        if knows is not None and not knows(link):
            raise ValueError(unknown) from None
        raise
    return Decided(body, link, {"color": color})


def decide_inertial(body, links):
    """The inertial a set_inertial request asks for a link of ``links``.

    ``values``: ``mass``, ``com`` and ``inertia`` as floats; a None (null
    or not sent) keeps the served value.

    Raises
    ------
    ValueError, TypeError
        No link, a link not in ``links``, or a value
        :func:`core.inertial_values` refuses.
    """
    link = body.get("link")
    if not link:
        raise ValueError("link required")
    if link not in links:
        raise ValueError(f"no such link: {link}")
    mass, com, inertia = inertial_values(
        body.get("mass"), body.get("com"), body.get("inertia"))
    return Decided(body, link, {"mass": mass, "com": com, "inertia": inertia})


def decide_mass_only(body):
    """What a set_mass_only request asks: ``key`` the link as sent,
    ``values["on"]`` whether it turns mass-only (True when not sent)."""
    return Decided(body, body.get("link"),
                   {"on": bool(body.get("on", True))})


def mass_only_lists(add, remove):
    """``{list: (add, remove)}`` of what turning the links ``add``
    mass-only and ``remove`` back writes: mass-only and frame-only are two
    ways to drop a shape, and asking for the weight back leaves frame-only
    in the same edit."""
    return {"mass_only": (sorted(add), sorted(remove)),
            "frame_only": ((), sorted(add))}
