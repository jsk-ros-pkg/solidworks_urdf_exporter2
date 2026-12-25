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

The two sides still word some refusals differently and do not offer the
same edits (a plain URDF renames no link); :data:`SIDES` holds what is
each side's, so that a writer holds none of it.  tests/test_link_edit_parity.py
lists where the two sides differ.

The rules of a name live here (:func:`rename_request`,
:func:`decide_rename`); what characters a name may have is
:func:`sw2robot.editor.core.name_is_valid`, which the headless setters ask
too.
"""
from sw2robot.editor.core import hex_color, inertial_values, name_is_valid

from .joint_edits import Decided

#: What is particular to each side: the kinds it renames, and the words of
#: its refusals.  ``cad`` is a CAD package, ``overlay`` a plain URDF.
SIDES = {
    "cad": {
        "renames": ("link", "joint"),
        "no_rename": "",
        "unknown": "no {kind} '{old}'",
        "taken": "'{new}' already names another {kind}",
    },
    "overlay": {
        "renames": ("joint",),
        "no_rename": "link rename is not yet supported in URDF-input mode",
        "unknown": "no such {kind}: {old}",
        "taken": "name '{new}' already used by '{other}'",
    },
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
        raise ValueError(words["unknown"].format(kind=kind, old=old))
    reset = new == ""
    if not reset and new != old and new in names:
        raise ValueError(words["taken"].format(new=new, kind=kind,
                                               other=names[new]))
    return Decided(body, names[old], {"kind": kind, "old": old, "new": new,
                                      "reset": reset,
                                      "unchanged": new == old})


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


def decide_color(body, links):
    """The colour a set_color request asks for a link.

    ``key`` is the link as sent; ``values["color"]`` the colour as
    ``'#rrggbb'``, None to remove the override (a colour null, empty or
    not sent).  ``links`` are the links the editor serves; None when the
    side also takes other names of a link (a CAD package: its build
    refuses a name that reaches no link).

    Raises
    ------
    ValueError
        A link not in ``links``, then a colour that is not six hex digits.
    """
    link = body.get("link")
    if links is not None and link not in links:
        raise ValueError(f"no such link: {link}")
    return Decided(body, link, {"color": hex_color(body.get("color"))})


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
