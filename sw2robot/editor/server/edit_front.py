"""The one front of the editor's edits of joints.yaml.

Every edit request does the same steps around what is its own: read the
JSON body, refuse without a package, choose the way of saving (joints.yaml
and a rebuild for a CAD package, the overlay for a plain URDF), find and
read ``<name>.joints.yaml``, make the package's names and the editable
document of it once, save the edited text through
:func:`commit.edit_package` and turn the result, or a refusal, into the
reply.  :func:`run_edit` does those steps; an :class:`Edit` names only what
is particular to its edit.

An edit's CAD function is ``cad(ctx, body)``.  It changes ``ctx.doc`` and
returns a :class:`Save` (what ``edit_package`` needs, and the reply), or
raises :class:`Answer` to reply without saving (a refusal, or a request
that has nothing to save).  It does not open joints.yaml, does not read the
body, does not reply and does not catch the errors of the common steps:
those (:class:`commit.EditRefused`, ``ConfigError``, ...) reach the
dispatcher, which answers each the same way for every route.

The plain-URDF function of an edit sits in the same :class:`Edit`, next to
its CAD function; the overlay is saved by ``_um_reply``, the one place that
keeps an edit in URDF mode.
"""
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from sw2robot.exporter.names import package_names

from .commit import edit_package
from .joint_edits import BadRequest, check_request
from .package import _cad_mode
from .yamldoc import _parse_doc


class Answer(Exception):
    """Reply ``payload`` with ``status`` and save nothing.

    Raised by an edit for a refusal of its own (a bad value, a name it
    cannot edit) and for a request it answers without saving."""

    def __init__(self, payload, status=200):
        super().__init__(payload.get("error", "") if isinstance(payload, dict)
                         else "")
        self.payload = payload
        self.status = status


def refuse(message, status=400):
    """An :class:`Answer` ``{"error": message}`` with ``status``."""
    return Answer({"error": message}, status)


@dataclass
class Save:
    """What an edit hands to :func:`commit.edit_package`, and its reply.

    Attributes
    ----------
    label, kind, wants, build
        As for :func:`commit.edit_package`; the text saved is ``ctx.doc.text``.
    reply : callable
        ``reply(result)`` -> the JSON reply of a kept edit (``result`` the
        :class:`commit.EditResult`); it may log and do the steps that follow
        a kept edit.
    checked : callable, optional
        ``checked(result)``, called right after ``edit_package`` and before
        a failed rebuild is answered; it may raise :class:`Answer`.  Only an
        edit whose build reports a refusal of its own needs it.
    """
    label: str
    kind: str
    wants: list
    reply: Callable[[Any], dict]
    build: Callable[[], None] | None = None
    checked: Callable[[Any], None] | None = None


#: ``Edit.urdf`` of an edit whose CAD function also runs on a plain URDF
#: package (it then needs a joints.yaml as in CAD mode).
SAME_AS_CAD = "same as CAD"


@dataclass
class Edit:
    """What is particular to one edit request.

    Attributes
    ----------
    cad : callable or str
        ``cad(ctx, body)`` -> :class:`Save` for a CAD package; a str is the
        message of the 400 that refuses the edit there.
    urdf : tuple, str
        For a plain URDF package: ``(setter, args)`` runs
        ``setter(state, *args(body))`` through ``_um_reply``; a str is the
        message of the 400 that refuses it; :data:`SAME_AS_CAD` runs ``cad``
        there too.
    label : callable, optional
        ``label(body)`` -> the undo label of the edit on a plain URDF package
        (needed with a ``(setter, args)`` ``urdf``), asked once the setter
        has taken the request.  It is made by the same function of words as
        the CAD function's :attr:`Save.label`, so both kinds of package name
        one edit alike.
    needs : callable, optional
        ``needs(body)`` is false for a request that names nothing to edit:
        it is refused like one without a package, with ``needs_message``.
    needs_message : str
        The message of a request without a package (or without what
        ``needs`` asks).
    before : callable, optional
        ``before(ctx, body)``, a step for both kinds of package, run before
        the way of saving is chosen; it may raise :class:`Answer`, and what
        it returns is ``ctx.before``.
    check : callable, optional
        ``check(ctx, body)``, a step of a CAD package run before joints.yaml
        is looked for; it may raise :class:`Answer`, and what it returns is
        ``ctx.checked``.
    missing : str
        The message of the 400 without ``<name>.joints.yaml``; ``{name}`` is
        the package's name.
    also_needs : tuple of str
        Other package files that must be there, refused with ``missing``.
    reads_body : bool
        False for an edit that takes no body: the request's body is not
        read (a malformed one is not refused) and ``body`` is ``{}``.
    entry : callable, optional
        For an edit whose request replaces an entry whole:
        ``entry(ctx, body, raw)`` -> ``raw`` (the request's ``base``, or
        :data:`ON_DISK` for the entry joints.yaml holds) normalised, so
        that :func:`refuse_stale` can compare them.
    """
    cad: Any
    urdf: Any
    needs: Callable[[dict], Any] | None = None
    needs_message: str = "no package open"
    before: Callable | None = None
    check: Callable | None = None
    missing: str = "joints.yaml not found"
    also_needs: tuple = field(default=())
    reads_body: bool = True
    label: Callable[[dict], str] | None = None
    fields: dict | None = None
    entry: Callable | None = None


#: ``entry(ctx, body, ON_DISK)``: the entry as joints.yaml now holds it.
ON_DISK = object()

#: The request field naming the entry the page's change was made on.
BASE = "base"


def refuse_stale(edit, ctx, body):
    """Refuse (409) an edit that sends a whole entry made on another one
    than joints.yaml holds now.

    An edit whose request replaces an entry whole (``Edit.entry``) may send
    ``base``: the entry, as the page read it, that its change was made on.
    When the file holds another one now (another tab saved, or a hand
    edit), saving would drop what the page never showed: refused, nothing
    written.  Both are compared as ``edit.entry`` normalises them.  A
    request without ``base`` (a script, an older page) is not checked."""
    if edit.entry is None or BASE not in body:
        return
    now = edit.entry(ctx, body, ON_DISK)
    if edit.entry(ctx, body, body[BASE]) != now:
        raise refuse("the entry was changed elsewhere (another tab, or by hand "
                     "in joints.yaml) since this page read it; nothing was "
                     "saved, the page shows the saved one now: make the "
                     "change again", 409)


def with_requests(edits, requests):
    """``edits`` (``{route: Edit}``), each given what its request may hold:
    ``requests[route]`` (:data:`joint_edits.JOINT_REQUESTS`,
    :data:`link_edits.LINK_REQUESTS`), checked by :func:`run_edit` before
    anything else.

    Raises
    ------
    KeyError
        A route without its entry in ``requests``.
    """
    for route, edit in edits.items():
        edit.fields = requests[route]
    return edits


_UNREAD = object()


class EditContext:
    """The opened settings of one edit: the package, its joints.yaml text,
    and the names and the document made of it (each made once, when first
    asked)."""

    def __init__(self, pkg_dir, urdf_rel):
        self.pkg_dir = pkg_dir
        self.urdf_rel = urdf_rel
        self.name = os.path.splitext(os.path.basename(urdf_rel))[0]
        self.yml = os.path.join(pkg_dir, self.name + ".joints.yaml")
        self.txt = None
        self.before = None
        self.checked = None
        self._names = self._doc = None
        self._live = _UNREAD

    @property
    def names(self):
        """``package_names(txt, pkg_dir)``."""
        if self._names is None:
            self._names = package_names(self.txt, self.pkg_dir)
        return self._names

    @property
    def doc(self):
        """The editable document of the joints.yaml text (``_parse_doc``)."""
        if self._doc is None:
            self._doc = _parse_doc(self.txt)
        return self._doc

    @property
    def live(self):
        """``_live_rows(pkg_dir, txt)`` (None without a graph.json)."""
        if self._live is _UNREAD:
            from .joint_rows import _live_rows

            self._live = _live_rows(self.pkg_dir, self.txt)
        return self._live


def read_body(handler):
    """The request's JSON body (``{}`` when empty).

    Raises
    ------
    ValueError
        The body is not JSON (the dispatcher answers it).
    """
    return handler.json_body()


def run_edit(handler, edit):
    """Answer the edit request ``handler`` holds with ``edit``."""
    cls = type(handler)
    body = read_body(handler) if edit.reads_body else {}
    try:
        reply = _run(handler, cls, edit, body)
    except Answer as a:
        return handler._send_json(a.payload, a.status)
    if reply is not None:          # None: _um_reply has answered
        return handler._send_json(reply)


def _has_files(edit, ctx):
    """Whether the package holds ``<name>.joints.yaml`` and ``also_needs``."""
    return all(os.path.exists(p) for p in (
        ctx.yml, *(os.path.join(ctx.pkg_dir, f) for f in edit.also_needs)))


def plain_urdf_refusal(edit, pkg_dir, urdf_rel):
    """The message a plain URDF package (no graph.json) refuses ``edit``
    with whatever the request holds, or None when it may take it.

    The one rule of which edits work in URDF-input mode: :func:`_run`
    refuses by it, and ``/api/info`` hands it to the page so it greys out
    the controls of the refused edits (``refused_edits``).
    """
    if isinstance(edit.urdf, tuple):
        return None
    if edit.urdf != SAME_AS_CAD:
        return edit.urdf
    ctx = EditContext(pkg_dir, urdf_rel)
    return None if _has_files(edit, ctx) else edit.missing.format(name=ctx.name)


def plain_urdf_refusals(edits, pkg_dir, urdf_rel):
    """``{route: message}`` of the edits of ``edits`` (``{route: Edit}``) a
    plain URDF package refuses (:func:`plain_urdf_refusal`)."""
    out = {}
    for route, edit in edits.items():
        msg = plain_urdf_refusal(edit, pkg_dir, urdf_rel)
        if msg is not None:
            out[route] = msg
    return out


def _run(handler, cls, edit, body):
    if not cls.pkg_dir:
        raise refuse(edit.needs_message)
    cad = _cad_mode(cls.pkg_dir)
    way = edit.cad if cad else edit.urdf
    if way == SAME_AS_CAD:
        way = edit.cad
    if edit.reads_body:
        # what the request may hold, the same on both kinds of package,
        # before any of it is looked up or applied; a side that does not
        # take the edit at all says that instead
        try:
            check_request(body, edit.fields)
        except BadRequest as e:
            raise refuse(way if isinstance(way, str) else str(e)) from e
    if edit.needs is not None and not edit.needs(body):
        raise refuse(edit.needs_message)
    ctx = EditContext(cls.pkg_dir, cls.urdf_rel)
    if edit.before is not None:
        ctx.before = edit.before(ctx, body)
    if isinstance(way, str):
        raise refuse(way)
    if isinstance(way, tuple):
        setter, args = way
        handler._um_reply(lambda: edit.label(body), setter, *args(body))
        return None
    if cad and edit.check is not None:
        ctx.checked = edit.check(ctx, body)
    if not _has_files(edit, ctx):
        raise refuse(edit.missing.format(name=ctx.name))
    with open(ctx.yml, encoding="utf-8") as f:
        ctx.txt = f.read()
    refuse_stale(edit, ctx, body)
    save = way(ctx, body)
    res = edit_package(ctx.pkg_dir, ctx.yml, ctx.doc.text, save.label,
                       ctx.urdf_rel, kind=save.kind, wants=save.wants,
                       build=save.build)
    if save.checked is not None:
        save.checked(res)
    if res.error is not None:
        raise refuse(f"rebuild failed, joints.yaml not changed: {res.error}",
                     500)
    reply = save.reply(res)
    if res.notes:
        # what the kept edit changed besides what it asked (a mirrored limb
        # that copies other parts now: commit.limb_notes), for every edit
        for line in res.notes:
            print(f"[sw2robot.web] note: {line}")
        reply = {**reply, "notes": list(res.notes)}
    return reply
