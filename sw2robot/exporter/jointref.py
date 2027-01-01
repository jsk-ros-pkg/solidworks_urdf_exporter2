"""Resolve a joint config's per-joint reference to the joint it means.

A joint's id is the key ``joint_names:``, a ``mimic: joint:``, the editor's
``joint_reviewed:`` and every other per-joint entry use for it: its row's
``name:`` when the row has one, else ``parent__child`` as the row names its
ends.  The id is also the joint's name in the model, so the URDF name is
the id unless ``joint_names:`` renames it.  :class:`JointIdentity` decides
it, for the editor, the config checks and the build alike.

Reversing a row (Make root, or a hand edit that swaps ``parent:`` and
``child:``) would change a ``parent__child`` id.  The editor therefore pins
the id when it reverses a row: a row without ``name:`` gets
``name: <old id>``, and the pin is dropped again when the row is turned
back (see :meth:`sw2robot.exporter.jointsdoc.JointsDoc.reverse_row`).  A
config reversed some other way -- by hand, or by an editor before the pin
existed -- still has references under the old ``parent__child``.
:class:`JointIndex` resolves those, in this order:

1. the id itself;
2. ``parent__child`` of a row that has a ``name:``, or ``child__parent`` of
   any row (the same pair written the other way round), with a note naming
   the id to use instead;
3. a ``joint_names:`` display name that exactly one id has (the form an older
   editor wrote a ``mimic: joint:`` in);
4. a former name of a joint (:attr:`~.records.Joint.former_names`, the
   ``<key>__mirrored`` a ``mirror_limbs:`` copy had before its name
   followed ``joint_names:``), with a note naming the id to use instead
   (found as ``"pair"``: like a pair, an old id of the joint);
5. only where the caller asks for it (``joint_reviewed:``, which an older
   editor keyed by the child component): the child of exactly one row,
   with a note.

A pair or child that fits several joints resolves to nothing, with a
warning listing them.  There is no substring matching.

Built from the ``joints:`` rows of a config (:meth:`JointIndex.from_rows`),
for the editor and :func:`sw2robot.exporter.jointcfg.validate`, or from a
built model's joints (:meth:`JointIndex.from_joints`) for the build.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType

MATCH_KINDS = ("key", "pair", "display", "child", "ambiguous", "none")


def pair_key(parent, child):
    """The ``parent__child`` id of a row without ``name:``.

    Parameters
    ----------
    parent, child : str

    Returns
    -------
    str
    """
    return f"{parent}__{child}"


def row_ends(row):
    """``(parent, child)`` of a ``joints:`` row, or None for a malformed one.

    Accepts the shapes the build reads: ``parent`` + ``child``, or the
    legacy ``between: [parent, child]``.

    Parameters
    ----------
    row : dict

    Returns
    -------
    tuple of str or None
    """
    if not isinstance(row, dict):
        return None
    if "parent" in row and "child" in row:
        return str(row["parent"]), str(row["child"])
    between = row.get("between")
    if isinstance(between, (list, tuple)) and len(between) == 2:
        return str(between[0]), str(between[1])
    return None


@dataclass(frozen=True)
class JointIdentity:
    """Who a joint is: the one place its id is decided.

    A ``joints:`` row decides it from what it says (:meth:`of_row` for the
    row as written, the build's :func:`~.model.resolve_directed` for its
    ends as links), and a joint no row makes from the two links it joins.
    Everything that keys a joint -- ``joint_names:``, a ``mimic: joint:``,
    the editor, a variant's ``source:`` and ``drop_joints:`` -- uses
    :attr:`key`.

    Attributes
    ----------
    parent, child : str or None
        The joint's ends in the direction the row (or the tree, for a
        joint no row makes) gives them.  None only for a row that has a
        ``name:`` and no ends.
    name : str or None
        The row's ``name:``; it wins over the ends.
    written : str or None
        The row's id as written (:func:`row_id`), when the identity is a
        row's: a ``joint_names:`` key written before the CAD changed what
        the ends resolve to (a part moved into a sub-assembly) still names
        the joint (``Joint.former_names``).  Not part of who the joint is.
    """

    parent: str | None
    child: str | None
    name: str | None = None
    written: str | None = field(default=None, compare=False)

    @property
    def key(self):
        """str or None : ``name`` when there is one, else
        ``parent__child`` (:func:`pair_key`); None when there is neither."""
        if self.name:
            return str(self.name)
        if self.parent is None or self.child is None:
            return None
        return pair_key(self.parent, self.child)

    @classmethod
    def of_row(cls, row):
        """The identity of a ``joints:`` row, its ends as written.

        Parameters
        ----------
        row : dict

        Returns
        -------
        JointIdentity or None
            None for a row without both ends and without a name.
        """
        name = row.get("name") if isinstance(row, dict) else None
        ends = row_ends(row)
        if not name and ends is None:
            return None
        parent, child = ends if ends is not None else (None, None)
        return cls(parent, child, str(name) if name else None)


def row_id(row):
    """A row's joint id: its ``name:``, else ``parent__child``.

    Parameters
    ----------
    row : dict

    Returns
    -------
    str or None
        None for a row without both ends and without a name.
    """
    identity = JointIdentity.of_row(row)
    return identity.key if identity is not None else None


@dataclass(frozen=True)
class JointMatch:
    """What :meth:`JointIndex.match` found for a reference.

    Attributes
    ----------
    key : str or None
        The joint id, None when the reference names no single joint.
    note : str or None
        How it was found (a note), or why nothing was (a warning).
    how : str
        One of :data:`MATCH_KINDS`.
    """

    key: str | None
    note: str | None
    how: str


@dataclass(frozen=True)
class JointIndex:
    """The joints of a config or model, and the names that may refer to them.

    The index is read-only: ``ends`` and ``display`` are copied into
    read-only mappings when it is made, and the lookups :meth:`match` uses
    are built from them then, so no later write can leave them stale.

    Attributes
    ----------
    ends : Mapping
        ``{id: (parent, child)}``, in row / joint order.
    display : Mapping
        ``{display name: (ids)}`` from ``joint_names:``.
    former : Mapping
        ``{former name: id}`` of the joints that had another name.
    """

    ends: dict = field(default_factory=dict)
    display: dict = field(default_factory=dict)
    former: dict = field(default_factory=dict)

    def __post_init__(self):
        ends = MappingProxyType({str(k): (str(e[0]), str(e[1]))
                                 for k, e in dict(self.ends).items()})
        display = MappingProxyType({str(d): tuple(str(k) for k in keys)
                                    for d, keys in dict(self.display).items()})
        # what match() asks, each list in ``ends`` order (as a walk of
        # ``ends`` would find it): the pair spellings, the children, and
        # the ids a display name has among ``ends``
        pairs, kids = {}, {}
        for key, (parent, child) in ends.items():
            spellings = [pair_key(child, parent)]
            fwd = pair_key(parent, child)
            if fwd != key and fwd not in spellings:
                spellings.append(fwd)
            for ref in spellings:
                pairs.setdefault(ref, []).append(key)
            kids.setdefault(child, []).append(key)
        owners = {d: tuple(k for k in keys if k in ends)
                  for d, keys in display.items()}
        former = MappingProxyType({str(k): str(v)
                                   for k, v in dict(self.former).items()
                                   if str(v) in ends and str(k) not in ends})
        object.__setattr__(self, "ends", ends)
        object.__setattr__(self, "former", former)
        object.__setattr__(self, "display", display)
        object.__setattr__(self, "_by_pair",
                           {r: tuple(v) for r, v in pairs.items()})
        object.__setattr__(self, "_by_child",
                           {c: tuple(v) for c, v in kids.items()})
        object.__setattr__(self, "_owners", owners)

    @classmethod
    def _with_names(cls, ends, joint_names, former=None):
        display = {}
        for key, disp in (joint_names or {}).items():
            if disp:
                display.setdefault(str(disp), []).append(str(key))
        return cls(ends=ends, display=display, former=former or {})

    @classmethod
    def from_rows(cls, rows, joint_names=None):
        """The index of a config's ``joints:`` rows.

        Parameters
        ----------
        rows : list
            The rows as loaded (dicts); malformed ones are skipped.  When
            two rows have one id, the last one (the one the build reads
            last) is indexed.
        joint_names : dict, optional
            The config's ``joint_names:``.

        Returns
        -------
        JointIndex
        """
        ends = {}
        for row in rows or []:
            e = row_ends(row)
            key = row_id(row)
            if e is not None and key is not None:
                ends.pop(key, None)
                ends[key] = e
        return cls._with_names(ends, joint_names)

    @classmethod
    def from_joints(cls, joints, joint_names=None):
        """The index of a built model's joints.

        Parameters
        ----------
        joints : list of sw2robot.exporter.model.Joint
        joint_names : dict, optional
            The config's ``joint_names:``.

        Returns
        -------
        JointIndex
        """
        joints = list(joints)
        former = {str(old): str(j.name) for j in joints
                  for old in getattr(j, "former_names", ()) or ()}
        return cls._with_names({str(j.name): (str(j.parent), str(j.child))
                                for j in joints}, joint_names, former)

    def resolve(self, ref, by_child=False):
        """The id ``ref`` names, and a note on how it was found.

        Parameters
        ----------
        ref : str
            A per-joint reference of the joint config.
        by_child : bool
            Also accept the child of exactly one joint (the old
            ``joint_reviewed:`` form).

        Returns
        -------
        tuple
            ``(id, note)``.  ``id`` is None when ``ref`` names no single
            joint; ``note`` then says why.  For an id found by something
            other than itself, ``note`` says which id to use; otherwise it
            is None.
        """
        match = self.match(ref, by_child=by_child)
        return match.key, match.note

    def _pairs(self, ref):
        """Ids whose ends, either way round, spell ``ref``."""
        return list(self._by_pair.get(ref, ()))

    def match(self, ref, by_child=False):
        """:meth:`resolve`, saying also which rule found the joint.

        Parameters
        ----------
        ref : str
            A per-joint reference of the joint config.
        by_child : bool
            See :meth:`resolve`.

        Returns
        -------
        JointMatch
            ``how`` is one of :data:`MATCH_KINDS`.
        """
        ref = str(ref)
        if ref in self.ends:
            return JointMatch(ref, None, "key")
        pairs = self._pairs(ref)
        if len(pairs) == 1:
            key = pairs[0]
            return JointMatch(key, f"'{ref}' names the pair of joint '{key}' "
                                   f"(its id since the row was written); use "
                                   f"'{key}'", "pair")
        if pairs:
            return JointMatch(None, f"'{ref}' names the pair of "
                                    f"{len(pairs)} joints "
                                    f"({', '.join(sorted(pairs))}) -- "
                                    "applied to none", "ambiguous")
        if ref in self.former:
            key = self.former[ref]
            return JointMatch(key, f"'{ref}' is the former name of joint "
                                   f"'{key}'; use '{key}'", "pair")
        owners = self._owners.get(ref, ())
        if len(owners) == 1:
            return JointMatch(owners[0], None, "display")
        if by_child:
            kids = self._by_child.get(ref, ())
            if len(kids) == 1:
                return JointMatch(kids[0], f"'{ref}' is the child of joint "
                                           f"'{kids[0]}'; use "
                                           f"'{kids[0]}'", "child")
            if kids:
                return JointMatch(None, f"'{ref}' is the child of "
                                        f"{len(kids)} joints -- applied "
                                        "to none", "ambiguous")
        return JointMatch(None, f"'{ref}' matched no joint", "none")

    def resolve_map(self, mapping, section, report=print, keep_unknown=False):
        """A per-joint mapping section, keyed by joint id.

        An entry under the id itself wins over one that reaches the same
        joint another way.

        Parameters
        ----------
        mapping : dict or None
            ``{ref: value}`` as the joint config holds it.
        section : str
            The section's name, for the messages (``joint_names``).
        report : callable or None
            Called with each note / warning line; None keeps quiet.
        keep_unknown : bool
            Keep an entry that names no joint under its own key, quietly
            (``joint_names:`` may name a joint only another build has).
            An ambiguous entry is always dropped with a warning.

        Returns
        -------
        dict
            ``{id: value}``.
        """
        out, exact = {}, set()
        for ref, value in (mapping or {}).items():
            m = self.match(ref)
            if m.key is None:
                if m.how == "none" and keep_unknown:
                    out.setdefault(str(ref), value)
                elif report is not None:
                    report(f"      WARN: {section}: {m.note}")
                continue
            if m.how == "display":
                # a display name is not a key of a renaming section
                if keep_unknown:
                    out.setdefault(str(ref), value)
                continue
            if str(ref) == m.key:
                out[m.key] = value
                exact.add(m.key)
            elif m.key in exact or m.key in (mapping or {}):
                if report is not None:
                    report(f"note: {section}: '{ref}' is ignored, joint "
                           f"'{m.key}' has its own entry")
            else:
                if m.note and report is not None:
                    report(f"note: {section}: {m.note}")
                out.setdefault(m.key, value)
        return out

    def section_problems(self, refs, section, by_child=False):
        """Entries of one per-joint section that do not name one joint each.

        An entry that names no joint is not a problem (a fixed joint the
        build adds for an unlisted part has no row); one that names several,
        and two entries that name the same joint, are.

        Parameters
        ----------
        refs : iterable of str
            The section's keys (a mapping) or items (a list).
        section : str
            The section's name, for the messages.
        by_child : bool
            See :meth:`resolve`.

        Returns
        -------
        list of str
            One message per problem.
        """
        problems, seen = [], {}
        for ref in refs or []:
            m = self.match(ref, by_child=by_child)
            if m.how == "ambiguous":
                problems.append(f"{section}: {m.note}")
            elif m.key is not None and m.how != "display":
                seen.setdefault(m.key, []).append(str(ref))
        for key, names in seen.items():
            if len(names) > 1:
                problems.append(f"{section}: {', '.join(map(repr, names))} "
                                f"all name joint {key!r}; keep one")
        return problems
