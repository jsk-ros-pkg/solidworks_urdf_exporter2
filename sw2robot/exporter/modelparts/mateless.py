"""What the build says about parts the CAD gives no mate.

A part with no mate is put on some other part by the build, not by the CAD.
Each place that does so says it through :func:`note_mate_less`, in one
wording, as a ``cad`` note of the build report.
"""

from __future__ import annotations

from .. import report as _report

# how many of the mate-less parts a note names
_SHOWN = 3


def note_mate_less(parts, where, put_on, why="", fix="", subject=None):
    """Say that ``parts`` have no mate and what the build welds them to.

    Parameters
    ----------
    parts : sequence of str
        The mate-less parts, in the order they are named.
    where : str
        The assembly they have no mate in ("the top-level assembly").
    put_on : str
        What the build welds them to ("the base").
    why : str
        Appended after ``put_on``: why that may be wrong.
    fix : str
        Appended last: what the user can do.
    subject : str, optional
        The part or sub-assembly the note is about.
    """
    parts = list(parts)
    if len(parts) == 1:
        head, them = f"'{parts[0]}' has", "it"
    else:
        shown = ", ".join(f"'{p}'" for p in parts[:_SHOWN])
        more = len(parts) - _SHOWN
        if more > 0:
            shown += f" and {more} more"
        head, them = f"{len(parts)} parts ({shown}) have", "them"
    _report.note("cad", f"{head} NO mates in {where} -- the build welds "
                 f"{them} FIXED to {put_on}{why}{fix}", subject=subject)


def _body_roots(joints):
    """The top link of each link's rigid body: up its fixed joints."""
    fixed_up = {j.child: j.parent for j in joints if j.jtype == "fixed"}

    def root(link):
        seen = {link}
        while link in fixed_up and fixed_up[link] not in seen:
            link = fixed_up[link]
            seen.add(link)
        return link

    return root


def report_unstated_riders(comps, adjacency, joints):
    """Say, per sub-assembly, which mate-less parts ride a part the CAD did
    not name.

    ``expand._lock_mate_less_children`` puts a mate-less island of an
    expanded sub-assembly on the first part that sub-assembly holds fixed.
    When it holds others that move against that one in the built tree, the
    choice is the list's order, not the CAD's: one note per sub-assembly
    says so.  None when the others ride one rigid body with it, where the
    choice changes nothing, and none for an island a ``joints:`` row
    places.

    Parameters
    ----------
    comps : list of Component
    adjacency : dict
        The pairs, with the locks ``_lock_mate_less_children`` made.
    joints : list of Joint
        The built tree.
    """
    link_of = {c.name: c.link_name for c in comps}
    root = _body_roots(joints)
    # a part a joints: row places is where its row says, not where the
    # lock put it
    stated = {end for j in joints if j.row is not None
              for end in (j.parent, j.child)}
    found = {}
    for key, rec in adjacency.items():
        if not rec.get("mate_less_lock") or "mate_less_of" not in rec:
            continue
        island = rec["mate_less_island"]
        anchor = next(n for n in key if n not in island)
        if anchor not in link_of or any(link_of.get(m) in stated
                                        for m in island):
            continue
        body = root(link_of[anchor])
        others = [o for o in rec["mate_less_others"]
                  if o in link_of and root(link_of[o]) != body]
        if not others:
            continue
        entry = found.setdefault((rec["mate_less_of"], anchor),
                                 ([], set()))
        entry[0].extend(island)
        entry[1].update(others)
    for (prefix, anchor), (parts, others) in sorted(found.items()):
        parts, others = sorted(parts), sorted(others)
        names = ", ".join(f"'{o}'" for o in others)
        note_mate_less(
            parts, f"sub-assembly '{prefix}'",
            f"'{anchor}', the first part the sub-assembly holds fixed",
            why=f"; it also holds {names}, which "
                f"{'moves' if len(others) == 1 else 'move'} against "
                f"'{anchor}', and the CAD does not say which one "
                f"{'it rides' if len(parts) == 1 else 'they ride'}",
            fix=" -- add a mate in SolidWorks, or a force_fixed: row "
                f"pairing a mate-less part with the part it rides "
                f"(such as [{parts[0]}, {others[0]}])",
            subject=prefix)
