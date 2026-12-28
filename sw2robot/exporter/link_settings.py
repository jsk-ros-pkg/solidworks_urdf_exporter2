"""Which per-link setting holds for a link, and where it comes from.

A link made by ``mirror_limbs:`` is a copy of a source link.  Each of its
per-link settings can come from a row that names the copy (``own``), from
the row of its source (``source``) or from neither (``cad``: what the
CAD, reflected, gives).  :func:`effective_link_settings` is the one place
that decides it; the build (:func:`~.modelparts.assemble.apply_link_overrides`)
and the editor ask it.

The rule, for a link that is a copy:

* a row on the copy wins over every row on the source, for the property
  it sets;
* the settings that decide one physical property are one group
  (:data:`MASS_GROUP` for the mass of a link): when the copy has a row of
  the group, no row of the source's in that group reaches the copy.
  ``mass_only:`` is no member: it says whether the geometry is drawn, not
  what the link weighs, so it and the weight reach the copy separately;
* without a row on the copy, the source's row applies, as
  :data:`FROM_SOURCE` says.  A row written in the source's link frame
  (:data:`REFLECTED`: ``inertial:``) reaches the copy reflected into the
  copy's frame (:func:`~.limb_mirror.reflect_inertial_entry`), here, so
  every reader gets the value the build writes.

What reaches a copy from its source is what HOLDS on the source, not
each of the source's rows by itself.  Within one link, copy or not, the
settings combine as the build has always combined them, and a row that
loses holds nowhere (:func:`_hold`, the one place this order is written):

1. ``densities:`` sets the density;
2. ``masses:`` wins over ``densities:`` on the same link (the target mass
   rescales the CAD weight; the density does not hold);
3. ``inertial:`` wins over ``masses:`` on the same link (and a density
   ``masses:`` dropped stays dropped);
4. ``mass_only:`` keeps the weight and drops the geometry, beside any of
   the three, but only on a FIXED child: on a link whose parent joint
   moves, or on the root, it does not hold (:func:`moving_links`; the build
   says so in :func:`~.modelparts.assemble.clear_movable_mass_only`);
5. ``frame_only:`` drops weight and geometry: neither a member of the mass
   group nor ``mass_only:`` holds beside it.

A copy's OWN ``mass_only:`` row is not checked against its joint: the
build has never checked it (the check runs before ``mirror_limbs:``
generates the copies), and this module keeps that result as it is.

``materials:`` is the visual (PBR) material and no member of the group;
the editor's "material" of a link is its ``densities:`` row.
"""

from __future__ import annotations

from . import sectioncfg

#: the per-link collision section (:data:`~.collision.COLLISION_KEY`)
COLLISION = "collision"

OWN = "own"
SOURCE = "source"
CAD = "cad"

#: the per-link sections that together decide the mass of a link
MASS_GROUP = (sectioncfg.MASSES, sectioncfg.DENSITIES, sectioncfg.INERTIAL)

#: every per-link section and whether a source's row reaches its copy
#: when the copy has no row of its own (in its group).  ``inertial:`` and
#: ``collision:`` reach it reflected (:data:`REFLECTED`); ``colors:`` and
#: ``materials:`` are resolved by the link they name (a copy's CAD
#: appearance is its source's).  A new per-link section needs an entry here
#: (``tests/test_link_settings.py`` fails without one).
FROM_SOURCE = {
    sectioncfg.MASSES: True,
    sectioncfg.DENSITIES: True,
    sectioncfg.INERTIAL: True,
    sectioncfg.MASS_ONLY: True,
    sectioncfg.FRAME_ONLY: True,
    "colors": False,
    sectioncfg.MATERIALS: False,
    COLLISION: True,
    # the link's name and the "weight checked" mark: a copy is named by its
    # mirror_limbs: entry (limb_mirror) and is checked on its own
    "link_names": False,
    "mass_reviewed": False,
}

#: the sections written in their link's own frame: a source's row reaches
#: its copy reflected through the copy's plane
REFLECTED = (sectioncfg.INERTIAL, COLLISION)

#: the settings that drop a link's geometry: a ``collision:`` that reaches
#: a copy from its source holds on it only without one of them (a row the
#: copy has of its own is refused beside them by the URDF writer)
SHAPELESS = (sectioncfg.FRAME_ONLY, sectioncfg.MASS_ONLY)

#: the group of each section: a section of no group is a group of itself
GROUP_OF = {s: (MASS_GROUP if s in MASS_GROUP else (s,)) for s in FROM_SOURCE}


def moving_links(links, parent_jtype):
    """The links of ``links`` a ``mass_only:`` row does not hold on.

    A mass-only link's weight lumps into its fixed parent, so the row holds
    only on a link whose parent joint is ``fixed``; a link whose joint moves
    and the root (no parent joint) keep their geometry.

    Parameters
    ----------
    links : iterable of str
    parent_jtype : dict
        ``{child link: type of its parent joint}``.

    Returns
    -------
    set of str
    """
    return {ln for ln in links if parent_jtype.get(ln) != "fixed"}


#: why a row does not hold: the section that wins over it, or MOVES
MOVES = "moves"


def _hold(values, moves):
    """The settings of one link that hold, in the order the module
    documents, and the ones that do not.

    Parameters
    ----------
    values : dict
        ``{section: value}`` of the link.
    moves : bool
        Whether the link is one a ``mass_only:`` row does not hold on.

    Returns
    -------
    (dict, dict)
        ``{section: value}`` that hold, and ``{section: why}`` of the ones
        that do not, ``why`` the section that wins over it or
        :data:`MOVES`.
    """
    held = dict(values)
    lost = {}

    def drop(section, why):
        if section in held:
            lost[section] = why
            del held[section]

    if sectioncfg.FRAME_ONLY in held:
        for section in (*MASS_GROUP, sectioncfg.MASS_ONLY):
            drop(section, sectioncfg.FRAME_ONLY)
    if sectioncfg.MASSES in held:
        drop(sectioncfg.DENSITIES, sectioncfg.MASSES)
    if sectioncfg.INERTIAL in held:
        drop(sectioncfg.MASSES, sectioncfg.INERTIAL)
    if moves:
        drop(sectioncfg.MASS_ONLY, MOVES)
    return held, lost


def _rows_of(rows, key):
    """``{section: value}`` of the rows that name ``key``."""
    return {s: (rows.get(s) or {})[key] for s in FROM_SOURCE
            if key in (rows.get(s) or {})}


def _from_source(section, value, source, signs):
    """``value`` of the source's row of ``section`` as it holds on a copy
    reflected through ``signs``."""
    if section not in REFLECTED:
        return value
    if signs is None:
        raise ValueError(
            f"the {section}: entry of '{source}' reaches its mirrored copy "
            f"reflected, and the copy's mirror plane is not known")
    if section == COLLISION:
        from .limb_mirror import reflect_collision
        return reflect_collision(value, signs, source)
    from .limb_mirror import reflect_inertial_entry
    from .mass_model import parse_inertial_entry
    return reflect_inertial_entry(parse_inertial_entry(source, value), signs)


def _resolve(rows, key, source, moving, signs=None):
    """``({section: (value, origin)}, {section: why})``: the settings that
    hold for ``key`` and the rows naming ``key`` that do not."""
    own = _rows_of(rows, key)
    if source is None:
        held, lost = _hold(own, key in moving)
        return {s: (v, OWN) for s, v in held.items()}, lost
    # what holds on the source, not each source row by itself
    from_source, _ = _hold(_rows_of(rows, source), source in moving)
    merged = {s: (v, OWN) for s, v in own.items()}
    for section, value in from_source.items():
        if not FROM_SOURCE[section] or section in merged:
            continue
        if any(s in own for s in GROUP_OF[section]):
            continue           # the copy set this property its own way
        merged[section] = (_from_source(section, value, source, signs),
                           SOURCE)
    # the source's collision is part of the copy's geometry: a copy that
    # drops its geometry drops it too
    if (merged.get(COLLISION, (None, OWN))[1] == SOURCE
            and any(s in merged for s in SHAPELESS)):
        del merged[COLLISION]
    # the order within a link holds on the copy too; its own mass_only is
    # not checked against its joint (see the module docstring)
    held, lost = _hold({s: v for s, (v, _o) in merged.items()}, False)
    return ({s: merged[s] for s in held},
            {s: why for s, why in lost.items() if merged[s][1] == OWN})


def effective_link_settings(rows, key, source=None, moving=(), signs=None):
    """The settings that hold for link ``key`` and where each came from.

    Parameters
    ----------
    rows : dict
        ``{section: {link key: value}}``, each section resolved to
        canonical link keys (:func:`resolved_link_rows`); a list section
        holds ``True`` for each link it names, ``collision:`` a
        :class:`~.collision.LinkCollision` for each.
    key : str
        The link.
    source : str or None
        The link ``key`` is a ``mirror_limbs:`` copy of, or None.
    moving : collection of str
        The links a ``mass_only:`` row does not hold on
        (:func:`moving_links`); empty while the tree is not known.
    signs : sequence of 3 ints or None
        The per-axis reflection of the copy's link frame
        (``Component.mirror_signs``); needed when a :data:`REFLECTED` row
        of the source reaches the copy.

    Returns
    -------
    dict
        ``{section: (value, origin)}`` for each section that holds for the
        link, ``origin`` :data:`OWN` or :data:`SOURCE`; a :data:`REFLECTED`
        value from the source is reflected into the copy's frame (an
        ``inertial:`` entry checked and reflected field by field).
        A section that is
        absent holds what the CAD gives (:data:`CAD`).  A row another
        setting wins over is not in it (:func:`ignored_link_rows`).
    """
    return _resolve(rows, key, source, moving, signs)[0]


def ignored_link_rows(rows, key, source=None, moving=(), signs=None):
    """The rows naming link ``key`` that do not hold, and why.

    Parameters are those of :func:`effective_link_settings`.

    Returns
    -------
    dict
        ``{section: why}``, ``why`` the section that wins over the row or
        :data:`MOVES` (a ``mass_only:`` row on a link that is no fixed
        child).
    """
    return _resolve(rows, key, source, moving, signs)[1]


def origin(settings, section):
    """Where ``section`` of ``settings`` came from: own, source or cad."""
    return settings[section][1] if section in settings else CAD


def resolved_link_rows(config, index, report=None):
    """``{section: {key: value}}`` of the per-link sections the build
    reads from ``config``, resolved through the link index ``index``.

    Parameters
    ----------
    config : dict or None
    index : LinkIndex
    report : callable or None
        Called with each note / warning line; None keeps quiet.

    Returns
    -------
    dict
    """
    rows = {}
    for section in sectioncfg.LINK_MAPS:
        raw = sectioncfg.link_map_strict(config, section)
        rows[section] = index.resolve_map(raw, section, report=report)
    for section in sectioncfg.LINK_LISTS:
        raw = sectioncfg.link_list_strict(config, section)
        rows[section] = dict.fromkeys(
            index.resolve_keys(raw, section, report=report), True)
    from .collision import parse_collision_config
    rows[COLLISION] = index.resolve_map(
        parse_collision_config((config or {}).get(COLLISION)), COLLISION,
        report=report)
    return rows
