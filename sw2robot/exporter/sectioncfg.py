"""The one reader of joints.yaml's ``joints:`` rows and of the sections
that name links.

``joints:``, ``colors:``, ``frame_only:``, ``mass_only:``, ``masses:``,
``densities:``, ``inertial:``, ``exclude:`` and ``materials:`` of a loaded
joint config are read here; every other module asks this one (``tests/test_config_section_
readers.py`` fails when a file takes one of them from a config directly).
The name sections are read by :mod:`.namecfg`; writing stays with
:class:`~.jointsdoc.JointsDoc`.  Entries that name links are answered as
written: resolving them to components stays with :mod:`.linkref`.

What a section means when it is not a plain value:

==========================  ==============================================
config / section            answer
==========================  ==============================================
config not a mapping        as if every section were absent
``joints:`` absent          :func:`joints_section` None;
                            :func:`joint_rows_as_written` and
                            :func:`joint_rows` ``[]``
``joints:`` null or empty   :func:`joints_section` the value;
                            the other two ``[]``
``joints:`` not a list      :func:`joints_section` and
                            :func:`joint_rows_as_written` hand it on (the
                            validation reports it); :func:`joint_rows`
                            ``[]``
a row that is not a mapping handed on as written by every reader
``colors:``                 :func:`colors_section` the value as written
                            (None when absent); :func:`colors_map` the
                            mapping, ``{}`` for anything else
``frame_only:``             :func:`frame_only_set` ``{str(entry)}``;
                            absent, null or empty give an empty set;
                            :func:`link_list_strict` as below
``masses:``, ``densities:``, :func:`link_map_strict` (the build): ``{}``
``inertial:``               when absent, null or empty, the mapping as
                            written, ``ConfigError`` "expected a mapping
                            of link to value" for anything else;
                            :func:`link_map` (the editor): the mapping,
                            ``{}`` for anything else
``mass_only:``              :func:`link_list_strict` (the build): ``[]``
                            when absent, null or empty, the list as
                            written, ``ConfigError`` "expected a list of
                            links" for anything else
``exclude:``                :func:`exclude_entries` ``list(value)``,
                            ``[]`` when absent, null or empty;
                            :func:`exclude_names` the same as strings
``materials:``              :func:`materials_section` the value as
                            written, None when absent
==========================  ==============================================

Where two answers differ for one text, they are the callers' present
results kept apart on purpose; ``DIFFERS`` in the test lists them for the
maintainer to decide.
"""

from __future__ import annotations

JOINTS = "joints"
COLORS = "colors"
FRAME_ONLY = "frame_only"
MASS_ONLY = "mass_only"
MASSES = "masses"
DENSITIES = "densities"
INERTIAL = "inertial"
EXCLUDE = "exclude"
MATERIALS = "materials"
# the per-link sections the build resolves through linkref
LINK_MAPS = (MASSES, DENSITIES, INERTIAL)
LINK_LISTS = (MASS_ONLY, FRAME_ONLY)
SECTIONS = (JOINTS, COLORS, FRAME_ONLY, MASS_ONLY, MASSES, DENSITIES,
            INERTIAL, EXCLUDE, MATERIALS)


def _section(cfg, key):
    return cfg.get(key) if isinstance(cfg, dict) else None


def joints_section(cfg):
    """``joints:`` as written; None when absent or ``cfg`` is no mapping.

    Parameters
    ----------
    cfg : dict or None
        The loaded joint config.

    Returns
    -------
    object
    """
    return _section(cfg, JOINTS)


def joint_rows_as_written(cfg):
    """``joints:`` as written, ``[]`` when absent, null or empty.

    A value that is not a list is returned as it is.

    Parameters
    ----------
    cfg : dict or None

    Returns
    -------
    object
        The list of rows for a well-formed section.
    """
    return joints_section(cfg) or []


def joint_rows(cfg):
    """The rows of ``joints:`` when it is a list, else ``[]``.

    Parameters
    ----------
    cfg : dict or None

    Returns
    -------
    list
    """
    rows = joints_section(cfg)
    return rows if isinstance(rows, list) else []


def colors_section(cfg):
    """``colors:`` as written; None when absent.

    Parameters
    ----------
    cfg : dict or None

    Returns
    -------
    object
    """
    return _section(cfg, COLORS)


def colors_map(cfg):
    """``colors:`` when it is a mapping, else ``{}``.

    Parameters
    ----------
    cfg : dict or None

    Returns
    -------
    dict
    """
    colors = colors_section(cfg)
    return colors if isinstance(colors, dict) else {}


def frame_only_set(cfg):
    """The entries of ``frame_only:`` as strings.

    Parameters
    ----------
    cfg : dict or None

    Returns
    -------
    set of str
    """
    return {str(x) for x in (_section(cfg, FRAME_ONLY) or [])}


def _known(key, keys):
    if key not in keys:
        raise ValueError(f"{key!r} is not one of {keys}")
    return key


def link_map(cfg, key):
    """The per-link mapping ``key`` (``masses:``, ``densities:``,
    ``inertial:``) when it is a mapping, else ``{}``.

    Parameters
    ----------
    cfg : dict or None
    key : str
        One of :data:`LINK_MAPS`.

    Returns
    -------
    dict
    """
    raw = _section(cfg, _known(key, LINK_MAPS))
    return raw if isinstance(raw, dict) else {}


def link_map_strict(cfg, key):
    """The per-link mapping ``key`` as the build takes it.

    Parameters
    ----------
    cfg : dict or None
    key : str
        One of :data:`LINK_MAPS`.

    Returns
    -------
    dict
        ``{}`` when absent, null or empty.

    Raises
    ------
    ConfigError
        When the section is set and is not a mapping.
    """
    raw = _section(cfg, _known(key, LINK_MAPS))
    if not raw:
        return {}
    if not isinstance(raw, dict):
        from .jointcfg import ConfigError
        raise ConfigError(
            f"{key}: expected a mapping of link to value, got "
            f"{type(raw).__name__}")
    return raw


def link_list_strict(cfg, key):
    """The per-link list ``key`` (``mass_only:``, ``frame_only:``) as the
    build takes it.

    Parameters
    ----------
    cfg : dict or None
    key : str
        One of :data:`LINK_LISTS`.

    Returns
    -------
    list or tuple
        ``[]`` when absent, null or empty.

    Raises
    ------
    ConfigError
        When the section is set and is not a list.
    """
    raw = _section(cfg, _known(key, LINK_LISTS))
    if not raw:
        return []
    if not isinstance(raw, (list, tuple)):
        from .jointcfg import ConfigError
        raise ConfigError(
            f"{key}: expected a list of links, got {type(raw).__name__}")
    return raw


def exclude_entries(cfg):
    """The entries of ``exclude:`` as written, ``[]`` when unset.

    Parameters
    ----------
    cfg : dict or None

    Returns
    -------
    list
    """
    return list(_section(cfg, EXCLUDE) or [])


def exclude_names(cfg):
    """The entries of ``exclude:`` as strings.

    Parameters
    ----------
    cfg : dict or None

    Returns
    -------
    list of str
    """
    return [str(e) for e in exclude_entries(cfg)]


def materials_section(cfg):
    """``materials:`` as written; None when absent.

    Parameters
    ----------
    cfg : dict or None

    Returns
    -------
    object
    """
    return _section(cfg, MATERIALS)
