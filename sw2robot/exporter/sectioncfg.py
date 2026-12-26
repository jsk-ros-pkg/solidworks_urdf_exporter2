"""The one reader of joints.yaml's ``joints:`` rows and of some sections
that name links.

``joints:``, ``colors:`` and ``frame_only:`` of a loaded joint config are
read here; every other module asks this one (``tests/test_config_section_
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
                            absent, null or empty give an empty set
==========================  ==============================================

Where two answers differ for one text, they are the callers' present
results kept apart on purpose; ``DIFFERS`` in the test lists them for the
maintainer to decide.
"""

from __future__ import annotations

JOINTS = "joints"
COLORS = "colors"
FRAME_ONLY = "frame_only"
SECTIONS = (JOINTS, COLORS, FRAME_ONLY)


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
