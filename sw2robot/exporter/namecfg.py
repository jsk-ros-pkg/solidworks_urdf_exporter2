"""The one reader of the name sections of a loaded joint config.

``link_names:``, ``joint_names:`` and ``root_link_name:`` are read here and
nowhere else; every other module asks this one (a test,
``tests/test_config_section_readers.py``, fails when a file takes one of them
from a config directly).  Writing them stays with
:class:`~.jointsdoc.JointsDoc`.

What a section means when it is not a plain value:

==========================  ==============================================
config / section            answer
==========================  ==============================================
config not a mapping        as if every section were absent
absent, null, empty         no renames: :func:`name_map` gives ``{}``,
                            :func:`names_section` gives the value
                            (None when absent)
a rename map not a mapping  ``ConfigError`` from :func:`names_section`,
                            and :func:`name_map`
a map entry with a falsy    no rename in :func:`rename_inverse`
display name
``root_link_name:`` absent  :func:`root_link_name` gives None (the root is
                            ``base_link``); null or empty gives ``""``
                            (the root keeps its own link name)
==========================  ==============================================

The build and the editor ask these same functions, so they refuse a
malformed rename map with the same message.  Map keys are returned as written (a number stays a number).
"""

from __future__ import annotations

NAME_MAPS = ("link_names", "joint_names")
ROOT_LINK_NAME = "root_link_name"
NAME_EXAMPLE = {"link_names": "arm: upper_arm",
                "joint_names": "base__arm: shoulder"}
SECTIONS = (*NAME_MAPS, ROOT_LINK_NAME)


def _check(key):
    if key not in SECTIONS:
        raise ValueError(f"{key!r} is not a section this module reads "
                         f"({', '.join(SECTIONS)})")


def names_section(cfg, key):
    """The section ``key`` as written; None when it is absent or ``cfg``
    is not a mapping.  A rename map that is set and is not a mapping
    raises ``ConfigError``.

    Parameters
    ----------
    cfg : dict or None
        The loaded joint config.
    key : str
        One of :data:`SECTIONS`.

    Returns
    -------
    object
    """
    _check(key)
    raw = cfg.get(key) if isinstance(cfg, dict) else None
    if key in NAME_MAPS and raw and not isinstance(raw, dict):
        from .sectioncfg import refuse
        raise refuse(key, f"a mapping of key to display name "
                          f"({key}: {{{NAME_EXAMPLE[key]}}})", raw)
    return raw


def name_map(cfg, key):
    """The rename map ``key`` (``link_names`` / ``joint_names``) as written;
    ``{}`` when it is absent, null or empty.

    Raises ``ConfigError`` when it is set and is not a mapping.

    Parameters
    ----------
    cfg : dict or None
    key : str

    Returns
    -------
    object
        ``{key: display name}`` for a well-formed section.
    """
    if key not in NAME_MAPS:
        raise ValueError(f"{key!r} is not one of {NAME_MAPS}")
    return names_section(cfg, key) or {}


def shown_name(cfg, key, ref):
    """The name the build gives the link or joint whose key is ``ref``:
    its display name in the rename map ``key``, or ``ref`` itself when the
    map gives it none (absent or falsy, as in :func:`rename_inverse`).

    Parameters
    ----------
    cfg : dict or None
        The joint config.
    key : str
        ``link_names`` or ``joint_names``.
    ref : object
        A map key as written.

    Returns
    -------
    object
    """
    return name_map(cfg, key).get(ref) or ref


def rename_inverse(cfg, key):
    """``{display name: key}`` of a rename map of the config.

    Parameters
    ----------
    cfg : dict or None
        The joint config.
    key : str
        ``link_names`` or ``joint_names``.

    Returns
    -------
    dict
        Empty when the map is absent; an entry without a
        display name is left out.
    """
    return {disp: k for k, disp in name_map(cfg, key).items() if disp}


def has_root_link_name(cfg):
    """Whether the config has a ``root_link_name:`` entry at all.

    Parameters
    ----------
    cfg : dict or None

    Returns
    -------
    bool
    """
    return isinstance(cfg, dict) and ROOT_LINK_NAME in cfg


def root_link_name(cfg):
    """The root link's URDF name the config asks for.

    Parameters
    ----------
    cfg : dict or None

    Returns
    -------
    object
        None when there is no entry (the root is ``base_link``); ``""``
        for a null or empty one (the root keeps its own link name); else
        the value as written.
    """
    if not has_root_link_name(cfg):
        return None
    return names_section(cfg, ROOT_LINK_NAME) or ""
