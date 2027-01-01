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
``joints:`` not a list      ``ConfigError`` "'joints' must be a list, got
                            dict" from all three
a row that is not a mapping handed on as written by every reader
``colors:``                 :func:`colors_section` the mapping with each
                            colour read by :func:`color_entries` (None
                            when absent); :func:`colors_map` the same,
                            ``{}`` when null or empty; both
                            ``ConfigError`` for anything else, or for an
                            entry that is no colour
``frame_only:``,            :func:`link_list_strict`: ``[]`` when absent,
``mass_only:``              null or empty, the list as written,
                            ``ConfigError`` "expected a list of links"
                            for anything else; :func:`frame_only_set`
                            the same as a set of strings
``masses:``, ``densities:``, :func:`link_map_strict` (the build): ``{}``
``inertial:``               when absent, null or empty, the mapping as
                            written, ``ConfigError`` "expected a mapping
                            of link to value" for anything else;
                            :func:`link_map` (the editor): the mapping,
                            ``{}`` for anything else
``exclude:``                :func:`exclude_entries` ``list(value)`` (a
                            mapping gives its keys, as the build has
                            always taken it), ``[]`` when absent, null or
                            empty, ``ConfigError`` for anything else;
                            :func:`exclude_names` the same as strings
``materials:``              :func:`materials_section` the value as
                            written, None when absent
==========================  ==============================================

A refusal names the section, what is expected (with a short example for
the sections refused here first) and the type found: the build and the
editor ask the same function, so they refuse the same text with the same
message.  ``link_map`` and ``link_map_strict`` still differ; ``DIFFERS``
in the test lists that for the maintainer to decide.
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


def refuse(key, expected, value):
    """The ``ConfigError`` for section ``key`` holding ``value`` where
    ``expected`` belongs; every strict reader of a section raises this.

    Parameters
    ----------
    key : str
    expected : str
        What the section takes, e.g. ``"a list of links"``.
    value : object
        The value found.

    Returns
    -------
    ConfigError
    """
    from .jointcfg import ConfigError
    return ConfigError(f"{key}: expected {expected}, got "
                       f"{type(value).__name__}")


def _strict(cfg, key, kinds, expected):
    """Section ``key`` as written when it is one of ``kinds`` or empty;
    ``ConfigError`` for anything else."""
    raw = _section(cfg, key)
    if raw and not isinstance(raw, kinds):
        raise refuse(key, expected, raw)
    return raw


COLORS_EXPECTED = "a mapping of link to colour (colors: {arm: '#ff0000'})"
EXCLUDE_EXPECTED = "a list of parts (exclude: [arm, plate])"


def joints_section(cfg):
    """``joints:`` as written; None when absent or ``cfg`` is no mapping.

    Raises ``ConfigError`` when it is set and is not a list.

    Parameters
    ----------
    cfg : dict or None
        The loaded joint config.

    Returns
    -------
    object
    """
    rows = _section(cfg, JOINTS)
    if rows and not isinstance(rows, list):
        from .jointcfg import ConfigError
        raise ConfigError(f"'joints' must be a list, got "
                          f"{type(rows).__name__}")
    return rows


def joint_rows_as_written(cfg):
    """``joints:`` as written, ``[]`` when absent, null or empty.

    Raises ``ConfigError`` when it is set and is not a list.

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
    """The rows of ``joints:``; ``[]`` when absent, null or empty.

    The same answer as :func:`joint_rows_as_written`; ``ConfigError`` when
    the section is not a list.

    Parameters
    ----------
    cfg : dict or None

    Returns
    -------
    list
    """
    return joints_section(cfg) or []


def colors_section(cfg):
    """``colors:`` as written; None when absent.

    Raises ``ConfigError`` when it is set and is not a mapping.

    Parameters
    ----------
    cfg : dict or None

    Returns
    -------
    object
    """
    raw = _strict(cfg, COLORS, dict, COLORS_EXPECTED)
    return color_entries(raw) if raw else raw


def color_entries(entries, key=COLORS):
    """A ``{link -> colour}`` mapping with every colour read by
    :func:`~.colorspec.color_hex`: hex strings as written, numbers as hex.

    The one check of a colour entry: the config check (through
    :func:`colors_section`) and the writers' entry ask it.

    Parameters
    ----------
    entries : dict or None
    key : str
        The section, for the message.

    Returns
    -------
    dict or None
        None / empty as given.

    Raises
    ------
    ConfigError
        An entry that is no colour, naming the section, the link, the value
        and what is accepted.
    """
    if not entries:
        return entries
    from .colorspec import COLOR_FORMS, color_hex
    from .jointcfg import ConfigError
    out = {}
    for link, value in entries.items():
        try:
            out[link] = color_hex(value)
        except ValueError:
            raise ConfigError(f"{key}: {link}: {value!r}: expected "
                              f"{COLOR_FORMS}") from None
    return out


def colors_map(cfg):
    """``colors:``; ``{}`` when absent, null or empty.

    Raises ``ConfigError`` when it is set and is not a mapping.

    Parameters
    ----------
    cfg : dict or None

    Returns
    -------
    dict
    """
    return colors_section(cfg) or {}


def frame_only_set(cfg):
    """The entries of ``frame_only:`` as strings, read by
    :func:`link_list_strict` (``ConfigError`` when it is not a list).

    Parameters
    ----------
    cfg : dict or None

    Returns
    -------
    set of str
    """
    return {str(x) for x in link_list_strict(cfg, FRAME_ONLY)}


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
    return _strict(cfg, _known(key, LINK_MAPS), dict,
                   "a mapping of link to value") or {}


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
    return _strict(cfg, _known(key, LINK_LISTS), (list, tuple),
                   "a list of links") or []


def exclude_entries(cfg):
    """The entries of ``exclude:`` as written, ``[]`` when unset.

    A mapping gives its keys (the build has always read it so).  Raises
    ``ConfigError`` for any other value that is not a list.

    Parameters
    ----------
    cfg : dict or None

    Returns
    -------
    list
    """
    return list(_strict(cfg, EXCLUDE, (list, tuple, dict),
                        EXCLUDE_EXPECTED) or [])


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


def check_sections(cfg):
    """Refuse a config whose list or mapping sections are of the wrong
    shape: ``joints:``, ``colors:``, ``frame_only:``, ``mass_only:``,
    ``exclude:``, ``link_names:`` and ``joint_names:``, each read by its one
    reader above (or :mod:`.namecfg`).  :func:`~.configschema.problems`,
    which the build and :func:`~.jointcfg.validate` ask, calls this before
    it reads any of them, so the build and the editor refuse the same text alike.

    Parameters
    ----------
    cfg : dict or None

    Raises
    ------
    ConfigError
        The first section of the wrong shape, naming it.
    """
    from .namecfg import NAME_MAPS, names_section

    joints_section(cfg)
    for key in NAME_MAPS:
        names_section(cfg, key)
    colors_section(cfg)
    for key in LINK_LISTS:
        link_list_strict(cfg, key)
    exclude_entries(cfg)


#: The link name of a ``ports:`` entry without ``name:`` is this, numbered
#: by the entry's place in the list (``dummy_link``, ``dummy_link2`` ...).
PORT_PREFIX = "dummy_link"


def port_default_name(i):
    """The link name a ``ports:`` entry without ``name:`` at position ``i``
    gets: ``dummy_link``, ``dummy_link2`` ...

    Parameters
    ----------
    i : int

    Returns
    -------
    str
    """
    return PORT_PREFIX if i == 0 else f"{PORT_PREFIX}{i + 1}"


def port_name(entry, i):
    """The link name of the ``ports:`` entry ``entry`` at position ``i``:
    its ``name:``, else :func:`port_default_name`.  The one rule; the build
    and the editor both ask it.

    Parameters
    ----------
    entry : dict or None
    i : int

    Returns
    -------
    str
    """
    named = entry.get("name") if isinstance(entry, dict) else None
    return str(named) if named else port_default_name(i)


def port_joint_name(name, joint_name=None):
    """The joint name of a port whose link is ``name``: ``joint_name`` when
    given, else ``dummy_joint`` plus the link name's suffix after
    ``dummy_link`` (``_<name>`` for another name).  Not made safe: the URDF
    writer does that.

    Parameters
    ----------
    name : str
    joint_name : str, optional

    Returns
    -------
    str
    """
    if joint_name:
        return str(joint_name)
    suffix = (name[len(PORT_PREFIX):] if name.startswith(PORT_PREFIX)
              else "_" + name)
    return "dummy_joint" + suffix


def port_names(cfg):
    """``[(link name, joint name)]`` of each ``ports:`` entry of ``cfg``, in
    order, as :func:`port_name` and :func:`port_joint_name` give them.

    Parameters
    ----------
    cfg : dict or None

    Returns
    -------
    list of tuple of str
    """
    out = []
    for i, p in enumerate(_section(cfg, "ports") or []):
        name = port_name(p, i)
        out.append((name, port_joint_name(
            name, p.get("joint_name") if isinstance(p, dict) else None)))
    return out


def addin_parts(addin_names):
    """Add-in link name -> the part it names, for a build with
    ``sw2urdf_config: off`` (:func:`rows_by_part`, ``base:``).

    Parameters
    ----------
    addin_names : dict
        Component name -> add-in link name
        (:func:`~.modelparts.assemble._addin_link_names`).

    Returns
    -------
    dict
        Each link name to the first component the add-in gives it, the
        component a followed configuration binds that name to.
    """
    part = {}
    for comp, link in (addin_names or {}).items():
        if link:
            part.setdefault(str(link), comp)
    return part


def rows_by_part(config, parts):
    """``config`` with its ``joints:`` row ends that name an add-in link
    naming its part instead (:func:`addin_parts`).

    Parameters
    ----------
    config : dict or None
    parts : dict
        :func:`addin_parts`.

    Returns
    -------
    dict or None
        A copy with the rows renamed when ``parts`` names any link;
        ``config`` itself otherwise.  The rows keep their order, so a row's
        position is its position as written.
    """
    if not config or not parts or not joints_section(config):
        return config

    def end(name):
        return parts.get(name, name) if isinstance(name, str) else name

    rows = []
    for row in joint_rows_as_written(config):
        if isinstance(row, dict):
            row = dict(row)
            for key in ("parent", "child"):
                if key in row:
                    row[key] = end(row[key])
            if isinstance(row.get("between"), (list, tuple)):
                row["between"] = [end(n) for n in row["between"]]
        rows.append(row)
    return {**config, "joints": rows}
