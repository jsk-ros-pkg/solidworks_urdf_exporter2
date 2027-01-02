"""The names a link or a joint goes by, and the one place that maps them.

Every link and joint has one stable key, and the joint config is keyed by
it:

* a link's key is its component's ``link_name`` (stamped on each URDF link
  as ``<!-- sw2robot key="..." -->``);
* a joint's key is its row id: the row's ``name:``, else ``parent__child``
  (:func:`sw2robot.exporter.jointref.row_id`).

A key is never shown or emitted as such.  The other names are derived from
it, or resolved to it, here and in the two resolvers this module builds on:

========================  ==========================================  ======================================
direction                 what                                        where
========================  ==========================================  ======================================
config reference -> key   a per-link / per-joint entry of the config  :class:`~.linkref.LinkIndex`,
                          (key, SolidWorks name, old key, URDF name,  :class:`~.jointref.JointIndex`
                          mesh; joint id, reversed pair, display)
key -> emitted name       the sanitised, de-duplicated URDF names     :func:`emitted_names`
emitted name -> key       an editor request, which names a link or    :class:`PackageNames`
                          joint as the served URDF does
========================  ==========================================  ======================================

The editor speaks emitted (display) names and edits a config keyed by keys,
so every handler maps a request through one :class:`PackageNames`
(:func:`package_names`) rather than through a map of its own.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import cached_property

from .namecfg import name_map, rename_inverse, root_link_name
from .sectioncfg import joint_rows, joint_rows_as_written, port_joint_name


def _load_cfg(yml_txt):
    """The joint config of ``yml_txt``, or None when it does not load.

    Parameters
    ----------
    yml_txt : str

    Returns
    -------
    dict or None
    """
    from . import jointcfg
    try:
        cfg = jointcfg.loads(yml_txt) or {}
    except Exception:
        return None
    return cfg if isinstance(cfg, dict) else {}


def built_urdf_path(pkg_dir):
    """The CAD package's own built URDF (``urdf/<robot_name>.urdf``).

    Parameters
    ----------
    pkg_dir : str or None

    Returns
    -------
    str or None
        None for a package with no ``graph.json`` or no such file yet.
    """
    import json

    if not pkg_dir or not os.path.exists(os.path.join(pkg_dir, "graph.json")):
        return None
    try:
        with open(os.path.join(pkg_dir, "graph.json"), encoding="utf-8") as f:
            name = json.load(f).get("robot_name")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(name, str) or not name.strip():
        return None
    path = os.path.join(pkg_dir, "urdf", name + ".urdf")
    return path if os.path.isfile(path) else None


def stamped_link_keys(urdf_path):
    """``{URDF link name: key}`` from the ``key=`` stamps of a built URDF.

    Parameters
    ----------
    urdf_path : str or None

    Returns
    -------
    dict
        Empty when there is no URDF or none of its links is stamped (an
        older build).
    """
    return {name: fields["key"]
            for name, fields in link_stamps(urdf_path).items()
            if fields.get("key")}


def link_stamps(urdf_path):
    """``{URDF link name: stamp fields}`` of a built URDF: what the build
    recorded of each link in its ``<!-- sw2robot ... -->`` stamp
    (:func:`~sw2robot.exporter.pbr.provenance`: ``key``, ``density`` the
    link is weighed with, ``inertia`` method ...).

    Parameters
    ----------
    urdf_path : str or None

    Returns
    -------
    dict
        Empty when there is no URDF; a link without a stamp is left out.
    """
    import xml.etree.ElementTree as ET

    from .pbr import provenance

    if not urdf_path:
        return {}
    try:
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        root = ET.parse(urdf_path, parser=parser).getroot()
    except (OSError, ET.ParseError):
        return {}
    out = {}
    for link in root.findall("link"):
        fields = provenance(link)
        if fields and link.get("name"):
            out[link.get("name")] = fields
    return out


def _link_inverse(cfg, pkg_dir, urdf_path, joint_entries):
    """``{emitted link name: key}`` (see :meth:`PackageNames.link_key`).

    Parameters
    ----------
    cfg : dict or None
        The joint config; None for text that does not load.
    pkg_dir : str or None
    urdf_path : str or None
        The package's built URDF.
    joint_entries : bool
        Map to the ``joints:`` rows' spelling of the link instead of its key.

    Returns
    -------
    dict
    """
    inv = rename_inverse(cfg, "link_names")
    if cfg is None:
        return inv
    base = cfg.get("base")
    root_name = root_link_name(cfg)
    if root_name is None:
        root_name = "base_link"
    if base and root_name:
        inv[root_name] = base
    if not pkg_dir:
        return inv
    stamped = stamped_link_keys(urdf_path)
    if stamped:
        inv = stamped

    from .model import legacy_link_aliases
    from .state import GraphState

    try:
        graph = GraphState.load(os.path.join(pkg_dir, "graph.json"))
    except (OSError, ValueError):
        return inv
    aliases = {old: comp.link_name
               for old, comp in legacy_link_aliases(graph.components).items()}
    if not aliases and not stamped:
        # no non-ASCII part had an old key: nothing to translate
        return inv
    current = {name: c.link_name for c in graph.components
               for name in (c.name, c.link_name)}
    current.update(aliases)
    explicit = name_map(cfg, "link_names")
    inv = {display: current.get(key, key) for display, key in inv.items()
           if key not in aliases or aliases[key] not in explicit
           or display == root_name}
    for old, key in aliases.items():
        inv.setdefault(old, key)

    if joint_entries:
        # A row is looked up by its child as the row spells it.
        stored = {}
        for entry in joint_rows_as_written(cfg):
            between = entry.get("between") or []
            child = entry.get("child") or (
                between[1] if len(between) == 2 else None)
            if child in current:
                stored[current[child]] = child
        inv = {display: stored.get(key, key) for display, key in inv.items()}
        for key, child in stored.items():
            inv.setdefault(key, child)
    return inv


@dataclass
class PackageNames:
    """The names of one package's links and joints, for an editor request.

    Build it with :func:`package_names`.  Each map is computed on first use.

    Attributes
    ----------
    cfg : dict or None
        The joint config; None for text that does not load.
    pkg_dir : str or None
        The package; without it only the config's rename maps are known.
    urdf_path : str or None
        The package's own built URDF, whose ``key=`` stamps map an emitted
        link name to its key.
    served_urdf : str or None
        The URDF the editor serves (a variant's, say), whose links a
        config reference is shown as (:meth:`link_display`).
    """

    cfg: dict | None
    pkg_dir: str | None = None
    urdf_path: str | None = None
    served_urdf: str | None = None
    _cache: dict = field(default_factory=dict, repr=False)

    @cached_property
    def link_keys(self):
        """``{emitted link name: key}``.

        The built URDF's ``key=`` stamps say exactly which link each emitted
        name is -- after the writer's sanitising, de-duplication and the
        root's ``base_link`` -- so with a package they are the map.  Without
        them (no package, an unbuilt or older URDF) it is the inverse of
        ``link_names:`` plus ``root_link_name -> base:``; an old ASCII key
        of a non-ASCII part maps to its current key.

        Returns
        -------
        dict
        """
        return _link_inverse(self.cfg, self.pkg_dir, self.urdf_path, False)

    @cached_property
    def link_row_refs(self):
        """:attr:`link_keys`, mapped on to how the ``joints:`` rows spell a
        link (a row may name its child by SolidWorks name), plus
        ``{key: row spelling}``.

        Returns
        -------
        dict
        """
        return _link_inverse(self.cfg, self.pkg_dir, self.urdf_path, True)

    @cached_property
    def joint_keys(self):
        """``{emitted joint name: key}`` of the renamed joints.

        Returns
        -------
        dict
        """
        return rename_inverse(self.cfg, "joint_names")

    @cached_property
    def joint_index(self):
        """The :class:`~.jointref.JointIndex` of the config's ``joints:``
        rows, with its ``joint_names:``; empty for text that does not load.

        Returns
        -------
        JointIndex
        """
        from .jointref import JointIndex

        cfg = self.cfg or {}
        return JointIndex.from_rows(joint_rows(cfg), name_map(cfg, "joint_names"))

    def link_key(self, name):
        """The key of the link emitted as ``name``; ``name`` itself when it
        is no emitted name (a key already, say).

        Parameters
        ----------
        name : str

        Returns
        -------
        str
        """
        return self.link_keys.get(name, name)

    def link_row_ref(self, name):
        """How the ``joints:`` rows spell the link emitted (or keyed) as
        ``name``.

        Parameters
        ----------
        name : str

        Returns
        -------
        str
        """
        return self.link_row_refs.get(name, name)

    def joint_key(self, name):
        """The key of the joint emitted as ``name``.

        Parameters
        ----------
        name : str

        Returns
        -------
        str
        """
        return self.joint_keys.get(name, name)

    def stale_joint_displays(self):
        """``{display name: key}`` of the renamed joints a mimic may still
        name by display name.

        A display name that is also a key of ``joint_names:`` is left out:
        the build reads such a value as that key, so it is no stale display
        name.

        Returns
        -------
        dict
        """
        inv = self.joint_keys
        return {disp: key for disp, key in inv.items()
                if disp not in inv.values() or disp == key}

    def link_display(self, ref):
        """The emitted name of the link a config reference ``ref`` means.

        With a served URDF the reference resolves as the build resolves it
        (:class:`~.linkref.LinkIndex`); one naming no single link stays as
        written.  Without one, the ``link_names:`` display name, else the
        key's safe name (what the writer emits for an un-renamed link).

        Parameters
        ----------
        ref : str

        Returns
        -------
        str
        """
        index = self._served_index()
        if index is not None:
            found = index.match(ref).key
            entry = index.entries.get(found) if found else None
            return entry.output if entry and entry.output else str(ref)
        from .model import safe_name
        forward = self._cache.get("forward")
        if forward is None:
            forward = {key: disp for disp, key in _link_inverse(
                self.cfg, None, None, False).items()}
            self._cache["forward"] = forward
        return forward.get(ref) or safe_name(ref)

    def _served_index(self):
        """The :class:`~.linkref.LinkIndex` of the served URDF, or None.

        Returns
        -------
        LinkIndex or None
        """
        if "index" not in self._cache:
            self._cache["index"] = served_link_index(
                self.pkg_dir, self.served_urdf)
        return self._cache["index"]


def served_link_index(pkg_dir, urdf_path):
    """The :class:`~.linkref.LinkIndex` of a URDF of the package, with its
    graph's components.

    Parameters
    ----------
    pkg_dir : str or None
    urdf_path : str or None

    Returns
    -------
    LinkIndex or None
        None when there is no URDF to read.
    """
    from .linkref import LinkIndex

    if not pkg_dir or not urdf_path or not os.path.isfile(urdf_path):
        return None
    try:
        return LinkIndex.from_urdf_file(
            urdf_path, os.path.join(pkg_dir, "graph.json"))
    except (OSError, ValueError, SyntaxError):
        return None


def package_names(yml_txt, pkg_dir=None, urdf_rel=None):
    """The :class:`PackageNames` of a package's joint config text.

    Parameters
    ----------
    yml_txt : str
        The joints.yaml text.
    pkg_dir : str, optional
        The package.
    urdf_rel : str, optional
        The served URDF, relative to ``pkg_dir``; the package's own built
        URDF when omitted.

    Returns
    -------
    PackageNames
    """
    return config_names(_load_cfg(yml_txt), pkg_dir, urdf_rel)


def config_names(cfg, pkg_dir=None, urdf_rel=None):
    """The :class:`PackageNames` of a joint config already read (an edit's
    :attr:`~sw2robot.exporter.jointsdoc.JointsDoc.data`, say), so an edit
    that asks after each change does not read its text again.

    Parameters
    ----------
    cfg : dict or None
        The joint config; None for text that does not load.
    pkg_dir, urdf_rel : str, optional
        As for :func:`package_names`.

    Returns
    -------
    PackageNames
    """
    pkg_dir = str(pkg_dir) if pkg_dir else None
    return PackageNames(cfg, pkg_dir, built_urdf_path(pkg_dir),
                        served_urdf_path(pkg_dir, urdf_rel))


def joint_ids_by_child(pkg_dir, urdf_rel, yml_txt):
    """``{URDF child link: joint key}`` for each joint of a served URDF.

    The URDF joint name maps back through ``joint_names:``, then through
    the rows' index, so a key written for the row's pair the other way
    round lands on the row's id.

    Parameters
    ----------
    pkg_dir, urdf_rel : str
        The package and its served URDF.
    yml_txt : str
        The joints.yaml text.

    Returns
    -------
    dict
    """
    import xml.etree.ElementTree as ET

    if not pkg_dir or not urdf_rel:
        return {}
    path = os.path.join(str(pkg_dir), urdf_rel)
    if not os.path.exists(path):
        return {}
    try:
        root = ET.parse(path).getroot()
    except Exception:
        return {}
    names = package_names(yml_txt)
    index = names.joint_index
    out = {}
    for j in root.findall("joint"):
        child = j.find("child")
        if child is None or not child.get("link") or not j.get("name"):
            continue
        key = names.joint_key(j.get("name"))
        out[child.get("link")] = index.resolve(key)[0] or key
    return out


def config_link_index(pkg_dir, urdf_rel, components):
    """The index the config's per-link references resolve in.

    Parameters
    ----------
    pkg_dir, urdf_rel : str
        The package and its served URDF.
    components : list of Component
        The graph's components.

    Returns
    -------
    LinkIndex
        The served URDF's (:func:`served_link_index`), else one of
        ``components``, which knows every key and SolidWorks name but no
        URDF name.
    """
    index = served_link_index(pkg_dir, served_urdf_path(pkg_dir, urdf_rel))
    if index is not None:
        return index
    from .linkref import component_index
    return component_index(components)


def config_link_keys(index, cfg, sections):
    """The keys of the links the per-link ``sections`` of ``cfg`` name,
    resolved as the build resolves them (quietly: the build reports).

    Parameters
    ----------
    index : LinkIndex
    cfg : dict
    sections : iterable of str

    Returns
    -------
    set of str

    Raises
    ------
    ConfigError
        When a section of :data:`sectioncfg.LINK_LISTS` is not a list.
    """
    from . import sectioncfg

    keys = set()
    for section in sections:
        # a per-link list is read as the build reads it (ConfigError
        # when it is not a list)
        raw = (sectioncfg.link_list_strict(cfg, section)
               if section in sectioncfg.LINK_LISTS else cfg.get(section))
        if isinstance(raw, dict):
            keys.update(index.resolve_map(raw, section, report=None))
        elif isinstance(raw, (list, tuple)):
            keys.update(index.resolve_keys(raw, section, report=None))
    return keys


def config_link_numbers(index, cfg, section):
    """``{key: float}`` of the per-link mapping ``section`` of ``cfg``,
    resolved as the build resolves it; a value that is not a number is
    left out.

    Parameters
    ----------
    index : LinkIndex
    cfg : dict
    section : str

    Returns
    -------
    dict
    """
    raw = cfg.get(section)
    if not isinstance(raw, dict):
        return {}
    out = {}
    for key, value in index.resolve_map(raw, section, report=None).items():
        try:
            out[key] = float(value)
        except (TypeError, ValueError):
            continue
    return out


def served_urdf_path(pkg_dir, urdf_rel=None):
    """The path of the URDF ``urdf_rel`` of a package, else of its own
    built URDF (:func:`built_urdf_path`).

    Parameters
    ----------
    pkg_dir : str or None
    urdf_rel : str, optional
        ``/``-separated, relative to ``pkg_dir``.

    Returns
    -------
    str or None
    """
    if pkg_dir and urdf_rel:
        return os.path.join(str(pkg_dir), *urdf_rel.split("/"))
    return built_urdf_path(str(pkg_dir) if pkg_dir else None)


def canonical_link_overrides(comps, overrides, cad_instances=None,
                             excluded=(), cad_names=None):
    """The config's ``link_names:`` keyed by current keys.

    An old ASCII-only key of a non-ASCII part (see
    :func:`~.model.legacy_link_aliases`) becomes the part's key, with a
    note; an entry under the current key wins over one under its old key.

    Parameters
    ----------
    comps : list of Component
    overrides : dict
        ``{key or old key: display name}``.
    cad_instances : set of str, optional
        :func:`~.name_index.cad_instance_names` of the graph
        (``RobotModel.cad_instances``): a key that is the full name of an
        instance the CAD has, built or not, renames no other part.
    excluded : iterable of str, optional
        The names and keys of the parts the build leaves out
        (:func:`~.linkref.model_known_parts`): a key naming one renames no
        other link, not even a copy that shares its mesh.
    cad_names : set of str, optional
        :func:`~.name_index.cad_part_names` of the graph.

    Returns
    -------
    dict
    """
    from .linkref import component_index
    from .model import _note_legacy_link, legacy_link_aliases

    aliases = legacy_link_aliases(comps) if overrides else {}
    # every other key finds its link as the per-link sections find it
    # (LinkIndex.match: a part moved into a sub-assembly is still its part)
    index = (component_index(comps, excluded=excluded, cad_names=cad_names,
                             cad_instances=cad_instances)
             if overrides else None)
    resolved = {}
    for key, value in overrides.items():
        comp = aliases.get(key)
        current = key
        if comp is not None:
            _note_legacy_link(comp, key)
            current = comp.link_name
        elif key not in index.entries:
            found = index.match(key)
            if found.key is not None:
                current = found.key
        if key == current or current not in overrides:
            resolved[current] = value
    return resolved


def _unique_safe(items, first=()):
    """``{key: safe, de-duplicated name}`` of ``(key, raw name)`` items.

    The keys in ``first`` get their names before the others, so a name one
    of them asks for is never the one given a ``_2``.

    Parameters
    ----------
    items : list of tuple
    first : set, optional

    Returns
    -------
    dict
    """
    from .model import safe_name, unique_name

    used = set()
    ordered = ([item for item in items if item[0] in first]
               + [item for item in items if item[0] not in first])
    out = {key: unique_name(safe_name(raw), used) for key, raw in ordered}
    return {key: out[key] for key, _raw in items}


def _component_name_items(components, base_link, root_name, link_overrides,
                          cad_instances=None, excluded=(), cad_names=None):
    """``[(("comp", link name), raw URDF name)]``, the root link first.

    Parameters
    ----------
    components : list of Component
    base_link : str
        The root component's link name.
    root_name : str
        The name the root link is emitted under.
    link_overrides : dict
        The joint config's ``link_names:``.
    cad_instances, excluded, cad_names : optional
        As :func:`canonical_link_overrides`.

    Returns
    -------
    list of tuple
    """
    link_overrides = canonical_link_overrides(components, link_overrides,
                                              cad_instances, excluded,
                                              cad_names)
    items = [
        (("comp", c.link_name),
         root_name if c.link_name == base_link
         else link_overrides.get(c.link_name) or c.link_name)
        for c in components]
    items.sort(key=lambda item: item[0][1] != base_link)
    return items


def component_output_names(components, base_link, root_name,
                           link_overrides=None, cad_instances=None,
                           excluded=(), cad_names=None):
    """``{key: URDF link name}`` as the URDF writer names the components
    (sanitised, de-duplicated, the root renamed).

    The ports, named after the components, take no name from them, so
    the components' names do not depend on the ports.

    Parameters
    ----------
    components : list of Component
    base_link : str
        The root component's link name.
    root_name : str
        The name the root link is emitted under.
    link_overrides : dict, optional
        The joint config's ``link_names:``.
    cad_instances, excluded, cad_names : optional
        As :func:`canonical_link_overrides`.

    Returns
    -------
    dict
    """
    link_overrides = link_overrides or {}
    names = _unique_safe(
        _component_name_items(components, base_link, root_name,
                              link_overrides, cad_instances, excluded,
                              cad_names),
        _asked_link_keys(components, base_link, link_overrides,
                         cad_instances, excluded, cad_names))
    return {key[1]: name for key, name in names.items()}


def _asked_link_keys(components, base_link, link_overrides,
                     cad_instances=None, excluded=(), cad_names=None):
    """The component keys whose names are asked for: those ``link_names:``
    renames, and the root's (``base_link`` by the module convention, or
    ``root_link_name:``).  They keep their names, and another link whose own
    name is alike gets the ``_2`` (:func:`_unique_safe`'s ``first``)."""
    return ({("comp", k) for k in canonical_link_overrides(
        components, link_overrides, cad_instances, excluded, cad_names)}
            | {("comp", base_link)})


def emitted_names(model, ports, link_overrides, joint_overrides):
    """The emitted (sanitised, de-duplicated) names of a model's links,
    joints and ports.

    Parameters
    ----------
    model : RobotModel
    ports : list
        The model's ports.
    link_overrides, joint_overrides : dict
        The config's ``link_names:`` / ``joint_names:``.

    Returns
    -------
    tuple of dict
        ``(links, joints)``, keyed ``("comp", link name)``,
        ``("joint", joint name)`` and ``("port", index)``.
    """
    from .linkref import model_known_parts

    root_name = getattr(model, "root_link_name", "") or model.base_link
    known = model_known_parts(model)
    comp_name_items = _component_name_items(
        model.components, model.base_link, root_name, link_overrides,
        **known)
    link_items = (comp_name_items
                  + [(("port", i), p.name) for i, p in enumerate(ports)])
    joint_items = (
        [(("joint", j.name), joint_overrides.get(j.name, j.name))
         for j in model.joints]
        + [(("port", i), port_joint_name(p.name, p.joint_name))
           for i, p in enumerate(ports)])
    asked_links = _asked_link_keys(model.components, model.base_link,
                                   link_overrides, **known)
    asked_joints = {("joint", k) for k in joint_overrides}
    _refuse_asked_twice(link_items, asked_links, "link", "link_names:")
    _refuse_asked_twice(joint_items, asked_joints, "joint", "joint_names:")
    return (_unique_safe(link_items, asked_links),
            _unique_safe(joint_items, asked_joints))


def port_entry_names(model, link_overrides, joint_overrides):
    """The emitted ``(link, joint)`` names of each ``ports:`` entry the
    model built, keyed by the entry's position (:attr:`Port.entry`), as
    :func:`emitted_names` gives them: the name an entry asks for once
    another link has it takes a ``_2``.

    Parameters
    ----------
    model : RobotModel
    link_overrides, joint_overrides : dict

    Returns
    -------
    dict
        ``{position: (link name, joint name)}``; an entry the build skipped
        is not in it.
    """
    ports = list(getattr(model, "ports", []))
    links, joints = emitted_names(model, ports, link_overrides or {},
                                  joint_overrides or {})
    return {p.entry: (links[("port", i)], joints[("port", i)])
            for i, p in enumerate(ports) if p.entry is not None}


def _refuse_asked_twice(items, asked, kind, section):
    """Refuse one name the config asks for on two links (joints).

    Two names that come out alike are told apart with ``_2``, ``_3``
    (:func:`_unique_safe`), the names asked for first: right for a name the
    build made itself (two parts transliterated alike, a part whose own
    name a rename takes).  Two names asked for -- ``link_names:`` /
    ``joint_names:`` values, the root's name -- cannot both be kept, and
    one would silently not be the name in the URDF; the editor's rename
    refuses the same name ("already names another").

    Parameters
    ----------
    items : list of tuple
        ``(key, raw name)`` of every link (joint), as for
        :func:`_unique_safe`.
    asked : set
        The keys whose name the config asks for.
    kind : str
        ``"link"`` or ``"joint"``, for the message.
    section : str
        The config section that renames them, for the message.

    Raises
    ------
    sw2robot.exporter.jointcfg.ConfigError
        Naming the name and the links (joints) that have it.
    """
    from .jointcfg import ConfigError
    from .model import safe_name

    by_name = {}
    for key, raw in items:
        by_name.setdefault(safe_name(raw), []).append(key)
    clashes = [(name, [k for k in keys if k in asked])
               for name, keys in by_name.items()
               if len([k for k in keys if k in asked]) > 1]
    if clashes:
        raise ConfigError("; ".join(
            f"{kind} name {name!r} is asked for "
            f"{' and '.join(_describe_key(k) for k in keys)}"
            for name, keys in clashes)
            + f": give each {kind} its own name ({section}"
            + (", root_link_name:" if kind == "link" else "") + ")")


def _describe_key(key):
    """How a message names the link, joint or port of ``key``."""
    kind, name = key
    return {"comp": f"link {name!r}", "joint": f"joint {name!r}",
            "port": f"port #{name + 1}" if isinstance(name, int)
            else f"port {name!r}"}[kind]


def emitted_link_names(model, link_overrides=None):
    """``{key or port name: URDF link name}`` as the URDF writer writes
    them (no ``world_link``).

    Parameters
    ----------
    model : RobotModel
    link_overrides : dict, optional
        The config's ``link_names:``.

    Returns
    -------
    dict
    """
    ports = list(getattr(model, "ports", []))
    links, _joints = emitted_names(model, ports, link_overrides or {}, {})
    out = {}
    for key, name in links.items():
        out[key[1] if key[0] == "comp" else ports[key[1]].name] = name
    return out
