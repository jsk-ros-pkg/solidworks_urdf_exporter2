"""Resolve a joint config's per-link key to the link it means.

Every link of a built URDF carries its canonical key in its provenance
comment (``<!-- sw2robot key="thigh_2" ... -->``): the component's
``link_name``, unique and unchanged by a ``link_names:`` rename.  The joint
config's per-link sections (``colors:``, ``materials:``, ``densities:``,
``masses:``, ``mass_only:``, ``frame_only:``, ``mass_reviewed:``,
``collision:``) and its per-link references (a port's ``parent:``, a
``mirror_limbs:`` ``root:`` / ``attach_to:``, a ``gazebo_sensors:``
``link:``) are keyed by it, but older configs and hand-written ones may name
a link in other ways.  One resolver, :class:`LinkIndex`, maps any of those to
the key, in this order:

1. the key itself (the component's ``link_name``);
2. the SolidWorks name of the component (``thigh-2``);
3. an old ASCII-only key of a non-ASCII part (:func:`legacy_link_aliases`),
   with a note;
4. the link's emitted URDF name, ``base_link`` and renamed links included,
   with a note naming the key to use instead;
5. the base name of a visual mesh that exactly ONE link uses, with a note
   -- unless it is the name of a part the build excluded: copies of a part
   share the first copy's mesh, and a setting of a deleted copy must not
   reach another one through it.

A mesh shared by several links (several instances of one part) and a part
inside a sub-assembly the build keeps whole resolve to nothing, with a
warning that lists the candidates: picking one, or all, would put the
setting on links the author did not name.  There is no substring matching.

Built from a URDF (:meth:`LinkIndex.from_urdf`) for the exports and the
editor, or from the model's components (:func:`component_index`,
:func:`model_index`) while the model is built.
"""

from __future__ import annotations

import os
import posixpath
from dataclasses import dataclass, field

from .posed_mesh import file_mesh_stem

MATCH_KINDS = ("key", "sw_name", "alias", "output", "mesh", "ambiguous",
               "none")


@dataclass(frozen=True)
class LinkMatch:
    """What :meth:`LinkIndex.match` found for a reference.

    Attributes
    ----------
    key : str or None
        The canonical key, None when the reference names no single link.
    note : str or None
        How it was found (a note), or why nothing was (a warning).
    how : str
        One of :data:`MATCH_KINDS`.
    """

    key: str | None
    note: str | None
    how: str


@dataclass
class LinkEntry:
    """One keyed link (or part folded into a link) of a built URDF.

    Attributes
    ----------
    key : str
        The canonical key (the component's ``link_name``).
    output : str or None
        The emitted URDF link name; None for a part folded into another
        link at build time.
    meshes : set of str
        The base names of its visual meshes.
    """

    key: str
    output: str | None = None
    meshes: set = field(default_factory=set)


def _mesh_base(filename):
    """The base name of a mesh reference, without directory or extension.

    A sub-assembly's mesh redrawn with its parts posed
    (:mod:`~.posed_mesh`) goes by the name of the mesh it stands in for, so
    a config entry naming that mesh keeps its link.

    Parameters
    ----------
    filename : str

    Returns
    -------
    str
    """
    rel = str(filename).replace("\\", "/")
    return file_mesh_stem(posixpath.splitext(posixpath.basename(rel))[0])


def link_key(link):
    """The canonical key of a URDF ``<link>`` element.

    Parameters
    ----------
    link : xml.etree.ElementTree.Element
        Parsed with comments kept.

    Returns
    -------
    str
        Its ``key=`` stamp, else its name (a URDF sw2robot did not write).
    """
    from .pbr import provenance
    return provenance(link).get("key") or link.get("name")


@dataclass
class LinkIndex:
    """The links of a built URDF, and the names a config may use for them.

    Build it with :meth:`from_urdf`; resolve a key with :meth:`resolve`, a
    whole per-link section with :meth:`resolve_map`.

    Attributes
    ----------
    entries : dict
        ``{key: LinkEntry}``.
    sw_names : dict
        ``{SolidWorks name: key}``.
    aliases : dict
        ``{old key: key}`` (see :func:`legacy_link_aliases`).
    components : list
        The graph's components, for sub-assembly member paths; may be empty.
    excluded : set
        Names and keys of parts of the assembly this index does not hold
        (excluded); they name no link, not even by mesh.
    """

    entries: dict = field(default_factory=dict)
    sw_names: dict = field(default_factory=dict)
    aliases: dict = field(default_factory=dict)
    components: list = field(default_factory=list)
    excluded: set = field(default_factory=set)

    @classmethod
    def from_urdf(cls, root, components=None):
        """The index of a URDF's links.

        Parameters
        ----------
        root : xml.etree.ElementTree.Element
            The ``<robot>`` element, parsed with comments kept.
        components : list of Component, optional
            The package's graph components, for SolidWorks names, old keys
            and sub-assembly member paths.

        Returns
        -------
        LinkIndex
        """
        from .model import legacy_link_aliases
        from .pbr import part_identity

        index = cls(components=list(components or []))
        for link in root.findall("link"):
            key = link_key(link)
            entry = index.entries.setdefault(key, LinkEntry(key))
            entry.output = link.get("name")
            for block in link.findall("visual"):
                part = part_identity(block).get("part") or key
                owner = index.entries.setdefault(part, LinkEntry(part))
                for mesh in block.iter("mesh"):
                    if mesh.get("filename"):
                        owner.meshes.add(_mesh_base(mesh.get("filename")))
            for block in link.findall("collision"):
                part = part_identity(block).get("part")
                if part:
                    index.entries.setdefault(part, LinkEntry(part))
        for comp in index.components:
            if comp.link_name in index.entries:
                index.sw_names.setdefault(str(comp.name), comp.link_name)
        if index.components:
            index.aliases = {
                old: comp.link_name
                for old, comp in legacy_link_aliases(index.components).items()
                if comp.link_name in index.entries}
        index.excluded = {n for comp in index.components
                          if comp.link_name not in index.entries
                          for n in (str(comp.name), comp.link_name)}
        return index

    @classmethod
    def from_urdf_file(cls, path, graph_path=None):
        """:meth:`from_urdf` of a URDF file, with the graph beside it.

        Parameters
        ----------
        path : str
            The URDF.
        graph_path : str, optional
            The package's ``graph.json``; none read when missing.

        Returns
        -------
        LinkIndex
        """
        import xml.etree.ElementTree as ET
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        root = ET.parse(path, parser=parser).getroot()
        return cls.from_urdf(root, graph_components(graph_path))

    def outputs(self):
        """``{emitted URDF name: key}``.

        Returns
        -------
        dict
        """
        return {e.output: e.key for e in self.entries.values() if e.output}

    def resolve(self, ref):
        """The key ``ref`` names, and a note on how it was found.

        Parameters
        ----------
        ref : str
            A per-link key of the joint config.

        Returns
        -------
        tuple
            ``(key, note)``.  ``key`` is None when ``ref`` names no single
            link; ``note`` then says why (a warning).  For a key found by
            something other than its own name, ``note`` says which key to
            use; otherwise it is None.
        """
        match = self.match(ref)
        return match.key, match.note

    def match(self, ref):
        """:meth:`resolve`, saying also which rule found the link.

        Parameters
        ----------
        ref : str
            A per-link key of the joint config.

        Returns
        -------
        LinkMatch
            ``how`` is one of :data:`MATCH_KINDS`: ``"ambiguous"`` for a
            reference that names several links (or a part inside a link),
            ``"none"`` for one that names nothing.
        """
        ref = str(ref)
        if ref in self.entries:
            return LinkMatch(ref, None, "key")
        if ref in self.sw_names:
            return LinkMatch(self.sw_names[ref], None, "sw_name")
        if ref in self.aliases:
            key = self.aliases[ref]
            return LinkMatch(key, f"'{ref}' is the old name of link '{key}'; "
                                  f"use '{key}'", "alias")
        outputs = self.outputs()
        if ref in outputs:
            key = outputs[ref]
            return LinkMatch(key, f"'{ref}' is the URDF name of link "
                                  f"'{key}'; use '{key}'", "output")
        if ref in self.excluded:
            return LinkMatch(None, f"'{ref}' names a part this build "
                                   "excludes", "none")
        users = sorted(e.key for e in self.entries.values()
                       if ref in e.meshes)
        if len(users) == 1:
            return LinkMatch(users[0], f"'{ref}' is the mesh of link "
                                       f"'{users[0]}'; use '{users[0]}'",
                             "mesh")
        if users:
            return LinkMatch(None, f"'{ref}' is the mesh of {len(users)} "
                                   f"links ({', '.join(users)}); key the "
                                   "entry by one of them -- applied to none",
                             "ambiguous")
        holders = self._collapsed_holders(ref)
        if holders:
            return LinkMatch(None, f"'{ref}' names a part inside a "
                                   "sub-assembly this build keeps whole as "
                                   f"link(s) {', '.join(holders)}; key the "
                                   "entry by the link -- applied to none",
                             "ambiguous")
        return LinkMatch(None, f"'{ref}' matched no link", "none")

    def _collapsed_holders(self, ref):
        """Keys of the collapsed sub-assembly links ``ref`` is a member of.

        Parameters
        ----------
        ref : str

        Returns
        -------
        list of str
        """
        if not self.components:
            return []
        import contextlib
        import io

        from .name_index import NameIndex

        # its own note on old keys would name the sub-assembly as the
        # answer; here that is not one
        with contextlib.redirect_stdout(io.StringIO()):
            names = NameIndex(self.components).collapsed_candidates(ref)
        keys = {self.sw_names.get(str(n)) for n in names} - {None}
        return sorted(keys)

    def resolve_keys(self, refs, section, report=print):
        """A per-link list section (``mass_only:``), as canonical keys.

        Parameters
        ----------
        refs : iterable of str or None
            The list as the joint config holds it.
        section : str
            The section's name, for the messages (``mass_only``).
        report : callable or None
            Called with each note / warning line; None keeps quiet.

        Returns
        -------
        list of str
            The keys, each once, in the order first named.
        """
        resolved = self.resolve_map(dict.fromkeys(refs or [], True),
                                    section, report=report)
        return list(resolved)

    def resolve_map(self, mapping, section, report=print):
        """A per-link section, keyed by canonical key.

        An entry under the key itself wins over one that reaches the same
        link another way.

        Parameters
        ----------
        mapping : dict or None
            ``{ref: value}`` as the joint config holds it.
        section : str
            The section's name, for the messages (``colors``).
        report : callable or None
            Called with each note / warning line; None keeps quiet.

        Returns
        -------
        dict
            ``{key: value}``.
        """
        out, exact = {}, set()
        for ref, value in (mapping or {}).items():
            key, note = self.resolve(ref)
            if key is None:
                if report is not None:
                    report(f"      WARN: {section}: {note}")
                continue
            if note and report is not None:
                report(f"note: {section}: {note}")
            if str(ref) == key:
                out[key] = value
                exact.add(key)
            elif key not in exact:
                out.setdefault(key, value)
        return out


def component_index(comps, outputs=None, excluded=()):
    """The index of a model's components, before or without a URDF.

    Parameters
    ----------
    comps : list of Component
        The components; each one's ``link_name`` is its key.
    outputs : dict, optional
        ``{key: emitted URDF name}`` (:func:`~.names.
        component_output_names`); without it no output name resolves.
    excluded : iterable of str, optional
        The names and keys of the parts the build excluded.

    Returns
    -------
    LinkIndex
    """
    from .model import legacy_link_aliases

    outputs = outputs or {}
    index = LinkIndex(components=list(comps), excluded=set(excluded))
    for comp in comps:
        key = comp.link_name
        entry = index.entries.setdefault(key, LinkEntry(key))
        entry.output = outputs.get(key)
        if getattr(comp, "mesh_file", None):
            entry.meshes.add(_mesh_base(comp.mesh_file))
        index.sw_names.setdefault(str(comp.name), key)
    index.aliases = {old: comp.link_name
                     for old, comp in legacy_link_aliases(comps).items()}
    return index


def model_index(model, link_overrides=None):
    """The index of a built model's links, named as its URDF names them.

    Parameters
    ----------
    model : RobotModel
    link_overrides : dict, optional
        The joint config's ``link_names:``.

    Returns
    -------
    LinkIndex
    """
    from .names import component_output_names

    outputs = component_output_names(
        model.components, model.base_link,
        getattr(model, "root_link_name", "") or model.base_link,
        link_overrides or {})
    return component_index(
        model.components, outputs,
        excluded=list(getattr(model, "excluded", ()))
        + list(getattr(model, "excluded_keys", ())))


def graph_components(graph_path):
    """The components of a ``graph.json``, or ``[]`` when there is none.

    Parameters
    ----------
    graph_path : str or None

    Returns
    -------
    list of Component
    """
    if not graph_path or not os.path.isfile(graph_path):
        return []
    from .state import GraphState
    try:
        return list(GraphState.load(graph_path).components)
    except (OSError, ValueError):
        return []
