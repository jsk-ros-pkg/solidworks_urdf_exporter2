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

MATCH_KINDS = ("key", "sw_name", "alias", "output", "mesh", "part",
               "ambiguous", "none")

#: What :meth:`LinkIndex.presence` answers for a reference.
#: ``"generated"`` is a link ``mirror_limbs:`` will make, which an index of
#: the links before the copies exist does not hold yet.
PRESENCE_STATES = ("present", "generated", "left_out", "ambiguous",
                   "unknown")


@dataclass(frozen=True)
class AbsentPolicy:
    """What a joints.yaml section does with a reference to a part.

    Attributes
    ----------
    names : str
        What its references name (``"link"``, ``"part"``, ``"joint"``,
        ``"sub-assembly"``), ``""`` for a section that names none.
    unknown_stops : bool
        Whether a reference naming nothing in the CAD at all (a misspelt
        name) stops the build.
    left_out_stops : bool
        Whether a reference to a part the CAD has but this build left out
        stops the build; otherwise (every section but ``base:``, whose part
        the robot cannot be rooted at when it is gone) it is skipped
        (:func:`report_left_out`).
    keyed : bool
        Whether the section is a mapping keyed by, or a list of, link
        references (``colors:``, ``mass_only:``), which the build checks
        all at once (:func:`keyed_link_sections`).
    """

    names: str
    unknown_stops: bool = False
    keyed: bool = False
    left_out_stops: bool = False


_NONE = AbsentPolicy("")
_LINK = AbsentPolicy("link", unknown_stops=True)
_KEYED = AbsentPolicy("link", unknown_stops=True, keyed=True)

#: Every top-level key of joints.yaml (``jointcfg.TOP_LEVEL_KEYS``) and what
#: it does with a reference to a part that is absent.  The one table: a
#: reader asks it instead of deciding at its own place
#: (tests/test_absent_refs.py checks every key has an entry).
ABSENT_POLICY = {
    "base": AbsentPolicy("part", unknown_stops=True, left_out_stops=True),
    "joints": AbsentPolicy("part", unknown_stops=True),
    "link_names": AbsentPolicy("link", keyed=True),
    "joint_names": AbsentPolicy("joint", unknown_stops=True),
    "joint_reviewed": AbsentPolicy("joint"),
    "mirror_limbs": AbsentPolicy("link"),
    "variants": AbsentPolicy("part"),
    **dict.fromkeys((
        "subassembly_modes", "subassembly_parent_overrides",
        "subassembly_origin_links", "subassembly_frame_sources",
        "subassembly_frame_names", "subassembly_driver_joints",
        "collapsed_driver_joints", "collapsed_joint_axis_sources",
        "collapsed_joint_axis_names", "subassembly_cycle_break_joints"),
        AbsentPolicy("sub-assembly")),
    "world_link": _NONE,
    "root_link_name": _NONE,
    "root_rpy": _NONE,
    "root_xyz": _NONE,
    "root_z_offset": _NONE,
    "up_axis": _NONE,
    "ports": _LINK,
    "coordinate_system_links": _NONE,
    "colors": _KEYED,
    "materials": _KEYED,
    "densities": _KEYED,
    "masses": _KEYED,
    "inertial": _KEYED,
    "mass_only": _KEYED,
    "frame_only": _KEYED,
    "mass_reviewed": AbsentPolicy("link", keyed=True),
    "collision": _KEYED,
    "density": _NONE,
    "gazebo_sensors": _LINK,
    "expand": AbsentPolicy("sub-assembly"),
    "no_expand": AbsentPolicy("sub-assembly"),
    "strict_min_radius": _NONE,
    "use_limit_joints": _NONE,
    "weld_fasteners": _NONE,
    "hidden_mass": _NONE,
    "honor_solve_as_rigid": _NONE,
    "honor_lock_rotation": _NONE,
    "cad_ranges_in_rows": _NONE,
    "fastener": AbsentPolicy("part"),
    "not_fastener": AbsentPolicy("part"),
    "use_declared_joints": _NONE,
    "force_fixed": AbsentPolicy("part", unknown_stops=True),
    "exclude": AbsentPolicy("part"),
    "reference_axes": _NONE,
    "axis_joints": AbsentPolicy("part"),
    "actuators": AbsentPolicy("joint"),
    "not_actuator": AbsentPolicy("joint"),
    "actuated_joints_only": _NONE,
    "sw2urdf_config": _NONE,
}


def unknown_stops(section):
    """Whether a reference of ``section`` naming nothing in the CAD stops
    the build (:data:`ABSENT_POLICY`).

    Parameters
    ----------
    section : str

    Returns
    -------
    bool
    """
    return ABSENT_POLICY[section].unknown_stops


def left_out_stops(section):
    """Whether a reference of ``section`` to a part this build left out
    stops the build (:data:`ABSENT_POLICY`).

    Parameters
    ----------
    section : str

    Returns
    -------
    bool
    """
    return ABSENT_POLICY[section].left_out_stops


def keyed_link_sections():
    """The sections keyed by link references (:attr:`AbsentPolicy.keyed`),
    in :data:`ABSENT_POLICY`'s order.

    Returns
    -------
    tuple of str
    """
    return tuple(section for section, policy in ABSENT_POLICY.items()
                 if policy.names == "link" and policy.keyed)


@dataclass(frozen=True)
class Presence:
    """What :meth:`LinkIndex.presence` found for a reference.

    Attributes
    ----------
    state : str
        One of :data:`PRESENCE_STATES`.
    key : str or None
        The link's key when ``state`` is ``"present"``.
    why : str or None
        The note of a link found by another name; why it is left out; why
        it names no single link.
    """

    state: str
    key: str | None
    why: str | None


#: Why :meth:`LinkIndex.presence` says a reference to a part of the CAD,
#: not ``exclude:``d by name, is left out of this build.
LEFT_OUT_WHY = ("the configuration, variant or exclude: being built leaves "
                "it out")


def kept_whole_why(holders):
    """Why a reference to a part inside a sub-assembly kept whole is left
    out: it names the sub-assemblies that hold it.

    Parameters
    ----------
    holders : iterable of str
        The kept-whole instances.

    Returns
    -------
    str
    """
    names = ", ".join(f"'{h}'" for h in holders)
    return (f"it lies inside {names}, which this build keeps whole "
            "(no_expand:, or a sub-assembly not expanded), so it has no "
            "effect")


#: (section, subject) already reported as absent (left out or unknown) in
#: this build: one row, one line.
_SAID = set()


def reset_absence_log():
    """Forget what :func:`report_left_out` and :func:`report_unknown` said:
    a new build starts."""
    _SAID.clear()


def left_out_line(section, subject, what="", why=""):
    """The one form of the line for a reference this build leaves out.

    Parameters
    ----------
    section : str
        The joints.yaml section (``ports``).
    subject : str
        What names the part (``parent 'arm'``).
    what : str, optional
        What is skipped (``port``); empty for the whole row.
    why : str, optional
        Why it is absent (:attr:`Presence.why`).

    Returns
    -------
    str
    """
    tail = f" ({why})" if why else ""
    skipped = f"{what} skipped" if what else "skipped"
    return f"      {section}: {subject} is not in this model; {skipped}{tail}"


def report_left_out(section, subject, what="", why="", report=print):
    """Say once per build that a reference is skipped as left out here.

    The row stays in joints.yaml; it only does not apply to this build.

    Parameters
    ----------
    section, subject, what, why
        As :func:`left_out_line`.
    report : callable
    """
    if (section, subject) in _SAID:
        return
    _SAID.add((section, subject))
    report(left_out_line(section, subject, what, why))


def report_unknown(section, subject, detail="", report=print):
    """Warn once per build of a reference naming nothing in the CAD, for a
    section where that does not stop the build (:func:`unknown_line`).

    Parameters
    ----------
    section, subject, detail
        As :func:`unknown_line`.
    report : callable
    """
    if (section, subject) in _SAID:
        return
    _SAID.add((section, subject))
    report("      WARN: " + unknown_line(section, subject, detail))


def unknown_line(section, subject, detail=""):
    """The one form of the message for a reference naming nothing in the
    CAD (a mistake of the author).  Whether it stops the build is
    :data:`ABSENT_POLICY`'s ``unknown_stops``.

    Parameters
    ----------
    section, subject : str
        As :func:`left_out_line`.
    detail : str, optional

    Returns
    -------
    str
    """
    tail = f" ({detail})" if detail else ""
    return (f"{section}: {subject} names no link and no part of the "
            f"assembly{tail} -- fix or remove the entry")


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
    cad_names : set or None
        :func:`~.name_index.cad_part_names` of the graph: every part the
        CAD has, built or not.  None knows no part beyond the links.
    cad_instances : set or None
        :func:`~.name_index.cad_instance_names` of the graph: the full
        name of every instance the CAD has, built or not.  None knows only
        the links and :attr:`excluded`.
    graph : GraphState or None
        The graph beside a URDF (:func:`urdf_index`).  Its parts inside
        sub-assemblies and its instance names are read when a name is
        looked for as a moved part (:meth:`_moved_part`).
    mirror_specs : list or None
        The config's ``mirror_limbs:``, for a link this build splits
        (:meth:`presence`).
    copies_pending : bool
        The index is of the links before ``mirror_limbs:`` made its copies:
        a reference to a copy it will make is ``"generated"``
        (:meth:`presence`).  False once the copies exist, when one that is
        not there was not made.
    """

    entries: dict = field(default_factory=dict)
    sw_names: dict = field(default_factory=dict)
    aliases: dict = field(default_factory=dict)
    components: list = field(default_factory=list)
    excluded: set = field(default_factory=set)
    cad_names: set | None = None
    cad_instances: set | None = None
    graph: object | None = None
    mirror_specs: list | None = None
    copies_pending: bool = False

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
        return urdf_index(root, graph_path)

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
        moved = self._moved_part(ref)
        if moved is not None:
            return moved
        if self._names_unheld_part(ref):
            # a part this build leaves out (excluded, hidden, not in the
            # configuration or variant being built) names no link, not even
            # through the mesh a copy of it shares; why it is absent is
            # :meth:`presence`'s to say
            return LinkMatch(None, f"'{ref}' matched no link", "none")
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

    def _moved_part(self, ref):
        """The link of the part ``ref`` named before the CAD moved it into
        a sub-assembly (:meth:`~.name_index.NameIndex.moved_parts`, the
        rule a ``joints:`` row end finds it by too), so that a per-link
        section finds the part its row finds; None when no held part fits.

        A name that is the full name of an instance the CAD still has
        (:attr:`cad_instances`, :attr:`excluded`), built or not, means that
        instance and no other; the rule itself says so, for the rows and
        pair ends as for this.  Where several held parts fit, none is
        guessed.

        Parameters
        ----------
        ref : str

        Returns
        -------
        LinkMatch or None
        """
        from .name_index import NameIndex, cad_instance_names, inner_parts

        known = set(self.cad_instances or ())
        known.update(str(n).lower() for n in self.excluded)
        comps = list(self.components)
        if self.graph is not None:
            known |= cad_instance_names(self.graph)
            comps += inner_parts(self.graph)
        cands = NameIndex([c for c in comps if c.link_name in self.entries],
                          cad_instances=known).moved_parts(ref)
        keys = list(dict.fromkeys(c.link_name for c in cands))
        if len(keys) == 1:
            return LinkMatch(keys[0], f"'{ref}' is part '{cands[0].name}' "
                                      f"of link '{keys[0]}'; use "
                                      f"'{keys[0]}'", "part")
        if keys:
            return LinkMatch(None, f"'{ref}' fits {len(keys)} parts "
                                   f"({', '.join(str(c.name) for c in cands)}"
                                   "); key the entry by one of their links ("
                                   f"{', '.join(keys)}) -- applied to none",
                             "ambiguous")
        return None

    def presence(self, ref, keys=None, mirror_specs=None):
        """Whether ``ref`` is in this build, left out of it, or unknown.

        The one answer for every section of joints.yaml
        (:data:`ABSENT_POLICY`): a reference to something the CAD has but
        this build leaves out (``exclude:``, the saved configuration being
        built, a variant, a link it splits) is ``"left_out"`` and skipped;
        one naming nothing in the CAD is ``"unknown"``; one naming several
        links is ``"ambiguous"`` (:meth:`match`); one naming a copy
        ``mirror_limbs:`` will make of a held link is ``"generated"``
        (:func:`~.name_index.mirror_copy_source`): its setting is applied
        once the copy exists.

        Parameters
        ----------
        ref : str
        keys : iterable of str, optional
            The built links' keys; default the index's own.
        mirror_specs : list of dict, optional
            ``mirror_limbs:``, for a link this build splits; default the
            index's own.

        Returns
        -------
        Presence
        """
        from .name_index import (
            mirror_copy_source,
            names_split_link,
            names_unbuilt_link,
        )

        found = self.match(ref)
        if found.key is not None:
            return Presence("present", found.key, found.note)
        if found.how == "ambiguous":
            return Presence("ambiguous", None, found.note)
        keys = list(self.entries if keys is None else keys)
        if mirror_specs is None:
            mirror_specs = self.mirror_specs
        if str(ref) in self.excluded:
            return Presence("left_out", None, "exclude:")
        source = (mirror_copy_source(ref, keys, mirror_specs)
                  if self.copies_pending else None)
        if source is not None:
            return Presence("generated", None,
                            f"the mirror_limbs: copy of '{source}'")
        if names_unbuilt_link(ref, keys, self.components, mirror_specs,
                              self.cad_names):
            why = ("this build splits that link"
                   if names_split_link(ref, keys, self.components,
                                       mirror_specs, self.cad_names)
                   else LEFT_OUT_WHY)
            return Presence("left_out", None, why)
        return Presence("unknown", None, found.note)

    def pattern_presence(self, pattern, held, rule):
        """:meth:`presence` of an entry of a name-pattern section
        (``expand:``, ``fastener:``), which names parts by its own rule
        rather than one link.

        Parameters
        ----------
        pattern : str
        held : iterable of str
            The names the build holds, as the section's rule reads them.
        rule : callable
            ``rule(pattern, name)``: whether the entry names ``name``.

        Returns
        -------
        Presence
            ``"present"`` when it names something the build holds;
            ``"left_out"`` when it names a part ``exclude:`` removed, or
            another part of the CAD (:attr:`cad_names`); ``"unknown"``
            otherwise.
        """
        from .name_index import names_cad_part

        if any(rule(pattern, name) for name in held):
            return Presence("present", None, None)
        if str(pattern) in self.excluded or any(
                rule(pattern, name) for name in self.excluded):
            return Presence("left_out", None, "exclude:")
        if self.cad_names is not None and names_cad_part(pattern,
                                                         self.cad_names):
            holders = self._pattern_holders(pattern, held, rule)
            if holders:
                return Presence("left_out", None, kept_whole_why(holders))
            return Presence("left_out", None, LEFT_OUT_WHY)
        return Presence("unknown", None, None)

    def _pattern_holders(self, pattern, held, rule):
        """The held instances that keep whole a part of the CAD the entry
        names: a name of :attr:`cad_names` the rule matches lies below one.

        Parameters
        ----------
        pattern : str
        held, rule
            As :meth:`pattern_presence`.

        Returns
        -------
        list of str
            Sorted held names; empty when the entry names no such part.
        """
        from .name_index import within

        named = [n for n in self.cad_names if rule(pattern, n)]
        return sorted({h for h in held for n in named
                       if n != h.lower() and within(n, h.lower())})

    def report_patterns(self, section, patterns, held, rule, report=print):
        """:meth:`pattern_presence` of every entry of a name-pattern
        section, each absent one said once per build in the one form.

        Parameters
        ----------
        section : str
        patterns : iterable of str
        held, rule
            As :meth:`pattern_presence`.
        report : callable

        Returns
        -------
        list of str
            :func:`unknown_line` of each entry naming nothing in the CAD,
            when the section stops the build on one (:func:`unknown_stops`);
            the caller raises them.
        """
        held = list(held)
        stops = unknown_stops(section)
        bad = []
        for pattern in patterns or ():
            if not isinstance(pattern, str):
                continue
            found = self.pattern_presence(pattern, held, rule)
            if found.state == "left_out":
                report_left_out(section, f"'{pattern}'", "", found.why,
                                report)
            elif found.state == "unknown" and stops:
                bad.append(unknown_line(section, f"'{pattern}'"))
            elif found.state == "unknown":
                report_unknown(section, f"'{pattern}'", report=report)
        return bad

    def _names_unheld_part(self, ref):
        """Whether ``ref`` is the name of a part of the assembly this index
        holds no link of: one the build excluded, or (with
        :attr:`cad_names`) a part of the CAD named exactly, which is neither
        a held component nor a part inside a sub-assembly kept whole as one
        (:meth:`_collapsed_holders`).

        Parameters
        ----------
        ref : str

        Returns
        -------
        bool
        """
        from .name_index import _safe_name

        if ref in self.excluded:
            return True
        if self.cad_names is None:
            return False
        names = {ref.lower(), _safe_name(ref).lower()}
        if not any(name in self.cad_names for name in names):
            return False
        held = {key.lower() for key in self.entries}
        for comp in self.components:
            held.update((str(comp.name).lower(),
                         _safe_name(comp.name).lower(),
                         str(comp.link_name).lower()))
        return not names & held and not self._collapsed_holders(ref)

    def report_absent(self, ref, section, subject=None, what="setting",
                      stops=False, report=print):
        """:meth:`presence` of a reference that names no link, said once
        per build in the one form of every section.

        A reference left out here is skipped (:func:`report_left_out`); one
        naming nothing in the CAD is warned of (:func:`report_unknown`)
        unless ``stops``, when the caller stops the build on it.

        Parameters
        ----------
        ref : str
        section : str
            The joints.yaml section (``colors``).
        subject : str, optional
            What names the part; default ``'<ref>'``.
        what : str, optional
            What is skipped (``setting``, ``port``).
        stops : bool, optional
            The caller stops the build on an unknown reference
            (:func:`unknown_stops`), so it is not warned of here.
        report : callable

        Returns
        -------
        Presence
        """
        subject = f"'{ref}'" if subject is None else subject
        found = self.presence(ref)
        if found.state == "left_out":
            report_left_out(section, subject, what, found.why, report)
        elif found.state == "unknown" and not stops:
            report_unknown(section, subject, report=report)
        return found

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
        names = set(names) | self._holders_by_part_name(ref)
        keys = {self.sw_names.get(str(n)) for n in names} - {None}
        return sorted(keys)

    def _holders_by_part_name(self, ref):
        """The held components a part named by its own name alone (its
        SolidWorks name or link name, no instance path) lies inside.

        :meth:`~.name_index.NameIndex.collapsed_candidates` reads a path or
        a ``__``-joined link name from its head; a bare part name has no
        head, so the instance paths of :attr:`cad_names` ending in it say
        which held instances keep it whole.

        Parameters
        ----------
        ref : str

        Returns
        -------
        set of str
            Component names.
        """
        from .name_index import _safe_name, below

        if not self.cad_names:
            return set()
        tails = {"/" + str(ref).lower(), "__" + _safe_name(ref).lower()}
        paths = [n for n in self.cad_names
                 if any(n.endswith(t) for t in tails)]
        out = set()
        for comp in self.components:
            heads = (str(comp.name).lower(), str(comp.link_name).lower())
            if any(below(n, heads[0]) or n.startswith(heads[1] + "__")
                   for n in paths):
                out.add(comp.name)
        return out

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
            found = self.match(ref)
            key, note = found.key, found.note
            if key is None:
                if report is None:
                    continue
                if found.how == "ambiguous":
                    report(f"      WARN: {section}: {note}")
                else:
                    # left out here, or a name the CAD has nowhere: one
                    # line per build (the build's check says it too)
                    self.report_absent(ref, section, report=report)
                continue
            if note and report is not None:
                report(f"note: {section}: {note}")
            if str(ref) == key:
                out[key] = value
                exact.add(key)
            elif key not in exact:
                out.setdefault(key, value)
        return out


def component_index(comps, outputs=None, excluded=(), cad_names=None,
                    mirror_specs=None, cad_instances=None):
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
    cad_names : set of str, optional
        :func:`~.name_index.cad_part_names` of the graph.
    mirror_specs : list of dict, optional
        The config's ``mirror_limbs:``.
    cad_instances : set of str, optional
        :func:`~.name_index.cad_instance_names` of the graph.

    Returns
    -------
    LinkIndex
    """
    from .model import legacy_link_aliases

    outputs = outputs or {}
    index = LinkIndex(components=list(comps), excluded=set(excluded),
                      cad_names=cad_names, cad_instances=cad_instances,
                      mirror_specs=mirror_specs)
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


def model_index(model, link_overrides=None, cad_names=None,
                mirror_specs=None):
    """The index of a built model's links, named as its URDF names them.

    Parameters
    ----------
    model : RobotModel
    link_overrides : dict, optional
        The joint config's ``link_names:``.
    cad_names, mirror_specs : optional
        As :func:`component_index`; ``cad_names`` defaults to the model's
        own (``RobotModel.cad_names``), as the CAD's instance names do
        (``RobotModel.cad_instances``).

    Returns
    -------
    LinkIndex
    """
    from .names import component_output_names

    known = model_known_parts(model, cad_names)
    outputs = component_output_names(
        model.components, model.base_link,
        getattr(model, "root_link_name", "") or model.base_link,
        link_overrides or {}, **known)
    return component_index(model.components, outputs,
                           mirror_specs=mirror_specs, **known)


def model_known_parts(model, cad_names=None):
    """What a built model knows of the parts it holds no link of, as the
    keyword arguments of :func:`component_index` (and of
    :func:`~.names.component_output_names`) take it.

    Parameters
    ----------
    model : RobotModel
    cad_names : set of str, optional
        Defaults to the model's own (``RobotModel.cad_names``).

    Returns
    -------
    dict
        ``excluded`` (the names and keys of the excluded parts),
        ``cad_names`` and ``cad_instances``.
    """
    if cad_names is None:
        cad_names = getattr(model, "cad_names", None)
    return {"excluded": list(getattr(model, "excluded", ()))
            + list(getattr(model, "excluded_keys", ())),
            "cad_names": cad_names,
            "cad_instances": getattr(model, "cad_instances", None)}


def urdf_index(root, graph_path):
    """The index of a URDF's links with the package's graph beside it: the
    one a step that has no model (an export, the editor) resolves names with.

    Parameters
    ----------
    root : xml.etree.ElementTree.Element
        The ``<robot>`` element, parsed with comments kept.
    graph_path : str or None
        The package's ``graph.json``; none read when missing.

    Returns
    -------
    LinkIndex
    """
    graph = _graph_beside(graph_path)
    index = LinkIndex.from_urdf(root, graph.components if graph else [])
    index.graph = graph
    return index


def graph_components(graph_path):
    """The components of a ``graph.json``, or ``[]`` when there is none.

    Parameters
    ----------
    graph_path : str or None

    Returns
    -------
    list of Component
    """
    graph = _graph_beside(graph_path)
    return list(graph.components) if graph else []


def _graph_beside(graph_path):
    """The graph at ``graph_path``, or None when there is none to read."""
    if not graph_path or not os.path.isfile(graph_path):
        return None
    from .state import GraphState
    try:
        return GraphState.load(graph_path)
    except (OSError, ValueError):
        return None
