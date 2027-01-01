"""The names a part or a sub-assembly instance goes by, and how a config
reference finds them.

A part of the assembly is named three ways:

* its **instance path**, the full nested Name2 (``"leg-1/foot-1"``), the
  same whichever sub-assemblies a build expands
  (:attr:`~.instance_tree.InstanceNode.path`);
* the **component name** of the build (``Component.name``): the instance
  path of the part, or of the sub-assembly instance the build keeps whole
  and the part sits in;
* the **link name** (``Component.link_name``): a top-level component's
  record ``link_name``; a part of an expanded instance
  :func:`expanded_link_name` of the instance's link and its own, with a
  ``_N`` suffix (:func:`unique_link`) while it clashes with a link already
  in the build.  A non-ASCII part also answers to its old ASCII-only key
  (:func:`~.model.legacy_link_aliases`).

A config reference written against one representation (every sub-assembly
expanded, or some kept whole) must find the same part in the other: a part
inside a sub-assembly this build keeps whole is found as the kept-whole
component (:meth:`NameIndex.collapsed_candidates`), and a sub-assembly this
build expands is found as its parts (:meth:`NameIndex.expanded_members`).

Each config key matches by its own rule, listed in :data:`RULES`:

- ``expand:`` / ``no_expand:``: a substring, in any case, of the full
  instance path;
- the SW2URDF hold list (the links of an embedded SW2URDF configuration):
  the full instance path, exactly, in any case;
- ``exclude:``: :data:`INSTANCE_OR_SUBSTRING` (:class:`ExcludeList`): an
  entry that is the full name of an instance of the assembly names that
  instance and what lies inside it; any other entry part, in any case, of
  the component name or link name (:func:`contains_name`: never inside a
  longer number);
- ``joints:`` row ends: :data:`ROW_END`; ``base:``: :data:`BASE`;
- ``force_fixed:`` and ``axis_joints:``: :data:`PAIR_END`;
- the per-link sections and their references (``colors:``, ports, ...): a
  built link, through :class:`~.linkref.LinkIndex` (ports keep the old
  substring rule with a note);
- the check that a reference names a part of the CAD at all: a substring,
  in any case, of any name of :func:`cad_part_names`;
- a build variant's ``subassemblies:`` and the deprecated
  ``subassembly_*:`` maps: the top-level instance name, exactly; the
  deprecated top-level ``expand:`` / ``no_expand:`` read into a variant: a
  substring, in any case, of the top-level instance name.

Nothing here changes a name; it only reads the components and the graph.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np

from .instance_tree import InstanceTree

# how a pattern is compared with a name (Rule.how)
EXACT = "exact"
EXACT_NOCASE = "exact, any case"
SUBSTRING_NOCASE = "substring, any case"
# a joint row's end: the component's name or link name exactly, an old
# ASCII-only key, a part whose own name in its sub-assembly it is (a name
# that is no full name of an instance of the CAD: moved_parts), a
# substring of a name or link name (contains_name), the first component in
# build order (NameIndex.part_candidates), else the kept-whole instance the
# name sits in; with the mates at hand, a sub-assembly the build expands
# names its parts
ROW_END = "row end"
# the base: name or link name exactly in any case, an old key, the part an
# expanded sub-assembly is fixed by, a substring in any case (first
# component in build order), else the kept-whole instance the name sits in
BASE = "base"
# an end of a force_fixed: pair or an axis_joints: entry: the component's
# name or link name exactly, an old ASCII-only key, the one part whose own
# name in its sub-assembly it is (as for a row end), else the kept-whole
# instance the name sits in (a row end's rule without the substring)
PAIR_END = "pair end"
# the per-link reference of linkref.LinkIndex: key, SolidWorks name, old
# key, emitted URDF name, the one part moved into a sub-assembly (as for a
# row end), the mesh only one link uses; no substring
LINK_KEY = "link key"
# LINK_KEY, else a substring of a link or SolidWorks name, with a note
LINK_KEY_OR_SUBSTRING = "link key, else substring"
# an entry that is the full name of an instance of the assembly (its
# instance path at any depth, or that path's link-name form, in any case)
# names that instance and what lies inside it, never another instance whose
# name merely contains it ("Foo-1" is not "Foo-10"); any other entry part
# of a name, in any case (contains_name: one written as an instance name
# never inside a longer number, whether the instance exists or not)
# (ExcludeList)
INSTANCE_OR_SUBSTRING = "instance, else substring"


@dataclass(frozen=True)
class Rule:
    """How one config key finds what it names.

    Attributes
    ----------
    against : str
        The names the reference is compared with.
    how : str
        :data:`EXACT`, :data:`EXACT_NOCASE`, :data:`SUBSTRING_NOCASE`,
        :data:`ROW_END`, :data:`BASE`, :data:`PAIR_END`, :data:`LINK_KEY`,
        :data:`LINK_KEY_OR_SUBSTRING` or :data:`INSTANCE_OR_SUBSTRING`.
    """

    against: str
    how: str


INSTANCE_PATH = "full instance path"
TOP_LEVEL = "top-level instance name"
COMPONENT = "component name or link name"
LINK = "built link"
CAD_NAME = "every name of cad_part_names"

# config key -> its rule
RULES = {
    "expand": Rule(INSTANCE_PATH, SUBSTRING_NOCASE),
    "no_expand": Rule(INSTANCE_PATH, SUBSTRING_NOCASE),
    "sw2urdf_hold": Rule(INSTANCE_PATH, EXACT_NOCASE),
    "exclude": Rule(COMPONENT, INSTANCE_OR_SUBSTRING),
    "joints": Rule(COMPONENT, ROW_END),
    "base": Rule(COMPONENT, BASE),
    "force_fixed": Rule(COMPONENT, PAIR_END),
    "axis_joints": Rule(COMPONENT, PAIR_END),
    "link_sections": Rule(LINK, LINK_KEY),
    "ports": Rule(LINK, LINK_KEY_OR_SUBSTRING),
    "cad_part": Rule(CAD_NAME, SUBSTRING_NOCASE),
    "variant_subassemblies": Rule(TOP_LEVEL, EXACT),
    "legacy_expand": Rule(TOP_LEVEL, SUBSTRING_NOCASE),
    "legacy_no_expand": Rule(TOP_LEVEL, SUBSTRING_NOCASE),
    "legacy_subassembly_keys": Rule(TOP_LEVEL, EXACT),
}


def _safe_name(raw):
    from .model import safe_name

    return safe_name(raw)


def matches(how, patterns, name):
    """Whether any of ``patterns`` names ``name`` by rule ``how``.

    Parameters
    ----------
    how : str
        :data:`EXACT`, :data:`EXACT_NOCASE` or :data:`SUBSTRING_NOCASE`.
    patterns : iterable of str
        The config's entries.
    name : str
        The name compared with them.

    Returns
    -------
    bool
        An empty pattern names every name by :data:`SUBSTRING_NOCASE`.
    """
    name = str(name)
    if how == EXACT:
        return any(str(p) == name for p in patterns)
    low = name.lower()
    if how == EXACT_NOCASE:
        return any(str(p).lower() == low for p in patterns)
    if how == SUBSTRING_NOCASE:
        return any(str(p).lower() in low for p in patterns)
    raise ValueError(f"{how!r} is no pattern rule")


def rule_matches(key, patterns, name):
    """:func:`matches` with the rule of config key ``key`` (:data:`RULES`).

    Parameters
    ----------
    key : str
        A key of :data:`RULES` whose rule is a pattern rule.
    patterns : iterable of str
    name : str

    Returns
    -------
    bool
    """
    return matches(RULES[key].how, patterns, name)


#: the end of a name written as an instance name (``Foo-1``, ``foo_1``)
_INSTANCE_NUMBER = re.compile(r"[-_][0-9]+$")


def contains_name(entry, name):
    """Whether ``entry`` is part of ``name``, as a part-of-a-name reference
    (an ``exclude:`` entry, a ``joints:`` row end) reads it.

    An entry written as an instance name (ending in ``-<number>`` or
    ``_<number>``) is never part of a longer number: ``Foo-1`` is in
    ``leg-1/Foo-1`` but not in ``Foo-10``, whether ``Foo-1`` still exists
    or not.  Any other entry is a plain substring (``screw``, ``M2x4``,
    ``/Foo-1``).

    Parameters
    ----------
    entry, name : str
        Compared as given (the caller lower-cases both for a rule in any
        case).

    Returns
    -------
    bool
    """
    entry, name = str(entry), str(name)
    # no instance name begins with "/": "/Foo-1" is the documented way to
    # write part of a path
    if entry.startswith("/") or not _INSTANCE_NUMBER.search(entry):
        return entry in name
    i = name.find(entry)
    while i >= 0:
        end = i + len(entry)
        if end == len(name) or not name[end].isdigit():
            return True
        i = name.find(entry, i + 1)
    return False


def last_segment_names(comp):
    """The names ``comp`` had as a part of its own sub-assembly: the last
    segment of its instance path, and the last ``__`` segment of its link
    name when it sits below the top level.

    A part that the CAD moved into a sub-assembly (``thigh-1`` become
    ``leg-1/thigh-1``) still answers to the name it had before.

    Parameters
    ----------
    comp : Component

    Returns
    -------
    set of str
    """
    name = str(comp.name)
    if "/" not in name:
        return set()
    last = name.rsplit("/", 1)[1]
    out = {last, _safe_name(last)}
    link = str(getattr(comp, "link_name", "") or "")
    if "__" in link:
        out.add(link.rsplit("__", 1)[1])
    return out


def within(name, path):
    """Whether instance path ``name`` is ``path`` or lies below it.

    Parameters
    ----------
    name, path : str
        Full instance paths.

    Returns
    -------
    bool
    """
    return name == path or name.startswith(path + "/")


def below(name, path):
    """Whether instance path ``name`` lies below ``path``.

    Parameters
    ----------
    name, path : str
        Full instance paths.

    Returns
    -------
    bool
    """
    return name.startswith(path + "/")


def shared_instance_depth(name, other):
    """How many enclosing sub-assembly instances two instance paths share.

    Only the instances that contain each component count, never the
    components' own last segments, so two parts of one sub-assembly copy
    share that copy's whole path and parts of two copies share only the
    instances above them.

    Parameters
    ----------
    name, other : str
        Full instance paths, ``/``-separated.

    Returns
    -------
    int
        Number of leading enclosing instances the two paths have in common.
    """
    depth = 0
    for mine, theirs in zip(name.split("/")[:-1], other.split("/")[:-1]):
        if mine != theirs:
            break
        depth += 1
    return depth


def expanded_link_name(instance_link, child_link):
    """The link name a part of an expanded instance is given, before the
    ``_N`` suffix of :func:`unique_link`.

    Parameters
    ----------
    instance_link : str
        The link name of the instance being expanded.
    child_link : str
        The part's own link name within the sub-assembly.

    Returns
    -------
    str
    """
    return _safe_name(f"{instance_link}__{child_link}")


def unique_link(base, used):
    """``base``, else ``base_2``, ``base_3`` ...: the first not in ``used``.

    Parameters
    ----------
    base : str
    used : set of str
        The link names taken; the returned one is added.

    Returns
    -------
    str
    """
    name, i = base, 1
    while name in used:
        i += 1
        name = f"{base}_{i}"
    used.add(name)
    return name


def cad_part_names(graph):
    """Every name a joint config may use for a part of ``graph``: the
    component names at every depth and their URDF link-name forms,
    lower-cased.

    A graph read from a package that saved several configurations
    (:mod:`~.snapshots`) also knows the parts of every one of them: a
    configuration that suppresses a part has no record of it at all, and a
    shared joint config's row for it must read as left out by this
    configuration, not as naming nothing.

    A part inside a sub-assembly is also named as an expanded build names
    it, through every instance it sits in: ``<instance>/<part>`` and the
    link name ``<instance link>__<part link>``.  A joint config written by a
    build that expanded the sub-assembly uses those names, and a build that
    keeps it whole must still know them as parts of the assembly.
    """
    return _graph_part_names(graph) | _saved_names(graph)[0]


def cad_instance_names(graph):
    """Every full name of an instance the CAD has (:func:`instance_names`),
    in ``graph`` or in another saved configuration of its package: held,
    hidden, excluded or suppressed in the configuration being built.

    A reference that is one of them means that instance and no other; only
    a name the CAD has no instance of is looked for as a part moved into a
    sub-assembly (:meth:`NameIndex.moved_parts`).

    Parameters
    ----------
    graph : GraphState

    Returns
    -------
    frozenset of str
        Lower-cased.

    Raises
    ------
    ValueError
        As :func:`cad_part_names`.
    """
    return frozenset(instance_names(graph)) | _saved_names(graph)[1]


def _saved_names(graph):
    """``(part names, instance names)``: :func:`_graph_part_names` and
    :func:`instance_names` of every saved configuration of the package
    ``graph`` was loaded from (empty for a graph not read from a file),
    read once per graph.

    Raises
    ------
    ValueError
        When the package's configurations.yaml or a snapshot's graph.json
        cannot be read.
    """
    path = getattr(graph, "_path", None)
    if not path:
        return frozenset(), frozenset()
    if graph._saved_names is None:
        from . import snapshots
        from .state import GraphState
        parts, instances = set(), set()
        for name, folder in snapshots.saved_graphs(path):
            other = os.path.abspath(folder / snapshots.GRAPH_FILE)
            if other == path:
                saved = graph
            else:
                snapshots.load_graph(folder, name)
                try:
                    saved = GraphState.load(other)
                except (OSError, ValueError) as e:
                    raise ValueError(
                        f"Cannot read graph.json for {name!r}: {e}") from e
            parts |= _graph_part_names(saved)
            instances |= instance_names(saved)
        graph._saved_names = (frozenset(parts), frozenset(instances))
    return graph._saved_names


def _graph_part_names(graph):
    """The names of :func:`cad_part_names` that ``graph`` itself records."""
    names = set()
    subs = getattr(graph, "subassemblies", None) or {}
    for c in graph.components or []:
        names.update((c.name, getattr(c, "link_name", "") or ""))
    for sub in subs.values():
        for c in sub.components or []:
            names.update((c.name, getattr(c, "link_name", "") or ""))
    tree = InstanceTree(graph, descend_unflagged=True)
    for pair in _nested_instance_names(tree):
        names.update(pair)
    names.update(tree.posed_worlds)
    names.update(getattr(graph, "hidden", None) or [])
    out = set()
    for n in names:
        if n:
            out.update((str(n).lower(), _safe_name(n).lower()))
    return out


def _nested_instance_names(tree):
    """``(instance path, link name)`` of every instance below the top level.

    Every path the build could expand, hidden ones too: a row may name a
    part the build keeps as a hidden anchor.  The link form falls back to
    Name2 where a record has no link name.

    Parameters
    ----------
    tree : InstanceTree
        Walked with ``descend_unflagged=True``.

    Returns
    -------
    list of tuple of str
    """
    out = []
    link_of = {}
    for node in tree:
        own = getattr(node.record, "link_name", "") or node.name
        if node.parent is None:
            link_of[node] = own
            continue
        link_of[node] = expanded_link_name(link_of[node.parent], own)
        out.append((node.path, link_of[node]))
    return out


@dataclass(frozen=True)
class InnerPart:
    """An instance below the top level, by the names an expanded build gives
    it."""

    name: str
    link_name: str


def inner_parts(graph):
    """Every instance of ``graph`` below the top level, as
    :meth:`NameIndex.moved_parts` reads a component.

    For a step that has the graph and a URDF but no model: the components
    of ``graph.json`` are the top level only.

    Parameters
    ----------
    graph : GraphState

    Returns
    -------
    list of InnerPart
    """
    return [InnerPart(path, link) for path, link in _nested_instance_names(
        InstanceTree(graph, descend_unflagged=True))]


def instance_names(graph):
    """Every full name of an instance of ``graph``, lower-cased: the
    instance path of each part and sub-assembly instance at every depth, and
    the link name an expanded build gives it.

    Parameters
    ----------
    graph : GraphState
        The extracted graph.

    Returns
    -------
    set of str
        What :class:`ExcludeList` takes as the full name of an instance.
    """
    names = set()
    for c in graph.components or []:
        names.update((c.name, getattr(c, "link_name", "") or ""))
    for pair in _nested_instance_names(
            InstanceTree(graph, descend_unflagged=True)):
        names.update(pair)
    # a hidden instance may have no component record: its link name is made
    # from its path, as the build would
    for path in getattr(graph, "hidden", None) or []:
        link, *below = (_safe_name(s) for s in str(path).split("/"))
        for segment in below:
            link = expanded_link_name(link, segment)
        names.update((path, link))
    return {str(n).lower() for n in names if n}


@dataclass(frozen=True)
class ExcludeList:
    """The ``exclude:`` entries, read by :data:`INSTANCE_OR_SUBSTRING`.

    An entry that is the full name of an instance (one of
    :func:`instance_names`) names that instance and what lies inside it:
    a component whose name is that path or lies below it, or whose link
    name is that link name or an expanded part's link name under it.  The
    editor's Delete writes such names, and ``Foo-1`` must not take
    ``Foo-10`` with it.  Any other entry keeps the documented part-of-a-name
    rule: part, in any case, of the component name or link name
    (:func:`contains_name`), so an entry written as an instance name of a
    part the CAD no longer has still never takes ``Foo-10``.

    Attributes
    ----------
    whole : frozenset of str
        Lower-cased entries that are the full name of an instance.
    partial : tuple of str
        Lower-cased entries matched as part of a name.
    """

    whole: frozenset = frozenset()
    partial: tuple = ()

    @classmethod
    def of(cls, patterns, full_names):
        """Sort ``patterns`` by whether ``full_names`` holds them.

        Parameters
        ----------
        patterns : iterable of str
            The config's ``exclude:`` entries (and ``--exclude``).
        full_names : set of str
            Lower-cased full names of the instances
            (:func:`instance_names`).

        Returns
        -------
        ExcludeList
        """
        low = [str(p).lower() for p in patterns or ()]
        return cls(frozenset(p for p in low if p in full_names),
                   tuple(p for p in low if p not in full_names))

    def __bool__(self):
        return bool(self.whole or self.partial)

    def names(self, name, link_name=""):
        """Whether an entry names the component ``name`` / ``link_name``.

        Parameters
        ----------
        name : str
            The component name (its instance path).
        link_name : str, optional
            Its link name.

        Returns
        -------
        bool
        """
        low = str(name or "").lower()
        link = str(link_name or "").lower()
        for e in self.whole:
            if within(low, e):
                return True
            if link and (link == e or link.startswith(e + "__")):
                return True
        return any(contains_name(e, low) or (link and contains_name(e, link))
                   for e in self.partial)


def names_cad_part(ref, cad_names):
    """Whether config reference ``ref`` names a part in ``cad_names``
    (:data:`RULES` ``cad_part``: a substring of any of them, any case, as
    written or in its link-name form).

    Parameters
    ----------
    ref : str
    cad_names : set of str
        :func:`cad_part_names` of the graph.

    Returns
    -------
    bool
    """
    r = str(ref).lower()
    rs = _safe_name(ref).lower()
    return any(r in n or rs in n for n in cad_names)


def names_instance(ref, full_names):
    """Whether ``ref`` is the full name of an instance in ``full_names``
    (:func:`cad_instance_names`), as written or in its link-name form, in
    any case.

    Parameters
    ----------
    ref : str
    full_names : set of str
        Lower-cased full names.

    Returns
    -------
    bool
    """
    return any(name in full_names
               for name in (str(ref).lower(), _safe_name(ref).lower()))


def names_expanded(ref, keys):
    """Whether ``ref`` is the key of a sub-assembly a build expands: the
    ``__``-joined prefix of its parts' link keys.

    Parameters
    ----------
    ref : str
    keys : iterable of str
        The built links' keys.

    Returns
    -------
    bool
    """
    prefixes = {str(ref) + "__", _safe_name(ref) + "__"}
    return any(key.startswith(p) for key in keys for p in prefixes)


def _split_here(keys, comps, cad_names):
    """``(expanded_here, unbuilt)``: whether a name is a sub-assembly this
    build expands, and whether it is that or a part of the CAD graph."""
    keys = list(keys)
    comps = list(comps)

    def expanded_here(name):
        return names_expanded(name, keys) or any(
            instance_link(c, name) is not None for c in comps
            if getattr(c, "mirrored_from", None) is None)

    def unbuilt(name):
        return expanded_here(name) or (cad_names is not None
                                       and names_cad_part(name, cad_names))

    return expanded_here, unbuilt


def split_copy_sources(ref, keys, comps=(), mirror_specs=None,
                       cad_names=None, joint=False):
    """The names of the normal build whose ``mirror_limbs:`` copy ``ref``
    names, where this build may lack that copy because it splits a link.

    An entry that made its copies here lacks the copy of a link this build
    splits; an entry whose ``root`` names a part of the CAD graph but no
    link here (a sub-assembly this build expands) made no copy at all
    (:func:`~.limb_mirror.mirror_limbs` finds no such link), so every link
    and joint of its limb is missing.

    Parameters
    ----------
    ref : str
    keys, comps, mirror_specs, cad_names
        As :func:`names_split_link`.
    joint : bool, optional
        ``ref`` names a joint (:func:`~.limb_mirror.mirror_joint_source_names`)
        rather than a link.

    Returns
    -------
    list of tuple
        ``(source, made)``: a name ``ref`` is the copy of, and whether its
        entry made copies in this build.
    """
    from .limb_mirror import mirror_joint_source_names, mirror_source_names

    # a root that names no link here but a part of the CAD graph (an
    # SW2URDF link name of a sub-assembly this build expands, or a part it
    # leaves out, whose own settings are left alone as well); a misspelt
    # root names none, and an entry whose root is here was not made for
    # another reason (a bad plane), which the normal build meets too
    keys = list(keys)
    comps = list(comps)
    _expanded, unbuilt = _split_here(keys, comps, cad_names)
    sources = mirror_joint_source_names if joint else mirror_source_names
    specs = mirror_specs if isinstance(mirror_specs, (list, tuple)) else []
    made = {getattr(c, "mirror_spec", None) for c in comps
            if getattr(c, "mirrored_from", None) is not None}
    out = []
    for i, spec in enumerate(specs):
        if not isinstance(spec, dict):
            continue
        root = spec.get("root")
        if i not in made and not (root is not None and str(root) not in keys
                                  and unbuilt(str(root))):
            continue
        out += [(n, i in made) for n in sources(spec, ref)]
    return out


def mirror_copy_source(ref, keys, mirror_specs=None):
    """The link ``ref`` names the ``mirror_limbs:`` copy of, before the
    copies exist, or None.

    The names of the generated links follow from the config alone
    (:func:`~.limb_mirror.mirror_source_names`): a reference that is the
    copy's name of a built link, by an entry whose ``root`` is a built link
    too, names a link ``mirror_limbs:`` will make.  Whether the source is in
    the limb is known only once the tree is: the build's check
    (:func:`~.modelparts.config_tree.check_link_refs`), which runs on the
    built model, still stops on a copy that was not made.

    Parameters
    ----------
    ref : str
    keys : iterable of str
        The built links' keys.
    mirror_specs : list of dict, optional
        The config's ``mirror_limbs:`` entries.

    Returns
    -------
    str or None
    """
    from .limb_mirror import mirror_source_names

    keys = set(keys)
    specs = mirror_specs if isinstance(mirror_specs, (list, tuple)) else []
    for spec in specs:
        if not isinstance(spec, dict) or str(spec.get("root")) not in keys:
            continue
        for source in mirror_source_names(spec, ref):
            if source in keys:
                return source
    return None


def names_split_link(ref, keys, comps=(), mirror_specs=None, cad_names=None):
    """Whether ``ref`` names a link this build does not make whole: a
    sub-assembly it expands, or a ``mirror_limbs:`` copy of such a link or
    of a link of a limb whose root is such a link
    (:func:`split_copy_sources`).

    The one place that decides it for every setting that names a link (a
    port's parent, the per-link sections): such a setting is for a link of
    the build that keeps the sub-assembly whole, and a variant checks it
    against that build.  :func:`names_split_joint` asks the same of a
    joint.

    Parameters
    ----------
    ref : str
    keys : iterable of str
        The built links' keys (:func:`names_expanded`).
    comps : iterable of Component, optional
        The built components; an expanded part records its sub-assembly
        (``Component.instance_links``), a mirrored copy the
        ``mirror_limbs:`` entry that made it (``mirror_spec``).
    mirror_specs : list of dict, optional
        The config's ``mirror_limbs:`` entries.
    cad_names : set of str, optional
        :func:`cad_part_names` of the graph: a copy's source named there is
        a part this build does not make whole either.

    Returns
    -------
    bool
    """
    keys = list(keys)
    comps = list(comps)
    expanded_here, unbuilt = _split_here(keys, comps, cad_names)
    if expanded_here(ref):
        return True
    return any(unbuilt(source) or (not made and source in keys)
               for source, made in split_copy_sources(
                   ref, keys, comps, mirror_specs, cad_names))


def names_unbuilt_link(ref, keys, comps=(), mirror_specs=None,
                       cad_names=None):
    """Whether a setting naming no built link names one this build does
    not make: a part of the CAD graph (excluded, dropped by a variant, or
    suppressed in the saved configuration being built) or a link this build
    splits (:func:`names_split_link`).

    The one place that decides, for every setting that names a link (a
    port's parent, the per-link sections, a ``gazebo_sensors:`` link),
    whether it is skipped rather than refused as naming nothing.

    Parameters
    ----------
    ref : str
    keys : iterable of str
        The built links' keys.
    comps : iterable of Component, optional
    mirror_specs : list of dict, optional
    cad_names : set of str, optional
        :func:`cad_part_names` of the graph; ``None`` knows no part.

    Returns
    -------
    bool
    """
    if cad_names is not None and names_cad_part(ref, cad_names):
        return True
    return names_split_link(ref, keys, comps, mirror_specs, cad_names)


def names_split_joint(ref, names_joint, keys, comps=(), mirror_specs=None,
                      cad_names=None):
    """Whether ``ref`` names a joint of the normal build that this build
    does not make because it splits a link: the ``mirror_limbs:`` copy of a
    joint (``names_joint``) in a limb whose root this build splits
    (:func:`split_copy_sources`).

    The one place that decides it for every setting that names a joint, as
    :func:`names_split_link` does for a link: such a setting is left to the
    variant, which builds from this model.

    Parameters
    ----------
    ref : str
    names_joint : callable
        ``names_joint(name)``: whether ``name`` names a joint of this build
        or of the build that keeps its parts (a ``joints:`` row, a pair of
        CAD parts).  A misspelt copy names none and stays refused.
    keys, comps, mirror_specs, cad_names
        As :func:`names_split_link`.

    Returns
    -------
    bool
    """
    return any(not made and names_joint(source)
               for source, made in split_copy_sources(
                   ref, keys, comps, mirror_specs, cad_names, joint=True))


def instance_link(comp, ref):
    """The link name of the expanded sub-assembly ``ref`` names, kept whole.

    Parameters
    ----------
    comp : Component or None
        The part of that sub-assembly a row end was bound to.
    ref : str
        The row end: the sub-assembly's instance path or its link name.

    Returns
    -------
    str or None
        The link name the instance had before it was expanded
        (``Component.instance_links``); None when ``comp`` is None or sits
        in no expanded instance ``ref`` names.
    """
    if comp is None:
        return None
    raw = str(ref)
    safe = _safe_name(raw)
    # a component read back from graph.json (the ROS export) records none
    links = getattr(comp, "instance_links", None) or {}
    for path, link in links.items():
        if raw in (path, link) or safe == link:
            return link
    return None


class NameIndex:
    """The components of one build, and the names a config may use for them.

    Parameters
    ----------
    comps : list of Component
        The build's components, in build order (the order the first-hit
        rules take them in).
    aliases : dict, optional
        ``{old key: Component}`` (:func:`~.model.legacy_link_aliases`),
        when the caller already has it; read on first use otherwise.
    cad_instances : set of str, optional
        :func:`cad_instance_names` of the graph: a name that is the full
        name of an instance the CAD has, held or not, is no part moved into
        a sub-assembly (:meth:`moved_parts`).  Without it only the
        components' own names are known.

    The lookups answer from tables of the components' names, link names,
    instance paths and instance links, made once on first use, so one
    lookup costs the same however many parts the build has.  The components
    are a tuple: none can be added or taken away under an index, and an
    index is made for one pass over a build, before which its components
    are named (a caller that renames one makes a new index).
    """

    def __init__(self, comps, aliases=None, cad_instances=None):
        self.components = tuple(comps)
        self._aliases = aliases
        self.cad_instances = frozenset(cad_instances or ())
        self._pair_ends = None
        self._tables = None
        self._legacy = None
        self._frame_anchors = None

    def _table(self, name):
        """One of the lookup tables, all made on the first call."""
        if self._tables is None:
            self._tables = _Tables(self.components)
        return getattr(self._tables, name)

    def _in_order(self, positions):
        """The components at ``positions``, in build order."""
        return [self.components[i] for i in sorted(positions)]

    @property
    def aliases(self):
        """dict : ``{old key: Component}`` of the components."""
        if self._aliases is None:
            from .model import legacy_link_aliases

            self._aliases = legacy_link_aliases(self.components)
        return self._aliases

    @property
    def names(self):
        """set of str : The component names."""
        # made as before, in build order: a caller walks this set
        # (limits._attach_limit_joints), and a set made another way may
        # iterate in another order and change what a build writes
        return {c.name for c in self.components}

    def exact(self, ref):
        """The first component whose link name or name is ``ref``.

        Returns
        -------
        Component or None
        """
        if not isinstance(ref, str):
            return None
        return self._table("exact").get(ref)

    def pair_end(self, ref, holder=True):
        """The component name an end of a ``force_fixed:`` pair or an
        ``axis_joints:`` entry names (:data:`PAIR_END`).

        A name or link name, the later component winning where one's link
        name is another's name; else an old ASCII-only key; else, with
        ``holder``, the sub-assembly this build keeps whole that the name
        lies in (a config written against a build that expanded it), as a
        joint row's end finds it.

        Parameters
        ----------
        ref : str
        holder : bool
            Look for a kept-whole sub-assembly holding ``ref``.

        Returns
        -------
        str or None
        """
        from .model import _note_legacy_link

        if self._pair_ends is None:
            self._pair_ends = {}
            for c in self.components:
                self._pair_ends[c.name] = c.name
                self._pair_ends[c.link_name] = c.name
        if ref in self._pair_ends:
            return self._pair_ends[ref]
        if not holder:
            return None
        if ref in self.aliases:
            _note_legacy_link(self.aliases[ref], ref)
            return self.aliases[ref].name
        moved = self.moved_parts(ref)
        if len(moved) == 1:
            return moved[0].name
        return self.collapsed_anchor(ref)

    def moved_parts(self, ref):
        """The components below the top level whose own name in their
        sub-assembly is ``ref`` (:func:`last_segment_names`): the part a
        name written before the CAD moved it into a sub-assembly means.

        Only a name the CAD has no instance of (:attr:`cad_instances`) is
        read so: the full name of an instance the CAD still has -- held,
        hidden, excluded, suppressed in the configuration being built --
        means that instance and no other, even where a sub-assembly holds a
        part of the same short name.

        Returns
        -------
        list of Component
            In build order; more than one when several sub-assemblies hold
            a part of that name; empty for a full name of an instance.
        """
        ref = str(ref)
        if names_instance(ref, self.cad_instances):
            return []
        return [c for c in self.components if ref in last_segment_names(c)]

    def part_candidates(self, ref):
        """Every component a reference to one part may mean, by the rule of
        a ``joints:`` row end (:data:`ROW_END`).  Its first rules -- the
        name itself, an old key, the part moved into a sub-assembly
        (:meth:`moved_parts`) -- are the answer to "which part does this
        name mean" that the rows, the pair ends (:meth:`pair_end`) and the
        per-link sections (:meth:`~.linkref.LinkIndex.match`) share.

        In order, the first rule that finds any: the component whose link
        name or name is ``ref``; the one an old ASCII-only key names; the
        parts whose own name in their sub-assembly is ``ref``
        (:meth:`moved_parts`); the components ``ref`` is part of the link
        name or name of (:func:`contains_name`).

        Returns
        -------
        list of Component
            One component when ``ref`` names one; several, in build order,
            when more fit; empty when none fits.
        """
        from .model import _note_legacy_link

        c = self.exact(ref)
        if c is not None:
            return [c]
        if not isinstance(ref, str):
            return []
        if ref in self.aliases:
            _note_legacy_link(self.aliases[ref], ref)
            return [self.aliases[ref]]
        moved = self.moved_parts(ref)
        if moved:
            return moved
        return [c for c in self.components
                if contains_name(ref, c.link_name)
                or contains_name(ref, c.name)]

    def match_part(self, ref):
        """Resolve a joint row end to a component name: the first of
        :meth:`part_candidates` in build order.

        A row end keeps taking the first where several fit (the row rule
        robots are built with); the per-link sections do not guess
        (:meth:`~.linkref.LinkIndex.match`).

        Returns
        -------
        str or None
        """
        cands = self.part_candidates(ref)
        return cands[0].name if cands else None

    def substring_links(self, ref):
        """The link names of the components whose link name or SolidWorks
        name contains ``ref`` (the old port-parent rule).

        Returns
        -------
        list of str
        """
        return [c.link_name for c in self.components
                if ref in c.link_name or ref in str(c.name)]

    def collapsed_candidates(self, ref):
        """Kept-whole sub-assemblies whose expanded child name is referenced.

        ``joints.yaml`` is intentionally authored against the fully-expanded
        tree.  When a later build keeps a CAD sub-assembly collapsed with
        ``no_expand``, entries such as ``arm-1/plate-1`` or
        ``arm_1__plate_1`` should still point at the preserved ``arm-1``
        component instead of being treated as missing.

        Returns
        -------
        list of str
            Names of the components ``ref`` is a member of.
        """
        from .model import _note_legacy_link, legacy_link_aliases

        raw = str(ref)
        safe = _safe_name(raw)
        by_name = self._table("by_name")
        by_safe_name = self._table("by_safe_name")
        by_link = self._table("by_link")
        hits = set()
        for head in _heads(raw, "/"):
            hits.update(by_name.get(head, ()))
            hits.update(by_safe_name.get(head, ()))
        for text in (raw, safe):
            for head in _heads(text, "__"):
                hits.update(by_link.get(head, ()))
        out = [c.name for c in self._in_order(hits)]
        if not out:
            if self._legacy is None:
                # every component's old key, whatever aliases the caller
                # passed (it may pass none where no row needs them)
                self._legacy = legacy_link_aliases(self.components)
            for old, comp in self._legacy.items():
                if raw.startswith(old + "__"):
                    _note_legacy_link(comp, old)
                    out.append(comp.name)
        return out

    def collapsed_anchor(self, ref):
        """The deepest of :meth:`collapsed_candidates`, or None."""
        cands = self.collapsed_candidates(ref)
        return sorted(cands, key=lambda c: (-len(c), c))[0] if cands else None

    def expanded_members(self, ref):
        """Components inside the expanded sub-assembly ``ref`` names.

        A joints.yaml written by a build that kept a sub-assembly whole
        names it by its link name (``leg_1__foot_1``) or instance path
        (``leg-1/foot-1``).  Once a later build expands that sub-assembly,
        no component carries the name; its parts are named below it
        (``leg_1__foot_1__horn_1``).

        A component is below the instance when its instance path is, when
        the expansion that made it recorded the instance under that path
        or link name (``Component.instance_links``), or when it sits in
        some expanded instance and its link name begins with the
        instance's link name and ``__``.  A top-level component is no
        member of any instance, whatever its link name begins with.

        Returns
        -------
        list of str
            Name2 of every component below ``ref``, in build order; empty
            when a component matches ``ref`` exactly or nothing sits below
            it.
        """
        raw = str(ref)
        if raw in self._table("exact"):
            return []
        safe = _safe_name(raw)
        hits = set(self._table("below").get(raw, ()))
        hits.update(self._table("instance_path").get(raw, ()))
        hits.update(self._table("instance_link").get(raw, ()))
        hits.update(self._table("instance_link").get(safe, ()))
        hits.update(self._table("nested_link_head").get(safe, ()))
        return [c.name for c in self._in_order(hits)]

    def frame_anchors(self):
        """The components holding each expanded sub-assembly, per instance
        (``Component.frame_anchor_of``).

        Returns
        -------
        dict
            Instance path -> list of the Components fixed to its frame, in
            build order.
        """
        if self._frame_anchors is None:
            self._frame_anchors = {}
            for c in self.components:
                for inst in c.frame_anchor_of:
                    self._frame_anchors.setdefault(inst, []).append(c)
        return {inst: list(held)
                for inst, held in self._frame_anchors.items()}

    def expanded_instance(self, ref):
        """The instance path of the expanded sub-assembly ``ref`` names.

        Returns
        -------
        str or None
            The deepest instance every member of :meth:`expanded_members`
            sits in; None when ``ref`` names no expanded sub-assembly.
        """
        members = self.expanded_members(ref)
        if not members:
            return None
        parts = members[0].split("/")
        for k in range(len(parts) - 1, 0, -1):
            prefix = "/".join(parts[:k])
            if all(below(m, prefix) for m in members):
                return prefix
        return None

    def expanded_anchor(self, ref):
        """The part an expanded sub-assembly ``ref`` names is fixed by.

        A build that keeps a sub-assembly whole gives its link the
        sub-assembly's own frame, which is the frame of the child fixed to
        it (Fix, or mated to its origin).  Once the sub-assembly is
        expanded, that child is the part the same reference means.

        Returns
        -------
        Component or None
            The member fixed to the sub-assembly's frame (standard hardware
            last, then by name); None when ``ref`` names no expanded
            sub-assembly or none of its members is fixed to its frame.
        """
        inst = self.expanded_instance(ref)
        if inst is None:
            return None
        member_set = set(self.expanded_members(ref))
        anchors = [c for c in self.frame_anchors().get(inst, ())
                   if c.name in member_set]
        if not anchors:
            return None
        return min(anchors, key=lambda c: (bool(c.is_fastener), c.name))

    def row_end(self, ref):
        """``(Name2 candidates, expanded)`` for one end of a joint row."""
        members = self.expanded_members(ref)
        if members:
            return members, True
        name = self.match_part(ref) or self.collapsed_anchor(ref)
        return ([name] if name else []), False

    def base(self, hint):
        """The component ``base:`` names (:data:`BASE`), or None.

        Parameters
        ----------
        hint : str
            The config's ``base:`` (or ``--base``).

        Returns
        -------
        Component or None
        """
        from .model import _note_legacy_link, legacy_link_aliases

        h = hint.lower()
        # exact match wins (UI sends full link names)
        found = self._table("exact_nocase").get(h)
        if found is not None:
            return found
        # an old ASCII-only key of a non-ASCII part, before any substring match
        if self._legacy is None:
            self._legacy = legacy_link_aliases(self.components)
        aliases = self._legacy
        if hint in aliases:
            _note_legacy_link(aliases[hint], hint)
            return aliases[hint]
        # a sub-assembly the normal build keeps whole, expanded here (a build
        # variant's source model): root at the part it is fixed by, so the
        # root frame is the normal build's -- not its first part by name
        anchor = self.expanded_anchor(hint)
        if anchor is not None:
            return anchor
        for c in self.components:
            if h in c.name.lower() or h in c.link_name.lower():
                return c
        collapsed = self.collapsed_anchor(hint)
        if collapsed:
            return self.components[self._table("by_name")[collapsed][0]]
        return None

    def base_frame(self, hint):
        """The component ``base:`` ``hint`` names, with the CAD world frame
        a build rooted at it has before ``up_axis`` and the ``root_*`` keys
        turn it.

        That is the component's own frame, except for a sub-assembly the
        normal build keeps whole and this build expands: :meth:`base` roots
        at the part it is fixed by (:meth:`expanded_anchor`), and the normal
        build's root frame is the sub-assembly's own, which that part need
        not sit at.

        Parameters
        ----------
        hint : str
            The config's ``base:`` (or ``--base``).

        Returns
        -------
        tuple of (Component, numpy.ndarray) or None
            None when ``hint`` names no component.
        """
        comp = self.base(hint)
        if comp is None:
            return None
        inst = self.expanded_instance(hint)
        if (inst is not None and comp is self.expanded_anchor(hint)
                and inst in comp.frame_anchor_worlds):
            return comp, np.asarray(comp.frame_anchor_worlds[inst], float)
        return comp, np.asarray(comp.world, float)

    def holder(self, path, top=None):
        """The component a part at instance path ``path`` lands on.

        Parameters
        ----------
        path : str or None
            A full instance path (a mate side's owner).
        top : str, optional
            The component name the path was first given as; it wins while
            the build still has it.

        Returns
        -------
        str or None
            ``top`` while it is a component; else ``path`` itself or the
            deepest component it lies below; None when there is none.
        """
        names = self._table("by_name")
        if top is not None and top in names:
            return top
        if not path:
            return None
        # ``path`` itself, else the longest of its heads that is a component
        for n in [path, *reversed(list(_heads(path, "/")))]:
            if n in names:
                return n
        return None


def _heads(text, sep):
    """Every ``text[:i]`` where ``sep`` begins at ``i``, shortest first.

    Parameters
    ----------
    text, sep : str

    Returns
    -------
    iterator of str
        A name lies below a head by :func:`below` (``sep`` ``"/"``), or a
        link name begins with a head and ``"__"`` (``sep`` ``"__"``).
    """
    i = text.find(sep)
    while i >= 0:
        yield text[:i]
        i = text.find(sep, i + 1)


class _Tables:
    """The lookup tables of :class:`NameIndex`, made once from its
    components.

    Each maps a name to the positions of the components (in build order)
    that the plain search over all components would find for it.

    Attributes
    ----------
    exact : dict
        Name or link name -> the first component with it.
    exact_nocase : dict
        The same, lower-cased.
    by_name, by_safe_name, by_link : dict
        Component name, its :func:`~.model.safe_name` form, link name ->
        positions.
    below : dict
        Instance path -> positions of the components whose name lies below
        it (:func:`below`).
    instance_path, instance_link : dict
        A path or a link name of ``Component.instance_links`` -> positions.
    nested_link_head : dict
        ``head`` -> positions of the components below the top level whose
        link name begins with ``head + "__"``.
    """

    def __init__(self, comps):
        self.exact, self.exact_nocase = {}, {}
        self.by_name, self.by_safe_name, self.by_link = {}, {}, {}
        self.below, self.nested_link_head = {}, {}
        self.instance_path, self.instance_link = {}, {}
        for i, c in enumerate(comps):
            self.exact.setdefault(c.link_name, c)
            self.exact.setdefault(c.name, c)
            self.exact_nocase.setdefault(c.name.lower(), c)
            self.exact_nocase.setdefault(c.link_name.lower(), c)
            self.by_name.setdefault(c.name, []).append(i)
            self.by_safe_name.setdefault(_safe_name(c.name), []).append(i)
            self.by_link.setdefault(c.link_name, []).append(i)
            for head in set(_heads(c.name, "/")):
                self.below.setdefault(head, []).append(i)
            if "/" in c.name:
                for head in set(_heads(c.link_name, "__")):
                    self.nested_link_head.setdefault(head, []).append(i)
            # a graph's ComponentState (a base looked up before any build)
            # sits in no expanded instance
            links = getattr(c, "instance_links", None) or {}
            for path, link in links.items():
                self.instance_path.setdefault(path, []).append(i)
                self.instance_link.setdefault(link, []).append(i)
