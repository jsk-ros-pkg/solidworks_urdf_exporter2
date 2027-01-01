"""Write joints.yaml, rebuild, and put it back when the build refuses it."""
import logging
import os
import re

import yaml

from sw2robot._cached_file import replace_text
from sw2robot.exporter import sectioncfg
from sw2robot.exporter.jointcfg import (
    ConfigError,
)
from sw2robot.exporter.package_file import PackageFileError

logger = logging.getLogger(__name__)

# undo/redo: every persistent edit is a joints.yaml rewrite, so the history
# of a package is its edits, each as the text before and the text after it
# (:class:`_Step`).  A step makes the one edit's change (after -> before for
# undo, before -> after for redo) in the file as it is now, so a change made
# to the file outside the editor stays (:func:`step_history`)
_history = {}     # pkg_dir -> {"undo": [_Step], "redo": [_Step]}


class _Step(tuple):
    """One edit of the history: the pair ``(label, before)``, with the text
    the edit left as ``after``.

    It unpacks and reads as the pair the routes list (``label, _ =
    step``); two steps are equal when their label and both texts are.
    """

    def __new__(cls, label, before, after):
        step = super().__new__(cls, (label, before))
        step.after = after
        return step

    @property
    def label(self):
        return self[0]

    @property
    def before(self):
        return self[1]

    def __eq__(self, other):
        if isinstance(other, _Step):
            return tuple.__eq__(self, other) and self.after == other.after
        return tuple.__eq__(self, other)

    def __ne__(self, other):
        return not self == other

    __hash__ = tuple.__hash__


def _hist(pkg_dir):
    return _history.setdefault(pkg_dir, {"undo": [], "redo": []})


def _hist_copy(pkg_dir):
    """A copy of the history of ``pkg_dir``, for :func:`_hist_put`."""
    h = _hist(pkg_dir)
    return {"undo": list(h["undo"]), "redo": list(h["redo"])}


def _hist_put(pkg_dir, history):
    """Put back a history :func:`_hist_copy` took."""
    h = _hist(pkg_dir)
    h["undo"][:] = history["undo"]
    h["redo"][:] = history["redo"]


class JointsYamlNotWritten(OSError):
    """joints.yaml could not be written; file and history are unchanged."""

    def __init__(self, yml, error):
        super().__init__(
            f"{os.path.basename(yml)} could not be written ({error!r}); it "
            f"and the undo history are as they were")
        self.yml, self.error = yml, error


class RestoreFailed(Exception):
    """A rebuild failed and joints.yaml could not be put back either.

    joints.yaml and the undo/redo history are left as the step or edit
    made them (they agree: the history holds the step that wrote the file),
    while the served robot is whatever the failed rebuild left.
    """

    def __init__(self, yml, build_error, write_error):
        super().__init__(
            f"the rebuild failed ({build_error!r}) and "
            f"{os.path.basename(yml)} could not be put back "
            f"({write_error!r}): the file and the undo history keep the "
            f"change, the robot shown may not be its build")
        self.yml = yml
        self.build_error, self.write_error = build_error, write_error


def _save(pkg_dir, yml, text, history):
    """The one way the editor writes joints.yaml and moves its history:
    write ``text``, then make ``history`` the history of ``pkg_dir``.  When
    the write fails nothing has changed (:class:`JointsYamlNotWritten`), so
    file and history move together or not at all."""
    try:
        replace_text(yml, text)
    except OSError as e:
        raise JointsYamlNotWritten(yml, e) from e
    _hist_put(pkg_dir, history)


class HistoryConflict(Exception):
    """An undo or redo that cannot take back only its own edit, because
    joints.yaml was changed outside the editor where that edit changed it.

    File and history are left as they are (``do_POST`` answers HTTP 409).
    """

    def __init__(self, src, label, yml):
        super().__init__(
            f"{src} of {label!r} not done: {os.path.basename(yml)} was "
            f"changed outside the editor where that edit changed it")
        self.src, self.label, self.yml = src, label, yml


def _take_back(source, target, current):
    """``current`` with the change from ``source`` to ``target`` made in it.

    ``source`` and ``target`` are the two texts of one edit (in the order
    the step goes), ``current`` the file now: ``source`` with whatever
    else was changed since.  The step's lines are changed where no other
    change touches them or their neighbours; otherwise there is doubt and
    None is returned.
    """
    import difflib
    if current == source:
        return target
    base = source.splitlines(keepends=True)
    to = target.splitlines(keepends=True)
    now = current.splitlines(keepends=True)

    def hunks(new):
        ops = difflib.SequenceMatcher(None, base, new, autojunk=False)
        return [(i1, i2, new[j1:j2]) for tag, i1, i2, j1, j2
                in ops.get_opcodes() if tag != "equal"]
    step, since = hunks(to), hunks(now)
    for a1, a2, _ in step:
        for b1, b2, _ in since:
            if a1 <= b2 and b1 <= a2:
                return None
    out, pos = [], 0
    for i1, i2, lines in sorted(step + since, key=lambda x: x[0]):
        out += base[pos:i1] + lines
        pos = i2
    return "".join(out + base[pos:])


def _snapshot(pkg_dir, label, before, after):
    """The history of ``pkg_dir`` with the edit ``label`` from ``before`` to
    ``after`` noted in it (the redo stack cleared), for :func:`_save`."""
    h = _hist_copy(pkg_dir)
    h["undo"].append(_Step(label, before, after))
    del h["undo"][:-50]
    h["redo"].clear()
    return h


class JointsYamlRefused(Exception):
    """An editor write that would have left joints.yaml broken.

    ``do_POST`` answers it with HTTP 409 and the problems; the file is left
    as it was.

    Parameters
    ----------
    problems : list of str
        The problems the write would have introduced.
    """

    def __init__(self, problems):
        super().__init__("; ".join(problems))
        self.problems = list(problems)


def _urdf_joint_names(path):
    """Joint names of the URDF at ``path``; empty when it cannot be read."""
    try:
        with open(path, encoding="utf-8") as f:
            txt = f.read()
    except OSError:
        return set()
    return set(re.findall(r'<joint\b[^>]*?\bname="([^"]*)"', txt))


def _check_room(pkg_dir):
    """Raise :class:`~sw2robot.exporter.write_failure.OutputFolderTooLong`
    unless the package folder is short enough for what a save and its
    rebuild write (:func:`~sw2robot.exporter.output_room.check_run_fits`,
    the rule the build asks too); before the save writes anything."""
    from sw2robot.exporter.output_room import check_run_fits
    from sw2robot.exporter.state import GraphState

    path = os.path.join(pkg_dir or "", "graph.json")
    if not pkg_dir or not os.path.isfile(path):
        return
    check_run_fits(pkg_dir, GraphState.load(path).robot_name, "save")


def _commit_yaml(pkg_dir, yml, new_text, label, urdf_rel=None):
    """Write ``new_text`` to joints.yaml unless it adds a problem.

    The text must load without a duplicate key and pass
    :func:`sw2robot.exporter.jointcfg.validate`.  Only problems the current
    file does not already have count, so a legacy file with one stays
    editable; an edit that introduces one is refused before anything is
    written.  Otherwise ``new_text`` is written and the edit (the current
    text and ``new_text``) goes onto the undo stack (:func:`_snapshot`).

    Parameters
    ----------
    pkg_dir : str
        The package directory (keys the undo history).
    yml : str
        Path of the joints.yaml.
    new_text : str
        The edited joints.yaml text.
    label : str
        Undo-history label of the edit.
    urdf_rel : str, optional
        The served URDF, relative to ``pkg_dir``.  Its joint names count as
        valid ``mimic`` masters (joints a mirrored limb or an expanded
        sub-assembly adds have no row of their own).

    Raises
    ------
    JointsYamlRefused
        ``new_text`` has a problem the current file does not.
    OutputFolderTooLong
        The package folder is too long for the files the rebuild writes.
    """
    _check_yaml(pkg_dir, yml, new_text, urdf_rel)
    _check_room(pkg_dir)
    with open(yml, encoding="utf-8") as f:
        old_text = f.read()
    _save(pkg_dir, yml, new_text, _snapshot(pkg_dir, label, old_text,
                                            new_text))


def _rebuild(pkg_dir, yml):
    """Build the package with its joints.yaml (the editor's rebuild)."""
    from sw2robot.exporter.export import build
    build(pkg_dir, config_path=yml, check_geometry=False)


def _restore_yaml(pkg_dir, yml, text, history, build=None):
    """Put back joints.yaml ``text`` and the undo/redo ``history`` an edit
    found, then rebuild so the served URDF is that file's again.

    Parameters
    ----------
    pkg_dir : str
    yml : str
    text : str
        The joints.yaml text before the edit.
    history : dict
        The history :func:`_hist_copy` took before the edit.
    build : callable, optional
        The rebuild the edit used (see :func:`_commit_and_build`), so the
        built files come back as that build makes them.

    Returns
    -------
    bool
        Whether the restored joints.yaml built.

    Raises
    ------
    JointsYamlNotWritten
        ``text`` could not be written: joints.yaml and the history are left
        as they are (the callers raise :class:`RestoreFailed`).
    """
    _save(pkg_dir, yml, text, history)
    try:
        if build is None:
            _rebuild(pkg_dir, yml)
        else:
            build()
    except Exception as e:
        logger.error(f"[sw2robot.web] the restored joints.yaml did not build "
              f"either: {e!r}")
        return False
    return True


def _rebuilt_joints(pkg_dir, urdf_rel):
    """The served URDF's joints, by name and by child link.

    The edit handlers judge what they report as applied from this: the URDF
    the build made of the saved joints.yaml, never a value they wrote into
    the URDF themselves.

    Returns
    -------
    (dict, dict)
        ``{joint name: <joint> element}`` and ``{child link: <joint>
        element}``; both empty when the URDF cannot be read.
    """
    import xml.etree.ElementTree as ET

    try:
        root = ET.parse(os.path.join(pkg_dir, urdf_rel)).getroot()
    except (OSError, ET.ParseError):
        return {}, {}
    return _joints_of(root)


def _joint_frames_reply(by_name):
    """What a joint-type edit answers about the served URDF's joints.

    A fixed <-> movable flip can move the child's frame (the build aligns a
    moving joint's frame with its axis), and with it the origins of the
    joints below, and it gives a joint the range and physics the file
    holds for it.  The editor applies the flip in its live model and takes
    both from here, so it never works out for itself what the build made.

    Parameters
    ----------
    by_name : dict
        ``{joint name: <joint> element}`` of the served URDF.

    Returns
    -------
    dict
        ``origins``: joint name -> ``{xyz, rpy, axis}``; ``joints``: joint
        name -> the ``<joint>`` element as URDF text.
    """
    import xml.etree.ElementTree as ET

    origins, joints = {}, {}
    for jn, j in by_name.items():
        o, ax = j.find("origin"), j.find("axis")
        origins[jn] = {
            "xyz": "0 0 0" if o is None else o.get("xyz", "0 0 0"),
            "rpy": "0 0 0" if o is None else o.get("rpy", "0 0 0"),
            "axis": None if ax is None else ax.get("xyz")}
        joints[jn] = ET.tostring(j, encoding="unicode").strip()
    return {"origins": origins, "joints": joints}


def _joints_of(root):
    """``({joint name: <joint>}, {child link: <joint>})`` of a parsed URDF
    root (see :func:`_rebuilt_joints`)."""
    by_name, by_child = {}, {}
    for j in root.findall("joint"):
        by_name[j.get("name")] = j
        ch = j.find("child")
        if ch is not None:
            by_child[ch.get("link")] = j
    return by_name, by_child


def _commit_and_build(pkg_dir, yml, new_text, label, urdf_rel=None,
                      build=None):
    """:func:`_commit_yaml` ``new_text``, then rebuild; when the rebuild
    fails, restore the previous joints.yaml and undo/redo history.

    joints.yaml therefore always holds a config that builds (or the one it
    held before the edit): an edit the build refuses is not kept.

    Parameters
    ----------
    pkg_dir, yml, new_text, label, urdf_rel
        As for :func:`_commit_yaml`.
    build : callable, optional
        The rebuild, called with no argument; the package's plain rebuild
        by default.

    Returns
    -------
    Exception or None
        The rebuild's error, None when it built.

    Raises
    ------
    JointsYamlRefused
        As :func:`_commit_yaml`; or the build refused the edited config
        (a ``ConfigError``: a setting it cannot apply as written, such as
        excluding the part ``base:`` names) while the file before the edit
        built.  Then the edit is at fault, not the server, so it is
        answered as a refusal (HTTP 409) with the build's reason.  A
        ConfigError the file already had is returned like any other build
        error.  joints.yaml is left as it was either way.
    """
    with open(yml, encoding="utf-8") as f:
        old_text = f.read()
    history = _hist_copy(pkg_dir)
    _commit_yaml(pkg_dir, yml, new_text, label, urdf_rel)
    try:
        if build is None:
            _rebuild(pkg_dir, yml)
        else:
            build()
    except Exception as e:
        if _put_back(pkg_dir, yml, old_text, history, build, e) \
                and isinstance(e, ConfigError):
            raise JointsYamlRefused([str(e)]) from e
        return e
    return None


def _put_back(pkg_dir, yml, text, history, build, error):
    """:func:`_restore_yaml` after the rebuild failed with ``error``.

    Raises
    ------
    RestoreFailed
        joints.yaml could not be written back.
    """
    try:
        return _restore_yaml(pkg_dir, yml, text, history, build)
    except JointsYamlNotWritten as w:
        raise RestoreFailed(yml, error, w.error) from w


def _check_yaml(pkg_dir, yml, new_text, urdf_rel=None):
    """Refuse ``new_text`` if it adds a problem to joints.yaml; write nothing.

    The check :func:`_commit_yaml` makes, for a handler that must know the
    edit will be kept before it changes anything else.

    Parameters
    ----------
    pkg_dir : str
        The package directory.
    yml : str
        Path of the joints.yaml.
    new_text : str
        The edited joints.yaml text.
    urdf_rel : str, optional
        The served URDF, relative to ``pkg_dir`` (see :func:`_commit_yaml`).

    Raises
    ------
    JointsYamlRefused
        ``new_text`` has a problem the current file does not.
    """
    from collections import Counter

    from sw2robot.exporter import jointcfg as _jointcfg

    known = (_urdf_joint_names(os.path.join(pkg_dir, urdf_rel))
             if urdf_rel else set())
    try:
        with open(yml, encoding="utf-8") as f:
            old_text = f.read()
    except OSError:
        old_text = None
    old = Counter(ident for ident, _ in (
        _jointcfg.text_problems(old_text, known)
        if old_text is not None else ()))
    added = []
    for ident, message in _jointcfg.text_problems(new_text, known):
        if old[ident] > 0:
            old[ident] -= 1
        else:
            added.append(message)
    if added:
        raise JointsYamlRefused(added)


# --- the one entry of every edit of a CAD package -----------------------------
#
# A handler says what its edit asks of the served robot (one :class:`Want`
# per item) and how joints.yaml changes (the new text); :func:`edit_package`
# saves, rebuilds, compares the robot before and after and keeps the edit only
# when what was asked is there and nothing else changed than the kind of edit
# may change (:data:`EDIT_KINDS`).  Otherwise joints.yaml, the built files and
# the undo history are put back as they were.
#
# Save, build and restore (rather than build into a copy first): the build
# reads the package's own joints.yaml and writes its URDF in place, so the
# normal case costs the one build it costs today, and only a refused edit
# pays a second build, the one that brings back the files of before.


class EditRefused(JointsYamlRefused):
    """An edit whose rebuilt robot is not what it asked; nothing was kept.

    Parameters
    ----------
    reason : str
        Why the edit was not kept.
    applied, missed : list
        The items of the edit whose wish the rebuilt robot had / had not.
    reasons : dict
        ``{item: reason}`` of the items not kept.
    """

    def __init__(self, reason, applied=(), missed=(), reasons=None):
        super().__init__([reason])
        self.reason = reason
        self.applied = list(applied)
        self.missed = list(missed)
        self.reasons = dict(reasons or {})


def _number(text):
    """``text`` as a tuple of floats when it is a list of numbers (an
    ``xyz``, a ``value``), else None."""
    try:
        return tuple(float(t) for t in text.split())
    except (AttributeError, ValueError):
        return None


#: How far a number of the URDF may move between two builds and still be
#: the same: the build writes computed values with 6 significant digits
#: (inertials) and frames with 10, so a rebuild of the same file may differ
#: in the last digit of either, never by more.
REL_TOL, ABS_TOL = 1e-5, 1e-8


def _shape(el):
    """An element as :func:`_same` compares it: tag, attributes (numbers as
    floats), text and children, in order."""
    attrs = tuple(sorted(
        (k, _number(v) if _number(v) is not None else v)
        for k, v in el.attrib.items()))
    return (el.tag, attrs, (el.text or "").strip(),
            tuple(_shape(c) for c in el))


def _close(a, b):
    """Whether the numbers ``a`` and ``b`` are one up to :data:`REL_TOL` /
    :data:`ABS_TOL`."""
    import math

    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def _same(a, b):
    """Whether two :func:`_shape` values are one: names and structure
    exactly, numbers up to :func:`_close`."""
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return _close(a, b)
    return a == b


def package_instance_names(pkg_dir):
    """The full instance names of the graph of ``pkg_dir``
    (:func:`~sw2robot.exporter.name_index.instance_names`), which tell an
    ``exclude:`` entry that names a part whole from one matched as part of a
    name; empty without a graph.json."""
    from sw2robot.exporter.name_index import instance_names
    from sw2robot.exporter.state import GraphState

    path = os.path.join(pkg_dir or "", "graph.json")
    if not pkg_dir or not os.path.isfile(path):
        return set()
    return instance_names(GraphState.load(path))


class Robot:
    """The served robot as an edit compares it: joints, links and root.

    Parameters
    ----------
    root : xml.etree.ElementTree.Element or None
        The parsed URDF; None stands for a robot that cannot be read.
    """

    def __init__(self, root):
        self.by_name, self.by_child = ({}, {}) if root is None \
            else _joints_of(root)
        self.links = {} if root is None else {
            lk.get("name"): lk for lk in root.findall("link")}
        children = set(self.by_child)
        roots = [n for n in self.links if n not in children]
        self.root = roots[0] if len(roots) == 1 else None
        self.mirror_of = {}      # generated link -> its mirror_limbs source
        self.index = None        # LinkIndex of the URDF (Robot.served)
        self.keyed = set()       # links the build stamped with a key
        self.stamps = {}         # link -> its stamp fields (link_stamps)
        self._table = {}         # the served URDF's link table (table)
        self._table_error = None  # why it cannot be made (table)
        self._frames = {}        # CAD frame link -> its cad_frame (table)
        self.pkg_dir = None      # the package (Robot.served)
        self._full_names = None  # instance_names of its graph, read once
        self.text = None         # the joints.yaml text of this robot
        self.mass_only = set()   # links the build made mass-only
        self.keys = {("root",): self.root}
        for n, j in self.by_name.items():
            self.keys[("joint", n)] = _shape(j)
        for n, lk in self.links.items():
            self.keys[("link", n)] = _shape(lk)

    @classmethod
    def served(cls, pkg_dir, urdf_rel):
        """The robot of the URDF ``urdf_rel`` in ``pkg_dir``."""
        import xml.etree.ElementTree as ET

        import yaml

        from sw2robot.exporter.link_table import package_table
        from sw2robot.exporter.names import (
            link_stamps,
            served_link_index,
            stamped_link_keys,
        )

        from .package import _joints_yaml_path

        path = os.path.join(pkg_dir, urdf_rel)
        try:
            robot = cls(ET.parse(path).getroot())
        except (OSError, ET.ParseError, TypeError):
            return cls(None)
        from sw2robot.exporter.ros_export import _read_mass_only

        stamped = stamped_link_keys(path)
        robot.keyed = set(stamped)
        robot.stamps = link_stamps(path)
        robot.mass_only = _read_mass_only(pkg_dir)
        robot.index = served_link_index(pkg_dir, path)
        robot.pkg_dir = pkg_dir
        try:
            table = package_table(pkg_dir, path) or {}
        except (OSError, ValueError, yaml.YAMLError) as e:
            # a joints.yaml the build refuses must stay editable: the robot
            # is read without its table, and a check that needs the table
            # raises why it is missing (Robot.table) instead of judging an
            # edit without it
            robot._table_error = e if isinstance(e, PackageFileError) \
                else PackageFileError(_joints_yaml_path(pkg_dir, urdf_rel),
                                      f"the link table of {urdf_rel} cannot "
                                      f"be made from it: {e}")
            return robot._with_mirrors(pkg_dir, urdf_rel, stamped)
        robot._table = {"links": {
            n: e for n, e in (table.get("links") or {}).items()
            if n in robot.links}, "excluded": table.get("excluded") or {}}
        robot._frames = {n: tuple(f) for n, f in
                         (table.get("frames") or {}).items()
                         if n in robot.links and n in robot.by_child}
        return robot._with_mirrors(pkg_dir, urdf_rel, stamped)

    def _with_mirrors(self, pkg_dir, urdf_rel, stamped):
        """``self`` with :attr:`mirror_of` read from the package."""
        from .package import _link_mirror_sources

        # mirrored_from names the source by its key; the robot by URDF name
        by_key = {k: n for n, k in stamped.items()}
        self.mirror_of = {
            copy: src if src in self.links else by_key.get(src, src)
            for copy, src in _link_mirror_sources(pkg_dir, urdf_rel).items()}
        return self

    @property
    def table(self):
        """The served URDF's link table (empty for a robot without a
        package).

        Raises
        ------
        PackageFileError
            The package has a table but it cannot be made (a joints.yaml
            the build refuses): a check that needs it refuses the edit
            with this reason rather than judge it without the table.
        """
        if self._table_error is not None:
            raise self._table_error
        return self._table

    @property
    def frames(self):
        """CAD frame link -> its cad_frame, from :attr:`table` (which
        raises when it cannot be made)."""
        if self._table_error is not None:
            raise self._table_error
        return self._frames

    @table.setter
    def table(self, value):
        self._table, self._table_error = value, None

    @frames.setter
    def frames(self, value):
        self._frames = value

    def link_of(self, ref):
        """The URDF link a joints.yaml reference ``ref`` (a key, a
        SolidWorks or URDF name) reaches in this robot, as the build
        resolves it (:meth:`~sw2robot.exporter.linkref.LinkIndex.match`);
        None when it reaches none (an excluded part, an unknown name)."""
        if self.index is None:
            return ref if ref in self.links else None
        key = self.index.match(ref).key
        entry = self.index.entries.get(key) if key else None
        name = entry.output if entry is not None else None
        return name if name in self.links else None

    def links_of_part(self, ref):
        """Every URDF link that holds a part the ``exclude:`` entry ``ref``
        takes away, as the link table says
        (:func:`~sw2robot.exporter.link_table.excluded_parts`): a
        sub-assembly the build expands is held by several links, and an
        SW2URDF add-in link holds several parts under a key of its own.
        Without a table, the link :meth:`link_of` reaches."""
        from sw2robot.exporter.link_table import excluded_parts

        if not self.table.get("links"):
            n = self.link_of(ref)
            return set() if n is None else {n}
        return set(excluded_parts(self.table, ref, self.full_names()))

    def excludes(self, ref):
        """Whether the build of this robot took out a part that the
        ``exclude:`` entry ``ref`` names and no other entry of
        :attr:`cfg` does, as the link table records it
        (:func:`~sw2robot.exporter.link_table.excluded_by`); without a
        table, whether ``ref`` reaches no link (:meth:`link_of`)."""
        from sw2robot.exporter.link_table import excluded_by

        if not self.table.get("links"):
            return self.link_of(ref) is None
        others = [e for e in sectioncfg.exclude_names(self.cfg)
                  if e != str(ref)]
        return bool(excluded_by(self.table, ref, self.full_names(), others))

    def holders(self, parts):
        """The URDF links whose link table entry lists one of ``parts``."""
        return {n for n, e in self.table.get("links", {}).items()
                if parts.intersection(map(str, e.get("components") or ()))}

    def parts_of(self, link):
        """The parts the link table lists for ``link``."""
        e = self.table.get("links", {}).get(link) or {}
        return {str(p) for p in e.get("components") or ()}

    def full_names(self):
        """The full instance names of the package's graph
        (:func:`~sw2robot.exporter.name_index.instance_names`): what an
        ``exclude:`` entry names whole."""
        if self._full_names is None:
            self._full_names = package_instance_names(self.pkg_dir)
        return self._full_names

    @property
    def cfg(self):
        """The joint config of :attr:`text` (``{}`` when unknown)."""
        from .yamldoc import _yaml_config

        return (_yaml_config(self.text) or {}) if self.text else {}

    @property
    def base(self):
        """The link the robot's model hangs from: the URDF's root, or under
        a ``world_link:`` root (:func:`~sw2robot.exporter.export.
        world_link_root_name` of :attr:`cfg`) the link fixed to it.  None
        when unknown.  A root edit, a frame move and a rename of the base
        all mean this link, never the world link above it."""
        from sw2robot.exporter.export import world_link_root_name

        world = world_link_root_name(self.cfg)
        if world is None or self.root != world:
            return self.root
        hangs = [j.find("child").get("link") for j in self.by_name.values()
                 if j.find("parent") is not None
                 and j.find("parent").get("link") == world
                 and j.find("child") is not None]
        return hangs[0] if len(hangs) == 1 else None

    def setting(self, section):
        """``{URDF link: value}`` of the per-link ``section`` of
        :attr:`cfg`, resolved as the build resolves it."""
        raw = self.cfg.get(section)
        if self.index is None or raw is None:
            return {}
        if isinstance(raw, dict):
            by_key = self.index.resolve_map(raw, section, report=None)
        else:
            by_key = dict.fromkeys(
                self.index.resolve_keys(raw, section, report=None), True)
        outputs = {k: n for n, k in self.index.outputs().items()}
        return {outputs[k]: v for k, v in by_key.items() if k in outputs}

    def ports(self):
        """The links the build adds without a part: unstamped, bare leaves
        on a fixed joint (``ports:``)."""
        parents = {j.find("parent").get("link")
                   for j in self.by_name.values()
                   if j.find("parent") is not None}
        return {n for n, lk in self.links.items()
                if n not in self.keyed and n not in parents
                and n not in self.mirror_of and len(lk) == 0
                and n in self.by_child
                and self.by_child[n].get("type") == "fixed"}

    def frames_on(self, links):
        """The frame links the build adds for CAD coordinate systems
        (:attr:`frames`) on one of ``links``, with their joints."""
        out = set()
        for n in self.frames:
            j = self.by_child[n]
            if j.find("parent") is not None \
                    and j.find("parent").get("link") in links:
                out |= {("link", n), ("joint", j.get("name"))}
        return out

    def frame_places(self):
        """``{cad_frame: (frame link, parent link, origin shape)}`` of the
        frames the build made once each."""
        seen = {}
        for n, f in self.frames.items():
            j = self.by_child[n]
            p, o = j.find("parent"), j.find("origin")
            seen.setdefault(f, []).append((
                n, None if p is None else p.get("link"),
                None if o is None else _shape(o)))
        return {f: v[0] for f, v in seen.items() if len(v) == 1}

    def joint_type(self, child):
        """The type of the joint ``child`` hangs on, as the editor shows it:
        ``mass_only`` for a fixed joint whose child the build made
        mass-only (:attr:`mass_only`), else the URDF type; None when
        ``child`` hangs on no joint."""
        j = self.by_child.get(child)
        if j is None:
            return None
        t = j.get("type")
        return "mass_only" if t == "fixed" and child in self.mass_only \
            else t

    def changed(self, other):
        """The keys whose value differs between ``self`` and ``other``:
        names and structure exactly, numbers up to :func:`_close`."""
        return {k for k in set(self.keys) | set(other.keys)
                if not _same(self.keys.get(k), other.keys.get(k))}

    def below(self, link):
        """``link`` and every link under it, with the joints between."""
        keys, todo, seen = set(), [link], set()
        kids = {}
        for j in self.by_name.values():
            p = j.find("parent")
            if p is not None:
                kids.setdefault(p.get("link"), []).append(j)
        while todo:
            lk = todo.pop()
            if lk is None or lk in seen:
                continue
            seen.add(lk)
            keys.add(("link", lk))
            for j in kids.get(lk, ()):
                keys.add(("joint", j.get("name")))
                todo.append(j.find("child").get("link"))
        return keys


class Want:
    """What one item of an edit asks of the rebuilt robot.

    Parameters
    ----------
    item
        The item as the handler answers it (a joint's child, a link name).
    owns : callable
        ``owns(before, after) -> set`` of the robot keys (:class:`Robot`)
        the item may change.
    check : callable, optional
        ``check(before, after) -> bool``: whether the rebuilt robot has what
        the item asked; None for an item whose result is only that nothing
        else moved.
    reason : str, optional
        Why the item was not applied when ``check`` is False.
    """

    def __init__(self, item, owns, check=None, reason=None):
        self.item, self.owns, self.check = item, owns, check
        self.reason = reason or "the rebuilt robot does not have it"


def want_joint(item, child, check, display=None):
    """The joint whose child is ``child`` gets what ``check(joint)`` asks.

    ``display(child)``, when given, is the served name of a ``child`` the
    request gave by its joints.yaml reference
    (:meth:`~sw2robot.exporter.names.PackageNames.link_display`).
    """
    def link(r):
        return child if child in r.by_child or display is None \
            else display(child)

    def owns(before, after):
        return {("joint", r.by_child[link(r)].get("name"))
                for r in (before, after) if link(r) in r.by_child}
    return Want(item, owns,
                lambda before, after: check(after.by_child.get(link(after))))


def want_joint_named(item, name, check):
    """The joint named ``name`` gets what ``check(joint)`` asks."""
    return Want(item, lambda b, a: {("joint", name)},
                lambda before, after: check(after.by_name.get(name)))


def want_link(item, ref, check=None, reason=None):
    """The link the joints.yaml reference ``ref`` reaches
    (:meth:`Robot.link_of`) gets what ``check(before, after)`` asks (the
    robots; :func:`link_el` gives the link in each).  The item owns that
    link only; it must be there after the edit."""
    def owns(before, after):
        return {("link", n) for n in (before.link_of(ref), after.link_of(ref))
                if n is not None}

    def ok(before, after):
        return after.link_of(ref) is not None and (
            check is None or bool(check(before, after)))
    return Want(item, owns, ok,
                reason or f"the rebuilt robot has no link '{ref}' with it")


def link_el(robot, ref):
    """The ``<link>`` element ``ref`` reaches in ``robot``, or None."""
    name = robot.link_of(ref)
    return robot.links.get(name) if name is not None else None


_INERTIA = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")


def inertial_is(link, entry):
    """Whether ``link``'s ``<inertial>`` has the values of ``entry`` (any
    of ``mass``, ``com``, ``ixx`` .. ``izz``), up to :func:`_close`."""
    inertial = None if link is None else link.find("inertial")
    if inertial is None:
        return False
    got = {}
    m = inertial.find("mass")
    if m is not None:
        got["mass"] = (float(m.get("value")),)
    o = inertial.find("origin")
    got["com"] = _number(o.get("xyz", "0 0 0")) if o is not None \
        else (0.0, 0.0, 0.0)
    t = inertial.find("inertia")
    for k in _INERTIA:
        if t is not None and t.get(k) is not None:
            got[k] = (float(t.get(k)),)
    for k, v in entry.items():
        want = tuple(float(x) for x in v) if isinstance(v, (list, tuple)) \
            else (float(v),)
        have = got.get(k)
        if have is None or len(have) != len(want) or not all(
                _close(x, y) for x, y in zip(have, want)):
            return False
    return True


def link_mass(link):
    """The ``<inertial><mass>`` value of a ``<link>`` element, or None."""
    m = None if link is None else link.find("inertial/mass")
    return None if m is None else float(m.get("value"))


def want_setting(item, ref, section, value, check=None, reason=None):
    """A per-link setting: the ``section`` of the saved joint config
    (:attr:`Robot.cfg` of the robot after the edit) reaches the link ``ref`` with ``value`` (None: reaches it no more), as
    the build resolves it (:meth:`Robot.setting`), and ``check(before,
    after)`` holds for that link (see :func:`want_link`)."""
    def ok(before, after):
        got = after.setting(section).get(after.link_of(ref))
        if (got is None) != (value is None):
            return False
        if value is not None and got != value and not (
                isinstance(got, (int, float)) and isinstance(
                    value, (int, float)) and _close(got, value)):
            return False
        return check is None or check(before, after)
    return want_link(item, ref, ok, reason or (
        f"{section}: the build does not give link '{ref}' "
        + ("this value" if value is not None else "its own value back")))


def bare(link):
    """Whether a ``<link>`` element is a bare frame: no visual, collision or
    inertial."""
    return link is not None and not any(
        link.find(t) is not None for t in ("visual", "collision", "inertial"))


def want_links(item, refs, check, owns_below=True, reason=None):
    """An item about the links of the parts ``refs`` as a whole (an
    exclusion): it owns every link that holds one of them
    (:meth:`Robot.links_of_part`) and, with ``owns_below``, what hangs from
    them, before and after; ``check(before, after)`` says whether the
    rebuilt robot has what was asked."""
    def owns(before, after):
        out, shared = set(), set()
        for r in (before, after):
            for ref in refs:
                for n in r.links_of_part(ref):
                    out |= r.below(n) if owns_below else {("link", n)}
                    if n in r.by_child:      # the joint it hangs on
                        out.add(("joint", r.by_child[n].get("name")))
                    shared |= r.parts_of(n)
        # a part that shares a link with one of them is held by another
        # link while that link is gone (an SW2URDF add-in link without its
        # main part): that link changes too
        out |= {("link", n) for r in (before, after)
                for n in r.holders(shared)}
        # a link left below an excluded one hangs on a joint the build
        # makes anew from another kept link, under another name: that
        # joint is the link's, found by its child in each robot
        for r in (before, after):
            out |= {("joint", r.by_child[lk].get("name"))
                    for kind, lk in list(out)
                    if kind == "link" and lk in r.by_child}
        return out
    return Want(item, owns, check, reason)


def want_ports(item, check, reason=None):
    """A ``ports:`` edit: it owns every port link and its joint, before and
    after.  Ports without a ``name:`` are named by their place in the list
    (:func:`~sw2robot.exporter.sectioncfg.port_name`); an edit that moves
    them writes their names in first, and its ``check`` says that the other
    ports kept their names."""
    def owns(before, after):
        out = set()
        for r in (before, after):
            for n in r.ports():
                out |= {("link", n), ("joint", r.by_child[n].get("name"))}
        return out
    return Want(item, owns, check, reason)


def limb_sources(r, ref):
    """The links of robot ``r`` the ``mirror_limbs:`` entry whose ``root``
    is ``ref`` copies (the sources of its generated links), as
    :func:`limb_copies` reads the limb."""
    src = r.link_of(ref)
    if src is None:
        return set()
    limb = r.below(src)
    return {s for s in r.mirror_of.values() if ("link", s) in limb}


def limb_notes(specs, before, after):
    """One line per ``mirror_limbs:`` entry of ``specs``
    (:func:`~.package._read_mirror_limbs` of before) whose copy, after an edit,
    copies fewer or other links than before (:func:`limb_sources`): the
    limb and the links it no longer copies.  Only a link that is in the
    robot both before and after counts: one the edit renamed is still
    copied, and one it took out of the robot is what it was asked to do.

    The build writes a rigid body's parts as fixed children of its root
    link, so an edit elsewhere (a joint made fixed, a re-root) can leave a
    limb a single part without a word in what it exports;
    :func:`_edit_built` says it in the answer of every edit it keeps."""
    out = []
    for spec in specs:
        ref = spec["root"]
        was, now = limb_sources(before, ref), limb_sources(after, ref)
        lost = sorted(s for s in was - now if s in after.links)
        gained = sorted(s for s in now - was if s in before.links)
        if not lost and not gained:
            continue
        name = before.link_of(ref) or ref
        what = []
        if lost:
            what.append(f"no longer copies {', '.join(lost)}")
        if gained:
            what.append(f"now also copies {', '.join(gained)}")
        out.append(f"mirror_limbs '{name}': after this edit the mirrored "
                   f"limb {' and '.join(what)} (the limb is what hangs "
                   f"below its link in the tree; naming the moving link of "
                   f"the limb copies all of it)")
    return out


def limb_copies(r, ref):
    """What the ``mirror_limbs:`` entry whose ``root`` is ``ref`` generates
    in robot ``r``: each generated link with everything the build hangs
    below it (its ports and frames), and the joints, as :class:`Robot`
    keys.  The one answer to "what belongs to this limb's copy", read by
    :func:`want_mirror` and by :func:`~.mirror.limb_copy_settings`."""
    return generated_links(r, limb_sources(r, ref))


def generated_links(r, sources=None):
    """Each link ``mirror_limbs:`` generates in robot ``r`` from one of
    ``sources`` (every source when None), with everything the build hangs
    below it (its ports and frames) and the joints, as :class:`Robot` keys:
    a copy is made as one piece, so what hangs on it is made again with
    it.  :func:`limb_copies` reads one limb, :func:`_mirror_copies` all."""
    out = set()
    for c, s in r.mirror_of.items():
        if sources is None or s in sources:
            out |= r.below(c)
            if c in r.by_child:
                out.add(("joint", r.by_child[c].get("name")))
    return out


def want_mirror(item, ref, on):
    """``mirror_limbs:`` of the limb from ``ref``: the rebuilt robot has a
    generated copy of it (``on``) or none.  The item owns the copies, what
    hangs below them and their joints (:func:`limb_copies`)."""
    def owns(before, after):
        return limb_copies(before, ref) | limb_copies(after, ref)
    return Want(item, owns,
                lambda before, after: bool(limb_copies(after, ref)) == on,
                "the rebuilt robot "
                + ("has no mirrored copy of the limb" if on
                   else "still has the mirrored copy of the limb"))


def want_root_frame(item, moved):
    """The root's frame moved (``moved``: the edit asks a move at all): the
    root link and the joints hanging from it change, nothing else."""
    def owns(before, after):
        out = set()
        for r in (before, after):
            base = r.base
            if base is not None:
                out.add(("link", base))
                out |= {("joint", n) for n, j in r.by_name.items()
                        if j.find("parent") is not None
                        and j.find("parent").get("link") == base}
                # a world_link: root is fixed to the base where its frame is
                if base in r.by_child:
                    out.add(("joint", r.by_child[base].get("name")))
        return out

    def ok(before, after):
        # the root link's frame is where its visual, collision and
        # inertial sit, and where the joints hanging from it start; the
        # build may write a root mesh again in the new frame, leaving the
        # link's element as it was, so either shows the move -- the
        # joints' origins, not their range or physics
        if not moved:
            return True
        if after.base is None:
            return False
        if ("link", after.base) in before.changed(after):
            return True

        def origins(r):
            return {n: _shape(j.find("origin"))
                    for n, j in r.by_name.items()
                    if j.find("parent") is not None
                    and j.find("parent").get("link") == r.base
                    and j.find("origin") is not None}
        b, a = origins(before), origins(after)
        return any(n in b and not _same(b[n], a[n]) for n in a)
    return Want(item, owns, ok, "the root's frame did not move")


def want_root(item, before, ref=None):
    """The rebuilt robot hangs from another link than ``before`` did, the
    one ``ref`` reaches (:meth:`Robot.link_of`) when given.

    The served URDF may call its root ``base_link`` whatever part it is, so
    the new root is seen in the tree, not in a name: a re-root turns at least
    one joint around, which changes the robot's (parent, child) edges.
    """
    def ok(b, after):
        if not after.by_name:
            return False
        # ``b`` carries its joints.yaml, which tells a world_link: root
        # from the base (Robot.base); ``before`` may not
        if ref is not None and before.link_of(ref) is not None \
                and before.link_of(ref) == b.base:
            # it is the root already: nothing turns
            return after.link_of(ref) == after.base
        return _edges(after) != _edges(before) and (
            ref is None or after.link_of(ref) == after.base)
    return Want(item, lambda b, a: set(b.keys) | set(a.keys), ok,
                "the rebuilt robot still hangs from the same root")


def _edges(robot):
    """The (parent, child) link pairs of ``robot``'s joints."""
    return {(j.find("parent").get("link"), j.find("child").get("link"))
            for j in robot.by_name.values()
            if j.find("parent") is not None and j.find("child") is not None}


def _with_mirrors(before, after, keys):
    """``keys`` and the copies ``mirror_limbs:`` makes of them: a generated
    limb is built from its source, so it changes with it."""
    out = set(keys)
    for r in (before, after):
        for copy, src in r.mirror_of.items():
            j = r.by_child.get(src)
            if ("link", src) in keys or (
                    j is not None and ("joint", j.get("name")) in keys):
                out.add(("link", copy))
                if copy in r.by_child:
                    out.add(("joint", r.by_child[copy].get("name")))
    return out


def _with_frames(before, after, keys):
    """``keys`` and the frame links (and their joints) the build adds for
    CAD coordinate systems on the links in ``keys`` (:meth:`Robot.frames_on`):
    they come and go, and move, with the link they sit on."""
    links = {k[1] for k in keys if k[0] == "link" and len(k) == 2}
    return set(keys) | before.frames_on(links) | after.frames_on(links)


def _renamed_frames(before, after):
    """The keys of the CAD frames only renamed between ``before`` and
    ``after``: the same coordinate system (its ``cad_frame``), on the same
    parent link at the same place, under another name -- the build puts the
    link's name in front of a frame name only while several frames have it,
    so an edit that changes how many do renames the others."""
    b, a = before.frame_places(), after.frame_places()
    out = set()
    for f, (name, parent, origin) in b.items():
        if f not in a:
            continue
        name2, parent2, origin2 = a[f]
        if name2 != name and parent2 == parent and _same(origin, origin2):
            out |= {("link", name), ("link", name2),
                    ("joint", before.by_child[name].get("name")),
                    ("joint", after.by_child[name2].get("name"))}
    return out


def _mimic_coupled(before, after, owned):
    """The joints coupled by ``<mimic>`` to one of the ``owned`` joints
    (robot keys), through chains either way: a follower moves with its
    leader, and a follower's range limits its leader's
    (:func:`sw2robot.exporter.modelparts.loops.couple_mimic_ranges`)."""
    links = []
    for r in (before, after):
        for n, j in r.by_name.items():
            m = j.find("mimic")
            if m is not None and m.get("joint"):
                links.append((n, m.get("joint")))
    reached = {k[1] for k in owned if k[0] == "joint" and len(k) == 2}
    start, grew = set(reached), True
    while grew:
        grew = False
        for a, b in links:
            if (a in reached) != (b in reached):
                reached |= {a, b}
                grew = True
    return {("joint", n) for n in reached - start}


def _owned_below(before, after, owned):
    """Everything below the ``owned`` links and the parent links of the
    ``owned`` joints: a type change can move the child's frame, and with it
    what hangs on it, or lump the child into its parent."""
    out = set()
    for kind, name in (k for k in owned if len(k) == 2):
        for r in (before, after):
            if kind == "link":
                out |= r.below(name)
            elif name in r.by_name:
                out |= r.below(r.by_name[name].find("parent").get("link"))
    return out


def _retyped(before, after, owned):
    """What a joint edit may change because it changed the type of an
    ``owned`` joint (:meth:`Robot.joint_type`, mass-only included); empty
    when it changed none.

    A fixed <-> movable flip moves the child's frame and what is below it,
    and may lump the child into its parent (or split it off again, giving
    a mass-only child its shape back); the build chooses its tree by the
    types, so any joint may turn or be named anew -- but the links
    elsewhere stay as they were.  Except their types: a joint that is not
    owned keeps its URDF type (a joint coupled by mimic may still change,
    through :func:`_mimic_coupled`)."""
    children = {r.by_name[n].find("child").get("link")
                for kind, n in (k for k in owned if len(k) == 2)
                if kind == "joint" for r in (before, after)
                if n in r.by_name}
    if all(before.joint_type(c) == after.joint_type(c) for c in children):
        return set()
    may = _owned_below(before, after, owned) | {
        k for k in set(before.keys) | set(after.keys) if k[0] == "joint"}
    return {k for k in may if k in owned or k[0] != "joint"
            or not _type_changed(before, after, k[1])}


def _type_changed(before, after, name):
    """Whether the joint ``name`` is in both robots with another URDF type."""
    b, a = before.by_name.get(name), after.by_name.get(name)
    return b is not None and a is not None and b.get("type") != a.get("type")


def _same_names(before, after):
    """A rename may change any key as long as the robot keeps as many
    joints and links (it renames, it does not add or remove)."""
    if (len(before.by_name), len(before.links)) == \
            (len(after.by_name), len(after.links)):
        return set(before.keys) | set(after.keys)
    return set()


def _root_part(robot):
    """The key of the part ``robot`` hangs from (None when unknown)."""
    base = robot.base
    if robot.index is None or base is None:
        return base
    return robot.index.outputs().get(base, base)


def _mirror_copies(b, a):
    """Everything ``mirror_limbs:`` generates before or after an edit
    (:func:`generated_links`)."""
    return generated_links(b) | generated_links(a)


def _everything(b, a):
    return set(b.keys) | set(a.keys)


#: What else than its items' own keys (their :class:`Want` ``owns``) each
#: kind of edit may change, as ``kind -> may(before, after, owned) -> set of
#: keys``.  Every kind may also change the copies ``mirror_limbs:`` makes of
#: what it owns (:func:`_with_mirrors`), the CAD frame links on the links it
#: owns (:func:`_with_frames`), and the name of a CAD frame that stays where
#: it was (:func:`_renamed_frames`).  The kinds that do not rebuild are
#: in :data:`UNBUILT_SECTIONS` instead.
EDIT_KINDS = {
    # a joint's type, range, physics or mimic: that joint, a follower's
    # mimic, and what a change of the joint's type may change
    # (:func:`_retyped`) when the edit changed it -- whichever field asked
    # for it (a range edit can make a joint continuous or revolute)
    "joint": lambda b, a, owned: _mimic_coupled(b, a, owned)
    | _retyped(b, a, owned),
    # a per-link setting (mass, density, inertial, colour, collision,
    # mass-only, frame-only) reaches the one link its key resolves to
    # (LinkIndex.match); no other link shares it but a mirrored copy
    "link": lambda b, a, owned: set(),
    # excluding parts drops their links and what hangs from them (owned),
    # and the mimic of a joint that followed a dropped one; without a base:
    # the root is the mate-graph hub, which an exclusion can move to
    # another part, and then every joint may turn
    "exclude": lambda b, a, owned: (
        _everything(b, a) if _root_part(b) != _root_part(a)
        else _mimic_coupled(b, a, owned)),
    # ports: every port link and joint is owned (they are named by place)
    "port": lambda b, a, owned: set(),
    # the root's frame: the root link and the joints from it (owned); a
    # mirrored limb is reflected through a plane of that frame, so its
    # copies are made again in it
    "root_pose": lambda b, a, owned: _mirror_copies(b, a),
    # a mirrored limb: its copies and their joints (owned)
    "mirror": lambda b, a, owned: set(),
    # renaming links or joints changes the names in every joint that has them
    "rename": lambda b, a, owned: _same_names(b, a),
    # a change of root turns joints around: the root Want owns everything
    "root": lambda b, a, owned: set(),
    # how much of the SW2URDF add-in's configuration the build follows: that
    # configuration chooses the root, every frame, axis, limit and mass, so
    # the robot may change anywhere; the edit still must build
    "sw2urdf": lambda b, a, owned: _everything(b, a),
}

#: The joints.yaml sections the build of the served robot does not read, by
#: the kind of edit that writes them.  Those edits save without a rebuild
#: (it would cost a full build for the same robot) and may change nothing
#: else; :func:`_built_from` also holds a URDF built from the file as built
#: from it when the two differ only in these.
UNBUILT_SECTIONS = {
    # review badges: the export gate reads them, the build does not
    "review": ("mass_reviewed", "joint_reviewed"),
    # a variant's spec is built at export (--variant), never by the editor
    "variant": None,     # filled below: variants: and its older keys
}


def _unbuilt_sections():
    from sw2robot.exporter.jointcfg import LEGACY_VARIANT_KEYS
    from sw2robot.exporter.variant import VARIANTS_KEY

    if UNBUILT_SECTIONS["variant"] is None:
        UNBUILT_SECTIONS["variant"] = (VARIANTS_KEY, *LEGACY_VARIANT_KEYS)
    return {s for v in UNBUILT_SECTIONS.values() for s in v}


def _build_input(text):
    """``text`` without the sections the build does not read
    (:data:`UNBUILT_SECTIONS`): two joints.yaml with the same build input
    build the same robot."""
    from .yamldoc import _parse_doc

    doc = _parse_doc(text)
    for section in sorted(_unbuilt_sections()):
        doc.remove_section(section)
    return doc.text


class Followed:
    """What :func:`follow_edit` changed in an edit's joints.yaml besides the
    edit: ``moved`` (poses re-expressed in a link frame that moved) and
    ``dropped`` (``<variant>: <link>`` settings of a link that became a
    variant's root)."""

    def __init__(self, moved=(), dropped=()):
        self.moved, self.dropped = list(moved), list(dropped)

    def reply(self):
        return {"frame_settings_moved": self.moved,
                "variant_root_settings_dropped": self.dropped}


def follow_edit(pkg_dir, old_text, new_text):
    """The one follow-up of every edit of joints.yaml: the settings that
    refer to what the edit changed follow it.

    The rule: a pose joints.yaml gives in a link's frame (``collision:``,
    ``ports:``, ``gazebo_sensors:``, ``inertial:``) stays where it was on the
    part when an edit moves that frame (a type, axis or mimic change, a
    re-root, an exclude ...), and a build variant's settings that would name
    what the edit removed do not stop it building.  The robot before and
    after the edit is compared by
    :func:`~.variant_edits._move_link_frame_settings`; the variant roots by
    :func:`~.variant_edits._drop_root_variant_settings`.  Settings of a link
    whose parts are excluded are kept (bringing the parts back brings them
    back): a variant build sets them aside
    (:func:`sw2robot.exporter.variant.plan_variant`).

    :func:`edit_package` calls it on every edit it saves, so a handler
    cannot leave it out; undo and redo put back a file as it was and do
    not.  An edit that changes nothing the build reads returns
    ``new_text`` as it is.

    Returns
    -------
    (str, Followed)

    Raises
    ------
    JointsYamlRefused
        The poses cannot be carried into the new frames.
    """
    from sw2robot.exporter.jointsdoc import JointsDocError

    graph_path = os.path.join(pkg_dir or "", "graph.json")
    if not pkg_dir or not os.path.isfile(graph_path):
        return new_text, Followed()
    try:
        old_input = _build_input(old_text)
    except JointsDocError:
        # the file before the edit does not parse (an edit that repairs
        # it): no setting of it is in a frame or names a link to follow
        return new_text, Followed()
    if _build_input(new_text) == old_input:
        return new_text, Followed()
    from sw2robot.exporter.state import GraphState
    from sw2robot.exporter.variant import variant_names

    from .variant_edits import (
        _drop_root_variant_settings,
        _frame_models,
        _move_link_frame_settings,
    )
    from .yamldoc import _parse_doc, _yaml_config

    doc = _parse_doc(new_text)
    graph = GraphState.load(graph_path)
    before = _yaml_config(old_text) or {}
    meshes_dir = os.path.join(pkg_dir, "meshes")
    built = []

    def models():
        # the two models both halves compare, built once and only when
        # one of them needs them
        if not built:
            built.append(_frame_models(graph, before, doc.data or {},
                                       meshes_dir))
        return built[0]

    try:
        moved = _move_link_frame_settings(doc, graph, before, meshes_dir,
                                          models=models)
        dropped = []
        if variant_names(_yaml_config(doc.text)):
            mb, ma = models()
            if mb.base_link != ma.base_link:
                dropped = _drop_root_variant_settings(doc, graph)
    except ValueError as e:
        raise JointsYamlRefused(
            [f"the settings that refer to what the edit changed cannot "
             f"follow it: {e}"]) from e
    return doc.text, Followed(moved, dropped)


class EditResult:
    """What :func:`edit_package` kept.

    Attributes
    ----------
    applied, missed : list
        The items whose wish the rebuilt robot has / does not have.
    reasons : dict
        ``{item: reason}`` for each missed item.
    error : Exception or None
        The rebuild's error (joints.yaml then is as it was).
    robot : Robot
        The served robot after the edit.
    """

    def __init__(self, applied=(), missed=(), reasons=None, error=None,
                 robot=None):
        self.applied, self.missed = list(applied), list(missed)
        self.reasons = dict(reasons or {})
        self.error, self.robot = error, robot
        self.followed = Followed()
        self.notes = []

    def reply(self):
        """The fields the page reads of a batch: ``applied``, ``missed`` and
        the reason of each missed item."""
        return {"applied": self.applied, "missed": self.missed,
                "reasons": {str(k): v for k, v in self.reasons.items()}}


def _build_with(pkg_dir, yml, build):
    """Run the edit's ``build`` (the package's plain rebuild when None)."""
    if build is None:
        _rebuild(pkg_dir, yml)
    else:
        build()


def edit_package(pkg_dir, yml, new_text, label, urdf_rel=None, *, kind,
                 wants=(), build=None):
    """Save the joints.yaml ``new_text`` of an edit, rebuild, and keep it only
    when the rebuilt robot is what the edit asked.

    The rule of a batch: an item whose wish the rebuilt robot does not have
    and whose keys did not change is reported missed and does not stop the
    others.  The edit as a whole is refused (and everything put back) when
    the text changed but no item applied, or when anything changed that no
    applied item owns and the kind may not change (:data:`EDIT_KINDS`) --
    including the keys of a missed item, which then was saved wrong.

    When the served URDF is not the build of the joints.yaml on disk, that
    file is built first, so the robot of before is the file's.  When it does
    not build (a hand edit the build refuses) there is no robot of before:
    the edit is kept when its file builds and its items' checks hold.

    Parameters
    ----------
    pkg_dir, yml, new_text, label, urdf_rel
        As for :func:`_commit_yaml`.
    kind : str
        A key of :data:`EDIT_KINDS`, or of :data:`UNBUILT_SECTIONS` for an
        edit that is saved without a rebuild.
    wants : sequence of Want
        One per item of the edit.  Empty: the edit only must build and stay
        within its kind.
    build : callable, optional
        As for :func:`_commit_and_build`.

    Returns
    -------
    EditResult
        ``error`` set when the rebuild failed (nothing kept).

    Raises
    ------
    JointsYamlRefused
        As :func:`_commit_and_build`.
    EditRefused
        The rebuilt robot was not what the edit asked; nothing was kept.
    """
    with open(yml, encoding="utf-8") as f:
        old_text = f.read()
    if kind in UNBUILT_SECTIONS:
        # nothing is built: the items are checked on the saved text
        robot = Robot.served(pkg_dir, urdf_rel) if urdf_rel else Robot(None)
        robot.text = new_text
        missed = [w for w in wants
                  if w.check is not None and not w.check(robot, robot)]
        if missed:
            raise EditRefused(
                "; ".join(f"{w.item}: {w.reason}" for w in missed), [],
                [w.item for w in wants], {w.item: w.reason for w in missed})
        if new_text != old_text:
            if _build_input(new_text) != _build_input(old_text):
                raise EditRefused(
                    f"it changed a setting the build reads, which a {kind} "
                    f"edit does not own", [], [w.item for w in wants])
            if urdf_rel and _built_from(pkg_dir, urdf_rel, old_text):
                _note_served(pkg_dir, urdf_rel, old_text)
            _commit_yaml(pkg_dir, yml, new_text, label, urdf_rel)
        return EditResult(applied=[w.item for w in wants])
    new_text, followed = follow_edit(pkg_dir, old_text, new_text)
    result = _edit_built(pkg_dir, yml, old_text, new_text, label, urdf_rel,
                         kind, wants, build)
    result.followed = followed
    return result


def _edit_built(pkg_dir, yml, old_text, new_text, label, urdf_rel, kind,
                wants, build):
    """:func:`edit_package` of an edit the editor rebuilds."""
    from .package import _read_mirror_limbs

    may = EDIT_KINDS[kind]
    comparable = bool(urdf_rel)
    if urdf_rel and new_text != old_text \
            and not _built_from(pkg_dir, urdf_rel, old_text):
        # the served URDF is not what joints.yaml builds (a package built
        # before its joints.yaml was written or edited elsewhere): compared
        # with it, the edit would own changes it did not make
        try:
            _build_with(pkg_dir, yml, build)
        except Exception as e:
            logger.warning(f"[sw2robot.web] joints.yaml does not build as it is "
                  f"({e!r}); the edit is checked on its own")
            comparable = False
    before = Robot.served(pkg_dir, urdf_rel) \
        if comparable else Robot(None)
    before.text = old_text
    # the entries of before, read while joints.yaml on disk is still its
    limbs = _read_mirror_limbs(pkg_dir, urdf_rel) \
        if comparable and kind != "mirror" else []
    history = _hist_copy(pkg_dir)
    saved = new_text != old_text
    if saved:
        err = _commit_and_build(pkg_dir, yml, new_text, label, urdf_rel,
                                build)
        if err is not None:
            return EditResult(missed=[w.item for w in wants], error=err,
                              robot=before)
        after = Robot.served(pkg_dir, urdf_rel) if urdf_rel else Robot(None)
        after.text = new_text
    else:
        after = before
    try:
        result, stray, missed_owned = _judge(
            wants, before, after, may, comparable and saved and urdf_rel)
    except PackageFileError:
        # a check needs a link table that cannot be made: the edit is not
        # judged without it, so it is not kept
        if saved:
            _restore_yaml(pkg_dir, yml, old_text, history, build)
        raise
    if not saved or not urdf_rel:
        return result
    applied, missed, reasons = result.applied, result.missed, result.reasons
    why = None
    if stray:
        wrong = [k for k in stray if k in missed_owned]
        what = ", ".join(" ".join(k) for k in stray[:6]) + (
            f" (+{len(stray) - 6})" if len(stray) > 6 else "")
        why = (f"it changed {what}, which "
               + ("it did not set to what was asked" if wrong
                  else "this edit does not own"))
    elif wants and not applied:
        why = ("the rebuilt robot has none of what the edit asked"
               + (": " + "; ".join(f"{k}: {v}" for k, v in reasons.items())
                  if reasons else ""))
    if why is not None:
        _restore_yaml(pkg_dir, yml, old_text, history, build)
        raise EditRefused(why, [], applied + missed,
                          {**reasons, **dict.fromkeys(applied, why)})
    # an edit of the limb itself changes it on purpose: no limbs read
    result.notes = limb_notes(limbs, before, after)
    return result


def _judge(wants, before, after, may, compare):
    """The items of an edit judged on ``before`` and ``after``
    (:func:`edit_package`): ``(EditResult, stray keys, keys the missed
    items own)``; the stray keys only when ``compare``.

    Raises
    ------
    PackageFileError
        A check needs a link table that cannot be made (:attr:`Robot.table`).
    """
    applied, missed, reasons, owned, missed_owned = [], [], {}, set(), set()
    for w in wants:
        if w.check is None or w.check(before, after):
            applied.append(w.item)
            owned |= w.owns(before, after)
        else:
            missed.append(w.item)
            reasons[w.item] = w.reason
            missed_owned |= w.owns(before, after)
    stray = []
    if compare:
        changed = before.changed(after)
        allowed = _with_frames(before, after, _with_mirrors(
            before, after, owned | may(before, after, owned))) \
            | _renamed_frames(before, after)
        stray = sorted(changed - allowed, key=str)
    return (EditResult(applied, missed, reasons, robot=after), stray,
            missed_owned)


# pkg_dir -> (the config digest the served URDF's link table records, the
# build input of the text with that digest): an edit saved without a
# rebuild keeps the served robot that of the file
_served_input = {}


def _note_served(pkg_dir, urdf_rel, yml_txt):
    """Record that the served URDF of ``pkg_dir`` is the build of
    ``yml_txt`` (see :func:`_built_from`)."""
    digest = _table_digest(pkg_dir, urdf_rel)
    if digest is not None:
        _served_input[pkg_dir] = (digest, _build_input(yml_txt))


def _table_digest(pkg_dir, urdf_rel):
    """The config digest the served URDF's link table records; None when
    there is no table to tell."""
    from sw2robot.exporter.link_table import package_table

    table = package_table(pkg_dir, os.path.join(pkg_dir, urdf_rel))
    return table.get("config") if table else None


def _built_from(pkg_dir, urdf_rel, yml_txt):
    """Whether the served URDF is the build of the joints.yaml ``yml_txt``:
    its link table (:mod:`sw2robot.exporter.link_table`) records the
    graph.json and meshes on disk (:func:`~sw2robot.exporter.link_table.
    inputs_current`) and that text, or one that differs from it only in
    sections the build does not read (:data:`UNBUILT_SECTIONS`) and that an
    edit without a rebuild replaced.
    A URDF with no table to tell (an older build) counts as built from it;
    one whose table cannot be made from the files on disk does not.

    Neither is one of a package whose root holds another configuration
    than the one its ``configurations.yaml`` marks active
    (:func:`sw2robot.exporter.snapshots.pending`): the build activates that
    one first, and one whose ``configurations.yaml`` cannot be read is
    not known to be either (the build refuses it and says why)."""
    from sw2robot.exporter import snapshots
    from sw2robot.exporter.link_table import (
        config_digest,
        inputs_current,
        package_table,
    )

    from .package import _graph_origin

    try:
        index = snapshots.read(pkg_dir)
    except (ValueError, OSError) as e:
        logger.warning(f"[sw2robot.web] {urdf_rel} is not known to be the build of "
              f"the active configuration: {snapshots.INDEX} cannot be read "
              f"({e!r})")
        return False
    if index and snapshots.pending(index, _graph_origin(pkg_dir)[1]):
        return False
    try:
        table = package_table(pkg_dir, os.path.join(pkg_dir, urdf_rel))
    except Exception as e:
        logger.warning(f"[sw2robot.web] {urdf_rel} is not known to be the build of "
              f"joints.yaml: its link table cannot be made ({e!r})")
        return False
    if not table:
        return True
    try:
        if not inputs_current(table, pkg_dir):
            # graph.json or its meshes changed since (a re-extraction)
            return False
    except (OSError, ValueError) as e:
        logger.warning(f"[sw2robot.web] {urdf_rel} is not known to be the "
                       f"build of graph.json: it cannot be read ({e!r})")
        return False
    # a table of a build that read no joints.yaml records none
    digest = table.get("config")
    if digest == config_digest(yml_txt):
        return True
    noted = _served_input.get(pkg_dir)
    return noted is not None and noted[0] == digest \
        and noted[1] == _build_input(yml_txt)


def bring_up_to_date(pkg_dir, urdf_rel):
    """Rebuild the served URDF when it is not the build of the saved files
    (:func:`_built_from`: the joints.yaml on disk and the active saved
    configuration), as the editor's rebuild builds it.  An unchanged
    package is not rebuilt, joints.yaml is only read, and a package without
    one is left as it is (its build would write one).

    Opening a package, the page's load and the export ask this, so the
    robot the page shows is the one the export writes.

    Parameters
    ----------
    pkg_dir, urdf_rel : str
        A CAD package and its robot URDF.

    Returns
    -------
    str or None
        None when the served URDF is the build of the saved files (it was,
        or it was built now).  Else why the saved files do not build: the
        last robot built stays served, and the caller shows the message.
    """
    stem = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, stem + ".joints.yaml")
    try:
        with open(yml, encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        # a build without one writes a fresh template there: opening never
        # writes joints.yaml, and the edits refuse a package without it
        return None
    try:
        if _built_from(pkg_dir, urdf_rel, text):
            return None
        logger.info(f"[sw2robot.web] {urdf_rel} is not the build of the "
                    f"saved files; rebuilding it")
        _rebuild(pkg_dir, yml)
    except Exception as e:
        # going on is right: the page still shows (and may edit) the last
        # robot built, and says the saved files do not build
        msg = (f"the saved joints.yaml / configurations.yaml of {pkg_dir} do "
               f"not build ({e!r}); showing the last robot built, which is "
               f"not what an export writes")
        logger.warning(f"[sw2robot.web] {msg}")
        return msg
    return None


def step_history(pkg_dir, yml, src):
    """Undo (``src="undo"``) or redo one edit: take back only that edit's
    change, rebuild, and put file and history back when it does not build.

    The step makes its edit's change (after -> before for undo, before ->
    after for redo) in the file as it is now (:func:`_take_back`), so a
    change made outside the editor since stays, whenever it was made.  The
    edit then goes onto the other stack as the same pair.

    A file that does not load as YAML has nothing a build could use: then
    the step writes its edit's text whole (the way to repair the file from
    the page), and the other stack gets the edit with the broken text on
    the side it comes from, so the opposite step brings it back; the
    returned note says so.

    Returns
    -------
    (str or None, Exception or None, str or None)
        The label of the step (None when there is none), the rebuild's
        error and a note for the user.

    Raises
    ------
    HistoryConflict
        The file was changed outside the editor where the step would change
        it.  File and history are left as they are.
    JointsYamlNotWritten
        The step's text could not be written: file and history unchanged.
    RestoreFailed
        The rebuild failed and the file could not be put back: file and
        history both keep the step.
    """
    dst = "redo" if src == "undo" else "undo"
    h = _hist(pkg_dir)
    if not h[src]:
        return None, None, None
    step = h[src][-1]
    source, target = ((step.after, step.before) if src == "undo"
                      else (step.before, step.after))
    with open(yml, encoding="utf-8") as f:
        current = f.read()
    note = None
    back = step
    try:
        yaml.safe_load(current)
    except yaml.YAMLError as e:
        # the file cannot be built as it is: going to the edit's text is
        # the repair, and the broken text stays one step away
        text = target
        back = (_Step(step.label, step.before, current) if src == "undo"
                else _Step(step.label, current, step.after))
        note = (f"{os.path.basename(yml)} did not load ({e!r}); it was "
                f"replaced whole, {dst} brings that text back")
    else:
        text = _take_back(source, target, current)
    if text is None:
        raise HistoryConflict(src, step.label, yml)
    history = _hist_copy(pkg_dir)
    moved = _hist_copy(pkg_dir)
    moved[src].pop()
    moved[dst].append(back)
    _save(pkg_dir, yml, text, moved)
    try:
        _rebuild(pkg_dir, yml)
    except Exception as e:
        _put_back(pkg_dir, yml, current, history, None, e)
        return step.label, e, None
    return step.label, None, note
