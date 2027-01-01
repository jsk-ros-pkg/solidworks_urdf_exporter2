"""Structural, comment-preserving edits of a package's ``<name>.joints.yaml``.

The joint config is a hand-edited file: its template comments, the
``# mates: ...`` notes after each ``type:``, aligned values like
``child:  x`` and the user's own comments all have to survive an edit.  A
YAML round-trip (``yaml.safe_load`` + ``yaml.dump``) drops every comment,
and a round-trip editor (ruamel.yaml) re-aligns values, mixes sequence
indents and moves comments.  Line regexes keep the bytes but each one bakes
in a layout ("the limits sit directly under ``type:``") that a hand edit
breaks.

:class:`JointsDoc` takes a third way.  It keeps the original text plus the
node tree :func:`yaml.compose` builds for it; every node carries the
character span it came from.  An edit is a splice of the text inside those
spans -- a value replaced, an entry's lines removed, a new entry's lines
inserted at the mapping's own indent -- so every byte the edit does not
touch stays as it was.

The spans of the next edit have to be fresh, yet one editor request may
touch hundreds of rows, and reading the whole file again after each change
would make it cost rows times file size.  So a change is read again only
in the unit it falls in -- one top-level entry, or one item of a top-level
block list (a ``joints:`` row) -- and the units after it move by the
change's length: each node's marks are kept relative to the start of its
unit (:class:`_Anchor`).  A unit stands alone in block YAML, so its lines
read alone as they read in the file; when that cannot be shown (the change
crosses units, adds or removes one, or the file uses anchors and aliases)
the whole text is read again, as it always was.  A public edit is all or
nothing: one that raises leaves the document as it was.

Values are given as Python data.  New fragments are written in the style of
the file: the key indent of the mapping they join, the file's sequence
indent, flow style where the value they replace was flow style, numbers in
the format the editor has always written (``lower: -1.57000``,
``multiplier: 0.5``), strings quoted only when a plain scalar would read
back as something else.  :class:`Raw` passes YAML text through verbatim and
:class:`Flow` asks for flow style.

Example
-------
>>> doc = JointsDoc.parse(text)
>>> row = doc.row(child="link_b")
>>> doc.set_limits(row, -1.5, 1.5)
>>> doc.set_map_entry("joint_names", row.key, "joint_1")
>>> new_text = doc.text
"""

import bisect
import functools
import re
from dataclasses import dataclass, field

import yaml

from sw2robot.exporter.jointcfg import (
    SENSE_RANGES,
    ConfigError,
    compose,
    loads,
    read_yaml,
)
from sw2robot.exporter.jointref import pair_key
from sw2robot.exporter.namecfg import name_map

#: The key of the row list in a joint config.
JOINTS_KEY = "joints"

#: The comment on a ``name:`` line :meth:`JointsDoc.reverse_row` wrote to
#: pin a joint's id; the next reversal recognises the pin by it.
PIN_NOTE = "# id kept when the row was reversed"

#: The comment on an ``axis_point:`` line :meth:`JointsDoc.reverse_row`
#: wrote to keep a joint's axis where it was; the next reversal removes it.
AXIS_PIN_NOTE = "# axis kept when the row was reversed"

#: Row keys :meth:`JointsDoc.set_physics` accepts.
PHYSICS_KEYS = ("effort", "velocity", "dynamics", "safety_controller",
                "calibration")

_PLAIN_RE = re.compile(r"^[A-Za-z0-9_./-]+$")
_DEFAULT_SEQ_OFFSET = 2
_INDENT_STEP = 2


class JointsDocError(ConfigError):
    """A joint config this module cannot read or edit as asked.

    Raised for text that is not YAML, a document whose root is not a block
    mapping, and an edit whose target is missing or has the wrong shape.  A
    mapping that repeats a key is refused by
    :class:`sw2robot.exporter.jointcfg.StrictLoader` with its
    :class:`~sw2robot.exporter.jointcfg.ConfigError`, the base of this
    class, so one ``except ConfigError`` catches both.
    """


@dataclass(frozen=True)
class Raw:
    """YAML text written verbatim as a value (e.g. ``Raw("-1.57000")``).

    Parameters
    ----------
    text : str
        A one-line YAML scalar or flow collection.
    """

    text: str


@dataclass(frozen=True)
class Flow:
    """A mapping or list written in flow style (``{a: 1}`` / ``[1, 2]``).

    Parameters
    ----------
    value : dict or list
        The value; its items may be :class:`Raw`.
    """

    value: object


@dataclass(frozen=True)
class Row:
    """One entry of the ``joints:`` list, as read when it was looked up.

    Attributes
    ----------
    index : int
        Position in the ``joints:`` list; the row methods take a Row or
        this index.
    parent, child : str or None
        The row's ends (``parent``/``child``, or legacy
        ``between: [parent, child]``).
    name : str or None
        The row's ``name:`` when it has one.
    key : str or None
        ``name`` when present, else ``parent__child`` (the joint key
        ``joint_names:`` and a ``mimic: joint:`` use).
    data : dict
        The row's mapping, as :func:`yaml.safe_load` reads it.
    """

    index: int
    parent: object = None
    child: object = None
    name: object = None
    key: object = None
    data: dict = field(default_factory=dict)


def yaml_scalar(s):
    """Render ``s`` as a YAML string scalar, quoted only when needed.

    A plain scalar is kept when it is made of name characters and reads
    back as the same string; anything else (spaces, ``:``, ``#``, or a name
    YAML would read as a number, bool or null such as ``1``, ``on``,
    ``null``) is single-quoted.

    Parameters
    ----------
    s : object
        The value; it is written as ``str(s)``.

    Returns
    -------
    str
        The scalar text.
    """
    s = str(s)
    if s and _PLAIN_RE.match(s):
        try:
            if yaml.safe_load(s) == s:
                return s
        except yaml.YAMLError:
            pass
    return "'" + s.replace("'", "''") + "'"


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _dump_number(v):
    """A YAML number the way PyYAML writes it (``1.0e-07``, ``.inf``)."""
    text = yaml.safe_dump(v, default_flow_style=True)
    return text.splitlines()[0]


#: The :func:`format` spec a joint range is saved with (five decimals,
#: ``-1.57000``): what a rebuilt URDF can have of an edited range.
LIMIT_FORMAT = ".5f"


def format_number(value, spec="g"):
    """A number in the editor's format, as :class:`Raw`.

    Parameters
    ----------
    value : float
        The number.
    spec : str or None
        A :func:`format` spec: ``"g"`` (6 significant digits; mimic and
        physics values) or ``".5f"`` (joint limits).  None writes the
        shortest text that reads back as the same float.

    Returns
    -------
    Raw
        The number's text.  Where the spec gives text YAML does not read
        as a number (``1e-07`` needs a dot in YAML 1.1, ``inf``), PyYAML's
        spelling of the formatted value is used instead.
    """
    if isinstance(value, Raw):
        return value
    if spec is None:
        return Raw(_dump_number(float(value)))
    text = format(float(value), spec)
    loaded = yaml.safe_load(text)
    if not _is_number(loaded):
        text = _dump_number(float(text))
    return Raw(text)


def _scalar_text(v):
    if isinstance(v, Raw):
        return v.text
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return _dump_number(v)
    return yaml_scalar(v)


def _key_text(k):
    return yaml_scalar(k) if isinstance(k, str) else _scalar_text(k)


def _plain(v):
    """``v`` with :class:`Raw` / :class:`Flow` replaced by the data they
    stand for."""
    if isinstance(v, Raw):
        return yaml.safe_load(v.text)
    if isinstance(v, Flow):
        return _plain(v.value)
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _same(a, b):
    """Data equality that tells ``True`` from ``1`` and ``1`` from ``'1'``."""
    if isinstance(a, dict) and isinstance(b, dict):
        if len(a) != len(b):
            return False
        bk = {str(k): v for k, v in b.items()}
        return all(str(k) in bk and _same(v, bk[str(k)]) for k, v in a.items())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _is_number(a) and _is_number(b):
        return a == b
    return type(a) is type(b) and a == b


def _is_scalar_value(v):
    return not isinstance(v, (dict, list, tuple, Flow))


def _flow_text(v):
    if isinstance(v, Flow):
        return _flow_text(v.value)
    if isinstance(v, dict):
        return "{" + ", ".join(f"{_key_text(k)}: {_flow_text(x)}"
                               for k, x in v.items()) + "}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_flow_text(x) for x in v) + "]"
    return _scalar_text(v)


def _inline_text(v, prefer_flow=False):
    """One-line text for ``v``, or None when it is written as a block."""
    if _is_scalar_value(v) or isinstance(v, Flow):
        return _flow_text(v)
    if not v or prefer_flow:
        return _flow_text(v)
    if isinstance(v, (list, tuple)) and all(_is_scalar_value(x) for x in v):
        return _flow_text(v)
    return None


def _render_entry(key, value, col, seq_off):
    """Lines of ``key: value`` with the key at column ``col``."""
    head = " " * col + _key_text(key) + ":"
    inline = _inline_text(value)
    if inline is not None:
        return [head + " " + inline]
    if isinstance(value, dict):
        lines = [head]
        for k, v in value.items():
            lines += _render_entry(k, v, col + _INDENT_STEP, seq_off)
        return lines
    lines = [head]
    for item in value:
        lines += _render_item(item, col + seq_off, seq_off)
    return lines


def _render_item(value, dash_col, seq_off):
    """Lines of the list item ``- value`` with its dash at ``dash_col``."""
    inline = _inline_text(value)
    if inline is not None:
        return [" " * dash_col + "- " + inline]
    if isinstance(value, dict):
        lines = []
        for k, v in value.items():
            lines += _render_entry(k, v, dash_col + 2, seq_off)
        lines[0] = " " * dash_col + "- " + lines[0][dash_col + 2:]
        return lines
    return [" " * dash_col + "- " + _flow_text(value)]


def _render_block_value(value, col, seq_off):
    """Lines of a block mapping / sequence that is the value of a key at
    column ``col``."""
    if isinstance(value, dict):
        lines = []
        for k, v in value.items():
            lines += _render_entry(k, v, col + _INDENT_STEP, seq_off)
        return lines
    lines = []
    for item in value:
        lines += _render_item(item, col + seq_off, seq_off)
    return lines


def _is_flow(node):
    return (isinstance(node, (yaml.MappingNode, yaml.SequenceNode))
            and node.flow_style is True)


def _is_empty_scalar(node):
    return (isinstance(node, yaml.ScalarNode)
            and node.start_mark.index == node.end_mark.index)


def _seq_offset(node):
    """Column of the first block list's dash minus its key's column."""
    if isinstance(node, yaml.MappingNode):
        for k, v in node.value:
            if isinstance(v, yaml.SequenceNode) and not _is_flow(v) and v.value:
                return v.start_mark.column - k.start_mark.column
            found = _seq_offset(v)
            if found is not None:
                return found
    elif isinstance(node, yaml.SequenceNode):
        for v in node.value:
            found = _seq_offset(v)
            if found is not None:
                return found
    return None


def _negate_text(text):
    t = text.strip()
    if t.startswith("-"):
        return t[1:]
    if t.startswith("+"):
        return "-" + t[1:]
    return "-" + t


_MERGE_TAG = "tag:yaml.org,2002:merge"


def _row_of(i, j):
    """The :class:`Row` of item ``i`` of ``joints:``, whose data is ``j``."""
    if not isinstance(j, dict):
        return Row(index=i)
    if "parent" in j and "child" in j:
        pa, ch = j["parent"], j["child"]
    elif isinstance(j.get("between"), list) and len(j["between"]) == 2:
        pa, ch = j["between"]
    else:
        pa = ch = None
    name = j.get("name")
    key = name if name else (pair_key(pa, ch) if pa is not None
                             and ch is not None else None)
    return Row(index=i, parent=pa, child=ch, name=name, key=key, data=j)


def _copy_data(v):
    """A copy of loaded YAML data that shares no list, dict or set with
    ``v`` (scalars are immutable and kept)."""
    if isinstance(v, dict):
        return {k: _copy_data(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_copy_data(x) for x in v]
    if isinstance(v, set):
        return set(v)
    return v


class _Anchor:
    """Where one unit of the text starts (the first line of a top-level
    entry, or the ``-`` line of an item of a top-level block list).

    The marks of the unit's nodes are kept relative to it, so a change
    before the unit moves them all by moving the anchor.
    """

    __slots__ = ("pos",)

    def __init__(self, pos):
        self.pos = pos


class _Mark:
    """A node's mark kept relative to its unit's :class:`_Anchor`; it has
    the ``index`` and ``column`` of a PyYAML mark."""

    __slots__ = ("anchor", "column", "rel")

    def __init__(self, anchor, index, column):
        self.anchor = anchor
        self.rel = index - anchor.pos
        self.column = column

    @property
    def index(self):
        return self.anchor.pos + self.rel


@dataclass
class _Entry:
    """One top-level entry as a unit: its anchor, its key in the data and,
    when its value is a block list whose items each start their own line,
    the anchors of those items (else None)."""

    anchor: _Anchor
    key: object
    items: list = None


def _nodes(node):
    """Every node under ``node`` (itself included), each once, and whether
    one was met twice (an alias)."""
    seen, out, stack = set(), [], [node]
    shared = False
    while stack:
        n = stack.pop()
        if id(n) in seen:
            shared = True
            continue
        seen.add(id(n))
        out.append(n)
        if isinstance(n, yaml.MappingNode):
            for k, v in n.value:
                stack += (k, v)
        elif isinstance(n, yaml.SequenceNode):
            stack += n.value
    return out, shared


def _wrap(nodes, anchor, offset):
    """Make the marks of ``nodes`` relative to ``anchor``; a mark at
    ``i`` is at ``offset + i`` of the document's text."""
    for n in nodes:
        n.start_mark = _Mark(anchor, offset + n.start_mark.index,
                             n.start_mark.column)
        n.end_mark = _Mark(anchor, offset + n.end_mark.index,
                           n.end_mark.column)


def _clean_bol(text, i):
    """The start of the line holding ``i`` when only indentation comes
    before ``i`` on it, else None."""
    bol = text.rfind("\n", 0, i) + 1
    return bol if not text[bol:i].strip(" ") else None


def _plan_entry(text, k, v, key, offset):
    """The :class:`_Entry` of the entry ``k: v`` (marks not yet wrapped;
    ``offset`` added to them), with its nodes' marks wrapped; None when
    its key does not start its line or it holds an alias."""
    start = _clean_bol(text, offset + k.start_mark.index)
    if start is None:
        return None
    items = None
    item_nodes = []
    if isinstance(v, yaml.SequenceNode) and not _is_flow(v) and v.value:
        items = []
        for it in v.value:
            dash = text.rindex("-", 0, offset + it.start_mark.index)
            bol = _clean_bol(text, dash)
            if bol is None:
                items = None
                break
            items.append(_Anchor(bol))
    entry = _Entry(_Anchor(start), key, items)
    if items is None:
        nodes, shared = _nodes(v)
        nodes.append(k)
    else:
        nodes, shared = [k, v], False
        for it, anchor in zip(v.value, items):
            item_nodes.append((_nodes(it), anchor))
            shared = shared or item_nodes[-1][0][1]
    if shared or _nodes(k)[1]:
        return None
    _wrap(nodes, entry.anchor, offset)
    for (inner, _), anchor in item_nodes:
        _wrap(inner, anchor, offset)
    return entry


def _same_key(a, b):
    return type(a) is type(b) and a == b


def _read_fragment(text):
    """``(node, data)`` of a part of a joints.yaml, or None when it does
    not read (the whole text is then read, and reports the error with
    the file's own line numbers)."""
    try:
        node = compose(text)
        data = read_yaml(text, lambda loader: loader.get_single_data())[0]
    except (yaml.YAMLError, ConfigError):
        return None
    return node, data


def _atomic(method):
    """Make a public edit all or nothing: when it raises, the document is
    put back to the text it had before (a step that already changed the
    text is undone)."""
    @functools.wraps(method)
    def edit(self, *args, **kwargs):
        if self._editing:
            return method(self, *args, **kwargs)
        before = self._text
        self._editing = True
        done = False
        try:
            result = method(self, *args, **kwargs)
            done = True
            return result
        finally:
            self._editing = False
            if not done and self._text != before:
                self._set_text(before)
    edit.atomic = True
    return edit


class JointsDoc:
    """A joint config's text with structural, minimal-splice edits.

    Parameters
    ----------
    text : str
        The joints.yaml text.

    Raises
    ------
    JointsDocError
        The text is not YAML, or its root is not a block mapping.
    ConfigError
        A mapping repeats a key (:func:`sw2robot.exporter.jointcfg.loads`;
        YAML would keep only the last one, so an edit of the first would
        silently do nothing).
    """

    def __init__(self, text):
        self._editing = False
        self._set_text(text)

    @classmethod
    def parse(cls, text):
        """Read ``text``; see :class:`JointsDoc`."""
        return cls(text)

    # -- state ---------------------------------------------------------------
    @property
    def text(self):
        """The current text (byte-identical to the input until an edit)."""
        return self._text

    @property
    def data(self):
        """The current text as :func:`sw2robot.exporter.jointcfg.loads`
        reads it (``{}`` for an empty document); a copy, so changing it
        does not change the document."""
        return _copy_data(self._data)

    def _set_text(self, text):
        """Read the whole ``text`` and make it the current state."""
        try:
            root = compose(text)
        except yaml.YAMLError as e:
            raise JointsDocError(f"invalid joints.yaml: {e}") from e
        if root is not None:
            if not isinstance(root, yaml.MappingNode):
                raise JointsDocError(
                    "invalid joints.yaml: document root must be a mapping")
            if _is_flow(root):
                raise JointsDocError(
                    "joints.yaml written as one flow mapping cannot be "
                    "edited; write it in block style")
        # The data is read from the text again, not built from ``root``:
        # PyYAML's ``flatten_mapping`` rewrites a mapping node in place when
        # it holds a merge key (``<<: *name``), so the merged pairs, whose
        # marks lie in the anchor's text, would join the row's node and the
        # next edit of that row would be written into the anchor.
        data = loads(text)    # refuses a duplicate key
        self._text = text
        self._root = root
        self._data = data
        self._units = self._plan(text, root, data)
        self._derived()

    def _derived(self):
        """What follows from the text and the node tree."""
        self._nl = "\r\n" if "\r\n" in self._text else "\n"
        off = _seq_offset(self._root)
        self._seq_off = _DEFAULT_SEQ_OFFSET if off is None else off

    @staticmethod
    def _plan(text, root, data):
        """The units of a document just read (:class:`_Entry` per
        top-level entry), its marks made relative to them; None when a
        change must always be read with the whole text (no block mapping
        at the root, a merge key or an alias, a key not starting its
        line)."""
        if not isinstance(root, yaml.MappingNode) or not root.value \
                or not isinstance(data, dict) \
                or len(data) != len(root.value) \
                or any(k.tag == _MERGE_TAG for k, _v in root.value) \
                or _nodes(root)[1]:
            return None
        units = []
        for (k, v), key in zip(root.value, data):
            entry = _plan_entry(text, k, v, key, 0)
            if entry is None:
                return None
            units.append(entry)
        # the root's own marks: its start never moves (no change reaches
        # above its first unit without a full read), its end is the end
        units.append(_Anchor(len(text)))
        root.start_mark = _Mark(_Anchor(0), root.start_mark.index,
                                root.start_mark.column)
        root.end_mark = _Mark(units[-1], root.end_mark.index,
                              root.end_mark.column)
        return units

    def _splice(self, edits):
        """Apply ``[(start, end, new_text), ...]`` (non-overlapping) and
        read the result: in the units the edits fall in when they can be
        read alone (:meth:`_splice_units`), else the whole text."""
        text = self._text
        for start, end, new in sorted(edits, key=lambda e: e[0], reverse=True):
            text = text[:start] + new + text[end:]
        if text != self._text and not self._splice_units(edits, text):
            self._set_text(text)

    # -- units -----------------------------------------------------------------
    def _entry_end(self, j):
        k, v = self._root.value[j]
        return self._eol(max(self._content_end(k), self._content_end(v)) - 1)

    def _unit_at(self, start, end):
        """``(j, i)`` of the unit holding ``text[start:end]``: item ``i``
        of top-level entry ``j``, or ``i`` None for the entry itself; None
        when no unit holds it.  A position where one unit ends and the
        next starts belongs to the first."""
        for j, entry in enumerate(self._units[:-1]):
            if start < entry.anchor.pos:
                return None
            if end > self._entry_end(j):
                continue
            if entry.items is not None:
                at = bisect.bisect_left([a.pos for a in entry.items], start)
                for i in (at - 1, at):
                    if 0 <= i < len(entry.items) \
                            and entry.items[i].pos <= start \
                            and end <= self._unit_span(j, i)[1]:
                        return j, i
            return j, None
        return None

    def _unit_span(self, j, i):
        if i is None:
            return self._units[j].anchor.pos, self._entry_end(j)
        item = self._root.value[j][1].value[i]
        return (self._units[j].items[i].pos,
                self._eol(self._content_end(item) - 1))

    def _splice_units(self, edits, text):
        """Take the edits that made ``text`` by reading only the units
        they fall in; False (nothing changed) when that cannot be shown to
        read as the whole text would.

        A unit's lines read alone as in the file when they still start
        and end whole lines, read as exactly one entry (or item) at the
        unit's column with its key, and hold no alias: block YAML closes
        every node inside its own indentation, and the lines after the
        unit start at the unit's column or left of it.
        """
        if self._units is None:
            return False
        groups = {}
        for start, end, new in edits:
            unit = self._unit_at(start, end)
            if unit is None:
                return False
            groups.setdefault(unit, 0)
            groups[unit] += len(new) - (end - start)
        if any((j, None) in groups for j, i in groups if i is not None):
            return False                      # an entry and one of its items
        order = sorted(groups, key=lambda u: self._unit_span(*u)[0])
        shift, reads = 0, []
        for j, i in order:
            start, end = self._unit_span(j, i)
            start, end = start + shift, end + shift + groups[(j, i)]
            shift += groups[(j, i)]
            if end < len(text) and not text.endswith("\n", 0, end):
                return False
            got = self._read_unit(j, i, text, start, end)
            if got is None:
                return False
            reads.append(got)
        self._commit_units(order, groups, reads, text)
        return True

    def _read_unit(self, j, i, text, start, end):
        """The unit ``(j, i)`` read from ``text[start:end]``, its marks
        made relative to its anchors (see :meth:`_splice_units`), or None
        when it does not read as one."""
        got = _read_fragment(text[start:end])
        if got is None:
            return None
        node, data = got
        if i is not None:
            seq = self._root.value[j][1]
            if not isinstance(node, yaml.SequenceNode) or _is_flow(node) \
                    or len(node.value) != 1 \
                    or node.start_mark.column != seq.start_mark.column \
                    or not isinstance(data, list) or len(data) != 1:
                return None
            item = node.value[0]
            nodes, shared = _nodes(item)
            dash = text.rindex("-", 0, start + item.start_mark.index)
            bol = _clean_bol(text, dash)
            if shared or bol is None:
                return None
            return nodes, bol, start, data[0]
        if not isinstance(node, yaml.MappingNode) or _is_flow(node) \
                or len(node.value) != 1 \
                or node.start_mark.column != self._root.start_mark.column \
                or not isinstance(data, dict) or len(data) != 1:
            return None
        (k, v), (key, value) = node.value[0], next(iter(data.items()))
        if k.tag == _MERGE_TAG or not _same_key(key, self._units[j].key):
            return None
        entry = _plan_entry(text, k, v, key, start)
        if entry is None:
            return None
        return entry, (k, v), value

    def _commit_units(self, order, groups, reads, text):
        """Put the units read by :meth:`_read_unit` in place and move the
        anchors after each by its change."""
        edited = {}
        for j, i in order:
            anchor = (self._units[j].anchor if i is None
                      else self._units[j].items[i])
            edited[id(anchor)] = groups[(j, i)]
        shift = 0
        for entry in self._units[:-1]:
            for anchor in [entry.anchor, *(entry.items or ())]:
                anchor.pos += shift
                shift += edited.get(id(anchor), 0)
        self._units[-1].pos += shift
        data = dict(self._data)
        for (j, i), got in zip(order, reads):
            entry = self._units[j]
            if i is not None:
                nodes, bol, start, value = got
                anchor = entry.items[i]
                anchor.pos = bol
                _wrap(nodes, anchor, start)
                seq = self._root.value[j][1]
                seq.value[i] = nodes[0]
                seq.end_mark.rel += groups[(j, i)]
                rows = data[entry.key]
                if rows is self._data[entry.key]:
                    rows = data[entry.key] = list(rows)
                rows[i] = value
            else:
                # only the entry's own nodes hold its anchors
                new, pair, value = got
                self._units[j] = new
                self._root.value[j] = pair
                data[entry.key] = value
        self._text = text
        self._data = data
        self._derived()

    # -- text geometry ---------------------------------------------------------
    def _bol(self, i):
        return self._text.rfind("\n", 0, i) + 1

    def _eol(self, i):
        """Index just after the newline of the line holding ``i``."""
        j = self._text.find("\n", i)
        return len(self._text) if j < 0 else j + 1

    def _eol_bare(self, i):
        """Index of the line break of the line holding ``i`` (or the end)."""
        j = self._text.find("\n", i)
        if j < 0:
            return len(self._text)
        return j - 1 if j > 0 and self._text[j - 1] == "\r" else j

    def _content_end(self, node):
        """End of the last character that belongs to ``node``'s value
        (block collections end where their last scalar ends, not at the
        next token PyYAML's mark points to)."""
        if isinstance(node, yaml.ScalarNode):
            idx = node.end_mark.index
            if node.style in ("|", ">"):
                while idx > node.start_mark.index \
                        and self._text[idx - 1] in " \t\r\n":
                    idx -= 1
            return idx
        if _is_flow(node) or not node.value:
            return node.end_mark.index
        if isinstance(node, yaml.MappingNode):
            k, v = node.value[-1]
            return max(self._content_end(k), self._content_end(v))
        return self._content_end(node.value[-1])

    def _colon_end(self, key_node):
        """Index just after the ``:`` that follows ``key_node``."""
        i = self._text.index(":", self._content_end(key_node))
        return i + 1

    def _join(self, lines):
        return self._nl.join(lines)

    # -- paths -------------------------------------------------------------------
    @staticmethod
    def _key_index(mnode, key):
        key = str(key)
        for i, (k, _v) in enumerate(mnode.value):
            if isinstance(k, yaml.ScalarNode) and k.value == key:
                return i
        return None

    def _node(self, path):
        node = self._root
        for p in path:
            if isinstance(node, yaml.MappingNode):
                i = self._key_index(node, p)
                if i is None:
                    return None
                node = node.value[i][1]
            elif isinstance(node, yaml.SequenceNode) and isinstance(p, int):
                if not -len(node.value) <= p < len(node.value):
                    return None
                node = node.value[p]
            else:
                return None
        return node

    def get(self, path, default=None):
        """The data at ``path`` (keys and list indexes), or ``default``.

        Parameters
        ----------
        path : tuple
            Mapping keys (matched as text, however they are quoted) and
            list indexes from the top level down.
        default : object
            Returned when the path does not exist.

        Returns
        -------
        object
            The value as :func:`yaml.safe_load` reads it (a copy).
        """
        return _copy_data(self._get(path, default))

    def _get(self, path, default=None):
        """:meth:`get` without the copy, for this class's own reading."""
        cur = self._data
        for p in path:
            if isinstance(cur, dict):
                hit = [k for k in cur if str(k) == str(p)]
                if not hit:
                    return default
                cur = cur[hit[0]]
            elif isinstance(cur, list) and isinstance(p, int):
                if not -len(cur) <= p < len(cur):
                    return default
                cur = cur[p]
            else:
                return default
        return cur

    def has(self, path):
        """Whether ``path`` exists."""
        return self._node(tuple(path)) is not None

    def line_span(self, path):
        """The lines an entry or list item occupies.

        Parameters
        ----------
        path : tuple
            The entry's path (a row: ``("joints", i)``).

        Returns
        -------
        tuple of (int, int)
            0-based first and last line: from its key (or the line of its
            ``-``) to the line its value ends on.
        """
        path = tuple(path)
        parent, i = self._parent(path)
        if isinstance(parent, yaml.MappingNode):
            k, v = parent.value[i]
            start = k.start_mark.index
            end = max(self._content_end(k), self._content_end(v))
        else:
            v = parent.value[i]
            start = v.start_mark.index
            end = self._content_end(v)
        first = self._text.count("\n", 0, start)
        last = self._text.count("\n", 0, max(end - 1, start))
        return first, last

    def _parent(self, path):
        """``(parent node, index in it)`` of ``path``; JointsDocError when
        the path does not exist."""
        path = tuple(path)
        if not path:
            raise JointsDocError("empty path")
        parent = self._node(path[:-1])
        last = path[-1]
        if isinstance(parent, yaml.MappingNode):
            i = self._key_index(parent, last)
        elif isinstance(parent, yaml.SequenceNode) and isinstance(last, int):
            i = last if last >= 0 else len(parent.value) + last
            if not 0 <= i < len(parent.value):
                i = None
        else:
            i = None
        if i is None:
            raise JointsDocError(f"no {'.'.join(str(p) for p in path)} in "
                                 f"joints.yaml")
        return parent, i

    # -- primitives ----------------------------------------------------------
    @_atomic
    def delete(self, path):
        """Remove the mapping entry or list item at ``path``.

        The entry's lines go, nested lines and comments inside it with
        them; comments above or below it stay.  A nested mapping or list
        that loses its last entry becomes ``{}`` / ``[]`` (the top-level
        mapping just loses the key).

        Parameters
        ----------
        path : tuple
            The entry's path.

        Raises
        ------
        JointsDocError
            The path does not exist.
        """
        path = tuple(path)
        parent, i = self._parent(path)
        if len(parent.value) == 1 and len(path) > 1:
            empty = {} if isinstance(parent, yaml.MappingNode) else []
            self.replace_value(path[:-1], empty)
            return
        if _is_flow(parent):
            self._delete_flow(parent, i)
        elif isinstance(parent, yaml.MappingNode):
            k, v = parent.value[i]
            self._delete_block(parent, i, k.start_mark.index,
                               max(self._content_end(k), self._content_end(v)))
        else:
            v = parent.value[i]
            dash = self._text.rindex("-", 0, v.start_mark.index)
            self._delete_block(parent, i, dash, self._content_end(v))

    def _delete_block(self, parent, i, start, end):
        text = self._text
        line = self._bol(start)
        if text[line:start].strip():
            # the first key of a list item, on the `- ` line: pull the next
            # key up onto that line
            if isinstance(parent, yaml.MappingNode):
                nxt = parent.value[i + 1][0].start_mark.index
            else:
                nxt = parent.value[i + 1].start_mark.index
            self._splice([(start, nxt, "")])
            return
        stop = self._eol(max(end - 1, start))
        if stop == len(text) and not text.endswith("\n") and line > 0:
            line -= 2 if text[line - 2:line] == "\r\n" else 1
        self._splice([(line, stop, "")])

    def _delete_flow(self, parent, i):
        items = parent.value
        if isinstance(parent, yaml.MappingNode):
            start = items[i][0].start_mark.index
            end = self._content_end(items[i][1])
            prev_end = self._content_end(items[i - 1][1]) if i else None
            next_start = (items[i + 1][0].start_mark.index
                          if i + 1 < len(items) else None)
        else:
            start = items[i].start_mark.index
            end = self._content_end(items[i])
            prev_end = self._content_end(items[i - 1]) if i else None
            next_start = (items[i + 1].start_mark.index
                          if i + 1 < len(items) else None)
        if next_start is not None:
            self._splice([(start, next_start, "")])
        else:
            self._splice([(prev_end, end, "")])

    @_atomic
    def replace_value(self, path, value):
        """Replace the whole value at ``path`` with ``value``.

        A scalar or flow value is spliced in place (a trailing comment on
        the line stays); a block value is rewritten at the entry's indent.
        The new value is written in flow style where the old one was, else
        as a block (lists of scalars in flow style).  Use :meth:`set_value`
        to touch only what differs.

        Parameters
        ----------
        path : tuple
            The value's path; it must exist.
        value : object
            The new value (data, :class:`Raw` or :class:`Flow`).
        """
        path = tuple(path)
        parent, i = self._parent(path)
        if isinstance(parent, yaml.MappingNode):
            k, v = parent.value[i]
            key_col = k.start_mark.column
            colon = self._colon_end(k)
        else:
            k, v = None, parent.value[i]
            key_col = None
            colon = None
        in_flow = _is_flow(parent)
        inline = _inline_text(value, prefer_flow=in_flow or _is_flow(v))
        if inline is not None:
            if _is_empty_scalar(v) and colon is not None:
                self._splice([(colon, colon, " " + inline)])
            elif isinstance(v, yaml.ScalarNode) or _is_flow(v):
                self._splice([(v.start_mark.index, self._content_end(v),
                               inline)])
            else:
                # block collection -> one line after the key's colon
                end = self._eol_bare(self._content_end(v) - 1)
                if colon is None:
                    self._splice([(v.start_mark.index, end, inline)])
                    return
                # keep a comment on the key line, after the new value
                tail = self._text[colon:self._eol_bare(colon)]
                keep = tail if tail.strip().startswith("#") else ""
                self._splice([(colon, end, " " + inline + keep)])
            return
        if k is None:
            # a list item becoming a block collection: re-insert it
            self.delete(path)
            self.insert_item(path[:-1], path[-1], value)
            return
        lines = _render_block_value(value, key_col, self._seq_off)
        block = self._join(lines)
        if isinstance(v, yaml.ScalarNode) or _is_flow(v):
            # drop the inline value, keep the line's comment, add the block
            ce = self._content_end(v)
            line_end = self._eol_bare(ce)
            tail = self._text[max(ce, colon):line_end]
            new = tail.rstrip() if tail.strip() else ""
            if new and not new.startswith((" ", "\t")):
                new = " " + new
            self._splice([(colon, line_end, new + self._nl + block)])
        else:
            first = self._eol(colon)
            end = self._eol_bare(self._content_end(v) - 1)
            self._splice([(first, end, block)])

    @_atomic
    def insert_entry(self, path, key, value, after=None, at="end"):
        """Add ``key: value`` to the mapping at ``path``.

        Parameters
        ----------
        path : tuple
            The mapping's path (``()`` for the top level).  A missing or
            empty (``key:`` / ``{}``) value there becomes a mapping.
        key : str
            The new key; JointsDocError when the mapping has it already.
        value : object
            Its value.
        after : str or sequence of str, optional
            Put the entry right after this key (with several, after the one
            that comes last in the file).  Keys the mapping does not have
            are ignored; with none of them present ``at`` decides.
        at : {"end", "start"}
            Where the entry goes without ``after``.  A new top-level entry
            at the start goes above the comment lines directly over the
            first key (the file's header).
        """
        path = tuple(path)
        node = self._node(path) if path else self._root
        if node is None and path:
            self.insert_entry(path[:-1], path[-1], {key: value})
            return
        if node is None:                       # empty document
            lines = _render_entry(key, value, 0, self._seq_off)
            text = self._text
            sep = "" if not text or text.endswith("\n") else self._nl
            self._splice([(len(text), len(text),
                           sep + self._join(lines) + self._nl)])
            return
        if not isinstance(node, yaml.MappingNode):
            if isinstance(node, yaml.ScalarNode) \
                    and node.tag.endswith(":null"):
                self.replace_value(path, {key: value})
                return
            raise JointsDocError(
                f"{'.'.join(map(str, path))} is not a mapping")
        if self._key_index(node, key) is not None:
            raise JointsDocError(
                f"{'.'.join(map(str, (*path, key)))} exists already")
        anchor = None
        if after is not None:
            names = [after] if isinstance(after, str) else list(after)
            idx = [self._key_index(node, a) for a in names]
            idx = [i for i in idx if i is not None]
            if idx:
                anchor = max(idx)
        if _is_flow(node):
            self._insert_flow(node, f"{_key_text(key)}: {_flow_text(value)}",
                              anchor, at)
            return
        if not node.value:
            self.replace_value(path, {key: value})
            return
        col = node.start_mark.column
        lines = _render_entry(key, value, col, self._seq_off)
        if anchor is None and at == "start":
            self._insert_block_start(node, lines, top=not path)
            return
        if anchor is None:
            anchor = len(node.value) - 1
        k, v = node.value[anchor]
        self._insert_lines_after(max(self._content_end(k),
                                     self._content_end(v)), lines)

    def _insert_lines_after(self, content_end, lines):
        text = self._text
        at = self._eol(content_end - 1)
        if at == len(text) and not text.endswith("\n"):
            self._splice([(at, at, self._nl + self._join(lines))])
        else:
            self._splice([(at, at, self._join(lines) + self._nl)])

    def _insert_block_start(self, node, lines, top):
        first = node.value[0][0] if isinstance(node, yaml.MappingNode) \
            else node.value[0]
        start = first.start_mark.index
        line = self._bol(start)
        prefix = self._text[line:start]
        if prefix.strip():
            # the `- ` line of a list item: the new key takes its place
            col = first.start_mark.column
            parts = [lines[0][col:], *lines[1:]]
            self._splice([(start, start,
                           self._join(parts) + self._nl + " " * col)])
            return
        if top:
            # keep the header comment directly above the first key on top
            while line > 0:
                prev = self._bol(line - 1)
                if not self._text[prev:line].lstrip().startswith("#"):
                    break
                line = prev
        self._splice([(line, line, self._join(lines) + self._nl)])

    def _insert_flow(self, node, item_text, anchor, at):
        items = node.value
        if not items:
            at_i = node.start_mark.index + 1
            self._splice([(at_i, at_i, item_text)])
            return

        def end_of(j):
            it = items[j]
            if isinstance(node, yaml.MappingNode):
                return max(self._content_end(it[0]), self._content_end(it[1]))
            return self._content_end(it)

        if anchor is None and at == "start":
            first = items[0][0] if isinstance(node, yaml.MappingNode) \
                else items[0]
            s = first.start_mark.index
            self._splice([(s, s, item_text + ", ")])
            return
        j = len(items) - 1 if anchor is None else anchor
        e = end_of(j)
        self._splice([(e, e, ", " + item_text)])

    @_atomic
    def insert_item(self, path, index, value):
        """Insert ``value`` into the list at ``path`` before ``index``
        (``len`` or None appends).

        Parameters
        ----------
        path : tuple
            The list's path.  A missing key, or an empty value there,
            becomes a list.
        index : int or None
            Position of the new item.
        value : object
            The item.
        """
        path = tuple(path)
        node = self._node(path)
        if node is None:
            if len(path) == 1:
                self.insert_entry((), path[0], [value])
                return
            self.insert_entry(path[:-1], path[-1], [value])
            return
        if not isinstance(node, yaml.SequenceNode):
            if isinstance(node, yaml.ScalarNode) \
                    and node.tag.endswith(":null"):
                self.replace_value(path, [value])
                return
            raise JointsDocError(f"{'.'.join(map(str, path))} is not a list")
        n = len(node.value)
        if index is None or index > n:
            index = n
        if index < 0:
            index = max(0, n + index)
        if _is_flow(node):
            text = _flow_text(value)
            self._insert_flow(node, text, index - 1 if index else None,
                              "start" if index == 0 else "end")
            return
        if not n:
            self.replace_value(path, [value])
            return
        dash_col = node.start_mark.column
        lines = _render_item(value, dash_col, self._seq_off)
        if index == 0:
            line = self._bol(node.value[0].start_mark.index)
            if self._text[line:line + dash_col].strip():
                raise JointsDocError("cannot insert before a list item that "
                                     "shares its line")
            self._splice([(line, line, self._join(lines) + self._nl)])
            return
        self._insert_lines_after(self._content_end(node.value[index - 1]),
                                 lines)

    @_atomic
    def set_value(self, path, value, after=None, at="end"):
        """Make the value at ``path`` equal ``value``, touching only what
        differs.

        Equal data leaves the text as it is (``1.57`` stays ``1.57`` when
        1.57 is asked for).  A mapping is updated entry by entry (new keys
        at its end, missing ones removed); a list item by item when the
        lengths match, else by removing and appending items when the kept
        ones keep their order, else replaced whole.  A missing key is
        inserted (see :meth:`insert_entry` for ``after`` / ``at``),
        creating the mappings above it.

        Parameters
        ----------
        path : tuple
            Where the value goes.
        value : object
            The value (data, :class:`Raw`, :class:`Flow`).
        after : str or sequence of str, optional
            For a new key: the key(s) to put it after.
        at : {"end", "start"}
            For a new key without ``after``: where it goes.
        """
        path = tuple(path)
        node = self._node(path)
        if node is None:
            if len(path) > 1 and self._node(path[:-1]) is None:
                self.set_value(path[:-1], {path[-1]: value}, after=after,
                               at=at)
                return
            parent = self._node(path[:-1]) if len(path) > 1 else self._root
            if isinstance(parent, yaml.SequenceNode):
                raise JointsDocError(
                    f"no item {path[-1]} in {'.'.join(map(str, path[:-1]))}")
            self.insert_entry(path[:-1], path[-1], value, after=after, at=at)
            return
        cur = self._get(path)
        want = _plain(value)
        if _same(cur, want):
            return
        inner = value.value if isinstance(value, Flow) else value
        if isinstance(inner, dict) and isinstance(node, yaml.MappingNode) \
                and node.value and inner:
            keys = {str(k) for k in inner}
            for k, v in inner.items():
                self.set_value((*path, k), v)
            for k in [str(k) for k in cur if str(k) not in keys]:
                self.delete((*path, k))
            return
        if isinstance(inner, (list, tuple)) \
                and isinstance(node, yaml.SequenceNode) \
                and node.value and inner:
            inner = list(inner)
            if len(inner) == len(cur):
                for i, v in enumerate(inner):
                    self.set_value((*path, i), v)
                return
            if self._list_by_edits(path, cur, inner):
                return
        self.replace_value(path, value)

    def _list_by_edits(self, path, cur, new):
        """Turn the list ``cur`` into ``new`` by removing items and
        appending items, when that gives ``new``; False otherwise."""
        plain_new = [_plain(x) for x in new]
        kept_idx = []
        j = 0
        for i, x in enumerate(cur):
            if j < len(plain_new) and _same(x, plain_new[j]):
                kept_idx.append(i)
                j += 1
        if not kept_idx:
            return False
        for x in new[j:]:
            self.insert_item(path, None, x)
        for i in sorted(set(range(len(cur))) - set(kept_idx), reverse=True):
            self.delete((*path, i))
        return True

    @_atomic
    def append_item(self, path, value):
        """Append ``value`` to the list at ``path`` (created when absent).

        Parameters
        ----------
        path : tuple
            The list's path.
        value : object
            The new item.
        """
        self.insert_item(path, None, value)

    @_atomic
    def remove_item(self, path, index):
        """Remove item ``index`` of the list at ``path``.

        Parameters
        ----------
        path : tuple
            The list's path.
        index : int
            The item.
        """
        self.delete((*tuple(path), index))

    # -- top-level sections ----------------------------------------------------
    @_atomic
    def set_section(self, section, value, at="end", uncomment=False):
        """Set the top-level ``section:`` to ``value`` (None removes it).

        Only what differs is rewritten (see :meth:`set_value`).  A new
        section goes after the last top-level entry (``at="end"``, before a
        trailing comment block) or above the first one (``"start"``).

        Parameters
        ----------
        section : str
            The top-level key.
        value : object
            Its value, or None to remove it.
        at : {"end", "start"}
            Where a new section goes.
        uncomment : bool
            For a new section: when the file has a commented-out entry for
            it (a column-0 ``# section: ...`` line outside every top-level
            entry, as the template writes ``# root_link_name: base_link``),
            that line becomes the entry instead.  The first such line is
            used; ``at`` applies when there is none.
        """
        if value is None:
            self.remove_section(section)
            return
        if uncomment and not self.has((section,)):
            span = self._commented_entry(section)
            if span is not None:
                lines = _render_entry(section, value, 0, self._seq_off)
                self._splice([(span[0], span[1], self._join(lines))])
                return
        self.set_value((section,), value, at=at)

    def _commented_entry(self, section):
        """``(start, end)`` of the first column-0 ``# section: ...`` line
        that lies outside every top-level entry (its line break excluded),
        or None."""
        taken = []
        if self._root is not None:
            for k, v in self._root.value:
                taken.append((self._bol(k.start_mark.index),
                              max(self._content_end(k), self._content_end(v))))
        pat = re.compile(r"#[ \t]*" + re.escape(str(section)) + r"[ \t]*:")
        text = self._text
        pos = 0
        while pos < len(text):
            nxt = self._eol(pos)
            if pat.match(text, pos) \
                    and not any(s <= pos < e for s, e in taken):
                return pos, self._eol_bare(pos)
            pos = nxt
        return None

    @_atomic
    def remove_section(self, section):
        """Remove the top-level ``section:`` and its block, if present."""
        if self.has((section,)):
            self.delete((section,))

    @_atomic
    def set_map_entry(self, section, key, value, at="end"):
        """Set ``section: {key: value}``, keeping the section's other
        entries; the section is created when absent.

        Parameters
        ----------
        section : str
            The top-level mapping (``joint_names``, ``colors`` ...).
        key : str
            The entry; matched however it is quoted, written quoted only
            when it needs it.
        value : object
            The entry's value.
        at : {"end", "start"}
            Where a new section goes.
        """
        if not self.has((section,)):
            self.insert_entry((), section, {key: value}, at=at)
            return
        self.set_value((section, key), value)

    @_atomic
    def remove_map_entry(self, section, key):
        """Remove ``key`` from the top-level mapping ``section``; the
        section goes when it is left empty.

        Returns
        -------
        bool
            Whether the entry was there.
        """
        if not self.has((section, key)):
            return False
        node = self._node((section,))
        if len(node.value) == 1:
            self.delete((section,))
        else:
            self.delete((section, key))
        return True

    @_atomic
    def set_list(self, section, items, at="end"):
        """Set the top-level list ``section:`` to ``items``; an empty list
        removes the section.  Kept items keep their lines; a flow list
        stays a flow list.

        Parameters
        ----------
        section : str
            The top-level key.
        items : sequence
            The new items.
        at : {"end", "start"}
            Where a new section goes.
        """
        items = list(items)
        if not items:
            self.remove_section(section)
            return
        self.set_value((section,), items, at=at)

    @_atomic
    def update_list(self, section, add=(), remove=(), clear=False, at="end"):
        """Add / remove names in a top-level list of strings (``mass_only``,
        ``frame_only``, ``exclude`` ...).

        A name in ``add`` or ``remove`` is first taken out; the ``add`` ones
        are then appended in order.  The section goes when it ends up
        empty.

        Parameters
        ----------
        section : str
            The top-level key.
        add, remove : sequence of str
            Names to append / take out.
        clear : bool
            Empty the list (``add`` is ignored).
        at : {"end", "start"}
            Where a new section goes.

        Returns
        -------
        list of str
            The resulting members.
        """
        old = self._get((section,))
        old = [str(x) for x in old] if isinstance(old, list) else []
        drop = {str(x) for x in add} | {str(x) for x in remove}
        new = [] if clear else [x for x in old if x not in drop] \
            + [str(x) for x in add]
        if new != old:
            self.set_list(section, new, at=at)
        return new

    @_atomic
    def append_list_item(self, section, item, at="end"):
        """Append ``item`` to the top-level list ``section`` (created when
        absent, at ``at``)."""
        if not self.has((section,)):
            self.insert_entry((), section, [item], at=at)
            return
        self.append_item((section,), item)

    @_atomic
    def remove_list_item(self, section, index):
        """Remove item ``index`` of the top-level list ``section``; the
        section goes when it is left empty.

        Returns
        -------
        bool
            Whether there was such an item.
        """
        node = self._node((section,))
        if not isinstance(node, yaml.SequenceNode) \
                or not -len(node.value) <= index < len(node.value):
            return False
        if len(node.value) == 1:
            self.delete((section,))
        else:
            self.delete((section, index))
        return True

    # -- joint rows ------------------------------------------------------------
    def rows(self):
        """Every entry of ``joints:``, in file order.

        Returns
        -------
        list of Row
            Their ``data`` are copies: changing one does not change the
            document.
        """
        return self._rows(copy=True)

    def _rows(self, copy=False):
        """:meth:`rows`; ``copy`` False shares the data with the
        document, for this class's own reading."""
        rows = self._get((JOINTS_KEY,)) or []
        return [_row_of(i, _copy_data(j) if copy else j)
                for i, j in enumerate(rows)]

    def row(self, child=None, key=None):
        """The row whose ``child`` and/or key match.

        Parameters
        ----------
        child : str, optional
            The row's child.
        key : str, optional
            The row's ``name:``, or ``parent__child`` for a row without one.

        Returns
        -------
        Row or None
            The last matching row (the one the build reads last), or None.
        """
        hit = None
        for r in self._rows():
            if child is not None and str(r.child) != str(child):
                continue
            if key is not None and str(key) != str(r.key):
                continue
            if child is None and key is None:
                continue
            hit = r
        return None if hit is None else self.row_at(hit.index)

    @_atomic
    def add_row(self, parent, child, jtype="fixed"):
        """Append the row ``parent -> child`` of type ``jtype`` to
        ``joints:`` and return it.  No axis is written: the build takes the
        one the CAD gives the pair, as for any row without ``axis_dir``.

        Returns
        -------
        Row
        """
        self.append_list_item(JOINTS_KEY, {"parent": str(parent),
                                           "child": str(child),
                                           "type": str(jtype)})
        return self.row_at(len(self._get((JOINTS_KEY,))) - 1)

    def row_at(self, index):
        """Row ``index`` of ``joints:`` (its data a copy), or None.

        Parameters
        ----------
        index : int

        Returns
        -------
        Row or None
        """
        rows = self._get((JOINTS_KEY,))
        if not isinstance(rows, list) or not 0 <= index < len(rows):
            return None
        return _row_of(index, _copy_data(rows[index]))

    def _ri(self, row):
        i = row.index if isinstance(row, Row) else int(row)
        rows = self._get((JOINTS_KEY,))
        if not isinstance(rows, list) or not 0 <= i < len(rows) \
                or not isinstance(rows[i], dict):
            raise JointsDocError(f"no joint row {i}")
        return (JOINTS_KEY, i)

    @_atomic
    def set_row_value(self, row, key, value, after=None):
        """Set ``key: value`` on a row (see :meth:`set_value`)."""
        self.set_value((*self._ri(row), key), value, after=after)

    @_atomic
    def remove_row_key(self, row, key):
        """Remove ``key`` from a row; returns whether it was there."""
        p = (*self._ri(row), key)
        if not self.has(p):
            return False
        self.delete(p)
        return True

    def _last_present(self, path, keys):
        """The key of ``keys`` that comes last in the row at ``path``."""
        node = self._node(path)
        best = None
        for k in keys:
            i = self._key_index(node, k)
            if i is not None and (best is None or i > best[0]):
                best = (i, k)
        return None if best is None else best[1]

    @_atomic
    def set_limits(self, row, lower, upper):
        """Give a row exactly one ``lower:`` / ``upper:`` pair.

        When the row has both keys their values are replaced where they
        are (a ``mimic:`` block between them and ``type:`` included, and a
        comment after them kept).  Otherwise the one present is removed
        and the pair goes right under ``type:``.  Values are written like
        ``-1.57000``.

        Parameters
        ----------
        row : Row or int
            The row.
        lower, upper : float
            The range (rad or m).
        """
        p = self._ri(row)
        lo = format_number(lower, LIMIT_FORMAT)
        up = format_number(upper, LIMIT_FORMAT)
        if self.has((*p, "lower")) and self.has((*p, "upper")):
            self.set_value((*p, "lower"), lo)
            self.set_value((*p, "upper"), up)
            return
        for k in ("lower", "upper"):
            if self.has((*p, k)):
                self.delete((*p, k))
        self.insert_entry(p, "lower", lo,
                          after=("type", "child", "between", "parent"))
        self.insert_entry(p, "upper", up, after="lower")

    @_atomic
    def clear_limits(self, row):
        """Remove a row's ``lower:`` / ``upper:``, wherever they are."""
        p = self._ri(row)
        for k in ("lower", "upper"):
            if self.has((*p, k)):
                self.delete((*p, k))

    @_atomic
    def set_type(self, row, jtype):
        """Set a row's ``type:`` (its inline comment kept); a row without
        one gets it after ``child:``."""
        self.set_value((*self._ri(row), "type"), str(jtype),
                       after=("child", "between", "parent"))

    @_atomic
    def set_mimic(self, row, joint, multiplier, offset, poly=None):
        """Make a row follow ``joint``.

        An existing ``mimic:`` (block or flow) is updated in place; a new
        one is a block after the row's ``type:`` / limits.

        Parameters
        ----------
        row : Row or int
            The row.
        joint : str
            The driver's joint key (``parent__child`` or its ``name:``).
        multiplier, offset : float
            ``q = multiplier * q_driver + offset`` (written with ``:g``).
        poly : sequence of float, optional
            Polynomial coefficients, highest power first; None removes an
            existing ``poly``.
        """
        p = self._ri(row)
        m = {"joint": str(joint),
             "multiplier": format_number(multiplier, "g"),
             "offset": format_number(offset, "g")}
        if poly is not None:
            m["poly"] = Flow([format_number(x, None) for x in poly])
        if isinstance(self._get((*p, "mimic")), dict):
            self.set_value((*p, "mimic"), m)
            return
        if self.has((*p, "mimic")):
            self.replace_value((*p, "mimic"), m)
            return
        self.insert_entry(p, "mimic", m,
                          after=self._last_present(
                              p, ("type", "lower", "upper")) or "child")

    @_atomic
    def clear_mimic(self, row, stated=False):
        """Make a row follow nothing; returns whether it had a ``mimic:``.

        Parameters
        ----------
        row : Row or int
            The row.
        stated : bool
            The joint's source states a mimic (``Joint.source_stated``):
            a row without the key takes it (jointcfg.over_source), so
            ``mimic: false`` is written instead of removing the key.
        """
        if not stated:
            return self.remove_row_key(row, "mimic")
        p = self._ri(row)
        had = self.has((*p, "mimic"))
        if had:
            self.replace_value((*p, "mimic"), False)
        else:
            self.insert_entry(p, "mimic", False,
                              after=self._last_present(
                                  p, ("type", "lower", "upper")) or "child")
        return had

    @_atomic
    def set_physics(self, row, **keys):
        """Set or remove a row's actuator / physics keys.

        Parameters
        ----------
        row : Row or int
            The row.
        **keys
            Any of ``effort``, ``velocity`` (numbers) and ``dynamics``,
            ``safety_controller``, ``calibration`` (dicts of numbers,
            written in flow style).  None or an empty dict removes the key;
            keys not given are left alone.  New keys go at the row's end.

        Raises
        ------
        TypeError
            For a key that is not a physics key.
        """
        p = self._ri(row)
        bad = sorted(set(keys) - set(PHYSICS_KEYS))
        if bad:
            raise TypeError(f"not physics keys: {', '.join(bad)}")
        for k in PHYSICS_KEYS:
            if k not in keys:
                continue
            v = keys[k]
            if v is None or (isinstance(v, dict) and not v):
                self.remove_row_key(row, k)
                continue
            if isinstance(v, dict):
                val = Flow({a: format_number(x, "g") for a, x in v.items()})
            else:
                val = format_number(v, "g")
            self.set_value((*p, k), val)

    @_atomic
    def toggle_flip_axis(self, row):
        """Toggle a row's ``flip_axis``: a true one is removed, else
        ``flip_axis: true`` is set (a new key at the row's end).  Only the
        flag; see :meth:`reverse_sense` for the values stored in the
        joint's + sense.

        Returns
        -------
        bool
            The new flag.
        """
        p = self._ri(row)
        if self._get((*p, "flip_axis")) is True:
            self.delete((*p, "flip_axis"))
            return False
        self.set_value((*p, "flip_axis"), True)
        return True

    @_atomic
    def set_name(self, row, name):
        """Set a row's ``name:`` (new: after ``child:``)."""
        self.set_value((*self._ri(row), "name"), str(name),
                       after=("child", "between", "parent"))

    @_atomic
    def clear_name(self, row):
        """Remove a row's ``name:``; returns whether it had one."""
        return self.remove_row_key(row, "name")

    @_atomic
    def swap_parent_child(self, row):
        """Swap a row's two ends (``parent``/``child`` or the legacy
        ``between`` pair), each value's text moved as written, so swapping
        twice gives back the original bytes.

        Raises
        ------
        JointsDocError
            For a row without both ends.
        """
        p = self._ri(row)
        if self.has((*p, "parent")) and self.has((*p, "child")):
            a, b = self._node((*p, "parent")), self._node((*p, "child"))
        elif isinstance(self._get((*p, "between")), list) \
                and len(self._get((*p, "between"))) == 2:
            a, b = self._node((*p, "between", 0)), self._node((*p, "between", 1))
        else:
            raise JointsDocError(f"joint row {p[1]} has no parent/child")
        if not isinstance(a, yaml.ScalarNode) \
                or not isinstance(b, yaml.ScalarNode):
            raise JointsDocError(f"joint row {p[1]}: ends must be names")
        ta = self._text[a.start_mark.index:self._content_end(a)]
        tb = self._text[b.start_mark.index:self._content_end(b)]
        self._splice([(a.start_mark.index, self._content_end(a), tb),
                      (b.start_mark.index, self._content_end(b), ta)])

    @_atomic
    def reverse_sense(self, row, master_names=()):
        """Rewrite what a row stores in its joint's + sense for ``-q``.

        The row's ``lower``/``upper``, its ``safety_controller`` soft
        limits and its ``calibration`` ``rising``/``falling`` are swapped
        and negated (``(lo, hi)`` becomes ``(-hi, -lo)``), its own
        ``mimic`` multiplier / offset / poly negated, and every other
        row whose ``mimic: joint:`` is one of ``master_names`` re-signed
        (multiplier negated; ``poly`` coefficient of x^k times (-1)^k;
        ``over``, a range of the master's, turned).
        Each number is negated as text, so doing it twice gives back the
        original bytes; block and flow ``mimic`` alike.

        Parameters
        ----------
        row : Row or int
            The row.
        master_names : iterable of str
            The names a follower's ``mimic: joint:`` may use for this row.

        Raises
        ------
        JointsDocError
            For a value that is not a plain number.
        """
        p = self._ri(row)
        edits = []

        def num_text(path):
            node = self._node(path)
            if not isinstance(node, yaml.ScalarNode) or node.style \
                    or not _is_number(self._get(path)):
                raise JointsDocError(
                    f"{'.'.join(map(str, path))} is not a plain number")
            return node, self._text[node.start_mark.index:
                                    self._content_end(node)]

        def negate(path):
            node, t = num_text(path)
            edits.append((node.start_mark.index, self._content_end(node),
                          _negate_text(t)))

        def swap_negated(mp, keys):
            # the (low, high) pair ``keys`` of mapping ``mp`` turned into
            # (-high, -low); one of them alone is negated under the other key
            a, b = keys
            pa, pb = (*mp, a), (*mp, b)
            if self.has(pa) and self.has(pb):
                an, at = num_text(pa)
                bn, bt = num_text(pb)
                edits.append((an.start_mark.index, self._content_end(an),
                              _negate_text(bt)))
                edits.append((bn.start_mark.index, self._content_end(bn),
                              _negate_text(at)))
                return
            for here, other in ((pa, b), (pb, a)):
                if self.has(here):
                    negate(here)
                    mnode = self._node(mp)
                    knode = mnode.value[self._key_index(mnode, here[-1])][0]
                    edits.append((knode.start_mark.index,
                                  self._content_end(knode), other))

        swap_negated(p, ("lower", "upper"))
        # soft limits and calibration edges, as a build variant turns them
        # (jointcfg.turned_range); k_position / k_velocity stay
        for key, pair in SENSE_RANGES:
            if isinstance(self._node((*p, key)), yaml.MappingNode):
                swap_negated((*p, key), pair)

        def resign_mimic(rp, follower):
            mp = (*rp, "mimic")
            mimic = self._get(mp)
            if not isinstance(mimic, dict):
                return
            for k in ("multiplier", "offset"):
                if k in mimic and (k == "multiplier" or not follower):
                    negate((*mp, k))
            poly = mimic.get("poly")
            if isinstance(poly, list):
                n = len(poly)
                for i in range(n):
                    if not follower or (n - 1 - i) % 2:
                        negate((*mp, "poly", i))
            # ``over``, the master range a computed range was worked out
            # over, turns with the master's value
            over = mimic.get("over")
            if follower and isinstance(over, list) and len(over) == 2:
                (ln, lt), (hn, ht) = (num_text((*mp, "over", i))
                                      for i in (0, 1))
                edits.append((ln.start_mark.index, self._content_end(ln),
                              _negate_text(ht)))
                edits.append((hn.start_mark.index, self._content_end(hn),
                              _negate_text(lt)))

        resign_mimic(p, follower=False)
        names = {str(n) for n in master_names if n}
        for r in self._rows():
            mm = r.data.get("mimic") if r.data else None
            if r.index != p[1] and isinstance(mm, dict) \
                    and str(mm.get("joint")) in names:
                resign_mimic((JOINTS_KEY, r.index), follower=True)
        self._splice(edits)

    def followers(self, row):
        """The ``mimic: joint:`` values of other rows that name ``row``.

        Each reference is resolved like the build resolves it
        (:class:`~sw2robot.exporter.jointref.JointIndex`: the id, the pair
        written the other way round, a ``joint_names:`` display name).

        Parameters
        ----------
        row : Row or int
            The row.

        Returns
        -------
        set of str
        """
        from sw2robot.exporter.jointref import JointIndex, row_id

        i = self._ri(row)[1]
        data = self._data or {}
        rows = data.get(JOINTS_KEY) or []
        index = JointIndex.from_rows(
            rows, name_map(data, "joint_names"))
        me = row_id(rows[i])
        out = set()
        for r in self._rows():
            mm = r.data.get("mimic") if r.data else None
            if r.index == i or not isinstance(mm, dict) \
                    or not mm.get("joint"):
                continue
            if index.resolve(mm["joint"])[0] == me:
                out.add(str(mm["joint"]))
        return out

    @_atomic
    def reverse_row(self, row, axis_follows_child=False, key_of=None,
                    axis_point=None):
        """Swap a row's parent and child, keeping its joint and its motion.

        Four things change together, so the joint stays the same joint:

        - ``parent:`` and ``child:`` swap (:meth:`swap_parent_child`);
        - the joint id is pinned: a row without ``name:`` gets
          ``name: <old parent__child>``, so ``joint_names:``, a follower's
          ``mimic: joint:`` and the editor's per-joint entries keep their
          joint and the URDF name does not change.  When the swap brings
          the row back to the ends its id spells, the pin is removed
          again, so reversing twice gives back the original bytes.  The
          pin's line ends with :data:`PIN_NOTE`, so it is recognised by
          what was written rather than by an id worked out again (which
          can differ when an end names a sub-assembly the build expands);
        - unless ``axis_follows_child``, the values stored in the joint's +
          sense are converted for ``-q`` (:meth:`reverse_sense`; the
          followers found by :meth:`followers` are re-signed).  With the
          axis kept in the assembly frame, the joint value of the swapped
          row moves the old parent relative to the old child, so the same
          relative motion is reached at ``-q``.  When the build turns the
          axis around itself (a limit mate's axis is oriented for the
          child; :attr:`sw2robot.exporter.model.Joint.axis_follows_child`)
          the motion is already the same at ``q`` and nothing is converted;
        - a row with ``axis_dir:`` and no ``axis_point:`` has its axis run
          through a point the build takes from the row's child.  The swap
          changes the child, which would move the axis line, so
          ``axis_point`` (the point the build used) is written, with
          :data:`AXIS_PIN_NOTE`.  A point written that way is removed when
          the row is reversed again: the child it came from is the child
          once more.

        Parameters
        ----------
        row : Row or int
            The row.
        axis_follows_child : bool
            Whether the build orients this joint's axis for its child.
        key_of : callable, optional
            ``key_of(parent, child) -> str``: the id the build gives a row
            without ``name:`` (default ``parent__child`` as written).  The
            editor passes one that maps the ends to link names, since the
            model names a joint by its links.
        axis_point : sequence of float, optional
            Where the build puts the joint of a row with ``axis_dir:`` and
            no ``axis_point:`` (world coordinates, as ``axis_point:`` is
            written).  Without it such a row is swapped as it is.

        Returns
        -------
        bool
            Whether the + sense was converted.

        Raises
        ------
        JointsDocError
            For a row without both ends, or a value to convert that is not
            a plain number.
        """
        key_of = key_of or pair_key
        i = self._ri(row)[1]
        r = _row_of(i, self._get((JOINTS_KEY, i)))
        if r.parent is None or r.child is None:
            raise JointsDocError(f"joint row {i} has no parent/child")
        old_id = str(r.name) if r.name else key_of(r.parent, r.child)
        pinned = bool(r.name) and self._is_pin(i)
        axis_pinned = self._is_pin(i, "axis_point", AXIS_PIN_NOTE)
        converted = not axis_follows_child
        if converted:
            self.reverse_sense(i, self.followers(i))
        self.swap_parent_child(i)
        if pinned or old_id == key_of(r.child, r.parent):
            # turned back: the pin goes, its line with it
            self.clear_name(i)
        elif str(r.name or "") != old_id:
            self.set_value((JOINTS_KEY, i, "name"),
                           Raw(f"{yaml_scalar(old_id)}  {PIN_NOTE}"),
                           after=("child", "between", "parent"))
        if axis_pinned:
            self.remove_row_key(i, "axis_point")
        elif (axis_point is not None and r.data.get("axis_dir") is not None
              and r.data.get("axis_point") is None):
            point = ", ".join(format_number(float(x), ".9g").text
                              for x in axis_point)
            self.set_value((JOINTS_KEY, i, "axis_point"),
                           Raw(f"[{point}]  {AXIS_PIN_NOTE}"),
                           after=("axis_dir",))
        return converted

    def _is_pin(self, i, key="name", note=PIN_NOTE):
        """Whether row ``i``'s ``key:`` is a pin :meth:`reverse_row` wrote
        (its line carries ``note``)."""
        if not self.has((JOINTS_KEY, i, key)):
            return False
        first, last = self.line_span((JOINTS_KEY, i, key))
        lines = self._text.splitlines()[first:last + 1]
        return any(line.rstrip().endswith(note) for line in lines)
