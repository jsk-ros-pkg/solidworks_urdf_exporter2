"""JointsDoc reads a change again only in the unit it falls in.

One edit may touch many rows; the whole joints.yaml is not read again for
each of them (the number of full reads does not grow with the rows), while
the text written stays byte for byte what a full read after every change
writes, and a refused edit leaves the document as it was.
"""

import pytest
import yaml

from sw2robot.exporter import jointcfg
from sw2robot.exporter.jointsdoc import JointsDoc, JointsDocError

HEADER = "# made-up joints\n"


def _chain(n):
    """A file of ``n`` rows, ``base -> l1 -> ... -> ln``, the last one
    following the first."""
    lines = [HEADER.rstrip("\n"), "base: base", "joints:"]
    for i in range(n):
        lines += [f"  - parent: {'base' if i == 0 else f'l{i}'}",
                  f"    child:  l{i + 1}",
                  "    type:   revolute  # mates: CONCENTRIC",
                  "    lower: -1.57000",
                  "    upper: 1.57000"]
    lines += ["    mimic: {joint: base__l1, multiplier: 2, offset: 0.5}",
              "joint_names:", "  base__l1: first", ""]
    return "\n".join(lines)


@pytest.fixture
def full_reads(monkeypatch):
    """How many times a whole joints.yaml text is read."""
    count = [0]
    read = jointcfg.read_yaml

    def counting(text, step, collecting=False):
        if text.startswith(HEADER):
            count[0] += 1
        return read(text, step, collecting)

    monkeypatch.setattr(jointcfg, "read_yaml", counting)
    return count


def _limits(doc, rows):
    for i in rows:
        doc.set_limits(i, -0.5, 0.25)


def _flip(doc, rows):
    # what the editor's set_axis does per joint (_flip_joint_in_yaml)
    for i in rows:
        doc.reverse_sense(i, doc.followers(i))
        doc.toggle_flip_axis(i)


def _reverse(doc, rows):
    # what a base change does per row on the path (_reroot_rows)
    for i in rows:
        doc.reverse_row(i)


@pytest.mark.parametrize("edit", [_limits, _flip, _reverse])
def test_full_reads_do_not_grow_with_rows(edit, full_reads):
    counts = []
    for n in (1, 4, 16):
        doc = JointsDoc.parse(_chain(16))
        full_reads[0] = 0
        edit(doc, range(n))
        counts.append(full_reads[0])
        assert doc.text != _chain(16)
    assert counts[0] == counts[1] == counts[2], counts


def test_set_axis_reads_the_names_from_the_doc(full_reads):
    """The editor's flip of many joints asks the names after each change
    from the edited doc, not from its text read again."""
    from sw2robot.editor.server.joint_rows import _flip_in_package_yaml

    urdf = "<robot>" + "".join(
        f'<joint name="j{i}" type="revolute"><parent link="l{i - 1}"/>'
        f'<child link="l{i}"/></joint>' for i in range(1, 17)) + "</robot>"
    counts = []
    for n in (1, 4, 16):
        doc = JointsDoc.parse(_chain(16))
        full_reads[0] = 0
        for i in range(1, n + 1):
            _flip_in_package_yaml(doc, urdf, f"j{i}")
        counts.append(full_reads[0])
        assert doc.text.count("flip_axis: true") == n
    assert counts[0] == counts[1] == counts[2], counts


SAMPLE = """# header comment
base: base

joints:
  # the arm
  - parent: base
    child:  arm      # mates: CONCENTRIC
    type:   revolute
    lower: -1.57000
    upper: 1.57000

  - parent: arm
    child: 'plate 1'
    type: prismatic  # slide
    lower: 0.0
  - {parent: 'plate 1', child: tip, type: revolute, lower: -1, upper: 2}
  - parent: base
    child: "wheel"
    type: continuous
    mimic: {joint: base__arm, multiplier: 2, offset: 0.1}
joint_names:
  base__arm: shoulder   # shown name
"""

# what a full read after every change writes for each edit of rows 0, 1, 3
EXPECTED = {
    "limits": """# header comment
base: base

joints:
  # the arm
  - parent: base
    child:  arm      # mates: CONCENTRIC
    type:   revolute
    lower: -0.50000
    upper: 0.25000

  - parent: arm
    child: 'plate 1'
    type: prismatic  # slide
    lower: -0.50000
    upper: 0.25000
  - {parent: 'plate 1', child: tip, type: revolute, lower: -1, upper: 2}
  - parent: base
    child: "wheel"
    type: continuous
    lower: -0.50000
    upper: 0.25000
    mimic: {joint: base__arm, multiplier: 2, offset: 0.1}
joint_names:
  base__arm: shoulder   # shown name
""",
    "flip": """# header comment
base: base

joints:
  # the arm
  - parent: base
    child:  arm      # mates: CONCENTRIC
    type:   revolute
    lower: -1.57000
    upper: 1.57000
    flip_axis: true

  - parent: arm
    child: 'plate 1'
    type: prismatic  # slide
    lower: 0.0
    flip_axis: true
  - {parent: 'plate 1', child: tip, type: revolute, lower: -1, upper: 2}
  - parent: base
    child: "wheel"
    type: continuous
    mimic: {joint: base__arm, multiplier: 2, offset: 0.1}
    flip_axis: true
joint_names:
  base__arm: shoulder   # shown name
""",
    "reverse": """# header comment
base: base

joints:
  # the arm
  - parent: arm
    child:  base      # mates: CONCENTRIC
    name: base__arm  # id kept when the row was reversed
    type:   revolute
    lower: -1.57000
    upper: 1.57000

  - parent: 'plate 1'
    child: arm
    name: 'arm__plate 1'  # id kept when the row was reversed
    type: prismatic  # slide
    upper: -0.0
  - {parent: 'plate 1', child: tip, type: revolute, lower: -1, upper: 2}
  - parent: "wheel"
    child: base
    name: base__wheel  # id kept when the row was reversed
    type: continuous
    mimic: {joint: base__arm, multiplier: 2, offset: -0.1}
joint_names:
  base__arm: shoulder   # shown name
""",
}

EDITS = {
    "limits": lambda doc, i: doc.set_limits(i, -0.5, 0.25),
    "flip": lambda doc, i: doc.toggle_flip_axis(i),
    "reverse": lambda doc, i: doc.reverse_row(i),
}

ANCHOR = "defaults: &d {effort: 5}\n"


def _variants(text):
    """``(name, text, how to get the expected text from the LF one)``."""
    aliased = text.replace("joints:\n", ANCHOR + "joints:\n", 1) + "extra: *d\n"
    return [
        ("lf", text, lambda t: t),
        ("crlf", text.replace("\n", "\r\n"),
         lambda t: t.replace("\n", "\r\n")),
        ("alias", aliased,
         lambda t: t.replace("joints:\n", ANCHOR + "joints:\n", 1)
         + "extra: *d\n"),
    ]


@pytest.mark.parametrize("kind", sorted(EDITS))
@pytest.mark.parametrize("variant", ["lf", "crlf", "alias"])
def test_text_is_what_a_full_read_writes(kind, variant):
    _, text, expect = next(v for v in _variants(SAMPLE) if v[0] == variant)
    doc = JointsDoc.parse(text)
    for i in (0, 1, 3):
        EDITS[kind](doc, i)
    assert doc.text == expect(EXPECTED[kind])
    _assert_as_read_again(doc)


@pytest.mark.parametrize("variant", ["lf", "crlf", "alias"])
def test_reversing_twice_gives_back_the_bytes(variant):
    _, text, _ = next(v for v in _variants(SAMPLE) if v[0] == variant)
    for i in (0, 1, 3):
        doc = JointsDoc.parse(text)
        doc.reverse_row(i)
        assert doc.text != text
        doc.reverse_row(i)
        assert doc.text == text


def test_reversing_all_rows_twice_gives_back_the_bytes():
    text = _chain(16)
    doc = JointsDoc.parse(text)
    for i in range(16):
        doc.reverse_row(i)
    _assert_as_read_again(doc)
    for i in range(16):
        doc.reverse_row(i)
    assert doc.text == text


@pytest.mark.parametrize("variant", ["lf", "crlf"])
def test_refused_edit_leaves_the_document_as_it_was(variant):
    """Reversing the flow row converts its range, then cannot pin its id
    (the result would not be YAML): nothing of it stays."""
    _, text, _ = next(v for v in _variants(SAMPLE) if v[0] == variant)
    doc = JointsDoc.parse(text)
    data = doc.data
    with pytest.raises(JointsDocError):
        doc.reverse_row(2)
    assert doc.text == text
    assert doc.data == data
    # and the document still edits as before
    doc.reverse_row(0)
    doc.reverse_row(0)
    assert doc.text == text


def test_a_change_that_breaks_its_unit_is_refused_with_the_file_line():
    from sw2robot.exporter.jointsdoc import Raw

    doc = JointsDoc.parse(SAMPLE)
    with pytest.raises(JointsDocError, match="line 9"):
        doc.replace_value(("joints", 0, "lower"), Raw("[1, "))
    assert doc.text == SAMPLE


def test_changing_what_was_read_does_not_change_the_document():
    doc = JointsDoc.parse(SAMPLE)
    doc.data["joints"][0]["child"] = "plate"
    doc.get(("joints", 0))["child"] = "plate"
    doc.rows()[0].data["child"] = "plate"
    doc.row(child="arm").data["type"] = "fixed"
    assert doc.row(child="arm").data["type"] == "revolute"
    doc.set_limits(doc.row(child="arm"), -1, 1)
    assert doc.get(("joints", 0, "child")) == "arm"
    assert doc.get(("joints", 0, "type")) == "revolute"
    _assert_as_read_again(doc)


def test_mixed_edits_keep_the_state_of_a_full_read():
    doc = JointsDoc.parse(_chain(6))
    doc.set_limits(2, -0.1, 0.2)
    doc.reverse_row(0)
    doc.set_map_entry("joint_names", "l1__l2", "elbow")
    doc.set_physics(3, effort=4, dynamics={"damping": 0.1})
    doc.clear_limits(4)
    doc.set_section("base", "l1", at="start")
    doc.set_mimic(5, "l1__l2", 0.5, 0)
    doc.swap_parent_child(1)
    doc.delete(("joints", 5, "mimic"))
    _assert_as_read_again(doc)


def test_every_public_edit_is_all_or_nothing():
    """A new public method that changes the text has to be one too."""
    reading = {"parse", "get", "has", "line_span", "rows", "row", "row_at",
               "followers", "text", "data"}
    public = {n for n in dir(JointsDoc) if not n.startswith("_")}
    edits = public - reading
    assert edits, public
    not_atomic = sorted(n for n in edits
                        if not getattr(getattr(JointsDoc, n), "atomic", False))
    assert not_atomic == []


def _tree(node):
    """The node tree with the marks an edit reads (block collections end
    where their last node ends, so their end marks are not used)."""
    if node is None:
        return None
    out = [type(node).__name__, node.tag, node.start_mark.index,
           node.start_mark.column]
    if isinstance(node, yaml.ScalarNode):
        out += [node.value, node.style or None, node.end_mark.index]
    elif node.flow_style:
        out.append(node.end_mark.index)
    if isinstance(node, yaml.MappingNode):
        out.append([(_tree(k), _tree(v)) for k, v in node.value])
    elif isinstance(node, yaml.SequenceNode):
        out.append([_tree(v) for v in node.value])
    return out


def _assert_as_read_again(doc):
    fresh = JointsDoc.parse(doc.text)
    assert doc.data == fresh.data
    assert _tree(doc._root) == _tree(fresh._root)
    assert doc._seq_off == fresh._seq_off
