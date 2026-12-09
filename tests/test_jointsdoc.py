"""Structural joints.yaml editor (sw2robot.exporter.jointsdoc)."""

import copy
import difflib
from pathlib import Path

import pytest
import yaml

from sw2robot.exporter.jointcfg import ConfigError
from sw2robot.exporter.jointsdoc import (
    Flow,
    JointsDoc,
    JointsDocError,
    Raw,
    format_number,
    yaml_scalar,
)

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted([*ROOT.glob("examples/*/*.joints.yaml"),
                *ROOT.glob("tests/golden/*.joints.yaml")])

# hand-written layouts the template never produces
COL0 = """base: a
joints:
- parent: a
  child: b
  type: revolute
  mimic: {joint: x__y, multiplier: 1, offset: 0}
  lower: -1
  upper: 1
- parent: b
  child: c
  type: fixed
"""

ALIGNED = """# header
base: a   # base comment
joints:
  - parent: a
    child:  b
    type:   revolute # mates: X
    # lower: -1
  - parent: b
    child:  c
    type:   continuous
    mimic:
      joint: a__b
      multiplier: 2
      offset: 0.0
      poly: [0.0, 1.0, 0.5]
    lower: -0.5
    upper: 0.5   # tail note

# --- trailing ---
# foo: bar
"""

LEGACY = """joints:
  - between: [a, b]
    type: fixed
  - parent: b
    child: c
    name: elbow
    type: revolute
    mimic: {joint: elbow, multiplier: -1.5, offset: 0.25, poly: [1, 2, 3]}
mass_only: [x, 'on']
frame_only:
  - z"""

SYNTHETIC = {"col0": COL0, "aligned": ALIGNED, "legacy": LEGACY,
             "crlf": ALIGNED.replace("\n", "\r\n")}

DOCS = {**{p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8")
           for p in FILES}, **SYNTHETIC}


def _pick_rows(doc):
    """A few rows per file: first, last, and the ones with limits/mimic."""
    rows = [r for r in doc.rows() if r.parent is not None]
    picked = {rows[0].index, rows[-1].index}
    for r in rows:
        if "mimic" in r.data:
            picked.add(r.index)
        if "lower" in r.data:
            picked.add(r.index)
            if len(picked) > 4:
                break
    return sorted(picked)


def _cases():
    for name, text in DOCS.items():
        for i in _pick_rows(JointsDoc.parse(text)):
            yield pytest.param(name, i, id=f"{name}-row{i}")


def _touched(before, after):
    """0-based old line numbers the edit replaced/removed, plus the old
    line number in front of which a pure insertion went."""
    a = before.splitlines(keepends=True)
    b = after.splitlines(keepends=True)
    out = set()
    for tag, i1, i2, _j1, _j2 in difflib.SequenceMatcher(
            None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        out.update(range(i1, i2) if i2 > i1 else [i1])
    return out


def _check(name, i, op, mutate):
    """Run ``op`` on row ``i``; the data changes as ``mutate`` says and only
    lines of that row (or the one right after it) change."""
    text = DOCS[name]
    doc = JointsDoc.parse(text)
    first, last = doc.line_span(("joints", i))
    before = yaml.safe_load(text)
    expect = copy.deepcopy(before)
    mutate(expect["joints"][i])
    op(doc, doc.rows()[i])
    assert yaml.safe_load(doc.text) == expect
    touched = _touched(text, doc.text)
    assert touched, "the edit changed nothing"
    assert min(touched) >= first and max(touched) <= last + 1, touched
    return doc


# -- parse -------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(DOCS))
def test_noop_is_byte_identical(name):
    doc = JointsDoc.parse(DOCS[name])
    assert doc.text == DOCS[name]
    assert doc.data == (yaml.safe_load(DOCS[name]) or {})


def test_checked_in_files_found():
    assert len(FILES) >= 5


def test_duplicate_key_refused_by_the_config_loader():
    text = "joints:\n- parent: a\n  child: b\n  lower: 1\n  upper: 2\n  lower: 3\n"
    with pytest.raises(ConfigError, match="duplicate key 'lower' at lines 4"):
        JointsDoc.parse(text)
    # an edit that would repeat a key is refused the same way
    doc = JointsDoc.parse(COL0)
    with pytest.raises(JointsDocError):
        doc.insert_entry(("joints", 0), "type", "fixed")
    assert issubclass(JointsDocError, ConfigError)


def test_non_mapping_root_refused():
    with pytest.raises(JointsDocError):
        JointsDoc.parse("- a\n- b\n")
    with pytest.raises(JointsDocError):
        JointsDoc.parse("a: [\n")


def test_yaml_scalar_round_trips():
    for s in ("part_link-1", "Part 1/sub", "a: b", "on", "1", "null", "-",
              "", "it's", "#x"):
        assert yaml.safe_load("k: " + yaml_scalar(s)) == {"k": s}
    assert yaml_scalar("part_link-1") == "part_link-1"


def test_format_number():
    assert format_number(-1.57, ".5f") == Raw("-1.57000")
    assert format_number(0.5) == Raw("0.5")
    assert yaml.safe_load(format_number(1e-7).text) == 1e-7
    assert yaml.safe_load(format_number(1e-7, None).text) == 1e-7


# -- row operations on every file ------------------------------------------
@pytest.mark.parametrize(("name", "i"), list(_cases()))
def test_row_operations(name, i):
    def lim(r):
        r["lower"], r["upper"] = -1.25, 0.75
    _check(name, i, lambda d, r: d.set_limits(r, -1.25, 0.75), lim)

    row = JointsDoc.parse(DOCS[name]).rows()[i]
    if "lower" in row.data or "upper" in row.data:
        def clear(r):
            r.pop("lower", None)
            r.pop("upper", None)
        _check(name, i, lambda d, r: d.clear_limits(r), clear)

    _check(name, i, lambda d, r: d.set_type(r, "prismatic"),
           lambda r: r.update(type="prismatic"))

    def mimic(r):
        r["mimic"] = {"joint": "p__q", "multiplier": 0.5, "offset": -0.25,
                      "poly": [1.0, -2.0, 0.5]}
    _check(name, i, lambda d, r: d.set_mimic(r, "p__q", 0.5, -0.25,
                                             poly=[1, -2, 0.5]), mimic)
    if "mimic" in row.data:
        _check(name, i, lambda d, r: d.clear_mimic(r),
               lambda r: r.pop("mimic"))

    def phys(r):
        r["effort"] = 5
        r["velocity"] = 2.5
        r["dynamics"] = {"damping": 0.1, "friction": 0}
    _check(name, i, lambda d, r: d.set_physics(
        r, effort=5, velocity=2.5, dynamics={"damping": 0.1, "friction": 0}),
        phys)

    _check(name, i, lambda d, r: d.toggle_flip_axis(r),
           lambda r: r.update(flip_axis=True))
    _check(name, i, lambda d, r: d.set_name(r, "my joint"),
           lambda r: r.update(name="my joint"))

    def swap(r):
        if "between" in r:
            r["between"].reverse()
        else:
            r["parent"], r["child"] = r["child"], r["parent"]
    _check(name, i, lambda d, r: d.swap_parent_child(r), swap)


@pytest.mark.parametrize("name", sorted(DOCS))
def test_swap_and_flip_twice_is_byte_identical(name):
    doc = JointsDoc.parse(DOCS[name])
    for r in doc.rows():
        if r.parent is None:
            continue
        doc.swap_parent_child(r.index)
        doc.toggle_flip_axis(r.index)
    for r in doc.rows():
        if r.parent is None:
            continue
        doc.toggle_flip_axis(r.index)
        doc.swap_parent_child(r.index)
    assert doc.text == DOCS[name]


@pytest.mark.parametrize("name", sorted(DOCS))
def test_reverse_sense_twice_is_byte_identical(name):
    doc = JointsDoc.parse(DOCS[name])
    for i in _pick_rows(doc):
        r = doc.rows()[i]
        before = copy.deepcopy(doc.data)
        doc.reverse_sense(i, [r.key])
        row = before["joints"][i]
        after = doc.data["joints"][i]
        if "lower" in row and "upper" in row:
            assert after["lower"] == -row["upper"]
            assert after["upper"] == -row["lower"]
        doc.reverse_sense(i, [r.key])
    assert doc.text == DOCS[name]


def test_reverse_sense_flow_mimic_and_followers():
    doc = JointsDoc.parse(LEGACY)
    doc.reverse_sense(1, ["elbow"])
    m = doc.data["joints"][1]["mimic"]
    # its own mimic is negated (it also names itself, so the follower rule
    # does not apply to the row being reversed)
    assert m == {"joint": "elbow", "multiplier": 1.5, "offset": -0.25,
                 "poly": [-1, -2, -3]}
    doc = JointsDoc.parse(ALIGNED)
    doc.set_limits(0, -1, 2)
    doc.reverse_sense(0, ["a__b"])
    j = doc.data["joints"]
    assert (j[0]["lower"], j[0]["upper"]) == (-2, 1)
    # follower: multiplier negated, odd powers of poly negated
    assert j[1]["mimic"]["multiplier"] == -2
    assert j[1]["mimic"]["offset"] == 0.0
    assert j[1]["mimic"]["poly"] == [0.0, -1.0, 0.5]


# -- golden snippets -----------------------------------------------------------
def test_set_limits_golden_under_type_keeps_comments():
    doc = JointsDoc.parse(ALIGNED)
    doc.set_limits(0, -1, 1)
    assert doc.text == ALIGNED.replace(
        "    type:   revolute # mates: X\n",
        "    type:   revolute # mates: X\n"
        "    lower: -1.00000\n"
        "    upper: 1.00000\n")


def test_set_limits_below_mimic_keeps_one_pair():
    """A pair below a ``mimic:`` block is replaced where it is, not
    duplicated under ``type:`` (a stale second pair would win)."""
    doc = JointsDoc.parse(ALIGNED)
    doc.set_limits(1, -0.25, 0.75)
    assert doc.text == ALIGNED.replace(
        "    lower: -0.5\n    upper: 0.5   # tail note\n",
        "    lower: -0.25000\n    upper: 0.75000   # tail note\n")
    assert doc.text.count("lower:") == ALIGNED.count("lower:")
    # only one of the pair present, below the mimic: it moves under type:
    one = ALIGNED.replace("    lower: -0.5\n", "")
    doc = JointsDoc.parse(one)
    doc.set_limits(1, -0.25, 0.75)
    row = doc.text.split("  - parent: b\n")[1]
    assert row.count("lower:") == 1 and row.count("upper:") == 1
    assert "type:   continuous\n    lower: -0.25000\n    upper: 0.75000\n" \
        in doc.text


def test_set_mimic_golden_block_after_limits():
    doc = JointsDoc.parse(ALIGNED)
    doc.set_limits(0, -1, 1)
    doc.set_mimic(0, "a b", 0.5, 0)
    assert ("    upper: 1.00000\n"
            "    mimic:\n"
            "      joint: 'a b'\n"
            "      multiplier: 0.5\n"
            "      offset: 0\n"
            "    # lower: -1\n") in doc.text


def test_set_mimic_updates_flow_mimic_in_place():
    doc = JointsDoc.parse(COL0)
    doc.set_mimic(0, "x__y", 2, 0)
    assert doc.text == COL0.replace("multiplier: 1,", "multiplier: 2,")
    doc.set_mimic(0, "x__y", 2, 0, poly=[1, 0])
    assert "  mimic: {joint: x__y, multiplier: 2, offset: 0, " \
        "poly: [1.0, 0.0]}\n" in doc.text
    doc.set_mimic(0, "x__y", 2, 0)
    assert doc.text == COL0.replace("multiplier: 1,", "multiplier: 2,")


def test_col0_list_new_row_key_indent():
    doc = JointsDoc.parse(COL0)
    doc.toggle_flip_axis(1)
    assert doc.text == COL0 + "  flip_axis: true\n"


def test_no_trailing_newline_round_trip():
    doc = JointsDoc.parse(LEGACY)
    doc.update_list("frame_only", add=["w"])
    assert doc.text == LEGACY + "\n  - w"
    doc.update_list("frame_only", remove=["w"])
    assert doc.text == LEGACY


def test_crlf_kept():
    text = SYNTHETIC["crlf"]
    doc = JointsDoc.parse(text)
    doc.set_limits(0, -1, 1)
    doc.set_map_entry("joint_names", "a__b", "elbow")
    assert "\n" not in doc.text.replace("\r\n", "")
    assert yaml.safe_load(doc.text)["joint_names"] == {"a__b": "elbow"}


# -- top-level sections ------------------------------------------------------
@pytest.mark.parametrize("name", sorted(DOCS))
def test_map_entries(name):
    text = DOCS[name]
    doc = JointsDoc.parse(text)
    expect = copy.deepcopy(yaml.safe_load(text))
    doc.set_map_entry("joint_names", "a__b", "elbow")
    doc.set_map_entry("joint_names", "Assembly #2-1", "on")
    expect.setdefault("joint_names", {}).update(
        {"a__b": "elbow", "Assembly #2-1": "on"})
    assert yaml.safe_load(doc.text) == expect
    doc.set_map_entry("joint_names", "a__b", "knee")
    expect["joint_names"]["a__b"] = "knee"
    assert yaml.safe_load(doc.text) == expect
    for k in ("a__b", "Assembly #2-1"):
        assert doc.remove_map_entry("joint_names", k)
        del expect["joint_names"][k]
    if not expect["joint_names"]:
        del expect["joint_names"]
    assert yaml.safe_load(doc.text) == expect
    if "joint_names" not in yaml.safe_load(text):
        assert doc.text == text


@pytest.mark.parametrize("name", sorted(DOCS))
def test_lists(name):
    text = DOCS[name]
    doc = JointsDoc.parse(text)
    data = yaml.safe_load(text)
    assert doc.update_list("mass_only", add=["p1", "true"]) == \
        [str(x) for x in data.get("mass_only", [])] + ["p1", "true"]
    doc.append_list_item("ports", {"parent": "tip", "xyz": [0, 0, 0.1],
                                   "rpy": [0, 0, 0]})
    after = yaml.safe_load(doc.text)
    assert after["ports"][-1] == {"parent": "tip", "xyz": [0, 0, 0.1],
                                  "rpy": [0, 0, 0]}
    assert doc.remove_list_item("ports", len(after["ports"]) - 1)
    doc.update_list("mass_only", remove=["p1", "true"])
    assert yaml.safe_load(doc.text) == data
    if "mass_only" not in data:
        assert doc.text == text


def test_flow_list_stays_flow():
    doc = JointsDoc.parse(LEGACY)
    assert doc.update_list("mass_only", add=["y"]) == ["x", "on", "y"]
    assert "mass_only: [x, 'on', y]\n" in doc.text
    assert doc.update_list("mass_only", remove=["x", "on", "y"]) == []
    assert "mass_only" not in doc.text


def test_set_section_touches_only_changed_value():
    text = next(t for t in DOCS.values()
                if "collision" in (yaml.safe_load(t) or {}))
    doc = JointsDoc.parse(text)
    coll = copy.deepcopy(doc.data["collision"])
    first = next(iter(coll))
    coll[first]["primitives"][0]["radius"] = 0.5
    doc.set_section("collision", coll)
    assert yaml.safe_load(doc.text)["collision"] == coll
    assert len(_touched(text, doc.text)) == 1
    doc.set_section("collision", None)
    assert "collision" not in doc.data


def test_set_section_new_goes_before_trailing_comments():
    doc = JointsDoc.parse(ALIGNED)
    doc.set_section("root_link_name", "base_link")
    assert ("    upper: 0.5   # tail note\nroot_link_name: base_link\n\n"
            "# --- trailing ---\n") in doc.text
    doc.set_section("base", "c")
    assert "base: c   # base comment\n" in doc.text


def test_set_section_uncomments_a_template_line():
    """The template's ``# root_link_name: ...`` line becomes the entry; a
    commented key inside another entry's block is left alone."""
    tmpl = ("base: a\njoints:\n  - parent: a\n    child: b\n"
            "# base: inside\n  - parent: b\n    child: c\n\n"
            "# root_link_name: base_link   # input port\n# ports:\n")
    doc = JointsDoc.parse(tmpl)
    doc.set_section("root_link_name", "r", uncomment=True)
    assert doc.text == tmpl.replace(
        "# root_link_name: base_link   # input port", "root_link_name: r")
    # present: set in place; without a commented line: `at` decides
    doc.set_section("root_link_name", "s", uncomment=True)
    assert "root_link_name: s\n# ports:\n" in doc.text
    doc = JointsDoc.parse(tmpl)
    doc.set_section("ports", [], uncomment=True)
    assert doc.text.endswith("\nports: []\n")
    doc = JointsDoc.parse(tmpl.replace("base: a\n", ""))
    doc.set_section("base", "x", at="start", uncomment=True)
    assert doc.text.startswith("base: x\njoints:\n")
    assert "# base: inside\n" in doc.text
    assert yaml.safe_load(doc.text)["base"] == "x"


def test_nested_value_replace_block_and_flow():
    doc = JointsDoc.parse(ALIGNED)
    doc.replace_value(("joints", 1, "mimic"), Flow({"joint": "z", "offset": 1}))
    assert "    mimic: {joint: z, offset: 1}\n    lower: -0.5\n" in doc.text
    # a flow value stays flow
    doc.replace_value(("joints", 1, "mimic"), {"joint": "w"})
    assert "    mimic: {joint: w}\n    lower: -0.5\n" in doc.text
    # a scalar becomes a block; the line's comment stays on the key line
    doc.replace_value(("base",), {"a": 1, "b": [1, 2]})
    assert "base:   # base comment\n  a: 1\n  b: [1, 2]\njoints:" in doc.text
    doc.replace_value(("base",), "a")
    assert "base: a   # base comment\njoints:" in doc.text
    doc.delete(("joints", 1, "mimic", "joint"))
    assert doc.data["joints"][1]["mimic"] == {}


def test_block_list_edits_keep_other_items_and_comments():
    text = ("exclude:\n  - a   # keep me\n  # note\n  - b\n  - c\n"
            "base: x\n")
    doc = JointsDoc.parse(text)
    doc.set_list("exclude", ["a", "c", "d"])
    assert doc.text == ("exclude:\n  - a   # keep me\n  # note\n  - c\n"
                        "  - d\nbase: x\n")
    doc.remove_section("exclude")
    assert doc.text == "base: x\n"


def test_name_set_and_clear():
    doc = JointsDoc.parse(COL0)
    doc.set_name(1, "j2")
    assert "  child: c\n  name: j2\n  type: fixed\n" in doc.text
    assert doc.row(key="j2").index == 1
    assert doc.clear_name(1)
    assert doc.text == COL0


def test_row_lookup():
    doc = JointsDoc.parse(LEGACY)
    assert doc.row(child="b").key == "a__b"
    assert doc.row(key="elbow").child == "c"
    assert doc.row(key="b__c") is None
    assert doc.row(child="nope") is None


def test_set_physics_removes_and_rejects_unknown():
    doc = JointsDoc.parse(ALIGNED)
    doc.set_physics(1, effort=3, calibration={"rising": 0.1})
    doc.set_physics(1, effort=None, calibration={})
    assert doc.text == ALIGNED
    with pytest.raises(TypeError):
        doc.set_physics(1, lower=1)
