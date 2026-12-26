"""joints.yaml's sections are read in one place.

``link_names:``, ``joint_names:`` and ``root_link_name:`` are read by
:mod:`sw2robot.exporter.namecfg` only; ``joints:``, ``colors:`` and
``frame_only:`` by :mod:`sw2robot.exporter.sectioncfg` only.  A file that
takes one of them from a config directly (``cfg.get("link_names")``,
``cfg["joints"]``, ``"root_link_name" in cfg``) fails here, unless
:data:`OTHER_KINDS` says the dict it reads is of another kind.  The other top-level sections are
not moved yet: :data:`OTHER_READS` counts each file's direct reads of them
today, and a file may go down, not up.
"""

import ast
import pathlib

import pytest

from sw2robot.exporter import jointcfg, namecfg, sectioncfg
from sw2robot.exporter.jointref import JointIndex
from sw2robot.exporter.names import PackageNames, rename_inverse

PKG = pathlib.Path(__file__).resolve().parent.parent / "sw2robot"
READERS = {"exporter/namecfg.py": set(namecfg.SECTIONS),
           "exporter/sectioncfg.py": set(sectioncfg.SECTIONS)}
MOVED = set().union(*READERS.values())
OTHER = set(jointcfg.TOP_LEVEL_KEYS) - MOVED


def _key(node):
    """The section a read names: a string constant, or the first item of a
    path tuple (``doc.get(("joint_names",))``)."""
    if isinstance(node, ast.Tuple) and node.elts:
        node = node.elts[0]
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _reads(tree):
    """``(section, line)`` of each direct read in ``tree``: ``x.get(K)``,
    ``x[K]`` and ``K in x``."""
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get" and node.args):
            k = _key(node.args[0])
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            k = _key(node.slice)
        elif (isinstance(node, ast.Compare) and len(node.ops) == 1
              and isinstance(node.ops[0], (ast.In, ast.NotIn))):
            k = _key(node.left)
        else:
            continue
        if k is not None:
            yield k, node.lineno


def _all_reads():
    out = {}
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(PKG).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        out[rel] = list(_reads(tree))
    return out


# Files whose reads of a moved section's word are of another dict, not a
# joint config: (file, word) -> what the dict is.  The guard lets these
# through and forbids every other direct read.
OTHER_KINDS = {
    ("editor/core.py", "joints"): "a parsed URDF's joints",
    ("editor/core.py", "colors"): "the MJCF export's options",
    ("editor/server/joint_rows.py", "joints"):
        "the link table's joints / a parsed URDF's joints",
    ("editor/server/routes_collision.py", "joints"):
        "the collision preview context",
    ("editor/server/routes_joints.py", "joints"): "a request's body",
    ("editor/server/urdf_mode.py", "colors"): "the served off-URDF edits",
    ("editor/server/variants.py", "joints"): "a variant's emitted names",
    ("exporter/check.py", "joints"): "the emitted names",
    ("exporter/modelparts/assemble.py", "joints"):
        "the legacy sw2urdf tree",
    ("exporter/modelparts/sw2urdf.py", "joints"): "the legacy sw2urdf tree",
    ("exporter/ros_export.py", "joints"): "a parsed URDF's joints",
}


def _forbidden(rel, k):
    return (k in MOVED and k not in READERS.get(rel, ())
            and (rel, k) not in OTHER_KINDS)


# Direct reads of the sections not moved yet (``mimic``, ``ports``,
# ``masses`` ...), per file.  The same words are keys of other dicts too (a
# parsed URDF's ``links``), which the count includes.
OTHER_READS = {
    "editor/server/commit.py": 1,
    "editor/server/export.py": 5,
    "editor/server/joint_rows.py": 2,
    "editor/server/mirror.py": 2,
    "editor/server/package.py": 4,
    "editor/server/routes_joints.py": 5,
    "editor/server/routes_links.py": 5,
    "editor/server/routes_robot.py": 5,
    "editor/server/urdf_mode.py": 4,
    "editor/server/variant_edits.py": 4,
    "exporter/check.py": 3,
    "exporter/export.py": 6,
    "exporter/graph_builder.py": 1,
    "exporter/jointcfg.py": 2,
    "exporter/mate_relation.py": 3,
    "exporter/mirror.py": 4,
    "exporter/modelparts/assemble.py": 31,
    "exporter/modelparts/com_document.py": 1,
    "exporter/modelparts/config_tree.py": 9,
    "exporter/modelparts/hardware.py": 1,
    "exporter/modelparts/mass.py": 2,
    "exporter/modelparts/sw2urdf.py": 3,
    "exporter/modelparts/tree.py": 2,
    "exporter/names.py": 1,
    "exporter/pbr.py": 2,
    "exporter/pipeline.py": 3,
    "exporter/representation.py": 6,
    "exporter/ros_export.py": 2,
    "exporter/sw2urdf_import/bridge.py": 2,
    "exporter/sw2urdf_import/payload.py": 2,
    "exporter/variant.py": 13,
}


def test_moved_sections_are_read_by_their_reader_only():
    bad = [f"{rel}:{line}: reads {k!r}" for rel, reads in _all_reads().items()
           for k, line in reads if _forbidden(rel, k)]
    assert not bad, (
        "these take a section from the config directly; ask "
        "sw2robot.exporter.namecfg (names_section, name_map, name_map_dict, "
        "rename_inverse, root_link_name) or sw2robot.exporter.sectioncfg "
        "(joints_section, joint_rows_as_written, joint_rows, colors_section, "
        "colors_map, frame_only_set) instead; a dict of another kind goes "
        "in OTHER_KINDS with the reason:\n" + "\n".join(bad))


def test_other_kinds_are_still_read():
    # an entry whose file no longer reads the word: remove it
    now = {(rel, k) for rel, reads in _all_reads().items() for k, _ in reads}
    stale = sorted(set(OTHER_KINDS) - now)
    assert not stale, f"remove from OTHER_KINDS: {stale}"


def test_other_sections_do_not_gain_readers():
    now = {rel: sum(k in OTHER for k, _ in reads)
           for rel, reads in _all_reads().items()}
    grown = [f"{rel}: {n} direct reads, {OTHER_READS.get(rel, 0)} allowed"
             for rel, n in sorted(now.items()) if n > OTHER_READS.get(rel, 0)]
    assert not grown, (
        "new direct reads of joints.yaml sections; a new reader belongs in "
        "one module of sw2robot/exporter that reads the section (as "
        "namecfg.py does for the names), not in the caller:\n"
        + "\n".join(grown))


def test_counts_only_go_down():
    # a file whose count went down: lower its entry, so it cannot go back up
    now = {rel: sum(k in OTHER for k, _ in reads)
           for rel, reads in _all_reads().items()}
    stale = [f"{rel}: {OTHER_READS[rel]} allowed, {now.get(rel, 0)} now"
             for rel in sorted(OTHER_READS) if now.get(rel, 0) < OTHER_READS[rel]]
    assert not stale, "lower OTHER_READS for:\n" + "\n".join(stale)


# --- what the reader answers ----------------------------------------------

ABSENT = object()


def _cfg(key, value):
    cfg = {"base": "base", "joints": [{"parent": "base", "child": "arm"}]}
    if value is not ABSENT:
        cfg[key] = value
    return cfg


@pytest.mark.parametrize("value, as_written, as_dict", [
    (ABSENT, {}, {}),
    (None, {}, {}),
    ({}, {}, {}),
    ({"arm": "upper"}, {"arm": "upper"}, {"arm": "upper"}),
    ({1: "one"}, {1: "one"}, {1: "one"}),
    (["arm"], ["arm"], {}),
    ("arm", "arm", {}),
])
@pytest.mark.parametrize("key", namecfg.NAME_MAPS)
def test_name_maps(key, value, as_written, as_dict):
    cfg = _cfg(key, value)
    assert namecfg.name_map(cfg, key) == as_written
    assert namecfg.name_map_dict(cfg, key) == as_dict
    assert namecfg.names_section(cfg, key) == (
        None if value is ABSENT else value)


def test_not_a_mapping_is_all_absent():
    for cfg in (None, [], "text"):
        assert namecfg.names_section(cfg, "link_names") is None
        assert namecfg.name_map(cfg, "joint_names") == {}
        assert namecfg.rename_inverse(cfg, "link_names") == {}
        assert namecfg.root_link_name(cfg) is None


def test_unknown_section_is_refused():
    with pytest.raises(ValueError):
        namecfg.names_section({}, "colors")
    with pytest.raises(ValueError):
        namecfg.name_map({}, "root_link_name")


@pytest.mark.parametrize("value, want", [
    (ABSENT, None), (None, ""), ("", ""), ("root", "root"), (5, 5)])
def test_root_link_name(value, want):
    cfg = _cfg("root_link_name", value)
    assert namecfg.root_link_name(cfg) == want
    assert namecfg.has_root_link_name(cfg) is (value is not ABSENT)


def test_rename_inverse_skips_empty_display():
    cfg = {"link_names": {"arm": "upper", "plate": "", "base": None}}
    assert rename_inverse(cfg, "link_names") == {"upper": "arm"}


def test_callers_answer_as_before():
    """The answers recorded before the readers moved here."""
    cfg = {"base": "base", "root_link_name": "root",
           "joints": [{"parent": "base", "child": "arm"},
                      {"parent": "arm", "child": "plate"}],
           "link_names": {"arm": "upper"},
           "joint_names": {"arm__plate": "wrist"}}
    names = PackageNames(cfg)
    assert names.link_keys == {"upper": "arm", "root": "base"}
    assert names.joint_keys == {"wrist": "arm__plate"}
    assert names.joint_index.match("wrist").key == "arm__plate"
    # a null root name: no root entry; absent: the root is base_link
    assert PackageNames({**cfg, "root_link_name": None}).link_keys == {
        "upper": "arm"}
    absent = {k: v for k, v in cfg.items() if k != "root_link_name"}
    assert PackageNames(absent).link_keys == {"upper": "arm",
                                              "base_link": "base"}
    # a joint_names that is not a mapping: no display names
    bad = {**cfg, "joint_names": ["wrist"]}
    assert PackageNames(bad).joint_keys == {}
    assert PackageNames(bad).joint_index.match("wrist").key is None
    assert JointIndex.from_rows(cfg["joints"], None).match(
        "arm__plate").key == "arm__plate"


# Where two readers answer one text differently today.  Each keeps its
# result; the maintainer decides which one is right.
#   text, reader A and its answer, reader B and its answer
DIFFERS = [
    ("link_names: [arm]",
     "name_map (urdf_settings link_overrides, model_index, emitted_names, "
     "the editor's rename check): the list, handed on",
     "name_map_dict / rename_inverse (PackageNames.link_keys): no renames"),
    ("joint_names: [arm__plate]",
     "name_map (urdf_settings joint_overrides, variant renamed joints): the "
     "list, handed on",
     "name_map_dict (build_model, JointIndex, validate, the editor's mimic "
     "rows): no renames"),
]


@pytest.mark.parametrize("text, a, b", DIFFERS)
def test_differs_table_is_still_true(text, a, b):
    cfg = jointcfg.loads(text)
    key = next(iter(cfg))
    assert namecfg.name_map(cfg, key) != namecfg.name_map_dict(cfg, key)


# --- joints:, colors:, frame_only: ----------------------------------------

ROWS = [{"parent": "base", "child": "arm"}, "plate"]


@pytest.mark.parametrize("value, section, as_written, rows", [
    (ABSENT, None, [], []),
    (None, None, [], []),
    ([], [], [], []),
    (ROWS, ROWS, ROWS, ROWS),          # a row that is no mapping: handed on
    ({1: "arm"}, {1: "arm"}, {1: "arm"}, []),
    ("arm", "arm", "arm", []),
    (5, 5, 5, []),
])
def test_joint_rows(value, section, as_written, rows):
    cfg = {"base": "base"}
    if value is not ABSENT:
        cfg["joints"] = value
    assert sectioncfg.joints_section(cfg) == section
    assert sectioncfg.joint_rows_as_written(cfg) == as_written
    assert sectioncfg.joint_rows(cfg) == rows


@pytest.mark.parametrize("value, section, as_map, frame_only", [
    (ABSENT, None, {}, set()),
    (None, None, {}, set()),
    ({}, {}, {}, set()),
    ({"arm": "#ff0000"}, {"arm": "#ff0000"}, {"arm": "#ff0000"}, {"arm"}),
    ({1: "#ff0000"}, {1: "#ff0000"}, {1: "#ff0000"}, {"1"}),
    (["arm", 2], ["arm", 2], {}, {"arm", "2"}),
])
def test_link_sections(value, section, as_map, frame_only):
    cfg = {}
    if value is not ABSENT:
        cfg["colors"] = cfg["frame_only"] = value
    assert sectioncfg.colors_section(cfg) == section
    assert sectioncfg.colors_map(cfg) == as_map
    assert sectioncfg.frame_only_set(cfg) == frame_only


def test_sections_of_no_mapping_are_absent():
    for cfg in (None, [], "text"):
        assert sectioncfg.joints_section(cfg) is None
        assert sectioncfg.joint_rows_as_written(cfg) == []
        assert sectioncfg.joint_rows(cfg) == []
        assert sectioncfg.colors_section(cfg) is None
        assert sectioncfg.colors_map(cfg) == {}
        assert sectioncfg.frame_only_set(cfg) == set()


def test_joint_rows_callers_answer_as_before():
    """The answers recorded before ``joints:`` moved to sectioncfg."""
    ok = {"base": "base", "joints": [{"parent": "base", "child": "arm"},
                                     {"parent": "arm", "child": "plate"}]}
    assert jointcfg.validate(ok) == []
    assert jointcfg.validate({"base": "base", "joints": None}) == []
    assert jointcfg.validate({"base": "base", "joints": {"arm": 1}}) == [
        "'joints' must be a list, got dict"]
    assert PackageNames(ok).joint_index.match("arm__plate").key == \
        "arm__plate"
    # joints: not a list -- no rows for the joint index
    bad = {**ok, "joints": {"arm": "plate"}}
    assert PackageNames(bad).joint_index.match("arm__plate").key is None


DIFFERS_SECTIONS = [
    ("joints: {arm: plate}",
     "joint_rows_as_written / joints_section (validate, build_model's "
     "user rows, the sw2urdf payload's joint ends, the editor's mirror): "
     "the mapping, handed on",
     "joint_rows (PackageNames.joint_index, check_refs): no rows"),
    ("colors: [arm]",
     "colors_section (the export's ROS, Isaac and MuJoCo packages, the "
     "editor's preview): the list, handed on",
     "colors_map (the editor's package colours): no colours"),
]


@pytest.mark.parametrize("text, a, b", DIFFERS_SECTIONS)
def test_differs_sections_is_still_true(text, a, b):
    cfg = jointcfg.loads(text)
    if "joints" in text:
        assert sectioncfg.joint_rows_as_written(cfg) != \
            sectioncfg.joint_rows(cfg)
    else:
        assert sectioncfg.colors_section(cfg) != sectioncfg.colors_map(cfg)
