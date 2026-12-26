"""joints.yaml's name sections are read in one place.

``link_names:``, ``joint_names:`` and ``root_link_name:`` are read by
:mod:`sw2robot.exporter.namecfg` only; a file that takes one of them from a
config directly (``cfg.get("link_names")``, ``cfg["joint_names"]``,
``"root_link_name" in cfg``) fails here.  The other top-level sections are
not moved yet: :data:`OTHER_READS` counts each file's direct reads of them
today, and a file may go down, not up.
"""

import ast
import pathlib

import pytest

from sw2robot.exporter import jointcfg, namecfg
from sw2robot.exporter.jointref import JointIndex
from sw2robot.exporter.names import PackageNames, rename_inverse

PKG = pathlib.Path(__file__).resolve().parent.parent / "sw2robot"
READER = "exporter/namecfg.py"
MOVED = set(namecfg.SECTIONS)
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


# Direct reads of the sections not moved yet (``joints:``, ``mimic``,
# ``ports`` ...), per file.  The same words are keys of other dicts too (a
# parsed URDF's ``joints``), which the count includes.
OTHER_READS = {
    "editor/core.py": 6,
    "editor/server/commit.py": 1,
    "editor/server/export.py": 5,
    "editor/server/joint_rows.py": 6,
    "editor/server/mirror.py": 3,
    "editor/server/package.py": 6,
    "editor/server/routes_collision.py": 1,
    "editor/server/routes_joints.py": 7,
    "editor/server/routes_links.py": 5,
    "editor/server/routes_robot.py": 5,
    "editor/server/urdf_mode.py": 6,
    "editor/server/variant_edits.py": 4,
    "editor/server/variants.py": 1,
    "exporter/check.py": 4,
    "exporter/export.py": 9,
    "exporter/graph_builder.py": 1,
    "exporter/jointcfg.py": 3,
    "exporter/mate_relation.py": 3,
    "exporter/mirror.py": 4,
    "exporter/modelparts/assemble.py": 35,
    "exporter/modelparts/com_document.py": 1,
    "exporter/modelparts/config_tree.py": 10,
    "exporter/modelparts/hardware.py": 1,
    "exporter/modelparts/mass.py": 2,
    "exporter/modelparts/sw2urdf.py": 8,
    "exporter/modelparts/tree.py": 2,
    "exporter/names.py": 4,
    "exporter/pbr.py": 2,
    "exporter/pipeline.py": 3,
    "exporter/representation.py": 6,
    "exporter/ros_export.py": 3,
    "exporter/sw2urdf_import/bridge.py": 2,
    "exporter/sw2urdf_import/payload.py": 2,
    "exporter/variant.py": 13,
}


def test_name_sections_are_read_by_namecfg_only():
    bad = [f"{rel}:{line}: reads {k!r}" for rel, reads in _all_reads().items()
           if rel != READER for k, line in reads if k in MOVED]
    assert not bad, (
        "these take a name section from the config directly; ask "
        "sw2robot.exporter.namecfg (names_section, name_map, name_map_dict, "
        "rename_inverse, root_link_name) instead:\n" + "\n".join(bad))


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
