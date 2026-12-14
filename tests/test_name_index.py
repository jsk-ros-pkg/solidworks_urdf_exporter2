"""One index of the names of parts and sub-assembly instances.

The graph is synthetic: a fixed ``base``, a sub-assembly instance
``bracket-1`` (two plates, rigid inside) and a part ``bracket_1__plate_1``
at the top level whose link name is the one an expansion of ``bracket-1``
gives its first plate, so the expansion has to suffix it (left out where
the test is not about it).
"""
import contextlib
import io

import numpy as np
import pytest

from sw2robot.exporter.instance_tree import InstanceTree
from sw2robot.exporter.model import build_model
from sw2robot.exporter.name_index import (
    BASE,
    EXACT,
    EXACT_NOCASE,
    ROW_END,
    RULES,
    SUBSTRING_NOCASE,
    NameIndex,
    below,
    expanded_link_name,
    matches,
    rule_matches,
    unique_link,
    within,
)
from sw2robot.exporter.representation import RepresentationPolicy
from sw2robot.exporter.state import ComponentState, GraphState, SubGraph
from sw2robot.exporter.variant import migrate_legacy


def _comp(name, xyz=(0, 0, 0), part_path=None, link_name=None):
    w = np.eye(4)
    w[:3, 3] = xyz
    c = ComponentState(name=name,
                       link_name=link_name or name.replace("-", "_"),
                       world=[float(x) for x in w.flatten()], fixed=False)
    if part_path:
        c.is_subassembly = True
        c.part_path = part_path
    return c


def _graph(clash=True):
    p1, p2 = _comp("plate-1"), _comp("plate-2", (0, 0, 0.01))
    p1.fixed = True
    bracket = SubGraph(components=[p1, p2], edges=[], ground=["plate-1"])
    base = _comp("base")
    base.fixed = True
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[base, _comp("bracket-1", (0.2, 0, 0), "bracket.SLDASM")]
        + ([_comp("clash-1", (0.4, 0, 0), link_name="bracket_1__plate_1")]
           if clash else []),
        edges=[], ground=["base"],
        subassemblies={"bracket.SLDASM": bracket})


def _build(config, clash=True):
    with contextlib.redirect_stdout(io.StringIO()):
        return build_model(_graph(clash), config=config)


def test_every_config_key_states_its_rule():
    for key in ("expand", "no_expand", "sw2urdf_hold", "exclude", "joints",
                "base", "force_fixed", "axis_joints", "link_sections",
                "ports", "cad_part", "variant_subassemblies",
                "legacy_expand", "legacy_no_expand",
                "legacy_subassembly_keys"):
        assert key in RULES
    assert RULES["expand"].how == SUBSTRING_NOCASE
    assert RULES["sw2urdf_hold"].how == EXACT_NOCASE
    assert RULES["variant_subassemblies"].how == EXACT
    assert RULES["joints"].how == ROW_END
    assert RULES["base"].how == BASE


def test_pattern_rules():
    assert matches(SUBSTRING_NOCASE, ["BRACKET"], "bracket-1/plate-1")
    assert matches(SUBSTRING_NOCASE, [""], "anything")
    assert not matches(EXACT_NOCASE, ["bracket"], "bracket-1")
    assert matches(EXACT_NOCASE, ["Bracket-1"], "bracket-1")
    assert not matches(EXACT, ["Bracket-1"], "bracket-1")
    with pytest.raises(ValueError):
        matches(ROW_END, ["x"], "x")
    assert within("a-1/b-1", "a-1") and within("a-1", "a-1")
    assert below("a-1/b-1", "a-1") and not below("a-1", "a-1")
    assert not within("a-10", "a-1")


def test_unique_link_suffixes_a_taken_name():
    used = {"a__b"}
    assert unique_link("a__b", used) == "a__b_2"
    assert unique_link("a__b", used) == "a__b_3"
    assert expanded_link_name("arm_1", "plate-1") == "arm_1__plate_1"


def test_tree_and_build_give_an_expanded_part_the_same_link_name():
    tree = InstanceTree(_graph())
    model = _build({"expand": ["bracket"]})
    built = {c.name: c.link_name for c in model.components}
    for node in tree:
        if node.path in built:
            assert node.link_name == built[node.path]
    # the clash with the top-level part is suffixed in both
    assert built["bracket-1/plate-1"] == "bracket_1__plate_1_2"


def test_a_kept_whole_instance_answers_to_its_parts_names():
    model = _build({"no_expand": ["bracket"]})
    index = NameIndex(model.components)
    assert index.collapsed_candidates("bracket-1/plate-2") == ["bracket-1"]
    assert index.collapsed_candidates("bracket_1__plate_2") == ["bracket-1"]
    assert index.row_end("bracket_1__plate_2") == (["bracket-1"], False)
    assert index.holder("bracket-1/plate-2") == "bracket-1"
    assert index.base("BRACKET-1").name == "bracket-1"


def test_an_expanded_instance_answers_to_its_own_name():
    model = _build({"expand": ["bracket"]}, clash=False)
    index = NameIndex(model.components)
    assert index.expanded_members("bracket-1") == [
        "bracket-1/plate-1", "bracket-1/plate-2"]
    cands, expanded = index.row_end("bracket_1")
    assert expanded and set(cands) == {"bracket-1/plate-1",
                                       "bracket-1/plate-2"}
    # the expanded instance roots at the plate fixed to its frame
    assert index.base("bracket-1").name == "bracket-1/plate-1"
    assert index.holder("bracket-1/plate-2/hole-1") == "bracket-1/plate-2"


def test_policy_and_legacy_variant_read_expand_by_the_same_rule():
    graph = _graph()
    config = {"expand": ["BRACK"], "no_expand": []}
    policy = RepresentationPolicy.from_config(graph, config)
    assert policy.names_expand("bracket-1")
    assert rule_matches("legacy_expand", config["expand"], "bracket-1")
    with contextlib.redirect_stdout(io.StringIO()):
        out = migrate_legacy({**config, "subassembly_modes": {}}, graph)
    assert out["subassemblies"] == {"bracket-1": "expand"}
