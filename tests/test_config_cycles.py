"""A joint config whose entries resolve to opposite directions builds a tree."""
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "sts3215_quadruped.graph.json"


def test_parent_chain_reports_a_cycle():
    from sw2robot.exporter.model import _parent_chain

    assert _parent_chain({"c": "b", "b": "a"}, "c") == ["b", "a"]
    with pytest.raises(ValueError, match="cycle"):
        _parent_chain({"a": "b", "b": "a"}, "a")


def test_entries_meeting_in_kept_subassemblies_do_not_loop(capsys):
    """Two parts of different legs joined both ways: once each leg is kept
    whole, the entries say leg 1 -> leg 2 and leg 2 -> leg 1.  The first one
    stands, the second is reported, and every link still reaches the base."""
    from sw2robot.exporter import model as M
    from sw2robot.exporter.state import GraphState

    graph = GraphState.load(str(FIXTURE))
    config = {
        "no_expand": ["leg_left-1", "leg_left-2"],
        "joints": [
            {"parent": "leg_left_1__leg_link1_2",
             "child": "leg_left_2__leg_link1_2", "type": "fixed"},
            {"parent": "leg_left_2__bracket_outline_1",
             "child": "leg_left_1__bracket_outline_1", "type": "fixed"},
        ],
    }
    model = M.build_model(graph, config=config)
    assert "closes a cycle" in capsys.readouterr().out
    parent_of = {j.child: j.parent for j in model.joints}
    links = {c.link_name for c in model.components}
    for link in links - {model.base_link}:
        assert model.base_link in M._parent_chain(parent_of, link)
    assert parent_of["leg_left_2"] == "leg_left_1"
