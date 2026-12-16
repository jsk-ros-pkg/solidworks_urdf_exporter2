"""Synthetic checks for SolidWorks solving and concentric lock rotation."""
from types import SimpleNamespace

import pytest

from sw2robot.exporter.model import (
    build_mate_graph,
    extract_components,
    to_graph_state,
)
from sw2robot.exporter.state import GraphState


def _no_wrap(obj, _iface, **_kw):
    return obj


def test_extraction_records_solving_per_instance(monkeypatch, tmp_path):
    monkeypatch.setattr("sw2robot.exporter.model.as_iface", _no_wrap)
    parts = [SimpleNamespace(Name2=name, GetPathName=path, Solving=mode)
             for name, path, mode in [
                 ("rigid", "unit.SLDASM", 0), ("flexible", "unit.SLDASM", 1),
                 ("unknown", "unit.SLDASM", -1), ("part", "pin.SLDPRT", -1),
             ]]
    doc = SimpleNamespace(GetComponents=lambda _: parts)
    graph = to_graph_state(extract_components(doc), {}, set(), "test",
                           "t.SLDASM")
    path = tmp_path / "graph.json"
    graph.save(str(path))
    reloaded = GraphState.load(str(path))
    assert {c.name: c.solving for c in reloaded.components} == {
        "rigid": "rigid", "flexible": "flexible", "unknown": None,
        "part": None,
    }


@pytest.mark.parametrize("locked", [True, False])
def test_extraction_records_concentric_lock(monkeypatch, tmp_path, locked):
    def as_iface(obj, iface, *, query=False):
        if iface == "IFeature":
            assert obj is mate and query
            return feature
        return obj

    monkeypatch.setattr("sw2robot.exporter.model.as_iface", as_iface)
    a, b = (SimpleNamespace(Name2=name) for name in ("a", "b"))
    entities = [SimpleNamespace(ReferenceComponent=c, ReferenceType=4,
                                EntityParams=[0, 0, 0, 0, 0, 1, 0.01])
                for c in (a, b)]
    mate = SimpleNamespace(
        Type=1, GetMateEntityCount=lambda: 2, MateEntity=entities.__getitem__,
    )
    feature = SimpleNamespace(
        GetDefinition=lambda: SimpleNamespace(LockRotation=locked),
    )
    a.GetMates = b.GetMates = lambda: [mate]
    adjacency, ground = build_mate_graph(
        SimpleNamespace(GetComponents=lambda _: [a, b]),
        [SimpleNamespace(name=name) for name in ("a", "b")],
    )
    graph = to_graph_state([], adjacency, ground, "test", "t.SLDASM")
    path = tmp_path / "graph.json"
    graph.save(str(path))
    edge, = GraphState.load(str(path)).edges
    assert [m.lock_rotation for m in edge.mates] == [locked] * 2
