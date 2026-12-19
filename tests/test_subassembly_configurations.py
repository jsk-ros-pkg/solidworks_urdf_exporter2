"""A sub-assembly used in two configurations keeps the internals of each.

The extract read a sub-assembly file once, in the configuration of its first
instance.  A right hand placed as another configuration of the left one then
got the left hand's parts: their configurations (so their meshes), their
poses and their suppression.

SolidWorks is a fake: a document has an active configuration, and what its
components are depends on it, as in the COM API.
"""
import contextlib
import io
import os

import numpy as np
import pytest
import trimesh

import sw2robot.exporter.mesh as mesh_mod
from sw2robot.exporter.instance_tree import InstanceTree, subgraph_key
from sw2robot.exporter.mesh import _MIN_MESH_BYTES, export_subgraph_meshes
from sw2robot.exporter.model import (
    build_model,
    extract_components,
    extract_subgraphs,
    to_graph_state,
)
from sw2robot.exporter.state import GraphState

HAND, FINGER = "X:/fake/hand.SLDASM", "X:/fake/finger.SLDPRT"
PALM, PIN = "X:/fake/palm.SLDPRT", "X:/fake/pin.SLDPRT"
RIGHT = subgraph_key(HAND, "right")


class _Transform:
    def __init__(self, x):
        self.ArrayData = [1, 0, 0, 0, 1, 0, 0, 0, 1, x, 0, 0, 1]


class _Comp:
    """An IComponent2: one instance, in one configuration of its file."""

    def __init__(self, name, path, config, x=0.0, doc=None, suppressed=False):
        self.Name2, self.GetPathName = name, path
        self.ReferencedConfiguration = config
        self.Transform2 = _Transform(x)
        self.Solving, self.Visible = -1, True
        self._doc, self._suppressed = doc, suppressed

    def GetSuppression(self):
        return 0 if self._suppressed else 2

    def GetModelDoc2(self):
        return self._doc

    def IsFixed(self):
        return False

    def GetMates(self):
        return None


class _Doc:
    """An IModelDoc2 whose components depend on the shown configuration."""

    def __init__(self, components, active=None, frozen=False):
        self._components, self.active = components, active
        self._frozen = frozen       # ShowConfiguration2 has no effect

    @property
    def ConfigurationManager(self):
        active = type("Config", (), {"Name": self.active})
        return type("Manager", (), {"ActiveConfiguration": active})

    def ShowConfiguration2(self, name):
        if not self._frozen:
            self.active = name
        return not self._frozen

    def GetComponents(self, _top_level):
        if isinstance(self._components, dict):
            return self._components[self.active]
        return self._components


@pytest.fixture(autouse=True)
def _no_com(monkeypatch):
    for module in ("model", "mesh"):
        monkeypatch.setattr(f"sw2robot.exporter.{module}.as_iface",
                            lambda obj, _iface, **_kw: obj)


def _assembly(frozen=False, second="right"):
    """``hand-1`` in ``left`` and ``hand-2`` in ``second``; the right hand
    has a finger of another configuration, elsewhere, and no pin."""
    def hand(config, x, pin_suppressed):
        return [_Comp("palm-1", PALM, "Default"),
                _Comp("finger-1", FINGER, config, x),
                _Comp("pin-1", PIN, "Default", 0.01,
                      suppressed=pin_suppressed)]
    doc = _Doc({"left": hand("left", 0.1, False),
                "right": hand("right", -0.1, True)},
               active="left", frozen=frozen)
    return _Doc([_Comp("hand-1", HAND, "left", 0.0, doc),
                 _Comp("hand-2", HAND, second, 1.0, doc),
                 _Comp("hand-3", HAND, second, 2.0, doc)])


def _extract(doc):
    with contextlib.redirect_stdout(io.StringIO()) as log:
        comps = extract_components(doc)
        configurations = {}
        subs = extract_subgraphs(doc, comps,
                                 configurations_out=configurations)
    return comps, subs, configurations, log.getvalue()


def _graph(comps, subs, configurations, **kw):
    return to_graph_state(comps, {}, {"hand-1"}, "r", "r.SLDASM",
                          subassemblies=subs,
                          subassembly_configurations=configurations, **kw)


def _parts(graph, name):
    return [(p.node.name, p.configuration, p.document[0, 3])
            for p in InstanceTree(graph).find(name).placed_parts()]


LEFT_PARTS = [("finger-1", "left", 0.1), ("palm-1", "Default", 0.0),
              ("pin-1", "Default", 0.01)]
RIGHT_PARTS = [("finger-1", "right", -0.1), ("palm-1", "Default", 0.0)]


def test_each_instance_gets_its_own_configurations_parts(tmp_path):
    comps, subs, configurations, log = _extract(_assembly())
    assert configurations == {HAND: "left", RIGHT: "right"}
    graph = _graph(comps, subs, configurations)
    path = str(tmp_path / "graph.json")
    graph.save(path)
    for g in (graph, GraphState.load(path)):
        assert _parts(g, "hand-1") == LEFT_PARTS
        assert _parts(g, "hand-2") == _parts(g, "hand-3") == RIGHT_PARTS
    assert log.count("sub-assembly hand.SLDASM") == 2


def test_one_configuration_is_stored_as_before():
    comps, subs, configurations, _ = _extract(_assembly(second="left"))
    assert list(subs) == [HAND] and configurations == {HAND: "left"}
    assert _parts(_graph(comps, subs, configurations), "hand-2") == LEFT_PARTS


def test_a_configuration_that_cannot_be_shown_is_not_stored_as_its_own():
    """The document stays on ``left``: reading it again would store the left
    hand's parts under ``right``."""
    comps, subs, configurations, log = _extract(_assembly(frozen=True))
    assert list(subs) == [HAND] and configurations == {HAND: "left"}
    assert "does not show its configuration 'right'" in log
    tree = InstanceTree(_graph(comps, subs, configurations))
    assert tree.in_recorded_configuration(tree.find("hand-1"))
    assert not tree.in_recorded_configuration(tree.find("hand-2"))


def test_an_older_graph_reads_as_before():
    """One sub-graph per file, its configuration not recorded."""
    comps, subs, _, _ = _extract(_assembly())
    old = _graph(comps, {HAND: subs[HAND]}, {})
    assert old.subassemblies[HAND].configuration is None
    assert _parts(old, "hand-1") == _parts(old, "hand-2") == LEFT_PARTS
    tree = InstanceTree(old)
    assert not tree.in_recorded_configuration(tree.find("hand-1"))


@pytest.fixture
def fake_export(monkeypatch):
    def _fake(app, path, out, config=None):
        line = f"{os.path.basename(path)}@{config}\n".encode()
        with open(out, "wb") as f:
            f.write(line + b"x" * _MIN_MESH_BYTES)
        return True

    monkeypatch.setattr(mesh_mod, "_export_by_opening", _fake)
    monkeypatch.setattr(mesh_mod, "_refresh_mass_with_config",
                        lambda app, comp: None)


def test_each_configurations_part_has_its_own_mesh(tmp_path, fake_export):
    _, subs, _, _ = _extract(_assembly())
    meshes = tmp_path / "meshes"
    with contextlib.redirect_stdout(io.StringIO()):
        export_subgraph_meshes(None, subs, str(meshes), by_path={})
    held = {}
    for key, (children, _adj, _ground) in subs.items():
        for c in children:
            with open(tmp_path / c.mesh_file, "rb") as f:
                held[key, c.name] = f.readline().decode().strip()
    assert held[HAND, "finger-1"] == "finger.SLDPRT@left"
    assert held[RIGHT, "finger-1"] == "finger.SLDPRT@right"
    # the file's own names do not depend on its other configurations
    assert subs[HAND][0][0].mesh_file == "meshes/hand__finger_1.3dxml"


def test_a_build_draws_and_expands_each_hand_as_its_own(tmp_path):
    """Kept whole and bent, the right hand is drawn from its own finger;
    expanded, its links are its own parts."""
    comps, subs, configurations, _ = _extract(_assembly())
    (tmp_path / "meshes").mkdir()
    for name, size in (("left", 0.02), ("right", 0.04), ("hand", 0.5),
                       ("other", 0.01)):
        trimesh.creation.box([size] * 3).export(
            tmp_path / "meshes" / f"{name}.stl")
    for children, _adj, _ground in subs.values():
        for c in children:
            c.mesh_file = "meshes/" + (c.configuration if c.name == "finger-1"
                                       else "other") + ".stl"
    for c in comps:
        c.mesh_file = "meshes/hand.stl"
    bent = np.eye(4)
    bent[:3, 3] = (1.0, 0.3, 0.0)
    graph = _graph(comps, subs, configurations,
                   deep_worlds={"hand-2/finger-1": [float(v) for v
                                                    in bent.ravel()]})

    def build(config):
        with contextlib.redirect_stdout(io.StringIO()):
            return {c.name: c for c in build_model(
                graph, config=config,
                meshes_dir=str(tmp_path / "meshes")).components}

    whole = build({"no_expand": ["hand"]})
    shape = trimesh.load(tmp_path / whole["hand-2"].mesh_file, force="mesh")
    assert shape.bounds[1][1] == pytest.approx(0.3 + 0.04 / 2)
    assert whole["hand-3"].mesh_file == "meshes/hand.stl"
    parts = build({"expand": ["hand"]})
    assert parts["hand-1/finger-1"].configuration == "left"
    assert parts["hand-2/finger-1"].configuration == "right"
    assert "hand-1/pin-1" in parts and "hand-2/pin-1" not in parts
