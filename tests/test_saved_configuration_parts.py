"""A shared joints.yaml row naming a part another saved configuration has
is left out of the configuration that suppresses it, not refused.

A suppressed component is in no record of its configuration's graph.json;
the parts of every saved configuration of the package
(:func:`~sw2robot.exporter.name_index.cad_part_names`) tell such a row from
a misspelt one, for every section, through the one function.
"""
import pytest
from test_absent_refs import LINK_ROWS, _config, _parts

from sw2robot.exporter import snapshots
from sw2robot.exporter.jointcfg import ConfigError
from sw2robot.exporter.linkref import ABSENT_POLICY
from sw2robot.exporter.model import to_graph_state
from sw2robot.exporter.name_index import cad_part_names
from sw2robot.exporter.pipeline import normal_output
from sw2robot.exporter.state import GraphState
from sw2robot.exporter.variant import variant_inputs

NAMES = ("Default", "No plate")


def _save(folder, comps, name):
    graph = to_graph_state(comps, {}, ["Base-1"], "demo", "demo.SLDASM")
    graph.configuration, graph.configurations = name, list(NAMES)
    (folder / "meshes").mkdir(parents=True)
    graph.save(folder / "graph.json")


@pytest.fixture
def package(tmp_path):
    """``Default`` holds base, arm and plate; ``No plate`` suppresses the
    plate, so its graph names it nowhere.  The package root holds
    ``Default``."""
    pkg = tmp_path / "demo"
    paths = {name: f"{snapshots.STORE}/{i}" for i, name in enumerate(NAMES)}
    _save(pkg / paths["Default"], _parts(), "Default")
    _save(pkg / paths["No plate"],
          [c for c in _parts() if c.link_name != "plate"], "No plate")
    index = {"active": "Default", "snapshots": paths}
    snapshots.write(pkg, index)
    snapshots.activate(pkg, index)
    return pkg


def _no_plate(pkg):
    index = snapshots.read(pkg)
    return GraphState.load(snapshots.snapshot_dir(pkg, index, "No plate")
                           / snapshots.GRAPH_FILE)


def test_the_parts_of_every_saved_configuration_are_parts(package):
    graph = _no_plate(package)
    assert "plate" not in {c.link_name for c in graph.components}
    assert "plate" in cad_part_names(graph)
    root = GraphState.load(package / "graph.json")
    assert cad_part_names(root) == cad_part_names(graph)


@pytest.mark.parametrize("section", sorted(LINK_ROWS))
def test_a_row_on_a_suppressed_part_is_skipped(package, section, capsys):
    out = normal_output(_no_plate(package), _config(section, "plate"))
    assert "plate" not in {c.link_name for c in out.model.components}
    lines = [ln for ln in capsys.readouterr().out.splitlines()
             if ln.lstrip().startswith(f"{section}:")
             and "is not in this model;" in ln]
    assert len(lines) == 1, lines


@pytest.mark.parametrize("section", sorted(
    s for s in LINK_ROWS if ABSENT_POLICY[s].unknown_stops))
def test_a_misspelt_row_is_still_refused(package, section):
    with pytest.raises((ConfigError, ValueError), match="names no link"):
        normal_output(_no_plate(package), _config(section, "plate_9"))


def test_a_variant_builds_the_suppressing_configuration(package):
    cfg = _config("joints", "plate")
    cfg["variants"] = {"no_plate": {"configuration": "No plate"}}
    root = GraphState.load(package / "graph.json")
    graph, cfg, _ = variant_inputs(root, cfg, "no_plate", pkg_dir=str(package))
    assert graph.configuration == "No plate"
    out = normal_output(graph, cfg)
    assert {c.link_name for c in out.model.components} == {"base", "arm"}


def test_a_graph_built_in_memory_knows_its_own_parts():
    graph = to_graph_state(_parts(), {}, ["Base-1"], "demo", "demo.SLDASM")
    assert {"base", "arm", "plate"} <= cad_part_names(graph)
