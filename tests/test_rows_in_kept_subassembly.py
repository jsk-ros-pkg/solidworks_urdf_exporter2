"""A joint config written by a build that expanded a sub-assembly names its
parts by their expanded names (``<instance link>__<part link>``, or the path
``<instance>/<part>``).  When a later build keeps that sub-assembly whole and
its link no longer carries the CAD name (an embedded SW2URDF config renames
it), such a row cannot be placed; it names a part of the assembly all the
same, so it is skipped with a line, as rows naming an excluded part are --
not refused as a misspelt name.  A name that matches no part at any depth
still stops the build."""
import contextlib
import io
import os

import pytest
import yaml

from sw2robot.exporter.jointcfg import ConfigError
from sw2robot.exporter.model import build_model, cad_part_names, resolve_directed
from sw2robot.exporter.state import GraphState

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(
    __file__))), "examples", "jefy")
# a sub-assembly the example keeps whole, inside an expanded one, and two of
# its parts by the names an expansion of it would give them
KEPT = "leg_left_krs_1__foot_left_krs_1"
INSIDE = (f"{KEPT}__bracket_outline_krs_1", f"{KEPT}__M2x6_lowhead_1")


@pytest.fixture(scope="module")
def example():
    if not os.path.isfile(os.path.join(PKG, "graph.json")):
        pytest.skip("missing example")
    graph = GraphState.load(os.path.join(PKG, "graph.json"))
    with open(os.path.join(PKG, "jefy.joints.yaml"), encoding="utf-8") as f:
        config = yaml.safe_load(f)
    with contextlib.redirect_stdout(io.StringIO()):
        model = build_model(graph, config=config)
    return graph, model


@pytest.fixture
def renamed(example):
    """The model's components with the kept sub-assembly's link renamed, as
    an SW2URDF config renames it."""
    graph, model = example
    comps = list(model.components)
    kept = next(c for c in comps if c.link_name == KEPT)
    old = kept.link_name
    kept.link_name = "renamed_foot"
    yield graph, comps
    kept.link_name = old


def test_parts_inside_a_kept_sub_assembly_are_known_by_their_expanded_names(
        example):
    graph, model = example
    assert not set(INSIDE) & {c.link_name for c in model.components}
    names = cad_part_names(graph)
    for name in INSIDE:
        assert name.lower() in names
    assert "leg_left_krs-1/foot_left_krs-1/bracket_outline_krs-1" in names


def test_a_row_naming_parts_inside_a_renamed_kept_sub_assembly_is_skipped(
        renamed, capsys):
    graph, comps = renamed
    rows = [{"parent": INSIDE[0], "child": INSIDE[1], "type": "fixed"}]
    assert resolve_directed(comps, rows,
                            cad_names=cad_part_names(graph)) == []
    assert "a part it names is not in this model; skipped" in (
        capsys.readouterr().out)


def test_a_misspelt_name_inside_a_kept_sub_assembly_still_stops_the_build(
        renamed):
    graph, comps = renamed
    rows = [{"parent": INSIDE[0], "child": f"{KEPT}__no_such_part_9",
             "type": "fixed"}]
    with pytest.raises(ConfigError, match=r"'.*no_such_part_9', which is no "
                                          "part"):
        resolve_directed(comps, rows, cad_names=cad_part_names(graph))
