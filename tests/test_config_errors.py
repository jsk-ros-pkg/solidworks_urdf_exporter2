"""A joint config setting the build cannot apply as written stops the build
with a ``ConfigError`` naming it, instead of a warning line and a URDF
without it.  A part of the assembly that this model does not hold (excluded)
is not such a setting: rows and ports naming it go with it."""
import copy
import os

import pytest
import yaml

from sw2robot.exporter.jointcfg import ConfigError
from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import GraphState

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(
    __file__))), "examples", "hook_robot")


@pytest.fixture(scope="module")
def example():
    if not os.path.isfile(os.path.join(PKG, "graph.json")):
        pytest.skip("missing hook_robot example")
    graph = GraphState.load(os.path.join(PKG, "graph.json"))
    with open(os.path.join(PKG, "hook_robot.joints.yaml"),
              encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return graph, config


def _with(config, **changes):
    out = copy.deepcopy(config)
    out.update(changes)
    return out


@pytest.mark.parametrize("changes, named", [
    ({"coordinate_system_links": "sometimes"}, "coordinate_system_links"),
    ({"sw2urdf_config": "maybe"}, "sw2urdf_config"),
    ({"reference_axes": "maybe"}, "reference_axes"),
    ({"force_fixed": [["no_such_a", "no_such_b"]]}, "force_fixed"),
    ({"base": "no_such_part"}, "no_such_part"),
    ({"masses": [1.0]}, "masses"),
    ({"masses": {"arm_1": 0}}, "masses: 'arm_1'"),
    ({"mass_only": {"hook_1": True}}, "mass_only"),
    ({"ports": [{"parent": "no_such_part"}]}, "ports: parent 'no_such_part'"),
], ids=["cs-mode", "sw2urdf", "ref-axes", "force-fixed", "base", "masses-type",
        "mass-zero", "mass-only-type", "port"])
def test_a_setting_the_build_cannot_apply_stops_it(example, changes, named):
    graph, config = example
    build_model(graph, config=config)          # the example itself builds
    with pytest.raises(ConfigError) as e:
        build_model(graph, config=_with(config, **changes))
    assert named in str(e.value)


def test_a_row_naming_no_part_stops_the_build(example):
    graph, config = example
    rows = config["joints"] + [{"parent": "body_1", "child": "arm_9",
                                "type": "fixed"}]
    with pytest.raises(ConfigError, match="'arm_9', which is no part"):
        build_model(graph, config=_with(config, joints=rows))


def test_rows_and_ports_of_an_excluded_part_go_with_it(example):
    graph, config = example
    model = build_model(graph, config=_with(
        config, exclude=["arm_2"], ports=[{"parent": "arm_2"}]))
    assert "arm_2" not in {c.link_name for c in model.components}
    assert model.ports == []


def test_a_force_fixed_pair_with_an_excluded_part_goes_with_it(example):
    """A weld naming an excluded part is skipped, as a row naming it is."""
    graph, config = example
    model = build_model(graph, config=_with(
        config, exclude=["arm_2"], force_fixed=[["body_1", "arm_2"]]))
    assert "arm_2" not in {c.link_name for c in model.components}


def test_a_base_that_is_excluded_says_so(example):
    graph, config = example
    with pytest.raises(ConfigError, match="'arm_2' names a part this build "
                                          "excludes"):
        build_model(graph, config=_with(config, exclude=["arm_2"],
                                        base="arm_2"))


@pytest.mark.parametrize("section, value", [
    ("masses", {"no_such_link": 0.5}),
    ("densities", {"no_such_link": 1000.0}),
    ("colors", {"no_such_link": "#ff0000"}),
    ("mass_only", ["no_such_link"]),
    ("frame_only", ["no_such_link"]),
])
def test_a_per_link_entry_naming_no_part_stops_the_build(example, section,
                                                          value):
    graph, config = example
    with pytest.raises(ConfigError,
                       match=f"{section}: 'no_such_link' names no link"):
        build_model(graph, config=_with(config, **{section: value}))


def test_per_link_entries_of_an_excluded_part_go_with_it(example):
    graph, config = example
    model = build_model(graph, config=_with(
        config, exclude=["arm_2"], masses={"arm_2": 0.5},
        frame_only=["arm_2"]))
    assert "arm_2" not in {c.link_name for c in model.components}
