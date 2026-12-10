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


def _mimic_rows(config, master):
    rows = copy.deepcopy(config["joints"])
    for row in rows:
        if row.get("child") == "arm_2":
            row["mimic"] = {"joint": master, "multiplier": 1.0}
    return rows


@pytest.mark.parametrize("changes, named", [
    ({"joint_names": {"body_1__no_such_part": "x"}},
     "joint_names: 'body_1__no_such_part' names no joint"),
    ({"joint_names": {"no_such_joint": "x"}},
     "joint_names: 'no_such_joint' names no joint"),
])
def test_a_joint_names_entry_naming_no_joint_stops_the_build(example, changes,
                                                             named):
    graph, config = example
    with pytest.raises(ConfigError, match=named):
        build_model(graph, config=_with(config, **changes))


def test_a_mimic_of_no_joint_stops_the_build(example):
    graph, config = example
    rows = _mimic_rows(config, "no_such_joint")
    with pytest.raises(ConfigError,
                       match="mimic: 'no_such_joint' names no joint"):
        build_model(graph, config=_with(config, joints=rows))


def test_joint_entries_of_an_excluded_part_go_with_it(example):
    graph, config = example
    # arm_2 mimics arm_1, whose row stays in the config but whose part this
    # build excludes: the name and the mimic are settings for a joint this
    # build does not make, so the mimic is dropped and the build goes on
    rows = _mimic_rows(config, "body_1__arm_1")
    model = build_model(graph, config=_with(
        config, joints=rows, exclude=["arm_1"],
        joint_names={"body_1__arm_1": "shoulder"}))
    follower = next(j for j in model.joints if j.child == "arm_2")
    assert "arm_1" not in {c.link_name for c in model.components}
    assert follower.mimic is None


def test_an_entry_on_a_mirrored_link_that_was_not_made_says_why(example,
                                                                tmp_path):
    graph, config = example
    limb = {"root": "arm_2", "plane": "xz", "prefix": "m_"}
    build_model(graph, config=_with(config, mirror_limbs=[limb],
                                    frame_only=["m_arm_2"]),
                meshes_dir=str(tmp_path))
    # a mirror_limbs entry the build cannot generate leaves the entries on
    # its links naming nothing: the stop says why it was not generated
    with pytest.raises(ConfigError) as e:
        build_model(graph, config=_with(
            config, mirror_limbs=[{**limb, "plane": "zz"}],
            frame_only=["m_arm_2"]), meshes_dir=str(tmp_path))
    assert "frame_only: 'm_arm_2' names no link" in str(e.value)
    assert "mirror_limbs 'arm_2' was not generated -- unknown plane 'zz'" in \
        str(e.value)
