"""Overriding joint settings: mappings merge, lists and scalars replace."""
from sw2robot.exporter.jointcfg import merge_settings


def test_mappings_merge_recursively():
    shared = {"joint_names": {"a": "hip", "b": "knee"}, "colors": {"x": {"rgba": [1, 0, 0, 1]}}}
    override = {"joint_names": {"b": "elbow"}, "colors": {"x": {"material": "steel"}}}
    assert merge_settings(shared, override) == {
        "joint_names": {"a": "hip", "b": "elbow"},
        "colors": {"x": {"rgba": [1, 0, 0, 1], "material": "steel"}},
    }


def test_lists_and_scalars_replace():
    shared = {"joints": [{"parent": "a", "child": "b"}], "density": 1000, "frame_only": ["c"]}
    override = {"joints": [{"parent": "a", "child": "d"}], "density": 1200}
    merged = merge_settings(shared, override)
    assert merged["joints"] == [{"parent": "a", "child": "d"}]
    assert merged["density"] == 1200 and merged["frame_only"] == ["c"]


def test_inputs_are_left_unchanged():
    shared = {"joint_names": {"a": "hip"}}
    override = {"joint_names": {"a": "knee"}}
    merge_settings(shared, override)
    assert shared == {"joint_names": {"a": "hip"}} and override == {"joint_names": {"a": "knee"}}
