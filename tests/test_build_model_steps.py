"""The steps of ``build_model``, each on a small assembly made up here."""

from types import SimpleNamespace

import numpy as np
import pytest

from sw2robot.exporter import report
from sw2robot.exporter.modelparts.assemble import (
    RootSettings,
    Sw2urdfSource,
    clear_movable_mass_only,
    marker_base_hint,
    root_settings,
    sw2urdf_mode,
)


def _part(name, *, fixed=False, at=(0.0, 0.0, 0.0), mass_only=False):
    world = np.eye(4)
    world[:3, 3] = at
    return SimpleNamespace(name=name, link_name=name, fixed=fixed,
                           world=world, mass_only=mass_only)


@pytest.mark.parametrize("value, mode", [
    (None, "auto"), (False, "off"), (True, "auto"), ("Require", "require"),
    ("", "auto"), ("sw2urdf_compat", "sw2urdf_compat")])
def test_sw2urdf_mode_reads_yaml_booleans_as_modes(value, mode):
    config = {} if value is None else {"sw2urdf_config": value}
    assert sw2urdf_mode(config) == (mode, mode == "sw2urdf_compat")


def test_sw2urdf_mode_refuses_an_unknown_mode():
    with pytest.raises(Exception, match="not one of auto, off"):
        sw2urdf_mode({"sw2urdf_config": "sometimes"})


def _marker(cfg=None, mode="auto"):
    return Sw2urdfSource(mode=mode, compat=False, marker="SW2URDF", cfg=cfg)


def test_marker_base_is_the_only_fixed_part(capsys):
    comps = [_part("arm"), _part("base", fixed=True), _part("plate")]
    graph = SimpleNamespace(coordinate_systems=[])
    assert marker_base_hint(graph, comps, _marker()) == "base"
    assert "base from SW2URDF marker: base" in capsys.readouterr().out


def test_marker_base_is_the_part_nearest_the_global_origin():
    origin = SimpleNamespace(name="Origin_global",
                             document_from_frame_matrix=lambda: np.eye(4))
    graph = SimpleNamespace(coordinate_systems=[origin])
    comps = [_part("arm", at=(0.5, 0, 0)), _part("base", at=(0.01, 0, 0)),
             _part("plate", at=(0.3, 0, 0))]
    assert marker_base_hint(graph, comps, _marker()) == "base"
    # two parts as near as each other: the marker decides nothing
    tied = [_part("arm", at=(0.1, 0, 0)), _part("plate", at=(-0.1, 0, 0))]
    assert marker_base_hint(graph, tied, _marker()) is None


def test_marker_base_is_not_asked_when_the_authored_tree_is_used():
    comps = [_part("base", fixed=True), _part("arm")]
    graph = SimpleNamespace(coordinate_systems=[])
    assert marker_base_hint(graph, comps, _marker(cfg={"links": {}})) is None
    assert marker_base_hint(graph, comps, _marker(mode="off")) is None


def test_mass_only_is_kept_on_a_fixed_child_only():
    comps = [_part("base", mass_only=True), _part("arm", mass_only=True),
             _part("plate", mass_only=True)]
    joints = [SimpleNamespace(child="arm", jtype="revolute"),
              SimpleNamespace(child="plate", jtype="fixed")]
    with report.collecting() as notes:
        clear_movable_mass_only(comps, joints, comps[0])
    assert [c.mass_only for c in comps] == [False, False, True]
    assert [n.message for n in notes] == [
        "mass_only ignored for 'base': it is the base link",
        "mass_only ignored for 'arm': its joint is 'revolute', not fixed"]


def test_root_settings_keep_the_component_name_on_a_falsy_rename():
    assert root_settings(None) == RootSettings()
    got = root_settings({"root_z_offset": 0.2, "root_link_name": ""})
    assert got.z_offset == 0.2 and got.link_name == ""
