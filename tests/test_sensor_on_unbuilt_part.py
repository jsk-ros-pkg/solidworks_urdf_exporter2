"""A ``gazebo_sensors:`` entry on a part this build does not make (one a
saved configuration suppresses, here one the build excludes) is skipped
with a log line, as a joint row or a port on it is; one naming no part of
the assembly still stops the build."""

import numpy as np
import pytest

from sw2robot.exporter.model import Component, to_graph_state
from sw2robot.exporter.pipeline import normal_output


def _component(name, link_name, *, fixed=False):
    return Component(
        name=name, link_name=link_name, part_path=None, is_subassembly=False,
        world=np.eye(4), fixed=fixed, dof=0, mesh_file=None,
        sw_mass=1.0, sw_com=[0, 0, 0], sw_inertia=[1, 0, 0, 1, 0, 1],
    )


def _graph():
    comps = [_component("Base-1", "base", fixed=True),
             _component("Arm-1", "arm"),
             _component("Plate-1", "plate")]
    return to_graph_state(comps, {}, ["Base-1"], "demo", "demo.SLDASM")


def _config(sensor_link):
    return {
        "base": "base",
        "joints": [{"parent": "base", "child": "arm", "type": "fixed"},
                   {"parent": "arm", "child": "plate", "type": "fixed"}],
        "link_names": {"plate": "top_plate"},
        "ports": [{"name": "plate_tip", "parent": "plate"}],
        "gazebo_sensors": [
            {"name": "arm_contact", "type": "contact", "link": "arm"},
            {"name": "plate_contact", "type": "contact",
             "link": sensor_link},
        ],
    }


@pytest.mark.parametrize("ref", ["plate", "Plate-1", "top_plate"])
def test_sensor_on_a_part_the_build_lacks_is_skipped(ref, capsys):
    out = normal_output(_graph(), _config(ref), exclude=["Plate-1"])
    assert [s["name"] for s in out.sensors] == ["arm_contact"]
    log = capsys.readouterr().out
    assert "port skipped" in log
    assert "'plate_contact'" in log and "sensor skipped" in log


def test_sensor_on_no_part_still_stops_the_build():
    with pytest.raises(ValueError, match="which the model does not have"):
        normal_output(_graph(), _config("wheel"), exclude=["Plate-1"])
