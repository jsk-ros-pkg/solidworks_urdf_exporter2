"""A coordinate system in a sub-assembly the robot uses more than once is
named alike in the normal build and in a build variant.

The normal build names each copy's frame link after the link it sits on, the
sub-assembly it keeps whole.  A variant starts from the model with every
sub-assembly expanded, where that link is the part the frame was drawn on;
the variant still names the frame as the normal build does, so a
``gazebo_sensors:`` entry naming the normal build's frame link places the
sensor on the same frame in both.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "jefy"
SUB = "foot_left_krs.SLDASM"
OWNER = "bracket_outline_krs-1"
FRAME = "toe"
# the normal build's frame links: one per copy of the foot
FRAMES = ["leg_left_krs_1__foot_left_krs_1_toe",
          "leg_left_krs_2__foot_left_krs_1_toe"]
SENSOR = {"name": "toe_imu", "type": "imu", "link": FRAMES[0]}


def _graph_and_config(tmp_path):
    from sw2robot.exporter.state import GraphState

    raw = json.loads((EXAMPLE / "graph.json").read_text(encoding="utf-8"))
    sub = next(s for path, s in raw["subassemblies"].items()
               if path.endswith(SUB))
    owner = next(c for c in sub["components"] if c["name"] == OWNER)
    sub["coordinate_systems"] = [{"name": FRAME,
                                  "document_from_frame": owner["world"],
                                  "owner_component": OWNER}]
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    shutil.copy(EXAMPLE / "jefy.joints.yaml", tmp_path / "jefy.joints.yaml")
    cfg = yaml.safe_load((tmp_path / "jefy.joints.yaml").read_text())
    cfg["gazebo_sensors"] = [dict(SENSOR)]
    return GraphState.load(str(path)), cfg


def _world(model, name):
    from sw2robot.exporter.variant import _pose_matrix, link_frames

    port = next(p for p in model.ports if p.name == name)
    return link_frames(model)[port.parent_link] \
        @ _pose_matrix(port.xyz, port.rpy)


def test_a_variant_names_a_repeated_frame_as_the_normal_build(tmp_path):
    pytest.importorskip("skrobot")
    from sw2robot.exporter.pipeline import normal_output, variant_output

    graph, cfg = _graph_and_config(tmp_path)
    normal = normal_output(graph, cfg)
    variant = variant_output(graph, cfg, "modules")
    for out in (normal, variant):
        names = {p.name for p in out.model.ports}
        assert set(FRAMES) <= names
        assert [s["link"] for s in out.sensors] == [FRAMES[0]]
    for name in FRAMES:
        np.testing.assert_allclose(_world(variant.model, name),
                                   _world(normal.model, name), atol=1e-6)
