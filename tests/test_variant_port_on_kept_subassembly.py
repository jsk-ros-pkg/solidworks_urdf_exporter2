"""A port on a sub-assembly the normal build keeps as one link keeps its world
pose in a build variant that expands it (issue #376)."""
from pathlib import Path

import numpy as np
import pytest
import yaml

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "jefy"
FOOT = "leg_left_krs_1__foot_left_krs_1"
PORT = {"name": "foot_lf", "parent": FOOT,
        "xyz": [0.0, 0.0, -0.01], "rpy": [0.0, 0.0, 0.0]}


def _port_world(model, name):
    from sw2robot.exporter.variant import _pose_matrix, link_frames

    port = next(p for p in model.ports if p.name == name)
    return link_frames(model)[port.parent_link] \
        @ _pose_matrix(port.xyz, port.rpy)


def test_port_keeps_the_normal_builds_pose():
    pytest.importorskip("skrobot")
    from sw2robot.exporter.state import GraphState
    from sw2robot.exporter.variant import build_variant, quiet_normal_model

    graph = GraphState.load(str(EXAMPLE / "graph.json"))
    cfg = yaml.safe_load((EXAMPLE / "jefy.joints.yaml").read_text())
    cfg["ports"] = [PORT]
    normal = quiet_normal_model(graph, cfg)
    assert next(p for p in normal.ports if p.name == "foot_lf") \
        .parent_link == FOOT
    variant, _plan = build_variant(graph, cfg, "modules")
    np.testing.assert_allclose(_port_world(variant, "foot_lf"),
                               _port_world(normal, "foot_lf"), atol=1e-6)
