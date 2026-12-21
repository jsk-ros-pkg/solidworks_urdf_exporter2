"""A joint turned to ``-q`` turns its soft limits and calibration edges too.

``lower``/``upper`` become ``(-upper, -lower)``; ``soft_lower_limit`` /
``soft_upper_limit`` and ``rising`` / ``falling`` are a (low, high) pair in
the same coordinate and turn the same way, while ``k_position`` and
``k_velocity`` stay.  Covered: the joints.yaml rewrite
(``JointsDoc.reverse_sense``) behind the editor's flip and make root, and
the build's in-memory reversal of a row read the other way round.
"""

import contextlib
import io
import shutil
from pathlib import Path

import pytest
import yaml

from sw2robot.exporter import jointcfg
from sw2robot.exporter.jointsdoc import JointsDoc

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "hook_robot"

SAFETY = {"soft_lower_limit": -0.1, "soft_upper_limit": 1.2,
          "k_position": 10, "k_velocity": 5}
CALIBRATION = {"rising": 0.5, "falling": 0.9}
TURNED_SAFETY = {"soft_lower_limit": -1.2, "soft_upper_limit": 0.1,
                 "k_position": 10, "k_velocity": 5}
TURNED_CALIBRATION = {"rising": -0.9, "falling": -0.5}

BLOCK = """base: a
joints:
  - parent: a
    child: b
    type: revolute
    lower: -0.2
    upper: 1.4
    safety_controller:
      soft_lower_limit: -0.1
      soft_upper_limit: 1.2
      k_position: 10
      k_velocity: 5
    calibration:
      rising: 0.5
      falling: 0.9
"""

FLOW = """base: a
joints:
  - parent: a
    child: b
    type: revolute
    lower: -0.2
    upper: 1.4
    safety_controller: {soft_lower_limit: -0.1, soft_upper_limit: 1.2, k_position: 10, k_velocity: 5}
    calibration: {rising: 0.5, falling: 0.9}
"""


@pytest.mark.parametrize("text", [BLOCK, FLOW], ids=["block", "flow"])
def test_reverse_sense_turns_soft_limits_and_calibration(text):
    doc = JointsDoc.parse(text)
    doc.reverse_sense(0)
    row = doc.data["joints"][0]
    assert (row["lower"], row["upper"]) == (-1.4, 0.2)
    assert row["safety_controller"] == TURNED_SAFETY
    assert row["calibration"] == TURNED_CALIBRATION
    # the same values a build variant writes for a reversed axis
    assert row["safety_controller"] == jointcfg.turned_range(
        SAFETY, jointcfg.SAFETY_RANGE)
    assert row["calibration"] == jointcfg.turned_range(
        CALIBRATION, jointcfg.CALIBRATION_RANGE)
    doc.reverse_sense(0)
    assert doc.text == text


def test_reverse_sense_moves_a_lone_edge_to_the_other_key():
    text = ("joints:\n  - parent: a\n    child: b\n"
            "    safety: {soft_upper_limit: 0.3, k_velocity: 1}\n"
            "    calibration:\n      rising: 0.4\n")
    doc = JointsDoc.parse(text)
    doc.reverse_sense(0)
    row = doc.data["joints"][0]
    assert row["safety"] == {"soft_lower_limit": -0.3, "k_velocity": 1}
    assert row["calibration"] == {"falling": -0.4}
    doc.reverse_sense(0)
    assert doc.text == text


def test_flip_in_the_editor_turns_soft_limits_and_calibration():
    from sw2robot.editor.webserver import _flip_joint_in_yaml

    doc = JointsDoc.parse(BLOCK)
    assert _flip_joint_in_yaml(doc, "b", {"a__b"})
    row = doc.data["joints"][0]
    assert row["flip_axis"] is True
    assert row["safety_controller"] == TURNED_SAFETY
    assert row["calibration"] == TURNED_CALIBRATION


def test_make_root_turns_soft_limits_and_calibration():
    doc = JointsDoc.parse(FLOW)
    assert doc.reverse_row(0) is True
    row = doc.data["joints"][0]
    assert (row["parent"], row["child"]) == ("b", "a")
    assert row["safety_controller"] == TURNED_SAFETY
    assert row["calibration"] == TURNED_CALIBRATION


def _arm_config(base):
    cfg = yaml.safe_load((EXAMPLE / "hook_robot.joints.yaml")
                         .read_text(encoding="utf-8"))
    cfg.pop("collision", None)
    cfg["base"] = base
    row = next(r for r in cfg["joints"] if r["child"] == "arm_1")
    row.update(lower=-0.2, upper=1.4, safety_controller=dict(SAFETY),
               calibration=dict(CALIBRATION))
    return cfg


def test_build_turns_soft_limits_of_a_row_read_backwards(tmp_path):
    """A base on the row's child makes the build read the row the other way
    round (q -> -q in memory): its soft limits and calibration turn with
    its range."""
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import GraphState

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    shutil.copy(EXAMPLE / "graph.json", pkg / "graph.json")

    def arm_joint(base):
        with contextlib.redirect_stdout(io.StringIO()):
            model = build_model(GraphState.load(str(pkg / "graph.json")),
                                config=jointcfg.loads(
                                    yaml.safe_dump(_arm_config(base))))
        return next(j for j in model.joints
                    if {j.parent, j.child} == {"body_1", "arm_1"})

    kept = arm_joint("body_1")
    assert (kept.lower, kept.upper) == pytest.approx((-0.2, 1.4))
    assert kept.safety == SAFETY
    assert kept.calibration == CALIBRATION
    turned = arm_joint("arm_1")
    assert (turned.parent, turned.child) == ("arm_1", "body_1")
    assert (turned.lower, turned.upper) == pytest.approx((-1.4, 0.2))
    assert turned.safety == TURNED_SAFETY
    assert turned.calibration == TURNED_CALIBRATION
