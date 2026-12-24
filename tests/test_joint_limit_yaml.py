"""The editor's joints.yaml limit writer keeps exactly one ``lower``/``upper``
pair per joint row, even when a ``mimic:`` block sits between ``type:`` and
the row's existing pair (issue #459)."""

import yaml

from sw2robot.editor import webserver as ws

_YAML = """joints:
  - parent: base
    child:  arm_1
    type:   revolute   # mates: hinge
    lower: -1.57
    upper: 1.57
  - parent: base
    child:  arm_2
    type:   revolute
    mimic:
      joint: base__arm_1
      multiplier: 1
      offset: 0
    lower: -1.57
    upper: 1.57
ports:
  - parent: arm_2
    xyz: [0, 0, 0]
"""


def _row(txt, child):
    return next(j for j in yaml.safe_load(txt)["joints"]
                if j["child"] == child)


def _count(txt, key):
    return sum(1 for ln in txt.split("\n")
               if ln.strip().startswith(key + ":"))


def _limit(txt, child, lower, upper, continuous):
    doc = ws._parse_doc(txt)
    n = ws._set_joint_limit(doc, child, lower, upper, continuous)
    return doc.text, n


def test_limit_replaces_pair_below_mimic_block():
    out, n = _limit(_YAML, "arm_2", -0.5, 2.5, False)
    assert n == 1
    assert _count(out, "lower") == 2 and _count(out, "upper") == 2
    # the pair is rewritten where it sits, below the mimic block
    assert out == _YAML.replace(
        "      offset: 0\n    lower: -1.57\n    upper: 1.57\n",
        "      offset: 0\n    lower: -0.50000\n    upper: 2.50000\n")
    row = _row(out, "arm_2")
    assert row["lower"] == -0.5 and row["upper"] == 2.5
    assert row["mimic"]["joint"] == "base__arm_1"
    # the other row and the trailing list are untouched
    assert _row(out, "arm_1")["lower"] == -1.57
    assert yaml.safe_load(out)["ports"][0]["parent"] == "arm_2"
    assert "# mates: hinge" in out


def test_continuous_drops_pair_below_mimic_block():
    out, n = _limit(_YAML, "arm_2", 0.0, 0.0, True)
    assert n == 1
    row = _row(out, "arm_2")
    assert row["type"] == "continuous"
    assert "lower" not in row and "upper" not in row
    assert row["mimic"]["joint"] == "base__arm_1"


def test_mimic_tool_then_limit_keeps_one_pair():
    doc = ws._parse_doc(_YAML)
    # arm_2 follows arm_1 in _YAML: unlink it, or arm_1 following arm_2
    # would close a ring of mimics, which is refused
    assert ws._set_mimic_yaml(doc, "arm_2", None, 1.0, 0.0, True)
    assert ws._set_mimic_yaml(doc, "arm_1", "base__arm_2", 1.0, 0.0, False)
    out = doc.text
    # mimic block goes after the row's lower/upper, not between type: and them
    keys = list(_row(out, "arm_1"))
    assert keys.index("mimic") > keys.index("upper")
    out, n = _limit(out, "arm_1", -0.8, 5.0, False)
    assert n == 1
    assert _count(out, "lower") == 2 and _count(out, "upper") == 2
    row = _row(out, "arm_1")
    assert row["lower"] == -0.8 and row["upper"] == 5.0
    assert row["mimic"]["joint"] == "base__arm_2"


def test_missing_child_is_a_no_op():
    out, n = _limit(_YAML, "nope", -1.0, 1.0, False)
    assert n == 0 and out == _YAML
