"""Short display names for expanded-model links and joints (web/short-names.js).

The sub-assembly card shows ``__``-joined CAD paths in a short form; the
module is dependency-free, so it is imported here in plain node.
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

MODULE = (Path(__file__).resolve().parents[1] / "sw2robot" / "editor" / "web"
          / "short-names.js")

_PROBE = r"""
const [mod, names] = process.argv.slice(1);
import(mod).then(m => {
  const out = m.shortNames(JSON.parse(names));
  console.log(JSON.stringify(Object.fromEntries(out)));
});
"""

JOINT_4 = ("body_servo_krs_1__KRS3300_4__KRS3300_scale_1__"
           "body_servo_krs_1__KRS3300_4__small_diameter_hornB_1")
JOINT_2 = JOINT_4.replace("KRS3300_4", "KRS3300_2")
LINK_4 = "body_servo_krs_1__KRS3300_4__small_diameter_hornB_1"
LINK_2 = LINK_4.replace("KRS3300_4", "KRS3300_2")


def _short(names):
    """Run shortNames over ``names`` in node.

    Parameters
    ----------
    names : list of str
        The names shown together.

    Returns
    -------
    dict
        Full name -> display name.
    """
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    res = subprocess.run(
        [node, "-e", _PROBE, MODULE.as_uri(), json.dumps(names)],
        capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(res.stdout)


def test_joint_reads_as_shared_segment_parent_to_child():
    out = _short([JOINT_4])
    assert out[JOINT_4] == "KRS3300_4: KRS3300_scale_1 → small_diameter_hornB_1"


def test_link_keeps_more_segments_only_when_needed():
    out = _short([LINK_4, LINK_2, "leg_left_krs_1__M2x4_lowhead_13"])
    assert out[LINK_4] == "KRS3300_4/small_diameter_hornB_1"
    assert out[LINK_2] == "KRS3300_2/small_diameter_hornB_1"
    assert out["leg_left_krs_1__M2x4_lowhead_13"] == "M2x4_lowhead_13"


def test_short_forms_are_unique_and_plain_names_unchanged():
    names = [JOINT_4, JOINT_2, LINK_4, LINK_2, "a__x", "b__x", "x", "base"]
    out = _short(names)
    assert len(set(out.values())) == len(names)
    assert out["base"] == "base"
    assert out["x"] == "x"
    # nothing shorter tells these apart from each other and from "x"
    assert out["a__x"] == "a__x"
    assert out["b__x"] == "b__x"
