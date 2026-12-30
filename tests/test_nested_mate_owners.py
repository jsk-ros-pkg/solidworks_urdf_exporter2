"""A mate filed under a nested sub-assembly instance belongs to the part
that owns its face, however deep it sits (``InstanceView.mate_end``), and
an expanded unit hangs on the child that holds it (``InstanceView.holders``).

Each test builds one unit nested in code (``mate_graphs.add_nested_units``):
a servo (case, horn on a hinge) inside a leg (frame, rod on a hinge to the
servo's horn, a limit mate between rod and horn), the servo flexible: its
horn turned in the robot away from its document pose.
"""
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mate_graphs
import numpy as np
import pytest
from test_expand_invariants_generated import _nested_problems

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "jefy"


def _problems(tmp_path, **options):
    gen = mate_graphs.generate(3, n_parts=2)
    gen, expect = mate_graphs.add_nested_units(
        gen, np.random.default_rng(7), **options)
    return _nested_problems(gen, expect, tmp_path / "pkg")[0]


def test_crank_hinge_on_its_pin_whatever_the_order(tmp_path):
    """The rod's hinge, filed under the servo instance but owned by its
    turned horn, goes through the horn's pin, with the instance on either
    side of the mate."""
    assert _problems(tmp_path, swap=False) == []
    assert _problems(tmp_path, swap=True) == []


def test_mates_of_one_edge_follow_their_own_owner(tmp_path):
    """The rod's edge to the servo holds a PARALLEL mate on the case, filed
    first, and its hinge on the turned horn: the hinge goes through the
    horn's pin, not where the case's frame would put it."""
    assert _problems(tmp_path, case_mate=True) == []
    assert _problems(tmp_path, case_mate=True, swap=True) == []


def test_limit_range_counts_from_the_owners_pose(tmp_path):
    """The rod's range is shifted by the rod's turn against the horn, not
    against the servo's case."""
    out = _problems(tmp_path, depth=3)
    assert not [x for x in out if "range" in x], out


def test_hidden_horn_carrying_outer_joint_is_kept(tmp_path):
    """A hidden horn that carries the rod (mated one level up) and a link
    (two levels up) stays, as a frame-only link, and both hinges remain."""
    assert _problems(tmp_path, depth=3, hide_horn=True) == []


def test_unit_held_by_its_origin_hangs_on_that_child(tmp_path):
    """A servo whose case is held by its document's origin, not Fixed, and
    which hangs in the leg by the leg's origin only: the lock on the whole
    servo goes to the case, not to the horn nearest the servo's origin."""
    assert _problems(tmp_path, held="origin") == []


def _moving(root):
    return sorted((j.find("parent").get("link"), j.find("child").get("link"))
                  for j in root.findall("joint") if j.get("type") != "fixed")


@pytest.mark.parametrize("variant", [None, "modules"])
def test_example_hidden_horns_keep_the_servo_joints(tmp_path, variant):
    """Hiding the servo horns (and their screws) of the bundled example
    keeps its revolute joints, the horns as links without geometry."""
    from sw2robot.exporter.export import build

    roots = {}
    for hide in (False, True):
        pkg = tmp_path / str(hide) / "jefy"
        shutil.copytree(EXAMPLE, pkg, ignore=shutil.ignore_patterns("cad"))
        graph = json.loads((pkg / "graph.json").read_text(encoding="utf-8"))
        horns = [f"body_servo_krs-1/KRS3300-{n}/{leaf}" for n in range(1, 5)
                 for leaf in ("small_diameter_hornB-1",
                              "M3x6_horn_lowhead-1")]
        if hide:
            graph["hidden"] = [*graph.get("hidden", []), *horns]
        (pkg / "graph.json").write_text(json.dumps(graph), encoding="utf-8",
                                        newline="\n")
        build(str(pkg), config_path=str(pkg / "jefy.joints.yaml"),
              check_geometry=False, variant=variant)
        name = "jefy.urdf" if variant is None else f"jefy_{variant}.urdf"
        roots[hide] = ET.parse(pkg / "urdf" / name).getroot()
    assert len(_moving(roots[True])) == 4
    assert _moving(roots[True]) == _moving(roots[False])
    if variant is None:
        links = {ln.get("name"): ln for ln in roots[True].findall("link")}
        for n in range(1, 5):
            horn = links[f"body_servo_krs_1__KRS3300_{n}__"
                         "small_diameter_hornB_1"]
            assert horn.find("visual") is None
