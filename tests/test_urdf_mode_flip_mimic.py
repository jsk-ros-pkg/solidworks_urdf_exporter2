"""URDF-input mode: reversing a joint keeps every mimic coupling.

With ``q' = -q`` for a flipped joint, a flipped master negates the
multiplier of each follower, and a flipped follower negates its own
multiplier and offset.  The checks turn the master by +0.4 about its
original axis and compute the follower's turn about its original axis
from the served ``<axis>`` and ``<mimic>``: it must not change.
"""
import itertools
import xml.etree.ElementTree as ET

import pytest

from sw2robot.editor import core as c


def _urdf(base_mimic):
    m = ('<mimic joint="j1" multiplier="0.5" offset="0.1"/>'
         if base_mimic else "")
    m3 = ('<mimic joint="j2" multiplier="2" offset="-0.2"/>'
          if base_mimic else "")
    return ('<robot name="r"><link name="base"/><link name="arm"/>'
            '<link name="plate"/><link name="tip"/>'
            '<joint name="j1" type="continuous"><parent link="base"/>'
            '<child link="arm"/><axis xyz="0 0 1"/></joint>'
            '<joint name="j2" type="continuous"><parent link="arm"/>'
            f'<child link="plate"/><axis xyz="0 0 1"/>{m}</joint>'
            '<joint name="j3" type="continuous"><parent link="plate"/>'
            f'<child link="tip"/><axis xyz="0 0 1"/>{m3}</joint>'
            '</robot>')


def _load(tmp_path, base_mimic):
    p = tmp_path / "urdf" / "r.urdf"
    p.parent.mkdir(parents=True)
    p.write_text(_urdf(base_mimic), encoding="utf-8", newline="\n")
    st = c.load_module(str(p))
    if not base_mimic:
        c.set_mimic(st, "j2", "j1", 0.5, 0.1)
        c.set_mimic(st, "j3", "j2", 2.0, -0.2)
    return st


def _turns(st, master_turn=0.4):
    """``{joint: turn about its original axis}`` when j1 turns by
    ``master_turn`` about its original axis."""
    root = ET.fromstring(c.build_urdf(st, sanitize=False))
    js = {j.get("name"): j for j in root.findall("joint")}
    sign = {n: float(j.find("axis").get("xyz").split()[2])
            for n, j in js.items()}
    q = {"j1": sign["j1"] * master_turn}
    for n in ("j2", "j3"):
        m = js[n].find("mimic")
        if m is not None:
            q[n] = (float(m.get("multiplier")) * q[m.get("joint")]
                    + float(m.get("offset")))
    return {n: round(sign[n] * v, 9) for n, v in q.items()}


FLIPS = [list(p) for r in range(1, 4)
         for p in itertools.permutations(("j1", "j2", "j3"), r)]


@pytest.mark.parametrize("base_mimic", [False, True],
                         ids=["overlay mimic", "base mimic"])
@pytest.mark.parametrize("flips", FLIPS, ids=lambda f: "+".join(f))
def test_flip_keeps_the_coupling(tmp_path, base_mimic, flips):
    st = _load(tmp_path, base_mimic)
    before = _turns(st)
    assert before == {"j1": 0.4, "j2": 0.3, "j3": 0.4}
    for j in flips:
        c.reverse_direction(st, j)
    assert _turns(st) == before


@pytest.mark.parametrize("base_mimic", [False, True])
def test_flip_twice_gives_the_values_before(tmp_path, base_mimic):
    st = _load(tmp_path, base_mimic)
    before = c._mimics_now(st)
    c.reverse_direction(st, "j2")
    assert c._mimics_now(st)["j2"] == {"joint": "j1", "multiplier": -0.5,
                                       "offset": -0.1}
    c.reverse_direction(st, "j2")
    assert c._mimics_now(st) == before


def test_two_followers_of_one_master(tmp_path):
    st = _load(tmp_path, False)
    c.set_mimic(st, "j3", "j1", 2.0, 0.0)
    before = _turns(st)
    c.reverse_direction(st, "j1")
    assert _turns(st) == before
    assert c._mimics_now(st)["j3"]["multiplier"] == -2.0


def test_unlinked_mimic_stays_unlinked(tmp_path):
    st = _load(tmp_path, True)
    c.clear_mimic(st, "j2")
    c.reverse_direction(st, "j1")
    c.reverse_direction(st, "j2")
    assert "j2" not in c._mimics_now(st)
    j2 = next(j for j in ET.fromstring(c.build_urdf(st, sanitize=False))
              .findall("joint") if j.get("name") == "j2")
    assert j2.find("mimic") is None


def test_joint_without_mimic_unchanged(tmp_path):
    urdf = ('<robot name="r"><link name="a"/><link name="b"/>'
            '<link name="d"/>'
            '<joint name="j" type="continuous"><parent link="a"/>'
            '<child link="b"/><axis xyz="0 0 1"/></joint>'
            '<joint name="k" type="continuous"><parent link="b"/>'
            '<child link="d"/><axis xyz="0 0 1"/></joint></robot>')
    p = tmp_path / "urdf" / "r.urdf"
    p.parent.mkdir(parents=True)
    p.write_text(urdf, encoding="utf-8", newline="\n")
    st = c.load_module(str(p))
    c.set_axis_flip(st, "j", True)
    want = c.build_urdf(st, sanitize=False)
    st2 = c.load_module(str(p))
    c.reverse_direction(st2, "j")
    assert c.build_urdf(st2, sanitize=False) == want
    assert "k" not in st2.edits and st2.edits["j"].mimic_joint is None
