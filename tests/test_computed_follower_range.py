"""A follower range the build computed, read back from joints.yaml, is the
build's: it follows the leader's edited range and does not undo it.

The first build of a closed four-bar (or two racks on one pinion) makes the
followers ``<mimic>`` the driver and writes the range each sweeps over the
driver's range into joints.yaml.  Read back, those ranges were taken for
ranges a person wrote, and ``couple_mimic_ranges`` narrowed the leader to
them: an edited driver range came back as the old one.
"""
import contextlib
import io
import itertools
import re

import numpy as np
import pytest
import yaml
from test_mimic_follower_range import _comp, _gripper, _hinge, _jaw

from sw2robot.exporter import jointcfg, report
from sw2robot.exporter.joint_types import RANGE_COMPUTED, RANGE_CONFIG
from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import GraphState

GROUND, CRANK, ROCKER, COUPLER, PHI0 = 0.07, 0.025, 0.05, 0.0481, 1.2


def _pins(crank_angle, ground=GROUND, crank=CRANK, rocker=ROCKER,
          coupler=COUPLER):
    """Crank pin and coupler-rocker pin at ``crank_angle`` (the open
    assembly, rocker pin left of the line from crank pin to ground pivot)."""
    a, d = np.zeros(2), np.array([ground, 0.0])
    b = a + crank * np.array([np.cos(crank_angle), np.sin(crank_angle)])
    dist = np.linalg.norm(d - b)
    along = (coupler ** 2 - rocker ** 2 + dist ** 2) / (2 * dist)
    h = np.sqrt(coupler ** 2 - along ** 2)
    perp = np.array([-(d - b)[1], (d - b)[0]]) / dist
    return b, b + along * (d - b) / dist + h * perp


def _graph(**dims):
    b, c = _pins(PHI0, **dims)
    a, d = (0, 0, 0), (dims.get("ground", GROUND), 0, 0)
    b, c = (*b, 0.0), (*c, 0.0)
    comps = [_comp("base", fixed=True), _comp("arm", a), _comp("link", b),
             _comp("plate", c)]
    edges = [_hinge("base", "arm", a), _hinge("arm", "link", b),
             _hinge("link", "plate", c), _hinge("plate", "base", d)]
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=comps, edges=edges, ground=["base"],
                      limit_joints=[])


def _by_hand(lo, hi, **dims):
    """Rocker and coupler-joint swing, by circle intersection, as the crank
    turns from the saved pose over ``[lo, hi]``."""
    d = np.array([dims.get("ground", GROUND), 0.0])
    b0, c0 = _pins(PHI0, **dims)
    rocker, coupler = [], []
    for q in np.linspace(lo, hi, 4001):
        b, c = _pins(PHI0 + q, **dims)
        rocker.append(np.arctan2(*(c - d)[::-1]) - np.arctan2(*(c0 - d)[::-1]))
        turn = np.arctan2(*(c - b)[::-1]) - np.arctan2(*(c0 - b0)[::-1])
        coupler.append((turn + np.pi) % (2 * np.pi) - np.pi - q)
    return {"plate": (min(rocker), max(rocker)),
            "link": (min(coupler), max(coupler))}


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def _first(tmp_path, graph):
    model = _quiet(build_model, graph)
    path = tmp_path / "joints.yaml"
    _quiet(jointcfg.write_template, model, str(path))
    return model, path.read_text(encoding="utf-8")


def _rebuild(tmp_path, graph, text):
    path = tmp_path / "edited.yaml"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    with report.collecting() as notes:
        model = _quiet(build_model, graph, config=jointcfg.load(str(path)))
    return model, notes


def _edit(text, child, **values):
    """``text`` with the row of ``child`` given ``values`` (None: removed)."""
    cfg = yaml.safe_load(text)
    row = next(r for r in cfg["joints"] if r["child"] == child)
    for k, v in values.items():
        if v is None:
            row.pop(k, None)
        else:
            row[k] = v
    return yaml.safe_dump(cfg, sort_keys=False)


def _sense(model, **dims):
    """The signs of the crank and of each follower against the hand
    computation, read off the first build."""
    crank = _jaw(model, "arm")
    for s in (1.0, -1.0):
        lo, hi = sorted((s * crank.lower, s * crank.upper))
        hand = _by_hand(lo, hi, **dims)
        signs = {}
        for name in ("plate", "link"):
            j = _jaw(model, name)
            for t in (1.0, -1.0):
                if np.allclose(sorted((t * hand[name][0], t * hand[name][1])),
                               (j.lower, j.upper), atol=2e-3):
                    signs[name] = t
        if len(signs) == 2:
            return s, signs
    raise AssertionError("the first build's ranges are not the linkage's")


def _expected(lo, hi, s, signs, **dims):
    lo, hi = sorted((s * lo, s * hi))
    hand = _by_hand(lo, hi, **dims)
    return {n: tuple(sorted((signs[n] * hand[n][0], signs[n] * hand[n][1])))
            for n in hand}


@pytest.mark.parametrize("lower,upper", [(-1.4, 1.4), (-0.3, 0.3)])
def test_an_edited_crank_range_stays_and_moves_the_followers(
        tmp_path, lower, upper):
    first, text = _first(tmp_path, _graph())
    assert all(_jaw(first, n).mimic.get("poly") for n in ("plate", "link"))
    s, signs = _sense(first)
    model, notes = _rebuild(tmp_path, _graph(),
                            _edit(text, "arm", lower=lower, upper=upper))
    crank = _jaw(model, "arm")
    assert (crank.lower, crank.upper) == (lower, upper)
    assert not [n for n in notes if "narrowed" in n.message]
    want = _expected(lower, upper, s, signs)
    for name in ("plate", "link"):
        j = _jaw(model, name)
        assert (j.lower, j.upper) == pytest.approx(want[name], abs=2e-3)
        assert {e["source"] for e in j.range_origin.values()} == \
            {RANGE_COMPUTED}


def test_a_continuous_crank_gives_the_followers_their_whole_swing(tmp_path):
    first, text = _first(tmp_path, _graph())
    s, signs = _sense(first)
    model, _ = _rebuild(tmp_path, _graph(), _edit(
        text, "arm", type="continuous", lower=None, upper=None, effort=5.0,
        velocity=2.0))
    assert _jaw(model, "arm").jtype == "continuous"
    rocker = _jaw(model, "plate")
    want = _expected(-np.pi, np.pi, s, signs)["plate"]
    assert (rocker.lower, rocker.upper) == pytest.approx(want, abs=2e-3)
    # the coupler joint turns all the way round as the crank does
    assert _jaw(model, "link").jtype == "continuous"
    assert _jaw(model, "link").mimic


def test_a_parallelogram_follows_its_crank(tmp_path):
    dims = {"rocker": CRANK, "coupler": GROUND}
    first, text = _first(tmp_path, _graph(**dims))
    model, _ = _rebuild(tmp_path, _graph(**dims),
                        _edit(text, "arm", lower=-0.2, upper=0.5))
    assert (_jaw(model, "arm").lower, _jaw(model, "arm").upper) == (-0.2, 0.5)
    # its coupling is a line, so the crank's sign is the multiplier's;
    # the hand swing over the crank's turn, either way round, is the same
    rocker = _jaw(model, "plate")
    assert rocker.mimic["multiplier"] == pytest.approx(1.0)
    hand = [_by_hand(lo, hi, **dims) for lo, hi in ((-0.2, 0.5),
                                                   (-0.5, 0.2))]
    assert (rocker.lower, rocker.upper) == pytest.approx((-0.2, 0.5),
                                                         abs=2e-3)
    assert any((rocker.lower, rocker.upper) == pytest.approx(
        h["plate"], abs=2e-3) for h in hand)
    link = _jaw(model, "link")
    assert any(sorted((-link.upper, -link.lower)) == pytest.approx(
        h["plate"], abs=2e-3) or (link.lower, link.upper) == pytest.approx(
        h["link"], abs=2e-3) for h in hand)


def test_a_follower_range_a_person_changed_still_limits_the_crank(tmp_path):
    first, text = _first(tmp_path, _graph())
    rocker = _jaw(first, "plate")
    # the rocker's highest value is at an end of the crank's sweep
    upper = round(rocker.upper - 0.08, 3)
    edited = _edit(_edit(text, "arm", lower=-1.4, upper=1.4), "plate",
                   upper=upper)
    model, notes = _rebuild(tmp_path, _graph(), edited)
    crank, rocker = _jaw(model, "arm"), _jaw(model, "plate")
    assert rocker.upper == upper
    assert rocker.range_origin["upper"]["source"] == RANGE_CONFIG
    assert crank.upper - crank.lower < 2.8 - 0.1
    said = [n.message for n in notes if "narrowed" in n.message]
    assert len(said) == 1 and "'base__plate'" in said[0], said
    assert "[-1.4, 1.4]" in said[0]


def _without_over(text):
    return re.sub(r"\n +over: \[[^\]]*\]", "", text)


@pytest.mark.parametrize("older", [False, True])
def test_an_unedited_file_rebuilds_the_same_robot(tmp_path, older):
    first, text = _first(tmp_path, _graph())
    assert "over: [" in text
    model, notes = _rebuild(tmp_path, _graph(),
                            _without_over(text) if older else text)
    assert not [n for n in notes if "narrowed" in n.message]
    for a, b in itertools.zip_longest(first.joints, model.joints):
        assert (a.name, a.jtype) == (b.name, b.jtype)
        assert (a.lower, a.upper) == pytest.approx((b.lower, b.upper),
                                                   abs=1e-9)
        assert (a.range_origin or {}).get("lower", {}).get("source") in (
            None, RANGE_COMPUTED, RANGE_CONFIG)
    for name in ("plate", "link"):
        assert {e["source"] for e in _jaw(model, name).range_origin
                .values()} == {RANGE_COMPUTED}


def test_a_rack_follower_follows_its_widened_leader(tmp_path):
    graph = _gripper("arm", "plate")
    first, text = _first(tmp_path, graph)
    lead, fol = sorted((_jaw(first, "arm"), _jaw(first, "plate")),
                       key=lambda j: j.mimic is not None)
    mult = fol.mimic["multiplier"]
    model, notes = _rebuild(tmp_path, graph, _edit(
        text, lead.child, lower=-0.02, upper=0.02))
    lead, fol = _jaw(model, lead.child), _jaw(model, fol.child)
    assert (lead.lower, lead.upper) == (-0.02, 0.02)
    assert (fol.lower, fol.upper) == pytest.approx(
        sorted((mult * -0.02, mult * 0.02)))
    assert not [n for n in notes if "narrowed" in n.message]


def test_a_reversed_leader_turns_the_recorded_range_of_its_followers():
    from sw2robot.exporter.jointsdoc import JointsDoc

    text = ("base: base\njoints:\n"
            "  - parent: base\n    child:  arm\n    type:   revolute\n"
            "    lower: -0.5\n    upper: 0.9\n"
            "  - parent: base\n    child:  plate\n    type:   revolute\n"
            "    lower: -0.1\n    upper: 0.4\n"
            "    mimic:\n      joint: base__arm\n      multiplier: 0.3\n"
            "      offset: 0\n      over: [-0.5, 0.9]\n")
    doc = JointsDoc.parse(text)
    doc.reverse_sense(0, ["base__arm"])
    assert doc.data["joints"][0]["lower"] == -0.9
    assert doc.data["joints"][1]["mimic"]["over"] == [-0.9, 0.5]
    # the follower's own range is its own sense: it stays
    assert doc.data["joints"][1]["lower"] == -0.1
    doc.reverse_sense(0, ["base__arm"])
    assert doc.text == text
