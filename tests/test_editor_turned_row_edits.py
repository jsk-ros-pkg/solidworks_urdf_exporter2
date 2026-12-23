"""A joint edit reaches the joint the panel shows when the build turned its
row around to reach the base.

With a root inside a limb (Make root on a part inside a sub-assembly, or a
``base:`` written by hand) the build reads some ``joints:`` rows the other
way round (``Joint.sense_reversed``).  Such a row's ``child:`` names the
link on the joint's parent side, so the row naming the clicked link made
another joint; the editor finds the row from the link table the build wrote
(``_live_rows().child_rows``), and writes a range negated and swapped.
"""
import contextlib
import io
import shutil
from pathlib import Path

import pytest
from test_config_invariants import _model, _post, _serve

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _build(pkg):
    from sw2robot.exporter.export import build

    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), config_path=str(pkg / f"{pkg.name}.joints.yaml"),
              check_geometry=False)


def _urdf(pkg):
    return pkg / "urdf" / f"{pkg.name}.urdf"


def _rebuilt(pkg, tmp_path):
    shadow = tmp_path / "shadow" / pkg.name
    if shadow.exists():
        shutil.rmtree(shadow)
    shutil.copytree(pkg, shadow)
    shutil.rmtree(shadow / "urdf")
    _build(shadow)
    return _model(_urdf(shadow))


def _package(tmp_path, name, base=None):
    pkg = tmp_path / name
    shutil.copytree(EXAMPLES / name, pkg)
    yml = pkg / f"{name}.joints.yaml"
    if base is not None:
        txt = yml.read_text(encoding="utf-8")
        lines = [f"base: {base}" if ln.startswith("base:") else ln
                 for ln in txt.splitlines()]
        yml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _build(pkg)
    return pkg


def _same(a, b):
    return (a.type, a.lower, a.upper) == (b.type, b.lower, b.upper)


def _check(pkg, tmp_path, base_url, child, edit, want):
    """Post ``edit`` for the joint into link ``child``; the rebuilt URDF
    has ``want(joint)`` on that joint and every other joint as before."""
    before = _model(_urdf(pkg))
    key = next(k for k, n in before.names.items() if n == child)
    path, body = edit
    code, reply = _post(base_url, path, body)
    assert code == 200, reply
    assert reply.get("missed", []) == [], reply
    after = _rebuilt(pkg, tmp_path)
    j = after.by_child(key)
    assert j is not None and want(j), (j, reply)
    for ident, old in before.joints.items():
        if old.child == key:
            continue
        assert _same(after.joints[ident], old), old.name


def _type(child):
    return ("/api/set_types",
            {"changes": [{"child": child, "type": "continuous"}]})


def _range(child, lo, hi):
    return ("/api/set_limits",
            {"limits": [{"child": child, "lower": lo, "upper": hi}]})


def _ranges(lo, hi):
    return lambda j: (abs(j.lower - lo) < 1e-5 and abs(j.upper - hi) < 1e-5)


def _continuous(j):
    return j.type == "continuous"


@pytest.mark.parametrize("what", ["type", "range"])
def test_make_root_inside_a_leg_of_jefy(tmp_path, what):
    pkg = _package(tmp_path, "jefy")
    hip = "body_servo_krs_1__KRS3300_4__KRS3300_scale_1"
    with _serve(pkg) as base_url:
        code, reply = _post(base_url, "/api/set_base",
                            {"link": "leg_left_krs_1__leg_link1_krs_1"})
        assert code == 200, reply
        if what == "type":
            _check(pkg, tmp_path, base_url, hip, _type(hip), _continuous)
        else:
            _check(pkg, tmp_path, base_url, hip, _range(hip, -0.5, 1.0),
                   _ranges(-0.5, 1.0))


@pytest.mark.parametrize("child", ["front_left_thigh", "body_1"])
@pytest.mark.parametrize("what", ["type", "range"])
def test_hand_written_base_in_a_leg_of_quadruped(tmp_path, child, what):
    pkg = _package(tmp_path, "quadruped", base="shin_1")
    with _serve(pkg) as base_url:
        if what == "type":
            _check(pkg, tmp_path, base_url, child, _type(child),
                   _continuous)
        else:
            _check(pkg, tmp_path, base_url, child,
                   _range(child, -1.5708, 0.7854), _ranges(-1.5708, 0.7854))


@pytest.mark.parametrize("master", ["front_right_hip", "front_left_hip"])
def test_mimic_on_a_turned_row_of_quadruped(tmp_path, master):
    # the knee into front_left_thigh is turned with base: shin_1; so is
    # front_left_hip, front_right_hip is not
    pkg = _package(tmp_path, "quadruped", base="shin_1")
    child = "front_left_thigh"
    with _serve(pkg) as base_url:
        _check(pkg, tmp_path, base_url, child,
               ("/api/set_mimic", {"changes": [
                   {"child": child, "master": master, "multiplier": 0.5,
                    "offset": 0.1}]}),
               lambda j: j.mimic is not None and j.mimic[0] == master
               and abs(j.mimic[1] - 0.5) < 1e-6
               and abs(j.mimic[2] - 0.1) < 1e-6)
