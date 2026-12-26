"""The editor saves a joint edit in the row the build reads when ``expand:``
opens the sub-assembly that row names.

A first build keeps each wheel (hub + tire) whole and writes rows into
``chassis_1 -> wheel_1``; with ``expand: [wheel]`` the build binds that row
to the hub, so the URDF's joint has child ``wheel_1__hub_1``, which no row
names.  Each edit of the link panel (range, type, effort, flip, mimic) is
saved in that row all the same.  The add-in package's ``expand:`` case is
covered on the ORIGINAL_3_DOF_ARM fixture the issue names.
"""
import contextlib
import io
import json
import shutil
import urllib.request
from pathlib import Path

import pytest
import yaml

from tests.test_issue_steps_variant_preview import _editor

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _post(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _expanded(tmp_path, src, name, expand, built_first):
    pytest.importorskip("skrobot")
    from sw2robot.exporter.export import build

    pkg = tmp_path / name
    shutil.copytree(src, pkg)
    with contextlib.redirect_stdout(io.StringIO()):
        if built_first:
            build(str(pkg))
        (path,) = list(pkg.glob("*.joints.yaml"))
        cfg = yaml.safe_load(path.read_text())
        path.write_text(yaml.safe_dump({**cfg, "expand": expand},
                                       sort_keys=False))
        build(str(pkg), config_path=str(path), check_geometry=False)
    return pkg, path


def _row(path, child):
    rows = yaml.safe_load(path.read_text())["joints"]
    return [r for r in rows if r.get("child") == child][-1]


def test_link_panel_edits_reach_the_expanded_row(tmp_path):
    pkg, path = _expanded(tmp_path, FIXTURES / "issue541_cart", "cart",
                          ["wheel"], built_first=False)
    hub, hub2 = "wheel_1__hub_1", "wheel_2__hub_1"
    with _editor(pkg) as base:
        st, out = _post(base, "/api/set_limits", {"limits": [
            {"child": hub, "lower": -0.5, "upper": 0.5}]})
        assert st == 200 and out["applied"] == [hub], out
        row = _row(path, "wheel_1")
        assert (row["lower"], row["upper"]) == (-0.5, 0.5)

        st, out = _post(base, "/api/set_physics", {"physics": [
            {"child": hub, "effort": 7.0}]})
        assert st == 200 and out["applied"] == [hub], out
        assert _row(path, "wheel_1")["effort"] == 7.0

        st, out = _post(base, "/api/set_axis", {"joints": ["left_wheel"]})
        assert st == 200 and out["applied"] == ["left_wheel"], out
        assert _row(path, "wheel_1")["flip_axis"] is True

        st, out = _post(base, "/api/set_mimic", {"changes": [
            {"child": hub2, "clear": True}]})
        assert st == 200, out
        assert "mimic" not in _row(path, "wheel_2")

        st, out = _post(base, "/api/set_types", {"changes": [
            {"child": hub, "type": "continuous", "name": "left_wheel"}]})
        assert st == 200, out
        assert out["applied"] == [{"child": hub, "name": "left_wheel"}], out
        assert _row(path, "wheel_1")["type"] == "continuous"


def test_add_in_expanded_row_takes_a_range(tmp_path):
    pkg, path = _expanded(tmp_path, FIXTURES / "ros_examples" / "ORIGINAL_3_DOF_ARM",
                          "ORIGINAL_3_DOF_ARM", ["Arm_link"], built_first=True)
    from sw2robot.editor.server.package import _parse_urdf

    urdf = next(p for p in (pkg / "urdf").glob("*.urdf"))
    parsed = _parse_urdf(str(pkg), str(urdf.relative_to(pkg)))
    joint = next(j for j in parsed["joints"] if j["name"] == "joint2")
    with _editor(pkg) as base:
        st, out = _post(base, "/api/set_limits", {"limits": [
            {"child": joint["child_link"], "lower": -0.3, "upper": 0.3}]})
    assert st == 200 and out["applied"] == [joint["child_link"]], out
