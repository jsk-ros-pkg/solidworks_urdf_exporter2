"""joints.yaml is read strictly and editor writes are checked before saving.

A mapping repeating a key is refused instead of keeping the last value
silently, ``jointcfg.validate`` reports a structurally broken config, and the
editor's ``_commit_yaml`` refuses a write that would add a problem while
still allowing edits on a file that already had one.
"""

import json
import shutil
import socket
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from sw2robot.editor import webserver as ws
from sw2robot.editor.server import commit
from sw2robot.exporter import jointcfg

ROOT = Path(__file__).resolve().parent.parent
CHECKED_IN = sorted({*ROOT.glob("examples/*/*.joints.yaml"),
                     *ROOT.glob("tests/**/*.joints.yaml")})

# a row holding two lower/upper pairs: the shape that hid issue #459
_TWO_PAIRS = """joints:
  - parent: base
    child: arm_1
    type: revolute
    lower: -1.57
    upper: 1.57
    mimic:
      joint: base__arm_2
    lower: -0.5
    upper: 0.5
  - parent: base
    child: arm_2
    type: revolute
"""

_GOOD = """base: base
joints:
  - parent: base
    child: arm_1
    type: revolute
  - parent: arm_1
    child: arm_2
    type: revolute
"""


def test_duplicate_key_is_refused_with_both_lines():
    with pytest.raises(jointcfg.ConfigError,
                       match=r"duplicate key 'a' at lines 1 and 3"):
        jointcfg.loads("a: 1\nb: 2\na: 3\n")


def test_merge_key_may_repeat_a_key():
    cfg = jointcfg.loads("d: &d {x: 1, y: 2}\ne:\n  <<: *d\n  x: 3\n")
    assert cfg["e"] == {"x": 3, "y": 2}


def test_row_with_two_limit_pairs_is_refused():
    with pytest.raises(jointcfg.ConfigError,
                       match=r"duplicate key 'lower' at lines 5 and 9"):
        jointcfg.loads(_TWO_PAIRS)
    idents = [i for i, _ in jointcfg.text_problems(_TWO_PAIRS)]
    assert idents == ["duplicate key 'lower'", "duplicate key 'upper'"]


def test_load_reads_a_file_strictly(tmp_path):
    path = tmp_path / "x.joints.yaml"
    path.write_text(_TWO_PAIRS, encoding="utf-8")
    with pytest.raises(jointcfg.ConfigError):
        jointcfg.load(str(path))


def test_checked_in_files_load_strictly_and_validate_clean():
    assert len(CHECKED_IN) >= 5, CHECKED_IN
    for path in CHECKED_IN:
        cfg = jointcfg.load(str(path))
        assert jointcfg.validate(cfg) == [], path
        assert jointcfg.text_problems(path.read_text(encoding="utf-8")) \
            == [], path


@pytest.mark.parametrize("text, fragment", [
    ("joints:\n  - parent: base\n    type: fixed\n", "names no parent"),
    ("joints:\n  - {parent: a, child: c}\n  - {parent: b, child: c}\n",
     "child 'c' appears in 2"),
    ("base: a\njoints:\n  - {parent: b, child: a}\n", "base 'a' is the child"),
    ("joints:\n  - {parent: a, child: b, name: j}\n"
     "  - {parent: a, child: c, name: j}\n", "joint key 'j' is used by 2"),
    ("joints:\n  - {parent: a, child: b, mimic: {joint: nope}}\n",
     "mimics 'nope'"),
    ("joints: {a: b}\n", "'joints' must be a list"),
])
def test_validate_reports(text, fragment):
    problems = jointcfg.validate(jointcfg.loads(text))
    assert len(problems) == 1 and fragment in problems[0], problems


def test_validate_accepts_what_the_build_accepts():
    cfg = jointcfg.loads(
        "base: a\n"
        "joint_names:\n"
        "  a__b: hip\n"
        "  a__fixed_part: bolt\n"          # an auto fixed joint: no row
        "joints:\n"
        "  - {between: [a, b], type: revolute}\n"
        "  - {parent: b, child: c, mimic: {joint: a__b}}\n"
        "  - {parent: b, child: d, mimic: {joint: hip}}\n"
        "  - {parent: b, child: e, mimic: {joint: a__fixed_part}}\n"
        "  - {parent: b, child: f, mimic: {joint: mirrored_knee}}\n")
    assert jointcfg.validate(cfg, known_joints={"mirrored_knee"}) == []
    assert len(jointcfg.validate(cfg)) == 1      # only the mirrored master


def test_display_name_owned_by_two_keys_is_no_master():
    cfg = jointcfg.loads(
        "joint_names: {a__b: same, a__c: same}\n"
        "joints:\n"
        "  - {parent: a, child: b}\n"
        "  - {parent: a, child: c}\n"
        "  - {parent: a, child: d, mimic: {joint: same}}\n")
    assert ["mimics 'same'" in p for p in jointcfg.validate(cfg)] == [True]


@pytest.fixture
def pkg(tmp_path, monkeypatch):
    monkeypatch.setattr(commit, "_history", {})
    yml = tmp_path / "r.joints.yaml"
    yml.write_text(_GOOD, encoding="utf-8")
    return tmp_path, yml


def test_commit_refuses_a_new_problem_and_keeps_the_old_bytes(pkg):
    pkg_dir, yml = pkg
    before = yml.read_bytes()
    bad = _GOOD + "  - parent: base\n    child: arm_2\n"
    with pytest.raises(ws.JointsYamlRefused) as e:
        ws._commit_yaml(str(pkg_dir), str(yml), bad, "edit")
    assert any("child 'arm_2'" in p for p in e.value.problems)
    assert yml.read_bytes() == before
    assert ws._hist(str(pkg_dir))["undo"] == []

    with pytest.raises(ws.JointsYamlRefused):
        ws._commit_yaml(str(pkg_dir), str(yml), _TWO_PAIRS, "edit")
    assert yml.read_bytes() == before


def test_commit_writes_and_snapshots_a_clean_edit(pkg):
    pkg_dir, yml = pkg
    new = _GOOD.replace("type: revolute", "type: fixed", 1)
    ws._commit_yaml(str(pkg_dir), str(yml), new, "type")
    assert yml.read_text(encoding="utf-8") == new
    assert ws._hist(str(pkg_dir))["undo"] == [("type", _GOOD)]


def test_edit_of_a_broken_legacy_file_is_allowed(pkg):
    pkg_dir, yml = pkg
    legacy = _TWO_PAIRS + "  - parent: x\n    child: arm_2\n"
    yml.write_text(legacy, encoding="utf-8")
    # keeps both old problems (duplicate keys, a child twice), adds none
    edit = legacy.replace("type: revolute", "type: continuous")
    ws._commit_yaml(str(pkg_dir), str(yml), edit, "edit")
    assert yml.read_text(encoding="utf-8") == edit
    # ... but one adding a further problem is still refused
    worse = edit + "  - parent: y\n    child: arm_1\n"
    with pytest.raises(ws.JointsYamlRefused) as e:
        ws._commit_yaml(str(pkg_dir), str(yml), worse, "edit")
    assert len(e.value.problems) == 1 and "arm_1" in e.value.problems[0]
    assert yml.read_text(encoding="utf-8") == edit


def test_mimic_master_from_the_served_urdf_is_accepted(pkg):
    pkg_dir, yml = pkg
    (pkg_dir / "urdf").mkdir()
    (pkg_dir / "urdf" / "r.urdf").write_text(
        '<robot name="r"><joint name="gen_knee" type="revolute"/></robot>',
        encoding="utf-8")
    new = _GOOD + "    mimic:\n      joint: gen_knee\n"
    with pytest.raises(ws.JointsYamlRefused):
        ws._commit_yaml(str(pkg_dir), str(yml), new, "mimic")
    ws._commit_yaml(str(pkg_dir), str(yml), new, "mimic", "urdf/r.urdf")
    assert yml.read_text(encoding="utf-8") == new


EXAMPLE = ROOT / "examples" / "quadruped"


@pytest.fixture
def server(tmp_path):
    if not (EXAMPLE / "graph.json").is_file():
        pytest.skip("missing example package")
    from sw2robot.exporter.export import build

    pkg = tmp_path / EXAMPLE.name
    shutil.copytree(EXAMPLE, pkg)
    yml = pkg / f"{EXAMPLE.name}.joints.yaml"
    build(str(pkg), config_path=str(yml), check_geometry=False)
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    httpd, port = ws._bind_free_port(ws._Handler, port)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/open?path={pkg}") as r:
            assert json.loads(r.read())["mode"] == "cad"
        yield base, pkg, yml
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_refused_edit_answers_409_and_touches_nothing(server):
    base, pkg, yml = server
    urdf = pkg / "urdf" / f"{EXAMPLE.name}.urdf"
    yml_before, urdf_before = yml.read_bytes(), urdf.read_bytes()
    req = urllib.request.Request(
        base + "/api/set_mimic", method="POST",
        data=json.dumps({"changes": [
            {"child": "rear_left_shin", "master": "no_such_joint",
             "multiplier": 1, "offset": 0}]}).encode())
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 409
    body = json.loads(e.value.read())
    assert any("no_such_joint" in p for p in body["problems"])
    assert yml.read_bytes() == yml_before
    assert urdf.read_bytes() == urdf_before
