"""Line ends of the files tests put in place and of a user's CRLF joints.yaml.

Not marked ``generated``: the macOS and Windows CI jobs run it.
"""

from pathlib import Path

import pytest
import test_editor_joint_edits_generated as edits
import test_editor_name_invariants_generated as rigmod
import yaml
from test_config_invariants import _post, _serve

_write_text = Path.write_text


def _crlf_write_text(self, data, encoding=None, errors=None, newline=None):
    """``Path.write_text`` as on Windows: CRLF unless a newline is given."""
    return _write_text(self, data, encoding=encoding, errors=errors,
                       newline="\r\n" if newline is None else newline)


def test_joint_edit_fixtures_do_not_take_the_platform_line_end(
        tmp_path, monkeypatch):
    """One generated joint-edit case, as it runs where text is CRLF.

    It writes joints.yaml in its fixture and compares bytes after undo: it
    fails here when a fixture is written with the platform's line end.
    """
    monkeypatch.setattr(Path, "write_text", _crlf_write_text)
    edits.test_joint_edit_changes_only_that_joint(
        "renamed", "range", tmp_path)


def _movable(pkg):
    joints = edits._joints(edits._urdf(pkg))
    return next(j for j in sorted(joints.values(), key=lambda j: j["name"])
                if j["type"] in ("revolute", "prismatic"))


def test_an_edit_of_a_crlf_joints_yaml(tmp_path):
    """A joints.yaml saved with CRLF (an editor on Windows, git autocrlf).

    The edit keeps its meaning and leaves no mixed line ends: the whole
    file comes out LF. Undo gives back the same document and redo the edit.
    """
    pkg = rigmod._package(tmp_path, {})
    yml = edits._yml(pkg)
    lf = yml.read_bytes()
    assert b"\r" not in lf
    with open(yml, "wb") as f:
        f.write(lf.replace(b"\n", b"\r\n"))
    before = yaml.safe_load(lf)
    j = _movable(pkg)
    others = {k: v for k, v in edits._joints(edits._urdf(pkg)).items()
              if v["link"] != j["link"]}
    with _serve(pkg) as url:
        code, reply = _post(url, "/api/set_limits", {"limits": [
            {"child": j["link"], "lower": -0.3, "upper": 0.8}]})
        assert code == 200 and not reply.get("missed"), reply
        saved = yml.read_bytes()
        assert b"\r" not in saved
        assert yaml.safe_load(saved) != before
        got = edits._joints(edits._urdf(pkg))
        edited = next(x for x in got.values() if x["link"] == j["link"])
        assert (edited["lower"], edited["upper"]) == pytest.approx(
            (-0.3, 0.8))
        assert {k: v for k, v in got.items()
                if v["link"] != j["link"]} == others

        code, reply = _post(url, "/api/undo", {})
        assert code == 200, reply
        undone = yml.read_bytes()
        assert b"\r" not in undone, "line ends after undo"
        assert yaml.safe_load(undone) == before
        assert undone == lf

        code, reply = _post(url, "/api/redo", {})
        assert code == 200, reply
        assert yml.read_bytes() == saved
