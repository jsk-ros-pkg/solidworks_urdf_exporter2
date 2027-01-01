"""File, history and served robot move together in undo and redo: a step
whose write, rebuild or put-back fails leaves them agreeing."""
import ast
from pathlib import Path

import pytest

from sw2robot.editor.server import commit

A = "joints:\n  arm:\n    upper: 1.0\n"
B = A + "  plate:\n    lower: -1.0\n"
C = B + "base: base\n"


@pytest.fixture
def pkg(tmp_path, monkeypatch):
    monkeypatch.setattr(commit, "_history", {})
    monkeypatch.setattr(commit, "_rebuild", lambda pkg_dir, yml: None)
    monkeypatch.setattr(commit, "_check_yaml", lambda *a: None)
    monkeypatch.setattr(commit, "_check_room", lambda pkg_dir: None)
    yml = tmp_path / "r.joints.yaml"
    with open(yml, "w", encoding="utf-8", newline="\n") as f:
        f.write(A)
    d = str(tmp_path)
    assert commit._commit_and_build(d, str(yml), B, "edit A") is None
    assert commit._commit_and_build(d, str(yml), C, "edit B") is None
    return d, yml


def _labels(d):
    h = commit._hist(d)
    return ([s.label for s in h["undo"]], [s.label for s in h["redo"]])


def _failing_writes(monkeypatch, n_ok=0):
    """replace_text fails after ``n_ok`` writes that work."""
    real, calls = commit.replace_text, []

    def write(path, text):
        calls.append(1)
        if len(calls) > n_ok:
            raise PermissionError(13, "read-only", path)
        real(path, text)
    monkeypatch.setattr(commit, "replace_text", write)


def _undo_redo(d, yml, src):
    if src == "redo":
        commit.step_history(d, str(yml), "undo")
    return src


@pytest.mark.parametrize("src", ["undo", "redo"])
def test_a_step_that_cannot_write_moves_nothing(pkg, monkeypatch, src):
    d, yml = pkg
    _undo_redo(d, yml, src)
    text, hist = yml.read_text(encoding="utf-8"), _labels(d)
    real = commit.replace_text
    _failing_writes(monkeypatch)
    with pytest.raises(commit.JointsYamlNotWritten, match="could not be"):
        commit.step_history(d, str(yml), src)
    assert yml.read_text(encoding="utf-8") == text
    assert _labels(d) == hist
    # the folder is writable again: the next step is the same edit
    monkeypatch.setattr(commit, "replace_text", real)
    assert commit.step_history(d, str(yml), src)[0] == "edit B"


@pytest.mark.parametrize("src", ["undo", "redo"])
def test_a_step_that_does_not_build_moves_nothing(pkg, monkeypatch, src):
    d, yml = pkg
    _undo_redo(d, yml, src)
    text, hist = yml.read_text(encoding="utf-8"), _labels(d)
    calls = []

    def rebuild(pkg_dir, y):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("refused")
    monkeypatch.setattr(commit, "_rebuild", rebuild)
    label, err, _ = commit.step_history(d, str(yml), src)
    assert label == "edit B" and isinstance(err, ValueError)
    assert yml.read_text(encoding="utf-8") == text
    assert _labels(d) == hist
    assert commit.step_history(d, str(yml), src) == ("edit B", None, None)


@pytest.mark.parametrize("src", ["undo", "redo"])
def test_a_put_back_that_cannot_write_keeps_file_and_history_agreeing(
        pkg, monkeypatch, src):
    d, yml = pkg
    _undo_redo(d, yml, src)
    monkeypatch.setattr(commit, "_rebuild", lambda pkg_dir, y: (_ for _ in
                        ()).throw(ValueError("refused")))
    _failing_writes(monkeypatch, n_ok=1)
    with pytest.raises(commit.RestoreFailed, match="could not be put back"):
        commit.step_history(d, str(yml), src)
    # the step's text stayed, and the history holds the step that wrote it
    assert yml.read_text(encoding="utf-8") == (B if src == "undo" else C)
    assert _labels(d) == ((["edit A"], ["edit B"]) if src == "undo"
                          else (["edit A", "edit B"], []))


def test_an_edit_that_cannot_write_moves_nothing(pkg, monkeypatch):
    d, yml = pkg
    hist = _labels(d)
    _failing_writes(monkeypatch)
    with pytest.raises(commit.JointsYamlNotWritten):
        commit._commit_and_build(d, str(yml), A, "edit C")
    assert yml.read_text(encoding="utf-8") == C and _labels(d) == hist


def test_only_save_writes_joints_yaml_in_commit():
    """Every write of joints.yaml in commit.py goes through ``_save``, which
    moves the history only after the write took."""
    path = Path(commit.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad = []
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or fn.name == "_save":
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and getattr(
                    node.func, "id", None) in ("replace_text", "_hist_put"):
                bad.append(f"{fn.name}:{node.lineno}")
    assert bad == []
