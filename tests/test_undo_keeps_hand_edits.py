"""Undo and redo take back only their own edit, not a hand edit made since."""
import pytest

from sw2robot.editor.server import commit

BEFORE = ("joints:\n  arm:\n    upper: 1.57\n  plate:\n    lower: -1.0\n"
          "base: base\n")
ROOT = BEFORE + "root_rpy: [0, 0, 1.5708]\n"


@pytest.fixture
def pkg(tmp_path, monkeypatch):
    monkeypatch.setattr(commit, "_history", {})
    monkeypatch.setattr(commit, "_rebuild", lambda pkg_dir, yml: None)
    monkeypatch.setattr(commit, "_check_yaml", lambda *a: None)
    monkeypatch.setattr(commit, "_check_room", lambda pkg_dir: None)
    yml = tmp_path / "r.joints.yaml"
    with open(yml, "w", encoding="utf-8", newline="\n") as f:
        f.write(BEFORE)
    assert commit._commit_and_build(str(tmp_path), str(yml), ROOT,
                                    "root frame change") is None
    return str(tmp_path), yml


def _hand(yml, old, new):
    txt = yml.read_text(encoding="utf-8")
    with open(yml, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt.replace(old, new))


def test_undo_keeps_a_hand_edit(pkg):
    d, yml = pkg
    _hand(yml, "upper: 1.57", "upper: 1.0")
    assert commit.step_history(d, str(yml), "undo") == (
        "root frame change", None, None)
    assert yml.read_text(encoding="utf-8") == BEFORE.replace(
        "upper: 1.57", "upper: 1.0")


def test_redo_keeps_a_hand_edit(pkg):
    d, yml = pkg
    commit.step_history(d, str(yml), "undo")
    _hand(yml, "upper: 1.57", "upper: 1.0")
    commit.step_history(d, str(yml), "redo")
    assert yml.read_text(encoding="utf-8") == ROOT.replace(
        "upper: 1.57", "upper: 1.0")
    # and the step back again keeps it too
    commit.step_history(d, str(yml), "undo")
    assert "upper: 1.0" in yml.read_text(encoding="utf-8")
    assert "root_rpy" not in yml.read_text(encoding="utf-8")


def test_a_hand_edit_of_the_same_lines_is_refused(pkg):
    d, yml = pkg
    _hand(yml, "root_rpy: [0, 0, 1.5708]", "root_rpy: [0, 0, 3.0]")
    text = yml.read_text(encoding="utf-8")
    hist = commit._hist_copy(d)
    with pytest.raises(commit.HistoryConflict, match="outside the editor"):
        commit.step_history(d, str(yml), "undo")
    assert yml.read_text(encoding="utf-8") == text
    assert commit._hist_copy(d) == hist


def test_a_refused_edit_keeps_what_the_editor_left(pkg, monkeypatch):
    d, yml = pkg
    _hand(yml, "upper: 1.57", "upper: 1.0")

    def fails(pkg_dir, yml):
        raise RuntimeError("no build")
    monkeypatch.setattr(commit, "_rebuild", fails)
    assert commit._commit_and_build(d, str(yml), "x: 1\n", "other") \
        is not None
    monkeypatch.setattr(commit, "_rebuild", lambda pkg_dir, yml: None)
    commit.step_history(d, str(yml), "undo")
    assert yml.read_text(encoding="utf-8") == BEFORE.replace(
        "upper: 1.57", "upper: 1.0")


# ---------------------------------------------- several steps, hand edits between
# a file whose lines lie far apart, so page and hand edits never touch
LINES = [f"key_{i}: {i}\n" for i in range(40)]
LONG = "base: base\n" + "".join(LINES)


@pytest.fixture
def long_pkg(tmp_path, monkeypatch):
    monkeypatch.setattr(commit, "_history", {})
    monkeypatch.setattr(commit, "_rebuild", lambda pkg_dir, yml: None)
    monkeypatch.setattr(commit, "_check_yaml", lambda *a: None)
    monkeypatch.setattr(commit, "_check_room", lambda pkg_dir: None)
    yml = tmp_path / "r.joints.yaml"
    with open(yml, "w", encoding="utf-8", newline="\n") as f:
        f.write(LONG)
    return str(tmp_path), yml


def _page(d, yml, i):
    """A page edit of line ``key_<i>`` (key_0 .. key_9)."""
    txt = yml.read_text(encoding="utf-8")
    new = txt.replace(f"key_{i}: {i}\n", f"key_{i}: page\n")
    assert new != txt
    assert commit._commit_and_build(d, str(yml), new, f"page {i}") is None


def _by_hand(yml, i):
    """A hand edit of line ``key_<i>`` (key_20 .. key_39)."""
    _hand(yml, f"key_{i}: {i}\n", f"key_{i}: hand\n")


def _step(d, yml, src):
    label, err, _note = commit.step_history(d, str(yml), src)
    assert label is not None and err is None


def _lines(yml):
    return yml.read_text(encoding="utf-8")


@pytest.mark.parametrize("row", [
    # page edits a, b; "hand" another line; then the steps
    ["a", "b", "hand", "undo", "undo"],
    ["a", "hand", "b", "undo", "undo"],
    ["a", "b", "undo", "undo", "hand", "redo", "redo"],
])
def test_a_hand_edit_survives_every_later_step(long_pkg, row):
    d, yml = long_pkg
    for what in row:
        if what == "a":
            _page(d, yml, 1)
        elif what == "b":
            _page(d, yml, 2)
        elif what == "hand":
            _by_hand(yml, 30)
        else:
            _step(d, yml, what)
    txt = _lines(yml)
    assert "key_30: hand\n" in txt
    done = row.count("redo") == 2
    for i in (1, 2):
        assert (f"key_{i}: page\n" in txt) == done
        assert (f"key_{i}: {i}\n" in txt) != done


def test_hand_edits_between_every_step_all_survive(long_pkg):
    d, yml = long_pkg
    for i in range(5):
        _page(d, yml, i)
    hand = iter(range(20, 40))
    row = ["undo"] * 5 + ["redo"] * 3 + ["undo"] * 2 + ["redo"] * 4
    for src in row:
        _by_hand(yml, next(hand))
        _step(d, yml, src)
    txt = _lines(yml)
    for i in range(20, 20 + len(row)):
        assert f"key_{i}: hand\n" in txt, i
    for i in range(5):
        assert f"key_{i}: page\n" in txt, i
    assert commit._hist(d)["redo"] == []


def test_undo_to_the_start_and_redo_to_the_end_gives_the_same_bytes(long_pkg):
    d, yml = long_pkg
    for i in range(5):
        _page(d, yml, i)
    end = yml.read_bytes()
    for _ in range(5):
        _step(d, yml, "undo")
    assert yml.read_bytes() == LONG.encode("utf-8")
    for _ in range(5):
        _step(d, yml, "redo")
    assert yml.read_bytes() == end


def test_a_refused_step_keeps_file_and_history_further_back(long_pkg):
    d, yml = long_pkg
    _page(d, yml, 1)
    _page(d, yml, 5)
    _step(d, yml, "undo")
    # the hand edit changes the line the next undo would change
    _hand(yml, "key_1: page\n", "key_1: hand\n")
    text, hist = yml.read_bytes(), commit._hist_copy(d)
    with pytest.raises(commit.HistoryConflict, match="outside the editor"):
        commit.step_history(d, str(yml), "undo")
    assert yml.read_bytes() == text
    assert commit._hist_copy(d) == hist
    # the other way is still free
    _step(d, yml, "redo")
    assert "key_5: page\n" in _lines(yml) and "key_1: hand\n" in _lines(yml)


def test_a_broken_file_is_repaired_and_brought_back(long_pkg):
    d, yml = long_pkg
    _page(d, yml, 1)
    after = _lines(yml)
    broken = after + "oops: [\n"
    with open(yml, "w", encoding="utf-8", newline="\n") as f:
        f.write(broken)
    label, err, note = commit.step_history(d, str(yml), "undo")
    assert err is None and "did not load" in note
    assert _lines(yml) == LONG
    _step(d, yml, "redo")
    assert _lines(yml) == broken
