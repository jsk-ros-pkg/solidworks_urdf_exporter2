"""Two edits of one package at the same moment both land, in turn.

The editor serves each request on its own thread.  An edit reads joints.yaml,
writes it, rebuilds and, when refused, writes the old text back, with the undo
history beside it; two of those interleaved lost one of them, and a refused
one could put its old text back over an accepted one.  Every request that
changes a package now holds that package's lock (decided at the dispatch from
one table), and the package's files are put in place whole, so a read during
an edit sees the file before or after it.

No test sleeps: the first edit is held inside its build by an event, and the
second is let go only once it is seen waiting for the lock.
"""
import ast
import contextlib
import io
import json
import threading
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import mate_graphs as mg
import pytest
from test_config_invariants import _post, _serve

from sw2robot import _cached_file
from sw2robot.editor import webserver
from sw2robot.editor.server import commit, package_lock

T = 30          # seconds any wait here may take before the test fails


@pytest.fixture
def cad(tmp_path):
    """A plate with two levers, built; the two levers' child link names."""
    pkg = tmp_path / "levers"
    with contextlib.redirect_stdout(io.StringIO()):
        mg.build(mg.levers(), str(pkg))
        # built from its joints.yaml, so an edit's only build is its own
        commit._rebuild(str(pkg), str(_yml(pkg)))
    root = ET.parse(pkg / "urdf" / "levers.urdf").getroot()
    kids = [j.find("child").get("link") for j in root.findall("joint")
            if j.get("type") == "revolute"]
    assert len(kids) == 2
    yield pkg, kids
    webserver._history.pop(str(pkg), None)


def _yml(pkg):
    return pkg / "levers.joints.yaml"


class _SpyLock:
    """The package's lock, telling when a thread other than its holder
    starts waiting for it."""

    def __init__(self):
        self._lock = threading.RLock()
        self._owner = None
        self.waiting = threading.Event()

    def acquire(self, *a, **k):
        if self._owner not in (None, threading.get_ident()):
            self.waiting.set()
        got = self._lock.acquire(*a, **k)
        if got:
            self._owner = threading.get_ident()
        return got

    def release(self):
        self._lock.release()
        try:                  # still held (re-entered) by the same thread
            owned = self._lock._is_owned()
        except AttributeError:
            owned = False
        if not owned:
            self._owner = None

    __enter__ = acquire

    def __exit__(self, *exc):
        self.release()


@pytest.fixture
def held(cad, monkeypatch):
    """The first rebuild waits until ``release`` is set; ``entered`` is set
    once it waits.  ``fail_first`` makes that held build raise."""
    pkg, _ = cad
    spy = _SpyLock()
    monkeypatch.setitem(package_lock._locks, package_lock._key(str(pkg)),
                        spy)
    real = commit._rebuild
    state = {"calls": 0, "fail_first": False}
    entered, release = threading.Event(), threading.Event()

    def rebuild(pkg_dir, yml):
        state["calls"] += 1
        if state["calls"] == 1:
            entered.set()
            assert release.wait(T)
            if state["fail_first"]:
                raise RuntimeError("the held build fails")
        return real(pkg_dir, yml)

    monkeypatch.setattr(commit, "_rebuild", rebuild)
    return spy, entered, release, state


def _in_thread(fn, *args):
    out = {}

    def run():
        out["reply"] = fn(*args)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, out


def _limits(child, upper):
    return ("/api/set_limits", {"limits": [
        {"child": child, "lower": -0.5, "upper": upper,
         "continuous": False}]})


def _physics(child, effort):
    return ("/api/set_physics", {"physics": [{"child": child,
                                              "effort": effort}]})


def _two_at_once(base, held, first, second):
    """Send ``first``, hold it in its build, send ``second``, see it wait,
    let ``first`` go; return both replies."""
    spy, entered, release, _ = held
    t1, r1 = _in_thread(_post, base, *first)
    assert entered.wait(T)
    t2, r2 = _in_thread(_post, base, *second)
    assert spy.waiting.wait(T), "the second edit did not wait for the first"
    release.set()
    t1.join(T)
    t2.join(T)
    assert not t1.is_alive() and not t2.is_alive()
    return r1["reply"], r2["reply"]


def _undo_steps(pkg):
    return len(webserver._history.get(str(pkg), {"undo": []})["undo"])


def test_two_edits_at_once_both_land(cad, held):
    pkg, (arm, plate) = cad
    before = _yml(pkg).read_text(encoding="utf-8")
    with _serve(pkg) as base:
        a, b = _two_at_once(base, held, _physics(arm, 7.5),
                            _limits(plate, 0.75))
        assert a[0] == 200 and b[0] == 200, (a, b)
        text = _yml(pkg).read_text(encoding="utf-8")
        assert "7.5" in text and "0.75" in text
        assert _undo_steps(pkg) == 2
        for _ in range(2):
            assert _post(base, "/api/undo", {})[0] == 200
    assert _yml(pkg).read_text(encoding="utf-8") == before


def test_a_refused_edit_does_not_undo_the_one_that_waited(cad, held):
    pkg, (arm, plate) = cad
    before = _yml(pkg).read_text(encoding="utf-8")
    held[3]["fail_first"] = True
    with _serve(pkg) as base:
        a, b = _two_at_once(base, held, _physics(arm, 7.5),
                            _limits(plate, 0.75))
        assert a[0] != 200 and b[0] == 200, (a, b)
        text = _yml(pkg).read_text(encoding="utf-8")
        assert "7.5" not in text and "0.75" in text
        assert _undo_steps(pkg) == 1
        assert _post(base, "/api/undo", {})[0] == 200
    assert _yml(pkg).read_text(encoding="utf-8") == before


def test_undo_during_an_edit_undoes_that_edit(cad, held):
    pkg, (arm, plate) = cad
    spy, entered, release, _ = held
    with _serve(pkg) as base:
        # a first edit, done before the held one (its build is the held one,
        # so let it through at once)
        release.set()
        assert _post(base, *_limits(plate, 0.75))[0] == 200
        after_first = _yml(pkg).read_text(encoding="utf-8")
        release.clear()
        held[3]["calls"] = 0
        entered.clear()
        a, b = _two_at_once(base, held, _physics(arm, 7.5),
                            ("/api/undo", {}))
        assert a[0] == 200 and b[0] == 200, (a, b)
    assert _yml(pkg).read_text(encoding="utf-8") == after_first
    assert _undo_steps(pkg) == 1


def test_a_read_during_an_edit_answers_at_once_with_the_old_state(cad, held):
    pkg, (arm, _plate) = cad
    _spy, entered, release, _ = held
    urdf = (pkg / "urdf" / "levers.urdf").read_bytes()
    with _serve(pkg) as base:
        t, r = _in_thread(_post, base, *_physics(arm, 7.5))
        assert entered.wait(T)
        try:
            with urllib.request.urlopen(base + "/pkg/urdf/levers.urdf",
                                        timeout=T) as resp:
                assert resp.read() == urdf
            with urllib.request.urlopen(base + "/api/components",
                                        timeout=T) as resp:
                json.loads(resp.read())
        finally:
            release.set()
            t.join(T)
        assert r["reply"][0] == 200


def test_a_reader_never_sees_a_half_written_joints_yaml(cad, monkeypatch):
    pkg, (arm, _plate) = cad
    yml = str(_yml(pkg))
    before = _yml(pkg).read_text(encoding="utf-8")
    new = before + "# an edit\n"
    half, go = threading.Event(), threading.Event()
    real = _cached_file.write_text

    def stop_in_the_middle(tmp, text):
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text[:len(text) // 2])
            f.flush()
            half.set()
            assert go.wait(T)
        real(tmp, text)

    monkeypatch.setattr(_cached_file, "write_text", stop_in_the_middle)
    t, _ = _in_thread(commit._commit_yaml, str(pkg), yml, new, "edit")
    try:
        assert half.wait(T), "joints.yaml was not written through the helper"
        assert _yml(pkg).read_text(encoding="utf-8") == before
    finally:
        go.set()
        t.join(T)
    assert _yml(pkg).read_text(encoding="utf-8") == new


# ------------------------------------------------- one table at the dispatch
def test_every_post_handler_is_in_one_table():
    tables = (set(webserver.POST_CHANGES), set(webserver.POST_READS))
    assert not tables[0] & tables[1]
    used = (set(webserver.POST_CHANGES.values())
            | set(webserver.POST_READS.values()))
    handlers = {m for m in dir(webserver._Handler) if m.startswith("_post_")}
    assert handlers - used == set(), (
        "a POST handler in neither POST_CHANGES nor POST_READS")
    assert used - handlers == set()


def test_do_post_routes_only_through_the_table():
    import inspect
    src = inspect.getsource(webserver._Handler.do_POST)
    assert "/api/" not in src


SITES = ["editor/server/commit.py", "editor/server/urdf_mode.py",
         "exporter/link_table.py", "exporter/report.py",
         "exporter/state.py", "exporter/jointcfg.py"]


@pytest.mark.parametrize("rel", SITES)
def test_package_files_are_written_through_the_helper(rel):
    """The files the page reads are put in place whole
    (``_cached_file.replace_text``), never opened for writing in place."""
    root = Path(webserver.__file__).resolve().parents[1]
    tree = ast.parse((root / rel).read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "id", getattr(node.func, "attr", None))
        mode = [a.value for a in node.args[1:2] + [k.value for k in
                node.keywords if k.arg == "mode"]
                if isinstance(a, ast.Constant)]
        if name == "open_lf" or (name == "open" and any(
                m and m[0] in "wa" for m in mode)):
            found.append(node.lineno)
    assert found == []
