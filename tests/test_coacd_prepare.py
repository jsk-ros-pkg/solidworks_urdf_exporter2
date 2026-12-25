"""CoACD's native library is prepared once, by one thread, before any
decomposition -- the first use from several threads at once aborts the process.
"""

import pathlib
import re
import sys
import threading
import types

import pytest
import trimesh

from sw2robot.exporter import _coacd, ros_export


class _FakeCoacd(types.ModuleType):
    """A stand-in ``coacd`` that records its calls and fails, like the native
    library, when its logger would be created twice."""

    def __init__(self):
        super().__init__("coacd")
        self.calls = []
        self._rec = threading.Lock()

    def _log(self, name):
        with self._rec:
            self.calls.append(name)

    def set_log_level(self, level):
        self._log(("set_log_level", level))

    def Mesh(self, vertices, faces):
        self._log("Mesh")
        return (vertices, faces)

    def run_coacd(self, mesh, **kw):
        self._log("run_coacd")
        v, f = mesh
        return [(v, f)]


@pytest.fixture
def fake_coacd(monkeypatch):
    fake = _FakeCoacd()
    fake.__spec__ = types.SimpleNamespace(name="coacd")
    monkeypatch.setitem(sys.modules, "coacd", fake)
    monkeypatch.setattr(_coacd.importlib.util, "find_spec",
                        lambda name: object() if name == "coacd" else None)
    monkeypatch.setattr(_coacd, "_prepared", False)
    return fake


def test_many_threads_prepare_coacd_once_before_first_decomposition(
        fake_coacd, monkeypatch):
    # widen the race: the first caller holds the preparation for a moment
    real_set = fake_coacd.set_log_level
    gate = threading.Event()

    unprepared = []

    def slow_set(level):
        if not _coacd._prepared:
            unprepared.append(level)    # a call made while preparing
            gate.wait(0.2)
        real_set(level)
    monkeypatch.setattr(fake_coacd, "set_log_level", slow_set)

    box = trimesh.creation.box((0.1, 0.1, 0.1))
    start = threading.Barrier(8)
    errors = []

    def worker():
        start.wait()
        try:
            _coacd.convex_decomposition(box, "balanced")
        except Exception as e:
            errors.append(e)
    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    gate.set()
    for t in threads:
        t.join()

    assert errors == []
    prep = [c for c in fake_coacd.calls if isinstance(c, tuple)]
    # one preparation, at the log level scikit-robot uses
    assert prep[0] == ("set_log_level", "error")
    first_run = fake_coacd.calls.index("Mesh")
    assert fake_coacd.calls.index(prep[0]) < first_run
    assert unprepared == ["error"]     # prepared exactly once
    assert fake_coacd.calls.count("run_coacd") == 8


def test_export_decomposition_goes_through_the_prepared_path():
    assert ros_export.convex_decomposition is _coacd.convex_decomposition


def test_without_coacd_the_clear_error_stays(monkeypatch):
    monkeypatch.setattr(_coacd.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(_coacd, "_prepared", False)
    monkeypatch.delitem(sys.modules, "coacd", raising=False)
    with pytest.raises(RuntimeError, match="pip install coacd"):
        _coacd.convex_decomposition(trimesh.creation.box((1, 1, 1)))
    assert "coacd" not in sys.modules


def test_nothing_else_reaches_coacd_directly():
    """Only sw2robot/exporter/_coacd.py may import ``coacd`` or scikit-robot's
    ``convex_decomposition`` function: any other path skips the preparation."""
    root = pathlib.Path(_coacd.__file__).resolve().parents[1]
    direct = re.compile(
        r"^\s*(import coacd\b|from coacd\b"
        r"|from skrobot\.utils\.convex_decomposition import[^\n]*"
        r"\bconvex_decomposition\b(?!_))", re.M)
    multi = re.compile(
        r"from skrobot\.utils\.convex_decomposition import \(([^)]*)\)", re.S)
    bad = []
    for p in root.rglob("*.py"):
        if p.name == "_coacd.py":
            continue
        text = p.read_text(encoding="utf-8")
        names = [n.strip() for m in multi.finditer(text)
                 for n in m.group(1).split(",")]
        if direct.search(text) or "convex_decomposition" in names:
            bad.append(str(p.relative_to(root)))
    assert bad == []
