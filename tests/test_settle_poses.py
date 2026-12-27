"""A freshly opened assembly is rebuilt before anything reads its poses.

SolidWorks may solve mates only when a later call needs them, so without the
rebuild the poses read first and the meshes exported later disagreed.  Driven with fake COM objects -- no SolidWorks."""
import os
import shutil

import pytest

from sw2robot.exporter import swcom
from sw2robot.exporter.swcom import SolidWorks


class _AsmDoc:
    def __init__(self, path, answer=True):
        self._path = path
        self._answer = answer
        self.calls = []

    def GetComponents(self, top_only):
        return []

    def ResolveAllLightWeightComponents(self, warn):
        self.calls.append("resolve")

    def _rebuild(self, name):
        self.calls.append(name)
        if isinstance(self._answer, Exception):
            raise self._answer
        return self._answer

    def EditRebuild3(self):
        return self._rebuild("edit")

    def ForceRebuild3(self, top_only):
        assert top_only is False
        return self._rebuild("force")

    def GetTitle(self):
        return os.path.basename(self._path)

    def GetPathName(self):
        return self._path


@pytest.fixture
def open_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(swcom, "as_iface", lambda obj, _name: obj)
    monkeypatch.delenv("SW2URDF_REBUILD", raising=False)
    path = tmp_path / "robot.SLDASM"
    path.write_bytes(b"")
    sw = SolidWorks.__new__(SolidWorks)      # skip __init__ (needs live COM)
    sw.app = object()
    sw._open_docs = []
    sw._tempdirs = []
    sw._sibling_dirs = {}
    sw._reused_titles = set()
    monkeypatch.setattr(sw, "_register_search_folders", lambda p: None)
    monkeypatch.setattr(sw, "_namesake_conflicts", lambda p: [])

    def run(answer=True, borrowed=False):
        doc = _AsmDoc(str(path), answer)
        monkeypatch.setattr(sw, "_find_open_doc",
                            lambda p: doc if borrowed else None)
        monkeypatch.setattr(swcom, "open_doc6", lambda *a, **k: (doc, 0, 0))
        assert sw.open_copy(str(path)) is doc
        return doc.calls

    yield run
    for d in sw._tempdirs:
        shutil.rmtree(d, ignore_errors=True)


def test_rebuilt_once_after_resolving(open_copy, capsys):
    assert open_copy() == ["resolve", "edit"]
    assert "WARN" not in capsys.readouterr().out


def test_borrowed_document_is_not_rebuilt(open_copy):
    assert open_copy(borrowed=True) == ["resolve"]


def test_full_rebuild_on_request(open_copy, monkeypatch):
    monkeypatch.setenv("SW2URDF_REBUILD", "1")
    assert open_copy() == ["resolve", "force"]


@pytest.mark.parametrize("answer", [False, RuntimeError("refused")])
def test_a_rebuild_that_did_not_work_is_reported(open_copy, capsys, answer):
    open_copy(answer)
    out = capsys.readouterr().out
    assert "EditRebuild3" in out and "positions may be stale" in out
