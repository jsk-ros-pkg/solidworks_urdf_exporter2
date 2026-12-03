"""Resolving lightweight components must never raise a SolidWorks dialog.

``IAssemblyDoc.ResolveAllLightWeightComponents(True)`` asks SolidWorks to WARN
the user before resolving -- a modal "resolve lightweight components?" prompt
that blocks an unattended export until someone clicks it.  The bulk resolve
must pass ``False`` (no warning); the per-component ``SetSuppression2`` pass
still does the real work.  Driven with fake COM objects -- no SolidWorks.

Suppression states follow swComponentSuppressionState_e: 1 = lightweight,
2 = fully resolved."""
import os
import shutil

import pytest

from sw2robot.exporter import mesh, swcom
from sw2robot.exporter.swcom import SolidWorks


class _Comp:
    def __init__(self, state):
        self._state = state
        self.set_calls = []

    def GetSuppression(self):
        return self._state

    def SetSuppression2(self, v):
        self.set_calls.append(v)
        self._state = v


class _AsmDoc:
    def __init__(self, path):
        self._path = path
        self.comp = _Comp(1)                 # one lightweight component
        self.resolve_args = []

    def GetComponents(self, top_only):
        return [self.comp]

    def ResolveAllLightWeightComponents(self, warn):
        self.resolve_args.append(warn)
        return True

    def GetTitle(self):
        return os.path.basename(self._path)

    def GetPathName(self):
        return self._path


class _App:
    def CloseDoc(self, title):
        pass


@pytest.fixture(autouse=True)
def _identity_as_iface(monkeypatch):
    monkeypatch.setattr(swcom, "as_iface", lambda obj, _name: obj)
    monkeypatch.setattr(mesh, "as_iface", lambda obj, _name: obj)


def _bare_sw(monkeypatch):
    sw = SolidWorks.__new__(SolidWorks)      # skip __init__ (needs live COM)
    sw.app = object()
    sw._open_docs = []
    sw._tempdirs = []
    sw._sibling_dirs = {}
    sw._reused_titles = set()
    monkeypatch.setattr(sw, "_register_search_folders", lambda p: None)
    monkeypatch.setattr(sw, "_restore_search_folders", lambda: None)
    monkeypatch.setattr(sw, "_namesake_conflicts", lambda p: [])
    return sw


def _cleanup(sw):
    for d in sw._tempdirs:
        shutil.rmtree(d, ignore_errors=True)


def test_open_copy_resolves_lightweight_without_dialog(tmp_path, monkeypatch):
    path = tmp_path / "robot.SLDASM"
    path.write_bytes(b"")
    doc = _AsmDoc(str(path))
    sw = _bare_sw(monkeypatch)
    monkeypatch.setattr(swcom, "open_doc6", lambda *a, **k: (doc, 0, 0))
    try:
        assert sw.open_copy(str(path)) is doc
    finally:
        _cleanup(sw)
    assert doc.resolve_args == [False]       # never True: True = warn dialog
    assert doc.comp.set_calls == [2]         # per-component pass still ran


def test_open_copy_reused_attached_doc_resolves_without_dialog(
        tmp_path, monkeypatch):
    path = tmp_path / "robot.SLDASM"
    path.write_bytes(b"")
    doc = _AsmDoc(str(path))
    sw = _bare_sw(monkeypatch)
    sw._attached = True
    monkeypatch.setattr(sw, "_find_open_doc", lambda p: doc)

    def _no_open(*a, **k):
        raise AssertionError("the reused document must not be reopened")

    monkeypatch.setattr(swcom, "open_doc6", _no_open)
    try:
        assert sw.open_copy(str(path)) is doc
    finally:
        _cleanup(sw)
    assert doc.resolve_args == [False]
    assert doc.comp.set_calls == [2]


def test_export_by_opening_resolves_lightweight_without_dialog(
        tmp_path, monkeypatch):
    path = tmp_path / "sub.SLDASM"
    path.write_bytes(b"")
    out = tmp_path / "sub.3dxml"
    doc = _AsmDoc(str(path))
    monkeypatch.setattr(mesh, "_open_doc", lambda app, p: doc)
    monkeypatch.setattr(mesh, "_save_3dxml", lambda md, o: True)
    assert mesh._export_by_opening(_App(), str(path), str(out)) is True
    assert doc.resolve_args == [False]
    assert doc.comp.set_calls == [2]
