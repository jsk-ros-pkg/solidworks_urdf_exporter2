"""A SolidWorks that dies while it opens the assembly is told as such.

Before, a crash inside ``OpenDoc6`` showed a raw COM error, and one just
after it left every read answering None: no components, and the "no usable
components ... referenced files could not be found" message sent the user
looking for files that were all there.  A component whose ``GetSuppression``
failed was also skipped by the lightweight resolve without a word.

Driven with fake COM objects -- no SolidWorks.
"""
import contextlib
import logging
import os
import shutil

import pytest

from sw2robot.exporter import export, read_failures, swcom
from sw2robot.exporter.swcom import SolidWorks, SolidWorksDied

RPC_S_SERVER_UNAVAILABLE = -2147023174


class FakeComError(Exception):
    """``pywintypes.com_error`` as pywin32 builds it."""

    def __init__(self, hresult, text="COM error"):
        super().__init__(hresult, text, None, None)
        self.hresult = hresult


class _Comp:
    def __init__(self, name, state):
        self.Name2 = name
        self._state = state
        self.set_calls = []

    def GetSuppression(self):
        if isinstance(self._state, Exception):
            raise self._state
        return self._state

    def SetSuppression2(self, v):
        self.set_calls.append(v)
        self._state = v


class _AsmDoc:
    def __init__(self, path, comps):
        self._path = path
        self.comps = comps

    def GetComponents(self, top_only):
        return list(self.comps)

    def GetLightWeightComponentCount(self):
        return None             # cannot say: every component is asked

    def ResolveAllLightWeightComponents(self, warn):
        return True

    def GetTitle(self):
        return os.path.basename(self._path)

    def GetPathName(self):
        return self._path


class _LiveApp:
    Visible = False


class _DeadApp:
    @property
    def Visible(self):
        raise FakeComError(RPC_S_SERVER_UNAVAILABLE)


@pytest.fixture(autouse=True)
def _identity_as_iface(monkeypatch):
    monkeypatch.setattr(swcom, "as_iface", lambda obj, _name: obj)
    monkeypatch.setattr(swcom, "sldworks_pids", lambda: None)


def _bare_sw(monkeypatch, app):
    sw = SolidWorks.__new__(SolidWorks)      # skip __init__ (needs live COM)
    sw.app = app
    sw._open_docs = []
    sw._tempdirs = []
    sw._sibling_dirs = {}
    sw._reused_titles = set()
    monkeypatch.setattr(sw, "_register_search_folders", lambda p: None)
    monkeypatch.setattr(sw, "_namesake_conflicts", lambda p: [])
    return sw


@contextlib.contextmanager
def _cleaned(sw):
    try:
        yield sw
    finally:
        for d in sw._tempdirs:
            shutil.rmtree(d, ignore_errors=True)


def test_solidworks_dying_in_opendoc6_is_told_as_such(tmp_path, monkeypatch):
    path = tmp_path / "base.SLDASM"
    path.write_bytes(b"")

    def dies(*_a, **_k):
        raise FakeComError(RPC_S_SERVER_UNAVAILABLE)

    monkeypatch.setattr(swcom, "open_doc6", dies)
    with _cleaned(_bare_sw(monkeypatch, _LiveApp())) as sw, \
            pytest.raises(SolidWorksDied, match="opening the assembly"):
        sw.open_copy(str(path))


def test_an_ordinary_opendoc6_error_is_raised_unchanged(tmp_path, monkeypatch):
    path = tmp_path / "base.SLDASM"
    path.write_bytes(b"")

    def fails(*_a, **_k):
        raise FakeComError(-2147467259)          # E_FAIL

    monkeypatch.setattr(swcom, "open_doc6", fails)
    with _cleaned(_bare_sw(monkeypatch, _LiveApp())) as sw, \
            pytest.raises(FakeComError):
        sw.open_copy(str(path))


def test_solidworks_dying_just_after_the_open_is_told_as_such(
        tmp_path, monkeypatch):
    """The reads answer nothing, so no component is found: the message
    names SolidWorks, not missing files."""
    path = tmp_path / "base.SLDASM"
    path.write_bytes(b"")
    doc = _AsmDoc(str(path), [])
    monkeypatch.setattr(swcom, "open_doc6", lambda *a, **k: (doc, 0, 0))
    with _cleaned(_bare_sw(monkeypatch, _DeadApp())) as sw, \
            pytest.raises(SolidWorksDied) as info:
        sw.open_copy(str(path))
    assert "SolidWorks stopped responding" in str(info.value)
    assert "could not be found" not in str(info.value)


def _capture_with_no_components(monkeypatch, tmp_path, app):
    monkeypatch.setattr(export, "_part_frames_cache_load",
                        lambda pkg: ({}, {}, {}))
    monkeypatch.setattr(export, "extract_graph", lambda *a, **k: ([], [], None))
    monkeypatch.setattr(export, "extract_reference_geometry",
                        lambda doc: ([], [], None, None))
    monkeypatch.setattr(export, "resolve_sw2urdf_pids", lambda doc, xml: {})
    closed = []

    class _Session:
        pass

    sw = _Session()
    sw.app = app
    sw.close_doc = closed.append
    sw.open_error = lambda _path: None
    sw.search_folders = lambda _path: []
    export._capture_assembly(sw, "base.SLDASM", str(tmp_path),
                             str(tmp_path / "meshes"), "base", lambda m: None,
                             None, False, object(), [], None)


def test_no_components_from_a_dead_solidworks_names_solidworks(
        tmp_path, monkeypatch):
    with pytest.raises(SolidWorksDied, match="reading the components"):
        _capture_with_no_components(monkeypatch, tmp_path, _DeadApp())


def test_an_assembly_with_no_usable_component_keeps_its_message(
        tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="no usable components"):
        _capture_with_no_components(monkeypatch, tmp_path, _LiveApp())


def test_a_failed_suppression_read_is_recorded_and_the_others_resolve(caplog):
    base = _Comp("base-1", 1)
    arm = _Comp("arm-1", FakeComError(-2147467259))
    plate = _Comp("plate-1", 1)
    doc = _AsmDoc("asm.SLDASM", [base, arm, plate])
    with caplog.at_level(logging.WARNING), read_failures.collecting() as seen:
        n = swcom.resolve_lightweight_components(doc)
    assert n == 2
    assert base.set_calls == [2] and plate.set_calls == [2]
    assert arm.set_calls == []
    assert [name for name, _ in seen[read_failures.RESOLVE]] == ["arm-1"]


def test_a_suppression_read_that_answers_nothing_is_recorded():
    arm = _Comp("arm-1", None)
    doc = _AsmDoc("asm.SLDASM", [arm, _Comp("base-1", 2)])
    with read_failures.collecting() as seen:
        assert swcom.resolve_lightweight_components(doc) == 0
    assert [name for name, _ in seen[read_failures.RESOLVE]] == ["arm-1"]


def test_a_dead_solidworks_reading_suppression_stops_the_resolve():
    arm = _Comp("arm-1", FakeComError(RPC_S_SERVER_UNAVAILABLE))
    doc = _AsmDoc("asm.SLDASM", [arm])
    with pytest.raises(SolidWorksDied):
        swcom.resolve_lightweight_components(doc)
