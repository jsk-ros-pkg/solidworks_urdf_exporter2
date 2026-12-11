"""Which folders an extract adds to SolidWorks' referenced-document search
folders before it opens an assembly.

An assembly in a self-contained (packed) folder must get that folder alone:
its parent is typically a container of independent packs, and a sibling
search folder would let a part the pack lacks resolve to an unrelated
same-named file.  An assembly in an ordinary project tree keeps the parent
and sibling scan that resolves stale stored references.  Driven with a fake
SolidWorks -- no COM."""
import os
import sys
import types

import pytest

from sw2robot.exporter.swcom import SolidWorks, is_packed_folder

_DOCUMENT_TYPE = 0
_FOLDER_RULES = 7
_USER_FOLDERS = ["user_folder_a", "user_folder_b"]


class _App:
    def __init__(self, dependencies):
        self._deps = dependencies
        self.folders = ";".join(_USER_FOLDERS)
        self.set_calls = []

    def GetSearchFolders(self, kind):
        assert kind == _DOCUMENT_TYPE
        return self.folders

    def GetUserPreferenceToggle(self, pref):
        return False

    def SetUserPreferenceToggle(self, pref, value):
        pass

    def SetSearchFolders(self, kind, folders):
        assert kind == _DOCUMENT_TYPE
        self.set_calls.append(folders)
        self.folders = folders

    def GetDocumentDependencies2(self, path, traverse, search, readonly):
        flat = []
        for p in self._deps:
            flat += [os.path.basename(p), p]
        return flat


@pytest.fixture(autouse=True)
def _fake_constants(monkeypatch):
    client = types.ModuleType("win32com.client")
    client.constants = types.SimpleNamespace(
        swDocumentType=_DOCUMENT_TYPE, swUseFolderSearchRules=_FOLDER_RULES)
    package = types.ModuleType("win32com")
    package.client = client
    monkeypatch.setitem(sys.modules, "win32com", package)
    monkeypatch.setitem(sys.modules, "win32com.client", client)


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return str(path)


def _registered(top, dependencies):
    sw = SolidWorks.__new__(SolidWorks)      # skip __init__ (needs live COM)
    sw.app = _App(dependencies)
    sw._register_search_folders(top)
    assert len(sw.app.set_calls) == 1
    folders = sw.app.set_calls[0].split(";")
    sw._restore_search_folders()
    assert sw.app.folders == ";".join(_USER_FOLDERS)
    return folders


def test_packed_folder_gets_no_parent_siblings_or_reference_dirs(tmp_path):
    packed = tmp_path / "packed"
    top = _touch(packed / "job_a" / "top.SLDASM")
    beside = _touch(packed / "job_a" / "link.SLDPRT")
    # another job's pack holds a part of the name this pack lacks
    _touch(packed / "job_b" / "absent.SLDPRT")
    # a reference the copy does not load, still at the original project
    source = _touch(tmp_path / "project" / "mirror_source.SLDASM")
    missing = str(tmp_path / "gone" / "absent.SLDPRT")
    folders = _registered(top, [beside, missing, source])
    assert folders == [os.path.dirname(top), *_USER_FOLDERS]


def test_project_tree_keeps_parent_and_sibling_scan(tmp_path):
    robot = tmp_path / "robot"
    top = _touch(robot / "asm" / "top.SLDASM")
    _touch(robot / "parts" / "link.SLDPRT")
    shared = _touch(tmp_path / "library" / "servo.SLDPRT")
    # the tree was moved: the parts are stored at the old location
    stale = str(tmp_path / "old" / "robot" / "parts" / "link.SLDPRT")
    folders = _registered(top, [stale, shared])
    assert folders == [str(robot / "asm"), str(robot), str(robot / "parts"),
                       str(tmp_path / "library"), *_USER_FOLDERS]


def test_is_packed_folder(tmp_path):
    folder = tmp_path / "job"
    here = _touch(folder / "a.SLDPRT")
    gone = str(folder / "b.SLDPRT")
    elsewhere = str(tmp_path / "other" / "c.SLDPRT")
    assert is_packed_folder(str(folder), [here, elsewhere])
    # a reference stored beside the document is gone: not a pack
    assert not is_packed_folder(str(folder), [here, gone])
    # nothing stored beside it (a moved tree, or no records at all)
    assert not is_packed_folder(str(folder), [elsewhere])
    assert not is_packed_folder(str(folder), [])
