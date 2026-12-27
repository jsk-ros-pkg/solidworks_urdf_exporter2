"""The copy that SolidWorks.open_copy opens keeps its file's name.

SolidWorks names a virtual part after the document that holds it
(``plate^top-1``).  The copy used to be opened as ``top_sw2urdf_<random>``,
so the name of a virtual part at the top changed at every extraction, and
with it the link, mesh and joint names and what joints.yaml said about it.

With the file's own name, SolidWorks holds one document per name, so a file
the session already holds (a sub-assembly that the copy of its parent
loaded, the user's open document) is used as it is and not opened twice,
and a copy that a stopped run left open is told apart from what must not be
touched.  Driven with fake COM objects -- no SolidWorks.
"""
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import pytest

from sw2robot.exporter import export, swcom
from sw2robot.exporter.modelparts import com_document
from sw2robot.exporter.swcom import NamesakeOpenError, SolidWorks

TOP = ["arm.SLDASM", "hand.SLDASM"]
CHILDREN = {"arm.SLDASM": ["plate.SLDPRT", "pin.SLDPRT"],
            "hand.SLDASM": ["base.SLDPRT", "pin.SLDPRT"]}


class _Comp:
    def __init__(self, path, name):
        self._path = path
        self.Name2 = name

    def GetPathName(self):
        return self._path

    def GetModelDoc2(self):
        return None             # a passing COM error answers None too

    def GetSuppression(self):
        return 2                # resolved


class _Doc:
    def __init__(self, path, comps=(), dirty=False):
        self._path = path
        self.comps = list(comps)
        self.dirty = dirty

    def GetPathName(self):
        return self._path

    def GetTitle(self):
        return os.path.basename(self._path)

    def GetComponents(self, _top_only):
        return list(self.comps)

    def ResolveAllLightWeightComponents(self, _warn):
        return True

    def GetLightWeightComponentCount(self):
        return 0

    def GetSaveFlag(self):
        return self.dirty


class _App:
    """One document per title, as in SolidWorks: OpenDoc6 of an open path
    gives that document, of an open title from another folder 65536."""

    def __init__(self, children_held=True):
        self.docs = []
        self.opened = []
        self.closed = []
        self.children_held = children_held

    def GetDocuments(self):
        return list(self.docs)

    def GetDocumentDependencies2(self, *_args):
        return []

    def CloseDoc(self, title):
        self.closed.append(title)
        self.docs = [d for d in self.docs if d.GetTitle() != title]

    def CloseAllDocuments(self, _include_unsaved):
        self.docs = []

    def ExitApp(self):
        pass

    def open(self, path):
        for d in self.docs:
            if d.GetPathName() == path:
                return d, 0, 0
            if d.GetTitle().lower() == os.path.basename(path).lower():
                return None, 65536, 0
        self.opened.append(path)
        folder, name = os.path.split(path)
        stem = os.path.splitext(name)[0]
        files = TOP if name == "top.SLDASM" else CHILDREN.get(name, [])
        comps = [_Comp(os.path.join(folder, f),
                       f"{os.path.splitext(f)[0]}-1") for f in files]
        if name == "top.SLDASM":
            # a virtual part is named after the document that holds it
            comps.append(_Comp(rf"C:\Temp\swx1\VC~~\plate^{stem}.SLDPRT",
                               f"plate^{stem}-1"))
        doc = _Doc(path, comps)
        self.docs.append(doc)
        if name == "top.SLDASM" and self.children_held:
            for f in TOP:   # the copy loads its sub-assemblies as documents
                self.docs.append(_Doc(os.path.join(folder, f), [
                    _Comp(os.path.join(folder, p), f"{p[:-7]}-1")
                    for p in CHILDREN[f]]))
        return doc, 0, 0


@pytest.fixture(autouse=True)
def _fake_com(monkeypatch):
    monkeypatch.setattr(swcom, "as_iface", lambda obj, _name: obj)
    monkeypatch.setattr(com_document, "as_iface", lambda obj, _name: obj)
    monkeypatch.setattr(swcom, "open_doc6",
                        lambda app, path, *_a: app.open(path))


@pytest.fixture
def source(tmp_path):
    for name in ["top.SLDASM", *TOP, "plate.SLDPRT", "pin.SLDPRT",
                 "base.SLDPRT"]:
        (tmp_path / name).write_bytes(b"")
    return tmp_path


def _session(monkeypatch, app, attached=False):
    sw = SolidWorks.__new__(SolidWorks)      # skip __init__ (needs live COM)
    sw.app = app
    sw._attached = attached
    sw._shared = False
    sw._tempdirs = []
    sw._sibling_dirs = {}
    sw._reused_titles = set()
    monkeypatch.setattr(sw, "_register_search_folders", lambda p: None)
    monkeypatch.setattr(sw, "_restore_search_folders", lambda: None)
    return sw


def _records(md):
    return [SimpleNamespace(name=c.Name2, part_path=c.GetPathName(),
                            configuration=None,
                            is_subassembly=c.GetPathName().endswith(".SLDASM"))
            for c in md.GetComponents(True)]


def _read_children(monkeypatch, sw, top):
    monkeypatch.setattr(com_document, "extract_components",
                        lambda md, **_kw: _records(md))
    monkeypatch.setattr(com_document, "build_mate_graph",
                        lambda md, comps, origin_out=None,
                        unresolved_out=None: ({}, None))
    return com_document.extract_subgraphs(top, _records(top), sw=sw)


def test_two_extractions_name_a_virtual_part_alike(source, monkeypatch):
    names = []
    for _ in range(2):
        sw = _session(monkeypatch, _App())
        top = sw.open_copy(str(source / "top.SLDASM"))
        assert top.GetTitle() == "top.SLDASM"
        names.append([c.Name2 for c in top.GetComponents(True)])
        sw.shutdown()
    assert names[0] == names[1]
    assert "plate^top-1" in names[0]


def test_children_the_parent_copy_holds_are_read_as_they_are(
        source, monkeypatch):
    app = _App()
    sw = _session(monkeypatch, app)
    top = sw.open_copy(str(source / "top.SLDASM"))
    out = _read_children(monkeypatch, sw, top)
    assert sorted(os.path.basename(p) for p in out) == ["arm.SLDASM",
                                                        "hand.SLDASM"]
    assert all(len(comps) == 2 for comps, _adj, _g in out.values())
    assert app.opened == [os.path.join(sw._tempdirs[0], "top.SLDASM")]
    assert app.closed == []                  # the parent holds them
    assert top in app.docs
    sw.close_doc(top)
    assert app.closed == ["top.SLDASM"]
    sw.shutdown()


def test_children_without_a_document_are_opened_as_copies(
        source, monkeypatch):
    app = _App(children_held=False)
    sw = _session(monkeypatch, app)
    top = sw.open_copy(str(source / "top.SLDASM"))
    out = _read_children(monkeypatch, sw, top)
    assert all(len(comps) == 2 for comps, _adj, _g in out.values())
    assert [os.path.basename(p) for p in app.opened] == [
        "top.SLDASM", "arm.SLDASM", "hand.SLDASM"]
    assert app.closed == ["arm.SLDASM", "hand.SLDASM"]
    assert top in app.docs
    sw.shutdown()


def test_a_document_two_callers_hold_closes_with_the_last(
        source, monkeypatch):
    app = _App(children_held=False)
    sw = _session(monkeypatch, app)
    first = sw.open_copy(str(source / "arm.SLDASM"))
    again = sw.open_copy(str(source / "arm.SLDASM"))
    assert again is first and len(app.opened) == 1
    sw.close_doc(again)
    assert app.closed == []
    sw.close_doc(first)
    assert app.closed == ["arm.SLDASM"]


def test_the_users_open_document_is_borrowed_and_left_open(
        source, monkeypatch):
    app = _App()
    users = _Doc(str(source / "top.SLDASM"), [])
    app.docs.append(users)
    sw = _session(monkeypatch, app, attached=True)
    assert sw.open_copy(str(source / "top.SLDASM")) is users
    assert "top.SLDASM" in sw._reused_titles
    sw.close_doc(users)
    sw.shutdown()
    assert app.opened == [] and app.closed == []
    assert sw._reused_titles == set()


def test_a_users_namesake_from_another_folder_stops_with_the_message(
        source, tmp_path_factory, monkeypatch):
    other = tmp_path_factory.mktemp("backup") / "top.SLDASM"
    app = _App()
    app.docs.append(_Doc(str(other), []))
    sw = _session(monkeypatch, app, attached=True)
    with pytest.raises(NamesakeOpenError) as e:
        sw.open_copy(str(source / "top.SLDASM"))
    assert str(other) in str(e.value) and "Close" in str(e.value)
    assert "copies sw2robot made" not in str(e.value)
    assert app.closed == []
    sw.shutdown()


def _dead_pid():
    proc = subprocess.Popen([sys.executable, "-c", ""])
    proc.wait()
    return proc.pid


def _left_copy(app, owner, dirty=False):
    folder = os.path.join(tempfile.gettempdir(), f"sw2urdf_{owner}abcd1234")
    doc = _Doc(os.path.join(folder, "top.SLDASM"), [], dirty=dirty)
    app.docs.append(doc)
    return doc


def test_a_copy_a_stopped_run_left_open_is_closed(source, monkeypatch):
    app = _App()
    _left_copy(app, f"{_dead_pid()}_")
    sw = _session(monkeypatch, app, attached=True)
    top = sw.open_copy(str(source / "top.SLDASM"))
    assert app.closed == ["top.SLDASM"]
    assert top.GetPathName().startswith(sw._tempdirs[0])
    sw.shutdown()


@pytest.mark.parametrize("owner, dirty", [
    ("stopped", True),       # a stopped run's, with unsaved changes
    ("live", False),         # another live run's
    ("", False),             # an older sw2robot's: owner unknown
])
def test_a_copy_that_may_be_in_use_is_left_and_named(source, monkeypatch,
                                                      owner, dirty):
    owner = {"stopped": f"{_dead_pid()}_", "live": f"{os.getppid()}_",
             "": ""}[owner]
    app = _App()
    left = _left_copy(app, owner, dirty)
    sw = _session(monkeypatch, app, attached=True)
    with pytest.raises(NamesakeOpenError) as e:
        sw.open_copy(str(source / "top.SLDASM"))
    assert left.GetPathName() in str(e.value)
    assert "copies sw2robot made" in str(e.value)
    assert app.closed == [] and left in app.docs
    sw.shutdown()


def test_an_older_package_keeps_its_settings(tmp_path):
    old = "_sw2urdf_ab12cd34"
    (tmp_path / "graph.json").write_text(
        '{"components": [{"name": "plate^top' + old + '-1", '
        '"part_path": "C:\\\\Temp\\\\swx1\\\\VC~~\\\\top' + old
        + '\\\\plate^top' + old + '.SLDPRT"}]}', encoding="utf-8")
    yaml = tmp_path / "top.joints.yaml"
    yaml.write_bytes(b"base: base_1\njoints:\n  - parent: base_1\n"
                     b"    child:  plate_top" + old.encode() + b"_1\n"
                     b"    type:   revolute\n")
    titles = export._old_copy_titles(tmp_path)
    assert titles == {old}
    said = []
    export._drop_old_copy_titles(tmp_path, titles, said.append)
    assert yaml.read_bytes() == (b"base: base_1\njoints:\n  - parent: base_1\n"
                                 b"    child:  plate_top_1\n"
                                 b"    type:   revolute\n")
    assert said and "top.joints.yaml" in said[0]


def test_a_newer_package_is_left_as_it_is(tmp_path):
    (tmp_path / "graph.json").write_text(
        '{"components": [{"name": "plate^top-1"}]}', encoding="utf-8")
    assert export._old_copy_titles(tmp_path) == set()
    assert export._old_copy_titles(tmp_path / "none") == set()
