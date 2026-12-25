"""The copies ``SolidWorks.open_copy`` makes belong to ONE extraction.

The editor keeps one SolidWorks session for all its extractions.  The temp
folder of copies used to live as long as that session: a second extraction,
after the user saved the CAD again, read the files as they were at the first.
"""
import os

import pytest

from sw2robot.exporter import export, swcom
from sw2robot.exporter.swcom import SolidWorks


class _Doc:
    def __init__(self, app, path):
        self._app = app
        self._path = path
        folder = os.path.dirname(path)
        # what SolidWorks would read: the copy and the files beside it
        self.read = {fn: open(os.path.join(folder, fn), encoding="utf-8").read()
                     for fn in sorted(os.listdir(folder))}

    def GetPathName(self):
        return self._path

    def GetTitle(self):
        return os.path.basename(self._path)

    def ResolveAllLightWeightComponents(self, warn):
        return True


class _App:
    Visible = False

    def __init__(self):
        self.open = []
        self.opened = []

    def OpenDoc6(self, path):
        doc = _Doc(self, path)
        self.open.append(doc)
        self.opened.append(doc)
        return doc

    def GetDocuments(self):
        return list(self.open)

    def CloseDoc(self, title):
        self.open = [d for d in self.open if d.GetTitle() != title]


@pytest.fixture(autouse=True)
def _fake_com(monkeypatch):
    monkeypatch.setattr(swcom, "as_iface", lambda obj, _name: obj)
    monkeypatch.setattr(swcom, "open_doc6",
                        lambda app, path, dt, opt: (app.OpenDoc6(path), 0, 0))
    monkeypatch.setattr(swcom, "resolve_lightweight_components",
                        lambda doc, deep=True: 0)
    monkeypatch.setattr(SolidWorks, "_register_search_folders",
                        lambda self, path: None)
    monkeypatch.setattr(SolidWorks, "_namesake_conflicts",
                        lambda self, path: [])


def _session():
    sw = SolidWorks.__new__(SolidWorks)       # skip __init__ (needs live COM)
    sw.app = _App()
    sw._tempdirs = []
    sw._sibling_dirs = {}
    sw._reused_titles = set()
    return sw


@pytest.fixture
def cad(tmp_path):
    folder = tmp_path / "cad"
    folder.mkdir()
    for name in ("robot.SLDASM", "arm.SLDPRT", "base.SLDPRT", "plate.SLDASM"):
        (folder / name).write_text(f"{name} v1", encoding="utf-8")
    return folder


def _save(cad, name, text):
    (cad / name).write_text(text, encoding="utf-8")


def _one_extraction(sw, path, fail=False):
    with sw.api_batch():
        doc = sw.open_copy(str(path))
        if fail:
            raise RuntimeError("half way")
        sw.close_doc(doc)
        return doc


def _top(doc):
    return doc.read["robot.SLDASM"]


def test_second_extraction_reads_the_saved_files(cad):
    sw = _session()
    first = _one_extraction(sw, cad / "robot.SLDASM")
    _save(cad, "robot.SLDASM", "robot.SLDASM v2")
    _save(cad, "arm.SLDPRT", "arm.SLDPRT v2")
    second = _one_extraction(sw, cad / "robot.SLDASM")
    assert _top(first) == "robot.SLDASM v1"
    assert _top(second) == "robot.SLDASM v2"
    assert second.read["arm.SLDPRT"] == "arm.SLDPRT v2"
    assert sw._tempdirs == [] and sw._sibling_dirs == {}
    assert not os.path.exists(os.path.dirname(second.GetPathName()))


def test_a_changed_part_only(cad):
    sw = _session()
    _one_extraction(sw, cad / "robot.SLDASM")
    _save(cad, "base.SLDPRT", "base.SLDPRT v2")
    second = _one_extraction(sw, cad / "robot.SLDASM")
    assert second.read["base.SLDPRT"] == "base.SLDPRT v2"
    assert _top(second) == "robot.SLDASM v1"


def test_a_sibling_added_later_is_copied(cad):
    sw = _session()
    _one_extraction(sw, cad / "robot.SLDASM")
    _save(cad, "plate.SLDPRT", "plate.SLDPRT v1")
    second = _one_extraction(sw, cad / "robot.SLDASM")
    assert second.read["plate.SLDPRT"] == "plate.SLDPRT v1"


def test_one_extraction_copies_the_folder_once(cad, monkeypatch):
    sw = _session()
    copied = []
    real = swcom.shutil.copy2
    monkeypatch.setattr(swcom.shutil, "copy2",
                        lambda s, d: (copied.append(os.path.basename(s)),
                                      real(s, d))[1])
    with sw.api_batch():
        top = sw.open_copy(str(cad / "robot.SLDASM"))
        sub = sw.open_copy(str(cad / "plate.SLDASM"))
        assert os.path.dirname(top.GetPathName()) \
            == os.path.dirname(sub.GetPathName())
        # the sub-assembly's copy sees the same set as the top's
        assert sub.read["arm.SLDPRT"] == top.read["arm.SLDPRT"]
    assert sorted(copied) == ["arm.SLDPRT", "base.SLDPRT", "plate.SLDASM",
                              "robot.SLDASM"]


def test_a_failed_extraction_then_another(cad):
    sw = _session()
    with pytest.raises(RuntimeError, match="half way"):
        _one_extraction(sw, cad / "robot.SLDASM", fail=True)
    assert sw.app.open == []                   # its copy was closed
    assert sw._tempdirs == []
    _save(cad, "robot.SLDASM", "robot.SLDASM v2")
    second = _one_extraction(sw, cad / "robot.SLDASM")
    assert _top(second) == "robot.SLDASM v2"


def test_a_document_a_copy_pulled_in_is_closed(cad):
    sw = _session()
    with sw.api_batch():
        top = sw.open_copy(str(cad / "robot.SLDASM"))
        # SolidWorks loads the sub-assembly beside the copy by itself
        sw.app.OpenDoc6(os.path.join(os.path.dirname(top.GetPathName()),
                                     "plate.SLDASM"))
    assert sw.app.open == []


def test_nothing_of_the_ended_extraction_is_remembered(cad):
    # neither which file was a copy of which, nor who used a document
    sw = _session()
    with sw.api_batch():
        sw.open_copy(str(cad / "robot.SLDASM"))    # used twice, never given
        sw.open_copy(str(cad / "robot.SLDASM"))    # back: the job was stopped
    assert sw.app.open == []
    assert sw._uses == {} and sw._copies == {} and sw._reused_titles == set()


def test_a_locked_folder_is_left_and_not_used_again(cad, monkeypatch):
    sw = _session()
    real = swcom.shutil.rmtree

    def locked(path, *a, **k):
        raise PermissionError(32, "in use", path)

    with sw.api_batch():
        first = sw.open_copy(str(cad / "robot.SLDASM"))
        monkeypatch.setattr(swcom.shutil, "rmtree", locked)
    kept = os.path.dirname(first.GetPathName())
    assert sw._tempdirs == [kept] and sw._sibling_dirs == {}
    monkeypatch.setattr(swcom.shutil, "rmtree", real)
    with sw.api_batch():
        second = sw.open_copy(str(cad / "robot.SLDASM"))
        assert os.path.dirname(second.GetPathName()) != kept
    assert not os.path.exists(kept)


def test_the_users_open_document_is_used_and_not_closed(cad):
    sw = _session()
    sw._attached = True
    users = sw.app.OpenDoc6(str(cad / "robot.SLDASM"))
    for _ in range(2):
        assert _one_extraction(sw, cad / "robot.SLDASM") is users
    assert sw.app.open == [users]


def test_the_editor_reads_the_saved_files_on_its_second_extraction(
        cad, tmp_path, monkeypatch):
    from sw2robot.editor.server import solidworks

    made = []

    def fake_solidworks(attach=False, visible=False):
        made.append(_session())
        return made[-1]

    monkeypatch.setattr(swcom, "SolidWorks", fake_solidworks)
    monkeypatch.setattr(solidworks, "_sw", {"sess": None})
    monkeypatch.setattr(solidworks, "_sldworks_pids", set)
    read = []

    def fake_extract_into(sw, path, *args, **kwargs):
        doc = sw.open_copy(path)
        read.append(doc)
        sw.close_doc(doc)

    monkeypatch.setattr(export, "_extract_into", fake_extract_into)
    out = tmp_path / "out"
    for text in ("arm.SLDPRT v1", "arm.SLDPRT v2"):
        _save(cad, "arm.SLDPRT", text)
        sw = solidworks._acquire_sw(lambda msg: None)
        export.extract(str(cad / "robot.SLDASM"), out_dir=str(out), sw=sw)
    assert len(made) == 1                      # one warm session for both
    assert [d.read["arm.SLDPRT"] for d in read] \
        == ["arm.SLDPRT v1", "arm.SLDPRT v2"]
