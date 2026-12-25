"""A component SolidWorks returns as suppressed because its file is missing
or broken is told, not dropped in silence; one suppressed on purpose is not.

SolidWorks gives all of them as ``GetSuppression == 0``.  What tells them
apart is the error value of ``OpenDoc6`` for the top assembly (2 when a
file was not found), whether the file is found where SolidWorks looks, and
the head of a file that is found.  Driven with fake COM objects -- no
SolidWorks.
"""
import os

import pytest

from sw2robot.exporter import dropped, read_failures, swcom
from sw2robot.exporter.swcom import SolidWorks

#: the head of a sound file (a compound-file container, then content)
SOUND = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x01" * 1024


class _Comp:
    def __init__(self, name, path, suppression=2):
        self.Name2 = name
        self._path = path
        self._suppression = suppression

    def GetPathName(self):
        return self._path

    def GetSuppression(self):
        return self._suppression


class _Doc:
    def __init__(self, path, comps=()):
        self._path = path
        self.comps = list(comps)

    def GetPathName(self):
        return self._path

    def GetTitle(self):
        return os.path.basename(self._path)

    def GetComponents(self, _top_only):
        return list(self.comps)


@pytest.fixture(autouse=True)
def _fake_com(monkeypatch):
    monkeypatch.setattr(dropped, "as_iface", lambda obj, _name: obj)


@pytest.fixture
def folder(tmp_path):
    for name in ("top.SLDASM", "base.SLDPRT", "arm.SLDPRT"):
        (tmp_path / name).write_bytes(SOUND)
    return tmp_path


def _told(doc, open_error, folders):
    with read_failures.collecting(tell=lambda _line: None) as seen:
        dropped.report_dropped(doc, open_error, folders)
    return {kind: list(items) for kind, items in seen.items()}


def _top(folder, *extra):
    return _Doc(str(folder / "top.SLDASM"), [
        _Comp("base-1", str(folder / "base.SLDPRT")),
        _Comp("arm-1", str(folder / "arm.SLDPRT")), *extra])


def test_nothing_is_told_when_all_is_sound(folder):
    assert _told(_top(folder), 0, [str(folder)]) == {}


def test_suppressed_on_purpose_with_its_file_is_not_told(folder):
    (folder / "plate.SLDPRT").write_bytes(SOUND)
    doc = _top(folder, _Comp("plate-1", str(folder / "plate.SLDPRT"), 0))
    assert _told(doc, 0, [str(folder)]) == {}


def test_suppressed_on_purpose_with_its_file_gone_is_not_told(folder):
    doc = _top(folder, _Comp("plate-1", str(folder / "plate.SLDPRT"), 0))
    assert _told(doc, 0, [str(folder)]) == {}


@pytest.mark.parametrize("name", ["plate-1", "arm2-1/plate-1", "hand-1"])
def test_a_missing_file_is_told_by_its_saved_name(folder, name):
    # a part at the top, a part inside a child, a child assembly
    saved = str(folder / ("hand.SLDASM" if name == "hand-1"
                          else "plate.SLDPRT"))
    doc = _top(folder, _Comp(name, saved, 0))
    told = _told(doc, dropped.FILE_NOT_FOUND, [str(folder)])
    assert list(told) == [read_failures.MISSING_FILE]
    [(part, why)] = told[read_failures.MISSING_FILE]
    assert part == os.path.basename(saved)
    assert why == f"{name}: its file was not found: {part}"
    assert str(folder) not in why       # no path of the machine


def test_a_broken_file_is_told(folder):
    (folder / "plate.SLDPRT").write_bytes(b"\0" * 2048)
    doc = _top(folder, _Comp("plate-1", str(folder / "plate.SLDPRT"), 0))
    told = _told(doc, 0, [str(folder)])
    assert list(told) == [read_failures.BROKEN_FILE]
    [(part, why)] = told[read_failures.BROKEN_FILE]
    assert part == "plate.SLDPRT"
    assert "zero bytes" in why


@pytest.mark.parametrize("content", [b"", SOUND[:100]])
def test_an_empty_or_cut_off_file_is_broken(folder, content):
    (folder / "plate.SLDPRT").write_bytes(content)
    doc = _top(folder, _Comp("plate-1", str(folder / "plate.SLDPRT"), 0))
    assert list(_told(doc, 0, [str(folder)])) == [read_failures.BROKEN_FILE]


def test_a_moved_folder_looks_beside_the_assembly(folder):
    # saved with the OLD path; the file lies beside the assembly
    (folder / "plate.SLDPRT").write_bytes(SOUND)
    old = r"Z:\old_place\plate.SLDPRT"
    doc = _top(folder, _Comp("plate-1", old, 0))
    assert _told(doc, 2, [str(folder)]) == {}
    (folder / "plate.SLDPRT").write_bytes(b"")
    told = _told(doc, 2, [str(folder)])
    assert list(told) == [read_failures.BROKEN_FILE]


def test_a_search_folder_is_looked_in_too(folder, tmp_path_factory):
    lib = tmp_path_factory.mktemp("lib")
    (lib / "plate.SLDPRT").write_bytes(SOUND)
    doc = _top(folder, _Comp("plate-1", r"Z:\old\plate.SLDPRT", 0))
    assert _told(doc, 2, [str(folder), str(lib)]) == {}


def test_one_suppressed_and_one_missing_names_both(folder):
    doc = _top(folder, _Comp("plate-1", str(folder / "plate.SLDPRT"), 0),
               _Comp("pin-1", str(folder / "pin.SLDPRT"), 0))
    told = _told(doc, 2, [str(folder)])
    assert list(told) == [read_failures.MISSING_FILE]
    items = told[read_failures.MISSING_FILE]
    assert [p for p, _ in items] == ["plate.SLDPRT", "pin.SLDPRT"]
    for _part, why in items:
        assert "at least one of them is missing" in why
        assert "plate.SLDPRT" in why and "pin.SLDPRT" in why


def test_an_attached_document_tells_only_what_its_files_show(folder):
    (folder / "pin.SLDPRT").write_bytes(b"")
    doc = _top(folder, _Comp("plate-1", str(folder / "plate.SLDPRT"), 0),
               _Comp("pin-1", str(folder / "pin.SLDPRT"), 0))
    told = _told(doc, None, [str(folder)])
    assert list(told) == [read_failures.BROKEN_FILE]
    assert [p for p, _ in told[read_failures.BROKEN_FILE]] == ["pin.SLDPRT"]


def test_the_summary_says_what_to_do(folder):
    doc = _top(folder, _Comp("plate-1", str(folder / "plate.SLDPRT"), 0))
    lines = []
    with read_failures.collecting(tell=lines.append):
        dropped.report_dropped(doc, 2, [str(folder)])
    text = "\n".join(lines)
    assert "its file was not found: plate.SLDPRT" in text
    assert "put it back beside the assembly or suppress it on purpose" in text
    states = read_failures.as_states({read_failures.MISSING_FILE: [
        ("plate.SLDPRT", "plate-1: its file was not found: plate.SLDPRT")]})
    assert states[0].kind == "missing_file"


# ---------------------------------------------------------------- open_copy

class _App:
    def __init__(self, ecode):
        self.ecode = ecode
        self.docs = []

    def GetDocuments(self):
        return list(self.docs)

    def open(self, path):
        doc = _Doc(path)
        self.docs.append(doc)
        return doc, self.ecode, 0


def _session(monkeypatch, app, attached=False):
    monkeypatch.setattr(swcom, "as_iface", lambda obj, _name: obj)
    monkeypatch.setattr(swcom, "open_doc6",
                        lambda app, path, *_a: app.open(path))
    monkeypatch.setattr(swcom, "resolve_lightweight_components",
                        lambda *_a, **_k: 0)
    monkeypatch.setattr(swcom, "ensure_alive", lambda *_a: None)
    sw = SolidWorks.__new__(SolidWorks)      # skip __init__ (needs live COM)
    sw.app = app
    sw._attached = attached
    sw._shared = False
    sw._tempdirs = []
    sw._sibling_dirs = {}
    sw._reused_titles = set()
    monkeypatch.setattr(sw, "_register_search_folders", lambda p: None)
    monkeypatch.setattr(sw, "_restore_search_folders", lambda: None)
    monkeypatch.setattr(sw, "_namesake_conflicts", lambda p: [])
    return sw


class _Asm(_Doc):
    def ResolveAllLightWeightComponents(self, _warn):
        return True


def test_open_copy_keeps_the_error_of_opendoc6(folder, monkeypatch):
    app = _App(2)
    app.open = lambda path: (app.docs.append(_Asm(path)) or app.docs[-1],
                             app.ecode, 0)
    sw = _session(monkeypatch, app)
    top = str(folder / "top.SLDASM")
    sw.open_copy(top)
    assert sw.open_error(top) == 2
    assert sw.search_folders(top)[0] == str(folder)
    sw.shutdown()


def test_a_reused_document_has_no_error_value(folder, monkeypatch):
    app = _App(2)
    sw = _session(monkeypatch, app, attached=True)
    top = str(folder / "top.SLDASM")
    held = _Asm(top)
    monkeypatch.setattr(sw, "_find_open_doc", lambda p: held)
    monkeypatch.setattr(sw, "_hold", lambda d, opened: None)
    assert sw.open_copy(top) is held
    assert sw.open_error(top) is None


# ------------------------------------------------------- one record per file

def test_one_missing_file_used_twice_is_one_certain_record(folder):
    # a sub-assembly used twice, the one part file inside it missing
    saved = str(folder / "plate.SLDPRT")
    doc = _top(folder, _Comp("hand-1/plate-1", saved, 0),
               _Comp("hand-2/plate-1", saved, 0))
    told = _told(doc, 2, [str(folder)])
    [(part, why)] = told[read_failures.MISSING_FILE]
    assert part == "plate.SLDPRT"
    assert why == ("2 instances (hand-1/plate-1, hand-2/plate-1): its file "
                   "was not found: plate.SLDPRT")
    assert "at least one" not in why


def test_two_different_missing_files_say_at_least_one(folder):
    doc = _top(folder, _Comp("hand-1/plate-1", str(folder / "plate.SLDPRT"), 0),
               _Comp("hand-2/plate-1", str(folder / "plate.SLDPRT"), 0),
               _Comp("pin-1", str(folder / "pin.SLDPRT"), 0))
    items = _told(doc, 2, [str(folder)])[read_failures.MISSING_FILE]
    assert [p for p, _ in items] == ["plate.SLDPRT", "pin.SLDPRT"]
    for _part, why in items:
        assert "none of these 2 files" in why
        assert "at least one of them is missing" in why


def test_the_same_file_by_case_and_slashes_counts_once(folder):
    doc = _top(folder,
               _Comp("plate-1", r"Z:\Old\Parts\plate.SLDPRT", 0),
               _Comp("plate-2", "z:/old/parts/PLATE.sldprt", 0),
               _Comp("plate-3", r"Z:\OLD\parts/Plate.SldPrt", 0))
    [(part, why)] = _told(doc, 2, [str(folder)])[read_failures.MISSING_FILE]
    assert part == "plate.SLDPRT"
    assert why.startswith("3 instances (plate-1, plate-2, plate-3): ")
    assert "at least one" not in why


def test_many_instances_are_counted_and_a_few_named(folder):
    saved = str(folder / "plate.SLDPRT")
    doc = _top(folder, *(_Comp(f"plate-{i}", saved, 0) for i in range(1, 9)))
    [(_part, why)] = _told(doc, 2, [str(folder)])[read_failures.MISSING_FILE]
    assert why.startswith("8 instances (plate-1, plate-2, plate-3, plate-4, "
                          "plate-5 and 3 more): ")


def test_a_broken_file_used_twice_is_one_record_read_once(folder, monkeypatch):
    (folder / "plate.SLDPRT").write_bytes(b"not a part" * 100)
    reads = []
    real = dropped.head_problem
    monkeypatch.setattr(dropped, "head_problem",
                        lambda p: reads.append(p) or real(p))
    # saved in a folder since moved: found beside the assembly
    doc = _top(folder, _Comp("hand-1/plate-1", r"Z:\moved\plate.SLDPRT", 0),
               _Comp("hand-2/plate-1", "z:/MOVED/plate.SLDPRT", 0))
    told = _told(doc, 0, [str(folder)])
    [(part, why)] = told[read_failures.BROKEN_FILE]
    assert part == "plate.SLDPRT"
    assert why.startswith("2 instances (hand-1/plate-1, hand-2/plate-1): ")
    assert len(reads) == 1


# ------------------------------------------------------------ the file head

_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_AT_4 = b"\x00\x00\x00\x04"
_IN_HEAD = b"\x14\x00\x06\x00\x08\x00"


def _later(body=b"\x07" * 2048):
    # the later container: 00 00 00 04 at offset 4, the second mark at 12
    return b"\x01\x02\x03\x04" + _AT_4 + b"\x05" * 4 + _IN_HEAD + body


@pytest.mark.parametrize("content, says", [
    (b"not a part" * 100, "not a SolidWorks file"),
    (_later()[:100], "cut off"),
    (_MAGIC + b"\x01" * 300, "cut off"),
    (b"", "empty"),
    (b"\0" * 4096, "zero bytes"),
])
def test_a_head_that_shows_a_broken_file_is_told(tmp_path, content, says):
    p = tmp_path / "plate.SLDPRT"
    p.write_bytes(content)
    assert says in dropped.head_problem(str(p))


@pytest.mark.parametrize("content", [
    _later(),                                              # both later marks
    _MAGIC + b"\x01" * 1024,                               # compound file
    b"\x01" * 4 + _AT_4 + b"\x02" * 1024,                  # 00 00 00 04 alone
    b"\x01" * 200 + _IN_HEAD + b"\x02" * 1024,             # second mark alone
    # a sound head, the rest cut or zeroed: the known limit, not told
    _later(b"\x07" * 1000),
    _later(b"\x07" * 4000) + b"\0" * 8192,
])
def test_a_head_with_a_mark_of_a_solidworks_file_is_not_told(tmp_path, content):
    p = tmp_path / "plate.SLDPRT"
    p.write_bytes(content)
    assert dropped.head_problem(str(p)) is None
