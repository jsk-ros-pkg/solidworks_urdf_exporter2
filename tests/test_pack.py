"""sw2robot-pack: copy an assembly and its references into one flat folder.

The COM side runs only on Windows with SolidWorks, so a fake application
stands in: it reports each document's stored references, and its
CopyDocument writes the copy and records the old -> new map, which is all
that pack relies on.
"""
import json
import os

import pytest

from sw2robot.exporter import pack as P
from sw2robot.exporter.swcom import PACK_MARKER, has_pack_marker


def _documents(folder):
    """The files pack copied into ``folder``: all but its marker."""
    return sorted(n for n in os.listdir(folder) if n != PACK_MARKER)


def drive_folder(tmp_path, windows_path):
    """A stand-in under ``tmp_path`` for a folder on a Windows drive.

    Off Windows the backslashes stay inside one folder name, which ntpath
    still reads as ``G:\\Shared drives\\...``.  On Windows ``tmp_path /
    "G:\\..."`` would be the real drive ``G:``, so the drive becomes a
    plain folder ``G_`` and the rest real subfolders: the ``\\Shared
    drives\\`` and ``\\共有ドライブ\\`` parts that pack swaps are the same.
    """
    if os.name == "nt":
        return tmp_path / windows_path.replace(":", "_", 1)
    return tmp_path / windows_path


def test_drive_folder_names_swap_both_ways():
    ja = "G:\\共有ドライブ\\Designs\\leg.SLDPRT"
    en = "G:\\Shared drives\\Designs\\leg.SLDPRT"
    assert P.path_variants(ja) == [ja, en]
    assert P.path_variants(en) == [en, ja]


def test_an_alias_is_tried_after_the_stored_path():
    got = P.path_variants("D:\\old\\a.SLDPRT", [("D:\\old\\", "E:\\new\\")])
    assert got == ["D:\\old\\a.SLDPRT", "E:\\new\\a.SLDPRT"]


def test_plan_maps_every_stored_form_to_the_copy():
    refs = ["G:\\共有ドライブ\\r\\leg.SLDPRT", "G:\\Shared drives\\r\\sub.SLDASM"]
    here = {"G:\\Shared drives\\r\\leg.SLDPRT", "G:\\Shared drives\\r\\sub.SLDASM",
            "G:\\Shared drives\\r\\top.SLDASM"}
    p = P.plan("G:\\Shared drives\\r\\top.SLDASM", refs, "C:\\out",
               exists=here.__contains__)
    assert p["missing"] == [] and p["clashes"] == {}
    assert dict(zip(p["old"], p["new"])) == {
        "G:\\共有ドライブ\\r\\leg.SLDPRT": "C:\\out\\leg.SLDPRT",
        "G:\\Shared drives\\r\\leg.SLDPRT": "C:\\out\\leg.SLDPRT",
        "G:\\Shared drives\\r\\sub.SLDASM": "C:\\out\\sub.SLDASM",
        "G:\\共有ドライブ\\r\\sub.SLDASM": "C:\\out\\sub.SLDASM",
    }
    # the part is read from where it is now; the top comes last
    assert p["copies"][0][0] == "G:\\Shared drives\\r\\leg.SLDPRT"
    assert p["copies"][-1] == ("G:\\Shared drives\\r\\top.SLDASM",
                               "C:\\out\\top.SLDASM",
                               "G:\\Shared drives\\r\\top.SLDASM")


def test_plan_reports_a_reference_found_nowhere():
    p = P.plan("C:\\r\\top.SLDASM", ["C:\\gone\\leg.SLDPRT"], "C:\\out",
               exists=lambda path: path == "C:\\r\\top.SLDASM")
    assert p["missing"] == ["C:\\gone\\leg.SLDPRT"]


def test_one_name_for_two_different_files_is_a_clash():
    refs = ["C:\\a\\plate.SLDPRT", "C:\\b\\plate.SLDPRT"]
    p = P.plan("C:\\top.SLDASM", refs, "C:\\out", exists=lambda path: True,
               same_file=lambda a, b: False)
    assert p["clashes"] == {"plate.sldprt": refs}


def test_one_name_for_two_identical_files_is_one_copy():
    refs = ["C:\\a\\plate.SLDPRT", "C:\\b\\plate.SLDPRT"]
    p = P.plan("C:\\top.SLDASM", refs, "C:\\out", exists=lambda path: True,
               same_file=lambda a, b: True)
    assert p["clashes"] == {}
    assert [c[1] for c in p["copies"]] == ["C:\\out\\plate.SLDPRT",
                                           "C:\\out\\top.SLDASM"]


class FakeSpec:
    """``IDocumentSpecification``: what OpenDoc7 reads."""

    def __init__(self, path):
        self.FileName = path
        self.Silent = False
        self.ReadOnly = False
        self.ViewOnly = False
        self.Error = 0


class FakeComp:
    def __init__(self, path, parent):
        self.path = path
        self.parent = parent

    def GetPathName(self):
        return self.path

    def GetParent(self):
        return self.parent

    def Name2(self):
        return os.path.basename(self.path) + "-1"

    #: swComponentSuppressionState_e: 2 fully resolved, 0 suppressed
    state = None

    def GetSuppression(self):
        if self.state is not None:
            return self.state
        # 2 fully resolved when its file is there, else 0 (not loaded)
        return 2 if os.path.exists(self.path) else 0

    def GetSuppression2(self):
        return self.GetSuppression()

    def GetModelDoc2(self):
        return None if self.GetSuppression() == 0 else object()


class FakeDoc:
    """An open document; its components load as :meth:`FakeApp.locate`
    finds them, every level down.  SolidWorks holds one open document per
    file name, so with ``app.one_per_name`` every component of a name
    loads the first file of that name it opened."""

    def __init__(self, app, path):
        self.app = app
        self.path = path

    def GetPathName(self):
        return self.path

    def GetTitle(self):
        return os.path.basename(self.path)

    def IsOpenedViewOnly(self):
        return False

    def ResolveAllLightWeightComponents(self, warn):
        return True

    def GetEquationMgr(self):
        return None

    def GetComponents(self, top_level_only):
        out = []
        first = {}

        def walk(asm, parent):
            for ref in self.app.kids(asm):
                path = FakeApp.locate(ref, asm)
                if self.app.report_stored and os.path.exists(path):
                    path = ref if not os.path.exists(ref) else path
                name = os.path.basename(path).lower()
                referred = path
                if self.app.one_per_name and os.path.exists(path):
                    path = first.setdefault(name, path)
                # the component names the file it refers to, or the one
                # held in memory
                shown = referred if self.app.report_referred else path
                comp = FakeComp(self.app.report(shown), parent)
                comp.held = path
                # suppression follows the file actually loaded, whatever
                # form the component reports it under
                comp.state = 0 if (self.app.suppress(path)
                                   or not os.path.exists(path)) else 2
                out.append(comp)
                walk(path, comp)

        walk(self.path, None)
        return out


class FakeApp:
    """Stored references per document; CopyDocument rewrites them."""

    def __init__(self, refs, open_docs=(), unlisted=lambda ref: False,
                 one_per_name=True, match="either", report_stored=False,
                 report=lambda path: path, report_referred=False,
                 suppress=lambda path: False):
        self.refs = {k: list(v) for k, v in refs.items()}
        # how CopyDocument finds a child in the map: by its stored path,
        # by the path it opened it from, or either
        self.match = match
        # components report the stored path rather than the found one
        self.report_stored = report_stored
        # the form a component reports a loaded file under
        self.report = report
        # components name the file they refer to, not the one held open
        self.report_referred = report_referred
        # components suppressed in the source: they load nothing
        self.suppress = suppress
        self.one_per_name = one_per_name
        self.open_docs = list(open_docs)
        self.copied = []
        # references the dependency listing leaves out (a drive that does
        # not exist); the open document's components still show them
        self.unlisted = unlisted
        self.opened = []

    def GetDocuments(self):
        return self.open_docs

    def GetOpenDocSpec(self, path):
        return FakeSpec(path)

    replace_works = True

    def ReplaceReferencedDocument(self, referencing, old, new):
        """Rewrite one stored reference of the closed ``referencing``."""
        if not self.replace_works:
            return False
        self.refs[referencing] = [new if r == old else r
                                  for r in self.kids(referencing)]
        return True

    search_folders = "C:\\projects"

    def GetSearchFolders(self, kind):
        return self.search_folders

    def SetSearchFolders(self, kind, value):
        self.search_folders = value
        return True

    def OpenDoc7(self, spec):
        doc = FakeDoc(self, spec.FileName)
        self.opened.append((spec.FileName, spec.ReadOnly))
        self.open_docs.append(doc)
        # opening a part-carrying assembly brings its parts in too, one
        # document per file name
        names = set()
        for c in doc.GetComponents(False):
            if c.GetSuppression() == 0:
                continue        # a suppressed component loads nothing
            name = os.path.basename(c.held).lower()
            if not self.one_per_name:
                name = c.held
            if name not in names:
                names.add(name)
                self.open_docs.append(FakeDoc(self, c.held))
        return doc

    def GetOpenDocumentByName(self, name):
        for d in self.open_docs:
            if d.GetTitle().lower() == name.lower():
                return d
        return None

    def CloseDoc(self, title):
        self.open_docs = [d for d in self.open_docs
                          if d.GetTitle() != title]

    def CloseAllDocuments(self, include_unsaved):
        self.open_docs = []
        return True

    @staticmethod
    def locate(ref, parent):
        """Where SolidWorks loads ``ref`` from: its stored path, else
        beside ``parent``, else nowhere (the stored path is reported)."""
        if os.path.exists(ref):
            return ref
        cand = os.path.join(os.path.dirname(parent),
                            os.path.basename(ref.replace("\\", "/")))
        return cand if os.path.exists(cand) else ref

    def GetDocumentDependencies2(self, doc, traverse, search, readonly):
        """As SolidWorks lists them: one level, or the whole tree depth
        first keeping only the first file of each NAME.  With the search
        off, one level lists every reference as stored."""
        if not traverse:
            out = []
            for ref in self.kids(doc):
                if not search or not self.unlisted(ref):
                    out += [os.path.basename(ref), ref]
            return out
        out = []
        names = set()

        def walk(parent):
            for ref in self.kids(parent):
                name = os.path.basename(ref).lower()
                if name in names or self.unlisted(ref):
                    continue
                names.add(name)
                out.extend([os.path.basename(ref), ref])
                walk(ref)

        walk(doc)
        return out

    def kids(self, doc):
        """``doc``'s stored references.  They live in the file, so a file
        copied byte for byte carries its source's (file contents are
        unique in these tests)."""
        if doc in self.refs:
            return self.refs[doc]
        try:
            with open(doc, "rb") as f:
                data = f.read()
        except OSError:
            return ()
        for path, kids in list(self.refs.items()):
            try:
                with open(path, "rb") as f:
                    if f.read() == data:
                        return kids
            except OSError:
                continue
        return ()

    def CopyDocument(self, src, dst, old, new, option, rewrite=True):
        """Copy ``src`` and every child the map names, as SolidWorks does:
        one call on the top writes the whole tree.  A child is read from
        its stored path or, failing that, beside its parent; ``match``
        says whether the map names it by its stored path, by the path it
        was read from, or either."""
        mapping = dict(zip(old, new))
        locate = self.locate

        def key(ref, parent):
            if self.match != "found" and ref in mapping:
                return ref
            at = locate(ref, parent)
            if self.match != "stored" and at in mapping:
                return at
            return None
        todo = [(src, dst)]
        done = set()
        while todo:
            a, b = todo.pop(0)
            # one document per name: a second file mapped to the same
            # target is the one already open, not written again
            if a in done or b in done:
                continue
            done.update((a, b))
            with open(a, "rb") as f, open(b, "wb") as g:
                g.write(f.read())
            kids = list(self.kids(a))
            keys = [key(r, a) for r in kids]
            self.refs[b] = [mapping[k] if rewrite and k else r
                            for r, k in zip(kids, keys)]
            todo += [(locate(r, a), mapping[k]) for r, k in zip(kids, keys)
                     if k]
        self.copied.append(os.path.basename(src))
        return 0


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "_bstr_array", list)
    src = tmp_path / "src"
    (src / "parts").mkdir(parents=True)
    files = {"top": src / "top.SLDASM", "sub": src / "sub.SLDASM",
             "leg": src / "parts" / "leg.SLDPRT",
             "foot": src / "parts" / "foot.SLDPRT"}
    for f in files.values():
        f.write_text(f.name)
    paths = {k: str(v) for k, v in files.items()}
    refs = {paths["top"]: [paths["sub"], paths["leg"]],
            paths["sub"]: [paths["foot"]]}
    return tmp_path, paths, refs


def test_pack_writes_a_folder_that_refers_only_to_itself(project):
    tmp_path, paths, refs = project
    app = FakeApp(refs)
    out = tmp_path / "out"
    report = P.pack(app, paths["top"], str(out), check=False,
                    progress=lambda line: None)
    assert _documents(out) == ["foot.SLDPRT", "leg.SLDPRT",
                                       "sub.SLDASM", "top.SLDASM"]
    assert report["references"] == 3
    # each assembly went through CopyDocument, the top one last
    # one CopyDocument call, on the top document
    assert app.copied == ["top.SLDASM"]
    # and the sources are untouched
    assert open(paths["leg"]).read() == "leg.SLDPRT"


def test_pack_writes_its_marker_last(project):
    tmp_path, paths, refs = project
    out = tmp_path / "out"
    report = P.pack(FakeApp(refs), paths["top"], str(out), check=False,
                    progress=lambda line: None)
    assert report["marker"] == str(out / PACK_MARKER)
    assert has_pack_marker(str(out))
    assert sorted(os.listdir(out)) == sorted(
        [PACK_MARKER, *_documents(out)])
    with open(report["marker"], encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["tool"] == "sw2robot-pack"
    assert summary["source"] == paths["top"]
    assert summary["document"] == "top.SLDASM"
    assert summary["files"] == 4
    assert summary["references"] == 3
    assert summary["missing"] == 0
    assert summary["checked"] is False
    assert summary["packed_at"]


def test_a_refused_pack_leaves_no_marker(project, monkeypatch):
    tmp_path, paths, refs = project
    app = FakeApp(refs)
    real = app.CopyDocument

    def forgetful(src, dst, old, new, option):
        return real(src, dst, old, new, option, rewrite=False)

    monkeypatch.setattr(app, "CopyDocument", forgetful)
    out = tmp_path / "out"
    with pytest.raises(P.PackError, match="still references"):
        P.pack(app, paths["top"], str(out), check=False,
               progress=lambda line: None)
    # the files were written, but the copy is not a pack
    assert _documents(out)
    assert not has_pack_marker(str(out))


def test_pack_refuses_a_folder_that_is_not_empty(project):
    tmp_path, paths, refs = project
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    with pytest.raises(P.PackError, match="not empty"):
        P.pack(FakeApp(refs), paths["top"], str(out), check=False)


def test_pack_refuses_while_documents_are_open(project):
    tmp_path, paths, refs = project

    class Doc:
        def GetPathName(self):
            return "C:\\user\\unsaved.SLDPRT"

    with pytest.raises(P.PackError, match="will not close them"):
        P.pack(FakeApp(refs, open_docs=[Doc()]), paths["top"],
               str(tmp_path / "out"), check=False)
    assert not (tmp_path / "out").exists()


def test_pack_refuses_a_missing_reference(project):
    tmp_path, paths, refs = project
    refs[paths["sub"]].append(str(tmp_path / "gone" / "motor.SLDPRT"))
    with pytest.raises(P.PackError, match="not on this PC"):
        P.pack(FakeApp(refs), paths["top"], str(tmp_path / "out"),
               check=False)
    assert not (tmp_path / "out").exists()


def test_pack_refuses_when_a_reference_is_not_rewritten(project, monkeypatch):
    tmp_path, paths, refs = project
    app = FakeApp(refs)
    real = app.CopyDocument

    def forgetful(src, dst, old, new, option):
        # SolidWorks copied the files but kept the stored references
        return real(src, dst, old, new, option, rewrite=False)

    monkeypatch.setattr(app, "CopyDocument", forgetful)
    with pytest.raises(P.PackError, match="still references"):
        P.pack(app, paths["top"], str(tmp_path / "out"), check=False,
               progress=lambda line: None)


def test_allow_missing_copies_the_rest_and_lists_what_is_gone(project):
    tmp_path, paths, refs = project
    gone = str(tmp_path / "gone" / "motor.SLDPRT")
    refs[paths["sub"]].append(gone)
    lines = []
    report = P.pack(FakeApp(refs), paths["top"], str(tmp_path / "out"),
                    check=False, allow_missing=True, progress=lines.append)
    assert report["missing"] == [gone]
    assert "motor.SLDPRT" not in _documents(tmp_path / "out")
    assert any("missing (left as stored)" in line for line in lines)


def _search_finds(app, monkeypatch, gone, elsewhere):
    """After the copy, the search-on listing reports ``gone`` where
    SolidWorks finds a file of its name: in a folder it opened the source
    from, as it does for every folder used in the session."""
    real = app.GetDocumentDependencies2

    def listing(doc, traverse, search, readonly):
        flat = list(real(doc, traverse, search, readonly))
        if search and app.copied:
            flat = [elsewhere if f == gone else f for f in flat]
        return flat

    monkeypatch.setattr(app, "GetDocumentDependencies2", listing)


def test_a_missing_reference_found_by_name_elsewhere_stays_missing(
        project, monkeypatch):
    tmp_path, paths, refs = project
    gone = str(tmp_path / "gone" / "motor.SLDPRT")
    refs[paths["sub"]].append(gone)
    (tmp_path / "other").mkdir()
    elsewhere = str(tmp_path / "other" / "motor.SLDPRT")
    open(elsewhere, "w").write("motor")
    app = FakeApp(refs)
    _search_finds(app, monkeypatch, gone, elsewhere)
    lines = []
    out = tmp_path / "out"
    report = P.pack(app, paths["top"], str(out), check=False,
                    allow_missing=True, progress=lines.append)
    assert report["missing"] == [gone]
    # the copy stores the missing path, as the source does
    assert gone in app.refs[str(out / "sub.SLDASM")]
    assert "motor.SLDPRT" not in _documents(out)
    assert any("1 file(s) the copy's listing names outside the folder"
               in line for line in lines)


def test_a_file_below_a_found_missing_reference_is_not_fetched(
        project, monkeypatch):
    """The listing goes on below a missing sub-assembly found by name
    elsewhere and names its part, which no copied document names: it is
    neither fetched nor refused."""
    tmp_path, paths, refs = project
    gone = str(tmp_path / "gone" / "motor.SLDASM")
    refs[paths["sub"]].append(gone)
    (tmp_path / "other").mkdir()
    elsewhere = str(tmp_path / "other" / "motor.SLDASM")
    below = str(tmp_path / "other" / "rotor.SLDPRT")
    for f in (elsewhere, below):
        open(f, "w").write(os.path.basename(f))
    app = FakeApp(refs)
    _search_finds(app, monkeypatch, gone, elsewhere)
    found = app.GetDocumentDependencies2

    def and_below(doc, traverse, search, readonly):
        flat = list(found(doc, traverse, search, readonly))
        if elsewhere in flat and traverse:
            flat += ["rotor", below]
        return flat

    monkeypatch.setattr(app, "GetDocumentDependencies2", and_below)
    lines = []
    out = tmp_path / "out"
    report = P.pack(app, paths["top"], str(out), check=False,
                    allow_missing=True, progress=lines.append)
    assert report["missing"] == [gone]
    assert report["fetched"] == []
    assert "rotor.SLDPRT" not in _documents(out)
    assert any("2 file(s) the copy's listing names outside the folder"
               in line for line in lines)


def test_a_namesake_of_a_copied_file_below_a_found_reference_passes(
        project, monkeypatch):
    """Below the found sub-assembly the listing names another file of a
    copied part's name; the copy loads that name from its folder."""
    tmp_path, paths, refs = project
    gone = str(tmp_path / "gone" / "motor.SLDASM")
    refs[paths["sub"]].append(gone)
    (tmp_path / "other").mkdir()
    elsewhere = str(tmp_path / "other" / "motor.SLDASM")
    below = str(tmp_path / "other" / "foot.SLDPRT")
    for f in (elsewhere, below):
        open(f, "w").write(os.path.basename(f))
    app = FakeApp(refs)
    _search_finds(app, monkeypatch, gone, elsewhere)
    found = app.GetDocumentDependencies2

    def and_below(doc, traverse, search, readonly):
        flat = list(found(doc, traverse, search, readonly))
        if elsewhere in flat and traverse:
            flat += ["foot", below]
        return flat

    monkeypatch.setattr(app, "GetDocumentDependencies2", and_below)
    lines = []
    out = tmp_path / "out"
    report = P.pack(app, paths["top"], str(out), check=False,
                    allow_missing=True, progress=lines.append)
    assert report["fetched"] == []
    assert open(out / "foot.SLDPRT").read() == "foot.SLDPRT"
    assert any("2 file(s) the copy's listing names outside the folder"
               in line for line in lines)


def test_a_found_file_the_copy_stores_is_still_refused(project, monkeypatch):
    """Found by name is excused only for a missing reference: a copied
    document that stores the outside file itself is refused."""
    tmp_path, paths, refs = project
    gone = str(tmp_path / "gone" / "motor.SLDPRT")
    refs[paths["sub"]].append(gone)
    (tmp_path / "other").mkdir()
    elsewhere = str(tmp_path / "other" / "motor.SLDPRT")
    open(elsewhere, "w").write("motor")
    app = FakeApp(refs)
    _search_finds(app, monkeypatch, gone, elsewhere)
    real = app.CopyDocument

    def stores_the_outside_file(src, dst, old, new, option):
        code = real(src, dst, old, new, option)
        sub = os.path.join(os.path.dirname(dst), "sub.SLDASM")
        app.refs[sub] = [elsewhere if r == gone else r
                         for r in app.refs[sub]]
        return code

    monkeypatch.setattr(app, "CopyDocument", stores_the_outside_file)
    with pytest.raises(P.PackError, match="still references 1 file"):
        P.pack(app, paths["top"], str(tmp_path / "out"), check=False,
               allow_missing=True, progress=lambda line: None)


def test_a_failed_copy_is_refused(project, monkeypatch):
    tmp_path, paths, refs = project
    app = FakeApp(refs)
    monkeypatch.setattr(app, "CopyDocument", lambda *a: 2)
    with pytest.raises(P.PackError, match="CopyDocument returned 2"):
        P.pack(app, paths["top"], str(tmp_path / "out"), check=False,
               progress=lambda line: None)


class UnnamedDoc:
    """A hidden document with no path and no title, as SolidWorks leaves
    one behind after closing a source whose part is suppressed under a
    path that does not exist."""

    def GetPathName(self):
        return ""

    def GetTitle(self):
        return ""


def _leaves_an_unnamed_document(app, monkeypatch):
    """Opening the source leaves an unnamed document that closing it and
    ``CloseAllDocuments`` do not close; CopyDocument fails while any
    document is open."""
    real_open, real_copy = app.OpenDoc7, app.CopyDocument

    def open_doc(spec):
        doc = real_open(spec)
        app.open_docs.append(UnnamedDoc())
        return doc

    def copy(src, dst, old, new, option):
        if app.open_docs:
            return 2
        return real_copy(src, dst, old, new, option)

    monkeypatch.setattr(app, "OpenDoc7", open_doc)
    monkeypatch.setattr(app, "CopyDocument", copy)


def test_an_unnamed_document_left_by_the_source_is_closed(project,
                                                          monkeypatch):
    tmp_path, paths, refs = project
    monkeypatch.setattr(P, "resolve_lightweight_components", lambda doc: 0)
    app = FakeApp(refs)
    _leaves_an_unnamed_document(app, monkeypatch)
    out = tmp_path / "out"
    report = P.pack(app, paths["top"], str(out), progress=lambda line: None)
    assert _documents(out) == ["foot.SLDPRT", "leg.SLDPRT",
                                       "sub.SLDASM", "top.SLDASM"]
    assert report["unresolved"] == []
    # the open check's own unnamed leftover is closed too
    assert app.open_docs == []


def test_an_unnamed_document_open_before_is_refused(project):
    tmp_path, paths, refs = project
    with pytest.raises(P.PackError, match=r"\(unnamed document\)"):
        P.pack(FakeApp(refs, open_docs=[UnnamedDoc()]), paths["top"],
               str(tmp_path / "out"), check=False)
    assert not (tmp_path / "out").exists()


def test_a_component_kept_inside_its_parent_needs_no_copy():
    stored = ("C:\\Users\\someone\\AppData\\Local\\Temp\\swx8964\\IC~~\\"
              "camera.stp.SLDASM")
    virtual = ("C:\\Users\\someone\\AppData\\Local\\Temp\\swx8296\\VC~~\\"
               "base\\HDMI^base.SLDPRT")
    p = P.plan("C:\\r\\top.SLDASM", [stored, virtual, "C:\\r\\leg.SLDPRT"],
               "C:\\out", exists=lambda path: "Temp" not in path)
    assert p["embedded"] == [stored, virtual]
    assert p["missing"] == []
    assert [c[1] for c in p["copies"]] == ["C:\\out\\leg.SLDPRT",
                                           "C:\\out\\top.SLDASM"]
    assert not P.is_embedded("C:\\work\\swx\\IC~~.SLDPRT")


def test_a_file_the_copy_did_not_write_is_refused(project, monkeypatch):
    tmp_path, paths, refs = project
    app = FakeApp(refs)
    real = app.CopyDocument

    def top_only(src, dst, old, new, option):
        # the top was copied but none of its children
        return real(src, dst, [], [], option)

    monkeypatch.setattr(app, "CopyDocument", top_only)
    with pytest.raises(P.PackError, match="did not write 3 of 4"):
        P.pack(app, paths["top"], str(tmp_path / "out"), check=False,
               progress=lambda line: None)


@pytest.fixture
def namesakes(tmp_path, monkeypatch):
    """top -> a.SLDASM -> d1/x.SLDPRT and top -> b.SLDASM -> d2/x.SLDPRT:
    two files of one name, which the traversed listing reports as one."""
    monkeypatch.setattr(P, "_bstr_array", list)
    src = tmp_path / "src"
    for d in ("d1", "d2"):
        (src / d).mkdir(parents=True)
    paths = {"top": src / "top.SLDASM", "a": src / "a.SLDASM",
             "b": src / "b.SLDASM", "x1": src / "d1" / "x.SLDPRT",
             "x2": src / "d2" / "x.SLDPRT"}
    for key in ("top", "a", "b", "x2"):
        paths[key].write_text(paths[key].name)
    paths = {k: str(v) for k, v in paths.items()}
    refs = {paths["top"]: [paths["a"], paths["b"]],
            paths["a"]: [paths["x1"]], paths["b"]: [paths["x2"]]}
    return tmp_path, paths, refs


def test_references_lists_both_files_of_one_name(namesakes):
    _tmp_path, paths, refs = namesakes
    got = P.references(FakeApp(refs), paths["top"])
    assert paths["x1"] in got and paths["x2"] in got
    assert len(got) == len(set(got)) == 4


def test_pack_copies_the_namesake_that_exists(namesakes):
    tmp_path, paths, refs = namesakes
    app = FakeApp(refs)
    out = tmp_path / "out"
    report = P.pack(app, paths["top"], str(out), check=False,
                    allow_missing=True, progress=lambda line: None)
    assert _documents(out) == ["a.SLDASM", "b.SLDASM", "top.SLDASM",
                                       "x.SLDPRT"]
    assert report["missing"] == [paths["x1"]]
    assert app.refs[str(out / "b.SLDASM")] == [str(out / "x.SLDPRT")]
    assert open(out / "x.SLDPRT").read() == "x.SLDPRT"


def test_namesakes_the_open_source_loads_both_of_are_refused(namesakes):
    tmp_path, paths, refs = namesakes
    with open(paths["x1"], "w") as f:
        f.write("another part")
    # SolidWorks holds one document per name, so this should not happen;
    # if the components still show two different files, refuse
    with pytest.raises(P.PackError, match="different files share a name"):
        P.pack(FakeApp(refs, one_per_name=False), paths["top"],
               str(tmp_path / "out"), check=False,
               progress=lambda line: None)
    assert not (tmp_path / "out").exists()


def test_plan_without_the_open_source_still_refuses_namesakes():
    refs = ["C:\\a\\plate.SLDPRT", "C:\\b\\plate.SLDPRT"]
    p = P.plan("C:\\top.SLDASM", refs, "C:\\out", exists=lambda path: True,
               same_file=lambda a, b: False)
    assert p["clashes"] == {"plate.sldprt": refs} and p["stood_in"] == {}


@pytest.fixture
def two_units(tmp_path, monkeypatch):
    """top -> a/unit/U.SLDASM -> U_3.SLDPRT and top -> b/unit/U.SLDASM ->
    U_3.SLDPRT + only_b.SLDPRT: two different sub-assemblies of one name,
    each with its own part of one name."""
    monkeypatch.setattr(P, "_bstr_array", list)
    monkeypatch.setattr(P, "resolve_lightweight_components", lambda doc: 0)
    src = tmp_path / "src"
    da, db = src / "a" / "unit", src / "b" / "unit"
    da.mkdir(parents=True)
    db.mkdir(parents=True)
    paths = {"top": src / "top.SLDASM",
             "ua": da / "U.SLDASM", "pa": da / "U_3.SLDPRT",
             "ub": db / "U.SLDASM", "pb": db / "U_3.SLDPRT",
             "only_b": db / "only_b.SLDPRT"}
    for key, f in paths.items():
        f.write_text(f"{key} {f.name}")
    paths = {k: str(v) for k, v in paths.items()}
    refs = {paths["top"]: [paths["ua"], paths["ub"]],
            paths["ua"]: [paths["pa"]],
            paths["ub"]: [paths["pb"], paths["only_b"]]}
    return tmp_path, paths, refs


def test_namesakes_follow_the_file_the_open_source_loads(two_units):
    tmp_path, paths, refs = two_units
    app = FakeApp(refs)
    out = tmp_path / "out"
    lines = []
    report = P.pack(app, paths["top"], str(out), progress=lines.append)
    # one copy per name: the files SolidWorks loads for every component;
    # the part only the stood-in assembly uses comes along all the same
    assert _documents(out) == ["U.SLDASM", "U_3.SLDPRT",
                                       "only_b.SLDPRT", "top.SLDASM"]
    assert open(out / "U.SLDASM").read() == "ua U.SLDASM"
    assert open(out / "U_3.SLDPRT").read() == "pa U_3.SLDPRT"
    assert report["stood_in"] == {paths["ub"]: paths["ua"],
                                  paths["pb"]: paths["pa"]}
    assert report["below_stood_in"] == [paths["only_b"]]
    assert report["missing"] == []
    # every referrer points into the folder, and the copy opens clean
    # the referrer of the stood-in is rewritten to the kept copy too
    assert app.refs[str(out / "top.SLDASM")] == [str(out / "U.SLDASM")] * 2
    assert report["unresolved"] == [] and report["missing_components"] == 0
    assert any(f"{paths['ub']} is stood in for by {paths['ua']}" in line
               for line in lines)
    assert open(paths["ub"]).read() == "ub U.SLDASM"


def test_namesakes_no_component_loads_keep_the_first_by_path(tmp_path):
    p = P.plan("C:\\r\\top.SLDASM",
               ["C:\\r\\z\\plate.SLDPRT", "C:\\r\\a\\plate.SLDPRT"],
               "C:\\out", exists=lambda path: True,
               same_file=lambda a, b: False,
               loaded=["C:\\r\\other.SLDPRT"])
    assert p["clashes"] == {}
    assert p["stood_in"] == {"C:\\r\\z\\plate.SLDPRT": "C:\\r\\a\\plate.SLDPRT"}
    assert p["unloaded_pick"] == ["C:\\r\\a\\plate.SLDPRT"]
    assert [c[0] for c in p["copies"]] == ["C:\\r\\a\\plate.SLDPRT",
                                           "C:\\r\\top.SLDASM"]
    # the stood-in path is mapped to the one copy, so its referrers are
    # rewritten into the folder
    assert dict(zip(p["old"], p["new"]))["C:\\r\\z\\plate.SLDPRT"] == \
        "C:\\out\\plate.SLDPRT"
    assert p["stood_in_stored"] == ["C:\\r\\z\\plate.SLDPRT"]
    assert dict(zip(p["old"], p["new"]))["C:\\r\\a\\plate.SLDPRT"] == \
        "C:\\out\\plate.SLDPRT"


def test_identical_namesakes_are_one_copy_with_nothing_stood_in():
    refs = ["C:\\a\\plate.SLDPRT", "C:\\b\\plate.SLDPRT"]
    p = P.plan("C:\\top.SLDASM", refs, "C:\\out", exists=lambda path: True,
               same_file=lambda a, b: True, loaded=refs[1:])
    assert p["clashes"] == {} and p["stood_in"] == {}
    assert len(p["copies"]) == 2


@pytest.fixture
def supplier(tmp_path, monkeypatch):
    """An assembly from a parts supplier: it stores paths on the supplier's
    build machine, mixed separators and all, and its part sits beside it."""
    monkeypatch.setattr(P, "_bstr_array", list)
    src = tmp_path / "src"
    src.mkdir()
    top = src / "top.SLDASM"
    part = src / "x_b.sldprt"
    for f in (top, part):
        f.write_text(f.name)
    stored = "p:/vendor/tmp/format_0\\x_b.sldprt"
    return tmp_path, str(top), str(part), stored


def test_a_reference_beside_its_referrer_is_copied(supplier):
    tmp_path, top, part, stored = supplier
    app = FakeApp({top: [stored]})
    out = tmp_path / "out"
    lines = []
    report = P.pack(app, top, str(out), check=False, allow_missing=True,
                    progress=lines.append)
    assert report["missing"] == []
    assert _documents(out) == ["top.SLDASM", "x_b.sldprt"]
    assert open(out / "x_b.sldprt").read() == "x_b.sldprt"
    # the copy refers to its own part, not the supplier's path
    assert app.refs[str(out / "top.SLDASM")] == [str(out / "x_b.sldprt")]
    assert any("beside the document" in line for line in lines)


def test_a_reference_beside_a_sub_assembly_is_found_there(tmp_path):
    sub_dir = tmp_path / "src" / "vendor"
    sub_dir.mkdir(parents=True)
    top = tmp_path / "src" / "top.SLDASM"
    sub = sub_dir / "sub.SLDASM"
    for f in (top, sub, sub_dir / "x_b.sldprt"):
        f.write_text(f.name)
    stored = "p:/vendor/tmp/format_0\\x_b.sldprt"
    referrers = {}
    refs = P.references(FakeApp({str(top): [str(sub)], str(sub): [stored]}),
                        str(top), referrers=referrers)
    out = str(tmp_path / "out")
    p = P.plan(str(top), refs, out, exists=os.path.exists,
               join=os.path.join, referrers=referrers)
    assert p["missing"] == []
    assert (str(sub_dir / "x_b.sldprt"), os.path.join(out, "x_b.sldprt"),
            stored) in p["copies"]


def test_a_reference_found_neither_stored_nor_beside_stays_missing(supplier):
    tmp_path, top, part, stored = supplier
    os.remove(part)
    report = P.pack(FakeApp({top: [stored]}), top, str(tmp_path / "out"),
                    check=False, allow_missing=True,
                    progress=lambda line: None)
    assert report["missing"] == [stored]
    assert _documents(tmp_path / "out") == ["top.SLDASM"]


def test_a_reference_beside_its_referrer_follows_the_namesake_rules(
        supplier):
    tmp_path, top, part, stored = supplier
    other = tmp_path / "elsewhere" / "x_b.sldprt"
    other.parent.mkdir()
    other.write_text("another part")
    refs = {top: [stored, str(other)]}
    # the open source loads the one beside the assembly for both
    report = P.pack(FakeApp(refs), top, str(tmp_path / "out"), check=False,
                    progress=lambda line: None)
    assert report["stood_in"] == {str(other): part}
    assert open(tmp_path / "out" / "x_b.sldprt").read() == "x_b.sldprt"
    # and if it loaded both, the two clash
    with pytest.raises(P.PackError, match="different files share a name"):
        P.pack(FakeApp(refs, one_per_name=False), top,
               str(tmp_path / "out2"), check=False,
               progress=lambda line: None)


def test_known_matches_mixed_separators_and_case():
    stored = "p:/temp/worker_6/tmp_5660/format_0\\part_b.sldprt"
    assert P._known("P:\\Temp\\worker_6\\tmp_5660\\format_0\\part_b.SLDPRT",
                    [stored])
    assert P._known("p:/temp/worker_6/tmp_5660/format_0/part_b.sldprt",
                    [stored])
    assert not P._known("p:/temp/worker_6/other/part_b.sldprt", [stored])


def test_a_stored_path_left_unrewritten_loads_from_beside_the_copy(
        supplier, monkeypatch):
    tmp_path, top, part, stored = supplier
    app = FakeApp({top: [stored]})
    real = app.CopyDocument

    def keep_stored(src, dst, old, new, option):
        return real(src, dst, old, new, option, rewrite=False)

    monkeypatch.setattr(app, "CopyDocument", keep_stored)
    out = tmp_path / "out"
    report = P.pack(app, top, str(out), check=False,
                    progress=lambda line: None)
    # the supplier's path is on no PC, so SolidWorks finds the part beside
    # the copy
    assert app.refs[str(out / "top.SLDASM")] == [stored]
    assert report["missing"] == []


def _on_missing_drive(ref):
    return ref.lower().startswith("p:")


def test_a_reference_the_listing_leaves_out_is_found_by_the_components(
        supplier):
    """The dependency listing omits a reference stored on a drive that does
    not exist; the open source's components still load it from beside."""
    tmp_path, top, part, stored = supplier
    app = FakeApp({top: [stored]}, unlisted=_on_missing_drive)
    assert P.references(app, top) == []
    out = tmp_path / "out"
    lines = []
    report = P.pack(app, top, str(out), check=False, progress=lines.append)
    assert report["missing"] == []
    assert _documents(out) == ["top.SLDASM", "x_b.sldprt"]
    assert open(out / "x_b.sldprt").read() == "x_b.sldprt"
    # the source was opened read-only, left as it was, and closed; the
    # copies were opened read-only too, to read their equation links
    assert app.opened[0] == (top, True)
    assert all(read_only and os.path.dirname(path) == str(out)
               for path, read_only in app.opened[1:])
    assert app.open_docs == []
    assert open(top).read() == "top.SLDASM"
    assert open(part).read() == "x_b.sldprt"
    assert any("dependency listing left out" in line for line in lines)


def test_a_part_the_listing_leaves_out_below_a_sub_assembly(tmp_path,
                                                            monkeypatch):
    monkeypatch.setattr(P, "_bstr_array", list)
    vendor = tmp_path / "src" / "vendor"
    vendor.mkdir(parents=True)
    top = tmp_path / "src" / "top.SLDASM"
    sub = vendor / "sub.SLDASM"
    part = vendor / "x_b.sldprt"
    for f in (top, sub, part):
        f.write_text(f.name)
    app = FakeApp({str(top): [str(sub)],
                   str(sub): ["p:/vendor/tmp/format_0\\x_b.sldprt"]},
                  unlisted=_on_missing_drive)
    out = tmp_path / "out"
    report = P.pack(app, str(top), str(out), check=False,
                    progress=lambda line: None)
    assert report["missing"] == []
    assert _documents(out) == ["sub.SLDASM", "top.SLDASM",
                                       "x_b.sldprt"]
    assert app.refs[str(out / "top.SLDASM")] == [str(out / "sub.SLDASM")]


def test_a_stood_in_part_written_by_copydocument_is_replaced(two_units,
                                                             monkeypatch):
    """CopyDocument wrote the stood-in part under the shared name (seen on
    SolidWorks 2024 when the map named both); pack puts the kept one back."""
    tmp_path, paths, refs = two_units
    app = FakeApp(refs)
    real = app.CopyDocument

    def later_wins(src, dst, old, new, option):
        code = real(src, dst, old, new, option)
        target = os.path.join(os.path.dirname(dst), "U_3.SLDPRT")
        with open(paths["pb"], "rb") as f, open(target, "wb") as g:
            g.write(f.read())
        return code

    monkeypatch.setattr(app, "CopyDocument", later_wins)
    lines = []
    report = P.pack(app, paths["top"], str(tmp_path / "out"),
                    progress=lines.append)
    assert open(tmp_path / "out" / "U_3.SLDPRT").read() == "pa U_3.SLDPRT"
    assert report["unresolved"] == []
    assert any("wrote a stood-in file as U_3.SLDPRT" in line
               for line in lines)


def _later_wins(app, refs, paths, monkeypatch):
    """CopyDocument writes the stood-in U.SLDASM every time, also when
    asked for the kept one alone, as SolidWorks does when it holds the
    other file of that name in memory.  A byte copy carries the
    references of the file it copies."""
    real = app.CopyDocument
    calls = []

    def later_wins(src, dst, old, new, option):
        calls.append(os.path.basename(src))
        code = real(src, dst, old, new, option)
        target = os.path.join(os.path.dirname(dst), "U.SLDASM")
        app.refs[target] = list(refs[paths["ub"]])
        return code

    monkeypatch.setattr(app, "CopyDocument", later_wins)
    real_copy = P.shutil.copy2

    def byte_copy(src, dst):
        real_copy(src, dst)
        app.refs.pop(str(dst), None)

    monkeypatch.setattr(P.shutil, "copy2", byte_copy)
    return calls


def test_a_stood_in_assembly_copydocument_keeps_writing_is_byte_copied(
        two_units, monkeypatch):
    tmp_path, paths, refs = two_units
    app = FakeApp(refs)
    calls = _later_wins(app, refs, paths, monkeypatch)
    lines = []
    out = tmp_path / "out"
    report = P.pack(app, paths["top"], str(out), progress=lines.append)
    assert calls == ["top.SLDASM", "U.SLDASM"]
    assert open(out / "U.SLDASM").read() == "ua U.SLDASM"
    # the byte copy's own reference is pointed into the folder
    assert app.refs[str(out / "U.SLDASM")] == [str(out / "U_3.SLDPRT")]
    assert report["unresolved"] == []
    assert any("copied that file byte for byte" in line for line in lines)


def test_a_byte_copied_assembly_that_will_not_change_is_refused(
        two_units, monkeypatch):
    tmp_path, paths, refs = two_units
    app = FakeApp(refs)
    _later_wins(app, refs, paths, monkeypatch)
    app.replace_works = False
    with pytest.raises(P.PackError, match=r"could not point .*U\.SLDASM"):
        P.pack(app, paths["top"], str(tmp_path / "out"),
               progress=lambda line: None)


@pytest.fixture
def other_drive(tmp_path, monkeypatch):
    """The top sits under ``G:\\Shared drives``; it stores a sub-assembly
    as ``E:\\共有ドライブ\\...`` (another PC's drive letter and folder name),
    found beside it, and that sub-assembly stores a part as
    ``G:\\共有ドライブ\\...``, found as ``G:\\Shared drives\\...``.  The
    folder names carry literal backslashes, so ntpath reads them as
    Windows paths on any OS."""
    monkeypatch.setattr(P, "_bstr_array", list)
    monkeypatch.setattr(P, "resolve_lightweight_components", lambda doc: 0)
    here = drive_folder(tmp_path, "G:\\Shared drives\\D")
    here.mkdir(parents=True)
    paths = {"top": here / "top.SLDASM", "link": here / "link0.SLDASM",
             "key": here / "key.sldprt"}
    for key, f in paths.items():
        f.write_text(f"{key} {f.name}")
    paths = {k: str(v) for k, v in paths.items()}
    link_stored = "E:\\共有ドライブ\\D\\link0.SLDASM"
    key_stored = os.path.join(drive_folder(tmp_path, "G:\\共有ドライブ\\D"),
                              "key.sldprt")
    # the top uses the key too, so the copy writes it either way
    refs = {paths["top"]: [link_stored, key_stored],
            paths["link"]: [key_stored]}
    return tmp_path, paths, refs, key_stored


@pytest.mark.parametrize("match", ["stored", "found"])
def test_a_sub_assembly_on_another_drive_is_rewritten(other_drive, match):
    """Whether CopyDocument knows the sub-assembly by its stored path or
    by the path it opened it from, the copy's references end up in the
    folder."""
    tmp_path, paths, refs, key_stored = other_drive
    app = FakeApp(refs, match=match, report_stored=True)
    out = tmp_path / "out"
    report = P.pack(app, paths["top"], str(out), progress=lambda line: None)
    assert _documents(out) == ["key.sldprt", "link0.SLDASM",
                                       "top.SLDASM"]
    assert app.refs[str(out / "top.SLDASM")] == [
        str(out / "link0.SLDASM"), str(out / "key.sldprt")]
    assert app.refs[str(out / "link0.SLDASM")] == [
        str(out / "key.sldprt")]
    assert report["missing"] == [] and report["unresolved"] == []


def test_a_sub_assembly_the_copy_left_out_gets_its_own_copy(other_drive,
                                                            monkeypatch):
    """A byte copy of an assembly would keep ``G:\\共有ドライブ\\...``,
    which loads the original through its ``Shared drives`` form; it is
    copied with CopyDocument on its own instead, which rewrites it."""
    tmp_path, paths, refs, key_stored = other_drive
    app = FakeApp(refs)
    real = app.CopyDocument
    calls = []

    def skips_the_sub_assembly(src, dst, old, new, option):
        calls.append(os.path.basename(src))
        if len(calls) == 1:
            keep = [(o, n) for o, n in zip(old, new)
                    if not n.endswith("link0.SLDASM")]
            old, new = [o for o, _ in keep], [n for _, n in keep]
        return real(src, dst, old, new, option)

    monkeypatch.setattr(app, "CopyDocument", skips_the_sub_assembly)
    out = tmp_path / "out"
    report = P.pack(app, paths["top"], str(out), progress=lambda line: None)
    assert calls == ["top.SLDASM", "link0.SLDASM"]
    assert app.refs[str(out / "link0.SLDASM")] == [
        str(out / "key.sldprt")]
    assert report["unresolved"] == []


def test_a_stood_in_assembly_written_by_copydocument_is_put_right(
        two_units, monkeypatch):
    tmp_path, paths, refs = two_units
    app = FakeApp(refs)
    real = app.CopyDocument
    calls = []

    def later_wins_once(src, dst, old, new, option):
        calls.append(os.path.basename(src))
        code = real(src, dst, old, new, option)
        if len(calls) == 1:
            target = os.path.join(os.path.dirname(dst), "U.SLDASM")
            app.refs[target] = list(refs[paths["ub"]])
        return code

    monkeypatch.setattr(app, "CopyDocument", later_wins_once)
    lines = []
    out = tmp_path / "out"
    report = P.pack(app, paths["top"], str(out), progress=lines.append)
    # the kept assembly copied on its own, references rewritten
    assert calls == ["top.SLDASM", "U.SLDASM"]
    assert app.refs[str(out / "U.SLDASM")] == [str(out / "U_3.SLDPRT")]
    assert report["unresolved"] == []
    assert any("wrote a stood-in assembly as U.SLDASM" in line
               for line in lines)


def test_a_document_referring_to_a_stood_in_path_is_rewritten(two_units,
                                                             monkeypatch):
    """No component loads either namesake, so the first by path is kept; a
    copied document that refers to the other one must not keep its path,
    which exists on this PC and would load the original."""
    tmp_path, paths, refs = two_units
    monkeypatch.setattr(P, "component_references",
                        lambda app, doc, referrers=None, held=None,
                        loaded=None: [])
    app = FakeApp(refs, match="stored")
    out = tmp_path / "out"
    report = P.pack(app, paths["top"], str(out), check=False,
                    progress=lambda line: None)
    assert report["stood_in"] == {paths["ub"]: paths["ua"],
                                  paths["pb"]: paths["pa"]}
    for doc, kids in app.refs.items():
        if doc.startswith(str(out)):
            assert all(k.startswith(str(out)) for k in kids), (doc, kids)
    assert open(out / "U_3.SLDPRT").read() == "pa U_3.SLDPRT"


def test_a_loaded_namesake_is_matched_in_any_drive_folder_form(tmp_path,
                                                               monkeypatch):
    """Components report ``G:\\共有ドライブ\\...`` for a file found under
    ``G:\\Shared drives\\...``; the one they load is still the one kept,
    not the first by path."""
    monkeypatch.setattr(P, "_bstr_array", list)
    root = drive_folder(tmp_path, "G:\\Shared drives\\D")
    for d in ("a", "z"):
        (root / d).mkdir(parents=True)
    top = root / "top.SLDASM"
    za, aa = root / "z" / "x.SLDPRT", root / "a" / "x.SLDPRT"
    for f, text in ((top, "top"), (za, "z part"), (aa, "a part")):
        f.write_text(text)
    app = FakeApp({str(top): [str(za), str(aa)]},
                  report=lambda p: p.replace("\\Shared drives\\",
                                             "\\共有ドライブ\\"))
    out = tmp_path / "out"
    report = P.pack(app, str(top), str(out), check=False,
                    progress=lambda line: None)
    assert report["stood_in"] == {str(aa): str(za)}
    assert open(out / "x.SLDPRT").read() == "z part"


def test_every_form_is_mapped_on_each_drive_letter_in_use():
    refs = ["G:\\Shared drives\\D\\x.SLDPRT", "E:\\other\\y.SLDPRT"]
    p = P.plan("G:\\Shared drives\\D\\top.SLDASM", refs, "C:\\out",
               exists=lambda path: path in refs or path.endswith("top.SLDASM"))
    m = dict(zip(p["old"], p["new"]))
    for form in ("E:\\共有ドライブ\\D\\x.SLDPRT", "E:\\Shared drives\\D\\x.SLDPRT",
                 "G:\\共有ドライブ\\D\\x.SLDPRT"):
        assert m[form] == "C:\\out\\x.SLDPRT"
    # a real stored path keeps its own target over a guessed form
    assert m["E:\\other\\y.SLDPRT"] == "C:\\out\\y.SLDPRT"


def test_namesakes_follow_the_document_held_open(namesakes):
    """Two components of one name report two different files, but
    SolidWorks holds one document of that name; that one is kept."""
    tmp_path, paths, refs = namesakes
    with open(paths["x1"], "w") as f:
        f.write("x1 part")
    app = FakeApp(refs, report_referred=True)
    comps = P.component_references(app, paths["top"])
    assert paths["x1"] in comps and paths["x2"] in comps
    lines = []
    report = P.pack(app, paths["top"], str(tmp_path / "out"), check=False,
                    progress=lines.append)
    assert report["stood_in"] == {paths["x2"]: paths["x1"]}
    assert open(tmp_path / "out" / "x.SLDPRT").read() == "x1 part"


def test_namesakes_with_no_document_held_still_clash(namesakes,
                                                     monkeypatch):
    tmp_path, paths, refs = namesakes
    with open(paths["x1"], "w") as f:
        f.write("x1 part")
    app = FakeApp(refs, report_referred=True)
    # nothing of that name is open, so which one is loaded is unknown
    monkeypatch.setattr(P, "_held_documents",
                        lambda app, paths, held: None)
    with pytest.raises(P.PackError, match="different files share a name"):
        P.pack(app, paths["top"], str(tmp_path / "out"), check=False,
               progress=lambda line: None)


def test_a_held_document_is_matched_in_any_drive_folder_form():
    srcs = ["G:\\Shared drives\\D\\a\\x.SLDPRT",
            "G:\\Shared drives\\D\\z\\x.SLDPRT"]
    p = P.plan("G:\\Shared drives\\D\\top.SLDASM", srcs, "C:\\out",
               exists=lambda path: True, same_file=lambda a, b: False,
               loaded=srcs, held={"x.sldprt": "G:\\共有ドライブ\\D\\z\\x.SLDPRT"})
    assert p["clashes"] == {}
    assert p["stood_in"] == {srcs[0]: srcs[1]}


def test_held_documents_asks_by_name_when_the_list_leaves_one_out():
    class Doc:
        def __init__(self, path):
            self.path = path

        def GetPathName(self):
            return self.path

    class App:
        def GetDocuments(self):
            return [Doc("C:\\r\\top.SLDASM")]

        def GetOpenDocumentByName(self, name):
            return Doc("C:\\r\\b\\x.SLDPRT") if name == "x.sldprt" else None

    held = {}
    P._held_documents(App(), ["C:\\r\\a\\x.SLDPRT", "C:\\r\\b\\x.SLDPRT",
                              "C:\\r\\y.SLDPRT"], held)
    assert held == {"top.sldasm": "C:\\r\\top.SLDASM",
                    "x.sldprt": "C:\\r\\b\\x.SLDPRT"}


def test_suppressed_namesakes_do_not_count_as_loaded(two_units):
    """Every component of both names is suppressed: SolidWorks loads
    neither file, no document of those names is open, and the components
    report their stored paths.  Pack keeps the first by path rather than
    refusing."""
    tmp_path, paths, refs = two_units
    suppressed = {paths["ua"], paths["ub"], paths["pa"], paths["pb"]}
    app = FakeApp(refs, report_referred=True,
                  suppress=lambda path: path in suppressed)
    lines = []
    report = P.pack(app, paths["top"], str(tmp_path / "out"), check=False,
                    progress=lines.append)
    assert report["stood_in"] == {paths["ub"]: paths["ua"],
                                  paths["pb"]: paths["pa"]}
    assert any("no component loads any file of that name" in line
               for line in lines)


def test_suppressed_components_are_listed_but_load_nothing(two_units):
    tmp_path, paths, refs = two_units
    suppressed = {paths["ua"], paths["ub"], paths["pa"], paths["pb"]}
    app = FakeApp(refs, report_referred=True,
                  suppress=lambda path: path in suppressed)
    held, loaded = {}, []
    comps = P.component_references(app, paths["top"], held=held,
                                   loaded=loaded)
    # still referenced, so still listed and copied
    assert {paths["ua"], paths["ub"]} <= set(comps)
    assert not suppressed & set(loaded) and "u.sldasm" not in held


def test_an_unloaded_namesake_assembly_keeps_what_copydocument_wrote(
        two_units, monkeypatch):
    """Nothing loads either U.SLDASM, so the first by path is only a guess;
    when CopyDocument writes the other one, that one is kept and named in
    the report, and the copy still refers only to itself."""
    tmp_path, paths, refs = two_units
    monkeypatch.setattr(P, "component_references",
                        lambda app, doc, referrers=None, held=None,
                        loaded=None: [])
    app = FakeApp(refs)
    real = app.CopyDocument
    calls = []

    def writes_the_other(src, dst, old, new, option):
        calls.append(os.path.basename(src))
        code = real(src, dst, old, new, option)
        out = os.path.dirname(dst)
        # as if it had written b/unit/U.SLDASM, references rewritten
        app.refs[os.path.join(out, "U.SLDASM")] = [
            os.path.join(out, "U_3.SLDPRT"), os.path.join(out, "only_b.SLDPRT")]
        return code

    monkeypatch.setattr(app, "CopyDocument", writes_the_other)
    lines = []
    out = tmp_path / "out"
    report = P.pack(app, paths["top"], str(out), check=False,
                    progress=lines.append)
    assert calls == ["top.SLDASM"]          # no second copy forced
    assert report["stood_in"][paths["ua"]] == paths["ub"]
    assert paths["ub"] not in report["stood_in"]
    assert any(f"{paths['ua']} is stood in for by {paths['ub']} (no "
               f"component loads any file of that name; kept the one "
               f"CopyDocument wrote)" in line for line in lines)
    assert not any("the one the open source loads" in line for line in lines)


@pytest.fixture
def derived_part(tmp_path, monkeypatch):
    """The top uses a part K1 that is derived from key and stores it as
    ``G:\\共有ドライブ\\...``; the file is ``G:\\Shared drives\\...`` here.
    Like SolidWorks, the listing leaves that path out of the source's
    references, and it is no component, but the copy's listing names it."""
    monkeypatch.setattr(P, "_bstr_array", list)
    monkeypatch.setattr(P, "resolve_lightweight_components", lambda doc: 0)
    here = drive_folder(tmp_path, "G:\\Shared drives\\D")
    here.mkdir(parents=True)
    paths = {"top": here / "top.SLDASM", "k1": here / "K1.sldprt",
             "key": here / "key.sldprt"}
    for key, f in paths.items():
        f.write_text(f"{key} {f.name}")
    paths = {k: str(v) for k, v in paths.items()}
    key_stored = os.path.join(drive_folder(tmp_path, "G:\\共有ドライブ\\D"),
                              "key.sldprt")
    app = FakeApp({paths["top"]: [paths["k1"]], paths["k1"]: [key_stored]})
    # a part's reference is not a component; before the copy the listing
    # drops the path that does not exist
    real = FakeDoc.GetComponents

    def no_part_refs(doc, top_level_only):
        return [c for c in real(doc, top_level_only)
                if not c.GetPathName().endswith("key.sldprt")]

    monkeypatch.setattr(FakeDoc, "GetComponents", no_part_refs)
    app.unlisted = lambda ref: ref == key_stored and not app.copied
    return tmp_path, paths, app, key_stored


def test_a_part_reference_in_the_other_spelling_is_fetched(derived_part):
    tmp_path, paths, app, key_stored = derived_part
    out = tmp_path / "out"
    lines = []
    report = P.pack(app, paths["top"], str(out), progress=lines.append)
    assert open(out / "key.sldprt").read() == "key key.sldprt"
    assert report["fetched"] == [paths["key"]]
    assert report["unresolved"] == []
    assert any("copied 1 more file(s)" in line for line in lines)
    # the copied part is pointed at the folder copy, so a PC where the
    # stored spelling exists does not open the original
    assert app.refs[str(out / "K1.sldprt")] == [str(out / "key.sldprt")]
    assert any("key.sldprt is referred to by K1.sldprt (part)" in line
               for line in lines)


@pytest.mark.parametrize("name", ["ctx_assem.SLDASM", "cap.par",
                                  "camera.STEP"])
def test_a_reference_not_loaded_on_open_is_listed_not_refused(
        derived_part, monkeypatch, name):
    """A part's in-context assembly, or the file it was imported from, is
    stored in the other spelling of a file that exists: opening the part
    does not load it, so pack lists it and goes on."""
    tmp_path, paths, app, key_stored = derived_part
    outside = drive_folder(tmp_path, "G:\\Shared drives\\D") / name
    outside.write_text(name)
    stored = os.path.join(drive_folder(tmp_path, "G:\\共有ドライブ\\D"), name)
    app.refs[paths["k1"]] = [key_stored, stored]
    fetched_only = app.unlisted
    app.unlisted = lambda ref: ref == stored or fetched_only(ref)
    real = FakeDoc.GetComponents
    monkeypatch.setattr(FakeDoc, "GetComponents", lambda doc, top: [
        c for c in real(doc, top) if not c.GetPathName().endswith(
            ("key.sldprt", name))])
    out = tmp_path / "out"
    lines = []
    report = P.pack(app, paths["top"], str(out), progress=lines.append)
    assert report["external_unloaded"] == [(str(out / "K1.sldprt"), stored)]
    assert report["fetched"] == [paths["key"]]
    assert not (out / name).exists()
    assert any("1 stored reference(s) of the copy are not loaded" in line
               and "still point at the original" in line for line in lines)


def test_a_fetched_file_whose_referrer_will_not_change_is_refused(
        derived_part):
    tmp_path, paths, app, key_stored = derived_part
    app.replace_works = False
    with pytest.raises(P.PackError, match=r"could not point .*K1\.sldprt"):
        P.pack(app, paths["top"], str(tmp_path / "out"),
               progress=lambda line: None)


def test_a_stored_path_in_another_spelling_of_an_outside_file_is_refused(
        derived_part, monkeypatch):
    """The copy loads key from the folder here, since its stored
    spelling does not exist; a PC whose Drive has that spelling would open
    the original, so pack refuses."""
    tmp_path, paths, app, key_stored = derived_part
    refs = app.refs
    refs[paths["top"]] = [paths["k1"], paths["key"]]
    real = app.CopyDocument

    def keeps_the_part_reference(src, dst, old, new, option):
        code = real(src, dst, old, new, option)
        out = os.path.dirname(dst)
        app.refs[os.path.join(out, "K1.sldprt")] = [key_stored]
        return code

    monkeypatch.setattr(app, "CopyDocument", keeps_the_part_reference)
    with pytest.raises(P.PackError, match="name a file outside"):
        P.pack(app, paths["top"], str(tmp_path / "out"), check=False,
               progress=lambda line: None)


def test_a_toolbox_part_with_a_year_in_its_folder_stays_in_the_library(
        project):
    tmp_path, paths, refs = project
    toolbox = ("C:\\SOLIDWORKS Data 2024\\browser\\JIS\\bolts and screws\\"
               "hexagon socket head screws\\hexagon socket head cap "
               "screw_jis.sldprt")
    assert P.TOOLBOX.search(toolbox)
    refs[paths["leg"]] = [toolbox]
    app = FakeApp(refs)
    # SolidWorks does not list a Toolbox part as a reference of the source,
    # but the copy's listing names it
    app.unlisted = lambda ref: ref == toolbox and not app.copied
    report = P.pack(app, paths["top"], str(tmp_path / "out"), check=False,
                    progress=lambda line: None)
    assert report["fetched"] == []


class _Loaded:
    def __init__(self, path):
        self.path = path

    def GetPathName(self):
        return self.path


def _no_state_for(monkeypatch, name, model):
    """Components of ``name`` report no suppression state (-1), and
    ``model(comp)`` as their loaded document."""
    real_state = FakeComp.GetSuppression
    real_model = FakeComp.GetModelDoc2

    def state(comp):
        if os.path.basename(comp.path) == name:
            return -1
        return real_state(comp)

    def loaded(comp):
        if os.path.basename(comp.path) == name:
            return model(comp)
        return real_model(comp)

    monkeypatch.setattr(FakeComp, "GetSuppression", state)
    monkeypatch.setattr(FakeComp, "GetModelDoc2", loaded)


def test_a_component_of_no_state_loaded_from_the_folder_passes(
        project, monkeypatch):
    tmp_path, paths, refs = project
    monkeypatch.setattr(P, "resolve_lightweight_components", lambda doc: 0)
    _no_state_for(monkeypatch, "leg.SLDPRT", lambda comp: _Loaded(comp.path))
    lines = []
    report = P.pack(FakeApp(refs), paths["top"], str(tmp_path / "out"),
                    progress=lines.append)
    assert report["unresolved"] == []
    assert report["unknown_state"] == 1
    assert any("1 of no reported state" in line for line in lines)


def test_a_component_of_no_state_loaded_from_elsewhere_is_refused(
        project, monkeypatch):
    tmp_path, paths, refs = project
    monkeypatch.setattr(P, "resolve_lightweight_components", lambda doc: 0)
    _no_state_for(monkeypatch, "leg.SLDPRT",
                  lambda comp: _Loaded(paths["leg"]))
    with pytest.raises(P.PackError, match="1 component"):
        P.pack(FakeApp(refs), paths["top"], str(tmp_path / "out"),
               progress=lambda line: None)


def test_documents_titled_alike_are_all_closed(project, monkeypatch):
    """A title hides the extension, so a part and an assembly of one name
    share it, and ``CloseDoc`` by that title closes one of them only: the
    source assembly stayed open with what it brought in."""
    monkeypatch.setattr(P, "resolve_lightweight_components", lambda doc: 0)
    tmp_path, paths, refs = project
    unit_part = os.path.join(os.path.dirname(paths["top"]), "top.SLDPRT")
    open(unit_part, "w").write("top part")
    refs[paths["sub"]].append(unit_part)
    monkeypatch.setattr(FakeDoc, "GetTitle", lambda doc: os.path.splitext(
        os.path.basename(doc.path))[0])
    app = FakeApp(refs)

    def close_the_first(title):
        for i, d in enumerate(app.open_docs):
            if d.GetTitle() == title:
                del app.open_docs[i]
                return

    monkeypatch.setattr(app, "CloseDoc", close_the_first)
    out = tmp_path / "out"
    P.pack(app, paths["top"], str(out), progress=lambda line: None)
    assert app.open_docs == []
    assert "top.SLDPRT" in _documents(out)


def test_documents_open_before_are_closed_one_by_one(project):
    """With a document open before, only the ones it opened are closed,
    by title, and the one open before stays."""
    tmp_path, paths, refs = project
    app = FakeApp(refs)
    mine = FakeDoc(app, str(tmp_path / "mine.SLDPRT"))
    app.open_docs.append(mine)
    P.component_references(app, paths["top"])
    assert app.open_docs == [mine]


class FakeEquations:
    def __init__(self, link):
        self.LinkToFile = bool(link)
        self.FilePath = link or ""


def _link_equations(monkeypatch, links):
    """Documents named in ``links`` (by file name) have their equations
    linked to the file given."""
    monkeypatch.setattr(FakeDoc, "GetEquationMgr", lambda doc: FakeEquations(
        links.get(os.path.basename(doc.path))))


def test_a_linked_equation_file_is_copied_into_the_folder(project,
                                                         monkeypatch):
    tmp_path, paths, refs = project
    here = drive_folder(tmp_path, "G:\\Shared drives\\D")
    here.mkdir(parents=True)
    (here / "params.txt").write_text("width = 10")
    stored = os.path.join(drive_folder(tmp_path, "G:\\共有ドライブ\\D"),
                          "params.txt")
    _link_equations(monkeypatch, {"leg.SLDPRT": stored, "sub.SLDASM": stored})
    lines = []
    out = tmp_path / "out"
    report = P.pack(FakeApp(refs), paths["top"], str(out), check=False,
                    progress=lines.append)
    assert (out / "params.txt").read_text() == "width = 10"
    assert report["linked"] == [str(here / "params.txt")]
    assert any("copied 1 file(s) the equations of 2 document(s) are linked"
               in line for line in lines)


def test_a_linked_equation_file_beside_its_source_is_copied(project,
                                                           monkeypatch):
    tmp_path, paths, refs = project
    beside = os.path.join(os.path.dirname(paths["leg"]), "params.txt")
    open(beside, "w").write("width = 10")
    _link_equations(monkeypatch, {
        "leg.SLDPRT": str(tmp_path / "gone" / "params.txt")})
    out = tmp_path / "out"
    report = P.pack(FakeApp(refs), paths["top"], str(out), check=False,
                    progress=lambda line: None)
    assert report["linked"] == [beside]
    assert (out / "params.txt").exists()


def test_a_linked_equation_file_found_nowhere_is_refused(project,
                                                        monkeypatch):
    tmp_path, paths, refs = project
    _link_equations(monkeypatch, {
        "leg.SLDPRT": str(tmp_path / "gone" / "params.txt")})
    with pytest.raises(P.PackError, match="would stop at a file dialog"):
        P.pack(FakeApp(refs), paths["top"], str(tmp_path / "out"),
               check=False, allow_missing=True, progress=lambda line: None)
