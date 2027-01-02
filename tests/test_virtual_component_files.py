"""A component kept inside its parent is named by its identity, but read
from the file that holds it now.

``component_identity`` names a virtual (or embedded) component after its
parent, so graph.json and the caches do not change with the SolidWorks
process.  That name is no file: whatever looks at the file or hands it to
SolidWorks asks ``session_path``, and whatever asks whether it changed asks
``saved_in`` (the nearest parent that is a real file).

Paths are written the Windows way, as SolidWorks gives them.  The files are
made under ``tmp_path``: on Windows the backslashes are folders, elsewhere
they are part of one file name, and either way the file exists.
"""
import ast
import os
import pathlib
import types

import pytest
import trimesh

from sw2robot.exporter import export, mesh, mirror, swcom
from sw2robot.exporter.state import CoordinateSystemState

PKG = pathlib.Path(__file__).resolve().parents[1] / "sw2robot"


def _file(tmp_path, windows_path, size=10):
    path = str(tmp_path / "w") + "\\" + windows_path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"x" * size)
    return path


def _age(path, seconds):
    os.utime(path, (seconds, seconds))


@pytest.fixture
def plate(tmp_path):
    """``(identity, session file, parent file)`` of a virtual part
    ``plate`` kept inside the assembly ``top``, in SolidWorks process 1111."""
    top = _file(tmp_path, "robot\\top.SLDASM")
    temp = _file(tmp_path, "Temp\\swx1111\\VC~~\\plate^top.SLDPRT")
    return swcom.component_identity(temp, top), temp, top


def test_identity_is_not_the_file_but_names_it(plate):
    identity, temp, top = plate
    assert identity == top + "\\VC~~\\plate^top.SLDPRT"
    assert not os.path.exists(identity)
    assert swcom.session_path(identity) == temp
    assert swcom.saved_in(identity) == top


def test_saved_in_a_virtual_parent_is_the_nearest_real_file(tmp_path):
    top = _file(tmp_path, "robot\\top.SLDASM")
    arm = swcom.component_identity(
        _file(tmp_path, "Temp\\swx1111\\VC~~\\arm^top.SLDASM"), top)
    plate = swcom.component_identity(
        _file(tmp_path, "Temp\\swx1111\\VC~~\\plate^arm.SLDPRT"), arm)
    assert swcom.saved_in(plate) == top
    # a session file with no parent known (an older graph.json): not found
    assert swcom.saved_in("C:\\Temp\\swx9\\VC~~\\plate^top.SLDPRT") is None
    assert swcom.saved_in("C:\\robot\\arm.SLDPRT") == "C:\\robot\\arm.SLDPRT"


# ------------------------------------------------------ 1. export by opening

class _Doc:
    def GetTitle(self):
        return "plate^top"


class _App:
    def __init__(self, deps=None):
        self.opened = []
        self.asked = []
        self._deps = deps or {}

    def OpenDoc6(self, path, *_args):
        self.opened.append(path)
        return _Doc()

    def CloseDoc(self, _title):
        pass

    def GetDocumentDependencies2(self, path, *_args):
        self.asked.append(path)
        return self._deps.get(path)


def test_a_virtual_part_is_exported_by_opening_its_session_file(
        plate, tmp_path, monkeypatch):
    identity, temp, _top = plate
    monkeypatch.setattr(swcom, "byref_long",
                        lambda: types.SimpleNamespace(value=0))
    monkeypatch.setattr(mesh, "_save_3dxml", lambda md, out: True)
    app = _App()
    assert mesh._export_by_opening(app, identity, str(tmp_path / "plate.3dxml"))
    assert app.opened == [temp]


# ------------------------------------------------------ 2. mesh cache age

@pytest.fixture
def cached(tmp_path):
    out = str(tmp_path / "plate.3dxml")
    with open(out, "wb") as f:
        f.write(b"x" * mesh._MIN_MESH_BYTES)
    _age(out, 2_000)
    return out


def test_a_virtual_part_edited_after_its_mesh_is_exported_again(plate, cached):
    identity, temp, top = plate
    _age(temp, 1_000)            # whatever the session file says
    _age(top, 3_000)             # the parent, where the part is saved, is newer
    assert not mesh._cache_is_fresh(cached, identity)


def test_a_virtual_part_not_edited_keeps_its_mesh(plate, cached):
    identity, temp, top = plate
    _age(temp, 9_000)            # written anew at this start of SolidWorks
    _age(top, 1_000)
    assert mesh._cache_is_fresh(cached, identity)


def test_a_virtual_part_whose_parent_is_not_found_is_not_fresh(
        plate, cached, tmp_path):
    identity, _temp, top = plate
    os.remove(top)
    assert not mesh._cache_is_fresh(cached, identity)
    # an older graph.json records the session file, with no parent
    assert not mesh._cache_is_fresh(
        cached, "C:\\Temp\\swx9\\VC~~\\plate^top.SLDPRT")
    # an ordinary part moved away keeps its mesh, as before
    assert mesh._cache_is_fresh(cached, str(tmp_path / "gone" / "arm.SLDPRT"))


# ------------------------------------------------------ 3. mirror source

def test_a_mirrored_virtual_part_keeps_its_source(plate):
    identity, temp, _top = plate
    app = _App(deps={temp: ("base", "C:\\robot\\base.SLDPRT",
                            "top", "C:\\robot\\top.SLDASM")})
    assert mirror.mirror_source_path(app, identity) == "C:\\robot\\base.SLDPRT"
    assert app.asked == [temp]


# ------------------------------------------------------ 4. part-frame cache

def test_part_frames_of_a_virtual_part_are_kept_across_sessions(
        plate, tmp_path):
    identity, temp, top = plate
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    frame = CoordinateSystemState(name="tip",
                                  document_from_frame=[1.0] + [0.0] * 15)
    export._part_frames_cache_save(
        str(pkg), {identity: [frame]}, {identity.lower(): identity})
    os.remove(temp)                          # SolidWorks closed
    # the next SolidWorks writes the part to another folder
    again = swcom.component_identity(
        _file(tmp_path, "Temp\\swx2222\\VC~~\\plate^top.SLDPRT"), top)
    assert again == identity
    frames, axes, scanned = export._part_frames_cache_load(str(pkg))
    assert scanned == {identity.lower(): identity}
    assert frames == {identity: [frame]}
    assert axes == {}
    # the parent edited since: walked again
    st = os.stat(top)
    os.utime(top, (st.st_atime, st.st_mtime + 10))
    assert export._part_frames_cache_load(str(pkg)) == ({}, {}, {})


# ------------------------------------------------------ 5. one key per run

class _Transform:
    ArrayData = (1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)


class _Placed:
    def __init__(self, path):
        self._path = path
        self.Transform2 = _Transform()
        self.ReferencedConfiguration = None

    def GetPathName(self):
        return self._path

    def GetSuppression(self):
        return 2

    def GetModelDoc2(self):
        return _Doc()


class _Assembly:
    def __init__(self, *children):
        self._children = children

    def GetComponents(self, _top_only):
        return list(self._children)


def test_a_virtual_part_has_one_key_in_both_mesh_paths(
        tmp_path, monkeypatch):
    monkeypatch.setattr(mesh, "as_iface", lambda obj, _name: obj)
    monkeypatch.setattr(mesh, "_save_3dxml", lambda md, out: True)
    monkeypatch.setattr(trimesh, "load",
                        lambda _f: trimesh.creation.box((10.0, 10.0, 10.0)))
    top = _file(tmp_path, "robot\\top.SLDASM")
    # one session file of one name, in two virtual parents
    temp = _file(tmp_path, "Temp\\swx1111\\IC~~\\plate.SLDPRT")
    meshes = tmp_path / "meshes"
    meshes.mkdir()
    by_path = {}
    keys = []
    for parent in ("arm", "leg"):
        owner = swcom.component_identity(
            _file(tmp_path, f"Temp\\swx1111\\VC~~\\{parent}^top.SLDASM"), top)
        assert mesh._compose_from_parts(
            _App(), _Assembly(_Placed(temp)), owner,
            str(meshes / f"{parent}.glb"),
            meshes_dir=str(meshes), by_path=by_path)
        # what extract_components names the child of this sub-assembly
        keys.append(mesh._mkey(swcom.component_identity(temp, owner), None))
    assert keys[0] != keys[1]
    assert set(by_path) == set(keys)


# ------------------------------------------- kept mate features of a document

class _Config:
    def __init__(self, doc):
        self._doc = doc

    @property
    def Name(self):
        return self._doc.shown


class _Shown:
    def __init__(self):
        self.shown = "A"

    def GetPathName(self):
        return "C:\\robot\\top.SLDASM"

    def GetActiveConfiguration(self):
        return _Config(self)

    def ShowConfiguration2(self, name):
        self.shown = name
        return True


def test_showing_a_configuration_drops_what_was_kept(monkeypatch):
    monkeypatch.setattr(swcom, "as_iface", lambda obj, _name: obj)
    doc = _Shown()
    walks = []

    def read(d):
        walks.append(d.shown)
        return [object()]

    with swcom.extraction_scope():
        first = swcom.per_document(doc, "mate_features", read)
        assert swcom.per_document(doc, "mate_features", read) is first
        swcom.show_configuration(doc, "B")
        swcom.show_configuration(doc, "A")
        # rebuilt in between: what was read in A before is not handed out
        assert swcom.per_document(doc, "mate_features", read) is not first
    assert walks == ["A", "A"]


def test_configurations_are_shown_only_through_show_configuration():
    """``show_configuration`` drops what was kept for the document; a
    ``ShowConfiguration2`` called anywhere else would keep stale objects."""
    found = []
    for path in PKG.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if (isinstance(node, ast.Attribute)
                        and node.attr == "ShowConfiguration2"):
                    found.append((path.relative_to(PKG).as_posix(), fn.name))
    assert set(found) == {("exporter/swcom.py", "show_configuration")}
