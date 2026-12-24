"""A mesh that cannot be written stops the extraction; a part without geometry
does not.

Each place that catches a failed mesh export asks ``mesh.export_failed``.
These tests drive those places with a fake SolidWorks SaveAs on small
made-up parts (``base``, ``arm``, ``plate``).  The refusal is made by the
fake (and a fake folder probe), not by file permissions, so the tests also
hold when run as root or on Windows.
"""
import os
import sys
import types

import pytest

from sw2robot.exporter import export, extract, mesh, write_failure
from sw2robot.exporter.write_failure import OutputNotWritten


class _Ext:
    """A SaveAs that writes a real mesh, refuses, or writes nothing."""

    def __init__(self, mode):
        self.mode = mode

    def SaveAs(self, path, *_a):
        if self.mode == "refuse":
            raise PermissionError(13, "Access is denied", path)
        if self.mode == "false":
            return False
        with open(path, "wb") as f:
            f.write(b"<3dxml/>" + b" " * (mesh._MIN_MESH_BYTES + 10))
        return True


class _Doc:
    def __init__(self, mode, children=()):
        self.Extension = _Ext(mode)
        self._children = list(children)

    def GetComponents(self, _top):
        return self._children

    def GetTitle(self):
        return "doc"


class _App:
    def CloseDoc(self, _title):
        pass


def _comp(name, part_path, subassembly=False):
    return types.SimpleNamespace(name=name, link_name=name,
                                 part_path=part_path, configuration=None,
                                 is_subassembly=subassembly, mesh_file=None)


def _part(tmp_path, name):
    p = tmp_path / "cad" / f"{name}.SLDPRT"
    p.parent.mkdir(exist_ok=True)
    p.write_bytes(b"")
    return str(p)


@pytest.fixture
def fake_sw(monkeypatch):
    """SaveAs mode per part file, opened by ``_open_doc``."""
    modes = {}
    monkeypatch.setattr(mesh, "as_iface", lambda obj, _iface: obj)
    monkeypatch.setattr(export, "as_iface", lambda obj, _iface: obj)
    monkeypatch.setattr(mesh, "_open_doc",
                        lambda _app, path: _Doc(modes[os.path.basename(path)]))
    return modes


def _unwritable(monkeypatch):
    monkeypatch.setattr(write_failure, "folder_write_error",
                        lambda _f: PermissionError(13, "Access is denied"))


# ------------------------------------------------------- export_part_mesh
def test_a_refused_part_mesh_stops(tmp_path, fake_sw):
    comp = _comp("base", _part(tmp_path, "base"))
    with pytest.raises(OutputNotWritten) as e:
        mesh.export_part_mesh(_Doc("refuse"), comp, str(tmp_path / "meshes"))
    assert "base.3dxml" in str(e.value)
    assert "Access is denied" in str(e.value)


def test_a_false_save_into_an_unwritable_folder_stops(tmp_path, fake_sw,
                                                      monkeypatch):
    _unwritable(monkeypatch)
    comp = _comp("arm", _part(tmp_path, "arm"))
    with pytest.raises(OutputNotWritten) as e:
        mesh.export_part_mesh(_Doc("false"), comp, str(tmp_path / "meshes"))
    assert "arm.3dxml" in str(e.value)
    assert "Access is denied" in str(e.value)


def test_a_part_without_geometry_goes_on(tmp_path, fake_sw):
    comp = _comp("plate", _part(tmp_path, "plate"))
    assert mesh.export_part_mesh(_Doc("false"), comp,
                                 str(tmp_path / "meshes")) == 0
    assert comp.mesh_file is None


def test_a_written_part_mesh_is_kept(tmp_path, fake_sw):
    comp = _comp("base", _part(tmp_path, "base"))
    assert mesh.export_part_mesh(_Doc("ok"), comp,
                                 str(tmp_path / "meshes")) == 1
    assert comp.mesh_file == "meshes/base.3dxml"


# ---------------------------------------------- export_meshes (by opening)
def test_a_refused_assembly_part_mesh_stops(tmp_path, fake_sw):
    fake_sw.update({"base.SLDPRT": "ok", "arm.SLDPRT": "refuse"})
    comps = [_comp("base", _part(tmp_path, "base")),
             _comp("arm", _part(tmp_path, "arm"))]
    with pytest.raises(OutputNotWritten):
        mesh.export_meshes(_App(), _Doc("ok"), comps, str(tmp_path / "meshes"))


def test_a_false_save_in_an_assembly_into_unwritable_folder_stops(
        tmp_path, fake_sw, monkeypatch):
    _unwritable(monkeypatch)
    fake_sw.update({"arm.SLDPRT": "false"})
    comps = [_comp("arm", _part(tmp_path, "arm"))]
    with pytest.raises(OutputNotWritten):
        mesh.export_meshes(_App(), _Doc("ok"), comps, str(tmp_path / "meshes"))


def test_assembly_parts_without_geometry_go_on(tmp_path, fake_sw):
    fake_sw.update({"base.SLDPRT": "ok", "plate.SLDPRT": "false"})
    comps = [_comp("base", _part(tmp_path, "base")),
             _comp("plate", _part(tmp_path, "plate"))]
    assert mesh.export_meshes(_App(), _Doc("ok"), comps,
                              str(tmp_path / "meshes")) == 1
    assert comps[0].mesh_file == "meshes/base.3dxml"
    assert comps[1].mesh_file is None


# --------------------------------------------------- sub-assembly meshes
def test_a_refused_subassembly_child_mesh_stops(tmp_path, fake_sw):
    fake_sw.update({"arm.SLDPRT": "refuse"})
    child = _comp("arm", _part(tmp_path, "arm"))
    subgraphs = {str(tmp_path / "cad" / "leg.SLDASM"): ([child], {}, "arm")}
    with pytest.raises(OutputNotWritten):
        mesh.export_subgraph_meshes(_App(), subgraphs,
                                    str(tmp_path / "meshes"))


class _Child:
    """A component of a sub-assembly, as the compose walk reads it."""

    def __init__(self, path, doc):
        self._path, self._doc = path, doc

    def GetSuppression(self):
        return 2

    def GetPathName(self):
        return self._path

    def GetModelDoc2(self):
        return self._doc

    ReferencedConfiguration = None
    Transform2 = None


def test_a_refused_part_while_composing_stops(tmp_path, fake_sw):
    arm = _part(tmp_path, "arm")
    sub = _Doc("false", children=[_Child(arm, _Doc("refuse"))])
    with pytest.raises(OutputNotWritten):
        mesh._compose_from_parts(_App(), sub, str(tmp_path / "leg.SLDASM"),
                                 str(tmp_path / "meshes" / "leg.glb"))


# ------------------------------------------------- whole-assembly SaveAs
def test_a_refused_assembly_mesh_stops(tmp_path, fake_sw):
    whole = str(tmp_path / "robot_assembly.3dxml")
    with pytest.raises(OutputNotWritten):
        export._save_assembly_mesh(_Doc("refuse"), whole, "robot.SLDASM",
                                   print)


def test_a_false_assembly_save_into_unwritable_folder_stops(
        tmp_path, fake_sw, monkeypatch):
    _unwritable(monkeypatch)
    whole = str(tmp_path / "robot_assembly.3dxml")
    with pytest.raises(OutputNotWritten):
        export._save_assembly_mesh(_Doc("false"), whole, "robot.SLDASM",
                                   print)


def test_an_empty_assembly_mesh_goes_on(tmp_path, fake_sw):
    whole = str(tmp_path / "robot_assembly.3dxml")
    assert export._save_assembly_mesh(_Doc("false"), whole, "robot.SLDASM",
                                      print) is None


# --------------------------------------------------------- probe, CLI, end
def test_the_folder_probe_tries_a_file(tmp_path):
    assert write_failure.folder_write_error(str(tmp_path)) is None
    missing = write_failure.folder_write_error(str(tmp_path / "missing"))
    assert isinstance(missing, FileNotFoundError)
    assert list(tmp_path.iterdir()) == []


def test_the_probe_gives_up_after_one_try_on_windows(tmp_path, monkeypatch):
    """A folder whose ACL denies writes: Windows raises PermissionError,
    and os.access, which ignores ACLs, says it is writable -- where
    tempfile.mkstemp tries the next name, up to TMP_MAX times."""
    tries = []

    def refused(path, *_a):
        tries.append(path)
        if len(tries) > 3:
            raise AssertionError("the probe tried again")
        raise PermissionError(13, "Access is denied", path)

    monkeypatch.setattr(os, "open", refused)
    monkeypatch.setattr(os, "access", lambda *_a, **_k: True)
    monkeypatch.setattr(os, "name", "nt")
    error = write_failure.folder_write_error(str(tmp_path))
    monkeypatch.undo()
    assert isinstance(error, PermissionError) and len(tries) == 1


def test_a_full_disk_is_found_by_writing(tmp_path, fake_sw, monkeypatch):
    """An empty file can still be made on a full disk; its bytes cannot."""
    real_open = open

    class _Full:
        def __init__(self, fd, *_a):
            self._f = real_open(fd, "wb")

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            self._f.close()

        def write(self, _data):
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(write_failure, "open", _Full, raising=False)
    error = write_failure.folder_write_error(str(tmp_path))
    assert error is not None and error.errno == 28
    assert list(tmp_path.iterdir()) == []
    whole = str(tmp_path / "robot_assembly.3dxml")
    with pytest.raises(OutputNotWritten) as e:
        export._save_assembly_mesh(_Doc("false"), whole, "robot.SLDASM",
                                   print)
    assert "No space left on device" in str(e.value)


def test_no_temporary_file_is_made_in_a_chosen_folder_by_tempfile():
    """tempfile's makers retry on Windows for as long as os.access says yes;
    in a package (or any folder given as ``dir=``) use write_failure's."""
    import ast
    import pathlib

    import sw2robot

    makers = {"mkstemp", "mkdtemp", "NamedTemporaryFile",
              "TemporaryDirectory", "TemporaryFile", "SpooledTemporaryFile"}
    found = []
    root = pathlib.Path(sw2robot.__file__).parent
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "attr", getattr(node.func, "id", None))
            if name in makers and any(k.arg == "dir" for k in node.keywords):
                found.append(f"{path.relative_to(root)}:{node.lineno}")
    assert found == []


def test_a_temporary_folder_is_made_once_and_removed(tmp_path):
    with write_failure.temporary_folder(str(tmp_path), prefix=".x_") as d:
        assert os.path.isdir(d) and os.path.dirname(d) == str(tmp_path)
        open(os.path.join(d, "f"), "wb").close()
    assert list(tmp_path.iterdir()) == []


def test_the_extract_command_fails_on_a_refused_write(monkeypatch, capsys):
    def refused(*_a, **_k):
        raise OutputNotWritten("mesh export", "meshes/arm.3dxml",
                               PermissionError(13, "Access is denied"))

    monkeypatch.setattr(extract, "extract", refused)
    monkeypatch.setattr(sys, "argv", ["extract", "robot.SLDASM"])
    assert extract.main() == 1
    err = capsys.readouterr().err
    assert "meshes/arm.3dxml" in err and "Access is denied" in err


def test_parts_without_mesh_are_named_at_the_end(tmp_path, capsys):
    from sw2robot.exporter.state import GraphState
    eye = [1.0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    graph = GraphState.model_validate({
        "robot_name": "robot", "source_assembly": "robot.SLDASM",
        "components": [
            {"name": "base-1", "link_name": "base", "part_path": "base.SLDPRT",
             "world": eye, "mesh_file": "meshes/base.3dxml"},
            {"name": "plate-1", "link_name": "plate",
             "part_path": "plate.SLDPRT", "world": eye}]})
    graph.save(str(tmp_path / export.GRAPH_FILE))
    export._report_parts_without_mesh(str(tmp_path))
    out = capsys.readouterr().out
    assert "1 part(s) have no mesh" in out and "plate-1" in out
    assert "the log above says why" in out and "geometry" not in out
    assert "base-1" not in out


def test_the_sweep_writes_its_urdf_copy_beside_the_urdf(tmp_path):
    from sw2robot.editor._autolimits_cli import _fast_urdf

    (tmp_path / "urdf").mkdir()
    (tmp_path / "meshes").mkdir()
    (tmp_path / "meshes" / "base.3dxml.glb").write_bytes(b"glb")
    urdf = tmp_path / "urdf" / "robot.urdf"
    urdf.write_text('<mesh filename="../meshes/base.3dxml"/>', encoding="utf-8")
    path, is_temp = _fast_urdf(str(urdf))
    assert is_temp and os.path.dirname(path) == str(urdf.parent)
    with open(path, encoding="utf-8") as f:
        assert 'filename="../meshes/base.3dxml.glb"' in f.read()
