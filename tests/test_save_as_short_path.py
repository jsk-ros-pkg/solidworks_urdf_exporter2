"""SolidWorks' SaveAs writes at a short path of ours (mesh.save_as_into), and
the finished file is put in place in the package, however long its path.

The SaveAs here is a fake that, like SolidWorks, writes nothing at a path
over its limit (256 characters there).  The system temp folder is a short
folder of the test's.  A "long" package path is one over that limit, which
the tests lower to below a package folder every system can make, and over
Python's (a fake file system limit, ``path_limit``).
"""
import ast
import errno
import logging
import os
import pathlib
import shutil
import tempfile

import path_limit
import pytest

from sw2robot import _cached_file
from sw2robot.exporter import export, mesh, write_failure
from sw2robot.exporter.write_failure import OutputNotWritten

BODY = b"<3dxml/>" + bytes(range(256)) * 16


class _Ext:
    """A SaveAs that writes ``BODY`` only at paths of up to ``limit``
    characters, and returns False (as SolidWorks does) at longer ones."""

    limit = 256

    def __init__(self):
        self.saved = []

    def SaveAs(self, path, *_a):
        self.saved.append(path)
        if len(path) > self.limit:
            return False
        with open(path, "wb") as f:
            f.write(BODY)
        return True

    def GetRenderMaterials2(self, _option, _names):
        """A part without a texture."""
        return None


class _Doc:
    def __init__(self):
        self.Extension = _Ext()


@pytest.fixture(autouse=True)
def short_temp(tmp_path, monkeypatch):
    """The system temp folder, short; and no COM."""
    temp = tmp_path / "t"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    monkeypatch.setattr(mesh, "as_iface", lambda obj, _iface: obj)
    monkeypatch.setattr(export, "as_iface", lambda obj, _iface: obj)
    yield temp
    assert list(temp.iterdir()) == []      # our temp folder is always removed
    mesh._TEXTURES_OF.clear()


def _long_folder(tmp_path, monkeypatch):
    """A folder in ``tmp_path`` whose files' paths are longer than the fake
    SaveAs writes at (its limit is lowered below them; the folder stays
    short enough for every system)."""
    d = os.path.join(str(tmp_path / "pkg"), "plate_" * 6, "plate_" * 6)
    os.makedirs(d)
    monkeypatch.setattr(_Ext, "limit", len(d) - 1)
    return d


def test_a_part_mesh_at_a_long_path_is_written(tmp_path, monkeypatch):
    out = os.path.join(_long_folder(tmp_path, monkeypatch), "base.3dxml")
    assert len(out) > _Ext.limit
    doc = _Doc()
    assert mesh._save_3dxml(doc, out) is True
    with open(out, "rb") as f:
        assert f.read() == BODY
    (short,) = doc.Extension.saved
    assert len(short) <= _Ext.limit
    assert os.path.basename(short) == "~sw2robot.3dxml"
    assert os.listdir(os.path.dirname(out)) == ["base.3dxml"]


def test_the_assembly_mesh_at_a_long_path_is_written(tmp_path, monkeypatch):
    whole = os.path.join(_long_folder(tmp_path, monkeypatch),
                         "arm_assembly.3dxml")
    doc = _Doc()
    assert export._save_assembly_mesh(doc, whole, "arm.SLDASM",
                                      print) == "arm_assembly.3dxml"
    with open(whole, "rb") as f:
        assert f.read() == BODY
    assert doc.Extension.saved
    assert all(len(p) <= _Ext.limit for p in doc.Extension.saved)


def test_a_normal_export_keeps_its_name_and_bytes(tmp_path):
    meshes = tmp_path / "meshes"
    out = mesh.mesh_out_path(str(meshes), "arm")
    assert out == os.path.join(str(meshes), "arm.3dxml")
    assert mesh._save_3dxml(_Doc(), out) is True
    with open(out, "rb") as f:
        assert f.read() == BODY
    assert os.listdir(meshes) == ["arm.3dxml"]


def test_a_temp_folder_on_another_drive_is_copied_over(tmp_path, short_temp,
                                                       monkeypatch):
    real = os.replace

    def replace(src, dst):
        # os.replace between two drives: WinError 17 / EXDEV
        if (str(short_temp) in os.fspath(src)) != (
                str(short_temp) in os.fspath(dst)):
            e = OSError(errno.EXDEV, "Invalid cross-device link")
            e.winerror = 17
            raise e
        real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    out = os.path.join(_long_folder(tmp_path, monkeypatch), "plate.3dxml")
    assert mesh._save_3dxml(_Doc(), out) is True
    with open(out, "rb") as f:
        assert f.read() == BODY
    assert os.listdir(os.path.dirname(out)) == ["plate.3dxml"]


def test_a_refused_package_folder_stops_naming_the_target(tmp_path):
    blocker = tmp_path / "arm"
    blocker.write_bytes(b"")              # a file where the folder should be
    out = str(blocker / "meshes" / "base.3dxml")
    with pytest.raises(OutputNotWritten) as e:
        mesh._save_3dxml(_Doc(), out)
    assert e.value.path == out


def test_a_full_disk_on_copy_stops(tmp_path, monkeypatch):
    def full(_src, _dst):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(mesh.shutil, "copyfile", full)
    out = str(tmp_path / "meshes" / "base.3dxml")
    with pytest.raises(OutputNotWritten) as e:
        export._save_assembly_mesh(_Doc(), out, "base.SLDASM", print)
    assert e.value.path == out and "No space left" in str(e.value)
    assert not os.path.exists(out)


def test_a_target_too_long_for_python_says_what_helps(tmp_path, monkeypatch):
    out = os.path.join(_long_folder(tmp_path, monkeypatch), "arm.3dxml")
    path_limit.limit(monkeypatch, len(out) - 1)
    with pytest.raises(OutputNotWritten) as e:
        mesh._save_3dxml(_Doc(), out)
    assert e.value.path == out
    assert "shorter output folder" in str(e.value)
    assert "LongPathsEnabled" in str(e.value)


def test_a_temporary_file_too_long_says_what_helps(tmp_path, monkeypatch):
    """The target fits, the temporary file beside it (longer than a short
    name) does not: the hint looks at the path that failed."""
    out = os.path.join(_long_folder(tmp_path, monkeypatch), "arm.3dxml")
    tmp = _cached_file.temp_path(out)
    assert len(tmp) > len(out)
    path_limit.limit(monkeypatch, len(out))
    with pytest.raises(OutputNotWritten) as e:
        mesh._save_3dxml(_Doc(), out)
    assert e.value.path == out
    assert f"the path is {len(tmp)} characters" in str(e.value)
    assert "LongPathsEnabled" in str(e.value)


def test_no_geometry_at_a_short_path_goes_on(tmp_path, monkeypatch):
    class Empty(_Ext):
        def SaveAs(self, path, *_a):
            self.saved.append(path)
            return False

    doc = _Doc()
    doc.Extension = Empty()
    out = os.path.join(_long_folder(tmp_path, monkeypatch), "plate.3dxml")
    assert mesh._save_3dxml(doc, out) is False
    assert export._save_assembly_mesh(doc, out, "plate.SLDASM", print) is None
    assert not os.path.exists(out)


def test_a_temp_folder_too_long_for_save_as_stops(tmp_path, monkeypatch):
    temp = str(tmp_path / "long_temp")
    os.makedirs(temp)
    monkeypatch.setattr(tempfile, "tempdir", temp)
    # SolidWorks' limit, lowered below the temp folder every system can make
    monkeypatch.setattr(mesh, "_SAVE_AS_MAX_PATH", len(temp) + 5)
    doc = _Doc()
    with pytest.raises(OutputNotWritten) as e:
        mesh._save_3dxml(doc, str(tmp_path / "base.3dxml"))
    assert "TEMP" in str(e.value) and doc.Extension.saved == []
    assert os.listdir(temp) == []


def test_a_save_as_that_dies_leaves_nothing(tmp_path, short_temp):
    class Dies(_Ext):
        def SaveAs(self, path, *_a):
            with open(path, "wb") as f:
                f.write(b"half")
            raise OSError("SolidWorks went away")

    doc = _Doc()
    doc.Extension = Dies()
    out = str(tmp_path / "meshes" / "arm.3dxml")
    with pytest.raises(OSError):
        mesh._save_3dxml(doc, out)
    assert not os.path.exists(out)


# ------------------------------------------------ the limit names are cut to
def test_only_windows_has_windows_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(write_failure, "_long_paths_enabled", lambda: False)
    monkeypatch.setattr(write_failure.sys, "platform", "linux")
    monkeypatch.setattr(os, "pathconf", lambda _p, _name: 4096,
                        raising=False)
    assert write_failure.longest_path() == 4095
    # a folder too long only for Windows is not refused ...
    deep = os.path.join(str(tmp_path), "d" * 200, "e" * 60)
    write_failure.check_room(deep, [os.path.join(deep, "r.urdf")], "build")
    # ... and mesh names are cut as on Windows, so they are the same there
    assert write_failure.longest_mesh_path() == 259


def test_the_limit_asks_whether_long_paths_are_on(monkeypatch):
    monkeypatch.setattr(write_failure.sys, "platform", "win32")
    monkeypatch.setattr(write_failure, "_long_paths_enabled", lambda: False)
    assert write_failure.longest_path() == write_failure.CLASSIC_MAX_PATH == 259
    monkeypatch.setattr(write_failure, "_long_paths_enabled", lambda: True)
    assert write_failure.longest_path() == write_failure.LONG_MAX_PATH


def test_names_under_long_paths_are_cut_to_one_file_name(tmp_path,
                                                         monkeypatch):
    monkeypatch.setattr(write_failure.sys, "platform", "win32")
    monkeypatch.setattr(write_failure, "_long_paths_enabled", lambda: True)
    meshes = str(tmp_path / "meshes")
    assert mesh.mesh_out_path(meshes, "arm") == os.path.join(meshes,
                                                            "arm.3dxml")
    out = mesh.mesh_out_path(meshes, "arm_" * 100)
    assert len(os.path.basename(out)) == mesh._MAX_NAME
    assert out == mesh.mesh_out_path(meshes, "arm_" * 100)   # stable


# ------------------------------- removing our temp folder is only cleanup
# On Windows, removing the temp folder fails (WinError 32) while another
# program still holds the file just written: a virus scanner, the search
# indexer, SolidWorks itself.  That must never change what a save returns or
# raises.

class _Dead(Exception):
    """What a SaveAs raises when SolidWorks died (not an OSError)."""


def _refuse_removal(monkeypatch, times):
    """Make removing a folder fail ``times`` times (None: always) with
    Windows' sharing violation; return the folders tried."""
    real = shutil.rmtree
    tried = []

    def rmtree(path, *a, **kw):
        tried.append(path)
        if times is None or len(tried) <= times:
            e = PermissionError(errno.EACCES, "The process cannot access "
                                "the file because it is being used by "
                                "another process", str(path))
            e.winerror = 32
            raise e
        real(path, *a, **kw)

    monkeypatch.setattr(_cached_file, "REPLACE_WAIT_S", 0.0)
    monkeypatch.setattr(shutil, "rmtree", rmtree)
    return tried


def _left(temp, caplog):
    """The folders left in ``temp``, removed now; and the warnings."""
    left = sorted(temp.iterdir())
    for d in left:
        _real_rmtree(d)
    warnings = [r.getMessage() for r in caplog.records
                if r.levelno == logging.WARNING]
    return left, warnings


_real_rmtree = shutil.rmtree


def _good(tmp_path):
    out = str(tmp_path / "meshes" / "base.3dxml")
    assert mesh._save_3dxml(_Doc(), out) is True
    with open(out, "rb") as f:
        assert f.read() == BODY
    whole = str(tmp_path / "meshes" / "arm_assembly.3dxml")
    assert export._save_assembly_mesh(_Doc(), whole, "arm.SLDASM",
                                      print) == "arm_assembly.3dxml"
    with open(whole, "rb") as f:
        assert f.read() == BODY


def _no_geometry(tmp_path):
    class Empty(_Ext):
        def SaveAs(self, path, *_a):
            return False

    doc = _Doc()
    doc.Extension = Empty()
    out = str(tmp_path / "meshes" / "plate.3dxml")
    os.makedirs(os.path.dirname(out))
    assert mesh._save_3dxml(doc, out) is False
    assert export._save_assembly_mesh(doc, out, "plate.SLDASM",
                                      print) is None
    assert not os.path.exists(out)


def _died(tmp_path):
    raised = _Dead("SolidWorks went away")

    class Dies(_Ext):
        def SaveAs(self, path, *_a):
            with open(path, "wb") as f:
                f.write(b"half")
            raise raised

    doc = _Doc()
    doc.Extension = Dies()
    out = str(tmp_path / "meshes" / "arm.3dxml")
    with pytest.raises(_Dead) as e:
        mesh._save_3dxml(doc, out)
    assert e.value is raised
    assert not os.path.exists(out)


def _refused_target(tmp_path):
    blocker = tmp_path / "arm"
    blocker.write_bytes(b"")              # a file where the folder should be
    out = str(blocker / "meshes" / "base.3dxml")
    with pytest.raises(OutputNotWritten) as e:
        mesh._save_3dxml(_Doc(), out)
    assert e.value.path == out
    assert not isinstance(e.value.reason, PermissionError)


CASES = [_good, _no_geometry, _died, _refused_target]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.__name__)
def test_a_removal_refused_once_is_retried(case, tmp_path, short_temp,
                                           monkeypatch, caplog):
    tried = _refuse_removal(monkeypatch, 1)
    case(tmp_path)
    assert tried                          # it was refused, and tried again
    assert _left(short_temp, caplog) == ([], [])


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.__name__)
def test_a_removal_always_refused_changes_no_result(case, tmp_path,
                                                    short_temp, monkeypatch,
                                                    caplog):
    tried = _refuse_removal(monkeypatch, None)
    case(tmp_path)
    left, warnings = _left(short_temp, caplog)
    saves = len(left)
    assert saves and all(d.name.startswith("sw2robot_") for d in left)
    # retried like a refused replace, then reported once per folder, naming it
    assert len(tried) == saves * _cached_file.REPLACE_ATTEMPTS
    assert len(warnings) == saves
    assert all(sum(str(d) in w for w in warnings) == 1 for d in left)


def test_a_package_temporary_folder_left_changes_no_result(tmp_path,
                                                           monkeypatch,
                                                           caplog):
    pkg = tmp_path / "arm"
    pkg.mkdir()
    _refuse_removal(monkeypatch, None)
    raised = ValueError("cannot activate configuration 'arm'")
    with pytest.raises(ValueError) as e:
        with write_failure.temporary_folder(str(pkg), ".sw2robot_"):
            raise raised
    assert e.value is raised
    (left,) = list(pkg.iterdir())
    _real_rmtree(left)
    assert [r.getMessage() for r in caplog.records
            if str(left) in r.getMessage()]


def test_no_folder_is_removed_by_a_bare_rmtree():
    """A bare ``shutil.rmtree`` in cleanup raises when Windows refuses and
    replaces the result; temporary folders go through
    ``_cached_file.remove_folder`` (or ``ignore_errors=True`` where nothing
    is to be reported)."""
    pkg = pathlib.Path(mesh.__file__).resolve().parents[1]
    found = []
    for path in sorted(pkg.rglob("*.py")):
        rel = path.relative_to(pkg).as_posix()
        if rel == "_cached_file.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "rmtree"
                    and not any(k.arg in ("ignore_errors", "onerror",
                                          "onexc") for k in node.keywords)):
                found.append(f"{rel}:{node.lineno}")
    assert found == []
