"""Every cached or shared file is put in place by ``sw2robot._cached_file``.

Each place that wrote such a file by hand handled the lock, the temporary
name and the cleanup in its own way: a manifest update could be lost, a
conversion ran twice, a failed export left its temporary file behind.  These
tests drive the places on small made-up meshes (``base``, ``arm``,
``plate``), and one test fails when a new place calls ``os.replace`` itself.
"""
import ast
import json
import os
import pathlib
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from sw2robot import _cached_file
from sw2robot.exporter import (
    collision,
    mesh,
    ros_collision,
    ros_export,
    ros_mesh,
    write_failure,
)

PKG = pathlib.Path(__file__).resolve().parents[1] / "sw2robot"

# the places that may move files themselves, and why
ALLOWED = {
    # the program's own updater: swaps the running exe / app bundle and rolls
    # the swap back; not a cache, and it must work across volumes
    "editor/update.py": "self-updater",
    # installs a copy of the running exe as the canonical one (same reason)
    "editor/webserver.py": "installs the running exe",
    # puts a whole downloaded folder in place, not a file
    "editor/vendor_fetch.py": "replaces a folder",
}


def _moves(tree):
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("replace", "rename")
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "os"):
            yield node.lineno


def test_no_file_is_put_in_place_outside_the_helper():
    found = []
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(PKG).as_posix()
        if rel == "_cached_file.py" or rel in ALLOWED:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found += [f"{rel}:{line}" for line in _moves(tree)]
    assert found == [], (
        "put files in place through sw2robot._cached_file "
        "(make_once / replace_file), not os.replace")


def test_the_allowed_places_still_move_files():
    # an entry that no longer moves anything is dropped from the list
    for rel in ALLOWED:
        tree = ast.parse((PKG / rel).read_text(encoding="utf-8"))
        assert list(_moves(tree)), rel


def _leftovers(folder):
    return sorted(p.name for p in pathlib.Path(folder).iterdir()
                  if p.name.startswith(".") or p.name.endswith(".tmp"))


# ------------------------------------------------------- made once, whole
def test_two_threads_asking_for_one_hull_make_it_once(tmp_path, monkeypatch):
    src = tmp_path / "arm.stl"
    src.write_bytes(b"arm source")
    payload = b"solid hull" + bytes(range(256)) * 32
    calls = []

    def slow_hull(_src):
        calls.append(1)
        time.sleep(0.2)
        return [payload]

    monkeypatch.setattr(ros_collision, "_hull_part_stls", slow_hull)
    with ThreadPoolExecutor(2) as ex:
        got = list(ex.map(
            lambda _: collision._hull_parts(str(src), str(tmp_path / "c")),
            range(2)))
    assert got == [[payload], [payload]]
    assert len(calls) == 1
    assert _leftovers(tmp_path / "c" / "hull") == []


def test_two_threads_asking_for_one_conversion_run_it_once(tmp_path,
                                                          monkeypatch):
    src = tmp_path / "plate.stl"
    src.write_bytes(b"plate source")
    payload = b"glTF" + bytes(range(256)) * 32
    calls = []

    def slow_convert(_src, **_kw):
        calls.append(1)
        time.sleep(0.2)
        return payload

    monkeypatch.setitem(ros_export._CONVERT, "glb", slow_convert)
    cache = ros_export._MeshCache(str(tmp_path / "cache"))
    monkeypatch.setattr(cache, "copy", lambda _src: None)
    with ThreadPoolExecutor(2) as ex:
        got = list(ex.map(
            lambda _: cache.convert(str(src), "glb", None, None), range(2)))
    assert got == [payload, payload]
    assert len(calls) == 1
    assert _leftovers(tmp_path / "cache") == []


def test_two_threads_asking_for_one_decomposition_run_it_once(tmp_path,
                                                             monkeypatch):
    trimesh = pytest.importorskip("trimesh")
    src = tmp_path / "base.stl"
    src.write_bytes(b"base source")
    calls = []

    def slow_decomposition(_mesh, _quality, **_kw):
        calls.append(1)
        time.sleep(0.2)
        return [trimesh.creation.box(), trimesh.creation.icosphere()]

    monkeypatch.setattr(ros_mesh, "_load_mesh_metres", lambda _src: None)
    monkeypatch.setattr(ros_collision, "convex_decomposition", slow_decomposition)
    quality = next(iter(ros_export.COACD_PRESETS))
    with ThreadPoolExecutor(2) as ex:
        got = list(ex.map(lambda _: ros_export._coacd_part_stls(
            str(src), quality, str(tmp_path / "c")), range(2)))
    assert len(calls) == 1
    assert len(got[0]) == 2 and got[0] == got[1]
    (part_dir,) = (tmp_path / "c").iterdir()
    assert sorted(p.name for p in part_dir.iterdir()) == [
        "part_0.stl", "part_1.stl", "parts.json"]


# --------------------------------------------- a failed write leaves nothing
def test_a_failed_replace_leaves_the_old_file_and_no_temp(tmp_path):
    path = tmp_path / "arm.glb"
    path.write_bytes(b"old")

    def half(tmp):
        with open(tmp, "wb") as f:
            f.write(b"half")
        raise RuntimeError("export failed")

    with pytest.raises(RuntimeError):
        _cached_file.replace_file(str(path), half)
    with pytest.raises(RuntimeError):
        _cached_file.replace_file(str(path), half, tmp_name="~arm.3dxml")
    assert path.read_bytes() == b"old"
    assert _leftovers(tmp_path) == []


def test_a_failed_save_as_leaves_no_half_file(tmp_path, monkeypatch):
    monkeypatch.setattr(mesh, "as_iface", lambda obj, _iface: obj)
    seen = []

    class Ext:
        def SaveAs(self, path, *_a):
            seen.append(os.path.basename(path))
            with open(path, "wb") as f:
                f.write(b"x" * 10)
            raise OSError("SolidWorks went away")

    class Doc:
        Extension = Ext()

    out = tmp_path / "plate.3dxml"
    with pytest.raises(OSError):
        mesh._save_3dxml(Doc(), str(out))
    # SaveAs writes a name it accepts, whose stem the header stamping replaces
    assert seen == [mesh._TEMP_TITLE.decode() + ".3dxml"]
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []


def test_a_too_small_composed_part_is_not_kept(tmp_path):
    out = tmp_path / "arm.glb"
    write = mesh._keep_if_big(lambda tmp: open(tmp, "wb").write(b"tiny"), 500)
    with pytest.raises(mesh._Rejected):
        _cached_file.replace_file(str(out), write)
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------ read-modify-write loses nothing
def test_parallel_manifest_records_lose_no_entry(tmp_path, monkeypatch):
    real_load = mesh._manifest_load

    def slow_load(meshes_dir):
        man = real_load(meshes_dir)
        time.sleep(0.02)                 # widen the read-modify-write window
        return man

    monkeypatch.setattr(mesh, "_manifest_load", slow_load)
    names = [f"{stem}_{i}.3dxml" for i in range(6)
             for stem in ("base", "arm", "plate")]
    start = threading.Barrier(len(names), timeout=10)

    def record(name):
        start.wait()
        mesh._manifest_record(str(tmp_path), str(tmp_path / name),
                              name.replace(".3dxml", ".SLDPRT"), None,
                              textures=[])

    with ThreadPoolExecutor(len(names)) as ex:
        list(ex.map(record, names))
    with open(tmp_path / mesh._CACHE_MANIFEST, encoding="utf-8") as f:
        assert sorted(json.load(f)) == sorted(names)
    assert _leftovers(tmp_path) == []


# ------------------------------------- Windows: MAX_PATH and refused replaces
def _structure_3dxml(path):
    """A small 3DXML whose structure names one part twice (so the part-name
    fix rewrites it) and that is big enough to be kept."""
    import zipfile

    tree = (b'<?xml version="1.0" encoding="UTF-8"?>'
            b'<Model_3dxml xmlns="http://www.3ds.com/xsd/3DXML"><Header>'
            b'<Title>~sw2robot</Title></Header><ProductStructure root="1">'
            b'<Reference3D id="1" name="plate"/>'
            b'<Reference3D id="2" name="plate"/></ProductStructure>'
            b'</Model_3dxml>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("Manifest.xml",
                   b"<Manifest><Root>Tree.3dxml</Root></Manifest>")
        z.writestr("Tree.3dxml", tree)
        z.writestr("Part_1.3DRep", bytes(range(256)) * 16)


@pytest.fixture
def paths_seen(monkeypatch):
    """Every path ``os.replace`` is handed."""
    seen = []
    real = os.replace

    def spy(src, dst):
        seen.extend([os.fspath(src), os.fspath(dst)])
        real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    return seen


@pytest.fixture
def classic_max_path(monkeypatch):
    """Windows without long paths, where the whole path is what cuts a mesh
    name; with them on, the name's own limit does."""
    monkeypatch.setattr(write_failure, "_long_paths_enabled", lambda: False)


@pytest.mark.parametrize("ext", [".3dxml", ".glb", ".stl"])
def test_temporary_paths_of_a_max_path_target_are_not_longer(
        tmp_path, classic_max_path, paths_seen, ext):
    out = mesh.mesh_out_path(str(tmp_path / "meshes"), "arm_" * 80, ext)
    # shortened to exactly the limit
    assert len(out) == write_failure.longest_mesh_path()
    written = []

    def write(tmp):
        written.append(tmp)
        with open(tmp, "wb") as f:
            f.write(b"base")

    _cached_file.make_once(out, write)
    os.remove(out)
    _cached_file.replace_file(out, write)
    _cached_file.replace_bytes(out, b"plate")
    assert len(written) == 2 and paths_seen
    assert max(map(len, written + paths_seen)) <= write_failure.longest_mesh_path()
    assert all(os.path.basename(p).startswith(".")
               and p.endswith(".tmp") for p in written)


def test_save_as_writes_beside_a_max_path_target(
        tmp_path, monkeypatch, classic_max_path, paths_seen):
    monkeypatch.setattr(mesh, "as_iface", lambda obj, _iface: obj)
    out = mesh.mesh_out_path(str(tmp_path / "meshes"), "plate_" * 60)
    assert len(out) == write_failure.longest_mesh_path()
    saved = []

    class Ext:
        def SaveAs(self, path, *_a):
            saved.append(path)
            _structure_3dxml(path)
            return True

    class Doc:
        Extension = Ext()

    assert mesh._save_3dxml(Doc(), out)
    mesh._TEXTURES_OF.pop(mesh._texture_key(out), None)
    # SolidWorks gets the fixed name in a short folder of ours in the system
    # temp folder, never the package's path
    (short,) = saved
    assert os.path.basename(short) == "~sw2robot.3dxml"
    assert os.path.dirname(os.path.dirname(short)) == tempfile.gettempdir()
    assert not os.path.exists(os.path.dirname(short))
    # the part-name fix rewrote the SaveAs file before it was put in place
    assert mesh._declared_counts(out) is not None
    assert len(paths_seen) == 4
    assert max(map(len, saved + paths_seen)) <= write_failure.longest_mesh_path()
    assert os.listdir(os.path.dirname(out)) == [os.path.basename(out)]


def test_parallel_save_as_in_one_folder_take_turns(tmp_path, monkeypatch):
    monkeypatch.setattr(mesh, "as_iface", lambda obj, _iface: obj)
    busy = []

    class Ext:
        def SaveAs(self, path, *_a):
            assert not busy, "two SaveAs share the fixed temporary name"
            busy.append(path)
            _structure_3dxml(path)
            time.sleep(0.05)
            busy.pop()
            return True

    class Doc:
        Extension = Ext()

    outs = [str(tmp_path / f"{n}.3dxml") for n in ("base", "arm", "plate")]
    with ThreadPoolExecutor(3) as ex:
        assert list(ex.map(lambda o: mesh._save_3dxml(Doc(), o), outs)) == [
            True] * 3
    for o in outs:
        mesh._TEXTURES_OF.pop(mesh._texture_key(o), None)
    assert sorted(os.listdir(tmp_path)) == ["arm.3dxml", "base.3dxml",
                                            "plate.3dxml"]


def _refusing(monkeypatch, times):
    """``os.replace`` refuses (as Windows does while a reader has the target
    open) the first ``times`` calls; returns the list of the calls."""
    real = os.replace
    calls = []

    def flaky(src, dst):
        calls.append(dst)
        if len(calls) <= times:
            raise PermissionError(13, "in use")
        real(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    monkeypatch.setattr(_cached_file, "REPLACE_WAIT_S", 0.0)
    return calls


def test_every_writer_retries_a_refused_replace(tmp_path, monkeypatch):
    path = tmp_path / "plate.stl"
    path.write_bytes(b"old")
    calls = _refusing(monkeypatch, 3)
    _cached_file.replace_bytes(str(path), b"new")
    assert path.read_bytes() == b"new" and len(calls) == 4

    calls.clear()
    made = tmp_path / "arm.glb"
    _cached_file.make_once(str(made), lambda tmp: _cached_file.write_bytes(
        tmp, b"arm"))
    assert made.read_bytes() == b"arm" and len(calls) == 4
    assert _leftovers(tmp_path) == []


def test_a_replace_refused_for_good_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "base.stl"
    path.write_bytes(b"old")
    calls = _refusing(monkeypatch, 10 ** 6)
    with pytest.raises(PermissionError):
        _cached_file.replace_bytes(str(path), b"new")
    assert len(calls) == _cached_file.REPLACE_ATTEMPTS
    assert path.read_bytes() == b"old"
    assert _leftovers(tmp_path) == []


def test_make_once_takes_a_fresh_file_at_once_when_refused(tmp_path,
                                                          monkeypatch):
    path = tmp_path / "plate.glb"

    def write(tmp):
        _cached_file.write_bytes(tmp, b"ours")
        path.write_bytes(b"theirs")       # another process, meanwhile

    calls = _refusing(monkeypatch, 10 ** 6)
    _cached_file.make_once(str(path), write)
    assert len(calls) == 1                # no retry: their file is used
    assert path.read_bytes() == b"theirs"
    assert _leftovers(tmp_path) == []
