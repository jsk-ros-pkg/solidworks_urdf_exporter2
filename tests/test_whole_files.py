"""A file a user or a later build needs is put in place whole, or not at all.

``sw2robot._cached_file`` holds the rule: a new file is written beside its
target and replaces it only when complete, and a kept file is read back only
when it is the whole file its maker wrote.  These tests break writes in the
middle, inside the process (so they run on Windows too), on small made-up
packages (``base``, ``arm``, ``plate``), and one test fails when a new place
writes straight over a file.
"""
import ast
import os
import pathlib
import stat
import sys
import types
import xml.etree.ElementTree as ET

import pytest

from sw2robot import _cached_file
from sw2robot.exporter import mjcf_export, ros_export, ros_mesh, sw_metadata

PKG = pathlib.Path(__file__).resolve().parents[1] / "sw2robot"

# a write whose target is one of these names (or a name bound to an
# io.BytesIO) writes a temporary file the helper hands over, an open file
# descriptor of a new file, or memory
SAFE_TARGETS = {"tmp", "t", "fd", "buf"}

# the places that write files themselves, as "file:function", and why
ALLOWED = {
    "editor/update.py:_download": "self-updater: its own rollback",
    "editor/webserver.py:_relocate_to_install_dir": "installs the running exe",
    "editor/webserver.py:_post_client_log":
        "the page's debug report, read by no program",
    "editor/server/solidworks.py:_record_spawned_pid": "appends to a pid list",
    "editor/vendor_fetch.py:_write":
        "writes into a staging folder put in place as a whole",
    "exporter/mjcf_export.py:*":
        "rewrites the MJCF inside the build's own temporary folder",
    "exporter/snapshots.py:publication":
        "the backup copy goes to a temporary folder",
    "exporter/snapshots.py:capture": "copies into the capture's stage",
    "exporter/swcom.py:*": "copies into SolidWorks' temporary folder",
    "exporter/pack.py:*":
        "fills a new Pack-and-Go folder next to SolidWorks' CopyDocument",
}

_COPIES = {"copy", "copy2", "copyfile", "copytree"}


def _target(call):
    """The expression a call writes to, or None when it writes nothing."""
    f = call.func
    name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
    args = call.args
    if name == "open" and isinstance(f, ast.Name) and args:
        mode = args[1] if len(args) > 1 else next(
            (k.value for k in call.keywords if k.arg == "mode"), None)
        if isinstance(mode, ast.Constant) and isinstance(mode.value, str) \
                and set(mode.value) & set("wax+"):
            return args[0]
        return None
    if name == "open_lf" and args:
        return args[0]
    if name in ("write_text", "write_bytes") and isinstance(f, ast.Attribute):
        # Path.write_text(data) writes its Path; the helpers take (tmp, data)
        return args[0] if len(args) >= 2 else f.value
    if name in _COPIES and isinstance(f, ast.Attribute) \
            and getattr(f.value, "id", "") == "shutil" and len(args) > 1:
        return args[1]
    if name == "ZipFile" and len(args) > 1 \
            and isinstance(args[1], ast.Constant) and args[1].value != "r":
        return args[0]
    return None


def _in_memory(tree):
    return {t.id for node in ast.walk(tree) if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and getattr(node.value.func, "attr", "") == "BytesIO"
            for t in node.targets if isinstance(t, ast.Name)}


def _writes(rel, tree):
    memory = _in_memory(tree)
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(func):
            if not isinstance(node, ast.Call):
                continue
            target = _target(node)
            if target is None or (isinstance(target, ast.Name) and (
                    target.id in SAFE_TARGETS or target.id in memory)):
                continue
            yield f"{rel}:{func.name}", node.lineno


def _all_writes():
    found = {}
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(PKG).as_posix()
        if rel == "_cached_file.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for key, line in _writes(rel, tree):
            found.setdefault(key, []).append(line)
    return found


def _allowed(key):
    return key in ALLOWED or key.split(":")[0] + ":*" in ALLOWED


def test_no_file_is_written_straight_over_outside_the_helper():
    wrong = [f"{key}:{lines}" for key, lines in _all_writes().items()
             if not _allowed(key)]
    assert wrong == [], (
        "write files through sw2robot._cached_file (replace_file, "
        "replace_files, make_once), not straight over the target")


def test_the_allowed_places_still_write():
    found = _all_writes()
    for key in ALLOWED:
        if key.endswith(":*"):
            assert any(k.startswith(key[:-1]) for k in found), key
        else:
            assert key in found, key


# ------------------------------------------------------ several files at once
class _DiskFull:
    """Makes the ``n``-th write through ``_cached_file.write_bytes`` fail
    half way, as a full disk does."""

    def __init__(self, monkeypatch, n):
        self.left = n
        real = _cached_file.write_bytes

        def write(tmp, data):
            self.left -= 1
            if self.left == 0:
                real(tmp, data[:len(data) // 2])
                raise OSError(28, "No space left on device")
            real(tmp, data)

        monkeypatch.setattr(_cached_file, "write_bytes", write)


def _tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_a_failed_package_write_leaves_the_earlier_package(tmp_path,
                                                           monkeypatch):
    old = [("robot/urdf/robot.urdf", b"<robot name='old'/>\n"),
           ("robot/meshes/base.stl", b"old base" * 100),
           ("robot/meshes/arm.stl", b"old arm" * 100)]
    ros_export._write_files(str(tmp_path), old)
    (tmp_path / "robot" / "notes.txt").write_bytes(b"a user's file")
    before = _tree(tmp_path)

    new = [(arc, data.replace(b"old", b"new")) for arc, data in old] + [
        ("robot/meshes/plate.stl", b"new plate" * 100)]
    _DiskFull(monkeypatch, 3)
    with pytest.raises(OSError):
        ros_export._write_files(str(tmp_path), new)
    assert _tree(tmp_path) == before          # no temporary file either


def test_a_package_write_keeps_a_users_file_and_a_node_executable(tmp_path):
    ros_export._write_files(str(tmp_path), [("robot/meshes/base.stl", b"1")])
    (tmp_path / "robot" / "notes.txt").write_bytes(b"mine")
    ros_export._write_files(str(tmp_path), [
        ("robot/meshes/base.stl", b"2"), ("robot/scripts/relay.py", b"#")])
    assert _tree(tmp_path) == {"robot/meshes/base.stl": b"2",
                               "robot/notes.txt": b"mine",
                               "robot/scripts/relay.py": b"#"}
    if sys.platform != "win32":
        mode = (tmp_path / "robot" / "scripts" / "relay.py").stat().st_mode
        assert mode & stat.S_IXUSR


def test_replace_files_refuses_a_file_given_twice(tmp_path):
    path = str(tmp_path / "base.stl")
    with pytest.raises(ValueError):
        _cached_file.replace_files([(path, lambda t: None)] * 2)


# ------------------------------------------------ the mesh cache is read whole
@pytest.mark.parametrize("damage", ["empty", "cut"])
def test_a_damaged_cached_conversion_is_made_again(tmp_path, monkeypatch,
                                                   damage):
    src = tmp_path / "arm.stl"
    src.write_bytes(b"arm source")
    payload = b"solid arm " + bytes(range(256)) * 8
    calls = []

    def convert(_src, **_kw):
        calls.append(1)
        return payload

    monkeypatch.setitem(ros_export._CONVERT, "stl", convert)
    cache = ros_mesh._MeshCache(str(tmp_path / "cache"))
    monkeypatch.setattr(cache, "copy", lambda _src: None)
    assert cache.convert(str(src), "stl", None, None) == payload
    (kept,) = [p for p in (tmp_path / "cache").iterdir()
               if p.suffix == ".stl"]
    kept.write_bytes(b"" if damage == "empty" else payload[:len(payload) // 2])

    cache = ros_mesh._MeshCache(str(tmp_path / "cache"))
    monkeypatch.setattr(cache, "copy", lambda _src: None)
    assert cache.convert(str(src), "stl", None, None) == payload
    assert len(calls) == 2
    assert kept.read_bytes() == payload
    # a whole file is used as it is
    cache = ros_mesh._MeshCache(str(tmp_path / "cache"))
    assert cache.convert(str(src), "stl", None, None) == payload
    assert len(calls) == 2


def test_a_damaged_cached_measurement_is_made_again(tmp_path, monkeypatch):
    trimesh = pytest.importorskip("trimesh")
    src = tmp_path / "plate.stl"
    trimesh.creation.box(extents=(1.0, 2.0, 2.0)).export(src)
    cache = ros_mesh._MeshCache(str(tmp_path / "cache"))
    size, _centroid = cache.measure(str(src))
    (kept,) = [p for p in (tmp_path / "cache").iterdir()
               if p.suffix == ".json"]
    kept.write_bytes(kept.read_bytes()[:-3] + b"9]]")   # changed, still JSON

    loads = []
    real = ros_mesh._MeshCache._ensure
    monkeypatch.setattr(ros_mesh._MeshCache, "_ensure",
                        lambda self, s: loads.append(s) or real(self, s))
    cache = ros_mesh._MeshCache(str(tmp_path / "cache"))
    again, _ = cache.measure(str(src))
    assert loads and again == pytest.approx(size) == pytest.approx(3.0)


# --------------------------------------- MuJoCo never drops an unreadable mesh
def test_mujoco_export_fails_on_a_mesh_that_cannot_be_read(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    pkg = tmp_path / "robot_description"
    (pkg / "urdf").mkdir(parents=True)
    (pkg / "meshes").mkdir()
    trimesh.creation.box().export(pkg / "meshes" / "base.stl")
    (pkg / "meshes" / "arm.stl").write_bytes(b"")
    urdf = pkg / "urdf" / "robot.urdf"
    urdf.write_text(
        '<robot name="robot">'
        '<link name="base"><visual><geometry><mesh filename='
        '"package://robot_description/meshes/base.stl"/></geometry></visual>'
        '</link><link name="arm"><collision><geometry><mesh filename='
        '"../meshes/arm.stl"/></geometry></collision></link></robot>',
        encoding="utf-8", newline="\n")
    with pytest.raises(mjcf_export.MeshUnreadableError, match="'arm'"):
        mjcf_export._check_meshes_readable(str(urdf),
                                           ET.parse(urdf).getroot())
    trimesh.creation.box().export(pkg / "meshes" / "arm.stl")
    mjcf_export._check_meshes_readable(str(urdf), ET.parse(urdf).getroot())


# ---------------------------------------------- cleaning a CAD file in place
def _args(path):
    return types.SimpleNamespace(paths=[str(path)], in_place=True,
                                 term=[], keep_custom=False, output=None)


def test_a_failed_in_place_clean_leaves_the_original(tmp_path, monkeypatch,
                                                     capsys):
    original = b"original CAD bytes" * 1000
    src = tmp_path / "plate.SLDPRT"
    src.write_bytes(original)
    if sys.platform != "win32":
        os.chmod(src, 0o640)
    monkeypatch.setattr(sw_metadata, "collect", lambda _paths: [str(src)])
    monkeypatch.setattr(sw_metadata, "_clean_targets",
                        lambda files, _a: {f: f for f in files})
    monkeypatch.setattr(sw_metadata, "clean_blob",
                        lambda blob, *_a: (blob.replace(b"CAD", b"***"),
                                           ["stream"]))
    monkeypatch.setattr(sw_metadata, "scan_entries", lambda *_a: [])
    monkeypatch.setattr(sw_metadata, "read_entries", lambda _b: [])
    _DiskFull(monkeypatch, 1)
    assert sw_metadata._clean_command(_args(src)) == 1
    assert src.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["plate.SLDPRT"]
    out = capsys.readouterr().out
    assert str(src) in out and "unchanged" in out

    monkeypatch.undo()
    monkeypatch.setattr(sw_metadata, "collect", lambda _paths: [str(src)])
    monkeypatch.setattr(sw_metadata, "_clean_targets",
                        lambda files, _a: {f: f for f in files})
    monkeypatch.setattr(sw_metadata, "clean_blob",
                        lambda blob, *_a: (blob.replace(b"CAD", b"***"),
                                           ["stream"]))
    monkeypatch.setattr(sw_metadata, "scan_entries", lambda *_a: [])
    monkeypatch.setattr(sw_metadata, "read_entries", lambda _b: [])
    assert sw_metadata._clean_command(_args(src)) == 0
    assert src.read_bytes() == original.replace(b"CAD", b"***")
    if sys.platform != "win32":
        assert stat.S_IMODE(src.stat().st_mode) == 0o640


def test_an_in_place_clean_that_masks_nothing_writes_nothing(tmp_path,
                                                             monkeypatch):
    src = tmp_path / "base.SLDPRT"
    src.write_bytes(b"nothing to mask")
    monkeypatch.setattr(sw_metadata, "collect", lambda _paths: [str(src)])
    monkeypatch.setattr(sw_metadata, "_clean_targets",
                        lambda files, _a: {f: f for f in files})
    monkeypatch.setattr(sw_metadata, "clean_blob",
                        lambda blob, *_a: (blob, []))
    monkeypatch.setattr(sw_metadata, "scan_entries", lambda *_a: [])
    monkeypatch.setattr(sw_metadata, "read_entries", lambda _b: [])
    written = []
    monkeypatch.setattr(_cached_file, "replace_file",
                        lambda *a, **k: written.append(a))
    assert sw_metadata._clean_command(_args(src)) == 0
    assert written == []


def test_two_targets_never_share_a_temporary_file(tmp_path, monkeypatch):
    # eight hex digits: among the meshes of a few hundred packages two names
    # did get the same ones.  Here every name does, until the next try.
    class OneDigest:
        def __init__(self, key):
            self.tries = len(key) - len(key.rstrip(b"\0"))

        def hexdigest(self):
            return f"{self.tries:08x}"

    monkeypatch.setattr(_cached_file.hashlib, "md5", OneDigest)
    names = [f"part_{i}.dae" for i in range(5)]
    _cached_file.replace_files(
        [(str(tmp_path / n),
          lambda tmp, n=n: _cached_file.write_text(tmp, n)) for n in names])
    assert {p.name: p.read_text() for p in tmp_path.iterdir()} == {
        n: n for n in names}
