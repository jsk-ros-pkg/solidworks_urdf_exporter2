"""A cached file is made once and served whole, also when asked for at once.

The editor converts each ``.3dxml`` to ``<name>.3dxml.glb`` when the page asks
for it and in a background thread; when both ask at once, each conversion
must not take the other's temporary file away or serve a half-written one.
"""
import os
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest

from sw2robot import _cached_file

trimesh = pytest.importorskip("trimesh")

# what the fake conversion writes, in two halves with a pause between them
PAYLOAD = b"glTF" + bytes(range(256)) * 64
PAUSE_S = 0.3


class _SlowMesh:
    """Stands in for the loaded mesh; its export takes a while."""

    def __init__(self, fail=False):
        self.fail = fail
        self.units = None
        self.visual = trimesh.visual.ColorVisuals()

    def apply_scale(self, _scale):
        pass

    def export(self, path, file_type=None):
        assert file_type == "glb"
        with open(path, "wb") as f:
            f.write(PAYLOAD[:len(PAYLOAD) // 2])
            f.flush()
            threading.Event().wait(PAUSE_S)
            if self.fail:
                raise RuntimeError("conversion failed")
            f.write(PAYLOAD[len(PAYLOAD) // 2:])


@pytest.fixture
def slow_load(monkeypatch):
    """Replace ``trimesh.load`` by a slow fake; returns the list of the paths
    it loaded.  ``slow_load.fail_first`` makes the first conversion fail."""
    loaded = []
    lock = threading.Lock()

    def load(path, *a, **kw):
        with lock:
            first = not loaded
            loaded.append(path)
        return _SlowMesh(fail=first and load.fail_first)

    load.fail_first = False
    monkeypatch.setattr(trimesh, "load", load)
    load.loaded = loaded
    return load


@pytest.fixture
def pkg(tmp_path):
    meshes = tmp_path / "meshes"
    meshes.mkdir()
    for name in ("base", "arm", "plate"):
        (meshes / f"{name}.3dxml").write_bytes(b"not read: trimesh.load is faked")
    return tmp_path


def _temp_files(folder):
    return [f for f in os.listdir(folder) if f.endswith(".tmp")]


def _free_port():
    import socket
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def server(pkg, monkeypatch):
    from sw2robot.editor import webserver

    monkeypatch.setattr(webserver._Handler, "pkg_dir", str(pkg))
    monkeypatch.setattr(webserver._Handler, "urdf_rel", "robot.urdf")
    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_one_mesh_asked_for_at_once_is_converted_once(server, pkg, slow_load):
    glb = pkg / "meshes" / "arm.3dxml.glb"
    glb.unlink(missing_ok=True)
    url = server + "/pkg/meshes/arm.3dxml?glb=1"

    def get(_):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, b""

    with ThreadPoolExecutor(8) as ex:
        replies = list(ex.map(get, range(8)))

    assert [status for status, _ in replies] == [200] * 8
    assert all(body == PAYLOAD for _, body in replies)
    assert len(slow_load.loaded) == 1
    assert glb.read_bytes() == PAYLOAD
    assert _temp_files(pkg / "meshes") == []


def test_failing_conversion_leaves_no_temp_file_and_waiters_convert(
        pkg, slow_load):
    from sw2robot.editor.server.meshes import _convert_3dxml_to_glb

    slow_load.fail_first = True
    src = str(pkg / "meshes" / "arm.3dxml")

    def convert(_):
        try:
            with open(_convert_3dxml_to_glb(src), "rb") as f:
                return f.read()
        except RuntimeError as e:
            return e

    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(convert, range(4)))

    errors = [r for r in results if isinstance(r, Exception)]
    assert len(errors) == 1                   # only the one that failed
    assert [r for r in results if r is not errors[0]] == [PAYLOAD] * 3
    assert len(slow_load.loaded) == 2         # the failed one + one waiter
    assert _temp_files(pkg / "meshes") == []


def test_different_files_are_made_at_the_same_time(tmp_path):
    both_writing = threading.Barrier(2, timeout=5)

    def write_for(name):
        def write(tmp):
            with open(tmp, "wb") as f:
                f.write(name.encode())
            both_writing.wait()      # breaks if one waits for the other
        return write

    paths = [str(tmp_path / "base.glb"), str(tmp_path / "plate.glb")]
    with ThreadPoolExecutor(2) as ex:
        done = list(ex.map(
            lambda p: _cached_file.make_once(p, write_for(os.path.basename(p))),
            paths))

    assert done == paths
    assert [open(p, "rb").read() for p in paths] == [b"base.glb", b"plate.glb"]
    assert _temp_files(tmp_path) == []


def test_refused_replace_uses_the_file_another_process_made(
        tmp_path, monkeypatch):
    """On Windows ``os.replace`` fails while another process has the target
    open; when that process has just made the file, it is used."""
    path = str(tmp_path / "arm.glb")

    def write(tmp):
        with open(tmp, "wb") as f:
            f.write(b"ours")
        with open(path, "wb") as f:      # the other process, meanwhile
            f.write(b"theirs")

    def refuse(_src, _dst):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(os, "replace", refuse)
    assert _cached_file.make_once(path, write) == path
    assert open(path, "rb").read() == b"theirs"
    assert _temp_files(tmp_path) == []
