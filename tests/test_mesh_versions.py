"""POST /api/mesh_versions: which file a /pkg/... mesh path names right now.

The editor page keeps loaded meshes in memory so an edit reload is instant.
The path is the same in every package (``/pkg/meshes/body.stl``) and across
extracts, so the page reuses a mesh only while the server gives the same
package and version for its path.  Another package, or the file rewritten,
must give another answer; an unchanged file the same one.
"""
import json
import os
import socket
import threading
import urllib.error
import urllib.request

import pytest


@pytest.fixture
def server():
    from sw2robot.editor import webserver

    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    httpd, port = webserver._bind_free_port(webserver._Handler, port)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{port}", webserver._Handler
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._Handler.pkg_dir = None


def _versions(base, paths):
    req = urllib.request.Request(
        base + "/api/mesh_versions", method="POST",
        data=json.dumps({"paths": paths}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _pkg(root, name, body):
    pkg = root / name
    (pkg / "meshes").mkdir(parents=True)
    (pkg / "meshes" / "plate.stl").write_bytes(body)
    return pkg


def test_same_path_in_another_package_is_another_mesh(server, tmp_path):
    base, handler = server
    path = "/pkg/meshes/plate.stl"
    handler.pkg_dir = str(_pkg(tmp_path, "base", b"solid base"))
    _, first = _versions(base, [path])
    handler.pkg_dir = str(_pkg(tmp_path, "arm", b"solid base"))
    _, second = _versions(base, [path])
    assert first["versions"][path] is not None
    assert first["package"] != second["package"]


def test_rewritten_file_gets_a_new_version(server, tmp_path):
    base, handler = server
    path = "/pkg/meshes/plate.stl"
    pkg = _pkg(tmp_path, "base", b"solid base")
    handler.pkg_dir = str(pkg)
    _, before = _versions(base, [path])
    _, again = _versions(base, [path])
    assert again == before                 # unchanged: reuse the mesh
    mesh = pkg / "meshes" / "plate.stl"
    st = mesh.stat()
    mesh.write_bytes(b"solid arm")
    os.utime(mesh, ns=(st.st_atime_ns, st.st_mtime_ns))   # same mtime, new size
    _, after = _versions(base, [path])
    assert after["package"] == before["package"]
    assert after["versions"][path] != before["versions"][path]


def test_missing_and_outside_paths_have_no_version(server, tmp_path):
    base, handler = server
    handler.pkg_dir = str(_pkg(tmp_path, "base", b"solid base"))
    status, r = _versions(base, ["/pkg/meshes/none.stl", "/pkg/../escape.stl",
                                 "/other/plate.stl", "/pkg/meshes"])
    assert status == 200
    assert set(r["versions"].values()) == {None}


def test_paths_must_be_a_list(server, tmp_path):
    base, handler = server
    handler.pkg_dir = str(_pkg(tmp_path, "base", b"solid base"))
    status, _ = _versions(base, "/pkg/meshes/plate.stl")
    assert status == 400
