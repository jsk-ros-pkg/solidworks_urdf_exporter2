"""An extracted CAD package that has never been built (graph.json, no
``urdf/``) opens as a folder and shows as a package in the Open dialog;
the editor builds its robot on open.  Telling a package from a folder reads
no graph.json and does not let one unreadable folder stop a listing."""
import json
import os
import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest
from test_expand import make_graph

from sw2robot.editor.server.package import (
    _build_missing_base_urdf,
    _dir_is_package,
    _resolve_package,
)


def _unbuilt(tmp_path):
    pkg = tmp_path / "base"
    pkg.mkdir()
    make_graph().save(pkg / "graph.json")
    return pkg


def test_an_unbuilt_cad_folder_opens_and_builds(tmp_path):
    pkg = _unbuilt(tmp_path)
    assert not (pkg / "urdf").exists()
    assert _resolve_package(str(pkg)) == (str(pkg), "urdf/t.urdf")
    assert _build_missing_base_urdf(str(pkg), "urdf/t.urdf")
    assert (pkg / "urdf" / "t.urdf").is_file()


def test_the_open_dialog_flags_what_resolve_opens(tmp_path):
    pkg = _unbuilt(tmp_path)
    assert _dir_is_package(str(pkg))
    empty = tmp_path / "plate"
    (empty / "arm" / "urdf").mkdir(parents=True)
    (empty / "arm" / "urdf" / "arm.urdf").write_text(
        '<robot name="arm"><link name="arm"/></robot>', encoding="utf-8")
    assert not _dir_is_package(str(empty))   # urdf one level deeper
    assert _dir_is_package(str(empty / "arm"))


# --- the Open dialog's listing ----------------------------------------------
@pytest.fixture
def server(tmp_path, monkeypatch):
    from sw2robot.editor import webserver

    monkeypatch.setattr(webserver._Handler, "root_dir", str(tmp_path))
    httpd, _ = webserver._bind_free_port(webserver._Handler, 0)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()


def _get(base, route, path):
    url = f"{base}{route}?path={urllib.parse.quote(str(path))}"
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def test_a_folder_that_cannot_be_listed_keeps_its_parent_listed(
        tmp_path, monkeypatch, server):
    """A sub-folder (or its urdf/) the server may not list -- on Windows a
    drive's root always holds one -- shows as a folder, not a package, and
    the rest of the listing is still answered."""
    _unbuilt(tmp_path)                                  # base/
    (tmp_path / "arm").mkdir()
    (tmp_path / "plate" / "urdf").mkdir(parents=True)
    shut = {os.path.normpath(tmp_path / "arm"),
            os.path.normpath(tmp_path / "plate" / "urdf")}
    listdir = os.listdir

    def guarded(p="."):
        if os.path.normpath(os.fspath(p)) in shut:
            raise PermissionError(13, "Permission denied", os.fspath(p))
        return listdir(p)

    monkeypatch.setattr(os, "listdir", guarded)
    assert not _dir_is_package(str(tmp_path / "arm"))
    assert not _dir_is_package(str(tmp_path / "plate"))
    status, body = _get(server, "/api/fs", tmp_path)
    assert status == 200, body
    assert {d["name"]: d["package"] for d in body["dirs"]} == {
        "arm": False, "base": True, "plate": False}


def test_the_listing_reads_no_graph(tmp_path, monkeypatch, server):
    """Whether a folder is a package does not need its robot's name, so
    the listing parses no graph.json; a broken one shows as a package and
    reports its error on open."""
    _unbuilt(tmp_path)                                  # base/
    broken = tmp_path / "plate"
    broken.mkdir()
    (broken / "graph.json").write_text("{", encoding="utf-8")
    from sw2robot.editor.server import package

    def no_parse(pkg_dir):
        raise AssertionError(f"the listing parsed {pkg_dir}/graph.json")

    with monkeypatch.context() as m:
        m.setattr(package, "_cad_robot_name", no_parse)
        status, body = _get(server, "/api/fs", tmp_path)
        assert status == 200, body
        assert {d["name"]: d["package"] for d in body["dirs"]} == {
            "base": True, "plate": True}
        status, body = _get(server, "/api/list", "")
        assert status == 200, body
        assert [p["name"] for p in body] == ["base", "plate"]
    status, body = _get(server, "/api/open", broken)
    assert status == 400
    assert "graph.json" in body["error"]
