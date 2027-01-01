"""An export or a collision preview reads one state of the package, taken
under the package's lock when it starts, and never writes the package's own
files to get it.

Each test holds the job open with an event (no sleeping), edits the package
over HTTP while it runs, then lets it go.  The packages are made here: a URDF
opened directly (``base`` / ``arm`` / ``plate``, no CAD data) and a CAD
package built from a small graph.
"""
import contextlib
import io
import json
import socket
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

URDF = """<?xml version="1.0"?>
<robot name="unit">
  <link name="base">
    <visual><geometry><box size="0.1 0.1 0.02"/></geometry></visual>
  </link>
  <link name="arm">
    <visual><geometry><box size="0.02 0.02 0.1"/></geometry></visual>
    <collision><geometry><box size="0.02 0.02 0.1"/></geometry></collision>
  </link>
  <link name="plate">
    <visual><geometry><box size="0.05 0.05 0.01"/></geometry></visual>
  </link>
  <joint name="base__arm" type="revolute">
    <parent link="base"/><child link="arm"/>
    <origin xyz="0 0 0.02" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
  <joint name="arm__plate" type="fixed">
    <parent link="arm"/><child link="plate"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/>
  </joint>
</robot>
"""


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@contextlib.contextmanager
def _server(pkg):
    from sw2robot.editor import webserver
    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        _get(base, f"/api/open?path={pkg}")
        yield base
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


def _get(base, path):
    try:
        with urllib.request.urlopen(base + path) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _post(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def _served(base):
    info = json.loads(_get(base, "/api/info")[1])
    return _get(base, info["urdf"])[1]


def _axis(urdf_bytes, joint):
    root = ET.fromstring(urdf_bytes)
    j = next(j for j in root.findall("joint") if j.get("name") == joint)
    return j.find("axis").get("xyz")


def _joint_names(urdf_bytes):
    return {j.get("name") for j in ET.fromstring(urdf_bytes).findall("joint")}


def _wait_idle():
    from sw2robot.editor.server.jobs import _prog_snapshot
    deadline = time.time() + 30
    while _prog_snapshot()["running"] and time.time() < deadline:
        time.sleep(0.01)
    assert not _prog_snapshot()["running"]


@pytest.fixture
def urdf_pkg(tmp_path):
    pkg = tmp_path / "unit"
    (pkg / "urdf").mkdir(parents=True)
    (pkg / "meshes").mkdir()
    (pkg / "urdf" / "unit.urdf").write_bytes(URDF.encode())
    return pkg


@pytest.fixture
def held_export(monkeypatch):
    """Hold the async export inside ``_export_zip`` until ``release`` is set;
    ``how`` says what it does then: run, raise, or run after a cancel."""
    from sw2robot.editor.server import export
    real = export._export_zip
    hold = SimpleNamespace(started=threading.Event(),
                           release=threading.Event(), how="run", seen={})

    def held(*args, **kwargs):
        hold.seen.update(kwargs)
        hold.started.set()
        hold.release.wait()
        if hold.how == "raise":
            raise RuntimeError("export failed")
        return real(*args, **kwargs)

    monkeypatch.setattr(export, "_export_zip", held)
    yield hold
    hold.release.set()           # a job never released still ends here
    _wait_idle()


def test_urdf_export_reads_the_state_of_its_start(urdf_pkg, held_export):
    disk = urdf_pkg / "urdf" / "unit.urdf"
    original = disk.read_bytes()
    with _server(urdf_pkg) as base:
        _post(base, "/api/set_axis", {"joints": ["base__arm"]})
        before = _served(base)
        assert _axis(before, "base__arm") == "0 0 -1"
        code, _ = _get(base, "/api/export/zip/start?ack=1")
        assert code == 200
        assert held_export.started.wait(30)
        # while it runs: the same served URDF, the opened file untouched
        assert _served(base) == before
        assert disk.read_bytes() == original
        _post(base, "/api/rename",
              {"kind": "joint", "old": "base__arm", "new": "elbow"})
        during = _served(base)
        assert "elbow" in _joint_names(during)
        assert _axis(during, "elbow") == "0 0 -1"
        assert disk.read_bytes() == original
        held_export.release.set()
        _wait_idle()
        code, data = _get(base, "/api/export/zip/download")
        assert code == 200, data
        assert _served(base) == during
    assert disk.read_bytes() == original
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        (arc,) = [n for n in z.namelist() if n.endswith(".urdf")]
        exported = z.read(arc)
    # the zip holds the state of the start: the flip, not the later rename
    assert _axis(exported, "base__arm") == "0 0 -1"
    assert "elbow" not in _joint_names(exported)


@pytest.mark.parametrize("how", ["raise", "cancel", "never ends"])
def test_urdf_export_never_writes_the_opened_file(urdf_pkg, held_export, how):
    disk = urdf_pkg / "urdf" / "unit.urdf"
    original = disk.read_bytes()
    with _server(urdf_pkg) as base:
        _post(base, "/api/set_axis", {"joints": ["base__arm"]})
        before = _served(base)
        assert _get(base, "/api/export/zip/start?ack=1")[0] == 200
        assert held_export.started.wait(30)
        assert disk.read_bytes() == original
        assert _served(base) == before
        if how == "never ends":
            return               # the fixture lets it go after the server
        if how == "cancel":
            assert json.loads(_get(base, "/api/export/zip/cancel")[1])[
                "cancelling"] is True
        held_export.how = "raise" if how == "raise" else "run"
        held_export.release.set()
        _wait_idle()
        assert _get(base, "/api/export/zip/download")[0] == 404
        assert _served(base) == before
    assert disk.read_bytes() == original


def test_urdf_sync_export_packages_the_overlay(urdf_pkg):
    disk = urdf_pkg / "urdf" / "unit.urdf"
    original = disk.read_bytes()
    with _server(urdf_pkg) as base:
        _post(base, "/api/set_axis", {"joints": ["base__arm"]})
        code, data = _get(base, "/api/export/zip?ack=1&ros=2")
        assert code == 200, data
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        (arc,) = [n for n in z.namelist() if n.endswith(".urdf")]
        assert _axis(z.read(arc), "base__arm") == "0 0 -1"
    assert disk.read_bytes() == original


def test_collision_preview_reads_the_state_of_its_start(urdf_pkg, monkeypatch):
    from sw2robot.exporter import ros_collision
    hold = SimpleNamespace(started=threading.Event(),
                           release=threading.Event(), urdf=None)

    def held_preview(pkg_dir, robot_name, *, urdf_text=None, **kwargs):
        hold.urdf = urdf_text
        hold.started.set()
        hold.release.wait()
        return {}

    monkeypatch.setattr(ros_collision, "collision_preview_glbs", held_preview)
    disk = urdf_pkg / "urdf" / "unit.urdf"
    original = disk.read_bytes()
    try:
        with _server(urdf_pkg) as base:
            _post(base, "/api/set_axis", {"joints": ["base__arm"]})
            before = _served(base)
            code, body = _get(base, "/api/collision/preview/init?mode=hull")
            assert code == 200, body
            assert hold.started.wait(30)
            assert _served(base) == before
            assert disk.read_bytes() == original
            _post(base, "/api/rename",
                  {"kind": "joint", "old": "base__arm", "new": "elbow"})
            assert disk.read_bytes() == original
            hold.release.set()
            _wait_idle()
            assert "elbow" in _joint_names(_served(base))
    finally:
        hold.release.set()
        _wait_idle()
    assert disk.read_bytes() == original
    assert _axis(hold.urdf.encode(), "base__arm") == "0 0 -1"
    assert "elbow" not in _joint_names(hold.urdf.encode())


def _cad_pkg(tmp_path):
    from sw2robot.exporter.export import build
    from sw2robot.exporter.state import ComponentState, GraphState

    def comp(name, z):
        w = np.eye(4)
        w[2, 3] = z
        return ComponentState(name=name, link_name=name.replace("-", "_"),
                              world=[float(x) for x in w.flatten()],
                              sw_mass=0.1)

    pkg = tmp_path / "unit"
    pkg.mkdir()
    GraphState(robot_name="unit", source_assembly="unit.SLDASM",
               components=[comp("base-1", 0.0), comp("plate-1", 0.1)],
               edges=[], ground=["base-1"]).save(str(pkg / "graph.json"))
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), check_geometry=False)
    return pkg


def test_cad_export_takes_the_colour_of_its_start(tmp_path, monkeypatch):
    """The colour is taken when the export starts, not when its thread gets to
    it: the job is held before its first line runs."""
    from sw2robot.editor.server import export, routes_export
    run, zip_ = routes_export._run_export, export._export_zip
    started, release, seen = threading.Event(), threading.Event(), {}

    def held_run(*args):
        started.set()
        release.wait()
        return run(*args)

    def seen_zip(*args, **kwargs):
        seen.update(kwargs)
        return zip_(*args, **kwargs)

    monkeypatch.setattr(routes_export, "_run_export", held_run)
    monkeypatch.setattr(export, "_export_zip", seen_zip)
    pkg = _cad_pkg(tmp_path)
    try:
        with _server(pkg) as base:
            _post(base, "/api/set_color",
                  {"link": "plate_1", "color": "#ff0000"})
            assert _get(base, "/api/export/zip/start?ack=1")[0] == 200
            assert started.wait(30)
            _post(base, "/api/set_color",
                  {"link": "plate_1", "color": "#00ff00"})
            release.set()
            _wait_idle()
    finally:
        release.set()
        _wait_idle()
    assert seen["colors"] == {"plate_1": "#ff0000"}
    assert "#00ff00" in (pkg / "unit.joints.yaml").read_text(encoding="utf-8")


@pytest.mark.parametrize("route", ["/api/export/zip/start?ack=1",
                                   "/api/export/zip?ack=1&ros=2"])
def test_export_takes_the_package_open_once_the_lock_is_free(
        urdf_pkg, tmp_path, monkeypatch, route):
    """Another package is opened while the export waits for the lock: the zip
    is that package's, not one's robot under the other's name."""
    from sw2robot.editor import webserver
    from sw2robot.editor.server import export, package_lock, routes_export

    other = tmp_path / "second"
    (other / "urdf").mkdir(parents=True)
    (other / "meshes").mkdir()
    (other / "urdf" / "second.urdf").write_bytes(
        URDF.replace('name="unit"', 'name="second"').encode())
    waits, export_threads, seen = threading.Event(), set(), []
    parse = routes_export._parse_export_query
    lock = package_lock.package_lock
    real = export._export_zip

    def parse_and_note_thread(*args):
        export_threads.add(threading.get_ident())
        return parse(*args)

    def lock_and_tell(pkg_dir):
        # the export has read which package is open, and asks for its lock
        if threading.get_ident() in export_threads:
            waits.set()
        return lock(pkg_dir)

    def seen_zip(pkg_dir, robot_name, *args, **kwargs):
        seen.append((str(pkg_dir), robot_name, kwargs["urdf_text"]))
        return real(pkg_dir, robot_name, *args, **kwargs)

    monkeypatch.setattr(routes_export, "_parse_export_query",
                        parse_and_note_thread)
    monkeypatch.setattr(package_lock, "package_lock", lock_and_tell)
    monkeypatch.setattr(export, "package_lock", lock_and_tell)
    monkeypatch.setattr(export, "_export_zip", seen_zip)
    answers = {}

    def ask(name, path):
        t = threading.Thread(
            target=lambda: answers.update({name: _get(base, path)}),
            daemon=True)
        t.start()
        return t

    with _server(urdf_pkg) as base:
        opening, open_ = threading.Event(), webserver._Handler._get_open

        def open_once_the_export_waits(*args):
            opening.set()                # the first package's lock is held
            assert waits.wait(30)
            return open_(*args)

        monkeypatch.setattr(webserver._Handler, "_get_open",
                            open_once_the_export_waits)
        opened = ask("open", f"/api/open?path={other}")
        assert opening.wait(30)
        exported = ask("export", route)
        opened.join(60)
        exported.join(60)
        _wait_idle()
    assert answers["open"][0] == 200, answers
    assert answers["export"][0] == 200, answers
    ((pkg_dir, robot_name, text),) = seen
    assert pkg_dir.endswith("second")
    assert robot_name == "second"
    assert ET.fromstring(text).get("name") == "second"
