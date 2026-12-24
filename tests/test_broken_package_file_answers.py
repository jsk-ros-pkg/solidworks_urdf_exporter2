"""The editor's server answers a package file it cannot read with a JSON error.

A route that reads a broken joints.yaml, graph.json or mass_only.yaml used to
answer ``500`` with the reader's multi-line message in the status line (the
rest of it spilled into the headers, no JSON body), so the page could not say
what was wrong.  Every route now answers through one place: ``400``, one status
line, ``{"error": ...}`` naming the file.  The rest of the package stays usable
so the user can repair it, and a valid package answers as before.
"""
import contextlib
import io
import json
import socket
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import yaml

ROBOT = "bot"


def _eye():
    return list(np.eye(4).flatten())


def _package(pkg):
    """A base with an arm on a revolute joint and a plate fixed to it."""
    from sw2robot.exporter.export import build
    from sw2robot.exporter.state import ComponentState, GraphState

    pkg.mkdir()

    def part(name, fixed=False):
        return ComponentState(name=name, link_name=name.split("-")[0],
                              world=_eye(), fixed=fixed, material="ABS",
                              density=1040.0, sw_mass=0.1, sw_com=[0, 0, 0],
                              sw_inertia=[1, 0, 0, 1, 0, 1])

    GraphState(robot_name=ROBOT, source_assembly="x.SLDASM",
               components=[part("base-1", fixed=True), part("arm-1"),
                           part("plate-1")]).save(str(pkg / "graph.json"))
    cfg = pkg / f"{ROBOT}.joints.yaml"
    cfg.write_text(yaml.safe_dump({
        "base": "base-1",
        "joints": [{"parent": "base-1", "child": "arm-1", "type": "revolute",
                    "axis": [0, 0, 1], "lower": -1.0, "upper": 1.0},
                   {"parent": "base-1", "child": "plate-1", "type": "fixed"}],
        "mass_only": ["plate-1"]}), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), config_path=str(cfg))
    return cfg


@pytest.fixture
def server(tmp_path):
    from sw2robot.editor import webserver

    pkg = tmp_path / ROBOT
    _package(pkg)
    httpd, _ = webserver._bind_free_port(webserver._Handler, 0)
    port = httpd.server_address[1]
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        assert _get(base, f"/api/open?path={pkg}")[1]["mode"] == "cad"
        yield base, port, pkg
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None
        webserver._history.pop(str(pkg), None)


def _get(base, path):
    try:
        with urllib.request.urlopen(base + path) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _post(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _raw_get(port, path):
    """``(status line, header lines, body)`` exactly as the server sent them."""
    with socket.create_connection(("127.0.0.1", port), timeout=60) as s:
        s.sendall(f"GET {path} HTTP/1.0\r\nHost: x\r\n\r\n".encode())
        data = b""
        while chunk := s.recv(65536):
            data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    status, *headers = head.decode("latin-1").split("\r\n")
    return status, headers, body


def _assert_json_error(port, path, names):
    status, headers, body = _raw_get(port, path)
    assert status.split(" ")[1] == "400", status
    # every line of the header section is a header: no message spilled there
    assert all(": " in h for h in headers), headers
    assert "Content-Type: application/json" in headers
    error = json.loads(body.decode("utf-8"))["error"]
    assert names in error, error


def _break(path, text="joints: [ {bad\n"):
    with open(path, "a", encoding="utf-8") as f:
        f.write(text)


def test_a_broken_joints_yaml_is_a_json_error(server):
    base, port, pkg = server
    _break(pkg / f"{ROBOT}.joints.yaml")
    _assert_json_error(port, "/api/components", "joints.yaml")


@pytest.mark.parametrize("route", ["/api/components", "/api/subassemblies"])
def test_a_broken_graph_is_a_json_error(server, route):
    base, port, pkg = server
    (pkg / "graph.json").write_text("{", encoding="utf-8")
    _assert_json_error(port, route, "graph.json")


@pytest.mark.parametrize("route", ["/api/components",
                                   f"/pkg/urdf/{ROBOT}.urdf?merged=1"])
def test_a_broken_mass_only_sidecar_is_a_json_error(server, route):
    base, port, pkg = server
    (pkg / "mass_only.yaml").write_text("- [unclosed\n", encoding="utf-8")
    _assert_json_error(port, route, "mass_only.yaml")


def test_any_other_failure_is_a_json_500_on_one_line(server, monkeypatch):
    from sw2robot.editor import webserver

    base, port, pkg = server

    def fails(self, path, query, cls):
        raise RuntimeError("first line\nsecond line")

    monkeypatch.setattr(webserver._Handler, "_get_history", fails)
    status, headers, body = _raw_get(port, "/api/history")
    assert status.split(" ")[1] == "500", status
    assert all(": " in h for h in headers), headers
    assert json.loads(body)["error"] == "first line\nsecond line"


def test_the_package_stays_usable_to_repair_it(server):
    base, port, pkg = server
    yml = pkg / f"{ROBOT}.joints.yaml"
    code, reply = _post(base, "/api/set_exclude",
                        {"names": ["plate-1"], "on": True})
    assert code == 200, reply
    _break(yml)
    # it opens, and its 3D view loads
    assert _get(base, f"/api/open?path={pkg}")[0] == 200
    with urllib.request.urlopen(f"{base}/pkg/urdf/{ROBOT}.urdf") as r:
        assert r.status == 200 and b"<robot" in r.read()
    # undo puts back the file as it was before the last edit
    code, reply = _post(base, "/api/undo", {})
    assert code == 200, reply
    assert "{bad" not in yml.read_text(encoding="utf-8")
    assert _get(base, "/api/components")[0] == 200


def test_a_valid_package_answers_as_before(server):
    base, port, pkg = server
    code, reply = _get(base, "/api/components")
    assert code == 200
    assert set(reply["links"]) == {"base_link", "arm", "plate"}
    assert reply["mass_only"] == ["plate"]
    assert _get(base, "/api/subassemblies")[0] == 200
    with urllib.request.urlopen(
            f"{base}/pkg/urdf/{ROBOT}.urdf?merged=1") as r:
        assert r.status == 200
