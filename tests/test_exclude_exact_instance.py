"""An ``exclude:`` entry that is the full name of an instance removes that
instance only.

The editor's Delete writes the deleted link's component name (``Foo-1``)
into ``exclude:``.  Read as part of a name, it also took ``Foo-10`` ...
``Foo-12`` with it, in the editor and when the saved joints.yaml is built
again.  A partial entry (``Foo``) keeps removing every such part.
"""

import contextlib
import io
import json
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

NUMBERED = ("Foo-1", "Foo-10", "Foo-11", "Foo-12")
LINKS = {"base_link"} | {n.replace("-", "_") for n in NUMBERED}


def _eye():
    return list(np.eye(4).flatten())


def _package(pkg):
    """A base with Foo-1 and Foo-10 ... Foo-12 fixed to it; built once."""
    from sw2robot.exporter.state import ComponentState, GraphState

    pkg.mkdir()

    def part(name, fixed=False):
        return ComponentState(name=name, link_name=name.replace("-", "_"),
                              world=_eye(), fixed=fixed, material="ABS",
                              density=1040.0, sw_mass=0.1, sw_com=[0, 0, 0],
                              sw_inertia=[1, 0, 0, 1, 0, 1])

    GraphState(robot_name="demo", source_assembly="x.SLDASM",
               components=[part("base-1", fixed=True)]
               + [part(n) for n in NUMBERED]).save(str(pkg / "graph.json"))
    cfg = pkg / "demo.joints.yaml"
    cfg.write_text(yaml.safe_dump({
        "base": "base-1",
        "joints": [{"parent": "base-1", "child": n, "type": "fixed"}
                   for n in NUMBERED]}))
    _build(pkg)
    return cfg


def _build(pkg):
    from sw2robot.exporter.export import build

    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), config_path=str(pkg / "demo.joints.yaml"))


def _urdf_links(pkg):
    root = ET.parse(pkg / "urdf" / "demo.urdf").getroot()
    return {link.get("name") for link in root.findall("link")}


@pytest.mark.parametrize("entry, gone", [
    ("Foo-1", {"Foo_1"}),
    ("Foo", {n.replace("-", "_") for n in NUMBERED}),
])
def test_build_excludes_an_instance_exactly_else_part_of_a_name(
        tmp_path, entry, gone):
    pkg = tmp_path / "demo"
    cfg = _package(pkg)
    data = yaml.safe_load(cfg.read_text())
    cfg.write_text(yaml.safe_dump({"exclude": [entry], **data}))
    _build(pkg)
    assert _urdf_links(pkg) == LINKS - gone


@pytest.fixture
def server(tmp_path):
    from sw2robot.editor import webserver

    pkg = tmp_path / "demo"
    _package(pkg)
    import socket

    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    httpd, port = webserver._bind_free_port(webserver._Handler, port)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        assert _get(base, f"/api/open?path={pkg}")["mode"] == "cad"
        yield base, pkg
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


def _get(base, path):
    with urllib.request.urlopen(base + path) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def test_delete_removes_exactly_the_link_and_undo_restores_it(server):
    base, pkg = server
    # what the editor's Delete sends: the selected link's component name
    comp = _get(base, "/api/components")["links"]["Foo_1"]["name"]
    assert comp == "Foo-1"
    code, reply = _post(base, "/api/set_exclude",
                        {"names": [comp], "on": True})
    assert code == 200, reply
    assert reply["excluded"] == ["Foo-1"]
    assert _urdf_links(pkg) == LINKS - {"Foo_1"}
    # the saved joints.yaml, built again from the command line
    _build(pkg)
    assert _urdf_links(pkg) == LINKS - {"Foo_1"}
    code, reply = _post(base, "/api/undo", {})
    assert code == 200, reply
    assert _urdf_links(pkg) == LINKS
    assert "exclude" not in (yaml.safe_load(
        (pkg / "demo.joints.yaml").read_text()) or {})
    # the excluded list's own restore
    _post(base, "/api/set_exclude", {"names": [comp], "on": True})
    code, reply = _post(base, "/api/set_exclude",
                        {"names": [comp], "on": False})
    assert code == 200, reply
    assert reply["excluded"] == []
    assert _urdf_links(pkg) == LINKS
