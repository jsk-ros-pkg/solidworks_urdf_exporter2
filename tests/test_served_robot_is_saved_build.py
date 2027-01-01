"""The editor serves the robot the saved files build, the one its export writes.

A hand edit of joints.yaml, or of ``active:`` in configurations.yaml, made
while the editor ran or while it was closed, used to leave the served URDF as
it was: opening the package and the page's load only built a missing URDF.
The edit path and the export already asked whether the served URDF is the
build of the saved files; opening, loading and the export now all ask the
same function (``commit.bring_up_to_date`` / ``commit._built_from``).
"""
import contextlib
import io
import json
import os
import shutil
import threading
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

ROBOT = "bot"
URDF_REL = f"urdf/{ROBOT}.urdf"


def _eye():
    return list(np.eye(4).flatten())


def _config(upper=1.0):
    return {"base": "base-1",
            "joints": [{"parent": "base-1", "child": "arm-1",
                        "type": "revolute", "axis": [0, 0, 1],
                        "lower": -1.0, "upper": upper},
                       {"parent": "base-1", "child": "plate-1",
                        "type": "fixed"}]}


def _write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _package(pkg):
    """A base with an arm on a revolute joint and a plate fixed to it."""
    from sw2robot.exporter.export import build
    from sw2robot.exporter.state import ComponentState, GraphState

    pkg.mkdir()
    (pkg / "meshes").mkdir()

    def part(name, fixed=False):
        return ComponentState(name=name, link_name=name.split("-")[0],
                              world=_eye(), fixed=fixed, material="ABS",
                              density=1040.0, sw_mass=0.1, sw_com=[0, 0, 0],
                              sw_inertia=[1, 0, 0, 1, 0, 1])

    GraphState(robot_name=ROBOT, source_assembly="x.SLDASM",
               configuration="Default",
               components=[part("base-1", fixed=True), part("arm-1"),
                           part("plate-1")]).save(str(pkg / "graph.json"))
    cfg = pkg / f"{ROBOT}.joints.yaml"
    _write(cfg, yaml.safe_dump(_config()))
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), config_path=str(cfg))
    return cfg


def _two_configurations(pkg, other="No plate"):
    """Save the package as ``Default`` and as ``other``: ``No plate``
    (without the plate) or ``Plate up`` (the plate 0.2 m higher);
    ``Default`` active and in the root."""
    from sw2robot.exporter import snapshots

    graph = json.loads((pkg / "graph.json").read_bytes())
    paths = {"Default": f"{snapshots.STORE}/0", other: f"{snapshots.STORE}/1"}
    for name, rel in paths.items():
        shutil.copytree(pkg / "meshes", pkg / rel / "meshes")
        state = dict(graph, configuration=name, configurations=list(paths))
        if name == "No plate":
            state["components"] = [c for c in graph["components"]
                                   if c["name"] != "plate-1"]
        elif name == "Plate up":
            state["components"] = [
                dict(c, world=[*c["world"][:11], 0.2, *c["world"][12:]])
                if c["name"] == "plate-1" else c
                for c in graph["components"]]
        _write(pkg / rel / "graph.json", json.dumps(state))
    snapshots.write(pkg, {"active": "Default", "snapshots": paths})


@pytest.fixture
def server(tmp_path):
    from sw2robot.editor import webserver

    pkg = tmp_path / ROBOT
    cfg = _package(pkg)
    httpd, _ = webserver._bind_free_port(webserver._Handler, 0)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert _get(base, f"/api/open?path={pkg}")["mode"] == "cad"
        yield base, pkg, cfg
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._history.pop(str(pkg), None)


def _get(base, path):
    with urllib.request.urlopen(base + path) as r:
        return json.loads(r.read())


def _served(base):
    with urllib.request.urlopen(f"{base}/pkg/{URDF_REL}") as r:
        return ET.fromstring(r.read())


def _upper(root):
    return float(root.find("joint[@name='base__arm']/limit").get("upper"))


def test_page_load_shows_a_hand_edit_of_joints_yaml(server):
    base, pkg, cfg = server
    assert _upper(_served(base)) == 1.0
    _write(cfg, yaml.safe_dump(_config(upper=0.5)))
    saved = cfg.read_bytes()
    info = _get(base, "/api/info")
    assert info["build_warning"] is None
    assert _upper(_served(base)) == 0.5
    assert cfg.read_bytes() == saved        # joints.yaml is only read


def test_open_shows_a_hand_edit_made_while_closed(server):
    base, pkg, cfg = server
    _write(cfg, yaml.safe_dump(_config(upper=0.25)))
    _get(base, f"/api/open?path={pkg}")
    assert _upper(_served(base)) == 0.25


def test_open_of_an_unchanged_package_does_not_rebuild(server, monkeypatch):
    from sw2robot.editor.server import commit

    base, pkg, _cfg = server
    monkeypatch.setattr(commit, "_rebuild", lambda *a: pytest.fail("rebuilt"))
    _get(base, f"/api/open?path={pkg}")
    assert _get(base, "/api/info")["build_warning"] is None


def test_a_hand_edit_that_does_not_build_keeps_the_last_robot(server):
    base, pkg, cfg = server
    _write(cfg, yaml.safe_dump({**_config(upper=0.5), "base": "nothing-1"}))
    info = _get(base, "/api/info")
    assert info["build_warning"] and "joints.yaml" in info["build_warning"]
    # the line the page shows
    assert info["build_warning"] in info["configuration_warning"]
    assert _upper(_served(base)) == 1.0


def test_hand_edited_active_configuration_is_shown_and_exported(server):
    from sw2robot.editor.server import commit
    from sw2robot.editor.server.export import _export_params
    from sw2robot.exporter import snapshots

    base, pkg, cfg = server
    _two_configurations(pkg)
    assert _get(base, "/api/info")["configuration"] == "Default"
    index = snapshots.read(pkg)
    snapshots.write(pkg, {**index, "active": "No plate"})
    # the edit path asks the same: the served robot is not the saved one
    assert not commit._built_from(str(pkg), URDF_REL, cfg.read_text("utf-8"))
    yml = yaml.safe_dump({**_config(), "joints": _config()["joints"][:1]})
    _write(cfg, yml)
    info = _get(base, "/api/info")
    assert info["configuration"] == "No plate" and not info["build_warning"]
    assert {e.get("name") for e in _served(base).findall("link")} \
        == {"base_link", "arm"}
    _robot, params = _export_params(str(pkg), URDF_REL, ROBOT,
                                    {"target": "ros2"})
    links = {e.get("name") for e in
             ET.fromstring(params["urdf_text"]).findall("link")}
    assert links == {"base_link", "arm"}


def test_export_builds_a_pending_configuration_first(server):
    from sw2robot.editor.server.export import _export_params
    from sw2robot.exporter import snapshots

    base, pkg, cfg = server
    _two_configurations(pkg)
    _get(base, "/api/info")
    snapshots.write(pkg, {**snapshots.read(pkg), "active": "No plate"})
    _write(cfg, yaml.safe_dump({**_config(),
                                "joints": _config()["joints"][:1]}))
    _robot, params = _export_params(str(pkg), URDF_REL, ROBOT,
                                    {"target": "ros2"})
    assert "plate" not in {e.get("name") for e in
                           ET.fromstring(params["urdf_text"]).findall("link")}
    assert json.loads((pkg / "graph.json").read_bytes())["configuration"] \
        == "No plate"
    assert os.path.isfile(pkg / URDF_REL)


def test_edit_after_a_hand_edited_active_configuration_is_kept(server):
    """The edit builds the saved configuration first, so the plate that
    configuration moves is not counted as a change the edit made."""
    from sw2robot.exporter import snapshots

    base, pkg, cfg = server
    _two_configurations(pkg, "Plate up")
    _get(base, "/api/info")
    snapshots.write(pkg, {**snapshots.read(pkg), "active": "Plate up"})
    req = urllib.request.Request(
        base + "/api/set_limits",
        data=json.dumps({"limits": [{"child": "arm", "lower": -0.3,
                                     "upper": 0.7, "continuous": False}]})
        .encode(), headers={"Content-Type": "application/json"},
        method="POST")
    with urllib.request.urlopen(req) as r:
        assert r.status == 200 and json.loads(r.read())["applied"] == ["arm"]
    assert _upper(_served(base)) == 0.7
    origin = _served(base).find("joint[@name='base__plate']/origin")
    assert float(origin.get("xyz").split()[2]) == pytest.approx(0.2)


# -- graph.json: a re-extraction changes what the build reads ---------------

def _add_part(pkg, name="tool-1"):
    """Add a part to graph.json, as a re-extraction does."""
    graph = json.loads((pkg / "graph.json").read_bytes())
    part = dict(next(c for c in graph["components"]
                     if c["name"] == "plate-1"), name=name,
                link_name=name.split("-")[0])
    graph["components"].append(part)
    _write(pkg / "graph.json", json.dumps(graph))


def _counting_rebuild(monkeypatch):
    from sw2robot.editor.server import commit

    calls, real = [], commit._rebuild

    def rebuild(pkg_dir, yml):
        calls.append(pkg_dir)
        real(pkg_dir, yml)

    monkeypatch.setattr(commit, "_rebuild", rebuild)
    return calls


def _links(pkg):
    root = ET.parse(pkg / URDF_REL).getroot()
    return {e.get("name") for e in root.findall("link")}


def test_page_load_shows_a_changed_graph_json(server):
    base, pkg, cfg = server
    assert "tool" not in {e.get("name") for e in _served(base).findall("link")}
    _add_part(pkg)
    info = _get(base, "/api/info")
    assert info["build_warning"] is None
    assert "tool" in {e.get("name") for e in _served(base).findall("link")}


def test_a_graph_json_that_does_not_build_keeps_the_last_robot(server):
    base, pkg, cfg = server
    before = (pkg / URDF_REL).read_bytes()
    graph = json.loads((pkg / "graph.json").read_bytes())
    graph["components"] = "not a list"
    _write(pkg / "graph.json", json.dumps(graph))
    info = _get(base, "/api/info")
    assert info["build_warning"] and "do not build" in info["build_warning"]
    assert (pkg / URDF_REL).read_bytes() == before


def test_unchanged_graph_json_is_not_rebuilt(tmp_path, monkeypatch):
    from sw2robot.editor.server.commit import bring_up_to_date

    pkg = tmp_path / ROBOT
    _package(pkg)
    calls = _counting_rebuild(monkeypatch)
    assert bring_up_to_date(str(pkg), URDF_REL) is None
    assert calls == []
    _add_part(pkg)
    assert bring_up_to_date(str(pkg), URDF_REL) is None
    assert len(calls) == 1 and "tool" in _links(pkg)
    assert bring_up_to_date(str(pkg), URDF_REL) is None
    assert len(calls) == 1


def test_a_table_of_an_older_build_is_not_rebuilt_on_each_load(
        tmp_path, monkeypatch):
    from sw2robot.editor.server.commit import bring_up_to_date
    from sw2robot.exporter.link_table import table_path

    pkg = tmp_path / ROBOT
    _package(pkg)
    path = table_path(str(pkg / URDF_REL))
    with open(path, encoding="utf-8") as f:
        table = json.load(f)
    assert "inputs" in table
    del table["inputs"]
    _write(path, json.dumps(table))
    calls = _counting_rebuild(monkeypatch)
    for _ in range(2):
        assert bring_up_to_date(str(pkg), URDF_REL) is None
    assert calls == []


def test_a_copied_package_is_not_rebuilt(tmp_path, monkeypatch):
    from sw2robot.editor.server.commit import bring_up_to_date

    pkg = tmp_path / ROBOT
    _package(pkg)
    copy = tmp_path / "copy" / ROBOT
    shutil.copytree(pkg, copy, copy_function=shutil.copyfile)  # new times
    for f in copy.rglob("*"):
        os.utime(f, (1_000_000_000, 1_000_000_000))
    calls = _counting_rebuild(monkeypatch)
    assert bring_up_to_date(str(copy), URDF_REL) is None
    assert calls == []


@pytest.mark.parametrize("name", ["meshes/arm.stl", "meshes\\arm.stl"])
def test_a_mesh_inside_a_subassembly_counts(tmp_path, name):
    """Also as a package written on Windows names it."""
    from sw2robot.exporter.link_table import build_inputs

    (tmp_path / "meshes").mkdir()
    mesh = tmp_path / "meshes" / "arm.stl"
    mesh.write_bytes(b"x" * 10)
    _write(tmp_path / "graph.json", json.dumps({
        "components": [],
        "subassemblies": {"C:/cad/leg.SLDASM": {
            "components": [{"name": "arm-1", "mesh_file": name}]}}}))
    before = build_inputs(str(tmp_path))
    assert build_inputs(str(tmp_path)) == before
    mesh.write_bytes(b"x" * 11)
    after = build_inputs(str(tmp_path))
    assert after["graph"] == before["graph"]
    assert after["meshes"] != before["meshes"]
