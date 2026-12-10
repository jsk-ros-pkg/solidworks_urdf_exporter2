"""Past editor issues, run through their own reproduction steps.

Each test performs the steps of the issue it is named after through the
editor's HTTP endpoints, as the page sends them, and checks the symptom the
issue reported.
"""

import json
import shutil
import socket
import threading
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from test_expand import _comp, _post_json, _server, make_graph

ROOT = Path(__file__).resolve().parents[1]
QUADRUPED = ROOT / "examples" / "quadruped"
QYAML = "quadruped.joints.yaml"


@pytest.fixture(scope="module")
def _quadruped_built(tmp_path_factory):
    """The quadruped example built once with its own joints.yaml."""
    from sw2robot.exporter.export import build

    pkg = tmp_path_factory.mktemp("quad") / "quadruped"
    shutil.copytree(QUADRUPED, pkg, ignore=shutil.ignore_patterns("cad"))
    build(str(pkg), config_path=str(pkg / QYAML), check_geometry=False)
    return pkg


@pytest.fixture
def quadruped(_quadruped_built, tmp_path):
    """A fresh copy of the built quadruped, served by an in-process editor.

    Yields
    ------
    tuple of (str, pathlib.Path)
        The server's base URL and the package directory.
    """
    from sw2robot.editor import webserver

    pkg = tmp_path / "quadruped"
    shutil.copytree(_quadruped_built, pkg)
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    httpd, port = webserver._bind_free_port(webserver._Handler, port)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        query = urllib.parse.quote(str(pkg))
        with urllib.request.urlopen(f"{base}/api/open?path={query}") as r:
            assert json.loads(r.read())["mode"] == "cad"
        yield base, pkg
    finally:
        httpd.shutdown()
        httpd.server_close()


def _row(cfg, child):
    return next(r for r in cfg["joints"] if r["child"] == child)


# Regression: #459
def test_issue_459_limits_after_mimic_keep_one_pair(quadruped):
    """The mimic tool, then a new range on the follower: one lower/upper
    pair in its row, and the next build keeps the new range."""
    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.export import build

    base, pkg = quadruped
    code, resp = _post_json(base, "/api/set_mimic", {"changes": [{
        "child": "front_right_thigh", "master": "front_left_hip",
        "multiplier": 1, "offset": 0}]})
    assert code == 200, resp
    text = (pkg / QYAML).read_text(encoding="utf-8")
    assert _row(jointcfg.loads(text), "thigh_2")["mimic"]
    code, resp = _post_json(base, "/api/set_limits", {"limits": [{
        "child": "front_right_thigh", "lower": -0.81049,
        "upper": 5.02655}]})
    assert code == 200 and resp["applied"] == ["front_right_thigh"], resp
    text = (pkg / QYAML).read_text(encoding="utf-8")
    # the strict loader refuses a second lower/upper in the row
    row = _row(jointcfg.loads(text), "thigh_2")
    assert (row["lower"], row["upper"]) == (-0.81049, 5.02655)
    assert row["mimic"]["joint"] in ("body_1__thigh_1", "front_left_hip")
    build(str(pkg), config_path=str(pkg / QYAML), check_geometry=False)
    robot = ET.parse(pkg / "urdf" / "quadruped.urdf").getroot()
    hip = next(j for j in robot.findall("joint")
               if j.get("name") == "front_right_hip")
    limit = hip.find("limit")
    assert (float(limit.get("lower")), float(limit.get("upper"))) == \
        pytest.approx((-0.81049, 5.02655))


# Regression: #483
MIRRORED = """
exclude: [thigh_1, shin_1, thigh_3, shin_3]
mirror_limbs:
  - {root: thigh_2, plane: xz, prefix: left_}
  - {root: thigh_4, plane: xz, prefix: left_}
"""


@pytest.mark.parametrize("path, body", [
    ("/api/set_limits", {"limits": [{"child": "left_shin_2",
                                     "lower": -0.1745329252,
                                     "upper": 2.094395102}]}),
    ("/api/set_physics", {"physics": [{"child": "left_shin_2",
                                       "effort": 3, "velocity": 5}]}),
    ("/api/set_mimic", {"changes": [{"child": "left_shin_2",
                                     "master": "front_right_knee",
                                     "multiplier": 1, "offset": 0}]}),
], ids=["limits", "physics", "mimic"])
def test_issue_483_generated_joint_edit_is_refused_unsaved(quadruped, path,
                                                           body):
    """A range, physics or mimic edit on a joint ``mirror_limbs:``
    generates has no joints.yaml row to keep it: it is refused with the
    reason, as a flip is, and neither joints.yaml nor the URDF changes."""
    from sw2robot.exporter.export import build

    base, pkg = quadruped
    yml = pkg / QYAML
    yml.write_text(yml.read_text(encoding="utf-8") + MIRRORED,
                   encoding="utf-8")
    build(str(pkg), config_path=str(yml), check_geometry=False)
    query = urllib.parse.quote(str(pkg))
    with urllib.request.urlopen(f"{base}/api/open?path={query}") as r:
        assert json.loads(r.read())["mode"] == "cad"
    urdf = pkg / "urdf" / "quadruped.urdf"
    text, served = yml.read_bytes(), urdf.read_bytes()
    assert b'name="left_thigh_2__shin_2"' in served

    code, resp = _post_json(base, path, body)
    assert code == 409, resp
    assert "'left_thigh_2__shin_2' has no joints.yaml entry" in resp["error"]
    assert yml.read_bytes() == text
    assert urdf.read_bytes() == served

    # in a batch, the joints with a row are still applied; the generated
    # one does not get what was sent for it (its source joint is in the
    # batch, with other values, and a copy may follow its source)
    batch = json.loads(json.dumps(body))
    items = next(iter(batch.values()))
    items.append({**items[0], "child": "front_right_shin", **{
        "/api/set_limits": {"lower": -0.5, "upper": 0.5},
        "/api/set_physics": {"effort": 7, "velocity": 2},
        "/api/set_mimic": {"master": "front_right_hip",
                           "multiplier": 0.5},
    }[path]})
    code, resp = _post_json(base, path, batch)
    assert code == 200, resp
    assert resp["applied"] == ["front_right_shin"]
    assert resp["missed"] == ["left_shin_2"]
    assert "left_thigh_2__shin_2" in resp["not_saved"][0]
    gen = next(j for j in ET.parse(urdf).getroot().findall("joint")
               if j.get("name") == "left_thigh_2__shin_2")
    if path == "/api/set_limits":
        assert float(gen.find("limit").get("lower")) != \
            pytest.approx(-0.1745329252)
    elif path == "/api/set_physics":
        assert float(gen.find("limit").get("effort")) != 3
    else:
        mimic = gen.find("mimic")
        assert mimic is None or abs(float(mimic.get("multiplier",
                                                     1))) != 1


# Regression: #284
@pytest.mark.parametrize("before, kept", [
    ("exclude: [rear_left_shin, rear_right_shin]\n",
     ["rear_left_shin", "rear_right_shin"]),
    ("exclude:\n  - shin_4\n", ["shin_4"]),
], ids=["flow", "indented"])
def test_issue_284_list_toggles_keep_flow_and_indented_items(
        quadruped, before, kept):
    """Excluding a link and marking one mass-only, on a flow list (the
    template's style) and an indented block list: the file parses, nothing
    already listed is lost, and no item is glued to another."""
    from sw2robot.exporter import jointcfg

    base, pkg = quadruped
    yml = pkg / QYAML
    yml.write_text(yml.read_text(encoding="utf-8") + before
                   + "mass_only:\n  - shin_3\n", encoding="utf-8")
    code, resp = _post_json(base, "/api/set_exclude",
                            {"name": "front_left_shin", "on": True})
    assert code == 200, resp
    code, resp = _post_json(base, "/api/set_mass_only",
                            {"link": "front_right_shin", "on": True})
    assert code == 200, resp
    cfg = jointcfg.loads(yml.read_text(encoding="utf-8"))
    inv = {v: k for k, v in cfg["link_names"].items()}
    assert sorted(inv.get(x, x) for x in cfg["exclude"]) == sorted(
        [inv.get(x, x) for x in kept] + ["shin_1"])
    assert sorted(cfg["mass_only"]) == ["shin_2", "shin_3"]


def _hash_name_graph():
    """``make_graph`` plus a second servo instance named ``Assembly #2-1``.

    Returns
    -------
    sw2robot.exporter.state.GraphState
        The graph.
    """
    graph = make_graph()
    graph.components.append(_comp("Assembly #2-1", "Assembly_2_1",
                                  xyz=(0.3, 0, 0), sub=True,
                                  path="X:/fake/servo_unit.SLDASM"))
    return graph


# Regression: #284
def test_issue_284_subassembly_mode_on_a_name_with_hash(tmp_path):
    """Preview modes for ``Assembly #2-1`` and then ``servo-1`` (kept rigid
    by a block ``no_expand:``): the file still parses, both modes read back,
    and the ``no_expand:`` rule the normal build reads is kept."""
    from sw2robot.exporter import jointcfg

    before = "base: plate-1\nno_expand:\n- servo-1\n"
    with _server(tmp_path, _hash_name_graph(), before) as (base, yml):
        for name, mode in (("Assembly #2-1", "expand"),
                           ("servo-1", "auto"),
                           ("Assembly #2-1", "no_expand")):
            code, resp = _post_json(base, "/api/set_subassembly_mode",
                                    {"name": name, "mode": mode})
            assert code == 200, resp
            cfg = jointcfg.loads(yml.read_text(encoding="utf-8"))
        assert cfg["no_expand"] == ["servo-1"]
        with urllib.request.urlopen(base + "/api/subassemblies") as r:
            rows = {row["name"]: (row["override"], row["mode_source"])
                    for row in json.loads(r.read())["subassemblies"]}
        assert rows["Assembly #2-1"] == ("no_expand", "saved")
        assert rows["servo-1"] == ("auto", "saved")
