"""An edit, undo or export from a page refers to the package that page shows.

The server holds one open package for every tab.  The page names the package
it shows in a header on every request (web/api-fetch.js); a request that
changes or exports the package is refused, with nothing written, when the
server holds another one now (opened in another tab, or after a restart).
A request without the header (a script, an older page) goes on as before.

The collision panel sends a link's whole entry; it also sends the entry its
change was made on (``base``), and the server refuses the save when the file
holds another one (another tab saved, or a hand edit), instead of dropping
what the page never showed.
"""
import contextlib
import io
import json
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import mate_graphs as mg
import pytest
import yaml
from test_config_invariants import _post, _serve

from sw2robot.editor import webserver
from sw2robot.editor.server import commit
from sw2robot.editor.server.package_lock import PACKAGE_HEADER

BOX = {"name": "box_0", "type": "box", "xyz": [0, 0, 0], "rpy": [0, 0, 0],
       "size": [0.01, 0.01, 0.01]}
SPHERE = {"name": "sphere_0", "type": "sphere", "xyz": [0, 0, 0],
          "rpy": [0, 0, 0], "radius": 0.005}


def _build(folder):
    pkg = folder / "levers"
    with contextlib.redirect_stdout(io.StringIO()):
        mg.build(mg.levers(), str(pkg))
        commit._rebuild(str(pkg), str(pkg / "levers.joints.yaml"))
    return pkg


@pytest.fixture
def two(tmp_path):
    """Two built packages (``arm`` folder and ``plate`` folder)."""
    a, b = _build(tmp_path / "arm"), _build(tmp_path / "plate")
    yield a, b
    for p in (a, b):
        webserver._history.pop(str(p), None)


def _request(base, path, body=None, shown=None):
    headers = {"Content-Type": "application/json"}
    if shown is not None:
        headers[PACKAGE_HEADER] = urllib.parse.quote(shown, safe="")
    req = urllib.request.Request(
        base + path, headers=headers, method="GET" if body is None else "POST",
        data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _info(base):
    return _request(base, "/api/info")[1]


def _open(base, pkg):
    status, info = _request(base, "/api/open?path="
                            + urllib.parse.quote(str(pkg)))
    assert status == 200, info
    return info


def _yml(pkg):
    return Path(pkg) / "levers.joints.yaml"


def _child(pkg):
    root = ET.parse(Path(pkg) / "urdf" / "levers.urdf").getroot()
    return next(j.find("child").get("link") for j in root.findall("joint")
                if j.get("type") == "revolute")


ROOT_POSE = ("/api/set_root_pose", {"rpy": [0, 0, 1.5708]})


def test_an_edit_from_a_page_showing_another_package_is_refused(two):
    arm, plate = two
    with contextlib.redirect_stdout(io.StringIO()), _serve(arm) as base:
        shown_arm = _info(base)["package"]           # tab A shows arm
        assert shown_arm
        _open(base, plate)                           # tab B opens plate
        before = {p: _yml(p).read_bytes() for p in (arm, plate)}
        for path, body in (ROOT_POSE, ("/api/undo", {})):
            status, r = _request(base, path, body, shown=shown_arm)
            assert status == 409, r
            assert r["package_changed"] and "another robot" in r["error"]
            assert r["info"]["package"] == _info(base)["package"]
        status, r = _request(base, "/api/export/zip/start?ros=2", shown=shown_arm)
        assert status == 409 and r["package_changed"], r
        assert {p: _yml(p).read_bytes() for p in (arm, plate)} == before
        # the page that shows plate edits plate
        shown_plate = _info(base)["package"]
        status, r = _request(base, *ROOT_POSE, shown=shown_plate)
        assert status == 200, r
        assert _yml(arm).read_bytes() == before[arm]
        assert _yml(plate).read_bytes() != before[plate]


def test_a_request_without_the_header_goes_on(two):
    arm, _plate = two
    with contextlib.redirect_stdout(io.StringIO()), _serve(arm) as base:
        before = _yml(arm).read_bytes()
        status, r = _post(base, *ROOT_POSE)
        assert status == 200, r
        assert _yml(arm).read_bytes() != before


def test_the_page_sends_the_header_from_one_place():
    """Every request of the page goes through api-fetch.js, which is loaded
    before any other module sends one."""
    web = Path(webserver.WEB_DIR)
    main = (web / "main.js").read_text(encoding="utf-8")
    first = re.search(r"^import\s+['\"]\./([\w-]+)\.js['\"]", main, re.M)
    assert first and first.group(1) == "api-fetch"
    assert main.lstrip().startswith("import './api-fetch.js'")
    src = (web / "api-fetch.js").read_text(encoding="utf-8")
    assert "globalThis.fetch = " in src and PACKAGE_HEADER in src


def _collision(pkg):
    cfg = yaml.safe_load(_yml(pkg).read_text(encoding="utf-8")) or {}
    return cfg.get("collision") or {}


def test_a_collision_save_made_on_an_older_entry_is_refused(two):
    arm, _plate = two
    link = _child(arm)
    with contextlib.redirect_stdout(io.StringIO()), _serve(arm) as base:
        # tab B adds a box (made on no entry)
        status, r = _post(base, "/api/set_collision",
                          {"link": link, "entry": {"primitives": [BOX]},
                           "base": None})
        assert status == 200 and r["changed"], r
        box_entry = r["entry"]
        # tab A read the config before: its draft has no entry
        before = _yml(arm).read_bytes()
        status, r = _post(base, "/api/set_collision",
                          {"link": link, "entry": {"primitives": [SPHERE]},
                           "base": None})
        assert status == 409, r
        assert "changed elsewhere" in r["error"]
        assert _yml(arm).read_bytes() == before
        # made on what the file holds, the change is kept with the box
        status, r = _post(base, "/api/set_collision",
                          {"link": link, "base": box_entry,
                           "entry": {"primitives": [BOX, SPHERE]}})
        assert status == 200, r
        names = [p["name"] for p in next(iter(_collision(arm).values()))
                 ["primitives"]]
        assert names == ["box_0", "sphere_0"]


def test_a_hand_edit_is_not_overwritten(two):
    arm, _plate = two
    link = _child(arm)
    with contextlib.redirect_stdout(io.StringIO()), _serve(arm) as base:
        status, r = _post(base, "/api/set_collision",
                          {"link": link, "entry": {"primitives": [SPHERE]}})
        assert status == 200, r
        read = r["entry"]
        # the radius changed by hand in joints.yaml
        text = _yml(arm).read_text(encoding="utf-8")
        assert "radius: 0.005" in text
        with open(_yml(arm), "w", encoding="utf-8", newline="\n") as f:
            f.write(text.replace("radius: 0.005", "radius: 0.009"))
        status, r = _post(base, "/api/set_collision",
                          {"link": link, "base": read,
                           "entry": {"primitives": [SPHERE, BOX]}})
        assert status == 409, r
        prims = next(iter(_collision(arm).values()))["primitives"]
        assert [p["radius"] for p in prims] == [0.009]
