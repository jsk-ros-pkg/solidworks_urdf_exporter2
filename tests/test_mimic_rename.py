"""A mimic follows its master through a rename or a reset of the master's name.

The editor stores a mimic's master by joint key (``parent__child``), which the
build maps to the emitted name; a config holding the master's URDF name (what
older editors wrote) is mapped back to the key.  Drives a real in-process
editor server on a copy of the checked-in quadruped example.
"""

import json
import re
import shutil
import socket
import threading
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "quadruped"
YAML = "quadruped.joints.yaml"
MASTER_KEY = "thigh_1__shin_1"          # front_left_knee in the example


@pytest.fixture(scope="module")
def _built(tmp_path_factory):
    if not (EXAMPLE / "graph.json").is_file():
        pytest.skip("missing quadruped example")
    from sw2robot.exporter.export import build

    pkg = tmp_path_factory.mktemp("quad") / "quadruped"
    shutil.copytree(EXAMPLE, pkg)
    build(str(pkg), config_path=str(pkg / YAML), check_geometry=False)
    return pkg


@pytest.fixture
def pkg(_built, tmp_path):
    out = tmp_path / "quadruped"
    shutil.copytree(_built, out)
    return out


@pytest.fixture
def server(pkg):
    from sw2robot.editor import webserver

    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    httpd, port = webserver._bind_free_port(webserver._Handler, port)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/open?path={pkg}") as r:
            assert json.loads(r.read())["mode"] == "cad"
        yield base
    finally:
        httpd.shutdown()
        httpd.server_close()


def _post(base, path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 method="POST")
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def _urdf_mimics(pkg):
    """``{follower: master}`` and the joint names of the working URDF."""
    root = ET.parse(pkg / "urdf" / "quadruped.urdf").getroot()
    names = {j.get("name") for j in root.findall("joint")}
    mimics = {j.get("name"): j.find("mimic").get("joint")
              for j in root.findall("joint") if j.find("mimic") is not None}
    return mimics, names


def _yaml_masters(pkg):
    return re.findall(r"mimic:\s*\n\s*joint: (\S+)",
                      (pkg / YAML).read_text(encoding="utf-8"))


def _rebuild(pkg):
    from sw2robot.exporter.export import build
    build(str(pkg), config_path=str(pkg / YAML), check_geometry=False)


def test_mimic_follows_master_through_rename_and_reset(server, pkg):
    _post(server, "/api/set_mimic", {"changes": [
        {"child": "rear_left_shin", "master": "front_left_knee",
         "multiplier": 1, "offset": 0}]})
    assert _yaml_masters(pkg) == [MASTER_KEY]

    _post(server, "/api/rename", {"kind": "joint", "old": "front_left_knee",
                                  "new": "fl_knee"})
    assert _urdf_mimics(pkg)[0] == {"rear_left_knee": "fl_knee"}
    _rebuild(pkg)                       # what the next edit / CLI build does
    mimics, names = _urdf_mimics(pkg)
    assert mimics == {"rear_left_knee": "fl_knee"} and "fl_knee" in names

    _post(server, "/api/rename", {"kind": "joint", "old": "fl_knee",
                                  "new": ""})            # reset to default
    mimics, names = _urdf_mimics(pkg)
    assert mimics == {"rear_left_knee": MASTER_KEY} and MASTER_KEY in names
    assert _yaml_masters(pkg) == [MASTER_KEY]


def test_config_holding_a_urdf_name_still_resolves(server, pkg):
    # what an older editor wrote: the master by its URDF (display) name
    txt = (pkg / YAML).read_text(encoding="utf-8")
    txt = txt.replace("    child:  shin_3\n    type:   revolute\n",
                      "    child:  shin_3\n    type:   revolute\n"
                      "    mimic:\n      joint: front_left_knee\n"
                      "      multiplier: 1\n      offset: 0\n", 1)
    (pkg / YAML).write_text(txt, encoding="utf-8")
    _rebuild(pkg)
    assert _urdf_mimics(pkg)[0] == {"rear_left_knee": "front_left_knee"}

    # renaming the master moves the stored reference to the key first
    _post(server, "/api/rename", {"kind": "joint", "old": "front_left_knee",
                                  "new": "fl_knee"})
    assert _yaml_masters(pkg) == [MASTER_KEY]
    _rebuild(pkg)
    assert _urdf_mimics(pkg)[0] == {"rear_left_knee": "fl_knee"}


def test_dangling_master_is_reported(capsys):
    from sw2robot.exporter.model import Joint, resolve_mimic_masters

    def joint(name, mimic=None):
        return Joint(name=name, parent="a", child=name, jtype="revolute",
                     axis=[0, 0, 1], lower=-1, upper=1, mimic=mimic)

    joints = [joint("a__b"), joint("a__c", {"joint": "b_disp"}),
              joint("a__d", {"joint": "gone"})]
    dangling = resolve_mimic_masters(joints, {"a__b": "b_disp"})
    assert joints[1].mimic["joint"] == "a__b"
    assert dangling == [("a__d", "gone")]
    assert "mimics 'gone'" in capsys.readouterr().out


def test_repoint_handles_block_and_flow_style():
    from sw2robot.editor.webserver import _parse_doc, _repoint_mimic_masters

    txt = ("joints:\n  - parent: a\n    child: b\n    mimic:\n"
           "      joint: old  # note\n      multiplier: 1\n"
           "  - parent: a\n    child: c\n"
           "    mimic: {joint: 'old', multiplier: 2}\n"
           "  - parent: a\n    child: d\n    joint: old\n")
    doc = _parse_doc(txt)
    n = _repoint_mimic_masters(doc, {"old": "a__x"})
    out = doc.text
    assert n == 2
    assert "      joint: a__x  # note\n" in out
    assert "mimic: {joint: a__x, multiplier: 2}" in out
    assert out.endswith("    joint: old\n")       # not a mimic: left alone
