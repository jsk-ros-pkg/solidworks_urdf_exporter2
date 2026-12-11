"""A joints.yaml row restating a joint of the SW2URDF configuration is the
row that joint comes from.

The build writes a row for every joint, the SW2URDF ones included, and a
later build takes those rows' values for them.  The editor saves a joint
edit in the joint's row and refuses one for a joint no row makes
(``Joint.row`` is None).  The SW2URDF joints lost their row on the way, so
every edit of them was refused although their row is read.  The
SW2URDF fixtures here are the add-in's own output.
"""
import contextlib
import io
import json
import os
import shutil
import socket
import threading
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import pytest
from test_expand import _post_json

from sw2robot.editor import webserver
from sw2robot.exporter.export import build
from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import GraphState

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "ros_examples")


def _built(tmp_path):
    pkg = tmp_path / "3_DOF_ARM"
    shutil.copytree(os.path.join(FIXTURES, "3_DOF_ARM"), pkg)
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg))
    (yml,) = list(pkg.glob("*.joints.yaml"))
    return pkg, yml.read_text(encoding="utf-8")


def _model(pkg, text):
    with contextlib.redirect_stdout(io.StringIO()):
        return build_model(GraphState.load(str(pkg / "graph.json")),
                           config=webserver._yaml_config(text) or {},
                           meshes_dir=str(pkg / "meshes"))


def test_sw2urdf_joints_come_from_their_rows(tmp_path):
    pkg, text = _built(tmp_path)
    movable = [j for j in _model(pkg, text).joints if j.jtype != "fixed"]
    assert movable
    assert all(j.row is not None for j in movable), \
        [(j.name, j.row) for j in movable]
    assert webserver._live_rows(str(pkg), text) >= {j.row for j in movable}


def test_a_value_saved_in_a_sw2urdf_joints_row_is_built(tmp_path):
    pkg, text = _built(tmp_path)
    joint = next(j for j in _model(pkg, text).joints if j.jtype != "fixed")
    lines = text.splitlines(keepends=True)
    rows = [i for i, line in enumerate(lines)
            if line.lstrip().startswith("- parent:")]
    lines.insert(rows[joint.row] + 3, "    effort: 7\n")
    again = next(j for j in _model(pkg, "".join(lines)).joints
                 if j.name == joint.name)
    assert again.effort == 7


@pytest.fixture(params=["3_DOF_ARM", "4_WHEELER"])
def served(request, tmp_path):
    """A built SW2URDF example, open in an in-process editor.

    Yields
    ------
    tuple of (str, pathlib.Path, list of xml.etree.ElementTree.Element)
        The server's base URL, the package directory and the built URDF's
        movable joints.
    """
    pkg = tmp_path / request.param
    shutil.copytree(os.path.join(FIXTURES, request.param), pkg)
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg))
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
        yield base, pkg, _movable(pkg)
    finally:
        httpd.shutdown()
        httpd.server_close()


def _movable(pkg):
    (urdf,) = list((pkg / "urdf").glob("*.urdf"))
    return [j for j in ET.parse(urdf).getroot().findall("joint")
            if j.get("type") != "fixed"]


def _physics(joint, **changes):
    """A ``set_physics`` item as the page sends it: every field, read off
    the served joint, with ``changes`` applied."""
    def at(tag, attr):
        el = joint.find(tag)
        v = None if el is None else el.get(attr)
        return None if v is None else float(v)

    item = {"child": joint.find("child").get("link"),
            "effort": at("limit", "effort"),
            "velocity": at("limit", "velocity"),
            "damping": at("dynamics", "damping"),
            "friction": at("dynamics", "friction"),
            "soft_lower_limit": at("safety_controller", "soft_lower_limit"),
            "soft_upper_limit": at("safety_controller", "soft_upper_limit"),
            "k_position": at("safety_controller", "k_position"),
            "k_velocity": at("safety_controller", "k_velocity"),
            "cal_rising": at("calibration", "rising"),
            "cal_falling": at("calibration", "falling")}
    item.update(changes)
    return item


def _rebuilt(pkg):
    """The movable joints of a fresh build from the package's joints.yaml."""
    (yml,) = list(pkg.glob("*.joints.yaml"))
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), config_path=str(yml))
    return {j.get("name"): j for j in _movable(pkg)}


def test_editor_saves_physics_and_flip_of_sw2urdf_joints(served):
    """The editor's physics edit and flip of a SW2URDF joint are saved in
    its joints.yaml row and kept by the next build."""
    base, pkg, movable = served
    assert movable
    joint = movable[0]
    name, child = joint.get("name"), joint.find("child").get("link")
    axis = [float(x) for x in joint.find("axis").get("xyz").split()]

    code, resp = _post_json(base, "/api/set_physics", {"physics": [
        _physics(joint, effort=3.0, velocity=2.0, damping=0.1)]})
    assert code == 200, resp
    assert resp["applied"] == [child] and not resp["not_saved"], resp

    code, resp = _post_json(base, "/api/set_axis", {"joints": [name]})
    assert code == 200, resp

    again = _rebuilt(pkg)[name]
    assert float(again.find("limit").get("effort")) == 3.0
    assert float(again.find("dynamics").get("damping")) == 0.1
    flipped = [float(x) for x in again.find("axis").get("xyz").split()]
    assert flipped == pytest.approx([-a for a in axis], abs=1e-9)
