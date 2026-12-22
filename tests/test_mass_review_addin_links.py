"""The default-mass review of an assembly an SW2URDF add-in configured
(issue #693): the add-in names its links itself (``base_link``), so the
review must flag, list, acknowledge and gate the export by those links, not
by the CAD components (``Arm_base_1``) they hold."""
import contextlib
import io
import json
import os
import shutil
import socket
import threading
import urllib.request

import pytest
from test_sw2urdf_payload_frame_links import _coord, _joint, _link, _payload

from sw2robot.editor import webserver
from sw2robot.exporter.export import build
from sw2robot.exporter.state import ComponentState, GraphState

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "ros_examples")


def _m4(xyz):
    return [1.0, 0.0, 0.0, xyz[0], 0.0, 1.0, 0.0, xyz[1],
            0.0, 0.0, 1.0, xyz[2], 0.0, 0.0, 0.0, 1.0]


def _small_pkg(tmp_path):
    """A ``base`` and a ``plate`` the add-in calls ``base_link`` and
    ``plate_link``; neither has a material."""
    xml = _payload(_link(
        "base_link", "base-1@unit", _joint("", "", "Origin_global"), [
            _link("plate_link", "plate-1@unit",
                  _joint("plate_joint", "fixed", "plate_frame"))]))
    pkg = tmp_path / "unit"
    pkg.mkdir()
    comps = [ComponentState(name="base-1", link_name="base_1",
                            world=_m4([0, 0, 0]), sw_mass=0.2),
             ComponentState(name="plate-1", link_name="plate_1",
                            world=_m4([0, 0, 0.1]), sw_mass=0.1)]
    GraphState(robot_name="unit", source_assembly="unit.SLDASM",
               components=comps, edges=[], ground=["base-1"],
               coordinate_systems=[_coord("Origin_global", [0, 0, 0]),
                                   _coord("plate_frame", [0, 0, 0.1])],
               sw2urdf_config_xml=xml).save(str(pkg / "graph.json"))
    (pkg / "unit.joints.yaml").write_text(
        "sw2urdf_config: require\n", encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), config_path=str(pkg / "unit.joints.yaml"),
              check_geometry=False)
    return pkg, "urdf/unit.urdf", {"base_link", "plate_link"}


def _example_pkg(tmp_path, example):
    pkg = tmp_path / example
    shutil.copytree(os.path.join(FIXTURES, example), pkg)
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg))
    (urdf,) = list((pkg / "urdf").glob("*.urdf"))
    return pkg, os.path.relpath(urdf, pkg), None


@contextlib.contextmanager
def _serving(pkg, urdf_rel):
    handler = webserver._Handler
    old = (handler.pkg_dir, handler.urdf_rel, handler.robot_name,
           handler.root_dir, handler.default_variant)
    handler.pkg_dir, handler.urdf_rel = str(pkg), urdf_rel
    handler.robot_name, handler.root_dir = pkg.name, str(pkg)
    handler.default_variant = None
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    httpd, port = webserver._bind_free_port(handler, port)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        with urllib.request.urlopen(urllib.request.Request(
                f"http://127.0.0.1:{port}" + path, data=data,
                method="GET" if body is None else "POST")) as r:
            return json.loads(r.read())

    try:
        yield handler, call
    finally:
        httpd.shutdown()
        httpd.server_close()
        (handler.pkg_dir, handler.urdf_rel, handler.robot_name,
         handler.root_dir, handler.default_variant) = old


@pytest.mark.parametrize("example", [
    None, "4_WHEELER", "3_DOF_ARM", "ORIGINAL_3_DOF_ARM"])
def test_default_mass_review_names_the_addin_links(tmp_path, example):
    pkg, urdf_rel, expected = (_small_pkg(tmp_path) if example is None
                               else _example_pkg(tmp_path, example))
    with _serving(pkg, urdf_rel) as (handler, call):
        comps = call("/api/components")
        listed = comps["default_mass_links"]
        assert listed
        if expected is not None:
            assert set(listed) == expected
        # every flagged name is a URDF link with a row that shows the warning
        assert {n for n, row in comps["links"].items()
                if row["default_mass"]} == set(listed)
        assert all(comps["links"][n]["name"] for n in listed)
        payload, code = webserver._export_gate(handler, {})
        assert code == 409
        assert payload["default_mass_links"] == listed

        # "acknowledge all" sends the list back as it came
        call("/api/set_mass_reviewed", {"links": listed, "reviewed": True})
        comps = call("/api/components")
        assert comps["default_mass_links"] == []
        assert all(comps["links"][n]["reviewed"] for n in listed)
        assert webserver._export_gate(handler, {}) is None
