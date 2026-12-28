"""Removing a port leaves the other ports' names alone, and is refused while
an entry names it.

Ports without ``name:`` are named by their place in ``ports:``
(``dummy_link``, ``dummy_link2`` ...).  Removing the first used to number
the second one place lower, so it took the removed port's name -- and a
sensor on the removed port silently moved to it.
"""

import contextlib
import io
import re
import xml.etree.ElementTree as ET

from test_config_invariants import _post, _serve
from test_edit_owns_cad_frames import ROBOT, _package

from sw2robot.exporter.sectioncfg import port_joint_name, port_name, port_names


def _yml(pkg):
    return pkg / f"{ROBOT}.joints.yaml"


def _add_ports(pkg, sensor_on=None):
    text = _yml(pkg).read_text(encoding="utf-8")
    text += ("ports:\n"
             "  - {parent: arm_1, xyz: [0, 0, 0.01], rpy: [0, 0, 0]}\n"
             "  - {parent: plate_1, xyz: [0, 0, 0.01], rpy: [0, 0, 0]}\n")
    if sensor_on:
        text += ("gazebo_sensors:\n"
                 f"  - {{name: imu, type: imu, link: {sensor_on}}}\n")
    _yml(pkg).write_text(text, encoding="utf-8", newline="\n")


def _ports(pkg):
    """{port link: (its joint, the link it hangs from)} of the served URDF."""
    root = ET.parse(pkg / "urdf" / f"{ROBOT}.urdf").getroot()
    return {j.find("child").get("link"): (j.get("name"),
                                         j.find("parent").get("link"))
            for j in root.iter("joint")
            if j.find("child").get("link").startswith("dummy_link")}


def _build(pkg):
    from sw2robot.exporter.export import build

    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), config_path=str(_yml(pkg)), check_geometry=False)


def test_port_names_are_the_one_rule():
    cfg = {"ports": [{}, {"name": "tool"}, {}, {"joint_name": "j"}]}
    assert port_names(cfg) == [("dummy_link", "dummy_joint"),
                               ("tool", "dummy_joint_tool"),
                               ("dummy_link3", "dummy_joint3"),
                               ("dummy_link4", "j")]
    assert port_name({}, 1) == "dummy_link2"
    assert port_joint_name("dummy_link2") == "dummy_joint2"


def test_removing_a_port_keeps_the_other_ports_names(tmp_path):
    pkg = _package(tmp_path)
    _add_ports(pkg)
    _build(pkg)
    with _serve(pkg) as base:
        before_text = _yml(pkg).read_bytes()
        ports = _ports(pkg)
        assert ports == {"dummy_link": ("dummy_joint", "arm_1"),
                         "dummy_link2": ("dummy_joint2", "plate_1")}, ports
        code, reply = _post(base, "/api/remove_port", {"name": "dummy_link"})
        assert code == 200, reply
        assert _ports(pkg) == {"dummy_link2": ("dummy_joint2", "plate_1")}
        assert re.search(r"name: dummy_link2\b",
                         _yml(pkg).read_text(encoding="utf-8"))
        code, reply = _post(base, "/api/undo", {})
        assert code == 200, reply
        assert _yml(pkg).read_bytes() == before_text
        assert _ports(pkg) == ports


def test_removing_a_port_a_sensor_is_on_is_refused(tmp_path):
    pkg = _package(tmp_path)
    _add_ports(pkg, sensor_on="dummy_link")
    _build(pkg)
    with _serve(pkg) as base:
        before = _yml(pkg).read_bytes()
        code, reply = _post(base, "/api/remove_port", {"name": "dummy_link"})
        assert code != 200, reply
        assert "gazebo_sensors[0]" in str(reply), reply
        assert _yml(pkg).read_bytes() == before


def test_removing_a_port_before_the_sensors_port_is_allowed(tmp_path):
    pkg = _package(tmp_path)
    _add_ports(pkg, sensor_on="dummy_link2")
    _build(pkg)
    with _serve(pkg) as base:
        code, reply = _post(base, "/api/remove_port", {"name": "dummy_link"})
        assert code == 200, reply
        assert set(_ports(pkg)) == {"dummy_link2"}


def test_removing_a_port_keeps_a_told_apart_name(tmp_path):
    # two entries ask for one name: the build shows the second as tool_2,
    # which it keeps when the first goes
    pkg = _package(tmp_path)
    text = _yml(pkg).read_text(encoding="utf-8")
    text += ("ports:\n"
             "  - {parent: arm_1, name: tool}\n"
             "  - {parent: plate_1, name: tool}\n")
    _yml(pkg).write_text(text, encoding="utf-8", newline="\n")
    _build(pkg)
    links = _ports_named(pkg)
    assert links == {"tool": "arm_1", "tool_2": "plate_1"}, links
    with _serve(pkg) as base:
        code, reply = _post(base, "/api/remove_port", {"name": "tool"})
        assert code == 200, reply
        assert _ports_named(pkg) == {"tool_2": "plate_1"}


def _ports_named(pkg):
    """{link: parent} of the ports named ``tool...``."""
    root = ET.parse(pkg / "urdf" / f"{ROBOT}.urdf").getroot()
    return {j.find("child").get("link"): j.find("parent").get("link")
            for j in root.iter("joint")
            if j.find("child").get("link").startswith("tool")}
