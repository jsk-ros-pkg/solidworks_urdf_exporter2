"""*mirror limb* in the editor on a link shown by another name than its
part: the rename follows the shown names, the panel finds the spec by the
shown name, and ``remove`` takes the copy's own settings with it (one undo
brings both back).  Driven through the server's own routes on a small
assembly made here."""
import json
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml


def _post(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _get_json(base, path):
    with urllib.request.urlopen(base + path) as r:
        return json.loads(r.read().decode("utf-8"))


def _links(pkg):
    root = ET.parse(str(pkg / "urdf" / "demo.urdf")).getroot()
    return {ln.get("name") for ln in root.findall("link")}


def _cfg(pkg):
    return yaml.safe_load((pkg / "demo.joints.yaml").read_text()) or {}


@pytest.fixture
def server(tmp_path):
    import socket

    from sw2robot.editor import webserver
    from sw2robot.exporter.export import build
    from sw2robot.exporter.state import ComponentState, GraphState

    pkg = tmp_path / "pkg"
    pkg.mkdir()

    def part(name, y):
        world = np.eye(4)
        world[1, 3] = y
        return ComponentState(name=name, link_name=name,
                              world=list(world.flatten()),
                              material="ABS", density=1040.0, sw_mass=1.0,
                              sw_com=[0.0, y, 0.0],
                              sw_inertia=[1, 0, 0, 1, 0, 1])

    GraphState(robot_name="demo", source_assembly="x.SLDASM",
               components=[part("base", 0.0), part("arm", 0.1),
                           part("plate", 0.2)]).save(str(pkg / "graph.json"))
    cfg = pkg / "demo.joints.yaml"
    cfg.write_text(yaml.safe_dump({
        "base": "base",
        "link_names": {"arm": "left_arm", "plate": "left_plate"},
        "joints": [
            {"parent": "base", "child": "arm", "type": "revolute",
             "axis_dir": [0, 0, 1]},
            {"parent": "arm", "child": "plate", "type": "revolute",
             "axis_dir": [1, 0, 0]},
        ]}), newline="\n")
    build(str(pkg), config_path=str(cfg))

    s = socket.socket()
    s.bind(("", 0))
    free = s.getsockname()[1]
    s.close()
    httpd, port = webserver._bind_free_port(webserver._Handler, free)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        assert _get_json(base, f"/api/open?path={pkg}")["mode"] == "cad"
        yield base, pkg
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


def _generate(base):
    return _post(base, "/api/set_mirror_limb",
                 {"link": "left_arm", "on": True, "plane": "xz",
                  "rename_from": "left", "rename_to": "right"})


def test_a_rename_applies_to_the_shown_names(server):
    base, pkg = server
    code, r = _generate(base)
    assert code == 200, r
    assert {"right_arm", "right_plate"} <= _links(pkg)
    # the config keeps the part as root
    assert _cfg(pkg)["mirror_limbs"][0]["root"] == "arm"


def test_the_page_gets_the_spec_under_the_shown_names(server):
    base, pkg = server
    assert _generate(base)[0] == 200
    specs = _find_specs(base)
    assert specs[0]["link"] == "left_arm"
    assert specs[0]["links"] == ["right_arm", "right_plate"]


def _find_specs(base):
    def walk(v):
        if isinstance(v, dict):
            if "mirror_limbs" in v:
                return v["mirror_limbs"]
            for x in v.values():
                got = walk(x)
                if got is not None:
                    return got
        return None
    return walk(_get_json(base, "/api/components"))


def test_remove_takes_the_copys_settings_and_undo_brings_them_back(server):
    base, pkg = server
    assert _generate(base)[0] == 200
    for path, body in [
            ("/api/set_material", {"link": "right_plate", "density": 2700}),
            ("/api/set_color", {"link": "right_arm", "color": "#ff0000"}),
            ("/api/set_material", {"link": "left_plate", "density": 1200}),
            ("/api/add_port", {"link": "right_plate", "name": "tip",
                               "xyz": [0, 0, 0.01]})]:
        code, r = _post(base, path, body)
        assert code == 200, (path, r)
    before = (pkg / "demo.joints.yaml").read_text()
    code, r = _post(base, "/api/set_mirror_limb",
                    {"link": "left_arm", "on": False})
    assert code == 200, r
    cfg = _cfg(pkg)
    assert "mirror_limbs" not in cfg
    assert cfg["densities"] == {"plate": 1200}
    assert "colors" not in cfg and "ports" not in cfg
    assert cfg["link_names"] == {"arm": "left_arm", "plate": "left_plate"}
    assert not {"right_arm", "right_plate", "tip"} & _links(pkg)

    code, r = _post(base, "/api/undo", {})
    assert code == 200, r
    assert (pkg / "demo.joints.yaml").read_text() == before
    assert {"right_arm", "right_plate"} <= _links(pkg)


def test_every_section_is_either_read_for_a_copy_or_names_none():
    """A section added to joints.yaml must be put in one of the two lists,
    so a copy's setting there cannot outlive the copy unnoticed."""
    from sw2robot.editor.server.mirror import (
        LIMB_SETTING_SECTIONS,
        NO_LIMB_SETTING_SECTIONS,
    )
    from sw2robot.exporter.jointcfg import TOP_LEVEL_KEYS

    read, none = set(LIMB_SETTING_SECTIONS), set(NO_LIMB_SETTING_SECTIONS)
    assert not read & none
    assert read | none == set(TOP_LEVEL_KEYS)


def test_an_old_rule_on_the_part_name_keeps_its_names():
    from sw2robot.exporter.limb_mirror import mirrored_link_name

    spec = {"rename": {"_1": "_right"}}
    assert mirrored_link_name(spec, "thigh_1", "front_left_thigh") \
        == "thigh_right"
    assert mirrored_link_name({"rename": {"left": "right"}}, "thigh_1",
                              "front_left_thigh") == "front_right_thigh"
    assert mirrored_link_name({"rename": {"x": "y"}}, "thigh_1",
                              "front_left_thigh") == "thigh_1"


def _joint_of(pkg, child):
    root = ET.parse(str(pkg / "urdf" / "demo.urdf")).getroot()
    return next(j.get("name") for j in root.findall("joint")
                if j.find("child").get("link") == child)


def test_remove_takes_the_copys_renamed_joint_with_it(server):
    """A joint_names: / joint_reviewed: entry is keyed by the joint's
    default name; after a rename the served URDF has the new one, and
    remove must still find the entry as the copy's."""
    base, pkg = server
    assert _generate(base)[0] == 200
    code, r = _post(base, "/api/set_joint_reviewed",
                    {"link": "right_arm", "reviewed": True})
    assert code == 200, r
    code, r = _post(base, "/api/rename",
                    {"kind": "joint", "old": _joint_of(pkg, "right_arm"),
                     "new": "far_joint"})
    assert code == 200, r
    assert _joint_of(pkg, "right_arm") == "far_joint"
    code, r = _post(base, "/api/set_mirror_limb",
                    {"link": "left_arm", "on": False})
    assert code == 200, r
    cfg = _cfg(pkg)
    assert "mirror_limbs" not in cfg
    assert not cfg.get("joint_names") and not cfg.get("joint_reviewed")
    assert not {"right_arm", "right_plate"} & _links(pkg)
