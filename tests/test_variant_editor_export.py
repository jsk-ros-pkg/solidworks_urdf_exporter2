"""Exporting a build variant from the editor, and opening the editor (or the
headless editor CLI) on a variant."""
import io
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import pytest
import yaml
from test_expand import _post_json, _server, make_coordinate_frame_graph

from sw2robot.editor import cli, webserver

VARIANTS = {"servo": {"links": {"servo_1": {
    "origin": {"coordinate_system": "top_servo_frame"},
    "joint": {"type": "revolute", "lower": -1, "upper": 1,
              "axis_reference": "fl_hip"}}}},
    "broken": {"links": {"servo_1": {"joint": {"type": "continuous"}}}}}
CONFIG = yaml.safe_dump({"base": "plate-1", "variants": VARIANTS})


def _zip(base, query):
    with urllib.request.urlopen(f"{base}/api/export/zip?{query}") as r:
        return zipfile.ZipFile(io.BytesIO(r.read()))


def _error(url):
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(url)
    return caught.value.code, json.loads(caught.value.read())


def test_export_a_variant_ros2_package(tmp_path):
    with _server(tmp_path, make_coordinate_frame_graph(), CONFIG) as (base, _):
        normal = _zip(base, "ros=2&ack=1")
        assert "t_description/urdf/t_description.urdf" in normal.namelist()
        z = _zip(base, "ros=2&ack=1&variant=servo")
        names = z.namelist()
        assert "t_servo_description/launch/gz_sim.launch.py" in names
        robot = ET.fromstring(z.read(
            "t_servo_description/urdf/t_servo_description.urdf"))
        joint = next(j for j in robot.findall("joint")
                     if j.find("child").get("link") == "servo_1")
        assert joint.get("type") == "revolute"
        # the normal export is the same with or without a variant around
        assert _zip(base, "ros=2&ack=1").namelist() == normal.namelist()


def test_variant_export_and_preview_keep_the_world_root(tmp_path):
    """`world_link: true` roots the variant at `world`, as `build --variant`
    does, in the exported package and in the preview the editor loads."""
    config = yaml.safe_dump({"base": "plate-1", "world_link": True,
                             "variants": VARIANTS})
    with _server(tmp_path, make_coordinate_frame_graph(), config) as (base,
                                                                      _):
        z = _zip(base, "ros=2&ack=1&variant=servo")
        robot = ET.fromstring(z.read(
            "t_servo_description/urdf/t_servo_description.urdf"))
        children = {j.find("child").get("link") for j in robot.findall("joint")}
        roots = [ln.get("name") for ln in robot.findall("link")
                 if ln.get("name") not in children]
        assert roots == ["world"]
    # the URDF that **preview robot** loads
    pkg = tmp_path / "pkg"
    preview = webserver._variant_preview(
        make_coordinate_frame_graph(), config, "servo", pkg_dir=str(pkg),
        urdf_rel="urdf/t.urdf")
    robot = ET.fromstring(preview["urdf"])
    assert robot.find("link").get("name") == "world"
    assert any(j.find("parent").get("link") == "world"
               for j in robot.findall("joint"))


def test_unresolvable_variant_export_lists_the_issues(tmp_path):
    with _server(tmp_path, make_coordinate_frame_graph(), CONFIG) as (base, _):
        for path in ("/api/export/zip", "/api/export/zip/start"):
            code, payload = _error(
                f"{base}{path}?ros=1&ack=1&variant=broken")
            assert code == 400
            assert "cannot be exported" in payload["error"]
            assert [i["code"] for i in payload["validation"]["issues"]] == [
                "missing_axis"]
        # no job was started
        assert webserver._prog_snapshot()["job"] != "export" or \
            not webserver._prog_snapshot()["running"]


def test_export_offers_and_accepts_only_defined_variants(tmp_path):
    """With no variant defined, the panel's working name (``collapsed``) is
    no export choice, and exporting it, or any other name, is refused."""
    with _server(tmp_path, make_coordinate_frame_graph(),
                 "base: plate-1\n") as (base, _):
        with urllib.request.urlopen(base + "/api/subassemblies") as r:
            payload = json.loads(r.read())
        assert payload["variants"] == ["collapsed"]
        assert payload["defined_variants"] == []
        for name in ("collapsed", "zzz"):
            for path in ("/api/export/zip", "/api/export/zip/start"):
                code, err = _error(
                    f"{base}{path}?ros=2&ack=1&variant={name}")
                assert code == 400
                assert f"no variant {name!r}" in err["error"]
    with _server(tmp_path / "defined", make_coordinate_frame_graph(),
                 CONFIG) as (base, _):
        with urllib.request.urlopen(base + "/api/subassemblies") as r:
            assert sorted(json.loads(r.read())["defined_variants"]) == [
                "broken", "servo"]


def test_export_mujoco_variant(tmp_path):
    with _server(tmp_path, make_coordinate_frame_graph(), CONFIG) as (base, _):
        z = _zip(base, "target=mujoco&ack=1&variant=servo")
        assert any(n.startswith("t_servo_mjcf/") for n in z.namelist())


def test_variant_named_without_ascii_is_refused(tmp_path):
    """Its packages would be ``t_description`` / ``t_mjcf``, the normal
    robot's (#377): the panel refuses it as a new variant, and a joints.yaml
    that defines it cannot export it."""
    ja = urllib.parse.quote("モジュール")
    with _server(tmp_path, make_coordinate_frame_graph(),
                 "base: plate-1\n") as (base, yml):
        code, err = _error(f"{base}/api/subassemblies?variant={ja}")
        assert code == 400 and "no ASCII letter or digit" in err["error"]
        code, err = _post_json(base, "/api/set_subassembly_mode", {
            "name": "servo-1", "mode": "expand", "variant": "モジュール"})
        assert code == 400 and "no ASCII letter or digit" in err["error"]
        assert yml.read_text(encoding="utf-8") == "base: plate-1\n"
    cfg = yaml.safe_dump({"base": "plate-1",
                          "variants": {"モジュール": VARIANTS["servo"]}},
                         allow_unicode=True)
    with _server(tmp_path / "ja", make_coordinate_frame_graph(),
                 cfg) as (base, _):
        for query in ("ros=2&ack=1", "target=mujoco&ack=1"):
            code, err = _error(
                f"{base}/api/export/zip?{query}&variant={ja}")
            assert code == 400 and "no ASCII letter or digit" in err["error"]


def test_editor_opens_with_a_variant(tmp_path):
    with _server(tmp_path, make_coordinate_frame_graph(), CONFIG) as (base,
                                                                       yml):
        webserver._require_variant(str(yml.parent), "urdf/t.urdf", "servo")
        with pytest.raises(ValueError, match=r"no variant 'nope'.*broken"):
            webserver._require_variant(str(yml.parent), "urdf/t.urdf", "nope")
        webserver._Handler.default_variant = "broken"
        try:
            with urllib.request.urlopen(base + "/api/info") as r:
                assert json.loads(r.read())["variant"] == "broken"
            with urllib.request.urlopen(base + "/api/collapse_preview") as r:
                assert json.loads(r.read())["variant"] == "broken"
        finally:
            webserver._Handler.default_variant = None


def test_serve_rejects_an_unknown_variant_before_serving(tmp_path,
                                                         monkeypatch):
    with _server(tmp_path, make_coordinate_frame_graph(), CONFIG) as (_b,
                                                                       yml):
        with pytest.raises(ValueError, match="no variant 'nope'"):
            webserver.serve(str(yml.parent), variant="nope",
                            open_browser=False)
        monkeypatch.setattr(sys, "argv", [
            "sw2robot-web", str(yml.parent), "--variant", "nope"])
        with pytest.raises(SystemExit, match="no variant 'nope'"):
            webserver.main()


@pytest.fixture
def pkg(tmp_path):
    pkg = tmp_path / "t"
    pkg.mkdir()
    make_coordinate_frame_graph().save(str(pkg / "graph.json"))
    (pkg / "t.joints.yaml").write_text(CONFIG)
    return pkg


def test_headless_cli_variant(pkg, tmp_path):
    state = cli.main([str(pkg), "--config", str(pkg / "t.joints.yaml"),
                      "--variant", "servo",
                      "--export-mujoco", str(tmp_path / "mj")])
    assert state.robot_name == "t_servo"
    assert {j["name"]: j["type"] for j in state.joints}[
        "plate_1__servo_1__case_1"] == "revolute"
    assert (tmp_path / "mj" / "t_servo_mjcf").is_dir()


@pytest.mark.parametrize("argv, message", [
    (["--variant", "nope"], "no variant 'nope'"),
    (["--variant", "broken"], "cannot be built"),
])
def test_headless_cli_variant_errors(pkg, argv, message):
    with pytest.raises(SystemExit, match=message):
        cli.main([str(pkg), "--config", str(pkg / "t.joints.yaml"), *argv])


def test_headless_cli_variant_needs_a_config(pkg, capsys):
    with pytest.raises(SystemExit):
        cli.main([str(pkg), "--variant", "servo"])
    assert "--variant needs --config" in capsys.readouterr().err


def test_variant_export_gives_a_rotated_sensor_its_frame(tmp_path):
    cfg = yaml.safe_load(CONFIG)
    cfg["gazebo_sensors"] = [{"name": "horn_imu", "type": "imu",
                              "link": "servo_1__horn_1",
                              "pose": [0, 0, 0, 0, 0, 0.7]}]
    with _server(tmp_path, make_coordinate_frame_graph(),
                 yaml.safe_dump(cfg)) as (base, _):
        z = _zip(base, "ros=2&ack=1&variant=servo")
        robot = ET.fromstring(z.read(
            "t_servo_description/urdf/t_servo_description.urdf"))
        joint = next(j for j in robot.findall("joint")
                     if j.find("child").get("link") == "horn_imu_frame")
        assert joint.find("parent").get("link") == "servo_1"
        xacro = z.read("t_servo_description/urdf/"
                       "t_servo_description.ros2_control.xacro").decode()
        assert '<gazebo reference="${prefix}horn_imu_frame">' in xacro
        assert "<gz_frame_id>${prefix}horn_imu_frame</gz_frame_id>" in xacro
        # the preview robot shows the same frame
        with urllib.request.urlopen(
                base + "/api/collapsed_preview_urdf?variant=servo") as r:
            preview = json.loads(r.read())
        with urllib.request.urlopen(base + preview["urdf"]) as r:
            shown = ET.fromstring(r.read())
        assert "horn_imu_frame" in {l.get("name") for l in
                                    shown.findall("link")}


def test_variant_named_with_an_ampersand_previews(tmp_path):
    """The sub-assemblies panel and the preview render the variant's URDF;
    an ``&`` in its name is escaped there, not a failed request (#415)."""
    cfg = yaml.safe_dump({"base": "plate-1",
                          "variants": {"servo & limbs": VARIANTS["servo"]}})
    query = urllib.parse.quote("servo & limbs")
    with _server(tmp_path, make_coordinate_frame_graph(), cfg) as (base, _):
        with urllib.request.urlopen(
                f"{base}/api/subassemblies?variant={query}") as r:
            assert json.loads(r.read())["variant"] == "servo & limbs"
        with urllib.request.urlopen(
                f"{base}/api/collapsed_preview_urdf?variant={query}") as r:
            preview = json.loads(r.read())
        with urllib.request.urlopen(base + preview["urdf"]) as r:
            assert ET.fromstring(r.read()).get("name") == "t_servo & limbs"
        # a name its URDF file could not carry on Windows is refused
        code, err = _error(f"{base}/api/subassemblies?variant="
                           + urllib.parse.quote("servo <limbs>"))
        assert code == 400 and "cannot hold '<', '>'" in err["error"]


class _Started(Exception):
    """Stops ``serve`` once the package is resolved (nothing is bound)."""


def test_editor_opens_a_variant_when_only_the_variant_was_built(
        pkg, monkeypatch):
    """Issue #375: with only ``urdf/t_servo.urdf`` built, the editor is still
    the robot of graph.json and reads ``t.joints.yaml``, not a joint config
    named after the variant's URDF."""
    from sw2robot.exporter.export import build

    build(str(pkg), config_path=str(pkg / "t.joints.yaml"),
          check_geometry=False, variant="servo")
    assert sorted(p.name for p in (pkg / "urdf").glob("*.urdf")) == ["t_servo.urdf"]
    assert webserver._resolve_package(str(pkg)) == (str(pkg), "urdf/t.urdf")
    monkeypatch.setattr(webserver, "_reap_orphaned_sw",
                        lambda: (_ for _ in ()).throw(_Started()))
    with pytest.raises(_Started):
        webserver.serve(str(pkg), variant="servo", open_browser=False)
    # the robot itself was built for the editor to show; the variant is kept
    assert sorted(p.name for p in (pkg / "urdf").glob("*.urdf")) == [
        "t.urdf", "t_servo.urdf"]
    # with both built, the robot is still the one opened
    assert webserver._resolve_package(str(pkg)) == (str(pkg), "urdf/t.urdf")
    assert not webserver._build_missing_base_urdf(str(pkg), "urdf/t.urdf")
