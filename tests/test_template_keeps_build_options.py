"""A joints.yaml written by a build without --config gives that robot again.

The build writes its joint template when it was given no config; whatever
it was told that shapes the robot (``exclude``, ``world_link``, ...) goes
into the file, or a rebuild from it -- the editor's, ``build --config`` --
puts the excluded parts back.  Every command-line option of ``build`` and
``export`` is either written there or named as not part of the robot
(export.CLI_OPTIONS).
"""
import contextlib
import io
import json
import xml.etree.ElementTree as ET

import pytest
import yaml
from test_editor_name_invariants_generated import ROBOT, rig

from sw2robot.exporter import build as build_cli
from sw2robot.exporter import export, jointcfg


def _package(tmp_path):
    pkg = tmp_path / ROBOT
    (pkg / "meshes").mkdir(parents=True)
    (pkg / "graph.json").write_text(json.dumps(rig(pinned=True)),
                                    encoding="utf-8")
    for stem in ("base", "arm", "leg", "plate", "palm", "finger", "shelf",
                 "lid", "pin"):
        (pkg / "meshes" / f"{stem}.stl").touch()
    return pkg


def _build(pkg, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        urdf = export.build(str(pkg), check_geometry=False, **kw)
    root = ET.parse(urdf).getroot()
    return {lk.get("name") for lk in root.findall("link")}


def test_a_rebuild_from_the_template_keeps_the_exclusion(tmp_path):
    pkg = _package(tmp_path)
    links = _build(pkg, exclude=["plate-1"])
    assert "plate_1" not in links
    yml = pkg / f"{ROBOT}.joints.yaml"
    assert yaml.safe_load(yml.read_text(encoding="utf-8"))["exclude"] \
        == ["plate-1"]
    assert _build(pkg, config_path=str(yml)) == links


def test_a_build_without_options_writes_no_setting(tmp_path):
    pkg = _package(tmp_path)
    _build(pkg)
    cfg = yaml.safe_load(
        (pkg / f"{ROBOT}.joints.yaml").read_text(encoding="utf-8"))
    assert not set(jointcfg.TEMPLATE_SETTINGS) & set(cfg)


def test_an_existing_joint_config_is_not_rewritten(tmp_path):
    pkg = _package(tmp_path)
    _build(pkg)
    yml = pkg / f"{ROBOT}.joints.yaml"
    before = yml.read_bytes()
    _build(pkg, config_path=str(yml), exclude=["plate-1"])
    assert yml.read_bytes() == before


@pytest.mark.parametrize("parser", [build_cli.parser, export.parser])
def test_every_option_is_written_or_said_not_to_shape_the_robot(parser):
    dests = {a.dest for a in parser()._actions}
    missing = dests - set(export.CLI_OPTIONS)
    assert not missing, f"options neither written nor listed: {missing}"


def test_each_written_option_has_a_template_key():
    keys = {key for how, key in export.CLI_OPTIONS.values()
            if how == "template"}
    # base: written as the base the build chose
    assert keys == set(jointcfg.TEMPLATE_SETTINGS) - {"density"} | {"base"}
    assert {how for how, _ in export.CLI_OPTIONS.values()} \
        == {"template", "not robot"}
