"""A joints.yaml row naming a sub-assembly a first build kept whole still binds
its joint once a later build expands that sub-assembly (issue #333)."""
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "jefy"
FEET = ["leg_left_krs_1__foot_left_krs_1", "leg_left_krs_2__foot_left_krs_1",
        "leg_right_krs_1__foot_right_krs_1",
        "leg_right_krs_2__foot_right_krs_1"]
HORN = "small_diameter_hornB_1"


@pytest.fixture(scope="module")
def first_build(tmp_path_factory):
    """jefy built like a fresh extract: the joints.yaml the build writes."""
    pytest.importorskip("skrobot")
    from sw2robot.exporter.export import build

    pkg = tmp_path_factory.mktemp("first") / "jefy"
    shutil.copytree(EXAMPLE, pkg, ignore=shutil.ignore_patterns(
        "cad", "urdf", "jefy.joints.yaml"))
    build(str(pkg), check_geometry=False)
    cfg = yaml.safe_load((pkg / "jefy.joints.yaml").read_text())
    rows = {j["child"]: j for j in cfg["joints"]}
    # the precondition of the bug: each foot is one link, on a revolute row
    assert all(rows[f]["type"] == "revolute" for f in FEET)
    return pkg, cfg


def _revolute_children(urdf):
    root = ET.parse(urdf).getroot()
    return sorted(j.find("child").get("link") for j in root.findall("joint")
                  if j.get("type") == "revolute")


def _rebuild(first_build, tmp_path, extra, variant=None):
    from sw2robot.exporter.export import build

    src, cfg = first_build
    pkg = tmp_path / "jefy"
    shutil.copytree(src, pkg)
    path = pkg / "jefy.joints.yaml"
    path.write_text(yaml.safe_dump({**cfg, **extra}, sort_keys=False))
    build(str(pkg), config_path=str(path), check_geometry=False,
          variant=variant)
    return pkg


def test_expand_binds_the_foot_row_to_its_horn(first_build, tmp_path, capsys):
    pkg = _rebuild(first_build, tmp_path, {"expand": ["foot"]})
    out = capsys.readouterr().out
    assert "has no axis" not in out
    moving = _revolute_children(pkg / "urdf" / "jefy.urdf")
    assert len(moving) == 8
    for foot in FEET:
        assert f"{foot}__{HORN}" in moving


def test_variant_keeps_the_foot_joints(first_build, tmp_path, capsys):
    pkg = _rebuild(first_build, tmp_path,
                   {"variants": {"legs": {"default": "auto"}}},
                   variant="legs")
    out = capsys.readouterr().out
    assert "has no axis" not in out
    normal = _revolute_children(pkg / "urdf" / "jefy.urdf")
    assert len(normal) == 8
    assert len(_revolute_children(pkg / "urdf" / "jefy_legs.urdf")) == 8


def test_unmated_expanded_row_stops_the_build():
    """No part of the expanded sub-assembly mates with the other end: the
    build stops naming the row, instead of binding the first-listed part."""
    import numpy as np

    from sw2robot.exporter.jointcfg import ConfigError
    from sw2robot.exporter.model import Component, resolve_directed

    def comp(name):
        return Component(name=name, link_name=name.replace("/", "__")
                         .replace("-", "_"), part_path=None,
                         is_subassembly=False, world=np.eye(4), fixed=False,
                         dof=6)

    comps = [comp("arm-1"), comp("foot-1/screw-1"), comp("foot-1/horn-1")]
    row = {"parent": "arm_1", "child": "foot_1", "type": "revolute"}
    with pytest.raises(ConfigError,
                       match="none of its 2 parts has a mate with an axis"):
        resolve_directed(comps, [row], adjacency={})
