"""A part keyed to a shaft rides the shaft when its sub-assembly is expanded
(issue #542).

The fixture is the issue's drive, a ``graph.json`` written with
``GraphState`` (no SolidWorks extract): ``Housing-1`` and ``PulleyUnit-1``,
which holds ``Shaft-1`` and ``Pulley-1``.  The pulley's bore is concentric
with the shaft and its keyway face is parallel to the shaft's key face, so
it can turn only with the shaft.  The unit turns on the housing by its
shaft.  The joint config is the one a build that keeps the unit whole
writes: one row, ``Housing_1 -> PulleyUnit_1``.
"""
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

DRIVE = Path(__file__).resolve().parent / "fixtures" / "issue542_drive"

ROWS = {"base": "Housing_1", "joints": [
    {"parent": "Housing_1", "child": "PulleyUnit_1", "type": "revolute",
     "lower": -3.14159, "upper": 3.14159}]}


def _build(tmp_path, extra, variant=None, graph=None):
    pytest.importorskip("skrobot")
    from sw2robot.exporter.export import build

    pkg = tmp_path / "drive"
    shutil.copytree(DRIVE, pkg)
    if graph is not None:
        (pkg / "graph.json").write_text(json.dumps(graph))
    path = pkg / "drive.joints.yaml"
    path.write_text(yaml.safe_dump({**ROWS, **extra}, sort_keys=False))
    build(str(pkg), config_path=str(path), check_geometry=False,
          variant=variant)
    name = "drive" if variant is None else f"drive_{variant}"
    root = ET.parse(pkg / "urdf" / f"{name}.urdf").getroot()
    return {j.find("child").get("link"): (j.get("type"),
                                          j.find("parent").get("link"))
            for j in root.findall("joint")}


@pytest.mark.parametrize("extra, variant", [
    ({"expand": ["PulleyUnit"]}, None),
    ({"variants": {"parts": {"default": "expand"}}}, "parts"),
])
def test_keyed_pulley_rides_its_shaft(tmp_path, extra, variant):
    joints = _build(tmp_path, extra, variant)
    assert joints["PulleyUnit_1__Shaft_1"] == ("revolute", "base_link")
    assert joints["PulleyUnit_1__Pulley_1"] == ("fixed",
                                                "PulleyUnit_1__Shaft_1")


def test_a_pulley_free_on_the_shaft_is_its_bearing(tmp_path):
    """Without the key the pulley only turns on the shaft, on the hinge
    axis: that is the hinge's bearing, not a bond, so it stays on the base
    side, as before."""
    graph = json.loads((DRIVE / "graph.json").read_text())
    for sub in graph["subassemblies"].values():
        for e in sub["edges"]:
            e["mates"] = [m for m in e["mates"] if m["type"] != "PARALLEL"]
            e["types"] = [m["type"] for m in e["mates"]]
    joints = _build(tmp_path, {"expand": ["PulleyUnit"]}, graph=graph)
    assert joints["PulleyUnit_1__Shaft_1"] == ("revolute", "base_link")
    assert joints["PulleyUnit_1__Pulley_1"] == ("fixed", "base_link")
