"""What a joints.yaml entry names, and why it does not apply.

``sw2urdf_config: off``: the rows an add-in build wrote name the add-in's
links (the bundled add-in example ``3_DOF_ARM``); they bind to the same
parts as when the add-in configuration is followed.

``expand:`` of a sub-assembly inside one ``no_expand:`` keeps whole: it is
skipped naming the sub-assembly that keeps it whole, not a configuration,
variant or ``exclude:`` (the base, arm and hand of
``test_exclude_inside_whole``).
"""
import contextlib
import io
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from lf_files import write_lf
from test_exclude_inside_whole import _package

from sw2robot.exporter.export import build
from sw2robot.exporter.linkref import LEFT_OUT_WHY
from sw2robot.exporter.model import build_model

ARM = Path(__file__).resolve().parent / "fixtures" / "ros_examples" / (
    "3_DOF_ARM")


def _build(pkg, yml=None):
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), config_path=str(yml) if yml else None,
              check_geometry=False)
    (urdf,) = (pkg / "urdf").glob("*.urdf")
    root = ET.parse(urdf).getroot()
    mesh = {ln.get("name"): ln.find("visual/geometry/mesh").get("filename")
            for ln in root.findall("link")
            if ln.find("visual/geometry/mesh") is not None}
    return {j.get("name"): (j.get("type"),
                            mesh.get(j.find("parent").get("link")),
                            mesh.get(j.find("child").get("link")))
            for j in root.findall("joint") if j.get("type") != "fixed"}


def test_sw2urdf_off_binds_the_rows_the_addin_build_wrote(tmp_path):
    pkg = tmp_path / "arm"
    shutil.copytree(ARM, pkg)
    _build(pkg)
    (yml,) = pkg.glob("*.joints.yaml")
    written = yml.read_text(encoding="utf-8")
    assert "parent: base_link" in written
    joints = {}
    for mode in ("require", "off"):
        write_lf(yml, f"sw2urdf_config: {mode}\n" + written)
        joints[mode] = _build(pkg, yml)
    # the rows bind the same parts, with the type they set
    assert joints["off"] == joints["require"]
    assert {t for t, _, _ in joints["off"].values()} == {"continuous"}
    assert yml.read_text(encoding="utf-8") == "sw2urdf_config: off\n" + written


@pytest.mark.parametrize("keep, entry", [("arm-1", "arm-1/hand-1"),
                                         ("arm", "hand")])
def test_expand_inside_a_kept_whole_sub_assembly_names_it(tmp_path, keep,
                                                          entry):
    graph, meshes = _package(tmp_path)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        model = build_model(graph, config={"no_expand": [keep],
                                           "expand": [entry]},
                            meshes_dir=meshes)
    assert "arm-1" in {c.name for c in model.components}
    (line,) = [ln for ln in out.getvalue().splitlines()
               if f"expand: '{entry}'" in ln]
    assert "inside 'arm-1'" in line
    assert LEFT_OUT_WHY not in line
