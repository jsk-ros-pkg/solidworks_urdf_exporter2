"""A part no joints.yaml row names is fixed to the part the CAD hangs it on.

Parts added to the CAD after joints.yaml was written were all fixed to the
base, silently: a plate pinned to an arm stayed on the base when the arm
was given a row, and the editor answered "not found in joints.yaml" to a
type edit of such a joint.  Now the part hangs on its parent in the tree
the build makes without a config, the build says which parts no row names
(and the motion the CAD gives them), and an edit of such a joint adds its
row.
"""
import contextlib
import io
import re
import xml.etree.ElementTree as ET

import numpy as np

from sw2robot.exporter.state import ComponentState, GraphState, MateEdge, MateGeo

LID_PIN = [-0.1, 0.0, 0.0]
ARM_PIN = [0.1, 0.0, 0.0]
PLATE_PIN = [0.2, 0.0, 0.0]
CONFIG = ("base: base\njoints:\n"
          "  - parent: base\n    child: lid\n    type: revolute\n")


def _comp(name, xyz=(0, 0, 0), fixed=False):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(name=name, link_name=name, fixed=fixed,
                          world=[float(x) for x in w.flatten()])


def _hinge(a, b, pin):
    return MateEdge(a=a, b=b, types=["CONCENTRIC", "COINCIDENT"], mates=[
        MateGeo(type="CONCENTRIC", etypes=[4, 4], points=[pin, pin],
                dirs=[[0, 0, 1], [0, 0, 1]], radii=[0.004, 0.004]),
        MateGeo(type="COINCIDENT", etypes=[3, 3], points=[pin, pin],
                dirs=[[0, 0, 1], [0, 0, 1]], radii=[None, None])])


def _package(tmp_path):
    """base, a lid its row names, and an arm pinned to the base carrying a
    plate pinned to the arm -- the two parts added after the config."""
    graph = GraphState(
        robot_name="rig", source_assembly="rig.sldasm",
        components=[_comp("base", fixed=True), _comp("lid", LID_PIN),
                    _comp("arm", ARM_PIN), _comp("plate", PLATE_PIN)],
        edges=[_hinge("base", "lid", LID_PIN), _hinge("base", "arm", ARM_PIN),
               _hinge("arm", "plate", PLATE_PIN)],
        ground=["base"])
    pkg = tmp_path / "rig"
    pkg.mkdir()
    graph.save(str(pkg / "graph.json"))
    (pkg / "rig.joints.yaml").write_text(CONFIG, encoding="utf-8",
                                         newline="\n")
    return pkg


def _build(pkg):
    from sw2robot.exporter.export import build

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        urdf = build(str(pkg), config_path=str(pkg / "rig.joints.yaml"),
                     check_geometry=False)
    return urdf, out.getvalue()


def _tree(urdf):
    text = open(urdf, encoding="utf-8").read()
    key = dict(re.findall(r'<link name="([^"]*)">\s*'
                          r'<!-- sw2robot key="([^"]*)"', text))
    robot = ET.fromstring(text)
    return {key.get(c, c): (key.get(p, p), j.get("name"), j.get("type"))
            for j in robot.findall("joint")
            for c, p in [(j.find("child").get("link"),
                          j.find("parent").get("link"))]}


def test_unlisted_part_hangs_on_its_cad_parent_and_is_reported(tmp_path):
    pkg = _package(tmp_path)
    urdf, log = _build(pkg)
    tree = _tree(urdf)
    assert tree["lid"][0] == "base" and tree["lid"][2] == "revolute"
    assert tree["arm"][0] == "base" and tree["arm"][2] == "fixed"
    # the plate is carried by the arm, not fixed to the base
    assert tree["plate"][0] == "arm" and tree["plate"][2] == "fixed"
    # one summary line, then the motion the CAD gives each one
    assert "2 part(s) no joints.yaml row names" in log, log
    assert "revolute joint base->arm" in log, log
    assert "revolute joint arm->plate" in log, log
    assert "add a row (parent: arm, child: plate, type: revolute)" in log


def test_a_config_naming_every_part_builds_as_before(tmp_path):
    pkg = _package(tmp_path)
    (pkg / "rig.joints.yaml").write_text(
        CONFIG + "  - parent: base\n    child: arm\n    type: fixed\n"
        "  - parent: base\n    child: plate\n    type: fixed\n",
        encoding="utf-8", newline="\n")
    urdf, log = _build(pkg)
    tree = _tree(urdf)
    assert tree["plate"][0] == "base"
    assert "no joints.yaml row names" not in log


def test_editor_type_edit_adds_the_row_and_undo_removes_it(tmp_path):
    from test_config_invariants import _ok, _serve

    pkg = _package(tmp_path)
    urdf, _ = _build(pkg)
    yml = pkg / "rig.joints.yaml"
    before = yml.read_bytes()
    name = _tree(urdf)["plate"][1]
    with _serve(pkg) as base:
        reply = _ok(base, "/api/set_types", {"changes": [
            {"child": "plate", "type": "revolute", "name": name}]})
        assert reply["missed"] == [] and len(reply["applied"]) == 1, reply
        text = yml.read_text(encoding="utf-8")
        assert "child: plate" in text and "parent: arm" in text, text
        assert "axis_dir" not in text      # the axis is the CAD's
        tree = _tree(urdf)
        assert tree["plate"][0] == "arm" and tree["plate"][2] == "revolute"
        assert tree["plate"][1] == name     # the joint keeps its name
        # a rebuild from the file keeps it
        assert _tree(_build(pkg)[0])["plate"][2] == "revolute"
        _ok(base, "/api/undo", {})
        assert yml.read_bytes() == before
        assert _tree(urdf)["plate"][2] == "fixed"


def test_editor_range_edit_after_the_type_edit_uses_the_added_row(tmp_path):
    """Every row edit finds its row in one place (_row_by_child): once a
    type edit added the row, a range edit writes into it, no second row."""
    from test_config_invariants import _ok, _serve

    pkg = _package(tmp_path)
    urdf, _ = _build(pkg)
    yml = pkg / "rig.joints.yaml"
    with _serve(pkg) as base:
        _ok(base, "/api/set_types", {"changes": [
            {"child": "arm", "type": "revolute",
             "name": _tree(urdf)["arm"][1]}]})
        _ok(base, "/api/set_limits", {"limits": [
            {"child": "arm", "lower": -0.4, "upper": 0.4}]})
        text = yml.read_text(encoding="utf-8")
        assert text.count("child: arm") == 1 and "lower: -0.4" in text, text
        # the plate rides the arm now that the arm turns
        assert _tree(urdf)["plate"][0] == "arm"
