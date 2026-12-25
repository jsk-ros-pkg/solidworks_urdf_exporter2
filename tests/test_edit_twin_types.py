"""Changing the type of one same-part twin in the editor leaves the other
twin's type alone.

``base`` holds two instances of one part, ``plate-1`` and ``plate-2``, and
the rows make both revolute; ``plate-1`` has no axis from its mates (it is
held by a plane only).  Setting ``plate-2`` to planar used to turn
``plate-1`` from revolute to fixed, and the save answered as applied.
Whether the CAD gave ``plate-2`` an axis is a fact of its mates, so no type
of ``plate-2`` may change what ``plate-1`` is built as.
"""

import contextlib
import io
import json
import xml.etree.ElementTree as ET

import pytest
from test_config_invariants import _post, _serve
from test_edit_owns_cad_frames import _hinge, _mate, _part

from sw2robot.exporter.joint_types import URDF_JOINT_TYPES
from sw2robot.exporter.state import SCHEMA_VERSION

ROBOT = "rig"
PLATE_1, PLATE_2 = (0.1, 0.0, 0.0), (0.2, 0.0, 0.0)
ROWS = """base: base_1
joints:
  - {parent: base_1, child: plate_1, type: revolute}
  - {parent: base_1, child: plate_2, type: revolute}
"""


def _plane(a, b, point):
    return {"a": a, "b": b, "types": ["COINCIDENT"],
            "mates": [_mate("COINCIDENT", 3, point, (a, b))],
            "force_fixed": False}


def _package(tmp_path, cad_axis, fastener):
    from sw2robot.exporter.export import build

    pkg = tmp_path / ROBOT
    (pkg / "meshes").mkdir(parents=True)
    plates = [_part("plate-1", PLATE_1), _part("plate-2", PLATE_2)]
    held = _hinge if cad_axis else _plane
    graph = {"schema_version": SCHEMA_VERSION, "robot_name": ROBOT,
             "source_assembly": f"{ROBOT}.SLDASM",
             "components": [_part("base-1", fixed=True), *plates],
             "edges": [_plane("base-1", "plate-1", PLATE_1),
                       held("base-1", "plate-2", PLATE_2)],
             "ground": ["base-1"], "subassemblies": {}, "deep_worlds": {},
             "hidden": [], "limit_joints": [], "joints": [],
             "coordinate_systems": [], "reference_axes": []}
    (pkg / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    for stem in ("base", "plate"):
        (pkg / "meshes" / f"{stem}.stl").touch()
    yml = pkg / f"{ROBOT}.joints.yaml"
    # the build tags fasteners by name; the config's list names this one
    yml.write_text(ROWS + ("fastener: [plate]\n" if fastener else ""),
                   encoding="utf-8", newline="\n")
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), config_path=str(yml), check_geometry=False)
    return pkg


def _types(pkg):
    root = ET.parse(pkg / "urdf" / f"{ROBOT}.urdf").getroot()
    return {j.find("child").get("link"): j.get("type")
            for j in root.iter("joint")}


def _retype_plate_2(pkg, expect_plate_1):
    with _serve(pkg) as base:
        for t in (*URDF_JOINT_TYPES, "revolute"):
            code, reply = _post(base, "/api/set_types", {"changes": [
                {"child": "plate_2", "type": t,
                 "name": "base_1__plate_2"}]})
            assert code == 200 and reply.get("applied"), (t, reply)
            types = _types(pkg)
            assert types["plate_2"] == t, (t, types)
            assert types["plate_1"] == expect_plate_1, (t, types)


@pytest.mark.parametrize("fastener", [False, True])
def test_planar_twin_leaves_the_other_revolute(tmp_path, fastener):
    # neither twin has an axis from its mates: each gets the +Z default
    pkg = _package(tmp_path, cad_axis=False, fastener=fastener)
    assert _types(pkg) == {"plate_1": "revolute", "plate_2": "revolute"}
    _retype_plate_2(pkg, "revolute")


@pytest.mark.parametrize("fastener,plate_1", [
    # a fastener takes no axis from its twin: the CAD axis on plate-2 makes
    # plate-1 an ambiguous copy, left fixed whatever plate-2's type
    (True, "fixed"),
    # any other part takes its twin's CAD axis, whatever plate-2's type
    (False, "revolute")])
def test_retyping_a_twin_with_a_cad_axis_keeps_the_other(tmp_path, fastener,
                                                         plate_1):
    pkg = _package(tmp_path, cad_axis=True, fastener=fastener)
    assert _types(pkg) == {"plate_1": plate_1, "plate_2": "revolute"}
    _retype_plate_2(pkg, plate_1)
