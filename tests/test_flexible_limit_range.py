"""A limit mate inside a flexible sub-assembly counts its range from the pose
in the robot (#504).

The extract reads a LimitAngle / LimitDistance mate in the sub-assembly's own
document, so its ``lower``/``upper`` count from the angle or distance in that
document.  A flexible instance poses the parts differently, and URDF position
0 is the pose in the robot: the build subtracts the turn (or shift) of the
mate's sides between the two poses from both stops.  An instance posed as its
document keeps the extracted range.

The fixture is the issue's sample: a servo sub-assembly (case + horn, the horn
held by a LimitAngle of -90..+90 degrees from the case) on a base, the horn at
0 degrees in ``servo.SLDASM`` and at +30 degrees in the robot.  Its meshes are
empty files; the joint limits do not depend on them.
"""
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from sw2robot.exporter.export import build

GRAPH = (Path(__file__).resolve().parent / "fixtures"
         / "flexible_servo_limit.graph.json")
SUB = "servo.SLDASM"
HORN = "servo-1/horn-1"
JOINT = "servo_1__case_1__servo_1__horn_1"


def _turned_z(degrees, z=0.03):
    """Row-major 4x4 pose turned ``degrees`` about +Z at height ``z``.

    Parameters
    ----------
    degrees : float
        Turn about +Z.
    z : float
        Height of the origin, metres.

    Returns
    -------
    list of float
        The 16 matrix entries, as ``graph.json`` stores a world pose.
    """
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return [c, -s, 0.0, 0.0, s, c, 0.0, 0.0, 0.0, 0.0, 1.0, z,
            0.0, 0.0, 0.0, 1.0]


def _lifted(z):
    """Row-major 4x4 pose translated to height ``z``.

    Parameters
    ----------
    z : float
        Height of the origin, metres.

    Returns
    -------
    list of float
        The 16 matrix entries.
    """
    return _turned_z(0.0, z)


def _touch_meshes(pkg, node):
    """Create an empty file for every ``mesh_file`` in the graph ``node``.

    Parameters
    ----------
    pkg : pathlib.Path
        Package directory.
    node : dict or list
        Part of the graph to walk.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "mesh_file" and isinstance(value, str) and value:
                path = pkg.joinpath(*re.split(r"[\\/]", value))
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            else:
                _touch_meshes(pkg, value)
    elif isinstance(node, list):
        for value in node:
            _touch_meshes(pkg, value)


def _sample():
    """The issue's graph, as a dict to edit.

    Returns
    -------
    dict
        The parsed ``graph.json``.
    """
    return json.loads(GRAPH.read_text(encoding="utf-8"))


def _horn_doc(graph):
    """The horn's component record in the servo sub-assembly document.

    Parameters
    ----------
    graph : dict
        The graph.

    Returns
    -------
    dict
        The component record.
    """
    return next(c for c in graph["subassemblies"][SUB]["components"]
                if c["name"] == "horn-1")


def _limit(graph):
    """The servo's limit mate record.

    Parameters
    ----------
    graph : dict
        The graph.

    Returns
    -------
    dict
        The limit joint record.
    """
    return graph["subassemblies"][SUB]["limit_joints"][0]


def _build(tmp_path, graph):
    """Build ``graph`` and return the horn joint and the console output.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Scratch directory.
    graph : dict
        The graph to build.

    Returns
    -------
    joint : xml.etree.ElementTree.Element
        The case -> horn joint of the URDF.
    report : list of dict
        The build report's notes.
    """
    pkg = tmp_path / "flexservo"
    pkg.mkdir()
    (pkg / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    _touch_meshes(pkg, graph)
    build(str(pkg), check_geometry=False)
    urdf = pkg / "urdf" / "flexservo.urdf"
    joint = next(j for j in ET.parse(urdf).getroot().iter("joint")
                 if j.get("name") == JOINT)
    report = json.loads(
        (pkg / "urdf" / "flexservo.build_report.json").read_text(
            encoding="utf-8"))
    return joint, report


def _range(joint):
    """``(lower, upper)`` of a URDF joint.

    Parameters
    ----------
    joint : xml.etree.ElementTree.Element
        The joint.

    Returns
    -------
    tuple of float
        Its limits.
    """
    limit = joint.find("limit")
    return float(limit.get("lower")), float(limit.get("upper"))


def _axis(joint):
    """The URDF joint axis.

    Parameters
    ----------
    joint : xml.etree.ElementTree.Element
        The joint.

    Returns
    -------
    numpy.ndarray
        Its ``axis xyz``.
    """
    return np.array([float(v) for v in joint.find("axis").get("xyz").split()])


def _notes(report):
    """The messages of a build report.

    Parameters
    ----------
    report : dict or list
        The parsed ``build_report.json``.

    Returns
    -------
    list of str
        The note messages.
    """
    notes = report["notes"] if isinstance(report, dict) else report
    return [n["message"] for n in notes]


def test_horn_posed_30_degrees_in_the_robot_turns_minus_120_to_plus_60(
        tmp_path):
    """The issue's sample: stops at +-90 degrees from the case, horn at 0 in
    the sub-assembly document and +30 in the robot.

    The horn may turn 120 degrees back and 60 forward from its pose in the
    robot, about +Z.
    """
    joint, _ = _build(tmp_path, _sample())

    assert _axis(joint) == pytest.approx([0.0, 0.0, 1.0])
    assert _range(joint) == pytest.approx(
        (np.radians(-120.0), np.radians(60.0)), abs=1e-4)


def test_horn_posed_as_its_document_keeps_the_extracted_range(tmp_path):
    """The issue's control: the horn also at 30 degrees in ``servo.SLDASM``,
    so the extract already counted the stops from there.  Nothing is shifted
    again, and the range is the same -120..+60 degrees.
    """
    graph = _sample()
    _horn_doc(graph)["world"] = _turned_z(30.0)
    _limit(graph)["lower"] = np.radians(-120.0)
    _limit(graph)["upper"] = np.radians(60.0)

    joint, _ = _build(tmp_path, graph)

    assert _range(joint) == pytest.approx(
        (np.radians(-120.0), np.radians(60.0)), abs=1e-4)


def test_rigid_instance_keeps_the_extracted_range(tmp_path):
    """A servo posed in the robot as in its document is not flexible: the
    extracted -90..+90 degrees stays as it is.
    """
    graph = _sample()
    graph["deep_worlds"][HORN] = _turned_z(0.0)

    joint, _ = _build(tmp_path, graph)

    assert _range(joint) == pytest.approx(
        (np.radians(-90.0), np.radians(90.0)), abs=1e-4)


def test_limit_mate_read_from_the_case_side_gives_the_same_range(tmp_path):
    """The mate's reference side is the case, turning about -Z: the same
    hinge read the other way round.  The URDF joint still moves the horn
    about +Z through -120..+60 degrees.
    """
    graph = _sample()
    limit = _limit(graph)
    limit["a"], limit["b"] = limit["b"], limit["a"]
    limit["a_owner"], limit["b_owner"] = limit["b_owner"], limit["a_owner"]
    limit["axis_dir"] = [0.0, 0.0, -1.0]

    joint, _ = _build(tmp_path, graph)

    assert _axis(joint) == pytest.approx([0.0, 0.0, 1.0])
    assert _range(joint) == pytest.approx(
        (np.radians(-120.0), np.radians(60.0)), abs=1e-4)


def test_slide_posed_20_mm_further_in_the_robot_travels_minus_50_to_plus_50(
        tmp_path):
    """The issue's LimitDistance case: stops at 10 and 110 mm, the slider at
    40 mm in the sub-assembly document and 60 mm in the robot.  It may travel
    50 mm either way from its pose in the robot, not 30 back and 70 forward.
    """
    graph = _sample()
    limit = _limit(graph)
    limit["type"] = "prismatic"
    limit["lower"], limit["upper"] = -0.030, 0.070
    _horn_doc(graph)["world"] = _lifted(0.04)
    graph["deep_worlds"][HORN] = _lifted(0.06)

    joint, _ = _build(tmp_path, graph)

    assert joint.get("type") == "prismatic"
    assert _axis(joint) == pytest.approx([0.0, 0.0, 1.0])
    assert _range(joint) == pytest.approx((-0.050, 0.050), abs=1e-6)


def test_pose_beyond_the_stops_is_reported_not_clamped(tmp_path):
    """A horn posed at +120 degrees in the robot lies past the +90 stop.  The
    range is kept as measured (-210..-30 degrees, which excludes the pose)
    and the build report names the limit mate.
    """
    graph = _sample()
    graph["deep_worlds"][HORN] = _turned_z(120.0)

    joint, report = _build(tmp_path, graph)

    assert _range(joint) == pytest.approx(
        (np.radians(-210.0), np.radians(-30.0)), abs=1e-4)
    assert any("outside the mate's stops" in m for m in _notes(report))


def test_horn_posed_past_half_a_turn_is_read_inside_the_stops(tmp_path):
    """A wide limit (0..300 degrees) with the horn posed at 200 degrees in the
    robot: the turn is read as +200, inside the stops, not as -160.
    """
    graph = _sample()
    _limit(graph)["lower"], _limit(graph)["upper"] = 0.0, np.radians(300.0)
    graph["deep_worlds"][HORN] = _turned_z(200.0)

    joint, report = _build(tmp_path, graph)

    assert _range(joint) == pytest.approx(
        (np.radians(-200.0), np.radians(100.0)), abs=1e-4)
    assert not any("outside the mate's stops" in m for m in _notes(report))


def test_fixture_is_the_issue_sample():
    """Guard: the vendored graph poses the horn +30 degrees in the robot and
    0 in its document, with +-90 degree stops."""
    graph = _sample()
    assert np.array(graph["deep_worlds"][HORN]) == pytest.approx(
        _turned_z(30.0))
    assert np.array(_horn_doc(graph)["world"]) == pytest.approx(
        _turned_z(0.0))
    assert (_limit(graph)["lower"], _limit(graph)["upper"]) == pytest.approx(
        (-np.pi / 2, np.pi / 2))
