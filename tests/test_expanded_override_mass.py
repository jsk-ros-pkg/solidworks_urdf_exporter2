"""An expanded sub-assembly keeps its SolidWorks "Override Mass Properties".

A bought servo is a sub-assembly whose parts carry no real material, so its
catalogue weight is typed into Override Mass Properties on the sub-assembly
and the extract records it as the instance's ``sw_mass`` with
``sw_mass_overridden``.  The default build expands such a servo, because its
horn turns, and replaces it with its parts.  The parts are then scaled by one
factor so they still sum to the override (mass and inertia together, the
centre of mass unchanged), and the build report says so.  An instance kept
whole already carries the override, and a ``masses:`` entry in the joint
config still wins over the scaled value.

The fixture is the checked-in ``sts3215_quadruped.graph.json``; the override
is written into a copy the way the extract records it, and empty files stand
in for the meshes (issue #503).
"""
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from sw2robot.exporter.export import build

ROOT = Path(__file__).resolve().parent.parent
STS_GRAPH = ROOT / "tests" / "fixtures" / "sts3215_quadruped.graph.json"
URDF = Path("urdf") / "sts3215_quadruped.urdf"
REPORT = Path("urdf") / "sts3215_quadruped.build_report.json"
SERVO = "STS3215.SLDASM"
OVERRIDE = 0.055
CASE_MASS = 0.0347973125
HORN_MASS = 0.000860559085


def _touch_meshes(pkg, node):
    """Create an empty file for every ``mesh_file`` in a graph node.

    Parameters
    ----------
    pkg : pathlib.Path
        The package directory.
    node : dict or list
        A part of the loaded graph.json.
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


def _records(graph):
    """Return every component record of a graph, nested ones included.

    Parameters
    ----------
    graph : dict
        The loaded graph.json.

    Returns
    -------
    list of dict
        The top-level components, then those of each sub-assembly.
    """
    return graph["components"] + [
        c for s in graph["subassemblies"].values() for c in s["components"]]


def _package(tmp_path, overrides=(), config=None, edit=None):
    """Write the fixture as a package, with masses overridden as SolidWorks does.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Where to make the package.
    overrides : iterable of (str, float)
        ``(part_path suffix, kg)``: every record whose ``part_path`` ends with
        the suffix gets that ``sw_mass`` with ``sw_mass_overridden``.
    config : str, optional
        A joint config to build with.
    edit : callable, optional
        Called with the loaded graph before it is written.

    Returns
    -------
    pathlib.Path
        The package directory, built.
    """
    pkg = tmp_path / "sts"
    pkg.mkdir(parents=True)
    graph = json.loads(STS_GRAPH.read_text(encoding="utf-8"))
    _touch_meshes(pkg, graph)
    for suffix, kg in overrides:
        for c in _records(graph):
            if (c["part_path"] or "").endswith(suffix):
                c["sw_mass"], c["sw_mass_overridden"] = kg, True
    if edit is not None:
        edit(graph)
    (pkg / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    config_path = None
    if config is not None:
        config_path = pkg / "sts.joints.yaml"
        config_path.write_text(config, encoding="utf-8")
    build(str(pkg), config_path=str(config_path) if config_path else None,
          check_geometry=False)
    return pkg


def _masses(pkg):
    """Return ``{link name: mass}`` of the built URDF.

    Parameters
    ----------
    pkg : pathlib.Path
        A built package.

    Returns
    -------
    dict
        Link name to its ``<mass>`` (kg), for links with an inertial.
    """
    root = ET.parse(pkg / URDF).getroot()
    return {link.get("name"): float(link.find("inertial/mass").get("value"))
            for link in root.findall("link")
            if link.find("inertial/mass") is not None}


def _ixx(pkg, name):
    """Return the ``ixx`` of one link of the built URDF.

    Parameters
    ----------
    pkg : pathlib.Path
        A built package.
    name : str
        The link.

    Returns
    -------
    float
        Its ``<inertia ixx>`` (kg m^2).
    """
    root = ET.parse(pkg / URDF).getroot()
    link = next(x for x in root.findall("link") if x.get("name") == name)
    return float(link.find("inertial/inertia").get("ixx"))


def _servos(masses):
    """Group the servo parts' masses by servo.

    Parameters
    ----------
    masses : dict
        Link name to mass, from :func:`_masses`.

    Returns
    -------
    dict
        Servo link prefix to ``{"case": kg, "horn": kg}``.
    """
    servos = {}
    for name, kg in masses.items():
        m = re.match(r"(.*)__STS3215_(case|horn)_1$", name)
        if m:
            servos.setdefault(m.group(1), {})[m.group(2)] = kg
    return servos


def _mass_notes(pkg):
    """Return the build report's notes about overridden masses.

    Parameters
    ----------
    pkg : pathlib.Path
        A built package.

    Returns
    -------
    list of dict
        The notes whose message names Override Mass Properties.
    """
    notes = json.loads((pkg / REPORT).read_text(encoding="utf-8"))
    if isinstance(notes, dict):
        notes = notes["notes"]
    return [n for n in notes if "Override Mass Properties" in n["message"]]


def test_an_expanded_servo_keeps_its_overridden_mass(tmp_path):
    """Each expanded servo's case and horn sum to the 55 g override.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's temporary directory.
    """
    plain = _package(tmp_path / "plain")
    pkg = _package(tmp_path / "override", overrides=[(SERVO, OVERRIDE)])

    servos = _servos(_masses(pkg))
    assert len(servos) == 8
    factor = OVERRIDE / (CASE_MASS + HORN_MASS)
    for servo, parts in servos.items():
        assert parts["case"] + parts["horn"] == pytest.approx(
            OVERRIDE, rel=1e-5), servo
        assert parts["case"] == pytest.approx(CASE_MASS * factor, rel=1e-5)
        case = f"{servo}__STS3215_case_1"
        assert _ixx(pkg, case) == pytest.approx(
            _ixx(plain, case) * factor, rel=1e-4)
    notes = _mass_notes(pkg)
    assert len(notes) == 8
    assert all(n["kind"] == "corrected" for n in notes)
    assert all("STS3215" in n["message"] and "0.055 kg" in n["message"]
               and "scaled" in n["message"] for n in notes)


def test_the_fixture_without_an_override_builds_its_parts_own_masses(
        tmp_path):
    """Without an override the parts keep their SolidWorks masses, no note.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's temporary directory.
    """
    pkg = _package(tmp_path)

    servos = _servos(_masses(pkg))
    assert len(servos) == 8
    for parts in servos.values():
        assert parts["case"] == pytest.approx(CASE_MASS, rel=1e-5)
        assert parts["horn"] == pytest.approx(HORN_MASS, rel=1e-5)
    assert _mass_notes(pkg) == []


def test_a_servo_kept_whole_carries_its_override_unchanged(tmp_path):
    """A servo that is not expanded is one link of exactly the override.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's temporary directory.
    """
    pkg = _package(tmp_path, overrides=[(SERVO, OVERRIDE)],
                   config="no_expand: [STS3215]\n")

    masses = _masses(pkg)
    whole = {n: kg for n, kg in masses.items() if n.endswith("STS3215_1")}
    assert whole
    assert all(kg == pytest.approx(OVERRIDE, rel=1e-5)
               for kg in whole.values())
    assert _servos(masses) == {}
    assert _mass_notes(pkg) == []


def test_a_joint_config_mass_wins_over_the_scaled_mass(tmp_path):
    """A ``masses:`` entry replaces its part's scaled mass; the rest scale.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's temporary directory.
    """
    case = "body_servo_1__STS3215_1__STS3215_case_1"
    pkg = _package(tmp_path, overrides=[(SERVO, OVERRIDE)],
                   config=f"masses:\n  {case}: 0.04\n")

    servo = _servos(_masses(pkg))["body_servo_1__STS3215_1"]
    assert servo["case"] == pytest.approx(0.04, rel=1e-5)
    assert servo["horn"] == pytest.approx(
        HORN_MASS * OVERRIDE / (CASE_MASS + HORN_MASS), rel=1e-5)


def test_an_outer_override_wins_over_one_nested_inside_it(tmp_path):
    """The outer override is the total; a nested one keeps its share of it.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's temporary directory.
    """
    outer = 0.5
    inner = _package(tmp_path / "inner", overrides=[(SERVO, OVERRIDE)])
    pkg = _package(tmp_path / "both", overrides=[(SERVO, OVERRIDE),
                                                 ("body_servo.SLDASM", outer)])

    # the outer sub-assembly's parts, as built with only the servo override
    graph = json.loads(STS_GRAPH.read_text(encoding="utf-8"))
    body_parts = sum(
        OVERRIDE if c["part_path"].endswith(SERVO) else c["sw_mass"]
        for c in graph["subassemblies"][r"C:\cad\body_servo.SLDASM"][
            "components"])
    masses = _masses(pkg)
    assert sum(masses.values()) == pytest.approx(
        sum(_masses(inner).values()) - body_parts + outer, rel=1e-5)
    servos = _servos({n: kg for n, kg in masses.items()
                      if n.startswith("body_servo_1")})
    assert len(servos) == 4
    totals = {round(p["case"] + p["horn"], 9) for p in servos.values()}
    assert len(totals) == 1
    assert totals.pop() == pytest.approx(OVERRIDE * outer / body_parts,
                                         rel=1e-5)
    subjects = [n["message"] for n in _mass_notes(pkg)
                if "'body_servo-1" in n["message"]]
    assert len(subjects) == 1 and "0.5 kg" in subjects[0]


def test_a_massless_part_stays_massless_while_the_others_carry_the_override(
        tmp_path):
    """A part with zero mass takes no share; the case carries all 55 g.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's temporary directory.
    """
    def zero_horn(graph):
        for c in _records(graph):
            if (c["part_path"] or "").endswith("STS3215_horn.SLDPRT"):
                c["sw_mass"] = 0.0

    pkg = _package(tmp_path, overrides=[(SERVO, OVERRIDE)], edit=zero_horn)

    for parts in _servos(_masses(pkg)).values():
        assert parts["case"] == pytest.approx(OVERRIDE, rel=1e-5)
