"""An edit that asks for what the robot already has is not refused.

The entry of every edit (``editor/server/commit.py``) refuses an edit whose
rebuilt robot does not have what it asked.  A check that looks only for "it
changed" refuses the edit that asks for the value already there: a density
equal to the one the link weighs with, a name reset whose default is the
present name, a re-root to the present root.  Each route answers the same
request a second time as it answered the first, or with its own error for
something that is gone (a rename of a name it no longer has).

The package is the ``rig`` assembly of
:mod:`test_editor_name_invariants_generated`, its ``plate`` given a real
mesh and a material so its weight follows a density.
"""
import json
import xml.etree.ElementTree as ET

import pytest
import test_editor_name_invariants_generated as rigmod
from test_config_invariants import _post, _serve

DENSITY = 2700.0     # the plate's material
SW_MASS = 0.1


def _cube_stl(size=0.05):
    """A closed cube as ASCII STL text."""
    s = size / 2
    v = [(x, y, z) for x in (-s, s) for y in (-s, s) for z in (-s, s)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6),
             (0, 2, 6, 4), (1, 5, 7, 3)]
    out = ["solid cube"]
    for a, b, c, d in quads:
        for tri in ((a, b, c), (a, c, d)):
            out.append("facet normal 0 0 0\nouter loop")
            out += [f"vertex {v[i][0]} {v[i][1]} {v[i][2]}" for i in tri]
            out.append("endloop\nendfacet")
    out.append("endsolid cube")
    return "\n".join(out) + "\n"


@pytest.fixture
def pkg(tmp_path):
    pkg = rigmod._package(tmp_path, {})
    graph = json.loads((pkg / "graph.json").read_text(encoding="utf-8"))
    for c in graph["components"]:
        if c["name"] == "plate-1":
            c.update(material="Aluminium", density=DENSITY, sw_mass=SW_MASS)
    (pkg / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    (pkg / "meshes" / "plate.stl").write_text(_cube_stl(), encoding="utf-8")
    rigmod._build(pkg)
    return pkg


def _mass(pkg, link):
    root = ET.parse(pkg / "urdf" / f"{pkg.name}.urdf").getroot()
    (el,) = [lk for lk in root.findall("link") if lk.get("name") == link]
    return float(el.find("inertial/mass").get("value"))


def test_a_density_the_link_weighs_with_already_is_kept(pkg):
    yml = pkg / f"{pkg.name}.joints.yaml"
    with _serve(pkg) as base:
        for _ in range(2):
            code, reply = _post(base, "/api/set_material",
                                {"link": "plate_1", "density": DENSITY})
            assert code == 200, reply
        assert "densities" in yml.read_text(encoding="utf-8")
        assert _mass(pkg, "plate_1") == pytest.approx(SW_MASS, rel=1e-4)
        # another density weighs in proportion
        code, reply = _post(base, "/api/set_material",
                            {"link": "plate_1", "density": 2 * DENSITY})
        assert code == 200, reply
        assert _mass(pkg, "plate_1") == pytest.approx(2 * SW_MASS, rel=1e-4)


# (path, body, the second answer may be this error code: the first request
# took away what it names)
REQUESTS = {
    "limits": ("/api/set_limits", {"limits": [
        {"child": "arm_1", "lower": -0.3, "upper": 0.8}]}, None),
    "physics": ("/api/set_physics", {"physics": [
        {"child": "arm_1", "effort": 7.5, "velocity": 2.5}]}, None),
    "type": ("/api/set_types", {"changes": [
        {"child": "leg_1", "type": "fixed", "name": "base_1__leg_1"}]}, None),
    "mimic": ("/api/set_mimic", {"changes": [
        {"child": "leg_1", "master": "base_1__arm_1", "multiplier": 0.5,
         "offset": 0.1}]}, None),
    "root_pose": ("/api/set_root_pose", {"absolute": {
        "rpy": [0, 0, 0.5], "xyz": [0, 0, 0.1]}}, None),
    "base_present": ("/api/set_base", {"link": "base_link"}, None),
    "base_other": ("/api/set_base", {"link": "arm_1"}, None),
    "exclude": ("/api/set_exclude", {"name": "rack-1"}, None),
    "density": ("/api/set_material", {"link": "plate_1",
                                      "density": DENSITY}, None),
    "mass": ("/api/set_masses", {"link": "plate_1", "mass": 0.3}, None),
    "inertial": ("/api/set_link_inertial", {"link": "plate_1",
                                            "inertial": {"mass": 0.3}}, None),
    "mass_reviewed": ("/api/set_mass_reviewed", {"link": "arm_1"}, None),
    "joint_reviewed": ("/api/set_joint_reviewed", {"link": "arm_1"}, None),
    "mass_only": ("/api/set_mass_only", {"link": "plate_1"}, None),
    "frame_only": ("/api/set_frame_only", {"link": "plate_1"}, None),
    "color": ("/api/set_color", {"link": "arm_1", "color": "#ff0000"}, None),
    "rename": ("/api/rename", {"kind": "link", "old": "arm_1",
                               "new": "upper_arm"}, 400),
    "reset_name": ("/api/rename", {"kind": "link", "old": "arm_1",
                                   "new": ""}, None),
    "add_port": ("/api/add_port", {"link": "arm_1", "xyz": [0, 0, 0.01]},
                 None),
    "remove_port": ("/api/remove_port", {"name": "dummy_link"}, 400),
}

# what the package holds before a request that undoes something
SETUP = {
    "remove_port": [("/api/add_port", {"link": "arm_1",
                                       "xyz": [0, 0, 0.01]})],
    # a rename entry that names the link as the build does anyway
    "reset_name": "link_names: {arm_1: arm_1}\n",
}


@pytest.mark.parametrize("case", sorted(REQUESTS))
def test_the_same_request_twice_is_not_refused(pkg, case):
    path, body, gone = REQUESTS[case]
    setup = SETUP.get(case, [])
    if isinstance(setup, str):
        yml = pkg / f"{pkg.name}.joints.yaml"
        yml.write_text(yml.read_text(encoding="utf-8") + setup,
                       encoding="utf-8")
        rigmod._build(pkg)
        setup = []
    with _serve(pkg) as base:
        for p, b in setup:
            code, reply = _post(base, p, b)
            assert code == 200, (p, reply)
        code, reply = _post(base, path, body)
        assert code == 200, reply
        code, reply = _post(base, path, body)
        assert code == 200 or code == gone, reply
