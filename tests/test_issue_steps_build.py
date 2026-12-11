"""Past build issues, reproduced by their own steps.

Each test runs the reproduction steps of one closed issue through the entry
point its report used (``build``, ``build(..., variant=...)``, or the
dropped-geometry check) and checks the symptom it reported.  The test names
carry the issue number so an audit can find them.
"""
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml

from sw2robot.exporter.export import build

ROOT = Path(__file__).resolve().parent.parent
JEFY = ROOT / "examples" / "jefy"
STS_GRAPH = ROOT / "tests" / "fixtures" / "sts3215_quadruped.graph.json"


def _revolute(path):
    """Return ``{name: (parent, child)}`` of the revolute joints of a URDF.

    Parameters
    ----------
    path : pathlib.Path
        URDF file.

    Returns
    -------
    dict
        Joint name to ``(parent link, child link)``.
    """
    root = ET.parse(path).getroot()
    return {j.get("name"): (j.find("parent").get("link"),
                            j.find("child").get("link"))
            for j in root.findall("joint") if j.get("type") == "revolute"}


def _link(path, name):
    """Return the ``<link>`` element called ``name`` in a URDF.

    Parameters
    ----------
    path : pathlib.Path
        URDF file.
    name : str
        Link name.

    Returns
    -------
    xml.etree.ElementTree.Element
        The link.
    """
    root = ET.parse(path).getroot()
    return next(x for x in root.findall("link") if x.get("name") == name)


def _principal_moments(link):
    """Return the sorted principal moments of a link's ``<inertia>``.

    They do not depend on the link frame's orientation, so two builds that
    place the same link's frame differently still compare equal.

    Parameters
    ----------
    link : xml.etree.ElementTree.Element
        A ``<link>`` with an ``<inertial>``.

    Returns
    -------
    numpy.ndarray
        The three eigenvalues of the inertia tensor, ascending (kg m^2).
    """
    i = {k: float(v) for k, v in link.find("inertial/inertia").attrib.items()}
    tensor = np.array([[i["ixx"], i["ixy"], i["ixz"]],
                       [i["ixy"], i["iyy"], i["iyz"]],
                       [i["ixz"], i["iyz"], i["izz"]]])
    return np.sort(np.linalg.eigvalsh(tensor))


# ---------------------------------------------------------------------- #413
def _servo_chain_graph():
    """Three servo modules chained horn-first, as in #413's ``make_graph.py``.

    ``servo`` is a case (fixed) and a horn on a hinge; ``module`` is a
    bracket (fixed) bolted to a servo's case; the arm is a base and three
    modules, each module's horn bolted to the part before it (the base, then
    the previous module's bracket), so each servo body moves with its own
    module.  Every part weighs 0.05 kg.

    Returns
    -------
    sw2robot.exporter.state.GraphState
        The assembly graph, as an extract of a well-mated assembly stores it.
    """
    from sw2robot.exporter.state import (
        ComponentState,
        GraphState,
        MateEdge,
        MateGeo,
        SubGraph,
    )

    plane, cyl = 3, 4
    servo_path, module_path = "C:/cad/servo.SLDASM", "C:/cad/module.SLDASM"

    def pose(xyz=(0, 0, 0), rot=None):
        t = np.eye(4)
        if rot is not None:
            t[:3, :3] = rot
        t[:3, 3] = xyz
        return t

    def rotx(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def comp(name, t, sub=None, fixed=False):
        return ComponentState(
            name=name, link_name=name.replace("-", "_"),
            part_path=sub or f"C:/cad/{name.split('-')[0]}.SLDPRT",
            is_subassembly=sub is not None,
            world=[float(x) for x in np.asarray(t, float).flatten()],
            fixed=fixed, sw_mass=0.05, sw_com=[0, 0, 0],
            sw_inertia=[1e-5, 0, 0, 1e-5, 0, 1e-5])

    def mate(kind, etype, p, d, owners, r=None):
        p = [float(x) for x in p]
        d = [float(x) for x in d]
        return MateGeo(type=kind, etypes=[etype, etype], points=[p, p],
                       dirs=[d, d], radii=[r, r], owners=list(owners))

    def edge(a, b, mates):
        # SolidWorks lists each mate once per component
        mates = list(mates) + list(mates)
        ax = next(((m.points[0], m.dirs[0]) for m in mates
                   if m.type == "CONCENTRIC"), None)
        return MateEdge(a=a, b=b, types=[m.type for m in mates],
                        axis_point=ax[0] if ax else None,
                        axis_dir=ax[1] if ax else None, mates=mates)

    def at(t, p):
        return (np.asarray(t, float) @ np.append(np.asarray(p, float),
                                                 1.0))[:3]

    def z_of(t):
        return np.asarray(t, float)[:3, :3] @ np.array([0.0, 0.0, 1.0])

    def bolt_mount(t, owners):
        # two bolts along local Z, 20 mm apart, plus face contact
        d = z_of(t)
        return [mate("CONCENTRIC", cyl, at(t, (0, 0.01, 0)), d, owners,
                     0.0015),
                mate("CONCENTRIC", cyl, at(t, (0, -0.01, 0)), d, owners,
                     0.0015),
                mate("COINCIDENT", plane, at(t, (0, 0, 0)), d, owners)]

    def hinge(t, owners):
        # revolute about local Z through the origin, face contact at z
        d = z_of(t)
        return [mate("CONCENTRIC", cyl, at(t, (0, 0, 0)), d, owners, 0.004),
                mate("COINCIDENT", plane, at(t, (0, 0, 0.02)), d, owners)]

    servo_pose = pose((0, 0, 0.03))           # the servo case in the module
    servo = SubGraph(
        components=[comp("case-1", pose(), fixed=True),
                    comp("horn-1", pose((0, 0, 0.02)))],
        edges=[edge("case-1", "horn-1", hinge(pose(), ["case-1", "horn-1"]))],
        ground=["case-1"])
    module = SubGraph(
        components=[comp("bracket-1", pose(), fixed=True),
                    comp("servo-1", servo_pose, sub=servo_path)],
        edges=[edge("bracket-1", "servo-1",
                    bolt_mount(servo_pose, ["bracket-1", "servo-1/case-1"]))],
        ground=["bracket-1"])
    horn_in_module = servo_pose @ pose((0, 0, 0.02))
    comps = [comp("base-1", pose(), fixed=True)]
    edges = []
    horn_at = pose((0, 0, 0.01))      # where mod-1's horn is bolted to the base
    prev, prev_owner = "base-1", "base-1"
    for i in range(3):
        name = f"mod-{i + 1}"
        t = horn_at @ np.linalg.inv(horn_in_module)
        comps.append(comp(name, t, sub=module_path))
        edges.append(edge(prev, name, bolt_mount(
            horn_at, [prev_owner, f"{name}/servo-1/horn-1"])))
        # the next module's horn is bolted to this module's bracket
        horn_at = t @ pose((0, 0.04, 0), rotx(np.pi / 2))
        prev, prev_owner = name, f"{name}/bracket-1"
    return GraphState(robot_name="arm", source_assembly="arm.SLDASM",
                      components=comps, edges=edges, ground=["base-1"],
                      subassemblies={servo_path: servo, module_path: module})


def _masses(path):
    """Return ``{link: mass}`` of a URDF.

    Parameters
    ----------
    path : pathlib.Path
        URDF file.

    Returns
    -------
    dict
        Link name to its ``<inertial>`` mass (kg).
    """
    root = ET.parse(path).getroot()
    return {x.get("name"): float(x.find("inertial/mass").get("value"))
            for x in root.findall("link")
            if x.find("inertial/mass") is not None}


SERVO_JOINTS = [f"mod_{k}__servo_1__horn_1__mod_{k}__servo_1__case_1"
                for k in (1, 2, 3)]


@pytest.mark.parametrize("pin", [False, True], ids=["detected", "pinned"])
def test_issue_413_horn_first_modules_keep_every_servo_joint(tmp_path, pin):
    """Each module turns on its own servo, holding its own case and
    bracket; its horn stays with the part it is bolted to.  Pinning the last
    module's own servo as its joint (step 4) gives the same robot."""
    pkg = tmp_path / "servo_chain"
    pkg.mkdir()
    _servo_chain_graph().save(str(pkg / "graph.json"))
    variant = {"default": "no_expand"}
    if pin:
        variant["links"] = {"mod_3": {"joint": {"source": SERVO_JOINTS[2]}}}
    config = pkg / "arm.joints.yaml"
    config.write_text(yaml.safe_dump({"base": "base-1",
                                      "variants": {"modules": variant}}))

    build(str(pkg), config_path=str(config), check_geometry=False)
    normal = _revolute(pkg / "urdf" / "arm.urdf")
    assert sorted(normal) == SERVO_JOINTS
    build(str(pkg), config_path=str(config), check_geometry=False,
          variant="modules")
    modules = _revolute(pkg / "urdf" / "arm_modules.urdf")
    assert modules == {
        SERVO_JOINTS[0]: ("base_link", "mod_1"),
        SERVO_JOINTS[1]: ("mod_1", "mod_2"),
        SERVO_JOINTS[2]: ("mod_2", "mod_3")}
    # every part weighs 0.05 kg: a module link is its own case and bracket,
    # plus the next module's horn bolted to that bracket; the base holds
    # the first horn
    assert _masses(pkg / "urdf" / "arm_modules.urdf") == pytest.approx({
        "base_link": 0.10, "mod_1": 0.15, "mod_2": 0.15, "mod_3": 0.10})
    # and each module link moves as its servo case does in the normal robot
    from skrobot.assembly.module_assembly import RobotAssembly

    n_root = ET.parse(pkg / "urdf" / "arm.urdf").getroot()
    v_root = ET.parse(pkg / "urdf" / "arm_modules.urdf").getroot()
    q = dict(zip(SERVO_JOINTS, (0.4, -0.7, 1.1)))
    tn0 = RobotAssembly._link_transforms(n_root, {})
    tv0 = RobotAssembly._link_transforms(v_root, {})
    tn = RobotAssembly._link_transforms(n_root, q)
    tv = RobotAssembly._link_transforms(v_root, q)
    for k in (1, 2, 3):
        case = f"mod_{k}__servo_1__case_1"
        np.testing.assert_allclose(
            tv[f"mod_{k}"] @ np.linalg.inv(tv0[f"mod_{k}"]),
            tn[case] @ np.linalg.inv(tn0[case]), atol=1e-9)


# ---------------------------------------------------------------------- #506
@pytest.mark.parametrize("emptied", [("servo", "module"), ("module",)],
                         ids=["every-ground", "module-ground"])
def test_issue_506_modules_held_by_a_fixed_bracket_keep_every_servo_joint(
        tmp_path, capsys, emptied):
    """A module whose bracket is Fixed in SolidWorks, not mated to the
    sub-assembly's planes, turns on its own servo as one listed in
    ``ground`` does.

    The extract records SolidWorks' Fixed as ``fixed: true`` and leaves
    ``ground`` empty.  The variant read only ``ground``, so it fixed
    ``mod_1`` to the base and dropped the third servo joint while the
    normal build kept all three.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's temporary directory.
    capsys : pytest.CaptureFixture
        Captures the build's ``info:`` lines.
    emptied : tuple of str
        The sub-assemblies (by file stem) whose ``ground`` is emptied; their
        first part keeps ``fixed: true``.
    """
    pkg = tmp_path / "servo_chain"
    pkg.mkdir()
    graph = _servo_chain_graph()
    for path, sub in graph.subassemblies.items():
        if Path(path).stem in emptied:
            sub.ground = []
            assert any(c.fixed for c in sub.components)
    graph.save(str(pkg / "graph.json"))
    config = pkg / "arm.joints.yaml"
    config.write_text(yaml.safe_dump({
        "base": "base-1",
        "variants": {"modules": {"default": "no_expand"}}}))

    build(str(pkg), config_path=str(config), check_geometry=False)
    assert sorted(_revolute(pkg / "urdf" / "arm.urdf")) == SERVO_JOINTS
    capsys.readouterr()
    build(str(pkg), config_path=str(config), check_geometry=False,
          variant="modules")
    out = capsys.readouterr().out

    assert _revolute(pkg / "urdf" / "arm_modules.urdf") == {
        SERVO_JOINTS[0]: ("base_link", "mod_1"),
        SERVO_JOINTS[1]: ("mod_1", "mod_2"),
        SERVO_JOINTS[2]: ("mod_2", "mod_3")}
    assert _masses(pkg / "urdf" / "arm_modules.urdf") == pytest.approx({
        "base_link": 0.10, "mod_1": 0.15, "mod_2": 0.15, "mod_3": 0.10})
    for k in (1, 2, 3):
        assert f"mod_{k} is mounted by mod_{k}__servo_1__horn_1" in out


@pytest.mark.parametrize("graph_path", [STS_GRAPH, JEFY / "graph.json"],
                         ids=["sts3215_quadruped", "jefy"])
def test_issue_506_variant_holds_each_module_by_the_parts_the_build_anchors(
        graph_path):
    """On the real extracts, where most sub-assemblies record their held
    part only as Fixed, the variant takes the same parts as each module's
    fixed parts as the normal build takes as its anchors.

    Parameters
    ----------
    graph_path : pathlib.Path
        A checked-in extract.
    """
    from sw2robot.exporter.state import GraphState
    from sw2robot.exporter.variant import _ground_links, expanded_model

    graph = GraphState.load(str(graph_path))
    model = expanded_model(graph, {"variants": {"v": {"default": "no_expand"}}})
    modules = [c.name for c in graph.components if c.is_subassembly]
    assert any(not graph.subassemblies[c.part_path].ground
               for c in graph.components if c.is_subassembly)
    for name in modules:
        anchors = {c.link_name for c in model.components
                   if c.sub_anchor and c.name.startswith(name + "/")
                   and "/" not in c.name[len(name) + 1:]}
        assert anchors, name
        assert _ground_links(model, graph, name) == anchors, name


# ---------------------------------------------------------------------- #400
def _touch_meshes(pkg, node):
    """Create an empty file for every ``mesh_file`` in the graph ``node``, so
    a graph-only fixture builds a package whose mesh references resolve."""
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


def test_issue_400_folded_leg_has_the_kept_legs_inertia(tmp_path, capsys):
    pkg = tmp_path / "sts"
    pkg.mkdir()
    shutil.copy(STS_GRAPH, pkg / "graph.json")
    _touch_meshes(pkg, json.loads(STS_GRAPH.read_text(encoding="utf-8")))
    config = pkg / "sts.joints.yaml"
    config.write_text(
        "no_expand: [leg_left-1]\n"
        "variants:\n"
        "  folded:\n"
        "    default: expand\n"
        "    subassemblies: {leg_left-1: no_expand}\n")

    build(str(pkg), config_path=str(config), check_geometry=False)
    build(str(pkg), config_path=str(config), check_geometry=False,
          variant="folded")
    out = capsys.readouterr().out

    # the issue's warning: "principal moments violate the triangle inequality"
    assert "triangle inequality" not in out
    assert "physically invalid inertial" not in out
    kept = _link(pkg / "urdf" / "sts3215_quadruped.urdf", "leg_left_1")
    folded = _link(pkg / "urdf" / "sts3215_quadruped_folded.urdf",
                   "leg_left_1")
    assert float(kept.find("inertial/mass").get("value")) == pytest.approx(
        float(folded.find("inertial/mass").get("value")), rel=1e-5)
    # the kept leg takes the sub-assembly's SolidWorks tensor, the folded one
    # sums its parts': with one sign convention for products they agree
    assert _principal_moments(kept) == pytest.approx(
        _principal_moments(folded), rel=1e-3)


# ------------------------------------------------------------ jefy, #447 #349
DENSITIES = {"body_servo_krs_1__body_krs_1": 1020.0, "lid_krs_2": 1000.0}
DENSITY_LINKS = {"body_servo_krs_1__body_krs_1": "base_link",
                 "lid_krs_2": "lid_krs_2"}


@pytest.fixture(scope="module")
def jefy_densities(tmp_path_factory):
    """Build a copy of the jefy example with #447's ``densities:`` appended.

    The densities change only inertials, so #349's dropped-geometry check
    runs on the same build's visuals.

    Returns
    -------
    pathlib.Path
        The built package directory.
    """
    pytest.importorskip("skrobot")
    pkg = tmp_path_factory.mktemp("jefy") / "jefy"
    shutil.copytree(JEFY, pkg, ignore=shutil.ignore_patterns("cad"))
    config = pkg / "jefy.joints.yaml"
    with open(config, "a", encoding="utf-8") as f:
        f.write("\ndensities:\n")
        for key, rho in DENSITIES.items():
            f.write(f"  {key}: {rho:g}\n")
    build(str(pkg), config_path=str(config), check_geometry=False)
    return pkg


@pytest.mark.parametrize("key", sorted(DENSITIES))
def test_issue_447_density_mass_is_the_modelled_volume(jefy_densities, key):
    import trimesh

    urdf = jefy_densities / "urdf" / "jefy.urdf"
    link = _link(urdf, DENSITY_LINKS[key])
    # the provenance comment names where the inertial came from; ElementTree
    # drops comments, so read it from the text
    comment = re.search(
        rf'<!-- sw2robot key="{re.escape(key)}"[^>]*-->',
        urdf.read_text(encoding="utf-8")).group(0)
    assert f'density="{DENSITIES[key]:g}"' in comment
    assert re.search(r'inertia="([^"]+)"', comment).group(1) != "hull"
    meshes = {Path(m.get("filename")).name
              for m in link.findall("visual/geometry/mesh")}
    assert len(meshes) == 1
    mesh = trimesh.load(jefy_densities / "meshes" / meshes.pop(),
                        force="mesh")
    # each .3dxml face keeps its own vertices; merged, the part is a closed
    # solid whose volume is the part as modelled (millimetres^3)
    mesh.merge_vertices()
    assert mesh.is_watertight
    expected = mesh.volume * 1e-9 * DENSITIES[key]
    mass = float(link.find("inertial/mass").get("value"))
    assert mass == pytest.approx(expected, rel=0.02)


def test_issue_349_kept_subassembly_parts_are_not_reported_missing(
        jefy_densities, monkeypatch):
    # the check returns [] without these, which would pass for the wrong reason
    pytest.importorskip("scipy.spatial")
    from sw2robot.exporter import validate

    # decode meshes in this process: a spawn pool costs more than it saves
    # for one small robot on a CI worker that already runs other tests
    monkeypatch.setattr(validate, "_PREFETCH_MIN", 10 ** 9)
    with open(jefy_densities / "graph.json", encoding="utf-8") as f:
        graph = json.load(f)
    urdf = jefy_densities / "urdf" / "jefy.urdf"
    assert ET.parse(urdf).getroot().findall("link/visual/geometry/mesh")
    assert validate.warn_dropped_geometry(
        str(jefy_densities), str(urdf), graph) == []
