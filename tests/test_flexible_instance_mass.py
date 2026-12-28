"""A sub-assembly kept whole weighs its parts where the robot poses them.

SolidWorks takes a sub-assembly's mass properties in the sub-assembly's own
document, with its parts where that document puts them.  A flexible
instance poses them elsewhere in the robot, so its record's centre of mass
and tensor belong to a pose the robot is not in.  Kept whole, the instance
must weigh what its parts weigh as posed -- the same as when it is
expanded, and the same whichever of the instances nested in it are kept
whole.

The fixture is a module (``outer``) holding a plate and a servo unit
(``inner``, a case and a horn).  Either level can be flexible: the horn
turned and slid in the servo, or the servo moved in the module.  Every
record weighs its children where its own document places them, as
SolidWorks does.  The servo's insides in the module's document are either
its own document's (it is rigid there and flexes only in the robot) or the
robot's (it is flexible in the module); the module's record says which.
"""
import contextlib
import io

import numpy as np
import pytest

from sw2robot.exporter.instance_tree import InstanceTree
from sw2robot.exporter.mass_model import (
    MassModel,
    combine,
    in_frame,
    record_inertial,
)
from sw2robot.exporter.model import from_graph
from sw2robot.exporter.state import ComponentState, GraphState, SubGraph

OUTER, INNER = "X:/fake/module.SLDASM", "X:/fake/servo_unit.SLDASM"
MODULE, SERVO = "module-1", "servo-1"


def _pose(xyz=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), degrees=0.0):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.radians(degrees)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    m = np.eye(4)
    m[:3, :3] = np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k
    m[:3, 3] = xyz
    return m


def _flat(matrix):
    return [float(v) for v in np.asarray(matrix, float).flatten()]


def _part(name, local, mass, com, inertia):
    return ComponentState(
        name=name, link_name=name.replace("-", "_"),
        part_path=f"X:/fake/{name.split('-')[0]}.SLDPRT",
        world=_flat(local), sw_mass=mass, sw_com=list(com),
        sw_inertia=list(inertia))


def _record(parts):
    """What SolidWorks weighs a sub-assembly at: its parts' records at
    their document poses."""
    info = combine(*(in_frame(record_inertial(p), np.array(p.world).reshape(
        4, 4)) for p in parts))
    return info["mass"], info["com"], list(info["inertia"])


def _module(horn=None, servo=None, extra=None, override=None,
            flexed_in_module=False):
    """The module on a grounded plate, its parts posed as asked.

    Parameters
    ----------
    horn : numpy.ndarray, optional
        The horn's pose in the servo in the robot (the document's when None).
    servo : numpy.ndarray, optional
        The servo's pose in the module in the robot (the document's when
        None).
    extra : tuple, optional
        ``(mass, com)`` the module's record weighs beyond its parts (a part
        the extract did not walk, a typed value).
    override : float, optional
        kg typed into the module's Override Mass Properties.
    flexed_in_module : bool
        The module's document holds the servo with its horn as the robot
        poses it (the servo is flexible in the module), so the module's
        record weighs it that way.

    Returns
    -------
    GraphState
    """
    case = _part("case-1", _pose(), 0.05, (0.0, 0.0, 0.01),
                 (2e-5, 0.0, 0.0, 3e-5, 0.0, 4e-5))
    horn_doc = _pose((0.02, 0.0, 0.03))
    arm = _part("horn-1", horn_doc, 0.02, (0.015, 0.0, 0.0),
                (1e-6, 0.0, 0.0, 5e-6, 0.0, 5e-6))
    s_mass, s_com, s_inertia = _record([case, arm])
    servo_doc = _pose((0.06, 0.0, 0.0), (1, 0, 0), 30.0)
    servo_rec = ComponentState(
        name=SERVO, link_name="servo_1", part_path=INNER, is_subassembly=True,
        world=_flat(servo_doc), sw_mass=s_mass, sw_com=s_com,
        sw_inertia=s_inertia)
    plate = _part("bracket-1", _pose((0.0, 0.01, 0.0)), 0.03,
                  (0.0, 0.0, 0.002), (1e-5, 0.0, 0.0, 1e-5, 0.0, 2e-5))
    horn_robot = horn_doc if horn is None else horn
    held = servo_rec
    if flexed_in_module:
        flexed = arm.model_copy(update={"world": _flat(horn_robot)})
        f_mass, f_com, f_inertia = _record([case, flexed])
        held = servo_rec.model_copy(update={
            "sw_mass": f_mass, "sw_com": f_com, "sw_inertia": f_inertia})
    m_mass, m_com, m_inertia = _record([plate, held])
    if extra is not None:
        e_mass, e_com = extra
        info = combine({"mass": m_mass, "com": m_com, "inertia": m_inertia},
                       {"mass": e_mass, "com": list(e_com),
                        "inertia": (0.0,) * 6})
        m_mass, m_com, m_inertia = (info["mass"], info["com"],
                                    list(info["inertia"]))
    module_world = _pose((0.2, 0.0, 0.05), (0, 1, 0), 20.0)
    module = ComponentState(
        name=MODULE, link_name="module_1", part_path=OUTER,
        is_subassembly=True, world=_flat(module_world),
        sw_mass=override if override is not None else m_mass, sw_com=m_com,
        sw_inertia=(list(np.asarray(m_inertia) * override / m_mass)
                    if override is not None else m_inertia),
        sw_mass_overridden=override is not None)
    base = _part("base-1", _pose(), 1.0, (0.0, 0.0, 0.0),
                 (1e-3, 0.0, 0.0, 1e-3, 0.0, 1e-3))
    servo_robot = servo_doc if servo is None else servo
    deep = {MODULE: module_world,
            f"{MODULE}/bracket-1": module_world @ np.array(
                plate.world).reshape(4, 4),
            f"{MODULE}/{SERVO}": module_world @ servo_robot,
            f"{MODULE}/{SERVO}/case-1": module_world @ servo_robot,
            f"{MODULE}/{SERVO}/horn-1": module_world @ servo_robot
            @ horn_robot}
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[base, module], ground=["base-1"],
        subassemblies={OUTER: SubGraph(components=[plate, servo_rec]),
                       INNER: SubGraph(components=[case, arm],
                                       ground=["case-1"])},
        deep_worlds={k: _flat(v) for k, v in deep.items()})


FLEXIBLE = {
    "rigid": {},
    "inner flexible": {"horn": _pose((0.02, 0.01, 0.03), (0, 0, 1), 50.0)},
    "outer flexible": {"servo": _pose((0.07, 0.02, -0.01), (0, 1, 0), 15.0)},
    "both flexible": {"horn": _pose((0.02, 0.01, 0.03), (0, 0, 1), 50.0),
                      "servo": _pose((0.07, 0.02, -0.01), (0, 1, 0), 15.0)},
}


def _parts_as_posed(graph, under=MODULE):
    """The leaf parts under ``under``, lumped in the root frame."""
    sub = {p.name: p for g in graph.subassemblies.values()
           for p in g.components}
    infos = []
    for path, world in graph.deep_worlds.items():
        name = path.rsplit("/", 1)[-1]
        if not path.startswith(under + "/") or name not in sub \
                or sub[name].is_subassembly:
            continue
        infos.append(in_frame(record_inertial(sub[name]),
                              np.array(world).reshape(4, 4)))
    return combine(*infos)


def _close(a, b):
    assert a["mass"] == pytest.approx(b["mass"], rel=1e-12)
    np.testing.assert_allclose(a["com"], b["com"], atol=1e-12)
    np.testing.assert_allclose(a["inertia"], b["inertia"], atol=1e-14)


@pytest.mark.parametrize("flexed_in_module", [False, True])
@pytest.mark.parametrize("case", list(FLEXIBLE))
def test_an_instance_weighs_its_parts_as_posed(case, flexed_in_module):
    graph = _module(**FLEXIBLE[case], flexed_in_module=flexed_in_module)
    tree = InstanceTree(graph)
    mass = MassModel(tree)
    module = tree.find(MODULE)
    _close(in_frame(mass.inertial(module), module.world),
           _parts_as_posed(graph))
    # a record taken with the horn where the robot has it is right as it is
    # unless the module also places the servo elsewhere
    assert mass.moved(module) is (
        "servo" in FLEXIBLE[case]
        or ("horn" in FLEXIBLE[case] and not flexed_in_module))
    assert mass.moved(tree.find(f"{MODULE}/{SERVO}")) is (
        "horn" in FLEXIBLE[case])


def test_a_rigid_instance_keeps_its_record_exactly():
    graph = _module()
    tree = InstanceTree(graph)
    info = MassModel(tree).inertial(tree.find(MODULE))
    module = graph.components[1]
    assert info["mass"] == module.sw_mass
    assert info["com"] == module.sw_com
    assert list(info["inertia"]) == module.sw_inertia


def test_a_record_matching_no_arrangement_is_kept():
    """A record heavier than its parts (a part the tree lacks) matches none
    of their arrangements: it does not say where its parts were, so it is
    kept as recorded and the model says so."""
    graph = _module(servo=FLEXIBLE["outer flexible"]["servo"],
                    extra=(0.01, (0.0, 0.05, 0.0)))
    tree = InstanceTree(graph)
    mass = MassModel(tree)
    node = tree.find(MODULE)
    module = graph.components[1]
    assert mass.inertial(node)["com"] == module.sw_com
    assert mass.unmatched(node) and not mass.moved(node)


def test_a_record_a_rebuild_away_from_its_parts_still_moves():
    """SolidWorks' figures for one arrangement differ slightly between
    rebuilds: a record a tenth of a millimetre from its parts at the
    document pose is still that arrangement, and moves with its parts,
    keeping the tenth of a millimetre."""
    graph = _module(**FLEXIBLE["outer flexible"])
    shift = np.array([1e-4, 0.0, 0.0])
    module = graph.components[1]
    module.sw_com = list(np.add(module.sw_com, shift))
    tree = InstanceTree(graph)
    mass = MassModel(tree)
    node = tree.find(MODULE)
    posed = in_frame(_parts_as_posed(graph), np.linalg.inv(node.world))
    np.testing.assert_allclose(
        np.subtract(mass.inertial(node)["com"], posed["com"]), shift,
        atol=1e-12)
    assert mass.moved(node) and not mass.unmatched(node)


def test_an_overridden_instance_spreads_its_mass_over_its_posed_parts():
    """As expanding it does: the parts scaled to the typed mass."""
    graph = _module(**FLEXIBLE["both flexible"], override=0.3)
    tree = InstanceTree(graph)
    module = tree.find(MODULE)
    info = in_frame(MassModel(tree).inertial(module), module.world)
    parts = _parts_as_posed(graph)
    factor = 0.3 / parts["mass"]
    _close(info, dict(parts, mass=0.3,
                      inertia=tuple(np.asarray(parts["inertia"]) * factor)))


def _robot(graph, **expansion):
    """Every link of a ``from_graph`` build, lumped in the root frame."""
    with contextlib.redirect_stdout(io.StringIO()):
        comps, _adjacency, _ground = from_graph(graph, **expansion)
    infos = []
    for c in comps:
        own = record_inertial(c)
        if own is not None:
            infos.append(in_frame(own, c.world))
        if c.carried_mass:
            infos.append(in_frame(c.carried_mass, c.world))
    return combine(*infos), {c.name for c in comps}


@pytest.mark.parametrize("flexed_in_module", [False, True])
@pytest.mark.parametrize("case", list(FLEXIBLE))
def test_the_robot_weighs_the_same_whatever_is_kept_whole(
        case, flexed_in_module):
    graph = _module(**FLEXIBLE[case], flexed_in_module=flexed_in_module)
    whole, names = _robot(graph, no_expand=[MODULE])
    assert MODULE in names
    inner_whole, names = _robot(graph, expand=[MODULE],
                                no_expand=[f"{MODULE}/{SERVO}"])
    assert f"{MODULE}/{SERVO}" in names
    expanded, names = _robot(graph, expand=[""])
    assert f"{MODULE}/{SERVO}/horn-1" in names
    _close(whole, expanded)
    _close(inner_whole, expanded)


def test_a_record_taken_as_the_robot_poses_it_is_kept():
    """Some records were weighed with the children already where the robot
    has them; such a record is the robot's own and stays as it is."""
    graph = _module(**FLEXIBLE["both flexible"])
    module = graph.components[1]
    world = np.array(module.world).reshape(4, 4)
    posed = in_frame(_parts_as_posed(graph), np.linalg.inv(world))
    module.sw_mass, module.sw_com = posed["mass"], posed["com"]
    module.sw_inertia = list(posed["inertia"])
    tree = InstanceTree(graph)
    mass = MassModel(tree)
    node = tree.find(MODULE)
    assert not mass.moved(node)
    assert mass.inertial(node)["com"] == module.sw_com


def _gripper(open_to):
    """A body with two jaws sliding apart along x, symmetric about the
    body's centre: its document has them at +-12 mm, the robot at
    ``+-open_to``.  The centre of mass is the same either way."""
    path = "X:/fake/gripper.SLDASM"
    body = _part("body-1", _pose(), 0.2, (0.0, 0.0, 0.0),
                 (1e-4, 0.0, 0.0, 1e-4, 0.0, 1e-4))
    jaws = [_part(f"jaw-{i}", _pose((sign * 0.012, 0.0, 0.03)), 0.1,
                  (0.0, 0.0, 0.0), (1e-5, 0.0, 0.0, 1e-5, 0.0, 1e-5))
            for i, sign in ((1, -1), (2, 1))]
    g_mass, g_com, g_inertia = _record([body, *jaws])
    world = _pose((0.0, 0.0, 0.1), (0, 0, 1), 30.0)
    gripper = ComponentState(
        name="gripper-1", link_name="gripper_1", part_path=path,
        is_subassembly=True, world=_flat(world), sw_mass=g_mass,
        sw_com=g_com, sw_inertia=g_inertia)
    base = _part("base-1", _pose(), 1.0, (0.0, 0.0, 0.0),
                 (1e-3, 0.0, 0.0, 1e-3, 0.0, 1e-3))
    deep = {"gripper-1": world, "gripper-1/body-1": world,
            "gripper-1/jaw-1": world @ _pose((-open_to, 0.0, 0.03)),
            "gripper-1/jaw-2": world @ _pose((open_to, 0.0, 0.03))}
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[base, gripper], ground=["base-1"],
        subassemblies={path: SubGraph(components=[body, *jaws],
                                      ground=["body-1"])},
        deep_worlds={k: _flat(v) for k, v in deep.items()})


@pytest.mark.parametrize("open_to", [0.05, 0.012])
def test_parts_moved_without_moving_the_centre_of_mass_still_count(open_to):
    """Jaws opened symmetrically leave the centre of mass where it was;
    the tensor then tells the record's arrangement from the robot's, so
    the instance weighs its jaws open, and a record already taken as the
    robot has them stays."""
    graph = _gripper(open_to)
    tree = InstanceTree(graph)
    mass = MassModel(tree)
    node = tree.find("gripper-1")
    _close(in_frame(mass.inertial(node), node.world),
           _parts_as_posed(graph, under="gripper-1"))
    assert mass.moved(node) is (open_to != 0.012)
    whole, _ = _robot(graph, no_expand=["gripper-1"])
    expanded, _ = _robot(graph, expand=[""])
    _close(whole, expanded)


@pytest.mark.parametrize("case", ["inner flexible", "both flexible"])
def test_an_instance_kept_whole_keeps_its_share_of_an_outer_override(case):
    """The module is set to 0.3 kg in SolidWorks and expanded: its parts,
    the servo kept whole among them, are scaled to the override.  The servo
    posed apart from its document is weighed again from its parts, and
    keeps that scale: the robot weighs the same as when everything is
    expanded."""
    graph = _module(**FLEXIBLE[case], override=0.3)
    expanded, names = _robot(graph, expand=[""])
    assert f"{MODULE}/{SERVO}/horn-1" in names
    inner_whole, names = _robot(graph, expand=[MODULE],
                                no_expand=[f"{MODULE}/{SERVO}"])
    assert f"{MODULE}/{SERVO}" in names
    whole, _names = _robot(graph, no_expand=[MODULE])
    base = graph.components[0].sw_mass
    assert expanded["mass"] == pytest.approx(base + 0.3, rel=1e-12)
    _close(inner_whole, expanded)
    _close(whole, expanded)
