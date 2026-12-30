"""An expanded opposite-hand sub-assembly has its parts reflected, not turned.

The robot places each part of an opposite-hand configuration at a proper
rotation, its document placement reflected through the instance's plane
and through a plane of the part's own.  The second reflection belongs to the
part's shape: expanded, each part takes the reflection of its record (centre
of mass, tensor, mesh) in its own frame, and the mates inside are carried to
the robot through the reflected placement, so a hinge keeps its pin and
turns the mirrored way.

The fixture is the limb of ``test_opposite_hand_instance_mass`` with a hinge
between its ``link`` and its ``motor``, the pin off the motor's own plane.
"""
import contextlib
import io

import numpy as np
import pytest

from sw2robot.exporter.instance_tree import InstanceTree
from sw2robot.exporter.limb_mirror import origin_matrix
from sw2robot.exporter.mass_model import (
    MassModel,
    combine,
    in_frame,
    record_inertial,
)
from sw2robot.exporter.model import build_model, from_graph
from sw2robot.exporter.state import LimitJoint, MateEdge, MateGeo
from tests.test_opposite_hand_instance_mass import (
    COPY,
    LIMB,
    PART_PLANE,
    PLANE,
    _limb,
)

# a point of the motor, in its own frame, off its own plane (x = 0)
PIN = (0.004, 0.006, -0.003)


def _rot(axis, q, about=(0.0, 0.0, 0.0)):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    m = np.eye(4)
    m[:3, :3] = np.eye(3) + np.sin(q) * k + (1 - np.cos(q)) * k @ k
    p = np.asarray(about, float)
    m[:3, 3] = p - m[:3, :3] @ p
    return m


def _hinged():
    """The limb, its motor hinged on its link about the motor's Z axis."""
    graph = _limb()
    sub = graph.subassemblies[LIMB]
    local = np.array(sub.components[1].world).reshape(4, 4)
    pin = (local @ [*PIN, 1.0])[:3]
    axis = local[:3, :3] @ [0.0, 0.0, 1.0]
    conc = MateGeo(type="CONCENTRIC", etypes=[2, 2], points=[list(pin)] * 2,
                   dirs=[list(axis)] * 2, radii=[0.003] * 2,
                   owners=["motor-1", "link-1"])
    sub.edges = [MateEdge(a="motor-1", b="link-1", types=["CONCENTRIC"],
                          mates=[conc])]
    sub.limit_joints = [LimitJoint(
        a="motor-1", b="link-1", type="revolute", axis_point=list(pin),
        axis_dir=list(axis), lower=-0.2, upper=0.7)]
    return graph, local, pin, axis


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _total(comps):
    return combine(*(in_frame(
        {"mass": c.sw_mass, "com": c.sw_com, "inertia": c.sw_inertia},
        c.world) for c in comps if c.name != "base-1"))


def test_expanded_weighs_as_kept_whole():
    graph = _limb()
    whole = _total(_quiet(from_graph, graph, no_expand=[COPY])[0])
    comps = _quiet(from_graph, graph, expand=[COPY])[0]
    expanded = _total(comps)
    assert expanded["mass"] == pytest.approx(whole["mass"])
    np.testing.assert_allclose(expanded["com"], whole["com"], atol=1e-12)
    np.testing.assert_allclose(expanded["inertia"], whole["inertia"],
                               atol=1e-12)
    # the motor's centre of mass, by hand: W @ PLANE @ document pose @ com
    motor = next(c for c in comps if c.name == f"{COPY}/motor-1")
    record = graph.subassemblies[LIMB].components[1]
    world = np.array(graph.components[1].world).reshape(4, 4)
    want = (world @ PLANE @ np.array(record.world).reshape(4, 4)
            @ [*record.sw_com, 1.0])[:3]
    got = (motor.world @ [*motor.sw_com, 1.0])[:3]
    np.testing.assert_allclose(got, want, atol=1e-12)
    np.testing.assert_allclose(got, (0.1484, -0.1708, 0.2933), atol=1e-4)
    assert motor.own_reflection == tuple(np.diag(PART_PLANE)[:3])


def test_a_plain_instance_has_no_own_reflection():
    graph = _limb()
    tree = InstanceTree(graph)
    mass = MassModel(tree)
    assert mass.own_reflection(tree.find("base-1")) is None
    # the same limb, its record not mirrored: no opposite-hand copy
    graph.components[1].sw_com = list(combine(*(in_frame(
        record_inertial(p), np.array(p.world).reshape(4, 4))
        for p in graph.subassemblies[LIMB].components))["com"])
    tree = InstanceTree(graph)
    mass = MassModel(tree)
    assert all(mass.own_reflection(kid) is None
               for kid in tree.find(COPY).children)


@pytest.mark.parametrize("q", [0.0, 0.5, -0.15])
def test_the_hinge_inside_is_reflected(q):
    """A point of the motor, at rest and turned on its hinge, is where
    the reflection of the original limb has it."""
    graph, local, pin, axis = _hinged()
    model = _quiet(build_model, graph,
                   config={"base": "base-1", "expand": [COPY]})
    joints = {j.child: j for j in model.joints}
    motor = next(c for c in model.components
                 if c.name == f"{COPY}/motor-1")
    hinge = joints[motor.link_name]
    assert hinge.jtype == "revolute"
    assert (hinge.lower, hinge.upper) == pytest.approx((-0.2, 0.7))
    world = np.array(graph.components[1].world).reshape(4, 4)
    np.testing.assert_allclose(hinge.sw_axis_point,
                               (world @ PLANE @ [*pin, 1.0])[:3], atol=1e-9)

    def link_world(link):
        if link not in joints:
            return np.eye(4)
        j = joints[link]
        out = link_world(j.parent) @ origin_matrix(j.xyz, j.rpy)
        return out @ _rot(j.axis, q) if j.jtype == "revolute" else out

    drawn = (link_world(motor.link_name)
             @ origin_matrix(motor.visual_xyz, motor.visual_rpy)
             @ np.diag([*motor.own_reflection, 1.0]))
    for point in ([0.01, -0.02, 0.03], [-0.02, 0.005, 0.0], PIN):
        want = world @ PLANE @ _rot(axis, q, pin) @ local @ [*point, 1.0]
        np.testing.assert_allclose((drawn @ [*point, 1.0])[:3], want[:3],
                                   atol=1e-9)


@pytest.mark.parametrize("signs", [None, (-1.0, -1.0, -1.0)],
                         ids=["the fixture's plane", "point reflection"])
def test_the_expanded_part_is_drawn_reflected(tmp_path, signs):
    trimesh = pytest.importorskip("trimesh")
    from sw2robot.exporter.modelparts.assemble import _reflect_own_meshes

    meshes = tmp_path / "meshes"
    meshes.mkdir()
    box = trimesh.creation.box((0.01, 0.02, 0.03))
    box.apply_translation((0.02, 0.0, 0.0))     # asymmetric about x = 0
    box.export(meshes / "motor.stl")
    comps = _quiet(from_graph, _limb(), expand=[COPY])[0]
    motor = next(c for c in comps if c.name == f"{COPY}/motor-1")
    motor.mesh_file = "meshes/motor.stl"
    if signs is not None:
        motor.own_reflection = signs
    _quiet(_reflect_own_meshes, comps, str(meshes))
    assert motor.mesh_file != "meshes/motor.stl"
    drawn = trimesh.load(tmp_path / motor.mesh_file, force="mesh")
    want = box.copy()
    want.apply_transform(np.diag([*motor.own_reflection, 1.0]))
    np.testing.assert_allclose(drawn.bounds, want.bounds, atol=1e-6)
    assert drawn.volume > 0
