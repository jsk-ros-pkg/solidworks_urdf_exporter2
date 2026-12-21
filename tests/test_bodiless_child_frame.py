"""A sub-assembly's child with no body is a bare frame when expanded.

A child with no SolidWorks mass, no mesh and no parts of its own (a part
holding only reference geometry, an empty sub-assembly) weighs nothing in
the sub-assembly's mass properties.  Expanded onto a fixed joint, it must
not pick up the placeholder inertial a part of unknown mass gets: the robot
would then be heavier expanded than kept whole.
"""
import copy
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import expand_invariants as ei
import numpy as np
from test_expand_invariants import (
    FLEX_INSTANCE,
    FLEX_SERVO,
    _expanded_or_whole,
    _flex,
)

from sw2robot.exporter.model import _frame_bodiless, is_bodiless

REF = "ref-1"
REF_AT = (0.01, 0.0, 0.02)


def _pose(xyz):
    t = np.eye(4)
    t[:3, 3] = xyz
    return t


def _flat(matrix):
    return [float(v) for v in np.asarray(matrix, float).flatten()]


def _servo_with_bodiless_child():
    """The servo with one more child that has no mass, mesh or parts.

    Returns
    -------
    dict
        The graph.
    """
    graph = _flex(horn_degrees=0.0)
    sub = graph["subassemblies"][FLEX_SERVO]
    case = next(c for c in sub["components"] if c["name"] == "case-1")
    ref = copy.deepcopy(case)
    ref.update(name=REF, link_name="ref_1", part_path="ref.SLDPRT",
               fixed=True, mesh_file=None, sw_mass=None, sw_com=None,
               sw_inertia=None, world=_flat(_pose(REF_AT)))
    sub["components"].append(ref)
    servo = next(c for c in graph["components"]
                 if c["name"] == FLEX_INSTANCE)
    inst = np.array(servo["world"], float).reshape(4, 4)
    graph["deep_worlds"][f"{FLEX_INSTANCE}/{REF}"] = _flat(
        inst @ _pose(REF_AT))
    return graph


def test_a_bodiless_child_weighs_the_same_expanded_or_kept_whole(tmp_path):
    """No placeholder mass: expanded and whole builds weigh the same."""
    graph = _servo_with_bodiless_child()
    assert _expanded_or_whole(graph, tmp_path, FLEX_SERVO,
                              FLEX_INSTANCE) == []


def test_a_bodiless_child_is_a_bare_frame(tmp_path):
    """Its link is kept, so whatever hangs on it still has a frame, but it
    has no inertial, visual or collision."""
    fine = ei.build(_servo_with_bodiless_child(), tmp_path / "expanded")
    root = ET.parse(fine.path).getroot()
    link = next(x for x in root.findall("link")
                if x.get("name").endswith("ref_1"))
    assert link.find("inertial") is None
    assert link.find("visual") is None
    assert link.find("collision") is None


def test_a_child_with_a_body_is_not_bodiless():
    """A known mass or a mesh is a body, and so are parts of its own."""
    def record(**fields):
        return SimpleNamespace(**{"sw_mass": None, "mesh_file": None,
                                  **fields})

    assert is_bodiless(record(), None)
    assert is_bodiless(record(), SimpleNamespace(components=[]))
    assert not is_bodiless(record(sw_mass=0.0), None)
    assert not is_bodiless(record(mesh_file="meshes/a.stl"), None)
    assert not is_bodiless(record(), SimpleNamespace(components=[record()]))


def test_only_a_bodiless_child_on_a_fixed_joint_becomes_a_frame():
    """A movable one keeps the placeholder a simulator needs on a moving
    body; one the config gives a collision keeps it."""
    def comp(link, **fields):
        return SimpleNamespace(**{
            "link_name": link, "bodiless": True, "frame_only": False,
            "mass_only": False, "mass_target": None,
            "inertial_override": None, "collision": None,
            "carried_mass": None, **fields})

    fixed, moving, shaped, solid = (
        comp("fixed"), comp("moving"), comp("shaped", collision=object()),
        comp("solid", bodiless=False))
    joints = [SimpleNamespace(child=c.link_name, jtype=t) for c, t in
              ((fixed, "fixed"), (moving, "revolute"), (shaped, "fixed"),
               (solid, "fixed"))]

    _frame_bodiless([fixed, moving, shaped, solid], joints)

    assert [c.frame_only for c in (fixed, moving, shaped, solid)] == [
        True, False, False, False]
