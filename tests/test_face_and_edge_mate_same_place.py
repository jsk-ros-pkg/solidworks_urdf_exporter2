"""Two different mates at the same place are two mates.

A COINCIDENT mate of two faces and a COINCIDENT mate of two circular edges on
those faces can share their type, points and directions: only the entities'
kinds tell them apart.  ``_dedup_geo`` must keep both (face on face plus hole
edge on hole edge is a hinge) and still count the same mate, read through
either part's ``GetMates``, once.
"""
import os

import numpy as np
from mate_graphs import (
    PLANE,
    Attachment,
    Generated,
    PartType,
    _component,
    build,
    check_urdf,
    kinematics,
    trans,
)

from sw2robot.exporter.mate_relation import (
    _ET_CIRCLE,
    _ET_PLANE,
    _dedup_geo,
    classify_edge_geo,
)
from sw2robot.exporter.modelparts.com_parts import _mate_key
from sw2robot.exporter.state import GraphState, MateEdge, MateGeo

Z = [0.0, 0.0, 1.0]
NZ = [0.0, 0.0, -1.0]
O = [0.0, 0.0, 0.0]


def _mate(etype, points, dirs, owners=("base", "arm"), radius=None):
    return {"type": "COINCIDENT", "etypes": [etype, etype],
            "points": [list(p) for p in points],
            "dirs": [list(d) for d in dirs],
            "radii": [radius, radius], "owners": list(owners)}


def _swapped(m, jitter=0.0):
    """``m`` as read through the other part: its entities the other way
    round, the last digits different."""
    out = {k: list(reversed(v)) for k, v in m.items() if k != "type"}
    out["type"] = m["type"]
    out["points"] = [[v + jitter for v in p] for p in out["points"]]
    return out


def _face():
    return _mate(_ET_PLANE, [O, O], [Z, NZ])


def _circle(at=O):
    return _mate(_ET_CIRCLE, [at, at], [Z, NZ], radius=0.004)


def test_face_and_circle_mate_at_one_point_are_both_kept():
    for mates in ([_face(), _circle()], [_circle(), _face()]):
        assert len(_dedup_geo(mates + [_swapped(m) for m in mates])) == 2


def test_face_and_circle_mate_make_a_hinge_about_the_normal():
    for mates in ([_face(), _circle()], [_circle(), _face()]):
        jtype, axis, note = classify_edge_geo(
            mates + [_swapped(m, 1e-13) for m in mates])
        assert jtype == "revolute", note
        p, d = axis
        assert abs(abs(float(np.dot(d, Z))) - 1.0) < 1e-9
        assert np.linalg.norm(np.cross(np.asarray(p, float), Z)) < 1e-9


def test_same_mate_read_twice_counts_once():
    m = _circle()
    assert len(_dedup_geo([m, _swapped(m, 1e-13)])) == 1


def test_circle_mates_at_two_places_are_both_kept():
    mates = [_circle(), _circle([0.02, 0.0, 0.0])]
    assert len(_dedup_geo(mates)) == 2


def test_lock_rotation_key_tells_face_from_edge():
    owners, points, dirs = ["base", "arm"], [O, O], [Z, NZ]
    assert _mate_key(owners, [_ET_PLANE] * 2, points, dirs) != \
        _mate_key(owners, [_ET_CIRCLE] * 2, points, dirs)
    assert _mate_key(owners, [_ET_PLANE] * 2, points, dirs) == \
        _mate_key(owners[::-1], [_ET_PLANE] * 2, points[::-1], dirs[::-1])


def _hinged_by_face_and_edge():
    """``arm`` laid on ``base`` face on face, hole edge on hole edge."""
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    base = PartType("base", np.array([0.2, 0.05, 0.01]),
                    [trans([0.0, 0.0, 0.005])])
    arm = PartType("arm", np.array([0.08, 0.02, 0.005]),
                   [trans([0.0, 0.0, -0.0025]) @ flip],
                   origin=np.array([-0.03, 0.0, 0.0]))
    top = [0.0, 0.0, 0.005]
    owners = ["base-1", "arm-1"]
    geos = [MateGeo(type="COINCIDENT", etypes=[et, et], points=[top, top],
                    dirs=[Z, NZ], radii=[r, r], owners=owners)
            for et, r in ((PLANE, None), (_ET_CIRCLE, 0.004))]
    mates = geos + [MateGeo(type=g.type, etypes=g.etypes,
                            points=g.points[::-1], dirs=g.dirs[::-1],
                            radii=g.radii, owners=owners[::-1])
                    for g in geos]
    edge = MateEdge(a="base-1", b="arm-1", types=[m.type for m in mates],
                    mates=mates)
    arm_world = trans([0.03, 0.0, 0.0075])
    comps = [_component("base-1", base, np.eye(4), fixed=True),
             _component("arm-1", arm, arm_world)]
    graph = GraphState(robot_name="hinge", source_assembly="hinge.SLDASM",
                       components=comps, edges=[edge], ground=["base-1"],
                       base="base-1")
    att = Attachment("base-1", "arm-1", "revolute", np.array(top),
                     np.array(Z))
    return Generated(graph, {"base": base, "arm": arm}, [att], None)


def test_package_builds_the_hinge_and_rebuilds_it_from_joints_yaml(
        tmp_path, capsys):
    gen = _hinged_by_face_and_edge()
    pkg = tmp_path / "hinge"
    urdf = build(gen, str(pkg))
    capsys.readouterr()
    assert kinematics(gen, urdf)["arm-1"][1] == "revolute"
    violations = check_urdf(gen, urdf)
    assert not violations, "\n".join(violations)
    path = pkg / "urdf" / "hinge.urdf"
    first = path.read_text()
    yml = pkg / "hinge.joints.yaml"
    assert yml.is_file()
    from sw2robot.exporter.export import build as _build
    _build(str(pkg), config_path=os.fspath(yml), check_geometry=False)
    capsys.readouterr()
    assert path.read_text() == first
