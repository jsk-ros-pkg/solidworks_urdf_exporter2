"""Regression tests for the CONCENTRIC-mate auto-correction guard.

``_snap_unsolved_mates`` repairs a part whose saved pose ignores a suppressed /
erroring SolidWorks mate by sliding it back onto the mate axis (its sibling
instances vote on the correct distance).  But the same part is sometimes used
in DIFFERENT roles -- e.g. one ``finger.SLDPRT`` instance as a proximal phalanx
and another as the middle phalanx.  The proximal one legitimately sits the
inter-joint distance off the shared mate axis, so the outlier test mis-fires and
would snap it right on top of its neighbour (the bug behind the "little finger
overlaps / a link is missing" report).  The guard skips the snap when it would
collapse the part onto a sibling instance.
"""

import numpy as np
import pytest

from sw2robot.exporter.model import Component, _snap_unsolved_mates


def _part(name, part_path, xyz):
    """A minimal Component at ``xyz`` (only the fields the snap logic reads)."""
    w = np.eye(4)
    w[:3, 3] = xyz
    return Component(name=name, link_name=name, part_path=part_path,
                     is_subassembly=False, world=w, fixed=False, dof=0)


# CONCENTRIC mate on the world X axis through the origin: an instance sitting on
# the axis has offset 0; one sitting at y=+23 mm is 23 mm off it.
_AXIS = {"type": "CONCENTRIC", "points": [[0.0, 0.0, 0.0]],
         "dirs": [[1.0, 0.0, 0.0]]}


def _adjacency(owner_a, owner_b):
    """Two CONCENTRIC mates (same axis) tying two ``finger`` instances to two
    instances of a partner part -- so both land in one sibling-comparison group."""
    return {
        frozenset((owner_a, "partner_a")):
            {"mates": [dict(_AXIS, owners=[owner_a])]},
        frozenset((owner_b, "partner_b")):
            {"mates": [dict(_AXIS, owners=[owner_b])]},
    }


def test_snap_skips_when_it_would_stack_on_a_sibling():
    """The 23 mm-off instance must NOT be snapped when the target is already
    occupied by another instance of the same part (same part, different role)."""
    on_axis = _part("finger_on", "finger.SLDPRT", [0.0, 0.0, 0.0])   # off = 0
    outlier = _part("finger_off", "finger.SLDPRT", [0.10, 0.023, 0.0])  # off = 23mm
    # a third instance occupying exactly where `outlier` would be snapped to
    target = _part("finger_mid", "finger.SLDPRT", [0.10, 0.0, 0.0])
    comps = [on_axis, outlier, target,
             _part("partner_a", "B.SLDPRT", [0.0, 0.0, 0.0]),
             _part("partner_b", "B.SLDPRT", [0.0, 0.0, 0.0])]

    _snap_unsolved_mates(comps, _adjacency("finger_on", "finger_off"))

    # guard fired: the outlier keeps its (correct) exported pose, NOT stacked
    np.testing.assert_allclose(outlier.world[:3, 3], [0.10, 0.023, 0.0])
    # and the part it would have collapsed onto is untouched too
    np.testing.assert_allclose(target.world[:3, 3], [0.10, 0.0, 0.0])


def test_snap_still_repairs_a_genuine_unsolved_mate():
    """With no sibling at the target, a true suppressed-mate outlier is still
    slid back onto its axis -- the guard must not block the legitimate repair."""
    on_axis = _part("finger_on", "finger.SLDPRT", [0.0, 0.0, 0.0])
    outlier = _part("finger_off", "finger.SLDPRT", [0.10, 0.023, 0.0])
    comps = [on_axis, outlier,
             _part("partner_a", "B.SLDPRT", [0.0, 0.0, 0.0]),
             _part("partner_b", "B.SLDPRT", [0.0, 0.0, 0.0])]

    _snap_unsolved_mates(comps, _adjacency("finger_on", "finger_off"))

    # snapped perpendicular onto the X axis: y -> 0, x kept
    np.testing.assert_allclose(outlier.world[:3, 3], [0.10, 0.0, 0.0], atol=1e-9)


def test_copies_pinned_through_different_holes_keep_their_poses(tmp_path):
    """Two copies of one lever (holes 60 mm apart, origin at the first)
    pinned to a base 300 mm apart, the first through its first hole and the
    second through its second.  Both poses satisfy their mates, so the build
    moves neither: the second lever's origin stays 60 mm from its pin."""
    import xml.etree.ElementTree as ET

    import trimesh

    from sw2robot.exporter.export import build
    from sw2robot.exporter.state import (
        ComponentState,
        GraphState,
        MateEdge,
        MateGeo,
    )

    (tmp_path / "meshes").mkdir()
    base = trimesh.creation.box((0.4, 0.05, 0.01))
    base.apply_translation((0.15, 0, 0))
    base.export(tmp_path / "meshes" / "base.stl")
    lever = trimesh.creation.box((0.08, 0.02, 0.005))
    lever.apply_translation((0.03, 0, 0))
    lever.export(tmp_path / "meshes" / "lever.stl")

    def comp(name, part, x, fixed=False):
        w = np.eye(4)
        w[:3, 3] = [x, 0.0, 0.01 if part == "lever" else 0.0]
        return ComponentState(
            name=name, link_name=name.replace("-", "_"),
            part_path=f"C:/cad/{part}.SLDPRT",
            world=[float(v) for v in w.flatten()], fixed=fixed,
            mesh_file=f"meshes/{part}.stl", density=1000.0)

    def pin(lever_name, x):
        owners = ["base-1", lever_name]
        mates = [MateGeo(type="CONCENTRIC", etypes=[4, 4],
                         points=[[x, 0, 0.005]] * 2, dirs=[[0, 0, 1]] * 2,
                         radii=[0.004] * 2, owners=owners),
                 MateGeo(type="COINCIDENT", etypes=[3, 3],
                         points=[[x, 0, 0.005]] * 2,
                         dirs=[[0, 0, 1], [0, 0, -1]], radii=[None] * 2,
                         owners=owners)] * 2
        return MateEdge(a="base-1", b=lever_name,
                        types=[m.type for m in mates],
                        axis_point=[x, 0, 0.005], axis_dir=[0, 0, 1],
                        mates=mates)

    GraphState(
        robot_name="levers", source_assembly="levers.SLDASM",
        components=[comp("base-1", "base", 0.0, fixed=True),
                    comp("lever-1", "lever", 0.0),
                    comp("lever-2", "lever", 0.24)],
        edges=[pin("lever-1", 0.0), pin("lever-2", 0.30)],
        ground=["base-1"]).save(str(tmp_path / "graph.json"))

    build(str(tmp_path), check_geometry=False)

    root = ET.parse(tmp_path / "urdf" / "levers.urdf").getroot()
    joint = next(j for j in root.findall("joint")
                 if j.find("child").get("link") == "lever_2")
    link = next(x for x in root.findall("link") if x.get("name") == "lever_2")
    joint_x = float(joint.find("origin").get("xyz").split()[0])
    visual_x = float(link.find("visual/origin").get("xyz").split()[0])
    assert joint_x == pytest.approx(0.30)
    # the lever's origin, 60 mm back from the pinned hole
    assert joint_x + visual_x == pytest.approx(0.24)


def test_a_mate_owned_inside_a_sub_assembly_moves_no_instance():
    """Two instances of one sub-assembly, each mated through a part inside
    it: the first through a pin at its origin, the second through a pin
    50 mm from its origin.  Both mates are solved; the instance origin is
    simply not the part that owns the mate, so neither instance moves."""
    def unit(name, xyz):
        c = _part(name, "unit.SLDASM", xyz)
        c.is_subassembly = True
        return c

    first = unit("unit-1", [0.0, 0.0, 0.0])
    second = unit("unit-2", [0.10, 0.05, 0.0])
    comps = [first, second,
             _part("partner_a", "B.SLDPRT", [0.0, 0.0, 0.0]),
             _part("partner_b", "B.SLDPRT", [0.0, 0.0, 0.0])]
    adjacency = {
        frozenset(("unit-1", "partner_a")):
            {"mates": [dict(_AXIS, owners=["unit-1/pin-1"])]},
        frozenset(("unit-2", "partner_b")):
            {"mates": [dict(_AXIS, owners=["unit-2/pin-2"])]},
    }

    _snap_unsolved_mates(comps, adjacency)

    np.testing.assert_allclose(first.world[:3, 3], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(second.world[:3, 3], [0.10, 0.05, 0.0])
