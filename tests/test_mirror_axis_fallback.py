"""Regression test for the mirror-feature joint-axis fallback.

SolidWorks 'Mirror Components' positions the opposite-hand copies via the mirror
feature, so GetMates returns nothing for them -- the mirrored side (e.g. the
right arm) reaches _config_parent_map with no axis and would build as a dead
fixed link.  When the mirrored child part has exactly one sibling instance whose
joint DOES have an axis (the mated original), the axis -- a feature of that
part, identical in its own frame -- is reflected into the copy's pose:
``ax_R = W_child_R @ W_child_L^-1 @ ax_L``.
"""

import numpy as np

from sw2robot.exporter.model import Component, _config_parent_map


def _comp(name, world):
    return Component(name=name, link_name=name, part_path=None,
                     is_subassembly=False, world=np.asarray(world, float),
                     fixed=False, dof=0)


def _rot_z_180():
    m = np.eye(4)
    m[0, 0] = m[1, 1] = -1.0          # 180 deg about Z (a left<->right mirror)
    return m


def test_mirror_axis_is_reflected_from_the_mated_sibling():
    # left child sits at identity; the joint to it has axis +X (from real mates)
    left = _comp("link_L", np.eye(4))
    # right child is the same PART, placed by a 180-deg-about-Z mirror pose
    Wr = _rot_z_180()
    Wr[:3, 3] = [0.10, 0.20, 0.0]
    right = _comp("link_R", Wr)
    right.part_path = left.part_path = "arm_link.SLDPRT"   # same part = a pair
    parentL, parentR = _comp("parent_L", np.eye(4)), _comp("parent_R", np.eye(4))

    adjacency = {
        # the left joint carries a real concentric axis (+X through origin)
        frozenset(("link_L", "parent_L")):
            {"types": ["CONCENTRIC"],
             "axis": (np.zeros(3), np.array([1.0, 0.0, 0.0])), "mates": []},
        # the right joint has NO mates (mirror feature) -> no axis
        frozenset(("link_R", "parent_R")):
            {"types": [], "axis": None, "mates": []},
    }
    directed = [
        {"parent": "parent_L", "child": "link_L", "type": "revolute"},
        {"parent": "parent_R", "child": "link_R", "type": "revolute"},
    ]

    _parent_of, edge_info = _config_parent_map(
        [left, right, parentL, parentR], adjacency,
        _comp("base", np.eye(4)), directed)

    axR = edge_info[("link_R", "parent_R")]["axis"]
    assert axR is not None, "mirrored child got no axis (regression)"
    assert edge_info[("link_R", "parent_R")].get("mirrored_axis") is True
    # +X reflected by the 180-about-Z pose becomes -X
    np.testing.assert_allclose(np.asarray(axR[1], float), [-1.0, 0.0, 0.0],
                               atol=1e-9)


def test_no_mirror_when_sibling_is_ambiguous():
    """With two same-part siblings that both have an axis, the pairing is
    ambiguous and the fallback must NOT guess."""
    a = _comp("a", np.eye(4))
    b = _comp("b", np.eye(4))
    c = _comp("c", np.eye(4))              # the orphan
    for x in (a, b, c):
        x.part_path = "thing.SLDPRT"
    pa = _comp("pa", np.eye(4))
    adjacency = {
        frozenset(("a", "pa")): {"types": ["CONCENTRIC"],
                                 "axis": (np.zeros(3), np.array([1.0, 0, 0])),
                                 "mates": []},
        frozenset(("b", "pa")): {"types": ["CONCENTRIC"],
                                 "axis": (np.zeros(3), np.array([0, 1.0, 0])),
                                 "mates": []},
        frozenset(("c", "pa")): {"types": [], "axis": None, "mates": []},
    }
    directed = [
        {"parent": "pa", "child": "a", "type": "revolute"},
        {"parent": "pa", "child": "b", "type": "revolute"},
        {"parent": "pa", "child": "c", "type": "revolute"},
    ]
    _parent_of, edge_info = _config_parent_map(
        [a, b, c, pa], adjacency, _comp("base", np.eye(4)), directed)
    assert edge_info[("c", "pa")]["axis"] is None     # left ambiguous, untouched


def test_mirror_from_several_siblings_when_they_agree():
    """Four identical mecanum wheels share one spin axis; two of them resolved an
    axis, the others mated only by coincident planes.  The un-axised wheels must
    inherit the axis -- multiple siblings are fine as long as they AGREE."""
    # same part, placed at four poses; the spin axis (+X in the part frame) lands
    # along world +X for w1/w2 and is mirrored to -X for w3/w4
    flipX = np.diag([1.0, -1.0, -1.0, 1.0])     # 180 deg about X (a wheel mirror)
    wheels = {"w1": np.eye(4), "w2": np.eye(4).copy(),
              "w3": flipX.copy(), "w4": flipX.copy()}
    wheels["w2"][:3, 3] = [0, 0.3, 0]
    wheels["w4"][:3, 3] = [0, 0.3, 0]
    comps = [_comp(n, W) for n, W in wheels.items()]
    for c in comps:
        c.part_path = "wheel.SLDPRT"
    pa = _comp("axle", np.eye(4))
    spin = np.array([1.0, 0.0, 0.0])
    adjacency = {
        frozenset(("w1", "axle")): {"types": ["CONCENTRIC"],
                                    "axis": (np.zeros(3), spin), "mates": []},
        # each wheel spins about the axle line through its own centre
        frozenset(("w2", "axle")): {"types": ["CONCENTRIC"],
                                    "axis": (wheels["w2"][:3, 3], spin),
                                    "mates": []},
        frozenset(("w3", "axle")): {"types": [], "axis": None, "mates": []},
        frozenset(("w4", "axle")): {"types": [], "axis": None, "mates": []},
    }
    directed = [{"parent": "axle", "child": w, "type": "revolute"}
                for w in ("w1", "w2", "w3", "w4")]
    _parent_of, edge_info = _config_parent_map(
        [*comps, pa], adjacency, _comp("base", np.eye(4)), directed)
    for w in ("w3", "w4"):
        ax = edge_info[(w, "axle")]["axis"]
        assert ax is not None, f"{w} did not inherit the wheel spin axis"
        # the inherited axis is parallel to the part's spin axis (sign-free)
        assert abs(abs(float(np.asarray(ax[1], float) @ [1, 0, 0])) - 1.0) < 1e-6


def test_a_copy_bolted_by_its_own_mates_does_not_take_its_twins_hinge(
        tmp_path):
    """One arm part used twice: one copy turns on a hinge, the other is
    bolted down by two holes and a face.  The bolted copy's own mates leave
    it no motion, so it stays fixed -- it is not a mate-less mirror copy."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter.export import build
    from sw2robot.exporter.state import (
        ComponentState,
        GraphState,
        MateEdge,
        MateGeo,
    )

    def comp(name, xyz, fixed=False):
        w = np.eye(4)
        w[:3, 3] = xyz
        return ComponentState(
            name=name, link_name=name.replace("-", "_"),
            part_path=f"C:/cad/{name.split('-')[0]}.SLDPRT",
            world=[float(x) for x in w.flatten()], fixed=fixed,
            sw_mass=0.05, sw_com=[0, 0, 0],
            sw_inertia=[1e-5, 0, 0, 1e-5, 0, 1e-5])

    def geo(kind, etype, p, owners):
        return MateGeo(type=kind, etypes=[etype, etype], points=[p, p],
                       dirs=[[0, 0, 1], [0, 0, 1]], radii=[0.004, 0.004],
                       owners=owners)

    def edge(a, b, mates):
        mates = mates + mates         # GetMates lists each mate per component
        return MateEdge(a=a, b=b, types=[m.type for m in mates],
                        axis_point=mates[0].points[0],
                        axis_dir=mates[0].dirs[0], mates=mates)

    hinge = edge("base-1", "arm-1", [
        geo("CONCENTRIC", 4, [0.0, 0.0, 0.0], ["base-1", "arm-1"]),
        geo("COINCIDENT", 3, [0.0, 0.0, 0.0], ["base-1", "arm-1"])])
    bolted = edge("base-1", "arm-2", [
        geo("CONCENTRIC", 4, [0.1, 0.0, 0.0], ["base-1", "arm-2"]),
        geo("CONCENTRIC", 4, [0.12, 0.0, 0.0], ["base-1", "arm-2"]),
        geo("COINCIDENT", 3, [0.1, 0.0, 0.0], ["base-1", "arm-2"])])
    graph = GraphState(
        robot_name="arms", source_assembly="arms.SLDASM",
        components=[comp("base-1", [0, 0, 0], fixed=True),
                    comp("arm-1", [0, 0, 0]), comp("arm-2", [0.1, 0, 0])],
        edges=[hinge, bolted], ground=["base-1"])
    graph.save(str(tmp_path / "graph.json"))

    build(str(tmp_path), check_geometry=False)

    root = ET.parse(tmp_path / "urdf" / "arms.urdf").getroot()
    types = {j.find("child").get("link"): j.get("type")
             for j in root.findall("joint")}
    assert types == {"arm_1": "revolute", "arm_2": "fixed"}
