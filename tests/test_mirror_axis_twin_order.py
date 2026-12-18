"""A mirrored joint's axis sign must not depend on which other sub-assemblies
are expanded.

The mirror fallback gives an axis-less child the axis of its same-part twins
when they agree up to sign, and takes the sign of the first twin.  The twins
used to come in the order the tree met them, so keeping an unrelated
sub-assembly whole (its twins gone) or meeting it first turned the joint
around.  The nearest twin -- the one in the same instance -- now comes first.
Twins that turn about different lines of the part leave the copy alone.
"""

import numpy as np

from sw2robot.exporter.model import Component, _mirror_axis_fallback

PART = "collar.SLDPRT"


def _comp(name, part_path=PART):
    return Component(name=name, link_name=name.replace("/", "__"),
                     part_path=part_path, is_subassembly=False,
                     world=np.eye(4), fixed=False, dof=0)


def _axis(d):
    return (np.zeros(3), np.asarray(d, float))


def _edge_info(order):
    """Edge records for the orphan and its twins, inserted in ``order``."""
    records = {
        # the orphan: same part, its own edge gave no axis
        "orphan": (("gripper-1/collar-2", "gripper-1/base-1"),
                   {"type": "fixed", "axis": None}),
        # its twin in the same gripper turns about +Z
        "near": (("gripper-1/collar-1", "gripper-1/base-1"),
                 {"type": "revolute", "axis": _axis([0, 0, 1])}),
        # a twin in another sub-assembly was mated the other way round
        "far": (("wrist-1/collar-1", "wrist-1/base-1"),
                {"type": "revolute", "axis": _axis([0, 0, -1])}),
    }
    return {records[k][0]: dict(records[k][1]) for k in order}


def _orphan_axis(order):
    comps = [_comp(n) for n in ("gripper-1/collar-2", "gripper-1/collar-1",
                                "wrist-1/collar-1")]
    comps += [_comp(n, "base.SLDPRT") for n in ("gripper-1/base-1",
                                                "wrist-1/base-1")]
    keep = {c.name for c in comps}
    info = _edge_info(order)
    info = {k: v for k, v in info.items() if k[0] in keep}
    _mirror_axis_fallback(comps, info, inherit_type=True)
    rec = info[("gripper-1/collar-2", "gripper-1/base-1")]
    return np.asarray(rec["axis"][1], float), rec["type"]


def test_the_nearest_twin_gives_the_sign_whatever_the_order():
    for order in (("far", "near", "orphan"), ("near", "far", "orphan"),
                  ("orphan", "far", "near")):
        axis, jtype = _orphan_axis(order)
        np.testing.assert_allclose(axis, [0, 0, 1], atol=1e-12)
        assert jtype == "revolute"


def test_dropping_a_far_twin_keeps_the_sign():
    # the other sub-assembly kept whole: its twin is no longer a component
    comps = [_comp("gripper-1/collar-2"), _comp("gripper-1/collar-1"),
             _comp("gripper-1/base-1", "base.SLDPRT")]
    info = _edge_info(("far", "near", "orphan"))
    info.pop(("wrist-1/collar-1", "wrist-1/base-1"))
    _mirror_axis_fallback(comps, info, inherit_type=True)
    axis = info[("gripper-1/collar-2", "gripper-1/base-1")]["axis"][1]
    np.testing.assert_allclose(np.asarray(axis, float), [0, 0, 1],
                               atol=1e-12)


def test_twins_turning_about_different_lines_leave_the_copy_fixed():
    # both twins turn about Z, but one through the part origin and the other
    # 50 mm away: the same part hinged at either end says nothing about
    # which line this copy turns about
    comps = [_comp(n) for n in ("gripper-1/collar-2", "gripper-1/collar-1",
                                "wrist-1/collar-1")]
    comps += [_comp(n, "base.SLDPRT") for n in ("gripper-1/base-1",
                                                "wrist-1/base-1")]
    info = _edge_info(("near", "far", "orphan"))
    info[("wrist-1/collar-1", "wrist-1/base-1")]["axis"] = (
        np.array([0.05, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    _mirror_axis_fallback(comps, info, inherit_type=True)
    rec = info[("gripper-1/collar-2", "gripper-1/base-1")]
    assert rec["axis"] is None
    assert rec["type"] == "fixed"


def test_twin_slides_on_parallel_lines_still_lend_their_axis():
    # a slide's position does not matter, only its direction
    comps = [_comp(n) for n in ("gripper-1/collar-2", "gripper-1/collar-1",
                                "wrist-1/collar-1")]
    comps += [_comp(n, "base.SLDPRT") for n in ("gripper-1/base-1",
                                                "wrist-1/base-1")]
    info = _edge_info(("near", "far", "orphan"))
    for key, point in ((("gripper-1/collar-1", "gripper-1/base-1"), 0.0),
                       (("wrist-1/collar-1", "wrist-1/base-1"), 0.05)):
        info[key]["type"] = "prismatic"
        info[key]["axis"] = (np.array([point, 0.0, 0.0]),
                             np.array([0.0, 0.0, 1.0]))
    _mirror_axis_fallback(comps, info, inherit_type=True)
    rec = info[("gripper-1/collar-2", "gripper-1/base-1")]
    assert rec["type"] == "prismatic"
    np.testing.assert_allclose(np.asarray(rec["axis"][1], float), [0, 0, 1],
                               atol=1e-12)
