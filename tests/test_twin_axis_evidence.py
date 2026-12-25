"""An axis-less joint keeps the +Z default unless its same-part twin got an
axis from the CAD.

Two instances of one part, neither with a mate axis: a planar joint on one
twin (its normal is an invented +Z) or an ``axis_dir`` written on it used to
count as "the twin resolved an axis", so the other twin's revolute was built
fixed.  Each joint must get the type its row asks for.
"""
import itertools

import numpy as np
import pytest

from sw2robot.exporter.joint_types import URDF_JOINT_TYPES, takes_axis
from sw2robot.exporter.model import Component, _config_parent_map


def _comp(name, part=None, xyz=(0, 0, 0), fastener=False):
    w = np.eye(4)
    w[:3, 3] = xyz
    return Component(name=name, link_name=name, part_path=part,
                     is_subassembly=False, world=w, fixed=False, dof=0,
                     is_fastener=fastener)


def _build(t1, t2, order, adjacency=None, extra=None, fastener=True):
    comps = [_comp("base"),
             _comp("plate_1", "plate.sldprt", (0.1, 0, 0), fastener),
             _comp("plate_2", "plate.sldprt", (0.2, 0, 0), fastener)]
    rows = [{"parent": "base", "child": "plate_1", "type": t1},
            {"parent": "base", "child": "plate_2", "type": t2,
             **(extra or {})}]
    if order:
        rows.reverse()
    return _config_parent_map(comps, adjacency or {}, comps[0], rows)[1]


@pytest.mark.parametrize("order", [False, True])
@pytest.mark.parametrize("t1,t2", list(itertools.product(URDF_JOINT_TYPES,
                                                         repeat=2)))
def test_each_twin_gets_its_row_type(t1, t2, order):
    edge = _build(t1, t2, order)
    for child, t in (("plate_1", t1), ("plate_2", t2)):
        info = edge[(child, "base")]
        assert info["type"] == t
        if takes_axis(t):
            assert info["axis"] is not None, (child, t1, t2)


def test_axis_dir_on_twin_is_no_cad_evidence():
    edge = _build("revolute", "revolute", False,
                  extra={"axis_dir": [1, 0, 0]})
    np.testing.assert_allclose(edge[("plate_1", "base")]["axis"][1],
                               [0, 0, 1])


def test_cad_axis_on_twin_keeps_the_other_axisless():
    axis = (np.array([0.2, 0, 0]), np.array([1.0, 0, 0]))
    adjacency = {frozenset(("base", "plate_2")):
                 {"types": ["CONCENTRIC"], "axis": axis, "mates": []}}
    edge = _build("revolute", "revolute", False, adjacency)
    assert edge[("plate_2", "base")]["axis"] is not None
    assert edge[("plate_1", "base")]["axis"] is None


_CAD_AXIS = {frozenset(("base", "plate_2")):
             {"types": ["CONCENTRIC"],
              "axis": (np.array([0.2, 0, 0]), np.array([1.0, 0, 0])),
              "mates": []}}


@pytest.mark.parametrize("own_axis_dir", [False, True])
@pytest.mark.parametrize("order", [False, True])
@pytest.mark.parametrize("t2", URDF_JOINT_TYPES)
def test_cad_axis_on_twin_decides_alike_for_every_twin_type(t2, order,
                                                            own_axis_dir):
    # whether the CAD gave plate_2 an axis is a fact of its mates: neither
    # its row type nor an axis_dir written on it changes what plate_1 gets
    extra = {"axis_dir": [0, 1, 0]} if own_axis_dir else None
    edge = _build("revolute", t2, order, _CAD_AXIS, extra)
    assert edge[("plate_2", "base")]["type"] == t2
    plate_1 = edge[("plate_1", "base")]
    assert plate_1["type"] == "revolute"
    assert plate_1["axis"] is None
    assert not plate_1.get("axis_defaulted")


@pytest.mark.parametrize("order", [False, True])
@pytest.mark.parametrize("t2", URDF_JOINT_TYPES)
def test_twin_lends_its_cad_axis_whatever_its_type(t2, order):
    # a part that is no fastener takes its twin's CAD axis
    # (_mirror_axis_fallback), also when the twin's row is floating
    edge = _build("revolute", t2, order, _CAD_AXIS, fastener=False)
    plate_1 = edge[("plate_1", "base")]
    assert plate_1["type"] == "revolute"
    assert plate_1.get("mirrored_axis")
    np.testing.assert_allclose(plate_1["axis"][0], [0.1, 0, 0])
    np.testing.assert_allclose(plate_1["axis"][1], [1, 0, 0])


def test_axis_inherited_from_a_twin_counts_as_from_the_cad():
    from sw2robot.exporter.modelparts.config_tree import _cad_gave_axis

    assert _cad_gave_axis({}, {"axis": (np.zeros(3), np.array([0, 0, 1.0])),
                               "mirrored_axis": True})
    assert not _cad_gave_axis({}, {"axis": (np.zeros(3),
                                            np.array([0, 0, 1.0]))})


def test_own_mates_are_no_twin_evidence():
    # plate_2's pair names a CAD reference axis, which a slide does not
    # read: the row keeps no axis, and its own mates must not count as a
    # twin's, so it still gets the +Z default
    adjacency = {frozenset(("base", "plate_2")): {
        "types": [], "axis": None, "mates": [],
        "reference_axis": {"axis": (np.array([0.2, 0, 0]),
                                    np.array([1.0, 0, 0]))}}}
    edge = _build("fixed", "prismatic", False, adjacency)
    plate_2 = edge[("plate_2", "base")]
    assert plate_2.get("axis_defaulted")
    np.testing.assert_allclose(plate_2["axis"][1], [0, 0, 1])
