"""A mirrored limb has the frames the CAD puts on the limb it copies.

A named coordinate system (a camera's frame, a tool tip) is a frame link of
its own in the URDF.  The links and joints of a limb were copied and these
were not, so the generated hand had no tool tip.
"""
import numpy as np
import pytest
from test_coordinate_system_links import _eye, _frame, _graph, _parts, _xlate

from sw2robot.exporter.limb_mirror import PLANES, link_anchors, origin_matrix
from sw2robot.exporter.model import build_model

PREFIX = "gen_"
CONFIG_PORT = {"name": "plug", "parent": "arm", "xyz": [0.0, 0.0, 0.05]}


def _tip():
    """A frame off every axis, so that no sign goes unnoticed."""
    tip = np.asarray(_xlate(0.03, 0.02, 0.1), float).reshape(4, 4).copy()
    tip[:3, :3] = origin_matrix([0, 0, 0], [0.3, -0.5, 0.8])[:3, :3]
    return tip


def _build(plane="xz", **spec):
    comps = _parts(("base", _eye(), "base.SLDPRT"),
                   ("arm", _xlate(0.1, -0.2, 0.3), "arm.SLDPRT"))
    for c in comps:
        c.sw_mass, c.sw_com = 1.0, [0, 0, 0]
        c.sw_inertia = [1, 0, 0, 1, 0, 1]
    graph = _graph(comps, part_coordinate_systems={
        "arm.SLDPRT": [_frame("tip", list(_tip().flatten()))],
        "base.SLDPRT": [_frame("imu", _xlate(0, 0, 0.1))]})
    return build_model(graph, config={
        "base": "base", "ports": [CONFIG_PORT],
        "joints": [{"parent": "base", "child": "arm", "type": "fixed"}],
        "mirror_limbs": [{"root": "arm", "plane": plane,
                          **(spec or {"prefix": PREFIX})}]})


def _worlds(model):
    anchors = link_anchors(model.joints, model.base_link)
    return {p.name: anchors[p.parent_link] @ origin_matrix(p.xyz, p.rpy)
            for p in model.ports}


@pytest.mark.parametrize("plane", sorted(PLANES))
def test_the_copy_has_the_mirrored_frame(plane, tmp_path):
    model = _build(plane)
    ports = {p.name: p for p in model.ports}
    # the base's frame is not on the limb; the config names its own ports
    assert set(ports) == {"tip", "imu", "plug", PREFIX + "tip"}
    assert ports[PREFIX + "tip"].parent_link == PREFIX + "arm"
    worlds = _worlds(model)
    M = np.diag([*PLANES[plane], 1.0])
    want, got = M @ worlds["tip"], worlds[PREFIX + "tip"]
    np.testing.assert_allclose(got[:3, 3], want[:3, 3], atol=1e-7)
    for axis in (0, 2):
        np.testing.assert_allclose(got[:3, axis], want[:3, axis], atol=1e-7)
    assert np.linalg.det(got[:3, :3]) == pytest.approx(1.0)


def test_a_rename_that_misses_the_frame_still_names_it_apart():
    names = [p.name for p in _build(rename={"arm": "leg"}).ports]
    assert sorted(names) == ["imu", "plug", "tip", "tip__mirrored"]
