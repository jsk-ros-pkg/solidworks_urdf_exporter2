"""An authored base inertial (``sw2urdf_compat``) follows the root keys.

``root_rpy`` / ``root_xyz`` / ``up_axis`` turn and shift the base link's
frame; the add-in's copied ``<inertial>`` was stated in the frame before,
so it has to be re-expressed like the visual -- giving what the SolidWorks
path, which maps through the visual origin, gives for the same values.
"""
import numpy as np
import pytest

from sw2robot.exporter.mass_model import link_inertial
from sw2robot.exporter.model import Component, build_tree

COM = [-0.014, 0.0, 0.007]
INERTIA = (0.0012, 0.0, 0.0, 0.0004, 0.0, 0.0013)


def _comp(name, xyz=(0, 0, 0)):
    w = np.eye(4)
    w[:3, 3] = xyz
    return Component(name=name, link_name=name, part_path=None,
                     is_subassembly=False, world=w, fixed=False, dof=0)


def _base_inertial(override, **root):
    base, arm = _comp("base"), _comp("arm", (0.1, 0.0, 0.0))
    if override:
        base.inertial_override = {"mass": 0.5, "com": list(COM),
                                  "inertia": INERTIA}
    else:
        base.sw_mass, base.sw_com, base.sw_inertia = 0.5, list(COM), INERTIA
    build_tree([base, arm], {}, base,
               directed=[{"parent": "base", "child": "arm",
                          "type": "fixed"}], **root)
    return link_inertial(base, None, None)


@pytest.mark.parametrize("root", [
    {"root_rpy": [0, 0, -1.5708]},
    {"root_xyz": [0, 0, -0.03]},
    {"up_axis": "z"},
    {"up_axis": "z", "root_rpy": [0.3, 0, 1.0], "root_xyz": [0.01, 0.02, 0]},
])
def test_authored_base_inertial_follows_root_keys(root):
    got = _base_inertial(True, **root)
    want = _base_inertial(False, **root)
    np.testing.assert_allclose(got["com"], want["com"], atol=1e-12)
    np.testing.assert_allclose(got["inertia"], want["inertia"], atol=1e-12)


def test_unturned_base_inertial_is_unchanged():
    got = _base_inertial(True)
    np.testing.assert_allclose(got["com"], COM, atol=1e-15)
    np.testing.assert_allclose(got["inertia"], INERTIA, atol=1e-15)
