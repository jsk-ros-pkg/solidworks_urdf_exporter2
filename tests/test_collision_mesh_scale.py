"""Regression tests for URDF visual mesh scale in collision fitting."""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import trimesh

from sw2robot.exporter.collision_fit import FitError, link_mesh


@pytest.mark.parametrize("scale", ["0 1 1", "1 0 1", "1 1 -0"])
def test_link_mesh_rejects_zero_scale(scale):
    package = Path(__file__).resolve().parents[1] / "examples" / "fingertip"
    root = ET.fromstring(f"""
        <robot name="fingertip">
          <link name="front">
            <visual><geometry>
              <mesh filename="../meshes/fingertip_front_2.3dxml" scale="{scale}"/>
            </geometry></visual>
          </link>
        </robot>
    """)

    with pytest.raises(FitError, match="link 'front': mesh scale must be nonzero"):
        link_mesh(root, str(package), "front")


@pytest.mark.parametrize(("scale", "expected_bounds"), [
    ("0.001 0.002 0.003", [[1, 2, 3], [1.4, 2.1, 3.9]]),
    ("-0.001 0.002 0.003", [[1, 1.9, 3], [1.4, 2, 3.9]]),
])
def test_link_mesh_applies_stl_scale_before_visual_origin(tmp_path, scale, expected_bounds):
    mesh = trimesh.creation.box(extents=(100, 200, 300))
    mesh.apply_translation((50, -100, 150))
    (tmp_path / "urdf").mkdir()
    mesh.export(tmp_path / "urdf" / "box.stl")
    root = ET.fromstring(f"""
        <robot name="synthetic">
          <link name="base">
            <visual>
              <origin xyz="1 2 3" rpy="0 0 1.5707963267948966"/>
              <geometry><mesh filename="box.stl" scale="{scale}"/></geometry>
            </visual>
          </link>
        </robot>
    """)

    scaled_mesh = link_mesh(root, str(tmp_path), "base")
    assert scaled_mesh.bounds == pytest.approx(np.asarray(expected_bounds))
    assert scaled_mesh.volume == pytest.approx(0.036)

