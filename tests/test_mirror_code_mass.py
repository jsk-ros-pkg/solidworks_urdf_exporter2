"""A ``mirror_limbs:`` copy of a part written in code with ``mass=`` weighs
what its source weighs: the code's ``mass=`` is what the CAD gives, so a
copy keeps it, and a config ``masses:`` row still holds as before."""
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh
import yaml

from sw2robot.exporter.export import build
from sw2robot.exporter.graph_builder import GraphBuilder


def _pose(xyz):
    T = np.eye(4)
    T[:3, 3] = xyz
    return T


def _package(tmp_path):
    g = GraphBuilder("half", unit="m", cad="trimesh")
    g.add_part("base", trimesh.creation.box(extents=[0.1, 0.1, 0.1]),
               fixed=True, density=1000)
    g.add_part("arm", trimesh.creation.box(extents=[0.02, 0.02, 0.1]),
               pose=_pose([0, -0.1, 0]), mass=0.3)
    g.add_part("plate", trimesh.creation.box(extents=[0.02, 0.02, 0.08]),
               pose=_pose([0, -0.1, -0.1]), mass=0.2)
    g.add_joint("base", "arm", "revolute", axis_dir=[0, 1, 0],
                axis_point=[0, -0.1, 0.05], lower=-1.0, upper=1.0)
    g.add_joint("arm", "plate", "revolute", axis_dir=[0, 1, 0],
                axis_point=[0, -0.1, -0.05], lower=-1.0, upper=1.0)
    return g.write(str(tmp_path))


def _masses(pkg, cfg, tmp_path):
    path = tmp_path / "cfg.yaml"
    with open(path, "w", newline="\n") as f:
        yaml.safe_dump(cfg, f)
    root = ET.parse(build(pkg, config_path=str(path))).getroot()
    return {link.get("name"): float(link.find("inertial/mass").get("value"))
            for link in root.iter("link") if link.find("inertial") is not None}


MIRROR = [{"root": "arm", "plane": "xz", "prefix": "left_"}]


def test_mirrored_copy_keeps_the_code_mass(tmp_path):
    pkg = _package(tmp_path)
    m = _masses(pkg, {"mirror_limbs": MIRROR}, tmp_path)
    assert m["arm"] == m["left_arm"] == pytest.approx(0.3)
    assert m["plate"] == m["left_plate"] == pytest.approx(0.2)


def test_config_mass_on_source_is_taken_by_copy_code_mass_kept(tmp_path):
    pkg = _package(tmp_path)
    m = _masses(pkg, {"mirror_limbs": MIRROR, "masses": {"arm": 0.5}},
                tmp_path)
    assert m["arm"] == pytest.approx(0.5)
    # the copy takes its source's `masses:` row; the plate, with none,
    # keeps the code's mass= on both sides
    assert m["arm"] == m["left_arm"] == pytest.approx(0.5)
    assert m["plate"] == m["left_plate"] == pytest.approx(0.2)
