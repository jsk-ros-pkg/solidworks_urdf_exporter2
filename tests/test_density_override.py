"""A ``densities:`` override is density x the part's modelled volume.

For a SolidWorks part that volume is its SolidWorks mass over its material
density, so the override keeps the solid's centre of mass and scales its
inertia; no mesh is read.  Without SolidWorks mass properties the mesh is
used, and a mesh whose faces each keep their own vertices (what SolidWorks
exports) is merged before the watertight test instead of being replaced by
its convex hull.
"""

import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon
from skrobot.utils.inertia import link_inertial_from_mesh

from sw2robot.exporter.inertia import link_inertial, solidworks_solid_volume
from sw2robot.exporter.model import Component, RobotModel, build_model
from sw2robot.exporter.state import ComponentState, GraphState

SW_MASS = 2.0              # kg
SW_DENSITY = 1000.0        # kg/m^3 -> a 0.002 m^3 solid
NEW_DENSITY = 2500.0       # kg/m^3
SW_COM = [0.01, -0.02, 0.03]
SW_INERTIA = [0.2, 0.01, 0.0, 0.3, 0.0, 0.4]

# an L-shaped prism (m): not convex, so its hull is clearly heavier
L_OUTLINE = [(0, 0), (0.1, 0), (0.1, 0.02), (0.02, 0.02), (0.02, 0.1),
             (0, 0.1)]
L_HEIGHT = 0.02


def _component(**kw):
    base = {"name": "Part-1", "link_name": "base_link", "part_path": None,
            "is_subassembly": False, "world": np.eye(4), "fixed": True,
            "dof": 0, "density": SW_DENSITY, "sw_mass": SW_MASS,
            "sw_com": SW_COM, "sw_inertia": SW_INERTIA}
    base.update(kw)
    return Component(**base)


def _eye():
    return np.eye(4).flatten().tolist()


# ---------------------------------------------------------------- the volume
def test_volume_is_solidworks_mass_over_density():
    assert solidworks_solid_volume(_component()) == pytest.approx(
        SW_MASS / SW_DENSITY)


@pytest.mark.parametrize("kw", [
    {"sw_mass_overridden": True},          # a typed-in weight, not density x V
    {"mass_inherited_from": "src.SLDPRT"},  # computed from another density
    {"is_subassembly": True},
    {"density": None},
    {"sw_mass": None},
    {"density": 0.0},
])
def test_no_volume_when_mass_did_not_come_from_the_density(kw):
    assert solidworks_solid_volume(_component(**kw)) is None


def test_build_takes_the_volume_before_the_override_replaces_the_density():
    comps = [ComponentState(name="base", link_name="base", world=_eye(),
                            fixed=True, density=SW_DENSITY, sw_mass=SW_MASS,
                            sw_com=SW_COM, sw_inertia=SW_INERTIA)]
    config = {"base": "base", "densities": {"base": NEW_DENSITY}}
    graph = GraphState(robot_name="r", source_assembly="x.SLDASM",
                       components=comps)
    base = build_model(graph, config=config).components[0]
    assert base.density == NEW_DENSITY
    assert base.density_override is True
    assert base.sw_volume == pytest.approx(SW_MASS / SW_DENSITY)


# ---------------------------------------------------------------- the writer
def _write(tmp_path, comp, density=None):
    from sw2robot.exporter import urdf_writer

    model = RobotModel(name="demo", components=[comp], joints=[],
                       base_link=comp.link_name)
    out = tmp_path / "urdf" / "demo.urdf"
    urdf_writer.write_urdf(model, str(out), density=density)
    return out.read_text(encoding="utf-8"), ET.parse(out).getroot()


def test_override_is_density_times_solidworks_volume(tmp_path):
    comp = _component(sw_volume=SW_MASS / SW_DENSITY, density=NEW_DENSITY,
                      density_override=True)
    text, root = _write(tmp_path, comp)
    inertial = root.find("link/inertial")
    factor = NEW_DENSITY / SW_DENSITY
    assert float(inertial.find("mass").get("value")) == pytest.approx(
        SW_MASS * factor)
    com = [float(v) for v in inertial.find("origin").get("xyz").split()]
    assert np.allclose(com, SW_COM)
    inr = inertial.find("inertia")
    got = [float(inr.get(k)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz",
                                       "izz")]
    assert np.allclose(got, np.array(SW_INERTIA) * factor)
    assert 'inertia="solidworks_volume"' in text
    assert f'density="{NEW_DENSITY:g}"' in text


def test_override_without_a_volume_does_not_reuse_the_solidworks_mass(
        tmp_path):
    """A typed-in SolidWorks mass says nothing about the volume: with no mesh
    either, the writer has nothing to go on and emits the placeholder."""
    comp = _component(sw_mass_overridden=True, density=NEW_DENSITY,
                      density_override=True)
    text, root = _write(tmp_path, comp)
    assert 'inertia="placeholder"' in text


def _l_prism_unmerged(path):
    mesh = trimesh.creation.extrude_polygon(Polygon(L_OUTLINE), L_HEIGHT)
    volume = float(mesh.volume)
    hull_volume = float(mesh.convex_hull.volume)
    mesh.unmerge_vertices()          # each face its own vertices, as exported
    mesh.export(str(path))
    return volume, hull_volume


def test_mesh_fallback_merges_vertices_instead_of_taking_the_hull(tmp_path):
    path = tmp_path / "l.glb"
    volume, hull_volume = _l_prism_unmerged(path)
    assert not trimesh.load(str(path), force="mesh").is_watertight
    # scikit-robot alone sees an open mesh and takes the hull
    hull = link_inertial_from_mesh(str(path), [0, 0, 0], [0, 0, 0],
                                   density=NEW_DENSITY)
    assert hull["method"] == "hull"
    assert hull["mass"] == pytest.approx(hull_volume * NEW_DENSITY)
    info = link_inertial(str(path), [0, 0, 0], [0, 0, 0], density=NEW_DENSITY)
    assert info["method"] == "mesh"
    assert info["mass"] == pytest.approx(volume * NEW_DENSITY)


def test_open_mesh_still_reports_the_hull(tmp_path):
    mesh = trimesh.creation.extrude_polygon(Polygon(L_OUTLINE), L_HEIGHT)
    mesh.update_faces(np.arange(len(mesh.faces) - 1))   # punch a hole
    path = tmp_path / "open.glb"
    mesh.export(str(path))
    info = link_inertial(str(path), [0, 0, 0], [0, 0, 0], density=NEW_DENSITY)
    assert info["method"] == "hull"
