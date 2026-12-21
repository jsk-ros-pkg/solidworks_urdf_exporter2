"""The ROS 2 package's loop-closure relay closes the cut hinge whatever the
URDF's root.

build() gives each closure's ``point`` and ``axis`` in the base link's
frame; the relay reads them from the URDF's root.  Under ``world_link:`` the
root is a link of its own, offset from the base link, and the export may
move the base link's frame onto its mesh (re-centring) or fold it into the
root (merge fixed links).  The shipped ``loop_closures.yaml`` has to agree
with the shipped URDF in every case."""
import numpy as np
import pytest
import trimesh
import yaml
from test_loop_closure_fold import _relay
from test_loop_mimic import _comp, _graph, _hinge_z

from sw2robot.exporter.pipeline import normal_output
from sw2robot.exporter.ros_export import build_ros_description
from sw2robot.exporter.state import CoordinateSystemState

# a four-bar on a plate 74 mm above the CAD origin: ground A-D, crank A-B,
# coupler B-C, rocker D-C (m)
_LIFT = np.array([0.0, 0.074, 0.0])
_A, _B, _C, _D = (np.array(p, float) + _LIFT for p in
                  ((0, 0, 0), (0.4, 0.4, 0), (1.2, 0.7, 0), (1.5, 0, 0)))
_BASE = np.array([0.075, 0.0, 0.0]) + _LIFT
# the base mesh sits well off the base part's frame
_MESH_CENTRE = {"base": (0.5, 0.2, 0.0), "crank": (0.2, 0.2, 0.0),
                "coupler": (0.4, 0.15, 0.0), "rocker": (-0.15, 0.35, 0.0)}
# base_footprint on the floor under the plate, Z along the CAD's +Y
_FOOTPRINT = [1, 0, 0, 0.075,
              0, 0, 1, 0,
              0, -1, 0, 0,
              0, 0, 0, 1]


def _four_bar():
    comps = [_comp("base", _BASE, fixed=True), _comp("crank", _A),
             _comp("coupler", _B), _comp("rocker", _D)]
    for comp in comps:
        comp.mesh_file = f"meshes/{comp.link_name}.stl"
    edges = [_hinge_z("base", "crank", _A), _hinge_z("crank", "coupler", _B),
             _hinge_z("coupler", "rocker", _C), _hinge_z("rocker", "base", _D)]
    graph = _graph(comps, edges, ground=["base"])
    graph.coordinate_systems = [CoordinateSystemState(
        name="base_footprint",
        document_from_frame=[float(x) for x in _FOOTPRINT])]
    return graph


def _package(tmp_path, world_link, merge_fixed):
    """The ROS 2 package of the four-bar, as build() makes it."""
    pkg_dir = tmp_path / "rig"
    (pkg_dir / "meshes").mkdir(parents=True)
    (pkg_dir / "urdf").mkdir()
    for name, centre in _MESH_CENTRE.items():
        box = trimesh.creation.box(
            (0.05, 0.05, 0.05),
            transform=trimesh.transformations.translation_matrix(centre))
        box.export(pkg_dir / "meshes" / f"{name}.stl")
    config = {} if world_link is None else {"world_link": world_link}
    urdf_path = pkg_dir / "urdf" / "rig.urdf"
    out = normal_output(_four_bar(), config, urdf_path=str(urdf_path),
                        meshes_dir=str(pkg_dir / "meshes"))
    urdf_path.write_text(out.urdf, encoding="utf-8")
    files = dict(build_ros_description(str(pkg_dir), "rig", ros_version=2,
                                       loop_closures=out.closures,
                                       merge_fixed=merge_fixed))
    pkg = "rig_description"
    return (files[f"{pkg}/urdf/{pkg}.urdf"].decode("utf-8"),
            yaml.safe_load(files[f"{pkg}/config/loop_closures.yaml"]),
            files[f"{pkg}/scripts/loop_closure_relay.py"].decode("utf-8"))


@pytest.mark.parametrize("merge_fixed", [False, True])
@pytest.mark.parametrize("world_link", [None, True, "base_footprint"])
def test_relay_closes_the_hinge_whatever_the_root(tmp_path, monkeypatch,
                                                  world_link, merge_fixed):
    urdf, cfg, relay = _package(tmp_path, world_link, merge_fixed)
    node_cls, published, joint_state = _relay(monkeypatch, tmp_path, urdf,
                                              cfg, relay)
    node = node_cls()
    names = ["base__crank", "crank__coupler", "base__rocker"]
    for angle in (0.0, 0.5):
        msg = joint_state()
        msg.name = names
        msg.position = [angle, 0.0, 0.0]
        node._cb(msg)
    q = dict(zip(published[-1].name, published[-1].position))
    assert abs(q["base__rocker"]) > 0.1 and abs(q["crank__coupler"]) > 0.1
    # the cut hinge C as the coupler and the rocker carry it: their link
    # frames are their parts' frames, at B and D, unturned
    on_coupler = node.fk.world("coupler", q) @ np.append(_C - _B, 1.0)
    on_rocker = node.fk.world("rocker", q) @ np.append(_C - _D, 1.0)
    assert np.linalg.norm(on_coupler[:3] - on_rocker[:3]) < 1e-6
