"""A URDF ``<mesh scale>`` is part of the mesh's shape everywhere.

The same small robot is written twice: once with mesh files in millimetres
and ``scale`` on each ``<mesh>``, once with files already holding the scaled
vertices and no ``scale``.  Every export must put the same geometry in the
same place for both.
"""
import io
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import trimesh

from sw2robot.exporter.geometry import urdf_origin_matrix
from sw2robot.exporter.ros_export import (
    MeshScaleError,
    build_ros_description,
    collision_preview_glbs,
)

# link -> (box extents in the file's units, box offset, mesh scale, origin)
_PARTS = {
    "base": ((240, 30, 20), (20, 0, 0), (0.001, 0.001, 0.001),
             "0.1 0 0", "0 0 0"),
    "plate": ((60, 40, 10), (15, 5, 0), (0.001, 0.001, 0.001),
              "0.02 0.01 0", "0 0 0.3"),
    "arm": ((100, 20, 30), (40, 10, 5), (0.002, 0.001, 0.0005),
            "0 0.05 0.01", "0.4 0.2 0.7"),
    "hand": ((30, 50, 20), (10, 20, 0), (0.001, -0.001, 0.001),
             "0.01 0 0.02", "0 0 0.5"),
}


def _write_pkg(root, scaled):
    """A package whose meshes are in mm with ``scale`` (``scaled``), or in
    metres with the scale already applied to the file."""
    (root / "meshes").mkdir(parents=True)
    (root / "urdf").mkdir()
    links = []
    for name, (extents, offset, scale, xyz, rpy) in _PARTS.items():
        box = trimesh.creation.box(extents=extents)
        box.apply_translation(offset)
        if not scaled:
            box.apply_transform(np.diag([*scale, 1.0]))   # faces stay outward
        box.export(root / "meshes" / f"{name}.stl")
        attr = f' scale="{" ".join(map(str, scale))}"' if scaled else ""
        block = (f'<origin xyz="{xyz}" rpy="{rpy}"/><geometry>'
                 f'<mesh filename="../meshes/{name}.stl"{attr}/></geometry>')
        links.append(f'<link name="{name}"><visual>{block}</visual>'
                     f'<collision>{block}</collision></link>')
    joints = """
      <joint name="mount" type="fixed"><origin xyz="0.2 0 0"/>
        <parent link="base"/><child link="plate"/></joint>
      <joint name="swing" type="revolute"><origin xyz="0 0.1 0.05"/>
        <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
        <limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
      <joint name="grip" type="fixed"><origin xyz="0.1 0 0" rpy="0 0 0.2"/>
        <parent link="arm"/><child link="hand"/></joint>"""
    text = f'<?xml version="1.0"?>\n<robot name="r">{"".join(links)}{joints}</robot>\n'
    with open(root / "urdf" / "r.urdf", "w", encoding="utf-8",
              newline="\n") as f:
        f.write(text)
    return str(root)


@pytest.fixture
def pkgs(tmp_path):
    return (_write_pkg(tmp_path / "mm", scaled=True),
            _write_pkg(tmp_path / "m", scaled=False))


def _world_shapes(files, context):
    """``{link: world AABB (2x3)}`` of every ``context`` geometry, placed
    through the joints at zero and each block's origin and mesh scale."""
    root = ET.fromstring(next(d for n, d in files.items() if n.endswith(".urdf")))
    parent = {j.find("child").get("link"): (j.find("parent").get("link"),
                                            urdf_origin_matrix(j.find("origin")))
              for j in root.findall("joint")}

    def world(link):
        if link not in parent:
            return np.eye(4)
        up, origin = parent[link]
        return world(up) @ origin

    out = {}
    for link in root.findall("link"):
        pts = []
        for block in link.findall(context):
            geo = block.find("geometry")[0]
            if geo.tag == "mesh":
                ref = geo.get("filename").rsplit("/meshes/", 1)[1]
                data = next(d for n, d in files.items() if n.endswith("/" + ref))
                shape = trimesh.load(io.BytesIO(data), file_type="stl",
                                     force="mesh")
                assert shape.volume > 0, (link.get("name"), "faces inward")
                scale = [float(s) for s in geo.get("scale", "1 1 1").split()]
                shape.apply_transform(np.diag([*scale, 1.0]))
            elif geo.tag == "box":
                shape = trimesh.creation.box(
                    extents=[float(v) for v in geo.get("size").split()])
            elif geo.tag == "cylinder":
                shape = trimesh.creation.cylinder(
                    radius=float(geo.get("radius")),
                    height=float(geo.get("length")))
            else:
                shape = trimesh.creation.icosphere(
                    radius=float(geo.get("radius")))
            shape.apply_transform(world(link.get("name"))
                                  @ urdf_origin_matrix(block.find("origin")))
            pts.append(shape.vertices)
        if pts:
            v = np.vstack(pts)
            out[link.get("name")] = np.array([v.min(0), v.max(0)])
    return out


def _same_world(a, b, context, atol=1e-6):
    wa, wb = _world_shapes(a, context), _world_shapes(b, context)
    assert wa.keys() == wb.keys()
    for link in wa:
        assert np.allclose(wa[link], wb[link], atol=atol), (context, link,
                                                            wa[link], wb[link])


def _joint_xyz(files, name):
    root = ET.fromstring(next(d for n, d in files.items() if n.endswith(".urdf")))
    joint = next(j for j in root.findall("joint") if j.get("name") == name)
    return urdf_origin_matrix(joint.find("origin"))


_STL = (("visual", "stl"), ("collision", "stl"))


@pytest.mark.parametrize("merge_fixed", [False, True])
@pytest.mark.parametrize("zero_origins", [True, False])
def test_millimetres_with_scale_export_like_metres(pkgs, merge_fixed,
                                                   zero_origins):
    mm, m = (dict(build_ros_description(p, "r", ctx_fmt=_STL,
                                        merge_fixed=merge_fixed,
                                        zero_origins=zero_origins,
                                        ros_version=2))
             for p in pkgs)
    for context in ("visual", "collision"):
        _same_world(mm, m, context)
    if not merge_fixed:
        # the fixed plate is re-centred on its scaled mesh, not the mm one
        assert np.allclose(_joint_xyz(mm, "mount"), _joint_xyz(m, "mount"),
                           atol=1e-9)
    # the TF marker scale and the RViz view measure the scaled meshes
    rviz = sorted(n for n in m if n.endswith(".rviz"))
    assert rviz and [mm[n] for n in rviz] == [m[n] for n in rviz]


def test_combined_link_meshes_keep_the_scale(pkgs):
    mm, m = (dict(build_ros_description(p, "r", ctx_fmt=_STL,
                                        combine_link_meshes=True,
                                        merge_fixed=True))
             for p in pkgs)
    for context in ("visual", "collision"):
        _same_world(mm, m, context)


@pytest.mark.parametrize("mode", ["hull", "box", "cylinder", "sphere",
                                  "primitive"])
def test_collision_modes_fit_the_scaled_mesh(pkgs, mode):
    from sw2robot.exporter.ros_export import skrobot_primitive_available
    if mode != "hull" and not skrobot_primitive_available():
        pytest.skip("scikit-robot without primitive fitting")
    mm, m = (dict(build_ros_description(p, "r", ctx_fmt=_STL, collision=mode))
             for p in pkgs)
    # a fit voxelises the mesh: allow a fraction of a millimetre
    _same_world(mm, m, "collision", atol=5e-4)
    if mode == "box":
        root = ET.fromstring(next(d for n, d in mm.items() if n.endswith(".urdf")))
        size = next(link for link in root.findall("link")
                    if link.get("name") == "base").find("collision/geometry/box")
        assert max(map(float, size.get("size").split())) < 1.0


@pytest.mark.parametrize("mode", ["hull", "box"])
def test_collision_preview_uses_the_scale(pkgs, mode):
    from sw2robot.exporter.ros_export import skrobot_primitive_available
    if mode != "hull" and not skrobot_primitive_available():
        pytest.skip("scikit-robot without primitive fitting")
    bounds = []
    for p in pkgs:
        rels = collision_preview_glbs(p, "r", mode=mode)
        got = {}
        for link, rel in rels.items():
            scene = trimesh.load(f"{p}/{rel}", file_type="glb")
            got[link] = scene.bounds
        bounds.append(got)
    assert bounds[0].keys() == bounds[1].keys() == set(_PARTS)
    for link in _PARTS:
        assert np.allclose(bounds[0][link], bounds[1][link], atol=5e-4), link


def test_mujoco_package_places_the_scaled_mesh(pkgs, tmp_path):
    mujoco = pytest.importorskip("mujoco")
    from sw2robot.exporter.mjcf_export import write_mjcf_package

    boxes = []
    for i, p in enumerate(pkgs):
        out = write_mjcf_package(p, "r", str(tmp_path / f"mj{i}"))
        xml = next(Path(out).rglob("*.xml"))
        model = mujoco.MjModel.from_xml_path(str(xml))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        rows = []
        for g in range(model.ngeom):
            centre = data.geom_xpos[g] + data.geom_xmat[g].reshape(3, 3) \
                @ model.geom_aabb[g][:3]
            rows.append(np.round(centre, 5).tolist())
        boxes.append(sorted(rows))
    assert np.allclose(boxes[0], boxes[1], atol=1e-5)


@pytest.mark.parametrize("scale", ["abc", "1 1", "0 1 1", "1 nan 1"])
def test_bad_scale_is_a_clear_error(pkgs, scale):
    mm = pkgs[0]
    path = f"{mm}/urdf/r.urdf"
    with open(path, encoding="utf-8") as f:
        text = f.read().replace('scale="0.001 0.001 0.001"', f'scale="{scale}"')
    with pytest.raises(MeshScaleError, match="mesh scale must"):
        build_ros_description(mm, "r", ctx_fmt=_STL, urdf_text=text)
