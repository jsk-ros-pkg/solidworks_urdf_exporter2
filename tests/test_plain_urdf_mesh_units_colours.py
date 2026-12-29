"""A plain URDF's meshes are read one way by every export: a COLLADA file's
declared unit is part of its size, a COLLADA material's one colour converts
to OBJ, and a ``<material name=.../>`` reference colours a dae / glb mesh like
an inline colour.  The package is built in the test."""
import io
import re

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")


def _write_pkg(tmp_path):
    """``base`` uses a 200 x 100 x 50 mm COLLADA block (``<unit meter=0.001>``)
    as visual and collision, ``arm`` a green COLLADA box with no URDF
    material, ``plate`` an STL coloured by a reference to a robot-level
    ``blue``."""
    (tmp_path / "urdf").mkdir()
    (tmp_path / "meshes").mkdir()
    dae = trimesh.creation.box((200, 100, 50)).export(file_type="dae").decode()
    dae = re.sub(r"<unit[^>]*/>", "", dae).replace(
        "<asset>", '<asset><unit name="millimeter" meter="0.001"/>', 1)
    (tmp_path / "meshes" / "body_mm.dae").write_text(dae, encoding="utf-8")
    arm = trimesh.creation.box((0.1, 0.1, 0.1))
    arm.visual.face_colors = [0, 200, 0, 255]
    (tmp_path / "meshes" / "arm.dae").write_bytes(arm.export(file_type="dae"))
    (tmp_path / "meshes" / "plate.stl").write_bytes(
        trimesh.creation.box((0.1, 0.1, 0.1)).export(file_type="stl"))
    (tmp_path / "urdf" / "r.urdf").write_text(
        '<?xml version="1.0"?>\n<robot name="r">\n'
        '<material name="blue"><color rgba="0 0 1 1"/></material>\n'
        '<link name="base"><visual><geometry><mesh filename="../meshes/body_mm.dae"/>'
        '</geometry></visual><collision><geometry>'
        '<mesh filename="../meshes/body_mm.dae"/></geometry></collision></link>\n'
        '<link name="arm"><visual><geometry><mesh filename="../meshes/arm.dae"/>'
        '</geometry></visual></link>\n'
        '<link name="plate"><visual><geometry><mesh filename="../meshes/plate.stl"/>'
        '</geometry><material name="blue"/></visual></link>\n'
        '<joint name="j1" type="fixed"><parent link="base"/><child link="arm"/></joint>\n'
        '<joint name="j2" type="fixed"><parent link="base"/><child link="plate"/></joint>\n'
        '</robot>\n', encoding="utf-8", newline="\n")
    return str(tmp_path)


def test_collada_unit_is_kept_in_converted_meshes(tmp_path):
    from sw2robot.exporter.ros_export import build_ros_description

    pkg = _write_pkg(tmp_path)
    files = dict(build_ros_description(pkg, "r"))
    stl = trimesh.load(io.BytesIO(files["r_description/meshes/body_mm.stl"]),
                       file_type="stl")
    assert np.allclose(stl.extents, (0.2, 0.1, 0.05))

    files = dict(build_ros_description(pkg, "r", collision="box"))
    urdf = files["r_description/urdf/r_description.urdf"].decode()
    size = re.search(r'<box size="([^"]+)"', urdf).group(1)
    assert np.allclose([float(v) for v in size.split()], (0.2, 0.1, 0.05))


def test_collada_material_colour_converts_to_obj(tmp_path):
    from sw2robot.exporter.ros_export import OBJ_CTX_FMT, build_ros_description

    files = dict(build_ros_description(_write_pkg(tmp_path), "r",
                                       ctx_fmt=OBJ_CTX_FMT))
    mtl = files["r_description/meshes/arm.mtl"].decode()
    assert re.findall(r"^Kd (.+)$", mtl, re.M) == ["0 0.784314 0"]


@pytest.mark.parametrize("fmt", ["dae", "glb"])
def test_referenced_material_colours_the_mesh(tmp_path, fmt):
    from sw2robot.exporter.ros_export import build_ros_description

    files = dict(build_ros_description(_write_pkg(tmp_path), "r",
                                       ctx_fmt=(("visual", fmt), ("collision", "stl"))))
    mesh = trimesh.load(io.BytesIO(files[f"r_description/meshes/plate.{fmt}"]),
                        file_type=fmt, force="mesh")
    visual = mesh.visual
    colour = (visual.material.main_color if visual.kind == "texture"
              else visual.face_colors[0])
    assert list(colour[:3]) == [0, 0, 255]
