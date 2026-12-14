"""OBJ + MTL mesh export: per-face colours as one MTL material each, an MTL
named after its mesh, and byte-reproducible output.  No SolidWorks needed --
the meshes are built in the test."""
import re

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

_RED = (230, 25, 25, 255)
_BLUE = (25, 25, 230, 128)


def _two_colour_box():
    """A 0.1 x 0.2 x 0.3 m box with its first 4 faces red, the rest
    half-transparent blue."""
    box = trimesh.creation.box(extents=(0.1, 0.2, 0.3))
    colours = np.tile(np.array(_BLUE, np.uint8), (len(box.faces), 1))
    colours[:4] = _RED
    box.visual = trimesh.visual.ColorVisuals(mesh=box, face_colors=colours)
    return box


def _write_stl_pkg(tmp_path, robot, sources):
    """A package whose links each reference one ``.stl`` source.  ``sources``
    is ``{link_name: relative_path_from_the_package_root}``."""
    (tmp_path / "urdf").mkdir()
    links = []
    for i, (link, rel) in enumerate(sources.items()):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        box = trimesh.creation.box(extents=(0.1 * (i + 1), 0.1, 0.1))
        path.write_bytes(box.export(file_type="stl"))
        links.append(
            f'  <link name="{link}"><visual><geometry>'
            f'<mesh filename="../{rel}"/></geometry></visual></link>\n')
    names = list(sources)
    joints = "".join(                   # one tree, as every exported URDF is
        f'  <joint name="{child}_joint" type="fixed"><parent link="{names[0]}"/>'
        f'<child link="{child}"/></joint>\n' for child in names[1:])
    (tmp_path / "urdf" / f"{robot}.urdf").write_text(
        f'<?xml version="1.0"?>\n<robot name="{robot}">\n{"".join(links)}'
        f'{joints}</robot>\n', encoding="utf-8")
    return str(tmp_path)


def test_two_colour_mesh_round_trips_through_obj_and_mtl(tmp_path):
    from sw2robot.exporter.ros_export import _mesh_to_obj_files

    box = _two_colour_box()
    obj, mtl = _mesh_to_obj_files(None, mesh=box.copy(), stem="part")

    text = obj.decode("utf-8")
    assert "\r" not in text
    assert text.splitlines()[0] == "mtllib part.mtl"
    assert re.findall(r"^usemtl (\S+)$", text, re.M) == [
        "part_1919E6_a50", "part_E61919"]

    mtl_text = mtl.decode("utf-8")
    assert "\r" not in mtl_text
    kd = re.findall(r"^Kd (.+)$", mtl_text, re.M)
    assert len(kd) == 2
    # Ka = Kd, Kd in sRGB 0-1, alpha in d
    assert re.findall(r"^Ka (.+)$", mtl_text, re.M) == kd
    assert kd[1] == "0.901961 0.098039 0.098039"
    assert re.findall(r"^d (.+)$", mtl_text, re.M) == ["0.501961", "1"]
    for field in ("Ks", "Ns", "illum"):
        assert len(re.findall(rf"^{field} ", mtl_text, re.M)) == 2

    (tmp_path / "part.obj").write_bytes(obj)
    (tmp_path / "part.mtl").write_bytes(mtl)
    back = trimesh.load(tmp_path / "part.obj", force="scene")
    assert sum(len(g.faces) for g in back.geometry.values()) == len(box.faces)
    assert np.allclose(back.bounds, box.bounds, atol=1e-6)

    again, mtl_again = _mesh_to_obj_files(None, mesh=box.copy(), stem="part")
    assert again == obj and mtl_again == mtl


def test_same_basename_meshes_keep_separate_mtl_files(tmp_path):
    from sw2robot.exporter.ros_export import OBJ_CTX_FMT, build_ros_description

    pkg_dir = _write_stl_pkg(tmp_path, "twin", {"a": "meshes/part.stl",
                                                "b": "other/part.stl"})
    files = dict(build_ros_description(pkg_dir, "twin", ctx_fmt=OBJ_CTX_FMT))

    meshes = sorted(a for a in files if a.startswith("twin_description/meshes/"))
    assert meshes == ["twin_description/meshes/part.mtl",
                      "twin_description/meshes/part.obj",
                      "twin_description/meshes/part_2.mtl",
                      "twin_description/meshes/part_2.obj"]
    for stem in ("part", "part_2"):
        obj = files[f"twin_description/meshes/{stem}.obj"].decode()
        assert obj.splitlines()[0] == f"mtllib {stem}.mtl"
        used = set(re.findall(r"^usemtl (\S+)$", obj, re.M))
        mtl = files[f"twin_description/meshes/{stem}.mtl"].decode()
        assert used == set(re.findall(r"^newmtl (\S+)$", mtl, re.M))
        assert all(name.startswith(f"{stem}_") for name in used)
    # the two sources have different sizes, so the files really differ
    assert files["twin_description/meshes/part.obj"] \
        != files["twin_description/meshes/part_2.obj"]
    # a second export is byte-identical (the mesh cache included)
    assert dict(build_ros_description(pkg_dir, "twin",
                                      ctx_fmt=OBJ_CTX_FMT)) == files


def test_obj_source_is_rewritten_with_its_own_mtl(tmp_path):
    """An ``.obj`` source is not shipped verbatim: its MTL must follow the
    naming rule and always be written next to it."""
    from sw2robot.exporter.ros_export import OBJ_CTX_FMT, build_ros_description

    (tmp_path / "urdf").mkdir()
    (tmp_path / "meshes").mkdir()
    box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    (tmp_path / "meshes" / "part.obj").write_text(box.export(file_type="obj"),
                                                  encoding="utf-8")
    (tmp_path / "urdf" / "r.urdf").write_text(
        '<?xml version="1.0"?>\n<robot name="r"><link name="a"><visual>'
        '<geometry><mesh filename="../meshes/part.obj"/></geometry></visual>'
        '</link></robot>\n', encoding="utf-8")
    files = dict(build_ros_description(str(tmp_path), "r", ctx_fmt=OBJ_CTX_FMT))
    obj = files["r_description/meshes/part.obj"].decode()
    assert obj.splitlines()[0] == "mtllib part.mtl"
    assert "r_description/meshes/part.mtl" in files


@pytest.mark.parametrize("definition", ["inline", "global", "shared_inline"])
def test_obj_visual_bakes_urdf_colour_into_mtl(tmp_path, definition):
    from xml.etree import ElementTree as ET

    from sw2robot.exporter.ros_export import OBJ_CTX_FMT, build_ros_description

    pkg_dir = _write_stl_pkg(tmp_path, "r", {"a": "meshes/part.stl"})
    urdf_path = tmp_path / "urdf" / "r.urdf"
    tree = ET.parse(urdf_path)
    visual = tree.find("link/visual")
    material = ET.SubElement(visual, "material", name="green")
    if definition == "global":
        material = ET.SubElement(tree.getroot(), "material", name="green")
    ET.SubElement(material, "color", rgba="0 1 0 0.6")
    if definition == "shared_inline":
        primitive = ET.SubElement(tree.find("link"), "visual")
        ET.SubElement(ET.SubElement(primitive, "geometry"), "box", size="1 1 1")
        ET.SubElement(primitive, "material", name="green")
    tree.write(urdf_path)

    files = dict(build_ros_description(pkg_dir, "r", ctx_fmt=OBJ_CTX_FMT))

    mtl = files["r_description/meshes/part.mtl"].decode().splitlines()
    assert "Kd 0 1 0" in mtl
    assert "d 0.6" in mtl
    exported = ET.fromstring(files["r_description/urdf/r_description.urdf"])
    assert exported.find("link/visual[1]/material") is None
    if definition == "shared_inline":
        assert exported.find("material[@name='green']/color").get("rgba") == "0 1 0 0.6"
        assert exported.find("link/visual[2]/material").get("name") == "green"


@pytest.mark.parametrize("definition", ["inline", "global"])
def test_obj_visual_keeps_the_texture_when_its_colour_goes_to_the_mtl(tmp_path, definition):
    from xml.etree import ElementTree as ET

    from sw2robot.exporter.ros_export import OBJ_CTX_FMT, build_ros_description

    pkg_dir = _write_stl_pkg(tmp_path, "r", {"a": "meshes/part.stl"})
    urdf_path = tmp_path / "urdf" / "r.urdf"
    tree = ET.parse(urdf_path)
    material = ET.SubElement(tree.find("link/visual"), "material", name="decal")
    if definition == "global":
        material = ET.SubElement(tree.getroot(), "material", name="decal")
    ET.SubElement(material, "color", rgba="0 1 0 1")
    ET.SubElement(material, "texture", filename="package://r/textures/decal.png")
    tree.write(urdf_path)

    files = dict(build_ros_description(pkg_dir, "r", ctx_fmt=OBJ_CTX_FMT))

    assert "Kd 0 1 0" in files["r_description/meshes/part.mtl"].decode().splitlines()
    exported = ET.fromstring(files["r_description/urdf/r_description.urdf"])
    kept = exported.find("link/visual/material")
    assert kept is not None and kept.get("name") == "decal"
    if definition == "inline":
        assert kept.find("color") is None
        assert kept.find("texture").get("filename") == "package://r/textures/decal.png"
    else:
        texture = exported.find("material[@name='decal']/texture")
        assert texture.get("filename") == "package://r/textures/decal.png"


def test_obj_visuals_drop_the_root_material_copy_nobody_references(tmp_path):
    from xml.etree import ElementTree as ET

    from sw2robot.exporter.ros_export import OBJ_CTX_FMT, build_ros_description

    pkg_dir = _write_stl_pkg(tmp_path, "r", {"a": "meshes/part.stl", "b": "meshes/other.stl"})
    urdf_path = tmp_path / "urdf" / "r.urdf"
    tree = ET.parse(urdf_path)
    first, second = tree.findall("link/visual")
    ET.SubElement(ET.SubElement(first, "material", name="green"), "color", rgba="0 1 0 1")
    ET.SubElement(second, "material", name="green")
    tree.write(urdf_path)

    files = dict(build_ros_description(pkg_dir, "r", ctx_fmt=OBJ_CTX_FMT))

    for mtl in ("part.mtl", "other.mtl"):
        assert "Kd 0 1 0" in files[f"r_description/meshes/{mtl}"].decode().splitlines()
    exported = ET.fromstring(files["r_description/urdf/r_description.urdf"])
    assert exported.findall("link/visual/material") == []
    assert exported.findall("material") == []
