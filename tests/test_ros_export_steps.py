"""The steps of build_ros_description that decide something on their own."""
import xml.etree.ElementTree as ET

from sw2robot.exporter import ros_export as R


def test_mesh_names_casefold_only_for_combined_meshes():
    names = R._MeshNames(casefold=True)
    assert names.allocate("Base", "stl") == "Base.stl"
    assert names.allocate("base", "stl") == "base_2.stl"
    plain = R._MeshNames(casefold=False)
    assert plain.allocate("Base", "stl") == "Base.stl"
    assert plain.allocate("base", "stl") == "base.stl"
    assert plain.allocate("base", "stl") == "base_2.stl"


def test_mesh_names_obj_takes_its_mtl_name_too():
    names = R._MeshNames(casefold=False)
    assert names.allocate("arm", "obj") == "arm.obj"
    assert "arm.mtl" in names.used
    assert names.allocate("arm", "obj") == "arm_2.obj"


def test_mesh_layout_urls():
    assert R._MeshLayout("p", "meshes", "package").url("arm.stl") \
        == "package://p/meshes/arm.stl"
    assert R._MeshLayout("p", "urdf/mesh", "relative").url("arm.stl") \
        == "../urdf/mesh/arm.stl"
    assert R._MeshLayout("p", "meshes", "relative").arc("arm.stl") \
        == "p/meshes/arm.stl"


def _robot():
    return ET.fromstring(
        '<robot name="r">'
        '<link name="base"><visual><material name="red">'
        '<color rgba="1 0 0 1"/></material></visual></link>'
        '<link name="plate"><visual><material name="red"/></visual></link>'
        '</robot>')


def test_inline_material_copied_only_for_obj_or_combined():
    root = _robot()
    assert R._define_inline_materials(root, R._CTX_FMT, False) == ({}, [])
    assert root.find("material") is None
    named, copies = R._define_inline_materials(root, R.OBJ_CTX_FMT, False)
    assert list(named) == ["red"] and copies == [root.find("material")]


def test_material_copy_dropped_once_nothing_names_it():
    root = _robot()
    _named, copies = R._define_inline_materials(root, R.OBJ_CTX_FMT, False)
    R._drop_unused_material_copies(root, copies)
    assert root.find("material") is not None       # plate still names it
    root.find("link[@name='plate']/visual").remove(
        root.find("link[@name='plate']/visual/material"))
    R._drop_unused_material_copies(root, copies)
    assert root.find("material") is None


def test_verbatim_only_without_conversion():
    job = {"fmt": "stl", "src": "/m/arm.STL", "color": None,
           "transform": None, "pbr": None}
    assert R._verbatim(job)
    assert not R._verbatim({**job, "color": "#ff0000"})
    assert not R._verbatim({**job, "fmt": "dae"})
    assert not R._verbatim({**job, "fmt": "obj", "src": "/m/arm.obj"})
