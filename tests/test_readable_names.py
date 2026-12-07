"""Readable CAD names and compatibility with legacy joints.yaml keys."""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from sw2robot.exporter import jointcfg
from sw2robot.exporter.model import (
    Component,
    Joint,
    RobotModel,
    resolve_directed,
    safe_name,
    to_graph_state,
)
from sw2robot.exporter.urdf_writer import write_urdf


@pytest.mark.parametrize(("raw", "expected"), [
    ("擋板模組", "DangBanMoZu"),
    ("座標系1", "ZuoBiaoXi1"),
    ("立柱", "LiZhu"),
    ("leg-left", "leg_left"),
    ("1-leg", "c_1_leg"),
    ("", "c_"),
])
def test_safe_name(raw, expected):
    assert safe_name(raw) == expected


def _component(name, link_name, *, fixed=False, mesh_file=None):
    return Component(
        name=name, link_name=link_name, part_path=None, is_subassembly=False,
        world=np.eye(4), fixed=fixed, dof=0, mesh_file=mesh_file,
        sw_mass=1.0, sw_com=[0, 0, 0], sw_inertia=[1, 0, 0, 1, 0, 1],
    )


def test_build_mesh_filename_follows_link_override(tmp_path):
    import trimesh

    from sw2robot.exporter.export import build

    source_mesh = tmp_path / "meshes" / "arm_link.stl"
    source_mesh.parent.mkdir()
    trimesh.creation.box().export(str(source_mesh))
    base = _component("Base-1", "base_link", fixed=True)
    arm = _component("Arm-1", "arm_link", mesh_file="meshes/arm_link.stl")
    graph = to_graph_state([base, arm], {}, [base.name], "demo", "demo.SLDASM")
    graph.save(str(tmp_path / "graph.json"))
    config = tmp_path / "joints.yaml"
    config.write_text(
        "base: base_link\n"
        "joints: [{parent: base_link, child: arm_link, type: fixed}]\n"
        "link_names: {arm_link: distal}\n",
        encoding="utf-8",
    )

    urdf = Path(build(str(tmp_path), config_path=str(config), check_geometry=False))

    mesh = ET.parse(urdf).find("./link[@name='distal']/visual/geometry/mesh")
    assert mesh is not None
    output_mesh = urdf.parent / mesh.attrib["filename"]
    assert output_mesh.stem == "distal"
    assert output_mesh.is_file()


def _legacy_safe_name(raw):
    name = re.sub(r"[^0-9A-Za-z_]+", "_", raw).strip("_")
    return "c_" + name if not name or name[0].isdigit() else name


@pytest.mark.parametrize("legacy_endpoint", ["parent", "child"])
def test_legacy_joints_yaml_key_applies_and_is_reported_once(
        tmp_path, capsys, legacy_endpoint):
    base = _component("Base-1", "base_link", fixed=True)
    # Supply the post-transliteration name so this tests legacy resolution
    # independently of safe_name's implementation.
    arm = _component("座標系1-3", "ZuoBiaoXi1_3")
    old = _legacy_safe_name(arm.name)
    parent, child = ((old, base.link_name) if legacy_endpoint == "parent"
                     else (base.link_name, old))
    config = tmp_path / "joints.yaml"
    config.write_text(
        f"joints: [{{parent: {parent}, child: {child}, type: fixed}}]\n"
        f"link_names: {{{old}: distal}}\n",
        encoding="utf-8",
    )
    cfg = jointcfg.load(config)
    components = [base, arm]
    directed = resolve_directed(components, cfg["joints"])
    # Keep the writer check independent of the joint resolver succeeding.
    model = RobotModel(
        name="demo", components=components, base_link=base.link_name,
        joints=[Joint(name="mount", parent=base.link_name, child=arm.link_name,
                      jtype="fixed")],
    )
    urdf = tmp_path / "urdf" / "demo.urdf"
    write_urdf(model, str(urdf), link_overrides=cfg["link_names"])
    root = ET.parse(urdf)
    notes = [line for line in capsys.readouterr().out.splitlines()
             if old in line and arm.link_name in line]

    expected_edge = ((arm.name, base.name) if legacy_endpoint == "parent"
                     else (base.name, arm.name))
    assert (
        [(edge["parent"], edge["child"]) for edge in directed],
        root.find("./link[@name='distal']") is not None,
        root.find("./joint/child").attrib["link"],
        len(notes),
    ) == ([expected_edge], True, "distal", 1)


@pytest.mark.parametrize("alias_kind", ["symlink", "windows_short_name"])
def test_build_renamed_mesh_filename_with_package_alias(tmp_path, alias_kind):
    import os

    import trimesh

    from sw2robot.exporter.export import build

    real = tmp_path / "real robot package"
    real.mkdir()
    if alias_kind == "symlink":
        package = tmp_path / "package-alias"
        try:
            os.symlink(real, package, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"Cannot create directory symlink: {exc}")
    else:
        if os.name != "nt":
            pytest.skip("Windows short paths require Windows")

        import ctypes

        get_short_path = ctypes.windll.kernel32.GetShortPathNameW
        long_path = str(real.resolve())
        size = get_short_path(long_path, None, 0)
        if not size:
            pytest.skip("GetShortPathNameW could not query the package path")
        short_path = ctypes.create_unicode_buffer(size)
        if not get_short_path(long_path, short_path, size):
            pytest.skip("GetShortPathNameW could not read the package path")
        package = Path(short_path.value)
        if package == Path(long_path):
            pytest.skip("The package has no distinct Windows short path")

    source_mesh = real / "meshes" / "arm_link.stl"
    source_mesh.parent.mkdir()
    trimesh.creation.box().export(str(source_mesh))
    base = _component("Base-1", "base_link", fixed=True)
    arm = _component("Arm-1", "arm_link", mesh_file="meshes/arm_link.stl")
    graph = to_graph_state([base, arm], {}, [base.name], "demo", "demo.SLDASM")
    graph.save(str(real / "graph.json"))
    config = package / "joints.yaml"
    config.write_text(
        "base: base_link\n"
        "joints: [{parent: base_link, child: arm_link, type: fixed}]\n"
        "link_names: {arm_link: distal}\n",
        encoding="utf-8",
    )

    urdf = Path(build(str(package), config_path=str(config), check_geometry=False))

    mesh = ET.parse(urdf).find("./link[@name='distal']/visual/geometry/mesh")
    assert mesh is not None
    assert mesh.attrib["filename"] == "../meshes/distal.stl"
    assert (urdf.parent / mesh.attrib["filename"]).is_file()
