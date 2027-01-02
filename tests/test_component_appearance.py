"""A component-level appearance override in an assembly wins over the part's
own colour.

SolidWorks stores an appearance set on a component in the PARENT assembly's
display state, not in the part document, so the part's ``GetRenderMaterials2``
and the per-part mesh both still show the part's own colour.  The fakes below
are shaped like the API: one part file instanced twice, where only one instance
carries a component override.  The override must reach the URDF ``<material>``
and the exported visual mesh; the other instance keeps the part's colour.
"""
import os
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh

from sw2robot.exporter import model

PART_GREEN = (86, 214, 104)       # the part document's own appearance
OVERRIDE_BLUE = (45, 98, 185)     # set on one component in the assembly

_NO_OVERRIDE = [-1.0] * 9


def _material_values(rgb):
    """SolidWorks MaterialPropertyValues: R, G, B (0..1), ambient, diffuse,
    specular, shininess, transparency, emission."""
    return [c / 255.0 for c in rgb] + [1.0, 1.0, 0.5, 0.3, 0.0, 0.0]


class _Transform:
    def __init__(self, xyz):
        self.ArrayData = [1, 0, 0, 0, 1, 0, 0, 0, 1, *xyz, 1.0,
                          0.0, 0.0, 0.0]


class _RenderMaterial:
    def __init__(self, name):
        self.FileName = name


class _PartExtension:
    def GetRenderMaterials2(self, _option, _names):
        return [_RenderMaterial(r"C:\sw\data\graphics\materials\color.p2m")]


class _Configuration:
    Name = "Default"


class _ConfigurationManager:
    ActiveConfiguration = _Configuration()


class _PartDoc:
    """The part document: its own appearance is green."""

    def __init__(self):
        self.ConfigurationManager = _ConfigurationManager()
        self.Extension = _PartExtension()
        self.MaterialPropertyValues = _material_values(PART_GREEN)


class _Component:
    """An IComponent2 instance of the part in the assembly."""

    Visible = True

    def __init__(self, name, part_doc, xyz, override=None):
        self.Name2 = name
        self._doc = part_doc
        self._xyz = xyz
        self._override = override
        self.ReferencedConfiguration = "Default"

    # placement / state
    def GetSuppression(self):
        return 2                                   # resolved

    def GetPathName(self):
        return r"C:\cad\cart.SLDPRT"

    @property
    def Transform2(self):
        return _Transform(self._xyz)

    def IsFixed(self):
        return True

    def GetRemainingDOFs(self):
        return (0, None)

    def GetModelDoc2(self):
        return self._doc

    # component-level appearance (stored in the parent's display state)
    def HasMaterialPropertyValues(self):
        return self._override is not None

    def GetMaterialPropertyValues2(self, _config_opt, _config_names):
        if self._override is None:
            return list(_NO_OVERRIDE)
        return _material_values(self._override)

    @property
    def MaterialPropertyValues(self):
        return self.GetMaterialPropertyValues2(1, None)


class _AssemblyDoc:
    def __init__(self, comps, nested=()):
        self._comps = comps
        self._nested = nested

    def GetComponents(self, top_only):
        if top_only:
            return list(self._comps)
        return [*self._comps, *self._nested]


@pytest.fixture
def assembly(monkeypatch):
    from sw2robot.exporter import mesh
    from sw2robot.exporter.modelparts import com_document, com_parts
    for module in (com_document, com_parts, mesh):
        monkeypatch.setattr(module, "as_iface", lambda obj, _name: obj)
    part = _PartDoc()
    return _AssemblyDoc([
        _Component("cart-1", part, (0.0, 0.0, 0.0)),
        _Component("cart-2", part, (1.0, 0.0, 0.0), override=OVERRIDE_BLUE),
    ])


def _rgba(rgb):
    return [c / 255.0 for c in rgb] + [1.0]


def test_component_override_is_read_per_instance(assembly):
    comps = {c.name: c for c in model.extract_components(assembly)}

    assert comps["cart-2"].color is not None, "component override ignored"
    np.testing.assert_allclose(comps["cart-2"].color, _rgba(OVERRIDE_BLUE),
                               atol=1e-6)
    # the other instance has no override: its mesh carries the part colour
    assert comps["cart-1"].color is None


def _green_mesh(path):
    box = trimesh.creation.box((0.1, 0.1, 0.1))
    box.visual.face_colors = np.tile([*PART_GREEN, 255], (len(box.faces), 1))
    box.export(path)


def _dae_colours(data):
    """The diffuse colours of a COLLADA file as 0..255 RGB triples."""
    return {tuple(round(float(x) * 255) for x in c.split()[:3])
            for c in re.findall(r"<diffuse>\s*<color[^>]*>([^<]+)</color>",
                                data.decode())}


def test_override_reaches_urdf_material_and_visual_mesh(assembly, tmp_path):
    from sw2robot.exporter.export import build
    from sw2robot.exporter.ros_export import build_ros_description

    comps = model.extract_components(assembly)
    pkg = tmp_path / "cart"
    (pkg / "meshes").mkdir(parents=True)
    _green_mesh(str(pkg / "meshes" / "cart.glb"))
    for c in comps:
        c.mesh_file = "meshes/cart.glb"          # one mesh per part file
    graph = model.to_graph_state(comps, {}, {"cart-1"}, "cart", "cart.SLDASM")
    graph.save(str(pkg / "graph.json"))

    build(str(pkg))

    root = ET.parse(pkg / "urdf" / "cart.urdf").getroot()
    material = {link.get("name"): link.find("visual/material/color")
                for link in root.findall("link")}
    overridden = next(n for n in material if n.startswith("cart_2"))
    plain = next(n for n in material if n.startswith("cart_1")
                 or n == "base_link")
    np.testing.assert_allclose(
        [float(v) for v in material[overridden].get("rgba").split()],
        _rgba(OVERRIDE_BLUE), atol=1e-6)
    assert material[plain] is None

    files = dict(build_ros_description(str(pkg), "cart"))
    urdf = ET.fromstring(next(v for k, v in files.items()
                              if k.endswith(".urdf")))
    visual = {link.get("name"): link.find("visual/geometry/mesh").get("filename")
              for link in urdf.findall("link")
              if link.find("visual/geometry/mesh") is not None}
    by_arc = {os.path.basename(k): v for k, v in files.items()}
    blue = _dae_colours(by_arc[os.path.basename(visual[overridden])])
    green = _dae_colours(by_arc[os.path.basename(visual[plain])])
    assert blue == {OVERRIDE_BLUE}
    assert green == {PART_GREEN}


class _SubAssembly(_Component):
    """A sub-assembly instance in the top assembly."""

    def __init__(self, name, sub_doc, override=None):
        super().__init__(name, sub_doc, (0.0, 0.0, 0.0), override=override)

    def GetPathName(self):
        return r"C:\cad\rack.SLDASM"


def test_repeated_subassemblies_keep_their_own_overrides(assembly):
    green, blue = (48, 165, 84), (44, 97, 185)
    sub_doc = _AssemblyDoc([_Component("cart-1", _PartDoc(), (0, 0, 0))])
    top = _AssemblyDoc([
        _SubAssembly("rack-1", sub_doc, green),
        _SubAssembly("rack-2", sub_doc, blue),
        _SubAssembly("rack-3", sub_doc),
    ])
    comps = model.extract_components(top)
    graph = model.to_graph_state(
        comps, {}, set(), "rack", "rack.SLDASM",
        subassemblies=model.extract_subgraphs(top, comps),
    )
    children, _, _ = model.from_graph(graph, expand=["rack"])
    colors = {child.name: child.color for child in children}

    assert colors == {
        "rack-1/cart-1": _rgba(green),
        "rack-2/cart-1": _rgba(blue),
        "rack-3/cart-1": None,
    }


def test_nested_occurrence_colors_reach_ros_meshes(assembly, tmp_path):
    from sw2robot.exporter.export import build
    from sw2robot.exporter.ros_export import build_ros_description

    green, blue = (48, 165, 84), (44, 97, 185)
    part = _PartDoc()
    sub_doc = _AssemblyDoc([
        _Component("cart-1", part, (0, 0, 0), override=green),
    ])
    top = _AssemblyDoc(
        [_SubAssembly(f"rack-{i}", sub_doc) for i in range(1, 4)],
        [_Component(f"rack-{i}/cart-1", part, (i, 0, 0), override=color)
         for i, color in enumerate((green, blue, None), 1)],
    )
    comps = model.extract_components(top)
    colors = {}
    worlds, hidden = model.capture_deep_worlds(top, colors_out=colors)
    subgraphs = model.extract_subgraphs(top, comps)
    for children, _, _ in subgraphs.values():
        for child in children:
            child.mesh_file = "meshes/cart.glb"
    graph = model.to_graph_state(
        comps, {}, {"rack-1"}, "rack", "rack.SLDASM",
        subassemblies=subgraphs, deep_worlds=worlds,
        deep_colors=colors, hidden=hidden,
    )
    (tmp_path / "meshes").mkdir()
    _green_mesh(str(tmp_path / "meshes" / "cart.glb"))
    graph.save(str(tmp_path / "graph.json"))
    config = tmp_path / "joints.yaml"
    config.write_text("expand: [rack]\n", encoding="utf-8")
    build(str(tmp_path), config_path=str(config))
    files = dict(build_ros_description(str(tmp_path), "rack"))
    urdf = ET.fromstring(next(data for path, data in files.items()
                             if path.endswith(".urdf")))
    by_name = {os.path.basename(path): data for path, data in files.items()}
    mesh_colors = {}
    for link in urdf.findall("link"):
        visual = link.find("visual/geometry/mesh")
        if visual is not None:
            mesh_colors[link.get("name")] = _dae_colours(
                by_name[os.path.basename(visual.get("filename"))])
    assert len(mesh_colors) == 3
    assert next(value for name, value in mesh_colors.items()
                if name.startswith("rack_2")) == {blue}
    assert next(value for name, value in mesh_colors.items()
                if name.startswith("rack_3")) == {PART_GREEN}
    assert {green} in mesh_colors.values()


def _subgraph_children(outer_override):
    part = _PartDoc()
    sub_doc = _AssemblyDoc([
        _Component("cart-1", part, (0.0, 0.0, 0.0)),
        _Component("cart-2", part, (1.0, 0.0, 0.0), override=OVERRIDE_BLUE),
    ])
    top = _AssemblyDoc([_SubAssembly("rack-1", sub_doc, outer_override)])
    comps = model.extract_components(top)
    graph = model.to_graph_state(
        comps, {}, set(), "rack", "rack.SLDASM",
        subassemblies=model.extract_subgraphs(top, comps),
    )
    children, _, _ = model.from_graph(graph, expand=["rack"])
    return {c.name.split("/")[-1]: c.color for c in children}


def test_override_inside_a_sub_assembly_reaches_its_child(assembly):
    colors = _subgraph_children(outer_override=None)

    np.testing.assert_allclose(colors["cart-2"], _rgba(OVERRIDE_BLUE),
                               atol=1e-6)
    assert colors["cart-1"] is None


def test_an_outer_override_wins_over_the_childrens(assembly):
    red = (200, 30, 30)
    colors = _subgraph_children(outer_override=red)

    for name in ("cart-1", "cart-2"):
        np.testing.assert_allclose(colors[name], _rgba(red), atol=1e-6)


def test_composed_sub_assembly_mesh_paints_overridden_children(
        assembly, monkeypatch, tmp_path):
    from sw2robot.exporter import mesh

    def fake_save(_doc, out):
        box = trimesh.creation.box((10.0, 10.0, 10.0))       # mm
        box.visual.face_colors = np.tile([*PART_GREEN, 255],
                                         (len(box.faces), 1))
        box.export(out, file_type="glb")
        return True

    real_load = trimesh.load
    monkeypatch.setattr(mesh, "_save_3dxml", fake_save)
    monkeypatch.setattr(trimesh, "load",
                        lambda f, **kw: real_load(f, file_type="glb"))
    sub_doc = _AssemblyDoc([
        _Component("cart-1", _PartDoc(), (0.0, 0.0, 0.0)),
        _Component("cart-2", _PartDoc(), (1.0, 0.0, 0.0),
                   override=OVERRIDE_BLUE),
    ])
    out = str(tmp_path / "rack.glb")

    assert mesh._compose_from_parts(None, sub_doc, r"C:\cad\rack.SLDASM", out)

    merged = real_load(out, file_type="glb")
    merged = merged.to_mesh() if isinstance(merged, trimesh.Scene) else merged
    visual = merged.visual
    if visual.kind == "texture":
        visual = visual.to_color()
    colours = {tuple(int(v) for v in c[:3]) for c in visual.face_colors}
    assert colours == {PART_GREEN, OVERRIDE_BLUE}


class _Recorded:
    """An IComponent2 answering with values read from a live SolidWorks 2023
    session: a part whose own appearance is green, inserted twice, with a blue
    component override on one instance."""

    def __init__(self, has, v2, prop):
        self._has, self._v2, self.MaterialPropertyValues = has, v2, prop

    def HasMaterialPropertyValues(self):
        return self._has

    def GetMaterialPropertyValues2(self, _config_opt, _config_names):
        return self._v2


def test_live_readings_of_an_instance_without_override():
    # no override: Has is False, the array is all -1 and the property is
    # None -- even though the part itself has a colour
    ct = _Recorded(False, (-1.0,) * 9, None)
    assert model.component_appearance_color(ct) is None


def test_live_readings_of_an_overridden_instance():
    values = (45 / 255, 98 / 255, 185 / 255, 1.0, 1.0, 0.5, 0.3, 0.0, 0.0)
    ct = _Recorded(True, values, values)
    np.testing.assert_allclose(model.component_appearance_color(ct),
                               _rgba(OVERRIDE_BLUE), atol=1e-6)


def test_graph_without_the_occurrence_colours_keeps_the_records_own(
        assembly, tmp_path):
    """An extract from before ``deep_colors``: saved as it was, and a child
    wears the colour of its record."""
    sub_doc = _AssemblyDoc([
        _Component("cart-1", _PartDoc(), (0.0, 0.0, 0.0),
                   override=OVERRIDE_BLUE)])
    top = _AssemblyDoc([_SubAssembly("rack-1", sub_doc)])
    comps = model.extract_components(top)
    graph = model.to_graph_state(
        comps, {}, set(), "rack", "rack.SLDASM",
        subassemblies=model.extract_subgraphs(top, comps))
    graph.save(str(tmp_path / "graph.json"))
    assert "deep_colors" not in (tmp_path / "graph.json").read_text(
        encoding="utf-8")
    (child,), _, _ = model.from_graph(graph, expand=["rack"])
    np.testing.assert_allclose(child.color, _rgba(OVERRIDE_BLUE), atol=1e-6)
