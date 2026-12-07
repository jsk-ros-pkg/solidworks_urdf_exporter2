"""A component-level appearance override in an assembly wins over the part's
own colour (fork issue #66).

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
    def __init__(self, comps):
        self._comps = comps

    def GetComponents(self, _top_only):
        return list(self._comps)


@pytest.fixture
def assembly(monkeypatch):
    from sw2robot.exporter import mesh
    monkeypatch.setattr(model, "as_iface", lambda obj, _name: obj)
    monkeypatch.setattr(mesh, "as_iface", lambda obj, _name: obj)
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
    return {tuple(round(float(x) * 255) for x in c.split()[:3])
            for c in re.findall(r"<color[^>]*>([^<]+)</color>", data.decode())}


def test_override_reaches_urdf_material_and_visual_mesh(assembly, tmp_path):
    from sw2robot.exporter.export import build
    from sw2robot.exporter.ros_export import build_ros_description

    comps = model.extract_components(assembly)
    pkg = tmp_path / "cart"
    (pkg / "meshes").mkdir(parents=True)
    _green_mesh(str(pkg / "meshes" / "cart.ply"))
    for c in comps:
        c.mesh_file = "meshes/cart.ply"          # one mesh per part file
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
