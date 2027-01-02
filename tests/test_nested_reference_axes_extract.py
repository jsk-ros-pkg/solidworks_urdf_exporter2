"""Reference axes authored inside sub-assembly and part documents (#89).

Extract read RefAxis features only from the top-level document, while
coordinate systems were already read from every sub-assembly and (with
part-frame scanning) every part.  An add-in joint whose axis lives in a
nested document then had nothing to resolve against.  The fakes below are
shaped like the SolidWorks API: a top assembly holding one sub-assembly,
which holds one part; the sub-assembly and the part each draw a RefAxis.
"""
import numpy as np
import pytest

from sw2robot.exporter import mesh, model
from sw2robot.exporter.modelparts import cad_record, com_document, com_parts
from sw2robot.exporter.state import GraphState

SUB = r"C:\cad\slide_module.SLDASM"
PART = r"C:\cad\carriage.SLDPRT"


class _Transform:
    def __init__(self, xyz=(0.0, 0.0, 0.0)):
        self.ArrayData = [1, 0, 0, 0, 1, 0, 0, 0, 1, *xyz, 1.0,
                          0.0, 0.0, 0.0]


class _RefAxis:
    def __init__(self, params):
        self._params = params

    def GetRefAxisParams(self):
        return self._params


class _Feature:
    def __init__(self, name, kind, data=None):
        self.Name = name
        self._kind = kind
        self._data = data

    def GetTypeName2(self):
        return self._kind

    def GetSpecificFeature2(self):
        return self._data

    def GetDefinition(self):
        return self._data


class _FeatureManager:
    def __init__(self, features):
        self._features = features
        self.walks = 0

    def GetFeatures(self, _top_only):
        self.walks += 1
        return list(self._features)


class _Doc:
    """A part or assembly document with a feature tree."""

    def __init__(self, features, comps=()):
        self.FeatureManager = _FeatureManager(features)
        self._comps = list(comps)

    def GetComponents(self, _top_only):
        return list(self._comps)


class _Component:
    def __init__(self, name, path, doc, xyz=(0.0, 0.0, 0.0)):
        self.Name2 = name
        self._path = path
        self._doc = doc
        self._xyz = xyz
        self.ReferencedConfiguration = None

    def GetSuppression(self):
        return 2

    def GetPathName(self):
        return self._path

    @property
    def Transform2(self):
        return _Transform(self._xyz)

    def IsFixed(self):
        return True

    def GetRemainingDOFs(self):
        return (0, None)

    def GetModelDoc2(self):
        return self._doc

    def HasMaterialPropertyValues(self):
        return False


@pytest.fixture
def top(monkeypatch):
    for module in (com_parts, com_document, cad_record, mesh):
        monkeypatch.setattr(module, "as_iface", lambda obj, _name: obj)
    part = _Doc([
        _Feature("Origin", "OriginProfileFeature"),
        _Feature("mount_axis", "RefAxis", _RefAxis([
            0.0, 0.0, 0.1,
            0.0, 0.0, 0.0])),
    ])
    sub = _Doc([
        _Feature("prismatic_axis", "RefAxis", _RefAxis([
            0.2, 0.0, 0.0,
            0.1, 0.0, 0.0])),
    ], comps=[_Component("carriage-1", PART, part)])
    return _Doc([], comps=[_Component("sub-1", SUB, sub)]), sub, part


def test_a_sub_assembly_is_walked_once_for_frames_and_axes(top, monkeypatch):
    top_doc, sub, _part = top
    monkeypatch.setattr(com_document.cad_record, "read_assembly",
                        lambda *_a: None)
    monkeypatch.setattr(com_document, "build_mate_graph",
                        lambda *_a: ({}, set()))
    sub_frames, sub_axes = {}, {}
    com_document.extract_subgraphs(
        top_doc, com_parts.extract_components(top_doc),
        coordinate_systems_out=sub_frames, reference_axes_out=sub_axes)
    assert sub_frames == {SUB: []}
    assert [a.name for a in sub_axes[SUB]] == ["prismatic_axis"]
    assert sub.FeatureManager.walks == 1


def _extract(top_doc):
    part_frames, scanned, part_axes, sub_axes = {}, {}, {}, {}
    comps = model.extract_components(
        top_doc, part_coordinate_systems_out=part_frames,
        part_frames_scanned=scanned, part_reference_axes_out=part_axes)
    subgraphs = model.extract_subgraphs(
        top_doc, comps, reference_axes_out=sub_axes,
        part_coordinate_systems_out=part_frames,
        part_frames_scanned=scanned, part_reference_axes_out=part_axes)
    return comps, subgraphs, sub_axes, part_axes


def test_sub_assembly_axes_are_read(top):
    top_doc, _sub, _part = top
    _comps, _subgraphs, sub_axes, _part_axes = _extract(top_doc)

    axes = sub_axes[SUB]
    assert [a.name for a in axes] == ["prismatic_axis"]
    assert axes[0].document_point == pytest.approx([0.2, 0.0, 0.0])
    # start - end, as the official exporter computes it
    assert axes[0].document_direction == pytest.approx([1.0, 0.0, 0.0])


def test_part_axes_are_read_in_the_same_feature_walk(top):
    top_doc, _sub, part = top
    _comps, _subgraphs, _sub_axes, part_axes = _extract(top_doc)

    axes = part_axes[PART]
    assert [a.name for a in axes] == ["mount_axis"]
    assert axes[0].document_direction == pytest.approx([0.0, 0.0, 1.0])
    # the part feature tree is the expensive walk: frames and axes share it
    assert part.FeatureManager.walks == 1


def test_nested_axes_are_stored_in_the_graph(top, tmp_path):
    top_doc, _sub, _part = top
    comps, subgraphs, sub_axes, part_axes = _extract(top_doc)

    graph = model.to_graph_state(
        comps, {}, [], "robot", "robot.SLDASM", subassemblies=subgraphs,
        subassembly_reference_axes=sub_axes, part_reference_axes=part_axes)
    path = tmp_path / "graph.json"
    graph.save(str(path))
    loaded = GraphState.load(str(path))

    assert [a.name for a in loaded.subassemblies[SUB].reference_axes] == [
        "prismatic_axis"]
    assert [a.name for a in loaded.part_reference_axes[PART]] == [
        "mount_axis"]
    np.testing.assert_allclose(
        loaded.part_reference_axes[PART][0].document_point, [0.0, 0.0, 0.1])
