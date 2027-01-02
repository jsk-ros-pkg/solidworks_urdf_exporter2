"""refresh_frames: partial re-extract of ONLY the named frames.

Iterating on coordinate-frame selection (PR #178) used to require a full
re-extract -- a multi-minute assembly walk -- just to re-read a handful of
CoordSys/RefAxis features.  refresh_frames updates those fields of an existing
graph.json in place and must leave everything else (components, mates, deep
worlds, meshes) untouched.  SolidWorks is faked out; only the orchestration is
under test here.
"""
import contextlib

import numpy as np
import pytest

from sw2robot.exporter import export as export_mod
from sw2robot.exporter.state import (
    ComponentState,
    CoordinateSystemState,
    GraphState,
    ReferenceAxisState,
    SubGraph,
)

_EYE = [float(x) for x in np.eye(4).flatten()]


class FakeSW:
    """Stands in for swcom.SolidWorks: records open/close, returns a token."""

    def __init__(self):
        self.opened = []
        self.closed = []

    def open_copy(self, path):
        self.opened.append(path)
        return "DOC"

    def close_doc(self, doc):
        self.closed.append(doc)

    @contextlib.contextmanager
    def api_batch(self):
        yield self


def _make_package(tmp_path):
    pkg = tmp_path / "robo"
    pkg.mkdir()
    asm = tmp_path / "robo.sldasm"
    asm.write_bytes(b"cad")
    graph = GraphState(
        robot_name="robo", source_assembly=str(asm),
        components=[ComponentState(name="a-1", link_name="a", world=_EYE)],
        coordinate_systems=[CoordinateSystemState(
            name="stale", document_from_frame=_EYE)],
        reference_axes=[ReferenceAxisState(
            name="stale_axis", document_point=[0.0, 0.0, 0.0],
            document_direction=[1.0, 0.0, 0.0])],
        subassemblies={
            r"C:\cad\sub.sldasm": SubGraph(coordinate_systems=[
                CoordinateSystemState(name="sub_stale",
                                      document_from_frame=_EYE)]),
            r"C:\cad\unloaded.sldasm": SubGraph(coordinate_systems=[
                CoordinateSystemState(name="keep_me",
                                      document_from_frame=_EYE)]),
        })
    graph.save(str(pkg / "graph.json"))
    return pkg, asm


def _patch_readers(monkeypatch):
    fresh_cs = CoordinateSystemState(name="fresh", document_from_frame=_EYE)
    fresh_ax = ReferenceAxisState(name="fresh_axis",
                                  document_point=[0.0, 0.0, 0.0],
                                  document_direction=[0.0, 0.0, 1.0])
    monkeypatch.setattr(export_mod, "extract_coordinate_systems",
                        lambda doc, owners=False: [fresh_cs.model_copy()])
    monkeypatch.setattr(export_mod, "extract_reference_axes",
                        lambda doc: [fresh_ax.model_copy()])
    # sub.sldasm is loaded in the (fake) session, unloaded.sldasm is not
    monkeypatch.setattr(export_mod, "_live_subassembly_docs",
                        lambda doc: {"sub.sldasm": "SUBDOC"})


def test_refresh_rebuilds_selected_snapshot_before_reading_frames(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from sw2robot.exporter import snapshots

    pkg, _ = _make_package(tmp_path)
    graph = GraphState.load(pkg / "graph.json")
    graph.configuration = "三輪"
    graph.configurations = ["Default", "三輪"]
    graph.save(pkg / "graph.json")
    paths = {name: f"{snapshots.STORE}/{i}" for i, name in enumerate(graph.configurations)}
    for name, rel in paths.items():
        (pkg / rel).mkdir(parents=True)
        graph.model_copy(update={"configuration": name}).save(pkg / rel / "graph.json")
    snapshots.write(pkg, {"active": "三輪", "snapshots": paths})
    active = SimpleNamespace(Name="Default")
    events = []

    def switch(name):
        active.Name = name
        return True

    md = SimpleNamespace(ConfigurationManager=SimpleNamespace(ActiveConfiguration=active),
                         GetConfigurationNames=lambda: graph.configurations,
                         ShowConfiguration2=switch,
                         EditRebuild3=lambda: events.append(active.Name) is None)
    _patch_readers(monkeypatch)
    monkeypatch.setattr(export_mod, "as_iface", lambda doc, iface: md)
    export_mod.refresh_frames(str(pkg), sw=FakeSW())
    assert events == ["三輪"]
    for name, expected in (("三輪", "fresh"), ("Default", "stale")):
        saved = GraphState.load(pkg / paths[name] / "graph.json")
        assert saved.coordinate_systems[0].name == expected


def test_refresh_refuses_a_snapshot_package_off_its_selection(tmp_path):
    from sw2robot.exporter import snapshots

    pkg, _ = _make_package(tmp_path)
    snapshots.write(pkg, {"active": "Default",
                          "snapshots": {"Default": f"{snapshots.STORE}/0"}})
    with pytest.raises(ValueError, match="Build the selected configuration"):
        export_mod.refresh_frames(str(pkg), sw=FakeSW())


def test_refresh_updates_frames_only(tmp_path, monkeypatch):
    pkg, asm = _make_package(tmp_path)
    _patch_readers(monkeypatch)
    fake = FakeSW()

    out = export_mod.refresh_frames(str(pkg), sw=fake)

    assert out == str(pkg)
    assert fake.opened == [str(asm)]
    assert fake.closed == ["DOC"]           # doc released even on success
    graph = GraphState.load(str(pkg / "graph.json"))
    assert [c.name for c in graph.coordinate_systems] == ["fresh"]
    assert [a.name for a in graph.reference_axes] == ["fresh_axis"]
    # everything that is NOT a frame is byte-for-byte untouched
    assert [c.name for c in graph.components] == ["a-1"]
    assert graph.robot_name == "robo"
    # loaded sub-assembly refreshed; unloaded one keeps its cached frames
    subs = {k.split("\\")[-1]: v for k, v in graph.subassemblies.items()}
    assert [c.name for c in subs["sub.sldasm"].coordinate_systems] == ["fresh"]
    assert [c.name for c in subs["unloaded.sldasm"].coordinate_systems] == \
        ["keep_me"]
    # a loaded sub-assembly's reference axes are re-read with its frames (#89)
    assert [a.name for a in subs["sub.sldasm"].reference_axes] == \
        ["fresh_axis"]


def test_refresh_reads_only_the_configuration_a_document_shows(
        tmp_path, monkeypatch, capsys):
    """Returning a document to a configuration can ruin its geometry, and an
    attached session's documents are the user's: none is switched."""
    from types import SimpleNamespace

    pkg, _ = _make_package(tmp_path)
    graph = GraphState.load(pkg / "graph.json")
    path = r"C:\cad\sub.sldasm"
    graph.subassemblies[path].configuration = "left"
    graph.subassemblies[f"{path}|right"] = SubGraph(
        configuration="right", coordinate_systems=[CoordinateSystemState(
            name="right_stale", document_from_frame=_EYE)])
    graph.save(pkg / "graph.json")
    _patch_readers(monkeypatch)
    shown = []
    sub = SimpleNamespace(
        ConfigurationManager=SimpleNamespace(
            ActiveConfiguration=SimpleNamespace(Name="right")),
        ShowConfiguration2=shown.append)
    monkeypatch.setattr(export_mod, "_live_subassembly_docs",
                        lambda doc: {"sub.sldasm": sub})
    monkeypatch.setattr("sw2robot.exporter.mesh.as_iface",
                        lambda obj, iface, **kw: obj)
    export_mod.refresh_frames(str(pkg), sw=FakeSW())
    subs = GraphState.load(pkg / "graph.json").subassemblies
    assert shown == []
    assert subs[path].coordinate_systems[0].name == "sub_stale"
    assert subs[f"{path}|right"].coordinate_systems[0].name == "fresh"
    assert "does not show its configuration 'left'" in capsys.readouterr().out


def test_refresh_accepts_assembly_path(tmp_path, monkeypatch):
    # the extract-style calling convention: assembly + out dir -> same pkg dir
    pkg, asm = _make_package(tmp_path)
    _patch_readers(monkeypatch)

    out = export_mod.refresh_frames(str(asm), out_dir=str(tmp_path),
                                    sw=FakeSW())

    assert out == str(pkg)
    graph = GraphState.load(str(pkg / "graph.json"))
    assert [c.name for c in graph.coordinate_systems] == ["fresh"]


def test_refresh_requires_prior_extract(tmp_path):
    # NO fallback to a full extract: a missing graph.json is a clear error
    asm = tmp_path / "robo.sldasm"
    asm.write_bytes(b"cad")
    with pytest.raises(FileNotFoundError, match=r"graph\.json"):
        export_mod.refresh_frames(str(asm), out_dir=str(tmp_path), sw=FakeSW())


def test_refresh_closes_doc_on_reader_failure(tmp_path, monkeypatch):
    pkg, asm = _make_package(tmp_path)

    def boom(doc, owners=False):
        raise RuntimeError("COM died")

    monkeypatch.setattr(export_mod, "extract_coordinate_systems", boom)
    fake = FakeSW()
    with pytest.raises(RuntimeError, match="COM died"):
        export_mod.refresh_frames(str(pkg), sw=fake)
    assert fake.closed == ["DOC"]
    # the half-refreshed graph was NOT saved
    graph = GraphState.load(str(pkg / "graph.json"))
    assert [c.name for c in graph.coordinate_systems] == ["stale"]


def test_refresh_reads_the_axes_of_loaded_parts(tmp_path, monkeypatch):
    # a part's axes are re-read with its frames: an axis deleted in the CAD
    # goes, a part that is not loaded keeps its own (#89)
    from types import SimpleNamespace

    def axis(name):
        return ReferenceAxisState(name=name, document_point=[0.0, 0.0, 0.0],
                                  document_direction=[0.0, 0.0, 1.0])

    pkg, _ = _make_package(tmp_path)
    graph = GraphState.load(pkg / "graph.json")
    new, emptied, unloaded = (rf"C:\cad\{n}.sldprt"
                              for n in ("new", "emptied", "unloaded"))
    graph.part_reference_axes = {emptied: [axis("gone")],
                                 unloaded: [axis("keep_me")]}
    graph.save(pkg / "graph.json")
    _patch_readers(monkeypatch)
    found = {"NEW": ([], [axis("slide")]), "EMPTIED": ([], [])}
    monkeypatch.setattr(export_mod, "extract_frames_and_axes", found.get)
    monkeypatch.setattr(export_mod, "as_iface", lambda obj, _name: obj)
    doc = SimpleNamespace(GetComponents=lambda _top: [
        SimpleNamespace(GetPathName=path, GetModelDoc2=lambda md=md: md)
        for path, md in ((new, "NEW"), (emptied, "EMPTIED"),
                         (unloaded, None))])
    sw = FakeSW()
    sw.open_copy = lambda _path: doc
    export_mod.refresh_frames(str(pkg), sw=sw)
    axes = GraphState.load(pkg / "graph.json").part_reference_axes
    assert {path: [a.name for a in found] for path, found in axes.items()} \
        == {new: ["slide"], unloaded: ["keep_me"]}
