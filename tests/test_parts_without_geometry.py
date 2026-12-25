"""Parts that get no mesh are told once, by reason and count, and kept.

The mesh export records why a part file got no mesh
(:mod:`sw2robot.exporter.read_failures`); which parts of a package have none,
and why, is decided by ``parts_without_geometry`` alone.  There is no
SolidWorks here: documents are small fakes with the members the export asks
for, on made-up parts (``base``, ``arm``, ``plate``, ``bolt``).
"""
import contextlib
import os
import types

import pytest
import trimesh

from sw2robot.exporter import export, mesh, read_failures, report
from sw2robot.exporter.graph_builder import GraphBuilder
from sw2robot.exporter.state import GraphState, ReadFailure

EYE = [1.0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]


# ------------------------------------------------- the mesh export records
class _Ext:
    def __init__(self, writes):
        self.writes = writes

    def SaveAs(self, path, *_a):
        if not self.writes:
            return False
        with open(path, "wb") as f:
            f.write(b"<3dxml/>" + b" " * (mesh._MIN_MESH_BYTES + 10))
        return True

    def GetRenderMaterials2(self, *_a):
        return []


class _Doc:
    """A part document: it saves a mesh or nothing, and has solid bodies
    or none."""

    def __init__(self, writes=True, bodies=("body",)):
        self.Extension = _Ext(writes)
        self._bodies = bodies

    def GetBodies2(self, _type, _visible_only):
        return self._bodies

    def GetComponents(self, _top):
        return []

    def GetTitle(self):
        return "doc"


class _App:
    def CloseDoc(self, _title):
        pass


@pytest.fixture
def docs(monkeypatch, tmp_path):
    """The document ``_open_doc`` gives per part file name (None: it could
    not be opened); a part file is made for each name."""
    by_name = {}
    monkeypatch.setattr(mesh, "as_iface", lambda obj, _iface: obj)
    monkeypatch.setattr(mesh, "_open_doc",
                        lambda _app, path: by_name[os.path.basename(path)])
    return by_name


def _comp(tmp_path, name, exists=True):
    path = tmp_path / "cad" / f"{name}.SLDPRT"
    if exists:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"")
    return types.SimpleNamespace(name=f"{name}-1", link_name=name,
                                 part_path=str(path), configuration=None,
                                 is_subassembly=False, mesh_file=None)


def test_the_mesh_export_records_why_each_part_got_no_mesh(tmp_path, docs):
    docs.update({"base.SLDPRT": _Doc(), "arm.SLDPRT": None,
                 "plate.SLDPRT": _Doc(writes=False),
                 "bolt.SLDPRT": _Doc(writes=False, bodies=None)})
    comps = [_comp(tmp_path, "base"), _comp(tmp_path, "axle", exists=False),
             _comp(tmp_path, "arm"), _comp(tmp_path, "plate"),
             _comp(tmp_path, "bolt")]
    with read_failures.collecting() as seen:
        assert mesh.export_meshes(_App(), _Doc(), comps,
                                  str(tmp_path / "meshes")) == 1
    got = {kind: [part for part, _ in items] for kind, items in seen.items()}
    # the whole path of the part file is kept, the name the user knows
    assert got == {read_failures.PART_FILE: [comps[1].part_path],
                   read_failures.PART_OPEN: [comps[2].part_path],
                   read_failures.MESH_EXPORT: [comps[3].part_path],
                   read_failures.NO_SOLID: [comps[4].part_path]}
    assert "axle.SLDPRT" in seen[read_failures.PART_FILE][0][1]
    assert [f.kind for f in read_failures.as_states(seen)] == [
        "part_file", "part_open", "mesh_export", "no_solid"]


def test_a_sub_assembly_part_and_a_lone_part_record_too(tmp_path, docs):
    docs.update({"plate.SLDPRT": _Doc(writes=False, bodies=[])})
    child = _comp(tmp_path, "plate")
    subgraphs = {str(tmp_path / "cad" / "leg.SLDASM"): ([child], {}, None)}
    lone = _comp(tmp_path, "arm")
    with read_failures.collecting() as seen:
        mesh.export_subgraph_meshes(_App(), subgraphs, str(tmp_path / "m"))
        assert mesh.export_part_mesh(_Doc(writes=False), lone,
                                     str(tmp_path / "m")) == 0
    assert [part for part, _ in seen[read_failures.NO_SOLID]] \
        == [child.part_path]
    assert [part for part, _ in seen[read_failures.MESH_EXPORT]] \
        == [lone.part_path]


def test_parts_without_a_mesh_are_not_told_as_failed_reads(caplog):
    with caplog.at_level("WARNING"), read_failures.collecting():
        read_failures.record(read_failures.PART_FILE, "/cad/arm.SLDPRT",
                             detail="arm.SLDPRT was not found")
    assert not [r for r in caplog.records
                if "read(s) from SolidWorks failed" in r.getMessage()]


# ------------------------------------------ which parts, by which reason
def _graph(components, subassemblies=None, failures=(), hidden=()):
    return GraphState.model_validate({
        "robot_name": "robot", "source_assembly": "robot.SLDASM",
        "components": components, "subassemblies": subassemblies or {},
        "hidden": list(hidden),
        "read_failures": [{"kind": k, "part": p, "error": "e"}
                          for k, p in failures]})


def _part(name, file=None, mesh_file=None, mass=0.5):
    return {"name": name, "link_name": name.split("-")[0],
            "part_path": file or f"/cad/{name.split('-')[0]}.SLDPRT",
            "world": EYE, "mesh_file": mesh_file, "sw_mass": mass}


def _paths(found):
    return {kind: [p.path for p in parts] for kind, parts in found.items()}


@pytest.mark.parametrize("order", [("arm-1", "plate-1"), ("plate-1", "arm-1")])
def test_a_part_left_out_does_not_hide_a_failure_of_the_same_kind(order):
    graph = _graph([_part(n) for n in order],
                   failures=[("mesh_export", f"/cad/{n[:-2]}.SLDPRT")
                             for n in order])
    found = read_failures.parts_without_geometry(graph, exempt={"arm-1"})
    assert _paths(found) == {read_failures.LEFT_OUT: ["arm-1"],
                             read_failures.MESH_EXPORT: ["plate-1"]}


def _two_sides(failures=()):
    side = {"name": "", "link_name": "", "part_path": "", "world": EYE,
            "is_subassembly": True, "mesh_file": "meshes/side.3dxml"}
    bolt = _part("bolt-1")
    return _graph(
        [dict(side, name="left-1", link_name="left",
              part_path="/cad/left.SLDASM"),
         dict(side, name="right-1", link_name="right",
              part_path="/cad/right.SLDASM")],
        subassemblies={"/cad/left.SLDASM": {"components": [bolt]},
                       "/cad/right.SLDASM": {"components": [bolt]}},
        failures=failures)


def test_one_name_in_two_sub_assemblies_is_two_parts():
    graph = _two_sides([("part_file", "/cad/bolt.SLDPRT")])
    found = read_failures.parts_without_geometry(graph)
    assert _paths(found) == {
        read_failures.PART_FILE: ["left-1/bolt-1", "right-1/bolt-1"]}
    (line, warns), = read_failures.geometry_lines(found)
    assert warns and line.startswith("2 part(s) have no mesh, its file was "
                                     "not found (bolt.SLDPRT)")
    found = read_failures.parts_without_geometry(
        graph, exempt={"left-1/bolt-1"})
    assert _paths(found) == {read_failures.LEFT_OUT: ["left-1/bolt-1"],
                             read_failures.PART_FILE: ["right-1/bolt-1"]}


def test_hidden_and_excluded_parts_are_left_out_without_a_warning():
    graph = _two_sides()
    graph.hidden = ["left-1"]
    found = read_failures.parts_without_geometry(graph, exempt={"right-1"})
    assert _paths(found) == {
        read_failures.LEFT_OUT: ["left-1/bolt-1", "right-1/bolt-1"]}
    assert [w for _, w in read_failures.geometry_lines(found)] == [False]


def test_a_part_without_a_solid_body_is_told_but_not_warned():
    graph = _graph([_part("base-1", mesh_file="meshes/base.3dxml"),
                    _part("plate-1")],
                   failures=[("no_solid", "/cad/plate.SLDPRT")])
    (line, warns), = read_failures.geometry_lines(
        read_failures.parts_without_geometry(graph))
    assert not warns and "it has no solid body: plate-1" in line


def test_the_names_are_capped_and_the_mass_is_told_as_it_is():
    parts = [_part(f"bolt-{i}", mass=None if i < 3 else 0.01)
             for i in range(1, 9)]
    graph = _graph(parts, failures=[("mesh_export", "/cad/bolt.SLDPRT")])
    (line, _), = read_failures.geometry_lines(
        read_failures.parts_without_geometry(graph))
    assert line.startswith("8 part(s) have no mesh")
    assert "bolt-5 and 3 more" in line and "bolt-6" not in line
    assert "SolidWorks gave no mass for 2 of them" in line
    graph = _graph([_part("arm-1")], failures=[("part_open", "/cad/arm.SLDPRT")])
    (line, _), = read_failures.geometry_lines(
        read_failures.parts_without_geometry(graph))
    assert "the URDF takes their mass from SolidWorks" in line


def test_meshes_deleted_from_disk_are_not_taken_for_failures(tmp_path):
    graph = _graph([_part("arm-1", mesh_file="meshes/arm.3dxml")])
    assert not (tmp_path / "meshes").exists()
    assert read_failures.parts_without_geometry(graph) == {}


# ------------------------------------- the extraction and every later build
class _Session:
    def api_batch(self):
        return contextlib.nullcontext()


def _package(out_dir, failures):
    g = GraphBuilder("robot")
    g.add_part("base", trimesh.creation.box((0.1, 0.1, 0.02)), fixed=True)
    g.add_part("arm", trimesh.creation.box((0.02, 0.02, 0.1)))
    g.add_part("plate", trimesh.creation.box((0.05, 0.05, 0.01)))
    g.add_joint("base", "arm", "revolute", axis_dir=[0, 0, 1],
                lower=-1.0, upper=1.0)
    pkg_dir = g.write(out_dir)
    path = os.path.join(pkg_dir, "graph.json")
    graph = GraphState.load(path)
    for c in graph.components:
        c.part_path = f"/cad/{c.name}.SLDPRT"
        if c.name in ("arm", "plate"):
            c.mesh_file = None
    graph.read_failures = failures()
    graph.save(path)
    return pkg_dir


def _cad_notes(pkg_dir):
    return [n["message"] for n in report.read_report(
        pkg_dir, os.path.join("urdf", "robot.urdf"))
        if n["kind"] == "cad" and "have no mesh" in n["message"]]


def test_the_extraction_tells_the_editor_once_and_every_build_again(
        monkeypatch, tmp_path):
    def fake_extract_into(_sw, _assembly, pkg_dir, *_a, **_kw):
        read_failures.record(read_failures.PART_FILE, "/cad/arm.SLDPRT",
                             detail="arm.SLDPRT was not found")
        _package(os.path.dirname(pkg_dir), read_failures.collected)

    monkeypatch.setattr(export, "_extract_into", fake_extract_into)
    said = []
    from sw2robot.editor import core
    state = core.extract_and_import(
        str(tmp_path / "robot.SLDASM"), out_dir=str(tmp_path / "out"),
        progress=said.append, sw=_Session())
    told = [m for m in said if "have no mesh" in m]
    assert len(told) == 2
    assert told[0].startswith("WARN: 1 part(s) have no mesh, its file was "
                              "not found (arm.SLDPRT): arm; put the file "
                              "beside the assembly and extract again")
    # plate has a mesh-less record and none was recorded: said so, not guessed
    assert "the reason is not recorded: plate; the log above says why" \
        in told[1]
    assert not [m for m in said if "read(s) from SolidWorks failed" in m]

    notes = _cad_notes(state.package_dir)
    assert len(notes) == 2 and "arm.SLDPRT" in notes[0]
    export.build(state.package_dir)
    assert _cad_notes(state.package_dir) == notes


def test_an_old_package_builds_and_tells_the_count_without_a_reason(tmp_path):
    pkg_dir = _package(tmp_path, list)
    with open(os.path.join(pkg_dir, "graph.json"), encoding="utf-8") as f:
        assert "read_failures" not in f.read()
    export.build(pkg_dir)
    notes = _cad_notes(pkg_dir)
    assert len(notes) == 1
    assert notes[0].startswith("2 part(s) have no mesh, the reason is not "
                               "recorded: arm, plate; extract again")


def test_a_build_leaves_out_what_the_joint_config_strips(tmp_path):
    pkg_dir = _package(tmp_path, lambda: [
        ReadFailure(kind="mesh_export", part="/cad/plate.SLDPRT", error="e"),
        ReadFailure(kind="mesh_export", part="/cad/arm.SLDPRT", error="e")])
    config = tmp_path / "robot.joints.yaml"
    config.write_text("frame_only: [plate]\n", encoding="utf-8",
                      newline="\n")
    export.build(pkg_dir, config_path=str(config))
    notes = _cad_notes(pkg_dir)
    assert len(notes) == 1 and "the mesh export failed: arm;" in notes[0]
