"""``exclude:`` takes a part out of a sub-assembly the build keeps whole.

The kept link keeps its name and is weighed and drawn without the part, in
its mass, centre of mass, inertia, visual and collision alike.  An entry that
cannot be honoured, or that names nothing, is reported by name.

The fixture is a base bar and an arm (``arm.SLDASM``) of an upper bar and a
hand (``hand.SLDASM``: a fore bar and a plate), every bar a uniform box.
"""
import contextlib
import io
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh

from sw2robot.exporter import report
from sw2robot.exporter.mass_model import combine, in_frame, record_inertial
from sw2robot.exporter.model import build_model
from sw2robot.exporter.pipeline import normal_output
from sw2robot.exporter.state import ComponentState, GraphState, SubGraph

BAR = (0.2, 0.02, 0.02)
MASS = 0.1
KEEP = {"no_expand": ["arm"]}


def _at(x=0.0, y=0.0, z=0.0):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def _box():
    mesh = trimesh.creation.box(BAR)
    mesh.apply_translation([BAR[0] / 2, 0, 0])
    return mesh


def _bar(name, world, mass=MASS, **kw):
    a, b, c = BAR
    record = {"sw_mass": mass, "sw_com": [a / 2, 0.0, 0.0],
              "sw_inertia": [mass * (b * b + c * c) / 12, 0.0, 0.0,
                             mass * (a * a + c * c) / 12, 0.0,
                             mass * (a * a + b * b) / 12],
              "mesh_file": "meshes/bar.stl", **kw}
    return ComponentState(name=name, link_name=name.replace("-", "_"),
                          part_path="bar.SLDPRT",
                          world=[float(v) for v in world.ravel()], **record)


def _lumped(parts):
    info = combine(*(in_frame(record_inertial(p), np.reshape(p.world, (4, 4)))
                     for p in parts))
    return {"sw_mass": info["mass"], "sw_com": info["com"],
            "sw_inertia": list(info["inertia"])}


# where each part sits in its own sub-assembly
FORE, PLATE, HAND = _at(), _at(y=0.05), _at(x=0.2)


def _package(tmp_path, plate_mesh=True):
    meshes = tmp_path / "meshes"
    meshes.mkdir()
    _box().export(meshes / "bar.stl")
    plate_kw = {} if plate_mesh else {"mesh_file": None}
    hand_parts = [_bar("fore-1", FORE), _bar("plate-1", PLATE, **plate_kw)]
    trimesh.util.concatenate([_box().apply_transform(FORE),
                              _box().apply_transform(PLATE)]).export(
        meshes / "hand.stl")
    hand_in_arm = ComponentState(
        name="hand-1", link_name="hand_1", part_path="hand.SLDASM",
        is_subassembly=True, world=[float(v) for v in HAND.ravel()],
        mesh_file="meshes/hand.stl", **_lumped(hand_parts))
    arm_parts = [_bar("upper-1", _at()),
                 *[p.model_copy(update={"world": [float(v) for v in (
                     HAND @ np.reshape(p.world, (4, 4))).ravel()]})
                   for p in hand_parts]]
    trimesh.util.concatenate([_box(), _box().apply_transform(HAND @ FORE),
                              _box().apply_transform(HAND @ PLATE)]).export(
        meshes / "arm.stl")
    world = _at(y=0.3)
    arm = ComponentState(
        name="arm-1", link_name="arm_1", part_path="arm.SLDASM",
        is_subassembly=True, world=[float(v) for v in world.ravel()],
        mesh_file="meshes/arm.stl", **_lumped(arm_parts))
    deep = {"arm-1": world, "arm-1/upper-1": world,
            "arm-1/hand-1": world @ HAND,
            "arm-1/hand-1/fore-1": world @ HAND @ FORE,
            "arm-1/hand-1/plate-1": world @ HAND @ PLATE}
    graph = GraphState(
        robot_name="r", source_assembly="r.SLDASM",
        components=[_bar("base-1", _at(z=-0.1), fixed=True), arm],
        subassemblies={
            "arm.SLDASM": SubGraph(components=[_bar("upper-1", _at()),
                                               hand_in_arm]),
            "hand.SLDASM": SubGraph(components=hand_parts)},
        ground=["base-1"], base="base-1",
        deep_worlds={k: [float(v) for v in m.ravel()]
                     for k, m in deep.items()})
    return graph, str(meshes)


def _build(graph, meshes, **config):
    with contextlib.redirect_stdout(io.StringIO()), \
            report.collecting() as notes:
        model = build_model(graph, config={**KEEP, **config},
                            meshes_dir=meshes)
    return model, {c.name: c for c in model.components}, notes


def _urdf(tmp_path, graph, meshes, **config):
    with contextlib.redirect_stdout(io.StringIO()):
        out = normal_output(graph, {**KEEP, **config}, meshes_dir=meshes,
                            urdf_path=str(tmp_path / "urdf" / "r.urdf"))
    return out.urdf


def _points(tmp_path, link, tag):
    shape = link.find(f"{tag}/geometry/mesh").get("filename")
    mesh = trimesh.load(os.path.normpath(tmp_path / "urdf" / shape),
                        force="mesh")
    return np.unique(np.round(mesh.vertices, 6) + 0.0, axis=0)


def _corners(*poses):
    v = np.vstack([_box().apply_transform(T).vertices for T in poses])
    return np.unique(np.round(v, 6) + 0.0, axis=0)


@pytest.mark.parametrize("entry", ["arm-1/hand-1/plate-1", "plate"])
def test_excluded_part_is_out_of_mass_inertia_visual_and_collision(
        tmp_path, entry):
    graph, meshes = _package(tmp_path)
    urdf = ET.fromstring(_urdf(tmp_path, graph, meshes, exclude=[entry]))
    link = next(el for el in urdf.iter("link")
                if el.get("name") == "arm_1")
    left = [_bar("upper-1", _at()), _bar("fore-1", HAND @ FORE)]
    want = _lumped(left)
    assert float(link.find("inertial/mass").get("value")) == pytest.approx(
        want["sw_mass"])
    xyz = [float(v) for v in
           link.find("inertial/origin").get("xyz").split()]
    np.testing.assert_allclose(xyz, want["sw_com"], atol=1e-6)
    inertia = link.find("inertial/inertia")
    # the two bars side by side along x: the plate no longer adds to izz
    a, b = BAR[0], BAR[1]
    izz = 2 * MASS * (a * a + b * b) / 12 + 2 * MASS * (a / 2) ** 2
    assert float(inertia.get("izz")) == pytest.approx(izz, rel=1e-5)
    for tag in ("visual", "collision"):
        np.testing.assert_allclose(_points(tmp_path, link, tag),
                                   _corners(_at(), HAND @ FORE), atol=1e-6)


def test_excluded_part_is_listed_as_excluded(tmp_path):
    graph, meshes = _package(tmp_path)
    model, comps, notes = _build(graph, meshes,
                                 exclude=["arm-1/hand-1/plate-1"])
    assert "arm-1/hand-1/plate-1" in model.excluded
    assert comps["arm-1"].sw_mass == pytest.approx(2 * MASS)
    assert not notes


def test_a_nested_sub_assembly_is_taken_out_with_its_parts(tmp_path):
    graph, meshes = _package(tmp_path)
    model, comps, _ = _build(graph, meshes, exclude=["arm-1/hand-1"])
    assert comps["arm-1"].sw_mass == pytest.approx(MASS)
    np.testing.assert_allclose(comps["arm-1"].sw_com, [BAR[0] / 2, 0, 0],
                               atol=1e-9)
    assert "arm-1/hand-1" in model.excluded


def test_every_part_taken_out_removes_the_link(tmp_path):
    graph, meshes = _package(tmp_path)
    model, comps, _ = _build(graph, meshes,
                             exclude=["arm-1/upper-1", "arm-1/hand-1"])
    assert "arm-1" not in comps and "arm-1" in model.excluded


def test_an_entry_that_names_nothing_is_reported(tmp_path):
    graph, meshes = _package(tmp_path)
    _, comps, notes = _build(graph, meshes, exclude=["gripper"])
    assert any("'gripper'" in n.message for n in notes)
    assert comps["arm-1"].sw_mass == pytest.approx(3 * MASS)


def test_a_part_that_cannot_be_taken_out_is_reported(tmp_path):
    """Without a mesh for the plate its triangles cannot be told from the
    arm's others: the entry is reported and the link is left as it was."""
    graph, meshes = _package(tmp_path, plate_mesh=False)
    model, comps, notes = _build(graph, meshes,
                                 exclude=["arm-1/hand-1/plate-1"])
    assert any("arm-1/hand-1/plate-1" in n.message for n in notes)
    assert comps["arm-1"].sw_mass == pytest.approx(3 * MASS)
    assert comps["arm-1"].mesh_file == "meshes/arm.stl"
    assert "arm-1/hand-1/plate-1" not in model.excluded


def _arm_points(tmp_path, comps):
    return np.unique(np.round(trimesh.load(
        tmp_path / comps["arm-1"].mesh_file, force="mesh").vertices, 6)
        + 0.0, axis=0)


def test_a_part_left_in_without_a_mesh_stays_as_the_file_draws_it(tmp_path):
    """Only the part taken out is looked for in the file's mesh."""
    graph, meshes = _package(tmp_path, plate_mesh=False)
    _, comps, notes = _build(graph, meshes, exclude=["arm-1/hand-1/fore-1"])
    assert not notes
    assert comps["arm-1"].sw_mass == pytest.approx(2 * MASS)
    np.testing.assert_allclose(_arm_points(tmp_path, comps),
                               _corners(_at(), HAND @ PLATE), atol=1e-6)


def test_a_part_its_own_document_hides_does_not_appear(tmp_path):
    """The file's mesh shows no plate, which the graph does not tell; taking
    out the fore bar does not bring the plate in."""
    graph, meshes = _package(tmp_path)
    trimesh.util.concatenate([_box(), _box().apply_transform(
        HAND @ FORE)]).export(os.path.join(meshes, "arm.stl"))
    _, comps, notes = _build(graph, meshes, exclude=["arm-1/hand-1/fore-1"])
    assert not notes
    np.testing.assert_allclose(_arm_points(tmp_path, comps),
                               _corners(_at()), atol=1e-6)


@pytest.mark.parametrize("how", ["exclude", "hidden"])
def test_a_part_the_robot_poses_elsewhere_is_found_where_the_file_has_it(
        tmp_path, how):
    """Only the part left out has moved: its triangles are in the file's
    mesh where the document has them, not where the robot does."""
    graph, meshes = _package(tmp_path)
    away = np.reshape(graph.deep_worlds["arm-1/hand-1/plate-1"], (4, 4)) \
        @ _at(z=0.07)
    graph.deep_worlds["arm-1/hand-1/plate-1"] = [
        float(v) for v in away.ravel()]
    config = {}
    if how == "exclude":
        config = {"exclude": ["arm-1/hand-1/plate-1"]}
    else:
        graph.hidden = ["arm-1/hand-1/plate-1"]
    _, comps, notes = _build(graph, meshes, **config)
    assert not notes
    np.testing.assert_allclose(_arm_points(tmp_path, comps),
                               _corners(_at(), HAND @ FORE), atol=1e-6)


def test_nothing_excluded_writes_the_same_files(tmp_path):
    graph, meshes = _package(tmp_path)
    before = sorted(os.listdir(meshes))
    plain = _urdf(tmp_path, graph, meshes)
    assert _urdf(tmp_path, graph, meshes, exclude=[]) == plain
    assert sorted(os.listdir(meshes)) == before
    assert "meshes/arm.stl" in plain or "arm.stl" in plain
