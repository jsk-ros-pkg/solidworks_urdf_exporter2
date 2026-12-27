"""A sub-assembly kept whole is drawn with its parts where the robot has them.

The extract writes a sub-assembly's mesh from its own document.  A flexible
instance poses its parts elsewhere in the robot, and its mass already follows
them; its shape must too, or its centre of mass lies outside it.

The fixture is an arm (``arm.SLDASM``) of two bars, the second bent in the
robot, on a base.  Every bar is a box of uniform density, so its record is
exact and the centre of mass must lie inside the drawn shape.
"""
import contextlib
import io
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh

from sw2robot.exporter import report
from sw2robot.exporter.geometry import urdf_origin_matrix
from sw2robot.exporter.linkref import component_index
from sw2robot.exporter.mass_model import combine, in_frame, record_inertial
from sw2robot.exporter.model import build_model
from sw2robot.exporter.pipeline import normal_output
from sw2robot.exporter.state import ComponentState, GraphState, SubGraph

BAR = (0.2, 0.02, 0.02)
MASS = 0.1
KEEP = {"no_expand": ["arm"]}


def _at(x=0.0, y=0.0, z=0.0, yaw=0.0):
    m = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    m[:2, :2] = [[c, -s], [s, c]]
    m[:3, 3] = (x, y, z)
    return m


STRAIGHT = _at(x=0.2)
BENT = _at(x=0.2, yaw=np.pi / 2)


def _box():
    """A bar from its own origin along +x."""
    mesh = trimesh.creation.box(BAR)
    mesh.apply_translation([BAR[0] / 2, 0, 0])
    return mesh


def _bar(name, world, **kw):
    a, b, c = BAR
    record = {"sw_mass": MASS, "sw_com": [a / 2, 0.0, 0.0],
              "sw_inertia": [MASS * (b * b + c * c) / 12, 0.0, 0.0,
                             MASS * (a * a + c * c) / 12, 0.0,
                             MASS * (a * a + b * b) / 12],
              "mesh_file": "meshes/bar.stl", **kw}
    return ComponentState(name=name, link_name=name.replace("-", "_"),
                          part_path="bar.SLDPRT",
                          world=[float(v) for v in world.ravel()], **record)


def _package(tmp_path, arms=(("arm-1", BENT),), **second):
    """A package of a base bar and one arm per entry of ``arms``, its second
    bar posed there; ``second`` overrides that bar's record."""
    meshes = tmp_path / "meshes"
    meshes.mkdir()
    _box().export(meshes / "bar.stl")
    straight = [_bar("upper-1", _at()), _bar("fore-1", STRAIGHT)]
    trimesh.util.concatenate(
        [_box(), _box().apply_transform(STRAIGHT)]).export(
            meshes / "arm.stl")
    info = combine(*(in_frame(record_inertial(p), np.reshape(p.world, (4, 4)))
                     for p in straight))
    sub = SubGraph(components=[straight[0],
                               straight[1].model_copy(update=second)])
    comps, deep = [_bar("base-1", _at(z=-0.1), fixed=True)], {}
    for i, (name, fore) in enumerate(arms):
        world = _at(y=0.5 * i, yaw=0.3)
        comps.append(ComponentState(
            name=name, link_name=name.replace("-", "_"),
            part_path="arm.SLDASM", is_subassembly=True,
            world=[float(v) for v in world.ravel()],
            mesh_file="meshes/arm.stl", sw_mass=info["mass"],
            sw_com=info["com"], sw_inertia=list(info["inertia"])))
        deep[name] = world
        deep[f"{name}/upper-1"] = world
        deep[f"{name}/fore-1"] = world @ fore
    graph = GraphState(
        robot_name="r", source_assembly="r.SLDASM", components=comps,
        subassemblies={"arm.SLDASM": sub}, ground=["base-1"], base="base-1",
        deep_worlds={k: [float(v) for v in m.ravel()]
                     for k, m in deep.items()})
    return graph, str(meshes)


def _build(graph, meshes, config=KEEP):
    with contextlib.redirect_stdout(io.StringIO()), \
            report.collecting() as notes:
        model = build_model(graph, config=dict(config), meshes_dir=meshes)
    return {c.name: c for c in model.components}, notes


def _vertices(meshes, comp):
    return np.asarray(trimesh.load(
        os.path.join(os.path.dirname(meshes), comp.mesh_file),
        force="mesh").vertices)


def _corners(*poses):
    return np.vstack([_box().apply_transform(T).vertices for T in poses])


def _same_points(a, b):
    def rows(v):
        return np.unique(np.round(v, 6) + 0.0, axis=0)
    np.testing.assert_allclose(rows(a), rows(b), atol=1e-6)


def test_a_bent_instance_is_drawn_bent(tmp_path):
    graph, meshes = _package(tmp_path)
    comps, notes = _build(graph, meshes)
    _same_points(_vertices(meshes, comps["arm-1"]), _corners(_at(), BENT))
    assert not notes


@pytest.mark.parametrize("tag", ["visual", "collision"])
def test_centre_of_mass_is_inside_the_shape(tmp_path, tag):
    """Any positive density puts it in the convex hull, in the visual and in
    the collision shape, as the URDF places them."""
    graph, meshes = _package(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        out = normal_output(graph, dict(KEEP), meshes_dir=meshes,
                            urdf_path=str(tmp_path / "urdf" / "r.urdf"))
    link = next(el for el in ET.fromstring(out.urdf).iter("link")
                if el.get("name").startswith("arm"))
    shape = link.find(tag)
    mesh = trimesh.load(tmp_path / "urdf" /
                        shape.find("geometry/mesh").get("filename"),
                        force="mesh")
    mesh.apply_transform(urdf_origin_matrix(shape.find("origin")))
    com = urdf_origin_matrix(link.find("inertial/origin"))[:3, 3]
    assert trimesh.convex.convex_hull(mesh).contains([com])[0]


def test_an_instance_as_its_document_has_it_keeps_the_files_mesh(tmp_path):
    graph, meshes = _package(tmp_path, arms=[("arm-1", STRAIGHT)])
    before = sorted(os.listdir(meshes))
    comps, notes = _build(graph, meshes)
    assert comps["arm-1"].mesh_file == "meshes/arm.stl"
    assert sorted(os.listdir(meshes)) == before and not notes


def test_instances_share_a_shape_only_when_posed_alike(tmp_path):
    other = _at(x=0.2, yaw=-np.pi / 2)
    graph, meshes = _package(tmp_path, arms=[
        ("arm-1", BENT), ("arm-2", other), ("arm-3", BENT),
        ("arm-4", STRAIGHT)])
    comps, _ = _build(graph, meshes)
    files = [comps[f"arm-{i}"].mesh_file for i in range(1, 5)]
    assert files[0] == files[2] and len(set(files)) == 3
    assert files[3] == "meshes/arm.stl"
    _same_points(_vertices(meshes, comps["arm-2"]), _corners(_at(), other))


@pytest.mark.parametrize("base", ["arm-1", "arm-2"])
def test_each_instance_of_a_file_is_drawn_in_its_own_pose(tmp_path, base):
    """Through to the URDF, where the root is named ``base_link`` and no
    longer tells its instance: its neighbour's pose does."""
    poses = {"arm-1": BENT, "arm-2": _at(x=0.2, yaw=-np.pi / 2)}
    graph, meshes = _package(tmp_path, arms=poses.items())
    graph.ground, graph.base = [base], base
    with contextlib.redirect_stdout(io.StringIO()):
        out = normal_output(graph, dict(KEEP), meshes_dir=meshes,
                            urdf_path=str(tmp_path / "urdf" / "r.urdf"))
    links = {el.get("name"): el for el in ET.fromstring(out.urdf).iter("link")}
    other, = set(poses) - {base}
    for name, link in (("base_link", base), (other.replace("-", "_"), other)):
        for shape in ("visual", "collision"):
            mesh = links[name].find(f"{shape}/geometry/mesh").get("filename")
            points = trimesh.load(os.path.join(
                meshes, os.path.basename(mesh)), force="mesh").vertices
            _same_points(points, _corners(_at(), poses[link]))


def test_a_changed_part_is_not_drawn_from_the_old_shape(tmp_path):
    """The shape's name follows the part meshes' content, whatever their
    modification times say."""
    graph, meshes = _package(tmp_path)
    old = _build(graph, meshes)[0]["arm-1"].mesh_file
    bar = os.path.join(meshes, "bar.stl")
    _box().apply_scale([1.0, 2.0, 1.0]).export(bar)
    os.utime(bar, (0, 0))
    comp = _build(graph, meshes)[0]["arm-1"]
    assert comp.mesh_file != old
    assert np.ptp(_vertices(meshes, comp)[:, 2]) == pytest.approx(BAR[2])
    assert _vertices(meshes, comp)[:, 1].min() == pytest.approx(-BAR[1])


def test_a_hidden_part_is_not_drawn(tmp_path):
    graph, meshes = _package(tmp_path)
    graph.hidden = ["arm-1/upper-1"]
    _same_points(_vertices(meshes, _build(graph, meshes)[0]["arm-1"]),
                 _corners(BENT))


def test_a_hidden_part_is_not_drawn_when_nothing_moved(tmp_path):
    """The file's mesh holds every part the instance's own document shows;
    one the robot hides is left out though no shown part moved."""
    graph, meshes = _package(tmp_path, arms=[("arm-1", STRAIGHT)])
    graph.hidden = ["arm-1/upper-1"]
    comps, notes = _build(graph, meshes)
    assert comps["arm-1"].mesh_file != "meshes/arm.stl" and not notes
    _same_points(_vertices(meshes, comps["arm-1"]), _corners(STRAIGHT))


def test_a_hidden_part_is_left_out_of_the_collision_too(tmp_path):
    graph, meshes = _package(tmp_path, arms=[("arm-1", STRAIGHT)])
    graph.hidden = ["arm-1/fore-1"]
    with contextlib.redirect_stdout(io.StringIO()):
        out = normal_output(graph, dict(KEEP), meshes_dir=meshes,
                            urdf_path=str(tmp_path / "urdf" / "r.urdf"))
    link = next(el for el in ET.fromstring(out.urdf).iter("link")
                if el.get("name").startswith("arm"))
    for shape in ("visual", "collision"):
        mesh = link.find(f"{shape}/geometry/mesh").get("filename")
        assert os.path.basename(mesh) != "arm.stl"
        points = trimesh.load(os.path.join(
            meshes, os.path.basename(mesh)), force="mesh").vertices
        _same_points(points, _corners(_at()))


def test_an_instance_with_every_part_hidden_keeps_the_files_mesh_unmoved(
        tmp_path):
    """The graph does not tell which parts the document itself hides, so a
    shown instance whose parts the robot all hides keeps the file's mesh
    while nothing moved."""
    graph, meshes = _package(tmp_path, arms=[("arm-1", STRAIGHT)])
    graph.hidden = ["arm-1/upper-1", "arm-1/fore-1"]
    comps, notes = _build(graph, meshes)
    assert comps["arm-1"].mesh_file == "meshes/arm.stl" and not notes


def test_an_instance_with_every_part_hidden_is_drawn_bent(tmp_path):
    """The build draws a shown instance whose parts the robot all hides, so
    its shape is bent too."""
    graph, meshes = _package(tmp_path)
    graph.hidden = ["arm-1/upper-1", "arm-1/fore-1"]
    _same_points(_vertices(meshes, _build(graph, meshes)[0]["arm-1"]),
                 np.vstack([_corners(_at()), _corners(BENT)]))


@pytest.mark.parametrize("fore, second, why", [
    (BENT, {"mesh_file": None}, "no mesh"),
    (_at(x=90.0), {}, "90 m away"),
])
def test_a_shape_that_cannot_be_made_is_reported(tmp_path, fore, second, why):
    graph, meshes = _package(tmp_path, arms=[("arm-1", fore)], **second)
    if second:          # the upper bar moves, the fore bar has no mesh
        graph.deep_worlds["arm-1/upper-1"] = [
            float(v) for v in (_at(yaw=0.3) @ _at(y=0.1)).ravel()]
    comps, notes = _build(graph, meshes)
    assert comps["arm-1"].mesh_file == "meshes/arm.stl"
    note, = [n for n in notes if "drawn as its own document" in n.message]
    assert why in note.message and note.subject == "arm_1"


def test_a_part_mesh_that_cannot_be_read_is_reported(tmp_path):
    """Each format's reader fails in its own way: a 3DXML is a zip."""
    graph, meshes = _package(tmp_path, mesh_file="meshes/fore.3dxml")
    (tmp_path / "meshes" / "fore.3dxml").touch()
    comps, notes = _build(graph, meshes)
    assert comps["arm-1"].mesh_file == "meshes/arm.stl"
    note, = [n for n in notes if "drawn as its own document" in n.message]
    assert "'fore-1'" in note.message and "cannot be read" in note.message


def test_a_shape_that_cannot_be_written_stops_the_build(tmp_path,
                                                       monkeypatch):
    """A refused write is not a shape that cannot be made: no package may
    be written that lacks it (see write_failure)."""
    from sw2robot.exporter import posed_mesh
    from sw2robot.exporter.write_failure import OutputNotWritten

    def refused(tmp, _data):
        raise PermissionError(13, "Access is denied", tmp)

    monkeypatch.setattr(posed_mesh, "write_bytes", refused)
    graph, meshes = _package(tmp_path)
    with pytest.raises(OutputNotWritten) as e:
        _build(graph, meshes)
    assert "Access is denied" in str(e.value)


def test_a_part_mesh_that_is_missing_is_reported(tmp_path):
    """A part mesh that cannot be opened is read, not written: a note."""
    graph, meshes = _package(tmp_path, mesh_file="meshes/fore.stl")
    comps, notes = _build(graph, meshes)
    assert comps["arm-1"].mesh_file == "meshes/arm.stl"
    note, = [n for n in notes if "drawn as its own document" in n.message]
    assert "cannot be read" in note.message


def test_an_opposite_hand_configuration_keeps_the_files_mesh(tmp_path):
    """Its file's mesh is exported in that configuration; the graph's parts
    are those of the configuration it mirrors and only look posed apart."""
    mirror = np.diag([1.0, -1.0, 1.0, 1.0])
    bent = {"world": [float(v) for v in _at(x=0.2, yaw=0.5).ravel()]}
    graph, meshes = _package(
        tmp_path, arms=[("arm-1", mirror @ _at(x=0.2, yaw=0.5) @ mirror)],
        **bent)
    sub = graph.subassemblies["arm.SLDASM"]
    info = combine(*(in_frame(in_frame(record_inertial(p),
                                       np.reshape(p.world, (4, 4))), mirror)
                     for p in sub.components))
    arm = graph.components[1]
    arm.sw_com, arm.sw_inertia = info["com"], list(info["inertia"])
    comps, notes = _build(graph, meshes)
    assert comps["arm-1"].mesh_file == "meshes/arm.stl" and not notes
    graph.hidden = ["arm-1/upper-1"]
    comps, notes = _build(graph, meshes)
    assert comps["arm-1"].mesh_file == "meshes/arm.stl" and not notes


def test_a_config_key_naming_the_files_mesh_still_names_the_link(tmp_path):
    graph, meshes = _package(tmp_path)
    comps, _ = _build(graph, meshes)
    index = component_index(list(comps.values()))
    assert index.resolve("arm")[0] == "arm_1"


TIP = _at(x=0.4)
RED, BLUE, GREEN = ([255, 0, 0, 255], [0, 0, 255, 255], [0, 255, 0, 255])


def _plate_package(tmp_path, shown, file_mesh="arm.glb", tip_mesh=None,
                   tip=TIP):
    """A base and one arm kept whole, as its document has it, of three bars
    ``upper``, ``fore`` and ``tip``, the tip at ``tip``.  The file's mesh
    holds the bars of ``shown`` (those its own document shows), coloured
    red, blue and green; ``tip_mesh`` is another mesh for the tip bar."""
    meshes = tmp_path / "meshes"
    meshes.mkdir()
    _box().export(meshes / "bar.stl")
    poses = {"upper-1": _at(), "fore-1": STRAIGHT, "tip-1": tip}
    colours = {"upper-1": RED, "fore-1": BLUE, "tip-1": GREEN}
    pieces = []
    for name in shown:
        piece = _box().apply_transform(poses[name])
        piece.visual.face_colors = colours[name]
        pieces.append(piece)
    trimesh.util.concatenate(pieces).export(meshes / file_mesh)
    bars = [_bar(name, pose) for name, pose in poses.items()]
    if tip_mesh is not None:
        tip_mesh.export(meshes / "tip.stl")
        bars[2] = bars[2].model_copy(update={"mesh_file": "meshes/tip.stl"})
    info = combine(*(in_frame(record_inertial(p), np.reshape(p.world, (4, 4)))
                     for p in bars))
    world = _at(yaw=0.3)
    arm = ComponentState(
        name="arm-1", link_name="arm_1", part_path="arm.SLDASM",
        is_subassembly=True, world=[float(v) for v in world.ravel()],
        mesh_file=f"meshes/{file_mesh}", sw_mass=info["mass"],
        sw_com=info["com"], sw_inertia=list(info["inertia"]))
    deep = {"arm-1": world, **{f"arm-1/{name}": world @ pose
                               for name, pose in poses.items()}}
    graph = GraphState(
        robot_name="r", source_assembly="r.SLDASM",
        components=[_bar("base-1", _at(z=-0.1), fixed=True), arm],
        subassemblies={"arm.SLDASM": SubGraph(components=bars)},
        ground=["base-1"], base="base-1",
        deep_worlds={k: [float(v) for v in m.ravel()]
                     for k, m in deep.items()})
    return graph, str(meshes)


def _triangles(meshes, comp):
    mesh = trimesh.load(os.path.join(os.path.dirname(meshes),
                                     comp.mesh_file), force="mesh")
    return mesh, {tuple(sorted(map(tuple, np.round(t, 6) + 0.0)))
                  for t in mesh.triangles}


def test_a_hidden_part_in_the_files_mesh_is_taken_out_of_it(tmp_path):
    """Nothing moved: the hidden part's triangles go, the rest of the
    file's mesh stays as it is, colours too."""
    graph, meshes = _plate_package(tmp_path, ["upper-1", "fore-1", "tip-1"])
    graph.hidden = ["arm-1/fore-1"]
    comps, notes = _build(graph, meshes)
    assert comps["arm-1"].mesh_file != "meshes/arm.glb" and not notes
    mesh, got = _triangles(meshes, comps["arm-1"])
    _same_points(mesh.vertices, _corners(_at(), TIP))
    whole = trimesh.load(tmp_path / "meshes" / "arm.glb", force="mesh")
    keep = np.r_[0:12, 24:36]
    assert got == {tuple(sorted(map(tuple, np.round(t, 6) + 0.0)))
                   for t in whole.triangles[keep]}
    colours = {tuple(c) for c in mesh.visual.face_colors}
    assert colours == {tuple(RED), tuple(GREEN)}


def test_a_hidden_part_absent_from_the_files_mesh_keeps_it(tmp_path):
    """Its own document hides the part too: the file's mesh is used as it
    is, under its own name and without a note."""
    graph, meshes = _plate_package(tmp_path, ["upper-1", "tip-1"])
    graph.hidden = ["arm-1/fore-1"]
    before = sorted(os.listdir(meshes))
    comps, notes = _build(graph, meshes)
    assert comps["arm-1"].mesh_file == "meshes/arm.glb" and not notes
    assert sorted(os.listdir(meshes)) == before


def test_a_part_its_own_document_hides_does_not_appear(tmp_path):
    """The tip is hidden in the sub-assembly's document only, so in no
    list; the fore bar the robot hides is in the file's mesh.  Only the
    upper bar is drawn."""
    graph, meshes = _plate_package(tmp_path, ["upper-1", "fore-1"])
    graph.hidden = ["arm-1/fore-1"]
    comps, notes = _build(graph, meshes)
    assert not notes
    _same_points(_vertices(meshes, comps["arm-1"]), _corners(_at()))


def test_a_hidden_part_partly_in_the_files_mesh_is_reported(tmp_path):
    """The tip's mesh is another configuration than the file's mesh holds:
    half its triangles are found.  Nothing is guessed: the file's mesh
    stays and the note names the part."""
    other = trimesh.util.concatenate(
        [_box(), _box().apply_translation([0.0, 0.0, 0.05])])
    graph, meshes = _plate_package(tmp_path, ["upper-1", "fore-1", "tip-1"],
                                   tip_mesh=other)
    graph.hidden = ["arm-1/tip-1"]
    comps, notes = _build(graph, meshes)
    assert comps["arm-1"].mesh_file == "meshes/arm.glb"
    note, = [n for n in notes if "drawn as its own document" in n.message]
    assert "'arm-1/tip-1' (12 of its 24 triangles)" in note.message
    assert note.subject == "arm_1"


def test_a_hidden_part_on_a_shown_one_takes_only_its_own_triangles(
        tmp_path):
    """Two parts at one place share every triangle: hiding one leaves the
    other's."""
    graph, meshes = _plate_package(tmp_path, ["upper-1", "fore-1", "tip-1"],
                                   tip=STRAIGHT)
    graph.hidden = ["arm-1/tip-1"]
    comps, notes = _build(graph, meshes)
    assert not notes
    mesh, _ = _triangles(meshes, comps["arm-1"])
    assert len(mesh.faces) == 24
    _same_points(mesh.vertices, _corners(_at(), STRAIGHT))
