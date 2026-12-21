"""The dropped-geometry check on an assembly whose component names are not
ASCII (#71).

Link names carry the components' names transliterated (#52), while the graph
keeps them as authored.  Compared through a filter that dropped every
non-ASCII character, a path such as ``組件-1/立柱-2`` read as ``12`` and never
matched its link ``PengJia_1__LiZhu_2``.  With one mesh file shared by every
instance there was no other way to pair a visual with its part, so no
alignment was found, the check fell back to the identity, and every part read
as missing although nothing was lost.  Components left out with ``exclude:``
read as missing too.
"""
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("scipy")
pytest.importorskip("skrobot")

# the CAD assembly's root, away from the CAD origin, so the identity is wrong
ROOT = np.array([0.3, 0.2, 0.1])
POSTS = {"立柱-1": 0.0, "立柱-2": 0.2, "立柱-3": 0.4}


def _world(xyz):
    world = np.eye(4)
    world[:3, 3] = xyz
    return list(world.flatten())


def _shared_mesh_package(tmp_path, links):
    """A group sub-assembly ``組件-1`` of three identical posts on ONE mesh
    file.  ``links`` names the URDF link of each post; the first post is the
    base link.  Returns ``(urdf path, graph)``."""
    (tmp_path / "meshes").mkdir()
    (tmp_path / "urdf").mkdir()
    trimesh.creation.box(extents=(0.04, 0.03, 0.5)).export(
        tmp_path / "meshes" / "post.glb")
    graph = {
        "components": [{"name": "組件-1", "is_subassembly": True,
                        "part_path": "組件.SLDASM"}],
        "subassemblies": {"組件.SLDASM": {"components": [
            {"name": name, "mesh_file": "meshes/post.glb"}
            for name in POSTS]}},
        "deep_worlds": {"組件-1": _world(ROOT)},
    }
    graph["deep_worlds"].update({f"組件-1/{name}": _world(np.add(ROOT, (x, 0, 0)))
                                 for name, x in POSTS.items()})
    body = []
    for i, (name, x) in enumerate(POSTS.items()):
        body.append(f'<link name="{links[name]}"><visual><geometry>'
                    f'<mesh filename="../meshes/post.glb"/></geometry>'
                    f'</visual></link>')
        if i:
            body.append(f'<joint name="j{i}" type="fixed">'
                        f'<parent link="{links["立柱-1"]}"/>'
                        f'<child link="{links[name]}"/>'
                        f'<origin xyz="{x} 0 0"/></joint>')
    urdf = tmp_path / "urdf" / "group.urdf"
    urdf.write_text(f'<robot name="group">{"".join(body)}</robot>',
                    encoding="utf-8")
    return urdf, graph


def _drop_visual(urdf, link_name):
    tree = ET.parse(urdf)
    link = tree.getroot().find(f"link[@name='{link_name}']")
    link.remove(link.find("visual"))
    tree.write(urdf, encoding="utf-8")


_TRANSLITERATED = {"立柱-1": "base_link", "立柱-2": "PengJia_1__LiZhu_2",
                   "立柱-3": "PengJia_1__LiZhu_3"}


def test_transliterated_link_names_pair_with_cjk_paths(tmp_path):
    """Nothing is lost, so nothing is reported; a post really lost still is."""
    from sw2robot.exporter.validate import warn_dropped_geometry

    urdf, graph = _shared_mesh_package(tmp_path, _TRANSLITERATED)
    assert warn_dropped_geometry(str(tmp_path), str(urdf), graph) == []
    _drop_visual(urdf, "PengJia_1__LiZhu_3")
    assert warn_dropped_geometry(str(tmp_path), str(urdf), graph) == ["立柱-3"]


def test_no_alignment_is_reported_as_cannot_check(tmp_path, capsys):
    """Links renamed so that none names its post: no visual can be paired
    with a part, so the check cannot place the CAD scene.  It says so rather
    than reporting every part as missing."""
    from sw2robot.exporter.validate import warn_dropped_geometry

    urdf, graph = _shared_mesh_package(
        tmp_path, {"立柱-1": "base_link", "立柱-2": "left_post",
                   "立柱-3": "right_post"})
    capsys.readouterr()
    assert warn_dropped_geometry(str(tmp_path), str(urdf), graph) == []
    out = capsys.readouterr().out
    assert "cannot check" in out
    assert "MISSING" not in out


def test_excluded_components_are_not_reported(tmp_path, capsys):
    """A component removed with ``exclude:`` is meant to be absent."""
    from sw2robot.exporter.export import build
    from sw2robot.exporter.state import ComponentState, GraphState

    pkg = tmp_path / "pkg"
    (pkg / "meshes").mkdir(parents=True)
    parts = {"底座-1": (0, 0, 0), "擋板-1": (0.3, 0, 0), "限位槽-1": (0, 0.3, 0)}
    comps = []
    for i, (name, xyz) in enumerate(parts.items()):
        mesh = f"part{i}.glb"
        trimesh.creation.box(extents=(0.05 + 0.01 * i, 0.04, 0.03)).export(
            pkg / "meshes" / mesh)
        comps.append(ComponentState(
            name=name, link_name=f"part_{i}", world=_world(np.add(ROOT, xyz)),
            fixed=i == 0, mesh_file=f"meshes/{mesh}", material="ABS",
            density=1040.0, sw_mass=0.5, sw_com=[0, 0, 0],
            sw_inertia=[1, 0, 0, 1, 0, 1]))
    GraphState(robot_name="demo", source_assembly="x.SLDASM",
               components=comps).save(str(pkg / "graph.json"))
    graph = json.loads((pkg / "graph.json").read_text(encoding="utf-8"))
    graph["deep_worlds"] = {c.name: c.world for c in comps}
    (pkg / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    cfg = pkg / "demo.joints.yaml"
    cfg.write_text("base: 底座-1\nexclude: ['限位槽']\njoints:\n"
                   "  - {parent: 底座-1, child: 擋板-1, type: fixed}\n",
                   encoding="utf-8")
    capsys.readouterr()
    build(str(pkg), config_path=str(cfg))
    out = capsys.readouterr().out
    assert "dropped-geometry check skipped" not in out, out
    assert "MISSING" not in out, out


def _exclude_package(tmp_path, top, subs, exclude):
    """Build a package whose ``top`` components (with ``subs`` sub-assembly
    contents) are each a box, the first one fixed, with ``exclude:`` set.

    Each part ``(name, link_name, xyz, sub)`` gets its own mesh file; ``sub``
    names the sub-assembly file of a sub-assembly instance, whose composed
    mesh holds only its own box, not its children's.  Returns the build's
    printed output."""
    from sw2robot.exporter.export import build
    from sw2robot.exporter.state import ComponentState, GraphState, SubGraph

    pkg = tmp_path / "pkg"
    (pkg / "meshes").mkdir(parents=True)
    count = iter(range(1000))

    def _state(name, link, xyz, sub=None, top_level=True):
        i = next(count)
        mesh = f"part{i}.glb"
        trimesh.creation.box(extents=(0.05 + 0.01 * i, 0.04, 0.03)).export(
            pkg / "meshes" / mesh)
        return ComponentState(
            name=name, link_name=link, world=_world(xyz),
            fixed=top_level and i == 0, mesh_file=f"meshes/{mesh}",
            part_path=sub, is_subassembly=sub is not None, material="ABS",
            density=1040.0, sw_mass=0.5, sw_com=[0, 0, 0],
            sw_inertia=[1, 0, 0, 1, 0, 1])

    comps = [_state(name, link, np.add(ROOT, xyz), sub)
             for name, link, xyz, sub in top]
    sub_graphs = {path: SubGraph(components=[
        _state(name, link, xyz, top_level=False)
        for name, link, xyz, _sub in children]) for path, children in subs.items()}
    GraphState(robot_name="demo", source_assembly="x.SLDASM",
               components=comps, subassemblies=sub_graphs).save(
        str(pkg / "graph.json"))
    graph = json.loads((pkg / "graph.json").read_text(encoding="utf-8"))
    deep = {c.name: c.world for c in comps}
    for c in comps:
        for child in (sub_graphs.get(c.part_path).components
                      if c.part_path in sub_graphs else ()):
            world = (np.asarray(c.world).reshape(4, 4)
                     @ np.asarray(child.world).reshape(4, 4))
            deep[f"{c.name}/{child.name}"] = list(world.flatten())
    graph["deep_worlds"] = deep
    (pkg / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    cfg = pkg / "demo.joints.yaml"
    cfg.write_text(f"base: {top[0][0]}\nexclude: {json.dumps(exclude)}\n",
                   encoding="utf-8")
    build(str(pkg), config_path=str(cfg))


def test_exclude_by_a_link_name_the_path_does_not_spell(tmp_path, capsys):
    """The editor's Delete sends link names.  A link renamed away from its
    component's path is still the component the build left out."""
    top = [("底座-1", "part_0", (0, 0, 0), None),
           ("限位槽-1", "stop_block", (0, 0.3, 0), None)]
    capsys.readouterr()
    _exclude_package(tmp_path, top, {}, ["stop_block"])
    out = capsys.readouterr().out
    assert "dropped-geometry check skipped" not in out, out
    assert "MISSING" not in out, out


def test_a_kept_whole_part_matching_an_exclude_is_still_checked(
        tmp_path, capsys):
    """``exclude:`` removes top-level and expanded parts only.  A part inside
    a sub-assembly kept whole is not removed, even when its name holds the
    pattern, so geometry it lost is still reported."""
    top = [("base-1", "base", (0, 0, 0), None),
           ("stopper-1", "stopper", (0, 0.3, 0), None),
           ("arm-1", "arm", (0.3, 0, 0), "arm.SLDASM")]
    # the arm's composed mesh does not draw its pin, which sits away from it
    subs = {"arm.SLDASM": [("stopper_pin-1", "stopper_pin", (0, 0, 0.5),
                            None)]}
    capsys.readouterr()
    _exclude_package(tmp_path, top, subs, ["stopper"])
    out = capsys.readouterr().out
    assert "MISSING" in out, out
    # the warning lists each dropped part on a "- name" line below it
    listed = [line.strip()[2:] for line in out.split("MISSING", 1)[1]
              .splitlines() if line.strip().startswith("- ")]
    assert listed == ["stopper_pin-1"], out
