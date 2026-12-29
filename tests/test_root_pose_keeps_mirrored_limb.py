"""A root frame change keeps a mirrored limb where it is.

A ``mirror_limbs:`` copy is reflected through a plane of the root frame, and
``root_rpy`` / ``root_xyz`` turn and shift that frame.  A root frame change
moves no link against another, so the copy has to stay against the side it
mirrors: the plane is renamed to the same plane of the new root frame, as a
re-root does.  A turn that leaves no plane of the root frame on that plane is
refused.

Two edits change the root as a side effect, and are held to the same rule:
an SW2URDF mode change (the add-in's configuration roots the robot in the
frame it authored) and, in a joints.yaml without ``base:``, an exclusion
that moves the mate-graph hub to another part.
"""

import urllib.parse
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
import yaml
from lf_files import write_lf
from test_config_invariants import (
    ROOT,
    _build,
    _copy_example,
    _fk,
    _ok,
    _origin,
    _post,
    _random_q,
    _relative,
    _serve,
    _served,
    _urdf_path,
)

EXAMPLE = ROOT / "examples" / "hook_robot"
PREFIX = "mirrored_"
# root_rpy is written with 6 significant digits: a quarter turn is 1.5708
ATOL = 1e-4


def _key(model, urdf_name):
    return next(k for k, n in model.names.items() if n == urdf_name)


def _mirrored(pkg, base):
    """Make the arm the root and mirror the body hanging from it.

    Returns
    -------
    (str, pathlib.Path)
        The source link's URDF name and the package's joints.yaml.
    """
    model = _served(pkg)
    arm = next(n for n in model.names.values() if n.startswith("arm_"))
    _ok(base, "/api/set_base", {"link": arm})
    model = _served(pkg)
    source = next(j.child for j in model.movable()
                  if j.parent == model.root)
    _ok(base, "/api/set_mirror_limb", {
        "link": model.names[source], "on": True, "plane": "xz",
        "prefix": PREFIX})
    return model.names[source], pkg / f"{pkg.name}.joints.yaml"


def _shapes(pkg, source, q_seed):
    """Every link's mesh vertices in the source link's frame.

    A renamed plane may give a generated link another frame (the reflected
    link frame follows the plane's name), so what has to stay is the shape,
    at the same joint values.

    Returns
    -------
    dict
        ``{URDF link name: (N, 3) array}``.
    """
    urdf = _urdf_path(pkg)
    model = _served(pkg)
    q = _random_q(model, np.random.default_rng(q_seed)) if q_seed else {}
    world = _relative(_fk(model, q), _key(model, source))
    out = {}
    for link in ET.parse(urdf).getroot().findall("link"):
        visual = link.find("visual")
        if visual is None:
            continue
        mesh = visual.find("geometry/mesh")
        path = urdf.parent / urllib.parse.unquote(mesh.get("filename"))
        verts = trimesh.load(path, force="mesh").vertices
        pose = world[_key(model, link.get("name"))] @ _origin(
            visual.find("origin"))
        out[link.get("name")] = verts @ pose[:3, :3].T + pose[:3, 3]
    return out


def _assert_same_shapes(a, b, what):
    assert set(a) == set(b), what
    moved = [n for n in a
             if a[n].shape != b[n].shape
             or not np.allclose(a[n], b[n], atol=ATOL)]
    assert not moved, (what, moved)


def test_turning_the_root_keeps_a_mirrored_limb(tmp_path):
    pkg = tmp_path / EXAMPLE.name
    _copy_example(EXAMPLE, pkg)
    _build(pkg)
    seeds = (0, 7)
    with _serve(pkg) as base:
        source, yml = _mirrored(pkg, base)
        before = [_shapes(pkg, source, s) for s in seeds]
        assert any(n.startswith(PREFIX) for n in before[0])
        _ok(base, "/api/set_root_pose", {"rpy": [0.0, 0.0, -np.pi / 2]})
        turned = [_shapes(pkg, source, s) for s in seeds]
        plane = yaml.safe_load(yml.read_text())["mirror_limbs"][0]["plane"]
        # the numeric fields back to zero bring the name back
        _ok(base, "/api/set_root_pose",
            {"absolute": {"rpy": [0, 0, 0], "xyz": [0, 0, 0]}})
        back = [_shapes(pkg, source, s) for s in seeds]
        plane_back = yaml.safe_load(
            yml.read_text())["mirror_limbs"][0]["plane"]
    for s, b, t, k in zip(seeds, before, turned, back):
        _assert_same_shapes(b, t, f"turned, seed {s}")
        _assert_same_shapes(b, k, f"back, seed {s}")
    assert plane == "yz"
    assert plane_back == "xz"


def test_a_root_turn_no_plane_keeps_is_refused(tmp_path):
    pkg = tmp_path / EXAMPLE.name
    _copy_example(EXAMPLE, pkg)
    _build(pkg)
    with _serve(pkg) as base:
        _source, yml = _mirrored(pkg, base)
        text, urdf = yml.read_bytes(), _urdf_path(pkg).read_bytes()
        code, reply = _post(base, "/api/set_root_pose",
                            {"rpy": [0.0, 0.0, np.pi / 6]})
    assert code == 409, reply
    assert "keep the root frame" in reply["error"]
    assert yml.read_bytes() == text
    assert _urdf_path(pkg).read_bytes() == urdf


# ------------------------------------------- edits that move the root as well
def _copy_reflection(pkg):
    """The reflection of the assembly that carries each mirrored link of
    ``pkg``'s build onto its source, whatever frame gauge the plane gives
    the copy.

    A copy's frame is ``M @ W @ S`` for its source's frame ``W``, the
    reflection ``M`` and the plane's own sign matrix ``S``, so
    ``W' @ S @ inv(W)`` is ``M``: the plane the copy is reflected through,
    in CAD world.

    Returns
    -------
    numpy.ndarray
        4x4; every mirrored link gives the same one.
    """
    import contextlib
    import io

    from sw2robot.exporter.limb_mirror import PLANES
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import GraphState
    from sw2robot.exporter.variant import link_frames

    cfg = yaml.safe_load((pkg / f"{pkg.name}.joints.yaml").read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        model = build_model(GraphState.load(str(pkg / "graph.json")),
                            config=cfg, meshes_dir=str(pkg / "meshes"))
    S = np.diag([*PLANES[cfg["mirror_limbs"][0]["plane"]], 1.0])
    frames = link_frames(model)
    found = [frames[c.link_name] @ S @ np.linalg.inv(frames[c.mirrored_from])
             for c in model.components if getattr(c, "mirrored_from", None)]
    assert found
    for m in found[1:]:
        np.testing.assert_allclose(m, found[0], atol=1e-9)
    return found[0]


def _turned(yaw):
    m = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    m[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    return m


def _package(tmp_path, graph, cfg):
    from sw2robot.exporter.export import build

    pkg = tmp_path / graph.robot_name
    (pkg / "meshes").mkdir(parents=True)
    graph.save(str(pkg / "graph.json"))
    yml = pkg / f"{pkg.name}.joints.yaml"
    write_lf(yml, yaml.safe_dump(cfg, sort_keys=False))
    build(str(pkg), config_path=str(yml), check_geometry=False)
    return pkg, yml


def test_an_sw2urdf_mode_change_keeps_a_mirrored_limb(tmp_path):
    """An embedded SW2URDF configuration roots the robot in the frame it
    authored for the root link, here turned against the part: turning the
    mode off roots it in the part's own frame."""
    from test_sw2urdf_config import _graph

    graph = _graph()
    origin = next(c for c in graph.coordinate_systems
                  if c.name == "base_origin")
    origin.document_from_frame = [float(v)
                                  for v in _turned(np.pi / 2).flatten()]
    pkg, yml = _package(tmp_path, graph, {
        "sw2urdf_config": "auto", "base": "base_link-1",
        "mirror_limbs": [{"root": "hip_link-1", "plane": "xz",
                          "prefix": PREFIX}]})
    before = _copy_reflection(pkg)
    with _serve(pkg) as base:
        reply = _ok(base, "/api/set_sw2urdf_mode", {"mode": "off"})
        off = _copy_reflection(pkg)
        plane = yaml.safe_load(yml.read_text())["mirror_limbs"][0]["plane"]
        _ok(base, "/api/set_sw2urdf_mode", {"mode": "auto"})
        back = yaml.safe_load(yml.read_text())["mirror_limbs"][0]["plane"]
    assert reply["mirror_planes_renamed"] == ["hip_link-1: xz -> yz"]
    assert (plane, back) == ("yz", "xz")
    np.testing.assert_allclose(off, before, atol=1e-9)


def _hub_graph(other_at):
    """Two hubs: ``x`` (three mates, turned a quarter about Z at
    ``other_at``) and the fixed ``h`` (two).  Without a ``base:`` the root
    is ``x`` until ``c``, its third mate, is excluded."""
    from test_classify_geo import Z, coinc_planes, conc, dup
    from test_expand import _comp, _edge

    from sw2robot.exporter.state import GraphState

    def hinge(a, b, p):
        return _edge(a, b, dup(conc(p, Z), coinc_planes(p, Z)))

    h = _comp("h-1", "h_1")
    h.fixed = True
    x = _comp("x-1", "x_1")
    w = _turned(np.pi / 2)
    w[:3, 3] = other_at
    x.world = [float(v) for v in w.flatten()]
    parts = [h, x, _comp("a-1", "a_1", xyz=(0.1, 0.05, 0)),
             _comp("b-1", "b_1", xyz=(0.1, -0.05, 0)),
             _comp("c-1", "c_1", xyz=(0.3, 0, 0))]
    return GraphState(
        robot_name="hubs", source_assembly="hubs.SLDASM", components=parts,
        edges=[hinge("h-1", "a-1", [0.1, 0.05, 0]),
               hinge("h-1", "b-1", [0.1, -0.05, 0]),
               hinge("x-1", "a-1", [0.15, 0.05, 0]),
               hinge("x-1", "b-1", [0.15, -0.05, 0]),
               hinge("x-1", "c-1", [0.3, 0, 0])],
        ground=["h-1"])


HUB_CFG = {"mirror_limbs": [{"root": "a_1", "plane": "xz",
                             "prefix": PREFIX}]}


def test_an_exclusion_that_moves_the_root_keeps_a_mirrored_limb(tmp_path):
    pkg, yml = _package(tmp_path, _hub_graph((0, 0, 0.05)), HUB_CFG)
    before = _copy_reflection(pkg)
    with _serve(pkg) as base:
        reply = _ok(base, "/api/set_exclude", {"name": "c-1"})
    assert reply["mirror_planes_renamed"] == ["a_1: xz -> yz"]
    np.testing.assert_allclose(_copy_reflection(pkg), before, atol=1e-9)


def test_an_exclusion_no_plane_survives_is_refused(tmp_path):
    pkg, yml = _package(tmp_path, _hub_graph((0.2, 0, 0)), HUB_CFG)
    text = yml.read_bytes()
    with _serve(pkg) as base:
        code, reply = _post(base, "/api/set_exclude", {"name": "c-1"})
    assert code == 409, reply
    assert "make a part the root first" in reply["error"]
    assert yml.read_bytes() == text


def _port_places(pkg, cfg, source):
    """Each port's frame in the frame of the link ``source``."""
    import contextlib
    import io

    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import GraphState
    from sw2robot.exporter.variant import _pose_matrix, link_frames

    with contextlib.redirect_stdout(io.StringIO()):
        model = build_model(GraphState.load(str(pkg / "graph.json")),
                            config=cfg, meshes_dir=str(pkg / "meshes"))
    frames = link_frames(model)
    return {p.name: np.linalg.inv(frames[source]) @ frames[p.parent_link]
            @ _pose_matrix(p.xyz, p.rpy) for p in model.ports}


def test_turning_the_root_keeps_a_port_on_a_mirrored_link(tmp_path):
    """A port on a generated link hangs on the copy, which a root frame
    change makes again in the turned frame: the edit owns it, and the port
    stays where it was on the copy."""
    cfg = {"base": "x-1", **HUB_CFG, "ports": [
        {"name": "tip", "parent": "a_1", "xyz": [0.01, -0.02, 0.03],
         "rpy": [0, 0, 0]},
        {"name": "tip_m", "parent": PREFIX + "a_1",
         "xyz": [0.01, -0.02, 0.03], "rpy": [0, 0, 0]}]}
    pkg, yml = _package(tmp_path, _hub_graph((0, 0, 0.05)), cfg)
    was = _port_places(pkg, cfg, "a_1")
    with _serve(pkg) as base:
        reply = _ok(base, "/api/set_root_pose", {"rpy": [np.pi / 2, 0, 0]})
    after = yaml.safe_load(yml.read_text())
    assert reply["mirror_planes_renamed"] == ["a_1: xz -> xy"]
    assert after["root_rpy"] == [1.5708, 0, 0]
    now = _port_places(pkg, after, "a_1")
    assert set(now) == {"tip", "tip_m"}
    for name in was:
        np.testing.assert_allclose(now[name], was[name], atol=ATOL)
