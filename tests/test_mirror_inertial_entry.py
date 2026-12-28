"""A source link's ``inertial:`` entry holds for its ``mirror_limbs:`` copy,
reflected the way the rest of the copy is.

The entry is written in the source's link frame; the copy's link frame is
that frame reflected, so the copy gets the same mass, the centre of mass
reflected and the tensor ``S I S``.  The expected values are worked out
here from the reflection matrix, and checked against where the centre of
mass sits in space: the copy's is the source's, reflected through the
robot's plane.
"""
import contextlib
import io
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh
from test_loop_mimic import _comp, _graph, _hinge_z

from sw2robot.exporter import link_settings as ls

PLANES = {"xz": (1, -1, 1), "yz": (-1, 1, 1), "xy": (1, 1, -1)}
# all six tensor terms non-zero, and a valid tensor
FULL = {"mass": 0.3, "com": [0.011, 0.022, 0.033],
        "ixx": 3e-4, "ixy": 1e-5, "ixz": -2e-5, "iyy": 4e-4, "iyz": 3e-5,
        "izz": 5e-4}
TENSOR = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")


def _part(name, xyz, fixed=False, turned=False):
    comp = _comp(name, xyz, fixed=fixed)
    if turned:
        # the part's own frame is not its link's: turned about x and z
        c, s = np.cos(0.7), np.sin(0.7)
        rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        w = np.eye(4)
        w[:3, :3] = rz @ rx
        w[:3, 3] = xyz
        comp.world = [float(v) for v in w.flatten()]
    comp.mesh_file = f"meshes/{name}.stl"
    comp.material, comp.density = "Aluminium", 2700.0
    comp.sw_mass, comp.sw_com = 0.2, [0.01, 0.02, 0.03]
    comp.sw_inertia = [2e-4, 1e-5, 2e-5, 3e-4, 3e-5, 4e-4]
    return comp


def _build(tmp_path, rows, plane="xz", base="base"):
    """The model and URDF of a 'base' with an 'arm' on a hinge and a
    'plate' fixed to the arm (its part frame turned), the arm limb
    mirrored as ``right_arm`` / ``right_plate``."""
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.urdf_writer import render_urdf

    parts = [_part("base", (0, 0, 0), fixed=True),
             _part("arm", (0.1, 0.5, 0.2)),
             _part("plate", (0.1, 0.7, 0.3), turned=True)]
    edges = [_hinge_z("base", "arm", (0.1, 0.5, 0.2)),
             _hinge_z("arm", "plate", (0.1, 0.7, 0.3))]
    joints = [{"parent": "base", "child": "arm", "type": "revolute",
               "lower": -1.0, "upper": 1.0},
              {"parent": "arm", "child": "plate", "type": "fixed"}]
    if base == "stand":
        # another root: a turned stand the base is welded to
        parts.append(_part("stand", (0.05, -0.1, -0.3), turned=True))
        edges.append(_hinge_z("stand", "base", (0.0, 0.0, -0.1)))
        joints.append({"parent": "stand", "child": "base", "type": "fixed"})
    graph = _graph(parts, edges, [base])
    cfg = {"base": base, "joints": joints,
           "mirror_limbs": [{"root": "arm", "plane": plane,
                             "prefix": "right_"}],
           **rows}
    meshes = tmp_path / "meshes"
    os.makedirs(meshes, exist_ok=True)
    for name in ("base", "arm", "plate", "stand"):
        trimesh.creation.box((0.1, 0.05, 0.02)).export(meshes / f"{name}.stl")
    with contextlib.redirect_stdout(io.StringIO()):
        model = build_model(graph, config=cfg, meshes_dir=str(meshes))
        urdf, _ = render_urdf(model, str(tmp_path / "urdf" / "t.urdf"))
    return model, ET.fromstring(urdf)


def _inertial(root, link):
    """``(mass, com, {tensor field: value})`` of ``link`` in the URDF."""
    el = root.find(f"link[@name='{link}']/inertial")
    com = [float(v) for v in el.find("origin").get("xyz").split()]
    tensor = el.find("inertia")
    return (float(el.find("mass").get("value")), np.array(com),
            {k: float(tensor.get(k)) for k in TENSOR})


def _reflected(com, tensor, signs):
    """``S @ com`` and ``S I S`` worked out from the matrix."""
    S = np.diag(np.asarray(signs, float))
    t = tensor
    inertia = np.array([[t["ixx"], t["ixy"], t["ixz"]],
                        [t["ixy"], t["iyy"], t["iyz"]],
                        [t["ixz"], t["iyz"], t["izz"]]])
    out = S @ inertia @ S
    return S @ np.asarray(com, float), {
        k: out[i, j] for k, (i, j) in zip(TENSOR, ((0, 0), (0, 1), (0, 2),
                                                  (1, 1), (1, 2), (2, 2)))}


def _pose(model, link):
    """``link``'s frame in the root link's frame."""
    from sw2robot.exporter.limb_mirror import link_anchors
    root = next(c.link_name for c in model.components
                if not any(j.child == c.link_name for j in model.joints))
    return link_anchors(model.joints, root)[link]


def _assert_same(got, want):
    m, com, tensor = got
    wm, wcom, wtensor = want
    assert m == pytest.approx(wm, rel=1e-9)
    assert com == pytest.approx(wcom, rel=1e-6, abs=1e-12)
    assert tensor == pytest.approx(wtensor, rel=1e-6, abs=1e-15)


@pytest.mark.parametrize("plane", sorted(PLANES))
@pytest.mark.parametrize("link", ["arm", "plate"])
def test_the_copy_takes_the_source_entry_reflected(tmp_path, plane, link):
    model, root = _build(tmp_path, {"inertial": {link: FULL}}, plane)
    src = _inertial(root, link)
    _assert_same(src, (FULL["mass"], FULL["com"],
                       {k: FULL[k] for k in TENSOR}))
    com, tensor = _reflected(FULL["com"], src[2], PLANES[plane])
    _assert_same(_inertial(root, f"right_{link}"), (FULL["mass"], com, tensor))
    # and the copy's centre of mass sits where the source's does, reflected
    # through the robot's plane
    M = np.diag([*PLANES[plane], 1.0])
    world_src = _pose(model, link) @ np.append(FULL["com"], 1.0)
    world_copy = _pose(model, f"right_{link}") @ np.append(
        _inertial(root, f"right_{link}")[1], 1.0)
    assert world_copy == pytest.approx(M @ world_src, abs=1e-9)


@pytest.mark.parametrize("entry", [{"mass": 0.5}, {"com": [0.01, -0.02, 0.03]},
                                   {"ixy": -4e-6}])
def test_a_partial_entry_keeps_the_computed_rest(tmp_path, entry):
    plane = "yz"
    _model, plain = _build(tmp_path / "plain", {}, plane)
    _model, root = _build(tmp_path / "set", {"inertial": {"arm": entry}},
                          plane)
    m, com, tensor = _inertial(plain, "right_arm")
    if "mass" in entry:
        m = entry["mass"]
    if "com" in entry:
        com = _reflected(entry["com"], dict.fromkeys(TENSOR, 0.0),
                         PLANES[plane])[0]
    if "ixy" in entry:
        tensor = {**tensor, "ixy": -entry["ixy"]}     # x crosses the plane
    _assert_same(_inertial(root, "right_arm"), (m, com, tensor))


@pytest.mark.parametrize("own", [{"masses": {"right_arm": 0.8}},
                                 {"densities": {"right_arm": 1500}},
                                 {"inertial": {"right_arm": {"mass": 0.9,
                                               "com": [0.0, 0.01, 0.02]}}}])
def test_a_weight_row_of_the_copy_wins(tmp_path, own):
    _model, alone = _build(tmp_path / "alone", own)
    _model, both = _build(tmp_path / "both", {"inertial": {"arm": FULL},
                                              **own})
    _assert_same(_inertial(both, "right_arm"), _inertial(alone, "right_arm"))


def test_another_root(tmp_path):
    # rooted at a turned stand, every frame is another; the copy still is
    # the source's mirror image through the root's plane
    model, root = _build(tmp_path, {"inertial": {"plate": FULL}}, "xz",
                         base="stand")
    M = np.diag([1.0, -1.0, 1.0, 1.0])
    world_src = _pose(model, "plate") @ np.append(
        _inertial(root, "plate")[1], 1.0)
    world_copy = _pose(model, "right_plate") @ np.append(
        _inertial(root, "right_plate")[1], 1.0)
    assert world_copy == pytest.approx(M @ world_src, abs=1e-9)
    assert _inertial(root, "right_plate")[0] == pytest.approx(FULL["mass"])


def test_the_rule_reflects_without_a_plane_only_where_nothing_is_reflected():
    rows = {"inertial": {"arm": FULL}}
    with pytest.raises(ValueError, match="mirror plane"):
        ls.effective_link_settings(rows, "right_arm", "arm")
    got = ls.effective_link_settings(rows, "right_arm", "arm", (), (1, -1, 1))
    value, origin = got["inertial"]
    assert origin == ls.SOURCE
    assert value["com"] == pytest.approx([0.011, -0.022, 0.033])
    assert (value["ixy"], value["iyz"], value["ixz"]) == pytest.approx(
        (-1e-5, -3e-5, -2e-5))
