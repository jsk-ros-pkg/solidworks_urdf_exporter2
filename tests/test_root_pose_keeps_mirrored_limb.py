"""A root frame change keeps a mirrored limb where it is.

A ``mirror_limbs:`` copy is reflected through a plane of the root frame, and
``root_rpy`` / ``root_xyz`` turn and shift that frame.  A root frame change
moves no link against another, so the copy has to stay against the side it
mirrors: the plane is renamed to the same plane of the new root frame, as a
re-root does.  A turn that leaves no plane of the root frame on that plane is
refused.
"""

import urllib.parse
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
import yaml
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
