"""Make root keeps collision shapes and ports on their parts.

``collision:`` primitives and ``ports:`` are written in their link's frame.
Make root moves the frames of the links between the new root and the old
one (a link's frame sits at the joint above it) while the parts stay; the
poses are re-expressed so that what they place stays on the part.
"""

import numpy as np
import pytest
from test_config_invariants import (
    ROOT,
    _build,
    _copy_example,
    _fk,
    _ok,
    _parse,
    _rpy,
    _serve,
    _served,
    _urdf_path,
)

EXAMPLE = ROOT / "examples" / "hook_robot"
PORT = "probe_port"


def _pose(elem):
    m = np.eye(4)
    if elem is not None:
        m[:3, :3] = _rpy([float(x) for x in elem.get("rpy", "0 0 0").split()])
        m[:3, 3] = [float(x) for x in elem.get("xyz", "0 0 0").split()]
    return m


def _on_parts(model, urdf):
    """Each collision block and the port, relative to the root part at
    zero joint values (Make root keeps the old root's part as the
    reference)."""
    from sw2robot.exporter.linkref import link_key

    world = _fk(model, {})
    ref = model.ref
    inv = np.linalg.inv(world[ref] @ model.parts[ref])
    out = {}
    for link in _parse(urdf).findall("link"):
        key = link_key(link)
        for i, col in enumerate(link.findall("collision")):
            out[(key, i)] = inv @ world[key] @ _pose(col.find("origin"))
        if link.get("name") == PORT:
            out[PORT] = inv @ world[key]
    return out


@pytest.fixture
def pkg(tmp_path):
    out = tmp_path / EXAMPLE.name
    _copy_example(EXAMPLE, out)
    _build(out)
    return out


def test_make_root_keeps_collision_shapes_and_ports(pkg):
    model = _served(pkg)
    # the leaf whose frame moves the most when it becomes the root (a root
    # link's frame is its part's own frame: visual origin identity)
    leaves = [j.child for j in model.movable()
              if not any(k.parent == j.child for k in model.joints.values())]
    leaf = max(sorted(leaves),
               key=lambda k: np.abs(model.parts[k] - np.eye(4)).max())
    assert np.abs(model.parts[leaf] - np.eye(4)).max() > 0.1
    with _serve(pkg) as base:
        _ok(base, "/api/add_port", {"link": model.names[leaf], "name": PORT,
                                    "xyz": [0.01, -0.02, 0.03],
                                    "rpy": [0.4, -0.3, 1.1]})
        _ok(base, "/api/set_collision", {
            "link": model.names[leaf],
            "entry": {"combine": "add", "primitives": [
                {"name": "probe_box", "type": "box",
                 "xyz": [0.005, 0.01, -0.02], "rpy": [0.7, 0.2, -0.9],
                 "size": [0.01, 0.02, 0.03]}]}})
        before = _served(pkg)
        before.ref = before.root
        want = _on_parts(before, _urdf_path(pkg))
        _ok(base, "/api/set_base", {"link": model.names[leaf]})
    after = _served(pkg)
    assert after.root == leaf
    after.ref = before.root
    got = _on_parts(after, _urdf_path(pkg))
    assert set(got) == set(want)
    moved = {k: float(np.abs(got[k] - want[k]).max()) for k in want
             if np.abs(got[k] - want[k]).max() > 1e-5}
    assert not moved, moved
