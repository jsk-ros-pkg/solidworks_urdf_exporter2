"""Renaming a port's link or joint lasts through a rebuild.

A port's names come from its ``ports:`` entry; ``link_names:`` and
``joint_names:`` do not reach them, so a rename stored there was undone by
the next build while the editor answered that it was done.
"""

import shutil

from test_config_invariants import (
    ROOT,
    _build,
    _copy_example,
    _ok,
    _serve,
    _served,
)

EXAMPLE = ROOT / "examples" / "hook_robot"


def _names(pkg):
    model = _served(pkg)
    return set(model.names.values()), {j.name for j in model.joints.values()}


def test_rename_a_port_link_and_joint(tmp_path):
    pkg = tmp_path / EXAMPLE.name
    _copy_example(EXAMPLE, pkg)
    _build(pkg)
    model = _served(pkg)
    with _serve(pkg) as base:
        _ok(base, "/api/add_port", {"link": model.names[model.root],
                                    "xyz": [0, 0, 0.01]})
        links, joints = _names(pkg)
        port_joint = next(j for j in joints if j.startswith("dummy_joint"))
        _ok(base, "/api/rename", {"kind": "joint", "old": port_joint,
                                  "new": "probe_joint"})
        _ok(base, "/api/rename", {"kind": "link", "old": "dummy_link",
                                  "new": "probe_link"})
    rebuilt = tmp_path / "rebuilt" / pkg.name
    shutil.copytree(pkg, rebuilt)
    _build(rebuilt)
    for where in (pkg, rebuilt):
        links, joints = _names(where)
        assert "probe_link" in links and "dummy_link" not in links, links
        assert "probe_joint" in joints and port_joint not in joints, joints
