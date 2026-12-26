"""Undo, redo and history answer alike on both kinds of package.

A CAD package (graph.json, joints.yaml) keeps labelled snapshots; a plain
URDF keeps an overlay stack.  Both answer ``/api/undo`` and ``/api/redo``
with ``done``, ``label``, ``undo`` and ``redo``, and ``/api/history`` with
the labels of the steps, the same words for the same edit.  The page logs
``undo: <label>``, so a missing label read "undo: undefined".
"""
import contextlib
import io
import xml.etree.ElementTree as ET

import mate_graphs as mg
import pytest
from test_config_invariants import _get, _ok, _serve
from test_urdf_mode_noop_history import server  # noqa: F401  (fixture)


def _cad_steps(child, joint):
    return [
        ("/api/set_limits", {"limits": [
            {"child": child, "lower": -0.5, "upper": 0.7,
             "continuous": False}]}, "limits x1"),
        ("/api/rename", {"kind": "joint", "old": joint, "new": "swing"},
         f"rename joint {joint}->swing"),
    ]


def _check(base, steps):
    """Make the edits, then undo and redo them, checking every reply."""
    labels = [label for *_r, label in steps]
    for path, body, _label in steps:
        _ok(base, path, body)
    assert _get(base, "/api/history") == {"undo": labels, "redo": []}
    undone = []
    for n in range(len(steps), 0, -1):
        reply = _ok(base, "/api/undo", {})
        undone.append(reply["label"])
        assert reply == {"done": "undo", "label": labels[n - 1],
                         "undo": n - 1, "redo": len(steps) - n + 1}
    assert _get(base, "/api/history") == {"undo": [],
                                          "redo": labels[::-1]}
    reply = _ok(base, "/api/redo", {})
    assert reply == {"done": "redo", "label": labels[0], "undo": 1,
                     "redo": len(steps) - 1}
    assert _get(base, "/api/history") == {"undo": labels[:1],
                                          "redo": labels[1:][::-1]}


@pytest.fixture
def cad(tmp_path):
    pkg = tmp_path / "levers"
    with contextlib.redirect_stdout(io.StringIO()):
        mg.build(mg.levers(), str(pkg))
    root = ET.parse(pkg / "urdf" / "levers.urdf").getroot()
    j = next(j for j in root.findall("joint") if j.get("type") == "revolute")
    return pkg, j.find("child").get("link"), j.get("name")


def test_cad_package_labels(cad):
    pkg, child, joint = cad
    with _serve(pkg) as base:
        _check(base, _cad_steps(child, joint))


def test_plain_urdf_labels(server):  # noqa: F811
    steps = [*_cad_steps("arm", "base_arm"),
             ("/api/set_color", {"link": "plate", "color": "#00ff00"},
              "color of plate")]
    _check(server, steps)


def test_every_overlay_edit_names_its_step():
    """Each edit a plain URDF saves through ``_um_reply`` has a label."""
    from sw2robot.editor.server import routes_joints, routes_links, routes_robot

    edits = {**routes_joints.JOINT_EDITS, **routes_links.LINK_EDITS,
             **routes_robot.ROBOT_EDITS}
    assert [n for n, e in edits.items()
            if isinstance(e.urdf, tuple) and e.label is None] == []
