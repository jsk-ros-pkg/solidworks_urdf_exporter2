"""A mirrored limb that an edit elsewhere leaves a single part is said so.

The limb of a ``mirror_limbs:`` entry is the subtree under its link, and the
build writes the parts of one rigid body as fixed children of that body's
root link.  ``base`` holds ``arm`` on a hinge and ``plate`` is mated
rigidly to ``arm``: the limb from ``arm`` is ``arm`` and ``plate``.  Once
the hinge is made fixed, ``arm`` and ``plate`` are both fixed children of the base link,
and the limb is ``arm`` alone.  What is exported stays as it is; the edit's
answer names the limb and the parts it no longer copies, and the build
prints one line that the limb is that part alone.
"""

import contextlib
import io
import json

import trimesh
from test_config_invariants import _post, _serve
from test_edit_owns_cad_frames import _hinge, _part

from sw2robot.exporter.state import SCHEMA_VERSION

ROBOT = "rig"
ARM, PLATE = (0.0, -0.1, 0.0), (0.0, -0.2, 0.0)
ROWS = """base: base_1
joints:
  - {parent: base_1, child: arm_1, type: revolute}
mirror_limbs:
  - {root: arm_1, plane: xz, prefix: m_}
"""
ALONE = "the limb is this part alone"


def _package(tmp_path, rows=ROWS):
    from sw2robot.exporter.export import build

    pkg = tmp_path / ROBOT
    (pkg / "meshes").mkdir(parents=True)
    graph = {"schema_version": SCHEMA_VERSION, "robot_name": ROBOT,
             "source_assembly": f"{ROBOT}.SLDASM",
             "components": [_part("base-1", fixed=True), _part("arm-1", ARM),
                            _part("plate-1", PLATE)],
             "edges": [_hinge("base-1", "arm-1", ARM),
                       {**_hinge("arm-1", "plate-1", PLATE),
                        "force_fixed": True}],
             "ground": ["base-1"], "subassemblies": {}, "deep_worlds": {},
             "hidden": [], "limit_joints": [], "joints": [],
             "coordinate_systems": [], "reference_axes": []}
    (pkg / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    for stem in ("base", "arm", "plate"):
        trimesh.creation.box((0.01, 0.01, 0.01)).export(
            pkg / "meshes" / f"{stem}.stl")
    yml = pkg / f"{ROBOT}.joints.yaml"
    yml.write_text(rows, encoding="utf-8", newline="\n")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        build(str(pkg), config_path=str(yml), check_geometry=False)
    return pkg, out.getvalue()


def _set_arm(base, jtype):
    code, reply = _post(base, "/api/set_types", {"changes": [
        {"child": "arm_1", "type": jtype, "name": "base_1__arm_1"}]})
    assert code == 200 and reply.get("applied"), reply
    return reply


def test_an_edit_that_shrinks_the_limb_names_it_and_the_lost_parts(tmp_path):
    pkg, _ = _package(tmp_path)
    with _serve(pkg) as base:
        reply = _set_arm(base, "fixed")
    notes = reply.get("notes") or []
    assert len(notes) == 1, reply
    assert "arm_1" in notes[0] and "plate_1" in notes[0], notes


def test_an_edit_that_leaves_the_limb_gives_no_note(tmp_path):
    pkg, _ = _package(tmp_path)
    with _serve(pkg) as base:
        reply = _set_arm(base, "continuous")
    assert "notes" not in reply, reply


def test_renaming_or_excluding_a_part_of_the_limb_gives_no_note(tmp_path):
    """A renamed part is still copied, and an excluded one is out of the
    robot because the user took it out."""
    pkg, _ = _package(tmp_path)
    with _serve(pkg) as base:
        for path, body in (
                ("rename", {"kind": "link", "old": "plate_1", "new": "shelf"}),
                ("rename", {"kind": "link", "old": "arm_1", "new": "boom"}),
                ("reset_names", {}),
                ("set_exclude", {"name": "plate-1", "on": True})):
            code, reply = _post(base, f"/api/{path}", body)
            assert code == 200 and not reply.get("error"), reply
            assert "notes" not in reply, (path, reply)


def test_the_build_says_once_that_the_limb_is_one_part(tmp_path):
    rows = ROWS.replace("child: arm_1, type: revolute",
                        "child: arm_1, type: fixed")
    _, out = _package(tmp_path, rows)
    assert out.count(ALONE) == 1, out


def test_a_limb_at_a_moving_link_gets_no_such_line(tmp_path):
    _, out = _package(tmp_path)
    assert "mirror_limbs: generated 2 link(s)" in out, out
    assert ALONE not in out, out
