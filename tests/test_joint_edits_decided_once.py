"""What a joint edit request means is decided in server/joint_edits.py only.

The CAD writers (routes_joints.py) and the plain-URDF writers (urdf_mode.py)
of set_limits, set_physics, set_types, set_mimic and set_axis take the
decided changes; neither asks again which type a range gives, which bound
a field not sent keeps, which type may follow a mimic or have an axis, or
which type the editor offers.  A writer that does fails here.
"""
import ast
from pathlib import Path

import sw2robot.editor.server as server

#: the rules of a request's meaning that joint_edits.py holds
RULES = {"_requested_limit", "_range_type", "can_mimic", "is_editor_type",
         "takes_axis", "_PHYS_ELEMS"}

WRITERS = {
    "routes_joints.py": {"_set_limits", "_set_physics", "_set_types",
                         "_set_mimic", "_set_axis", "_limits_before"},
    "urdf_mode.py": {"_um_set_limits", "_um_set_physics", "_um_set_types",
                     "_um_set_mimic", "_um_set_axis"},
}


def _names_used(fn):
    return {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}


def test_the_writers_ask_joint_edits():
    folder = Path(server.__file__).parent
    found = set()
    for fname, writers in WRITERS.items():
        tree = ast.parse((folder / fname).read_text("utf-8"))
        for fn in tree.body:
            if isinstance(fn, ast.FunctionDef) and fn.name in writers:
                found.add(fn.name)
                assert not (_names_used(fn) & RULES), (
                    fname, fn.name, sorted(_names_used(fn) & RULES))
    assert found == set().union(*WRITERS.values())
