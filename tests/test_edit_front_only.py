"""Every edit of joints.yaml goes through the one front (server/edit_front.py).

A ``_post_*`` handler of an edit only names its entry in a table of edits;
reading the request body, opening joints.yaml and saving through
``edit_package`` happen in ``run_edit``, so a new handler cannot bring back
its own copy of those steps.
"""
import ast
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1] / "sw2robot" / "editor" / "server"
# what only the front does
STEPS = ("rfile", "Content-Length", "edit_package", "joints.yaml")
# not edits of joints.yaml: a live query, a fit that returns primitives,
# undo/redo
NOT_EDITS = {"_post_collision", "_post_collision_fit", "_post_undo"}
# edits not moved onto the front yet; this list only gets shorter.
# set_sw2urdf_mode refuses an unknown mode before it looks for a package,
# and the front refuses a request without a package first
LEFT = {"_post_set_sw2urdf_mode"}
# modules whose edits are all on the front: their edit functions do not
# do the front's steps either
MOVED = ("routes_joints.py", "routes_links.py", "routes_robot.py",
         "routes_collision.py")


def _handlers():
    for path in sorted(SERVER.glob("routes_*.py")):
        src = path.read_text("utf-8")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.FunctionDef) \
                    and node.name.startswith("_post_"):
                yield path.name, node.name, ast.get_source_segment(src, node)


def test_no_edit_handler_does_the_steps_of_the_front():
    found = {name: [s for s in STEPS if s in seg]
             for _f, name, seg in _handlers()}
    doing = {name for name, steps in found.items() if steps} - NOT_EDITS
    assert doing <= LEFT, sorted(doing - LEFT)
    # an edit moved onto the front leaves the list
    assert LEFT <= doing, sorted(LEFT - doing)


def test_the_moved_modules_leave_reading_and_saving_to_the_front():
    for name in MOVED:
        src = (SERVER / name).read_text("utf-8")
        edits = [n for n in ast.parse(src).body
                 if isinstance(n, ast.FunctionDef)]
        assert edits, name
        for node in edits:
            seg = ast.get_source_segment(src, node)
            for step in ("rfile", "Content-Length", "edit_package(",
                         '".joints.yaml"', "_parse_doc(", "_live_rows(",
                         "_send_json("):
                assert step not in seg, (name, node.name, step)


def test_each_moved_handler_is_one_entry_of_its_table():
    from sw2robot.editor.server import (
        routes_collision,
        routes_joints,
        routes_links,
        routes_robot,
    )

    tables = {"routes_joints.py": routes_joints.JOINT_EDITS,
              "routes_links.py": routes_links.LINK_EDITS,
              "routes_robot.py": routes_robot.ROBOT_EDITS,
              "routes_collision.py": routes_collision.COLLISION_EDITS}
    for fname, name, seg in _handlers():
        if fname in tables and name not in LEFT | NOT_EDITS:
            key = name.removeprefix("_post_")
            assert key in tables[fname], name
            assert f'["{key}"]' in seg, name
