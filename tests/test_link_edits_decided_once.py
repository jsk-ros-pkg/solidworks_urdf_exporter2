"""What a link or name edit request means is decided in server/link_edits.py only.

The CAD writers (routes_links.py, routes_robot.py, routes_joints.py) and
the plain-URDF writers (urdf_mode.py) of set_color, set_inertial, rename,
reset_names and mass-only take the decided request; none asks again what
colour, inertial or name is allowed, which name is taken or unchanged,
what an empty name or a field not sent means, or what mass-only writes to
the lists.  A writer that does fails here, as does a second copy of the
rule of a name's characters.
"""
import ast
import re
from pathlib import Path

import sw2robot.editor as editor
import sw2robot.editor.server as server

#: the rules of a request's meaning that link_edits.py (and, for values,
#: core.py) holds
RULES = {"hex_color", "_HEX6", "inertial_values", "name_is_valid",
         "NAME_PATTERN", "_VALID_NAME", "_SAFE_NAME", "strip", "lstrip",
         "fullmatch"}

WRITERS = {
    "routes_links.py": {"_color_check", "_set_color", "_set_mass_only"},
    "routes_robot.py": {"_rename_before", "_rename", "_reset_names"},
    "urdf_mode.py": {"_um_set_color", "_um_set_inertial", "_um_rename",
                     "_um_reset_names"},
}

#: the words a writer must not hold: the refusals link_edits.py words
WORDS = ("already names", "already used by", "no such joint",
         "no such link", "link required", "not yet supported",
         "letters / digits", "and old required", "invalid color")


def _names_used(fn):
    return {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}


def _strings(fn):
    return [n.value for n in ast.walk(fn)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def test_the_writers_ask_link_edits():
    folder = Path(server.__file__).parent
    found = set()
    for fname, writers in WRITERS.items():
        tree = ast.parse((folder / fname).read_text("utf-8"))
        for fn in tree.body:
            if isinstance(fn, ast.FunctionDef) and fn.name in writers:
                found.add(fn.name)
                assert not (_names_used(fn) & RULES), (
                    fname, fn.name, sorted(_names_used(fn) & RULES))
                held = [s for s in _strings(fn)
                        if any(w in s for w in WORDS)]
                assert not held, (fname, fn.name, held)
    assert found == set().union(*WRITERS.values())


def test_frame_only_is_left_by_mass_only_in_one_place():
    # every writer of the mass_only: list asks link_edits.mass_only_lists
    folder = Path(server.__file__).parent
    for path in folder.glob("*.py"):
        text = path.read_text("utf-8")
        assert not re.search(r'update_list\(\s*"(mass|frame)_only"', text) \
            or path.name == "routes_links.py", path.name
    # routes_links.py's frame-only edit writes frame_only: on its own: it
    # is not mass-only (its own toggle)
    text = (folder / "routes_links.py").read_text("utf-8")
    tree = ast.parse(text)
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name == "_set_mass_only":
            assert "update_list(\"" not in ast.get_source_segment(text, fn)


def test_one_rule_of_a_name():
    folder = Path(editor.__file__).parent
    pattern = "[A-Za-z_][0-9A-Za-z_]*"
    holders = sorted(str(p.relative_to(folder)) for p in folder.rglob("*.py")
                     if pattern in p.read_text("utf-8"))
    assert holders == ["core.py"], holders
