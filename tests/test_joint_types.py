"""Which joint types move, take a range, an axis, ... is said in one place:
``sw2robot/exporter/joint_types.py``.  The page gets the same facts from
``editor/web/joint-types.js``, made from it.  These tests keep it that way: a
list of joint types, or a chain of comparisons with them, written anywhere
else fails here."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from sw2robot.exporter import joint_types as jt

ROOT = Path(__file__).resolve().parents[1] / "sw2robot"
MODULE = ROOT / "exporter" / "joint_types.py"
PAGE_MODULE = ROOT / "editor" / "web" / "joint-types.js"
# the CAD graph's own multi-DOF types count too: a list naming them is a list
# of joint types
NAMES = frozenset((*jt.EDITOR_JOINT_TYPES, "cylindrical", "ball"))


def _is_name(node) -> bool:
    return isinstance(node, ast.Constant) and node.value in NAMES


def python_findings(source: str) -> list[int]:
    """Lines of ``source`` that list two or more joint types (a list, tuple
    or set display, a Literal[...]) or chain two comparisons with them."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            if sum(map(_is_name, node.elts)) >= 2:
                lines.append(node.lineno)
        elif isinstance(node, ast.BoolOp):
            # two different types: a list written as comparisons
            named = {n.value for v in node.values if isinstance(v, ast.Compare)
                     for n in (v.left, *v.comparators) if _is_name(n)}
            if len(named) >= 2:
                lines.append(node.lineno)
    return sorted(set(lines))


_QUOTED = "|".join(sorted(NAMES))
_JS_NAME = re.compile(rf"""(['"`])({_QUOTED})\1""")
_JS_ARRAY = re.compile(r"\[[^\[\]]*\]")
_JS_COMPARE = re.compile(
    rf"""(?:[!=]==?\s*(['"`])(?:{_QUOTED})\1|(['"`])(?:{_QUOTED})\2\s*[!=]==?)""")


def js_findings(source: str) -> list[int]:
    """Lines of ``source`` with an array of two or more joint types, or two
    comparisons with them joined by ``&&`` / ``||``."""
    lines = []
    for n, line in enumerate(source.splitlines(), 1):
        code = line.split("//", 1)[0]
        if any(len(_JS_NAME.findall(a.group(0))) >= 2
               for a in _JS_ARRAY.finditer(code)):
            lines.append(n)
        elif (len(_JS_COMPARE.findall(code)) >= 2
              and ("&&" in code or "||" in code)):
            lines.append(n)
    return lines


def _all_findings() -> list[str]:
    found = []
    for path in sorted(ROOT.rglob("*.py")):
        if path == MODULE:
            continue
        rel = path.relative_to(ROOT).as_posix()
        found += [f"{rel}:{n}" for n in
                  python_findings(path.read_text(encoding="utf-8"))]
    for path in sorted((ROOT / "editor" / "web").glob("*.js")):
        if path == PAGE_MODULE or path.name.startswith("i18n"):
            continue
        rel = path.relative_to(ROOT).as_posix()
        found += [f"{rel}:{n}" for n in
                  js_findings(path.read_text(encoding="utf-8"))]
    return found


def test_no_joint_type_list_outside_the_module():
    stray = _all_findings()
    assert not stray, ("joint types listed outside exporter/joint_types.py; "
                       "ask it instead: " + ", ".join(stray))


@pytest.mark.parametrize("snippet", [
    'MOVING = ("revolute", "continuous")',
    'ok = t in ["prismatic", "revolute", "x"]',
    'ok = t in {"planar", "floating"}',
    'ok = t == "fixed" or t == "floating"',
    'ok = a != "revolute" and b != "continuous" and c',
    'T = Literal["fixed", "ball"]',
])
def test_the_guard_sees_a_python_copy(snippet):
    assert python_findings(snippet) == [1]


@pytest.mark.parametrize("snippet", [
    "const DRAG = ['revolute', 'continuous', 'prismatic'];",
    "const S = new Set(['fixed', 'revolute']);",
    "if (t !== 'planar' && t !== 'floating') {}",
    "const m = t === 'fixed' || 'floating' === t;",
])
def test_the_guard_sees_a_page_copy(snippet):
    assert js_findings(snippet) == [1]


@pytest.mark.parametrize("snippet", [
    'x = jt == "prismatic"',
    'x = has_range(t) and t != "fixed"',
    'x = ("revolute", "deg")',
    'x = a["type"] != "prismatic" or b["type"] != "prismatic"',
])
def test_the_guard_passes_a_single_type(snippet):
    assert python_findings(snippet) == []


def test_page_module_is_made_from_the_python_one():
    assert PAGE_MODULE.read_text(encoding="utf-8") == jt.page_module(), (
        "editor/web/joint-types.js is out of date; regenerate it with "
        "python -m sw2robot.exporter.joint_types > "
        "sw2robot/editor/web/joint-types.js")


# What each place accepted before the facts moved here, by question.
EXPECTED = {
    jt.is_urdf_type: {"fixed", "revolute", "continuous", "prismatic",
                      "planar", "floating"},
    jt.is_editor_type: {"fixed", "revolute", "continuous", "prismatic",
                        "planar", "floating", "mass_only"},
    jt.is_editor_only: {"mass_only"},
    jt.is_movable: {"revolute", "continuous", "prismatic", "planar",
                    "floating"},
    jt.is_single_dof: {"revolute", "continuous", "prismatic"},
    jt.is_multi_dof: {"planar", "floating"},
    jt.at_most_one_dof: {"fixed", "revolute", "continuous", "prismatic"},
    jt.has_range: {"revolute", "prismatic"},
    jt.takes_axis: {"revolute", "continuous", "prismatic", "planar"},
    jt.turns: {"revolute", "continuous", "planar"},
    jt.is_rotary: {"revolute", "continuous"},
    jt.can_mimic: {"revolute", "continuous", "prismatic"},
}


@pytest.mark.parametrize("question", list(EXPECTED), ids=lambda f: f.__name__)
def test_each_question_answers_as_the_places_did(question):
    asked = [*jt.EDITOR_JOINT_TYPES, "cylindrical", "ball", "", None, 3]
    assert {t for t in asked if question(t)} == EXPECTED[question]


def test_dof_and_the_named_tuples():
    assert [jt.dof(t) for t in jt.URDF_JOINT_TYPES] == [0, 1, 1, 1, 3, 6]
    assert jt.dof("mass_only") is None and jt.dof("ball") is None
    assert jt.URDF_JOINT_TYPES == ("fixed", "revolute", "continuous",
                                   "prismatic", "planar", "floating")
    assert jt.SINGLE_DOF_JOINT_TYPES == ("revolute", "continuous", "prismatic")
    assert jt.MULTI_DOF_URDF_JOINT_TYPES == ("planar", "floating")


_URDF = """<?xml version="1.0"?>
<robot name="t">
  <link name="base"/><link name="arm"/><link name="plate"/>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="arm"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="10" velocity="3.14"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="arm"/><child link="plate"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="10" velocity="3.14"/>
    <mimic joint="j1" multiplier="1" offset="0"/>
  </joint>
</robot>"""


@pytest.mark.parametrize("jtype", jt.URDF_JOINT_TYPES)
def test_an_edited_joint_is_built_as_its_type_says(tmp_path, jtype):
    """Setting a joint's type in the editor builds the <limit>, <axis> and
    the mimic of a follower the facts of that type ask for."""
    import xml.etree.ElementTree as ET

    from sw2robot.editor import core
    from sw2robot.editor.state import RobotCompilerState

    path = tmp_path / "t.urdf"
    path.write_text(_URDF, encoding="utf-8")
    st = RobotCompilerState(
        robot_name="t", urdf_path=str(path), package_dir=str(tmp_path),
        joints=[{"name": "j1", "type": "revolute"},
                {"name": "j2", "type": "revolute"}],
        links=[{"name": n} for n in ("base", "arm", "plate")],
        root_link="base")
    core.set_joint_type(st, "j1", jtype)
    core.set_limits(st, "j1", -0.5, 0.5)
    root = ET.fromstring(core.build_urdf(st, sanitize=False))
    j1, j2 = root.findall("joint")
    limit = j1.find("limit")
    assert (limit is not None and limit.get("lower") == "-0.5") \
        == jt.has_range(jtype)
    # a joint made fixed keeps the <axis> it had, as the CAD build writes it
    assert (j1.find("axis") is not None) == (jt.takes_axis(jtype)
                                             or jtype == "fixed")
    assert (j2.find("mimic") is not None) == (not jt.is_multi_dof(jtype))
    assert ("j1" in [j["name"] for j in st.movable_joints()]) \
        == jt.is_single_dof(jtype)
