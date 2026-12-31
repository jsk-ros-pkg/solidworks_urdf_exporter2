"""One description of joints.yaml, checked once (configschema).

A mistake in a hand-written joints.yaml -- a misspelt key in a row, a
mapping where a list goes, a quoted number in a list, a second row for one
child -- used to be dropped without a word or to end in a traceback naming
no row or key: each reader checked its own part, or nothing.  Every
section, its shape, its keys and the kind of each value are now written
down in ``configschema``, and the build and the editor's check hold the
file to it, all problems at once.
"""
import contextlib
import inspect
import io
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

from sw2robot.exporter import configschema as S
from sw2robot.exporter import jointcfg
from sw2robot.exporter.jointcfg import ConfigError


def _rows(*extra):
    return [{"parent": "base", "child": "arm", "type": "revolute",
             "lower": -1, "upper": 1, **(extra[0] if extra else {})}]


def _problems(cfg):
    return S.problems(cfg)


# ------------------------------------------------- the description itself
def test_description_covers_every_top_level_key():
    assert set(S.TOP_LEVEL) <= set(jointcfg.TOP_LEVEL_KEYS)
    assert set(S._top_level()) == set(jointcfg.TOP_LEVEL_KEYS)


def _gets(func, var):
    return set(re.findall(rf'\b{var}\.get\("([a-z_]+)"',
                          inspect.getsource(func)))


def test_every_key_a_reader_takes_is_described():
    """A key a reader takes that the description leaves out would be
    refused as unknown: add it to configschema when you add it here."""
    from sw2robot.exporter import limb_mirror
    from sw2robot.exporter.modelparts import tree

    row = _gets(tree._resolve_row, "j") | _gets(tree.physics_from_cfg, "j")
    assert row and row <= set(S.ROW), row - set(S.ROW)
    port = _gets(tree.resolve_ports, "p")
    assert port and port <= set(S.PORT), port - set(S.PORT)
    limb = _gets(limb_mirror, "spec")
    assert limb and limb <= set(S.MIRROR_LIMB), limb - set(S.MIRROR_LIMB)
    assert tree._DYNAMICS_KEYS == tuple(S.ROW["dynamics"])
    assert tree._SAFETY_KEYS == tuple(S.ROW["safety_controller"])
    assert tree._CALIBRATION_KEYS == tuple(S.ROW["calibration"])


# ------------------------------------------- table over sections and keys
_BAD = {S.NUMBER: "many", S.VECTOR3: [0, "x", 0], S.BOOL: "yes",
        S.NAME: ["arm"], S.MAPPING: "arm", S.NUMBERS: "1 2",
        S.MIMIC: "arm", S.NAME_OR_FALSE: ["arm"],
        "parent and child": "arm"}


def _leaves():
    """``(name, make(value) -> cfg, kind)`` for every described value."""
    out = []
    for key, kind in S.ROW.items():
        if isinstance(kind, dict):
            for sub, k in kind.items():
                out.append((f"joints.{key}.{sub}",
                            lambda v, key=key, sub=sub:
                            {"joints": _rows({key: {sub: v}})}, k))
        elif kind != S.ROW_VALUE:
            out.append((f"joints.{key}",
                        lambda v, key=key: {"joints": _rows({key: v})}, kind))
    for sub, k in S.MIMIC_KEYS.items():
        out.append((f"joints.mimic.{sub}",
                    lambda v, sub=sub: {"joints": _rows(
                        {"mimic": {"joint": "j", sub: v}})}, k))
    for section, keys in (("ports", S.PORT), ("mirror_limbs", S.MIRROR_LIMB)):
        for key, kind in keys.items():
            out.append((f"{section}.{key}",
                        lambda v, s=section, key=key: {s: [{key: v}]}, kind))
    for key, kind in S.TOP_LEVEL.items():
        if isinstance(kind, str) and kind in _BAD:
            out.append((key, lambda v, key=key: {key: v}, kind))
    return out


LEAVES = _leaves()


@pytest.mark.parametrize("name, make, kind", LEAVES,
                         ids=[n for n, _, _ in LEAVES])
def test_a_value_of_the_wrong_kind_is_refused_naming_its_key(name, make,
                                                             kind):
    problems = _problems(make(_BAD[kind]))
    key = name.split(".")[-1]
    assert len(problems) == 1 and key in problems[0], problems
    assert repr(_BAD[kind]) in problems[0] or str(_BAD[kind]) in problems[0]


NUMBER_LEAVES = [leaf for leaf in LEAVES
                 if leaf[2] in (S.NUMBER, S.VECTOR3, S.NUMBERS)]


@pytest.mark.parametrize("name, make, kind", NUMBER_LEAVES,
                         ids=[n for n, _, _ in NUMBER_LEAVES])
def test_a_quoted_number_is_a_number(name, make, kind):
    cfg = make("1.5" if kind == S.NUMBER else ["1.5", "0", "-2"])
    assert _problems(cfg) == []
    value = cfg
    for part in name.split("."):
        value = value[0] if isinstance(value, list) else value
        value = value[part]
    assert value == (1.5 if kind == S.NUMBER else [1.5, 0.0, -2.0])


@pytest.mark.parametrize("make, where", [
    (lambda: {"joints": _rows({"efort": 3})}, "'effort'"),
    (lambda: {"joints": _rows({"lowr": -2})}, "'lower'"),
    (lambda: {"joints": _rows({"damping": 0.2})}, "under 'dynamics:'"),
    (lambda: {"joints": _rows({"dynamics": {"dampng": 0.2}})}, "'damping'"),
    (lambda: {"joints": _rows({"mimic": {"joint": "j", "mult": 2}})},
     "'multiplier'"),
    (lambda: {"ports": [{"parent": "arm", "xzy": [0, 0, 0]}]}, "'xyz'"),
    (lambda: {"mirror_limbs": [{"root": "arm", "plan": "xz"}]}, "'plane'"),
], ids=["row", "row2", "nested key at row level", "nested", "mimic",
        "ports", "mirror_limbs"])
def test_an_unknown_key_is_refused_with_the_nearest(make, where):
    problems = _problems(make())
    assert len(problems) == 1 and "unknown key" in problems[0] \
        and where in problems[0], problems


@pytest.mark.parametrize("cfg", [
    {"ports": {"parent": "arm"}},
    {"mirror_limbs": {"root": "arm", "plane": "xz", "prefix": "m_"}},
    {"mirror_limbs": "arm"},
    {"joints": _rows({"dynamics": 0.2})},
], ids=["ports mapping", "mirror_limbs mapping", "mirror_limbs text",
        "dynamics number"])
def test_a_section_of_the_wrong_shape_is_refused(cfg):
    problems = _problems(cfg)
    assert len(problems) == 1 and "expected a" in problems[0], problems


# ------------------------------------------------------- the issue's cases
@pytest.mark.parametrize("cfg, fragment", [
    ({"root_rpy": "0 0 1.5708"}, "root_rpy"),
    ({"root_xyz": [0, 0.1]}, "root_xyz"),
    ({"joints": _rows({"axis_dir": [0, -1]})}, "axis_dir"),
    ({"joints": _rows({"axis_dir": "0 -1 0"})}, "axis_dir"),
    ({"joints": _rows({"mimic": {"joint": "j", "multiplier": "minus_one"}})},
     "multiplier"),
    ({"joints": [{"parent": "base", "child": ["arm"]}]}, "child"),
])
def test_what_ended_in_a_traceback_names_its_key(cfg, fragment):
    problems = _problems(cfg)
    assert len(problems) == 1 and fragment in problems[0], problems


def test_two_rows_for_one_child_are_refused_naming_both_parents():
    problems = _problems({"joints": [{"parent": "base", "child": "arm"},
                                     {"parent": "plate", "child": "arm"}]})
    assert len(problems) == 1, problems
    assert "child 'arm' appears in 2" in problems[0]
    assert "base, plate" in problems[0]


def test_two_rows_with_one_joint_name_are_refused():
    problems = _problems({"joints": [
        {"parent": "base", "child": "arm", "name": "j"},
        {"parent": "base", "child": "plate", "name": "j"}]})
    assert len(problems) == 1 and "'j'" in problems[0], problems


def test_two_identical_rows_are_a_note():
    notes = []
    row = {"parent": "base", "child": "arm", "type": "fixed"}
    assert S.problems({"joints": [row, dict(row)]}, notes) == []
    assert len(notes) == 1 and "'arm'" in notes[0]


def test_every_problem_of_a_file_is_reported_together():
    problems = _problems({
        "root_rpy": ["0", "0", "x"],
        "ports": {"parent": "arm"},
        "joints": [{"parent": "base", "child": "arm", "efort": 3,
                    "lower": "low"},
                   {"parent": "plate", "child": "arm"}],
        "colours": {}})
    text = "\n".join(problems)
    for fragment in ("root_rpy", "ports", "'efort'", "lower must be a number",
                     "child 'arm'", "'colours'"):
        assert fragment in text, problems
    assert len(problems) == 6, problems


def test_the_editor_check_reports_the_same():
    cfg = {"joints": _rows({"efort": 3})}
    assert jointcfg.validate(cfg) == _problems(cfg)


def test_a_file_written_before_keeps_its_old_row_key_as_a_note():
    notes = []
    assert S.problems({"joints": _rows({"axis": [0, 0, 1]})}, notes) == []
    assert notes and "'axis'" in notes[0]


# ------------------------------------------- the build on a small assembly
def _eye():
    return list(np.eye(4).flatten())


def _package(pkg):
    from sw2robot.exporter.state import ComponentState, GraphState

    pkg.mkdir()

    def part(name, fixed=False):
        return ComponentState(name=name, link_name=name, world=_eye(),
                              fixed=fixed, material="ABS", density=1040.0,
                              sw_mass=0.1, sw_com=[0, 0, 0],
                              sw_inertia=[1, 0, 0, 1, 0, 1])

    GraphState(robot_name="bot", source_assembly="x.SLDASM",
               components=[part("base", fixed=True), part("arm"),
                           part("plate")]).save(str(pkg / "graph.json"))
    return pkg


EVERY_KEY = """\
base: base
root_rpy: [0, 0, 1.5708]
root_xyz: [0, 0, 0.1]
root_z_offset: 0.0
root_link_name: base_link
up_axis: z
joints:
  - parent: base
    child: arm
    type: revolute
    name: shoulder
    lower: -1
    upper: 1
    axis_point: [0, 0, 0]
    axis_dir: [0, 0, 1]
    flip_axis: false
    effort: 5
    velocity: 2
    dynamics: {damping: 0.1, friction: 0.0}
    safety_controller: {soft_lower_limit: -0.9, soft_upper_limit: 0.9,
                        k_position: 100, k_velocity: 10}
    calibration: {rising: 0.0, falling: 0.0}
  - between: [arm, plate]
    type: revolute
    lower: -1
    upper: 1
    axis_dir: [0, 0, 1]
    mimic: {joint: shoulder, multiplier: -1, offset: 0}
ports:
  - {parent: plate, xyz: [0, 0, 0.05], rpy: [0, 0, 0], name: tip,
     joint_name: tip_joint}
"""


def _build(pkg, text):
    from sw2robot.exporter.export import build

    cfg = pkg / "bot.joints.yaml"
    cfg.write_text(text, encoding="utf-8", newline="\n")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        urdf = build(str(pkg), config_path=str(cfg), check_geometry=False)
    return ET.parse(urdf).getroot(), out.getvalue()


def _joints(robot):
    return {j.get("name"): ET.tostring(j) for j in robot.iter("joint")}


def test_a_file_with_every_documented_key_builds(tmp_path):
    robot, _ = _build(_package(tmp_path / "bot"), EVERY_KEY)
    names = set(_joints(robot))
    assert {"shoulder", "tip_joint"} <= names


def test_quoted_numbers_build_as_numbers(tmp_path):
    plain, _ = _build(_package(tmp_path / "a"), EVERY_KEY)
    quoted, _ = _build(_package(tmp_path / "b"), EVERY_KEY.replace(
        "root_rpy: [0, 0, 1.5708]", "root_rpy: ['0', '0', '1.5708']").replace(
        "multiplier: -1", "multiplier: '-1'"))
    assert _joints(plain) == _joints(quoted)


def test_the_build_refuses_every_problem_naming_row_and_key(tmp_path):
    text = EVERY_KEY.replace("    effort: 5\n", "    efort: 5\n").replace(
        "    name: shoulder\n", "    name: shoulder\n    damping: 0.2\n")
    text = text.replace("ports:\n", "  - {parent: plate, child: arm}\nports:\n")
    with pytest.raises(ConfigError) as e:
        _build(_package(tmp_path / "bot"), text)
    message = str(e.value)
    assert "joints row base -> arm: unknown key 'efort'" in message
    assert "'damping'" in message and "under 'dynamics:'" in message
    assert "child 'arm' appears in 2" in message


def test_the_build_refuses_a_mirror_limbs_mapping(tmp_path):
    with pytest.raises(ConfigError, match="mirror_limbs"):
        _build(_package(tmp_path / "bot"), EVERY_KEY
               + "mirror_limbs: {root: arm, plane: xz, prefix: m_}\n")


def test_a_row_written_twice_alike_builds_with_a_note(tmp_path):
    text = ("base: base\njoints:\n"
            "  - {parent: base, child: arm, type: fixed}\n"
            "  - {parent: base, child: arm, type: fixed}\n")
    _, out = _build(_package(tmp_path / "bot"), text)
    assert "written 2 times alike" in out


def test_a_valid_file_says_nothing_new(tmp_path):
    cfg = yaml.safe_load(EVERY_KEY)
    notes = []
    assert S.problems(cfg, notes) == [] and notes == []


@pytest.mark.parametrize("value, read", [
    (True, True), (1, True), ("true", True), ("False", False), (0, False)])
def test_a_switch_may_be_a_number_or_in_quotes(value, read):
    cfg = {"joints": [{"parent": "a", "child": "b", "flip_axis": value}]}
    assert S.problems(cfg) == []
    assert cfg["joints"][0]["flip_axis"] is read


def test_a_switch_is_nothing_else():
    cfg = {"joints": [{"parent": "a", "child": "b", "flip_axis": "z"}]}
    assert S.problems(cfg) == [
        "joints row a -> b: flip_axis: 'z' is not true or false"]


def test_a_config_made_in_python_may_hold_tuples():
    cfg = {"root_rpy": (0, 0, "1.5"),
           "joints": [{"parent": "a", "child": "b", "axis_dir": (0, 0, 1)}]}
    assert S.problems(cfg) == []
    assert cfg["root_rpy"] == [0, 0, 1.5]


def test_a_top_level_value_is_named_once():
    assert S.problems({"root_xyz": [0, 0.1]}) == [
        "root_xyz: [0, 0.1] is not a list of three numbers ([x, y, z])"]
