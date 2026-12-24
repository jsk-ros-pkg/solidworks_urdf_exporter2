"""Every edit of a CAD package goes through one entry, which checks its result.

``commit.edit_package`` saves the joints.yaml text of an edit, rebuilds,
compares the served robot before and after, and keeps the edit only when the
rebuilt robot has what the edit asked and nothing changed that the kind of
edit does not own.  Otherwise joints.yaml, the built files and the undo
history are put back as they were.

The package here is made in code: a joints.yaml of two rows (``base`` ->
``arm`` -> ``plate``) and a build that writes the URDF those rows say.
"""
import ast
from pathlib import Path

import pytest
import yaml

from sw2robot.editor.server import commit
from sw2robot.editor.server.joint_values import _limit_in_joint

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "sw2robot" / "editor"

YAML = """\
joints:
- parent: base
  child: arm
  type: revolute
  lower: -1.0
  upper: 1.0
- parent: arm
  child: plate
  type: revolute
  lower: -1.0
  upper: 1.0
"""


def _urdf(cfg):
    links = ["base"] + [r["child"] for r in cfg["joints"]]
    out = ['<robot name="r">']
    out += [f'  <link name="{n}"/>' for n in links]
    for r in cfg["joints"]:
        out += [f'  <joint name="{r["parent"]}__{r["child"]}" '
                f'type="{r["type"]}">',
                f'    <parent link="{r["parent"]}"/>',
                f'    <child link="{r["child"]}"/>',
                '    <axis xyz="0 0 1"/>',
                f'    <limit lower="{r["lower"]}" upper="{r["upper"]}" '
                f'effort="1" velocity="1"/>',
                '  </joint>']
    return "\n".join([*out, "</robot>", ""])


@pytest.fixture
def pkg(tmp_path, monkeypatch):
    monkeypatch.setattr(commit, "_history", {})
    (tmp_path / "urdf").mkdir()
    yml = tmp_path / "r.joints.yaml"
    yml.write_text(YAML, encoding="utf-8")
    urdf = tmp_path / "urdf" / "r.urdf"

    def build():
        cfg = yaml.safe_load(yml.read_text(encoding="utf-8"))
        urdf.write_text(_urdf(cfg), encoding="utf-8")
    build()
    # one earlier edit, so the history has something to keep
    commit._hist(str(tmp_path))["undo"].append(("earlier", YAML))
    return tmp_path, yml, urdf, build


def _state(pkg):
    d, yml, urdf, _ = pkg
    h = commit._hist(str(d))
    return (yml.read_text(encoding="utf-8"), urdf.read_text(encoding="utf-8"),
            list(h["undo"]), list(h["redo"]))


def _arm_range(lo, hi):
    return commit.want_joint(
        "arm", "arm", lambda j: _limit_in_joint(j, lo, hi, False))


def _edit(pkg, text, wants, kind="joint"):
    d, yml, _, build = pkg
    return commit.edit_package(str(d), str(yml), text, "limits",
                               "urdf/r.urdf", kind=kind, wants=wants,
                               build=build)


def _set(text, child, lo, hi):
    cfg = yaml.safe_load(text)
    for r in cfg["joints"]:
        if r["child"] == child:
            r.update(lower=lo, upper=hi)
    return yaml.safe_dump(cfg, sort_keys=False)


def test_an_edit_that_has_what_it_asked_is_kept(pkg):
    res = _edit(pkg, _set(YAML, "arm", -0.5, 0.5), [_arm_range(-0.5, 0.5)])
    assert res.applied == ["arm"] and res.missed == []
    text, urdf, undo, _ = _state(pkg)
    assert 'lower="-0.5"' in urdf
    assert [label for label, _ in undo] == ["earlier", "limits"]


@pytest.mark.parametrize("case", ["another joint", "nothing", "one too many"])
def test_the_entry_refuses_and_puts_everything_back(pkg, case):
    text = {"another joint": _set(YAML, "plate", -0.5, 0.5),
            # the text changes, the robot does not
            "nothing": YAML + "# a comment\n",
            "one too many": _set(_set(YAML, "arm", -0.5, 0.5),
                                 "plate", -0.5, 0.5)}[case]
    before = _state(pkg)
    with pytest.raises(commit.EditRefused) as e:
        _edit(pkg, text, [_arm_range(-0.5, 0.5)])
    assert _state(pkg) == before
    assert e.value.applied == []
    if case != "nothing":
        assert "arm__plate" in e.value.reason


def test_a_batch_keeps_the_items_it_can_and_names_the_others(pkg):
    """An item the rebuilt robot does not have, and that changed nothing,
    is reported missed with its reason; the others are kept."""
    ghost = commit.want_joint("ghost", "ghost", lambda j: j is not None)
    res = _edit(pkg, _set(YAML, "arm", -0.5, 0.5),
                [_arm_range(-0.5, 0.5), ghost])
    assert res.applied == ["arm"] and res.missed == ["ghost"]
    assert res.reply()["reasons"] == {"ghost": ghost.reason}
    assert 'lower="-0.5"' in _state(pkg)[1]


def test_a_link_edit_may_not_change_a_joint(pkg):
    before = _state(pkg)
    with pytest.raises(commit.EditRefused):
        _edit(pkg, _set(YAML, "arm", -0.5, 0.5), [], kind="link")
    assert _state(pkg) == before


def test_a_failed_rebuild_restores_with_the_same_build(pkg):
    """A handler's own build is the one that rebuilds the files of before."""
    d, yml, urdf, build = pkg
    calls = []

    def flaky():
        calls.append(1)
        build()
        if len(calls) == 1:
            raise ValueError("refused")
    before = _state(pkg)
    res = commit.edit_package(str(d), str(yml), _set(YAML, "arm", -0.5, 0.5),
                              "limits", "urdf/r.urdf", kind="joint",
                              wants=[_arm_range(-0.5, 0.5)], build=flaky)
    assert isinstance(res.error, ValueError) and len(calls) == 2
    assert _state(pkg) == before


# --------------------------------------------- nothing else writes joints.yaml
_ENTRY = SERVER / "server" / "commit.py"
_PRIVATE = {"_commit_yaml", "_commit_and_build", "_restore_yaml", "_rebuild",
            "_snapshot"}


def _calls(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            yield node, (f.id if isinstance(f, ast.Name)
                         else f.attr if isinstance(f, ast.Attribute) else "")


def _writes_joints_yaml(node, name):
    """A call that opens joints.yaml (a path named ``yml``) for writing."""
    if name not in ("open_lf", "open", "write_text"):
        return False
    src = ast.unparse(node)
    if name == "open" and not any(
            isinstance(a, ast.Constant) and "w" in str(a.value)
            for a in node.args[1:]):
        return False
    return "yml" in src or "joints.yaml" in src


@pytest.mark.parametrize(
    "path", sorted(p for p in SERVER.rglob("*.py") if p != _ENTRY),
    ids=lambda p: str(p.relative_to(SERVER)))
def test_only_the_entry_writes_joints_yaml(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad = [f"{path.name}:{node.lineno} {name}"
           for node, name in _calls(tree)
           if name in _PRIVATE - {"_rebuild"}
           or _writes_joints_yaml(node, name)]
    assert bad == [], "edit joints.yaml through commit.edit_package"


# ------------------------------------------------- numbers, unbuilt sections
def _moved(by):
    import xml.etree.ElementTree as ET

    def robot(x):
        return commit.Robot(ET.fromstring(
            '<robot name="r"><link name="base"/><link name="arm"/>'
            '<joint name="j" type="fixed"><parent link="base"/>'
            f'<child link="arm"/><origin xyz="{x!r} 0.2 0"/></joint>'
            '</robot>'))
    return robot(0.1).changed(robot(0.1 + by))


def test_a_rebuild_that_moves_an_origin_in_the_last_digit_changes_nothing():
    assert _moved(1e-9) == set()
    assert _moved(1e-3) == {("joint", "j")}


def test_a_review_edit_may_not_change_what_the_build_reads(pkg):
    before = _state(pkg)
    with pytest.raises(commit.EditRefused):
        _edit(pkg, _set(YAML, "arm", -0.5, 0.5) + "mass_reviewed: [arm]\n",
              [], kind="review")
    assert _state(pkg) == before


def test_an_edit_after_a_review_costs_one_build(pkg, monkeypatch):
    """The served robot of a file is that of the file with another review
    badge: the next edit does not build it first."""
    from sw2robot.exporter import link_table

    d, yml, _, build = pkg
    built = [link_table.config_digest(YAML)]
    monkeypatch.setattr(link_table, "package_table",
                        lambda *a: {"config": built[-1]})
    calls = []

    def counted():
        calls.append(1)
        build()
        built.append(link_table.config_digest(
            yml.read_text(encoding="utf-8")))
    reviewed = YAML + "joint_reviewed: [base__arm]\n"
    _edit(pkg, reviewed, [], kind="review")
    commit.edit_package(str(d), str(yml), _set(reviewed, "arm", -0.5, 0.5),
                        "limits", "urdf/r.urdf", kind="joint",
                        wants=[_arm_range(-0.5, 0.5)], build=counted)
    assert len(calls) == 1


def test_a_file_that_does_not_build_can_be_repaired(pkg, monkeypatch):
    """A hand-written setting the build refuses, removed by an edit: there
    is no robot of before, so the edit is kept when it builds and has what
    it asked."""
    from sw2robot.exporter.jointcfg import ConfigError

    d, yml, _, build = pkg

    def strict():
        if "bad:" in yml.read_text(encoding="utf-8"):
            raise ConfigError("bad: is not a setting")
        build()
    yml.write_text(YAML + "bad: 1\n", encoding="utf-8")
    monkeypatch.setattr(commit, "_built_from", lambda *a: False)
    res = commit.edit_package(str(d), str(yml), _set(YAML, "arm", -0.5, 0.5),
                              "limits", "urdf/r.urdf", kind="joint",
                              wants=[_arm_range(-0.5, 0.5)], build=strict)
    assert res.applied == ["arm"]
    assert "bad:" not in yml.read_text(encoding="utf-8")
    assert 'lower="-0.5"' in _state(pkg)[1]


def test_a_link_table_that_cannot_be_made_is_said_and_the_file_is_built(
        pkg, monkeypatch, capsys):
    """The served URDF is then not known to be the build of joints.yaml: the
    file is built first, and a file the build refuses can still be repaired.
    """
    from sw2robot.exporter import link_table
    from sw2robot.exporter.jointcfg import ConfigError

    d, yml, _, build = pkg
    texts = []

    def strict():
        texts.append(yml.read_text(encoding="utf-8"))
        if "bad:" in texts[-1]:
            raise ConfigError("bad: is not a setting")
        build()

    def table(pkg_dir, urdf_path, yml_path=None):
        if "bad:" in yml.read_text(encoding="utf-8"):
            raise ConfigError("bad: is not a setting")

    monkeypatch.setattr(link_table, "package_table", table)
    broken = YAML + "bad: 1\n"
    yml.write_text(broken, encoding="utf-8", newline="\n")
    res = commit.edit_package(str(d), str(yml), _set(YAML, "arm", -0.5, 0.5),
                              "limits", "urdf/r.urdf", kind="joint",
                              wants=[_arm_range(-0.5, 0.5)], build=strict)
    assert res.applied == ["arm"]
    assert texts[0] == broken and "bad:" not in texts[-1]
    said = capsys.readouterr().out
    assert "link table cannot be made" in said and "bad:" in said
