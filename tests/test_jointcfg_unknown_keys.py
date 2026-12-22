"""A joints.yaml top-level key no reader knows stops the build, named.

``jointcfg.TOP_LEVEL_KEYS`` is the one list of the keys a joints.yaml may
hold at its top level.  A key outside it -- a typo, a row key written out of
its row -- used to be ignored without a word; ``jointcfg.validate`` now
reports it, the build (``model.build_model``) refuses it with a
``ConfigError`` that names it and the known key it may stand for, and the
editor neither saves a new one nor keeps an edit of a file holding one.
"""

import re
import shutil
from pathlib import Path

import pytest
import yaml

from sw2robot.exporter import jointcfg

ROOT = Path(__file__).resolve().parent.parent
CHECKED_IN = sorted({*ROOT.glob("examples/*/*.joints.yaml"),
                     *ROOT.glob("tests/**/*.joints.yaml")})
DOCS = sorted({*ROOT.glob("docs/**/*.md"), *ROOT.glob("*.md")})
EXAMPLE = ROOT / "examples" / "quadruped"


@pytest.mark.parametrize("path", CHECKED_IN, ids=lambda p: p.name)
def test_checked_in_configs_use_known_keys(path):
    assert jointcfg.unknown_key_problems(jointcfg.load(str(path))) == []


def _doc_blocks():
    for md in DOCS:
        text = md.read_text(encoding="utf-8")
        for i, block in enumerate(re.findall(r"```ya?ml\n(.*?)```", text,
                                             re.S)):
            yield pytest.param(block, id=f"{md.name}-{i}")


@pytest.mark.parametrize("block", list(_doc_blocks()))
def test_documented_examples_use_known_keys(block):
    try:
        cfg = yaml.safe_load(block)
    except yaml.YAMLError:
        pytest.skip("an abridged example (`...`), not YAML")
    if isinstance(cfg, dict):
        assert jointcfg.unknown_key_problems(cfg) == []


def test_the_template_offers_only_known_keys(tmp_path):
    """Keys the generated template writes, or offers as a commented-out
    top-level line (``# up_axis: z``), are known."""
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import GraphState

    model = build_model(GraphState.load(str(EXAMPLE / "graph.json")))
    path = tmp_path / "t.joints.yaml"
    jointcfg.write_template(model, str(path))
    text = path.read_text(encoding="utf-8")
    assert jointcfg.unknown_key_problems(jointcfg.loads(text)) == []
    offered = set(re.findall(r"^# ?([a-z_]+):\s", text, re.M))
    assert {"up_axis", "root_link_name", "ports"} <= offered
    assert offered - set(jointcfg.ROW_KEYS) <= set(jointcfg.TOP_LEVEL_KEYS)


def test_variant_and_per_link_keys_come_from_the_list():
    from sw2robot.exporter import variant

    assert variant.LEGACY_KEYS is jointcfg.LEGACY_VARIANT_KEYS
    assert set(variant.LINK_SETTING_KEYS) <= set(jointcfg.TOP_LEVEL_KEYS)
    assert variant.VARIANTS_KEY in jointcfg.TOP_LEVEL_KEYS


@pytest.mark.parametrize("key, hint", [
    ("link_name", "did you mean 'link_names'"),
    ("upaxis", "did you mean 'up_axis'"),
    ("root_name", "did you mean 'root_link_name'"),
    ("mimic_joint", "did you mean 'mimic', a key of a joints: row"),
    ("lower", "it is a key of a joints: row"),
    ("zzz", None),
])
def test_validate_names_the_key_and_a_close_one(key, hint):
    problems = jointcfg.validate({"joints": [], key: 1})
    assert len(problems) == 1 and f"unknown top-level key {key!r}" in \
        problems[0]
    if hint is None:
        assert "did you mean" not in problems[0]
    else:
        assert hint in problems[0]


@pytest.fixture
def pkg(tmp_path):
    pkg = tmp_path / EXAMPLE.name
    shutil.copytree(EXAMPLE, pkg)
    return pkg


def _yml(pkg):
    return pkg / f"{EXAMPLE.name}.joints.yaml"


def test_the_build_stops_naming_the_key(pkg):
    from sw2robot.exporter.export import build

    yml = _yml(pkg)
    yml.write_text(yml.read_text(encoding="utf-8") + "upaxis: z\n",
                   encoding="utf-8")
    with pytest.raises(jointcfg.ConfigError,
                       match=r"unknown top-level key 'upaxis'; did you mean "
                             r"'up_axis'"):
        build(str(pkg), config_path=str(yml), check_geometry=False)


def test_the_editor_saves_no_new_unknown_key(pkg):
    from sw2robot.editor import webserver as ws

    yml = _yml(pkg)
    before = yml.read_text(encoding="utf-8")
    with pytest.raises(ws.JointsYamlRefused) as e:
        ws._commit_yaml(str(pkg), str(yml), before + "colours: {}\n", "edit")
    assert any("'colours'" in p for p in e.value.problems)
    assert yml.read_text(encoding="utf-8") == before


def test_an_edit_of_a_file_with_an_unknown_key_is_not_kept(pkg, monkeypatch):
    """A package that already holds an unknown key opens on the URDF it was
    last built to; an edit is rebuilt, the build names the key, and the file
    is put back as it was (see the decisions in the PR)."""
    from sw2robot.editor import webserver as ws
    from sw2robot.editor.server import commit
    from sw2robot.exporter.export import build

    monkeypatch.setattr(commit, "_history", {})
    yml = _yml(pkg)
    build(str(pkg), config_path=str(yml), check_geometry=False)
    held = yml.read_text(encoding="utf-8") + "upaxis: z\n"
    yml.write_text(held, encoding="utf-8")
    edit = held.replace("type:   revolute", "type:   continuous", 1)
    assert edit != held
    err = ws._commit_and_build(str(pkg), str(yml), edit, "type")
    assert isinstance(err, jointcfg.ConfigError)
    assert "'upaxis'" in str(err) and "'up_axis'" in str(err)
    assert yml.read_text(encoding="utf-8") == held
