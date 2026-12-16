"""Build variants from a saved SolidWorks configuration, with their own settings.

A variant may name a ``configuration`` (a snapshot an extraction with
``--all-configurations`` saved) and carry ``settings`` that replace joint-config
keys for it alone.  A variant without them, and a joints.yaml without them,
build exactly as before.
"""
import copy
import importlib.util
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from sw2robot.exporter import jointcfg
from sw2robot.exporter.export import build
from sw2robot.exporter.pipeline import variant_output
from sw2robot.exporter.state import GraphState
from sw2robot.exporter.variant import (
    VariantError,
    parse_variant,
    unparse_variant,
    variant_inputs,
    variant_spec,
)

REPO = Path(__file__).resolve().parents[1]
QUADRUPED = REPO / "examples" / "quadruped"
JEFY = REPO / "examples" / "jefy"


def _fixture_module():
    spec = importlib.util.spec_from_file_location(
        "configuration_fixture", REPO / "tests" / "e2e" / "configuration_fixture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def _two_configurations(tmp_path_factory):
    """The quadruped saved as ``Default`` and ``Three legs`` (one leg
    suppressed), built on ``Default``."""
    pkg = tmp_path_factory.mktemp("cfg") / "quadruped"
    _fixture_module().main(pkg)
    return pkg


@pytest.fixture
def package(_two_configurations, tmp_path):
    pkg = tmp_path / "quadruped"
    shutil.copytree(_two_configurations, pkg)
    return pkg


def _with_variants(pkg, variants):
    path = pkg / "quadruped.joints.yaml"
    text = path.read_text(encoding="utf-8")
    path.write_text(text + "\n" + yaml.safe_dump({"variants": variants},
                                                  allow_unicode=True, sort_keys=False),
                    encoding="utf-8")
    return path


def _urdf(path):
    root = ET.parse(path).getroot()
    return ({l.get("name") for l in root.findall("link")},
            {j.get("name"): j for j in root.findall("joint")})


# ----------------------------------------------------- old joints.yaml files
@pytest.mark.parametrize("path", [JEFY / "jefy.joints.yaml",
                                  REPO / "tests/fixtures/issue541_cart/cart.joints.yaml"])
def test_existing_variants_read_as_before(path):
    config = jointcfg.load(path)
    for name, raw in (config.get("variants") or {}).items():
        spec = variant_spec(config, name)
        assert spec.configuration is None and spec.settings == {}
        # nothing new is written back for them
        assert unparse_variant(spec) == unparse_variant(parse_variant(name, raw))
        assert "configuration" not in unparse_variant(spec)
        assert "settings" not in unparse_variant(spec)


def test_inputs_of_a_plain_variant_are_the_package_own(package):
    graph = GraphState.load(package / "graph.json")
    config = {"variants": {"plain": {"default": "auto"}}}
    resolved, cfg, meshes = variant_inputs(graph, config, "plain", str(package))
    assert resolved is graph and cfg is config
    assert meshes == str(package / "meshes")
    # a name the config does not define yet (the editor's new variant)
    assert variant_inputs(graph, config, "unsaved", None)[:2] == (graph, config)


def test_normal_build_ignores_variants_with_the_new_keys(package):
    """`variants:` never changes the normal build, the new keys included."""
    build(str(package), config_path=str(package / "quadruped.joints.yaml"),
          check_geometry=False)
    before = (package / "urdf" / "quadruped.urdf").read_bytes()
    cfg = _with_variants(package, {"three_legs": {
        "configuration": "Three legs",
        "settings": {"joint_names": {"body_1__thigh_1": "left_hip"}}}})
    build(str(package), config_path=str(cfg), check_geometry=False)
    assert (package / "urdf" / "quadruped.urdf").read_bytes() == before


# ------------------------------------------------------------ configuration
def test_variant_builds_from_its_saved_configuration(package):
    cfg = _with_variants(package, {"three_legs": {"configuration": "Three legs"}})
    build(str(package), config_path=str(cfg), check_geometry=False)
    full, _ = _urdf(package / "urdf" / "quadruped.urdf")
    build(str(package), config_path=str(cfg), check_geometry=False,
          variant="three_legs")
    urdf = package / "urdf" / "quadruped_three_legs.urdf"
    links, joints = _urdf(urdf)
    assert full - links == {"rear_right_thigh", "rear_right_shin"}
    assert sum(j.get("type") != "fixed" for j in joints.values()) == 6
    # the active configuration is untouched
    assert yaml.safe_load((package / "configurations.yaml").read_text(
        encoding="utf-8"))["active"] == "Default"
    # every mesh it names is the snapshot's and is there
    for mesh in ET.parse(urdf).getroot().iter("mesh"):
        ref = mesh.get("filename")
        assert ref.startswith("../.sw2robot-configurations/1/meshes/")
        assert (urdf.parent / ref).resolve().is_file()


def test_variant_of_the_active_configuration_reads_the_package_root(package):
    graph = GraphState.load(package / "graph.json")
    config = {"variants": {"whole": {"configuration": "Default"}}}
    assert variant_inputs(graph, config, "whole", str(package))[0] is graph


def test_variant_needs_saved_configurations(package):
    shutil.rmtree(package / ".sw2robot-configurations")
    (package / "configurations.yaml").unlink()
    cfg = _with_variants(package, {"three_legs": {"configuration": "Three legs"}})
    with pytest.raises(VariantError, match="--all-configurations"):
        build(str(package), config_path=str(cfg), check_geometry=False,
              variant="three_legs")


def test_variant_names_an_unknown_configuration(package):
    cfg = _with_variants(package, {"x": {"configuration": "three legs"}})
    with pytest.raises(VariantError, match=r"no saved configuration 'three legs'.*Three legs"):
        build(str(package), config_path=str(cfg), check_geometry=False, variant="x")


@pytest.mark.parametrize("raw, match", [({"configuration": 2024}, "configuration name"),
                                        ({"configuration": " "}, "configuration name"),
                                        ({"settings": [1]}, "must be a mapping"),
                                        ({"settings": {"variants": {}}}, "cannot hold"),
                                        ({"settings": {"joint_name": {}}},
                                         "unknown key 'joint_name'; did you mean 'joint_names'")])
def test_malformed_new_keys_are_refused(raw, match):
    with pytest.raises(VariantError, match=match):
        parse_variant("v", raw)


def test_unresolved_inputs_are_refused(package):
    """Built from the package's own graph or the shared settings, the variant
    would only look like the one asked for."""
    graph = GraphState.load(package / "graph.json")
    config = jointcfg.load(package / "quadruped.joints.yaml")
    config["variants"] = {"three_legs": {"configuration": "Three legs"},
                          "renamed": {"settings": {"density": 5.0}}}
    with pytest.raises(VariantError, match="resolve it with variant_inputs"):
        variant_output(graph, config, "three_legs")
    with pytest.raises(VariantError, match="resolve it with variant_inputs"):
        variant_output(graph, config, "renamed")


# ----------------------------------------------------------------- settings
def test_variant_settings_replace_the_shared_ones_for_it_alone(package):
    shared = jointcfg.load(package / "quadruped.joints.yaml")
    rows = [r for r in shared["joints"] if r["child"] != "shin_1"]
    knee = next(r for r in shared["joints"] if r["child"] == "shin_1")
    rows.append(dict(knee, lower=-0.5, upper=0.5))
    cfg = _with_variants(package, {"three_legs": {
        "configuration": "Three legs",
        "settings": {"joint_names": {"thigh_1__shin_1": "left_knee"},
                     "joints": rows}}})
    build(str(package), config_path=str(cfg), check_geometry=False)
    build(str(package), config_path=str(cfg), check_geometry=False,
          variant="three_legs")
    _, normal = _urdf(package / "urdf" / "quadruped.urdf")
    _, variant = _urdf(package / "urdf" / "quadruped_three_legs.urdf")
    assert "front_left_knee" in normal and "left_knee" not in normal
    assert "left_knee" in variant and "front_left_knee" not in variant
    # the other names are the shared ones (mappings merge)
    assert "front_left_hip" in variant
    limit = variant["left_knee"].find("limit")
    assert (float(limit.get("lower")), float(limit.get("upper"))) == (-0.5, 0.5)
    assert float(normal["front_left_knee"].find("limit").get("upper")) == 2.5


def test_variant_settings_round_trip():
    raw = {"default": "auto", "configuration": "Three legs",
           "settings": {"joint_names": {"a__b": "x"}}}
    spec = parse_variant("v", copy.deepcopy(raw))
    assert unparse_variant(spec) == raw


# ------------------------------------------------------------------- editor
def test_editor_preview_builds_the_variant_configuration(package):
    from sw2robot.editor import webserver

    cfg = _with_variants(package, {"three_legs": {"configuration": "Three legs"}})
    build(str(package), config_path=str(cfg), check_geometry=False)
    graph = GraphState.load(package / "graph.json")
    preview = webserver._variant_preview_cached(
        str(package), graph, str(cfg), cfg.read_text(encoding="utf-8"),
        "three_legs", "urdf/quadruped.urdf")
    assert preview["urdf"] is not None
    links = {l.get("name") for l in ET.fromstring(preview["urdf"]).findall("link")}
    assert "rear_right_thigh" not in links and "front_left_thigh" in links
