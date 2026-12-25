"""A build variant's settings for a link whose parts the normal robot
excludes are kept in joints.yaml but not applied
(:func:`sw2robot.exporter.variant.excluded_link_names`).

The rule: a name is set aside when it would be a link of the variant were
nothing excluded in the normal robot, and all its parts are excluded.  A
collapsed sub-assembly is a group of parts and never a part itself, so
this is decided from the instance tree and the variant's modes, not from
the excluded parts' own link names.  A name that would be no link of the
variant anyway (a typo, a sub-assembly the variant expands) stays an error.
"""
import contextlib
import io
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import test_editor_name_invariants_generated as rigmod
import yaml
from configgen import copy_example
from lf_files import write_lf
from test_config_invariants import _get, _ok, _serve

from sw2robot.exporter.variant import VariantError

ROOT = Path(__file__).resolve().parent.parent
GRIP = ["grip_1__palm_1", "grip_1__finger_1"]     # the grip's two parts


def _yml(pkg):
    return pkg / f"{pkg.name}.joints.yaml"


def _build(pkg, variant=None):
    from sw2robot.exporter.export import build

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        build(str(pkg), config_path=str(_yml(pkg)), check_geometry=False,
              variant=variant)
    return out.getvalue()


def _set_variant(pkg, links, normal=None, **more):
    cfg = yaml.safe_load(_yml(pkg).read_text(encoding="utf-8"))
    cfg.update(normal or {})
    cfg["variants"] = {"v": {"default": "no_expand", "links": links, **more}}
    write_lf(_yml(pkg), yaml.safe_dump(cfg, sort_keys=False))


def _variant_links(pkg):
    cfg = yaml.safe_load(_yml(pkg).read_text(encoding="utf-8"))
    return cfg["variants"]["v"].get("links") or {}


def _urdf(pkg):
    return ET.parse(pkg / "urdf" / f"{pkg.name}_v.urdf").getroot()


def _limit(pkg, child):
    for j in _urdf(pkg).findall("joint"):
        if j.find("child").get("link") == child:
            lim = j.find("limit")
            return float(lim.get("lower")), float(lim.get("upper"))
    return None


@pytest.fixture(scope="module")
def built_rig(tmp_path_factory):
    return rigmod._package(tmp_path_factory.mktemp("rig"), {})


@pytest.fixture
def rig(built_rig, tmp_path):
    pkg = tmp_path / built_rig.name
    shutil.copytree(built_rig, pkg)
    return pkg


GRIP_LIMIT = {"grip_1": {"joint": {"lower": -0.2, "upper": 0.3}}}


def test_a_sub_assembly_with_all_parts_excluded_keeps_its_settings(rig):
    """The variant collapses the grip into one link; deleting both its
    parts in the normal robot leaves the variant building (CLI, preview
    and export), and bringing them back brings the setting back."""
    _set_variant(rig, GRIP_LIMIT)
    _build(rig, "v")
    assert _limit(rig, "grip_1") == (-0.2, 0.3)
    with _serve(rig) as base:
        _ok(base, "/api/set_exclude", {"names": GRIP})
        assert "grip_1" in _variant_links(rig)
        log = _build(rig, "v")
        assert ("variants.v.links: settings for 'grip_1' not applied, its "
                "parts are excluded") in log
        assert "grip_1" not in {l.get("name")
                                for l in _urdf(rig).findall("link")}
        preview = _get(base, "/api/collapsed_preview_urdf?variant=v")
        assert preview["ok"] is True
        rows = _get(base, "/api/subassemblies?variant=v")
        assert "grip_1" not in str(
            [i for i in rows.get("issues", [])
             if i.get("severity") == "error"])
        _ok(base, "/api/set_exclude", {"clear": True})
    _build(rig, "v")
    assert _limit(rig, "grip_1") == (-0.2, 0.3)


def test_a_sub_assembly_with_some_parts_excluded_keeps_applying(rig):
    _set_variant(rig, GRIP_LIMIT)
    with _serve(rig) as base:
        _ok(base, "/api/set_exclude", {"name": "grip_1__finger_1"})
    log = _build(rig, "v")
    assert "not applied" not in log
    assert _limit(rig, "grip_1") == (-0.2, 0.3)


# the normal robot shows the rack's parts, so each can be deleted
RACK_OPEN = {"expand": ["rack"]}


def test_nested_sub_assemblies_with_all_parts_excluded(rig):
    """The rack holds two trays, each a shelf and a lid: four parts two
    levels down, collapsed into one link."""
    parts = [f"rack_1__tray_{i}__{p}_1" for i in (1, 2)
             for p in ("shelf", "lid")]
    _set_variant(rig, {"rack_1": {"origin": {"link": parts[0]}}},
                 normal=RACK_OPEN)
    _build(rig, "v")
    with _serve(rig) as base:
        _ok(base, "/api/set_exclude", {"names": parts})
    log = _build(rig, "v")
    assert "settings for 'rack_1' not applied" in log


def test_an_origin_on_an_excluded_part_of_a_link_that_stays(rig):
    """The rack stays (three of its parts are left); its origin, on the
    excluded lid, is set aside and the link takes its own frame."""
    shelf = "rack_1__tray_1__lid_1"
    _set_variant(rig, {"rack_1": {"origin": {"link": shelf}}},
                 normal=RACK_OPEN)
    _build(rig, "v")
    with _serve(rig) as base:
        _ok(base, "/api/set_exclude", {"name": shelf})
    log = _build(rig, "v")
    assert f"rack_1: origin link {shelf!r} not applied" in log
    assert "rack_1" in {l.get("name") for l in _urdf(rig).findall("link")}
    assert _variant_links(rig)["rack_1"]["origin"] == {"link": shelf}


def test_a_parent_that_names_a_link_whose_parts_are_excluded(rig):
    _set_variant(rig, {"rack_1": {"parent": "plate_1"}})
    with _serve(rig) as base:
        _ok(base, "/api/set_exclude", {"name": "plate_1"})
    log = _build(rig, "v")
    assert "rack_1: parent 'plate_1' not applied" in log


def test_a_link_the_variant_expands_is_still_refused(rig):
    """Were nothing excluded, the expanded grip would be no link of the
    variant either: its settings stay an error."""
    _set_variant(rig, GRIP_LIMIT, subassemblies={"grip-1": "expand"})
    with _serve(rig) as base:
        _ok(base, "/api/set_exclude", {"names": GRIP})
    with pytest.raises(VariantError, match="no link of this variant"):
        _build(rig, "v")


def test_a_misspelt_link_is_still_refused(rig):
    _set_variant(rig, {"gripp_1": GRIP_LIMIT["grip_1"]})
    with _serve(rig) as base:
        _ok(base, "/api/set_exclude", {"names": GRIP})
    with pytest.raises(VariantError, match="'gripp_1', which is no link"):
        _build(rig, "v")


def test_a_mode_edit_drops_the_settings_of_an_excluded_link(rig):
    """The panel's mode edit drops what it strands, as it does for a link
    whose parts are there: expanding the grip leaves no grip_1 to wait for."""
    _set_variant(rig, GRIP_LIMIT)
    with _serve(rig) as base:
        _ok(base, "/api/set_exclude", {"names": GRIP})
        _ok(base, "/api/set_subassembly_mode",
            {"variant": "v", "name": "grip-1", "mode": "expand"})
    assert "grip_1" not in _variant_links(rig)
    _build(rig, "v")


def test_the_example_variant_builds_after_its_leg_is_deleted(tmp_path):
    """The report's steps on examples/jefy: limits for a leg module of
    variant ``modules``, then every part of that leg deleted in the normal
    robot through the editor."""
    pkg = tmp_path / "jefy"
    copy_example(ROOT / "examples" / "jefy", pkg)
    cfg = yaml.safe_load(_yml(pkg).read_text(encoding="utf-8"))
    cfg["variants"]["modules"].setdefault("links", {})["leg_left_krs_1"] = {
        "joint": {"lower": -0.5, "upper": 0.75}}
    write_lf(_yml(pkg), yaml.safe_dump(cfg, sort_keys=False))
    _build(pkg)
    links = [l.get("name") for l in ET.parse(
        pkg / "urdf" / "jefy.urdf").getroot().findall("link")]
    leg = [name for name in links if name.startswith("leg_left_krs_1__")]
    assert leg
    with _serve(pkg) as base:
        _ok(base, "/api/set_exclude", {"names": leg})
        assert _get(base, "/api/collapsed_preview_urdf?variant=modules")[
            "ok"] is True
    log = _build(pkg, "modules")
    assert "settings for 'leg_left_krs_1' not applied" in log
    cfg = yaml.safe_load(_yml(pkg).read_text(encoding="utf-8"))
    assert "leg_left_krs_1" in cfg["variants"]["modules"]["links"]


def test_a_sub_assembly_whose_driver_part_is_excluded_stays_a_link(rig):
    """The wrist enters the grip at its palm; with the palm deleted the
    finger is left, the grip stays a link, and its setting is no excluded
    link's: nothing is set aside."""
    _set_variant(rig, {"grip_1": {"origin": {"link": "grip_1__finger_1"}}})
    with _serve(rig) as base:
        _ok(base, "/api/set_exclude", {"name": "grip_1__palm_1"})
    log = _build(rig, "v")
    assert "not applied" not in log
    assert "grip_1" in {l.get("name") for l in _urdf(rig).findall("link")}
