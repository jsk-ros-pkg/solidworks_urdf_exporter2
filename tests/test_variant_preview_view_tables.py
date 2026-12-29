"""The per-link tables the editor's views read (mass total, heat map) are
those of the URDF the viewer shows.  **preview robot** loads a variant's
URDF rendered in memory; its answer carries that URDF's masses, mesh sizes,
placeholder-mass links and mass-only links, so the views never show the
built robot's numbers over the variant."""
import shutil
import urllib.request
import xml.etree.ElementTree as ET

import pytest
import test_editor_name_invariants_generated as rigmod
import yaml
from lf_files import write_lf
from test_config_invariants import _get, _serve


@pytest.fixture(scope="module")
def built_rig(tmp_path_factory):
    return rigmod._package(tmp_path_factory.mktemp("rig"), {})


@pytest.fixture
def rig(built_rig, tmp_path):
    pkg = tmp_path / built_rig.name
    shutil.copytree(built_rig, pkg)
    yml = pkg / f"{pkg.name}.joints.yaml"
    cfg = yaml.safe_load(yml.read_text(encoding="utf-8"))
    # the variant folds the grip sub-assembly's parts into one link
    cfg["variants"] = {"v": {"default": "no_expand"}}
    write_lf(yml, yaml.safe_dump(cfg, sort_keys=False))
    return pkg


def _masses(root):
    return {ln.get("name"): float(ln.find("inertial/mass").get("value"))
            for ln in root.findall("link")
            if ln.find("inertial/mass") is not None}


def test_preview_answer_carries_the_shown_urdfs_tables(rig):
    with _serve(rig) as base:
        built = _get(base, "/api/components")
        r = _get(base, "/api/collapsed_preview_urdf?variant=v")
        assert r["ok"] is True
        with urllib.request.urlopen(base + r["urdf"]) as f:
            shown = ET.fromstring(f.read())
    links = {ln.get("name") for ln in shown.findall("link")}
    # the masses are those of the URDF the viewer draws ...
    assert r["urdf_masses"] == pytest.approx(_masses(shown))
    # ... which are not the built robot's: the folded link weighs its parts
    assert r["urdf_masses"] != pytest.approx(built["urdf_masses"])
    assert set(r["urdf_masses"]) - set(built["urdf_masses"])
    assert set(r["urdf_mesh_bytes"]) | set(r["urdf_mesh_missing"]) <= links
    assert set(r["default_mass_links"]) <= links
    assert set(r["mass_only"]) <= links
