"""An SW2URDF add-in link that holds several parts is one link for the
link table, the default-mass review, the editor's delete and every
per-link setting (#718, #719, #720).

The package is ``addin_parts.py``'s: ``dist_Link`` holds a segment and an
end effector, the end effector without a material.
"""
import contextlib
import io
import json
import xml.etree.ElementTree as ET

import addin_parts
import pytest
from test_mass_review_addin_links import _serving

from sw2robot.editor import webserver
from sw2robot.exporter.export import build

LINK, OWN, FOLDED = addin_parts.LINK, addin_parts.OWN, addin_parts.FOLDED
FIELDS = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")


def _build(pkg, extra=""):
    yml = pkg / f"{pkg.name}.joints.yaml"
    orig = pkg / "joints.yaml.orig"     # as the first build wrote it
    if extra:
        if not orig.exists():
            orig.write_bytes(yml.read_bytes())
        yml.write_text(orig.read_text(encoding="utf-8") + extra,
                       encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), config_path=str(yml) if yml.exists() else None,
              check_geometry=False)
    return ET.parse(pkg / "urdf" / f"{pkg.name}.urdf").getroot()


@pytest.fixture
def pkg(tmp_path):
    pkg = addin_parts.make_package(tmp_path / "arm")
    _build(pkg)
    return pkg


def _link(root, name=LINK):
    (link,) = [ln for ln in root.findall("link") if ln.get("name") == name]
    return link


def _inertial(root, name=LINK):
    el = _link(root, name).find("inertial")
    return {"mass": float(el.find("mass").get("value")),
            "com": [float(v) for v in el.find("origin").get("xyz").split()],
            **{k: float(el.find("inertia").get(k)) for k in FIELDS}}


def _same(got, want):
    assert got["mass"] == pytest.approx(want["mass"], rel=1e-5)
    assert got["com"] == pytest.approx(want["com"], rel=1e-5, abs=1e-9)
    for k in FIELDS:
        assert got[k] == pytest.approx(want[k], rel=1e-5, abs=1e-12), k


def test_the_table_lists_every_part_of_the_link(pkg):
    table = json.loads((pkg / "urdf" / "arm.links.json").read_text(
        encoding="utf-8"))
    assert table["links"][LINK]["components"] == [OWN, FOLDED]
    assert all(FOLDED not in e["components"] for n, e in
               table["links"].items() if n != LINK)


def test_a_part_with_a_default_mass_flags_its_link(pkg):
    """#718: the end effector has no material, so dist_Link is flagged;
    acknowledging the link clears it and lets the export go."""
    with _serving(pkg, "urdf/arm.urdf") as (handler, call):
        comps = call("/api/components")
        assert comps["default_mass_links"] == [LINK]
        assert comps["links"][LINK]["default_mass"]
        assert webserver._export_gate(handler, {})[1] == 409
        call("/api/set_mass_reviewed", {"links": [LINK], "reviewed": True})
        assert call("/api/components")["default_mass_links"] == []
        assert webserver._export_gate(handler, {}) is None


def test_a_setting_on_the_folded_part_settles_only_that_part(pkg):
    _build(pkg, f"masses: {{{addin_parts.FOLDED_KEY}: 0.05}}\n")
    with _serving(pkg, "urdf/arm.urdf") as (_handler, call):
        assert call("/api/components")["default_mass_links"] == []


@pytest.mark.parametrize("names", [[OWN], ["3_DOF_ARM_SEGMENT-1", OWN]],
                         ids=["link", "link_above"])
def test_deleting_the_link_removes_all_its_parts(pkg, names):
    """#719: the page sends the link's own part (and those of the links
    above it); every part of the link goes, and undo brings it back."""
    before = _inertial(_build(pkg), "base_link")
    with _serving(pkg, "urdf/arm.urdf") as (_handler, call):
        call("/api/set_exclude", {"names": names})
        root = ET.parse(pkg / "urdf" / "arm.urdf").getroot()
        assert LINK not in {ln.get("name") for ln in root.findall("link")}
        assert "END_EFFECTOR" not in ET.tostring(root, encoding="unicode")
        # nothing of the link is left on the base
        assert _inertial(root, "base_link") == before
        assert len(_link(root, "base_link").findall("visual")) == 1
        call("/api/undo", {})
        root = ET.parse(pkg / "urdf" / "arm.urdf").getroot()
        assert len(_link(root).findall("visual")) == 2


def test_a_target_mass_is_the_mass_of_the_whole_link(pkg):
    """#720: shared out by weight: the com stays, mass and tensor scale."""
    computed = _inertial(_build(pkg))
    got = _inertial(_build(pkg, f"masses: {{{LINK}: 0.5}}\n"))
    scale = 0.5 / computed["mass"]
    _same(got, {"mass": 0.5, "com": computed["com"],
                **{k: computed[k] * scale for k in FIELDS}})


# each entry against what it gives on a link of one part with the computed
# inertial of the whole link (mass_model.link_inertial): the fields given
# replace the computed ones, the others stay; `inertial:` wins over `masses:`
@pytest.mark.parametrize("extra,given", [
    ("inertial: {L: {mass: 0.5}}", {"mass": 0.5}),
    ("inertial: {L: {com: [0.1, 0, 0]}}", {"com": [0.1, 0.0, 0.0]}),
    ("inertial: {L: {izz: 0.0006}}", {"izz": 0.0006}),
    ("inertial: {L: {mass: 0.5, com: [0.1, 0, 0]}}",
     {"mass": 0.5, "com": [0.1, 0.0, 0.0]}),
    ("masses: {L: 0.5}\ninertial: {L: {com: [0.1, 0, 0]}}",
     {"com": [0.1, 0.0, 0.0]}),
], ids=["mass", "com", "izz", "mass+com", "masses+com"])
def test_an_inertial_entry_holds_for_the_whole_link(pkg, extra, given):
    computed = _inertial(_build(pkg))
    got = _inertial(_build(pkg, extra.replace("L:", f"{LINK}:") + "\n"))
    _same(got, {**computed, **given})


def test_density_frame_only_and_collision_reach_every_part(pkg):
    computed = _inertial(_build(pkg))
    root = _build(pkg, f"densities: {{{LINK}: 5400}}\n")
    # the segment is 6061 (2700) and the end effector SolidWorks' default
    # density (1000): at 5400 both weigh more, the end effector 5.4 times
    assert _inertial(root)["mass"] > 2 * computed["mass"]
    root = _build(pkg, f"collision: {{{LINK}: {{mode: none}}}}\n")
    assert _link(root).find("collision") is None
    root = _build(pkg, f"frame_only: [{LINK}]\n")
    assert len(_link(root)) == 0 or all(
        el.tag is ET.Comment for el in _link(root))


def test_the_folded_part_is_stamped_with_its_link(pkg):
    """A link's colors: / materials: entry covers its folded parts."""
    from sw2robot.exporter import pbr

    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.parse(pkg / "urdf" / "arm.urdf", parser).getroot()
    keys = [pbr.part_keys(b, LINK, set()) for b in _link(root)
            if b.tag == "visual"]
    assert keys == [[LINK], [addin_parts.FOLDED_KEY, LINK]]
