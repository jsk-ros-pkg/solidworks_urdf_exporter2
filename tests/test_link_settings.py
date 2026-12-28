"""One rule for which per-link setting holds for a ``mirror_limbs:`` copy
(:mod:`sw2robot.exporter.link_settings`): a row on the copy wins over the
source's, a row of the mass group on the copy keeps every source row of
that group off it, and without a row the source's applies."""
import contextlib
import io
import itertools

import pytest
from test_variant_split_mirrored_link import _graph

from sw2robot.exporter import link_settings as ls
from sw2robot.exporter import sectioncfg
from sw2robot.exporter.collision import LinkCollision
from sw2robot.exporter.model import build_model
from sw2robot.exporter.modelparts.config_tree import LINK_SECTIONS
from sw2robot.exporter.variant import LINK_SETTING_KEYS

MIRROR = [{"root": "arm", "plane": "xz", "prefix": "mirrored_"}]
INERTIAL = {"mass": 0.3, "com": [0.01, 0.02, 0.0], "ixx": 1e-4, "ixy": 1e-6,
            "ixz": 2e-6, "iyy": 1e-4, "iyz": 3e-6, "izz": 1e-4}
# a row of each section about the mass, as joints.yaml holds it
ROW = {
    "masses": lambda link: {link: 0.5},
    "densities": lambda link: {link: 7850},
    "inertial": lambda link: {link: INERTIAL},
    "mass_only": lambda link: [link],
}


def test_every_per_link_section_has_an_entry():
    # a new per-link section must say whether a copy takes its source's row
    for section in (*LINK_SECTIONS, *LINK_SETTING_KEYS,
                    *sectioncfg.LINK_MAPS, *sectioncfg.LINK_LISTS):
        assert section in ls.FROM_SOURCE, section
    assert set(ROW) == {*ls.MASS_GROUP, "mass_only"}


@pytest.mark.parametrize("section", sorted(ls.FROM_SOURCE))
def test_source_own_and_both(section):
    # a row in the link's own frame the mirror leaves as it is (a mass
    # only; a collision without primitives)
    S = ({"mass": 0.5} if section == sectioncfg.INERTIAL
         else LinkCollision() if section in ls.REFLECTED else "S")
    src = {section: {"arm": S}}
    own = {section: {"mirrored_arm": "C"}}
    both = {section: {"arm": S, "mirrored_arm": "C"}}
    get = ls.effective_link_settings
    xz = (1, -1, 1)
    want_src = (S, ls.SOURCE) if ls.FROM_SOURCE[section] else None
    assert get(src, "mirrored_arm", "arm", (), xz).get(section) == want_src
    assert get(own, "mirrored_arm", "arm", (), xz)[section] == ("C", ls.OWN)
    assert get(both, "mirrored_arm", "arm", (), xz)[section] == ("C", ls.OWN)
    # a link that is no copy takes its own row only
    assert get(src, "arm")[section] == (S, ls.OWN)
    assert section not in get(src, "plate")


@pytest.mark.parametrize("a,b", list(itertools.permutations(ls.MASS_GROUP, 2)))
def test_a_copy_row_of_the_mass_group_keeps_the_source_row_off(a, b):
    rows = {a: {"arm": "S"}, b: {"mirrored_arm": "C"}}
    got = ls.effective_link_settings(rows, "mirrored_arm", "arm", (),
                                     (1, -1, 1))
    assert got == {b: ("C", ls.OWN)}
    assert ls.origin(got, a) == ls.CAD


def _copy(tmp_path, **extra):
    cfg = {"base": "base", "mirror_limbs": MIRROR, **extra}
    with contextlib.redirect_stdout(io.StringIO()):
        model = build_model(_graph(), config=cfg, meshes_dir=str(tmp_path))
    return {c.link_name: c for c in model.components}


def _mass(comp):
    return {"masses": comp.mass_target,
            "densities": comp.density if comp.density_override else None,
            "inertial": comp.inertial_entry is not None or None,
            "mass_only": comp.mass_only or None}


@pytest.mark.parametrize("a,b", list(itertools.permutations(ls.MASS_GROUP, 2)))
def test_the_build_follows_the_rule(tmp_path, a, b):
    links = _copy(tmp_path, **{a: ROW[a]("arm"), b: ROW[b]("mirrored_arm")})
    got = _mass(links["mirrored_arm"])
    # only the copy's own row of the group reaches it
    assert got[b] is not None
    assert all(got[s] is None for s in ls.MASS_GROUP if s != b), got
    # and the source keeps its row
    assert _mass(links["arm"])[a] is not None


@pytest.mark.parametrize("section", [s for s in ROW if ls.FROM_SOURCE[s]])
def test_a_copy_without_rows_takes_the_source_row(tmp_path, section):
    links = _copy(tmp_path, **{section: ROW[section]("arm")})
    assert _mass(links["mirrored_arm"]) == _mass(links["arm"])


@pytest.mark.parametrize("section", ["masses", "densities"])
def test_the_weight_and_mass_only_reach_a_copy_separately(tmp_path, section):
    # hiding the copy's geometry says nothing about its weight
    links = _copy(tmp_path, **{section: ROW[section]("arm")},
                  mass_only=["mirrored_arm"])
    got = _mass(links["mirrored_arm"])
    assert got["mass_only"]
    assert got[section] == _mass(links["arm"])[section] is not None
    # and a weight of the copy's own does not draw it again
    rows = {"mass_only": {"arm": True}, section: {"mirrored_arm": 1.0}}
    assert ls.effective_link_settings(rows, "mirrored_arm", "arm") == {
        section: (1.0, ls.OWN), "mass_only": (True, ls.SOURCE)}


def test_a_copy_row_clears_the_source_density(tmp_path):
    # the copy's own target mass must not leave the source's density on it
    links = _copy(tmp_path, densities={"arm": 7850},
                  masses={"mirrored_arm": 0.5})
    copy = links["mirrored_arm"]
    assert not copy.density_override
    cad = _copy(tmp_path)["mirrored_arm"].density
    assert copy.density == pytest.approx(cad)
