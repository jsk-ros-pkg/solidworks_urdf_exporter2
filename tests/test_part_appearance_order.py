"""The appearance of a part does not depend on the order SolidWorks lists
its appearance entries in (``GetRenderMaterials2``)."""

from itertools import permutations

import pytest

from sw2robot.exporter import read_failures
from sw2robot.exporter.modelparts import mass

ALU = "C:/sw/data/graphics/materials/metal/aluminum/polished aluminum.p2m"
COLOR = "C:/sw/data/graphics/materials/color.p2m"


class _Mat:
    def __init__(self, name, count=None, ents=None, raises=False):
        self.FileName = name
        self._count, self._ents, self._raises = count, ents, raises

    def GetEntitiesCount(self):
        if self._raises:
            raise RuntimeError("boom")
        return self._count

    def GetEntities(self):
        return self._ents


class _Bare:
    """An entry of a SolidWorks without the entity members."""

    def __init__(self, name):
        self.FileName = name


class _Doc:
    def __init__(self, mats):
        self._mats = mats
        self.Extension = self

    def GetRenderMaterials2(self, _option, _names):
        return list(self._mats)

    def GetPathName(self):
        return "C:/cad/plate.sldprt"


@pytest.fixture(autouse=True)
def no_com(monkeypatch):
    monkeypatch.setattr(mass, "as_iface", lambda obj, _name: obj)


def _pick(mats):
    return mass._part_appearance(_Doc(mats))


def test_measured_part_same_in_every_order():
    mats = [_Mat(ALU, 57), _Mat(COLOR, 12), _Mat(COLOR, 1)]
    answers = {_pick(p) for p in permutations(mats)}
    assert answers == {"metal/aluminum/polished aluminum"}


def test_tie_prefers_a_finish_over_color_then_path():
    for p in permutations([_Mat(COLOR, 3), _Mat(ALU, 3)]):
        assert _pick(p) == "metal/aluminum/polished aluminum"
    a, b = "C:/m/materials/plastic/abs.p2m", "C:/m/materials/plastic/pc.p2m"
    for p in permutations([_Mat(b, 2), _Mat(a, 2)]):
        assert _pick(p) == "plastic/abs"


def test_bare_entries_use_the_fixed_order():
    for p in permutations([_Bare(COLOR), _Bare(ALU)]):
        assert _pick(p) == "metal/aluminum/polished aluminum"


def test_part_level_entry_wins():
    doc = _Doc([])
    doc._mats = [_Mat(ALU, 40), _Mat(COLOR, 1, ents=[doc])]
    assert mass._part_appearance(doc) == "color"
    doc._mats.reverse()
    assert mass._part_appearance(doc) == "color"


def test_entry_that_raises_is_recorded_and_not_by_place():
    mats = [_Mat(ALU, raises=True), _Mat(COLOR, 2)]
    for p in permutations(mats):
        with read_failures.collecting() as seen:
            assert _pick(p) == "color"
        assert read_failures.APPEARANCE in seen


def test_no_entries_and_no_file_name():
    assert _pick([]) is None
    assert _pick([_Mat(None, 9), _Mat("", 3)]) is None
    assert _pick([_Mat(None, 9), _Mat(COLOR, 1)]) == "color"
