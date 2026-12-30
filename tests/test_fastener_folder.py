"""A part's folder marks it a fastener only when the folder's whole name is a
hardware-library name, never because one word of a project folder is."""

import pytest

from sw2robot.exporter.model import is_fastener_part
from sw2robot.exporter.modelparts.assemble import tag_fasteners
from sw2robot.exporter.modelparts.hardware import fastener_reason


def _path(sep, *segs):
    return sep.join(segs)


@pytest.mark.parametrize("sep", ["\\", "/"])
@pytest.mark.parametrize("folder", [
    "arm_robot", "screw_robot", "pin_sorter", "Bolt tightening cell",
    "link_with_screw", "radial_pin_hand", "M3_bracket_project"])
def test_project_folder_says_nothing(sep, folder):
    for part in ("plate", "arm", "base"):
        path = _path(sep, "C:", "Users", "me", folder, f"{part}.SLDPRT")
        assert is_fastener_part(part, path) is False


@pytest.mark.parametrize("sep", ["\\", "/"])
@pytest.mark.parametrize("folder", [
    "Bolts", "Bolt", "M3", "Screws ISO", "M3 screws", "ISO 4762", "Nuts",
    "Washers", "Pin", "FS-M3", "ボルト", "螺丝"])
def test_library_folder_marks_its_parts(sep, folder):
    path = _path(sep, "C:", "lib", folder, "part_a.SLDPRT")
    assert fastener_reason("part_a", path) == "folder"


def test_screw_by_own_name_in_project_folder():
    path = "C:/Users/me/screw_robot/M3x8_screw.SLDPRT"
    assert fastener_reason("M3x8_screw", path) == "name"


def test_config_entries_still_match_the_folder():
    path = "C:/Users/me/screw_robot/plate.SLDPRT"
    assert is_fastener_part("plate", path, extra=["screw_robot"]) is True
    assert is_fastener_part("M3x8", "C:/x/Bolts/M3x8.SLDPRT",
                            keep=["bolts/"]) is False


class _Comp:
    def __init__(self, name, part_path):
        self.name = name
        self.part_path = part_path
        self.is_fastener = False


def _hinge():
    return {frozenset(("plate", "arm")): {
        "types": ["CONCENTRIC", "COINCIDENT"], "axis": [0, 0, 1], "mates": []}}


def test_project_folder_keeps_the_hinge():
    comps = [_Comp(n, f"C:\\Users\\me\\screw_robot\\{n}.SLDPRT")
             for n in ("plate", "arm")]
    adjacency = _hinge()
    tag_fasteners(comps, adjacency, {})
    assert not any(c.is_fastener for c in comps)
    assert not any(r.get("fastener") for r in adjacency.values())


def test_folder_weld_of_a_movable_joint_names_the_part(capsys):
    comps = [_Comp("plate", "C:/Users/me/arm_robot/plate.SLDPRT"),
             _Comp("arm", "C:/lib/Bolts/arm.SLDPRT")]
    tag_fasteners(comps, _hinge(), {})
    out = capsys.readouterr().out
    assert "'arm' welded fixed as a fastener" in out
    assert "'Bolts'" in out
    assert "'plate'" not in out
