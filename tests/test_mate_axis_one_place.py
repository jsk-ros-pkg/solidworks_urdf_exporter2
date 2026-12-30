"""The line a concentric mate puts its parts on is read in one place.

A mate's first entity need not name the axis: a ball in its socket, or a
point Concentric with a hole and listed first, records the placeholder
direction ``(1, 0, 0)``.  Every reader asks
:func:`~sw2robot.exporter.mate_relation.mate_axis_line`; code that takes
``dirs[0]`` of a mate as its axis again fails here.
"""
import re
from pathlib import Path

import numpy as np

from sw2robot.exporter.mate_relation import mate_axis_line

ROOT = Path(__file__).resolve().parents[1] / "sw2robot"
FIRST_DIR = re.compile(r"""(\.dirs|\[["']dirs["']\])\[0\]""")
# Readers left as they are.  This list only gets shorter.
LEFT = {
    # the STEP importer writes its own concentric mates, cylinder first
    "exporter/import_step.py",
    # the ghost axis the editor shows on a fixed joint, from any mate
    "exporter/modelparts/config_tree.py",
}


def test_no_reader_takes_a_mates_first_direction_as_its_axis():
    found = sorted(
        str(p.relative_to(ROOT)).replace("\\", "/")
        for p in ROOT.rglob("*.py")
        if FIRST_DIR.search(p.read_text(encoding="utf-8")))
    assert set(found) <= LEFT, sorted(set(found) - LEFT)


def _mate(etypes, points, dirs):
    return {"type": "CONCENTRIC", "etypes": etypes, "points": points,
            "dirs": dirs, "radii": [0.004] * len(etypes)}


def test_a_ball_in_its_socket_has_no_axis():
    ball = [0.05, 0.02, 0.0]
    assert mate_axis_line(_mate([5, 5], [ball, ball],
                                [[1, 0, 0], [1, 0, 0]])) is None


def test_a_point_listed_first_gives_the_holes_axis():
    m = _mate([0, 4], [[0.02, 0.03, 0.01], [0.02, 0.03, 0.0]],
              [[1, 0, 0], [0, 0, 1]])
    point, direction = mate_axis_line(m)
    np.testing.assert_allclose(direction, [0, 0, 1])
    np.testing.assert_allclose(point[:2], [0.02, 0.03])
