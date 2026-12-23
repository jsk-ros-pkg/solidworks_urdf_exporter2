"""``_transmission_lines`` asks each part about each shaft line once.

Every part a motor drives adds its own axes to the shaft lines, and each new
driven part made the search ask every other part about every line again, the
ones it had already been asked about included: cubic in the parts, and on a
large assembly the slowest step of a build.  The lines only grow and a part
found on one is driven for good, so asking about the new lines is enough; the
parts found are the same.
"""
from types import SimpleNamespace

import numpy as np

from sw2robot.exporter import model
from sw2robot.exporter.modelparts import hardware


def _comp(name, x):
    world = np.eye(4)
    world[0, 3] = x
    return SimpleNamespace(name=name, link_name=name, world=world)


def _chain(n):
    """``n`` gears a metre apart (too far to share a belt), each mated to a
    spacer on the next one's shaft: the motor turns the first, which turns
    the next through the shaft, and so on down the chain."""
    comps = [_comp("motor", 0.0), _comp("plate", 0.0)]
    adjacency = {}
    up = (0.0, 0.0, 1.0)
    for i in range(n):
        comps += [_comp(f"gear_{i}", float(i)), _comp(f"spacer_{i}", i + 1.0)]
        adjacency[(f"gear_{i}", "plate")] = {"axis": ((float(i), 0.0, 0.0), up)}
        adjacency[(f"gear_{i}", f"spacer_{i}")] = {
            "axis": ((i + 1.0, 0.0, 0.0), up)}
    motor_line = [((0.0, 0.0, 0.0), up, "motor")]
    return comps, adjacency, {"motor"}, motor_line


def test_each_part_axis_meets_each_line_once(monkeypatch):
    n = 12
    comps, adjacency, actuators, lines = _chain(n)
    calls = []
    real = model._on_line

    def on_line(point, direction, line):
        calls.append(1)
        return real(point, direction, line)

    monkeypatch.setattr(hardware, "_on_line", on_line)
    found = model._transmission_lines(comps, adjacency, actuators, lines)
    assert {part for _p, _d, part in found} == {f"gear_{i}" for i in range(n)}
    # 2 axes per gear, 1 motor line + 2 lines per driven gear
    assert len(calls) <= (2 * n) * (1 + 2 * n)


def test_the_parts_found_do_not_change():
    comps, adjacency, actuators, lines = _chain(5)
    # a gear off every shaft and too far from the others to share a belt
    comps.append(_comp("gear_far", 50.0))
    adjacency[("gear_far", "plate")] = {"axis": ((50.0, 0.0, 0.0),
                                                 (0.0, 0.0, 1.0))}
    found = model._transmission_lines(comps, adjacency, actuators, lines)
    assert [(tuple(p), part) for p, _d, part in found] == [
        ((float(i), 0.0, 0.0), f"gear_{i}") if k == 0
        else ((i + 1.0, 0.0, 0.0), f"gear_{i}")
        for i in range(5) for k in (0, 1)]
