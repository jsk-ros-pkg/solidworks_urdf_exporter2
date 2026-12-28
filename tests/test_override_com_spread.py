"""An overridden centre of mass shared over an expanded sub-assembly's parts
moves no part's centre of mass out of the part.

Override Mass Properties may put a sub-assembly's centre of mass apart from
its parts'.  Expanded, the parts share the difference
(:func:`~sw2robot.exporter.mass_model.spread_record`).  A flat plate moved
through its thickness, or a rod across its length, would weigh as no body
of its shape does: each part may move only within one standard deviation of
its own mass, along the way that mass spreads, and when that cannot keep
the record no share is given.
"""
import numpy as np
import pytest

from sw2robot.exporter.mass_model import combine, spread_record


def _box(mass, size, com):
    """A solid box of ``size`` (m, x y z) at ``com``, axes as the frame."""
    x, y, z = size
    return {"mass": mass, "com": list(com),
            "inertia": (mass * (y * y + z * z) / 12.0, 0.0, 0.0,
                        mass * (x * x + z * z) / 12.0, 0.0,
                        mass * (x * x + y * y) / 12.0)}


def _covariance(info):
    i = info["inertia"]
    tensor = np.array([[i[0], i[1], i[2]], [i[1], i[3], i[4]],
                       [i[2], i[4], i[5]]])
    return (np.trace(tensor) / 2.0 * np.eye(3) - tensor) / info["mass"]


# a plate 100 x 100 x 2 mm under an arm 10 x 10 x 200 mm along z
BASE = _box(0.2, (0.1, 0.1, 0.002), (0.0, 0.0, 0.0))
ARM = _box(0.05, (0.01, 0.01, 0.2), (0.0, 0.0, 0.1))


def _record(gap_mm):
    whole = combine(BASE, ARM)
    return dict(whole, com=list(np.add(whole["com"],
                                       np.divide(gap_mm, 1000.0))))


@pytest.mark.parametrize("gap_mm", [(0.0, 0.0, 3.0), (3.0, 0.0, 0.0),
                                    (2.0, -2.0, 4.0)])
def test_each_part_moves_within_its_own_mass(gap_mm):
    """The record is kept, and neither the plate through its thickness nor
    the arm across its length leaves its own mass."""
    record = _record(gap_mm)
    gap, shares = spread_record(record, [BASE, ARM])
    assert gap == pytest.approx(np.linalg.norm(gap_mm) / 1000.0)
    assert shares is not None
    moved = [dict(p, com=list(np.add(p["com"], d)))
             for p, (d, _) in zip((BASE, ARM), shares)]
    assert np.allclose(combine(*moved)["com"], record["com"], atol=1e-12)
    for part, (d, _) in zip((BASE, ARM), shares):
        assert d @ np.linalg.solve(_covariance(part), d) <= 1.0


def test_the_tensor_left_is_shared_so_the_parts_weigh_the_record():
    """Folded into one link again, the moved parts with their tensor
    shares are the record: its mass, centre of mass and tensor."""
    record = _record((2.0, -2.0, 4.0))
    _gap, shares = spread_record(record, [BASE, ARM])
    moved = [dict(p, com=list(np.add(p["com"], d)),
                  inertia=tuple(np.add(p["inertia"],
                                       np.multiply(p["mass"], per_kg))))
             for p, (d, per_kg) in zip((BASE, ARM), shares)]
    folded = combine(*moved)
    assert folded["mass"] == pytest.approx(record["mass"])
    assert np.allclose(folded["com"], record["com"], atol=1e-12)
    assert np.allclose(folded["inertia"], record["inertia"], rtol=1e-9,
                       atol=1e-15)


def test_a_gap_no_part_can_take_is_not_shared():
    """A centre of mass set 30 mm below a 2 mm plate, or 40 mm beside the
    plate and a slim arm: no move within the parts keeps it, so nothing is
    shared (the build keeps the parts' own and says so)."""
    _gap, shares = spread_record(dict(BASE, com=[0.0, 0.0, -0.03]), [BASE])
    assert shares is None
    _gap, shares = spread_record(_record((40.0, 0.0, 0.0)), [BASE, ARM])
    assert shares is None


def test_a_record_that_agrees_is_left_alone():
    """Within the tolerance of the CAD's numbers there is nothing to share."""
    gap, shares = spread_record(_record((0.0, 0.0, 0.2)), [BASE, ARM])
    assert gap < 5e-4 and shares is None
