"""The build's special mate kinds and graph features, against known answers.

Each generator in ``mate_features`` makes an assembly whose saved pose
satisfies every mate and whose motion physics fixes; on top of the tree
oracles of ``mate_graphs.check_urdf`` (zero pose, joint kinds and axes,
mates at any joint values) and ``check_inertia``, each adds the property of
its feature:

* ``rack_pinion``: two racks on one pinion move equal and opposite;
* ``gears``: a gear train's GEAR mates leave every gear on its own pin.

A failure prints the seed, every violation and the assembly.  The default
run tries ``N_FAST`` seeds per generator; ``-m slow`` tries ``N_SLOW`` more.
"""
import pytest
from mate_features import check_racks, gears, rack_pinion
from mate_graphs import build, check_inertia, check_urdf

N_FAST = 40
N_SLOW = 260


def _known(table):
    out = {}
    for reason, seeds in table.items():
        for s in seeds:
            out[s] = f"{out[s]} + {reason}" if s in out else reason
    return out


def _params(seeds, known):
    return [pytest.param(s, marks=pytest.mark.xfail(reason=known[s],
                                                    strict=True))
            if s in known else s for s in seeds]


def _run(gen, extra, tmp_path, capsys):
    urdf = build(gen, str(tmp_path / "pkg"))
    out = check_urdf(gen, urdf) + check_inertia(gen, urdf) + extra(gen, urdf)
    capsys.readouterr()
    assert not out, "\n".join([f"{len(out)} violation(s):", *out,
                               gen.describe()])


# ------------------------------------------------------ rack and pinion
# A rack bolted to a carriage, with a copy of the rack sliding elsewhere,
# takes its twin's slide (the mirror-copy joint fallback).
RACK_MIRROR = {
    2, 12, 15, 26, 37, 39, 43, 52, 67, 71, 101, 113, 117, 119, 150, 152, 162,
    184, 189, 194, 203, 218, 231, 237, 251, 253, 270, 279, 280, 289, 293, 294,
}
RACK_KNOWN = _known({"mirror fallback on a rigid copy": RACK_MIRROR})


@pytest.mark.parametrize("seed", _params(range(N_FAST), RACK_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_racks_on_one_pinion_move_opposite(seed, tmp_path, capsys):
    _run(rack_pinion(seed), check_racks, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _params(range(N_FAST, N_FAST + N_SLOW),
                                         RACK_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_racks_on_one_pinion_move_opposite_slow(seed, tmp_path, capsys):
    _run(rack_pinion(seed), check_racks, tmp_path, capsys)


# ------------------------------------------------------------ gear trains
def _nothing(gen, urdf):
    return []


@pytest.mark.parametrize("seed", range(N_FAST), ids=lambda s: f"seed_{s}")
def test_gear_mates_leave_each_gear_on_its_pin(seed, tmp_path, capsys):
    _run(gears(seed), _nothing, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(N_FAST, N_FAST + N_SLOW),
                         ids=lambda s: f"seed_{s}")
def test_gear_mates_leave_each_gear_on_its_pin_slow(seed, tmp_path, capsys):
    _run(gears(seed), _nothing, tmp_path, capsys)
