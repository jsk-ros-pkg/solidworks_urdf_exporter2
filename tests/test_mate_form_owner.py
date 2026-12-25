"""Which part a mate's finite form puts each entity on.

The global solve judges a pair that no first-order motion moves by stepping
the assembly a finite amount (``_lock_moves_beyond_first_order``).  For that
step a mate is read as a finite form, and some forms are not symmetric: a
line held in a plane keeps the line of one part in the plane of the other.
Read the other way round -- the plane on the line's part -- it is another
constraint once the parts turn.  The plane belongs to the part that owns it,
not to whichever end of the edge a frozenset happens to list first, so the
verdict must not change with the order of the ends or with PYTHONHASHSEED.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_classify_geo import LINE, PLANE, X, Y, Z, coinc_planes, conc, dup
from test_transient_global_lock import _comp, _graph

from sw2robot.exporter import mate_relation
from sw2robot.exporter.mate_relation import (
    _mate_constraints,
    mate_form_ends,
)
from sw2robot.exporter.model import build_model
from sw2robot.exporter.modelparts import solver
from sw2robot.exporter.state import MateEdge, MateGeo, edge_ends

HERE = Path(__file__).resolve().parent


def _owned(m, owners):
    return {**m, "owners": list(owners)}


def _edge(a, b, mates_):
    ax = next(((m["points"][0], m["dirs"][0]) for m in mates_
               if m["type"] == "CONCENTRIC"), None)
    return MateEdge(a=a, b=b, types=[m["type"] for m in mates_],
                    axis_point=ax[0] if ax else None,
                    axis_dir=ax[1] if ax else None,
                    mates=[MateGeo(**m) for m in mates_])


def _mates(a, b, *mates_):
    """Each mate owned entity by entity by ``a`` then ``b``."""
    return dup(*(_owned(m, (a, b)) for m in mates_))


def line_in_plane(plane_owner, line_owner, p, n, d, plane_first=True):
    """The line along ``d`` through ``p`` of ``line_owner`` held in the plane
    normal to ``n`` through ``p`` of ``plane_owner``."""
    p = [float(v) for v in p]
    ents = [(PLANE, p, n, plane_owner), (LINE, p, d, line_owner)]
    if not plane_first:
        ents.reverse()
    return {"type": "COINCIDENT", "etypes": [e[0] for e in ents],
            "points": [e[1] for e in ents],
            "dirs": [list(map(float, e[2])) for e in ents],
            "radii": [None, None], "owners": [e[3] for e in ents]}


def loop(swap_ends=False, plane_first=True):
    """A closed loop of nine parts.

    ``collar``, ``plate``, ``arm`` and ``fork`` turn about one Z axis on the
    ``base``; ``slide`` rests flat on ``plate`` and on ``lever``; ``lever``
    and ``link`` share a hinge along X; ``rod`` turns in ``fork`` about
    another X axis and its line lies in a plane of ``link``.  The mates hold
    the ``lever -- link`` hinge still, beyond first order too.
    """
    def ends(a, b):
        return (b, a) if swap_ends else (a, b)

    def e(a, b, *mates_):
        a, b = ends(a, b)
        return _edge(a, b, _mates(a, b, *mates_))

    edges = [
        e("slide-1", "plate-1", coinc_planes([0.013, -0.019, -0.018], Y)),
        e("slide-1", "lever-1", coinc_planes([0.013, -0.019, -0.018], Y)),
        e("base-1", "collar-1", conc([0.0, 0.0, 0.15], Z)),
        e("base-1", "arm-1", conc([0.0, 0.0, -0.002], Z),
          coinc_planes([-0.007, 0.003, -0.007], Z)),
        e("collar-1", "plate-1", conc([0.0, 0.0, 0.15], Z),
          coinc_planes([0.0, 0.0, -0.011], Z)),
        e("lever-1", "link-1", conc([-0.013, -0.026, -0.001], X),
          coinc_planes([-0.008, -0.026, -0.001], X)),
        e("arm-1", "fork-1", conc([0.0, 0.0, -0.003], Z),
          coinc_planes([0.0, 0.0, -0.006], Z)),
        e("rod-1", "fork-1", conc([0.012, 0.013, 0.001], X)),
    ]
    a, b = ends("link-1", "rod-1")
    m = line_in_plane("link-1", "rod-1", [0.0, 0.013, 0.001], Y, X,
                      plane_first)
    edges.append(_edge(a, b, dup(m)))
    names = ["base-1", "collar-1", "plate-1", "slide-1", "lever-1",
             "link-1", "rod-1", "fork-1", "arm-1"]
    return _graph("loop", [_comp(n) for n in names], edges)


def _types(model):
    return {j.name: j.jtype for j in model.joints}


def test_the_plane_rides_its_owner_whatever_order_the_entities_are_in():
    for plane_first in (True, False):
        m = line_in_plane("link-1", "rod-1", [0.0, 0.0, 0.0], Y, X,
                          plane_first)
        constraints, holder = _mate_constraints(m, [], set())
        assert m["owners"][holder] == "link-1"
        key = frozenset(("link-1", "rod-1"))
        assert mate_form_ends(key, m, holder) == ("link-1", "rod-1")


def test_an_owner_below_an_end_names_that_end():
    m = line_in_plane("link-1/face-1", "", [0.0, 0.0, 0.0], Y, X, False)
    _, holder = _mate_constraints(m, [], set())
    key = frozenset(("link-1", "link-1/rod-1"))
    assert mate_form_ends(key, m, holder) == ("link-1", "link-1/rod-1")


def test_a_mate_without_owners_reads_in_edge_order():
    m = line_in_plane("", "", [0.0, 0.0, 0.0], Y, X)
    _, holder = _mate_constraints(m, [], set())
    key = frozenset(("rod-1", "link-1"))
    assert mate_form_ends(key, m, holder) == edge_ends(key) \
        == ("link-1", "rod-1")


@pytest.mark.parametrize("plane_first", [True, False])
@pytest.mark.parametrize("swap_ends", [False, True])
def test_the_hinge_held_by_a_line_in_a_plane_stays_fixed(
        swap_ends, plane_first):
    model = build_model(loop(swap_ends, plane_first))
    assert _types(model)["link_1__lever_1"] == "fixed"


@pytest.mark.parametrize("first", [0, 1])
def test_the_verdict_does_not_follow_the_order_the_ends_are_read_in(
        monkeypatch, first):
    """Reading every edge's ends the other way round flips the sign of its
    rows; that must leave every joint as it is."""
    base = _types(build_model(loop()))
    order = (lambda key: tuple(sorted(key, reverse=bool(first))))
    monkeypatch.setattr(solver, "edge_ends", order)
    monkeypatch.setattr(mate_relation, "edge_ends", order)
    assert _types(build_model(loop())) == base


_BUILD = """
import json, sys
sys.path.insert(0, sys.argv[1])
from test_mate_form_owner import loop, _types
from sw2robot.exporter.model import build_model
print(json.dumps(_types(build_model(loop())), sort_keys=True))
"""


def test_builds_are_the_same_under_every_hash_seed():
    out = set()
    for seed in ("0", "1", "2", "3", "4", "5"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        res = subprocess.run([sys.executable, "-c", _BUILD, str(HERE)],
                             env=env, capture_output=True, text=True,
                             check=True)
        last = res.stdout.strip().splitlines()[-1]
        out.add(last)
        assert json.loads(last)["link_1__lever_1"] == "fixed"
    assert len(out) == 1


def test_mate_rows_keep_their_values():
    m = line_in_plane("link-1", "rod-1", [0.0, 0.013, 0.001], Y, X)
    rows = mate_relation._mate_rows(m, [], set())
    constraints, _ = _mate_constraints(m, [], set())
    assert np.allclose(rows, [r for r, _ in constraints])
