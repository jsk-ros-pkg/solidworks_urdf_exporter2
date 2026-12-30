"""A build does not depend on the last bits of the recorded numbers.

Symmetric assemblies hold candidates that are equally good to the last bit
of a float: four identical mounts in a square between two plates, copies of
one part at equal distances, identical screws.  Another CPU or another
extraction reports other last bits, so a choice made by comparing raw
floats (``min(cands, key=distance)``) follows that noise.  Each assembly
here is built as written and several times with +-1e-13 added to every
recorded float (0, 1 and -1 left alone); the tree, the joint types, the
axes and the ranges must stay the same.
"""
import contextlib
import io
import json
import os
import random

import mate_graphs as mg
import numpy as np
import pytest

from sw2robot.exporter.modelparts.assemble import build_model
from sw2robot.exporter.modelparts.ties import (
    clearly_below,
    pick_max,
    pick_min,
    sort_tied,
)
from sw2robot.exporter.state import GraphState

NOISE = 1e-13
NOISE_SEEDS = range(8)


def _noisy(value, rng):
    if isinstance(value, float) and value not in (0.0, 1.0, -1.0):
        return value + rng.uniform(-NOISE, NOISE)
    if isinstance(value, list):
        return [_noisy(v, rng) for v in value]
    if isinstance(value, dict):
        return {k: _noisy(v, rng) for k, v in value.items()}
    return value


def _joints(path):
    with contextlib.redirect_stdout(io.StringIO()):
        model = build_model(GraphState.load(path))

    def r(x):
        return None if x is None else round(float(x), 6)
    return sorted(
        (j.parent, j.child, j.jtype,
         None if j.axis is None else tuple(r(a) + 0.0 for a in j.axis),
         r(j.lower), r(j.upper))
        for j in model.joints)


def _builds(gen, tmp_path):
    """The joints of ``gen`` as written, then of each noisy copy."""
    pkg = gen.write(str(tmp_path / "pkg"))
    path = os.path.join(pkg, "graph.json")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out = [_joints(path)]
    for seed in NOISE_SEEDS:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(_noisy(raw, random.Random(seed)), f)
        out.append(_joints(path))
    return out


# a corner of the square, well away from round numbers so every coordinate
# is a float the noise reaches
_AT = np.array([0.1234567, -0.0456789, 0.0321])
_SIDE = 0.0347


def _square(mates_of):
    """Two plates and four identical mounts at the corners of a square
    between them.  ``mates_of(k)`` -> (mates with ``plate``, mates with
    ``base``) of mount ``k``, each a subset of ("CONCENTRIC",
    "COINCIDENT")."""
    plate_t = mg.PartType("Plate", np.array([0.08, 0.08, 0.004]), [])
    mount_t = mg.PartType("Mount", np.array([0.01, 0.01, 0.012]), [])
    comps = [mg._component("base-1", plate_t, mg.trans(_AT), fixed=True),
             mg._component("plate-1", plate_t,
                           mg.trans(_AT + np.array([0, 0, 0.016])))]
    edges = []
    z = np.array([0.0, 0.0, 1.0])
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    for k, (sx, sy) in enumerate(corners, start=1):
        name = f"mount-{k}"
        p = _AT + np.array([sx * _SIDE / 2, sy * _SIDE / 2, 0.002])
        comps.append(mg._component(name, mount_t, mg.trans(p + np.array([0, 0, 0.006]))))
        for other, types, h in zip(("plate-1", "base-1"), mates_of(k),
                                   (0.014, 0.002)):
            q = p + np.array([0, 0, h - 0.002])
            mates = []
            for t in types:
                if t == "CONCENTRIC":
                    mates.append(mg._geo("CONCENTRIC", mg.CYLINDER, [q, q],
                                         [z, z], (other, name),
                                         mg.HOLE_RADIUS))
                else:
                    mates.append(mg._geo("COINCIDENT", mg.PLANE, [q, q],
                                         [z, -z], (other, name)))
            conc = next((m for m in mates if m.type == "CONCENTRIC"), None)
            edges.append(mg.MateEdge(
                a=other, b=name, types=[m.type for m in mates],
                axis_point=conc.points[0] if conc else None,
                axis_dir=conc.dirs[0] if conc else None, mates=mates))
    graph = GraphState(robot_name="mounts", source_assembly="mounts.SLDASM",
                       components=comps, edges=edges, ground=["base-1"],
                       base="base-1")
    return mg.Generated(graph, {"Plate": plate_t, "Mount": mount_t}, [], None)


def mounts_between_plates():
    """Each mount: plane + axis with ``base``, axis only with ``plate``;
    one mount the other way round."""
    return _square(lambda k: (("CONCENTRIC",),
                              ("COINCIDENT", "CONCENTRIC")) if k != 3
                   else (("CONCENTRIC",), ("COINCIDENT",)))


def mounts_and_copies():
    """The square of mounts, two of them without any mate: copies the
    build hangs like their mated twins, each as far from two hosts."""
    gen = mounts_between_plates()
    g = gen.graph
    g.edges = [e for e in g.edges if e.b not in ("mount-2", "mount-4")]
    return gen


def floating_mounts():
    """The square of mounts with nothing grounded: both plates are hubs
    as far from the middle of the assembly, so which one is the base is a
    tie the names decide."""
    gen = mounts_between_plates()
    g = gen.graph
    g.ground, g.base = [], None
    for c in g.components:
        c.fixed = False
    return gen


def floating_copies():
    """:func:`mounts_and_copies` with nothing grounded."""
    gen = floating_mounts()
    g = gen.graph
    g.edges = [e for e in g.edges if e.b not in ("mount-2", "mount-4")]
    return gen


def pin_at_the_cut_off():
    """Two levers on a plate and a sub-assembly bolted on: its horn on its
    case held by one concentric mate of radius 3 mm, the fastener cut-off
    itself.  The noise puts the radius a few bits either side of it; the
    horn turns in every build."""
    gen = mg.add_subassembly(mg.levers(), np.random.default_rng(3))
    sub = gen.graph.subassemblies[mg.SUBASSEMBLY_PATH]
    sub.limit_joints = []
    for edge in sub.edges:
        edge.mates = [m for m in edge.mates if m.type == "CONCENTRIC"]
        for m in edge.mates:
            m.radii = [0.003, 0.003]
        edge.types = [m.type for m in edge.mates]
    return gen


CASES = {"mounts": mounts_between_plates, "copies": mounts_and_copies,
         "floating": floating_mounts, "floating-copies": floating_copies,
         "pin": pin_at_the_cut_off}


@pytest.mark.parametrize("case", sorted(CASES))
def test_noise_does_not_change_the_robot(case, tmp_path):
    builds = _builds(CASES[case](), tmp_path)
    for seed, got in zip(NOISE_SEEDS, builds[1:]):
        assert got == builds[0], f"noise seed {seed}"


def test_pick_min_ties_within_tolerance():
    # values a noise apart tie, and the name decides -- also across a
    # rounding border (0.5e-9 would split them under round(d / 1e-9))
    for d in (0.0, 0.5e-9, 0.25):
        items = [("b", d), ("a", d + 3e-13)]
        assert pick_min(items, key=lambda x: (x[1], x[0]))[0] == "a"
    # a real difference still counts
    assert pick_min([("b", 0.1), ("a", 0.1 + 1e-6)],
                    key=lambda x: (x[1], x[0]))[0] == "b"
    assert pick_max([("b", 2.0), ("a", 2.0 - 1e-14)],
                    key=lambda x: (x[1], x[0]))[0] == "a"
    assert sort_tied([3.0, 1.0 + 1e-14, 1.0, 2.0], key=lambda x: x) == \
        [1.0 + 1e-14, 1.0, 2.0, 3.0]
    assert pick_min([], key=lambda x: x, default="none") == "none"


def test_the_pin_at_the_cut_off_turns(tmp_path):
    builds = _builds(pin_at_the_cut_off(), tmp_path)
    assert any(jt == "revolute" and child.startswith("Servo")
               for _p, child, jt, *_ in builds[0]), builds[0]


def test_clearly_below_a_limit():
    # the limit itself, a few bits either side of it: not below
    for r in (0.0029999999999999996, 0.003, 0.0030000000000000005):
        assert not clearly_below(r, 0.003)
        assert not clearly_below(0.003, r)
    # a real difference counts, also on arrays
    assert clearly_below(0.0029, 0.003)
    assert clearly_below(0.003, 0.0031)
    assert list(clearly_below(0.003, np.array([0.003 + 1e-13, 0.0031]))) \
        == [False, True]
