"""The build's mate heuristics, checked against assemblies with a known answer.

``mate_graphs.generate(seed)`` assembles box parts into a tree whose saved
poses satisfy every mate (hinges, slides, bolted mounts; copies of one part
mated through different features).  For such an assembly physics says what
the URDF must be -- see ``mate_graphs.check_urdf``:

* zero joint values put every part where graph.json put it;
* at any joint values every mate still holds;
* a hinge turns about its CONCENTRIC axis, a slide moves along its rail, a
  bolted mount is fixed.

Further oracles: every link's inertial is its box (``check_inertia``); the
ROS package's URDF, plain and folded, weighs the same at any joint values
(``check_export``); renumbering copies, moving part origins and redrawing
axis signs build the same joints (``kinematics_gap``); a four-bar
(``fourbar``) moves as one closed loop (``check_loop``).

A failure prints the seed, every violation and the assembly.  Re-run one seed
with ``pytest tests/test_mate_oracles.py -k 'seed_17]'``.  The default run
tries ``N_FAST`` seeds; ``-m slow`` tries ``N_SLOW`` more.
"""
import os

import numpy as np
import pytest
from mate_graphs import (
    build,
    check_export,
    check_inertia,
    check_loop,
    check_poly_home,
    check_urdf,
    flip_signs,
    fourbar,
    generate,
    kinematics,
    kinematics_gap,
    relabel,
    reorigin,
)

N_FAST = 200
N_SLOW = 1000

# Seeds that fail on main through a known bug (strict xfail: a seed must
# start passing once every bug it hits is fixed, and then leaves this list).
# The unsolved-mate repair moves a copy pinned through another feature of its
# part onto the axis a sibling uses (#485).
SNAP_SEEDS = set()          # none left: fixed
# A copy that its own mates bolt down takes the hinge or slide of a copy
# of the same part elsewhere (the mirror-copy joint fallback).
MIRROR_SEEDS = set()          # none left: fixed
KNOWN = {s: " + ".join(
    name for name, seeds in (("#485 unsolved-mate snap", SNAP_SEEDS),
                             ("mirror fallback on a rigid copy", MIRROR_SEEDS))
    if s in seeds) for s in SNAP_SEEDS | MIRROR_SEEDS}


def _check(seed, tmp_path, capsys):
    gen = generate(seed)
    urdf = build(gen, str(tmp_path / "pkg"))
    violations = check_urdf(gen, urdf) + check_inertia(gen, urdf)
    capsys.readouterr()                     # the build's own log
    assert not violations, "\n".join(
        [f"{len(violations)} violation(s):", *violations, gen.describe()])


def _params(seeds, known=KNOWN):
    return [pytest.param(s, marks=pytest.mark.xfail(reason=known[s],
                                                    strict=True))
            if s in known else s for s in seeds]


def _known(table):
    """``{reason: seeds}`` -> ``{seed: reasons}``."""
    out = {}
    for reason, seeds in table.items():
        for s in seeds:
            out[s] = f"{out[s]} + {reason}" if s in out else reason
    return out


@pytest.mark.parametrize("seed", _params(range(N_FAST)),
                         ids=lambda s: f"seed_{s}")
def test_generated_assembly_builds_its_physics(seed, tmp_path, capsys):
    _check(seed, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _params(range(N_FAST, N_FAST + N_SLOW)),
                         ids=lambda s: f"seed_{s}")
def test_generated_assembly_builds_its_physics_slow(seed, tmp_path, capsys):
    _check(seed, tmp_path, capsys)


# ------------------------------------------------- the same robot, redrawn
# Renumbering the copies of a part, taking a part file's origin and axes
# elsewhere (mesh, features and saved poses moving with them), and drawing
# each cylinder axis's reported sign again describe the same mechanism: the
# built joints (world axis, hinge line, limits, parent) must not change.
# The ROS package's URDF, plain and with fixed links folded, must weigh what
# the parts weigh at any joint values.
N_META = 100
N_META_SLOW = 400
# a redrawn assembly runs into the two known bugs on further seeds
META_SNAP_SEEDS = set()          # none left: fixed
META_MIRROR_SEEDS = set()          # none left: fixed
META_KNOWN = _known({"#485 unsolved-mate snap": META_SNAP_SEEDS,
                     "mirror fallback on a rigid copy": META_MIRROR_SEEDS})


def _check_meta(seed, tmp_path, capsys):
    gen = generate(seed)
    pkg = str(tmp_path / "pkg")
    urdf = build(gen, pkg)
    out = check_export(gen, pkg, urdf, False) + check_export(gen, pkg, urdf,
                                                            True)
    rng = np.random.default_rng(seed + 7)
    moved, rename = relabel(gen, rng)
    variants = [("relabel", moved, rename), ("reorigin", reorigin(gen, rng),
                                              None),
                ("flip signs", flip_signs(gen, rng), None)]
    for tag, other, names in variants:
        o = build(other, str(tmp_path / tag.replace(" ", "_")))
        out += [f"{tag}: {x}" for x in kinematics_gap(
            kinematics(gen, urdf), kinematics(other, o), names)]
        if tag == "reorigin":
            out += [f"{tag}: {x}" for x in check_urdf(other, o)
                    + check_inertia(other, o)]
    capsys.readouterr()
    assert not out, "\n".join([f"{len(out)} violation(s):", *out,
                               gen.describe()])


@pytest.mark.parametrize("seed", _params(range(N_META), META_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_redrawn_assembly_builds_the_same_robot(seed, tmp_path, capsys):
    _check_meta(seed, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _params(range(N_META, N_META + N_META_SLOW),
                                         META_KNOWN),
                         ids=lambda s: f"seed_{s}")
def test_redrawn_assembly_builds_the_same_robot_slow(seed, tmp_path, capsys):
    _check_meta(seed, tmp_path, capsys)


# ------------------------------------------------------- closed four-bars
# ``fourbar(seed, parallelogram)``: one degree of freedom, a loop that must
# stay shut at every driver value inside the limits -- exactly through the
# URDF's linear <mimic> for a parallelogram, to LOOP_TOL through the
# joints.yaml ``poly`` for a general four-bar -- and a coupling that does not
# depend on the reported sign of any hinge axis.
N_LOOP = 50
N_LOOP_SLOW = 250
# The four-bar fixes this branch sits on (fix-fourbar-branch, -toggle,
# -poly) leave no known failing four-bar seed, under any hash seed.
LOOP_KNOWN = {True: {}, False: {}}
LOOP_HASH = {True: set(), False: set()}


def _check_loop(seed, parallelogram, tmp_path, capsys):
    gen = fourbar(seed, parallelogram=parallelogram)
    pkg = str(tmp_path / "pkg")
    urdf = build(gen, pkg)
    out = check_urdf(gen, urdf, n_samples=0) + check_inertia(gen, urdf)
    other = flip_signs(gen, np.random.default_rng(seed + 3))
    o = build(other, str(tmp_path / "flip"))
    out += [f"flip signs: {x}" for x in kinematics_gap(
        kinematics(gen, urdf), kinematics(other, o))]
    urdf.load_polys(os.path.join(pkg, f"{gen.graph.robot_name}.joints.yaml"))
    out += check_loop(gen, urdf) + check_poly_home(urdf)
    capsys.readouterr()
    assert not out, "\n".join([f"{len(out)} violation(s):", *out,
                               gen.describe()])


@pytest.mark.parametrize("parallelogram", [True, False],
                         ids=["parallelogram", "general"])
@pytest.mark.parametrize("seed", range(N_LOOP), ids=lambda s: f"seed_{s}")
def test_four_bar_moves_as_one_loop(seed, parallelogram, tmp_path, capsys,
                                    request):
    _xfail_loop(request, seed, parallelogram)
    _check_loop(seed, parallelogram, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("parallelogram", [True, False],
                         ids=["parallelogram", "general"])
@pytest.mark.parametrize("seed", range(N_LOOP, N_LOOP + N_LOOP_SLOW),
                         ids=lambda s: f"seed_{s}")
def test_four_bar_moves_as_one_loop_slow(seed, parallelogram, tmp_path,
                                         capsys, request):
    _xfail_loop(request, seed, parallelogram)
    _check_loop(seed, parallelogram, tmp_path, capsys)


def _xfail_loop(request, seed, parallelogram):
    reason = LOOP_KNOWN[parallelogram].get(seed)
    if reason:
        request.node.add_marker(pytest.mark.xfail(reason=reason, strict=True))
    elif seed in LOOP_HASH[parallelogram]:
        request.node.add_marker(pytest.mark.xfail(
            reason="four-bar coupling follows set order (PYTHONHASHSEED)",
            strict=False))
