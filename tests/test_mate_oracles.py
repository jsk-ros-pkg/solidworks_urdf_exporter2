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

# a check over generated inputs: the Linux pytest job runs it; the macOS
# and Windows jobs leave it out to stay within their time limits
pytestmark = pytest.mark.generated

N_FAST = 200
N_SLOW = 1000


def _check(seed, tmp_path, capsys):
    gen = generate(seed)
    urdf = build(gen, str(tmp_path / "pkg"))
    violations = check_urdf(gen, urdf) + check_inertia(gen, urdf)
    capsys.readouterr()                     # the build's own log
    assert not violations, "\n".join(
        [f"{len(violations)} violation(s):", *violations, gen.describe()])


@pytest.mark.parametrize("seed", range(N_FAST),
                         ids=lambda s: f"seed_{s}")
def test_generated_assembly_builds_its_physics(seed, tmp_path, capsys):
    _check(seed, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(N_FAST, N_FAST + N_SLOW),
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


@pytest.mark.parametrize("seed", range(N_META),
                         ids=lambda s: f"seed_{s}")
def test_redrawn_assembly_builds_the_same_robot(seed, tmp_path, capsys):
    _check_meta(seed, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(N_META, N_META + N_META_SLOW),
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
def test_four_bar_moves_as_one_loop(seed, parallelogram, tmp_path, capsys):
    _check_loop(seed, parallelogram, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("parallelogram", [True, False],
                         ids=["parallelogram", "general"])
@pytest.mark.parametrize("seed", range(N_LOOP, N_LOOP + N_LOOP_SLOW),
                         ids=lambda s: f"seed_{s}")
def test_four_bar_moves_as_one_loop_slow(seed, parallelogram, tmp_path,
                                         capsys):
    _check_loop(seed, parallelogram, tmp_path, capsys)
