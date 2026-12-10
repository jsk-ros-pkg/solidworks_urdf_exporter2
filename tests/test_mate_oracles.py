"""The build's mate heuristics, checked against assemblies with a known answer.

``mate_graphs.generate(seed)`` assembles box parts into a tree whose saved
poses satisfy every mate (hinges, slides, bolted mounts; copies of one part
mated through different features).  For such an assembly physics says what
the URDF must be -- see ``mate_graphs.check_urdf``:

* zero joint values put every part where graph.json put it;
* at any joint values every mate still holds;
* a hinge turns about its CONCENTRIC axis, a slide moves along its rail, a
  bolted mount is fixed.

A failure prints the seed, every violation and the assembly.  Re-run one seed
with ``pytest tests/test_mate_oracles.py -k 'seed_17]'``.  The default run
tries ``N_FAST`` seeds; ``-m slow`` tries ``N_SLOW`` more.
"""
import pytest
from mate_graphs import build_and_check, generate

N_FAST = 200
N_SLOW = 1000

# Seeds that fail on main through a known bug, and which bug: each entry
# must flip to passing when that bug's fix lands (strict xfail).
KNOWN = {}


def _check(seed, tmp_path, capsys):
    gen = generate(seed)
    violations = build_and_check(gen, str(tmp_path / "pkg"))
    capsys.readouterr()                     # the build's own log
    assert not violations, "\n".join(
        [f"{len(violations)} violation(s):", *violations, gen.describe()])


def _params(seeds):
    return [pytest.param(s, marks=pytest.mark.xfail(reason=KNOWN[s],
                                                    strict=True))
            if s in KNOWN else s for s in seeds]


@pytest.mark.parametrize("seed", _params(range(N_FAST)),
                         ids=lambda s: f"seed_{s}")
def test_generated_assembly_builds_its_physics(seed, tmp_path, capsys):
    _check(seed, tmp_path, capsys)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _params(range(N_FAST, N_FAST + N_SLOW)),
                         ids=lambda s: f"seed_{s}")
def test_generated_assembly_builds_its_physics_slow(seed, tmp_path, capsys):
    _check(seed, tmp_path, capsys)
