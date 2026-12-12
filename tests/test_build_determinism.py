"""A build writes the same files whatever Python's hash seed.

Set and dict-of-set iteration order follows ``PYTHONHASHSEED``, so a build
that walks a set to name, order or choose something can give a different
robot -- or the same robot written differently -- from one run to the next.
Each case builds one generated assembly (``mate_graphs`` /
``mate_features``) in a fresh interpreter under each of ``HASH_SEEDS`` and
compares every output file byte for byte.  The hash seeds are fixed, so the
comparison itself is reproducible.  The joints.yaml is checked on its own,
so a known difference there does not hide one in the URDF.

``-m slow`` builds more assemblies of each kind.
"""
import filecmp
import os
import subprocess
import sys

import pytest

# a check over generated inputs: the Linux pytest job runs it; the macOS
# and Windows jobs leave it out to stay within their time limits
pytestmark = pytest.mark.generated

HASH_SEEDS = ("0", "1", "2")
TESTS = os.path.dirname(os.path.abspath(__file__))

_BUILD = """
import contextlib, io, sys
sys.path.insert(0, sys.argv[1])
import mate_features as mf
import mate_graphs as mg
kind, seed, out = sys.argv[2], int(sys.argv[3]), sys.argv[4]
gen = {
    "tree": mg.generate,
    "racks": mf.rack_pinion,
    "gears": mf.gears,
    "limits": mf.limited,
    "contact": mf.contact_hinges,
    "declared": mf.declared,
    "hidden": mf.hidden_parts,
    "wrapped": lambda s: mf.wrapped(s)[1],
    "parallelogram": lambda s: mg.fourbar(s, True),
    "fourbar": lambda s: mg.fourbar(s, False),
    "ring": lambda s: mg.ring_of_copies(),
}[kind](seed)
with contextlib.redirect_stdout(io.StringIO()):
    mg.build(gen, out)
"""


def _files(d):
    return sorted(os.path.relpath(os.path.join(r, f), d)
                  for r, _, fs in os.walk(d) for f in fs)


def build_differences(kind, seed, tmp_path, hash_seeds=HASH_SEEDS):
    """Output files that differ between builds under ``hash_seeds``."""
    outs = []
    for h in hash_seeds:
        out = str(tmp_path / f"h{h}")
        env = dict(os.environ, PYTHONHASHSEED=h)
        r = subprocess.run([sys.executable, "-c", _BUILD, TESTS, kind,
                            str(seed), out], env=env, capture_output=True,
                           text=True, check=False)
        assert r.returncode == 0, r.stderr[-2000:]
        outs.append(out)
    base = outs[0]
    differ = set()
    for other in outs[1:]:
        fa, fb = _files(base), _files(other)
        if fa != fb:
            differ.add(f"file list: {sorted(set(fa) ^ set(fb))}")
        for f in sorted(set(fa) & set(fb)):
            if not filecmp.cmp(os.path.join(base, f), os.path.join(other, f),
                               shallow=False):
                differ.add(f)
    return sorted(differ)


_DIFFERENCES = {}


def _differences(kind, seed, tmp_path_factory):
    """``build_differences`` once per assembly per worker."""
    if (kind, seed) not in _DIFFERENCES:
        _DIFFERENCES[(kind, seed)] = build_differences(
            kind, seed, tmp_path_factory.mktemp(f"{kind}{seed}"))
    return _DIFFERENCES[(kind, seed)]


def check_same(kind, seed, part, tmp_path_factory):
    """``part``: ``"joints.yaml"``, or ``"robot"`` for every other file."""
    differ = [f for f in _differences(kind, seed, tmp_path_factory)
              if (f.endswith(".joints.yaml")) == (part == "joints.yaml")]
    assert not differ, (f"{kind} seed {seed}: these files change with "
                        f"PYTHONHASHSEED {'/'.join(HASH_SEEDS)}: {differ}")


# four-bars too: their coupling fit and loop closures are built from set
# walks
KINDS = ("tree", "racks", "gears", "limits", "contact", "declared", "hidden",
         "wrapped", "parallelogram", "fourbar")
N_FAST = 1
N_SLOW = 11


def _cases(seeds):
    from mate_features import wrapped

    out = []
    for kind in KINDS:
        for s in seeds:
            if kind == "wrapped" and wrapped(s)[1] is None:
                continue                  # no branch moves inside
            out.append(pytest.param(kind, s, "robot",
                                    id=f"{kind}_seed_{s}_robot"))
            out.append(pytest.param(
                kind, s, "joints.yaml", id=f"{kind}_seed_{s}_joints_yaml"))
    return out


@pytest.mark.parametrize(("kind", "seed", "part"), _cases(range(N_FAST)))
def test_build_does_not_depend_on_the_hash_seed(kind, seed, part,
                                                tmp_path_factory):
    check_same(kind, seed, part, tmp_path_factory)


@pytest.mark.slow
@pytest.mark.parametrize(("kind", "seed", "part"),
                         _cases(range(N_FAST, N_FAST + N_SLOW)))
def test_build_does_not_depend_on_the_hash_seed_slow(kind, seed, part,
                                                     tmp_path_factory):
    check_same(kind, seed, part, tmp_path_factory)


# Hash seeds under which the two cases below came out differently before
# their choices were put in a fixed order: which one differs depends on the
# names involved, and neither differs among HASH_SEEDS alone.
TIE_HASH_SEEDS = ("0", "2", "3")


@pytest.mark.parametrize(("kind", "seed"), [
    # mate-less copies, each as far from two placed parts mirrored about a
    # plane: the copy must hang from the same one whatever the set order
    pytest.param("ring", 0, id="mirrored_nearest_parent"),
    # a four-bar whose hinge axes are reported with mixed signs: the way
    # round the loop sets the plane basis the coupling is fitted in
    pytest.param("fourbar", 12, id="fourbar_mixed_axis_signs"),
])
def test_tie_breaks_do_not_depend_on_the_hash_seed(kind, seed, tmp_path):
    differ = build_differences(kind, seed, tmp_path, TIE_HASH_SEEDS)
    assert not differ, (f"{kind} seed {seed}: these files change with "
                        f"PYTHONHASHSEED {'/'.join(TIE_HASH_SEEDS)}: {differ}")
