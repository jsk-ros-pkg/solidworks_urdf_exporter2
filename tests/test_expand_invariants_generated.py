"""Expanding a sub-assembly must not change the robot (generated inputs).

Each seed draws a random mate graph (``mate_graphs.generate``) and bolts a
sub-assembly instance onto one of its parts (``mate_graphs.add_subassembly``):
a case and a horn on a hinge or a slide with a limit mate, the instance's
mass overridden in SolidWorks or not, and the instance flexible (the horn
posed in the robot away from its document pose) or not.  The seeds cycle
through all eight combinations.  The default build (the instance expanded,
because its horn moves) must be the same robot as

* the build with the instance kept whole (``no_expand:``): the same mass and
  centre of mass, every part in the same place, and the limit stops where
  the sub-assembly document puts them; and
* a build variant that collapses the instance into one link: the same, and
  the same parts moving against each other.

See ``expand_invariants`` for the checks and their tolerances.
"""
import itertools
import json

import expand_invariants as ei
import mate_graphs
import numpy as np
import pytest

# a check over generated inputs: the Linux pytest job runs it; the macOS
# and Windows jobs leave it out to stay within their time limits
pytestmark = pytest.mark.generated

CASES = list(itertools.product(("revolute", "prismatic"), (False, True),
                               (False, True)))
SEEDS = range(2 * len(CASES))
INSTANCE = f"{mate_graphs.SUBASSEMBLY}-1"
VARIANT = "variants:\n  whole:\n    default: no_expand\n"


def _generated(seed):
    """The seed's assembly with a sub-assembly instance added.

    Returns
    -------
    mate_graphs.Generated
    """
    kind, override, flexible = CASES[seed % len(CASES)]
    rng = np.random.default_rng(seed)
    gen = mate_graphs.generate(seed, n_parts=int(rng.integers(2, 5)))
    return mate_graphs.add_subassembly(gen, rng, kind=kind,
                                       override=override, flexible=flexible)


def _build(gen, pkg, config=None, variant=None):
    """Write ``gen`` (meshes included) and build it."""
    gen.write(str(pkg))
    graph = json.loads((pkg / "graph.json").read_text(encoding="utf-8"))
    return graph, ei.build(graph, pkg, config=config, variant=variant,
                           meshes=False)


@pytest.mark.parametrize("seed", SEEDS)
def test_generated_instance_expanded_kept_whole_or_collapsed(seed, tmp_path):
    gen = _generated(seed)
    graph, fine = _build(gen, tmp_path / "pkg", config=VARIANT)
    _, variant = _build(gen, tmp_path / "pkg", config=VARIANT,
                        variant="whole")
    _, whole = _build(gen, tmp_path / "whole",
                      config=f"no_expand: [{INSTANCE}]\n")
    cad = ei.cad_parts(graph)
    instances = ei.instance_keys(cad, mate_graphs.SUBASSEMBLY_PATH)
    assert instances and not set(instances) & set(fine.parts)
    assert set(instances) <= set(whole.parts)
    out = ([f"kept whole: {x}" for x in ei.differences(
               cad, fine, whole, instances, motion=False)]
           + [f"variant: {x}" for x in ei.differences(
               cad, fine, variant, instances)]
           + ei.stop_differences(graph, cad, fine))
    assert not out, gen.describe() + "\n" + "\n".join(out)
