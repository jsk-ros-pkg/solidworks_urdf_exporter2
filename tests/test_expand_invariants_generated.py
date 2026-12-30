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


# ---------------------------------------------------------------------
# Units nested two and three levels deep (mate_graphs.add_nested_units):
# mates reach a part one or two levels below the child they are filed
# under, and that part stands in the robot otherwise than in its document.

NESTED = list(itertools.product((2, 3), ("fixed", "origin"), (False, True),
                                (False, True), (False, True)))
RENAMED = {"Frame": "Zframe", "Rod": "Arod", "Plate": "Zplate",
           "Link": "Alink"}


def _nested(seed, names=None):
    depth, held, hide, swap, case_mate = NESTED[seed % len(NESTED)]
    rng = np.random.default_rng(1000 + seed)
    gen = mate_graphs.generate(seed, n_parts=2)
    return mate_graphs.add_nested_units(gen, rng, depth=depth, held=held,
                                        hide_horn=hide, swap=swap,
                                        names=names, case_mate=case_mate)


def _link_of(urdf, part):
    stem = "__" + part.replace("-", "_")
    links = {j.child for j in urdf.joints.values()} | {urdf.root}
    found = [ln for ln in links if ln.endswith(stem)]
    assert len(found) == 1, (part, sorted(links))
    return found[0]


def _nested_problems(gen, expect, pkg):
    """What the build of a nested unit gets wrong, as lines."""
    gen.write(str(pkg))
    graph = json.loads((pkg / "graph.json").read_text(encoding="utf-8"))
    urdf = mate_graphs.anchor(gen, ei.build(graph, pkg, meshes=False).urdf)
    poses = urdf.link_poses()
    inst = expect["instance"].replace("-", "_")
    moving = [j for j in urdf.joints.values()
              if j.type in ("revolute", "continuous", "prismatic")
              and j.child.startswith(inst)]
    out = []
    lines = {}
    for j in moving:
        frame = poses[j.parent] @ j.origin
        d = frame[:3, :3] @ np.asarray(j.axis, float)
        lines[j.name] = (frame[:3, 3], d / np.linalg.norm(d), j)
    for hinge, (p, d) in expect["hinges"].items():
        d = np.asarray(d, float) / np.linalg.norm(d)
        on = [n for n, (q, e, _) in lines.items()
              if abs(abs(float(e @ d)) - 1.0) < 1e-6
              and np.linalg.norm(np.cross(np.asarray(q) - p, d)) < 1e-6]
        if len(on) != 1:
            out.append(f"{hinge} hinge: {len(on)} joints through its pin "
                       f"(moving joints: {sorted(lines)})")
            continue
        if hinge == "rod":
            _, e, j = lines[on[0]]
            lo, hi = expect["limit"]
            if float(e @ d) < 0:
                lo, hi = -hi, -lo
            if j.lower is None or not np.allclose((j.lower, j.upper),
                                                  (lo, hi), atol=2e-5):
                out.append(f"rod range {j.lower}..{j.upper}, expected "
                           f"{lo:.6g}..{hi:.6g}")
    if len(moving) != len(expect["hinges"]):
        out.append(f"{len(moving)} moving joints in the unit, expected "
                   f"{len(expect['hinges'])}")
    by_child = {j.child: j for j in urdf.joints.values()}
    for part, n in expect["moving"].items():
        link, count = _link_of(urdf, part), 0
        while link in by_child:
            j = by_child[link]
            count += j in moving
            link = j.parent
        if count != n:
            out.append(f"{part}: {count} hinges above it, expected {n}")
    return out, {round(float(j.lower or 0), 5) for j in moving}


@pytest.mark.parametrize("seed", range(len(NESTED)))
def test_generated_nested_units(seed, tmp_path):
    """Every hinge goes through its pin, the rod's range stops where its
    limit mate does, the same parts move, and other names (another sort
    order) change nothing."""
    gen, expect = _nested(seed)
    out, ranges = _nested_problems(gen, expect, tmp_path / "a")
    gen2, expect2 = _nested(seed, names=RENAMED)
    out2, ranges2 = _nested_problems(gen2, expect2, tmp_path / "b")
    out += [f"renamed: {x}" for x in out2]
    if ranges != ranges2:
        out.append(f"renamed: lower stops {ranges2}, not {ranges}")
    assert not out, gen.describe() + "\n" + "\n".join(out)
