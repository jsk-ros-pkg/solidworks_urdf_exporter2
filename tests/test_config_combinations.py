"""joints.yaml features combined: metamorphic checks of the build.

``tests/configgen.py`` adds features to each checked-in example's own
joints.yaml from a seed -- ``link_names:`` / ``joint_names:`` renames, a
``mimic:``, a ``mirror_limbs:`` limb, a re-oriented root (``up_axis:``,
``root_rpy:``, ``root_xyz:``, ``root_z_offset:``), the same settings in
another order -- and, where the example has ``variants:``, builds a variant
as well.  The checks hold for every combination:

* Renames only rename: the URDF with renames added equals the one without,
  link for link (by ``key=`` stamp) and joint for joint, and the new names
  are the ones asked for (the variant applies renames "to the variant's
  output exactly as to the normal build's", variant.py module docstring).
* Order does not matter: the same settings in another order give the same
  URDF, names included.
* A variant that collapses nothing (a model without CAD sub-assemblies) is
  the normal build.
* Each feature reaches the URDF: the mimic with its master, multiplier and
  offset; every link of a mirrored limb.
* A mirrored limb is the reflection of its source through the base_link
  plane at every joint value (limb_mirror.py module docstring: "driving the
  generated joint and its twin to the SAME q gives a mirror-symmetric
  pose"; anchor' = M @ anchor @ S), with the same mass, limits and type.
* The root frame keys move the whole robot rigidly: every visual,
  collision and inertial is where it was, seen from the new root frame
  (model._finalize_tree composes them onto the base part's frame).
* Every build passes urdfdom's ``check_urdf``, when installed.

A failure prints the example, the seed and the smallest set of added
settings (``configgen.shrink``) that still fails, as joints.yaml.

The first ``CI_SEEDS`` seeds run by default; the rest carry the ``slow``
mark (``pytest -m slow tests/test_config_combinations.py``).
"""

import copy
import json
import shutil
import subprocess

import numpy as np
import pytest

import configgen as G

CI_SEEDS = 3
SLOW_SEEDS = 200
SEEDS = ([pytest.param(s, id=f"seed{s}") for s in range(CI_SEEDS)]
         + [pytest.param(s, id=f"seed{s}", marks=pytest.mark.slow)
            for s in range(CI_SEEDS, CI_SEEDS + SLOW_SEEDS)])
ATOL = 1e-6
CHECK_URDF = shutil.which("check_urdf")
_ROOT_KEYS = ("up_axis", "root_rpy", "root_xyz", "root_z_offset")


@pytest.fixture(scope="module", params=G.EXAMPLES, ids=lambda p: p.name)
def example(request, tmp_path_factory):
    """``(pkg, cfg, baseline, has_subassemblies)`` of one example."""
    ex = request.param
    pkg = tmp_path_factory.mktemp(ex.name) / ex.name
    G.copy_example(ex, pkg)
    cfg = G.load(ex / f"{ex.name}.joints.yaml")
    urdf, _log = G.build(pkg, cfg, name="baseline")
    graph = json.loads((ex / "graph.json").read_text(encoding="utf-8"))
    return pkg, cfg, G.canonical(urdf), bool(graph.get("subassemblies"))


def _variant(cfg, rng):
    """A variant of ``cfg`` to build, or None for the normal build."""
    names = sorted((cfg.get("variants") or {}))
    if names and rng.random() < 0.5:
        return str(rng.choice(names))
    return None


def _build(pkg, cfg, variant=None, name="gen"):
    urdf, _log = G.build(pkg, cfg, variant=variant, name=name)
    return G.canonical(urdf), urdf


def _report(what, ex_name, seed, cfg, problems, variant=None):
    lines = [f"{what}: example {ex_name}, seed {seed}"
             + (f", variant {variant!r}" if variant else ""),
             *problems[:12]]
    if len(problems) > 12:
        lines.append(f"... ({len(problems) - 12} more)")
    lines += ["smallest joints.yaml that still fails:", G.dump(cfg)]
    return "\n".join(lines)


def _shrunk(base_cfg, cfg, problems_of):
    """The smallest additions to ``base_cfg`` for which ``problems_of``
    still reports a problem; returns ``(cfg, problems)``."""
    items = G.atoms(base_cfg, cfg)

    def fails(trial):
        try:
            return bool(problems_of(G.apply_atoms(base_cfg, trial)))
        except Exception:
            return False

    items = G.shrink(items, fails)
    small = G.apply_atoms(base_cfg, items)
    return small, problems_of(small)


def _check(what, example, seed, cfg, problems_of, variant=None):
    pkg, base_cfg, _baseline, _subs = example
    try:
        problems = problems_of(cfg)
    except Exception as e:      # a generated config only names what exists
        problems = [f"build failed: {e!r}"]
    if problems:
        small, small_problems = _shrunk(base_cfg, cfg, problems_of)
        pytest.fail(_report(what, pkg.name, seed, small,
                            small_problems or problems, variant))


# ----------------------------------------------------------------- oracles
def test_renames_only_rename(example, seed):
    pkg, cfg, baseline, _subs = example
    rng = np.random.default_rng(seed)
    gen = G.generate(cfg, baseline, seed,
                     features=[f for f in ("mimic", "mirror", "frame")
                               if rng.random() < 0.5])
    variant = _variant(cfg, rng)

    def problems_of(a_cfg):
        a, _ = _build(pkg, a_cfg, variant, name="a")
        b_cfg = copy.deepcopy(a_cfg)
        links, joints = G.add_rename(b_cfg, a, np.random.default_rng(seed),
                                     f"s{seed}")
        b, _ = _build(pkg, b_cfg, variant, name="b")
        out = G.differences(a, b, atol=ATOL)
        out += [f"link {k!r} is named {b.links[k].name!r}, not {n!r}"
                for k, n in links.items() if b.links[k].name != n]
        out += [f"joint into {k!r} is named {b.joints[k].name!r}, not {n!r}"
                for k, n in joints.items() if b.joints[k].name != n]
        return out

    _check("renames changed more than names", example, seed, gen.cfg,
           problems_of, variant)


def test_order_does_not_matter(example, seed):
    pkg, cfg, baseline, _subs = example
    rng = np.random.default_rng(seed)
    gen = G.generate(cfg, baseline, seed,
                     features=[f for f in ("rename", "mimic", "mirror",
                                           "frame") if rng.random() < 0.5])
    variant = _variant(cfg, rng)

    def problems_of(a_cfg):
        a, _ = _build(pkg, a_cfg, variant, name="a")
        shuffled = G.shuffle(a_cfg, np.random.default_rng(seed))
        b, _ = _build(pkg, shuffled, variant, name="b")
        return G.differences(a, b, atol=ATOL, names=True)

    _check("the same settings in another order built differently", example,
           seed, gen.cfg, problems_of, variant)


def test_variant_collapsing_nothing_is_the_normal_build(example, seed):
    pkg, cfg, baseline, subs = example
    if subs:
        pytest.skip("the model has CAD sub-assemblies for a variant to "
                    "collapse")
    rng = np.random.default_rng(seed)
    gen = G.generate(cfg, baseline, seed,
                     features=[f for f in ("rename", "mimic", "mirror",
                                           "frame") if rng.random() < 0.5])
    mode = str(rng.choice(["auto", "expand", "no_expand"]))

    def problems_of(a_cfg):
        a, _ = _build(pkg, a_cfg, name="a")
        v_cfg = copy.deepcopy(a_cfg)
        v_cfg.setdefault("variants", {})["probe"] = {"default": mode}
        b, _ = _build(pkg, v_cfg, variant="probe", name="b")
        return G.differences(a, b, atol=ATOL, names=True)

    _check(f"a variant (default {mode}) of a model without sub-assemblies "
           "differs from the normal build", example, seed, gen.cfg,
           problems_of)


def _mimic_problems(gen, a):
    follower, master, mult, off = gen.mimic
    got = a.joints[follower].mimic
    want = (master, mult, off)
    if got is None or got[0] != master or not G._close(got[1:], want[1:],
                                                       ATOL):
        return [f"joint into {follower!r} mimics {got}, not {want}"]
    return []


def _subtree(a, root):
    children = {}
    for k, j in a.joints.items():
        children.setdefault(j.parent, []).append(k)
    out, todo = [], [root]
    while todo:
        k = todo.pop()
        out.append(k)
        todo += children.get(k, [])
    return out


def _mirror_problems(gen, a, rng):
    spec = gen.mirror
    signs = {"xz": (1, -1, 1), "yz": (-1, 1, 1), "xy": (1, 1, -1)}[
        spec["plane"]]
    M = np.diag([*signs, 1.0])
    links = _subtree(a, spec["root"])
    pairs = {k: spec["prefix"] + k for k in links}
    out = [f"mirrored link {m!r} (of {k!r}) is missing"
           for k, m in pairs.items() if m not in a.links]
    if out:
        return out
    for k, m in pairs.items():
        src, dst = a.joints[k], a.joints[m]
        if (src.type, src.limit) != (dst.type, dst.limit):
            out.append(f"joint into {m!r}: {dst.type} {dst.limit}, its "
                       f"source {k!r}: {src.type} {src.limit}")
        ia, ib = a.links[k].inertial, a.links[m].inertial
        if (ia is None) != (ib is None) or (
                ia is not None and not G._close(ia[1], ib[1], ATOL)):
            out.append(f"mass of {m!r} {ib and ib[1]} != {k!r} "
                       f"{ia and ia[1]}")
    for trial in range(3):
        q = G.random_q(a, rng) if trial else {}
        q.update({pairs[k]: v for k, v in q.items() if k in pairs})
        place = G.placements(a, q)
        T = G.poses(a, q)
        for k, m in pairs.items():
            for what in ("visuals", "collisions"):
                for i, (s, d) in enumerate(zip(place[k][what],
                                               place[m][what])):
                    want = M @ s @ M
                    if not np.allclose(d, want, atol=ATOL):
                        out.append(f"q={q}: {what}[{i}] of {m!r} is not the "
                                   f"reflection of {k!r}'s")
            if a.links[k].inertial is not None:
                cs = place[k]["inertial"][:3, 3]
                cd = place[m]["inertial"][:3, 3]
                if not np.allclose(cd, M[:3, :3] @ cs, atol=ATOL):
                    out.append(f"COM of {m!r} {cd} is not the reflection "
                               f"of {k!r}'s {cs}")
                Is = G.world_inertia(a, k, T[k])
                Id = G.world_inertia(a, m, T[m])
                if not np.allclose(Id, M[:3, :3] @ Is @ M[:3, :3],
                                   atol=ATOL):
                    out.append(f"inertia of {m!r} is not the reflection "
                               f"of {k!r}'s")
        if out:
            break
    return out


def _frame_problems(gen, a, b, rng, skip=()):
    """``b`` is ``a`` built with ``gen.frame``'s root keys."""
    inv = np.linalg.inv(gen.frame)
    out = []
    for trial in range(3):
        q = G.random_q(a, rng) if trial else {}
        pa, pb = G.placements(a, q), G.placements(b, q)
        for k in pa:
            if k in skip:
                continue
            for what in ("visuals", "collisions"):
                for i, (s, d) in enumerate(zip(pa[k][what], pb[k][what])):
                    if not np.allclose(d, inv @ s, atol=ATOL):
                        out.append(f"q={q}: {what}[{i}] of {k!r} moved "
                                   f"relative to the robot")
            if pa[k]["inertial"] is not None:
                if not np.allclose(pb[k]["inertial"][:3, 3],
                                   (inv @ pa[k]["inertial"])[:3, 3],
                                   atol=ATOL):
                    out.append(f"q={q}: COM of {k!r} moved relative to the "
                               "robot")
        if out:
            break
    return out


def _check_urdf(urdf):
    if CHECK_URDF is None:
        return []
    run = subprocess.run([CHECK_URDF, str(urdf)], capture_output=True,
                         text=True, timeout=60)
    if run.returncode != 0:
        return [f"check_urdf refused it: {(run.stdout + run.stderr)[-800:]}"]
    return []


def test_each_feature_reaches_the_urdf(example, seed):
    pkg, cfg, baseline, _subs = example
    rng = np.random.default_rng(seed)
    gen = G.generate(cfg, baseline, seed,
                     features=[f for f in ("rename", "mimic", "mirror",
                                           "frame") if rng.random() < 0.6])
    if gen.mimic is None and gen.mirror is None and gen.frame is None:
        pytest.skip(f"nothing to check: {gen.describe()}")

    def problems_of(a_cfg):
        out = []
        a, urdf = _build(pkg, a_cfg, name="a")
        out += _check_urdf(urdf)
        if gen.mimic is not None and "mimic" in _row(a_cfg, gen.mimic[0]):
            out += _mimic_problems(gen, a)
        if gen.mirror is not None and a_cfg.get("mirror_limbs"):
            out += _mirror_problems(gen, a, np.random.default_rng(seed))
        if gen.frame is not None and all(k in a_cfg for k in _ROOT_KEYS
                                         if k in gen.cfg):
            plain = {k: v for k, v in a_cfg.items() if k not in _ROOT_KEYS}
            p, _ = _build(pkg, plain, name="plain")
            # a mirrored limb is reflected through the (moved) root frame's
            # plane, so it moves with that frame and is left out here
            mirrored = {k for k in a.links
                        if gen.mirror and k.startswith(gen.mirror["prefix"])}
            out += _frame_problems(gen, p, a, np.random.default_rng(seed),
                                   skip=mirrored)
        return out

    _check(f"a feature did not reach the URDF as asked ({gen.describe()})",
           example, seed, gen.cfg, problems_of)


def _row(cfg, child):
    return next((r for r in cfg.get("joints") or []
                 if isinstance(r, dict) and str(r.get("child")) == child), {})


@pytest.fixture(params=SEEDS)
def seed(request):
    return request.param
