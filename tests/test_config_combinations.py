"""joints.yaml features combined: metamorphic checks of the build.

``tests/configgen.py`` adds features to each checked-in example's own
joints.yaml from a seed -- ``link_names:`` / ``joint_names:`` renames, a
``mimic:``, a ``mirror_limbs:`` limb, a re-oriented root (``up_axis:``,
``root_rpy:``, ``root_xyz:``, ``root_z_offset:``), per-link ``masses:`` /
``densities:`` / ``frame_only:``, the same settings in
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
* A link or joint named by its other name -- a link key by its URDF name
  and back, a mimic master's id by its display name -- builds the same.
* Each feature reaches the URDF: the mimic with its master, multiplier and
  offset; every link of a mirrored limb; each target mass; each frame-only
  link without shape or weight.
* A mirrored limb is the reflection of its source through the base_link
  plane at every joint value (limb_mirror.py module docstring: "driving the
  generated joint and its twin to the SAME q gives a mirror-symmetric
  pose"; anchor' = M @ anchor @ S), with the same mass, limits and type.
* The root frame keys move the whole robot rigidly: every visual,
  collision and inertial is where it was, seen from the new root frame
  (model._finalize_tree composes them onto the base part's frame).
* A ``world_link:`` root keeps every part, and every CAD coordinate
  system's frame-only link, where the CAD puts it, whatever the root frame
  keys say (urdf_writer._world_link_xml docstring).
* Turning a joint around -- ``flip_axis:`` with the row's limits and
  mimic, and the mimics of it, rewritten in the flipped sense, as the
  editor's ``f`` does -- only turns the sign: at ``-q`` every part is where
  it was at ``q`` (model._finalize_tree comment on flip_axis), and the
  limits become ``(-upper, -lower)``.
* Another ``base:`` with the same rows -- a part a row names (some rows
  now point the other way) or a part no row names (it rides the part its
  mates bond it to) -- keeps every part where it was relative to the others -- in the world
  frame, with a ``world_link:`` -- at the same joint motion, and keeps the
  joints' names (#469) and the links' (but for the roots).
* Every build passes urdfdom's ``check_urdf``, when installed.  Without it
  that part of each check is left out and ``test_check_urdf_is_installed``
  skips, saying so -- unless ``SW2ROBOT_REQUIRE_EXTRAS`` lists
  ``check_urdf`` (CI), where it fails.

A failure prints the example, the seed, the smallest set of features that
still fails (``configgen.shrink``; each feature draws from its own random
stream, so dropping one leaves the others as they were) and its joints.yaml.

The first ``CI_SEEDS`` seeds run by default; the rest carry the ``slow``
mark (``pytest -m slow tests/test_config_combinations.py``).
"""

import copy
import dataclasses
import json
import os
import shutil
import subprocess
from types import SimpleNamespace

import configgen as G
import numpy as np
import pytest

# a check over generated inputs: the Linux pytest job runs it; the macOS
# and Windows jobs leave it out to stay within their time limits
pytestmark = pytest.mark.generated

CI_SEEDS = 3
SLOW_SEEDS = 200
SEEDS = ([pytest.param(s, id=f"seed{s}") for s in range(CI_SEEDS)]
         + [pytest.param(s, id=f"seed{s}", marks=pytest.mark.slow)
            for s in range(CI_SEEDS, CI_SEEDS + SLOW_SEEDS)])
ATOL = 1e-6
CHECK_URDF = shutil.which("check_urdf")
_ROOT_KEYS = ("up_axis", "root_rpy", "root_xyz", "root_z_offset")


@pytest.fixture(scope="module",
                params=[*G.EXAMPLES, G.addin_parts_example()],
                ids=lambda p: p.name)
def example(request, tmp_path_factory):
    """One example, copied and built with its own joints.yaml
    (:func:`built_example`); the add-in link of two parts of
    ``configgen.addin_parts_example`` too."""
    return built_example(request.param, tmp_path_factory)


def built_example(ex, tmp_path_factory):
    """The example ``ex``, copied and built with its own joints.yaml.

    Its graph.json gets the named coordinate systems of
    ``configgen.COORDINATE_SYSTEMS`` (for ``world_link:``; the build makes
    each a frame-only link).  ``expanded`` is the link keys of the expanded
    model a variant is built from, None without ``variants:``.
    """
    pkg = tmp_path_factory.mktemp(ex.name) / ex.name
    G.copy_example(ex, pkg)
    frames = G.add_coordinate_systems(pkg)
    cfg = G.load(ex / f"{ex.name}.joints.yaml")
    urdf, _log = G.build(pkg, cfg, name="baseline")
    graph = json.loads((ex / "graph.json").read_text(encoding="utf-8"))
    expanded = None
    if cfg.get("variants"):
        probe = copy.deepcopy(cfg)
        probe["variants"]["probe_expand"] = {"default": "expand"}
        urdf_x, _log = G.build(pkg, probe, variant="probe_expand",
                               name="expanded")
        expanded = set(G.canonical(urdf_x).links)
    variants = {}
    for name in sorted(cfg.get("variants") or {}):
        urdf_v, _log = G.build(pkg, cfg, variant=name, name=f"v_{name}")
        variants[name] = G.canonical(urdf_v)
    return SimpleNamespace(pkg=pkg, cfg=cfg, baseline=G.canonical(urdf),
                           subassemblies=bool(graph.get("subassemblies")),
                           frames=frames, expanded=expanded,
                           variants=variants)


def _variant(cfg, rng):
    """A variant of ``cfg`` to build, or None for the normal build."""
    names = sorted(cfg.get("variants") or {})
    if names and rng.random() < 0.5:
        return str(rng.choice(names))
    return None


def _build(pkg, cfg, variant=None, name="gen"):
    urdf, _log = G.build(pkg, cfg, variant=variant, name=name)
    out = G.canonical(urdf)
    if variant is None:
        # only the normal build writes the sensors sidecar (export.build;
        # a variant hands its sensors to the packages it writes)
        out.sensors = G.read_sensors(pkg, out)
    return out, urdf


def _report(what, ex_name, seed, gen, problems, variant=None):
    lines = [f"{what}: example {ex_name}, seed {seed}"
             + (f", variant {variant!r}" if variant else ""),
             f"smallest failing features: {gen.describe()}",
             *problems[:12]]
    if len(problems) > 12:
        lines.append(f"... ({len(problems) - 12} more)")
    lines += ["joints.yaml:", G.dump(gen.cfg)]
    return "\n".join(lines)


def _problems(problems_of, gen):
    try:
        return problems_of(gen)
    except Exception as e:      # a generated config only names what exists
        return [f"build failed: {e!r}"]


def _check(what, example, seed, features, problems_of, variant=None):
    """Fail with the smallest subset of ``features`` that still fails.

    ``problems_of(gen)`` lists what is wrong with the build of the
    :class:`configgen.Generated` ``gen``.
    """
    def make(fs):
        return G.generate(example.cfg, example.baseline, seed, features=fs,
                          coordinate_systems=sorted(example.frames),
                          allowed_links=example.expanded if variant else None,
                          variant=variant,
                          variant_base=example.variants.get(variant))

    problems = _problems(problems_of, make(features))
    if not problems:
        return
    small = G.shrink(features, lambda fs: bool(_problems(problems_of,
                                                         make(fs))))
    gen = make(small)
    pytest.fail(_report(what, example.pkg.name, seed, gen,
                        _problems(problems_of, gen) or problems, variant))


def _features(seed, pool, p=0.5):
    rng = np.random.default_rng([seed, 99])
    return [f for f in pool if rng.random() < p], rng


# ----------------------------------------------------------------- oracles
def test_renames_only_rename(example, seed):
    pkg, cfg = example.pkg, example.cfg
    features, rng = _features(seed, ("mimic", "mirror", "settings",
                                     "frame", "ports", "sensors", "vlinks"))
    variant = _variant(cfg, rng)

    def problems_of(gen):
        a, _ = _build(pkg, gen.cfg, variant, name="a")
        b_cfg = copy.deepcopy(gen.cfg)
        links, joints = G.add_rename(b_cfg, a, np.random.default_rng(seed),
                                     f"s{seed}")
        b, _ = _build(pkg, b_cfg, variant, name="b")
        out = G.differences(a, b, atol=ATOL)
        out += [f"link {k!r} is named {b.links[k].name!r}, not {n!r}"
                for k, n in links.items() if b.links[k].name != n]
        out += [f"joint into {k!r} is named {b.joints[k].name!r}, not {n!r}"
                for k, n in joints.items() if b.joints[k].name != n]
        return out

    _check("renames changed more than names", example, seed, features,
           problems_of, variant)


def test_order_does_not_matter(example, seed):
    pkg, cfg = example.pkg, example.cfg
    features, rng = _features(seed, ("rename", "mimic", "mirror", "settings", "frame",
                                     "ports", "sensors", "vlinks"))
    variant = _variant(cfg, rng)

    def problems_of(gen):
        a, _ = _build(pkg, gen.cfg, variant, name="a")
        shuffled = G.shuffle(gen.cfg, np.random.default_rng(seed))
        b, _ = _build(pkg, shuffled, variant, name="b")
        return G.differences(a, b, atol=ATOL, names=True)

    _check("the same settings in another order built differently", example,
           seed, features, problems_of, variant)


def test_aliases_resolve_alike(example, seed):
    pkg, cfg = example.pkg, example.cfg
    features, rng = _features(seed, ("mimic", "mirror", "settings", "frame",
                                     "ports", "sensors", "vlinks"))
    features = ["rename", *features]
    variant = _variant(cfg, rng)

    def problems_of(gen):
        a, _ = _build(pkg, gen.cfg, variant, name="a")
        other = G.aliased(gen.cfg, a)
        if other == gen.cfg:
            return []
        b, _ = _build(pkg, other, variant, name="b")
        return G.differences(a, b, atol=ATOL, names=True)

    _check("naming a link or joint by its other name built differently",
           example, seed, features, problems_of, variant)


def test_variant_collapsing_nothing_is_the_normal_build(example, seed):
    pkg, subs = example.pkg, example.subassemblies
    if subs:
        pytest.skip("the model has CAD sub-assemblies for a variant to "
                    "collapse")
    features, rng = _features(seed, ("rename", "mimic", "mirror", "settings", "frame",
                                     "ports"))
    mode = str(rng.choice(["auto", "expand", "no_expand"]))

    def problems_of(gen):
        a, _ = _build(pkg, gen.cfg, name="a")
        v_cfg = copy.deepcopy(gen.cfg)
        v_cfg.setdefault("variants", {})["probe"] = {"default": mode}
        b, _ = _build(pkg, v_cfg, variant="probe", name="b")
        return G.differences(a, b, atol=ATOL, names=True)

    _check(f"a variant (default {mode}) of a model without sub-assemblies "
           "differs from the normal build", example, seed, features,
           problems_of)


def _mimic_problems(gen, a):
    """Each generated mimic -- a chain's second link included, whose master
    is itself a mimic -- names its own master with its own multiplier and
    offset in the URDF."""
    out = []
    for mimic in (gen.mimic, gen.mimic_chain):
        if mimic is None:
            continue
        follower, master, mult, off = mimic
        got = a.joints[follower].mimic
        want = (master, mult, off)
        if got is None or got[0] != master or not G._close(
                got[1:], want[1:], ATOL):
            out.append(f"joint into {follower!r} mimics {got}, not {want}")
    return out


def _mirror_problems(gen, a, rng):
    """``gen.mirror``'s limb in ``a`` against its source limb.

    The joints above the limb stay at 0: the copy hangs off the source's
    own parent, so only the limb's own joints, driven alike on both sides,
    give a mirror pose (limb_mirror.py module docstring).
    """
    spec = gen.mirror["spec"]
    signs = {"xz": (1, -1, 1), "yz": (-1, 1, 1), "xy": (1, 1, -1)}[
        spec["plane"]]
    M = np.diag([*signs, 1.0])
    by_name = {link.name: k for k, link in a.links.items()}
    out = [f"mirrored link {n!r} (of {k!r}) is missing; links: "
           f"{sorted(by_name)}"
           for k, n in gen.mirror["links"].items() if n not in by_name]
    if out:
        return out
    pairs = {k: by_name[n] for k, n in gen.mirror["links"].items()}
    # a per-link setting on either side changes that link on purpose
    cfg = gen.cfg
    set_ = {str(r) for section in ("masses", "densities")
            for r in (cfg.get(section) or {})}
    set_ |= {str(r) for r in cfg.get("frame_only") or []}
    pairs = {k: m for k, m in pairs.items()
             if not {k, m, a.links[k].name, a.links[m].name} & set_}
    for k, m in pairs.items():
        src, dst = a.joints[k], a.joints[m]
        if dst.name != gen.mirror["joints"][k]:
            out.append(f"joint into mirrored link {a.links[m].name!r} is "
                       f"named {dst.name!r}, not "
                       f"{gen.mirror['joints'][k]!r}")
        if (src.type, src.limit) != (dst.type, dst.limit):
            out.append(f"joint into {m!r}: {dst.type} {dst.limit}, its "
                       f"source {k!r}: {src.type} {src.limit}")
        ia, ib = a.links[k].inertial, a.links[m].inertial
        if (ia is None) != (ib is None) or (
                ia is not None and not G._close(ia[1], ib[1], ATOL)):
            out.append(f"mass of {m!r} {ib and ib[1]} != {k!r} "
                       f"{ia and ia[1]}")
    # ... a mimic offset outside the limb would move them, so those go too
    inside = set(pairs) | set(pairs.values())
    a = dataclasses.replace(a, joints={
        k: j if k in inside else dataclasses.replace(j, mimic=None)
        for k, j in a.joints.items()})
    for trial in range(3):
        q = G.random_q(a, rng) if trial else {}
        q = {k: v for k, v in q.items() if k in pairs}
        q.update({pairs[k]: v for k, v in q.items()})
        place = G.placements(a, q)
        T = G.poses(a, q)
        for k, m in pairs.items():
            for what in ("visuals", "collisions"):
                for i, (s, d) in enumerate(zip(place[k][what],
                                               place[m][what])):
                    if not np.allclose(d, M @ s @ M, atol=ATOL):
                        out.append(f"q={q}: {what}[{i}] of {m!r} is not the "
                                   f"reflection of {k!r}'s")
            if a.links[k].inertial is not None:
                cs = place[k]["inertial"][:3, 3]
                cd = place[m]["inertial"][:3, 3]
                if not np.allclose(cd, M[:3, :3] @ cs, atol=ATOL):
                    out.append(f"q={q}: COM of {m!r} {cd} is not the "
                               f"reflection of {k!r}'s {cs}")
                Is = G.world_inertia(a, k, T[k])
                Id = G.world_inertia(a, m, T[m])
                if not np.allclose(Id, M[:3, :3] @ Is @ M[:3, :3],
                                   atol=ATOL):
                    out.append(f"q={q}: inertia of {m!r} is not the "
                               f"reflection of {k!r}'s")
        if out:
            break
    return out


def _settings_problems(gen, a):
    """Each target mass is the link's mass; each frame-only link has no
    visual, collision or inertial (model.apply_link_overrides)."""
    by_name = {link.name: link for link in a.links.values()}
    out = []
    # a mirrored link is a copy of its source, per-link settings included:
    # the copy of a frame-only link is frame-only (and frame-only wins over
    # a target mass on one link, model.apply_link_overrides)
    frame_only = set(gen.frame_only)
    if gen.mirror:
        listed = {str(r) for r in gen.cfg.get("frame_only") or []}
        frame_only |= {n for k, n in gen.mirror["links"].items()
                       if {k, a.links[k].name} & listed}
    for name, m in gen.masses.items():
        if name in frame_only:
            continue
        link = by_name.get(name)
        got = None if link is None or link.inertial is None \
            else link.inertial[1][0]
        if got is None or abs(got - m) > ATOL * max(1.0, m):
            out.append(f"link {name!r} weighs {got}, its target mass is {m}")
    for name in sorted(frame_only):
        link = by_name.get(name)
        if link is None:
            out.append(f"frame-only link {name!r} is missing")
        elif link.visuals or link.collisions or (
                link.inertial is not None and link.inertial[1][0] > 0):
            out.append(f"frame-only link {name!r} keeps "
                       f"{len(link.visuals)} visual(s), "
                       f"{len(link.collisions)} collision(s), inertial "
                       f"{link.inertial}")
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


def _up(cfg):
    from sw2robot.exporter.model import _up_axis_matrix

    return _up_axis_matrix(str(cfg.get("up_axis", "y")).lower())


def _world_problems(gen, a, b, frames, rng, skip=()):
    """``a`` and ``b`` share a ``world_link:``; ``b`` adds root frame keys.

    The world root sits at the CAD assembly origin (turned Z-up with
    ``up_axis: z``), or at the named coordinate system, whatever the base
    link's frame (urdf_writer._world_link_xml: "the part, and with it the
    whole robot, stays where the CAD puts it").  So in the world frame
    every part is where it was, up to that Z-up turn, and each CAD
    coordinate system's frame-only link is at ``inv(world) @ frame``.
    """
    named = isinstance(gen.world, str)
    world_a = frames[gen.world] if named else _up({})
    world_b = frames[gen.world] if named else _up(gen.cfg)
    W = np.linalg.inv(world_b) @ world_a
    out = []
    for trial in range(2):
        q = G.random_q(a, rng) if trial else {}
        pa, pb = G.placements(a, q), G.placements(b, q)
        for k in pa:
            if k in skip:
                continue
            for what in ("visuals", "collisions"):
                for i, (s, d) in enumerate(zip(pa[k][what], pb[k][what])):
                    if not np.allclose(d, W @ s, atol=ATOL):
                        out.append(f"q={q}: {what}[{i}] of {k!r} moved in "
                                   f"the world frame")
        if out:
            break
    for urdf, world in ((a, world_a), (b, world_b)):
        T = G.poses(urdf)
        for name, frame in frames.items():
            key = f"<unstamped>{name}"
            if named and name == gen.world:
                continue          # the root itself (no second link of it)
            if key not in T:
                out.append(f"no link for CAD coordinate system {name!r}")
            elif not np.allclose(T[key], np.linalg.inv(world) @ frame,
                                 atol=ATOL):
                out.append(f"CAD coordinate system {name!r} is not where "
                           f"the CAD puts it in the world frame")
    return out


def test_world_root_keeps_the_robot_in_place(example, seed):
    pkg = example.pkg
    features, _rng = _features(seed, ("rename", "mimic", "mirror",
                                      "settings", "ports"))
    features = [*features, "world", "frame"]

    def problems_of(gen):
        if gen.world is None or gen.frame is None:
            return []
        plain = {k: v for k, v in gen.cfg.items() if k not in _ROOT_KEYS}
        a, urdf_a = _build(pkg, plain, name="a")
        b, urdf_b = _build(pkg, gen.cfg, name="b")
        names = set(gen.mirror["links"].values()) if gen.mirror else ()
        mirrored = {k for k, link in a.links.items() if link.name in names}
        out = _check_urdf(urdf_a) + _check_urdf(urdf_b)
        out += _world_problems(gen, a, b, example.frames,
                               np.random.default_rng(seed), skip=mirrored)
        out += G.frame_differences(a, b, atol=ATOL)
        out += [f"link {k!r} is named {b.links[k].name!r} with root frame "
                f"keys, {a.links[k].name!r} without"
                for k in a.links if k in b.links
                and a.links[k].name != b.links[k].name]
        return out

    _check("a world root did not keep the robot where the CAD has it",
           example, seed, features, problems_of)


def test_flip_turns_only_the_sign(example, seed):
    pkg = example.pkg
    features, rng = _features(seed, ("rename", "mimic", "mirror", "settings",
                                     "frame", "ports"))

    def problems_of(gen):
        a, _ = _build(pkg, gen.cfg, name="a")
        rows = sorted(str(r.get("child")) for r in gen.cfg.get("joints") or []
                      if isinstance(r, dict) and str(r.get("child")) in a.joints
                      and a.joints[str(r.get("child"))].type in G.MOVABLE)
        if not rows:
            return []
        pick = np.random.default_rng([seed, 7])
        child = rows[int(pick.integers(len(rows)))]
        b_cfg = G.flip_row(gen.cfg, a, child)
        b, urdf_b = _build(pkg, b_cfg, name="b")
        flipped = {child}
        if gen.mirror and child in gen.mirror["links"]:
            twin = gen.mirror["links"][child]
            flipped |= {k for k, link in a.links.items() if link.name == twin}
        out = _check_urdf(urdf_b)
        for k in sorted(flipped):
            ja, jb = a.joints[k], b.joints[k]
            if ja.type in ("revolute", "prismatic") and ja.limit is not None:
                want = (-ja.limit[1], -ja.limit[0])
                if jb.limit is None or not G._close(jb.limit[:2], want, ATOL):
                    out.append(f"flipped joint into {k!r} has limits "
                               f"{jb.limit and jb.limit[:2]}, not {want}")
        out += [f"link {k!r} is named {b.links[k].name!r} after the flip, "
                f"{a.links[k].name!r} before"
                for k in a.links if a.links[k].name != b.links[k].name]
        for trial in range(3):
            q = G.random_q(a, pick) if trial else {}
            qb = {k: (-v if k in flipped else v) for k, v in q.items()}
            pa, pb = G.placements(a, q), G.placements(b, qb)
            for k in pa:
                for what in ("visuals", "collisions"):
                    for i, (s, d) in enumerate(zip(pa[k][what],
                                                   pb[k][what])):
                        if not np.allclose(d, s, atol=ATOL):
                            out.append(f"q={q}: flipping {child!r} moved "
                                       f"{what}[{i}] of {k!r} at -q")
            out += [f"q={q}: flipping {child!r}: {p}"
                    for p in G.frame_differences(a, b, q, qb, atol=ATOL)]
            if out:
                break
        return out

    _check("flip_axis with its limits and mimic rewritten moved more than "
           "the joint's sign", example, seed, features, problems_of)


def _pair(urdf, k):
    return frozenset((urdf.joints[k].parent, k))


def _reroot_values(a, b, q):
    """``q`` of ``a`` as values of ``b``'s joints, joint by joint (a joint
    is the pair of links it connects).  A joint whose row the build read the
    other way round keeps its axis, so it reaches the same pose at ``-q``,
    with its range and mimic converted for that -- what the editor's
    make-root writes into the file (JointsDoc.reverse_row)."""
    by_pair = {_pair(b, k): k for k in b.joints}
    out = {}
    for k, v in q.items():
        kb = by_pair.get(_pair(a, k))
        if kb is not None:
            out[kb] = v if kb == k else -v
    return out


def test_another_base_keeps_the_robot(example, seed):
    pkg = example.pkg
    features, rng = _features(seed, ("rename", "mimic", "settings", "world",
                                     "ports"))

    def problems_of(gen):
        a, urdf_a = _build(pkg, gen.cfg, name="a")
        # a part a row names, or one no row names (it rides the part its
        # mates bond it to, _unlisted_riders: as the base it carries the
        # robot just the same)
        pick = np.random.default_rng([seed, 11])
        new_base, _unlisted = G.pick_base(gen.cfg, a, pick)
        b_cfg = copy.deepcopy(gen.cfg)
        b_cfg["base"] = new_base
        b, urdf_b = _build(pkg, b_cfg, name="b")
        out = _check_urdf(urdf_b)
        # a link frame moves with the tree (a root's is the base anchor, a
        # child's sits on its joint), so parts are seen from a mesh
        ref = next(k for k in a.links if not k.startswith("<")
                   and a.links[k].visuals and b.links[k].visuals)
        # every movable joint joins the same two links (rigidly joined
        # parts may hang in another order: that moves nothing)
        moving_b = {_pair(b, k): j.type for k, j in b.joints.items()
                    if j.type in G.MOVABLE}
        out += [f"base {new_base!r}: the {j.type} joint {j.name!r} between "
                f"{sorted(_pair(a, k))} is "
                f"{moving_b.get(_pair(a, k), 'gone (fixed or regrouped)')}"
                for k, j in a.joints.items() if j.type in G.MOVABLE
                and moving_b.get(_pair(a, k)) != j.type]
        if out:
            return out
        pairs_b = {_pair(b, k) for k in b.joints}
        # the joints keep their names (#469); the links theirs, but for the
        # two roots (root_link_name names whichever link is the root)
        roots = {a.root, b.root, gen.cfg.get("base"), new_base}
        out += [f"link {k!r} is named {b.links[k].name!r} on base "
                f"{new_base!r}, {a.links[k].name!r} before"
                for k in a.links if k in b.links and k not in roots
                and a.links[k].name != b.links[k].name]
        by_pair = {_pair(b, k): b.joints[k] for k in b.joints}
        out += [f"joint {j.name!r} is named {by_pair[_pair(a, k)].name!r} "
                f"on base {new_base!r}"
                for k, j in a.joints.items() if _pair(a, k) in pairs_b
                and by_pair[_pair(a, k)].name != j.name]
        authored = {k for k in a.links
                    if k in (gen.cfg.get("collision") or {})
                    or a.links[k].name in (gen.cfg.get("collision") or {})}
        for trial in range(3):
            q = G.random_q(a, pick) if trial else {}
            qb = _reroot_values(a, b, q)
            pa, pb = G.placements(a, q), G.placements(b, qb)
            at_zero = not any(G.joint_values(a, q).values())
            if gen.world is None or not at_zero:  # as seen from one part
                ra = np.linalg.inv(pa[ref]["visuals"][0])
                rb = np.linalg.inv(pb[ref]["visuals"][0])
            else:   # with every joint at zero (no mimic offset moving one)
                ra = rb = np.eye(4)     # the world root holds every part where
                #                         the CAD does, whichever is the base
            for k in pa:
                # `collision:` primitives are written in the link frame, as
                # ports are (collision.Primitive): they keep their numbers
                kinds = (("visuals",) if k in authored
                         else ("visuals", "collisions"))
                for what in kinds:
                    for i, (s, d) in enumerate(zip(pa[k][what],
                                                   pb[k][what])):
                        if not np.allclose(rb @ d, ra @ s, atol=ATOL):
                            out.append(f"q={q}: on base {new_base!r}, "
                                       f"{what}[{i}] of {k!r} moved")
            if out:
                break
        # a top-assembly CAD coordinate system hangs from the root,
        # whichever part that is (see the decisions in PROGRESS); a port
        # from the link its entry names, at xyz/rpy in that link's frame --
        # which sits on the joint for a child and on the part for the root,
        # so the port keeps its numbers, not its place on the part
        out += [f"on base {new_base!r}: {p}" for p in _port_problems(gen, b)]
        return out

    _check("another base: moved parts or renamed joints", example, seed,
           features, problems_of)


def _port_problems(gen, a):
    """Each port is an empty link of its name on a fixed joint from its
    parent link, at ``xyz`` / ``rpy`` in that link's frame (jointcfg module
    docstring, "Declare output ports")."""
    frames = G.frame_links(a)
    out = []
    for name, parent, T in gen.ports:
        k = frames.get(name)
        if k is None:
            out.append(f"no empty link {name!r} for the port on {parent!r}")
            continue
        j = a.joints[k]
        if j.parent != parent:
            out.append(f"port {name!r} hangs from {j.parent!r}, not "
                       f"{parent!r}")
        elif not np.allclose(G.origin_matrix(j.origin[:3], j.origin[3:]), T,
                             atol=ATOL):
            out.append(f"port {name!r} is at {j.origin}, not where its "
                       f"xyz/rpy put it in {parent!r}")
    return out


def _sensor_problems(gen, a):
    """Each sensor is written to the sidecar on the URDF name of the link
    asked for, whatever name it was asked by and however that link is
    renamed, its pose kept; an IMU turned by its pose instead sits on a
    frame-only link ``<name>_frame`` hanging from that link at the pose
    (ros_export.place_sensor_frames docstring)."""
    out = []
    frames = G.frame_links(a)
    for name, key, kind, pose in gen.sensors:
        got = a.sensors.get(name)
        if got is None:
            out.append(f"sensor {name!r} is not in the sidecar")
            continue
        turned = kind == "imu" and pose is not None and any(pose[3:])
        if not turned:
            if got[0] != key:
                out.append(f"sensor {name!r} is on {got[0]!r}, not {key!r}")
            elif not G._close(got[4], tuple(pose) if pose else None, ATOL):
                out.append(f"sensor {name!r} pose {got[4]} is not {pose}")
            continue
        frame = f"{name}{G.SENSOR_FRAME_SUFFIX}"
        k = frames.get(frame)
        if k is None or got[0] != k:
            out.append(f"turned IMU {name!r} is on {got[0]!r}, not on a "
                       f"frame link {frame!r}")
        elif a.joints[k].parent != key:
            out.append(f"frame link {frame!r} hangs from "
                       f"{a.joints[k].parent!r}, not {key!r}")
        elif not np.allclose(G.origin_matrix(*_split(a.joints[k].origin)),
                             G.origin_matrix(pose[:3], pose[3:]), atol=ATOL):
            out.append(f"frame link {frame!r} is at {a.joints[k].origin}, "
                       f"not at the pose {pose}")
        elif got[4] is not None:
            out.append(f"turned IMU {name!r} keeps a pose {got[4]} on its "
                       "frame link")
    return out


def _split(origin):
    return origin[:3], origin[3:]


def test_variant_keeps_frames_on_their_parts(example, seed):
    """A variant lumps parts into fewer links; each port and CAD coordinate
    system link stays where it was on its part (variant.variant_model
    re-expresses a port in its group's frame)."""
    pkg, cfg = example.pkg, example.cfg
    if not cfg.get("variants"):
        pytest.skip("the example has no variants")
    features, rng = _features(seed, ("rename", "mimic", "mirror", "settings"))
    features = [*features, "ports"]
    variant = str(rng.choice(sorted(cfg["variants"])))

    def problems_of(gen):
        a, _ = _build(pkg, gen.cfg, name="a")
        b, urdf_b = _build(pkg, gen.cfg, variant, name="b")
        return _check_urdf(urdf_b) + G.frame_differences(a, b, atol=ATOL)

    _check(f"variant {variant!r} moved a port or CAD frame off its part",
           example, seed, features, problems_of, variant)


_ROOT_PROBE = "probe_root"


def _refer_to_root(cfg, old, new):
    """``cfg`` with each per-link reference written ``old`` written ``new``
    (the places :func:`configgen.aliased` rewrites)."""
    out = copy.deepcopy(cfg)

    def swap(v):
        return new if str(v) == old else v

    for section in ("masses", "densities"):
        if isinstance(out.get(section), dict):
            out[section] = {swap(k): v for k, v in out[section].items()}
    if isinstance(out.get("frame_only"), list):
        out["frame_only"] = [swap(k) for k in out["frame_only"]]
    for spec in out.get("mirror_limbs") or []:
        if isinstance(spec, dict) and spec.get("root") is not None:
            spec["root"] = swap(spec["root"])
    for port in out.get("ports") or []:
        if isinstance(port, dict) and port.get("parent") is not None:
            port["parent"] = swap(port["parent"])
    for sensor in out.get("gazebo_sensors") or []:
        if isinstance(sensor, dict) and sensor.get("link") is not None:
            sensor["link"] = swap(sensor["link"])
    return out


def test_root_name_only_names_the_root(example, seed):
    """``root_link_name:`` names the base part's link and nothing else
    (jointcfg module docstring "Module interface"; urdf_writer.render_urdf:
    "The root link keeps using root_link_name"), under ``world_link:``
    too, where the base is no longer the URDF's root.  The name it gives is
    one more name the base answers to (model._config_link_index), so
    references to the base written by that name build the same robot; an
    empty value keeps the part's own name."""
    pkg = example.pkg
    features, rng = _features(seed, ("rename", "mimic", "mirror", "settings",
                                     "world", "frame", "ports", "sensors"))
    choice = str(rng.choice(["", f"s{seed}_root"]))

    def problems_of(gen):
        # find the base: the link that carries the config's root name
        # (its key when that is empty)
        old = gen.cfg.get("root_link_name", "base_link")
        a, _ = _build(pkg, gen.cfg, name="a")
        keys = [k for k, link in a.links.items() if link.name == old]
        if old and len(keys) != 1:
            return [f"no single link is named {old!r} after "
                    f"root_link_name: {old}: {keys}"]
        if not old:
            probe = dict(gen.cfg, root_link_name=_ROOT_PROBE)
            p, _ = _build(pkg, probe, name="p")
            keys = [k for k, link in p.links.items()
                    if link.name == _ROOT_PROBE]
        root = keys[0]
        # the same robot with every reference to the base by its key
        a_cfg = _refer_to_root(gen.cfg, old or root, root)
        a, _ = _build(pkg, a_cfg, name="a")
        b_cfg = dict(a_cfg, root_link_name=choice)
        b_cfg = _refer_to_root(b_cfg, root, choice or root)
        b, urdf_b = _build(pkg, b_cfg, name="b")
        out = _check_urdf(urdf_b) + G.differences(a, b, atol=ATOL)
        want = choice or root
        if root in b.links and b.links[root].name != want:
            out.append(f"the base {root!r} is named {b.links[root].name!r}, "
                       f"not {want!r}")
        renamed = {k for k in set(a.links) & set(b.links) if k != root
                   and a.links[k].name != b.links[k].name}
        out += [f"link {k!r} was renamed {a.links[k].name!r} -> "
                f"{b.links[k].name!r}" for k in sorted(renamed)]
        out += [f"joint into {k!r} was renamed {a.joints[k].name!r} -> "
                f"{b.joints[k].name!r}"
                for k in sorted(set(a.joints) & set(b.joints))
                # world_link's joint is named after the base
                # (export.build: "<world>_to_<base>")
                if k != root and a.joints[k].name != b.joints[k].name]
        return out

    _check(f"root_link_name {choice!r} changed more than the base's name",
           example, seed, features, problems_of)


def _vlink_problems(gen, b):
    """Each variant ``links:`` joint override is what the boundary joint
    into that link carries (variant.py module docstring: "the boundary
    joint into this link ... limits / effort / velocity override")."""
    out = []
    fields = ("lower", "upper", "effort", "velocity")
    for k, joint in gen.vlinks.items():
        if k not in b.joints:
            out.append(f"variant link {k!r} is not in the variant's URDF")
            continue
        j = b.joints[k]
        want = joint.get("type")
        if want is not None and j.type != want:
            out.append(f"joint {j.name!r} into {k!r} is {j.type}, "
                       f"not {want} as asked")
        if j.type not in G.MOVABLE:
            out.append(f"joint {j.name!r} into {k!r} is {j.type}, "
                       "no longer movable")
            continue
        limit = dict(zip(fields, j.limit or (None,) * 4))
        for name in fields:
            if name in joint and (limit[name] is None
                                  or abs(limit[name] - joint[name]) > ATOL):
                out.append(f"joint {j.name!r} into {k!r} has {name} "
                           f"{limit[name]}, not {joint[name]} as asked")
    return out


def test_variant_link_overrides_reach_the_urdf(example, seed):
    """A variant's ``links:`` override of a boundary joint reaches that
    joint, whatever else the config sets (renames are applied after the
    variant is built, variant.py module docstring "Names:")."""
    pkg, cfg = example.pkg, example.cfg
    if not cfg.get("variants"):
        pytest.skip("the example has no variants")
    features, rng = _features(seed, ("rename", "mimic", "settings", "ports",
                                     "shuffle"))
    features = [*features, "vlinks"]
    variant = str(rng.choice(sorted(cfg["variants"])))

    def problems_of(gen):
        b, urdf_b = _build(pkg, gen.cfg, variant, name="b")
        return _check_urdf(urdf_b) + _vlink_problems(gen, b)

    _check(f"variant {variant!r} did not apply a link's joint override",
           example, seed, features, problems_of, variant)


def _check_urdf(urdf):
    if CHECK_URDF is None:
        return []
    run = subprocess.run([CHECK_URDF, str(urdf)], capture_output=True,
                         text=True, timeout=60)
    if run.returncode != 0:
        return [f"check_urdf refused it: {(run.stdout + run.stderr)[-800:]}"]
    return []


def test_each_feature_reaches_the_urdf(example, seed):
    pkg = example.pkg
    features, _rng = _features(seed, ("rename", "mimic", "mirror", "settings",
                                      "frame", "ports", "sensors"), p=0.6)
    if not set(features) & {"mimic", "mirror", "settings", "frame", "ports",
                            "sensors"}:
        pytest.skip(f"nothing to check with features {features}")

    def problems_of(gen):
        out = []
        a, urdf = _build(pkg, gen.cfg, name="a")
        out += _check_urdf(urdf)
        if gen.mimic is not None:
            out += _mimic_problems(gen, a)
        if gen.mirror is not None:
            out += _mirror_problems(gen, a, np.random.default_rng(seed))
        out += _settings_problems(gen, a)
        out += _port_problems(gen, a)
        out += _sensor_problems(gen, a)
        if gen.frame is not None:
            plain = {k: v for k, v in gen.cfg.items() if k not in _ROOT_KEYS}
            p, _ = _build(pkg, plain, name="plain")
            # a mirrored limb is reflected through the (moved) root frame's
            # plane, so it moves with that frame and is left out here
            names = set(gen.mirror["links"].values()) if gen.mirror else ()
            mirrored = {k for k, link in a.links.items() if link.name in names}
            out += _frame_problems(gen, p, a, np.random.default_rng(seed),
                                   skip=mirrored)
        return out

    _check("a feature did not reach the URDF as asked", example, seed,
           features, problems_of)


@pytest.fixture(params=SEEDS)
def seed(request):
    return request.param


def test_check_urdf_is_installed():
    """The checks above run urdfdom's ``check_urdf`` on every build when it
    is on PATH; this says when it is not, so the gap is visible."""
    required = os.environ.get("SW2ROBOT_REQUIRE_EXTRAS", "").split(",")
    if CHECK_URDF is not None:
        return
    if "check_urdf" in required:
        pytest.fail("check_urdf (urdfdom) is not on PATH, and "
                    "SW2ROBOT_REQUIRE_EXTRAS requires it")
    pytest.skip("check_urdf (urdfdom) is not on PATH: the config checks "
                "ran without it (apt install liburdfdom-tools)")
