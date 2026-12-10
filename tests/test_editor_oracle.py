"""The editor's answer is the truth: an edit it reports as applied is in the
URDF a fresh build of the saved joints.yaml gives, and an edit it cannot
save changes nothing.

``tests/test_config_invariants.py`` runs edit sequences on the joints that
have a joints.yaml row.  The editor shows more than that: joints a
``mirror_limbs:`` entry generates, joints of parts no row lists.  Here the
targets are every joint and link the served URDF has, drawn by where they
come from (a row, generated, neither) so that each kind is picked, and each
reply is judged by one rule:

(a) the target is in the reply's ``applied`` (or the reply is a plain
    success): after a reload the served URDF and the URDF a build of the
    saved joints.yaml gives both carry the value; or
(b) the reply is an HTTP error with a message, or lists the target as
    ``missed``: joints.yaml and the served URDF are unchanged byte for byte.

After every edit the served URDF also equals the rebuilt one.

Each example is first given generated joints through the editor
(``/api/set_mirror_limb`` on the first limb it accepts).  A failure names
the example, the seed, the edits so far, and the shortest edit list
(a single edit on the starting package, when that alone fails) that
reproduces it.
"""

import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from test_config_invariants import (
    EXAMPLES,
    MOVABLE,
    _build,
    _copy_example,
    _get,
    _model,
    _open,
    _post,
    _serve,
    _served,
    _urdf_path,
)

MIRROR_PREFIX = "gen_"
SEEDS = (0, 1, 2, 3)
N_EDITS = 8
TOL = 1e-5


# ------------------------------------------------------------------ package
def _mirror_one_limb(pkg):
    """Generate a limb in ``pkg`` through the editor; return its root or
    None when the example accepts none.

    Candidates are the children of movable joints, nearest the root first;
    the first one the editor accepts (HTTP 200) is kept.

    Parameters
    ----------
    pkg : pathlib.Path

    Returns
    -------
    str or None
        The URDF name of the mirrored limb's root link.
    """
    model = _served(pkg)
    depth = {model.root: 0}
    order = [model.root]
    while order:
        key = order.pop(0)
        for j in model.joints.values():
            if j.parent == key and j.child not in depth:
                depth[j.child] = depth[key] + 1
                order.append(j.child)
    cands = sorted((j for j in model.movable()),
                   key=lambda j: (depth.get(j.child, 99), j.name))
    with _serve(pkg) as base:
        for j in cands:
            code, _reply = _post(base, "/api/set_mirror_limb", {
                "link": model.names[j.child], "on": True, "plane": "xz",
                "prefix": MIRROR_PREFIX})
            if code == 200:
                return model.names[j.child]
    return None


@pytest.fixture(scope="module", params=EXAMPLES, ids=lambda p: p.name)
def mirrored(request, tmp_path_factory):
    """The example built, then given a mirrored limb through the editor:
    ``(package, mirrored root or None)``."""
    ex = request.param
    pkg = tmp_path_factory.mktemp(ex.name) / ex.name
    _copy_example(ex, pkg)
    _build(pkg)
    return pkg, _mirror_one_limb(pkg)


@pytest.fixture
def start(mirrored, tmp_path):
    """A private copy of the mirrored example."""
    pkg = tmp_path / "pkg" / mirrored[0].name
    shutil.copytree(mirrored[0], pkg)
    return pkg


def _yml(pkg):
    return pkg / f"{pkg.name}.joints.yaml"


def _rebuilt(pkg, where):
    """The URDF a fresh build of ``pkg``'s joints.yaml gives, built in
    ``where`` (replaced)."""
    if where.exists():
        shutil.rmtree(where)
    shutil.copytree(pkg, where)
    log = _build(where)
    return where, log


# --------------------------------------------------------------- the joints
def _elements(urdf):
    """Every joint's optional elements, by the joint's identity.

    Parameters
    ----------
    urdf : pathlib.Path

    Returns
    -------
    dict
        ``{ident: {tag: {attr: str}}}`` for ``limit``, ``dynamics``,
        ``safety_controller``, ``calibration`` and ``mimic``; an absent
        element is absent.
    """
    model = _model(urdf)
    key_of = {name: key for key, name in model.names.items()}
    out = {}
    for j in ET.parse(urdf).getroot().findall("joint"):
        ident = frozenset((key_of[j.find("parent").get("link")],
                           key_of[j.find("child").get("link")]))
        out[ident] = {tag: dict(j.find(tag).attrib)
                      for tag in ("limit", "dynamics", "safety_controller",
                                  "calibration", "mimic")
                      if j.find(tag) is not None}
    return out


def _same_elements(a, b):
    """Two :func:`_elements` dicts, numbers compared to ``TOL``; returns the
    first difference or None."""
    if set(a) != set(b):
        return ("joints", sorted(map(sorted, set(a) ^ set(b))))
    for ident in a:
        ea, eb = a[ident], b[ident]
        if set(ea) != set(eb):
            return (sorted(ident), "elements", sorted(ea), sorted(eb))
        for tag in ea:
            if set(ea[tag]) != set(eb[tag]):
                return (sorted(ident), tag, ea[tag], eb[tag])
            for attr, va in ea[tag].items():
                vb = eb[tag][attr]
                try:
                    same = abs(float(va) - float(vb)) <= TOL
                except ValueError:
                    same = va == vb
                if not same:
                    return (sorted(ident), tag, attr, va, vb)
    return None


# ------------------------------------------------------------------ targets
def _row_children(pkg):
    """The link keys a joints.yaml row names as child."""
    from sw2robot.exporter.jointsdoc import JointsDoc

    doc = JointsDoc.parse(_yml(pkg).read_text(encoding="utf-8"))
    return {str(r.child) for r in doc.rows()}


def _origin_of(pkg, model):
    """Where each joint comes from: ``row`` (a joints.yaml row names its
    child), ``generated`` (its child is a generated link) or ``other``.

    Returns
    -------
    dict
        ``{ident: str}``.
    """
    rows = _row_children(pkg)
    out = {}
    for ident, j in model.joints.items():
        if j.child in rows:
            out[ident] = "row"
        elif model.names[j.child].startswith(MIRROR_PREFIX) \
                or j.child.startswith(MIRROR_PREFIX):
            out[ident] = "generated"
        else:
            out[ident] = "other"
    return out


def _pick_joint(ctx, model, need=lambda j: True):
    """A joint satisfying ``need``: first a kind (row, generated, other)
    among those that have one, then a joint of that kind."""
    origin = _origin_of(ctx.pkg, model)
    kinds = {}
    for ident, j in sorted(model.joints.items(), key=lambda kv: kv[1].name):
        if need(j):
            kinds.setdefault(origin[ident], []).append(j)
    if not kinds:
        return None, None
    kind = ctx.pick(sorted(kinds))
    return ctx.pick(kinds[kind]), kind


# ------------------------------------------------------------------- edits
@dataclass
class Ctx:
    """One editor session over a package."""

    base: str
    pkg: Path
    work: Path
    rng: np.random.Generator
    seed: int
    step: int = 0

    def pick(self, items):
        items = list(items)
        return items[int(self.rng.integers(len(items)))] if items else None


@dataclass
class Plan:
    """One edit: the request, the target, and what an applied edit must
    leave in a URDF (``check(elements, model)``, the target's identity
    given as ``ident``)."""

    label: str
    path: str
    body: dict
    target: str                       # the name the reply lists
    ident: frozenset = None
    check: object = None
    kind: str = ""
    extra: dict = field(default_factory=dict)


def _num(x):
    return None if x is None else float(x)


def _plan_limits(ctx, model):
    j, kind = _pick_joint(ctx, model, lambda j: j.type in ("revolute",
                                                           "prismatic"))
    if j is None:
        return None
    lo = round(float(ctx.rng.uniform(-1.5, -0.1)), 4)
    hi = round(float(ctx.rng.uniform(0.1, 1.5)), 4)
    child = model.names[j.child]

    def check(el, _m):
        lim = el[j.ident].get("limit", {})
        assert (_num(lim.get("lower")), _num(lim.get("upper"))) == \
            pytest.approx((lo, hi)), ("limits", j.name, lim)
    return Plan(f"limits {j.name} [{kind}] {lo} {hi}", "/api/set_limits",
                {"limits": [{"child": child, "lower": lo, "upper": hi}]},
                child, j.ident, check, kind)


def _plan_physics(ctx, model):
    j, kind = _pick_joint(ctx, model, lambda j: j.type in MOVABLE)
    if j is None:
        return None
    effort = round(float(ctx.rng.uniform(1, 9)), 3)
    velocity = round(float(ctx.rng.uniform(0.5, 5)), 3)
    damping = round(float(ctx.rng.uniform(0.01, 0.5)), 3)
    child = model.names[j.child]

    def check(el, _m):
        e = el[j.ident]
        got = (_num(e.get("limit", {}).get("effort")),
               _num(e.get("limit", {}).get("velocity")),
               _num(e.get("dynamics", {}).get("damping")))
        assert got == pytest.approx((effort, velocity, damping)), \
            ("physics", j.name, e)
    return Plan(f"physics {j.name} [{kind}]", "/api/set_physics",
                {"physics": [{"child": child, "effort": effort,
                              "velocity": velocity, "damping": damping}]},
                child, j.ident, check, kind)


def _plan_flip(ctx, model):
    j, kind = _pick_joint(ctx, model, lambda j: j.type in MOVABLE)
    if j is None:
        return None
    axis = j.axis.copy()

    def check(_el, m):
        np.testing.assert_allclose(m.joints[j.ident].axis, -axis, atol=1e-6)
    return Plan(f"flip {j.name} [{kind}]", "/api/set_axis",
                {"joints": [j.name]}, j.name, j.ident, check, kind)


def _plan_type(ctx, model):
    masters = {j.mimic[0] for j in model.joints.values() if j.mimic}
    j, kind = _pick_joint(ctx, model, lambda j: j.type in ("revolute",
                                                           "continuous")
                          and j.mimic is None and j.name not in masters)
    if j is None:
        return None
    new = "continuous" if j.type == "revolute" else "revolute"

    def check(_el, m):
        assert m.joints[j.ident].type == new, ("type", j.name)
    return Plan(f"type {j.name} [{kind}] {new}", "/api/set_types",
                {"changes": [{"child": model.names[j.child], "type": new,
                              "name": j.name}]},
                j.name, j.ident, check, kind)


def _plan_mimic(ctx, model):
    masters = {j.mimic[0] for j in model.joints.values() if j.mimic}

    def free(j):
        return j.type in MOVABLE and j.mimic is None \
            and j.name not in masters

    follower, kind = _pick_joint(ctx, model, free)
    if follower is None:
        return None
    master = ctx.pick(sorted((j for j in model.joints.values()
                              if free(j) and j is not follower
                              and j.type == follower.type),
                             key=lambda j: j.name))
    if master is None:
        return None
    mult = round(float(ctx.rng.uniform(0.2, 1.5)), 3)
    off = round(float(ctx.rng.uniform(-0.2, 0.2)), 3)
    child = model.names[follower.child]

    def check(_el, m):
        got = m.joints[follower.ident].mimic
        assert got is not None, ("mimic", follower.name)
        assert got[0] == m.joints[master.ident].name
        assert got[1:] == pytest.approx((mult, off))
    return Plan(f"mimic {follower.name} [{kind}] <- {master.name}",
                "/api/set_mimic",
                {"changes": [{"child": child, "master": master.name,
                              "multiplier": mult, "offset": off}]},
                child, follower.ident, check, kind)


def _plan_rename_joint(ctx, model):
    j, kind = _pick_joint(ctx, model)
    new = f"joint_{ctx.seed}_{ctx.step}"

    def check(_el, m):
        assert m.joints[j.ident].name == new, ("rename joint", j.name)
    return Plan(f"rename joint {j.name} [{kind}]", "/api/rename",
                {"kind": "joint", "old": j.name, "new": new},
                j.name, j.ident, check, kind)


def _plan_rename_link(ctx, model):
    j, kind = _pick_joint(ctx, model)
    key = j.child
    new = f"link_{ctx.seed}_{ctx.step}"

    def check(_el, m):
        assert m.names[key] == new, ("rename link", key)
    return Plan(f"rename link {model.names[key]} [{kind}]", "/api/rename",
                {"kind": "link", "old": model.names[key], "new": new},
                model.names[key], j.ident, check, kind)


def _plan_mass(ctx, model):
    j, kind = _pick_joint(ctx, model,
                          lambda j: model.inertials[j.child] is not None)
    if j is None:
        return None
    key = j.child
    mass = round(float(ctx.rng.uniform(0.05, 2.0)), 4)

    def check(_el, m):
        assert m.inertials[key][0] == pytest.approx(mass, rel=1e-6), \
            ("mass", key)
    return Plan(f"mass {model.names[key]} [{kind}] {mass}",
                "/api/set_masses", {"link": model.names[key], "mass": mass},
                model.names[key], j.ident, check, kind)


PLANS = (_plan_limits, _plan_physics, _plan_flip, _plan_type, _plan_mimic,
         _plan_rename_joint, _plan_rename_link, _plan_mass)


# ------------------------------------------------------------------- oracle
def _applied(plan, code, reply):
    """Whether the reply says ``plan`` was applied: ``True``, ``False`` (a
    refusal or a miss), with the reason."""
    if code != 200:
        assert isinstance(reply, dict) and reply.get("error"), \
            (plan.label, code, "an HTTP error without a message", reply)
        return False
    if "applied" in reply or "missed" in reply:
        names = [x if isinstance(x, str) else x.get("child") or x.get("name")
                 for x in reply.get("applied") or []]
        return plan.target in names
    return True


def _run(ctx, plan):
    """Send ``plan`` and judge the reply; raise AssertionError on a
    violation."""
    pkg = ctx.pkg
    yml_before = _yml(pkg).read_bytes()
    urdf_before = _urdf_path(pkg).read_bytes()
    code, reply = _post(ctx.base, plan.path, plan.body)
    applied = _applied(plan, code, reply)
    _open(ctx.base, pkg)
    if not applied:
        # (b) nothing saved, nothing shown
        assert _yml(pkg).read_bytes() == yml_before, \
            (plan.label, "refused or missed, but joints.yaml changed", reply)
        assert _urdf_path(pkg).read_bytes() == urdf_before, \
            (plan.label, "refused or missed, but the served URDF changed",
             reply)
        return "refused"
    # (a) the value is in the served URDF and in a fresh build's
    served = _urdf_path(pkg)
    shadow, _log = _rebuilt(pkg, ctx.work / "shadow" / pkg.name)
    rebuilt = _urdf_path(shadow)
    for what, urdf in (("served", served), ("rebuilt", rebuilt)):
        try:
            plan.check(_elements(urdf), _model(urdf))
        except (AssertionError, KeyError) as e:
            raise AssertionError(
                f"{plan.label}: answered applied ({reply}) but the {what} "
                f"URDF does not have it: {e!r}") from e
    diff = _same_elements(_elements(served), _elements(rebuilt))
    assert diff is None, (plan.label, "served != rebuilt", diff)
    ms, mr = _model(served), _model(rebuilt)
    assert ms.names == mr.names, (plan.label, "link names differ")
    for ident, a in ms.joints.items():
        b = mr.joints[ident]
        assert (a.name, a.type) == (b.name, b.type), (plan.label, a, b)
        np.testing.assert_allclose(a.axis, b.axis, atol=1e-6,
                                   err_msg=f"{plan.label}: axis {a.name}")
    return "applied"


def _session(pkg, work, seed, plans=None):
    """Run a seeded edit sequence (or the given ``plans``) on ``pkg``.

    Returns
    -------
    list of tuple
        ``[(label, outcome)]``.

    Raises
    ------
    AssertionError
        With the edits so far.
    """
    done = []
    with _serve(pkg) as base:
        ctx = Ctx(base, pkg, work, np.random.default_rng(seed), seed)
        steps = range(N_EDITS) if plans is None else range(len(plans))
        for ctx.step in steps:
            if plans is None:
                plan = None
                while plan is None:
                    plan = ctx.pick(PLANS)(ctx, _served(pkg))
            else:
                plan = plans[ctx.step]
            try:
                done.append((plan, _run(ctx, plan)))
            except AssertionError as e:
                done.append((plan, "FAILED"))
                raise _Failure(done, e) from e
    return done


class _Failure(Exception):
    """A failed check and the plans run up to it."""

    def __init__(self, done, error):
        super().__init__(str(error))
        self.done = done
        self.error = error


def _fails(start_pkg, tmp_path, plans):
    """Whether ``plans``, replayed on a copy of the starting package, fail
    at their last one."""
    work = tmp_path / "shrink"
    if work.exists():
        shutil.rmtree(work)
    pkg = work / "pkg" / start_pkg.name
    shutil.copytree(start_pkg, pkg)
    try:
        _session(pkg, work, 0, plans)
    except _Failure as f:
        return f.done[-1][0] is plans[-1]
    return False


def _shrink(start_pkg, tmp_path, plans):
    """The shortest sub-list of ``plans`` (greedy, one edit dropped at a
    time) that still fails at the last plan."""
    cur = list(plans)
    i = len(cur) - 2
    while i >= 0:
        trial = cur[:i] + cur[i + 1:]
        if _fails(start_pkg, tmp_path, trial):
            cur = trial
        i -= 1
    return cur


@pytest.mark.parametrize("seed", SEEDS)
def test_applied_edits_survive_a_rebuild(mirrored, start, tmp_path, seed):
    pristine = tmp_path / "pristine" / start.name
    shutil.copytree(start, pristine)
    try:
        done = _session(start, tmp_path, seed)
    except _Failure as f:
        labels = [f"{p.label}: {o}" for p, o in f.done]
        small = _shrink(pristine, tmp_path, [p for p, _o in f.done])
        pytest.fail(
            f"example {start.name}, seed {seed}, mirrored limb "
            f"{mirrored[1]!r}\nedits: {labels}\n"
            f"minimal ({len(small)} of {len(labels)}): "
            f"{[(p.path, p.body) for p in small]}\n"
            f"{f.error}", pytrace=False)
    assert done


def test_every_example_gets_generated_joints(mirrored):
    """The setup works: an example with a movable joint gets a limb the
    editor generated, so the edits above can pick generated joints."""
    pkg, root = mirrored
    model = _served(pkg)
    if not model.movable():
        pytest.skip("no movable joint")
    assert root is not None, "the editor mirrored no limb of this example"
    assert any(n.startswith(MIRROR_PREFIX) for n in model.names.values())
    comps = _get_components(pkg)
    assert comps is not None


def _get_components(pkg):
    with _serve(pkg) as base:
        return _get(base, "/api/components")
