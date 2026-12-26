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

import contextlib
import io
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from lf_files import write_lf
from test_config_invariants import (
    EXAMPLES,
    MOVABLE,
    _build,
    _copy_example,
    _get,
    _model,
    _open,
    _parse,
    _post,
    _rpy,
    _serve,
    _served,
    _urdf_path,
)

# a check over generated inputs: the Linux pytest job runs it; the macOS
# and Windows jobs leave it out to stay within their time limits
pytestmark = pytest.mark.generated

MIRROR_PREFIX = "gen_"
# urdfdom's parser (ROS's own URDF reader) and a ROS 2 install for xacro
CHECK_URDF = shutil.which("check_urdf")
ROS_SETUP = next((str(s) for s in sorted(Path("/opt/ros").glob(
    "*/setup.bash")) if (s.parent / "bin" / "xacro").is_file()), None) \
    if Path("/opt/ros").is_dir() else None
SEEDS = (0, 1)
N_EDITS = 8
# the long search (-m slow)
LONG_SEEDS = range(100, 140)
LONG_EDITS = 16
# URDF numbers are written to 6 significant digits (urdf_writer.py: mass,
# limits and physics use '.6g'), so a value comes back within 5e-6 of it
REL = 1e-5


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


# examples run only with -m slow: building one and mirroring a limb of it
# through the editor, then the first edit session, take about 100 s on one
# CI worker, longer than the rest of this module together
SLOW_EXAMPLES = {"fingertip"}


@pytest.fixture(scope="module",
                params=[pytest.param(ex, marks=pytest.mark.slow)
                        if ex.name in SLOW_EXAMPLES else ex
                        for ex in EXAMPLES],
                ids=lambda p: p.name)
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
    """Two :func:`_elements` dicts, numbers compared to ``REL``; returns the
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
                    same = float(va) == pytest.approx(float(vb), rel=REL,
                                                      abs=REL)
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


def _value(ctx, lo, hi):
    """A number for a field: mostly in ``[lo, hi]``, sometimes 0, a
    negative one or a large one."""
    kind = ctx.pick(("range", "range", "range", "zero", "negative", "large"))
    if kind == "zero":
        return 0.0
    if kind == "negative":
        return -round(float(ctx.rng.uniform(lo, hi)), 4)
    if kind == "large":
        return round(float(ctx.rng.uniform(1e3, 1e5)), 2)
    return round(float(ctx.rng.uniform(lo, hi)), 4)


def _plan_limits(ctx, model):
    j, kind = _pick_joint(ctx, model)
    if j is None:
        return None
    shape = ctx.pick(("normal", "normal", "reversed", "equal", "zero",
                      "continuous"))
    lo = round(float(ctx.rng.uniform(-1.5, -0.1)), 4)
    hi = round(float(ctx.rng.uniform(0.1, 1.5)), 4)
    if shape == "reversed":
        lo, hi = hi, lo
    elif shape == "equal":
        hi = lo
    elif shape == "zero":
        lo = hi = 0.0
    item = {"child": model.names[j.child], "lower": lo, "upper": hi}
    if shape == "continuous":
        item["continuous"] = True

    def check(el, m):
        got = m.joints[j.ident]
        if shape == "continuous":
            assert got.type == "continuous", ("limits continuous", j.name)
            return
        lim = el[j.ident].get("limit", {})
        assert (_num(lim.get("lower")), _num(lim.get("upper"))) == \
            pytest.approx((lo, hi)), ("limits", j.name, lim)
    return Plan(f"limits {j.name} [{kind}, {j.type}] {shape} {lo} {hi}",
                "/api/set_limits", {"limits": [item]},
                item["child"], j.ident, check, kind)


# the editor's physics fields (selection.js), and the URDF element and
# attribute each lands in
PHYSICS = {
    "effort": ("limit", "effort", 1, 9),
    "velocity": ("limit", "velocity", 0.5, 5),
    "damping": ("dynamics", "damping", 0.01, 0.5),
    "friction": ("dynamics", "friction", 0.01, 0.5),
    "soft_lower_limit": ("safety_controller", "soft_lower_limit", -1.5,
                         -0.1),
    "soft_upper_limit": ("safety_controller", "soft_upper_limit", 0.1, 1.5),
    "k_position": ("safety_controller", "k_position", 1, 100),
    "k_velocity": ("safety_controller", "k_velocity", 1, 100),
    "cal_rising": ("calibration", "rising", -1, 1),
    "cal_falling": ("calibration", "falling", -1, 1),
}


def _plan_physics(ctx, model):
    """Any subset of the physics fields, the others left blank (null), as
    the panel sends them."""
    j, kind = _pick_joint(ctx, model)
    if j is None:
        return None
    item = {"child": model.names[j.child]}
    for key, (_tag, _attr, lo, hi) in PHYSICS.items():
        item[key] = _value(ctx, lo, hi) if ctx.rng.random() < 0.4 else None

    def check(el, _m):
        e = el[j.ident]
        for key, (tag, attr, _lo, _hi) in PHYSICS.items():
            want = item[key]
            got = _num(e.get(tag, {}).get(attr))
            if want is not None:
                assert got == pytest.approx(want, rel=REL), \
                    ("physics", j.name, key, e)
            elif tag != "limit":
                assert got is None, ("physics blank", j.name, key, e)
    given = sorted(k for k in PHYSICS if item[k] is not None)
    return Plan(f"physics {j.name} [{kind}, {j.type}] {given}",
                "/api/set_physics", {"physics": [item]},
                item["child"], j.ident, check, kind)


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
    j, kind = _pick_joint(ctx, model, lambda j: j.mimic is None
                          and j.name not in masters)
    if j is None:
        return None
    new = ctx.pick(sorted({"revolute", "continuous", "prismatic", "fixed"}
                          - {j.type}))

    def check(_el, m):
        assert m.joints[j.ident].type == new, ("type", j.name)
    return Plan(f"type {j.name} [{kind}] {j.type} -> {new}",
                "/api/set_types",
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
    mult = ctx.pick((round(float(ctx.rng.uniform(0.2, 1.5)), 3), 0.0,
                     -round(float(ctx.rng.uniform(0.2, 1.5)), 3)))
    off = round(float(ctx.rng.uniform(-0.2, 0.2)), 3)
    child = model.names[follower.child]

    def check(_el, m):
        got = m.joints[follower.ident].mimic
        assert got is not None, ("mimic", follower.name)
        assert got[0] == m.joints[master.ident].name
        assert got[1:] == pytest.approx((mult, off))
    return Plan(f"mimic {follower.name} [{kind}] <- {master.name} x{mult}",
                "/api/set_mimic",
                {"changes": [{"child": child, "master": master.name,
                              "multiplier": mult, "offset": off}]},
                child, follower.ident, check, kind)


def _plan_rename_joint(ctx, model):
    j, kind = _pick_joint(ctx, model)
    if j is None:
        return None
    new = ctx.pick((f"joint_{ctx.seed}_{ctx.step}",) * 3
                   + (ctx.pick(sorted(x.name for x in model.joints.values())),
                      f"{ctx.step}bad name"))

    def check(_el, m):
        assert m.joints[j.ident].name == new, ("rename joint", j.name)
    return Plan(f"rename joint {j.name} [{kind}] -> {new}", "/api/rename",
                {"kind": "joint", "old": j.name, "new": new},
                j.name, j.ident, check, kind)


def _plan_rename_link(ctx, model):
    j, kind = _pick_joint(ctx, model)
    if j is None:
        return None
    key = j.child
    new = ctx.pick((f"link_{ctx.seed}_{ctx.step}",) * 3
                   + (ctx.pick(sorted(model.names.values())),
                      f"{ctx.step}bad name"))

    old = model.names[key]

    def check(_el, m):
        if key not in m.names and key == old:
            # a link with no part (a port) is keyed by its URDF name, which
            # the rename changes: the new name is there and the old gone
            assert new in m.names and old not in m.names.values(), \
                ("rename link", key, sorted(m.names.values()))
            return
        assert m.names[key] == new, ("rename link", key)
    return Plan(f"rename link {model.names[key]} [{kind}] -> {new}",
                "/api/rename",
                {"kind": "link", "old": model.names[key], "new": new},
                model.names[key], j.ident, check, kind)


def _plan_mass(ctx, model):
    j, kind = _pick_joint(ctx, model,
                          lambda j: model.inertials[j.child] is not None)
    if j is None:
        return None
    key = j.child
    mass = _value(ctx, 0.05, 2.0)

    def check(_el, m):
        assert m.inertials[key][0] == pytest.approx(mass, rel=REL), \
            ("mass", key)
    return Plan(f"mass {model.names[key]} [{kind}] {mass}",
                "/api/set_masses", {"link": model.names[key], "mass": mass},
                model.names[key], j.ident, check, kind)


# ------------------------------------------------------------- link edits
PORT_PREFIX = "oport_"


def _pick_link(ctx, model, need=lambda key: True):
    """A link satisfying ``need``: first a kind (row, generated, other)
    among those that have one, then a link of that kind.  Ports the
    sequence added are left out."""
    rows = _row_children(ctx.pkg)
    kinds = {}
    for key in sorted(model.names):
        name = model.names[key]
        if name.startswith(PORT_PREFIX) or not need(key):
            continue
        if key in rows:
            kind = "row"
        elif name.startswith(MIRROR_PREFIX) or key.startswith(MIRROR_PREFIX):
            kind = "generated"
        else:
            kind = "other"
        kinds.setdefault(kind, []).append(key)
    if not kinds:
        return None, None
    kind = ctx.pick(sorted(kinds))
    return ctx.pick(kinds[kind]), kind


def _link_el(urdf, key):
    """The ``<link>`` element of ``key`` in ``urdf``, or None."""
    from sw2robot.exporter.linkref import link_key

    return next((link for link in _parse(urdf).findall("link")
                 if link_key(link) == key), None)


def _pose_of(elem):
    m = np.eye(4)
    if elem is not None:
        m[:3, :3] = _rpy([float(x) for x in elem.get("rpy", "0 0 0").split()])
        m[:3, 3] = [float(x) for x in elem.get("xyz", "0 0 0").split()]
    return m


def _pose(xyz, rpy):
    m = np.eye(4)
    m[:3, :3] = _rpy(rpy)
    m[:3, 3] = xyz
    return m


def _vec(ctx, lo, hi):
    return [round(float(x), 4) for x in ctx.rng.uniform(lo, hi, 3)]


def _link_plan(label, path, body, key, kind, check):
    """A :class:`Plan` on a link; ``check(link_element, urdf, model)``."""
    where = {}

    def run(_el, m):
        urdf = where["urdf"]
        check(_link_el(urdf, key), urdf, m)
    return Plan(label, path, body, body.get("link") or body.get("name"),
                None, run, kind, where)


def _plan_colour(ctx, model):
    key, kind = _pick_link(ctx, model, lambda k: model.visuals[k])
    if key is None:
        return None
    colour = "#" + "".join(f"{int(x):02x}"
                           for x in ctx.rng.integers(0, 256, 3))
    want = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    pkg = ctx.pkg
    seen = {}

    def check(_link, _urdf, _m):
        # the colour is painted at export (joints.yaml `colors:` passed to
        # the ROS package, export.py _write_packages); once per edit
        if seen:
            return
        seen["done"] = True
        from sw2robot.exporter import jointcfg
        from sw2robot.exporter.linkref import link_key
        from sw2robot.exporter.ros_export import build_ros_description

        cfg = jointcfg.load(str(_yml(pkg))) or {}
        with contextlib.redirect_stdout(io.StringIO()):
            files = dict(build_ros_description(
                str(pkg), pkg.name, ctx_fmt=(("visual", "stl"),
                                             ("collision", "stl")),
                colors=cfg.get("colors"), merge_fixed=False))
        text = next(v for k, v in files.items() if k.endswith(".urdf"))
        names = {n: k for k, n in _served(pkg).names.items()}
        link = next((el for el in _parse(text).findall("link")
                     if names.get(el.get("name"), link_key(el)) == key),
                    None)
        assert link is not None, ("colour", key, "no link in the ROS URDF")
        got = [vis.find("material/color") for vis in link.findall("visual")]
        assert got and all(
            c is not None and [float(x) for x in c.get("rgba").split()][:3]
            == pytest.approx(want, abs=2e-3) for c in got), \
            ("colour", key, colour, [c.attrib if c is not None else None
                                     for c in got])
    return _link_plan(f"colour {model.names[key]} [{kind}] {colour}",
                      "/api/set_color",
                      {"link": model.names[key], "color": colour},
                      key, kind, check)


def _plan_frame_only(ctx, model):
    key, kind = _pick_link(ctx, model, lambda k: k != model.root)
    if key is None:
        return None

    def check(link, _urdf, _m):
        assert link is not None, ("frame only", key, "link gone")
        assert not link.findall("visual") and not link.findall("collision"), \
            ("frame only", key, "still has geometry")
    return _link_plan(f"frame only {model.names[key]} [{kind}]",
                      "/api/set_frame_only",
                      {"link": model.names[key], "on": True},
                      key, kind, check)


def _plan_mass_only(ctx, model):
    key, kind = _pick_link(ctx, model, lambda k: k != model.root
                           and model.inertials[k] is not None)
    if key is None:
        return None

    def check(link, _urdf, _m):
        assert link is not None, ("mass only", key, "link gone")
        assert not link.findall("visual"), ("mass only", key, "visual kept")
        assert link.find("inertial") is not None, ("mass only", key)
    return _link_plan(f"mass only {model.names[key]} [{kind}]",
                      "/api/set_mass_only",
                      {"link": model.names[key], "on": True},
                      key, kind, check)


def _plan_port(ctx, model):
    key, kind = _pick_link(ctx, model)
    if key is None:
        return None
    name = f"{PORT_PREFIX}{ctx.seed}_{ctx.step}"
    xyz, rpy = _vec(ctx, -0.03, 0.03), _vec(ctx, -1.2, 1.2)

    def check(_link, urdf, m):
        port = next((k for k, n in m.names.items() if n == name), None)
        assert port is not None, ("port", name, "not in the URDF")
        joint = m.by_child(port)
        assert joint.parent == key, ("port", name, "on", joint.parent)
        np.testing.assert_allclose(joint.origin, _pose(xyz, rpy), atol=1e-5,
                                   err_msg=f"port {name} pose")
    return _link_plan(f"port {name} on {model.names[key]} [{kind}]",
                      "/api/add_port",
                      {"link": model.names[key], "name": name, "xyz": xyz,
                       "rpy": rpy}, key, kind, check)


def _plan_collision(ctx, model):
    key, kind = _pick_link(ctx, model, lambda k: model.visuals[k])
    if key is None:
        return None
    xyz, rpy = _vec(ctx, -0.02, 0.02), _vec(ctx, -1.2, 1.2)
    size = [0.01, 0.02, 0.03]
    entry = {"combine": "add", "primitives": [
        {"name": f"obox_{ctx.step}", "type": "box", "xyz": xyz, "rpy": rpy,
         "size": size}]}

    def check(link, _urdf, _m):
        assert link is not None, ("collision", key, "link gone")
        boxes = [c for c in link.findall("collision")
                 if c.find("geometry/box") is not None
                 and [float(x) for x in c.find("geometry/box").get(
                     "size").split()] == pytest.approx(size)]
        assert any(np.allclose(_pose_of(c.find("origin")), _pose(xyz, rpy),
                               atol=1e-5) for c in boxes), \
            ("collision", key, "no box at the pose given",
             [c.find("origin").attrib for c in boxes])
    return _link_plan(f"collision box on {model.names[key]} [{kind}]",
                      "/api/set_collision",
                      {"link": model.names[key], "entry": entry},
                      key, kind, check)


def _plan_exclude(ctx, model):
    key, kind = _pick_link(ctx, model, lambda k: k != model.root)
    if key is None:
        return None

    def check(link, _urdf, _m):
        assert link is None, ("exclude", key, "still in the URDF")
    return _link_plan(f"exclude {model.names[key]} [{kind}]",
                      "/api/set_exclude", {"name": model.names[key]},
                      key, kind, check)


def _shown(ctx, urdf, name):
    """What the editor's link panel (``/api/components``) shows for the
    link ``name`` of the package ``urdf`` belongs to: the served one, or a
    fresh build's, opened as a page reload opens it.  Leaves the served
    package open."""
    pkg = Path(urdf).parent.parent
    try:
        _open(ctx.base, pkg)
        comps = _get(ctx.base, "/api/components")
    finally:
        _open(ctx.base, ctx.pkg)
    return comps["links"].get(name), comps.get("default_mass_links") or []


def _plan_mass_reviewed(ctx, model):
    """Acknowledge a link's mass: no geometry changes, so (a) is that the
    panel shows it reviewed and off the export gate, in the served package
    and in a fresh build of its files."""
    key, kind = _pick_link(ctx, model, lambda k: k != model.root)
    if key is None:
        return None
    name = model.names[key]
    held = {}  # the plan: a replay runs it in another session (ctx)

    def check(_link, urdf, _m):
        row, gate = _shown(held["plan"].extra["ctx"], urdf, name)
        assert row is not None, ("mass reviewed", name, "not in the panel")
        assert row["reviewed"], ("mass reviewed", name, "not shown", row)
    plan = _link_plan(f"mass reviewed {name} [{kind}]",
                      "/api/set_mass_reviewed",
                      {"link": name, "reviewed": True}, key, kind, check)
    held["plan"] = plan
    return plan


def _plan_joint_reviewed(ctx, model):
    """Acknowledge the guess behind a link's parent joint: its attention
    badge goes, in the served package and a fresh build's."""
    key, kind = _pick_link(ctx, model, lambda k: k != model.root)
    if key is None:
        return None
    name = model.names[key]
    held = {}  # the plan: a replay runs it in another session (ctx)

    def check(_link, urdf, _m):
        row, _gate = _shown(held["plan"].extra["ctx"], urdf, name)
        assert row is not None, ("joint reviewed", name, "not in the panel")
        assert row["joint_reviewed"] and not row["joint_attention"], \
            ("joint reviewed", name, "not shown", row)
    plan = _link_plan(f"joint reviewed {name} [{kind}]",
                      "/api/set_joint_reviewed",
                      {"link": name, "reviewed": True}, key, kind, check)
    held["plan"] = plan
    return plan


LINK_PLANS = (_plan_colour, _plan_frame_only, _plan_mass_only, _plan_port,
              _plan_collision, _plan_exclude, _plan_mass_reviewed,
              _plan_joint_reviewed)


PLANS = (_plan_limits, _plan_physics, _plan_flip, _plan_type, _plan_mimic,
         _plan_rename_joint, _plan_rename_link, _plan_mass)


# --------------------------------------------------------------- acceptance
def _rejection(urdf):
    """What urdfdom's ``check_urdf`` says against ``urdf``, or None when it
    accepts it (or is not installed: see
    :func:`test_urdf_acceptance_tools_are_installed`).

    Parameters
    ----------
    urdf : pathlib.Path

    Returns
    -------
    str or None
    """
    if CHECK_URDF is None:
        return None
    run = subprocess.run([CHECK_URDF, str(urdf)], capture_output=True,
                         text=True, timeout=60)
    if run.returncode == 0:
        return None
    return (run.stderr or run.stdout).strip().splitlines()[0]


def _xacro(top, prefix, pkg_name):
    """``top`` expanded by ROS 2's xacro, ``$(find pkg_name)`` resolving
    through an ament index made at ``prefix``; None without ROS 2."""
    if ROS_SETUP is None:
        return None
    index = prefix / "share" / "ament_index" / "resource_index" / "packages"
    index.mkdir(parents=True, exist_ok=True)
    (index / pkg_name).touch()
    link = prefix / "share" / pkg_name
    if not link.exists():
        link.symlink_to(top.parent.parent)
    env = {**os.environ, "SETUP": ROS_SETUP, "PREFIX": str(prefix),
           "TOP": str(top)}
    run = subprocess.run(
        ["bash", "-c", 'source "$SETUP" && '
                       'AMENT_PREFIX_PATH="$PREFIX:$AMENT_PREFIX_PATH" '
                       'xacro "$TOP"'],
        capture_output=True, text=True, env=env, timeout=120)
    assert run.returncode == 0, ("xacro", top.name, run.stderr[-2000:])
    return run.stdout


def _ros_rejections(pkg, out):
    """Build the ROS 1 and ROS 2 packages of ``pkg`` into ``out`` and pass
    every URDF in them, and the ROS 2 control xacro expanded, to
    ``check_urdf``.

    Returns
    -------
    list of tuple
        ``[(file, what check_urdf said)]`` of the rejected ones.
    """
    from sw2robot.exporter.ros_export import build_ros_description

    bad = []
    for version in (1, 2):
        with contextlib.redirect_stdout(io.StringIO()):
            files = dict(build_ros_description(
                str(pkg), pkg.name, ros_version=version,
                ctx_fmt=(("visual", "stl"), ("collision", "stl"))))
        root = out / f"ros{version}"
        for arc, data in files.items():
            path = root / arc
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data if isinstance(data, bytes)
                             else data.encode("utf-8"))
            if arc.endswith(".urdf"):
                why = _rejection(path)
                if why is not None:
                    bad.append((f"ros{version}/{arc}", why))
        for arc in files:
            if version == 2 and arc.endswith("_control.urdf.xacro"):
                top = root / arc
                text = _xacro(top, out / "prefix", arc.split("/")[0])
                if text is None:
                    continue
                expanded = root / (arc + ".expanded.urdf")
                write_lf(expanded, text)
                why = _rejection(expanded)
                if why is not None:
                    bad.append((f"ros2/{arc} (xacro)", why))
    return bad


# ------------------------------------------------------------------- oracle
def _applied(plan, code, reply):
    """Whether the reply says ``plan`` was applied: ``True``, ``False`` (a
    refusal or a miss), with the reason."""
    if code != 200:
        assert isinstance(reply, dict) and reply.get("error"), \
            (plan.label, code, "an HTTP error without a message", reply)
        return False
    if isinstance(reply.get("applied"), bool):
        # one link's flag (/api/set_mass_only): saved either way, and
        # whether the build folds the link now (a flag on a link that is
        # not on a fixed joint is kept for later: mass-editor.js shows it
        # set).  None: saved, no value to find in the URDF
        return True if reply["applied"] else None
    if "applied" in reply or "missed" in reply:
        # set_types names each item by child link and joint name
        names = [n for x in reply.get("applied") or []
                 for n in ([x] if isinstance(x, str)
                           else (x.get("child"), x.get("name")))]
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
    if applied is False:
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
        if applied is None:
            break
        try:
            plan.extra["urdf"] = urdf
            plan.extra["ctx"] = ctx
            plan.check(_elements(urdf), _model(urdf))
        except (AssertionError, KeyError) as e:
            raise AssertionError(
                f"{plan.label}: answered applied ({reply}) but the {what} "
                f"URDF does not have it: {e!r}") from e
    for what, urdf in (("served", served), ("rebuilt", rebuilt)):
        why = _rejection(urdf)
        assert why is None, (plan.label, f"check_urdf rejects the {what} "
                             f"URDF", why)
    diff = _same_elements(_elements(served), _elements(rebuilt))
    assert diff is None, (plan.label, "served != rebuilt", diff)
    ms, mr = _model(served), _model(rebuilt)
    assert ms.names == mr.names, (plan.label, "link names differ")
    for ident, a in ms.joints.items():
        b = mr.joints[ident]
        assert (a.name, a.type) == (b.name, b.type), (plan.label, a, b)
        np.testing.assert_allclose(a.axis, b.axis, atol=1e-6,
                                   err_msg=f"{plan.label}: axis {a.name}")
    return "applied" if applied else "saved, not in effect"


def _session(pkg, work, seed, plans=None, n_edits=N_EDITS, pool=PLANS):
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
        steps = range(n_edits) if plans is None else range(len(plans))
        for ctx.step in steps:
            if plans is None:
                plan = None
                while plan is None:
                    plan = ctx.pick(pool)(ctx, _served(pkg))
            else:
                plan = plans[ctx.step]
            try:
                done.append((plan, _run(ctx, plan)))
            except AssertionError as e:
                done.append((plan, "FAILED"))
                raise _Failure(done, e) from e
    return done


def _assert_ros_accepted(pkg, work, labels):
    """The ROS packages of ``pkg`` (after the edits ``labels``) pass
    ``check_urdf``."""
    out = work / "ros"
    if out.exists():
        shutil.rmtree(out)
    bad = _ros_rejections(pkg, out)
    assert not bad, (f"after the edits {labels}: check_urdf rejects the "
                     f"ROS package", bad)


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
    _check_sequence(mirrored, start, tmp_path, seed, N_EDITS)


@pytest.mark.slow
@pytest.mark.parametrize("seed", LONG_SEEDS)
def test_applied_edits_survive_a_rebuild_long(mirrored, start, tmp_path,
                                              seed):
    _check_sequence(mirrored, start, tmp_path, seed, LONG_EDITS)


@pytest.mark.parametrize("seed", SEEDS)
def test_link_edits_survive_a_rebuild(mirrored, start, tmp_path, seed):
    """The same rule for the per-link edits (colour, frame only, mass only,
    port, collision, exclude), mixed with the joint edits, on every link
    the editor shows: generated ones included."""
    _check_sequence(mirrored, start, tmp_path, seed, N_EDITS,
                    PLANS + LINK_PLANS * 2)


@pytest.mark.slow
@pytest.mark.parametrize("seed", LONG_SEEDS)
def test_link_edits_survive_a_rebuild_long(mirrored, start, tmp_path, seed):
    _check_sequence(mirrored, start, tmp_path, seed, LONG_EDITS,
                    PLANS + LINK_PLANS * 2)


def _check_sequence(mirrored, start, tmp_path, seed, n_edits, pool=PLANS):
    """Run ``n_edits`` seeded edits from ``pool`` on ``start`` and fail with
    the shortest edit list that still fails."""
    pristine = tmp_path / "pristine" / start.name
    shutil.copytree(start, pristine)
    try:
        done = _session(start, tmp_path, seed, n_edits=n_edits, pool=pool)
    except _Failure as f:
        labels = [f"{p.label}: {o}" for p, o in f.done]
        small = _shrink(pristine, tmp_path, [p for p, _o in f.done])
        pytest.fail(
            f"example {start.name}, seed {seed}, mirrored limb "
            f"{mirrored[1]!r}\nedits: {labels}\n"
            f"minimal ({len(small)} of {len(labels)}): "
            f"{[(p.path, p.body) for p in small]}\n"
            f"{f.error}", pytrace=False)
    _assert_ros_accepted(start, tmp_path, [p.label for p, _o in done])


def test_urdf_acceptance_tools_are_installed():
    """The acceptance checks above need urdfdom's ``check_urdf`` (and ROS
    2's xacro for the control xacro); without them they pass silently, so
    say so here."""
    if CHECK_URDF is None:
        # CI installs it and lists it, where a missing tool must fail
        required = os.environ.get("SW2ROBOT_REQUIRE_EXTRAS", "").split(",")
        assert "check_urdf" not in required, "check_urdf is not installed"
        pytest.skip("check_urdf (urdfdom) is not installed: URDF "
                    "acceptance not checked")
    if ROS_SETUP is None:
        pytest.skip("no ROS 2 with xacro under /opt/ros: the control "
                    "xacro is not expanded")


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
