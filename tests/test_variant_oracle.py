"""The editor's variant edits checked against the variant they build.

A variant (``variants:`` in joints.yaml) is a second robot from the same CAD:
some sub-assemblies collapsed to one link, with their own boundary joints,
frames and joint types.  The editor edits it through ``set_subassembly_*`` and
``set_collapsed_*``.  Random sequences of those edits, valid and invalid, are
sent to the variant of every example that defines one, and after each edit:

(a) an edit answered 200 is what the editor's own variant panel shows next,
    and a joint type or limit is in the variant URDF the editor previews;
(b) an edit answered with an error says why, and joints.yaml is unchanged.

At the end of each sequence, the previewed variant URDF must match a fresh
``build --variant`` of the saved joints.yaml joint by joint (names, types,
parents and children, limits, origins).
"""

import random
import shutil
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml
from test_config_invariants import (
    ROOT,
    _copy_example,
    _get,
    _post,
    _serve,
)

from sw2robot.exporter.variant import JOINT_TYPES, MODES

# a check over generated inputs: the Linux pytest job runs it; the macOS
# and Windows jobs leave it out to stay within their time limits
pytestmark = pytest.mark.generated

EXAMPLES = sorted(
    p.parent for p in (ROOT / "examples").glob("*/*.joints.yaml")
    if (yaml.safe_load(p.read_text()) or {}).get("variants"))
SEEDS = range(4)
STEPS = 8
TOL = 1e-6
BOGUS = "no_such_thing"


def _variant_names(pkg):
    cfg = yaml.safe_load((pkg / f"{pkg.name}.joints.yaml").read_text())
    return sorted(cfg["variants"])


@pytest.fixture(scope="module", params=EXAMPLES, ids=lambda p: p.name)
def built(request, tmp_path_factory):
    from test_config_invariants import _build

    pkg = tmp_path_factory.mktemp(request.param.name) / request.param.name
    _copy_example(request.param, pkg)
    _build(pkg)
    return pkg


# ------------------------------------------------------------------ edits
def _edit_type(rng, p):
    """A joint type and limits for one collapsed link, sometimes invalid."""
    choices = p["joint_type_choices"]
    if not choices:
        return None
    c = rng.choice(choices)
    if rng.random() < 0.2:
        jtype = rng.choice([*JOINT_TYPES, "auto", BOGUS])
    elif c["source_type"] == "fixed":
        # a fixed CAD joint made movable has no axis until one is given
        # (the panel lists it as an issue and the variant cannot build), so
        # mostly keep it fixed: the sequence goes on building
        jtype = rng.choice(["fixed", "auto"] * 4 + ["revolute"])
    else:
        jtype = rng.choice(["revolute", "prismatic", "continuous", "fixed"])
    row = {"link": c["edge"], "type": jtype}
    if rng.random() < 0.7:
        lower = round(rng.uniform(-2, 0.5), 4)
        upper = round(rng.uniform(-0.5, 2), 4)
        row["lower"], row["upper"] = lower, upper
    if rng.random() < 0.1:
        row["lower"] = "x"
    return ("/api/set_collapsed_preview_choices", {"types": [row]},
            ("type", c["edge"], row))


def _edit_driver(rng, p):
    """One collapsed link's boundary joint: a candidate, auto or a bogus
    one."""
    choices = p["driver_joint_choices"]
    if not choices:
        return None
    c = rng.choice(choices)
    good = [x["source_joint"] for x in c["candidates"]
            if x["role"] != "stale"]
    source = rng.choice([*good, "auto"] if rng.random() < 0.85
                        else [BOGUS])
    path = rng.choice(["/api/set_subassembly_driver_joint",
                       "/api/set_collapsed_driver_joint"])
    return (path, {"link": c["edge"], "source_joint": source},
            ("driver", c["edge"], source))


def _edit_mode(rng, p, rows):
    """One sub-assembly's mode, sometimes a bogus mode or name."""
    if not rows:
        return None
    name = rng.choice([r["name"] for r in rows])
    mode = rng.choice(list(MODES))
    if rng.random() < 0.1:
        mode = BOGUS
    elif rng.random() < 0.1:
        name = BOGUS
    return ("/api/set_subassembly_mode", {"name": name, "mode": mode},
            ("mode", name, mode))


def _edit_frame(rng, p):
    """One collapsed link's origin link, sometimes one not inside it."""
    choices = [c for c in p["frame_choices"] if c.get("origin_links")]
    if not choices:
        return None
    c = rng.choice(choices)
    origin = rng.choice(c["origin_links"] if rng.random() < 0.85
                        else [BOGUS])
    return ("/api/set_subassembly_origin_link",
            {"link": c["link_name"], "frame_name": origin},
            ("frame", c["link_name"], origin))


def _repair(p):
    """The edit a user makes to clear the variant's first issue, if this
    file knows one: a movable joint with no axis back to its CAD type, a
    frame off a joint's axis back to the default one."""
    for issue in p["validation"]["issues"]:
        link = issue.get("link")
        if issue["code"] == "missing_axis" and link:
            row = {"link": link, "type": "auto"}
            return ("/api/set_collapsed_preview_choices", {"types": [row]},
                    ("type", link, row))
        if issue["code"] == "origin_off_axis" and link:
            return ("/api/set_subassembly_origin_link",
                    {"link": link, "frame_name": ""}, ("frame", link, ""))
    return None


def _next_edit(rng, p, rows):
    if not p["validation"]["ok"] and rng.random() < 0.5:
        edit = _repair(p)
        if edit is not None:
            return edit
    while True:
        kind = rng.choice(["type", "type", "driver", "mode", "frame"])
        edit = (_edit_type(rng, p) if kind == "type"
                else _edit_driver(rng, p) if kind == "driver"
                else _edit_mode(rng, p, rows) if kind == "mode"
                else _edit_frame(rng, p))
        if edit is not None:
            return edit


# ------------------------------------------------------------------ oracle
def _urdf_joints(root):
    """``{joint name: (type, parent, child, lower, upper, origin 4x4)}``."""
    from test_editor_oracle import _rpy

    out = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None
                                  else "0 0 0").split()]
        rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None
                                  else "0 0 0").split()]
        T = np.eye(4)
        T[:3, :3] = _rpy(rpy)
        T[:3, 3] = xyz
        lim = j.find("limit")
        lower = float(lim.get("lower", "nan")) if lim is not None else None
        upper = float(lim.get("upper", "nan")) if lim is not None else None
        out[j.get("name")] = (j.get("type"), j.find("parent").get("link"),
                              j.find("child").get("link"), lower, upper, T)
    return out


def _preview_urdf(base, pkg, variant):
    reply = _get(base, "/api/collapsed_preview_urdf?variant="
                 + urllib.parse.quote(variant))
    with urllib.request.urlopen(base + reply["urdf"]) as r:
        return ET.fromstring(r.read())


def _payload(base, variant):
    q = "variant=" + urllib.parse.quote(variant)
    return (_get(base, f"/api/collapse_preview?{q}"),
            _get(base, f"/api/subassemblies?{q}")["subassemblies"])


def _check_applied(what, p, rows, urdf):
    """(a): the panel shows the edit, and a type or limit is in the URDF."""
    kind, link, value = what
    if kind == "type":
        c = {x["edge"]: x for x in p["joint_type_choices"]}.get(link)
        want = "" if value["type"] == "auto" else value["type"]
        if c is None and not want:
            # back to auto, the link has no setting left; the panel lists
            # a link only if it touches a collapsed sub-assembly or has one
            # (webserver touches_collapsed)
            return
        assert c is not None, (what, "the link left the panel")
        assert c["configured_type"] == want, (what, c)
        for key in ("lower", "upper"):
            if key in value:
                assert c[f"configured_{key}"] == pytest.approx(value[key]), \
                    (what, key, c)
        if urdf is None or not want:
            return
        joint = next((j for j in urdf.values() if j[2] == link), None)
        assert joint is not None, (what, "no joint to the link in the URDF")
        assert joint[0] == want, (what, "URDF type", joint[0])
        if want in ("revolute", "prismatic"):
            for at, key in ((3, "lower"), (4, "upper")):
                if key in value:
                    assert joint[at] == pytest.approx(value[key], abs=TOL), \
                        (what, "URDF " + key, joint[at])
    elif kind == "driver":
        c = {x["edge"]: x for x in p["driver_joint_choices"]}.get(link)
        if c is None:
            return      # the new driver made the link a member of another
        want = "" if value == "auto" else value
        assert c["selected_driver_joint"] == want, (what, c)
    elif kind == "mode":
        row = {r["name"]: r for r in rows}[link]
        assert row["override"] == value, (what, row)
    elif kind == "frame":
        c = {x["link_name"]: x for x in p["frame_choices"]}.get(link)
        if c is None:
            return
        assert c["configured_origin_link"] == value, (what, c)


def _rebuilt(pkg, yml_text, variant, tmp_path):
    """The variant built fresh from a copy of ``pkg``'s files, with the
    joints.yaml ``yml_text``."""
    import contextlib
    import io

    from sw2robot.exporter.export import build

    out = tmp_path / "rebuilt" / pkg.name
    shutil.copytree(pkg, out)
    (out / f"{pkg.name}.joints.yaml").write_bytes(yml_text)
    for f in (out / "urdf").glob("*.urdf"):
        f.unlink()
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(out), config_path=str(out / f"{pkg.name}.joints.yaml"),
              check_geometry=False, variant=variant)
    urdfs = list((out / "urdf").glob("*.urdf"))
    assert len(urdfs) == 1, urdfs
    return _urdf_joints(ET.parse(urdfs[0]).getroot())


def _same_joints(served, rebuilt):
    assert set(served) == set(rebuilt), (
        "joints only served", sorted(set(served) - set(rebuilt)),
        "only rebuilt", sorted(set(rebuilt) - set(served)))
    bad = []
    for name, s in served.items():
        r = rebuilt[name]
        if s[:3] != r[:3]:
            bad.append((name, s[:3], r[:3]))
            continue
        for a, b, key in ((s[3], r[3], "lower"), (s[4], r[4], "upper")):
            if (a is None) != (b is None) or (
                    a is not None and not np.isclose(a, b, atol=TOL,
                                                     equal_nan=True)):
                bad.append((name, key, a, b))
        if not np.allclose(s[5], r[5], atol=1e-5):
            bad.append((name, "origin", np.abs(s[5] - r[5]).max()))
    assert not bad, bad


def _sequence(pkg, variant, seed, steps, tmp_path):
    """Run ``steps`` random edits on ``variant``; returns the log.

    The previewed URDF and joints.yaml are kept at each state the variant
    builds in; the last such state is rebuilt and compared at the end (an
    edit can leave the variant unbuildable, e.g. a frame off a joint's
    axis, which the panel lists as an issue and the build refuses).
    """
    rng = random.Random(seed)
    yml = pkg / f"{pkg.name}.joints.yaml"
    log = []
    with _serve(pkg) as base:
        p, rows = _payload(base, variant)
        assert p["validation"]["ok"], p["validation"]["issues"][:3]
        last_ok = (yml.read_bytes(),
                   _urdf_joints(_preview_urdf(base, pkg, variant)), 0)
        for _ in range(steps):
            path, body, what = _next_edit(rng, p, rows)
            before = yml.read_bytes()
            code, reply = _post(base, path, {**body, "variant": variant})
            if code != 200:
                assert isinstance(reply, dict) and reply.get("error"), \
                    (what, code, "an error without a message", reply)
                assert yml.read_bytes() == before, \
                    (what, "refused, but joints.yaml changed", reply)
                log.append(f"{what[0]} {what[1]}: refused")
                continue
            log.append(f"{what[0]} {what[1]} {what[2]}: applied")
            p, rows = _payload(base, variant)
            urdf = None
            if p["validation"]["ok"]:
                urdf = _urdf_joints(_preview_urdf(base, pkg, variant))
                last_ok = (yml.read_bytes(), urdf, len(log))
            try:
                _check_applied(what, p, rows, urdf)
            except AssertionError as e:
                raise AssertionError(f"{e}\nedits: {log}") from None
    text, served, upto = last_ok
    assert any(x.endswith(": applied") for x in log[:upto]), \
        ("no applied edit left the variant buildable", log)
    try:
        _same_joints(served, _rebuilt(pkg, text, variant, tmp_path))
    except AssertionError as e:
        raise AssertionError(f"preview != rebuild: {e}\n"
                             f"edits: {log[:upto]}") from None
    return log


@pytest.mark.parametrize("seed", SEEDS)
def test_variant_edits_survive_a_rebuild(built, seed, tmp_path):
    pkg = tmp_path / built.name
    shutil.copytree(built, pkg)
    for variant in _variant_names(pkg):
        _sequence(pkg, variant, seed, STEPS, tmp_path / variant)


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(100, 116))
def test_variant_edits_survive_a_rebuild_long(built, seed, tmp_path):
    pkg = tmp_path / built.name
    shutil.copytree(built, pkg)
    for variant in _variant_names(pkg):
        _sequence(pkg, variant, seed, 4 * STEPS, tmp_path / variant)
