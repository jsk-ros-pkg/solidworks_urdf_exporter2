"""Seeded random sequences of editor edits: the entry refuses an edit only
when the rebuilt robot does not have what it asked.

Each sequence sends 4 to 5 edits, drawn over every route that saves through
``commit.edit_package``, to the small ``rig`` assembly made in code
(:mod:`test_editor_name_invariants_generated`), with its ``pin``.  For each edit that reaches
the entry, the same joints.yaml text is also saved and built the plain way
(``commit._commit_and_build``) on a copy of the package as it was before the
edit.  Then:

- the entry kept the edit: the served URDF is the one the plain build made;
- the entry refused it: joints.yaml and the URDF are as they were, and when
  the plain build changed the URDF, the edit must have asked for something
  the plain build's robot does not have -- the request's own check here
  (:class:`_Edit` ``asked``) says so.  An edit with no such check may not be
  refused when the plain build changed the robot.
"""
import os
import random
import re
import shutil
import xml.etree.ElementTree as ET

import pytest
import test_editor_name_invariants_generated as rigmod
from test_config_invariants import _post, _serve
from test_editor_edit_routes import ELSEWHERE, _routes

from sw2robot.editor.server import commit

pytestmark = pytest.mark.generated

# top-level parts of the rig ``exclude:`` may name: ``grip`` expands into
# two links, ``pin`` hangs from ``plate`` and is locked to ``leg``
PARTS = ["grip-1", "pin-1", "plate-1", "leg-1"]
ARC = {"name": "arc_0", "type": "cylinder", "xyz": [0, 0.01, 0],
       "rpy": [0, 0, 0], "radius": 0.005, "length": 0.02}


class _Edit:
    """One request, and ``asked(before, after)``: whether the robot
    ``after`` (a parsed URDF root) has what the request asked; None when
    the test has no such check for it."""

    def __init__(self, route, path, body, asked=None):
        self.route, self.path, self.body, self.asked = \
            route, path, body, asked

    def __repr__(self):
        return f"{self.path} {self.body}"


def _joint_of(root, child):
    for j in root.findall("joint"):
        if j.find("child").get("link") == child:
            return j
    return None


def _close(a, b):
    return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(b)))


def _has_range(child, lo, hi, cont):
    def asked(_b, a):
        j = _joint_of(a, child)
        if j is None:
            return False
        if cont:
            return j.get("type") == "continuous"
        lim = j.find("limit")
        return lim is not None and _close(lim.get("lower"), lo) \
            and _close(lim.get("upper"), hi)
    return asked


def _has_type(child, t):
    def asked(_b, a):
        j = _joint_of(a, child)
        return j is not None and j.get("type") == t
    return asked


def _has_mimic(child, master):
    """The joint of ``child`` follows ``master`` (None: follows none)."""
    def asked(_b, a):
        j = _joint_of(a, child)
        m = None if j is None else j.find("mimic")
        return j is not None and (m is None if master is None else (
            m is not None and m.get("joint") == master))
    return asked


def _has_mass(link, mass):
    def asked(_b, a):
        for lk in a.findall("link"):
            m = lk.find("inertial/mass")
            if lk.get("name") == link and m is not None:
                return _close(m.get("value"), mass)
        return False
    return asked


def _has_port(link, name):
    """A new bare leaf on a fixed joint from ``link``, named ``name`` or
    ``name`` with a number."""
    def asked(b, a):
        old = {lk.get("name") for lk in b.findall("link")}
        for j in a.findall("joint"):
            c = j.find("child").get("link")
            if c not in old and j.get("type") == "fixed" \
                    and j.find("parent").get("link") == link \
                    and (c == name or c.startswith(name + "_")):
                return True
        return False
    return asked


def _edits(rng, root, focus=None):
    """Every route's request on the served robot ``root``, values drawn
    from ``rng``; most of them on the link ``focus`` when it is there, so
    that the edits of a sequence meet on one link."""
    joints = root.findall("joint")
    links = [lk.get("name") for lk in root.findall("link")]
    children = [j.find("child").get("link") for j in joints] or ["arm_1"]
    names = [j.get("name") for j in joints] or ["base_1__arm_1"]
    child = focus if focus in children and rng.random() < 0.6 \
        else rng.choice(children)
    link = focus if focus in links and rng.random() < 0.6 \
        else rng.choice(links)
    lo, hi = round(rng.uniform(-2, -0.1), 3), round(rng.uniform(0.1, 2), 3)
    cont = rng.random() < 0.4
    t = rng.choice(["fixed", "revolute", "continuous", "mass_only"])
    mass = round(rng.uniform(0.1, 2), 3)
    port = rng.choice(["p1", "p2"])
    ports = sorted(n for n in links if re.fullmatch(r"p\d(_\d+)?", n)) \
        or [port]
    on = rng.random() < 0.7
    master = rng.choice(names)
    # a link, or a top-level part: a sub-assembly of several links, a part
    # mated to two others
    gone = rng.choice([link, *PARTS])
    return [
        _Edit("_post_set_limits", "/api/set_limits", {"limits": [
            {"child": child, "continuous": True} if cont else
            {"child": child, "lower": lo, "upper": hi}]},
            _has_range(child, lo, hi, cont)),
        _Edit("_post_set_physics", "/api/set_physics", {"physics": [
            {"child": child, "effort": mass, "velocity": 2.5}]}),
        _Edit("_post_set_axis", "/api/set_axis",
              {"joints": [rng.choice(names)]}),
        _Edit("_post_set_types", "/api/set_types", {"changes": [
            {"child": child, "type": t}]},
            _has_type(child, "fixed" if t == "mass_only" else t)),
        _Edit("_post_set_mimic", "/api/set_mimic", {"changes": [
            {"child": child, "master": master, "multiplier": 0.5,
             "offset": 0.1} if on else {"child": child, "clear": True}]},
            _has_mimic(child, master if on else None)),
        _Edit("_post_set_joint_reviewed", "/api/set_joint_reviewed",
              {"link": child, "reviewed": on}),
        _Edit("_post_set_exclude", "/api/set_exclude",
              {"name": gone} if on else {"clear": True}),
        _Edit("_post_set_material", "/api/set_material",
              {"link": link, "density": rng.choice([1000, 2700])}),
        _Edit("_post_set_masses", "/api/set_masses",
              {"link": link, "mass": mass}, _has_mass(link, mass)),
        _Edit("_post_set_link_inertial", "/api/set_link_inertial",
              {"link": link, "inertial": {"mass": mass}},
              _has_mass(link, mass)),
        _Edit("_post_set_mass_reviewed", "/api/set_mass_reviewed",
              {"link": link, "reviewed": on}),
        _Edit("_post_set_mass_only", "/api/set_mass_only",
              {"link": link, "on": on}),
        _Edit("_post_set_frame_only", "/api/set_frame_only",
              {"link": link, "on": on}),
        _Edit("_post_set_mirror_limb", "/api/set_mirror_limb",
              {"link": link, "prefix": "m_", "on": on}),
        _Edit("_post_set_color", "/api/set_color",
              {"link": link, "color": rng.choice(["#ff0000", "#00ff00"])}),
        _Edit("_post_set_collision", "/api/set_collision",
              {"link": link, "entry": {"primitives": [ARC]}}),
        _Edit("_post_set_base", "/api/set_base", {"link": link}),
        _Edit("_post_set_root_pose", "/api/set_root_pose",
              {"xyz": [round(rng.uniform(-0.02, 0.02), 4), 0, 0]}),
        _Edit("_post_rename", "/api/rename",
              {"kind": "link", "old": link, "new": rng.choice(
                  ["upper", "lower"])} if on else
              {"kind": "joint", "old": rng.choice(names),
               "new": "j_edited"}),
        _Edit("_post_add_port", "/api/add_port",
              {"link": link, "name": port, "xyz": [0, 0, 0.01]},
              _has_port(link, port)),
        _Edit("_post_remove_port", "/api/remove_port",
              {"name": rng.choice(ports)}),
        _Edit("_post_reset_names", "/api/reset_names", {}),
    ]


def test_the_sequences_cover_every_route():
    rng = random.Random(0)
    root = ET.fromstring('<robot name="r"><link name="base"/></robot>')
    assert {e.route for e in _edits(rng, root)} == _routes() - set(ELSEWHERE)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return rigmod._package(tmp_path_factory.mktemp("rig"), {}, pinned=True)


def _run(seed, built, tmp_path, monkeypatch):
    from sw2robot.editor.server import (
        edit_front,
        routes_collision,
        routes_robot,
    )

    rng = random.Random(seed)
    pkg = tmp_path / built.name
    shutil.copytree(built, pkg)
    urdf = rigmod._urdf(pkg)
    real = commit.edit_package
    step, failures = {}, []

    def compared(pkg_dir, yml, new_text, label, urdf_rel=None, **kw):
        # the plain save and build of the same text, on a copy
        plain = tmp_path / "plain" / pkg.name
        shutil.rmtree(plain.parent, ignore_errors=True)
        shutil.copytree(pkg_dir, plain)
        purdf = plain / urdf_rel
        old_urdf = urdf.read_text(encoding="utf-8")
        with open(yml, encoding="utf-8") as f:
            old_yml = f.read()
        try:
            err = commit._commit_and_build(
                str(plain), str(plain / os.path.basename(yml)),
                new_text, label, urdf_rel)
        except commit.JointsYamlRefused as e:
            err = e
        plain_urdf = purdf.read_text(encoding="utf-8")
        edit = step["edit"]
        try:
            res = real(pkg_dir, yml, new_text, label, urdf_rel, **kw)
        except commit.EditRefused as e:
            with open(yml, encoding="utf-8") as f:
                if f.read() != old_yml or \
                        urdf.read_text(encoding="utf-8") != old_urdf:
                    failures.append((seed, edit, "refused, not put back"))
            if err is None and plain_urdf != old_urdf and not (
                    edit.asked is not None and not edit.asked(
                        ET.fromstring(old_urdf),
                        ET.fromstring(plain_urdf))):
                failures.append((seed, edit, e.reason))
            raise
        if res.error is None and err is None and \
                urdf.read_text(encoding="utf-8") != plain_urdf:
            failures.append((seed, edit, "kept, not the plain build"))
        return res

    # the modules that call edit_package: the edit front saves for the
    # handlers moved onto it
    mods = [m for m in (edit_front, routes_collision, routes_robot)
            if hasattr(m, "edit_package")]
    for m in mods:
        monkeypatch.setattr(m, "edit_package", compared)
    # each sequence meets on one link and draws from a few routes
    focus = rng.choice(["arm_1", "leg_1", "plate_1", "grip_1__finger_1"])
    routes = rng.sample(sorted(_routes() - set(ELSEWHERE)), 4)
    with _serve(pkg) as base:
        for _ in range(rng.choice([4, 5])):
            root = ET.parse(urdf).getroot()
            step["edit"] = rng.choice([e for e in _edits(rng, root, focus)
                                       if e.route in routes])
            _post(base, step["edit"].path, step["edit"].body)
    return failures


@pytest.mark.parametrize("seed", range(40))
def test_a_sequence_refuses_only_what_the_build_does_not_have(
        seed, built, tmp_path, monkeypatch):
    assert _run(seed, built, tmp_path, monkeypatch) == []


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(40, 240))
def test_more_sequences(seed, built, tmp_path, monkeypatch):
    assert _run(seed, built, tmp_path, monkeypatch) == []
