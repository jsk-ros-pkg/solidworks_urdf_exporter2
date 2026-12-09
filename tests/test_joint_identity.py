"""A joint keeps its id, its name and its motion when its row is reversed.

A joint's id is its row's ``name:``, else ``parent__child``.  Make root
swaps the ends of every row between the old and the new root; it pins the
id with ``name:`` (so ``joint_names:``, ``mimic: joint:`` and
``joint_reviewed:`` keep their joint) and converts the row's range and mimic
so the same relative motion is reached (``JointsDoc.reverse_row``).

Checked on a copy of every checked-in example through the editor's
``/api/set_base``: the model built before and after places every part the
same way at random joint values (the reversed joints at ``-q``), mimic
couplings included; every joint keeps its URDF name; re-rooting back
restores the rows.  Also: reversing a row twice gives back the bytes, a
reference by the reversed pair resolves with a note, and a limit mate's
axis (oriented for the child by the build) keeps its sense.
"""

import contextlib
import copy
import io
import json
import shutil
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted(p.parent for p in ROOT.glob("examples/*/*.joints.yaml")
                  if (p.parent / "graph.json").is_file())
MOVABLE = ("revolute", "prismatic", "continuous")
N_CONFIGS = 6


# ----------------------------------------------------------------- helpers
def _rpy(r, p, y):
    """URDF rpy (fixed X, Y, Z) as a rotation matrix."""
    cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p), np.sin(p),
                              np.cos(y), np.sin(y))
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _pose(xyz, rpy):
    m = np.eye(4)
    m[:3, :3] = _rpy(*[float(v) for v in rpy])
    m[:3, 3] = [float(v) for v in xyz]
    return m


def _motion(joint, q):
    m = np.eye(4)
    if joint.jtype not in MOVABLE or not joint.axis:
        return m
    axis = np.asarray(joint.axis, float)
    axis = axis / np.linalg.norm(axis)
    if joint.jtype == "prismatic":
        m[:3, 3] = axis * q
        return m
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    m[:3, :3] = np.eye(3) + np.sin(q) * k + (1 - np.cos(q)) * k @ k
    return m


def _model(pkg, text):
    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import GraphState

    with contextlib.redirect_stdout(io.StringIO()):
        return build_model(GraphState.load(str(pkg / "graph.json")),
                           config=jointcfg.loads(text))


def _values(model, q_free):
    """Every joint's value: ``q_free`` for the free ones, the mimic
    relation for the followers."""
    by_name = {j.name: j for j in model.joints}
    out = {}

    def value(j):
        if j.name in out:
            return out[j.name]
        mimic = j.mimic
        if mimic and mimic.get("joint") in by_name:
            qm = value(by_name[mimic["joint"]])
            v = (float(mimic.get("multiplier", 1.0)) * qm
                 + float(mimic.get("offset", 0.0)))
        else:
            v = q_free.get(j.name, 0.0)
        out[j.name] = v
        return v

    for j in model.joints:
        value(j)
    return out


def _part_poses(model, q):
    """``{component name: pose}`` of every part with values ``q``."""
    by_child = {j.child: j for j in model.joints}
    frames = {}

    def frame(link):
        if link in frames:
            return frames[link]
        j = by_child.get(link)
        if j is None:
            frames[link] = np.eye(4)
        else:
            frames[link] = (frame(j.parent) @ _pose(j.xyz, j.rpy)
                            @ _motion(j, q.get(j.name, 0.0)))
        return frames[link]

    return {c.name: frame(c.link_name) @ _pose(c.visual_xyz, c.visual_rpy)
            for c in model.components}


def _relative(poses, ref):
    inv = np.linalg.inv(poses[ref])
    return {k: inv @ v for k, v in poses.items()}


def _get(base, path):
    with urllib.request.urlopen(base + path) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _urdf_joints(pkg):
    root = ET.parse(next((pkg / "urdf").glob("*.urdf"))).getroot()
    return sorted(j.get("name") for j in root.findall("joint"))


# ----------------------------------------------------------------- fixture
def _plan(text):
    """The leaf with the most movable rows above it, the movable row on
    that path closest to the root (a mimic master), and another movable
    row (its follower)."""
    from sw2robot.exporter.jointsdoc import JointsDoc

    doc = JointsDoc.parse(text)
    rows = [r for r in doc.rows() if r.parent is not None]
    up = {str(r.child): r for r in rows}
    best = None
    for r in rows:
        path, cur = [], str(r.child)
        while cur in up and len(path) <= len(rows):
            path.append(up[cur])
            cur = str(up[cur].parent)
        mov = [x for x in path if x.data.get("type") in MOVABLE]
        if best is None or len(mov) > len(best[1]):
            best = (str(r.child), mov)
    leaf, mov = best
    master = mov[-1] if mov else None
    others = [r for r in rows if r.data.get("type") in MOVABLE
              and master is not None and r.index != master.index]
    return leaf, master, (others[0] if others else None)


@pytest.fixture(scope="module", params=EXAMPLES, ids=lambda p: p.name)
def built(request, tmp_path_factory):
    """The example with a mimic follower added, built once."""
    from sw2robot.exporter.export import build
    from sw2robot.exporter.jointsdoc import JointsDoc

    ex = request.param
    pkg = tmp_path_factory.mktemp(ex.name) / ex.name
    (pkg / "meshes").mkdir(parents=True)
    shutil.copy(ex / "graph.json", pkg / "graph.json")
    for mesh in (ex / "meshes").iterdir():
        if mesh.is_file():
            shutil.copy(mesh, pkg / "meshes" / mesh.name)
    yml = pkg / f"{ex.name}.joints.yaml"
    text = (ex / yml.name).read_text(encoding="utf-8")
    leaf, master, follower = _plan(text)
    if master is not None and follower is not None:
        doc = JointsDoc.parse(text)
        model = _model(pkg, text)
        # the master's id as the model names it
        mid = next(j.name for j in model.joints
                   if j.child == str(master.child)
                   or j.name == master.key)
        doc.set_mimic(follower.index, mid, 0.5, 0.1)
        text = doc.text
    yml.write_text(text, encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), config_path=str(yml), check_geometry=False)
    return pkg, leaf


@pytest.fixture
def editor(built, tmp_path):
    from sw2robot.editor import webserver

    src, leaf = built
    pkg = tmp_path / src.name
    shutil.copytree(src, pkg)
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    httpd, port = webserver._bind_free_port(webserver._Handler, port)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        assert _get(base, f"/api/open?path={urllib.parse.quote(str(pkg))}"
                    )["mode"] == "cad"
        yield base, pkg, leaf
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


# ------------------------------------------------------------ make root
def test_make_root_keeps_every_joint(editor):
    from sw2robot.exporter import jointcfg

    base, pkg, leaf = editor
    yml = pkg / f"{pkg.name}.joints.yaml"
    before_txt = yml.read_text(encoding="utf-8")
    before = _model(pkg, before_txt)
    names_before = _urdf_joints(pkg)
    old_base = jointcfg.loads(before_txt)["base"]

    code, r = _post(base, "/api/set_base", {"link": leaf})
    assert code == 200, r
    assert r["flipped"] >= 1
    after_txt = yml.read_text(encoding="utf-8")
    after = _model(pkg, after_txt)
    assert jointcfg.validate(jointcfg.loads(after_txt)) == []

    # every joint of a row keeps its id, its `joint_names:` name and its
    # URDF name.  A part no row lists hangs off whatever the build attaches
    # it to, which a new root may change: such fixed joints are left out.
    jb = {j.name: j for j in before.joints}
    ja = {j.name: j for j in after.joints}
    ends = {str(e) for r in jointcfg.loads(before_txt)["joints"]
            for e in (r["parent"], r["child"])}
    for name in set(jb) ^ set(ja):
        j = jb.get(name) or ja.get(name)
        # no row made it (a row end naming an expanded sub-assembly keeps
        # its joint too)
        assert j.jtype == "fixed" and j.row is None, name
    assert after.joint_names == before.joint_names
    names_after = _urdf_joints(pkg)
    for name in set(jb) & set(ja):
        out = before.joint_names.get(name, name)
        assert out in names_before and out in names_after, name
    assert set(jb) & set(ja) >= {n for n, j in jb.items()
                                 if j.jtype in MOVABLE}

    # the sense of each joint, read from the motion itself: +1 when the
    # same value gives the same parts' poses, -1 when its negation does
    ref = next(c.name for c in before.components
               if c.link_name == before.base_link)
    listed = ({c.name for c in before.components if c.link_name in ends}
              | {ref})
    rest_b = _relative(_part_poses(before, {}), ref)
    rest_a = _relative(_part_poses(after, {}), ref)
    for k in rest_b:
        np.testing.assert_allclose(rest_a[k], rest_b[k], atol=1e-6)
    keep = {k for k in rest_b if k in listed}
    assert len(keep) > 1
    sense = {}
    free = [n for n, j in jb.items() if j.jtype in MOVABLE
            and not (j.mimic and j.mimic.get("joint") in jb)]
    followers = [n for n, j in jb.items() if j.mimic]
    assert [n for n, j in ja.items() if j.mimic] == followers
    assert len(free) < 2 or followers     # the fixture's mimic was built
    for n in free:
        pb = _relative(_part_poses(before, {n: 0.3}), ref)
        for s in (1.0, -1.0):
            pa = _relative(_part_poses(after, {n: 0.3 * s}), ref)
            if all(np.allclose(pa[k], pb[k], atol=1e-6) for k in keep):
                sense[n] = s
                break
        assert n in sense, f"{n}: no value of the reversed joint gives " \
                           "the same motion"
        # the range allows the same motion
        lo, up = sorted((sense[n] * jb[n].lower, sense[n] * jb[n].upper))
        assert (ja[n].lower, ja[n].upper) == pytest.approx((lo, up)), n
        assert ja[n].jtype == jb[n].jtype
    # the joints the response names now run the other way (one whose row
    # stores no range or mimic is converted without being named)
    out_name = {before.joint_names.get(n, n): n for n in sense}
    assert {out_name[x] for x in r["ranges_reversed"]} <= \
        {n for n, s in sense.items() if s < 0}

    # every part where it was at random values, followers included
    rng = np.random.default_rng(0)
    for _ in range(N_CONFIGS):
        q = {n: float(rng.uniform(-1.0, 1.0)) for n in free}
        pb = _relative(_part_poses(before, _values(before, q)), ref)
        pa = _relative(_part_poses(
            after, _values(after, {n: sense[n] * v for n, v in q.items()})),
            ref)
        for k in keep:
            np.testing.assert_allclose(pa[k], pb[k], atol=1e-6, err_msg=k)

    # re-rooting back restores the rows (pins removed, ranges back)
    code, r = _post(base, "/api/set_base", {"link": old_base})
    assert code == 200, r
    back = jointcfg.loads(yml.read_text(encoding="utf-8"))
    assert back["joints"] == jointcfg.loads(before_txt)["joints"]
    assert _urdf_joints(pkg) == names_before


def test_review_survives_make_root(editor):
    """``joint_reviewed:`` is keyed by joint id, so a re-root keeps it on
    its joint (it was keyed by the child, which a re-root changes)."""
    base, pkg, leaf = editor
    yml = pkg / f"{pkg.name}.joints.yaml"
    model = _model(pkg, yml.read_text(encoding="utf-8"))
    # the joint above the new root, reviewed through its child link
    j = next(j for j in model.joints
             if j.child == leaf or j.name.endswith("__" + leaf))
    jname = model.joint_names.get(j.name, j.name)
    urdf = ET.parse(next((pkg / "urdf").glob("*.urdf"))).getroot()
    joint = next(x for x in urdf.findall("joint") if x.get("name") == jname)
    code, r = _post(base, "/api/set_joint_reviewed",
                    {"link": joint.find("child").get("link"),
                     "reviewed": True})
    assert code == 200, r
    code, r = _post(base, "/api/set_base", {"link": leaf})
    assert code == 200, r
    urdf = ET.parse(next((pkg / "urdf").glob("*.urdf"))).getroot()
    joint = next(j for j in urdf.findall("joint") if j.get("name") == jname)
    # the joint now hangs the old parent off the new root
    links = _get(base, "/api/components")["links"]
    assert links[joint.find("child").get("link")]["joint_reviewed"] is True


# ----------------------------------------------------------- jointsdoc
@pytest.mark.parametrize("path", sorted(
    ROOT.glob("examples/*/*.joints.yaml")) + sorted(
    ROOT.glob("tests/golden/*.joints.yaml")), ids=lambda p: p.name)
def test_reverse_row_twice_is_byte_identical(path):
    from sw2robot.exporter.jointsdoc import JointsDoc

    text = path.read_text(encoding="utf-8")
    for row in JointsDoc.parse(text).rows():
        if row.parent is None:
            continue
        for follows in (False, True):
            doc = JointsDoc.parse(text)
            doc.reverse_row(row.index, axis_follows_child=follows)
            once = doc.data["joints"][row.index]
            assert (once["parent"], once["child"]) == (row.child, row.parent)
            assert once.get("name") == (row.name or row.key)
            doc.reverse_row(row.index, axis_follows_child=follows)
            assert doc.text == text


def test_reverse_row_converts_range_and_followers():
    from sw2robot.exporter.jointsdoc import JointsDoc

    text = ("joints:\n"
            "  - parent: a\n    child: b\n    type: revolute\n"
            "    lower: -0.5\n    upper: 1.5\n"
            "  - parent: b\n    child: c\n    type: revolute\n"
            "    mimic: {joint: a__b, multiplier: 2, offset: 0.25}\n"
            "  - parent: b\n    child: d\n    type: revolute\n"
            "    mimic: {joint: knee, multiplier: 3, offset: 0}\n"
            "joint_names:\n  a__b: knee\n")
    doc = JointsDoc.parse(text)
    assert doc.reverse_row(0) is True
    rows = doc.data["joints"]
    assert rows[0] == {"parent": "b", "child": "a", "name": "a__b",
                       "type": "revolute", "lower": -1.5, "upper": 0.5}
    # followers by id and by display name are re-signed, not repointed
    assert rows[1]["mimic"] == {"joint": "a__b", "multiplier": -2,
                                "offset": 0.25}
    assert rows[2]["mimic"]["multiplier"] == -3
    assert doc.data["joint_names"] == {"a__b": "knee"}

    # a limit mate's axis follows the child: nothing to convert
    doc = JointsDoc.parse(text)
    assert doc.reverse_row(0, axis_follows_child=True) is False
    assert doc.data["joints"][0]["lower"] == -0.5
    assert doc.data["joints"][1]["mimic"]["multiplier"] == 2


def test_reverse_row_keeps_an_own_name():
    from sw2robot.exporter.jointsdoc import JointsDoc

    text = "joints:\n  - parent: a\n    child: b\n    name: hinge\n"
    doc = JointsDoc.parse(text)
    doc.reverse_row(0)
    assert doc.data["joints"][0] == {"parent": "b", "child": "a",
                                     "name": "hinge"}


# ------------------------------------------------------------- resolver
def test_joint_index_rules():
    from sw2robot.exporter.jointref import JointIndex

    rows = [{"parent": "b", "child": "a"},                 # reversed a__b
            {"parent": "c", "child": "d", "name": "wrist"},
            {"parent": "d", "child": "e"}]
    index = JointIndex.from_rows(rows, {"b__a": "knee"})
    assert index.resolve("b__a") == ("b__a", None)
    key, note = index.resolve("a__b")
    assert key == "b__a" and "use 'b__a'" in note
    # the pair of a named row, either way round
    assert index.resolve("c__d")[0] == "wrist"
    assert index.resolve("d__c")[0] == "wrist"
    assert index.resolve("knee") == ("b__a", None)
    assert index.resolve("e")[0] is None
    assert index.resolve("e", by_child=True)[0] == "d__e"
    assert index.resolve("a__")[0] is None                  # no substring

    # two rows whose pairs both spell the reference: none, with a warning
    amb = JointIndex.from_rows([{"parent": "x", "child": "y", "name": "p"},
                                {"parent": "y", "child": "x", "name": "q"}])
    m = amb.match("x__y")
    assert m.key is None and m.how == "ambiguous" and "p, q" in m.note

    # a section: the id wins over its pair, an unknown key is kept
    lines = []
    out = index.resolve_map({"a__b": "old", "b__a": "new", "zz": "kept"},
                            "joint_names", report=lines.append,
                            keep_unknown=True)
    assert out == {"b__a": "new", "zz": "kept"}
    assert any("'a__b' is ignored" in x for x in lines)


def test_validate_reports_two_keys_for_one_joint():
    from sw2robot.exporter import jointcfg

    cfg = {"base": "b", "joints": [{"parent": "b", "child": "a"}],
           "joint_names": {"a__b": "knee", "b__a": "knee2"},
           "joint_reviewed": ["a", "b__a"]}
    problems = jointcfg.validate(cfg)
    assert any("joint_names" in p and "'b__a'" in p for p in problems)
    assert any("joint_reviewed" in p for p in problems)
    cfg["joint_names"] = {"a__b": "knee"}
    cfg["joint_reviewed"] = ["a"]
    # a mimic by the reversed pair names the joint
    cfg["joints"].append({"parent": "a", "child": "c",
                          "mimic": {"joint": "a__b"}})
    assert jointcfg.validate(cfg) == []


def test_reversed_pair_keeps_its_name_and_mimic(tmp_path, capsys):
    """A config reversed without a pin (by hand, or by an editor before
    the pin existed) keeps its ``joint_names:`` names and mimic masters:
    the old ``parent__child`` resolves to the row, with a note."""
    from sw2robot.exporter.jointsdoc import JointsDoc

    ex = ROOT / "examples" / "quadruped"
    text = (ex / "quadruped.joints.yaml").read_text(encoding="utf-8")
    doc = JointsDoc.parse(text)
    for row in [doc.row(child=c) for c in ("shin_1", "thigh_1")]:
        doc.swap_parent_child(row)
    doc.set_section("base", "shin_1")
    doc.set_mimic(doc.row(child="shin_3"), "thigh_1__shin_1", 0.5, 0.0)
    pkg = tmp_path / "quadruped"
    pkg.mkdir()
    shutil.copy(ex / "graph.json", pkg / "graph.json")
    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import GraphState
    model = build_model(GraphState.load(str(pkg / "graph.json")),
                        config=jointcfg.loads(doc.text))
    out = capsys.readouterr().out
    assert model.joint_names["shin_1__thigh_1"] == "front_left_knee"
    assert model.joint_names["thigh_1__body_1"] == "front_left_hip"
    assert "'thigh_1__shin_1' names the pair of joint 'shin_1__thigh_1'" \
        in out
    follower = next(j for j in model.joints if j.child == "shin_3")
    assert follower.mimic["joint"] == "shin_1__thigh_1"
    assert "mimics" not in out


# ------------------------------------------------------- limit-mate axis
def _slider_graph():
    from sw2robot.exporter.state import (
        ComponentState,
        GraphState,
        LimitJoint,
        MateEdge,
    )

    def comp(name, xyz):
        w = np.eye(4)
        w[:3, 3] = xyz
        return ComponentState(name=name, link_name=name,
                              world=[float(x) for x in w.flatten()],
                              fixed=name == "base")

    lj = LimitJoint(a="slider", b="base", type="prismatic",
                    axis_point=[0, 0, 0], axis_dir=[0, 1, 0],
                    lower=-0.05, upper=0.15)
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[comp("base", (0, 0, 0)), comp("slider", (0.1, 0, 0))],
        edges=[MateEdge(a="base", b="slider", types=["DISTANCE"],
                        axis_point=None, axis_dir=None, mates=None)],
        ground=["base"], limit_joints=[lj])


@pytest.mark.parametrize("given", [False, True])
def test_limit_mate_axis_follows_the_child(given):
    """A limit mate's axis is oriented for the child by the build, so a
    reversed row moves the same way at the same value: reverse_row leaves
    the range alone, and the motion is the same."""
    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.jointsdoc import JointsDoc
    from sw2robot.exporter.model import build_model

    rng = "    lower: -0.02\n    upper: 0.1\n" if given else ""
    text = ("base: base\njoints:\n  - parent: base\n    child: slider\n"
            "    type: prismatic\n" + rng)
    with contextlib.redirect_stdout(io.StringIO()):
        before = build_model(_slider_graph(), config=jointcfg.loads(text))
    (j,) = before.joints
    assert j.axis_follows_child
    doc = JointsDoc.parse(text)
    assert doc.reverse_row(0, axis_follows_child=True) is False
    doc.set_section("base", "slider")
    with contextlib.redirect_stdout(io.StringIO()):
        after = build_model(_slider_graph(), config=doc.data)
    (k,) = after.joints
    assert k.name == j.name == "base__slider"
    assert (k.lower, k.upper) == pytest.approx((j.lower, j.upper))
    for q in (j.lower, 0.03, j.upper):
        pb = _relative(_part_poses(before, {j.name: q}), "base")
        pa = _relative(_part_poses(after, {k.name: q}), "base")
        np.testing.assert_allclose(pa["slider"], pb["slider"], atol=1e-9)


def test_reverse_row_touches_only_its_row():
    """``reverse_row`` edits only the row and its followers."""
    from sw2robot.exporter.jointsdoc import JointsDoc

    text = ("# head\njoints:\n  - parent: a   # end\n    child: b\n"
            "  - parent: x\n    child: y\n")
    doc = JointsDoc.parse(text)
    data = copy.deepcopy(doc.data)
    doc.reverse_row(0)
    assert doc.text.startswith("# head\njoints:\n")
    assert doc.text.endswith("  - parent: x\n    child: y\n")
    assert doc.data["joints"][1] == data["joints"][1]


def test_pin_is_recognised_by_what_was_written():
    """A row end naming a sub-assembly the build expands binds to one of
    its parts, so the id worked out on the way back need not be the one
    pinned on the way there.  The pin carries a note and is removed by
    it, so the round trip still gives back the bytes."""
    from sw2robot.exporter.jointsdoc import PIN_NOTE, JointsDoc

    text = ("joints:\n  - parent: a\n    child: sub\n    type: fixed\n"
            "  - parent: b\n    child: c\n    name: c__b\n")
    doc = JointsDoc.parse(text)
    doc.reverse_row(0, key_of=lambda p, c: f"{p}__{c}__part_1"
                    if p == "a" else f"{p}__part_2__{c}")
    assert f"name: a__sub__part_1  {PIN_NOTE}\n" in doc.text
    assert doc.data["joints"][0]["name"] == "a__sub__part_1"
    doc.reverse_row(0, key_of=lambda p, c: f"{p}__{c}__part_2")
    assert doc.text == text
    # a name the user wrote is no pin: it stays
    doc.reverse_row(1)
    doc.reverse_row(1)
    assert doc.data["joints"][1]["name"] == "c__b"
