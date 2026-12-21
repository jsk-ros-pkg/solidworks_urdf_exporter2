"""Every editor endpoint that writes joints.yaml, on a copy of each checked-in
example package.

For each edit the saved file must (a) load with the strict loader and add no
validation problem, (b) read back as the original data with exactly the
expected change, and (c) keep every line outside the edited row / top-level
section byte for byte (comments, alignment and the other rows included).
"""

import copy
import json
import re
import shutil
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from sw2robot.exporter.jointcfg import SENSE_RANGES, turned_range
from sw2robot.exporter.names import package_names, rename_inverse

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted(p.parent for p in ROOT.glob("examples/*/*.joints.yaml")
                  if (p.parent / "graph.json").is_file())
MOVABLE = ("revolute", "prismatic")


# ------------------------------------------------------------------ server
@pytest.fixture(scope="module", params=EXAMPLES, ids=lambda p: p.name)
def built(request, tmp_path_factory):
    """The example built once with its own joints.yaml."""
    from sw2robot.exporter.export import build

    ex = request.param
    pkg = tmp_path_factory.mktemp(ex.name) / ex.name
    (pkg / "meshes").mkdir(parents=True)
    shutil.copy(ex / "graph.json", pkg / "graph.json")
    for mesh in (ex / "meshes").iterdir():
        if mesh.is_file():
            shutil.copy(mesh, pkg / "meshes" / mesh.name)
    yml = pkg / f"{ex.name}.joints.yaml"
    shutil.copy(ex / yml.name, yml)
    build(str(pkg), config_path=str(yml), check_geometry=False)
    return pkg


@pytest.fixture
def editor(built, tmp_path):
    from sw2robot.editor import webserver

    pkg = tmp_path / built.name
    shutil.copytree(built, pkg)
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
        yield _Ctx(base, pkg)
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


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


class _Ctx:
    """The package an editor serves, with the names the edits pick."""

    def __init__(self, base, pkg):
        from sw2robot.editor import webserver as w
        from sw2robot.exporter.jointsdoc import JointsDoc

        self.base, self.pkg = base, pkg
        self.yml = pkg / f"{pkg.name}.joints.yaml"
        text = self.text()
        doc = JointsDoc.parse(text)
        self.rows = doc.rows()
        self.cfg = doc.data
        movable = [r for r in self.rows if r.data.get("type") in MOVABLE]
        self.mov = movable[-1] if movable else None
        self.follower = next((r for r in movable if r is not self.mov), None)
        parents = {str(r.parent) for r in self.rows}
        leaves = [r for r in self.rows if str(r.child) not in parents]
        self.leaf = leaves[-1] if leaves else None
        urdf = ET.parse(pkg / "urdf" / f"{pkg.name}.urdf").getroot()
        self.urdf_links = [l.get("name") for l in urdf.findall("link")]
        self.urdf_joints = {j.find("child").get("link"): j.get("name")
                            for j in urdf.findall("joint")}
        self.root_link = w._urdf_root_link(str(pkg), f"urdf/{pkg.name}.urdf")
        self.inv = package_names(text, str(pkg)).link_row_refs

    def text(self):
        return self.yml.read_text(encoding="utf-8")

    def urdf_link(self, comp):
        """The served URDF link of the component ``comp``."""
        hit = [n for n in self.urdf_links if self.inv.get(n, n) == comp]
        return hit[0] if hit else None

    def urdf_joint(self, comp):
        """The served URDF joint whose child is the component ``comp``."""
        return self.urdf_joints.get(self.urdf_link(comp))


# ------------------------------------------------------------------ checks
def _problems(text, pkg):
    from sw2robot.editor import webserver as w
    from sw2robot.exporter import jointcfg

    known = w._urdf_joint_names(str(pkg / "urdf" / f"{pkg.name}.urdf"))
    return {ident for ident, _ in jointcfg.text_problems(text, known)}


def _outside(text, paths):
    """``text`` without the lines of ``paths`` (rows / top-level keys) and
    without a column-0 ``# key:`` line of such a key (the template's
    commented-out entries an edit may take over)."""
    from sw2robot.exporter.jointsdoc import JointsDoc

    doc = JointsDoc.parse(text)
    lines = text.splitlines(keepends=True)
    drop = set()
    for p in paths:
        if doc.has(p):
            first, last = doc.line_span(p)
            drop.update(range(first, last + 1))
    keys = [p[0] for p in paths if len(p) == 1]
    for i, ln in enumerate(lines):
        if any(re.match(r"#\s*" + re.escape(k) + r"\s*:", ln) for k in keys):
            drop.add(i)
    return "".join(ln for i, ln in enumerate(lines) if i not in drop)


def _check(ctx, before, expect, paths):
    """Assert (a), (b) and (c) for the file now on disk."""
    from sw2robot.exporter import jointcfg

    after = ctx.text()
    cfg = jointcfg.loads(after)                          # (a) strict load
    assert _problems(after, ctx.pkg) <= _problems(before, ctx.pkg)
    assert cfg == expect                                 # (b)
    assert _outside(after, paths) == _outside(before, paths)   # (c)
    return after


def _row_path(row):
    return ("joints", row.index)


def _run(ctx, path, body, change, paths, ok=200):
    """POST ``body`` and check the file against ``change(expected cfg)``."""
    before = ctx.text()
    expect = copy.deepcopy(ctx.cfg)
    code, resp = _post(ctx.base, path, body)
    assert code == ok, resp
    change(expect, resp)
    _check(ctx, before, expect, paths)
    return resp


def _need(*things):
    if not all(t is not None for t in things):
        pytest.skip("the example has no such row / link")


def _drop_from(lst_owner, key, name):
    lst = [x for x in lst_owner.get(key) or [] if x != name]
    if lst:
        lst_owner[key] = lst
    else:
        lst_owner.pop(key, None)


def _add_to(owner, key, name):
    lst = [x for x in owner.get(key) or [] if x != name]
    owner[key] = [*lst, name]


def _reverse_row(cfg, i, followers=()):
    """``cfg`` with row ``i`` stored for ``-q`` (see
    JointsDoc.reverse_sense)."""
    row = cfg["joints"][i]
    if "lower" in row and "upper" in row:
        row["lower"], row["upper"] = -row["upper"], -row["lower"]
    for key, pair in SENSE_RANGES:
        if isinstance(row.get(key), dict):
            row[key] = turned_range(row[key], pair)
    m = row.get("mimic")
    if isinstance(m, dict):
        for k in ("multiplier", "offset"):
            if k in m:
                m[k] = -m[k]
        if "poly" in m:
            m["poly"] = [-c for c in m["poly"]]
    for f in followers:
        fm = cfg["joints"][f]["mimic"]
        fm["multiplier"] = -fm["multiplier"]
        if "poly" in fm:
            n = len(fm["poly"])
            fm["poly"] = [-c if (n - 1 - k) % 2 else c
                          for k, c in enumerate(fm["poly"])]


# ------------------------------------------------------------- row edits
def test_set_limits(editor):
    ctx = editor
    _need(ctx.mov)
    i = ctx.mov.index

    def change(cfg, _r):
        cfg["joints"][i].update(lower=-0.25, upper=0.75)
    _run(ctx, "/api/set_limits",
         {"limits": [{"child": ctx.mov.child, "lower": -0.25,
                      "upper": 0.75}]}, change, [_row_path(ctx.mov)])


def test_set_limits_continuous(editor):
    ctx = editor
    _need(ctx.mov)
    i = ctx.mov.index

    def change(cfg, _r):
        cfg["joints"][i]["type"] = "continuous"
        cfg["joints"][i].pop("lower", None)
        cfg["joints"][i].pop("upper", None)
    _run(ctx, "/api/set_limits",
         {"limits": [{"child": ctx.mov.child, "continuous": True}]},
         change, [_row_path(ctx.mov)])


def test_set_physics(editor):
    ctx = editor
    _need(ctx.mov)
    i = ctx.mov.index

    def change(cfg, _r):
        row = cfg["joints"][i]
        for k in ("safety_controller", "calibration"):
            row.pop(k, None)
        row.update(effort=3, velocity=1.5, dynamics={"damping": 0.2})
    _run(ctx, "/api/set_physics",
         {"physics": [{"child": ctx.mov.child, "effort": 3,
                       "velocity": 1.5, "damping": 0.2}]},
         change, [_row_path(ctx.mov)])


def test_set_axis(editor):

    ctx = editor
    _need(ctx.mov, ctx.urdf_joint(ctx.mov.child))
    i = ctx.mov.index
    jn = ctx.urdf_joint(ctx.mov.child)
    names = {jn, package_names(ctx.text()).joint_key(jn)}
    followers = [r.index for r in ctx.rows if r.index != i
                 and isinstance(r.data.get("mimic"), dict)
                 and r.data["mimic"].get("joint") in names]

    def change(cfg, _r):
        _reverse_row(cfg, i, followers)
        if cfg["joints"][i].pop("flip_axis", None) is not True:
            cfg["joints"][i]["flip_axis"] = True
    _run(ctx, "/api/set_axis", {"joints": [jn]}, change,
         [("joints", k) for k in (i, *followers)])


def test_set_types_fixed_and_mass_only(editor):
    ctx = editor
    _need(ctx.mov, ctx.leaf)
    i, j = ctx.mov.index, ctx.leaf.index

    def change(cfg, _r):
        cfg["joints"][i]["type"] = "fixed"
        cfg["joints"][j]["type"] = "fixed"
        _drop_from(cfg, "mass_only", ctx.mov.child)
        if i != j:
            _add_to(cfg, "mass_only", ctx.leaf.child)
    changes = [{"child": ctx.mov.child, "type": "fixed", "name": "a"}]
    if i != j:
        changes.append({"child": ctx.leaf.child, "type": "mass_only",
                        "name": "b"})
    _run(ctx, "/api/set_types", {"changes": changes}, change,
         [("joints", i), ("joints", j), ("mass_only",)])


def test_set_mimic_and_clear(editor):
    ctx = editor
    _need(ctx.mov, ctx.follower)
    f = ctx.follower.index

    def change(cfg, _r):
        cfg["joints"][f]["mimic"] = {"joint": ctx.mov.key,
                                     "multiplier": 0.5, "offset": 0.1}
    _run(ctx, "/api/set_mimic",
         {"changes": [{"child": ctx.follower.child, "master": ctx.mov.key,
                       "multiplier": 0.5, "offset": 0.1}]},
         change, [_row_path(ctx.follower)])
    before = ctx.text()
    code, resp = _post(ctx.base, "/api/set_mimic",
                       {"changes": [{"child": ctx.follower.child,
                                     "clear": True}]})
    assert code == 200, resp
    expect = copy.deepcopy(ctx.cfg)
    expect["joints"][f].pop("mimic", None)
    _check(ctx, before, expect, [_row_path(ctx.follower)])


def test_set_base(editor):
    ctx = editor
    old = ctx.cfg.get("base")
    row = next((r for r in ctx.rows if str(r.parent) == str(old)
                and "parent" in r.data), None)
    _need(row)
    i = row.index

    def change(cfg, resp):
        cfg["base"] = row.child
        cfg["joints"][i]["parent"], cfg["joints"][i]["child"] = \
            row.child, row.parent
        # the joint keeps its id: pinned with `name:`
        cfg["joints"][i].setdefault("name", row.key)
        for k in ("root_rpy", "root_xyz", "root_z_offset"):
            cfg.pop(k, None)
        if resp["ranges_reversed"]:
            _reverse_row(cfg, i)
        assert not resp["variant_root_settings_dropped"]
    _run(ctx, "/api/set_base", {"link": row.child}, change,
         [("base",), _row_path(row), ("root_rpy",), ("root_xyz",),
          ("root_z_offset",)])


# ---------------------------------------------------------- section edits
def test_set_root_pose(editor):
    import numpy as np

    from sw2robot.exporter import jointcfg

    ctx = editor
    before = ctx.text()
    code, resp = _post(ctx.base, "/api/set_root_pose",
                       {"absolute": {"rpy": [0, 0, 0.5],
                                     "xyz": [0.1, 0, 0]}})
    assert code == 200, resp
    cfg = jointcfg.loads(ctx.text())
    assert np.allclose(cfg["root_rpy"], [0, 0, 0.5], atol=1e-6)
    assert np.allclose(cfg["root_xyz"], [0.1, 0, 0], atol=1e-6)
    expect = copy.deepcopy(ctx.cfg)
    expect.pop("root_z_offset", None)
    expect.update(root_rpy=cfg["root_rpy"], root_xyz=cfg["root_xyz"])
    _check(ctx, before, expect,
           [("root_rpy",), ("root_xyz",), ("root_z_offset",)])


def test_set_sw2urdf_mode(editor):
    _run(editor, "/api/set_sw2urdf_mode", {"mode": "off"},
         lambda cfg, _r: cfg.update(sw2urdf_config="off"),
         [("sw2urdf_config",)])


@pytest.mark.parametrize("path,body,key", [
    ("/api/set_exclude", {"name": None}, "exclude"),
    ("/api/set_mass_reviewed", {"link": None, "reviewed": True},
     "mass_reviewed"),
    ("/api/set_joint_reviewed", {"link": None, "reviewed": True},
     "joint_reviewed"),
    ("/api/set_mass_only", {"link": None, "on": True}, "mass_only"),
    ("/api/set_frame_only", {"link": None, "on": True}, "frame_only"),
])
def test_list_toggles(editor, path, body, key):
    ctx = editor
    _need(ctx.leaf)
    comp = ctx.leaf.child
    body = {k: (comp if v is None else v) for k, v in body.items()}
    # joint_reviewed is keyed by the joint id (the URDF joint name before a
    # `joint_names:` rename), the others by the link
    entry = comp
    if key == "joint_reviewed":
        jname = ctx.urdf_joints[ctx.urdf_link(comp)]
        renamed = {v: k for k, v in (ctx.cfg.get("joint_names") or {}).items()}
        entry = renamed.get(jname, jname)
    _run(ctx, path, body, lambda cfg, _r: _add_to(cfg, key, entry), [(key,)])


def test_set_material_and_mass(editor):
    ctx = editor
    _need(ctx.leaf)
    comp = ctx.leaf.child

    def material(cfg, _r):
        cfg.setdefault("densities", {})[comp] = 1234.5
        if comp in (cfg.get("masses") or {}):
            del cfg["masses"][comp]
            if not cfg["masses"]:
                del cfg["masses"]
    _run(ctx, "/api/set_material", {"link": comp, "density": 1234.5},
         material, [("densities",), ("masses",)])
    ctx.cfg = copy.deepcopy(ctx.cfg)
    material(ctx.cfg, None)

    def mass(cfg, _r):
        cfg.setdefault("masses", {})[comp] = 0.123456789
        del cfg["densities"][comp]
        if not cfg["densities"]:
            del cfg["densities"]
    _run(ctx, "/api/set_masses", {"link": comp, "mass": 0.123456789},
         mass, [("densities",), ("masses",)])


def test_set_color(editor):
    ctx = editor
    _need(ctx.leaf)
    comp = ctx.leaf.child
    _run(ctx, "/api/set_color", {"link": comp, "color": "#12AB34"},
         lambda cfg, _r: cfg.setdefault("colors", {}).update(
             {comp: "#12ab34"}), [("colors",)])


def test_set_collision(editor):
    ctx = editor
    _need(ctx.leaf, ctx.urdf_link(ctx.leaf.child))

    def change(cfg, resp):
        cfg.setdefault("collision", {})[resp["key"]] = resp["entry"]
    resp = _run(ctx, "/api/set_collision",
                {"link": ctx.urdf_link(ctx.leaf.child),
                 "entry": {"mode": "hull"}}, change, [("collision",)])
    assert resp["entry"]["mode"] == "hull" and resp["changed"]


def test_add_and_remove_port(editor):
    ctx = editor
    _need(ctx.leaf)
    comp = ctx.leaf.child
    n = len(ctx.cfg.get("ports") or [])

    def add(cfg, _r):
        cfg.setdefault("ports", []).append(
            {"parent": comp, "xyz": [0, 0, 0.01], "rpy": [0, 0, 0]})
    _run(ctx, "/api/add_port", {"link": comp, "xyz": [0, 0, 0.01],
                                "zdir": [0, 0, 1]}, add, [("ports",)])
    added = ctx.text()
    name = "dummy_link" if n == 0 else f"dummy_link{n + 1}"
    code, resp = _post(ctx.base, "/api/remove_port", {"name": name})
    assert code == 200, resp
    _check(ctx, added, copy.deepcopy(ctx.cfg), [("ports",)])


def test_mirror_limb_on_and_off(editor):
    ctx = editor
    _need(ctx.leaf)
    comp = ctx.leaf.child
    before = ctx.text()
    code, resp = _post(ctx.base, "/api/set_mirror_limb",
                       {"link": comp, "on": True, "plane": "xz",
                        "prefix": "mirrored_"})
    if code != 200:
        # the build refused the limb: the file was rolled back
        assert code == 400, resp
        assert ctx.text() == before
        return
    expect = copy.deepcopy(ctx.cfg)
    expect.setdefault("mirror_limbs", []).append(
        {"root": comp, "plane": "xz", "prefix": "mirrored_"})
    _check(ctx, before, expect, [("mirror_limbs",)])
    code, resp = _post(ctx.base, "/api/set_mirror_limb",
                       {"link": comp, "on": False})
    assert code == 200, resp
    assert ctx.text() == before


# ---------------------------------------------------------------- names
def test_rename_link_and_joint(editor):
    from sw2robot.editor import webserver as w

    ctx = editor
    _need(ctx.leaf, ctx.urdf_link(ctx.leaf.child), ctx.mov,
          ctx.urdf_joint(ctx.mov.child))
    old = ctx.urdf_link(ctx.leaf.child)
    key = rename_inverse(w._read_cfg(ctx.text()), "link_names").get(old, old)
    _run(ctx, "/api/rename", {"kind": "link", "old": old,
                              "new": "renamed_link"},
         lambda cfg, _r: cfg.setdefault("link_names", {}).update(
             {key: "renamed_link"}), [("link_names",)])
    ctx.cfg.setdefault("link_names", {})[key] = "renamed_link"
    old = ctx.urdf_joint(ctx.mov.child)
    key = package_names(ctx.text()).joint_key(old)
    _run(ctx, "/api/rename", {"kind": "joint", "old": old,
                              "new": "renamed_joint"},
         lambda cfg, _r: cfg.setdefault("joint_names", {}).update(
             {key: "renamed_joint"}), [("joint_names",)])


def test_rename_root_link(editor):
    ctx = editor
    _run(ctx, "/api/rename", {"kind": "link", "old": ctx.root_link,
                              "new": "renamed_root"},
         lambda cfg, _r: cfg.update(root_link_name="renamed_root"),
         [("root_link_name",)])


def test_reset_one_name_and_all_names(editor):
    from sw2robot.editor import webserver as w

    ctx = editor
    names = ctx.cfg.get("link_names") or {}
    comp = next(iter(names), None)
    _need(comp, ctx.urdf_link(comp))
    old = ctx.urdf_link(comp)
    key = rename_inverse(w._read_cfg(ctx.text()), "link_names").get(old, old)

    def change(cfg, _r):
        del cfg["link_names"][key]
        if not cfg["link_names"]:
            del cfg["link_names"]
    _run(ctx, "/api/rename", {"kind": "link", "old": old, "new": ""},
         change, [("link_names",)])
    change(ctx.cfg, None)

    def change_all(cfg, _r):
        cfg.pop("link_names", None)
        cfg.pop("joint_names", None)
    _run(ctx, "/api/reset_names", {}, change_all,
         [("link_names",), ("joint_names",)])


# ------------------------------------------------------------- variants
def test_variant_subassembly_mode(editor):
    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.variant import LEGACY_KEYS

    ctx = editor
    payload = _get(ctx.base, "/api/subassemblies")
    rows = payload.get("subassemblies") or []
    _need(rows[0] if rows else None)
    name = rows[0]["name"]
    mode = "no_expand" if rows[0]["expanded"] else "expand"
    before = ctx.text()
    code, resp = _post(ctx.base, "/api/set_subassembly_mode",
                       {"name": name, "mode": mode})
    assert code == 200, resp
    cfg = jointcfg.loads(ctx.text())
    variant = cfg["variants"][payload["variant"]]
    assert variant["subassemblies"][name] == mode
    expect = copy.deepcopy(ctx.cfg)
    for k in LEGACY_KEYS:
        expect.pop(k, None)
    expect["variants"] = cfg["variants"]       # checked just above
    _check(ctx, before, expect, [("variants",)]
           + [(k,) for k in LEGACY_KEYS])


def _served_types(ctx):
    urdf = ET.parse(ctx.pkg / "urdf" / f"{ctx.pkg.name}.urdf").getroot()
    return {j.find("child").get("link"): (j.get("name"), j.get("type"))
            for j in urdf.findall("joint")}


def _refused_unchanged(ctx, path, body, joint, jtype):
    urdf = ctx.pkg / "urdf" / f"{ctx.pkg.name}.urdf"
    text, served = ctx.yml.read_bytes(), urdf.read_bytes()
    code, reply = _post(ctx.base, path, body)
    assert code == 409, reply
    assert f"'{joint}' is {jtype}" in reply["error"], reply
    assert ctx.yml.read_bytes() == text
    assert urdf.read_bytes() == served


def test_set_physics_on_a_fixed_joint_is_refused(editor):
    """A fixed joint has no actuator: the fields would sit in its row and
    nowhere in the URDF."""
    ctx = editor
    fixed = [(c, n) for c, (n, t) in _served_types(ctx).items()
             if t == "fixed"]
    _need(fixed[0] if fixed else None)
    child, joint = fixed[0]
    _refused_unchanged(ctx, "/api/set_physics", {"physics": [
        {"child": child, "effort": 3, "damping": 0.2}]}, joint, "fixed")


def test_set_limits_on_a_continuous_joint_is_refused(editor):
    """A continuous joint has no range: the values would sit in its row and
    nowhere in the URDF.  Making it continuous (the flag) still works."""
    ctx = editor
    _need(ctx.mov)
    child = ctx.urdf_link(str(ctx.mov.child))
    joint = _served_types(ctx)[child][0]
    code, reply = _post(ctx.base, "/api/set_limits", {"limits": [
        {"child": child, "continuous": True}]})
    assert code == 200 and reply["applied"] == [child], reply
    _refused_unchanged(ctx, "/api/set_limits", {"limits": [
        {"child": child, "lower": -0.5, "upper": 0.5}]}, joint,
        "continuous")
