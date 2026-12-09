"""Invariants of joints.yaml, the build and the editor, on every checked-in
example package.

Each example is copied to a temporary directory, built with its own
joints.yaml and served by the editor.  The checks:

* Per-link keys: every per-link entry resolves to exactly one link without
  a warning; every URDF link carries a unique ``key=`` stamp, and the stamps
  are the link names of the model's components.
* Colour and mass: a colour set through the editor on a link reaches exactly
  that link's blocks in the ROS (also with ``merge_fixed``) and MuJoCo
  exports and is read back under the link's viewer name; a target mass
  changes only that link's inertial.
* Editor edit sequences (fixed seeds): after each edit joints.yaml loads
  strictly and validates, the editor shows the value just set after a
  reload, the served URDF agrees with a fresh build of the file, and an edit
  that should not change the kinematics (a rename, a colour, a mass, a
  review flag, a limit) leaves every link's world pose unchanged at random
  joint values; a flip only reverses that joint's value.
* Make root keeps every part's pose for the same physical joint motion
  (values mapped by the pair of links a joint connects, the sign by its
  axis) and keeps the joints' and links' display names.
* Flipping a joint twice gives back joints.yaml and the served URDF byte
  for byte; making a link root and back gives back joints.yaml byte for
  byte.

Where an edit sequence meets a known editor bug, the edit avoids that case
and a test of its own, marked ``xfail(strict=True)``, covers it.

That every checked-in joints.yaml loads strictly and validates clean is
``tests/test_jointcfg_strict.py::test_checked_in_files_load_strictly_and_
validate_clean``.
"""

import contextlib
import io
import json
import shutil
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted(p.parent for p in ROOT.glob("examples/*/*.joints.yaml")
                  if (p.parent / "graph.json").is_file())
MOVABLE = ("revolute", "prismatic", "continuous")
# the per-link sections and references of joints.yaml (see linkref)
LINK_MAPS = ("colors", "materials", "densities", "masses", "collision")
LINK_LISTS = ("mass_only", "frame_only", "mass_reviewed")
ATOL = 1e-6


# ------------------------------------------------------------------ package
def _copy_example(src, dst):
    """Copy what a build reads from the example ``src`` into ``dst``.

    Parameters
    ----------
    src : pathlib.Path
        The example directory.
    dst : pathlib.Path
        The package directory to create.
    """
    (dst / "meshes").mkdir(parents=True)
    shutil.copy(src / "graph.json", dst / "graph.json")
    for mesh in (src / "meshes").iterdir():
        if mesh.is_file():
            shutil.copy(mesh, dst / "meshes" / mesh.name)
    shutil.copy(src / f"{src.name}.joints.yaml",
                dst / f"{dst.name}.joints.yaml")


def _build(pkg, yml=None):
    """Build ``pkg`` with its joints.yaml (or ``yml``); return the log.

    Parameters
    ----------
    pkg : pathlib.Path
    yml : pathlib.Path, optional

    Returns
    -------
    str
        What the build printed.
    """
    from sw2robot.exporter.export import build

    yml = yml or pkg / f"{pkg.name}.joints.yaml"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        build(str(pkg), config_path=str(yml), check_geometry=False)
    return out.getvalue()


@pytest.fixture(scope="module", params=EXAMPLES, ids=lambda p: p.name)
def built(request, tmp_path_factory):
    """The example built once with its own joints.yaml."""
    ex = request.param
    pkg = tmp_path_factory.mktemp(ex.name) / ex.name
    _copy_example(ex, pkg)
    log = _build(pkg)
    return pkg, log


@pytest.fixture
def pkg(built, tmp_path):
    """A private copy of the built example."""
    out = tmp_path / built[0].name
    shutil.copytree(built[0], out)
    return out


# ------------------------------------------------------------------- server
@contextlib.contextmanager
def _serve(pkg):
    """Serve ``pkg`` with the editor; yield its base URL.

    The viewer's background mesh conversion is left out: no check here
    reads it, and each open would start it again.
    """
    from unittest import mock

    from sw2robot.editor import webserver

    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    httpd, port = webserver._bind_free_port(webserver._Handler, port)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with mock.patch.object(webserver, "_preconvert_meshes",
                               lambda _pkg: None):
            _open(base, pkg)
            yield base
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


def _open(base, pkg):
    """(Re)open ``pkg`` in the editor at ``base``, as a page reload does."""
    reply = _get(base, f"/api/open?path={urllib.parse.quote(str(pkg))}")
    assert reply["mode"] == "cad", reply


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


def _ok(base, path, body):
    code, reply = _post(base, path, body)
    assert code == 200, (path, body, reply)
    return reply


# --------------------------------------------------------------------- URDF
def _parse(text_or_path):
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    if isinstance(text_or_path, Path):
        return ET.parse(text_or_path, parser=parser).getroot()
    return ET.fromstring(text_or_path, parser=parser)


def _rpy(rpy):
    """The rotation matrix of URDF ``rpy`` (fixed axes X, then Y, then Z).

    Parameters
    ----------
    rpy : sequence of float

    Returns
    -------
    numpy.ndarray
        3x3.
    """
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p), np.sin(p),
                              np.cos(y), np.sin(y))
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _origin(elem):
    """The 4x4 pose of an ``<origin>`` element (identity when absent)."""
    m = np.eye(4)
    if elem is None:
        return m
    m[:3, :3] = _rpy([float(v) for v in
                      elem.get("rpy", "0 0 0").split()])
    m[:3, 3] = [float(v) for v in elem.get("xyz", "0 0 0").split()]
    return m


def _vec(elem, attr, default):
    if elem is None or elem.get(attr) is None:
        return default
    return np.array([float(v) for v in elem.get(attr).split()])


def _num(elem, attr):
    if elem is None or elem.get(attr) is None:
        return None
    return float(elem.get(attr))


@dataclass
class Joint:
    """One URDF joint, its ends named by the links' canonical keys."""

    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float = None
    upper: float = None
    effort: float = None
    velocity: float = None
    damping: float = None
    mimic: tuple = None          # (master joint name, multiplier, offset)

    @property
    def ident(self):
        """The joint's identity: the unordered pair of link keys."""
        return frozenset((self.parent, self.child))


@dataclass
class Model:
    """What the invariants read from a URDF, by canonical link key."""

    names: dict                      # {key: URDF link name}
    joints: dict                     # {ident: Joint}
    visuals: dict                    # {key: number of <visual> blocks}
    inertials: dict                  # {key: tuple or None}
    keyed: list = field(default_factory=list)   # the key= stamps, in order
    parts: dict = field(default_factory=dict)   # {key: first visual origin}

    @property
    def root(self):
        children = {j.child for j in self.joints.values()}
        return next(k for k in self.names if k not in children)

    def by_name(self, name):
        return next(j for j in self.joints.values() if j.name == name)

    def by_child(self, key):
        return next((j for j in self.joints.values() if j.child == key),
                    None)

    def movable(self):
        return [j for j in self.joints.values() if j.type in MOVABLE]


def _model(urdf):
    """Read a URDF (a path or its text) into a :class:`Model`.

    Parameters
    ----------
    urdf : pathlib.Path or str

    Returns
    -------
    Model
    """
    from sw2robot.exporter.linkref import link_key
    from sw2robot.exporter.pbr import provenance

    root = _parse(urdf)
    names, visuals, inertials, keyed, parts = {}, {}, {}, [], {}
    key_of = {}
    for link in root.findall("link"):
        key = link_key(link)
        if "key" in provenance(link):
            keyed.append(key)
        key_of[link.get("name")] = key
        names[key] = link.get("name")
        visuals[key] = len(link.findall("visual"))
        if visuals[key]:
            parts[key] = _origin(link.find("visual/origin"))
        inert = link.find("inertial")
        if inert is None:
            inertials[key] = None
        else:
            ii = inert.find("inertia")
            inertials[key] = (
                _num(inert.find("mass"), "value"),
                *_origin(inert.find("origin")).ravel(),
                *(float(ii.get(k)) for k in ("ixx", "ixy", "ixz", "iyy",
                                              "iyz", "izz")))
    joints = {}
    for j in root.findall("joint"):
        lim, dyn, mim = j.find("limit"), j.find("dynamics"), j.find("mimic")
        mimic = None
        if mim is not None:
            mult, off = _num(mim, "multiplier"), _num(mim, "offset")
            mimic = (mim.get("joint"), 1.0 if mult is None else mult,
                     0.0 if off is None else off)
        joint = Joint(
            name=j.get("name"), type=j.get("type"),
            parent=key_of[j.find("parent").get("link")],
            child=key_of[j.find("child").get("link")],
            origin=_origin(j.find("origin")),
            axis=_vec(j.find("axis"), "xyz", np.array([1.0, 0, 0])),
            lower=_num(lim, "lower"), upper=_num(lim, "upper"),
            effort=_num(lim, "effort"), velocity=_num(lim, "velocity"),
            damping=_num(dyn, "damping"), mimic=mimic)
        joints[joint.ident] = joint
    return Model(names, joints, visuals, inertials, keyed, parts)


def _urdf_path(pkg):
    return pkg / "urdf" / f"{pkg.name}.urdf"


def _served(pkg):
    return _model(_urdf_path(pkg))


# ----------------------------------------------------------------------- FK
def _rotation(axis, q):
    """Rotation by ``q`` about the unit ``axis`` (Rodrigues)."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * k + (1 - np.cos(q)) * k @ k


def _values(model, q):
    """Every joint's value, the mimic followers' from their masters.

    Parameters
    ----------
    model : Model
    q : dict
        ``{ident: value}`` of the independent joints; absent ones are 0.

    Returns
    -------
    dict
        ``{joint name: value}``.
    """
    by_name = {j.name: j for j in model.joints.values()}
    out = {}

    def value(j, depth=0):
        if j.name in out:
            return out[j.name]
        if j.mimic is not None and j.mimic[0] in by_name and depth < 32:
            master, mult, off = j.mimic
            v = mult * value(by_name[master], depth + 1) + off
        else:
            v = q.get(j.ident, 0.0)
        out[j.name] = v
        return v

    for j in model.joints.values():
        value(j)
    return out


def _fk(model, q):
    """World pose of every link, keyed by canonical key.

    Parameters
    ----------
    model : Model
    q : dict
        ``{ident: value}`` of the independent joints.

    Returns
    -------
    dict
        ``{key: 4x4 numpy.ndarray}``, the root at the identity.
    """
    values = _values(model, q)
    below = {}
    for j in model.joints.values():
        below.setdefault(j.parent, []).append(j)
    world = {model.root: np.eye(4)}
    stack = [model.root]
    while stack:
        parent = stack.pop()
        for j in below.get(parent, []):
            motion = np.eye(4)
            v = values[j.name]
            if j.type in ("revolute", "continuous"):
                motion[:3, :3] = _rotation(j.axis, v)
            elif j.type == "prismatic":
                motion[:3, 3] = j.axis / np.linalg.norm(j.axis) * v
            world[j.child] = world[parent] @ j.origin @ motion
            stack.append(j.child)
    return world


def _relative(world, ref):
    inv = np.linalg.inv(world[ref])
    return {k: inv @ m for k, m in world.items()}


def _part_poses(model, world, ref):
    """The pose of each link's part (its first visual), relative to the part
    of the link ``ref``.

    A Make root moves the link frames with the tree (a link's frame sits at
    its parent joint), but not the parts.

    Parameters
    ----------
    model : Model
    world : dict
        :func:`_fk` of ``model``.
    ref : str
        A link key with a visual.

    Returns
    -------
    dict
        ``{key: 4x4}``.
    """
    poses = {k: world[k] @ m for k, m in model.parts.items()}
    return _relative(poses, ref)


def _random_q(model, rng):
    """Random values of the independent movable joints, within limits.

    Parameters
    ----------
    model : Model
    rng : numpy.random.Generator

    Returns
    -------
    dict
        ``{ident: value}``.
    """
    q = {}
    for j in model.movable():
        if j.mimic is not None:
            continue
        lo, hi = j.lower, j.upper
        if j.type == "continuous" or lo is None or hi is None or lo >= hi:
            lo, hi = -np.pi, np.pi
        q[j.ident] = float(rng.uniform(lo, hi))
    return q


def _assert_same_poses(a, b, what):
    assert set(a) == set(b), (what, sorted(set(a) ^ set(b)))
    keys = sorted(a)
    diff = np.abs(np.array([a[k] for k in keys])
                  - np.array([b[k] for k in keys])).max(axis=(1, 2))
    moved = [k for k, d in zip(keys, diff) if d > ATOL]
    assert not moved, (what, moved, b[moved[0]], a[moved[0]])


def _assert_same_kinematics(before, after, seed, sign=None, n=3):
    """The same link world poses at ``n`` random joint values.

    Parameters
    ----------
    before, after : Model
    seed : int
    sign : dict, optional
        ``{ident: -1}`` for a joint whose value runs the other way in
        ``after``.
    n : int
    """
    sign = sign or {}
    rng = np.random.default_rng(seed)
    for _ in range(n):
        q = _random_q(before, rng)
        q_after = {i: sign.get(i, 1) * v for i, v in q.items()}
        _assert_same_poses(_fk(before, q), _fk(after, q_after),
                           f"q={q}")


# ------------------------------------------------------------ links & keys
def _model_link_names(pkg):
    """The link names of the components of the model the build makes.

    Parameters
    ----------
    pkg : pathlib.Path

    Returns
    -------
    set of str
    """
    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import GraphState

    graph = GraphState.load(str(pkg / "graph.json"))
    cfg = jointcfg.load(str(pkg / f"{pkg.name}.joints.yaml"))
    with contextlib.redirect_stdout(io.StringIO()):
        model = build_model(graph, config=cfg,
                            meshes_dir=str(pkg / "meshes"))
    return {c.link_name for c in model.components}


def _port_links(pkg):
    """URDF names of the port links (written without a key stamp)."""
    from sw2robot.exporter import jointcfg

    cfg = jointcfg.load(str(pkg / f"{pkg.name}.joints.yaml")) or {}
    if not cfg.get("ports"):
        return set()
    root = _parse(_urdf_path(pkg))
    return {link.get("name") for link in root.findall("link")
            if link.get("name").startswith("dummy_link")}


def _link_refs(cfg):
    """``[(section, ref)]`` of every per-link entry of a joint config."""
    refs = []
    for sec in LINK_MAPS:
        refs += [(sec, k) for k in (cfg.get(sec) or {})]
    for sec in LINK_LISTS:
        refs += [(sec, k) for k in (cfg.get(sec) or [])]
    refs += [("ports", p["parent"]) for p in cfg.get("ports") or []
             if isinstance(p, dict) and p.get("parent")]
    for m in cfg.get("mirror_limbs") or []:
        refs += [("mirror_limbs", m[k]) for k in ("root", "attach_to")
                 if isinstance(m, dict) and m.get(k)]
    refs += [("gazebo_sensors", s["link"])
             for s in cfg.get("gazebo_sensors") or []
             if isinstance(s, dict) and s.get("link")]
    return refs


def _assert_link_keys(pkg, log, links=None):
    """Every per-link entry of ``pkg``'s joints.yaml names one link, its
    build ``log`` warns about none, and the URDF links carry unique key
    stamps that are the model's link names (``links``, computed when not
    given)."""
    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.linkref import LinkIndex

    cfg = jointcfg.load(str(pkg / f"{pkg.name}.joints.yaml")) or {}
    index = LinkIndex.from_urdf_file(str(_urdf_path(pkg)),
                                     str(pkg / "graph.json"))
    for sec, ref in _link_refs(cfg):
        match = index.match(ref)
        assert match.key is not None, (sec, ref, match.note)
    sections = (*LINK_MAPS, *LINK_LISTS, "port", "mirror", "gazebo_sensors")
    warns = [ln for ln in log.splitlines() if "WARN" in ln
             and any(s in ln for s in sections)]
    assert not warns, warns

    model = _served(pkg)
    ports = _port_links(pkg)
    stamped = [k for k, name in model.names.items() if name not in ports]
    assert sorted(model.keyed) == sorted(stamped), \
        "a non-port link without a key= stamp"
    assert len(model.keyed) == len(set(model.keyed))
    if links is None:
        links = _model_link_names(pkg)
    assert set(model.keyed) == links


def test_every_link_key_resolves_and_is_stamped(built):
    _assert_link_keys(*built)


# ------------------------------------------------------------ link samples
def _graph_links(pkg):
    """The link names of the graph's top-level components."""
    from sw2robot.exporter.state import GraphState

    return {c.link_name
            for c in GraphState.load(str(pkg / "graph.json")).components}


def _shared_mesh_instance(pkg):
    """The key of a later instance of a mesh several links share, or None."""
    from sw2robot.exporter.linkref import LinkIndex

    index = LinkIndex.from_urdf_file(str(_urdf_path(pkg)),
                                     str(pkg / "graph.json"))
    users = {}
    for e in index.entries.values():
        if e.output is None:
            continue
        for mesh in e.meshes:
            users.setdefault(mesh, []).append(e.key)
    shared = sorted(sorted(v) for v in users.values() if len(v) > 1)
    return shared[0][-1] if shared else None


def _sample_links(pkg, n=6, need=None):
    """Up to ``n`` link keys: the root, a renamed link, one instance of a
    shared mesh, then others spread over the tree.

    Parameters
    ----------
    pkg : pathlib.Path
    n : int
    need : callable, optional
        ``need(model, key)``: whether a link may be picked.

    Returns
    -------
    list of str
    """
    from sw2robot.exporter import jointcfg

    model = _served(pkg)
    cfg = jointcfg.load(str(pkg / f"{pkg.name}.joints.yaml")) or {}
    need = need or (lambda m, k: True)
    picks = [model.root]
    picks += [k for k in (cfg.get("link_names") or {}) if k in model.names][:1]
    shared = _shared_mesh_instance(pkg)
    if shared is not None:
        picks.append(shared)
    rest = sorted(model.names)
    step = max(1, len(rest) // n)
    picks += rest[::step]
    out = []
    for k in picks:
        if k not in out and k in model.names and need(model, k):
            out.append(k)
    return out[:n]


# ------------------------------------------------------- colour and mass
def _hex(i):
    """A colour unlikely to be any part's own (``#RRGGBB``)."""
    return (f"#{(0x11 + 23 * i) % 256:02x}{(0xa7 - 17 * i) % 256:02x}"
            f"{(0x3d + 29 * i) % 256:02x}")


def _rgba(hex_colour):
    h = hex_colour.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [1.0])


def _same_colour(rgba, hex_colour):
    if rgba is None:
        return False
    vals = np.array([float(v) for v in rgba.split()])
    return vals.shape == (4,) and np.allclose(vals, _rgba(hex_colour),
                                              atol=2e-3)


def _ros_visuals(pkg, colors, merge_fixed):
    """``[(owner key, rgba)]`` of the ROS package's visual blocks."""
    from sw2robot.exporter.linkref import link_key
    from sw2robot.exporter.pbr import part_identity
    from sw2robot.exporter.ros_export import build_ros_description

    keys = {name: key for key, name in _served(pkg).names.items()}
    with contextlib.redirect_stdout(io.StringIO()):
        files = dict(build_ros_description(
            str(pkg), pkg.name, ctx_fmt=(("visual", "stl"),
                                         ("collision", "stl")),
            colors=colors, merge_fixed=merge_fixed))
    urdf = next(v for k, v in files.items() if k.endswith(".urdf"))
    out = []
    for link in _parse(urdf).findall("link"):
        own = keys.get(link.get("name"), link_key(link))
        for vis in link.findall("visual"):
            color = vis.find("material/color")
            out.append((part_identity(vis).get("part") or own,
                        color.get("rgba") if color is not None else None))
    return out


def _mjcf_geoms(pkg, colors, out_dir):
    """``[(body name, rgba)]`` of the MuJoCo package's visual geoms."""
    from sw2robot.exporter.mjcf_export import write_mjcf_package

    with contextlib.redirect_stdout(io.StringIO()):
        mj = write_mjcf_package(str(pkg), pkg.name, str(out_dir),
                                colors=colors)
    root = ET.parse(Path(mj) / "mjcf" / f"{pkg.name}.xml").getroot()
    return [(body.get("name"), geom.get("rgba"))
            for body in root.iter("body") for geom in body.findall("geom")]


def test_colour_reaches_exactly_its_link(pkg, tmp_path):
    from sw2robot.exporter import jointcfg

    picks = _sample_links(pkg, need=lambda m, k: m.visuals[k] > 0)
    model = _served(pkg)
    colours = {key: _hex(i) for i, key in enumerate(picks)}
    with _serve(pkg) as base:
        if all(model.names[k] == k for k in picks if k != model.root):
            # the example renames none of them: rename one
            key = next(k for k in reversed(picks) if k != model.root)
            _ok(base, "/api/rename", {"kind": "link",
                                      "old": model.names[key],
                                      "new": "renamed_link"})
            model = _served(pkg)
        for key, colour in colours.items():
            reply = _ok(base, "/api/set_color",
                        {"link": model.names[key], "color": colour})
            assert reply["link"] == key
        _open(base, pkg)
        comps = _get(base, "/api/components")
    want = {model.names[k]: c for k, c in colours.items()}
    assert comps["colors"] == want
    for name, colour in want.items():
        assert comps["links"][name]["color"] == colour, name

    cfg = jointcfg.load(str(pkg / f"{pkg.name}.joints.yaml"))
    assert cfg["colors"] == colours
    for merge_fixed in (False, True):
        visuals = _ros_visuals(pkg, cfg["colors"], merge_fixed)
        for key, colour in colours.items():
            got = [owner for owner, rgba in visuals
                   if _same_colour(rgba, colour)]
            assert got == [key] * model.visuals[key], \
                (merge_fixed, key, got)
    geoms = _mjcf_geoms(pkg, cfg["colors"], tmp_path / "mj")
    bodies = {b for b, _rgba in geoms}
    for key, colour in colours.items():
        got = [b for b, rgba in geoms if _same_colour(rgba, colour)]
        assert len(got) == model.visuals[key], (key, got)
        if model.names[key] in bodies:
            assert set(got) == {model.names[key]}, (key, got)


def test_mass_changes_only_its_link(pkg):
    picks = _sample_links(pkg, n=2,
                          need=lambda m, k: m.inertials[k] is not None
                          and k != m.root)
    before = _served(pkg).inertials
    with _serve(pkg) as base:
        for i, key in enumerate(picks):
            mass = 0.25 + 0.125 * i
            name = _served(pkg).names[key]
            _ok(base, "/api/set_masses", {"link": name, "mass": mass})
            after = _served(pkg).inertials
            changed = {k for k in after if after[k] != before.get(k)}
            assert changed == {key}, (key, sorted(changed))
            assert after[key][0] == pytest.approx(mass, rel=1e-6)
            _open(base, pkg)
            comps = _get(base, "/api/components")
            assert comps["links"][name]["mass"] == pytest.approx(mass)
            assert comps["urdf_masses"][name] == pytest.approx(mass,
                                                               rel=1e-6)
            before = after


# ------------------------------------------------------- edit sequences
@dataclass
class Seq:
    """One editor session over a package, and a shadow copy that rebuilds
    the saved joints.yaml from scratch after each edit."""

    base: str
    pkg: Path
    shadow: Path
    rng: np.random.Generator
    seed: int
    step: int = 0
    log: list = field(default_factory=list)

    @property
    def yml(self):
        return self.pkg / f"{self.pkg.name}.joints.yaml"

    def served(self):
        return _served(self.pkg)

    def rebuild(self):
        """Build the saved joints.yaml in the shadow package."""
        shutil.copy(self.yml, self.shadow / self.yml.name)
        log = _build(self.shadow)
        return _served(self.shadow), log

    def pick(self, items):
        items = list(items)
        return items[int(self.rng.integers(len(items)))] if items else None

    def name(self, kind):
        return f"{kind}_{self.seed}_{self.step}"


@dataclass
class Edit:
    """What an edit did, and how to check it after a reload."""

    label: str
    # how the edit changes the joint values' meaning: None = the
    # kinematics change, {} = unchanged, {ident: -1} = that joint reversed
    sign: dict = None
    check: object = None             # check(seq, served, rebuilt, comps)


def _movable_rows(seq, model, free=False):
    """Movable joints whose child is a joints.yaml row; with ``free`` only
    those that are not mimic followers nor masters."""
    from sw2robot.exporter.jointsdoc import JointsDoc

    doc = JointsDoc.parse(seq.yml.read_text(encoding="utf-8"))
    rows = {str(r.child) for r in doc.rows()}
    masters = {j.mimic[0] for j in model.joints.values() if j.mimic}
    out = [j for j in model.movable() if j.child in rows]
    if free:
        out = [j for j in out if j.mimic is None and j.name not in masters]
    return out


def _edit_limits(seq, model):
    j = seq.pick(_movable_rows(seq, model))
    if j is None or j.type == "continuous":
        return None
    lo = round(float(seq.rng.uniform(-1.5, -0.1)), 4)
    hi = round(float(seq.rng.uniform(0.1, 1.5)), 4)
    _ok(seq.base, "/api/set_limits",
        {"limits": [{"child": model.names[j.child], "lower": lo,
                     "upper": hi}]})

    def check(_seq, served, rebuilt, _comps):
        for m in (served, rebuilt):
            got = m.joints[j.ident]
            assert (got.lower, got.upper) == pytest.approx((lo, hi)), got
    # a limit does not move a link at a given joint value
    return Edit(f"limits {j.name}", {}, check)


def _edit_physics(seq, model):
    j = seq.pick(_movable_rows(seq, model))
    if j is None:
        return None
    effort = round(float(seq.rng.uniform(1, 9)), 3)
    velocity = round(float(seq.rng.uniform(0.5, 5)), 3)
    damping = round(float(seq.rng.uniform(0.01, 0.5)), 3)
    _ok(seq.base, "/api/set_physics",
        {"physics": [{"child": model.names[j.child], "effort": effort,
                      "velocity": velocity, "damping": damping}]})

    def check(_seq, served, rebuilt, _comps):
        for m in (served, rebuilt):
            got = m.joints[j.ident]
            assert (got.effort, got.velocity, got.damping) == \
                pytest.approx((effort, velocity, damping)), got
    return Edit(f"physics {j.name}", {}, check)


def _edit_flip(seq, model):
    j = seq.pick(_movable_rows(seq, model))
    if j is None:
        return None
    _ok(seq.base, "/api/set_axis", {"joints": [j.name]})

    def check(_seq, served, rebuilt, _comps):
        for m in (served, rebuilt):
            np.testing.assert_allclose(m.joints[j.ident].axis, -j.axis,
                                       atol=ATOL)
    return Edit(f"flip {j.name}", {j.ident: -1}, check)


def _edit_type(seq, model):
    j = seq.pick([r for r in _movable_rows(seq, model, free=True)
                  if r.type in ("revolute", "continuous")])
    if j is None:
        return None
    new = "continuous" if j.type == "revolute" else "revolute"
    _ok(seq.base, "/api/set_types",
        {"changes": [{"child": model.names[j.child], "type": new,
                      "name": j.name}]})

    def check(_seq, served, rebuilt, _comps):
        for m in (served, rebuilt):
            assert m.joints[j.ident].type == new
    # revolute and continuous turn alike at a given joint value
    return Edit(f"type {j.name} {new}", {}, check)


def _edit_mimic(seq, model):
    free = _movable_rows(seq, model, free=True)
    follower = seq.pick(free)
    master = seq.pick([j for j in free if follower is not None
                       and j is not follower and j.type == follower.type])
    if master is None:
        return None
    mult = round(float(seq.rng.uniform(0.2, 1.5)), 3)
    off = round(float(seq.rng.uniform(-0.2, 0.2)), 3)
    _ok(seq.base, "/api/set_mimic",
        {"changes": [{"child": model.names[follower.child],
                      "master": master.name, "multiplier": mult,
                      "offset": off}]})

    def check(_seq, served, rebuilt, _comps):
        for m in (served, rebuilt):
            got = m.joints[follower.ident].mimic
            assert got is not None
            assert got[0] == m.joints[master.ident].name
            assert got[1:] == pytest.approx((mult, off))
    return Edit(f"mimic {follower.name} <- {master.name}", None, check)


def _edit_unmimic(seq, model):
    j = seq.pick([r for r in _movable_rows(seq, model) if r.mimic])
    if j is None:
        return None
    _ok(seq.base, "/api/set_mimic",
        {"changes": [{"child": model.names[j.child], "clear": True}]})

    def check(_seq, served, rebuilt, _comps):
        for m in (served, rebuilt):
            assert m.joints[j.ident].mimic is None
    return Edit(f"unmimic {j.name}", None, check)


def _edit_rename_joint(seq, model):
    j = seq.pick(model.joints.values())
    new = seq.name("joint")
    _ok(seq.base, "/api/rename", {"kind": "joint", "old": j.name,
                                  "new": new})

    def check(_seq, served, rebuilt, _comps):
        for m in (served, rebuilt):
            assert m.joints[j.ident].name == new
    return Edit(f"rename joint {j.name}", {}, check)


def _edit_rename_link(seq, model):
    key = seq.pick(sorted(model.names))
    new = seq.name("link")
    _ok(seq.base, "/api/rename", {"kind": "link", "old": model.names[key],
                                  "new": new})

    def check(_seq, served, rebuilt, comps):
        for m in (served, rebuilt):
            assert m.names[key] == new
        assert new in comps["links"]
    return Edit(f"rename link {key}", {}, check)


def _edit_colour(seq, model):
    key = seq.pick(sorted(model.names))
    colour = _hex(seq.step)
    _ok(seq.base, "/api/set_color", {"link": model.names[key],
                                     "color": colour})

    def check(_seq, served, _rebuilt, comps):
        assert comps["colors"].get(served.names[key]) == colour
    return Edit(f"colour {key}", {}, check)


def _edit_mass(seq, model):
    key = seq.pick(sorted(k for k, v in model.inertials.items()
                          if v is not None))
    mass = round(float(seq.rng.uniform(0.05, 2.0)), 4)
    _ok(seq.base, "/api/set_masses", {"link": model.names[key],
                                      "mass": mass})

    def check(_seq, served, rebuilt, comps):
        for m in (served, rebuilt):
            assert m.inertials[key][0] == pytest.approx(mass, rel=1e-6)
        assert comps["links"][served.names[key]]["mass"] == \
            pytest.approx(mass)
    return Edit(f"mass {key}", {}, check)


def _collision_keys(pkg):
    """The links a ``collision:`` entry of ``pkg``'s joints.yaml names."""
    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.linkref import LinkIndex

    cfg = jointcfg.load(str(pkg / f"{pkg.name}.joints.yaml")) or {}
    index = LinkIndex.from_urdf_file(str(_urdf_path(pkg)),
                                     str(pkg / "graph.json"))
    return {index.resolve(k)[0] for k in cfg.get("collision") or {}}


def _edit_frame_only(seq, model):
    # a link with a collision: entry is
    # test_shapeless_link_with_a_collision_is_refused_unsaved
    busy = _collision_keys(seq.pkg)
    key = seq.pick(sorted(k for k in model.names
                          if k != model.root and k not in busy))
    if key is None:
        return None
    on = model.visuals[key] > 0 or model.inertials[key] is not None
    _ok(seq.base, "/api/set_frame_only", {"link": model.names[key],
                                          "on": on})

    def check(_seq, served, rebuilt, comps):
        assert comps["links"][served.names[key]]["frame_only"] is on
        for m in (served, rebuilt):
            assert (m.visuals[key] == 0
                    and m.inertials[key] is None) is on
    return Edit(f"frame_only {key} {on}", {}, check)


def _edit_reviewed(seq, model):
    kind = seq.pick(("mass_reviewed", "joint_reviewed"))
    # a joint review names the link's parent joint; the root has none
    key = seq.pick(sorted(k for k in model.names if kind == "mass_reviewed"
                          or k != model.root))
    field_name = "reviewed" if kind == "mass_reviewed" else "joint_reviewed"
    _ok(seq.base, f"/api/set_{kind}", {"link": model.names[key],
                                       "reviewed": True})

    def check(_seq, served, _rebuilt, comps):
        assert comps["links"][served.names[key]][field_name] is True
    return Edit(f"{kind} {key}", {}, check)


EDITS = (_edit_limits, _edit_physics, _edit_flip, _edit_type, _edit_mimic,
         _edit_unmimic, _edit_rename_joint, _edit_rename_link, _edit_colour,
         _edit_mass, _edit_frame_only, _edit_reviewed)
SEEDS = (0, 1, 2)
N_EDITS = 8


def _assert_file_ok(seq, served):
    """joints.yaml loads strictly and validates against the served URDF."""
    from sw2robot.exporter import jointcfg

    text = seq.yml.read_text(encoding="utf-8")
    jointcfg.loads(text)
    known = [j.name for j in served.joints.values()]
    assert jointcfg.text_problems(text, known) == []


def _assert_served_is_rebuilt(served, rebuilt):
    """The URDF the editor patched in place is the one a build gives."""
    assert served.names == rebuilt.names
    assert set(served.joints) == set(rebuilt.joints)
    for ident, a in served.joints.items():
        b = rebuilt.joints[ident]
        assert (a.name, a.type, a.parent, a.child) == \
            (b.name, b.type, b.parent, b.child)
        np.testing.assert_allclose(a.origin, b.origin, atol=ATOL)
        np.testing.assert_allclose(a.axis, b.axis, atol=ATOL)
        for attr in ("lower", "upper", "effort", "velocity", "damping"):
            va, vb = getattr(a, attr), getattr(b, attr)
            assert (va is None) == (vb is None), (a.name, attr, va, vb)
            if va is not None:
                assert va == pytest.approx(vb, abs=1e-5), (a.name, attr)
        assert (a.mimic is None) == (b.mimic is None), a.name
        if a.mimic is not None:
            assert a.mimic[0] == b.mimic[0]
            assert a.mimic[1:] == pytest.approx(b.mimic[1:], abs=1e-5)


@contextlib.contextmanager
def _after(edits):
    """Name the edits made so far in a failed check."""
    try:
        yield
    except AssertionError as e:
        raise AssertionError(f"after the edits {edits}: {e}") from e


@pytest.mark.parametrize("seed", SEEDS)
def test_edit_sequence(pkg, tmp_path, seed):
    shadow = tmp_path / "shadow" / pkg.name
    shutil.copytree(pkg, shadow)
    with _serve(pkg) as base:
        seq = Seq(base, pkg, shadow, np.random.default_rng(seed), seed)
        before, _log = seq.rebuild()
        # none of the edits excludes or expands a part
        links = _model_link_names(shadow)
        for seq.step in range(N_EDITS):
            edit = None
            while edit is None:
                edit = seq.pick(EDITS)(seq, seq.served())
            seq.log.append(edit.label)
            with _after(seq.log):
                _open(base, pkg)
                served = seq.served()
                _assert_file_ok(seq, served)
                rebuilt, log = seq.rebuild()
                _assert_link_keys(seq.shadow, log, links)
                _assert_served_is_rebuilt(served, rebuilt)
                edit.check(seq, served, rebuilt,
                           _get(base, "/api/components"))
                if edit.sign is not None:
                    _assert_same_kinematics(before, rebuilt,
                                            seed * 100 + seq.step, edit.sign)
            before = rebuilt


def _rebuilt(pkg):
    """The URDF a fresh build of ``pkg``'s joints.yaml gives."""
    shadow = pkg.parent / "shadow" / pkg.name
    if shadow.exists():
        shutil.rmtree(shadow)
    shutil.copytree(pkg, shadow)
    _build(shadow)
    return _served(shadow)


def test_physics_reaches_a_joint_without_limit(pkg):
    model = _served(pkg)
    j = next((j for j in model.movable() if j.type == "revolute"
              and j.mimic is None), None)
    if j is None:
        pytest.skip("the example has no revolute joint")
    child = model.names[j.child]
    with _serve(pkg) as base:
        _ok(base, "/api/set_types", {"changes": [
            {"child": child, "type": "continuous", "name": j.name}]})
        assert _served(pkg).joints[j.ident].effort is None
        _ok(base, "/api/set_physics", {"physics": [
            {"child": child, "effort": 4.5, "velocity": 2.5}]})
        got = _rebuilt(pkg).joints[j.ident]
        assert (got.effort, got.velocity) == (4.5, 2.5)        # the build
        _assert_served_is_rebuilt(_served(pkg), _rebuilt(pkg))  # the editor
        # cleared again: the continuous joint's <limit> goes, as it does in
        # a build
        _ok(base, "/api/set_physics", {"physics": [{"child": child}]})
        assert _served(pkg).joints[j.ident].effort is None
        _assert_served_is_rebuilt(_served(pkg), _rebuilt(pkg))


def test_expanded_part_settings_read_back(pkg):
    model = _served(pkg)
    top = _graph_links(pkg)
    key = next((k for k in sorted(model.names)
                if k not in top and model.inertials[k] is not None), None)
    if key is None:
        pytest.skip("the example expands no sub-assembly")
    name = model.names[key]
    with _serve(pkg) as base:
        _ok(base, "/api/set_masses", {"link": name, "mass": 0.375})
        _ok(base, "/api/set_mass_reviewed", {"link": name, "reviewed": True})
        _open(base, pkg)
        link = _get(base, "/api/components")["links"][name]
    assert _served(pkg).inertials[key][0] == pytest.approx(0.375)
    assert (link["mass"], link["reviewed"]) == (0.375, True)
    assert link["name"] is not None          # its own component


@pytest.mark.parametrize("path,which", [
    ("/api/set_frame_only", "frame_only"), ("/api/set_mass_only", "mass_only")])
def test_shapeless_link_with_a_collision_is_refused_unsaved(pkg, path, which):
    busy = sorted(_collision_keys(pkg) - {None})
    if not busy:
        pytest.skip("the example has no collision: entry")
    yml = pkg / f"{pkg.name}.joints.yaml"
    text = yml.read_bytes()
    name = _served(pkg).names[busy[0]]
    with _serve(pkg) as base:
        code, reply = _post(base, path, {"link": name, "on": True})
    # refused before anything is written, with the reason
    assert code == 409, reply
    assert which in reply["error"] and "collision" in reply["error"]
    assert yml.read_bytes() == text
    _build(pkg)


# every handler that saves joints.yaml and then rebuilds: (path, body)
SAVE_AND_REBUILD = [
    ("/api/set_masses", lambda m, leaf: {"link": m.names[leaf],
                                         "mass": 0.5}),
    ("/api/set_material", lambda m, leaf: {"link": m.names[leaf],
                                           "density": 1500}),
    ("/api/set_frame_only", lambda m, leaf: {"link": m.names[leaf],
                                             "on": True}),
    ("/api/set_types", lambda m, leaf: {"changes": [
        {"child": m.names[leaf], "type": "fixed",
         "name": m.by_child(leaf).name}]}),
    ("/api/set_base", lambda m, leaf: {"link": m.names[leaf]}),
    ("/api/set_exclude", lambda m, leaf: {"name": m.names[leaf]}),
    ("/api/set_sw2urdf_mode", lambda m, leaf: {"mode": "off"}),
    ("/api/add_port", lambda m, leaf: {"link": m.names[leaf],
                                       "xyz": [0, 0, 0.01],
                                       "zdir": [0, 0, 1]}),
    ("/api/set_mass_only", lambda m, leaf: {"link": m.names[leaf],
                                            "on": True}),
    ("/api/set_root_pose", lambda m, leaf: {"absolute": {
        "rpy": [0, 0, 0.5], "xyz": [0.1, 0, 0]}}),
    ("/api/set_collision", lambda m, leaf: {"link": m.names[leaf],
                                            "entry": {"mode": "hull"}}),
    ("/api/set_mirror_limb", lambda m, leaf: {"link": m.names[leaf],
                                              "on": True, "plane": "xz",
                                              "prefix": "mirrored_"}),
    ("/api/rename", lambda m, leaf: {"kind": "link", "old": m.names[leaf],
                                     "new": ""}),
    ("/api/remove_port", None),
    ("/api/reset_names", lambda m, leaf: {}),
    ("/api/undo", lambda m, leaf: {}),
]


@pytest.fixture(scope="module")
def small_built(tmp_path_factory):
    """The smallest example (by its graph), built once: the handlers' save
    and restore do not depend on the robot."""
    ex = min(EXAMPLES, key=lambda p: (p / "graph.json").stat().st_size)
    pkg = tmp_path_factory.mktemp(ex.name) / ex.name
    _copy_example(ex, pkg)
    _build(pkg)
    return pkg


@pytest.mark.parametrize("path,body", SAVE_AND_REBUILD,
                         ids=[p for p, _b in SAVE_AND_REBUILD])
def test_failed_rebuild_keeps_the_file_and_history(small_built, tmp_path,
                                                   path, body):
    from unittest import mock

    from sw2robot.editor import webserver
    from sw2robot.exporter import export

    pkg = tmp_path / small_built.name
    shutil.copytree(small_built, pkg)
    model = _served(pkg)
    leaf = _new_root(model)
    yml = pkg / f"{pkg.name}.joints.yaml"
    text = yml.read_bytes()

    def refuse(*_args, **_kwargs):
        raise ValueError("refused for the test")

    with _serve(pkg) as base:
        # kept edits first, so there is history to keep: a rename (for the
        # reset) and a port (for its removal)
        _ok(base, "/api/rename", {"kind": "link", "old": model.names[leaf],
                                  "new": "renamed_leaf"})
        _ok(base, "/api/add_port", {"link": "renamed_leaf",
                                    "xyz": [0, 0, 0.01], "zdir": [0, 0, 1]})
        model = _served(pkg)
        if body is None:
            body = lambda m, _leaf: {"name": next(
                n for n in m.names.values() if n.startswith("dummy_link"))}
        text = yml.read_bytes()
        hist = webserver._hist(webserver._Handler.pkg_dir)
        history = (list(hist["undo"]), list(hist["redo"]))
        assert history[0]
        with mock.patch.object(export, "build", refuse):
            code, reply = _post(base, path, body(model, leaf))
    assert code in (400, 409, 500), reply
    assert yml.read_bytes() == text
    assert (hist["undo"], hist["redo"]) == history
    _build(pkg)


# ---------------------------------------------------------------- Make root
def _path_to_root(model, key):
    """The joints from ``key`` up to the root, child first."""
    out = []
    while True:
        j = model.by_child(key)
        if j is None:
            return out
        out.append(j)
        key = j.parent


def _new_root(model):
    """A leaf whose way to the root crosses the most movable joints."""
    leaves = set(model.names) - {j.parent for j in model.joints.values()}
    return max(sorted(leaves),
               key=lambda k: sum(j.type in MOVABLE
                                 for j in _path_to_root(model, k)))


def _reroot_sign(before, after):
    """``{ident: -1}`` for each joint whose value runs the other way after a
    Make root, from its axis seen from the old root's part at zero values.

    Parameters
    ----------
    before, after : Model

    Returns
    -------
    dict
    """
    ref = before.root

    def axes(model):
        world = _fk(model, {})
        inv = np.linalg.inv(world[ref] @ model.parts[ref])
        return {i: (inv @ world[j.parent] @ j.origin)[:3, :3] @ j.axis
                for i, j in model.joints.items() if j.type in MOVABLE}

    axes_b, axes_a = axes(before), axes(after)
    assert set(axes_b) == set(axes_a)
    sign = {}
    for ident, axis_b in axes_b.items():
        axis_a = axes_a[ident]
        same = float(np.dot(axis_b, axis_a)) / (
            np.linalg.norm(axis_b) * np.linalg.norm(axis_a))
        name = before.joints[ident].name
        assert abs(abs(same) - 1) < 1e-6, (name, axis_b, axis_a)
        swapped = after.joints[ident].child != before.joints[ident].child
        if (same < 0) != swapped:
            sign[ident] = -1
    return sign


@pytest.fixture
def rerooted(pkg):
    """The example with the joints on the way to a leaf renamed, then that
    leaf made root: ``(before, after, renamed, reply)``."""
    model = _served(pkg)
    leaf = _new_root(model)
    path = _path_to_root(model, leaf)
    renamed = {}
    with _serve(pkg) as base:
        for i, j in enumerate(path):
            new = f"path_joint_{i}"
            _ok(base, "/api/rename", {"kind": "joint", "old": j.name,
                                      "new": new})
            renamed[j.ident] = new
        _build(pkg)
        _open(base, pkg)
        before = _served(pkg)
        reply = _ok(base, "/api/set_base", {"link": before.names[leaf]})
    after = _served(pkg)
    assert after.root == leaf
    return before, after, renamed, reply


def test_make_root_keeps_link_poses(rerooted):
    before, after, _renamed, _reply = rerooted
    sign = _reroot_sign(before, after)
    ref = before.root
    assert ref in before.parts
    rng = np.random.default_rng(7)
    for q in [{}] + [_random_q(before, rng) for _ in range(4)]:
        q_after = {i: sign.get(i, 1) * v for i, v in q.items()}
        _assert_same_poses(_part_poses(before, _fk(before, q), ref),
                           _part_poses(after, _fk(after, q_after), ref),
                           f"q={q}")


def test_make_root_keeps_link_names(rerooted):
    before, after, _renamed, _reply = rerooted
    # the new root is named as the root is; every other link keeps its name
    for key, name in before.names.items():
        if key not in (before.root, after.root):
            assert after.names[key] == name, key


def test_make_root_keeps_joint_names(rerooted):
    before, after, renamed, _reply = rerooted
    # a fixed joint of a part no row lists may re-attach elsewhere after a
    # Make root (the build places such parts by their mates); every movable
    # joint, and every joint that is still there, keeps its name
    movable = {j.ident for j in before.movable()}
    assert movable <= set(after.joints)
    got = {i: after.joints[i].name for i in renamed if i in after.joints}
    assert got == {i: n for i, n in renamed.items() if i in after.joints}
    assert {i for i in renamed if i in movable} <= set(got)
    for ident, j in before.joints.items():
        if ident not in renamed and ident in after.joints:
            assert after.joints[ident].name == j.name


# --------------------------------------------------------------- idempotence
def test_flip_twice_restores_the_file(pkg):
    model = _served(pkg)
    j = next((j for j in model.movable() if j.mimic is None), None)
    if j is None:
        pytest.skip("the example has no movable joint")
    yml = pkg / f"{pkg.name}.joints.yaml"
    text, urdf = yml.read_bytes(), _urdf_path(pkg).read_bytes()
    with _serve(pkg) as base:
        _ok(base, "/api/set_axis", {"joints": [j.name]})
        assert yml.read_bytes() != text
        _ok(base, "/api/set_axis", {"joints": [j.name]})
    # byte for byte, joints.yaml and the served URDF
    assert yml.read_bytes() == text
    assert _urdf_path(pkg).read_bytes() == urdf


def _pinned_rows(yml):
    """The joints.yaml rows that carry a ``name:``."""
    from sw2robot.exporter.jointsdoc import JointsDoc

    doc = JointsDoc.parse(yml.read_text(encoding="utf-8"))
    return [r for r in doc.rows() if "name" in r.data]


def test_make_root_and_back_restores_the_file(pkg, request):
    model = _served(pkg)
    leaf = _new_root(model)
    yml = pkg / f"{pkg.name}.joints.yaml"
    text = yml.read_bytes()
    with _serve(pkg) as base:
        _ok(base, "/api/set_base", {"link": model.names[leaf]})
        mid = _served(pkg)
        if any(not {str(r.parent), str(r.child)} <= set(model.names)
               for r in _pinned_rows(yml)):
            request.applymarker(pytest.mark.xfail(strict=True, reason=(
                "a reversed row that names a sub-assembly the build expands "
                "is pinned with the model's joint name, which is not the "
                "row's parent__child; reversing it back does not recognise "
                "that pin and leaves a name: line behind")))
        _ok(base, "/api/set_base", {"link": mid.names[model.root]})
    # byte for byte
    assert yml.read_bytes() == text
