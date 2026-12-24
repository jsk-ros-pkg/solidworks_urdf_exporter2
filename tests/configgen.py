"""Generate joints.yaml files that combine features, and compare builds.

Used by ``tests/test_config_combinations.py``.  Each checked-in example is
built once with its own joints.yaml (the *baseline*); a seed then picks a
few features to add on top of that file, each choosing only references the
baseline model holds:

* ``rename``: ``link_names:`` / ``joint_names:`` for some links and joints;
* ``mimic``: one movable joint row follows another movable joint;
* ``mirror``: a ``mirror_limbs:`` entry for one limb (``prefix:`` names);
* ``settings``: per-link ``masses:`` / ``densities:`` / ``frame_only:``,
  on extracted links and on links a mirrored limb generates;
* ``world``: ``world_link:`` -- true, or the name of a CAD coordinate
  system of the top assembly (:func:`add_coordinate_systems` puts some in);
* ``frame``: ``up_axis:`` / ``root_rpy:`` / ``root_xyz:`` / ``root_z_offset:``;
* ``shuffle``: the same settings in another order (rows and mapping keys);
* ``ports``: one or two ``ports:`` (output connectors, each an empty
  ``dummy_link`` on a fixed joint) on non-root links, named or not.

The URDF is compared in a *canonical* form that does not depend on names:
links are keyed by their ``sw2robot key=`` stamp (the component link name,
``urdf_writer`` writes it on every link), joints by their child link's key,
materials by their colour.  Names are kept beside the numbers so an oracle
can check them on their own.
"""

from __future__ import annotations

import contextlib
import copy
import io
import re
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted(p.parent for p in ROOT.glob("examples/*/*.joints.yaml")
                  if (p.parent / "graph.json").is_file())


def addin_parts_example():
    """An example made in code: an SW2URDF add-in link of two parts
    (``addin_parts.py``), with the joints.yaml its build writes.

    Not in :data:`EXAMPLES`: the faults of ``test_config_faults`` pick
    joint rows, and a part folded into another link has a row but no
    link of its own."""
    import contextlib
    import io
    import tempfile

    import addin_parts

    from sw2robot.exporter.export import build

    pkg = addin_parts.make_package(
        Path(tempfile.mkdtemp(prefix="sw2robot-configgen-")) / "addin_parts")
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), check_geometry=False)
    return pkg

MOVABLE = ("revolute", "prismatic", "continuous")
FEATURES = ("rename", "mimic", "mirror", "settings", "world", "frame",
            "shuffle", "ports", "sensors", "vlinks")
# build() writes the config's `gazebo_sensors:` here, link names resolved
# to URDF names (ros_export.GZ_SENSORS_SIDECAR)
SENSORS_SIDECAR = "gazebo_sensors.yaml"
# the frame link a rotated IMU moves onto (ros_export.SENSOR_FRAME_SUFFIX)
SENSOR_FRAME_SUFFIX = "_frame"
_KEY = re.compile(r'sw2robot key="([^"]*)"')


# ------------------------------------------------------------------ package
def copy_example(src, dst):
    """Copy what a build reads from the example ``src`` into ``dst``.

    Parameters
    ----------
    src : pathlib.Path
        The example directory.
    dst : pathlib.Path
        The package directory to create (its name becomes the robot's
        joints.yaml stem).
    """
    (dst / "meshes").mkdir(parents=True)
    shutil.copy(src / "graph.json", dst / "graph.json")
    for mesh in (src / "meshes").iterdir():
        if mesh.is_file():
            shutil.copy(mesh, dst / "meshes" / mesh.name)
    shutil.copy(src / f"{src.name}.joints.yaml",
                dst / f"{dst.name}.joints.yaml")


def build(pkg, cfg, variant=None, name="gen"):
    """Write ``cfg`` beside ``pkg`` and build it; return ``(urdf, log)``.

    Parameters
    ----------
    pkg : pathlib.Path
        The package directory.
    cfg : dict
        The joints.yaml content.
    variant : str, optional
        Build this variant instead of the normal model.
    name : str
        Stem of the joints.yaml file written.

    Returns
    -------
    tuple of (pathlib.Path, str)
        The URDF written and what the build printed.  When the build
        raises, what it printed is on the exception as ``build_log``.
    """
    from sw2robot.exporter.export import build as _build

    yml = pkg / f"{name}.joints.yaml"
    yml.write_text(dump(cfg), encoding="utf-8")
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            urdf = _build(str(pkg), config_path=str(yml),
                          check_geometry=False, variant=variant)
    except Exception as e:
        # what the build printed before it stopped (its WARN lines)
        e.build_log = out.getvalue()
        raise
    return Path(urdf), out.getvalue()


def load(path):
    """The joints.yaml at ``path``, read as the build reads it."""
    from sw2robot.exporter import jointcfg

    return jointcfg.load(str(path))


def dump(cfg):
    """``cfg`` as joints.yaml text, keys in the order they are held."""
    return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)


# --------------------------------------------------------------- canonical
def _floats(text, n):
    vals = [float(v) for v in (text or "").split()]
    return tuple(vals) if vals else (0.0,) * n


def _rpy(rpy):
    """The one spelling of the rotation ``rpy`` with pitch in
    [-pi/2, pi/2] (URDF ``rpy`` has two for each rotation off gimbal lock,
    and writers may emit either)."""
    R = origin_matrix((0, 0, 0), rpy)[:3, :3]
    p = float(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)))
    if abs(np.cos(p)) < 1e-9:
        return (float(np.arctan2(-R[1, 2], R[1, 1])), p, 0.0)
    return (float(np.arctan2(R[2, 1], R[2, 2])), p,
            float(np.arctan2(R[1, 0], R[0, 0])))


def _origin(elem):
    o = elem.find("origin") if elem is not None else None
    if o is None:
        return (0.0,) * 6
    return _floats(o.get("xyz"), 3) + _rpy(_floats(o.get("rpy"), 3))


def _geometry(elem):
    g = elem.find("geometry")
    if g is None or not len(g):
        return ("none",)
    shape = g[0]
    return (shape.tag, *tuple(sorted(shape.attrib.items())))


def _attrs(elem, names):
    if elem is None:
        return None
    return tuple(float(elem.get(n)) if elem.get(n) is not None else None
                 for n in names)


@dataclass
class Link:
    """One URDF link, by key."""

    key: str
    name: str
    inertial: tuple | None
    visuals: list
    collisions: list


@dataclass
class Joint:
    """One URDF joint, by its child link's key."""

    key: str
    name: str
    type: str
    parent: str
    origin: tuple
    axis: tuple
    limit: tuple | None
    mimic: tuple | None          # (master's child key, multiplier, offset)
    dynamics: tuple | None
    safety: tuple | None
    calibration: tuple | None


@dataclass
class Urdf:
    """A URDF in canonical form (see the module docstring)."""

    links: dict = field(default_factory=dict)
    joints: dict = field(default_factory=dict)
    root: str = ""
    # the build's gazebo_sensors sidecar: sensor name -> (link key, type,
    # topic, update_rate, pose, collisions); see read_sensors
    sensors: dict = field(default_factory=dict)

    def link_name(self, key):
        return self.links[key].name

    def joint_by_name(self, name):
        return next(j for j in self.joints.values() if j.name == name)


def canonical(urdf):
    """Read the URDF at ``urdf`` into :class:`Urdf`.

    Parameters
    ----------
    urdf : pathlib.Path

    Returns
    -------
    Urdf
    """
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    robot = ET.parse(urdf, parser=parser).getroot()
    colours = {}
    for m in robot.findall("material"):
        c = m.find("color")
        if c is not None:
            colours[m.get("name")] = _floats(c.get("rgba"), 4)

    def material(v):
        m = v.find("material")
        if m is None:
            return None
        c = m.find("color")
        if c is not None:
            return _floats(c.get("rgba"), 4)
        return colours.get(m.get("name"), ("named", m.get("name")))

    out = Urdf()
    key_of = {}
    for link in robot.findall("link"):
        key = None
        for node in link:
            if node.tag is ET.Comment:
                found = _KEY.search(node.text or "")
                if found:
                    key = found.group(1)
                    break
        name = link.get("name")
        key = key if key is not None else f"<unstamped>{name}"
        key_of[name] = key
        inertial = link.find("inertial")
        if inertial is not None:
            inertial = (_origin(inertial),
                        _attrs(inertial.find("mass"), ("value",)),
                        _attrs(inertial.find("inertia"),
                               ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")))
        out.links[key] = Link(
            key=key, name=name, inertial=inertial,
            visuals=[(_origin(v), _geometry(v), material(v))
                     for v in link.findall("visual")],
            collisions=[(_origin(c), _geometry(c))
                        for c in link.findall("collision")])
    joints = robot.findall("joint")
    jkey = {j.get("name"): key_of[j.find("child").get("link")]
            for j in joints}
    children = set()
    for j in joints:
        child = key_of[j.find("child").get("link")]
        children.add(child)
        axis = j.find("axis")
        mimic = j.find("mimic")
        if mimic is not None:
            mimic = (jkey.get(mimic.get("joint"),
                              f"<unknown>{mimic.get('joint')}"),
                     float(mimic.get("multiplier", 1.0)),
                     float(mimic.get("offset", 0.0)))
        # the URDF joint spec: <axis> is "not used for fixed and floating
        # joints", so a fixed joint's axis is no part of the model
        if j.get("type") in ("fixed", "floating"):
            axis = None
        out.joints[child] = Joint(
            key=child, name=j.get("name"), type=j.get("type"),
            parent=key_of[j.find("parent").get("link")],
            origin=_origin(j),
            axis=_floats(axis.get("xyz") if axis is not None else "1 0 0", 3),
            limit=_attrs(j.find("limit"),
                         ("lower", "upper", "effort", "velocity")),
            mimic=mimic,
            dynamics=_attrs(j.find("dynamics"), ("damping", "friction")),
            safety=_attrs(j.find("safety_controller"),
                          ("soft_lower_limit", "soft_upper_limit",
                           "k_position", "k_velocity")),
            calibration=_attrs(j.find("calibration"), ("rising", "falling")))
    roots = [k for k in out.links if k not in children]
    out.root = roots[0] if len(roots) == 1 else ""
    return out


def _close(a, b, atol):
    if a is None or b is None:
        return a is b
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_close(x, y, atol)
                                        for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= atol
        except (TypeError, ValueError):
            return False
    return a == b


def differences(a, b, atol=1e-9, names=False):
    """What differs between the canonical URDFs ``a`` and ``b``.

    Parameters
    ----------
    a, b : Urdf
    atol : float
        Tolerance on every number.
    names : bool
        Compare link and joint names as well.

    Returns
    -------
    list of str
        One line per difference; empty when they agree.
    """
    out = []
    for name in sorted(set(a.sensors) | set(b.sensors)):
        sa, sb = a.sensors.get(name), b.sensors.get(name)
        if not _close(sa, sb, atol):
            out.append(f"sensor {name!r}: {sa!r} != {sb!r}")
    for what, ma, mb in (("link", a.links, b.links),
                         ("joint", a.joints, b.joints)):
        for k in sorted(set(ma) - set(mb)):
            out.append(f"{what} {k!r} only in the first")
        for k in sorted(set(mb) - set(ma)):
            out.append(f"{what} {k!r} only in the second")
        for k in sorted(set(ma) & set(mb)):
            for f, va in vars(ma[k]).items():
                if f == "name" and not names:
                    continue
                vb = getattr(mb[k], f)
                if not _close(va, vb, atol):
                    out.append(f"{what} {k!r} {f}: {va!r} != {vb!r}")
    return out


# --------------------------------------------------------------- generator
@dataclass
class Generated:
    """A generated joints.yaml and what it should do."""

    cfg: dict
    features: list
    link_names: dict = field(default_factory=dict)   # key -> name added
    joint_names: dict = field(default_factory=dict)  # child key -> name
    mimic: tuple | None = None       # (follower, master, multiplier, offset)
    # a second mimic whose master is the first one's follower, or None
    mimic_chain: tuple | None = None
    mirror: dict | None = None       # the mirror_limbs entry added
    frame: object = None             # 4x4 new root in the old, or None
    world: object = None             # the world_link: value, or None
    masses: dict = field(default_factory=dict)       # link name -> kg
    ports: list = field(default_factory=list)  # (name, parent key, 4x4)
    frame_only: list = field(default_factory=list)   # link names
    # (sensor name, link key, type, pose or None)
    sensors: list = field(default_factory=list)
    # variant link key -> the `joint:` override added to its boundary joint
    vlinks: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def describe(self):
        return f"features {self.features}; " + "; ".join(self.notes)


def _rows(cfg):
    return [r for r in (cfg.get("joints") or []) if isinstance(r, dict)]


def joint_id(urdf, child):
    """The ``parent__child`` id of the joint into ``child`` (component
    link names, as ``joint_names:`` keys it)."""
    return f"{urdf.joints[child].parent}__{child}"


def model_joint_id(cfg, urdf, child):
    """The id of the joint into ``child`` as the model names it: its URDF
    name, unless ``joint_names:`` renamed it -- then the key renaming it.

    Unlike :func:`joint_id` it is the row's id also for a row naming a
    sub-assembly the build expanded (not the pair the row bound to)."""
    name = urdf.joints[child].name
    for key, display in (cfg.get("joint_names") or {}).items():
        if str(display) == name:
            return str(key)
    return name


def add_rename(cfg, base, rng, tag):
    """Name some links and joints that have no name yet.

    The root is left out: its URDF name is ``root_link_name``'s
    (``urdf_writer.render_urdf``: "The root link keeps using
    root_link_name").  Links the model generated (no key stamp) are left out
    too: ``link_names:`` is keyed by component link name.

    Returns
    -------
    tuple of (dict, dict)
        ``{link key: name}`` and ``{child key: name}`` added.
    """
    link_names = cfg.setdefault("link_names", {}) or {}
    cfg["link_names"] = link_names
    joint_names = cfg.setdefault("joint_names", {}) or {}
    cfg["joint_names"] = joint_names
    links = [k for k in base.links
             if k != base.root and not k.startswith("<")
             and k not in link_names]
    # a joint not renamed yet carries its internal name in the URDF -- the
    # `parent__child` id in a normal build, the expanded model's joint name
    # in a variant (variant.py module docstring, "Names:") -- and that is
    # what `joint_names:` is keyed by
    named = {str(v) for v in joint_names.values()}
    joints = [k for k in base.joints
              if not k.startswith("<") and base.joints[k].name not in named
              and base.joints[k].name not in joint_names]
    new_links, new_joints = {}, {}
    if links:
        n = int(rng.integers(1, len(links) + 1))
        for i, k in enumerate(rng.choice(links, size=n, replace=False)):
            k = str(k)
            new_links[k] = f"{tag}_link{i}"
            link_names[k] = new_links[k]
    if joints:
        n = int(rng.integers(1, len(joints) + 1))
        for i, k in enumerate(rng.choice(joints, size=n, replace=False)):
            k = str(k)
            new_joints[k] = f"{tag}_joint{i}"
            joint_names[base.joints[k].name] = new_joints[k]
    return new_links, new_joints


def add_mimic_chain(cfg, base, rng, first):
    """Make a second movable row follow the follower of ``first``: a mimic
    whose master is a mimic.  Allowed: the editor takes any movable master
    (editor/core.py ``set_mimic``), and the URDF names each follower's own
    master.  The first mimic's master is left out (that would be a cycle).

    Returns
    -------
    tuple or None
        ``(follower child key, master child key, multiplier, offset)``.
    """
    f1, m1 = first[0], first[1]
    rows = {str(r.get("child")): r for r in _rows(cfg)
            if r.get("type") in MOVABLE and not r.get("mimic")}

    def kind(k):
        return "prismatic" if base.joints[k].type == "prismatic" else "rotary"

    pool = [k for k in rows if k in base.joints and k not in (f1, m1)
            and base.joints[k].type in MOVABLE and kind(k) == kind(f1)]
    if not pool:
        return None
    f = pool[int(rng.integers(len(pool)))]
    mult = float(rng.choice([1.0, -1.0, 0.5]))
    off = float(rng.choice([0.0, 0.05]))
    rows[f]["mimic"] = {"joint": joint_id(base, f1), "multiplier": mult,
                        "offset": off}
    return f, f1, mult, off


def add_mimic(cfg, base, rng):
    """Make one movable joint row follow another movable joint.

    The follower is a ``joints:`` row of a revolute/prismatic/continuous
    joint that is no mimic yet; the master is another movable joint of the
    same kind (rotary with rotary, prismatic with prismatic) that is no
    mimic itself, named by its ``parent__child`` id.

    Returns
    -------
    tuple or None
        ``(follower child key, master child key, multiplier, offset)``, or
        None when the model has no such pair.
    """
    rows = {str(r.get("child")): r for r in _rows(cfg)
            if r.get("type") in MOVABLE and not r.get("mimic")}
    movable = [k for k, j in base.joints.items()
               if j.type in MOVABLE and j.mimic is None]

    def kind(k):
        return "prismatic" if base.joints[k].type == "prismatic" else "rotary"

    pairs = [(f, m) for f in movable if f in rows
             for m in movable if m != f and kind(m) == kind(f)]
    if not pairs:
        return None
    f, m = pairs[int(rng.integers(len(pairs)))]
    mult = float(rng.choice([1.0, -1.0, 0.5, 2.0]))
    off = float(rng.choice([0.0, 0.1, -0.2]))
    rows[f]["mimic"] = {"joint": joint_id(base, m), "multiplier": mult,
                        "offset": off}
    return f, m, mult, off


def limb_roots(base):
    """Links whose parent joint moves and that are not the root: the limbs
    ``mirror_limbs:`` could reflect."""
    return [k for k, j in base.joints.items()
            if j.type in MOVABLE and not k.startswith("<")]


def subtree(urdf, root):
    """``root`` and every link below it."""
    children = {}
    for k, j in urdf.joints.items():
        children.setdefault(j.parent, []).append(k)
    out, todo = [], [root]
    while todo:
        k = todo.pop()
        out.append(k)
        todo += sorted(children.get(k, []))
    return out


def _common_token(names):
    """A ``_``-separated token of the first name found in every name, or
    None."""
    first = names[0]
    for token in sorted(set(first.split("_")) - {""}, key=len,
                        reverse=True):
        if all(token in n for n in names):
            return token
    return None


def add_mirror(cfg, base, rng, tag, plane=None):
    """Add a ``mirror_limbs:`` entry for one limb.

    The new names come from ``prefix:``, or, when the limb's names share a
    token, from a ``rename:`` rule swapping it.  Both act on the internal
    names -- the component link names and the joint ids
    (:func:`model_joint_id`) -- not on ``link_names:`` / ``joint_names:`` display names: limb_mirror
    renames ``model`` link names, and the editor refuses a rule whose source
    is not in the component name (webserver ``/api/set_mirror_limb``).  A
    joint the rule leaves as it was gets ``__mirrored``.  The root is named
    by its key or by its display name (both resolve, limb_mirror.py
    ``mirror_limbs`` docstring).

    Returns
    -------
    dict or None
        ``{"spec": entry, "links": {source key: generated link name},
        "joints": {source child key: generated joint name}}``, or None
        when the model has no movable joint.
    """
    roots = limb_roots(base)
    if not roots:
        return None
    root = str(rng.choice(roots))
    limb = subtree(base, root)
    ids = {k: model_joint_id(cfg, base, k) for k in limb}
    spec = {"root": root,
            "plane": plane or str(rng.choice(["xz", "yz", "xy"]))}
    # a rule must rename the parts folded into the limb's links too (an
    # SW2URDF add-in link of several parts): their rows' children
    folded = [str(r.get("child")) for r in cfg.get("joints") or ()
              if isinstance(r, dict) and r.get("parent") in limb
              and r.get("child") not in base.links]
    token = _common_token(limb + folded + list(ids.values()))
    taken = set(base.links) | {j.name for j in base.joints.values()}
    if token is not None and rng.random() < 0.5:
        swap = f"{token}{tag}"
        spec["rename"] = {token: swap}

        def new(name):
            return name.replace(token, swap, 1)
    else:
        spec["prefix"] = f"{tag}_"

        def new(name):
            return f"{tag}_{name}"
    if rng.random() < 0.5:
        spec["root"] = str((cfg.get("link_names") or {}).get(root)
                           or base.links[root].name)
    cfg.setdefault("mirror_limbs", []).append(spec)
    links = {k: new(k) for k in limb}
    joints = {k: new(i) if new(i) != i else f"{i}__mirrored"
              for k, i in ids.items()}
    assert not (set(links.values()) & taken), (links, taken)
    return {"spec": spec, "links": links, "joints": joints}


def add_settings(cfg, base, rng, mirror=None, allowed=None):
    """Per-link ``masses:``, ``densities:`` and ``frame_only:`` on a few
    distinct non-root links, named by key; links a ``mirror`` limb
    generates are candidates too, by their generated name (a per-link key
    reaches a generated link: model.apply_link_overrides runs again on
    them).

    A link with a ``collision:`` entry is not made frame-only (the build
    refuses the pair, collision.py), and with ``allowed`` (the links of a
    variant's expanded model) only those links and their mirrored copies
    are picked: a setting on a link the variant does not have stops the
    variant build (variant.py).

    Returns
    -------
    tuple of (dict, list)
        ``{link name: target mass}`` and the frame-only link names, by the
        name the URDF gives the link (key when it is not renamed).
    """
    names = cfg.get("link_names") or {}
    pool = [k for k in base.links if k != base.root and not k.startswith("<")
            and base.links[k].inertial is not None
            and (allowed is None or k in allowed)]
    if mirror:
        pool += sorted(n for k, n in mirror["links"].items()
                       if allowed is None or k in allowed)
    collision = {str(k) for k in (cfg.get("collision") or {})}
    picks = [str(k) for k in rng.permutation(pool)[:3]]
    kinds = list(rng.permutation(["mass", "density", "frame"]))
    masses, frame_only = {}, []
    for k, what in zip(picks, kinds):
        if what == "frame" and (k in collision
                                or str(names.get(k, "")) in collision):
            what = "mass"
        shown = str(names.get(k) or (base.links[k].name if k in base.links
                                     else k))
        if what == "mass":
            m = float(round(rng.uniform(0.01, 1.0), 4))
            cfg.setdefault("masses", {})[k] = m
            masses[shown] = m
        elif what == "density":
            cfg.setdefault("densities", {})[k] = float(
                round(rng.uniform(200.0, 8000.0), 1))
        else:
            cfg.setdefault("frame_only", []).append(k)
            frame_only.append(shown)
    return masses, frame_only


def aliased(cfg, urdf):
    """``cfg`` with each reference to a link or joint written by its other
    name: a link key by the link's URDF name and a URDF name by the key; a
    mimic master's ``parent__child`` id by the joint's URDF name.

    Every per-link key and ``mirror_limbs:`` ``root`` resolves through
    linkref.LinkIndex, which takes either (model.apply_link_overrides,
    limb_mirror.mirror_limbs docstrings); a mimic master may be named by a
    ``joint_names:`` display name (jointcfg.validate docstring).

    Parameters
    ----------
    cfg : dict
    urdf : Urdf
        The build of ``cfg``.

    Returns
    -------
    dict
    """
    other = {}
    for k, link in urdf.links.items():
        if not k.startswith("<") and link.name != k and k != urdf.root:
            other[k] = link.name
            other[link.name] = k
    out = copy.deepcopy(cfg)
    for section in ("masses", "densities"):
        if isinstance(out.get(section), dict):
            out[section] = {other.get(str(k), k): v
                            for k, v in out[section].items()}
    if isinstance(out.get("frame_only"), list):
        out["frame_only"] = [other.get(str(k), k) for k in out["frame_only"]]
    for spec in out.get("mirror_limbs") or []:
        if isinstance(spec, dict) and spec.get("root") is not None:
            spec["root"] = other.get(str(spec["root"]), spec["root"])
    for port in out.get("ports") or []:
        if isinstance(port, dict) and port.get("parent") is not None:
            port["parent"] = other.get(str(port["parent"]), port["parent"])
    for sensor in out.get("gazebo_sensors") or []:
        if isinstance(sensor, dict) and sensor.get("link") is not None:
            sensor["link"] = other.get(str(sensor["link"]), sensor["link"])
    by_id = {f"{j.parent}__{k}": j.name for k, j in urdf.joints.items()}
    for row in _rows(out):
        m = row.get("mimic")
        if isinstance(m, dict) and str(m.get("joint")) in by_id:
            m["joint"] = by_id[str(m["joint"])]
    return out


def shuffle(cfg, rng):
    """The same settings in another order: ``joints:`` rows, and the keys
    of every mapping at the top level and one level down."""
    out = {}
    keys = list(cfg)
    rng.shuffle(keys)
    for k in keys:
        v = cfg[k]
        if isinstance(v, dict):
            sub = list(v)
            rng.shuffle(sub)
            v = {s: v[s] for s in sub}
        elif k == "joints" and isinstance(v, list):
            v = list(v)
            rng.shuffle(v)
        out[k] = v
    return out


def generate(cfg, base, seed, features=None, coordinate_systems=None,
             allowed_links=None, variant=None, variant_base=None):
    """A joints.yaml combining features on top of ``cfg``.

    Parameters
    ----------
    cfg : dict
        The example's own joints.yaml.
    base : Urdf
        The baseline build of ``cfg`` (references are picked from it).
    seed : int
    features : sequence of str, optional
        Which of :data:`FEATURES` to use; default a random non-empty subset.
    coordinate_systems : list of str, optional
        Names of the top assembly's CAD coordinate systems, for
        ``world_link:``.
    allowed_links : set of str, optional
        The only links per-link settings may name (see
        :func:`add_settings`).
    variant : str, optional
        The variant the config will be built as; ``vlinks`` adds settings
        to it.
    variant_base : Urdf, optional
        The build of ``variant`` from ``cfg`` (its links and boundary
        joints are what ``vlinks`` picks from).

    Returns
    -------
    Generated

    Notes
    -----
    Each feature draws from its own random stream, so the same seed with a
    feature dropped adds the same settings for the rest (see :func:`shrink`).
    """
    rng = np.random.default_rng(seed)
    if features is None:
        picks = rng.random(len(FEATURES)) < 0.5
        if not picks.any():
            picks[int(rng.integers(len(FEATURES)))] = True
        features = [f for f, p in zip(FEATURES, picks) if p]
    gen = Generated(cfg=copy.deepcopy(cfg), features=list(features))
    tag = f"s{seed}"
    for index, feature in enumerate(FEATURES):
        if feature not in features:
            continue
        # a stream per feature: dropping one feature (to shrink a failing
        # case) leaves what the others add as it was
        rng = np.random.default_rng([seed, index])
        if feature == "mimic":
            gen.mimic = add_mimic(gen.cfg, base, rng)
            gen.notes.append(f"mimic {gen.mimic}")
            if gen.mimic is not None and rng.random() < 0.5:
                gen.mimic_chain = add_mimic_chain(gen.cfg, base, rng,
                                                  gen.mimic)
                gen.notes.append(f"mimic chain {gen.mimic_chain}")
        elif feature == "mirror":
            gen.mirror = add_mirror(gen.cfg, base, rng, tag + "m")
            gen.notes.append(f"mirror {gen.mirror}")
        elif feature == "settings":
            gen.masses, gen.frame_only = add_settings(
                gen.cfg, base, rng, gen.mirror, allowed=allowed_links)
            gen.notes.append(f"masses {gen.masses} frame_only "
                             f"{gen.frame_only} densities "
                             f"{gen.cfg.get('densities')}")
        elif feature == "world":
            names = coordinate_systems or []
            gen.world = (str(rng.choice(names))
                         if names and rng.random() < 0.5 else True)
            gen.cfg["world_link"] = gen.world
            gen.notes.append(f"world_link {gen.world!r}")
        elif feature == "frame":
            gen.frame = add_frame(gen.cfg, rng)
            gen.notes.append("frame " + ", ".join(
                f"{k}={gen.cfg[k]}" for k in ("up_axis", "root_rpy",
                                              "root_xyz", "root_z_offset")
                if k in gen.cfg))
        elif feature == "rename":
            gen.link_names, gen.joint_names = add_rename(gen.cfg, base, rng,
                                                         tag)
            gen.notes.append(f"rename links {gen.link_names} "
                             f"joints {gen.joint_names}")
        elif feature == "shuffle":
            gen.cfg = shuffle(gen.cfg, rng)
            gen.notes.append("shuffled")
        elif feature == "ports":
            gen.ports = add_ports(gen.cfg, base, rng, tag,
                                  allowed=allowed_links)
            gen.notes.append("ports " + ", ".join(
                f"{n} on {k}" for n, k, _T in gen.ports))
        elif feature == "sensors":
            gen.sensors = add_sensors(gen.cfg, base, rng, tag)
            gen.notes.append(f"sensors {gen.cfg.get('gazebo_sensors')}")
        elif feature == "vlinks" and variant is not None:
            gen.vlinks = add_variant_links(gen.cfg, variant, variant_base,
                                           rng)
            gen.notes.append(f"variant {variant!r} links {gen.vlinks}")
    return gen


def add_variant_links(cfg, variant, vbase, rng):
    """Override the boundary joint of one or two links of ``variant``.

    The variant's ``links: {<link>: {joint: ...}}`` (variant.py module
    docstring) is keyed by the link's internal name -- its key, before
    ``link_names:`` renames -- and overrides the limits, effort, velocity
    or type of the joint into that link.  Only movable boundary joints are
    picked; a revolute joint may turn continuous (then without limits).

    Returns
    -------
    dict
        ``{link key: joint override}`` added.
    """
    spec = cfg.setdefault("variants", {}).setdefault(variant, {})
    links = spec.setdefault("links", {}) or {}
    spec["links"] = links
    movable = [k for k, j in vbase.joints.items()
               if j.type in MOVABLE and j.mimic is None
               and not k.startswith("<") and k not in links]
    if not movable:
        return {}
    n = int(rng.integers(1, min(2, len(movable)) + 1))
    out = {}
    for k in rng.choice(movable, size=n, replace=False):
        k = str(k)
        joint = {}
        if vbase.joints[k].type == "revolute" and rng.random() < 0.25:
            joint["type"] = "continuous"
        else:
            lower = float(rng.choice([-2.0, -1.0, -0.5, 0.0]))
            upper = float(rng.choice([0.25, 0.5, 1.5]))
            for name, value in (("lower", lower), ("upper", upper)):
                if rng.random() < 0.7:
                    joint[name] = value
        if rng.random() < 0.5:
            joint["effort"] = float(rng.choice([1.5, 7.0]))
        if rng.random() < 0.5:
            joint["velocity"] = float(rng.choice([0.5, 4.0]))
        if not joint:
            joint["upper"] = 0.5
        links.setdefault(k, {})["joint"] = joint
        out[k] = joint
    return out


def add_sensors(cfg, base, rng, tag):
    """One or two ``gazebo_sensors:`` entries on distinct links of ``base``.

    ``link`` names the link by its key or by the name it has in the build
    so far (``link_names:`` already in ``cfg`` counted): either resolves
    (ros_export.place_sensor_frames: "a URDF link name, else resolved
    through LinkIndex").  ``type`` is ``imu`` or ``contact``; ``pose`` is
    left out, a translation, or a turned pose ``[x, y, z, roll, pitch,
    yaw]`` in the link's frame (jointcfg template, "Gazebo sensors").

    Returns
    -------
    list of tuple
        ``(sensor name, link key, type, pose or None)``.
    """
    pool = [k for k in base.links if not k.startswith("<")]
    if not pool:
        return []
    names = cfg.get("link_names") or {}
    sensors = cfg.setdefault("gazebo_sensors", []) or []
    cfg["gazebo_sensors"] = sensors
    out = []
    n = int(rng.integers(1, min(2, len(pool)) + 1))
    for k in rng.choice(pool, size=n, replace=False):
        k = str(k)
        name = f"{tag}_sensor{len(sensors)}"
        kind = str(rng.choice(["imu", "contact"]))
        shown = str(names.get(k) or base.links[k].name)
        if kind == "contact" and not _has_collision(cfg, base, k, shown):
            # a contact sensor reports its link's collisions; one on a link
            # left without any stops the build (a fault, not a combination)
            kind = "imu"
        entry = {"name": name, "type": kind,
                 "link": k if rng.random() < 0.5 else shown}
        pose = None
        how = rng.random()
        if how < 1 / 3:
            pose = [*(float(v) for v in rng.uniform(-0.05, 0.05, 3).round(4)),
                    0.0, 0.0, 0.0]
        elif how < 2 / 3:
            pose = [*(float(v) for v in rng.uniform(-0.05, 0.05, 3).round(4)),
                    *(float(v) for v in rng.uniform(-np.pi, np.pi, 3)
                      .round(3))]
        if pose is not None:
            entry["pose"] = pose
        sensors.append(entry)
        out.append((name, k, kind, pose))
    return out


def _has_collision(cfg, base, key, shown):
    """Whether link ``key`` keeps a collision under ``cfg``: it has one in
    ``base`` and ``frame_only:`` / ``mass_only:`` do not name it."""
    if not base.links[key].collisions:
        return False
    named = {str(v) for section in ("frame_only", "mass_only")
             for v in (cfg.get(section) or [])}
    return not named & {key, shown, base.links[key].name}


def read_sensors(pkg, urdf):
    """The sensors the build of ``urdf`` (a :class:`Urdf`) wrote beside
    ``pkg``: sensor name -> ``(link key, type, topic, update_rate, pose,
    collisions)``, the link by its key in ``urdf`` (``<missing>NAME`` when
    no link of ``urdf`` has that name)."""
    side = Path(pkg) / SENSORS_SIDECAR
    if not side.is_file():
        return {}
    key = {link.name: k for k, link in urdf.links.items()}
    out = {}
    for entry in yaml.safe_load(side.read_text(encoding="utf-8")) or []:
        link = str(entry.get("link"))
        pose = entry.get("pose")
        out[str(entry.get("name"))] = (
            key.get(link, f"<missing>{link}"), entry.get("type"),
            entry.get("topic"), entry.get("update_rate"),
            tuple(float(v) for v in pose) if pose is not None else None,
            tuple(entry["collisions"]) if entry.get("collisions") else None)
    return out


def add_ports(cfg, base, rng, tag, allowed=None):
    """One or two ``ports:`` entries on distinct non-root links of ``base``.

    ``parent`` is the link's key; ``xyz`` / ``rpy`` place the port in that
    link's frame (jointcfg module docstring, "Declare output ports").  A
    port without ``name`` is ``dummy_link`` when it is the first entry,
    ``dummy_linkN`` (N = its 1-based place) after (model.resolve_ports).
    The root is left out: the root frame keys move the root link's frame.

    Returns
    -------
    list of tuple
        ``(URDF link name, parent link key, 4x4 port in the parent link)``.
    """
    pool = [k for k in base.links if k != base.root and not k.startswith("<")
            and (allowed is None or k in allowed)]
    if not pool:
        return []
    ports = cfg.setdefault("ports", []) or []
    cfg["ports"] = ports
    out = []
    n = int(rng.integers(1, min(2, len(pool)) + 1))
    for k in rng.choice(pool, size=n, replace=False):
        k = str(k)
        xyz = [float(v) for v in rng.uniform(-0.05, 0.05, 3).round(4)]
        rpy = [float(v) for v in rng.uniform(-np.pi, np.pi, 3).round(3)]
        entry = {"parent": k, "xyz": xyz, "rpy": rpy}
        if rng.random() < 0.5:
            entry["name"] = f"{tag}_port{len(ports)}"
            name = entry["name"]
        else:
            name = ("dummy_link" if not ports
                    else f"dummy_link{len(ports) + 1}")
        ports.append(entry)
        out.append((name, k, origin_matrix(xyz, rpy)))
    return out


def frame_links(urdf):
    """The links with no key stamp, no shape and no mass on a fixed joint
    (ports, CAD coordinate system links), by URDF name -> key."""
    return {link.name: k for k, link in urdf.links.items()
            if k.startswith("<") and not link.visuals and not link.collisions
            and link.inertial is None and k in urdf.joints
            and urdf.joints[k].type == "fixed"}


def mesh_poses(urdf, q=None):
    """Each visual whose geometry (mesh file, scale) appears once in the
    URDF, in the root frame: geometry -> 4x4."""
    seen, out = set(), {}
    for key, place in placements(urdf, q).items():
        for (_o, geom, _m), T in zip(urdf.links[key].visuals,
                                     place["visuals"]):
            if geom in seen:
                out.pop(geom, None)
            else:
                out[geom] = T
            seen.add(geom)
    return out


def frames_on_parts(urdf, q=None):
    """Each frame link (:func:`frame_links`) seen from a part it rides on.

    The part is the first visual, with a geometry no other visual has, of
    the frame's parent link or the nearest ancestor that has one.

    Returns
    -------
    dict
        Frame link name -> ``(geometry, 4x4 frame in that visual)``.
    """
    T = poses(urdf, q)
    meshes = mesh_poses(urdf, q)
    out = {}
    for name, k in frame_links(urdf).items():
        link = urdf.joints[k].parent
        while True:
            geoms = [g for _o, g, _m in urdf.links[link].visuals
                     if g in meshes]
            if geoms or link not in urdf.joints:
                break
            link = urdf.joints[link].parent
        if geoms:
            out[name] = (geoms[0], np.linalg.inv(meshes[geoms[0]]) @ T[k])
    return out


def frame_differences(a, b, qa=None, qb=None, atol=1e-6, skip=()):
    """Frame links of ``a`` (but those named in ``skip``) that ``b`` lacks
    or holds elsewhere on the same part (see :func:`frames_on_parts`)."""
    fa = {n: v for n, v in frames_on_parts(a, qa).items() if n not in skip}
    fb = frame_links(b)
    Tb, meshes = poses(b, qb), mesh_poses(b, qb)
    out = []
    for name, (geom, rel) in sorted(fa.items()):
        if name not in fb:
            out.append(f"frame link {name!r} is missing")
        elif geom in meshes:
            got = np.linalg.inv(meshes[geom]) @ Tb[fb[name]]
            if not np.allclose(got, rel, atol=atol):
                out.append(f"frame link {name!r} moved on the part it "
                           f"rides on ({geom[:2]})")
    return out


# ------------------------------------------------------- CAD coordinates
COORDINATE_SYSTEMS = {
    "cs_floor": ((0.03, -0.12, 0.02), (0.0, 0.0, 0.7)),
    "cs_tool": ((-0.05, 0.04, 0.11), (0.4, -1.1, 2.0)),
}


def add_coordinate_systems(pkg):
    """Put :data:`COORDINATE_SYSTEMS` into ``pkg``'s graph.json as named
    coordinate systems of the top assembly (none of the examples has one).

    The build turns each into a frame-only link on the part it sits on
    (``coordinate_system_links:`` defaults to auto, model.py), and
    ``world_link:`` can name one.

    Returns
    -------
    dict
        Name -> 4x4 assembly-from-frame.
    """
    import json

    path = pkg / "graph.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    out = {name: origin_matrix(xyz, rpy)
           for name, (xyz, rpy) in COORDINATE_SYSTEMS.items()}
    graph["coordinate_systems"] = [
        {"name": name, "document_from_frame": [float(v)
                                               for v in T.reshape(-1)]}
        for name, T in out.items()]
    path.write_text(json.dumps(graph), encoding="utf-8")
    return out


# ------------------------------------------------------------- root frame
def add_frame(cfg, rng):
    """Re-orient and move the root frame: ``up_axis:``, ``root_rpy:``,
    ``root_xyz:`` and ``root_z_offset:`` (model._finalize_tree composes them
    in that order onto the base part's frame).

    Returns
    -------
    numpy.ndarray
        4x4: the new root frame in the old one (the old root frame being
        the base part's own, as with none of these keys).
    """
    from sw2robot.exporter.model import _up_axis_matrix

    frame = np.eye(4)
    if rng.random() < 0.5:
        cfg["up_axis"] = "z"
        frame = frame @ _up_axis_matrix("z")
    if rng.random() < 0.7:
        rpy = [float(v) for v in rng.uniform(-np.pi, np.pi, 3).round(3)]
        cfg["root_rpy"] = rpy
        frame = frame @ origin_matrix((0, 0, 0), rpy)
    if rng.random() < 0.5:
        xyz = [float(v) for v in rng.uniform(-0.1, 0.1, 3).round(4)]
        cfg["root_xyz"] = xyz
        frame = frame @ origin_matrix(xyz, (0, 0, 0))
    if rng.random() < 0.3:
        z = float(round(rng.uniform(-0.05, 0.05), 4))
        cfg["root_z_offset"] = z
        frame = frame @ origin_matrix((0, 0, z), (0, 0, 0))
    return frame


# ------------------------------------------------------------- kinematics
def origin_matrix(xyz, rpy):
    """4x4 of a URDF origin (``rpy``: fixed axes X, then Y, then Z)."""
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p), np.sin(p),
                              np.cos(y), np.sin(y))
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = rz @ ry @ rx
    T[:3, 3] = [float(v) for v in xyz]
    return T


def _motion(joint, q):
    T = np.eye(4)
    if joint.type in ("revolute", "continuous"):
        a = np.asarray(joint.axis, float)
        a = a / np.linalg.norm(a)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        T[:3, :3] = np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K
    elif joint.type == "prismatic":
        a = np.asarray(joint.axis, float)
        T[:3, 3] = q * a / np.linalg.norm(a)
    return T


def joint_values(urdf, q):
    """``q`` (child key -> value) with each mimic follower set from its
    master, and 0 for every joint not given."""
    out = {k: float(q.get(k, 0.0)) for k in urdf.joints}
    for k, j in urdf.joints.items():
        if j.mimic is not None and j.mimic[0] in out:
            out[k] = j.mimic[1] * out[j.mimic[0]] + j.mimic[2]
    return out


def poses(urdf, q=None):
    """Each link's frame in the root link's frame at joint values ``q``.

    Parameters
    ----------
    urdf : Urdf
    q : dict, optional
        Child key -> joint value (see :func:`joint_values`).

    Returns
    -------
    dict
        Link key -> 4x4.
    """
    q = joint_values(urdf, q or {})
    out = {urdf.root: np.eye(4)}
    pending = dict(urdf.joints)
    while pending:
        ready = [k for k, j in pending.items() if j.parent in out]
        if not ready:
            raise AssertionError(f"joints off the tree: {sorted(pending)}")
        for k in ready:
            j = pending.pop(k)
            out[k] = (out[j.parent] @ origin_matrix(j.origin[:3], j.origin[3:])
                      @ _motion(j, q[k]))
    return out


def random_q(urdf, rng):
    """Random values for the movable joints, inside their limits."""
    q = {}
    for k, j in urdf.joints.items():
        if j.type not in MOVABLE or j.mimic is not None:
            continue
        lo, hi = -1.0, 1.0
        if j.limit is not None and j.type != "continuous":
            lo = j.limit[0] if j.limit[0] is not None else lo
            hi = j.limit[1] if j.limit[1] is not None else hi
        q[k] = float(rng.uniform(lo, hi)) if hi > lo else float(lo)
    return q


def placements(urdf, q=None):
    """What a viewer and a simulator place, in the root frame, per link:
    each visual's pose, each collision's pose, and the inertial frame.

    Returns
    -------
    dict
        Link key -> dict with ``visuals`` / ``collisions`` (lists of 4x4)
        and ``inertial`` (4x4 or None).
    """
    out = {}
    for key, T in poses(urdf, q).items():
        link = urdf.links[key]
        out[key] = {
            "visuals": [T @ origin_matrix(o[:3], o[3:])
                        for o, _g, _m in link.visuals],
            "collisions": [T @ origin_matrix(o[:3], o[3:])
                           for o, _g in link.collisions],
            "inertial": (T @ origin_matrix(link.inertial[0][:3],
                                           link.inertial[0][3:])
                         if link.inertial is not None else None),
        }
    return out


def world_inertia(urdf, key, T_link):
    """The inertia tensor of link ``key`` about its COM, in the root frame."""
    inertial = urdf.links[key].inertial
    ixx, ixy, ixz, iyy, iyz, izz = inertial[2]
    I = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
    R = (T_link @ origin_matrix(inertial[0][:3], inertial[0][3:]))[:3, :3]
    return R @ I @ R.T


# ------------------------------------------------------------- shrinking
def shrink(items, fails):
    """Greedily drop items while ``fails(items)`` stays true.

    Parameters
    ----------
    items : list
    fails : callable
        ``fails(list) -> bool``.

    Returns
    -------
    list
        A subset of ``items`` that still fails, none of whose items can be
        dropped alone.
    """
    items = list(items)
    i = 0
    while i < len(items):
        trial = items[:i] + items[i + 1:]
        if fails(trial):
            items = trial
        else:
            i += 1
    return items


# ------------------------------------------------------------------- base
def pick_base(cfg, urdf, rng):
    """Another part to write as ``base:``, and whether a ``joints:`` row
    names it.

    Half the time, when the model has one, the pick is a part no row names:
    the build hangs it on the part its mates bond it to (the
    ``_unlisted_riders`` walk of ``model._config_parent_map``), so as the
    base it must carry the robot the same way -- the tree turned around at
    that part, as a row's child is (#469: make-root).  Otherwise it is a
    part some row names.

    Parameters
    ----------
    cfg : dict
    urdf : Urdf
        The build of ``cfg``.
    rng : numpy.random.Generator

    Returns
    -------
    tuple of (str, bool)
        The part's key and True when it is in no row.
    """
    named = {str(r.get(e)) for r in _rows(cfg) for e in ("parent", "child")}
    parts = sorted(k for k in urdf.links if k != urdf.root
                   and not k.startswith("<"))
    unlisted = [k for k in parts if k not in named]
    listed = [k for k in parts if k in named]
    pool = unlisted if unlisted and (not listed or rng.random() < 0.5) \
        else listed
    return pool[int(rng.integers(len(pool)))], pool is unlisted


# ------------------------------------------------------------------- flip
def flip_row(cfg, urdf, child):
    """``cfg`` with the joint into ``child`` turned around, as the editor's
    ``f`` writes it: ``flip_axis:`` toggled, the row's own ``lower:`` /
    ``upper:`` and ``mimic:`` rewritten in the flipped sense, and every
    mimic of this joint given the opposite multiplier.

    model._finalize_tree: "Limits and mimic written in the config are
    already in the flipped sense (the editor converts them when it toggles
    the flag); travel the build derived itself ... is converted here."  So
    the joint moving by ``-q`` puts every part where ``q`` did before.

    Parameters
    ----------
    cfg : dict
    urdf : Urdf
        The build of ``cfg`` (names the master references may use).
    child : str
        The child link key of a ``joints:`` row.

    Returns
    -------
    dict
    """
    out = copy.deepcopy(cfg)
    row = next(r for r in _rows(out) if str(r.get("child")) == child)
    row["flip_axis"] = not row.get("flip_axis", False)
    if row.get("lower") is not None and row.get("upper") is not None:
        row["lower"], row["upper"] = -float(row["upper"]), -float(row["lower"])
    m = row.get("mimic")
    if isinstance(m, dict):
        m["multiplier"] = -float(m.get("multiplier", 1.0))
        m["offset"] = -float(m.get("offset", 0.0))
    names = {joint_id(urdf, child), urdf.joints[child].name}
    names |= {str(k) for k, v in (out.get("joint_names") or {}).items()
              if str(v) == urdf.joints[child].name}
    for r in _rows(out):
        rm = r.get("mimic")
        if isinstance(rm, dict) and str(rm.get("joint")) in names:
            rm["multiplier"] = -float(rm.get("multiplier", 1.0))
    return out
