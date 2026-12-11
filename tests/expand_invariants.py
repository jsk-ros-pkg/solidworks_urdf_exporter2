"""Expanding a sub-assembly must not change the robot.

Whether a CAD sub-assembly instance is built as its parts (expanded) or as
one link (kept whole, by ``no_expand:`` or by a build variant) is a choice of
representation.  The physical robot is the same either way, so a build of
each must agree on:

* the total mass of all links, and the whole robot's centre of mass at the
  zero pose;
* where every part is at the zero pose: in the expanded build the part's own
  link (or, in a variant, the visual of the link it was merged into), in the
  whole build the instance link with the part's offset inside the instance;
* which parts move against each other (build variants only): two parts that
  are not both inside one collapsed instance are rigidly joined in one build
  exactly when they are in the other, and a part of the coarser build moves
  about no joint axis the finer build does not have.  A part inside a
  collapsed instance takes part only when the expanded build holds it
  rigidly to the part that holds the instance in place (Fixed, or mated to
  the sub-assembly itself): a part that moves inside the instance rightly
  stops moving when the instance becomes one link;
* the stops of a limit mate inside an expanded instance: at the URDF joint's
  ``lower`` and ``upper`` the moving part sits where the mate stops it, as
  the sub-assembly document defines the stop (the extracted range counts
  from the document's pose), whatever pose the instance has in the robot.

Every part is named by its link key, the ``sw2robot key=`` stamp of its
link or the ``sw2robot part=`` stamp of its visual in a merged link: an
expanded part's key is its instance's key and its own link name joined by
``__``, as ``_expand_one`` names it.  The CAD poses come from ``graph.json``
(``deep_worlds`` for a part posed by a flexible instance, the instance pose
times the document pose otherwise).

Tolerances.  Poses at the zero pose are checked to 1e-6 m / 1e-6 rad
(origins are printed with 10 significant digits).  The URDF prints masses
and ``<limit>`` values with 6 significant digits, so a sum of rounded masses
and one rounded mass agree to 1e-5 relative only, the centre of mass moves
with that rounding by up to ~1e-5 of the robot's size, and a stop pose is
rounded by up to ~5e-6 of the stop value: those three checks use 1e-5
(relative mass) and 2e-5 (metres / radians).
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from mate_graphs import Urdf

from sw2robot.exporter.model import safe_name

POSE_TOL = 1e-6
MASS_RTOL = 1e-5
COM_TOL = 1e-5
STOP_TOL = 2e-5
MOVABLE = ("revolute", "continuous", "prismatic")
# report at most this many lines of one kind
MAX_LINES = 8


# ------------------------------------------------------------------ CAD side
@dataclass
class CadPart:
    """One component of ``graph.json`` with its pose in the robot.

    Attributes
    ----------
    key : str
        Its link key in an expanded build.
    path : str
        Its instance path (``outer-1/inner-1/part-1``).
    world : numpy.ndarray
        4x4 pose in the robot.
    local : numpy.ndarray
        4x4 pose in its parent sub-assembly document (``world`` for a
        top-level component).
    is_subassembly : bool
        True for a sub-assembly instance.
    part_path : str or None
        The file it is an instance of.
    link_name : str
        Its own link name in its document.
    has_mesh : bool
        True when it has a mesh, so a URDF shows where it is.
    parent : str or None
        Key of the instance it is in; None at the top level.
    anchored : bool
        True when it is Fixed in its sub-assembly document or mated to the
        document itself (``ground``): what holds its instance in place.
    """

    key: str
    path: str
    world: np.ndarray
    local: np.ndarray
    is_subassembly: bool
    part_path: str | None
    link_name: str
    has_mesh: bool
    parent: str | None = None
    anchored: bool = False


def _matrix(values):
    return np.array(values, float).reshape(4, 4)


def cad_parts(graph):
    """Every component of a graph, sub-assembly contents included.

    Parameters
    ----------
    graph : dict
        The loaded ``graph.json``.

    Returns
    -------
    dict
        Link key -> :class:`CadPart`.  Suppressed (``hidden``) components
        are left out.
    """
    subs = graph.get("subassemblies") or {}
    deep = graph.get("deep_worlds") or {}
    hidden = set(graph.get("hidden") or [])
    out = {}

    def visit(rec, key, path, world, local, parent=None, anchored=False):
        if path in hidden:
            return
        part = CadPart(key=key, path=path, world=world, local=local,
                       is_subassembly=bool(rec.get("is_subassembly")),
                       part_path=rec.get("part_path"),
                       link_name=rec["link_name"],
                       has_mesh=bool(rec.get("mesh_file")), parent=parent,
                       anchored=anchored)
        out[key] = part
        sub = subs.get(rec.get("part_path")) if part.is_subassembly else None
        ground = set((sub or {}).get("ground") or [])
        for cs in (sub or {}).get("components", []):
            child_path = f"{path}/{cs['name']}"
            child_local = _matrix(cs["world"])
            child_world = (_matrix(deep[child_path]) if child_path in deep
                           else world @ child_local)
            visit(cs, safe_name(f"{key}__{cs['link_name']}"), child_path,
                  child_world, child_local, parent=key,
                  anchored=bool(cs.get("fixed")) or cs["name"] in ground)

    for rec in graph["components"]:
        world = _matrix(rec["world"])
        visit(rec, rec["link_name"], rec["name"], world, world)
    return out


def anchors(cad, instance):
    """The parts that hold an instance in place: anchored in it, through
    anchored sub-assemblies all the way down.

    Parameters
    ----------
    cad : dict
        From :func:`cad_parts`.
    instance : str
        An instance's key.

    Returns
    -------
    list of str
        Sorted part keys.
    """
    out = []
    for k, p in cad.items():
        if p.is_subassembly or not _inside(k, instance):
            continue
        cur, held = p, True
        while cur.key != instance:
            held = held and cur.anchored
            cur = cad[cur.parent]
        if held:
            out.append(k)
    return sorted(out)


def instance_keys(cad, part_path):
    """Link keys of every instance of one sub-assembly file.

    Parameters
    ----------
    cad : dict
        From :func:`cad_parts`.
    part_path : str
        The sub-assembly file, as ``graph.json`` keys ``subassemblies``.

    Returns
    -------
    list of str
        Sorted keys.
    """
    return sorted(k for k, p in cad.items()
                  if p.is_subassembly and p.part_path == part_path)


def leaves(cad):
    """Keys of the parts (not sub-assemblies) a URDF can show."""
    return sorted(k for k, p in cad.items()
                  if not p.is_subassembly and p.has_mesh)


def _inside(key, instance):
    return key.startswith(instance + "__")


# ----------------------------------------------------------------- URDF side
@dataclass
class Built:
    """A built URDF: its kinematics and where each part is drawn.

    Attributes
    ----------
    urdf : mate_graphs.Urdf
        Joints, inertials and forward kinematics.
    parts : dict
        Part key -> ``(link name, 4x4 visual origin)``: a link with one
        visual is keyed by its ``sw2robot key=``, each visual of a merged
        link by its ``sw2robot part=``.
    path : pathlib.Path
        The URDF file.
    """

    urdf: Urdf
    parts: dict
    path: Path
    _rooted: dict = field(default_factory=dict)

    @classmethod
    def parse(cls, path):
        """Read a URDF file."""
        urdf = Urdf.parse(str(path))
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        root = ET.parse(str(path), parser=parser).getroot()
        parts = {}
        for link in root.findall("link"):
            key = _stamp(link, "key")
            visuals = link.findall("visual")
            for vis in visuals:
                part = _stamp(vis, "part")
                if part is None and len(visuals) == 1:
                    part = key
                if part is not None:
                    parts[part] = (link.get("name"),
                                   _origin(vis.find("origin")))
        return cls(urdf, parts, Path(path))

    def link_of(self, cad, key):
        """The link a part is in, and the part's pose in that link.

        A part inside a whole instance is in the instance's link, at its
        offset in the instance (from the CAD poses).

        Returns
        -------
        tuple or None
            ``(link name, 4x4)``; None when the URDF holds neither the part
            nor an instance around it.
        """
        if key in self.parts:
            return self.parts[key]
        for outer in sorted((k for k in self.parts if _inside(key, k)),
                            key=len, reverse=True):
            if outer in cad:
                link, vis = self.parts[outer]
                offset = np.linalg.inv(cad[outer].world) @ cad[key].world
                return link, vis @ offset
        return None

    def pose(self, cad, key, q=None):
        """World pose of a part at joint values ``q`` (joint name -> value),
        or None when the URDF does not hold it."""
        found = self.link_of(cad, key)
        if found is None:
            return None
        link, offset = found
        return self.urdf.link_poses(q)[link] @ offset

    def movable_above(self, link):
        """Names of the movable joints between the root and ``link``."""
        if link not in self._rooted:
            by_child = {j.child: j for j in self.urdf.joints.values()}
            out, cur = set(), link
            while cur in by_child:
                j = by_child[cur]
                if j.type in MOVABLE:
                    out.add(j.name)
                cur = j.parent
            self._rooted[link] = frozenset(out)
        return self._rooted[link]

    def mass(self):
        """Total mass and centre of mass (world, zero pose)."""
        poses = self.urdf.link_poses()
        total, moment = 0.0, np.zeros(3)
        for link, (m, com, _inertia) in self.urdf.inertials.items():
            total += m
            moment += m * (poses[link] @ np.append(com, 1.0))[:3]
        return total, moment / total


def _stamp(elem, what):
    for node in elem:
        if node.tag is ET.Comment:
            m = re.search(rf'sw2robot {what}="([^"]*)"', node.text or "")
            if m:
                return m.group(1)
    return None


def _origin(elem):
    from mate_graphs import _origin as origin

    return origin(elem)


# --------------------------------------------------------------- comparisons
def _gap(a, b):
    """Translation (m) and rotation (rad) between two 4x4 poses."""
    rel = np.linalg.inv(a) @ b
    cos = np.clip((np.trace(rel[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), float(np.arccos(cos))


def _reference(cad, fine, coarse, collapsed):
    """A part both builds hold as itself, outside every collapsed instance:
    poses are compared in its frame, so the two roots need not agree."""
    both = [k for k in leaves(cad) if k in fine.parts and k in coarse.parts
            and not any(_inside(k, c) for c in collapsed)]
    if not both:
        raise AssertionError("no part is drawn the same way in both builds")
    root_key = next((k for k, (link, _o) in fine.parts.items()
                     if link == fine.urdf.root and k in both), None)
    return root_key or both[0]


def _line(built, joint, poses, ref):
    """A movable joint's axis in the reference frame, as a comparable
    ``(type, direction, point)`` (direction sign-normalised)."""
    j = built.urdf.joints[joint]
    frame = np.linalg.inv(ref) @ poses[j.child]
    d = frame[:3, :3] @ (np.asarray(j.axis, float) / np.linalg.norm(j.axis))
    if d[np.argmax(np.abs(d))] < 0:
        d = -d
    kind = "prismatic" if j.type == "prismatic" else "rotary"
    return kind, d, frame[:3, 3]


def _same_line(a, b):
    if a[0] != b[0] or abs(float(a[1] @ b[1])) < 1.0 - POSE_TOL:
        return False
    if a[0] == "prismatic":
        return True
    off = b[2] - a[2]
    return float(np.linalg.norm(off - (off @ a[1]) * a[1])) <= POSE_TOL


def differences(cad, fine, coarse, collapsed, motion=True):
    """How a build with some instances collapsed differs from the finer one.

    Parameters
    ----------
    cad : dict
        From :func:`cad_parts`.
    fine : Built
        The build with the instances expanded.
    coarse : Built
        The build with the instances in ``collapsed`` each one link (kept
        whole, or merged by a variant).
    collapsed : list of str
        Link keys of the collapsed instances.
    motion : bool
        Also check which parts move against each other.  True for a build
        variant, which keeps a joint that drives a mount across the group
        boundary; False for ``no_expand:``, which keeps the instance's
        inside rigid, so a part moved by a joint inside it rightly stops
        moving.

    Returns
    -------
    list of str
        One line per violated invariant (empty when the builds agree).
    """
    out = []
    ref_key = _reference(cad, fine, coarse, collapsed)
    ref_f, ref_c = fine.pose(cad, ref_key), coarse.pose(cad, ref_key)

    (mf, cf), (mc, cc) = fine.mass(), coarse.mass()
    if abs(mf - mc) > MASS_RTOL * max(mf, mc):
        out.append(f"total mass {mf:.6g} kg expanded, {mc:.6g} kg "
                   f"collapsed")
    com_f = (np.linalg.inv(ref_f) @ np.append(cf, 1.0))[:3]
    com_c = (np.linalg.inv(ref_c) @ np.append(cc, 1.0))[:3]
    if np.linalg.norm(com_f - com_c) > COM_TOL:
        out.append(f"centre of mass {np.round(com_f, 6).tolist()} expanded, "
                   f"{np.round(com_c, 6).tolist()} collapsed (in "
                   f"{ref_key!r})")

    keys = [k for k in leaves(cad)
            if fine.link_of(cad, k) is not None
            or coarse.link_of(cad, k) is not None]
    moved = []
    for k in keys:
        pf, pc = fine.pose(cad, k), coarse.pose(cad, k)
        if pf is None or pc is None:
            moved.append(f"part {k!r} is not in the "
                         f"{'expanded' if pf is None else 'collapsed'} URDF")
            continue
        dt, dr = _gap(np.linalg.inv(ref_f) @ pf, np.linalg.inv(ref_c) @ pc)
        if dt > POSE_TOL or dr > POSE_TOL:
            moved.append(f"part {k!r} is {dt * 1000:.4g} mm and "
                         f"{np.degrees(dr):.4g} deg from where the expanded "
                         f"build puts it")
    out += moved[:MAX_LINES]
    if not motion:
        return out

    def above(built, k):
        found = built.link_of(cad, k)
        return built.movable_above(found[0]) if found else None

    def follows(k):
        # a part inside a collapsed instance moves with that instance only
        # when the expanded build holds it to the instance's anchor
        for c in collapsed:
            if _inside(k, c):
                hold = [above(fine, a) for a in anchors(cad, c)
                        if above(fine, a) is not None]
                return bool(hold) and above(fine, k) == hold[0]
        return True

    moving = []
    held = [k for k in keys if above(fine, k) is not None
            and above(coarse, k) is not None and follows(k)]
    for i, k1 in enumerate(held):
        for k2 in held[i + 1:]:
            if any(_inside(k1, c) and _inside(k2, c) for c in collapsed):
                continue
            rigid_f = above(fine, k1) == above(fine, k2)
            rigid_c = above(coarse, k1) == above(coarse, k2)
            if rigid_f != rigid_c:
                moving.append(
                    f"parts {k1!r} and {k2!r} are "
                    f"{'rigidly joined' if rigid_f else 'movable'} expanded "
                    f"but {'rigidly joined' if rigid_c else 'movable'} "
                    f"collapsed")
    out += moving[:MAX_LINES]

    poses_f, poses_c = fine.urdf.link_poses(), coarse.urdf.link_poses()
    ref_link_f = fine.link_of(cad, ref_key)[0]
    ref_link_c = coarse.link_of(cad, ref_key)[0]
    axes = []
    for k in held:
        lines_f = [_line(fine, j, poses_f, ref_f) for j in
                   above(fine, k) ^ fine.movable_above(ref_link_f)]
        for j in above(coarse, k) ^ coarse.movable_above(ref_link_c):
            line = _line(coarse, j, poses_c, ref_c)
            if not any(_same_line(line, x) for x in lines_f):
                axes.append(f"part {k!r} moves about joint {j!r} collapsed, "
                            f"an axis the expanded build does not move it "
                            f"about")
    out += sorted(set(axes))[:MAX_LINES]
    return out


# --------------------------------------------------------------- limit stops
def _doc_motion(lj, s):
    """Motion of side ``a`` against side ``b`` by ``s`` along the mate, in
    the sub-assembly document's frame."""
    d = np.asarray(lj["axis_dir"], float)
    d = d / np.linalg.norm(d)
    t = np.eye(4)
    if lj["type"] == "prismatic":
        t[:3, 3] = s * d
        return t
    k = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]])
    t[:3, :3] = np.eye(3) + np.sin(s) * k + (1 - np.cos(s)) * k @ k
    p = np.asarray(lj["axis_point"], float)
    t[:3, 3] = p - t[:3, :3] @ p
    return t


def stop_differences(graph, cad, fine):
    """Limit mates inside expanded instances whose stops moved.

    The stop pose of side ``a`` relative to side ``b`` follows from the
    sub-assembly document alone: the extracted ``lower``/``upper`` count
    from the document's pose, so ``a`` at a stop ``s`` is the document pose
    of ``a`` moved by ``s`` along the mate.  The URDF joint between the two
    parts, set to its ``lower`` and ``upper``, must give those two relative
    poses (in either order: the joint may run from ``a`` to ``b`` or back).

    Parameters
    ----------
    graph : dict
        The loaded ``graph.json``.
    cad : dict
        From :func:`cad_parts`.
    fine : Built
        A build with the instances expanded.

    Returns
    -------
    list of str
        One line per limit mate whose stops are not the document's.
    """
    subs = graph.get("subassemblies") or {}
    out = []
    for inst in sorted(k for k, p in cad.items() if p.is_subassembly):
        sub = subs.get(cad[inst].part_path) or {}
        links = {c["name"]: safe_name(f"{inst}__{c['link_name']}")
                 for c in sub.get("components", [])}
        for lj in sub.get("limit_joints") or []:
            ka, kb = links.get(lj["a"]), links.get(lj["b"])
            if ka not in fine.parts or kb not in fine.parts:
                continue
            la, lb = fine.parts[ka][0], fine.parts[kb][0]
            between = fine.movable_above(la) ^ fine.movable_above(lb)
            label = f"limit mate {ka!r} <-> {kb!r}"
            if len(between) != 1:
                out.append(f"{label}: {len(between)} movable joints between "
                           f"the two parts, expected 1")
                continue
            joint = fine.urdf.joints[next(iter(between))]
            want = [np.linalg.inv(cad[kb].local) @ _doc_motion(lj, s)
                    @ cad[ka].local for s in (lj["lower"], lj["upper"])]
            got = []
            for q in (joint.lower, joint.upper):
                values = {joint.name: q}
                got.append(np.linalg.inv(fine.pose(cad, kb, values))
                           @ fine.pose(cad, ka, values))

            def close(x, y):
                return max(_gap(x, y)) <= STOP_TOL

            if not ((close(got[0], want[0]) and close(got[1], want[1]))
                    or (close(got[0], want[1]) and close(got[1], want[0]))):
                miss = min(max(_gap(g, w)) for g in got for w in want)
                unit = "deg" if lj["type"] == "revolute" else "mm"
                scale = (np.degrees(1.0) if lj["type"] == "revolute"
                         else 1000.0)
                out.append(
                    f"{label}: URDF {joint.name!r} stops at "
                    f"[{joint.lower * scale:.4g}, {joint.upper * scale:.4g}] "
                    f"{unit} do not put {ka!r} where the mate stops it "
                    f"(document range [{lj['lower'] * scale:.4g}, "
                    f"{lj['upper'] * scale:.4g}] {unit}; nearest stop off "
                    f"by {miss:.4g})")
    return out


# --------------------------------------------------------------------- build
def _touch_meshes(pkg, node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "mesh_file" and isinstance(value, str) and value:
                path = pkg.joinpath(*re.split(r"[\\/]", value))
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.touch()
            else:
                _touch_meshes(pkg, value)
    elif isinstance(node, list):
        for value in node:
            _touch_meshes(pkg, value)


def build(graph, pkg, config=None, variant=None, meshes=True):
    """Write ``graph`` as a package and build it.

    Parameters
    ----------
    graph : dict
        The ``graph.json`` to write.
    pkg : pathlib.Path
        The package directory (created).
    config : str, optional
        A joint config (YAML text).
    variant : str, optional
        Build this variant of the config instead of the normal URDF.
    meshes : bool
        Create an empty file for every mesh the graph names that does not
        exist yet (the joints and masses do not depend on mesh contents).

    Returns
    -------
    Built
    """
    from sw2robot.exporter.export import build as _build

    pkg = Path(pkg)
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    if meshes:
        _touch_meshes(pkg, graph)
    config_path = None
    if config is not None:
        config_path = pkg / f"{pkg.name}.joints.yaml"
        config_path.write_text(config, encoding="utf-8")
    _build(str(pkg), config_path=str(config_path) if config_path else None,
           check_geometry=False, variant=variant)
    stem = graph["robot_name"] + (f"_{variant}" if variant else "")
    return Built.parse(pkg / "urdf" / f"{stem}.urdf")
