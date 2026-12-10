"""The exported formats describe one robot.

Each case builds one example (or variant) through the ``build`` path or the
editor's ZIP export (the cases of :mod:`test_export_consumers`), then reads
back every model it wrote -- the working URDF, the ROS package URDF, the URDF
``xacro`` makes of the ROS 2 control xacro, the Isaac Sim URDF and the MJCF
MuJoCo compiles -- and compares what must not depend on the format:

- the movable joints: names, type, limits (and effort / velocity across URDFs)
- the total mass, and the mass each movable joint carries (its child subtree)
- the geometry of the joints at the zero pose, in terms no choice of link
  frame changes: the angle between every two joint axes, the distance between
  every two revolute axis lines, the distance from the centre of mass to each
  revolute axis line

Merging fixed links, folding mass-only links, re-zeroing link frames and
welding or freeing the base all leave these alone, so any difference is a
format that lost or changed part of the robot.
"""
from __future__ import annotations

import glob
import itertools
import os

import numpy as np
import pytest
from test_export_consumers import (
    FAST_EDITOR,
    FAST_ROWS,
    SLOW_EDITOR,
    SLOW_ROWS,
    TARGETS,
    _ament_prefix,
    _cases,
    _package_dirs,
    _ros_bash,
    _row_id,
    _target_id,
    _xacro_arg_sets,
    build_target,
    consumers,
    editor_export,
)

MASS_RTOL = 1e-4
MASS_ATOL = 1e-6
LEN_ATOL = 1e-4      # m
ANG_ATOL = 1e-4      # rad
MOVABLE = ("revolute", "continuous", "prismatic")


def _xyz_rpy(el):
    if el is None:
        return np.eye(4)
    xyz = [float(v) for v in (el.get("xyz") or "0 0 0").split()]
    r, p, y = [float(v) for v in (el.get("rpy") or "0 0 0").split()]
    cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p), np.sin(p),
                              np.cos(y), np.sin(y))
    T = np.eye(4)
    T[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    T[:3, 3] = xyz
    return T


def urdf_model(text):
    """The format-free summary of a URDF (see :func:`compare`)."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(text)
    links = {}
    for link in root.findall("link"):
        inertial = link.find("inertial")
        mass, com = 0.0, np.zeros(3)
        if inertial is not None and inertial.find("mass") is not None:
            mass = float(inertial.find("mass").get("value"))
            com = _xyz_rpy(inertial.find("origin"))[:3, 3]
        links[link.get("name")] = (mass, com)
    joints = {}
    children = {}
    has_parent = set()
    for j in root.findall("joint"):
        parent = j.find("parent").get("link")
        child = j.find("child").get("link")
        children.setdefault(parent, []).append(j)
        has_parent.add(child)
    roots = [n for n in links if n not in has_parent]
    assert len(roots) == 1, f"URDF has roots {roots}"
    world = {roots[0]: np.eye(4)}
    subtree = {}

    def walk(link):
        total = links[link][0]
        for j in children.get(link, []):
            child = j.find("child").get("link")
            T = world[link] @ _xyz_rpy(j.find("origin"))
            world[child] = T
            m = walk(child)
            total += m
            if j.get("type") in MOVABLE:
                axis = np.array([float(v) for v in (
                    j.find("axis").get("xyz") if j.find("axis") is not None
                    else "1 0 0").split()])
                limit = j.find("limit")
                lim = {}
                if limit is not None:
                    for k in ("lower", "upper", "effort", "velocity"):
                        if limit.get(k) is not None:
                            lim[k] = float(limit.get(k))
                limited = j.get("type") != "continuous"
                joints[j.get("name")] = {
                    "type": "slide" if j.get("type") == "prismatic"
                    else "hinge",
                    "limited": limited,
                    "range": ((lim.get("lower", 0.0), lim.get("upper", 0.0))
                              if limited else None),
                    "effort": lim.get("effort"),
                    "velocity": lim.get("velocity"),
                    "point": T[:3, 3],
                    "dir": T[:3, :3] @ (axis / np.linalg.norm(axis)),
                    "subtree_mass": m,
                }
        subtree[link] = total
        return total

    total = walk(roots[0])
    com = sum((links[n][0] * (world[n] @ np.append(links[n][1], 1))[:3]
               for n in links if n in world), np.zeros(3))
    return {"joints": joints, "mass": total,
            "com": com / total if total else com}


def mjcf_model(path):
    import mujoco
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    joints = {}
    for j in range(m.njnt):
        jt = int(m.jnt_type[j])
        hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
        if jt not in (hinge, int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        limited = bool(m.jnt_limited[j])
        joints[name] = {
            "type": "hinge" if jt == hinge else "slide",
            "limited": limited,
            "range": tuple(m.jnt_range[j]) if limited else None,
            "point": np.array(d.xanchor[j]),
            "dir": np.array(d.xaxis[j]),
            "subtree_mass": float(m.body_subtreemass[m.jnt_bodyid[j]]),
        }
    return {"joints": joints, "mass": float(m.body_subtreemass[0]),
            "com": np.array(d.subtree_com[0])}


def _line_distance(p1, d1, p2, d2, parallel):
    """Distance between two axis lines.  ``parallel`` picks the formula, and
    is decided once from the reference model so both sides use the same one:
    for axes within ``ANG_ATOL`` of parallel the skew-line formula divides by
    the near-zero |d1 x d2|, and rounding in the ninth digit of an axis turns
    the result anywhere between 0 and the true distance."""
    if parallel:                       # point-to-line, symmetrised
        v = p2 - p1
        return float((np.linalg.norm(v - np.dot(v, d1) * d1)
                      + np.linalg.norm(v - np.dot(v, d2) * d2)) / 2)
    n = np.cross(d1, d2)
    return float(abs(np.dot(p2 - p1, n)) / np.linalg.norm(n))


def _point_line(c, p, d):
    v = c - p
    return float(np.linalg.norm(v - np.dot(v, d) * d))


# scikit-robot's urdf_to_mjcf (0.4.30, the latest release) writes a URDF
# joint whose lower == upper as range="lo lo" with no `limited`; MuJoCo reads
# that as an unlimited joint (and refuses limited="true" on a zero-width
# range), so a joint the URDF locks turns freely in the MJCF.
UPSTREAM_ZERO_WIDTH = "[upstream: zero-width range dropped by urdf_to_mjcf] "


def _zero_width_lost(ref_joint, joint, name):
    return (name.endswith(".xml") and ref_joint["limited"]
            and not joint["limited"] and ref_joint["range"] is not None
            and ref_joint["range"][0] == ref_joint["range"][1])


def compare(ref_name, ref, name, other, with_drive=True):
    """Every difference between two summaries, as readable strings."""
    out = []
    rj, oj = ref["joints"], other["joints"]
    if set(rj) != set(oj):
        out.append(f"{name}: movable joints differ from {ref_name}: "
                   f"missing {sorted(set(rj) - set(oj))}, "
                   f"extra {sorted(set(oj) - set(rj))}")
    if not np.isclose(ref["mass"], other["mass"], rtol=MASS_RTOL,
                      atol=MASS_ATOL):
        out.append(f"{name}: total mass {other['mass']:.6g} != "
                   f"{ref_name} {ref['mass']:.6g}")
    common = sorted(set(rj) & set(oj))
    for j in common:
        a, b = rj[j], oj[j]
        for k in ("type", "limited"):
            if a[k] != b[k]:
                out.append(f"{name}: joint {j} {k} {b[k]} != {a[k]}")
                if k == "limited" and _zero_width_lost(a, b, name):
                    out[-1] = UPSTREAM_ZERO_WIDTH + out[-1]
        if a["range"] and b["range"] and not np.allclose(
                a["range"], b["range"], atol=1e-5):
            out.append(f"{name}: joint {j} range {b['range']} != {a['range']}")
        if with_drive:
            for k in ("effort", "velocity"):
                if a.get(k) != b.get(k):
                    out.append(f"{name}: joint {j} {k} {b.get(k)} != "
                               f"{a.get(k)}")
        if not np.isclose(a["subtree_mass"], b["subtree_mass"],
                          rtol=MASS_RTOL, atol=MASS_ATOL):
            out.append(f"{name}: mass moved by joint {j} "
                       f"{b['subtree_mass']:.6g} != {a['subtree_mass']:.6g}")
    for j, k in itertools.combinations(common, 2):
        ang_a = np.arccos(np.clip(abs(np.dot(rj[j]["dir"], rj[k]["dir"])),
                                  -1, 1))
        ang_b = np.arccos(np.clip(abs(np.dot(oj[j]["dir"], oj[k]["dir"])),
                                  -1, 1))
        if abs(ang_a - ang_b) > ANG_ATOL:
            out.append(f"{name}: angle between axes {j} / {k} "
                       f"{ang_b:.6f} != {ang_a:.6f}")
        if rj[j]["type"] == rj[k]["type"] == "hinge":
            parallel = np.linalg.norm(np.cross(rj[j]["dir"],
                                               rj[k]["dir"])) < ANG_ATOL
            da = _line_distance(rj[j]["point"], rj[j]["dir"],
                                rj[k]["point"], rj[k]["dir"], parallel)
            db = _line_distance(oj[j]["point"], oj[j]["dir"],
                                oj[k]["point"], oj[k]["dir"], parallel)
            if abs(da - db) > LEN_ATOL:
                out.append(f"{name}: distance between axes {j} / {k} "
                           f"{db:.6f} != {da:.6f}")
    for j in common:
        if rj[j]["type"] != "hinge":
            continue
        da = _point_line(ref["com"], rj[j]["point"], rj[j]["dir"])
        db = _point_line(other["com"], oj[j]["point"], oj[j]["dir"])
        if abs(da - db) > LEN_ATOL:
            out.append(f"{name}: centre of mass to axis {j} {db:.6f} != "
                       f"{da:.6f}")
    return out


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def models_of(out_root, tmp):
    """``{label: summary}`` for every model under ``out_root``."""
    c = consumers()
    packages = _package_dirs(out_root)
    found = {}
    for urdf in sorted(glob.glob(os.path.join(out_root, "**", "*.urdf"),
                                 recursive=True)):
        found[os.path.relpath(urdf, out_root)] = urdf_model(_read(urdf))
    if c.xacro:
        prefix = None
        for x in sorted(glob.glob(os.path.join(out_root, "**",
                                               "*_control.urdf.xacro"),
                                  recursive=True)):
            pkg_dir = os.path.dirname(os.path.dirname(x))
            prefix = prefix or _ament_prefix(out_root, packages, tmp)
            for args in _xacro_arg_sets(pkg_dir, os.path.relpath(x, pkg_dir)):
                argv = " ".join(f"'{k}:={v}'" for k, v in args.items())
                r = _ros_bash(c.ros_setup, prefix, f"xacro '{x}' {argv}")
                assert r.returncode == 0, r.stderr   # test_export_consumers
                found[f"xacro {os.path.relpath(x, out_root)} {argv}"] = \
                    urdf_model(r.stdout)
    if c.mujoco is not None:
        for x in sorted(glob.glob(os.path.join(out_root, "*_mjcf", "**",
                                               "*.xml"), recursive=True)):
            found[os.path.relpath(x, out_root)] = mjcf_model(x)
    return found


def _check(models, what, reference=None):
    assert models, f"{what}: no model written"
    ref_name = reference or sorted(models)[0]
    ref = models[ref_name]
    problems = []
    for name, model in sorted(models.items()):
        if name == ref_name:
            continue
        problems += compare(ref_name, ref, name, model,
                            with_drive="mjcf" not in name)
    upstream = [p for p in problems if p.startswith(UPSTREAM_ZERO_WIDTH)]
    problems = [p for p in problems if p not in upstream]
    assert not problems, (f"{what}: {len(problems)} disagreement(s) with "
                          f"{ref_name}:\n  " + "\n  ".join(problems))
    if upstream:
        pytest.xfail(upstream[0])


@pytest.mark.parametrize(("target", "row"),
                         _cases(TARGETS, FAST_ROWS)
                         + _cases(TARGETS, SLOW_ROWS, pytest.mark.slow))
def test_build_formats_agree(target, row, tmp_path):
    out_root = build_target(target, row, str(tmp_path))
    example = target[0]
    work = sorted(glob.glob(os.path.join(out_root, example, "urdf",
                                         "*.urdf")))
    assert len(work) == 1, work
    _check(models_of(out_root, str(tmp_path)),
           f"build {_target_id(target)} {_row_id(row)}",
           reference=os.path.relpath(work[0], out_root))


@pytest.mark.parametrize(("target", "params"),
                         _cases(TARGETS, FAST_EDITOR)
                         + _cases(TARGETS, SLOW_EDITOR, pytest.mark.slow))
def test_editor_zip_agrees_with_the_working_urdf(target, params, tmp_path):
    zip_root = editor_export(target, params, str(tmp_path))
    example, variant = target
    # the editor exports what it shows: the working URDF of the normal robot,
    # or the variant build's URDF
    ref_root = build_target(target, {}, os.path.join(str(tmp_path), "ref")) \
        if variant else os.path.join(str(tmp_path), "out")
    work = sorted(glob.glob(os.path.join(ref_root, example, "urdf",
                                         "*.urdf")))
    assert len(work) == 1, work
    models = models_of(zip_root, str(tmp_path))
    models["working URDF"] = urdf_model(_read(work[0]))
    _check(models, f"editor export {_target_id(target)} {_row_id(params)}",
           reference="working URDF")
