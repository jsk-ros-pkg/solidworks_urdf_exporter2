"""Check a package's graph.json, and the robot built from it, for problems.

    uv run python -m sw2robot.exporter.check <pkg_dir | graph.json> [--config c.yaml] [--json]

Every problem is a :class:`Finding` with a stable ``code``, so a program -- a CI
job, or an agent that generated the joints -- can act on it without parsing
prose.  ``--json`` prints one report object on stdout (the build's own log goes
to stderr); the exit status is 1 when any finding is an error.

The check that matters most for joints someone DECLARED is
``joint-motion-blocked``: it asks the mates between the same two parts whether
they allow the declared motion at all.  A CAD joint and the mates disagreeing
means one of them is wrong.

When the package has fasteners, the ``screw-*`` findings come from
:mod:`sw2robot.exporter.screws`: a modelled screw that does not hold, runs into
another part or does not match its own name or holes, the size of hole pairs no
screw fills, and the fewest screw types that would do (``--no-screws`` skips
them).

Most CAD robots are never load-checked, so the build's own numbers are put to
work: ``material-missing`` names the parts whose weight is a guess, and
``gravity-load`` / ``joint-effort-below-gravity`` give the static torque each
joint takes from the links beyond it, against the effort it declares.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
from skrobot.utils.inertia import validate_inertia

from . import jointcfg, screws, snapshots
from .instance_tree import find_subgraph
from .joint_types import (
    PLACEHOLDER_RANGES,
    at_most_one_dof,
    is_movable,
    is_multi_dof,
    is_placeholder_end,
    is_single_dof,
    urdf_axis_xyz,
)
from .mate_relation import limit_mates, pair_limits
from .model import build_model, mate_motion_basis
from .state import (
    GraphState,
    is_grounded,
    package_path,
    written_by_solidworks,
)

Severity = Literal["error", "warning", "info"]

GRAPH_FILE = "graph.json"

# A motion counts as allowed when the part of it the mates forbid is below
# this fraction of its size -- the same tolerance the joint classifier uses.
MOTION_TOL = 1e-6

# The ranges the build falls back to for a movable joint nobody bounded
# (joint_types.placeholder_range); whether a joint has only that is said by
# its range_origin, not by its numbers.
DEFAULT_RANGES = PLACEHOLDER_RANGES

# Standard gravity (m/s^2) for the static load estimates.
GRAVITY = 9.80665

# A centre of mass closer than this to a hinge's axis line (m) is on it: the
# remainder is rounding in the poses, not a lever.
LEVER_TOL = 1e-9

# How many joints the gravity-load note names in its message; the data holds
# every joint.
GRAVITY_NOTE_TOP = 3

# How many parts a material note names in its message; ``subjects`` holds all.
MATERIAL_NOTE_NAMES = 5


@dataclass
class Finding:
    """One problem.  ``subjects`` names the components/links/joints involved."""
    code: str
    severity: Severity
    message: str
    subjects: list[str] = field(default_factory=list)
    data: dict = field(default_factory=dict)


def _declared_twist(dj, child_world):
    """Unit relative twist (omega, v) of the declared single-DOF motion."""
    d = np.asarray(dj.axis_dir, float)
    d = d / np.linalg.norm(d)
    if dj.type == "prismatic":
        return np.concatenate([np.zeros(3), d])
    p = (np.asarray(dj.axis_point, float) if dj.axis_point is not None
         else child_world[:3, 3])
    return np.concatenate([d, -np.cross(d, p)])


def _blocking_mates(edge, limits):
    """The pair's mates that actually forbid motion: its limit mates
    (:func:`~.mate_relation.limit_mates`, as the build reads them) bound
    the travel and hold nothing, so they are left out."""
    idx, _unsure = limit_mates(edge.mates, limits)
    return [m for i, m in enumerate(edge.mates) if i not in idx]


def _check_declared_joints(graph, by_name, edges):
    out = []
    seen = {}
    for dj in graph.joints:
        label = dj.name or f"{dj.parent}--{dj.child}"
        subjects = [label, dj.parent, dj.child]
        missing = [n for n in (dj.parent, dj.child) if n not in by_name]
        if missing:
            out.append(Finding(
                "joint-unknown-component", "error",
                f"declared joint {label!r} names {', '.join(missing)}, which "
                "the graph has no component for", subjects,
                {"missing": missing}))
            continue
        pair = frozenset((dj.parent, dj.child))
        if pair in seen:
            out.append(Finding(
                "joint-duplicate-pair", "warning",
                f"declared joints {seen[pair]!r} and {label!r} join the same "
                "two components; the later one wins", subjects))
        seen[pair] = label
        if not at_most_one_dof(dj.type):
            out.append(Finding(
                "joint-multi-dof", "warning",
                f"declared joint {label!r} is {dj.type}; URDF has no such "
                "joint, so it is exported fixed", subjects,
                {"type": dj.type}))
            continue

        edge = edges.get(pair)
        mates = (_blocking_mates(edge, pair_limits(graph.limit_joints,
                                                   dj.parent, dj.child))
                 if edge else [])
        basis = mate_motion_basis(mates) if mates else None
        if basis is None:
            continue                    # no mate geometry to compare against
        free = basis.shape[1]
        if dj.type == "fixed":
            if free:
                out.append(Finding(
                    "joint-under-declared", "info",
                    f"declared joint {label!r} is fixed, but its mates leave "
                    f"{free} DOF free", subjects, {"mate_dof": free}))
            continue
        xi = _declared_twist(dj, np.asarray(
            by_name[dj.child].world, float).reshape(4, 4))
        residual = xi - basis @ (basis.T @ xi)
        blocked = float(np.linalg.norm(residual)) / float(np.linalg.norm(xi))
        if blocked > MOTION_TOL:
            out.append(Finding(
                "joint-motion-blocked", "error",
                f"declared {dj.type} joint {label!r} moves in a way its mates "
                "forbid; the axis or the joint type disagrees with the CAD "
                "constraints", subjects,
                {"blocked_fraction": blocked, "mate_dof": free}))
        elif free > 1:
            out.append(Finding(
                "joint-under-declared", "info",
                f"declared joint {label!r} has 1 DOF, but its mates leave "
                f"{free} DOF free", subjects, {"mate_dof": free}))
    return out


def _check_components(graph, pkg_dir, constrained):
    out = []
    ground = set(graph.ground)
    names = {c.name for c in graph.components}
    if graph.base is not None and graph.base not in names:
        out.append(Finding(
            "base-unknown", "error",
            f"base {graph.base!r} is not a component of the graph",
            [graph.base]))
    for c in graph.components:
        if c.mesh_file and pkg_dir is not None:
            root = os.path.realpath(pkg_dir)
            path = os.path.realpath(package_path(root, c.mesh_file))
            if os.path.commonpath([root, path]) != root:
                # a package is moved and zipped as one directory; a mesh outside
                # it breaks on the next machine (and the check must not probe
                # arbitrary paths for whoever wrote graph.json)
                out.append(Finding(
                    "mesh-outside-package", "error",
                    f"{c.name}: mesh {c.mesh_file} is outside the package",
                    [c.name], {"mesh_file": c.mesh_file}))
            elif not os.path.exists(path):
                out.append(Finding(
                    "mesh-missing", "error",
                    f"{c.name}: mesh {c.mesh_file} does not exist",
                    [c.name], {"mesh_file": c.mesh_file}))
        if c.sw_mass is not None:
            problems = validate_inertia(c.sw_mass, c.sw_inertia or ())
            if problems:
                out.append(Finding(
                    "mass-invalid", "error",
                    f"{c.name}: CAD mass properties are not physical: "
                    + "; ".join(problems), [c.name],
                    {"mass": c.sw_mass, "inertia": c.sw_inertia}))
        if c.name not in constrained and not is_grounded(c, ground) \
                and len(graph.components) > 1:
            out.append(Finding(
                "component-unconstrained", "info",
                f"{c.name} has no constraint or declared joint; the build "
                "attaches it to the nearest part", [c.name]))
    return out


def check_graph(graph, pkg_dir=None):
    """Findings that need only ``graph.json`` (and the meshes beside it).

    Parameters
    ----------
    graph : GraphState
    pkg_dir : str | None
        Package directory the mesh paths are relative to; None skips the
        mesh-existence check.

    Returns
    -------
    list[Finding]
    """
    by_name = {c.name: c for c in graph.components}
    edges = {frozenset((e.a, e.b)): e for e in graph.edges}
    constrained = {n for e in graph.edges for n in (e.a, e.b)}
    constrained |= {n for j in graph.joints for n in (j.parent, j.child)}
    return (_check_declared_joints(graph, by_name, edges)
            + _check_components(graph, pkg_dir, constrained))


def check_model(model):
    """Findings about the robot the build produced.

    Parameters
    ----------
    model : RobotModel

    Returns
    -------
    list[Finding]
    """
    out = []
    for j in model.joints:
        if is_multi_dof(j.jtype):
            axis = np.asarray(j.axis, dtype=float)
            if j.jtype == "planar" and (
                axis.shape != (3,) or not np.all(np.isfinite(axis))
                or not np.isclose(np.linalg.norm(axis), 1.0)
            ):
                out.append(Finding(
                    "joint-invalid-plane-normal", "error",
                    f"{j.name}: planar joint needs a unit plane normal", [j.name]))
            out.append(Finding(
                "joint-scalar-control-unsupported", "info",
                f"{j.name}: {j.jtype} has multiple coordinates and is excluded "
                "from scalar joint control and limit sweeps", [j.name],
                {"type": j.jtype}))
        default = DEFAULT_RANGES.get(j.jtype)
        if default and all(is_placeholder_end(j.range_origin, end)
                           for end in ("lower", "upper")):
            out.append(Finding(
                "joint-default-range", "info",
                f"{j.name}: {j.jtype} joint has no range from the CAD or the "
                f"config; the default {default} is used", [j.name],
                {"lower": j.lower, "upper": j.upper}))
    if model.loop_closures:
        out.append(Finding(
            "loop-closure", "info",
            "the assembly has closed kinematic loops; URDF keeps a tree and "
            "the loop-closing edges are recorded separately",
            data={"loop_closures": model.loop_closures}))
    return out


def base_findings(model, graph):
    """``ground-missing``: nothing named the base the build rooted the robot
    at (no ``base:`` in the config, no ``base`` in the graph), and either no
    component is grounded (:func:`~.state.is_grounded`) or the build rooted
    the robot at a part not held rigidly to the grounded one.

    Parameters
    ----------
    model : RobotModel
        The model the build made; it says how its base was decided.
    graph : GraphState

    Returns
    -------
    list[Finding]
    """
    if not graph.components or model.base_named:
        return []
    ground = set(graph.ground)
    grounded = [c.name for c in graph.components if is_grounded(c, ground)]
    if not grounded:
        return [Finding(
            "ground-missing", "warning",
            "no component is grounded and no base is named; the build picked "
            f"{model.base_link} on its own; set `base:` in the joint config",
            [model.base_link])]
    rigid = _links_rigid_to(model, model.base_link)
    held = [n for n in grounded if _links_of(model, n) & rigid]
    if held:
        return []
    links = sorted({ln for n in grounded for ln in _links_of(model, n)})
    return [Finding(
        "ground-missing", "warning",
        f"{', '.join(grounded)} is grounded in the CAD, but the build rooted "
        f"the robot at {model.base_link}"
        + (f" (the grounded part is in {', '.join(links)})" if links else "")
        + "; set `base:` in the joint config to settle which part is the "
        "base", [model.base_link, *grounded])]


def _links_of(model, name):
    """The link names of the model holding CAD component ``name`` (itself,
    or the parts of it an expanded sub-assembly made)."""
    return {c.link_name for c in model.components
            if c.name == name or c.name.startswith(name + "/")}


def _links_rigid_to(model, link):
    """``link`` and every link joined to it by fixed joints only."""
    out, todo = {link}, [link]
    while todo:
        cur = todo.pop()
        for j in model.joints:
            if j.jtype != "fixed":
                continue
            for a, b in ((j.parent, j.child), (j.child, j.parent)):
                if a == cur and b not in out:
                    out.add(b)
                    todo.append(b)
    return out


def _weight_is_stated(c, own_density):
    """Whether something other than a material gives part ``c`` its weight:
    a SolidWorks mass override, a config density or target mass, an
    authored inertial, or (``own_density``: the graph's author, not
    SolidWorks, wrote the parts' densities) the part's own density, which
    the build weighs it by."""
    return bool(c.sw_mass_overridden or getattr(c, "density_override", False)
                or (own_density and c.density is not None)
                or getattr(c, "mass_target", None) is not None
                or getattr(c, "inertial_override", None) is not None
                or "mass" in (getattr(c, "inertial_entry", None) or {}))


def _own_density(graph):
    """Whether the parts' ``density`` in ``graph`` was stated by its author
    (:func:`~.state.written_by_solidworks`)."""
    return not written_by_solidworks(graph.source.cad if graph.source
                                     else None)


def _unweighed_parts(c, graph, prefix="", seen=()):
    """The parts at or below component ``c`` weighed without a material.

    An unexpanded sub-assembly is one link, its weight the sum of its parts',
    so its parts are looked up in ``graph.subassemblies``.

    Returns
    -------
    tuple[list[str], list[str]]
        ``(unweighed, overridden)``: instance paths of the parts with no
        material and nothing else stating their weight, and of the parts
        whose mass was overridden in SolidWorks.
    """
    path = f"{prefix}{c.name}"
    if c.is_fastener or getattr(c, "frame_only", False):
        return [], []
    if c.sw_mass_overridden:
        return [], [path]
    if _weight_is_stated(c, _own_density(graph)):
        return [], []
    if not c.is_subassembly:
        return ([] if c.material else [path]), []
    sub = find_subgraph(graph.subassemblies, c)
    if sub is None or c.part_path in seen:
        return [], []
    unweighed, overridden = [], []
    for child in sub.components:
        u, o = _unweighed_parts(child, graph, f"{path}/",
                                (*seen, c.part_path))
        unweighed += u
        overridden += o
    return unweighed, overridden


def _named(paths):
    shown = ", ".join(paths[:MATERIAL_NOTE_NAMES])
    more = len(paths) - MATERIAL_NOTE_NAMES
    return shown + (f" and {more} more" if more > 0 else "")


def material_findings(model, graph, density=None):
    """Findings about where the links' weights come from.

    ``material-missing``: parts with no SolidWorks material, no mass override,
    no config ``densities:`` / ``masses:`` entry and no density or mass of
    their own in a graph written in code.  Their weight is
    SolidWorks' guess for an unassigned material, not the real part's, so the
    links' masses, centres of mass and every load computed from them are off.

    ``mass-overridden``: parts whose mass was typed into SolidWorks.  Often a
    weighed value, sometimes a stale one; listed so somebody can tell which.

    Parameters
    ----------
    model : RobotModel
    graph : GraphState
        For the parts of sub-assemblies the build keeps as one link.
    density : float | None
        The config's global ``density:``; with it every link is weighed from
        that density, and no part's material is used.

    Returns
    -------
    list[Finding]
    """
    if density is not None:
        return []
    unweighed, overridden, total = [], [], 0
    for c in model.components:
        u, o = _unweighed_parts(c, graph)
        unweighed += u
        overridden += o
    for c in model.components:
        total += _part_count(c, graph)
    out = []
    if unweighed:
        out.append(Finding(
            "material-missing", "warning",
            f"{len(unweighed)} of {total} parts have no material and no "
            f"stated mass, so their weight is a guess: {_named(unweighed)}; "
            "set a material in the CAD, or a density or mass in the config",
            unweighed, {"parts": len(unweighed), "of": total}))
    if overridden:
        out.append(Finding(
            "mass-overridden", "info",
            f"{len(overridden)} part(s) carry a mass typed into SolidWorks "
            f"rather than one from their material: {_named(overridden)}",
            overridden, {"parts": len(overridden), "of": total}))
    return out


def _part_count(c, graph, seen=()):
    """How many weighed parts component ``c`` stands for."""
    if c.is_fastener or getattr(c, "frame_only", False):
        return 0
    sub = find_subgraph(graph.subassemblies, c) if c.is_subassembly \
        else None
    if (sub is None or c.part_path in seen
            or _weight_is_stated(c, _own_density(graph))):
        return 1
    return sum(_part_count(child, graph, (*seen, c.part_path))
               for child in sub.components)


def _urdf_tree(urdf):
    """Links' masses and world centres of mass, and the movable joints'
    world axes, at the zero pose of URDF text ``urdf``.

    Returns
    -------
    tuple[dict, dict, dict]
        ``links``: ``{name: (mass, com_world)}``;
        ``joints``: ``{name: dict(type, child, point, axis, effort)}``;
        ``children``: ``{link: [child link, ...]}``.
    """
    import xml.etree.ElementTree as ET

    from .geometry import urdf_link_world_poses, urdf_origin_matrix

    root = ET.fromstring(urdf)
    poses = urdf_link_world_poses(root)
    links = {}
    for ln in root.findall("link"):
        name = ln.get("name")
        inertial = ln.find("inertial")
        mass_el = inertial.find("mass") if inertial is not None else None
        if not name or mass_el is None:
            continue
        mass = float(mass_el.get("value") or 0.0)
        com = urdf_origin_matrix(inertial.find("origin"), strict=False)
        world = poses.get(name, np.eye(4)) @ com
        links[name] = (mass, world[:3, 3])
    joints, children = {}, {}
    for j in root.findall("joint"):
        parent = j.find("parent").get("link")
        child = j.find("child").get("link")
        children.setdefault(parent, []).append(child)
        jtype = j.get("type")
        if not is_single_dof(jtype):
            continue
        frame = (poses.get(parent, np.eye(4))
                 @ urdf_origin_matrix(j.find("origin"), strict=False))
        axis = frame[:3, :3] @ np.array(urdf_axis_xyz(j))
        limit = j.find("limit")
        effort = (float(limit.get("effort")) if limit is not None
                  and limit.get("effort") is not None else None)
        joints[j.get("name")] = {
            "type": jtype, "child": child, "point": frame[:3, 3],
            "axis": axis / np.linalg.norm(axis), "effort": effort}
    return links, joints, children


def _load(links, names, point, axis, prismatic):
    """Worst static gravity load of the links ``names`` on a joint: the
    torque about the axis (N m) in the worst orientation of gravity, or the
    force along a slide (N) when it is vertical."""
    mass = sum(links[n][0] for n in names if n in links)
    if mass <= 0:
        return 0.0, 0.0, 0.0
    com = sum(links[n][0] * links[n][1] for n in names if n in links) / mass
    if prismatic:
        return mass * GRAVITY, mass, 0.0
    lever = float(np.linalg.norm(np.cross(axis, com - point)))
    if lever < LEVER_TOL:
        lever = 0.0
    return mass * GRAVITY * lever, mass, lever


def gravity_findings(urdf, declared_effort=None):
    """Static gravity loads on the movable joints of URDF text ``urdf``.

    For each joint the load is taken at the zero pose two ways:

    * ``held``: the links beyond the joint hang off it (an arm held out);
    * ``supporting``: the rest of the robot rests on it (a leg standing).

    Each is the worst over the direction of gravity: for a hinge, the weight
    times the distance of the centre of mass from the axis line; for a
    slide, the whole weight.  Other joints are left at zero, so a pose that
    reaches further loads the joint more than this.

    ``joint-effort-below-gravity`` (warning) is a joint whose declared effort
    cannot hold the links beyond it still, at the zero pose.
    ``gravity-load`` (info) lists every joint's loads.

    Parameters
    ----------
    urdf : str
        URDF XML text with ``<inertial>`` masses.
    declared_effort : dict | None
        ``{URDF joint name: effort}`` for the joints whose effort somebody
        set (the config, a servo profile).  The URDF's own ``effort`` is
        used when None; a writer default is no declaration, so pass the
        declared ones when the URDF may carry defaults.  An effort of 0
        or less is taken as unknown.

    Returns
    -------
    list[Finding]
    """
    links, joints, children = _urdf_tree(urdf)
    everything = set(links)
    loads, out = {}, []
    for name, j in joints.items():
        beyond, todo = set(), [j["child"]]
        while todo:
            n = todo.pop()
            if n not in beyond:
                beyond.add(n)
                todo += children.get(n, [])
        prismatic = j["type"] == "prismatic"
        held, held_mass, lever = _load(links, beyond, j["point"], j["axis"],
                                       prismatic)
        supporting, _, _ = _load(links, everything - beyond, j["point"],
                                 j["axis"], prismatic)
        effort = (j["effort"] if declared_effort is None
                  else declared_effort.get(name))
        if effort is not None and effort <= 0:
            # SW2URDF and other writers put 0 for "not known"
            effort = None
        unit = "N" if prismatic else "N m"
        loads[name] = {"held": held, "supporting": supporting,
                       "held_mass": held_mass, "lever": lever,
                       "effort": effort, "unit": unit}
        if effort is not None and held > effort:
            out.append(Finding(
                "joint-effort-below-gravity", "warning",
                f"{name}: holding the {held_mass:.3g} kg beyond it still "
                f"takes {held:.3g} {unit} at the zero pose, more than its "
                f"effort {effort:.3g} {unit}", [name],
                {"held": held, "effort": effort, "unit": unit}))
    if loads:
        top = sorted(loads, key=lambda n: -loads[n]["held"])[
            :GRAVITY_NOTE_TOP]
        shown = ", ".join(
            f"{n} {loads[n]['held']:.3g} {loads[n]['unit']}" for n in top)
        out.append(Finding(
            "gravity-load", "info",
            "static gravity load at the zero pose, for the links beyond "
            f"each joint (largest: {shown}); 'supporting' in the data is "
            "the load when the rest of the robot rests on the joint",
            top, {"joints": loads}))
    return out


def _model_gravity_findings(model, graph, config, pkg_dir):
    """:func:`gravity_findings` for the URDF the build would write."""
    from .pipeline import urdf_settings
    from .urdf_writer import render_urdf

    emitted = {}
    urdf_path = os.path.join(pkg_dir, "urdf", f"{model.name}.urdf")
    text, _ = render_urdf(model, urdf_path, emitted_names=emitted,
                          **urdf_settings(graph, config))
    names = emitted.get("joints", {})
    declared = {names.get(j.name, j.name): float(j.effort)
                for j in model.joints if j.effort is not None}
    return gravity_findings(text, declared)


def _screw_findings(result):
    """Findings from :func:`sw2robot.exporter.screws.analyze`'s result.

    A verdict that is a design problem gets one finding per screw; the notes
    that are usually a drawing shortcut (a pilot hole drawn shallow, a tapped
    hole not modelled) get one finding naming every screw they apply to.
    """
    out = []
    bottoms, unknown, loose = [], [], []
    for r in result["screws"]:
        name = r["name"]
        into = r["threaded_into"]
        lengths = r["feasible_lengths_mm"]
        fix = (f"; {r['thread']}x{lengths[0]:g} would pass"
               if lengths and r["thread"] else "")
        name_major = (float(r["name_thread"][1:])
                      if r["name_thread"] else None)
        if not r["length_ok"] or (
                name_major is not None
                and abs(r["diameter_mm"] - name_major) > screws.TOLERANCE):
            out.append(Finding(
                "screw-name-mismatch", "warning",
                f"{name}: named {r['label']}, but the mesh is "
                f"{r['under_head_mm']:.2f} mm under the head with a "
                f"{r['diameter_mm']:.2f} mm shank", [name],
                {"label": r["label"], "nominal_mm": r["nominal_mm"],
                 "under_head_mm": r["under_head_mm"],
                 "diameter_mm": r["diameter_mm"]}))
        if into is None:
            loose.append(name)
            continue
        if not r["holds"]:
            out.append(Finding(
                "screw-not-holding", "warning",
                f"{name}: {r['bite_mm']:.2f} mm of thread in {into}, needs "
                f"{r['needed_mm']:.2f} mm{fix}", [name, into], r))
        if r["stops"] == "pokes":
            out.append(Finding(
                "screw-pokes-through", "warning",
                f"{name}: the tip runs into "
                + ", ".join(p for p in r["poke_into"] if p != into) + fix,
                [name, *r["poke_into"]], r))
        elif r["stops"] == "bottoms":
            bottoms.append(name)
        elif r["stops"] == "unchecked":
            unknown.append(name)
        if r["also_threaded"]:
            out.append(Finding(
                "screw-clamped-part-threaded", "warning",
                f"{name}: the hole in " + ", ".join(r["also_threaded"])
                + " is narrower than the thread; with thread on both sides "
                f"the screw cannot pull them onto {into}",
                [name, *r["also_threaded"], into],
                {"also_threaded": r["also_threaded"], "threaded_into": into}))
    for m in result["hole_mismatch"]:
        hint = (f" (that hole suits {m['holes_suggest']})"
                if m["holes_suggest"] else "")
        out.append(Finding(
            "screw-hole-mismatch", "warning",
            f"{m['name']}: a {m['thread']} screw in a "
            f"{m['diameter_mm']:g} mm hole in {m['owner']}{hint}",
            [m["name"], m["owner"]], m))
    by_name = {r["name"]: r for r in result["screws"]}
    if bottoms:
        out.append(Finding(
            "screw-bottoms-out", "info",
            f"{len(bottoms)} screw(s) reach the bottom of their pilot hole as "
            "drawn; vendor CAD often draws it shallower than the real tapped "
            "depth, so check the part", bottoms,
            {"hole_depth_mm": {n: by_name[n]["hole_depth_mm"]
                               for n in bottoms}}))
    if unknown:
        out.append(Finding(
            "screw-depth-unknown", "info",
            f"{len(unknown)} screw(s) thread into a part that is solid past "
            "the tip (no tapped hole modelled); whether the tip clears is "
            "not checked", unknown))
    if loose:
        out.append(Finding(
            "screw-no-thread-material", "info",
            f"{len(loose)} screw(s) find no material for the thread within "
            f"{screws.LOOK_PAST * 1000:g} mm past the tip (a nut that is not "
            "modelled, or a hole the check cannot read)", loose))
    if result["unmeshed"]:
        out.append(Finding(
            "screw-unchecked", "info",
            f"{len(result['unmeshed'])} fastener(s) have no mesh; they are "
            "not checked", result["unmeshed"]))
    positions = result["hole_positions"]
    if positions:
        sizes = {}
        for p in positions:
            sizes[p["size"]] = sizes.get(p["size"], 0) + 1
        out.append(Finding(
            "screw-holes-unfastened", "info",
            f"{len(positions)} screw-sized hole pair(s) have no modelled "
            "screw; by their diameters: "
            + ", ".join(f"{s} x{n}" for s, n in sorted(sizes.items())),
            sorted({o for p in positions for o in p["owners"]}),
            {"positions": positions}))
    stock = result["stock"]
    if result["screws"] and stock is None:
        out.append(Finding(
            "screw-types-unsolved", "info",
            "too many candidate screw types to find the fewest exactly"))
    elif stock and stock["types"] and (
            stock["changes"] or len(stock["types"]) < len(stock["modelled_types"])):
        swaps = {}
        for c in stock["changes"]:
            key = f"{c['from']} -> {c['to']}"
            swaps[key] = swaps.get(key, 0) + 1
        uncovered = len(stock["uncovered"])
        out.append(Finding(
            "screw-stock-plan", "info",
            f"{len(stock['types'])} screw type(s) fasten every position that "
            "has a passing length: " + ", ".join(stock["types"])
            + f" (the CAD uses {len(stock['modelled_types'])})"
            + ("; change " + ", ".join(f"{k} x{n}" for k, n in sorted(
                swaps.items())) if swaps else "")
            + (f"; {uncovered} position(s) have no passing stock length"
               if uncovered else ""),
            [c["name"] for c in stock["changes"]], stock))
    if stock and result.get("inventory") is not None and stock["uncovered"]:
        out.append(Finding(
            "screw-stock-uncovered", "warning",
            f"{len(stock['uncovered'])} screw position(s) cannot be fastened "
            "with " + ", ".join(result["inventory"]),
            list(stock["uncovered"]), stock))
    return out


def gz_plugin_findings(urdf, source=None):
    """``gz-plugin`` findings for the Gazebo plugins a URDF loads.

    A versioned system plugin filename (``gz-sim8-...``), a gz_ros2_control
    class name a Gazebo release does not know, or a ros2_control block on
    gz_ros2_control hardware with no system plugin to start its controller
    manager (the robot spawns limp).  The checks are skrobot's
    ``lint_gz_plugins``.

    Parameters
    ----------
    urdf : str
        URDF XML text.  Run xacro first: an unexpanded ``<xacro:if>`` hides
        the plugins inside it.
    source : str | None
        Where the URDF came from, named in each finding's ``subjects``.

    Returns
    -------
    list[Finding]
    """
    from skrobot.urdf.ros_config import lint_gz_plugins

    return [Finding("gz-plugin", issue.severity, issue.message,
                    [issue.value] + ([source] if source else []))
            for issue in lint_gz_plugins(urdf)]


def _urdf_gz_findings(pkg_dir):
    """``gz-plugin`` findings for every ``urdf/*.urdf`` in the package; a
    URDF that does not parse is left to the build, which reads it."""
    import glob
    import xml.etree.ElementTree as ET

    findings = []
    for urdf_path in sorted(glob.glob(os.path.join(pkg_dir, "urdf", "*.urdf"))):
        try:
            with open(urdf_path, encoding="utf-8") as f:
                findings += gz_plugin_findings(f.read(), urdf_path)
        except (OSError, ET.ParseError):
            continue
    return findings


def check_package(path, config_path=None, screw_check=True, stock=None):
    """Check a package (directory or ``graph.json`` path) and report.

    Parameters
    ----------
    path : str
        Package directory holding ``graph.json``, or the file itself.
    config_path : str | None
        Joint-config YAML to build with, as ``sw2robot.exporter.build`` takes.
    screw_check : bool
        Run the ``screw-*`` checks (they load every part's mesh when the
        package has fasteners).
    stock : list[str] | None
        Screw types the stock plan may use (``["M2x6", "M3x6"]``); every
        stock length when None.

    Returns
    -------
    dict
        ``{ok, graph, schema_version, source, counts, findings}``; ``ok`` is
        False when any finding is an error.  Plain JSON types throughout.
    """
    graph_path = path if path.endswith(".json") else os.path.join(path, GRAPH_FILE)
    pkg_dir = os.path.dirname(os.path.abspath(graph_path))
    findings = []
    try:
        graph = GraphState.load(graph_path)
        # the build uses the configuration configurations.yaml marks active;
        # it is read from its snapshot, the package is left as it is
        index = snapshots.read(pkg_dir)
        active = snapshots.pending(index, graph.configuration)
        if active:
            graph = snapshots.load_state(pkg_dir, index, active)
    except (OSError, ValueError) as e:
        findings.append(Finding("graph-invalid", "error", str(e), [graph_path]))
        return _report(graph_path, None, findings, None)
    if active:
        findings.append(Finding(
            "configuration-not-built", "info",
            f"checked configuration {active!r}, which {snapshots.INDEX} marks "
            "active; the package root holds another until the next build",
            [active], {"configuration": active}))
    findings += check_graph(graph, pkg_dir)
    findings += _urdf_gz_findings(pkg_dir)
    config, config_error = None, None
    try:
        config = jointcfg.load(config_path) if config_path else None
    except Exception as e:
        config_error = e
    extra_counts = {}
    if screw_check:
        try:
            result = screws.analyze(
                graph, pkg_dir, extra=(config or {}).get("fastener"),
                keep=(config or {}).get("not_fastener"), inventory=stock)
        except Exception as e:
            findings.append(Finding("screw-check-failed", "warning",
                                    f"{type(e).__name__}: {e}", [graph_path]))
        else:
            findings += _screw_findings(result)
            extra_counts["screws"] = len(result["screws"])
    model = None
    try:
        if config_error is not None:
            raise config_error
        model = build_model(graph, config=config,
                            meshes_dir=os.path.join(pkg_dir, "meshes"))
    except Exception as e:
        findings.append(Finding("build-failed", "error",
                                f"{type(e).__name__}: {e}", [graph_path]))
    if model is not None:
        findings += check_model(model)
        findings += base_findings(model, graph)
        density = (config or {}).get("density")
        findings += material_findings(
            model, graph, None if density is None else float(density))
        try:
            findings += _model_gravity_findings(model, graph, config, pkg_dir)
        except Exception as e:
            findings.append(Finding("gravity-check-failed", "warning",
                                    f"{type(e).__name__}: {e}", [graph_path]))
    return _report(graph_path, graph, findings, model, extra_counts)


def _report(graph_path, graph, findings, model, extra_counts=None):
    order = {"error": 0, "warning": 1, "info": 2}
    findings = sorted(findings, key=lambda f: order[f.severity])
    counts = {s: sum(f.severity == s for f in findings) for s in order}
    if model is not None:
        counts["links"] = len(model.components)
        counts["joints"] = len(model.joints)
        counts["movable_joints"] = sum(
            is_movable(j.jtype)
            for j in model.joints)
    counts.update(extra_counts or {})
    return {
        "ok": counts["error"] == 0,
        "graph": graph_path,
        "schema_version": graph.schema_version if graph else None,
        "source": graph.source.model_dump() if graph and graph.source else None,
        "counts": counts,
        "findings": [asdict(f) for f in findings],
    }


def format_report(report):
    """The report as the lines a person reads."""
    lines = []
    for f in report["findings"]:
        lines.append(f"{f['severity'].upper():7} {f['code']}: {f['message']}")
    c = report["counts"]
    lines.append(f"{c['error']} error(s), {c['warning']} warning(s), "
                 f"{c['info']} note(s)")
    return "\n".join(lines)


def main(argv=None):
    from sw2robot._log import configure_cli_logging

    configure_cli_logging()

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", help="package dir holding graph.json, or the file")
    ap.add_argument("--config", default=None, help="joint-config YAML")
    ap.add_argument("--json", action="store_true",
                    help="print the report as JSON on stdout")
    ap.add_argument("--no-screws", action="store_true",
                    help="skip the screw-* checks (no part meshes are loaded)")
    ap.add_argument("--stock", default=None, metavar="M2x6,M3x6",
                    help="plan the screws from only these types (comma "
                         "separated); positions they cannot fasten are listed")
    args = ap.parse_args(argv)
    # the build narrates on stdout; keep stdout for the report alone
    with contextlib.redirect_stdout(sys.stderr):
        report = check_package(args.package, args.config,
                               screw_check=not args.no_screws,
                               stock=(args.stock.split(",") if args.stock
                                      else None))
    if args.json:
        print(json.dumps(report, indent=2, default=_json_default))
    else:
        print(format_report(report))
    return 0 if report["ok"] else 1


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"{type(obj).__name__} is not JSON serialisable")


if __name__ == "__main__":
    sys.exit(main())
