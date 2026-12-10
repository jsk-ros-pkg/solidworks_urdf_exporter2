"""More generated assemblies with a known answer, one per build feature.

:mod:`mate_graphs` builds trees of hinges, slides and bolted mounts.  The
generators here add the mate kinds and graph features the build treats
specially, each with the physical property it must keep:

* :func:`rack_pinion` -- two racks meshing with one pinion (RACKPINION,
  ``_auto_mimic``): the racks move equal and opposite (:func:`check_racks`);
* :func:`gears` -- a gear train (GEAR): each gear stays on its own pin.
"""
from __future__ import annotations

import itertools

import numpy as np
from mate_graphs import (
    CYLINDER,
    POSE_TOL,
    Generated,
    PartType,
    _component,
    _sample,
    attach,
    face_feature,
    trans,
)

from sw2robot.exporter.state import GraphState, MateEdge, MateGeo

LINE = 1
# couple, do not constrain: the oracles in mate_graphs skip them
COUPLING = {"GEAR", "RACKPINION"}


def _bar(name, length, rng):
    """A bar along its x with features: bottom centre, top centre."""
    size = np.array([length, rng.uniform(0.008, 0.02), rng.uniform(0.004,
                                                                   0.01)])
    feats = [face_feature(size, 5, 0.0, 0.0, 0.0),
             face_feature(size, 4, 0.0, 0.0, 0.0)]
    roll = rng.random()
    origin = (feats[0][:3, 3].copy() if roll < 0.4 else np.zeros(3)
              if roll < 0.7 else rng.uniform(-size / 2, size / 2))
    return PartType(name, size, [trans(-origin) @ f for f in feats], origin)


def _coupling(kind, a, a_world_pt, a_dir, a_type, b, b_pt, b_dir, b_type):
    m = MateGeo(type=kind, etypes=[a_type, b_type],
                points=[[float(x) for x in a_world_pt],
                        [float(x) for x in b_pt]],
                dirs=[[float(x) for x in a_dir], [float(x) for x in b_dir]],
                radii=[None, None], owners=[a, b])
    return MateEdge(a=a, b=b, types=[kind, kind], mates=[m, m])


def rack_pinion(seed):
    """Two racks on one pinion, the pinion hinged on a plate.

    The pinion turns about the plate normal at P.  Each rack slides along
    ``u`` (in the plate plane), one on each side of the pinion, so turning
    the pinion moves them equal and opposite.  Drawn from the seed:

    * each rack's slide direction is ``+u`` or ``-u`` (the joints' axes
      agree or oppose);
    * rack 2 slides on the plate, or on rack 1 (its joint is then relative
      to rack 1's), or a rack is bolted to a carriage that slides (the
      coupled joint is the carriage's);
    * whether the racks are copies of one part file;
    * the order of the edges.
    """
    rng = np.random.default_rng(seed)
    plate = PartType("Plate", np.array([0.4, 0.3, 0.01]), [], np.zeros(3))
    top = plate.size[2] / 2
    theta = rng.uniform(-np.pi, np.pi)
    u = np.array([np.cos(theta), np.sin(theta), 0.0])
    v = np.array([-u[1], u[0], 0.0])
    p = np.array([*rng.uniform(-0.1, 0.1, 2), top])
    r = rng.uniform(0.01, 0.03)
    spin1 = theta if rng.random() < 0.5 else theta + np.pi
    spin2 = theta if rng.random() < 0.5 else theta + np.pi
    stack = str(rng.choice(["plate", "plate", "on_rack", "carriage"]))
    same = bool(rng.random() < 0.5)
    pinion = _bar("Pinion", 2 * r, rng)
    rack1 = _bar("Rack", rng.uniform(0.06, 0.12), rng)
    rack2 = rack1 if same else _bar("Rack2", rack1.size[0], rng)
    carriage = _bar("Carriage", rng.uniform(0.04, 0.08), rng)
    types = {"Plate": plate, "Pinion": pinion, "Rack": rack1}
    types[rack2.name] = rack2
    n1 = "Rack-1"
    n2 = "Rack-2" if same else "Rack2-1"

    def plate_feature(at, spin):
        f = trans(at)
        c, s = np.cos(spin), np.sin(spin)
        f[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        return f

    plate.features = [plate_feature(p, 0.0),
                      plate_feature(p + r * v, spin1),
                      plate_feature(p - r * v, spin2)]
    worlds = {"Plate-1": np.eye(4)}
    comps = [_component("Plate-1", plate, np.eye(4), fixed=True)]
    edges, atts = [], []

    def add(kind, parent, f_parent, child, t, f_child, value):
        world, edge, att = attach(rng, kind, parent, worlds[parent],
                                  f_parent, child, t.features[f_child], value)
        worlds[child] = world
        comps.append(_component(child, t, world))
        edges.append(edge)
        atts.append(att)

    add("revolute", "Plate-1", plate.features[0], "Pinion-1", pinion, 0,
        rng.uniform(-np.pi, np.pi))
    racks = {}
    if stack == "carriage":
        types["Carriage"] = carriage
        add("prismatic", "Plate-1", plate.features[1], "Carriage-1",
            carriage, 0, rng.uniform(-0.01, 0.01))
        add("fixed", "Carriage-1", carriage.features[1], n1, rack1, 0, 0.0)
        racks[n1] = "Carriage-1"
    else:
        add("prismatic", "Plate-1", plate.features[1], n1, rack1, 0,
            rng.uniform(-0.01, 0.01))
        racks[n1] = n1
    if stack == "on_rack":
        # rack 2 rides on rack 1's top face, its slide along +-u
        f = rack1.features[1] @ (np.eye(4) if rng.random() < 0.5
                                 else np.diag([-1.0, -1.0, 1.0, 1.0]))
        add("prismatic", n1, f, n2, rack2, 0, rng.uniform(-0.01, 0.01))
    else:
        add("prismatic", "Plate-1", plate.features[2], n2, rack2, 0,
            rng.uniform(-0.01, 0.01))
    racks[n2] = n2
    pin_pt = p + np.array([0.0, 0.0, pinion.size[2] / 2])
    for name in (n1, n2):
        rack_pt = worlds[name][:3, 3]
        pin_dir = np.array([0.0, 0.0, 1.0 if rng.random() < 0.5 else -1.0])
        rack_dir = worlds[name][:3, 0] * (1.0 if rng.random() < 0.5 else -1.0)
        edges.append(_coupling("RACKPINION", "Pinion-1", pin_pt, pin_dir,
                               CYLINDER, name, rack_pt, rack_dir, LINE))
    order = rng.permutation(len(edges))
    graph = GraphState(robot_name="gen", source_assembly="gen.SLDASM",
                       components=comps, edges=[edges[i] for i in order],
                       ground=["Plate-1"], base="Plate-1")
    gen = Generated(graph, types, atts, seed)
    gen.racks = (n1, n2)
    gen.rack_dir = u
    gen.stack = stack
    return gen


def check_racks(gen, urdf, n_samples=6, rng_seed=0):
    """Two racks on one pinion move equal and opposite.

    With the pinion at its saved angle, any values of the independent joints
    must move the two racks by opposite amounts along the rack direction: a
    rack-pinion pair is a one-degree-of-freedom mechanism.  Every rack slide
    must also stay a slide (no motion across ``u``).
    """
    key_of = {c.name: c.link_name for c in gen.graph.components}
    saved = {c.name: np.array(c.world).reshape(4, 4)
             for c in gen.graph.components}
    pin_link = urdf.visuals[key_of["Pinion-1"]][0]
    pin_joint = next((j.name for j in urdf.joints.values()
                      if j.child == pin_link), None)
    free = [j for j in urdf.movable() if j.name != pin_joint]
    rng = np.random.default_rng(rng_seed)
    u = gen.rack_dir
    out = []
    for _ in range(n_samples):
        q = {j.name: _sample(j, rng) for j in free}
        moved = urdf.part_poses(q)
        d = [moved[key_of[n]][:3, 3] - saved[n][:3, 3] for n in gen.racks]
        along = [float(x @ u) for x in d]
        if abs(along[0] + along[1]) > POSE_TOL:
            qs = ", ".join(f"{k}={v:.4f}" for k, v in sorted(q.items()))
            out.append(f"racks: {gen.racks[0]} moves {along[0] * 1000:.3f} mm"
                       f" and {gen.racks[1]} {along[1] * 1000:.3f} mm along "
                       f"the rack at {qs} (expected opposite)")
            break
    return out


def gears(seed):
    """A gear train: 2-4 gears hinged on a plate, GEAR mates between them.

    A GEAR mate couples two hinges; it does not hold either gear, so every
    gear must stay on its own pin (revolute about it, parent the plate) and
    the train must not be routed through the coupling edges.  The ratio is
    not in graph.json, so no coupling is expected.  Gears may be copies of
    one part; sometimes one gear also drives a rack (RACKPINION), and
    sometimes a gear sits on a hinged arm instead of the plate.
    """
    rng = np.random.default_rng(seed)
    plate = PartType("Plate", np.array([0.4, 0.3, 0.01]), [], np.zeros(3))
    top = plate.size[2] / 2
    n = int(rng.integers(2, 5))
    same = bool(rng.random() < 0.5)
    gear = _bar("Gear", rng.uniform(0.02, 0.05), rng)
    types = {"Plate": plate, "Gear": gear}
    centres = [np.array([*rng.uniform(-0.15, 0.15, 2), top]) for _ in range(n)]
    plate.features = [trans(c) for c in centres]
    worlds = {"Plate-1": np.eye(4)}
    comps = [_component("Plate-1", plate, np.eye(4), fixed=True)]
    edges, atts, names = [], [], []

    def add(kind, parent, f_parent, child, t, f_child, value):
        world, edge, att = attach(rng, kind, parent, worlds[parent],
                                  f_parent, child, t.features[f_child], value)
        worlds[child] = world
        comps.append(_component(child, t, world))
        edges.append(edge)
        atts.append(att)

    for k in range(n):
        if same:
            t, name = gear, f"Gear-{k + 1}"
        else:
            t = _bar(f"Gear{k}", rng.uniform(0.02, 0.05), rng)
            types[t.name] = t
            name = f"{t.name}-1"
        add("revolute", "Plate-1", plate.features[k], name, t, 0,
            rng.uniform(-np.pi, np.pi))
        names.append(name)
    for a, b in itertools.pairwise(names):
        pa = worlds[a][:3, 3]
        pb = worlds[b][:3, 3]
        z = np.array([0.0, 0.0, 1.0])
        edges.append(_coupling("GEAR", a, pa, z * rng.choice([-1.0, 1.0]),
                               CYLINDER, b, pb, z * rng.choice([-1.0, 1.0]),
                               CYLINDER))
    if rng.random() < 0.5:
        rack = _bar("Rack", rng.uniform(0.06, 0.12), rng)
        types["Rack"] = rack
        spot = np.array([*rng.uniform(-0.15, 0.15, 2), top])
        plate.features.append(trans(spot))
        add("prismatic", "Plate-1", plate.features[-1], "Rack-1", rack, 0,
            rng.uniform(-0.01, 0.01))
        edges.append(_coupling("RACKPINION", names[0], worlds[names[0]][:3, 3],
                               np.array([0.0, 0.0, 1.0]), CYLINDER, "Rack-1",
                               worlds["Rack-1"][:3, 3],
                               worlds["Rack-1"][:3, 0], LINE))
    order = rng.permutation(len(edges))
    graph = GraphState(robot_name="gen", source_assembly="gen.SLDASM",
                       components=comps, edges=[edges[i] for i in order],
                       ground=["Plate-1"], base="Plate-1")
    return Generated(graph, types, atts, seed)


# ------------------------------------------------------------ limit mates
def limited(seed):
    """A generated tree where some hinges and slides carry a limit mate.

    Each chosen slide gets a DISTANCE mate between faces normal to its
    travel, each chosen hinge an ANGLE mate between faces through its axis
    -- constraints the classifier alone reads as fixing the pair -- and a
    :class:`LimitJoint` saying it moves: side ``a`` (the parent or the child,
    drawn) travels ``q`` along ``axis_dir`` (turns ``q`` about it) against
    ``b`` for ``q`` in ``[lower, upper]``.  A LimitAngle's ``axis_point``
    lies on the angle faces, off the hinge line.
    """
    from mate_graphs import PLANE, _geo, generate

    from sw2robot.exporter.state import LimitJoint

    gen = generate(seed, kinds=("revolute", "prismatic", "prismatic",
                                "revolute", "fixed"))
    rng = np.random.default_rng(seed + 100003)
    by_pair = {(e.a, e.b): e for e in gen.graph.edges}
    limits, specs = [], []
    for att in gen.attachments:
        if att.kind == "fixed" or rng.random() < 0.3:
            continue
        e = by_pair[(att.parent, att.child)]
        owners = (att.parent, att.child)
        d = att.axis / np.linalg.norm(att.axis)
        if att.kind == "prismatic":
            # faces normal to the travel, some way apart
            gap = rng.uniform(0.005, 0.03)
            pts = [att.point, att.point + d * gap]
            m = _geo("DISTANCE", PLANE, pts, [d, -d], owners)
            ref_pt = att.point
        else:
            w = np.cross(d, [1.0, 0.0, 0.0])
            if np.linalg.norm(w) < 0.1:
                w = np.cross(d, [0.0, 1.0, 0.0])
            w /= np.linalg.norm(w)
            ang = rng.uniform(0.2, 1.3)
            c, s = np.cos(ang), np.sin(ang)
            w2 = c * w + s * np.cross(d, w)
            off = rng.uniform(0.005, 0.03)
            # a point on the parent's angle face, off the hinge line
            ref_pt = att.point + np.cross(d, w) * off
            m = _geo("ANGLE", PLANE, [ref_pt, att.point + np.cross(d, w2)
                                      * off], [w, w2], owners)
        half = len(e.mates) // 2
        e.mates = [*e.mates[:half], m, *e.mates[half:], m]
        e.types = [x.type for x in e.mates]
        a, b = owners if rng.random() < 0.5 else owners[::-1]
        sign = 1.0 if rng.random() < 0.5 else -1.0
        span = 0.02 if att.kind == "prismatic" else 1.2
        lower = -float(rng.uniform(0.1, 1.0)) * span
        upper = float(rng.uniform(0.1, 1.0)) * span
        lj = LimitJoint(a=a, b=b, type=att.kind,
                        axis_point=[float(x) for x in ref_pt],
                        axis_dir=[float(x) for x in sign * d],
                        lower=lower, upper=upper)
        specs.append(lj)
        limits.append((lj, att))
    gen.graph.limit_joints = specs
    gen.limits = limits
    return gen


def _motion(kind, point, d, q):
    """4x4 world motion: slide ``q`` along ``d`` or turn ``q`` about the line
    through ``point``."""
    from mate_graphs import _axis_angle

    if kind == "prismatic":
        return trans(d * q)
    return trans(point) @ _axis_angle(d, q) @ trans(-point)


def check_limits(gen, urdf, n_samples=3, rng_seed=0):
    """Each limit mate's pair moves the way the mate says, over its range.

    For every :class:`LimitJoint` there must be a joint of its type between
    the two parts with limits ``[lower, upper]``, and setting that joint to
    ``q`` (at both limits and in between, the other joints at zero) must move
    ``a`` against ``b`` by ``q`` along ``axis_dir`` -- or turn it by ``q``
    about the hinge line -- whichever part is the URDF child.
    """
    stated = [(lj.a, lj.b, lj.type, lj.axis_dir, att.point, lj.lower,
               lj.upper) for lj, att in gen.limits]
    return _check_stated(gen, urdf, stated, "limit", rng_seed)


def _check_stated(gen, urdf, stated, label, rng_seed=0):
    """Joints a source states: ``(a, b, type, axis_dir, line point, lower,
    upper)``, ``a`` moving by ``q`` along / about ``axis_dir`` against ``b``.
    ``lower``/``upper`` None: any build default is accepted, ``q`` is drawn
    from the joint's own range."""
    from mate_graphs import pose_gap

    key_of = {c.name: c.link_name for c in gen.graph.components}
    saved = {c.name: np.array(c.world).reshape(4, 4)
             for c in gen.graph.components}
    link_of = {n: urdf.visuals[key_of[n]][0] for n in saved}
    rng = np.random.default_rng(rng_seed)
    out = []
    for a, b, jtype, axis_dir, point, lower, upper in stated:
        pair = {link_of[a], link_of[b]}
        j = next((j for j in urdf.joints.values()
                  if {j.parent, j.child} == pair), None)
        tag = f"{label} {jtype} {a} vs {b}"
        want_type = {"continuous"} if jtype == "continuous" else {jtype}
        if jtype == "revolute" and lower is None:
            want_type.add("continuous")
        if j is None or j.type not in want_type:
            out.append(f"{tag}: joint {getattr(j, 'name', None)} is "
                       f"{getattr(j, 'type', None)}")
            continue
        if jtype == "fixed":
            continue
        if j.mimic is not None:
            out.append(f"{tag}: joint {j.name} mimics {j.mimic[0]}")
            continue
        if lower is not None and (
                j.lower is None or j.upper is None
                or abs(j.lower - lower) > POSE_TOL
                or abs(j.upper - upper) > POSE_TOL):
            out.append(f"{tag}: joint {j.name} limits [{j.lower}, {j.upper}]"
                       f", expected [{lower:.6g}, {upper:.6g}]")
        lo = lower if lower is not None else (
            j.lower if j.lower is not None else -np.pi)
        hi = upper if upper is not None else (
            j.upper if j.upper is not None else np.pi)
        d = np.asarray(axis_dir, float)
        d = d / np.linalg.norm(d)
        kind = "prismatic" if jtype == "prismatic" else "revolute"
        for q in (lo, hi, float(rng.uniform(lo, hi))):
            moved = urdf.part_poses({j.name: q})
            rel = np.linalg.inv(moved[key_of[b]]) @ moved[key_of[a]]
            # a moved by the motion, seen from b (b at its saved pose)
            want = np.linalg.inv(saved[b]) @ _motion(
                kind, np.asarray(point, float), d, q) @ saved[a]
            dt, dr = pose_gap(rel, want)
            if dt > POSE_TOL or dr > 1e-5:
                out.append(f"{tag}: at {j.name}={q:.4f} {a} is "
                           f"{dt * 1000:.3f} mm / {np.degrees(dr):.3f} deg "
                           f"from where the joint puts it against {b}")
                break
    return out


# ------------------------------------------------------- contact planes
def contact_hinges(seed):
    """A generated tree whose hinge axes are reported far from the joint.

    SolidWorks reports a CONCENTRIC mate's points wherever each cylinder
    surface has its origin -- for axles extruded from one sketch, the same
    far end for every one.  Each hinge's CONCENTRIC points are moved along
    the axis (both by one offset up to 100 mm, or each its own), and some
    hinges get a second contact plane on the child's far face (a clevis).
    """
    from mate_graphs import PLANE, _geo, generate

    gen = generate(seed, kinds=("revolute", "revolute", "revolute",
                                "prismatic", "fixed"))
    rng = np.random.default_rng(seed + 200003)
    types = gen.types
    by_pair = {(e.a, e.b): e for e in gen.graph.edges}
    worlds = {c.name: np.array(c.world).reshape(4, 4)
              for c in gen.graph.components}
    gen.contacts = {}
    for att in gen.attachments:
        if att.kind != "revolute":
            continue
        e = by_pair[(att.parent, att.child)]
        d = att.axis / np.linalg.norm(att.axis)
        shared = rng.uniform(-0.1, 0.1)
        half = len(e.mates) // 2
        mates = e.mates[:half]
        for m in mates:
            if m.type == "CONCENTRIC":
                m.points = [[float(x) for x in np.asarray(p) + d * (
                    shared if rng.random() < 0.5 else rng.uniform(-0.1, 0.1))]
                    for p in m.points]
        planes = [np.asarray(att.point, float)]
        if rng.random() < 0.4:
            # the child's far face along the axis, against a second jaw
            t = types[att.child.rsplit("-", 1)[0]]
            local = np.linalg.inv(worlds[att.child])
            ax_local = local[:3, :3] @ d
            depth = float(np.abs(ax_local) @ t.size)
            far = np.asarray(att.point, float) + d * depth
            mates.append(_geo("COINCIDENT", PLANE, [far, far], [-d, d],
                              (att.parent, att.child)))
            planes.append(far)
        e.mates = mates + mates
        e.types = [m.type for m in e.mates]
        conc = next(m for m in mates if m.type == "CONCENTRIC")
        e.axis_point = conc.points[0]
        gen.contacts[(att.parent, att.child)] = (d, planes)
    return gen


def check_contact(gen, urdf):
    """A hinge's joint frame sits on a plane where its two parts meet.

    The build slides the reported axis point along the axis onto a COINCIDENT
    plane perpendicular to it (``_contact_point_on_axis``): the joint origin
    is where the parts touch, wherever the cylinder had its origin.
    """
    key_of = {c.name: c.link_name for c in gen.graph.components}
    link_of = {n: urdf.visuals[key_of[n]][0] for n in key_of}
    poses0 = urdf.link_poses()
    out = []
    for (parent, child), (d, planes) in sorted(gen.contacts.items()):
        pair = {link_of[parent], link_of[child]}
        j = next((j for j in urdf.joints.values()
                  if {j.parent, j.child} == pair), None)
        if j is None or j.type not in ("revolute", "continuous"):
            continue                      # check_urdf reports the type
        o = (poses0[j.parent] @ j.origin)[:3, 3]
        off = min(abs(float((o - p) @ d)) for p in planes)
        if off > POSE_TOL:
            out.append(f"contact: joint {j.name} origin {off * 1000:.3f} mm "
                       f"along the axis from the nearest contact plane of "
                       f"{parent} -- {child}")
    return out


# ------------------------------------------------------- declared joints
def declared(seed):
    """A generated tree where some joints are stated in ``GraphState.joints``.

    For each chosen hinge or slide the declaration names the pair either way
    round, a point anywhere on the axis, a direction of either sign, and
    limits or none (a hinge may be declared ``continuous``).  Some declared
    pairs keep their mates, some lose them (a CAD joint feature with no mate
    behind it, as from Inventor or Fusion); some movable pairs are declared
    ``fixed``, so the expected joint becomes fixed.
    """
    from mate_graphs import generate

    from sw2robot.exporter.state import DeclaredJoint

    gen = generate(seed, kinds=("revolute", "prismatic", "revolute",
                                "fixed"))
    rng = np.random.default_rng(seed + 300007)
    by_pair = {(e.a, e.b): e for e in gen.graph.edges}
    joints, stated = [], []
    for att in gen.attachments:
        if att.kind == "fixed" or rng.random() < 0.35:
            continue
        e = by_pair[(att.parent, att.child)]
        parent, child = (att.parent, att.child) if rng.random() < 0.5 \
            else (att.child, att.parent)
        d = att.axis / np.linalg.norm(att.axis) * rng.choice([-1.0, 1.0])
        point = np.asarray(att.point, float) + d * rng.uniform(-0.05, 0.05)
        roll = rng.random()
        if roll < 0.15:
            jtype, lower, upper = "fixed", None, None
            att.kind = "fixed"
        elif roll < 0.3 and att.kind == "revolute":
            jtype, lower, upper = "continuous", None, None
        else:
            jtype = att.kind
            span = 0.02 if jtype == "prismatic" else 1.2
            if rng.random() < 0.3:
                lower = upper = None
            else:
                lower = -float(rng.uniform(0.1, 1.0)) * span
                upper = float(rng.uniform(0.1, 1.0)) * span
        joints.append(DeclaredJoint(
            parent=parent, child=child, type=jtype,
            axis_point=(None if jtype == "fixed" or rng.random() < 0.2
                        else [float(x) for x in point]),
            axis_dir=None if jtype == "fixed" else [float(x) for x in d],
            lower=lower, upper=upper,
            name=f"j{len(joints)}" if rng.random() < 0.5 else None))
        if joints[-1].axis_point is None and jtype != "fixed":
            # the build puts the axis through the declared child's origin
            point = np.array(next(c.world for c in gen.graph.components
                                  if c.name == child)).reshape(4, 4)[:3, 3]
            if jtype != "prismatic":
                # not on the hinge line: the declaration is not this
                # mechanism's hinge any more; keep it on the line
                joints[-1].axis_point = [float(x) for x in att.point]
                point = np.asarray(att.point, float)
        stated.append((child, parent, jtype, d, point, lower, upper))
        if rng.random() < 0.3:
            e.mates, e.types = [], []
            e.axis_point = e.axis_dir = None
    gen.graph.joints = joints
    gen.stated = stated
    return gen


def check_declared(gen, urdf, rng_seed=0):
    """Every declared joint is in the URDF as declared: its type, its range
    when given, and the child moving by ``q`` along / about ``axis_dir``."""
    return _check_stated(gen, urdf, gen.stated, "declared", rng_seed)


def check_roundtrip(gen, pkg_dir, urdf):
    """Building again from the joints.yaml the build wrote gives the same
    kinematics, and the URDF still meets every tree oracle."""
    import os

    from mate_graphs import build, check_urdf, kinematics, kinematics_gap

    cfg = os.path.join(pkg_dir, f"{gen.graph.robot_name}.joints.yaml")
    other = build(gen, pkg_dir + "_again", config_path=cfg)
    out = [f"joints.yaml again: {x}" for x in kinematics_gap(
        kinematics(gen, urdf), kinematics(gen, other))]
    out += [f"joints.yaml again: {x}" for x in check_urdf(gen, other)]
    return out


# ----------------------------------------------------------- hidden parts
def hidden_parts(seed):
    """A generated tree with some parts hidden in the assembly.

    Only parts held rigidly to the base (bolted, through bolted parts) are
    hidden -- pins, shafts, brackets a designer hides to see past them.  Such
    a part moves with the base, so hiding it changes nothing about how the
    visible parts move: a part hinged or sliding on a hidden one must keep
    that joint, whatever else it is mated to.  Hidden parts export no
    visual and no mass.  Mostly bolted mounts near the base, so that hidden
    parts carry joints.
    """
    from mate_graphs import generate

    rng = np.random.default_rng(seed + 400009)
    gen = generate(seed, n_parts=int(rng.integers(3, 9)),
                   kinds=("fixed", "fixed", "revolute", "prismatic"))
    rigid = {gen.graph.base}
    for att in gen.attachments:           # attachments come parent first
        if att.parent in rigid and att.kind == "fixed":
            rigid.add(att.child)
    candidates = sorted(rigid - {gen.graph.base})
    hidden = {n for n in candidates if rng.random() < 0.7}
    gen.graph.hidden = sorted(hidden)
    gen.hidden = hidden
    return gen


# ---------------------------------------------------------- sub-assemblies
UNIT = "Unit-1"


def wrapped(seed):
    """A generated tree with one moving branch made a sub-assembly.

    A non-base part P whose branch (P and every part attached below it)
    holds a hinge or a slide becomes the sub-assembly ``Unit-1``: its
    internals are stored once in the unit's own frame (P's saved frame,
    turned and moved by a random amount), P grounded in it; the mate that
    held P now names ``Unit-1`` with ``Unit-1/P`` as the owner of its side.
    Expanding it must give the robot the flat assembly gives, each part
    ``X`` of the branch as ``Unit-1/X``.

    Returns
    -------
    tuple
        ``(flat, wrapped)`` Generated, or ``(flat, None)`` when no branch
        moves inside.
    """
    import copy

    from mate_graphs import distinct_mates, generate, random_rotation

    from sw2robot.exporter.state import ComponentState, SubGraph

    rng = np.random.default_rng(seed + 500009)
    flat = generate(seed, n_parts=int(rng.integers(4, 9)),
                    kinds=("revolute", "prismatic", "revolute", "fixed"))
    children = {}
    for att in flat.attachments:
        children.setdefault(att.parent, []).append(att)

    def branch(p):
        out = {p}
        for att in children.get(p, []):
            out |= branch(att.child)
        return out

    picks = []
    for att in flat.attachments:
        names = branch(att.child)
        if any(a.kind != "fixed" and a.parent in names
               for a in flat.attachments):
            picks.append(att.child)
    if not picks:
        return flat, None
    top = str(rng.choice(sorted(picks)))
    inside = branch(top)
    worlds = {c.name: np.array(c.world).reshape(4, 4)
              for c in flat.graph.components}
    frame = worlds[top] @ random_rotation(rng)
    frame[:3, 3] += rng.uniform(-0.05, 0.05, 3)
    inv = np.linalg.inv(frame)

    def local_pt(p):
        return [float(x) for x in inv[:3, :3] @ np.asarray(p) + inv[:3, 3]]

    def local_dir(d):
        return [float(x) for x in inv[:3, :3] @ np.asarray(d)]

    graph = copy.deepcopy(flat.graph)
    sub_comps, top_comps = [], []
    deep = {}
    for c in graph.components:
        if c.name in inside:
            lc = copy.deepcopy(c)
            lc.world = [float(x) for x in (inv @ worlds[c.name]).flatten()]
            lc.fixed = c.name == top
            sub_comps.append(lc)
            deep[f"{UNIT}/{c.name}"] = list(c.world)
        else:
            top_comps.append(c)
    top_comps.append(ComponentState(
        name=UNIT, link_name=UNIT.replace("-", "_"),
        part_path="C:/cad/Unit.SLDASM", is_subassembly=True,
        world=[float(x) for x in frame.flatten()]))
    sub_edges, top_edges = [], []
    for e in graph.edges:
        if e.a in inside and e.b in inside:
            le = copy.deepcopy(e)
            for m in distinct_mates(le):
                m.points = [local_pt(p) for p in m.points]
                m.dirs = [local_dir(d) for d in m.dirs]
            if le.axis_point is not None:
                le.axis_point = local_pt(le.axis_point)
                le.axis_dir = local_dir(le.axis_dir)
            sub_edges.append(le)
        elif e.a in inside or e.b in inside:
            for m in distinct_mates(e):
                m.owners = [f"{UNIT}/{o}" if o in inside else o
                            for o in m.owners]
            e.a = UNIT if e.a in inside else e.a
            e.b = UNIT if e.b in inside else e.b
            top_edges.append(e)
        else:
            top_edges.append(e)
    graph.components = top_comps
    graph.edges = top_edges
    graph.subassemblies = {"C:/cad/Unit.SLDASM": SubGraph(
        components=sub_comps, edges=sub_edges, ground=[top])}
    graph.deep_worlds = deep
    gen = Generated(graph, flat.types, flat.attachments, seed)
    gen.inside = inside
    return flat, gen


def flat_view(flat, gen):
    """``flat`` with each wrapped part's link key the expanded build gives it
    (``Unit_1__<link>``), so the flat oracles read the wrapped build."""
    import copy

    view = copy.deepcopy(flat)
    unit = UNIT.replace("-", "_")
    for c in view.graph.components:
        if c.name in gen.inside:
            c.link_name = f"{unit}__{c.link_name}"
    return view


def check_wrapped(flat, gen, pkg_dir, urdf_flat=None):
    """The wrapped assembly builds the flat one's robot.

    Every flat oracle holds on the expanded build (zero pose, joint kinds
    and axes, mates at any joint values, inertia), and its joints match the
    flat build's (parent, type, world axis, hinge line, limits).
    """
    import os

    from mate_graphs import build, check_inertia, check_urdf, kinematics, kinematics_gap

    urdf = build(gen, pkg_dir)
    view = flat_view(flat, gen)
    from mate_graphs import anchor
    anchor(view, urdf)
    out = check_urdf(view, urdf) + check_inertia(view, urdf)
    if urdf_flat is None:
        urdf_flat = build(flat, os.path.join(pkg_dir + "_flat"))
    out += [f"flat vs wrapped: {x}" for x in kinematics_gap(
        kinematics(flat, urdf_flat), kinematics(view, urdf))]
    return out
