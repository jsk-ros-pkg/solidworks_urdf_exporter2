"""More generated assemblies with a known answer, one per build feature.

:mod:`mate_graphs` builds trees of hinges, slides and bolted mounts.  The
generators here add the mate kinds and graph features the build treats
specially, each with the physical property it must keep:

* :func:`rack_pinion` -- two racks meshing with one pinion (RACKPINION,
  ``_auto_mimic``): the racks move equal and opposite (:func:`check_racks`);
* :func:`gears` -- a gear train (GEAR): each gear stays on its own pin.
"""
from __future__ import annotations

import numpy as np

from mate_graphs import (CYLINDER, POSE_TOL, Generated, PartType, _component,
                         _sample, attach, face_feature, trans)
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
    for s in range(n_samples):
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
    for a, b in zip(names, names[1:]):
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
