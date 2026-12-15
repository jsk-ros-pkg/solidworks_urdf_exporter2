"""Round standoffs between two parts that they hold rigid together.

A standoff meets each of the parts it joins by a pin-like pair (a concentric
and a face contact), so each of its edges is pairwise a hinge about its own
axis.  Several standoffs at separate parallel axes lock the two parts
together, and a standoff spinning in its holes moves nothing else: no joint
may separate the two parts.  One standoff alone is a real hinge pin.
"""
import numpy as np
from test_classify_geo import X, Y, Z, coinc_planes, conc, dist_planes, dup

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    MateEdge,
    MateGeo,
)

HEIGHT = 0.03            # standoff length (m)
SPAN = 0.02              # half the spacing of the standoff pattern (m)
MOVABLE = ("revolute", "continuous", "prismatic")


def _comp(name, xyz=(0.0, 0.0, 0.0)):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(name=name, link_name=name.replace("-", "_"),
                          part_path=f"X:/{name.rsplit('-', 1)[0]}.SLDPRT",
                          world=[float(x) for x in w.flatten()])


def _edge(a, b, mates_):
    ax = next(((m["points"][0], m["dirs"][0]) for m in mates_
               if m["type"] == "CONCENTRIC"), None)
    return MateEdge(a=a, b=b, types=[m["type"] for m in mates_],
                    axis_point=ax[0] if ax else None,
                    axis_dir=ax[1] if ax else None,
                    mates=[MateGeo(**m) for m in mates_])


def _pin(a, b, p, axis=Z):
    """A concentric pin and a face contact normal to it."""
    p = [float(v) for v in p]
    return _edge(a, b, dup(conc(p, axis), coinc_planes(p, axis)))


def _bolted(a, b, p, q):
    """Two bolts at separate axes and a face contact: a rigid mount."""
    p, q = [float(v) for v in p], [float(v) for v in q]
    return _edge(a, b, dup(conc(p, Z), conc(q, Z), coinc_planes(p, Z)))


def _plate_on_standoffs(spots, extra_comps=(), extra_edges=()):
    """A plate on the base, held by one standoff at each (x, y) spot."""
    comps = [_comp("base-1"), _comp("plate-1", (0.0, 0.0, HEIGHT))]
    edges = []
    for i, (x, y) in enumerate(spots, 1):
        name = f"standoff-{i}"
        comps.append(_comp(name, (x, y, 0.0)))
        edges.append(_pin("base-1", name, (x, y, 0.0)))
        edges.append(_pin(name, "plate-1", (x, y, HEIGHT)))
    comps.extend(extra_comps)
    edges.extend(extra_edges)
    return GraphState(robot_name="mount", source_assembly="mount.SLDASM",
                      components=comps, edges=edges, ground=["base-1"])


def _movable(model):
    return sorted(j.name for j in model.joints if j.jtype in MOVABLE)


def _rigid_between(model, a, b):
    """True when no movable joint lies on the tree path from ``a`` to ``b``."""
    parent = {j.child: j for j in model.joints}

    def up(link):
        path = [link]
        while link in parent:
            link = parent[link].parent
            path.append(link)
        return path
    pa, pb = up(a), up(b)
    common = set(pa) & set(pb)
    # the joint into each link below the common ancestor
    return all(parent[n].jtype not in MOVABLE for n in pa + pb
               if n not in common)


CORNERS = [(sx * SPAN, sy * SPAN) for sx in (-1, 1) for sy in (-1, 1)]


def test_plate_on_four_standoffs_has_no_joint():
    model = build_model(_plate_on_standoffs(CORNERS))
    assert _rigid_between(model, "base_1", "plate_1")
    assert _movable(model) == []


def test_plate_on_three_standoffs_has_no_joint():
    model = build_model(_plate_on_standoffs(
        [(-SPAN, 0.0), (SPAN, 0.0), (0.0, SPAN)]))
    assert _rigid_between(model, "base_1", "plate_1")
    assert _movable(model) == []


def test_part_on_a_standoff_plate_rides_the_base():
    motor = _comp("motor-1", (0.0, 0.0, HEIGHT))
    mount = _bolted("plate-1", "motor-1", (-SPAN / 2, 0.0, HEIGHT),
                    (SPAN / 2, 0.0, HEIGHT))
    model = build_model(_plate_on_standoffs(CORNERS, [motor], [mount]))
    assert _rigid_between(model, "base_1", "motor_1")
    assert _movable(model) == []


def test_single_standoff_is_a_real_hinge():
    # one pin between base and plate: the plate turns about it
    model = build_model(_plate_on_standoffs([(0.0, 0.0)]))
    assert not _rigid_between(model, "base_1", "plate_1")


def test_hinge_on_a_standoff_plate_stays_movable():
    # a lever pinned to the plate on an axis of its own is a real hinge
    lever = _comp("lever-1", (0.0, SPAN, HEIGHT))
    pin = _pin("plate-1", "lever-1", (0.0, SPAN, HEIGHT))
    model = build_model(_plate_on_standoffs(
        [(-SPAN, 0.0), (SPAN, 0.0)], [lever], [pin]))
    assert _rigid_between(model, "base_1", "plate_1")
    assert not _rigid_between(model, "plate_1", "lever_1")


def test_wheel_on_an_axle_bolted_to_the_base_keeps_its_hinge():
    # the wheel is pinned to the axle and to the base on one line, but the
    # axle is bolted to the base: the wheel is a joint, not a bridge
    comps = [_comp("base-1"), _comp("axle-1"), _comp("wheel-1")]
    edges = [_bolted("base-1", "axle-1", (0.0, 0.0, 0.0), (SPAN, 0.0, 0.0)),
             _pin("axle-1", "wheel-1", (0.0, 0.0, HEIGHT)),
             _pin("base-1", "wheel-1", (0.0, 0.0, 0.0))]
    model = build_model(GraphState(
        robot_name="wheel", source_assembly="wheel.SLDASM",
        components=comps, edges=edges, ground=["base-1"]))
    assert not _rigid_between(model, "base_1", "wheel_1")


def test_actuator_held_by_a_leg_loop_stays_a_hinge():
    # an actuator pinned to the frame and to a link on one roll axis (x);
    # the link reaches the frame again only through a leg of hinges about a
    # perpendicular axis (y), closed by a pose mate from the foot to the
    # frame.  That loop freezes the roll in the whole assembly, but it is a
    # mechanism, not a mount: the actuator stays a hinge
    reach = 4 * HEIGHT
    comps = [_comp("base-1"), _comp("actuator-1"),
             _comp("link-1", (SPAN, 0.0, 0.0)),
             _comp("thigh-1", (SPAN, 0.0, -HEIGHT)),
             _comp("shin-1", (SPAN, 0.0, -2 * HEIGHT)),
             _comp("foot-1", (SPAN, 0.0, -reach))]
    edges = [_pin("base-1", "actuator-1", (0.0, 0.0, 0.0), X),
             _pin("actuator-1", "link-1", (SPAN, 0.0, 0.0), X),
             _pin("link-1", "thigh-1", (SPAN, 0.0, -HEIGHT), Y),
             _pin("thigh-1", "shin-1", (SPAN, 0.0, -2 * HEIGHT), Y),
             _pin("shin-1", "foot-1", (SPAN, 0.0, -3 * HEIGHT), Y),
             _edge("foot-1", "base-1",
                   dup(dist_planes([SPAN, SPAN, -reach], Y)))]
    model = build_model(GraphState(
        robot_name="leg", source_assembly="leg.SLDASM",
        components=comps, edges=edges, ground=["base-1"]))
    assert not _rigid_between(model, "base_1", "link_1")
