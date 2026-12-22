"""A loop closure's point and axis are in the frame of the URDF's root link.

The relay (``loop_closure_relay.py``) places each cut hinge in the frame of
the root link the URDF is written in.  A SW2URDF config may give the root
link its own authored frame (a CoordSys), and ``root_xyz`` /
``root_z_offset`` move the root: the closures have to be in that frame too,
not in the base part's own frame, or the hinge lands beside the joint it
cuts and the loop locks.
"""
import numpy as np
from test_loop_mimic import _comp, _graph, _hinge_z

from sw2robot.exporter.model import build_model, build_tree, from_graph

# a parallelogram on the plate: crank and rocker hinged to it, a coupler bar
# across their tips; the tree cuts one of the four hinges
HINGES = {("plate", "crank"): (0.0, 0.0, 0.0),
          ("crank", "bar"): (0.0, 0.1, 0.0),
          ("bar", "rocker"): (0.2, 0.1, 0.0),
          ("rocker", "plate"): (0.2, 0.0, 0.0)}


def _linkage():
    comps = [_comp("plate", fixed=True), _comp("crank"),
             _comp("bar", (0.0, 0.1, 0.0)), _comp("rocker", (0.2, 0.0, 0.0))]
    return _graph(comps, [_hinge_z(a, b, p) for (a, b), p in HINGES.items()],
                  ground=["plate"])


def _cut_hinge(closure):
    """The assembly-frame point of the hinge ``closure`` cuts."""
    ends = {"plate" if n == "base_link" else n
            for n in (closure["link_a"], closure["link_b"])}
    (point,) = [p for pair, p in HINGES.items() if set(pair) == ends]
    return np.asarray(point)


def _in_root(anchor, closure):
    """``closure``'s point and axis in the assembly frame."""
    point = (anchor @ np.append(closure["point"], 1.0))[:3]
    return point, anchor[:3, :3] @ np.asarray(closure["axis"], float)


def test_a_closure_is_in_the_authored_frame_of_the_root():
    comps, adjacency, _ground = from_graph(_linkage())
    plate = next(c for c in comps if c.name == "plate")
    # the root's authored frame: turned a quarter about X, off the plate's
    # origin
    frame = np.array([[1.0, 0.0, 0.0, 0.05],
                      [0.0, 0.0, -1.0, 0.02],
                      [0.0, 1.0, 0.0, 0.01],
                      [0.0, 0.0, 0.0, 1.0]])
    closures, anchors = [], {}
    build_tree(comps, adjacency, plate, closures_out=closures,
               anchor_frames={"plate": frame}, anchors_out=anchors)
    np.testing.assert_allclose(anchors["plate"], frame)
    (closure,) = closures[0]["closures"]
    point, axis = _in_root(anchors["plate"], closure)
    np.testing.assert_allclose(point, _cut_hinge(closure), atol=1e-8)
    np.testing.assert_allclose(np.abs(axis), [0.0, 0.0, 1.0], atol=1e-8)


def test_a_closure_follows_a_moved_root():
    config = {"root_xyz": [0.03, -0.04, 0.0], "root_z_offset": 0.01}
    model = build_model(_linkage(), config=config)
    (closure,) = model.loop_closures["closures"]
    point = np.add(closure["point"], [0.03, -0.04, 0.01])
    np.testing.assert_allclose(point, _cut_hinge(closure), atol=1e-8)
