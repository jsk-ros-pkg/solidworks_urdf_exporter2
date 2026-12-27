"""A four-bar is driven by the hinge its motor turns.

The motor is bolted to the ground bar and turns one bar; the other bar pivots
freely on the base.  Neither the order of the part names (the tree once cut
the motor's own hinge when ``motor`` sorted after ``base``) nor the bar
lengths (the shorter bar once drove) may move the drive to the free hinge.
"""
import pytest

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import MateEdge
from tests.test_loop_mimic import PLANE, _comp, _geo, _graph, _hinge_z


def _arm(motor_bar, other_bar):
    a, d = (0.0, 0.0, 0.0), (0.08, 0.0, 0.0)
    b = (0.0, motor_bar, 0.0)
    c = (0.08, other_bar, 0.0)
    comps = [_comp("base", fixed=True), _comp("motor"), _comp("arm", a),
             _comp("coupler", b), _comp("link", c)]
    # the motor is bolted to the base: two pins and a face
    bolt = MateEdge(
        a="base", b="motor", types=["COINCIDENT", "COINCIDENT", "COINCIDENT"],
        mates=[_geo("COINCIDENT", [(PLANE, (0, 0, 0), n), (PLANE, (0, 0, 0), n)])
               for n in ((1, 0, 0), (0, 1, 0), (0, 0, 1))])
    edges = [bolt,
             _hinge_z("motor", "arm", a),
             _hinge_z("arm", "coupler", b),
             _hinge_z("coupler", "link", c),
             _hinge_z("base", "link", d)]
    return _graph(comps, edges, ground=["base"])


@pytest.mark.parametrize("motor_bar,other_bar", [(0.06, 0.10), (0.10, 0.06)])
def test_motor_hinge_drives_the_four_bar(motor_bar, other_bar):
    model = build_model(_arm(motor_bar, other_bar))
    by_pair = {frozenset((j.parent, j.child)): j for j in model.joints}
    drive = by_pair.get(frozenset(("motor", "arm")))
    assert drive is not None and drive.jtype == "revolute"
    assert drive.mimic is None
    free = by_pair[frozenset(("base", "link"))]
    assert free.mimic and free.mimic["joint"] == drive.name
