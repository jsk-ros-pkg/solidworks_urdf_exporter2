"""A LimitAngle between two faces: +q turns side ``a`` the way that grows
the mate angle (issue #685).

Driven through :func:`extract_limit_joints` with fake mate features shaped
like the SolidWorks API objects, as in ``test_width_mate_travel``.  Angles
in radians, as the API returns them.
"""
import numpy as np
import pytest
from test_width_mate_travel import _Doc, _Entity, _Feature, _Mate

from sw2robot.exporter import model
from sw2robot.exporter.modelparts import com_parts
from sw2robot.exporter.state import ComponentState

SW_MATE_ANGLE = 6
Z = np.array([0.0, 0.0, 1.0])


class _AngleData:
    def __init__(self, lo, hi, cur):
        self.MinimumAngle = lo
        self.MaximumAngle = hi
        self.Angle = cur


@pytest.fixture(autouse=True)
def _identity_as_iface(monkeypatch):
    monkeypatch.setattr(com_parts, "as_iface", lambda obj, _name: obj)


COMPS = [ComponentState(name=n, link_name=n,
                        world=[float(x) for x in np.eye(4).flatten()])
         for n in ("arm-1", "base-1")]


def _rot(axis, q):
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


def _mate_angle(na, nb):
    """The mate angle in [0, 2pi), measured from nb to na about +Z."""
    return float(np.arctan2(np.cross(nb, na) @ Z, nb @ na)) % (2 * np.pi)


def _spec(lo_deg, hi_deg, cur_deg):
    nb = np.array([1.0, 0.0, 0.0])
    na = _rot(Z, np.radians(cur_deg)) @ nb
    ents = [_Entity("arm-1", (0.0, 0.0, 0.0), na),
            _Entity("base-1", (0.0, 0.0, 0.0), nb)]
    feat = _Feature("MateAngleDim", _Mate(SW_MATE_ANGLE, ents),
                    _AngleData(*np.radians([lo_deg, hi_deg, cur_deg])))
    specs = model.extract_limit_joints(_Doc([feat]), COMPS)
    assert len(specs) == 1
    spec = specs[0]
    assert spec["type"] == "revolute" and spec["a"] == "arm-1"
    return spec, na, nb


def test_issue_mocked_hinge_25_85_saved_at_35():
    spec, na, nb = _spec(25, 85, 35)
    assert np.degrees([spec["lower"], spec["upper"]]) == pytest.approx(
        [-10, 50])
    na_q = _rot(spec["axis_dir"], np.radians(20)) @ na
    assert np.degrees(_mate_angle(na_q, nb)) == pytest.approx(55)


@pytest.mark.parametrize("lo, hi, cur", [(55, 305, 82.1), (55, 305, 72.3),
                                         (25, 85, 35), (190, 300, 200),
                                         (100, 350, 250)])
def test_faces_stay_inside_the_cad_range(lo, hi, cur):
    """Below and past 180 deg (where cross(n_a, n_b) flips)."""
    spec, na, nb = _spec(lo, hi, cur)
    for q in np.linspace(spec["lower"], spec["upper"], 9):
        ang = np.degrees(_mate_angle(_rot(spec["axis_dir"], q) @ na, nb))
        assert ang == pytest.approx(cur + np.degrees(q))
        assert lo - 1e-6 <= ang <= hi + 1e-6


@pytest.mark.parametrize("cur_deg", [0, 180])
def test_parallel_faces_keep_the_hinge_for_the_build(cur_deg):
    """Faces parallel at the saved pose (a straight knee, a closed door) do
    not tell which way the angle opens.  The mate is still kept -- it says
    the pair is a hinge -- with the face normal for its axis; the build
    turns it about the pair's pin and leaves the range out
    (``test_limit_angle_off_pin``)."""
    nb = np.array([1.0, 0.0, 0.0])
    na = _rot(Z, np.radians(cur_deg)) @ nb
    ents = [_Entity("arm-1", (0.0, 0.0, 0.0), na),
            _Entity("base-1", (0.0, 0.0, 0.0), nb)]
    feat = _Feature("MateAngleDim", _Mate(SW_MATE_ANGLE, ents),
                    _AngleData(*np.radians([0, 120, cur_deg])))
    (spec,) = model.extract_limit_joints(_Doc([feat]), COMPS)
    assert spec["type"] == "revolute"
    assert abs(np.asarray(spec["axis_dir"]) @ na) == pytest.approx(1.0)
