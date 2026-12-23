"""A Hinge mate's own angle limits bound its revolute joint (issue #687).

A lid hinged on a base about a pin along +Y, its angle face saved 45 deg
from the base's.  With *Specify angle limits* on, the hinge gives the joint
the range a LimitAngle with the same values gives, counted from the saved
angle; without them the hinge stays free.

Driven through :func:`extract_limit_joints` with fake mate features shaped
like the SolidWorks API objects, as in ``test_width_mate_travel``.  The
fake ``IHingeMateFeatureData`` carries only the members the real interface
has.  Angles in radians, lengths in metres.
"""
import numpy as np
import pytest
from test_limit_angle_sign import _AngleData, _rot
from test_width_mate_travel import _Doc, _Entity, _Feature, _Mate

from sw2robot.exporter import model
from sw2robot.exporter.modelparts import com_parts
from sw2robot.exporter.state import ComponentState

SW_MATE_ANGLE = 6
SW_MATE_HINGE = 22
CYLINDER = 4                   # swMateEntity2ReferenceType_e
Y = np.array([0.0, 1.0, 0.0])
PIN = (0.1, 0.0, 0.02)
N_BASE = np.array([1.0, 0.0, 0.0])
N_LID = _rot(Y, -np.radians(45)) @ N_BASE      # (0.707, 0, 0.707)


@pytest.fixture(autouse=True)
def _identity_as_iface(monkeypatch):
    monkeypatch.setattr(com_parts, "as_iface", lambda obj, _name: obj)


COMPS = [ComponentState(name=n, link_name=n,
                        world=[float(x) for x in np.eye(4).flatten()])
         for n in ("base-1", "lid-1")]


class _Transform:
    def __init__(self, R, t):
        self.ArrayData = [*np.asarray(R, float).T.flatten(), *t, 1.0, 0, 0, 0]


class _Component:
    def __init__(self, name, R, t=(0.0, 0.0, 0.0)):
        self.Name2 = name
        self.Transform2 = _Transform(R, t)


class _Face:
    """A planar face selected in an assembly: its normal in the part frame."""

    def __init__(self, comp, world_normal):
        self._comp = comp
        R = np.asarray(comp.Transform2.ArrayData[:9], float).reshape(3, 3).T
        self.Normal = list(R.T @ world_normal)

    def GetComponent(self):
        return self._comp


class _HingeData:
    """IHingeMateFeatureData: exactly the members the real interface has."""

    __slots__ = ("Angle", "AngleSelection", "MateAlignment", "MaxVal",
                 "MinVal", "_faces")

    def __init__(self, on, cur, max_val, min_val, faces):
        self.Angle = cur
        self.AngleSelection = on
        self.MateAlignment = 0
        self.MaxVal = max_val
        self.MinVal = min_val
        self._faces = faces

    def EntitiesToMate(self, kind):
        return self._faces if kind == 2 else ()


class _Pin(_Entity):
    def __init__(self, comp):
        super().__init__(comp, PIN, Y)
        self.ReferenceType = CYLINDER
        self.EntityParams.append(0.006)


def _hinge(on=True, max_deg=-15.0, min_deg=15.0, cur_deg=45.0, n_lid=N_LID):
    """The base face first, then the lid's; the lid part is turned in the
    assembly so its part-frame normal is not its world normal."""
    base = _Component("base-1", np.eye(3), (0.0, 0.0, 0.0))
    lid = _Component("lid-1", _rot([1, 1, 0], 0.7), (0.1, 0.0, 0.05))
    data = _HingeData(on, *np.radians([cur_deg, max_deg, min_deg]),
                      [_Face(base, N_BASE), _Face(lid, n_lid)])
    return _Feature("MateHinge",
                    _Mate(SW_MATE_HINGE, [_Pin("base-1"), _Pin("lid-1")]),
                    data)


def _limit_angle(lo_deg=30.0, hi_deg=60.0, cur_deg=45.0):
    ents = [_Entity("base-1", (0.0, 0.0, 0.0), N_BASE),
            _Entity("lid-1", (0.0, 0.0, 0.0), N_LID)]
    return _Feature("MateAngleDim", _Mate(SW_MATE_ANGLE, ents),
                    _AngleData(*np.radians([lo_deg, hi_deg, cur_deg])))


def test_hinge_with_angle_limits_gives_their_range():
    specs = model.extract_limit_joints(_Doc([_hinge()]), COMPS)
    assert len(specs) == 1
    spec = specs[0]
    assert spec["type"] == "revolute"
    assert (spec["a"], spec["b"]) == ("base-1", "lid-1")
    assert (spec["a_owner"], spec["b_owner"]) == ("base-1", "lid-1")
    assert np.degrees([spec["lower"], spec["upper"]]) == pytest.approx(
        [-15, 15])
    assert spec["axis_point"] == pytest.approx(list(PIN))
    assert abs(float(np.asarray(spec["axis_dir"]) @ Y)) == pytest.approx(1)


def test_hinge_without_angle_limits_stays_free(capsys):
    specs = model.extract_limit_joints(_Doc([_hinge(on=False)]), COMPS)
    assert specs == []
    assert "WARN" not in capsys.readouterr().out


def test_hinge_gives_what_the_same_limit_angle_gives():
    """The issue's comparison: limits 30..60 deg, saved at 45 deg."""
    hinge, = model.extract_limit_joints(_Doc([_hinge()]), COMPS)
    angle, = model.extract_limit_joints(_Doc([_limit_angle()]), COMPS)
    for key in ("a", "b", "type"):
        assert hinge[key] == angle[key]
    assert hinge["lower"] == pytest.approx(angle["lower"])
    assert hinge["upper"] == pytest.approx(angle["upper"])
    assert hinge["axis_dir"] == pytest.approx(angle["axis_dir"])


@pytest.mark.parametrize("cur_deg", [45.0, 200.0])
def test_turning_the_hinge_grows_the_mate_angle(cur_deg):
    """+q turns side ``a`` the way that grows the mate angle, below and past
    180 deg, as for a LimitAngle."""
    n_lid = _rot(Y, -np.radians(cur_deg)) @ N_BASE
    spec, = model.extract_limit_joints(
        _Doc([_hinge(cur_deg=cur_deg, n_lid=n_lid)]), COMPS)
    axis = np.asarray(spec["axis_dir"], float)
    for q in np.linspace(spec["lower"], spec["upper"], 5):
        turned = _rot(axis, q) @ N_BASE
        ang = np.degrees(np.arctan2(np.cross(n_lid, turned) @ Y,
                                    n_lid @ turned)) % 360
        assert ang == pytest.approx(cur_deg + np.degrees(q))


def test_hinge_with_an_unreadable_definition_stays_free_with_a_warning(capsys):
    feat = _hinge()
    feat._data = None
    assert model.extract_limit_joints(_Doc([feat]), COMPS) == []
    assert "WARN: hinge mate" in capsys.readouterr().out


def test_hinge_with_a_reversed_range_stays_free_with_a_warning(capsys):
    specs = model.extract_limit_joints(
        _Doc([_hinge(max_deg=15.0, min_deg=-15.0)]), COMPS)
    assert specs == []
    assert "empty range" in capsys.readouterr().out
