"""A free WIDTH mate bounds a prismatic joint's travel (issue #59).

A cart slides in a slotted rail.  The real end stops are a free width mate:
the rail's slot faces (outer, ``a0 < a1``) and the cart's tab faces (inner,
``b0 < b1``) along the slide axis.  From the assembled pose the cart can move
``[a0 - b0, a1 - b1]``.  A limit distance mate on the same pair is only a
position helper (min 0, max 100 m), so its range must be intersected with the
width range, not used on its own.

Driven through :func:`extract_limit_joints` with fake mate features shaped
like the SolidWorks API objects (``IFeature`` / ``IMate2`` / ``IMateEntity2``
/ feature data).  ``as_iface`` is patched to identity.  Lengths in metres,
as the API returns them.
"""
import numpy as np
import pytest

from sw2robot.exporter import model
from sw2robot.exporter.modelparts import com_parts
from sw2robot.exporter.state import ComponentState

SW_MATE_DISTANCE = 5
SW_MATE_WIDTH = 11
SW_MATE_WIDTH_CENTERED = 0
SW_MATE_WIDTH_FREE = 1
PLANE = 3                      # swMateEntity2Planar-like ReferenceType


class _Comp:
    def __init__(self, name):
        self.Name2 = name


class _Entity:
    def __init__(self, comp, point, normal):
        self.ReferenceComponent = _Comp(comp)
        self.ReferenceType = PLANE
        self.EntityParams = list(point) + list(normal)


class _Mate:
    def __init__(self, mtype, entities):
        self.Type = mtype
        self._ents = entities

    def GetMateEntityCount(self):
        return len(self._ents)

    def MateEntity(self, i):
        return self._ents[i]


class _DistanceData:
    def __init__(self, lo, hi, cur):
        self.MinimumDistance = lo
        self.MaximumDistance = hi
        self.Distance = cur


class _WidthData:
    def __init__(self, constraint):
        self.ConstraintType = constraint


class _Feature:
    def __init__(self, type_name="MateGroup", mate=None, data=None, subs=()):
        self._type = type_name
        self._mate = mate
        self._data = data
        self._subs = list(subs)
        self._next = None

    def GetTypeName2(self):
        return self._type

    def GetSpecificFeature2(self):
        return self._mate

    def GetDefinition(self):
        return self._data

    def GetFirstSubFeature(self):
        return self._subs[0] if self._subs else None

    def GetNextSubFeature(self):
        return self._next

    def GetNextFeature(self):
        return None


class _Doc:
    def __init__(self, mate_features):
        for f, nxt in zip(mate_features, [*mate_features[1:], None]):
            f._next = nxt
        self._group = _Feature("MateGroup", subs=mate_features)

    def FirstFeature(self):
        return self._group


@pytest.fixture(autouse=True)
def _identity_as_iface(monkeypatch):
    monkeypatch.setattr(com_parts, "as_iface", lambda obj, _name: obj)


COMPS = [ComponentState(name=n, link_name=n,
                        world=[float(x) for x in np.eye(4).flatten()])
         for n in ("rail-1", "cart-1")]
X = np.array([1.0, 0.0, 0.0])

# the issue's numbers, in metres, along +x
A0, A1 = -0.550, 1.705008      # slot faces on the rail
B0, B1 = -0.550, -0.512        # tab faces on the cart


def _width_feature(constraint=SW_MATE_WIDTH_FREE, normal=(1.0, 0.0, 0.0)):
    """Width selections (rail slot faces) first, then tab selections (cart)."""
    n = np.asarray(normal, float)
    ents = [_Entity("rail-1", (A0, 0.2, 0.1), -n),
            _Entity("rail-1", (A1, 0.2, 0.1), n),
            _Entity("cart-1", (B0, 0.3, 0.1), -n),
            _Entity("cart-1", (B1, 0.3, 0.1), n)]
    return _Feature("MateWidth", _Mate(SW_MATE_WIDTH, ents),
                    _WidthData(constraint))


def _distance_feature(cart_first=True):
    """The 0..100 m position helper: cart face 512 mm from a rail face."""
    cart = _Entity("cart-1", (B1, 0.3, 0.1), (1.0, 0.0, 0.0))
    rail = _Entity("rail-1", (B1 - 0.512, 0.2, 0.1), (1.0, 0.0, 0.0))
    ents = [cart, rail] if cart_first else [rail, cart]
    return _Feature("MateDistanceDim", _Mate(SW_MATE_DISTANCE, ents),
                    _DistanceData(0.0, 100.0, 0.512))


def _travel_of(spec, moving, direction):
    """``(lower, upper)`` of ``moving`` relative to the other side, measured
    along ``direction`` -- independent of which side the spec calls ``a``
    and of the sign of its axis."""
    axis = np.asarray(spec["axis_dir"], float)
    s = 1.0 if float(axis @ direction) > 0 else -1.0
    if spec["a"] != moving:
        s = -s
    lo, hi = sorted((s * spec["lower"], s * spec["upper"]))
    return lo, hi


def _pair_specs(specs):
    return [s for s in specs if {s["a"], s["b"]} == {"rail-1", "cart-1"}]


def test_free_width_mate_gives_prismatic_travel():
    specs = _pair_specs(model.extract_limit_joints(
        _Doc([_width_feature()]), COMPS))
    assert len(specs) == 1
    spec = specs[0]
    assert spec["type"] == "prismatic"
    assert abs(abs(float(np.asarray(spec["axis_dir"]) @ X)) - 1.0) < 1e-9
    lo, hi = _travel_of(spec, "cart-1", X)
    assert lo == pytest.approx(A0 - B0, abs=1e-9)       # 0
    assert hi == pytest.approx(A1 - B1, abs=1e-9)       # 2.217008


def test_width_mate_reads_the_same_when_its_normal_is_reversed():
    specs = _pair_specs(model.extract_limit_joints(
        _Doc([_width_feature(normal=(-1.0, 0.0, 0.0))]), COMPS))
    assert len(specs) == 1
    lo, hi = _travel_of(specs[0], "cart-1", X)
    assert lo == pytest.approx(0.0, abs=1e-9)
    assert hi == pytest.approx(2.217008, abs=1e-9)


@pytest.mark.parametrize("cart_first", [True, False])
def test_limit_distance_and_width_on_one_pair_intersect(cart_first):
    """The issue's cart: a 0..100 m limit distance helper plus the free width
    stop.  Extract must give one joint with [0, 2.217008] m, not
    [-100.512, 99.488] m."""
    specs = _pair_specs(model.extract_limit_joints(
        _Doc([_distance_feature(cart_first), _width_feature()]), COMPS))
    assert len(specs) == 1
    lo, hi = _travel_of(specs[0], "cart-1", X)
    assert lo == pytest.approx(0.0, abs=1e-9)
    assert hi == pytest.approx(2.217008, abs=1e-9)


def test_width_listed_before_the_limit_distance_still_intersects():
    specs = _pair_specs(model.extract_limit_joints(
        _Doc([_width_feature(), _distance_feature()]), COMPS))
    assert len(specs) == 1
    lo, hi = _travel_of(specs[0], "cart-1", X)
    assert lo == pytest.approx(0.0, abs=1e-9)
    assert hi == pytest.approx(2.217008, abs=1e-9)


def test_plain_limit_distance_keeps_its_zero_minimum_reading():
    specs = _pair_specs(model.extract_limit_joints(
        _Doc([_distance_feature()]), COMPS))
    assert len(specs) == 1
    lo, hi = _travel_of(specs[0], "cart-1", X)
    assert lo == pytest.approx(-100.512, abs=1e-9)
    assert hi == pytest.approx(99.488, abs=1e-9)


def test_centered_width_mate_is_not_a_joint():
    """A centred width mate fixes the tab in the slot: no travel."""
    specs = _pair_specs(model.extract_limit_joints(
        _Doc([_width_feature(SW_MATE_WIDTH_CENTERED)]), COMPS))
    assert specs == []
