"""The extraction records the CAD's mates, patterns and freedoms as SolidWorks
holds them (modelparts.cad_record), and only adds: a graph without the
record loads and saves as before, and builds the same files.

Fake COM objects stand in for SolidWorks: an assembly ``base`` + ``arm`` +
``plate`` with one mate of each kind the record must keep.  The early-bound
wrappers of the definitions are made from ``fixtures/sw_interfaces_2024.json``,
the members the SolidWorks 2024 type library gives each interface, so a fake
cannot have a member the real interface has not.
"""
import copy
import filecmp
import itertools
import json
import logging
import os
import pathlib
import types

import pytest
from mate_graphs import build, generate

from sw2robot.exporter import read_failures, swcom
from sw2robot.exporter.modelparts import cad_record, com_parts
from sw2robot.exporter.modelparts.records import Component
from sw2robot.exporter.state import (
    ComponentPatternRecord,
    GraphState,
    MateRecord,
    SubGraph,
)

IFACES = json.loads(
    (pathlib.Path(__file__).parent / "fixtures" / "sw_interfaces_2024.json")
    .read_text(encoding="utf-8"))["interfaces"]

COINCIDENT, CONCENTRIC, DISTANCE, GEAR, WIDTH = 0, 1, 5, 10, 11
RACKPINION, SCREW, LINEARCOUPLER, PATH = 13, 17, 18, 15
CYLINDER, CONE, POINT = 2, 4, 5         # swMateEntityType_e


class _ComError(Exception):
    """What a failed call into the fake SolidWorks raises."""


def _members(iface):
    return set(IFACES[iface]["properties"]) | set(IFACES[iface]["methods"])


class _Raw:
    """The PyIDispatch of a fake COM object, whose ``QueryInterface`` answers
    as pywin32's does: with one argument, TypeError for an interface the
    object HAS (pythoncom has no wrapper registered for a SolidWorks IID),
    E_NOINTERFACE for one it has not; with ``IID_IDispatch`` the object."""

    def __init__(self, target, kinds):
        self.target, self.kinds = target, frozenset(kinds)

    def QueryInterface(self, iid, wanted=None):
        if iid not in self.kinds:
            raise _ComError(swcom.E_NOINTERFACE, "No such interface supported")
        if wanted is None:
            raise TypeError("There is no interface object registered that "
                            "supports this IID")
        assert wanted == swcom.IID_IDISPATCH
        return self


class _Com:
    """A fake COM object that has the interfaces ``KINDS``."""

    KINDS = ()

    def __init__(self):
        self._oleobj_ = _Raw(self, self.KINDS)


class _Thing(_Com):
    """A COM object of interface ``kind`` (None: one nothing here knows)."""

    def __init__(self, kind=None):
        self.KINDS = (kind,) if kind else ()
        super().__init__()


class _Comp(_Com):
    """A component (IComponent2)."""

    KINDS = ("IComponent2",)

    def __init__(self, name, pattern=False, mirrored=False, dofs=(2,),
                 root=False):
        super().__init__()
        self.Name2 = name
        self._root = root
        self._pattern, self._mirrored, self._dofs = pattern, mirrored, dofs

    def IsRoot(self):
        return self._root

    def IsPatternInstance(self):
        if isinstance(self._pattern, Exception):
            raise self._pattern
        return self._pattern

    def IsMirrored(self):
        return self._mirrored

    def GetRemainingDOFs(self):
        return self._dofs


class _Data(_Com):
    """What ``GetDefinition`` hands back for ``iface``: the values of the
    members given (an exception raises), None for the others; those of
    ``selected`` instead only while the selections are accessed."""

    def __init__(self, iface, selected=None, release=None, **values):
        self.KINDS = (iface,)
        super().__init__()
        invented = (set(values) | set(selected or {})) - _members(iface)
        assert not invented, f"{iface} has no {sorted(invented)}"
        self.iface, self.values = iface, values
        self.selected, self.release_error = selected or {}, release
        self.accessed = self.accesses = self.releases = 0

    def access(self, _doc, _component):
        self.accessed, self.accesses = True, self.accesses + 1
        return True

    def release(self):
        self.accessed, self.releases = False, self.releases + 1
        if self.release_error is not None:
            raise self.release_error

    def answer(self, member):
        value = self.values.get(member)
        if self.accessed and member in self.selected:
            value = self.selected[member]
        if isinstance(value, Exception):
            raise value
        return value


def _wrapper(iface):
    """The early-bound class makepy makes for ``iface``: its readable
    properties in ``_prop_map_get_``, its methods as methods, nothing
    else."""
    entry = IFACES[iface]

    def __init__(self, raw):
        assert raw.target.iface == iface
        self._oleobj_ = raw

    def __getattr__(self, name):
        if name in type(self)._prop_map_get_:
            return self._oleobj_.target.answer(name)
        raise AttributeError(name)

    ns = {"__init__": __init__, "__getattr__": __getattr__, "CLSID": iface,
          "_prop_map_get_": dict.fromkeys(entry["properties"], ()),
          "AccessSelections":
              lambda self, doc, comp: self._oleobj_.target.access(doc, comp),
          "ReleaseSelectionAccess":
              lambda self: self._oleobj_.target.release()}
    for method in entry["methods"]:
        ns[method] = (lambda m: lambda self: self._oleobj_.target.answer(m))(
            method)
    return type(iface, (), ns)


def _proxy(iface):
    """The early-bound class of ``iface`` for the plain fakes: it reads
    through to the object."""
    def __init__(self, raw):
        self._oleobj_ = raw

    def __getattr__(self, name):
        return getattr(self._oleobj_.target, name)

    return type(iface, (), {"__init__": __init__, "__getattr__": __getattr__,
                            "CLSID": iface})


#: IFeature, IMate2 and IMateEntity2 are the plain fakes below
WRAPPED = [i for i in IFACES
           if i not in ("IMate2", "IMateEntity2", "IMateFeatureData")]


def _typelib(*without, **replace):
    """A loader of the fake type library, without the interfaces
    ``without``, ``replace`` in place of others."""
    lib = {i: _wrapper(i) for i in WRAPPED if i not in without}
    lib.update(replace)
    plain = {i: _proxy(i) for i in cad_record.OBJECT_KINDS}
    module = types.SimpleNamespace(**(plain | lib))
    return lambda: module


class _Entity:
    def __init__(self, comp, params, rtype=CYLINDER, rtype2=None):
        self.ReferenceComponent = comp
        self.ReferenceType = rtype
        self.ReferenceType2 = rtype2
        self.EntityParams = tuple(params)


class _Mate:
    def __init__(self, mtype, entities, alignment=0, flipped=False):
        self.Type = mtype
        self.Alignment = alignment
        self.Flipped = flipped
        self.CanBeFlipped = True
        self.MaximumVariation = 0.0
        self.MinimumVariation = 0.0
        self._ents = entities

    def GetMateEntityCount(self):
        return len(self._ents)

    def MateEntity(self, i):
        return self._ents[i]


class _Feature(_Com):
    KINDS = ("IFeature",)

    def __init__(self, type_name, name="", mate=None, data=None,
                 suppressed=False, error=(0, False), subs=()):
        super().__init__()
        self._type, self.Name, self._mate = type_name, name, mate
        self._data, self._suppressed, self._error = data, suppressed, error
        self.next_sub = self.first_sub = None
        _link(self, subs)

    def GetTypeName2(self):
        return self._type

    def GetSpecificFeature2(self):
        return self._mate

    def GetDefinition(self):
        if isinstance(self._data, Exception):
            raise self._data
        return self._data

    def IsSuppressed(self):
        return self._suppressed

    def GetErrorCode2(self):
        return self._error

    def GetFirstSubFeature(self):
        return self.first_sub

    def GetNextSubFeature(self):
        return self.next_sub

    def GetNextFeature(self):
        return None


def _link(parent, subs):
    """Make ``subs`` the sub-features of ``parent``, in order."""
    subs = list(subs)
    for a, b in itertools.pairwise(subs):
        a.next_sub = b
    parent.first_sub = subs[0] if subs else None


BASE, ARM, PLATE = _Comp("base-1"), _Comp("arm-1"), _Comp("plate-1")
AXIS = (0, 0, 0, 0, 0, 1, 0.005, 0.0)


def _two(mtype, a=BASE, b=ARM, **kw):
    return _Mate(mtype, [_Entity(a, AXIS), _Entity(b, AXIS)], **kw)


def _mates():
    return [
        _Feature("FtrFolder", "drive"),
        _Feature("MateGear", "Gear1", _two(GEAR),
                 _Data("IGearMateFeatureData", GearRatioNumerator=0.02,
                       GearRatioDenominator=0.04, Reverse=True,
                       EntitiesToMate=(_Thing(), _Thing()))),
        _Feature("FtrFolder", "drive EndTag___"),
        _Feature("MateDistanceDim", "LimitDistance1", _Mate(DISTANCE, [
            _Entity(ARM, (0, 0, 0.01, 0, 0, 1, 0, 0), 1, 2),
            _Entity(PLATE, (0, 0, 0, 0, 0, 1, 0, 0), 1, 2)]),
            _Data("IDistanceMateFeatureData", Distance=0.01,
                  MinimumDistance=0.0, MaximumDistance=0.05,
                  IsAdvancedMate=True, FlipDimension=False,
                  MateAlignment=1)),
        _Feature("MateConcentric", "Cone1", _Mate(CONCENTRIC, [
            _Entity(ARM, (0, 0, 0, 0, 0, 1, 0.004, 0.002), CONE),
            _Entity(PLATE, (0, 0, 0, 0, 0, 1, 0.004, 0.002), CONE)],
            alignment=1, flipped=True),
            _Data("IConcentricMateFeatureData", LockRotation=False,
                  MateAlignment=1, PickPoints=(0.0, 0.0, 0.0))),
        _Feature("MateCoincident", "Off1", _two(COINCIDENT, BASE, PLATE),
                 _Data("ICoincidentMateFeatureData"), suppressed=True),
        _Feature("MateCoincident", "Broken1", _two(COINCIDENT, BASE, PLATE),
                 _Data("ICoincidentMateFeatureData"), error=(46, True)),
        # to the assembly's own origin: no reference component
        _Feature("MateCoincident", "Origin1", _Mate(COINCIDENT, [
            _Entity(None, (0, 0, 0, 0, 0, 0, 0, 0), POINT),
            _Entity(BASE, (0, 0, 0, 0, 0, 0, 0, 0), POINT)]),
            _Data("ICoincidentMateFeatureData")),
        # an owner that is not a component of this level, kept as named
        _Feature("MateCoincident", "Deep1",
                 _two(COINCIDENT, _Comp("arm-1/pin-2"), BASE),
                 _Data("ICoincidentMateFeatureData")),
        _Feature("MateDistanceDim", "BadDefinition1",
                 _two(DISTANCE, BASE, PLATE),
                 _ComError("definition unavailable")),
        _Feature("MateCoincident", "Unreadable1", None),
    ]


class _Doc:
    def __init__(self, features=None, top_features=()):
        subs = features if features is not None else _mates()
        group = _Feature("MateGroup", "Mates", subs=subs)
        self._top = [group, *top_features]

    def FirstFeature(self):
        return self._top[0]

    def GetPathName(self):
        return "C:\\robot\\top.SLDASM"


@pytest.fixture(autouse=True)
def _fakes(monkeypatch):
    monkeypatch.setattr(swcom, "ensure_typelibs", _typelib())
    monkeypatch.setattr(cad_record, "COM_ERRORS", (_ComError,))
    monkeypatch.setattr(swcom, "COM_ERRORS", (_ComError,))
    monkeypatch.setattr(com_parts, "_document_features",
                        lambda doc: list(doc._top))


def _read(doc):
    with read_failures.collecting() as failed, cad_record.recording():
        cad_record.read_assembly(None, doc)
        graph = GraphState(robot_name="r", source_assembly="top.SLDASM")
        cad_record.apply(graph)
    return graph, failed


def _by_name(graph):
    return {m.name: m for m in graph.mates}


def _none_but(iface, **values):
    """Every readable property of ``iface`` None but ``values``."""
    return dict.fromkeys(IFACES[iface]["properties"]) | values


# --- the fakes are the real interfaces -----------------------------------

def test_every_interface_of_the_tables_is_in_the_data_file():
    named = {*cad_record.MATE_INTERFACES.values(),
             *cad_record.PATTERN_INTERFACES.values()}
    assert named - set(IFACES) == set()


def test_the_plain_fakes_have_only_real_members():
    def public(obj):
        return {n for n in vars(obj) | vars(type(obj))
                if not n.startswith("_")}
    # MateEntity(i) is a method; the data file lists the Get... methods only
    assert public(_two(GEAR)) - {"MateEntity"} <= _members("IMate2")
    assert public(_Entity(BASE, AXIS)) <= _members("IMateEntity2")


def test_every_mate_type_with_a_definition_interface_is_in_the_table():
    # the interfaces of mate definitions the type library has
    mates = {i for i in IFACES if i.endswith("MateFeatureData")
             and i != "IMateFeatureData"}
    assert set(cad_record.MATE_INTERFACES.values()) == mates


# --- mates ---------------------------------------------------------------

def test_one_record_per_mate_feature_with_its_definition():
    graph, _failed = _read(_Doc())
    mates = _by_name(graph)
    assert list(mates) == ["Gear1", "LimitDistance1", "Cone1", "Off1",
                           "Broken1", "Origin1", "Deep1", "BadDefinition1",
                           "Unreadable1"]
    gear = mates["Gear1"]
    assert (gear.mate_type, gear.mate_type_name) == (GEAR, "GEAR")
    assert gear.folders == ["drive"]
    assert gear.definition_interface == "IGearMateFeatureData"
    assert gear.definition == {"GearRatioNumerator": 0.02,
                               "GearRatioDenominator": 0.04, "Reverse": True}
    assert gear.definition_left_out == ["EntitiesToMate"]
    assert (gear.can_be_flipped, gear.maximum_variation,
            gear.minimum_variation) == (True, 0.0, 0.0)
    limit = mates["LimitDistance1"]
    assert limit.definition == _none_but(
        "IDistanceMateFeatureData", Distance=0.01, MinimumDistance=0.0,
        MaximumDistance=0.05, IsAdvancedMate=True, FlipDimension=False,
        MateAlignment=1)
    assert limit.folders == []
    assert [e.reference_type2 for e in limit.entities] == [2, 2]
    # a type whose interface has no plain member records an empty one
    assert mates["Off1"].definition == {"EntitiesToMate": None,
                                        "MateAlignment": None,
                                        "PickPoints": None}


def test_entities_keep_every_param_and_the_owner_as_named():
    mates = _by_name(_read(_Doc())[0])
    cone = mates["Cone1"]
    assert cone.entities[0].params == [0, 0, 0, 0, 0, 1, 0.004, 0.002]
    assert cone.entities[0].reference_type == CONE
    assert (cone.alignment, cone.flipped) == (1, True)
    assert cone.definition == {"EntitiesToMate": None, "LockRotation": False,
                               "MateAlignment": 1,
                               "PickPoints": [0.0, 0.0, 0.0]}
    assert [e.owner for e in mates["Origin1"].entities] == [None, "base-1"]
    assert [e.owner for e in mates["Deep1"].entities] == ["arm-1/pin-2",
                                                          "base-1"]


def test_every_member_of_the_installed_interface_is_read():
    """The members are the type library's: rack and pinion, screw, linear
    coupler and width keep each one, a component by its Name2."""
    rack = _Feature("MateRackPinion", "Rack1", _two(RACKPINION), _Data(
        "IRackPinionMateFeatureData", DiameterType=1, DiameterVal=0.02,
        Reverse=False))
    screw = _Feature("MateScrew", "Screw1", _two(SCREW), _Data(
        "IScrewMateFeatureData", RevolutionType=0, RevolutionVal=0.002,
        Reverse=True, MateAlignment=0, EntitiesToMate=(_Thing(),)))
    coupler = _Feature("MateLinearCoupler", "Coupler1", _two(LINEARCOUPLER),
                       _Data("ILinearCouplerMateFeatureData",
                             CouplerRatioNumerator=1.0,
                             CouplerRatioDenominator=2.0, Reverse=False,
                             MateEntity1=_Thing(), MateEntity2=_Thing(),
                             ReferenceComponent1=BASE,
                             ReferenceComponent2=ARM))
    width = _Feature("MateWidth", "Width1", _two(WIDTH), _Data(
        "IWidthMateFeatureData", ConstraintType=2, DistanceFromEnd=0.003,
        FlipDimension=False, PercentDistanceFromEnd=0.25,
        TabSelection=(_Thing(), _Thing()),
        WidthSelection=(_Thing(), _Thing())))
    graph, failed = _read(_Doc([rack, screw, coupler, width]))
    mates = _by_name(graph)
    assert mates["Rack1"].definition == {"DiameterType": 1,
                                         "DiameterVal": 0.02,
                                         "Reverse": False}
    assert mates["Screw1"].definition == {
        "MateAlignment": 0, "Reverse": True, "RevolutionType": 0,
        "RevolutionVal": 0.002}
    assert mates["Coupler1"].definition == {
        "CouplerRatioDenominator": 2.0, "CouplerRatioNumerator": 1.0,
        "ReferenceComponent1": "base-1", "ReferenceComponent2": "arm-1",
        "Reverse": False}
    assert mates["Coupler1"].definition_left_out == ["MateEntity1",
                                                     "MateEntity2"]
    assert mates["Width1"].definition == {
        "ConstraintType": 2, "DistanceFromEnd": 0.003,
        "FlipDimension": False, "PercentDistanceFromEnd": 0.25}
    assert mates["Width1"].definition_left_out == ["TabSelection",
                                                   "WidthSelection"]
    assert read_failures.CAD_RECORD not in failed


def test_suppression_and_error_code_are_kept():
    mates = _by_name(_read(_Doc())[0])
    assert mates["Off1"].suppressed is True
    assert mates["Gear1"].suppressed is False
    assert (mates["Broken1"].error_code,
            mates["Broken1"].error_is_warning) == (46, True)
    assert (mates["Gear1"].error_code,
            mates["Gear1"].error_is_warning) == (0, False)


def test_a_failed_read_is_not_none_and_is_reported_once():
    graph, failed = _read(_Doc())
    mates = _by_name(graph)
    bad = mates["BadDefinition1"]
    assert bad.definition is None and "definition unavailable" in bad.error
    # the rest of it is still read
    assert bad.mate_type == DISTANCE and len(bad.entities) == 2
    lost = mates["Unreadable1"]
    assert lost.error and lost.entities is None and lost.mate_type is None
    told = failed[read_failures.CAD_RECORD]
    assert sorted(name for name, _why in told) == ["BadDefinition1",
                                                   "Unreadable1"]


def test_a_member_that_raises_is_recorded_as_not_read():
    gear = _Feature("MateGear", "Gear1", _two(GEAR), _Data(
        "IGearMateFeatureData", GearRatioNumerator=1.0,
        GearRatioDenominator=_ComError("member unavailable")))
    graph, failed = _read(_Doc([gear]))
    rec = graph.mates[0]
    assert rec.definition["GearRatioNumerator"] == 1.0
    assert rec.definition["GearRatioDenominator"] is None
    assert "GearRatioDenominator" in rec.error
    assert [n for n, _ in failed[read_failures.CAD_RECORD]] == ["Gear1"]


@pytest.mark.parametrize("typelib", [
    pytest.param(_typelib("IGearMateFeatureData"),
                 id="interface not in the type library"),
    pytest.param(_typelib(IGearMateFeatureData=type(
        "IGearMateFeatureData", (), {})), id="wrapper not early-bound"),
    pytest.param(lambda: None, id="no type library"),
])
def test_an_interface_that_cannot_be_read_is_a_failure_not_none(
        monkeypatch, typelib):
    monkeypatch.setattr(swcom, "ensure_typelibs", typelib)
    gear = _Feature("MateGear", "Gear1", _two(GEAR),
                    _Data("IGearMateFeatureData", GearRatioNumerator=1.0))
    graph, failed = _read(_Doc([gear]))
    rec = graph.mates[0]
    assert rec.definition_interface == "IGearMateFeatureData"
    assert rec.definition is None
    assert "IGearMateFeatureData" in rec.error
    assert [n for n, _ in failed[read_failures.CAD_RECORD]] == ["Gear1"]


def test_a_mate_type_without_interface_is_named_once(caplog):
    paths = [_Feature("MatePath", f"Path{i}", _two(PATH)) for i in (1, 2)]
    with caplog.at_level(logging.WARNING, logger=cad_record.__name__):
        graph, failed = _read(_Doc(paths))
    assert [(m.mate_type, m.mate_type_name, m.definition_interface)
            for m in graph.mates] == [(PATH, "PATH", None)] * 2
    told = [r for r in caplog.records if r.name == cad_record.__name__]
    assert len(told) == 1 and "15" in told[0].getMessage()
    assert read_failures.CAD_RECORD not in failed


def test_a_mate_member_this_solidworks_lacks_is_no_failure():
    mate = _two(GEAR)
    del mate.CanBeFlipped               # an older SolidWorks has not it
    feature = _Feature("MateGear", "Gear1", mate,
                       _Data("IGearMateFeatureData", GearRatioNumerator=1.0))
    graph, failed = _read(_Doc([feature]))
    rec = graph.mates[0]
    assert rec.definition["GearRatioNumerator"] == 1.0
    assert rec.can_be_flipped is None and rec.error is None
    assert read_failures.CAD_RECORD not in failed


def test_mate_features_are_walked_once_for_every_reader():
    doc = _Doc()
    with swcom.extraction_scope(), cad_record.recording():
        com_parts.read_dof_edges(doc, {"base-1", "arm-1", "plate-1"})
        walked = com_parts.mate_features(doc)
        cad_record.read_assembly(None, doc)
        assert com_parts.mate_features(doc) is walked


@pytest.mark.parametrize("error", [TypeError("bad"), AttributeError("bad")])
def test_whatever_a_record_raises_costs_that_record_only(error, caplog):
    coupler = _Feature("MateLinearCoupler", "Coupler1", _two(LINEARCOUPLER),
                       _Data("ILinearCouplerMateFeatureData",
                             CouplerRatioNumerator=error))
    pattern = _Feature("LocalLPattern", "Pattern1", data=_Data(
        "ILocalLinearPatternFeatureData", GetSeedComponentCount=error))
    doc = _Doc([coupler, *_mates()[1:2]], top_features=(pattern,))
    told = []
    with read_failures.collecting() as failed, \
            cad_record.recording(tell=told.append):
        cad_record.read_assembly(None, doc)
        graph = GraphState(robot_name="r", source_assembly="top.SLDASM")
        cad_record.apply(graph)
    first, gear = graph.mates
    assert first.name == "Coupler1" and type(error).__name__ in first.error
    assert gear.name == "Gear1" and gear.error is None   # the rest goes on
    rec = graph.component_patterns[0]
    assert rec.name == "Pattern1" and type(error).__name__ in rec.error
    assert sorted(n for n, _ in failed[read_failures.CAD_RECORD]) == [
        "Coupler1", "Pattern1"]
    # a listed property that raises AttributeError is a failed read of that
    # member (the record is read on); any other raise ends the record
    ended = 2 if isinstance(error, TypeError) else 1
    assert len(told) == 1 and f"{ended} record(s)" in told[0]


def test_a_dead_solidworks_still_ends_the_extraction():
    dead = _ComError(swcom.RPC_E_DISCONNECTED, "disconnected")
    gear = _Feature("MateGear", "Gear1", _two(GEAR),
                    _Data("IGearMateFeatureData", GearRatioNumerator=dead))
    with pytest.raises(swcom.SolidWorksDied):
        _read(_Doc([gear]))


def test_is_this_an_x_asks_for_the_interface_as_idispatch():
    """pywin32's one-argument QueryInterface raises TypeError exactly when
    the object HAS the interface; query_iface asks for its IDispatch."""
    with pytest.raises(TypeError):
        ARM._oleobj_.QueryInterface("IComponent2")
    assert swcom.query_iface(ARM, "IComponent2").Name2 == "arm-1"
    assert swcom.query_iface(_Thing("IEdge"), "IComponent2") is None
    assert swcom.query_iface(None, "IComponent2") is None

    class _Broken(_Raw):
        def QueryInterface(self, iid, wanted=None):
            raise _ComError(-1, "failed")

    broken = _Thing()
    broken._oleobj_ = _Broken(broken, ())
    with pytest.raises(_ComError):          # not "no": the call failed
        swcom.query_iface(broken, "IComponent2")


# --- patterns ------------------------------------------------------------

def _reference(comp):
    """The feature that stands for ``comp`` in the tree."""
    return _Feature("Reference", comp.Name2, mate=comp)


def test_patterns_record_their_definition_seeds_and_instances():
    linear = _Feature("LocalLPattern", "LocalLPattern1", data=_Data(
        "ILocalLinearPatternFeatureData", SeedComponentArray=(
            _reference(ARM),), D1TotalInstances=3, D1Spacing=0.05,
        D1Axis=_Thing("IEdge"), GetSeedComponentCount=1,
        GetSkippedItemCount=0),
        subs=[_Feature("ReferencePattern", f"arm-{i}",
                       mate=_Comp(f"arm-{i}")) for i in (2, 3)])
    sketch = _Feature("LocalSketchPattern", "SketchPattern1", data=_Data(
        "ILocalSketchPatternFeatureData", PatternComponentArray=(PLATE,),
        Sketch=_Thing(), GetPatternComponentCount=1))
    mirror = _Feature("MirrorCompFeat", "MirrorComponent1", data=_Data(
        "IMirrorComponentFeatureData", OppositeHandComponents=(ARM,),
        ComponentsToInstanceAlignToComponentOrigin=(PLATE,),
        MirrorPlane=_Feature("RefPlane", "Right Plane"), MirrorType=0,
        MirrorTransferOptions=1),
        subs=[_Feature("ReferencePattern", "arm-4", mate=_Comp("arm-4")),
              _Feature("ReferencePattern", "plate-2",
                       mate=_Comp("plate-2"))])
    tree = (linear, sketch, mirror, _Feature("RefPlane", "Plane1"),
            _Feature("ProfileFeature", "Sketch1"), _reference(BASE),
            _Feature("FtrFolder", "parts"), _Feature("PointLight", "Light1"),
            _Feature("PointLight", "Light2"), _Feature("RefAxis", "Axis1"))
    graph, failed = _read(_Doc([], top_features=tree))
    assert read_failures.CAD_RECORD not in failed
    lin, sk, mir = graph.component_patterns
    assert (lin.name, lin.type_name, lin.seeds) == (
        "LocalLPattern1", "LocalLPattern", ["arm-1"])
    assert lin.instances == ["arm-2", "arm-3"]
    assert lin.definition_interface == "ILocalLinearPatternFeatureData"
    assert lin.definition["SeedComponentArray"] == [
        {"feature": "arm-1", "type": "Reference", "component": "arm-1"}]
    assert lin.definition["D1Axis"] == {"kind": "IEdge"}
    assert lin.definition["D1TotalInstances"] == 3
    assert lin.definition["D1Spacing"] == 0.05
    assert lin.definition["GetSeedComponentCount"] == 1
    assert lin.definition["GetSkippedItemCount"] == 0
    # a Get... method that takes arguments is not called
    assert "GetModifiedInstance" not in lin.definition
    assert lin.definition_left_out is None
    assert sk.seeds == ["plate-1"] and sk.instances == []
    assert sk.definition["GetPatternComponentCount"] == 1
    assert sk.definition_left_out == ["Sketch"]
    assert mir.definition_interface == "IMirrorComponentFeatureData"
    assert mir.seeds is None
    assert mir.instances == ["arm-4", "plate-2"]
    assert mir.definition["OppositeHandComponents"] == ["arm-1"]
    assert mir.definition["ComponentsToInstanceAlignToComponentOrigin"] == [
        "plate-1"]
    assert mir.definition["MirrorPlane"] == {"feature": "Right Plane",
                                             "type": "RefPlane"}
    assert (mir.definition["MirrorType"],
            mir.definition["MirrorTransferOptions"]) == (0, 1)
    # what is in no table and not ordinary is listed, so a wrong key shows
    assert graph.unrecorded_features == {"PointLight": 2, "RefAxis": 1}


def test_selections_are_accessed_only_when_a_member_needs_it():
    iface = "ILocalLinearPatternFeatureData"
    # every member has a value: nothing needs the selections
    plain = _Data(iface, **dict.fromkeys(IFACES[iface]["properties"], 0)
                  | dict.fromkeys(IFACES[iface]["methods"], 0)
                  | {"SeedComponentArray": (ARM,), "D1Axis": _Thing("IEdge")})
    needs = _Data("ILocalLinearPatternFeatureData",
                  selected={"SeedComponentArray": (ARM,)})
    doc = _Doc([], top_features=(
        _Feature("LocalLPattern", "Plain1", data=plain),
        _Feature("LocalLPattern", "Needs1", data=needs)))
    graph, failed = _read(doc)
    assert (plain.accesses, plain.releases) == (0, 0)
    assert (needs.accesses, needs.releases) == (1, 1)
    assert [p.seeds for p in graph.component_patterns] == [["arm-1"],
                                                           ["arm-1"]]
    assert read_failures.CAD_RECORD not in failed


@pytest.mark.parametrize("error", [TypeError("bad member"),
                                   _ComError(-1, "release failed")])
def test_selections_are_released_whatever_is_raised(error):
    data = _Data("ILocalLinearPatternFeatureData",
                 selected={"D1Spacing": error} if isinstance(
                     error, TypeError) else {},
                 release=None if isinstance(error, TypeError) else error)
    graph, failed = _read(_Doc([], top_features=(
        _Feature("LocalLPattern", "Pattern1", data=data),)))
    assert (data.accesses, data.releases) == (1, 1) and not data.accessed
    rec = graph.component_patterns[0]
    assert rec.error and [n for n, _ in failed[read_failures.CAD_RECORD]] \
        == ["Pattern1"]
    if isinstance(error, _ComError):
        assert "ReleaseSelectionAccess" in rec.error


def test_a_pattern_whose_interface_is_missing_is_a_failure(monkeypatch):
    monkeypatch.setattr(swcom, "ensure_typelibs",
                        _typelib("ILocalCurvePatternFeatureData"))
    curve = _Feature("LocalCurvePattern", "CurvePattern1", data=_Data(
        "ILocalCurvePatternFeatureData", PatternComponentArray=(ARM,)))
    graph, failed = _read(_Doc([], top_features=(curve,)))
    rec = graph.component_patterns[0]
    assert rec.seeds is None and rec.definition is None
    assert "ILocalCurvePatternFeatureData" in rec.error
    assert [n for n, _ in failed[read_failures.CAD_RECORD]] == [
        "CurvePattern1"]


# --- components ----------------------------------------------------------

def test_component_flags_and_the_whole_dof_answer():
    comp = Component(name="arm-1", link_name="arm", part_path=None,
                     is_subassembly=False, world=None, fixed=False, dof=2)
    ct = _Comp("arm-1", pattern=True, dofs=(2, (0.0, 0.0, 1.0), None))
    with read_failures.collecting() as failed, cad_record.recording():
        cad_record.read_component(comp, ct, ct.GetRemainingDOFs())
        lost = Component(name="base-1", link_name="base", part_path=None,
                         is_subassembly=False, world=None, fixed=True,
                         dof=None)
        cad_record.read_component(lost, BASE, None, RuntimeError("gone"))
    assert comp.cad == {"is_pattern_instance": True, "is_mirrored": False,
                        "remaining_dofs": [2, [0.0, 0.0, 1.0], None]}
    assert "remaining_dofs" not in lost.cad
    assert [n for n, _ in failed[read_failures.CAD_RECORD]] == ["base-1"]


def test_a_component_whose_record_raises_is_reported_and_left_without():
    comp = Component(name="arm-1", link_name="arm", part_path=None,
                     is_subassembly=False, world=None, fixed=False, dof=2)
    told = []
    with read_failures.collecting() as failed, \
            cad_record.recording(tell=told.append):
        cad_record.read_component(
            comp, _Comp("arm-1", pattern=TypeError("bad")), (2,))
    assert comp.cad is None
    assert [n for n, _ in failed[read_failures.CAD_RECORD]] == ["arm-1"]
    assert len(told) == 1


def test_outside_an_extraction_nothing_is_read():
    comp = Component(name="arm-1", link_name="arm", part_path=None,
                     is_subassembly=False, world=None, fixed=False, dof=2)
    cad_record.read_component(comp, object(), None)
    cad_record.read_assembly(None, object())
    assert comp.cad is None


# --- graph.json ----------------------------------------------------------

def _recorded(graph):
    graph = copy.deepcopy(graph)
    mates = _read(_Doc())[0].mates
    graph.mates = mates
    graph.component_patterns = [ComponentPatternRecord(
        name="LocalLPattern1", type_name="LocalLPattern", seeds=["arm-1"],
        definition_interface="ILocalLinearPatternFeatureData",
        definition={"D1TotalInstances": 3}, definition_left_out=["D1Axis"])]
    graph.components[0].is_pattern_instance = False
    graph.components[0].remaining_dofs = [2, None]
    graph.subassemblies["sub.SLDASM"] = SubGraph(mates=mates[:2])
    return graph


def test_the_record_round_trips_through_graph_json(tmp_path):
    graph = _recorded(generate(3).graph)
    path = tmp_path / "graph.json"
    graph.save(path)
    again = GraphState.load(path)
    assert again == graph
    assert isinstance(again.mates[0], MateRecord)
    assert again.mates[0].entities[0].params == list(AXIS)
    assert again.mates[0].definition_left_out == ["EntitiesToMate"]


def test_a_graph_without_the_record_saves_as_it_was(tmp_path):
    graph = generate(3).graph
    graph.subassemblies["sub.SLDASM"] = SubGraph()
    first = tmp_path / "first.json"
    graph.save(first)
    again = tmp_path / "again.json"
    GraphState.load(first).save(again)
    assert first.read_bytes() == again.read_bytes()
    data = json.loads(first.read_text(encoding="utf-8"))
    for key in ("mates", "component_patterns"):
        assert key not in data and key not in data["subassemblies"][
            "sub.SLDASM"]
    for key in ("is_pattern_instance", "is_mirrored", "remaining_dofs"):
        assert key not in data["components"][0]


@pytest.mark.generated
def test_the_record_changes_no_built_file(tmp_path):
    gen = generate(5)
    plain, recorded = tmp_path / "plain", tmp_path / "recorded"
    build(gen, str(plain))
    gen.graph = _recorded(gen.graph)
    del gen.graph.subassemblies["sub.SLDASM"]
    build(gen, str(recorded))
    files = sorted(os.path.relpath(os.path.join(r, f), plain)
                   for r, _, fs in os.walk(plain) for f in fs)
    assert files == sorted(os.path.relpath(os.path.join(r, f), recorded)
                           for r, _, fs in os.walk(recorded) for f in fs)
    # a link table records the graph.json its build read ("inputs"):
    # compared without it, it is the same too
    differ = [f for f in files if f != "graph.json"
              and not f.endswith(".links.json")
              and not filecmp.cmp(plain / f, recorded / f, shallow=False)]
    assert differ == []
    tables = [f for f in files if f.endswith(".links.json")]
    assert tables
    for f in tables:
        a, b = (json.loads((d / f).read_text(encoding="utf-8"))
                for d in (plain, recorded))
        assert a.pop("inputs")["graph"] != b.pop("inputs")["graph"]
        assert a == b
