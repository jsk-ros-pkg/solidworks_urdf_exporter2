"""Extraction asks SolidWorks for one thing once.

Fakes that count the COM calls: the mate features of a document are walked
once however many readers use them, a wrapped object is not wrapped again,
the assembly is asked once whether anything is lightweight, and a component
kept inside its parent has an identity that does not depend on the
SolidWorks process.
"""
import collections
import itertools

import pytest

from sw2robot.exporter import pack, swcom
from sw2robot.exporter.modelparts import com_parts
from sw2robot.exporter.state import ComponentState

CALLS = collections.Counter()

CONCENTRIC, DISTANCE = 1, 5


def _counted(name, value):
    CALLS[name] += 1
    return value


class _Comp:
    def __init__(self, name):
        self._name = name

    @property
    def Name2(self):
        return _counted("Name2", self._name)


class _Entity:
    def __init__(self, comp, point, normal):
        self._comp = comp
        self._params = [*point, *normal]

    @property
    def ReferenceComponent(self):
        return _counted("ReferenceComponent", self._comp)

    @property
    def ReferenceType(self):
        return 4

    @property
    def EntityParams(self):
        return _counted("EntityParams", self._params)


class _Mate:
    def __init__(self, mtype, entities):
        self._type = mtype
        self._ents = entities

    @property
    def Type(self):
        return _counted("Type", self._type)

    def GetMateEntityCount(self):
        return _counted("GetMateEntityCount", len(self._ents))

    def MateEntity(self, i):
        return _counted("MateEntity", self._ents[i])


class _Data:
    LockRotation = 1
    MinimumDistance = 0.0
    MaximumDistance = 0.05
    Distance = 0.01


class _Feature:
    def __init__(self, type_name, name="", mate=None):
        self._type = type_name
        self._name = name
        self._mate = mate
        self.next_feature = self.next_sub = self.first_sub = None

    def GetTypeName2(self):
        return _counted("GetTypeName2", self._type)

    @property
    def Name(self):
        return _counted("Name", self._name)

    def GetSpecificFeature2(self):
        return _counted("GetSpecificFeature2", self._mate)

    def GetDefinition(self):
        return _Data()

    def GetFirstSubFeature(self):
        return _counted("GetFirstSubFeature", self.first_sub)

    def GetNextSubFeature(self):
        return _counted("GetNextSubFeature", self.next_sub)

    def GetNextFeature(self):
        return _counted("GetNextFeature", self.next_feature)


class _Config:
    Name = "Default"


class _Doc:
    """An assembly ``base`` + ``arm`` + ``plate``: a concentric mate in a
    'dof' folder and a limit distance mate."""

    def __init__(self, path="C:\\robot\\top.SLDASM"):
        base, arm, plate = _Comp("base-1"), _Comp("arm-1"), _Comp("plate-1")
        concentric = _Feature("MateConcentric", "Concentric1", _Mate(
            CONCENTRIC, [_Entity(base, (0, 0, 0), (0, 0, 1)),
                         _Entity(arm, (0, 0, 0), (0, 0, 1))]))
        limit = _Feature("MateDistanceDim", "Distance1", _Mate(
            DISTANCE, [_Entity(arm, (0, 0, 0.01), (0, 0, 1)),
                       _Entity(plate, (0, 0, 0), (0, 0, 1))]))
        subs = [_Feature("FtrFolder", "dof"), concentric,
                _Feature("FtrFolder", "dof EndTag___"), limit]
        for a, b in itertools.pairwise(subs):
            a.next_sub = b
        self._group = _Feature("MateGroup", "Mates")
        self._group.first_sub = subs[0]
        self._path = path
        self.closed = False

    def FirstFeature(self):
        return _counted("FirstFeature", self._group)

    def GetPathName(self):
        return self._path

    def GetActiveConfiguration(self):
        return _Config()

    def GetTitle(self):
        return "top.SLDASM"


COMPS = [ComponentState(name=n, link_name=n.split("-")[0],
                        world=[1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0])
         for n in ("base-1", "arm-1", "plate-1")]
NAMES = {c.name for c in COMPS}


@pytest.fixture(autouse=True)
def _fakes(monkeypatch):
    CALLS.clear()
    monkeypatch.setattr(com_parts, "as_iface", lambda obj, _name: obj)
    monkeypatch.setattr(swcom, "as_iface", lambda obj, _name: obj)


def _read_all(doc, readers):
    for _ in range(readers):
        com_parts._concentric_lock_rotations(doc)
        com_parts.read_dof_edges(doc, NAMES)
        com_parts.extract_limit_joints(doc, COMPS)


def test_mate_features_are_walked_once_per_extraction():
    with swcom.extraction_scope():
        doc = _Doc()
        _read_all(doc, 1)
        once = dict(CALLS)
        _read_all(doc, 3)
    assert CALLS == once
    for call in ("FirstFeature", "GetFirstSubFeature", "GetSpecificFeature2",
                 "MateEntity", "EntityParams", "Name"):
        assert once[call] <= {"FirstFeature": 1, "GetFirstSubFeature": 1,
                              "GetSpecificFeature2": 4, "MateEntity": 4,
                              "EntityParams": 4, "Name": 4}[call], call


def test_readers_still_read_the_same():
    with swcom.extraction_scope():
        doc = _Doc()
        locks = com_parts._concentric_lock_rotations(doc)
        found, edges = com_parts.read_dof_edges(doc, NAMES)
        limits = com_parts.extract_limit_joints(doc, COMPS)
    assert list(locks.values()) == [True]
    assert found and edges == {frozenset({"base-1", "arm-1"}): {"CONCENTRIC"}}
    assert [(s["a"], s["b"], s["type"]) for s in limits] == [
        ("arm-1", "plate-1", "prismatic")]


def test_outside_an_extraction_nothing_is_kept():
    doc = _Doc()
    _read_all(doc, 1)
    once = CALLS["FirstFeature"]
    _read_all(doc, 1)
    assert CALLS["FirstFeature"] == 2 * once


def test_closing_a_document_drops_what_was_kept_of_it():
    sw = swcom.SolidWorks.__new__(swcom.SolidWorks)

    class _App:
        def CloseDoc(self, title):
            CALLS["CloseDoc"] += 1

    sw.app = _App()
    with swcom.extraction_scope():
        doc = _Doc()
        com_parts.mate_features(doc)
        sw.close_doc(doc)
        assert swcom._SCOPE.cache == {}
        com_parts.mate_features(doc)
    assert CALLS["FirstFeature"] == 2


def test_wrapped_object_is_not_wrapped_again(monkeypatch):
    monkeypatch.undo()                     # the real as_iface
    made = []

    class IFeature:
        def __init__(self, raw):
            made.append(raw)
            self._oleobj_ = raw

    class _Typelib:
        pass

    _Typelib.IFeature = IFeature
    monkeypatch.setattr(swcom, "ensure_typelibs", lambda: _Typelib)
    wrapped = swcom.as_iface(object(), "IFeature")
    assert swcom.as_iface(wrapped, "IFeature") is wrapped
    assert len(made) == 1


class _Lightweight:
    def __init__(self, state):
        self.state = state

    def GetSuppression(self):
        return _counted("GetSuppression", self.state)

    def SetSuppression2(self, v):
        self.state = v


class _Assembly:
    def __init__(self, comps, count):
        self._comps = comps
        self._count = count

    def GetComponents(self, _top_only):
        return self._comps

    def GetLightWeightComponentCount(self):
        if self._count is None:
            raise AttributeError("not offered")
        return self._count


def test_lightweight_is_asked_of_the_assembly_first():
    comps = [_Lightweight(2) for _ in range(50)]
    assert swcom.resolve_lightweight_components(_Assembly(comps, 0)) == 0
    assert CALLS["GetSuppression"] == 0


@pytest.mark.parametrize("count", [1, None])
def test_lightweight_asked_per_component_when_some_or_unknown(count):
    comps = [_Lightweight(2), _Lightweight(1)]
    assert swcom.resolve_lightweight_components(_Assembly(comps, count)) == 1
    assert CALLS["GetSuppression"] == 2
    assert comps[1].state == 2


TEMP = "C:\\Users\\someone\\AppData\\Local\\Temp\\"


def test_virtual_component_identity_is_the_same_in_every_process():
    owner = "C:\\robot\\top.SLDASM"
    first = swcom.component_identity(
        TEMP + "swx8964\\VC~~\\plate^top.SLDPRT", owner)
    again = swcom.component_identity(
        TEMP + "swx6156\\VC~~\\plate^top.SLDPRT", owner)
    assert first == again == "C:\\robot\\top.SLDASM\\VC~~\\plate^top.SLDPRT"
    # opened by its identity, the file of this session is opened
    assert swcom.session_path(again) == TEMP + "swx6156\\VC~~\\plate^top.SLDPRT"
    # still known as kept inside its parent, new and old form alike
    assert pack.is_embedded(first)
    assert pack.is_embedded(TEMP + "swx8964\\IC~~\\plate.SLDPRT")
    assert swcom.component_identity("C:\\robot\\arm.SLDPRT", owner) == \
        "C:\\robot\\arm.SLDPRT"


def test_two_virtual_components_of_one_name_in_two_parents_stay_two():
    path = TEMP + "swx8964\\IC~~\\plate.SLDPRT"
    a = swcom.component_identity(path, "C:\\robot\\base.SLDASM")
    b = swcom.component_identity(
        path, "C:\\robot\\top.SLDASM\\VC~~\\arm^top.SLDASM")
    assert a != b
    assert pack.is_embedded(b)


class _Transform:
    ArrayData = (1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)


class _Placed:
    def __init__(self, name, path):
        self.Name2 = name
        self.GetPathName = path
        self.Transform2 = _Transform()
        self.ReferencedConfiguration = None

    def GetSuppression(self):
        return 2

    def IsFixed(self):
        return False

    def GetRemainingDOFs(self):
        return (0,)

    def GetModelDoc2(self):
        return None


def test_graph_records_the_identity_of_a_virtual_component():
    class _Top:
        def GetComponents(self, _top_only):
            return [_Placed("plate^top-1",
                            TEMP + "swx4321\\VC~~\\plate^top.SLDPRT")]

        def GetPathName(self):
            return TEMP + "copy\\top.SLDASM"     # the copy that was opened

    comps = com_parts.extract_components(
        _Top(), owner_path="C:\\robot\\top.SLDASM")
    assert [c.part_path for c in comps] == [
        "C:\\robot\\top.SLDASM\\VC~~\\plate^top.SLDPRT"]
