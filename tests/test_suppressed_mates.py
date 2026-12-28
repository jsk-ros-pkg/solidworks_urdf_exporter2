"""A mate suppressed in SolidWorks takes part in nothing the build uses.

``IComponent2.GetMates`` returns suppressed mates too, as ``IMate2`` objects
that do not know they are suppressed; the mate FEATURE does
(``IFeature.IsSuppressed``).  :class:`com_parts.MateSuppression` decides it
once per document and configuration, and every reader asks it: the edges,
ground and origin mates of :func:`build_mate_graph`, the limit joints, the
concentric lock option and the dof folder.

Driven with fake COM objects: components whose ``GetMates`` return the same
``IMate2`` objects their features' ``GetSpecificFeature2`` give, so a mate
is matched to its feature by its key as in SolidWorks.  ``as_iface`` is
patched to identity.
"""
from types import SimpleNamespace

import pytest

from sw2robot.exporter import read_failures, swcom
from sw2robot.exporter.model import (
    build_mate_graph,
    classify_edge_geo,
    extract_limit_joints,
    read_dof_edges,
)
from sw2robot.exporter.modelparts import cad_record, com_parts

PLANE, CYL, LINE = 3, 4, 1
COINCIDENT, CONCENTRIC, ANGLE, LOCK = 0, 1, 6, 16
O, X, Y, Z = [0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0], [0.0, 0, 1]


@pytest.fixture(autouse=True)
def _identity_as_iface(monkeypatch):
    monkeypatch.setattr(com_parts, "as_iface", lambda obj, *_a, **_k: obj)


def _comp(name):
    return SimpleNamespace(Name2=name, IsRoot=lambda: False, GetMates=list)


def _entity(comp, etype, point, direction):
    return SimpleNamespace(ReferenceComponent=comp, ReferenceType=etype,
                           EntityParams=[*point, *direction, 0.01])


def _mate(mtype, *entities):
    return SimpleNamespace(Type=mtype, GetMateEntityCount=lambda: len(entities),
                           MateEntity=list(entities).__getitem__)


class _Feature:
    """A mate feature; ``suppressed`` is a bool, a function of nothing (the
    configuration shown decides it), or an exception IsSuppressed raises."""

    def __init__(self, type_name, mate=None, suppressed=False, name=None,
                 data=None):
        self.type_name, self.mate, self.data = type_name, mate, data
        self.state = suppressed
        self.Name = name or type_name
        self.next = None
        self.subs = []

    def GetTypeName2(self):
        return self.type_name

    def GetSpecificFeature2(self):
        return self.mate

    def GetDefinition(self):
        return self.data

    def IsSuppressed(self):
        if isinstance(self.state, Exception):
            raise self.state
        return self.state() if callable(self.state) else self.state

    def GetFirstSubFeature(self):
        return self.subs[0] if self.subs else None

    def GetNextSubFeature(self):
        return self.next

    def GetNextFeature(self):
        return None


def _doc(parts, features, path=None, config=None):
    for f, nxt in zip(features, [*features[1:], None]):
        f.next = nxt
    group = _Feature("MateGroup")
    group.subs = list(features)
    doc = SimpleNamespace(GetComponents=lambda _top: parts,
                          FirstFeature=lambda: group)
    if path:
        doc.GetPathName = path
        doc.GetActiveConfiguration = lambda: SimpleNamespace(Name=config[0])
    return doc


def _give(comp, *mates):
    comp.GetMates = lambda: list(mates)


def _hinge():
    """arm turns on base about z: a concentric and a coincident."""
    base, arm = _comp("base"), _comp("arm")
    conc = _mate(CONCENTRIC, _entity(arm, CYL, O, Z), _entity(base, CYL, O, Z))
    coinc = _mate(COINCIDENT, _entity(arm, PLANE, O, Z),
                  _entity(base, PLANE, O, Z))
    return base, arm, [_Feature("MateConcentric", conc),
                       _Feature("MateCoincident", coinc)]


def _read(parts, features, **kw):
    doc = _doc(parts, features)
    return build_mate_graph(doc, [SimpleNamespace(name=p.Name2)
                                  for p in parts], **kw)


@pytest.mark.parametrize("mtype, type_name", [(LOCK, "MateLock"),
                                              (ANGLE, "MateAngle")])
@pytest.mark.parametrize("suppressed, joint", [(True, "revolute"),
                                               (False, "fixed")])
def test_a_suppressed_extra_mate_leaves_the_hinge_free(mtype, type_name,
                                                       suppressed, joint):
    base, arm, features = _hinge()
    extra = _mate(mtype, _entity(arm, PLANE, [0.1, 0, 0], X),
                  _entity(base, PLANE, [0.1, 0, 0], X))
    features.append(_Feature(type_name, extra, suppressed=suppressed))
    mates = [f.mate for f in features]
    _give(base, *mates)
    _give(arm, *mates)
    adjacency, _ground = _read([base, arm], features)
    rec = adjacency[frozenset(("base", "arm"))]
    assert (com_parts.MATE_TYPES[mtype] in rec["types"]) is not suppressed
    if suppressed or mtype == LOCK:
        assert classify_edge_geo(rec["mates"])[0] == joint


def test_a_pair_with_only_suppressed_mates_has_no_edge(capsys):
    base, arm, plate = _comp("base"), _comp("arm"), _comp("plate")
    joined = _mate(COINCIDENT, _entity(arm, PLANE, O, Z),
                   _entity(base, PLANE, O, Z))
    off = _mate(COINCIDENT, _entity(plate, PLANE, X, Z),
                _entity(base, PLANE, X, Z))
    _give(base, joined, off)
    _give(arm, joined)
    _give(plate, off)
    features = [_Feature("MateCoincident", joined),
                _Feature("MateCoincident", off, suppressed=True)]
    suppressed = {}
    adjacency, ground = _read([base, arm, plate], features,
                              suppressed_out=suppressed)
    assert list(adjacency) == [frozenset(("base", "arm"))]
    assert ground == set()
    assert suppressed == {"base": 1, "plate": 1}
    out = capsys.readouterr().out
    assert "'plate' has NO mate edge (1 mates from GetMates, all of them " \
           "suppressed)" in out
    assert "1 suppressed mate(s) left out" in out


def test_a_suppressed_mate_to_the_origin_is_left_out():
    base, arm = _comp("base"), _comp("arm")
    held = _mate(COINCIDENT, _entity(base, PLANE, O, Z),
                 _entity(None, PLANE, O, Z))
    off = _mate(COINCIDENT, _entity(arm, PLANE, X, X),
                _entity(None, PLANE, X, X))
    _give(base, held)
    _give(arm, off)
    origin = {}
    _adjacency, ground = _read(
        [base, arm], [_Feature("MateCoincident", held),
                      _Feature("MateCoincident", off, suppressed=True)],
        origin_out=origin)
    assert ground == {"base"}
    assert sorted(origin) == ["base"]


def test_the_same_mate_twice_keeps_the_live_one():
    """Two features with one key, one suppressed: the pair keeps it."""
    base, arm, features = _hinge()
    twin = _Feature("MateConcentric", features[0].mate, suppressed=True)
    features.append(twin)
    mates = [features[0].mate, features[1].mate]
    _give(base, *mates)
    _give(arm, *mates)
    adjacency, _ = _read([base, arm], features)
    rec = adjacency[frozenset(("base", "arm"))]
    assert classify_edge_geo(rec["mates"])[0] == "revolute"
    doc = _doc([base, arm], features)
    suppression = com_parts.mate_suppression(doc)
    read = com_parts.mate_features(doc)
    assert suppression.leaves_out(read[2])
    assert not suppression.leaves_out_key(read[0].key)


def test_an_unreadable_suppression_keeps_the_mate_and_is_recorded():
    base, arm, features = _hinge()
    lock = _mate(LOCK, _entity(arm, PLANE, [0.1, 0, 0], X),
                 _entity(base, PLANE, [0.1, 0, 0], X))
    features.append(_Feature("MateLock", lock, suppressed=RuntimeError("cannot read"),
                             name="Lock1"))
    mates = [f.mate for f in features]
    _give(base, *mates)
    _give(arm, *mates)
    with read_failures.collecting(tell=lambda _line: None):
        adjacency, _ = _read([base, arm], features)
        failures = read_failures.collected()
    rec = adjacency[frozenset(("base", "arm"))]
    assert classify_edge_geo(rec["mates"])[0] == "fixed"
    assert [(f.kind, f.part) for f in failures] == [
        ("mate_suppression", "Lock1")]


class _AngleData:
    MinimumAngle, MaximumAngle, Angle = 0.0, 1.0, 0.5


def test_a_suppressed_limit_mate_gives_no_limit_joint():
    base, arm = _comp("base"), _comp("arm")
    limit = _mate(ANGLE, _entity(arm, PLANE, O, X), _entity(base, PLANE, O, Y))
    comps = [SimpleNamespace(name="base"), SimpleNamespace(name="arm")]
    live = _Feature("MateAngle", limit, data=_AngleData())
    assert len(extract_limit_joints(_doc([base, arm], [live]), comps)) == 1
    off = _Feature("MateAngle", limit, suppressed=True, data=_AngleData())
    assert extract_limit_joints(_doc([base, arm], [off]), comps) == []


def test_a_suppressed_mate_in_the_dof_folder_is_no_joint():
    base, arm, features = _hinge()
    folder = _Feature("FtrFolder", name="dof")
    end = _Feature("FtrFolder", name="dof___EndTag___")
    features[0].state = True
    doc = _doc([base, arm], [folder, features[0], end, features[1]])
    found, edges = read_dof_edges(doc, {"base", "arm"})
    assert found and edges == {}


def test_a_suppressed_concentric_gives_no_lock_option():
    base, arm, features = _hinge()
    features[0].data = SimpleNamespace(LockRotation=1)
    features[0].state = True
    assert com_parts._concentric_lock_rotations(
        _doc([base, arm], features)) == {}
    features[0].state = False
    assert list(com_parts._concentric_lock_rotations(
        _doc([base, arm], features)).values()) == [True]


def test_suppression_is_read_in_each_configuration_of_a_subassembly(
        monkeypatch):
    """One sub-assembly shown in two configurations: the lock mate is
    suppressed in one only."""
    base, arm, features = _hinge()
    config = ["Free"]
    lock = _mate(LOCK, _entity(arm, PLANE, [0.1, 0, 0], X),
                  _entity(base, PLANE, [0.1, 0, 0], X))
    features.append(_Feature("MateLock", lock,
                             suppressed=lambda: config[0] == "Free"))
    mates = [f.mate for f in features]
    _give(base, *mates)
    _give(arm, *mates)
    doc = _doc([base, arm], features, path="C:/sub.SLDASM", config=config)
    comps = [SimpleNamespace(name="base"), SimpleNamespace(name="arm")]
    pair = frozenset(("base", "arm"))
    monkeypatch.setattr(swcom, "as_iface", lambda obj, *_a, **_k: obj)
    joints = {}
    with swcom.extraction_scope():
        for name in ("Free", "Held", "Free"):
            config[0] = name
            adjacency, _ = build_mate_graph(doc, comps)
            joints.setdefault(name, set()).add(
                classify_edge_geo(adjacency[pair]["mates"])[0])
    assert joints == {"Free": {"revolute"}, "Held": {"fixed"}}


class _InPlace:
    """An ``IMateInPlace``: no Type, Alignment, Flipped or variations."""

    def __init__(self, part):
        self.Component = part

    def GetMateEntityCount(self):
        return 2

    def MateComponentName(self, i):
        return ["base-1", "plate-1"][i]

    def MateEntityType(self, i):
        return [2, 4][i]


def test_an_in_place_mate_is_recorded_through_its_own_interface(monkeypatch):
    monkeypatch.setattr(cad_record, "query_iface",
                        lambda obj, kind: obj if kind == "IComponent2"
                        and hasattr(obj, "Name2") else None)
    plate = _comp("plate-1")
    feature = _Feature("MateInPlace", _InPlace(plate), name="InPlace1")
    feature.GetErrorCode2 = lambda: 0
    with read_failures.collecting(tell=lambda _line: None):
        rec = cad_record.mate_record(com_parts.MateFeature(feature,
                                                           "MateInPlace"))
        failures = read_failures.collected()
    assert failures == []
    assert rec.error is None
    assert [(e.owner, e.entity_type) for e in rec.entities] == [
        ("base-1", 2), ("plate-1", 4)]
    assert rec.component == "plate-1"
    assert rec.mate_type is None and rec.alignment is None
    # the build reads no IMate2 of it
    assert com_parts.MateFeature(feature, "MateInPlace").mate is None


def test_a_mate_two_components_of_one_name_return_is_not_called_unlisted(
        capsys):
    """A mate whose second entity SolidWorks names as the assembly's own,
    returned by two components that both answer to the listed name: no
    component the assembly does not list was found, so its other owner
    could not be told."""
    base, twin = _comp("base"), _comp("base")
    shared = _mate(COINCIDENT, _entity(base, PLANE, O, Z),
                   _entity(None, PLANE, O, Z))
    _give(base, shared)
    _give(twin, shared)
    unresolved = set()
    doc = _doc([base, twin], [_Feature("MateCoincident", shared)])
    build_mate_graph(doc, [SimpleNamespace(name="base")],
                     unresolved_out=unresolved)
    out = capsys.readouterr().out
    assert "does not list" not in out
    assert "could not be told" in out
    assert unresolved == {"base"}


def test_a_mate_an_unlisted_component_returns_names_it(capsys):
    base, source = _comp("base"), _comp("source-1")
    shared = _mate(COINCIDENT, _entity(base, PLANE, O, Z),
                   _entity(None, PLANE, O, Z))
    _give(base, shared)
    _give(source, shared)
    doc = _doc([base, source], [_Feature("MateCoincident", shared)])
    build_mate_graph(doc, [SimpleNamespace(name="base")])
    out = capsys.readouterr().out
    assert "a component this assembly does not list" in out
    assert "['source-1']" in out


def test_every_reader_of_mate_features_asks_the_suppression():
    """No reader of the mate features decides suppression itself."""
    import inspect
    source = inspect.getsource(com_parts)
    # only MateSuppression reads the feature's own flag
    body = source.split("class MateSuppression", 1)
    assert "mf.suppressed" not in body[0]
    assert body[1].split("\ndef mate_suppression", 1)[1].count(
        "mf.suppressed") == 0
    for reader in (com_parts._concentric_lock_rotations,
                   com_parts.read_dof_edges, com_parts.extract_limit_joints,
                   com_parts.build_mate_graph):
        assert "mate_suppression(doc)" in inspect.getsource(reader)
