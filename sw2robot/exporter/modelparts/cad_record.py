"""What SolidWorks holds of an assembly's mates and patterns, uninterpreted.

The extraction keeps, beside what the build uses (``edges``,
``limit_joints``), a record of every mate FEATURE, every component pattern
and mirror component feature, and per component whether it is a pattern
instance or mirrored and the whole answer of ``GetRemainingDOFs``
(:class:`~sw2robot.exporter.state.MateRecord`,
:class:`~sw2robot.exporter.state.ComponentPatternRecord`).  No build reads
them: a build that learns to use one later then needs no CAD file read again.

Reading
-------
An extraction opens :func:`recording`; :func:`read_assembly` (top assembly
and each sub-graph, in the configuration it is read in) and
:func:`read_component` (each component) add to it while it is open and do
nothing outside it, and :func:`apply` writes what was read into the graph.

The mate features are those of :func:`~.com_parts.mate_features`, so the
walk, ``GetTypeName2``, ``Name``, ``GetSpecificFeature2``, ``IMate2.Type``,
``IsSuppressed`` and the entities (``ReferenceType``, ``EntityParams``,
``ReferenceComponent`` with its ``IsRoot`` and ``Name2``;
:attr:`~.com_parts.MateFeature.raw_entities`) are read once for every
reader.  This module adds, per mate feature: ``GetErrorCode2``, the
``IMate2`` members ``Alignment``, ``Flipped``, ``CanBeFlipped``,
``MaximumVariation``, ``MinimumVariation``, one ``ReferenceType2`` per
entity, ``GetDefinition`` with one ``QueryInterface``, and one read per
readable property of the definition's interface (:data:`MATE_INTERFACES`; 1
to 8 in SolidWorks 2024).  A property that holds a COM object costs what
:func:`_kept` asks of it: up to one ``QueryInterface`` per kind of
:data:`OBJECT_KINDS`, ``Name2`` for a component, ``Name``,
``GetTypeName2`` and ``GetSpecificFeature2`` (and a ``QueryInterface`` and
``Name2`` for its component) for a feature.

Which members a definition has is not typed here: it is every readable
property the installed type library gives the interface's early-bound
wrapper (``_prop_map_get_``), and every ``Get...Count`` method without
arguments, so a newer SolidWorks brings its new members by itself.

Meaning of the values
---------------------
They are kept as SolidWorks gives them (SI), unconverted.  Measured on
SolidWorks 2024 by turning the parts through a dimension (the entity order
of a mate is that of its ``EntitiesToMate``; ``Reverse`` was True in all
three, False was not measured):

- gear (``GearRatioNumerator`` 0.03, ``GearRatioDenominator`` 0.02,
  entities [b, c]): 10 deg of b turn c by 6.6667 deg, the same way about a
  common axis direction.  So turn(first) : turn(second) = numerator :
  denominator (10 : 6.6667 = 3 : 2); it is NOT the ratio of the diameters.
- rack and pinion (``DiameterType`` 1, ``DiameterVal`` 0.07): 10 deg of the
  pinion move the rack 1.94444 mm = 70 mm * 10/360, so with type 1 the value
  is the rack's travel per revolution of the pinion.
- screw (``RevolutionType`` 1, ``RevolutionVal`` 0.001): 10 deg advance
  0.02778 mm = 1 mm * 10/360, so with type 1 the value is the travel per
  revolution.

Nothing is lost silently, and nothing here costs the extraction:

- a member that SolidWorks would not give (a COM error) is recorded as None,
  with what it raised in the record (``error``) and one entry in
  ``read_failures`` per mate, pattern or component
  (:data:`~sw2robot.exporter.read_failures.CAD_RECORD`).  An interface the
  type library has not, or a definition that is not of it, is such a failed
  read too, never "has none".  A member this SolidWorks has not is no
  failure;
- whatever else is raised while one mate, pattern or component is recorded
  ends that record only: it keeps its name and the error, gets its
  ``read_failures`` entry, and :func:`recording` tells at its end how many
  records failed so.  A dead SolidWorks still ends the extraction
  (``raise_if_dead``);
- a mate type without an interface in :data:`MATE_INTERFACES` is recorded
  with its number and named in the log once per extraction, and the
  features of an assembly that are in no table here and not ordinary
  (:func:`_ordinary`) are listed by type name and count in its record
  (``unrecorded_features``), so a wrong key shows.
"""
from __future__ import annotations

import contextlib
import contextvars
import inspect
import logging

from .. import read_failures
from ..state import (
    SW_MATE_TYPES,
    ComponentPatternRecord,
    MateEntityRecord,
    MateRecord,
)
from ..sw_user_prefs import COM_ERRORS
from ..swcom import (
    as_iface,
    iface_class,
    is_com,
    per_document,
    query_iface,
    raise_if_dead,
    safe_prop,
)
from . import com_parts as _com

_log = logging.getLogger(__name__)

#: ``IMate2.Type`` (swMateType_e) -> the interface ``GetDefinition`` is read
#: through.  Its members come from the type library (see the module).
MATE_INTERFACES = {
    0: "ICoincidentMateFeatureData",
    1: "IConcentricMateFeatureData",
    2: "IPerpendicularMateFeatureData",
    3: "IParallelMateFeatureData",
    4: "ITangentMateFeatureData",
    5: "IDistanceMateFeatureData",
    6: "IAngleMateFeatureData",
    8: "ISymmetricMateFeatureData",
    9: "ICamFollowerMateFeatureData",
    10: "IGearMateFeatureData",
    11: "IWidthMateFeatureData",
    13: "IRackPinionMateFeatureData",
    16: "ILockMateFeatureData",
    17: "IScrewMateFeatureData",
    18: "ILinearCouplerMateFeatureData",
    19: "IUniversalJointMateFeatureData",
    21: "ISlotMateFeatureData",
    22: "IHingeMateFeatureData",
    24: "IProfileCenterMateFeatureData",
}

#: component pattern / mirror component feature ``GetTypeName2`` -> the
#: interface its ``GetDefinition`` is read through
PATTERN_INTERFACES = {
    "LocalLPattern": "ILocalLinearPatternFeatureData",
    "LocalCirPattern": "ILocalCircularPatternFeatureData",
    "LocalSketchPattern": "ILocalSketchPatternFeatureData",
    "LocalCurvePattern": "ILocalCurvePatternFeatureData",
    "LocalChainPattern": "ILocalChainPatternFeatureData",
    "DerivedLPattern": "IDerivedPatternFeatureData",
    "DerivedCirPattern": "IDerivedPatternFeatureData",
    "MirrorCompFeat": "IMirrorComponentFeatureData",
}

#: the properties of a pattern's definition that name its seed components;
#: an interface has one of them or none
SEED_MEMBERS = ("SeedComponentArray", "PatternComponentArray")

#: ``GetTypeName2`` of the sub-features of a pattern or mirror feature that
#: stand for the components it made (``GetSpecificFeature2``: the component)
INSTANCE_FEATURE = "ReferencePattern"

#: what a COM object a definition holds is asked to be, in this order: a
#: component is kept by its Name2, a feature by its name, type and
#: component (:func:`_feature`), any other kind by the interface's name
OBJECT_KINDS = ("IComponent2", "IFeature", "IEdge", "IFace2", "IVertex",
                "ISketchSegment", "ISketchPoint", "IBody2")

#: ``GetTypeName2`` of the features every assembly has and nothing here
#: records: planes, the origin, sketches, the mate group, components
#: (besides these, folders and mates, :func:`_ordinary`)
ORDINARY_FEATURES = frozenset((
    "RefPlane", "OriginProfileFeature", "ProfileFeature", "3DProfileFeature",
    "MateGroup", "Reference", "DetailCabinet"))


def _ordinary(type_name):
    """Whether a feature of type ``type_name`` is one every assembly has
    (:data:`ORDINARY_FEATURES`, a folder, a mate) or one recorded with its
    pattern (:data:`INSTANCE_FEATURE`)."""
    return (type_name in ORDINARY_FEATURES or type_name == INSTANCE_FEATURE
            or type_name.endswith("Folder") or type_name.startswith("Mate"))


class _Recording:
    """What one extraction has read: per assembly key, its mates, patterns
    and unrecorded features; the mate types without interface already
    named; how many records a failure ended."""

    def __init__(self):
        self.assemblies = {}
        self.unknown_types = set()
        self.failed = 0


_open: contextvars.ContextVar[_Recording | None] = \
    contextvars.ContextVar("sw2robot_cad_record", default=None)


@contextlib.contextmanager
def recording(tell=None):
    """Keep what :func:`read_assembly` reads until :func:`apply`.

    At its end, how many records a failure ended (:func:`_ended`) is told
    once, through ``tell`` (a function taking the line) or the log."""
    rec = _Recording()
    token = _open.set(rec)
    try:
        yield
    finally:
        _open.reset(token)
        if rec.failed:
            line = (f"WARN: {rec.failed} record(s) of what SolidWorks holds "
                    "(mates, patterns, components) could not be read whole; "
                    "each keeps its error (graph.json, read_failures)")
            if tell is not None:
                tell(line)
            else:
                _log.warning(line)


def _ended(name, e):
    """Note that recording ``name`` ended with ``e``: one ``read_failures``
    entry (a dead SolidWorks raises from there), counted for the end of
    :func:`recording`."""
    read_failures.record(read_failures.CAD_RECORD, name, e)
    _ended_count()


def _ended_count():
    """Count one record a failure ended, for the end of :func:`recording`."""
    rec = _open.get()
    if rec is not None:
        rec.failed += 1


#: what :meth:`_Reader.get` answers for a member that could not be read
#: (the failure is noted), or that this SolidWorks has not
NOT_READ = object()

#: what :func:`_kept` answers for a value that is a COM object it cannot
#: tell (or holds one): the member is left out by name
_OBJECT = object()


class _Reader:
    """Reads members of one owner (a mate, a pattern, a component), noting
    each failure so the owner gets one ``read_failures`` entry."""

    def __init__(self, part):
        self.part = part
        self.errors = {}

    def fail(self, member, why):
        self.errors[member] = why

    def get(self, obj, member, *args, label=None, absent_ok=True):
        """``obj.member`` (called with ``args`` when given, else read as
        property or no-argument method).

        :data:`NOT_READ` when SolidWorks raised a COM error (noted under
        ``label`` or ``member``), and when ``obj`` has no such member: with
        ``absent_ok`` (a member older SolidWorks versions lack) that is not
        noted, without it (a member the type library listed) it is.  Any
        other exception is raised: it ends the record (see the module)."""
        try:
            value = getattr(obj, member)
        except AttributeError as e:
            if not absent_ok:
                self.fail(label or member, repr(e))
            return NOT_READ
        except COM_ERRORS as e:         # a property read that failed
            return self._com_failed(member, label, e)
        try:
            if args:
                return value(*args)
            return value() if callable(value) and not is_com(value) \
                else value
        except COM_ERRORS as e:
            return self._com_failed(member, label, e)

    def _com_failed(self, member, label, e):
        raise_if_dead(e, f"reading {label or member}", self.part)
        self.fail(label or member, repr(e))
        return NOT_READ

    def error_text(self):
        return "; ".join(f"{k}: {v}" for k, v in self.errors.items()) or None

    def report(self):
        if self.errors:
            read_failures.record(read_failures.CAD_RECORD, self.part,
                                 detail=self.error_text())


def _plain(value):
    """A COM answer as JSON: tuples become lists, a COM object None."""
    if value is NOT_READ or value is None or is_com(value):
        return None
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    inner = getattr(value, "value", None)       # a win32com VARIANT
    return _plain(inner) if inner is not None else repr(value)


def _int(value):
    value = _plain(value)
    return int(value) if isinstance(value, (bool, int, float)) else None


def _bool(value):
    value = _plain(value)
    return bool(value) if isinstance(value, (bool, int, float)) else None


def _number(value):
    value = _plain(value)
    return value if isinstance(value, (int, float)) else None


def _name2(comp, read, label):
    """A component's full Name2, None when it could not be read (noted)."""
    name = read.get(comp, "Name2", label=f"{label}.Name2", absent_ok=False)
    return name if isinstance(name, str) else None


def _feature_component(feature, read, label):
    """Name2 of the component a feature stands for (``GetSpecificFeature2``
    is a component), else None."""
    spec = read.get(feature, "GetSpecificFeature2",
                    label=f"{label}.GetSpecificFeature2", absent_ok=False)
    comp = query_iface(spec if spec is not NOT_READ else None, "IComponent2")
    return _name2(comp, read, label) if comp is not None else None


def _feature(feature, read, label):
    """A feature a definition holds: its ``feature`` name, ``type``
    (GetTypeName2), and ``component`` (Name2) when it stands for one."""
    out = {}
    for key, member in (("feature", "Name"), ("type", "GetTypeName2")):
        value = read.get(feature, member, label=f"{label}.{member}",
                         absent_ok=False)
        out[key] = value if isinstance(value, str) else None
    comp = _feature_component(feature, read, label)
    if comp is not None:
        out["component"] = comp
    return out


def _kept(value, read, member):
    """``value``, as SolidWorks gave it for ``member``, as graph.json keeps
    it: a number, bool, string or None as it is; a component by its full
    Name2; a feature as :func:`_feature`; another COM object of one of
    :data:`OBJECT_KINDS` as ``{"kind": <interface>}``; a list of these as a
    list.  :data:`_OBJECT` for any other COM object or a list holding one.
    A name that could not be read is None (noted)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            kept = _kept(item, read, member)
            if kept is _OBJECT:
                return _OBJECT
            out.append(kept)
        return out
    for kind in OBJECT_KINDS:
        obj = query_iface(value, kind)
        if obj is None:
            continue
        if kind == "IComponent2":
            return _name2(obj, read, member)
        if kind == "IFeature":
            return _feature(obj, read, member)
        return {"kind": kind}
    return _OBJECT


def _count_methods(cls):
    """The ``Get...Count`` methods of ``cls`` that take no argument."""
    out = []
    for name, member in vars(cls).items():
        if not (name.startswith("Get") and name.endswith("Count")
                and inspect.isfunction(member)):
            continue
        params = list(inspect.signature(member).parameters.values())[1:]
        if not params:
            out.append(name)
    return out


def _definition(read, feature, iface):
    """``feature.GetDefinition()`` as the early-bound ``iface``, or None
    when it could not be read so (noted)."""
    cls = iface_class(iface)
    if not isinstance(getattr(cls, "_prop_map_get_", None), dict):
        read.fail("GetDefinition",
                  f"the installed type library has no early-bound {iface}")
        return None
    data = read.get(feature, "GetDefinition", absent_ok=False)
    if data is NOT_READ:
        return None
    if data is None:
        read.fail("GetDefinition", "SolidWorks gave no definition")
        return None
    typed = query_iface(data, iface)
    if typed is None:
        read.fail("GetDefinition", f"the definition is no {iface}")
    return typed


def _member_names(data):
    cls = type(data)
    return [*cls._prop_map_get_, *_count_methods(cls)]


def _read_members(read, data, names, members, left_out):
    """Read ``names`` of ``data`` into ``members`` (None where the read
    failed, noted in ``read``), the names of those holding COM objects
    :func:`_kept` cannot tell into ``left_out``."""
    for member in names:
        value = read.get(data, member, absent_ok=False)
        if value is NOT_READ:
            members[member] = None
            continue
        kept = _kept(value, read, member)
        if kept is _OBJECT:
            members.pop(member, None)
            left_out.append(member)
        else:
            members[member] = kept


def _members(read, data):
    """``(members, left_out)`` of ``data``, a definition from
    :func:`_definition`: every readable property its type library wrapper
    lists and every ``Get...Count`` method, by name (None where the read
    failed, noted), and the names of those :func:`_kept` cannot tell."""
    members, left_out = {}, []
    _read_members(read, data, _member_names(data), members, left_out)
    return members, left_out or None


def _members_with_selections(read, data, doc):
    """:func:`_members` of a feature definition whose selections may need
    ``AccessSelections``.

    The members are read without it first: while the selections are
    accessed SolidWorks rolls features back.  Only when a member is None or
    its read failed are they accessed and those members read again; the
    access is released whatever is raised in between, and a release that
    fails is a failed read."""
    first = _Reader(read.part)
    members, left_out = {}, []
    _read_members(first, data, _member_names(data), members, left_out)
    again = [m for m, v in members.items() if v is None]
    if not again:
        read.errors.update(first.errors)
        return members, left_out or None
    access = read.get(data, "AccessSelections", doc, None)
    if access is NOT_READ:
        read.errors.update(first.errors)
        return members, left_out or None
    try:
        _read_members(read, data, again, members, left_out)
    finally:
        read.get(data, "ReleaseSelectionAccess", absent_ok=False)
    return members, left_out or None


def _entity(raw, read, i, errors):
    params = raw["params"]
    if params is not None:
        params = [float(x) if x is not None else None for x in _plain(params)]
    type2 = NOT_READ
    if raw["entity"] is not None:
        type2 = read.get(raw["entity"], "ReferenceType2",
                         label=f"entity {i} ReferenceType2")
    prefix = f"entity {i}"
    mine = {k[len(prefix):].strip() or "MateEntity": v
            for k, v in {**errors, **read.errors}.items()
            if k == prefix or k.startswith(prefix + " ")}
    return MateEntityRecord(reference_type=_int(raw["reference_type"]),
                            reference_type2=_int(type2),
                            params=params, owner=raw["owner"],
                            errors=mine or None)


def _note_unknown_type(mate_type, name):
    """Name a mate type without interface in the log, once per
    extraction."""
    rec = _open.get()
    if rec is None or mate_type in rec.unknown_types:
        return
    rec.unknown_types.add(mate_type)
    _log.warning("      mate type %s (%s, first in mate %r) has no interface "
                 "in cad_record.MATE_INTERFACES: its definition is not "
                 "recorded", mate_type, SW_MATE_TYPES.get(mate_type, "new"),
                 name)


def mate_record(mf, folders=()):
    """The :class:`~sw2robot.exporter.state.MateRecord` of one
    :class:`~.com_parts.MateFeature`.  A failed read is noted in it and in
    ``read_failures`` (once for the mate); anything else raised ends the
    record with its name and the error (:func:`_ended`)."""
    try:
        return _mate_record(mf, folders)
    # the record is information no build reads: whatever it raises costs
    # this record only, which says so; a dead SolidWorks raises from
    # _ended
    except Exception as e:
        _ended(mf.name, e)
        return MateRecord(name=mf.name, type_name=mf.type_name,
                          folders=list(folders), error=repr(e))


def _mate_record(mf, folders):
    read = _Reader(mf.name)
    rec = MateRecord(name=mf.name, type_name=mf.type_name,
                     folders=list(folders))
    rec.suppressed = mf.suppressed
    code = read.get(mf.feature, "GetErrorCode2")
    if isinstance(code, (list, tuple)):
        rec.error_code = _int(code[0]) if code else None
        rec.error_is_warning = _bool(code[1]) if len(code) > 1 else None
    else:
        rec.error_code = _int(code)
    if mf.type_name == _com.IN_PLACE_MATE:
        return _in_place_record(mf, rec, read)
    if mf.mate is None:
        read.errors.update(mf.read_errors)
        read.fail("GetSpecificFeature2", "SolidWorks gave no IMate2")
        rec.error = read.error_text()
        read.report()
        return rec
    rec.mate_type = mf.mate_type
    if mf.mate_type is not None:
        rec.mate_type_name = SW_MATE_TYPES.get(mf.mate_type)
    rec.alignment = _int(read.get(mf.mate, "Alignment"))
    rec.flipped = _bool(read.get(mf.mate, "Flipped"))
    rec.can_be_flipped = _bool(read.get(mf.mate, "CanBeFlipped"))
    rec.maximum_variation = _number(read.get(mf.mate, "MaximumVariation"))
    rec.minimum_variation = _number(read.get(mf.mate, "MinimumVariation"))
    raw = mf.raw_entities
    rec.entities = [_entity(e, read, i, mf.read_errors)
                    for i, e in enumerate(raw)]
    read.errors = {**mf.read_errors, **read.errors}
    iface = MATE_INTERFACES.get(mf.mate_type)
    if iface is not None:
        rec.definition_interface = iface
        data = _definition(read, mf.feature, iface)
        if data is not None:
            rec.definition, rec.definition_left_out = _members(read, data)
    elif mf.mate_type is not None:
        _note_unknown_type(mf.mate_type, mf.name)
    rec.error = read.error_text()
    read.report()
    return rec


def _in_place_record(mf, rec, read):
    """Fill ``rec`` for an in-place mate through ``IMateInPlace``
    (:attr:`~.com_parts.MateFeature.in_place`): per entity its owner
    (``MateComponentName``) and type (``MateEntityType``), and the part made
    in place (``Component``).  The ``IMate2`` members it has not are not
    read, so they are no failure.  ``MateEntity(i)`` is not read: it gives
    nothing for a suppressed part, which is no failure either."""
    mate = mf.in_place
    if mate is None:
        read.errors.update(mf.read_errors)
        read.fail("GetSpecificFeature2", "SolidWorks gave no IMateInPlace")
    else:
        count = _int(read.get(mate, "GetMateEntityCount", absent_ok=False))
        rec.entities = []
        for i in range(count or 0):
            label = f"entity {i}"
            owner = read.get(mate, "MateComponentName", i,
                             label=f"{label} MateComponentName",
                             absent_ok=False)
            etype = read.get(mate, "MateEntityType", i,
                             label=f"{label} MateEntityType",
                             absent_ok=False)
            mine = {k[len(label):].strip(): v
                    for k, v in read.errors.items()
                    if k.startswith(label + " ")}
            rec.entities.append(MateEntityRecord(
                owner=owner if isinstance(owner, str) and owner else None,
                entity_type=_int(etype), errors=mine or None))
        comp = query_iface(_none(read.get(mate, "Component",
                                          absent_ok=False)), "IComponent2")
        if comp is not None:
            rec.component = _name2(comp, read, "Component")
    rec.error = read.error_text()
    read.report()
    return rec


def _none(value):
    return None if value is NOT_READ else value


def _seed(value):
    """The component Name2 a seed of the definition names: itself, or the
    component of a feature (:func:`_feature`); None otherwise."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value.get("component")
    return None


def _instances(read, feature):
    """The Name2 of each component ``feature`` lists as made by it (its
    :data:`INSTANCE_FEATURE` sub-features), [] for none; None when the
    walk failed (noted)."""
    out = []
    sub = read.get(feature, "GetFirstSubFeature", absent_ok=False)
    while sub is not NOT_READ and sub is not None:
        sub = as_iface(sub, "IFeature")
        type_name = read.get(sub, "GetTypeName2", label="instance type",
                             absent_ok=False)
        if type_name == INSTANCE_FEATURE:
            out.append(_feature_component(sub, read, "instance"))
        sub = read.get(sub, "GetNextSubFeature", absent_ok=False)
    return None if sub is NOT_READ else out


def pattern_record(doc, feature, type_name):
    """The :class:`~sw2robot.exporter.state.ComponentPatternRecord` of one
    component pattern or mirror component feature of ``doc``; anything
    raised besides a failed read ends it with the error (:func:`_ended`)."""
    name = ""
    try:
        name = safe_prop(feature, "Name") or ""
        return _pattern_record(doc, feature, type_name, name)
    # the record is information no build reads (see mate_record)
    except Exception as e:
        _ended(name or type_name, e)
        return ComponentPatternRecord(
            name=name, type_name=type_name,
            definition_interface=PATTERN_INTERFACES[type_name],
            error=repr(e))


def _pattern_record(doc, feature, type_name, name):
    read = _Reader(name or type_name)
    iface = PATTERN_INTERFACES[type_name]
    rec = ComponentPatternRecord(name=name, type_name=type_name,
                                 definition_interface=iface)
    data = _definition(read, feature, iface)
    if data is not None:
        rec.definition, rec.definition_left_out = \
            _members_with_selections(read, data, doc)
        for member in SEED_MEMBERS:
            if isinstance(rec.definition.get(member), list):
                rec.seeds = [_seed(v) for v in rec.definition[member]]
                break
    rec.instances = _instances(read, feature)
    rec.error = read.error_text()
    read.report()
    return rec


def read_mates(doc):
    """A :class:`~sw2robot.exporter.state.MateRecord` per mate feature of
    ``doc``, in the order of its MateGroup (folders are not mates)."""
    return [mate_record(mf, folders)
            for mf, folders in _com.mate_folders(_com.mate_features(doc))
            if mf.type_name != "FtrFolder"]


def read_patterns(doc):
    """``(records, unrecorded)``: a record per component pattern and mirror
    component feature of ``doc``, and ``{type name: count}`` of its other
    features that are not ordinary (:func:`_ordinary`)."""
    out, unrecorded = [], {}
    read = _Reader(safe_prop(doc, "GetTitle") or "assembly")
    for fi in per_document(doc, "document_features",
                           _com._document_features):
        type_name = read.get(fi, "GetTypeName2", label="feature type",
                             absent_ok=False)
        if type_name in PATTERN_INTERFACES:
            out.append(pattern_record(doc, fi, type_name))
        elif not isinstance(type_name, str):
            # not read (noted): counted, so the list misses no feature
            unrecorded["?"] = unrecorded.get("?", 0) + 1
        elif not _ordinary(type_name):
            unrecorded[type_name] = unrecorded.get(type_name, 0) + 1
    read.report()
    return out, dict(sorted(unrecorded.items()))


def read_assembly(key, doc):
    """Read the mates and patterns ``doc`` shows, for the top assembly (key
    None) or the sub-graph ``key``; nothing outside :func:`recording`."""
    rec = _open.get()
    if rec is None:
        return
    rec.assemblies[key] = (read_mates(doc), *read_patterns(doc))


def read_component(component, ct, dofs, dofs_error=None):
    """Note on ``component`` (a :class:`~.records.Component`, field ``cad``)
    whether ``ct`` is a pattern instance and mirrored, and ``dofs``, the
    whole answer of ``GetRemainingDOFs`` (``dofs_error`` what it raised).

    The answer is SolidWorks' as it stands: its axes are only valid after a
    rebuild, and none is done for it.  Nothing outside :func:`recording`;
    anything raised besides a failed read leaves the component without the
    record (:func:`_ended`)."""
    if _open.get() is None:
        return
    try:
        _read_component(component, ct, dofs, dofs_error)
    # the record is information no build reads (see mate_record)
    except Exception as e:
        component.cad = None
        # what _ended does, said here so the report is seen at the handler
        read_failures.record(read_failures.CAD_RECORD, component.name, e)
        _ended_count()


def _read_component(component, ct, dofs, dofs_error):
    read = _Reader(component.name)
    if dofs_error is not None:
        read.fail("GetRemainingDOFs", repr(dofs_error))
    cad = {}
    for key, member in (("is_pattern_instance", "IsPatternInstance"),
                        ("is_mirrored", "IsMirrored")):
        value = read.get(ct, member)
        if value is not NOT_READ or member in read.errors:
            cad[key] = _bool(value)
    if dofs is not None:
        cad["remaining_dofs"] = _plain(
            list(dofs) if isinstance(dofs, (list, tuple)) else [dofs])
    component.cad = cad
    read.report()


def apply(graph):
    """Write what :func:`read_assembly` read into ``graph`` (a
    :class:`~sw2robot.exporter.state.GraphState`)."""
    rec = _open.get()
    for key, (mates, patterns, unrecorded) in \
            (rec.assemblies if rec else {}).items():
        target = graph if key is None else graph.subassemblies.get(key)
        if target is not None:
            target.mates = mates
            target.component_patterns = patterns
            target.unrecorded_features = unrecorded
