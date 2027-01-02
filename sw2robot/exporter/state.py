"""Serializable intermediate state: the CAD graph behind every export.

An extractor (SolidWorks today; any CAD that can list its parts) writes a
``GraphState`` to ``graph.json`` plus the per-component meshes.  Everything
after that -- choosing the base, excluding parts, wiring joints, setting
axes/limits/root frame, writing URDF/MJCF -- operates on this JSON with no CAD
running, so iteration is instant.  ``graph.schema.json`` next to this module is
the same contract as a JSON Schema, for extractors that do not import sw2robot.

Conventions every extractor must follow:

* Lengths are metres, masses kilograms, angles radians.  ``world`` matrices and
  every point/direction are in the frame of the top-level CAD document.
* A mesh file's unit is fixed by its format: ``.3dxml`` is millimetres (what
  SolidWorks writes), every other format is metres.
* A path stored in the file (``mesh_file``) is relative to the package and uses
  ``/``, whatever OS wrote it: write it with ``posixpath.join`` and turn it into
  a path on disk only with :func:`package_path`.  graph.json files written on
  Windows before this rule hold ``\\``; loading converts them.
* Two kinds of relationship, kept apart on purpose:

  - ``edges`` are the raw CAD constraints (mates).  The build INFERS joints
    from their geometry.
  - ``joints`` are joints the source DECLARED (a CAD joint feature, a user, an
    AI agent).  The build uses them as given and only infers the rest.
"""

from __future__ import annotations

import json
import os
from typing import Annotated, Any, ClassVar, Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_serializer,
    model_validator,
)

from sw2robot._cached_file import replace_text

from .joint_types import (
    MULTI_DOF_URDF_JOINT_TYPES as MULTI_DOF_URDF_JOINT_TYPES,  # still imported from here
)
from .joint_types import SINGLE_DOF_JOINT_TYPES, JointType, is_single_dof

# Bump when a change would make an older sw2robot misread a new graph.json.
# Files written before the field existed load as version 1.
# 3: a component's sw_inertia holds URDF's products of inertia (-int xy dm);
#    before, SolidWorks' (+int xy dm), which load() turns around.
# 4: a SolidWorks mate's type is named by swMateType_e as SolidWorks documents
#    it; before, from 7 up by a table off by several places (a LOCK mate was
#    written PROFILECENTER), which load() renames.
SCHEMA_VERSION = 4
# the products of inertia in an (ixx, ixy, ixz, iyy, iyz, izz) tensor
_PRODUCTS = (1, 2, 4)

# swMateType_e: the name a SolidWorks mate's IMate2.Type is stored under
SW_MATE_TYPES = {0: "COINCIDENT", 1: "CONCENTRIC", 2: "PERPENDICULAR",
                 3: "PARALLEL", 4: "TANGENT", 5: "DISTANCE", 6: "ANGLE",
                 7: "UNKNOWN", 8: "SYMMETRIC", 9: "CAMFOLLOWER", 10: "GEAR",
                 11: "WIDTH", 12: "LOCKTOSKETCH", 13: "RACKPINION",
                 14: "MAXMATES", 15: "PATH", 16: "LOCK", 17: "SCREW",
                 18: "LINEARCOUPLER", 19: "UNIVERSALJOINT", 20: "COORDINATE",
                 21: "SLOT", 22: "HINGE", 23: "SLIDER", 24: "PROFILECENTER",
                 25: "MAGNETIC"}
# The table the extractor named mate types by before version 4; a type it
# did not list was written as its number.
_SW_MATE_TYPES_BEFORE_4 = {
    0: "COINCIDENT", 1: "CONCENTRIC", 2: "PERPENDICULAR", 3: "PARALLEL",
    4: "TANGENT", 5: "DISTANCE", 6: "ANGLE", 7: "UNIVERSALJOINT",
    8: "SYMMETRIC", 9: "CAMFOLLOWER", 10: "GEAR", 11: "WIDTH",
    12: "LOCKTOSKETCH", 13: "RACKPINION", 14: "SCREW", 15: "LINEARCOUPLER",
    16: "PROFILECENTER", 17: "SLOT", 18: "PATH", 19: "HINGE", 20: "LOCK"}

# Who asserted a declared joint.  Kept so a consumer can decide how far to trust
# it: a joint an AI agent proposed deserves a check a CAD joint feature may not.
Provenance = Literal["cad", "inferred", "user", "ai"]

# The joint types and what each one is: see joint_types (re-exported here for
# the modules that import them from state).

# a point or direction in space
Vec3 = Annotated[list[float], Field(min_length=3, max_length=3)]

# an RGBA colour, each channel 0..1
Rgba = Annotated[list[Annotated[float, Field(ge=0.0, le=1.0)]],
                 Field(min_length=4, max_length=4)]

# How SolidWorks solves a sub-assembly occurrence in its parent assembly
# (IComponent2.Solving): "rigid" moves it as one body, "flexible" lets the
# mates inside it move.
SolvingMode = Literal["rigid", "flexible"]

# The rules DeclaredJoint._check enforces that JSON Schema can express, so an
# extractor that validates against graph.schema.json alone writes a file that
# loads.  (A non-zero axis and lower <= upper are left to the loader.)
_DECLARED_JOINT_RULES = {
    "allOf": [
        {"if": {"properties": {"type": {"enum": list(SINGLE_DOF_JOINT_TYPES)}},
                "required": ["type"]},
         "then": {"required": ["axis_dir"],
                  "properties": {"axis_dir": {"type": "array"}}}},
        {"if": {"properties": {"type": {"const": "continuous"}},
                "required": ["type"]},
         "then": {"properties": {"lower": {"type": "null"},
                                 "upper": {"type": "null"}}}},
    ],
}


class LaterKeysModel(BaseModel):
    """A model whose keys added after it first shipped are written only when
    set.  A file that does not use them then saves as the file it was, and
    an sw2robot from before them (``extra="forbid"`` or not) loads it.

    ``LATER_KEYS`` lists those keys; one that is None is left out."""
    LATER_KEYS: ClassVar[tuple[str, ...]] = ()

    @model_serializer(mode="wrap")
    def _drop_unset_later_keys(self, handler):
        data = handler(self)
        for key in self.LATER_KEYS:
            if data.get(key) is None:
                data.pop(key, None)
        return data


class ComponentState(LaterKeysModel):
    name: str                       # SolidWorks Name2 (e.g. "linkB-2")
    link_name: str                  # URDF-safe
    part_path: str | None = None
    is_subassembly: bool = False
    # 16 floats, row-major 4x4 (local->world)
    world: Annotated[list[float], Field(min_length=16, max_length=16)]
    fixed: bool = False
    # screw/bolt/nut/washer/pin -- standard hardware that should weld RIGIDLY to
    # whatever it fastens, never spin on its hole's concentric mate.  Set at
    # build time from the part's library folder + nomenclature (see
    # model.is_fastener_part); persisted so an extract can also pre-tag it.
    is_fastener: bool = False
    dof: int | None = None
    mesh_file: str | None = None    # relative path, e.g. "meshes/x.3dxml"
    material: str | None = None     # SolidWorks material name (e.g. "ABS")
    density: float | None = None    # kg/m^3 from that material
    # SolidWorks appearance, as its .p2m path under the materials library
    # (e.g. "metal/aluminum/satin finish aluminum"); None on older extracts
    appearance: str | None = None
    # One RGBA colour (0..1) for the whole part, for sources whose meshes carry
    # none (STL from code, an agent) or whose colour is set on the component
    # in the CAD assembly rather than in the part (a SolidWorks component
    # appearance).  None keeps the mesh's own colours; a joint config
    # `colors:` entry still wins over it.
    color: Rgba | None = None
    # SolidWorks-native mass properties of the PART, in its own (part-local)
    # frame and SI units -- the same frame the mesh is exported in.  Preferred
    # over the mesh-derived estimate at build time (exact CAD geometry +
    # material/override, not a tessellation).  None on older extracts.
    sw_mass: float | None = None              # kg
    sw_com: list[float] | None = None         # centre of mass [x,y,z] (m)
    # (ixx,ixy,ixz,iyy,iyz,izz) about COM, products as URDF's (-int xy dm)
    sw_inertia: list[float] | None = None
    # True when the user manually overrode mass properties in SolidWorks (the
    # "Override Mass Properties" dialog): sw_mass is then a deliberate value, not
    # the material/geometry default. False on older extracts.
    sw_mass_overridden: bool = False
    # basename(s) of the part file these mass properties were inherited from
    # because this component is a SolidWorks mirror copy whose per-body
    # materials / mass override did not come across (see exporter.mirror).
    # Provenance for the editor; None on older extracts and on every component
    # whose weight is its own.
    mass_inherited_from: str | None = None
    # per-link target mass (kg): the inertial is rescaled to this exact weight
    # (config `masses:` / the web editor). Mutually exclusive with a density
    # override. None on older extracts / when no target is set.
    mass_target: float | None = None
    # mass-only: keep the part's weight but drop its visual/collision geometry.
    # Valid only on a fixed child -- its inertial is lumped into the fixed parent
    # on export, so the parent's mass/inertia accounts for it without a mesh.
    mass_only: bool = False
    # the SolidWorks configuration this instance references.  Two instances of
    # the SAME part file can reference different configurations with different
    # geometry (length-configured tube), so mesh/mass exports key on
    # (part_path, configuration).  None on older extracts / single-config parts.
    configuration: str | None = None
    # a sub-assembly's Solve as mode in its parent assembly (SolvingMode).
    # None for a part, on older extracts, and when SolidWorks did not say.
    solving: SolvingMode | None = None
    # What SolidWorks holds of the instance, recorded uninterpreted (no build
    # reads them; see modelparts.cad_record).  None when not recorded (another
    # CAD, an older extract) or not read (then also in read_failures).
    # IComponent2.IsPatternInstance / IsMirrored:
    is_pattern_instance: bool | None = None
    is_mirrored: bool | None = None
    # IComponent2.GetRemainingDOFs' whole answer: its return code (also in
    # ``dof``) then its [out] values; the axes are only valid after a rebuild
    remaining_dofs: list[Any] | None = None

    LATER_KEYS: ClassVar[tuple[str, ...]] = (
        "is_pattern_instance", "is_mirrored", "remaining_dofs")

    @field_validator("mesh_file", mode="before")
    @classmethod
    def _posix_mesh_file(cls, value):
        # graph.json written on Windows before mesh_file was stored with "/"
        return value.replace("\\", "/") if isinstance(value, str) else value

    def world_matrix(self):
        return np.array(self.world, float).reshape(4, 4)


def package_path(pkg_dir, rel):
    """Path on disk of a package-relative path stored in a file.

    Parameters
    ----------
    pkg_dir : str
        The package directory.
    rel : str
        A path relative to the package as graph.json stores it, e.g.
        ``"meshes/x.3dxml"``.  ``\\`` is accepted as a separator too: a file
        written on Windows may hold one, and on Linux or macOS it would
        otherwise be read as part of a single file name.

    Returns
    -------
    str
        ``rel`` joined onto ``pkg_dir`` with this OS's separator.
    """
    return os.path.join(pkg_dir, *rel.replace("\\", "/").split("/"))


class MateGeo(BaseModel):
    """One mate occurrence with its full entity geometry (world coords).

    Parallel arrays, one slot per mate entity: ``etypes`` is the entity kind
    (0 point, 1 line, 2 circle, 3 plane, 4 cylinder, 5 sphere, 7 cone -- the
    numbering SolidWorks' ``swMateEntityType_e`` uses, which other extractors
    map onto); ``dirs`` is the axis (line/cylinder) or normal (plane),
    zero when meaningless.  GetMates returns each mate once per component, so
    the same physical mate appears ~twice -- consumers dedup geometrically."""
    type: str                       # e.g. "CONCENTRIC"
    etypes: list[int | None] = []
    points: list[list[float]] = []  # world [x,y,z] per entity
    dirs: list[list[float]] = []    # world unit [x,y,z] per entity
    radii: list[float | None] = []
    # full Name2 of each entity's owning component (e.g. "body-1/armA-1");
    # lets a build-time sub-assembly expansion re-attach the mate to the
    # correct CHILD instead of the collapsed instance
    owners: list[str] = []
    # a CONCENTRIC mate's "Lock rotation" option.  None for other mate types,
    # on older extracts, and when SolidWorks did not say.
    lock_rotation: bool | None = None


def is_grounded(component, ground):
    """Whether ``component`` is grounded in the CAD: fixed in SolidWorks
    (``fixed``) or held to the assembly origin (its name in ``ground``).

    The one rule for "grounded": the build's base pick and the checker's
    ``ground-missing`` both ask it.
    """
    return bool(getattr(component, "fixed", False)) or component.name in ground


def edge_ends(key):
    """The two ends of a mate-edge key, in an order set by the names alone.

    Adjacency keys are ``frozenset((a, b))``; iterating one follows Python's
    string hash, which changes from process to process. Every place that
    needs ``a`` and ``b`` of a key asks here, so an extraction writes the
    same ``a`` / ``b`` every time (``a < b``).
    """
    a, b = sorted(key)
    return a, b


class MateEdge(BaseModel):
    a: str                          # component Name2
    b: str
    types: list[str]                # e.g. ["CONCENTRIC", "COINCIDENT"]
    axis_point: list[float] | None = None   # world, on the concentric axis
    axis_dir: list[float] | None = None      # world, unit
    # full per-mate geometry (newer extracts; None on graphs from older ones)
    mates: list[MateGeo] | None = None
    # DOF-folder mode: this edge is NOT a 'dof' joint -> weld it fixed at build
    force_fixed: bool = False


# The name an origin mate gives the (sub-)assembly's own origin, planes and
# axes in place of a component (see OriginMates).
ORIGIN = ""


class LimitJoint(BaseModel):
    """A SolidWorks LimitDistance/LimitAngle mate = a real slider/hinge.

    These carry the assembly's actual DOFs (the geometric classifier only sees a
    plain DISTANCE/ANGLE constraint and over-fixes them), so the build uses them
    to override the joint type/axis/limits on the ``a``--``b`` edge.  ``lower``/
    ``upper`` are travel relative to the assembled pose (m or rad)."""
    a: str                          # top-level component Name2
    b: str
    type: str                       # "prismatic" | "revolute"
    axis_point: list[float]
    axis_dir: list[float]
    lower: float
    upper: float
    # full Name2 of the component each side's mated entity belongs to
    # ("Module-1/Slider-1" under top-level ``a`` = "Module-1").  When ``a`` is
    # a sub-assembly the build expands, this says which child the joint moves.
    # None on older extracts.
    a_owner: str | None = None
    b_owner: str | None = None


class DeclaredMimic(BaseModel):
    """A declared joint's ``<mimic>``: it moves as
    ``multiplier * <joint> + offset``.

    ``joint`` is the ``name`` of another declared joint.  ``offset`` is in the
    follower's unit (m for a prismatic joint, rad otherwise), and
    ``multiplier`` in the follower's unit per the master's."""
    model_config = ConfigDict(extra="forbid")
    joint: str = Field(min_length=1)
    multiplier: float = 1.0
    offset: float = 0.0


class DeclaredJoint(LaterKeysModel):
    """A joint the source stated outright, rather than one to infer from mates.

    A CAD joint feature (Inventor/Fusion Assembly Joint), a user edit, or an AI
    agent's proposal.  The build uses its type/axis/limits for the ``parent``--
    ``child`` pair instead of classifying that pair's mates.

    ``axis_dir`` is the direction in which ``child`` moves positively relative
    to ``parent`` (right-handed for rotation).  The build may still root the
    tree the other way round; it then flips the axis so the joint moves the same
    way.  ``lower``/``upper`` are travel from the extracted pose; None keeps the
    build's default range (and is the only valid value for ``continuous``).

    ``effort``/``velocity`` are the actuator limits of URDF's ``<limit>`` and
    ``mimic`` its ``<mimic>``, with the meaning a joint config's ``effort:``,
    ``velocity:`` and ``mimic:`` give them; all three are for a single-DOF
    joint only.  A joint config row that sets one of them wins over the
    declared value, as its ``lower:``/``upper:`` win over the declared range.

    Unknown keys are refused: a misspelt ``soruce`` would otherwise vanish and
    leave the default provenance in its place."""
    model_config = ConfigDict(extra="forbid",
                              json_schema_extra=_DECLARED_JOINT_RULES)
    parent: str                     # component name
    child: str
    type: JointType
    axis_point: Vec3 | None = None  # world, on the joint axis
    axis_dir: Vec3 | None = None    # world, need not be unit length
    lower: float | None = None
    upper: float | None = None
    name: str | None = None
    source: Provenance = "cad"
    # the source's own name for the joint kind (e.g. "INVENTOR_ROTATIONAL"),
    # so a report can say what the CAD called it
    source_type: str | None = None
    # actuator limits: N (N m for a rotation), m/s or rad/s.  None leaves the
    # build's default.
    effort: Annotated[float, Field(gt=0)] | None = None
    velocity: Annotated[float, Field(gt=0)] | None = None
    mimic: DeclaredMimic | None = None

    LATER_KEYS: ClassVar[tuple[str, ...]] = ("effort", "velocity", "mimic")

    @model_validator(mode="after")
    def _check(self):
        if self.parent == self.child:
            raise ValueError(f"joint {self.name!r}: parent and child are both "
                             f"{self.parent!r}")
        given = [k for k in ("effort", "velocity", "mimic")
                 if getattr(self, k) is not None]
        if given and not is_single_dof(self.type):
            raise ValueError(f"joint {self.name!r}: a {self.type} joint has "
                             f"no {'/'.join(given)}; only a single-DOF joint "
                             "does")
        if self.mimic is not None and self.name is not None \
                and self.mimic.joint == self.name:
            raise ValueError(f"joint {self.name!r} mimics itself")
        if is_single_dof(self.type):
            if self.axis_dir is None \
                    or not any(abs(float(x)) > 1e-12 for x in self.axis_dir):
                raise ValueError(f"joint {self.name!r}: a {self.type} joint "
                                 "needs a non-zero 3-vector axis_dir")
        if self.type == "continuous" and (self.lower is not None
                                          or self.upper is not None):
            raise ValueError(f"joint {self.name!r}: a continuous joint has "
                             "no lower/upper")
        if self.lower is not None and self.upper is not None \
                and self.lower > self.upper:
            raise ValueError(f"joint {self.name!r}: lower {self.lower} > "
                             f"upper {self.upper}")
        return self


class SourceInfo(BaseModel):
    """Where a graph came from."""
    model_config = ConfigDict(extra="forbid")
    cad: str                        # e.g. "solidworks", "inventor", "fusion360"
    cad_version: str | None = None
    extractor: str | None = None    # e.g. "sw2robot 0.4.4"


class CoordinateSystemState(BaseModel):
    """A named SolidWorks coordinate system in its document frame.

    ``document_from_frame`` is a row-major 4x4 matrix that maps coordinates
    from this named frame into the owning ``.SLDASM`` document frame.  Using
    one direction everywhere makes an instance frame simply
    ``instance.world @ document_from_frame``.
    """
    name: str
    document_from_frame: list[float]
    # For a frame authored in an ASSEMBLY document: the Name2 of the component
    # whose geometry its origin selection belongs to (IEntity.GetComponent), so
    # a frame drawn on a part's vertex hangs off THAT part's link instead of the
    # root.  None when the frame references the assembly's own origin/planes,
    # when the document is a part (the part IS the owner), or on older extracts.
    owner_component: str | None = None

    def document_from_frame_matrix(self):
        return np.array(self.document_from_frame, float).reshape(4, 4)


class ReferenceAxisState(BaseModel):
    """A named SolidWorks reference axis in its document frame.

    SolidWorks exposes a reference axis as two points.  ``document_point`` is
    one point on that line and ``document_direction`` follows the direction
    convention used by the official SolidWorks URDF Exporter.  A build
    variant's ``axis_reference`` takes its direction, and checks that a
    rotary joint's link origin lies on the line through the point.
    """
    name: str
    document_point: list[float]
    document_direction: list[float]


class OriginMates(BaseModel):
    """The mates of one assembly level to that assembly's own origin, planes
    and axes, as SolidWorks reads them.

    ``edges`` has one :class:`MateEdge` per component with such mates:
    ``a`` is the component, ``b`` is :data:`ORIGIN`, the mates are recorded
    as those between two components are (the origin's entities have no
    owner component).  ``limit_joints`` are the limit mates to the origin,
    one side :data:`ORIGIN`.  A component FIXED in SolidWorks is told by its
    ``fixed`` flag, not by an edge here.  ``unresolved`` names the
    components with a mate to a component the level does not list (the
    source of a mirrored sub-assembly, a part inside a sub-assembly): that
    mate is in no edge here, so the build treats them as it treated
    ``ground``: they can hold the level, but are locked to nothing (see
    :func:`~sw2robot.exporter.instance_tree.origin_unread`).

    Optional: older extracts have none and the build then uses ``ground``
    alone, as before.  ``ground`` is still written alongside, so an older
    sw2robot reads a graph that has it."""
    edges: list[MateEdge] = []
    limit_joints: list[LimitJoint] = []
    unresolved: list[str] = []


class MateEntityRecord(BaseModel):
    """One entity of a mate, as SolidWorks holds it (:class:`MateRecord`)."""
    model_config = ConfigDict(extra="forbid")

    # IMateEntity2.ReferenceType (swMateEntityType_e); None: not read
    reference_type: int | None = None
    # IMateEntity2.ReferenceType2 (swSelectType_e); None: not read, or this
    # SolidWorks has not the member
    reference_type2: int | None = None
    # IMateEntity2.EntityParams, every number SolidWorks gives (8: point,
    # direction, radius, second radius); None: not read
    params: list[float | None] | None = None
    # the reference component's full Name2 as SolidWorks names it; None for
    # the assembly itself (or not read: then ``errors`` says so)
    owner: str | None = None
    # IMateInPlace.MateEntityType (swSelectType_e) of an in-place mate's
    # entity; None for any other mate, or not read
    entity_type: int | None = None
    # member -> what reading it raised; written only when one failed
    errors: dict[str, str] | None = None


class MateRecord(LaterKeysModel):
    """One mate FEATURE of an assembly, as SolidWorks holds it in the
    configuration read, uninterpreted.  No build reads it (``edges`` and
    ``limit_joints`` are what the build uses); it is kept so a later build
    can learn from it without the CAD files being read again.

    A value is None when it was not read, and the record's ``error`` (or an
    entity's ``errors``) says why.  ``definition`` holds every readable
    property the type library gives the definition's interface (and its
    ``Get...Count`` methods), so which members there are depends on the
    SolidWorks version, not on a list in sw2robot."""
    model_config = ConfigDict(extra="forbid")

    name: str                               # IFeature.Name
    type_name: str | None = None            # IFeature.GetTypeName2
    mate_type: int | None = None            # IMate2.Type (swMateType_e)
    mate_type_name: str | None = None       # its name (SW_MATE_TYPES)
    folders: list[str] = []                 # mate folders, outermost first
    suppressed: bool | None = None          # in the configuration read
    error_code: int | None = None           # IFeature.GetErrorCode2
    error_is_warning: bool | None = None    # its [out] warning flag
    alignment: int | None = None            # IMate2.Alignment
    flipped: bool | None = None             # IMate2.Flipped
    can_be_flipped: bool | None = None      # IMate2.CanBeFlipped
    maximum_variation: float | None = None  # IMate2.MaximumVariation
    minimum_variation: float | None = None  # IMate2.MinimumVariation
    entities: list[MateEntityRecord] | None = None
    # IMateInPlace.Component of an in-place mate: the full Name2 of the
    # part made in place; None for any other mate, or not read
    component: str | None = None
    # the interface GetDefinition was read through (the type's in
    # cad_record.MATE_INTERFACES; None when it has none there)
    definition_interface: str | None = None
    # its members as SolidWorks gives them (SI): numbers, bools, strings, a
    # component by its full Name2, a feature as {"feature", "type",
    # "component"}, another object as {"kind": <interface>}, lists of
    # these; None: not read
    definition: dict[str, Any] | None = None
    # the members holding COM objects whose kind could not be told, left
    # out of ``definition``
    definition_left_out: list[str] | None = None
    # what could not be read (the mate itself, or members of it)
    error: str | None = None

    LATER_KEYS: ClassVar[tuple[str, ...]] = (
        "type_name", "mate_type", "mate_type_name", "suppressed",
        "error_code", "error_is_warning", "alignment", "flipped",
        "can_be_flipped", "maximum_variation", "minimum_variation",
        "entities", "definition_interface", "definition",
        "definition_left_out", "error")


class ComponentPatternRecord(LaterKeysModel):
    """A component pattern or mirror component feature of an assembly, as
    SolidWorks holds it: its definition read like a mate's
    (:class:`MateRecord`; a feature it holds as ``{"feature", "type",
    "component"}``, another object as ``{"kind": <interface>}``), the
    components it copies (``seeds``) and those it made (``instances``) by
    full Name2.  None where it does not tell, or the read failed: ``error``
    then."""
    model_config = ConfigDict(extra="forbid")

    name: str                               # IFeature.Name
    type_name: str                          # IFeature.GetTypeName2
    # SeedComponentArray or PatternComponentArray of the definition
    seeds: list[str | None] | None = None
    # the components of its ReferencePattern sub-features ([] for none)
    instances: list[str | None] | None = None
    definition_interface: str | None = None
    definition: dict[str, Any] | None = None
    definition_left_out: list[str] | None = None
    error: str | None = None

    LATER_KEYS: ClassVar[tuple[str, ...]] = (
        "seeds", "instances", "definition_interface", "definition",
        "definition_left_out", "error")


class SubGraph(LaterKeysModel):
    """Internal structure of ONE sub-assembly part file, in ITS OWN frame.

    Stored once per unique .SLDASM path and configuration; every instance of
    that sub-assembly in that configuration reuses it (compose with the
    instance transform).  Lets the build phase expand sub-assemblies whose
    internals actually move."""
    # the configuration these internals were read in.  None on older
    # extracts, which read a file once, in the configuration of whichever
    # instance came first.
    configuration: str | None = None
    components: list[ComponentState] = []
    edges: list[MateEdge] = []
    ground: list[str] = []
    # mates to this sub-assembly's own origin (None on older extracts)
    origin: OriginMates | None = None
    coordinate_systems: list[CoordinateSystemState] = []
    # Named reference axes authored in this sub-assembly document, in its own
    # frame (the add-in names one "<axis> <instance path>"); None when not
    # read (older extracts)
    reference_axes: list[ReferenceAxisState] | None = None
    # LimitDistance/LimitAngle mates authored INSIDE this sub-assembly, in its
    # own frame, ``a``/``b`` naming its children (empty on older extracts)
    limit_joints: list[LimitJoint] = []
    # the mate features and component patterns of this sub-assembly in
    # ``configuration``, as SolidWorks holds them (MateRecord); None when not
    # recorded (older extracts)
    mates: list[MateRecord] | None = None
    component_patterns: list[ComponentPatternRecord] | None = None
    # {GetTypeName2: count} of the features in no table of
    # modelparts.cad_record and not ordinary (planes, origin, sketches,
    # folders, mates, components); "?" for a type that could not be read
    unrecorded_features: dict[str, int] | None = None

    LATER_KEYS: ClassVar[tuple[str, ...]] = (
        "reference_axes", "mates", "component_patterns",
        "unrecorded_features")


class ReadFailure(BaseModel):
    """A read from SolidWorks that failed while the extraction went on (see
    :mod:`sw2robot.exporter.read_failures`)."""
    model_config = ConfigDict(extra="forbid")

    kind: str                       # one of read_failures.KINDS
    part: str | None = None         # the component or file it was read for
    error: str                      # what SolidWorks raised or answered


class GraphState(LaterKeysModel):
    """The raw CAD graph extracted from the assembly (UI/build independent)."""
    schema_version: int = Field(SCHEMA_VERSION, ge=1, strict=True)
    source: SourceInfo | None = None
    robot_name: str
    source_assembly: str
    components: list[ComponentState] = []
    edges: list[MateEdge] = []
    ground: list[str] = []          # components mated to the assembly itself
    # the mates behind ``ground``: which mate to the assembly's origin each
    # component has (None on older extracts, see OriginMates).  Written only
    # when recorded, so an older graph saves as the file it was.
    origin: OriginMates | None = None
    # the component the source says is the robot's base.  None lets the build
    # pick the part most others attach to (a CAD's grounded part is often just
    # whatever sat at the origin); a config `base:` still wins over this.
    base: str | None = None
    assembly_mesh: str | None = None
    # Named coordinate systems authored directly in the top-level assembly.
    # Their transforms are expressed in that assembly document's frame.
    coordinate_systems: list[CoordinateSystemState] = []
    # Named coordinate systems authored inside PART documents, keyed by part
    # path.  A frame drawn in a .SLDPRT belongs to that part unambiguously, so
    # every instance of the part carries it (transform composed with the
    # instance world).  Empty on graphs from older extracts.
    part_coordinate_systems: dict[str, list[CoordinateSystemState]] = {}
    # Named reference axes authored directly in the top-level assembly.  These
    # correspond to the official SolidWorks URDF Exporter's Reference Joint
    # choices and are intentionally separate from mate-derived joint axes.
    reference_axes: list[ReferenceAxisState] = []
    # Named reference axes authored inside PART documents, keyed by part path,
    # in the part's own frame.  Read together with part_coordinate_systems.
    # None when no part is known to have one (not scanned, older extracts).
    part_reference_axes: dict[str, list[ReferenceAxisState]] | None = None
    # Definitive SW2URDF fingerprint: top-level feature name
    # "URDF Export Configuration (vX.Y)". None on older extracts / assemblies
    # not authored with the add-in.
    sw2urdf_marker: str | None = None
    # Raw SW2URDF DataContract XML payload from the marker attribute's
    # "data" parameter. None when unreadable or absent.
    sw2urdf_config_xml: str | None = None
    # The payload names its components by persistent ID; the name stored in
    # one is the component's name when the configuration was saved.  This
    # maps each stored name to the component SolidWorks resolves the PID to
    # now (full nested Name2), so a renamed or replaced component still
    # matches.  Empty on older extracts and when nothing could be resolved.
    sw2urdf_pid_names: dict[str, str] = {}
    # part_path -> internals (newer extracts; empty on graphs from older ones),
    # in the configuration of the file's first instance.  The internals in
    # another configuration an instance references are under
    # ``<part_path>|<configuration>`` (instance_tree.subgraph_key); read
    # them with instance_tree.find_subgraph.
    subassemblies: dict[str, SubGraph] = {}
    # full nested Name2 ("inst-1/child-2/...") -> row-major 4x4 in the ROOT
    # frame, for EVERY component at every depth.  Flexible sub-assembly
    # instances pose their internals differently per instance; expansion
    # prefers these actual worlds over (instance transform x local layout).
    deep_worlds: dict[str, list[float]] = {}
    # full nested Name2 of a nested sub-assembly -> its Solve as mode in the
    # ROOT assembly (SolvingMode).  The assembly that places an instance can
    # set it apart from the default saved in the instance's parent document,
    # and that setting is the one SolidWorks solves with.  Empty on older
    # extracts.
    deep_solving: dict[str, SolvingMode] = {}
    # full nested Name2 -> the RGBA appearance set on that component as the
    # ROOT assembly shows it, None where there is none.  Two instances of one
    # sub-assembly can show one child in different colours, which the child's
    # own record under ``subassemblies`` cannot say.  None on older extracts:
    # the record's ``color`` is used.
    deep_colors: dict[str, Rgba | None] | None = None
    # full nested Name2 of components that are HIDDEN in the assembly --
    # SolidWorks renders (and exports) without them, so the build drops them
    hidden: list[str] = []
    # LimitDistance/LimitAngle mates = the assembly's real sliders/hinges; the
    # build promotes these edges to prismatic/revolute (empty on older extracts)
    limit_joints: list[LimitJoint] = []
    # joints the source declared (see DeclaredJoint); empty on SolidWorks
    # extracts, whose joints are all inferred from `edges`
    joints: list[DeclaredJoint] = []
    # Which CONFIGURATION of the top-level assembly this graph was read from,
    # and every configuration the file offers.  A configuration suppresses
    # components and swaps part variants, so two graphs of one .SLDASM can
    # legitimately differ; recording the choice makes a package say which
    # variant it is, and lets the editor offer the others without SolidWorks.
    # Both empty/None on older extracts.
    configuration: str | None = None
    configurations: list[str] = []
    # Reads from SolidWorks that failed while the extraction went on (see
    # exporter.read_failures); every build reports them.  Written only when
    # there are any, so a graph without failures is the file it was before
    # the field existed (and an older sw2robot ignores the unknown field).
    read_failures: list[ReadFailure] = []
    # the top assembly's mate features and component patterns, as SolidWorks
    # holds them (MateRecord); None when not recorded (another CAD, older
    # extracts).  Each SubGraph has its own.
    mates: list[MateRecord] | None = None
    component_patterns: list[ComponentPatternRecord] | None = None
    # {GetTypeName2: count} of the features in no table of
    # modelparts.cad_record and not ordinary (planes, origin, sketches,
    # folders, mates, components); "?" for a type that could not be read
    unrecorded_features: dict[str, int] | None = None

    LATER_KEYS: ClassVar[tuple[str, ...]] = (
        "part_reference_axes", "mates", "component_patterns",
        "unrecorded_features", "deep_colors")

    # the graph.json this graph was loaded from (None: built in memory), and
    # the part and instance names of the package's saved configurations
    # once read (name_index._saved_names)
    _path: str | None = PrivateAttr(None)
    _saved_names: tuple | None = PrivateAttr(None)

    def __eq__(self, other):
        # where a graph was read from is not part of what it holds
        if not isinstance(other, GraphState):
            return NotImplemented
        return (type(self) is type(other) and self.__dict__ == other.__dict__
                and self.__pydantic_extra__ == other.__pydantic_extra__)

    __hash__ = None

    @model_validator(mode="after")
    def _check_mimics(self):
        check_declared_mimics(self.joints)
        return self

    @model_validator(mode="after")
    def _rigid_worlds(self):
        # a link's place is a rotation and a shift; a mirror or scale belongs
        # in the mesh (see geometry.rigid_placement_error)
        from .geometry import require_rigid_placement
        for component in self.components:
            require_rigid_placement(component.name, component.world)
        for path, sub in self.subassemblies.items():
            document = path.replace("\\", "/").rsplit("/", 1)[-1]
            for component in sub.components:
                require_rigid_placement(f"{document}: {component.name}",
                                        component.world)
        return self

    def save(self, path):
        exclude = {} if self.read_failures else {"read_failures": True}
        if self.origin is None:
            exclude["origin"] = True
        subs = {k: {"origin": True} for k, sub in self.subassemblies.items()
                if sub.origin is None}
        if subs:
            exclude["subassemblies"] = subs
        replace_text(path, self.model_dump_json(
            indent=2, exclude=exclude or None))

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        # a file from before the field existed is version 1, not the current one
        version = data.setdefault("schema_version", 1)
        # bool is an int subclass: `false` must not load as version 0
        if type(version) is not int or version < 1:
            raise ValueError(f"{path}: graph.json schema_version {version!r} "
                             "is not a version number (an integer >= 1)")
        if version > SCHEMA_VERSION:
            raise ValueError(
                f"{path}: graph.json schema_version {version!r} is newer than "
                f"this sw2robot understands ({SCHEMA_VERSION}); upgrade sw2robot")
        if version < 3:
            _urdf_products(data)
        if version < 4:
            _sw_mate_type_names(data)
        data["schema_version"] = SCHEMA_VERSION
        graph = cls.model_validate(data)
        # the file it was read from: the package's other saved configurations
        # are found beside it (name_index.cad_part_names)
        graph._path = os.path.abspath(path)
        return graph


def check_declared_mimics(joints):
    """Refuse a declared ``mimic`` the build could not honour.

    Each ``mimic.joint`` must be the ``name`` of exactly one other declared
    single-DOF joint, and following the masters from any joint must not come
    back to it.

    Parameters
    ----------
    joints : list of DeclaredJoint

    Raises
    ------
    ValueError
        Naming the follower and what is wrong with its master.
    """
    by_name = {}
    for j in joints:
        if j.name is not None:
            by_name.setdefault(j.name, []).append(j)
    master_of = {}
    for j in joints:
        if j.mimic is None:
            continue
        label = j.name or f"{j.parent}--{j.child}"
        target = j.mimic.joint
        found = by_name.get(target, [])
        if not found:
            names = ", ".join(sorted(by_name)) or "none"
            raise ValueError(f"joint {label!r} mimics {target!r}, which names "
                             f"no declared joint (declared names: {names})")
        if len(found) > 1:
            raise ValueError(f"joint {label!r} mimics {target!r}, which "
                             f"{len(found)} declared joints are named")
        if not is_single_dof(found[0].type):
            raise ValueError(f"joint {label!r} mimics {target!r}, a "
                             f"{found[0].type} joint; a mimic needs a "
                             "single-DOF master")
        if j.name is not None:
            master_of[j.name] = target
    from .modelparts.loops import mimic_rings
    for ring in mimic_rings(master_of):
        loop = " -> ".join([*ring, ring[0]])
        raise ValueError(f"declared mimics form a cycle ({loop}); "
                         "one joint on it must move on its own")


def _urdf_products(data):
    """Turn the products of inertia of a graph.json written before version 3
    around, in place: those are SolidWorks' (+int xy dm, as the 9-value
    ``MomentOfInertia`` gives them), where URDF's are -int xy dm (the
    classic add-in negates them too).  The extractor read every tensor that
    way before version 3, so every file of that age needs it."""
    comps = list(data.get("components") or [])
    for sub in (data.get("subassemblies") or {}).values():
        comps += (sub or {}).get("components") or []
    for c in comps:
        t = c.get("sw_inertia")
        if t and len(t) == 6:
            c["sw_inertia"] = [-v if k in _PRODUCTS else v
                               for k, v in enumerate(t)]


def written_by_solidworks(cad):
    """Whether a graph whose ``source.cad`` is ``cad`` was written by the
    SolidWorks extractor (a graph with no ``source`` is one of its older
    files).  Its fields are then what SolidWorks read; a graph another
    source wrote states them itself (a part's ``density`` is the one its
    author chose, not SolidWorks' default for a part with no material).

    Parameters
    ----------
    cad : str | None
        ``graph.source.cad``, None when the graph has no ``source``.

    Returns
    -------
    bool
    """
    return cad in (None, "solidworks")


def _sw_mate_type_names(data):
    """Rename, in place, the mate types of a SolidWorks graph.json written
    before version 4 to the names :data:`SW_MATE_TYPES` gives them.

    The extractor named ``IMate2.Type`` by a table that was right up to 6 and
    off from 7 up (a LOCK mate came out as PROFILECENTER, a coordinate mate as
    LOCK), and wrote a type beyond its table as the number.  Every SolidWorks
    file of that age was named by that one table, so each name maps back to
    the number it stood for.  A graph another source wrote (its ``source.cad``
    not SolidWorks) named its mates itself and is left as it is.

    Parameters
    ----------
    data : dict
        The parsed graph.json, changed in place.
    """
    if not written_by_solidworks((data.get("source") or {}).get("cad")):
        return
    number = {name: k for k, name in _SW_MATE_TYPES_BEFORE_4.items()}
    number.update({str(k): k for k in SW_MATE_TYPES})

    def rename(name):
        k = number.get(name)
        return name if k is None else SW_MATE_TYPES[k]

    edges = list(data.get("edges") or [])
    for sub in (data.get("subassemblies") or {}).values():
        edges += (sub or {}).get("edges") or []
    for e in edges:
        if isinstance(e.get("types"), list):
            e["types"] = [rename(t) for t in e["types"]]
        for m in e.get("mates") or []:
            if "type" in m:
                m["type"] = rename(m["type"])


def graph_json_schema():
    """The JSON Schema of ``graph.json``, as shipped in ``graph.schema.json``."""
    schema = GraphState.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = ("https://github.com/jsk-ros-pkg/solidworks_urdf_exporter2/"
                     f"graph.schema.v{SCHEMA_VERSION}.json")
    return schema
