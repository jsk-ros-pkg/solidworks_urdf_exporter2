"""Names and the data classes of the model: Component, Joint, Port, RobotModel."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from anyascii import anyascii

from ..joint_types import is_movable
from ..jointcfg import ConfigError as _ConfigError
from ..jointref import JointIdentity
from ..mate_relation import (
    mark_limit_mates,
    mate_records,
    own_mirror_plane,
    pair_limits,
)
from ..state import ORIGIN, SW_MATE_TYPES

MATE_TYPES = SW_MATE_TYPES
CONCENTRIC = 1
LOCK = 16
# Two parts whose distances to 'Origin_global' differ by no more than this are a
# tie, so neither is taken as the base from the SW2URDF marker.
SW2URDF_BASE_TIE_TOLERANCE = 1e-5


def safe_name(raw):
    return _ascii_name(anyascii(str(raw)))


def legacy_safe_name(raw):
    """Apply the ASCII-only naming rule used by older exports."""
    return _ascii_name(raw)


def _ascii_name(raw):
    s = re.sub(r"[^0-9A-Za-z_]+", "_", raw)
    s = s.strip("_")
    if not s or s[0].isdigit():
        s = "c_" + s
    return s


def unique_name(base, used, *, case_sensitive=True):
    """Allocate and reserve a name in traversal order.

    Parameters
    ----------
    base : str
        The name to use when it is still free.
    used : set of str
        Names (or case-folded names) already taken; the allocated name is
        added to it.
    case_sensitive : bool, optional
        Compare names as written (the default, so ``Arm_1`` and ``arm_1``
        are distinct link names).  ``False`` compares them case-folded; use
        it only for names that become file names, which collide on a
        case-insensitive file system such as Windows'.

    Returns
    -------
    str
        ``base``, or ``base_2``, ``base_3`` ... for the first free one.
    """
    def key(name):
        return name if case_sensitive else name.casefold()

    name, suffix = base, 2
    while key(name) in used:
        name = f"{base}_{suffix}"
        suffix += 1
    used.add(key(name))
    return name


@dataclass
class Component:
    name: str
    link_name: str
    part_path: str | None
    is_subassembly: bool
    world: np.ndarray            # 4x4 component local->world (assembled pose)
    fixed: bool
    dof: int
    mesh_file: str | None = None
    visual_xyz: list = field(default_factory=lambda: [0, 0, 0])
    visual_rpy: list = field(default_factory=lambda: [0, 0, 0])
    material: str | None = None      # SolidWorks material name
    density: float | None = None     # kg/m^3 from that material
    # the SolidWorks appearance (.p2m under the materials library, e.g.
    # 'metal/aluminum/satin finish aluminum'); what the PBR export keys on
    appearance: str | None = None
    # one RGBA (0..1) for the part when its mesh has no colour, or the
    # appearance set on this component in the assembly it sits in (which the
    # per-part mesh does not carry) -- graph.json ``color``; written as the
    # URDF <visual> <material>
    color: list | None = None
    # the SolidWorks configuration this INSTANCE references.  Two instances of
    # one part file can reference different configurations with different
    # geometry (a length-configured tube: '180cm_shoulder_L120' vs
    # '180cm_wrist_L75') -- sharing one mesh/mass across them renders both as
    # the same variant, so exports must key on (part_path, configuration)
    configuration: str | None = None
    # a sub-assembly's SolidWorks Solve as mode in its parent assembly
    # ("rigid" / "flexible"); recorded in graph.json, None for a part
    solving: str | None = None
    # SolidWorks-native mass properties (part-local frame, SI), preferred over
    # the mesh estimate when present -- see skrobot.utils.inertia.transform_inertial
    sw_mass: float | None = None              # kg
    sw_com: list | None = None                # centre of mass [x,y,z] (m)
    sw_inertia: list | None = None            # (ixx,ixy,ixz,iyy,iyz,izz) about COM
    # True when the user manually overrode mass properties in SolidWorks'
    # "Override Mass Properties" dialog: the sw_mass is then a deliberate value,
    # not the material/geometry default -- so the mass editor must not flag it.
    sw_mass_overridden: bool = False
    # basename(s) of the part file this component's mass properties were taken
    # from because it is a SolidWorks MIRROR COPY that lost its source's
    # per-body materials / mass override -- see exporter.mirror.  Provenance
    # only: the values themselves are already in sw_mass/sw_com/sw_inertia.
    mass_inherited_from: str | None = None
    # name of the EXPANDED sub-assembly instance whose SolidWorks "Override
    # Mass Properties" value this part's sw_mass/sw_inertia were scaled to
    # keep -- see _keep_overridden_mass.  Provenance only, like
    # mass_inherited_from: the scaled values are already in sw_mass/sw_inertia.
    mass_scaled_to: str | None = None
    # the factor _keep_overridden_mass scaled this component's sw_mass and
    # sw_inertia by (1.0 when not scaled).  A sub-assembly kept whole that
    # is weighed again from its parts (_weigh_whole_instances) is scaled by
    # it too, so it keeps its share of the outer override.
    mass_scale: float = 1.0
    # the share of an overridden centre of mass and tensor _keep_overridden_mass
    # gave this component after scaling it, in its own frame:
    # ([dx, dy, dz] m, six tensor components per kg); None when none.  A
    # sub-assembly kept whole that is weighed again from its parts keeps it.
    mass_shift: tuple | None = None
    # what SolidWorks holds of the instance, uninterpreted (graph.json
    # is_pattern_instance / is_mirrored / remaining_dofs; see cad_record);
    # None when not recorded
    cad: dict | None = None
    # the graph's link_name of a component an SW2URDF add-in configuration
    # renamed to one of its own links (``base_link``): the editor reads the
    # component back by it.  None when the link keeps the component's key.
    component_key: str | None = None
    # link_name this component was generated from by reflecting a whole limb
    # through the robot's sagittal plane (config `mirror_limbs:`, see
    # exporter.limb_mirror).  Set only on GENERATED links -- they have no CAD
    # behind them, so nothing downstream should treat them as extracted parts.
    mirrored_from: str | None = None
    # index of the `mirror_limbs:` entry that generated this component (one
    # limb may be mirrored by several entries); None unless mirrored_from is
    mirror_spec: int | None = None
    # the per-axis signs that reflect the source's link frame into this
    # generated link's (limb_mirror); None unless mirrored_from is
    mirror_signs: tuple | None = None
    # a part of an expanded opposite-hand sub-assembly: the per-axis signs
    # of the plane of its own frame it is the reflection of the recorded
    # part through (MassModel.own_reflection); its inertial is reflected by
    # the expansion, its mesh by carry_meshes.  None for every other part
    own_reflection: tuple | None = None
    # set when a per-link density override (config / web editor) should drive
    # the inertial, overriding the SolidWorks-native values
    density_override: bool = False
    # volume (m^3) of the solid behind sw_mass, taken from the SolidWorks
    # mass and material density before a density override replaces the latter
    # (see inertia.solidworks_solid_volume); None when it cannot be derived
    sw_volume: float | None = None
    # the CAD material's density, kept when a density override replaces
    # ``density`` (a mirrored copy with mass rows of its own goes back to it)
    cad_density: float | None = None
    # per-link target mass (kg): the inertial is rescaled to this exact weight
    # (config `masses:` / the web editor), mutually exclusive with a density
    # override -- see skrobot.utils.inertia.rescale_inertial_to_mass
    mass_target: float | None = None
    # set when a config / web-editor `masses:` entry replaced ``mass_target``;
    # ``cad_mass_target`` then keeps the CAD's own target (a robot written in
    # code states it with ``mass=``), which a mirrored copy goes back to
    mass_override: bool = False
    cad_mass_target: float | None = None
    # a complete <inertial> to emit as-is, already in the LINK frame:
    # {'mass': kg, 'com': [x,y,z], 'inertia': (ixx,ixy,ixz,iyy,iyz,izz)}.
    # Set by `sw2urdf_config: sw2urdf_compat` from the add-in's own payload so
    # migrated URDF keeps SW2URDF's physics instead of a mesh estimate.
    inertial_override: dict | None = None
    # the joint config's `inertial:` entry: any of 'mass', 'com' and the six
    # tensor entries 'ixx'..'izz', in the link frame as the URDF writes it.
    # Its fields replace the computed ones last (mass_model.link_inertial).
    inertial_entry: dict | None = None
    # this link holds parts an SW2URDF configuration folds into it: its
    # `masses:` and `inertial:` are those of the whole link, so the URDF
    # writer puts them on the folded <inertial> (share_link_settings)
    folds_parts: bool = False
    # standard hardware (screw/bolt/nut/washer/pin): weld it FIXED to whatever it
    # fastens and never let it be a tree parent -- see is_fastener_part
    is_fastener: bool = False
    # a child of an EXPANDED sub-assembly that is fixed to that sub-assembly's
    # own frame (Fix, or mated to its origin): the part the rest of the unit
    # moves relative to.  When the unit has no mates outside, the tree hangs it
    # from here -- not from whichever child sits nearest -- see _expand_one
    sub_anchor: bool = False
    # one of the parts that hold the whole assembly still: in the ``ground``
    # :func:`~.assemble.from_graph` returns (with the parts held by a
    # grounded sub-assembly), or one of the top level's
    # :func:`~sw2robot.exporter.instance_tree.level_anchors` (mated to the
    # assembly's origin or Fixed in SolidWorks)
    grounded: bool = False
    # the expanded instances whose frame this child is fixed to: its own
    # sub-assembly, and each enclosing one whose frame-fixed child was the
    # sub-assembly this child came from -- see _lock_mate_less_children
    frame_anchor_of: tuple = ()
    # the expanded sub-assemblies this part is Fixed in (SolidWorks' own
    # flag, not a mate to the origin), innermost first: parts that share one
    # cannot move against each other
    fixed_in: tuple = ()
    # the CAD world frame of each of those instances (path -> 4x4), the
    # frame a build keeping the instance whole gives its link
    frame_anchor_worlds: dict = field(default_factory=dict)
    # the parts of an expanded sub-assembly solved as rigid this one is mated
    # to (name -> the pair's own record): the build welds them, and a joints:
    # row that makes the pair move reads this record (row_record)
    welded_over: dict = field(default_factory=dict)
    # the expanded instances this part sits in (path -> the link name the
    # instance had while it was kept whole), set by _expand_one: a joints:
    # row naming one of them keeps the id it has when the instance is kept
    # whole (resolve_directed)
    instance_links: dict = field(default_factory=dict)
    # mass-only: emit <inertial> but no <visual>/<collision>, and lump the
    # inertial into the fixed parent on export (config `mass_only:` / the editor)
    mass_only: bool = False
    # frame-only: emit the link as a bare coordinate frame -- no <visual>, no
    # <collision>, no <inertial>.  For a part that exists in CAD only to carry a
    # frame or an axis (a 'dummy_axis'), whose shape AND weight are fictional.
    # Unlike mass_only this is allowed on a movable link: the point is that the
    # part is not real, so there is no honest mass to keep.
    # (config `frame_only:` / the editor's per-link checkbox)
    frame_only: bool = False
    # a hidden part kept (frame-only) only because visible parts hang on it
    # -- see _hidden_anchors; a config row never asked for it
    hidden_support: bool = False
    # a child of an expanded sub-assembly with nothing that weighs or can be
    # drawn -- see is_bodiless; build_model makes it frame-only when it sits
    # on a fixed joint
    bodiless: bool = False
    # the weight this link carries for parts the build keeps no geometry of:
    # the hidden parts of an expanded sub-assembly (see _carry_hidden_mass),
    # one inertial {'mass', 'com', 'inertia'} in this component's own (mesh)
    # frame, added to its own by mass_model.link_inertial
    carried_mass: dict | None = None
    # the same weight piece by piece, as ``(inertial, owners)``: ``owners``
    # are the full instance paths inside this component the hidden part's
    # mates land on, so expanding this component hands each piece to the
    # part holding it (see _pass_carried_mass); () when nothing says
    carried_pieces: list | None = None
    # a ``name`` for this link's <collision> elements: set on the parts of a
    # build variant's link, so each folded collision still says which part it
    # came from (a Gazebo contact sensor on that part selects them by it)
    collision_name: str | None = None
    # the link's collision geometry from the joint config's ``collision:``
    # (a sw2robot.exporter.collision.LinkCollision); None = the CAD mesh, as
    # the visual.  It never feeds the inertial.
    collision: object | None = None


def make_component(record, *, name, link_name, world, nested=False,
                   sub_anchor=False, hidden_support=False, bodiless=False):
    """The :class:`Component` a graph record becomes in a build.

    Every place that turns an extracted ``ComponentState`` into a build
    component goes through here, so a field the graph gains reaches every
    level alike.

    Parameters
    ----------
    record : ComponentState
        The component's graph record, top-level or inside a sub-assembly.
    name : str
        The component's name in the build: its Name2 at the top level, the
        full nested path (``"leg-1/servo-2"``) for a child of an expanded
        sub-assembly.
    link_name : str
        The link name the build gives it.
    world : numpy.ndarray
        4x4 pose in the root frame.
    nested : bool
        The record is a child of an expanded sub-assembly instance.  Its
        ``fixed`` and ``dof`` then describe how it sits in that
        sub-assembly, not in the robot, so neither is kept: being fixed to
        the sub-assembly's frame is ``sub_anchor`` instead.
    sub_anchor : bool
        The child holds its expanded sub-assembly (see
        :attr:`InstanceView.anchors`).  Only for ``nested``.
    hidden_support : bool
        A hidden part kept, without geometry, because visible parts hang on
        it or the add-in made it a link (see :func:`_hidden_anchors`): it
        has no mesh and becomes ``frame_only`` (in ``sw2urdf_compat`` the
        add-in's inertial then makes it a link with mass, still undrawn).
    bodiless : bool
        The record has nothing that weighs or can be drawn (see
        :func:`is_bodiless`); :func:`_frame_bodiless` decides, once the
        joints are known, whether it becomes ``frame_only``.

    Returns
    -------
    Component
        A new component.
    """
    return Component(
        name=name, link_name=link_name, part_path=record.part_path,
        is_subassembly=record.is_subassembly, world=world,
        fixed=False if nested else record.fixed,
        dof=None if nested else record.dof,
        # a hidden part is not drawn (see hidden_support)
        mesh_file=None if hidden_support else record.mesh_file,
        material=record.material, density=record.density,
        appearance=getattr(record, "appearance", None),
        color=getattr(record, "color", None),
        sw_mass=record.sw_mass, sw_com=record.sw_com,
        sw_inertia=record.sw_inertia,
        sw_mass_overridden=getattr(record, "sw_mass_overridden", False),
        mass_inherited_from=getattr(record, "mass_inherited_from", None),
        mass_target=getattr(record, "mass_target", None),
        mass_only=getattr(record, "mass_only", False),
        frame_only=hidden_support,
        hidden_support=hidden_support,
        bodiless=bodiless,
        sub_anchor=sub_anchor,
        configuration=getattr(record, "configuration", None))


def is_bodiless(record, subgraph):
    """Whether a sub-assembly's child stands for nothing with a body.

    A child with no SolidWorks mass, no mesh and no parts of its own (an
    empty sub-assembly, one whose internals were not extracted, a part that
    holds only sketches or reference geometry) has no shape and no weight:
    SolidWorks weighs it at nothing in the mass of the sub-assembly around
    it.  Expanding that sub-assembly keeps the child as a bare frame (see
    :func:`_frame_bodiless`), so the expanded links weigh what the instance
    kept whole weighs, rather than giving it a made-up inertial.

    Parameters
    ----------
    record : ComponentState
        The component's graph record.
    subgraph : SubGraph or None
        The sub-graph of the file the child instances (see
        :attr:`~.instance_tree.InstanceNode.subgraph`); None for a part, or
        when the graph has none.

    Returns
    -------
    bool
    """
    if record.sw_mass is not None or record.mesh_file:
        return False
    return not (subgraph is not None and subgraph.components)


def _frame_bodiless(comps, joints):
    """Make each bodiless child on a fixed joint a bare frame.

    A child :func:`is_bodiless` flags weighs nothing in SolidWorks.  On a
    fixed joint it becomes ``frame_only``: no inertial, visual or collision.
    One on a movable joint keeps the placeholder inertial, as a simulator
    needs some mass on a moving body.  One the config gives a mass, a
    collision or ``mass_only:`` keeps what it was given, and one that
    carries the weight of hidden parts keeps that weight.

    Parameters
    ----------
    comps : list of Component
        The build's components; changed in place.
    joints : list of Joint
        The tree's joints.
    """
    parent_jtype = {j.child: j.jtype for j in joints}
    framed = []
    for c in comps:
        if (not c.bodiless or c.frame_only or c.mass_only
                or c.mass_target is not None or c.inertial_override
                or getattr(c, "inertial_entry", None)
                or c.collision is not None or c.carried_mass
                or parent_jtype.get(c.link_name) != "fixed"):
            continue
        c.frame_only = True
        framed.append(c.link_name)
    if framed:
        print(f"      {len(framed)} link(s) with no SolidWorks mass, no mesh "
              f"and no parts kept as bare frames: {', '.join(framed)}")


@dataclass
class Joint:
    name: str
    parent: str
    child: str
    jtype: str
    xyz: list = field(default_factory=lambda: [0, 0, 0])
    rpy: list = field(default_factory=lambda: [0, 0, 0])
    axis: list | None = None
    lower: float | None = None
    upper: float | None = None
    # where each end of the range comes from (joint_types.range_origin):
    # {"lower": range_end, "upper": range_end}; None for a joint without a
    # range or one built without the tree (a variant's frozen joint)
    range_origin: dict | None = None
    # a mimic follower whose range ends the build computed (a rack's, a
    # four-bar's: RANGE_COMPUTED): its master's (lower, upper) they were
    # worked out over; couple_mimic_ranges works them out again only when
    # the master's range is no longer that
    computed_over: tuple | None = None
    # a four-bar follower: {driver joint id: loops._LoopSwing}, what the
    # linkage makes of a range of that driver's; couple_mimic_ranges works
    # a computed range out with it rather than with the fitted coupling
    swings: dict | None = field(default=None, repr=False, compare=False)
    # actuator limits: None -> the URDF writer's defaults (effort 10, velocity 3.14)
    effort: float | None = None
    velocity: float | None = None
    # optional URDF joint physics (set via joints.yaml or the editor overlay);
    # each is None when unset so the element is simply omitted:
    #   dynamics    -> <dynamics damping= friction=>
    #   safety      -> <safety_controller soft_lower_limit= soft_upper_limit=
    #                                     k_position= k_velocity=>
    #   calibration -> <calibration rising= falling=>
    dynamics: dict | None = None
    safety: dict | None = None
    calibration: dict | None = None
    mate_types: list = field(default_factory=list)
    # mimic coupling (closed-loop / geared): {joint, multiplier, offset}
    mimic: dict | None = None
    # which of effort / velocity / mimic a source besides joints.yaml (a
    # declared joint, the SW2URDF add-in) states for this joint
    # (jointcfg.over_source); a row says ``mimic: false`` to drop its mimic
    source_stated: tuple = ()
    # debug: the SolidWorks concentric-axis line in WORLD coords (revolute only)
    sw_axis_point: list | None = None
    sw_axis_dir: list | None = None
    # the axis is not what the pair's edge gives a joints.yaml row, so the
    # template writes it (axis_point/axis_dir) to read back the same joint;
    # the point is the joint origin actually used, in WORLD coords
    axis_for_config: bool = False
    config_axis_point: list | None = None
    # human-readable reason from the geometric classifier (template comment)
    geo_note: str | None = None
    # how likely a motor turns this movable joint (review_joint_drives):
    # motor / authored / shaft / hardware / free / unknown, and why
    drive: str | None = None
    drive_note: str | None = None
    # the build turns the axis around when the row's parent and child are
    # swapped (a limit mate's axis, oriented for the child: _oriented_limit),
    # so the joint value keeps its motion without converting the row; see
    # JointsDoc.reverse_row
    axis_follows_child: bool = False
    # a row the build read the other way round to reach the base
    # (_rows_toward_base) with its axis kept: the joint value is the row's
    # turned to -q, and its range and mimic were converted for that
    sense_reversed: bool = False
    # the position in the config's joints: list of the row this joint was
    # built from; None for a joint no row made
    row: int | None = None
    # who the joint is (jointref.JointIdentity): its row's name, or the
    # ends its id is spelt from, in the row's direction -- for a row into an
    # expanded sub-assembly, that sub-assembly's link, not the part the
    # joint binds to; ``name`` is its key.  None for a joint built without
    # build_tree
    identity: JointIdentity | None = None
    # the names a ``mirror_limbs:`` copy was called by before its name
    # followed the source's ``joint_names:`` entry (``<key>__mirrored``):
    # a reference written under one still finds the joint
    # (JointIndex.from_joints)
    former_names: tuple = ()


@dataclass
class Port:
    """An output connection port (robot-compiler / NejiNeji ``to_coords``).

    Emitted as an empty ``dummy_link`` attached by a fixed joint to a tip link.
    ``xyz``/``rpy`` are in ``parent_link``'s frame; the port's +Z should point
    along the outgoing connector axis (robot-compiler auto-aligns on +Z).
    ``parent_link`` holds the component link name; the URDF writer remaps it if
    it is the root (-> ``base_link``)."""
    name: str
    parent_link: str
    xyz: list = field(default_factory=lambda: [0, 0, 0])
    rpy: list = field(default_factory=lambda: [0, 0, 0])
    # optional explicit fixed-joint name; the URDF writer auto-derives one from
    # ``name`` when this is empty.
    joint_name: str = ""
    # a CAD coordinate system's frame (coordinate_system_ports): the
    # instance path of the component that owns it and the frame's own link
    # name, the same whichever sub-assemblies a build expands; empty for
    # any other port
    cad_frame: tuple = ()
    # the position of the joints.yaml ``ports:`` entry it is built from;
    # None for a port no entry gives (a CAD coordinate system's)
    entry: int | None = None


@dataclass
class RobotModel:
    name: str
    components: list
    joints: list
    base_link: str
    detected_edges: list = field(default_factory=list)
    # robot-compiler module interface: output ports + the URDF name the root
    # link is written as (the convention is ``base_link`` = input port).
    ports: list = field(default_factory=list)
    root_link_name: str = "base_link"
    # whether something named the base (the config's `base:`, --base, the
    # graph's `base`, an SW2URDF root or marker) and the build rooted the
    # robot at it; False when choose_base picked the part on its own
    base_named: bool = False
    # closed-loop (four-bar / parallel) data for the runtime-IK relay:
    # {closures:[{link_a,link_b,point,axis}], dependent:[...], independent:[...]}
    loop_closures: dict | None = None
    # link names an SW2URDF config declares as members of their parent link
    # (several loose components per link): the writer lumps them so the URDF
    # has the link granularity the config author intended.
    lumped_links: list = field(default_factory=list)
    # the joint config's `up_axis:` ("y": the CAD frame, "z": turned Z-up)
    up_axis: str = "y"
    # the config's `joint_names:` keyed by joint id (jointref.JointIndex):
    # a key naming a reversed row's pair is moved to the row's id
    joint_names: dict = field(default_factory=dict)
    # instance paths of the components ``exclude:`` removed from the model
    # (top-level ones and parts of expanded sub-assemblies); everything at or
    # below them is absent on purpose
    excluded: list = field(default_factory=list)
    # the link keys of those components: a config entry keyed by one goes
    # with the part, not to a copy sharing its mesh (linkref.LinkIndex)
    excluded_keys: list = field(default_factory=list)
    # instance paths of everything the build leaves out on purpose, whatever
    # the reason (``exclude:``, hidden in SolidWorks); everything at or
    # below them is absent on purpose.  The build fills it as it drops them
    left_out: list = field(default_factory=list)
    # every name a joint config may use for a part of the CAD
    # (``config_part_names``), built or not: an index of this model tells a
    # part the build leaves out from a misspelt name (linkref.model_index)
    cad_names: frozenset | None = None
    # the full name of every instance of the CAD, built or not
    # (``name_index.cad_instance_names``): such a name means that instance,
    # never a part of the same short name inside a sub-assembly
    cad_instances: frozenset | None = None
    # the instances an embedded SW2URDF configuration holds as links of
    # their own (RepresentationPolicy's ``hold``): a build variant keeps
    # them whole as the normal build does
    sw2urdf_hold: frozenset = frozenset()
    # ``(where, ref)``: the config's joint references naming a joint of the
    # normal build that this build does not make because it splits a link
    # (name_index.names_split_joint); a variant reports them
    split_joint_refs: list = field(default_factory=list)


_NOTED_SHADOWED_LEGACY_KEYS = set()


def legacy_link_aliases(comps):
    """Map old ASCII-only link keys of non-ASCII parts to their components.

    Before non-ASCII names were transliterated, ``座標系1-3`` became
    ``c_1_3``.  Such old keys keep resolving to their part.  Parts named in
    ASCII have no alias: their link name never changed.

    An old key that is also the current name of another part cannot be an
    alias -- the current name wins -- and a note says so once, so a config
    written before the change does not silently land on the other part.

    Parameters
    ----------
    comps : list of Component
        The components, in extraction order (the order old suffixes were
        allocated in).

    Returns
    -------
    dict
        ``{old key: Component}`` for the unambiguous old keys.
    """
    current = {}
    for c in comps:
        for name in (c.name, c.link_name):
            current.setdefault(name, c)
    used, aliases = set(), {}
    for comp in comps:
        old = unique_name(legacy_safe_name(comp.name), used)
        if old == comp.link_name or str(comp.name).isascii():
            continue
        owner = current.get(old)
        if owner is None:
            aliases[old] = comp
        elif owner is not comp:
            key = (old, comp.name, owner.name)
            if key not in _NOTED_SHADOWED_LEGACY_KEYS:
                _NOTED_SHADOWED_LEGACY_KEYS.add(key)
                print(f"note: '{old}' was the old link name of part "
                      f"'{comp.name}' (now '{comp.link_name}'), but it is "
                      f"now the link name of part '{owner.name}'; a config "
                      f"key '{old}' refers to '{owner.name}'.  Use "
                      f"'{comp.link_name}' for '{comp.name}'.")
    return aliases


def _note_legacy_link(comp, old):
    if not isinstance(comp, Component):
        return
    noted = getattr(comp, "_noted_legacy_links", None)
    if noted is None:
        noted = comp._noted_legacy_links = set()
    if old not in noted:
        print(f"note: joints.yaml key '{old}' is the old name of link "
              f"'{comp.link_name}'; use '{comp.link_name}'")
        noted.add(old)


def _config_error(message):
    """The ``ConfigError`` for a joint config setting the build cannot apply
    as written: it stops the build instead of being skipped with a warning
    (:mod:`sw2robot.exporter.report` holds what the build decides itself)."""
    return _ConfigError(message)


def level_limits(level):
    """The limit joints of one assembly level (the top-level graph or a
    sub-assembly's sub-graph): those between its parts and those to its
    origin (one side :data:`~..state.ORIGIN`), as its edges name them."""
    from ..instance_tree import _origin_of
    if level is None:
        return []
    out = list(getattr(level, "limit_joints", None) or [])
    origin = _origin_of(level)
    if origin is not None:
        out += origin.limit_joints
    return out


def _name_assembly_owner(mates, e, level):
    """Give the assembly's own plane in a three-part mate an owner the build
    knows (:func:`~..mate_relation.own_mirror_plane`); changes ``mates`` in
    place.

    The first part holding the level (:func:`~..instance_tree.level_anchors`,
    :func:`~..instance_tree.holding_first`) owns it, as both stand still in
    the assembly."""
    if level is None or ORIGIN in (e.a, e.b):
        return
    from ..instance_tree import holding_first, level_anchors
    names = host = None
    for m in mates:
        if m.get("type") not in ("SYMMETRIC", "WIDTH") \
                or len(m.get("owners") or ()) < 3:
            continue
        if names is None:
            names = {c.name for c in level.components}
            host = next(iter(holding_first(level, level_anchors(level))), "")
        m["owners"] = own_mirror_plane(m, lambda o: not any(
            o == n or o.startswith(n + "/") for n in names), host)


def _edge_rec(e, lock_rotation=False, level=None, say=False):
    """MateEdge -> internal adjacency record.

    ``lock_rotation`` applies the CAD's Lock rotation of its concentric
    mates (joint config ``honor_lock_rotation:``, see
    :func:`~.mate_relation.mate_records`).  ``level`` is the assembly level
    the edge belongs to: its limit mates of the pair are marked
    (:func:`~..mate_relation.mark_limit_mates`), so they hold nothing
    whether or not their range is applied.  ``say`` notes a pair whose
    record cannot tell which mate is its limit mate."""
    ax = None
    if e.axis_point and e.axis_dir:
        ax = (np.asarray(e.axis_point, float), np.asarray(e.axis_dir, float))
    mates = mark_limit_mates(
        mate_records(e.mates, lock_rotation),
        pair_limits(level_limits(level), e.a, e.b),
        f"{e.a}--{e.b}" if say else None)
    _name_assembly_owner(mates, e, level)
    return {"types": list(e.types), "axis": ax, "mates": mates,
            "force_fixed": bool(getattr(e, "force_fixed", False))}


# The key that marks a LOCK record the build made (see _lock_record), not one
# read from a LOCK mate in the CAD (see _cad_lock).
_SYNTHETIC_LOCK = "synthetic_lock"


def _lock_record():
    """Adjacency record of a synthetic LOCK between two parts.  It carries a
    mate record, not just a type string, so the global twist solve sees its
    rows."""
    return {"types": ["LOCK"], "axis": None, _SYNTHETIC_LOCK: True,
            "mates": [{"type": "LOCK", "etypes": [], "points": [],
                       "dirs": [], "radii": [], "owners": []}]}


def row_record(adjacency, child, parent, jtype):
    """The record a ``joints:`` row of type ``jtype`` reads for its pair.

    The pair's adjacency record, except for a movable row across two parts
    of a sub-assembly SolidWorks solves as rigid (:attr:`Component.
    welded_over`): the build welds those whatever their mates say, and the
    row reads the pair's own mates instead, as it reads the other mates of
    a pair a CAD LOCK mate holds.

    Parameters
    ----------
    adjacency : dict
        The build's pairs.
    child, parent : Component
        The row's ends.
    jtype : str
        The row's joint type.

    Returns
    -------
    dict
        Empty when the pair has no record.
    """
    rec = adjacency.get(frozenset((child.name, parent.name)), {})
    if is_movable(jtype) and (not rec or rec.get(_SYNTHETIC_LOCK)):
        return child.welded_over.get(parent.name, rec)
    return rec


def _cad_lock(rec):
    """Whether a LOCK mate of the CAD holds a pair (not one the build made).

    Parameters
    ----------
    rec : dict
        The pair's adjacency record.

    Returns
    -------
    bool
    """
    return "LOCK" in (rec.get("types") or []) and not rec.get(_SYNTHETIC_LOCK)
