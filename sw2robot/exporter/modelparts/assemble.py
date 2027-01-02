"""From the graph to the model: from_graph, link overrides and build_model."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, replace

import numpy as np
from skrobot.coordinates.math import matrix_relative

from .. import report as _report
from .. import sectioncfg
from ..geometry import matrix_to_xyz_rpy
from ..inertia import solidworks_solid_volume
from ..instance_tree import InstanceTree, instances_subassembly, level_anchors
from ..joint_types import RANGE_SW2URDF, is_movable
from ..linkref import report_left_out
from ..mass_model import MassModel
from ..mate_relation import classify_edge
from ..name_index import (
    ExcludeList,
    NameIndex,
    cad_instance_names,
    cad_part_names,
    instance_names,
    names_cad_part,
)
from ..namecfg import (
    has_root_link_name,
    name_map,
    names_section,
)
from ..namecfg import root_link_name as root_name_of
from ..representation import (
    RepresentationPolicy,
    held_part_ancestors,
    parts_exposed_by_hold,
)
from ..rigid_groups import lumped_links, sw2urdf_groups
from ..sectioncfg import joint_rows_as_written, joints_section
from ..state import edge_ends
from ..sw2urdf_import import (
    detect_sw2urdf_reference_geometry,
    parse_sw2urdf_payload,
    reconstruct_sw2urdf_config,
    reconstruct_sw2urdf_config_from_payload,
    reconstruct_sw2urdf_config_geometric,
)
from .com_document import _snap_unsolved_mates
from .com_parts import coordinate_system_ports
from .config_tree import (
    _VALID_UP_AXES,
    _mirror_plane_frame,
    _resign_reversed_followers,
    build_tree,
    check_joint_refs,
    check_link_refs,
    check_pattern_refs,
)
from .expand import (
    _expand_subassemblies,
    _hidden_anchors,
    _join_origin,
    _lock_mate_less_children,
    sw2urdf_hidden_links,
)
from .hardware import (
    _library_folder,
    fastener_reason,
    keep_actuated_joints,
    review_joint_drives,
)
from .limits import _attach_limit_joints, _limit_spec, attach_base_held_limits
from .loops import (
    couple_mimic_ranges,
    report_unrepresented_couplings,
    resolve_mimic_masters,
    split_loop_joints,
)
from .mateless import report_unstated_riders
from .records import (
    SW2URDF_BASE_TIE_TOLERANCE,
    Port,
    RobotModel,
    _config_error,
    _edge_rec,
    _frame_bodiless,
    _lock_record,
    make_component,
    safe_name,
)
from .solver import apply_reference_axis_overrides, name_bodies
from .sw2urdf import (
    _apply_sw2urdf_inertials,
    _excluded,
    _joint_type_summary,
    _sw2urdf_claim_rows,
    _sw2urdf_directed_joints,
    _sw2urdf_exposed_carriers,
    _sw2urdf_exposed_rows,
    _sw2urdf_frame_carriers,
    _sw2urdf_frame_components,
    _sw2urdf_joint_end_instances,
    _sw2urdf_merge_directed,
    _sw2urdf_print_mapping,
    _sw2urdf_rebind_expanded,
    _sw2urdf_rigid_mate_riders,
    _sw2urdf_rigid_members,
    _sw2urdf_sanitized_link_names,
)
from .tree import apply_declared_joints, choose_base, resolve_directed, resolve_ports

logger = logging.getLogger(__name__)


def from_graph(graph, exclude=None, expand=None, no_expand=None,
               strict_min_radius_cfg=None,
               force_no_expand=None, use_limit_joints=True,
               fasteners=(None, None), weld_fasteners=True, pkg_dir=None,
               hidden_mass=True, policy=None, base_held_out=None,
               check_carried=False, excluded_out=None,
               excluded_keys_out=None, hidden_links=frozenset(),
               hidden_out=None):
    """GraphState -> (comps, adjacency, ground), applying ``exclude`` and
    expanding sub-assemblies whose internals move (see
    :func:`_expand_subassemblies`).  ``use_limit_joints`` turns the
    LimitDistance/LimitAngle mates -- top-level and inside expanded
    sub-assemblies -- into the slider/hinge on their edge.  ``fasteners``
    is passed to :func:`observed_turning_pairs`.  ``weld_fasteners`` says
    whether the build welds fastener mates fixed, which decides whether a
    hidden fastener can anchor a joint (see :func:`_hidden_anchors`).
    ``pkg_dir`` is the package the meshes are in: the unsolved-mate repair
    reads a part's mesh to tell a copy mated through another feature from
    one whose mate is not solved (see :func:`_warn_unsolved_mates`).
    ``hidden_mass`` counts the weight of an expanded sub-assembly's hidden
    parts, as its SolidWorks mass properties do (see
    :func:`_carry_hidden_mass`).  ``policy`` is the
    :class:`~.representation.RepresentationPolicy` that keeps each
    sub-assembly instance whole or expands it; when it is given,
    ``expand``, ``no_expand``, ``strict_min_radius_cfg`` and
    ``force_no_expand`` are not read. ``base_held_out``
    collects limit mates whose excluded side no mate holds (see
    :func:`_attach_limit_joints`); ``check_carried`` (the tree is
    automatic) carries a limit from an excluded part only onto a joint it
    fits.  ``excluded_out``, a list, receives the instance path of every
    component ``exclude`` removed, ``excluded_keys_out`` its link key.
    ``hidden_links`` are the instance paths the SW2URDF add-in configured as
    links: a hidden one is kept, at any level (see :func:`_hidden_anchors`).
    ``hidden_out``, a list, receives the instance path of every hidden
    component the build drops (top level and inside expanded instances)."""
    exclude = ExcludeList.of(exclude, instance_names(graph))
    if excluded_out is None:
        excluded_out = []
    if excluded_keys_out is None:
        excluded_keys_out = []
    included = []
    for cs in graph.components:
        if _excluded(cs.name, cs.link_name, exclude):
            excluded_out.append(cs.name)
            excluded_keys_out.append(cs.link_name)
        else:
            included.append(cs)
    names = {cs.name for cs in included}
    lock_rotation = policy is not None and policy.lock_rotation
    hidden = names.intersection(getattr(graph, "hidden", None) or [])
    anchors, locks = _hidden_anchors(graph, names, hidden, use_limit_joints,
                                     fasteners=fasteners,
                                     weld_fasteners=weld_fasteners,
                                     lock_rotation=lock_rotation,
                                     links=sw2urdf_hidden_links(hidden_links))
    if hidden:
        print(f"      excluding {len(hidden - anchors)} hidden top-level components, "
              f"keeping {len(anchors)} as frame-only joint anchors")
    comps = []
    for cs in included:
        if cs.name in hidden and cs.name not in anchors:
            if hidden_out is not None:
                hidden_out.append(cs.name)
            continue
        comps.append(make_component(
            cs, name=cs.name, link_name=cs.link_name,
            world=cs.world_matrix(), hidden_support=cs.name in anchors))
    names = {c.name for c in comps}
    adjacency = {}
    # edges of excluded parts: a limit mate on one is carried to the kept part
    # that holds it (see _attach_limit_joints)
    dropped = {}
    for e in graph.edges:
        if e.a not in names or e.b not in names:
            if exclude:
                dropped[frozenset((e.a, e.b))] = _edge_rec(
                    e, lock_rotation, graph)
            continue
        adjacency[frozenset((e.a, e.b))] = _edge_rec(e, lock_rotation,
                                                     graph, say=True)
    for pair in locks:
        adjacency.setdefault(pair, _lock_record())
    ground = {g for g in graph.ground if g in names}
    # the parts that hold the assembly in place, also those Fixed in
    # SolidWorks that ``ground`` may leave out: the idle-spinner rule must
    # not take one for a part that only spins (see Component.grounded)
    anchors = set(level_anchors(graph)) & names
    origin_limits = []
    if getattr(graph, "origin", None) is not None:
        # the assembly's origin as a body of its own (see _join_origin); its
        # mates are in the top-level frame, which is the world
        # a part tied to the origin only by a mate that was not read is in
        # ``ground`` as before, and, as before, locked to nothing
        _host, origin_limits, _unread = _join_origin(
            graph, adjacency, {n: n for n in names},
            {c.name: c.world for c in comps},
            lambda e, host: _edge_rec(e, lock_rotation, graph, say=True))
        ground = set(level_anchors(graph)) & names
    name_bodies(adjacency, [_fixed_parts(graph)])
    _snap_unsolved_mates(comps, adjacency, pkg_dir=pkg_dir)
    limit_specs = []
    left_out, emptied = [], []
    comps, adjacency, ground = _expand_subassemblies(
        graph, comps, adjacency, ground, expand=expand, no_expand=no_expand,
        force_no_expand=force_no_expand, min_radius=strict_min_radius_cfg,
        use_limit_joints=use_limit_joints, limit_specs=limit_specs,
        fasteners=fasteners, weld_fasteners=weld_fasteners,
        hidden_mass=hidden_mass, policy=policy, exclude=exclude,
        left_out=left_out, whole_out=emptied, hidden_links=hidden_links,
        hidden_out=hidden_out)
    # the parts taken out of the instances kept whole (see parts_left_out)
    excluded_out.extend(n.path for n in left_out)
    excluded_keys_out.extend(n.link_name or n.link_stem for n in left_out)
    if exclude:
        # Apply `exclude` AGAIN after expansion: the filter at the top of this
        # function only sees top-level graph.components, so a part excluded from
        # INSIDE an expanded sub-assembly (e.g. the editor's Delete on a
        # palm_1__* child) would otherwise be spliced back in here.  Prune the
        # matching components and any adjacency edge / ground entry that
        # referenced them.
        # An instance kept whole whose every part is taken out goes too.
        keep = {c.name for c in comps
                if not _excluded(c.name, c.link_name, exclude)
                and c.name not in emptied}
        excluded_out.extend(c.name for c in comps if c.name not in keep)
        excluded_keys_out.extend(c.link_name for c in comps
                                 if c.name not in keep)
        comps = [c for c in comps if c.name in keep]
        dropped.update({k: v for k, v in adjacency.items()
                        if not all(n in keep for n in k)})
        adjacency = {k: v for k, v in adjacency.items()
                     if all(n in keep for n in k)}
        ground = {g for g in ground if g in keep}
    # SolidWorks LimitDistance/LimitAngle mates ARE the assembly's real DOFs:
    # promote their edges to prismatic/revolute with the CAD axis + travel,
    # overriding the (over-constrained) geometric classification.  Only now,
    # after every expansion, is it known which part each side landed on.
    if use_limit_joints:
        limit_specs = [_limit_spec(lj) for lj in
                       [*(getattr(graph, "limit_joints", None) or []),
                        *origin_limits]] + limit_specs
        n_lim = _attach_limit_joints(
            comps, adjacency, limit_specs, dropped=dropped,
            base_held_out=base_held_out,
            fixed={cs.name for cs in graph.components if cs.fixed},
            check_carried=check_carried)
        if n_lim:
            print(f"      limit-mate joints: {n_lim} "
                  f"(SolidWorks sliders/hinges)")
    _lock_mate_less_children(comps, adjacency, ground)
    _report_unused_excludes(graph, exclude)
    name_bodies(adjacency, [_fixed_parts(graph)])
    for c in comps:
        c.grounded = c.name in ground or c.name in anchors
    return comps, adjacency, ground


def _fixed_parts(graph):
    """The names of the top-level parts Fixed in SolidWorks: none moves
    against another."""
    return [cs.name for cs in graph.components if cs.fixed]


def _report_unused_excludes(graph, exclude):
    """Report each ``exclude:`` entry that names no part of the CAD graph.

    An entry that is the full name of an instance names it by definition;
    a part-of-a-name entry names a part when an instance's path or link
    name, at any depth, holds it (:func:`instance_names`).
    """
    if not exclude.partial:
        return
    names = instance_names(graph)
    for entry in exclude.partial:
        if not any(ExcludeList(partial=(entry,)).names(n) for n in names):
            _report.note(
                "cad", f"exclude: entry {entry!r} names no part of the "
                "assembly; nothing is excluded by it", subject=entry)


# ====================================================================
# Build (no SolidWorks): GraphState + config -> RobotModel
# ====================================================================

def _forget_source_mass(c):
    """Clear the mass settings a mirrored copy ``c`` took over with its
    source's fields, back to what the CAD gives; the settings that hold
    for it are applied again from :func:`~..link_settings.effective_link_settings`."""
    if c.density_override:
        c.density = c.cad_density
    c.density_override = False
    if c.mass_override:
        c.mass_target = c.cad_mass_target
    c.mass_override = False
    c.inertial_entry = None
    c.mass_only = False


def _set_density(c, v):
    """Give component ``c`` the density ``v``, keeping what the CAD's gives
    (its density and the solid's volume) for the mass."""
    # the solid's volume is SolidWorks mass / SolidWorks density, so take it
    # while ``density`` is still the CAD material's (once: a second pass
    # sees the overridden density)
    if not c.density_override:
        c.cad_density = c.density
        if c.sw_volume is None:
            c.sw_volume = solidworks_solid_volume(c)
    c.density = float(v)


def _set_mass_target(c, m):
    """Give component ``c`` the config's target mass ``m``, keeping the
    CAD's own target (once: a second pass sees the overridden one)."""
    if not c.mass_override:
        c.cad_mass_target = c.mass_target
    c.mass_override = True
    c.mass_target = m


def _apply_mass_settings(c, settings, parse_inertial_entry):
    """Put the mass settings of ``settings`` (``{section: (value, origin)}``,
    the settings that hold, as link_settings decides them) on component
    ``c``."""
    key = c.link_name
    if sectioncfg.DENSITIES in settings:
        _set_density(c, settings[sectioncfg.DENSITIES][0])
        # explicit density => mass is this density x the solid's
        # volume, not the SolidWorks value computed with the CAD
        # material (see urdf_writer._inertial_xml)
        c.density_override = True
    if sectioncfg.MASSES in settings:
        # a target mass rescales the inertial to an exact weight (consumed
        # in urdf_writer._inertial_xml)
        v = settings[sectioncfg.MASSES][0]
        try:
            m = float(v)
        except (TypeError, ValueError):
            raise _config_error(
                f"masses: '{key}' -> {v!r} is not a number") from None
        if not (m > 0):
            raise _config_error(f"masses: '{key}' -> {m} is not positive")
        _set_mass_target(c, m)
    if sectioncfg.INERTIAL in settings:
        # the mass editor's fields replace the computed ones in
        # mass_model.link_inertial
        c.inertial_entry = parse_inertial_entry(
            key, settings[sectioncfg.INERTIAL][0])
    if sectioncfg.MASS_ONLY in settings:
        # keep the weight, drop the geometry; the only-fixed check happens
        # in build_model, once the tree is known
        c.mass_only = True


def apply_link_overrides(comps, config, warn=True, index=None, moving=()):
    """Apply the per-link config overrides to ``comps``.

    The sections are ``densities:``, ``masses:``, ``inertial:``,
    ``mass_only:``,
    ``frame_only:`` and ``collision:``.  Each key resolves to one link
    through :class:`~.linkref.LinkIndex`, as ``colors:`` does: the link's
    key, its SolidWorks name, an old key, its URDF name or the mesh only it
    uses.  A key naming several links (a shared mesh) or a part inside a
    link applies to none, with a warning.

    Factored out because it runs TWICE: once over the extracted components,
    and again over the links ``mirror_limbs`` generates, which do not exist
    yet on the first pass.  Without the second pass a mass or a frame-only
    tick the web editor writes for a generated link is accepted and silently
    does nothing -- the editor cannot tell a generated link from a real one.

    Parameters
    ----------
    comps : list of Component
        The components to set.
    config : dict or None
        The joint config.
    warn : bool
        Print the notes and warnings; False on the second pass, where most
        keys name a link set on the first.
    index : LinkIndex, optional
        The index the keys resolve in; a key resolving to a link not in
        ``comps`` is skipped.  Default: an index of ``comps`` alone, which
        knows no URDF names.
    moving : collection of str, optional
        The links a ``mass_only:`` row does not hold on
        (:func:`~..link_settings.moving_links`); empty before the tree is
        known, when :func:`clear_movable_mass_only` checks it afterwards.
    """
    from ..linkref import component_index

    report = print if warn else None

    def warn_(msg):
        if warn:
            print(msg)

    if index is None:
        index = component_index(comps)
    # which setting holds for each link, a mirrored copy's own rows against
    # what holds on its source included, is decided by link_settings alone
    from ..link_settings import (
        COLLISION,
        effective_link_settings,
        ignored_link_rows,
        resolved_link_rows,
    )
    from ..mass_model import parse_inertial_entry
    rows = resolved_link_rows(config, index, report=report)
    for c in comps:
        source = getattr(c, "mirrored_from", None)
        signs = getattr(c, "mirror_signs", None)
        settings = effective_link_settings(rows, c.link_name, source, moving,
                                           signs)
        if source is not None:
            _forget_source_mass(c)
        _apply_mass_settings(c, settings, parse_inertial_entry)
        lost = ignored_link_rows(rows, c.link_name, source, moving, signs)
        if sectioncfg.DENSITIES in lost:
            # a density that does not hold does not weigh the link (no
            # density_override), but the link's provenance stamp has always
            # recorded it; kept so a URDF exports byte for byte as before
            _set_density(c, rows[sectioncfg.DENSITIES][c.link_name])
        if lost.get(sectioncfg.MASSES) == sectioncfg.INERTIAL:
            print(f"      WARNING: link '{c.link_name}' has both an "
                  f"`inertial:` and a `masses:` entry; `inertial:` wins and "
                  f"the `masses:` entry "
                  f"({rows[sectioncfg.MASSES][c.link_name]}) is ignored")
        # frame-only links: a CAD-only part (dummy axis / locator) whose
        # shape and weight are both fictional -- keep the frame, drop
        # everything else (no member of the mass group holds beside it).
        # No only-fixed check, a dummy part is just as fictional when it
        # sits on a revolute joint.
        if sectioncfg.FRAME_ONLY in settings:
            c.frame_only = True
        # per-link collision geometry (`collision:`, a malformed entry
        # raised in resolved_link_rows); a copy holds its source's,
        # reflected, unless it has its own or drops its geometry
        if COLLISION in settings:
            c.collision = settings[COLLISION][0]
        elif source is not None:
            c.collision = None


def share_link_settings(model):
    """Let the per-link settings of a link of several parts hold for all
    of them.

    An SW2URDF configuration may name several parts for one link; the
    build makes a link of each and the URDF writer folds the others
    (``model.lumped_links``) into the link's own.  The config's per-link
    sections name the link, which :func:`apply_link_overrides` put on its
    own part only.  Here each folded part takes them over where it has no
    entry of its own: its density, frame-only and mass-only ticks and its
    collision (the link's primitives and ``file`` mesh stay on the link's
    own part, once).  A target mass and an ``inertial:`` entry are those of
    the whole link: the link is marked (``folds_parts``) and the URDF
    writer puts them on the folded ``<inertial>``.

    Parameters
    ----------
    model : RobotModel
        Changed in place.
    """
    from ..collision import MODE_FILE, MODE_NONE, LinkCollision
    from ..rigid_groups import lumped_holders

    by_ln = {c.link_name: c for c in model.components}
    for rider, holder in lumped_holders(model).items():
        part, link = by_ln.get(rider), by_ln.get(holder)
        if part is None or link is None or part is link:
            continue
        link.folds_parts = True
        if link.frame_only and not part.frame_only:
            part.frame_only = True
            part.mass_target = None
            part.mass_only = False
        if link.mass_only and not part.frame_only:
            part.mass_only = True
        if link.density_override and not part.density_override:
            if part.sw_volume is None:
                part.sw_volume = solidworks_solid_volume(part)
            part.cad_density = part.density
            part.density = link.density
            part.density_override = True
        if (link.collision is not None and part.collision is None
                and not (part.frame_only or part.mass_only)):
            source = link.collision.emits_source and (
                link.collision.mode != MODE_FILE)
            part.collision = LinkCollision(
                mode=link.collision.mode if source else MODE_NONE,
                coacd=link.collision.coacd if source else None)


def _config_link_index(comps, config, base_link, root_link_name,
                       excluded=(), cad_names=None, cad_instances=None):
    """The :class:`~.linkref.LinkIndex` of ``comps`` with their URDF names.

    Parameters
    ----------
    comps : list of Component
    config : dict or None
        The joint config (its ``link_names:``).
    base_link : str
        The root component's link name.
    root_link_name : str
        The root link's emitted name; empty keeps ``base_link``.
    excluded : iterable of str, optional
        The names and keys of the parts ``exclude:`` removed.
    cad_names : set of str, optional
        :func:`~.name_index.cad_part_names` of the graph, so that a key
        naming a part this build leaves out is told from a misspelt one.
    cad_instances : set of str, optional
        :func:`~.name_index.cad_instance_names` of the graph.

    Returns
    -------
    LinkIndex
    """
    from ..linkref import component_index
    from ..names import component_output_names

    outputs = component_output_names(
        comps, base_link, root_link_name or base_link,
        name_map(config, "link_names"), cad_instances, excluded, cad_names)
    index = component_index(comps, outputs, excluded=excluded,
                            cad_names=cad_names,
                            cad_instances=cad_instances,
                            mirror_specs=(config or {}).get("mirror_limbs"))
    # the copies mirror_limbs: makes are not built yet: a row naming one
    # is applied once they are (build_mirror_limbs), not absent
    index.copies_pending = True
    return index


def _check_cad_settings_recorded(graph, config):
    """Refuse a CAD-setting switch the graph has nothing to apply from.

    ``honor_solve_as_rigid:`` reads each sub-assembly's recorded Solve as
    mode and ``honor_lock_rotation:`` each concentric mate's recorded Lock
    rotation.  A graph extracted before they were recorded (or by an
    extractor that does not record them) has none: turning the switch on
    would change nothing while looking applied, so the build stops and
    asks for a re-extraction.  When only some are missing (SolidWorks did
    not say for those), the build notes them and reads them as flexible /
    free to turn.

    Parameters
    ----------
    graph : GraphState
        The extracted graph.
    config : dict or None
        The joint config.

    Raises
    ------
    ConfigError
        When a switch is on and the graph records the setting nowhere.
    """
    from ..jointcfg import HONOR_LOCK_ROTATION, HONOR_SOLVE_AS_RIGID, honors

    levels = [graph, *(getattr(graph, "subassemblies", None) or {}).values()]
    checks = []
    if honors(config, HONOR_SOLVE_AS_RIGID):
        checks.append((HONOR_SOLVE_AS_RIGID, "sub-assembly's Solve as mode",
                       "sub-assemblies", "read as flexible",
                       [cs.solving for level in levels
                        for cs in level.components if cs.is_subassembly]))
    if honors(config, HONOR_LOCK_ROTATION):
        checks.append((HONOR_LOCK_ROTATION,
                       "concentric mate's Lock rotation",
                       "concentric mates", "read as free to turn",
                       [m.lock_rotation for level in levels
                        for e in level.edges for m in e.mates or ()
                        if m.type == "CONCENTRIC"]))
    for key, what, plural, unknown, values in checks:
        missing = sum(v is None for v in values)
        if values and missing == len(values):
            raise _config_error(
                f"{key}: graph.json records no {what} (it was extracted "
                "before sw2robot recorded it, or by an extractor that does "
                "not); re-extract the assembly, or remove the setting")
        if missing:
            _report.note("cad", f"{key}: {missing} of {len(values)} "
                         f"{plural} have no recorded setting; {unknown}",
                         subject=key)


@dataclass(frozen=True)
class Sw2urdfSource:
    """What the SW2URDF add-in's configuration decides for one build.

    ``cfg`` is None when the build does not follow an add-in configuration
    (``sw2urdf_config: off``, none found, or none reconstructed); the other
    fields then hold their empty values.

    Attributes
    ----------
    mode : str
        ``auto``, ``off``, ``require`` or ``sw2urdf_compat``.
    compat : bool
        ``mode`` is ``sw2urdf_compat``.
    marker : str or None
        The graph's SW2URDF marker.
    cfg : dict or None
        The reconstructed configuration.
    link_names : dict or None
        Component name -> the link name the configuration gives it.
    hold : set or None
        The instances its links keep whole.
    opened : set
        Instances expanded to expose a part an SW2URDF link names.
    exposed_riders : dict
        Exposed part path -> main component of the SW2URDF link it rides.
    unplaced : list
        Exposed parts no link of their sub-assembly places.
    addin_names : dict
        With ``mode`` ``off``: component name -> the link name of the
        add-in's configuration the build does not follow
        (:func:`~..sectioncfg.addin_parts`).
    """

    mode: str
    compat: bool
    marker: str | None
    cfg: dict | None = None
    link_names: dict | None = None
    hold: set | None = None
    opened: set = field(default_factory=set)
    exposed_riders: dict = field(default_factory=dict)
    unplaced: list = field(default_factory=list)
    addin_names: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RootSettings:
    """The joint config's settings of the root link.

    Attributes
    ----------
    rpy, xyz : list or None
        ``root_rpy:`` / ``root_xyz:``.
    z_offset : float
        ``root_z_offset:``.
    link_name : str
        The root link's emitted name; empty keeps the component's own.
    """

    rpy: list | None = None
    xyz: list | None = None
    z_offset: float = 0.0
    link_name: str = "base_link"


def sw2urdf_mode(config):
    """The ``sw2urdf_config:`` mode of ``config``.

    Parameters
    ----------
    config : dict or None

    Returns
    -------
    tuple of (str, bool)
        The mode, and whether it is ``sw2urdf_compat``.

    Raises
    ------
    ConfigError
        When the value is none of the modes.
    """
    sw2_mode = "auto"
    if config and config.get("sw2urdf_config") is not None:
        sw2_mode = str(config.get("sw2urdf_config")).strip().lower() or "auto"
    # YAML reads a bare `off:` as the boolean False (and `on:`/`yes:` as True),
    # so `sw2urdf_config: off` -- the spelling the generated joints.yaml
    # documents -- arrived here as 'false', was rejected as unknown, and the
    # embedded config stayed applied.
    sw2_mode = {"false": "off", "true": "auto"}.get(sw2_mode, sw2_mode)
    if sw2_mode not in ("auto", "off", "require", "sw2urdf_compat"):
        raise _config_error(
            f"sw2urdf_config: {sw2_mode!r} is not one of auto, off, require, "
            "sw2urdf_compat")
    # 'sw2urdf_compat' migrates the add-in's OWN output: it only has meaning
    # payload route (the other routes reconstruct from geometry and have no
    # authored sign or inertial to copy), so it implies 'require'.
    return sw2_mode, sw2_mode == "sw2urdf_compat"


def _reconstruct_sw2urdf(graph, config, sw2_mode, sw2_compat, sw2_marker):
    """The add-in's configuration, by the first route that rebuilds it.

    Tries the embedded payload, then the names of the reference geometry,
    then (with a marker) its geometry alone.

    Returns
    -------
    tuple of (dict or None, str or None)
        The configuration and the route (``payload``, ``name``,
        ``geometric``); ``(None, None)`` when no route did, or the mode is
        ``off``.

    Raises
    ------
    RuntimeError
        When ``sw2urdf_compat`` has no payload to follow.
    """
    sw2_payload_xml = str(
        getattr(graph, "sw2urdf_config_xml", "") or "").strip() or None
    sw2cfg = None
    sw2_route = None
    if sw2_compat and not sw2_payload_xml:
        raise RuntimeError(
            "sw2urdf_config=sw2urdf_compat needs the add-in's embedded configuration "
            "payload, and this graph.json carries none -- re-extract the "
            "assembly, or use 'auto' to reconstruct from the reference geometry")
    if sw2_mode != "off":
        if sw2_payload_xml:
            payload = parse_sw2urdf_payload(sw2_payload_xml)
            if payload is not None:
                payload_tree = InstanceTree(graph, pose_roots=False)
                sw2cfg = reconstruct_sw2urdf_config_from_payload(
                    payload,
                    graph.components,
                    graph.coordinate_systems,
                    graph.reference_axes,
                    subassemblies=getattr(graph, "subassemblies", None),
                    compat=sw2_compat,
                    pid_names=getattr(graph, "sw2urdf_pid_names", None),
                    part_coordinate_systems=getattr(
                        graph, "part_coordinate_systems", None),
                    part_reference_axes=getattr(
                        graph, "part_reference_axes", None),
                    tree=payload_tree,
                    keep_whole=_sw2urdf_joint_end_instances(
                        payload_tree, joints_section(config), payload),
                )
            if sw2cfg is not None:
                sw2_route = "payload"
            elif sw2_compat:
                raise RuntimeError(
                    "sw2urdf_config=sw2urdf_compat but the embedded SW2URDF "
                    "could not be reconstructed (see the warnings above); the "
                    "other routes cannot reproduce the add-in's own output")
            else:
                print("      !!! SW2URDF payload route failed; "
                      "trying other routes")
    if sw2_mode != "off" and sw2cfg is None:
        sw2cfg = reconstruct_sw2urdf_config(
            graph.components,
            graph.coordinate_systems,
            graph.reference_axes,
            graph.edges,
            graph.ground,
        )
        if sw2cfg is not None:
            sw2_route = "name"
        if sw2cfg is None and sw2_marker is not None:
            print("      !!! SW2URDF marker found; name route failed, "
                  "trying geometric reconstruction")
            sw2cfg = reconstruct_sw2urdf_config_geometric(
                graph.components,
                graph.coordinate_systems,
                graph.reference_axes,
                graph.edges,
                graph.ground,
            )
            if sw2cfg is not None:
                sw2_route = "geometric"
    return sw2cfg, sw2_route


def _sw2urdf_link_layout(graph, sw2cfg):
    """The instances the add-in's links keep whole, those expanded to
    expose a part one names, the parts that exposes, and the link name of
    each component.

    Returns
    -------
    tuple of (set, set, list, dict)

    Raises
    ------
    ValueError
        When the link names cannot be made valid
        (:func:`_sw2urdf_sanitized_link_names`).
    """
    hold = set()
    for group in sw2urdf_groups(sw2cfg):
        hold.update(group.members)
    held_tree = InstanceTree(graph)
    exposed = parts_exposed_by_hold(held_tree, hold)
    opened = held_part_ancestors(held_tree, hold)
    link_names = _sw2urdf_sanitized_link_names(
        sw2cfg, graph.components, opened=opened,
        exposed={node.path: node.link_name for node in exposed
                 if node.link_name})
    return hold, opened, exposed, link_names


def _addin_link_names(graph, config, marker):
    """Component name -> the link name the add-in's configuration gives it,
    for a build with ``sw2urdf_config: off``, which does not follow it.

    The joints.yaml an add-in build wrote names its rows by these names;
    with them the rows bind to the same parts as when the configuration is
    followed (:func:`~..sectioncfg.addin_parts`).

    Returns
    -------
    dict
        Empty when the graph has no add-in configuration.
    """
    sw2cfg, _ = _reconstruct_sw2urdf(graph, config, "auto", False, marker)
    if sw2cfg is None:
        return {}
    try:
        return _sw2urdf_link_layout(graph, sw2cfg)[3]
    except ValueError as e:
        # the build follows no add-in configuration here: it goes on, and
        # a row naming an add-in link is refused as naming nothing
        print("      WARN: sw2urdf_config: off: the add-in's link names "
              f"cannot be read ({e!r}); joints: rows naming them do not "
              "bind")
        return {}


def sw2urdf_source(graph, config):
    """What the add-in's configuration decides for this build.

    Reconstructs it (:func:`_reconstruct_sw2urdf`), then works out the
    sub-assemblies its links keep whole and the link name of each
    component.  A configuration whose link names cannot be made valid is
    dropped (normal mate inference) unless the mode requires it.

    Parameters
    ----------
    graph : GraphState
    config : dict or None

    Returns
    -------
    Sw2urdfSource

    Raises
    ------
    ConfigError, RuntimeError
        A bad mode, or a required configuration that cannot be followed.
    """
    sw2_mode, sw2_compat = sw2urdf_mode(config)
    sw2_present = detect_sw2urdf_reference_geometry(
        graph.components,
        graph.coordinate_systems,
        graph.reference_axes,
    )
    sw2_marker = str(getattr(graph, "sw2urdf_marker", "") or "").strip() or None
    none = Sw2urdfSource(mode=sw2_mode, compat=sw2_compat, marker=sw2_marker)
    if sw2_mode == "off":
        return replace(
            none, addin_names=_addin_link_names(graph, config, sw2_marker))
    sw2cfg, sw2_route = _reconstruct_sw2urdf(graph, config, sw2_mode,
                                             sw2_compat, sw2_marker)
    # post-processing runs for whichever route produced the mapping
    if sw2cfg is None:
        if sw2_mode == "require":
            if sw2_marker is not None:
                raise RuntimeError(
                    "sw2urdf_config=require but the embedded SW2URDF "
                    "mapping could not be reconstructed by any route")
            raise RuntimeError(
                "sw2urdf_config=require but embedded SW2URDF mapping "
                "could not be reconstructed")
        if sw2_marker is not None:
            print("      !!! SW2URDF marker found but reconstruction "
                  "failed in every applicable route; falling back to "
                  "normal mate inference")
        elif sw2_present:
            print("      !!! SW2URDF config detected but reconstruction "
                  "failed; falling back to normal mate inference")
        return none
    try:
        sw2_force_no_expand, sw2_opened, exposed, sw2_link_names = (
            _sw2urdf_link_layout(graph, sw2cfg))
    except ValueError as e:
        if sw2_mode in ("require", "sw2urdf_compat"):
            raise RuntimeError(
                f"sw2urdf_config={sw2_mode} but " + str(e)) from e
        logger.warning("      !!! SW2URDF config warning: "
              f"{e}; falling back to normal mate inference")
        return none
    _sw2urdf_print_mapping(sw2cfg, route=sw2_route or "name")
    sw2_exposed_riders, sw2_unplaced = _sw2urdf_exposed_carriers(
        sw2cfg, exposed)
    if sw2_exposed_riders:
        print("      !!! SW2URDF config: expanding sub-assemblies "
              "for the parts SW2URDF links name inside them "
              "exposes parts no SW2URDF link lists; each rides, "
              "fixed where it sits, the link that holds the rest "
              "of its sub-assembly: "
              + ", ".join(f"{path!r} -> "
                          f"{sw2cfg['links'][main]['link_name']!r}"
                          for path, main
                          in sw2_exposed_riders.items()))
    return Sw2urdfSource(mode=sw2_mode, compat=sw2_compat, marker=sw2_marker,
                         cfg=sw2cfg, link_names=sw2_link_names,
                         hold=sw2_force_no_expand, opened=sw2_opened,
                         exposed_riders=sw2_exposed_riders,
                         unplaced=sw2_unplaced)


def representation_policy(graph, config, variant_modes, hold):
    """Which sub-assemblies are kept whole.

    The config's `expand:` / `no_expand:`, the SW2URDF links held (``hold``),
    and otherwise whether anything inside moves.  `strict_min_radius:`
    (metres) moves the fastener/bearing cut-off that welds a small free axis
    inside a sub-assembly.  A robot built from hobby servos needs it: the
    default 3 mm reads their 2.4 mm horn boss as a screw.  Prints which of
    the user's entries the SW2URDF hold overrides.

    Returns
    -------
    RepresentationPolicy
    """
    if variant_modes is None:
        policy = RepresentationPolicy.from_config(graph, config,
                                                  hold=hold)
    else:
        policy = RepresentationPolicy.for_variant_source(
            graph, config, *variant_modes, hold=hold)
    overridden = sorted(name for name in hold or ()
                        if policy.names_expand(name))
    if overridden:
        print("      SW2URDF config: user `expand:` override "
              "keeps expansion for: "
              + ", ".join(repr(x) for x in overridden))
    overridden = policy.no_expand_overridden()
    if overridden:
        print("      !!! SW2URDF config: user `no_expand:` is overridden; "
              "SW2URDF links name parts inside, so these stay expanded: "
              + ", ".join(repr(x) for x in overridden))
    return policy


def say_named_inside_whole(comps, rows, base, policy, cad_instances=None):
    """Report the rows and the base that name parts of kept-whole links.

    A ``joints:`` row of a movable type, or ``base:``, that names a part
    inside a sub-assembly this build keeps whole binds to the link holding
    the part (:meth:`~..name_index.NameIndex.collapsed_anchor`), so the row
    makes no joint of its own.  Each such link gets one note in the build
    report: the rows (parent and child as written), the link, why it is
    kept whole (:meth:`~..representation.RepresentationPolicy.why_whole`)
    and that ``expand: [name]`` uses them.  A fixed row changes nothing
    and is not named.  The base gets one line.

    Parameters
    ----------
    comps : list of Component
        The build's components after expansion.
    rows : list of dict
        The ``joints:`` rows as written.
    base : str or None
        The ``base:`` the build was asked for.
    policy : RepresentationPolicy
        The policy that kept the sub-assemblies whole.
    cad_instances : set of str, optional
        :func:`~..name_index.cad_instance_names`, as the rows read it.
    """
    from ..joint_types import is_movable

    index = NameIndex(comps, cad_instances=cad_instances)
    whole = {c.name: c for c in comps
             if instances_subassembly(c) and not c.frame_only
             and policy.tree.find(c.name) is not None}
    if not whole:
        return

    def holder(ref):
        if not isinstance(ref, str) or index.match_part(ref) is not None:
            return None
        found = index.collapsed_anchor(ref)
        return whole.get(found) if found else None

    rows_in = {}
    for row in rows or ():
        if not is_movable(row.get("type", "fixed")):
            continue
        ends = (row.get("parent"), row.get("child"))
        if None in ends and len(row.get("between") or ()) == 2:
            ends = tuple(row["between"])
        for end in ends:
            comp = holder(end)
            if comp is not None:
                text = f"'{ends[0]}->{ends[1]}' ({row.get('type')})"
                listed = rows_in.setdefault(comp.name, [])
                if text not in listed:
                    listed.append(text)
    for name, listed in rows_in.items():
        comp = whole[name]
        _report.note(
            "cad",
            f"joints: {', '.join(listed)} name parts inside sub-assembly "
            f"'{name}', which this build keeps whole as link "
            f"'{comp.link_name}' ({policy.why_whole(name)}), so they make "
            f"no joint; expand: [{name}] uses them", subject=comp.link_name)
    comp = holder(base)
    if comp is not None:
        _report.note(
            "cad",
            f"base: '{base}' lies inside sub-assembly '{comp.name}', which "
            f"this build keeps whole ({policy.why_whole(comp.name)}): the "
            f"base is its link '{comp.link_name}'; expand: [{comp.name}] "
            "roots at the part", subject=comp.link_name)


def name_sw2urdf_links(comps, sw2):
    """``comps`` with the SW2URDF configuration's frame links and names.

    Renames each component the configuration names (in place: its
    ``link_name``, and ``component_key`` when the name changes).

    Returns
    -------
    list of Component
        ``comps``, plus the links the configuration defines by a coordinate
        system alone.
    """
    if sw2.cfg is None or sw2.link_names is None:
        return comps
    # links the configuration defines by a coordinate system alone
    comps = comps + _sw2urdf_frame_components(sw2.cfg, sw2.link_names)
    for c in comps:
        ln = sw2.link_names.get(c.name)
        if ln:
            if ln != c.link_name:
                c.component_key = c.link_name
            c.link_name = ln
    return comps


def config_part_names(graph, sw2_link_names):
    """The names a joint config may use for a part of the assembly.

    An SW2URDF add-in link names its component too, excluded or not (the
    first build wrote its rows under those names).
    """
    cad_names = cad_part_names(graph)
    if sw2_link_names:
        cad_names = cad_names | {
            str(ln).lower() for ln in sw2_link_names.values() if ln}
    return cad_names


def tag_fasteners(comps, adjacency, config):
    """Tag standard hardware so it welds rigidly to what it fastens.

    Screws/nuts/washers/pins: their concentric-into-tapped-hole mate is
    never read as a hinge.  `fastener:`/`not_fastener:` tune the match.
    Sets ``is_fastener`` on the components and ``fastener`` on their
    ``adjacency`` records, in place.
    """
    extra = config.get("fastener") if config else None
    keep = config.get("not_fastener") if config else None
    reasons = {}
    for c in comps:
        why = fastener_reason(c.name, c.part_path, extra=extra, keep=keep)
        if why:
            c.is_fastener = True
            reasons[c.name] = (why, c.part_path)
    if not reasons:
        return
    welded = set()
    for key, rec in adjacency.items():
        if any(n in reasons for n in key):
            rec["fastener"] = True
            jt, _ = classify_edge(rec.get("types", []), rec.get("axis"))
            if is_movable(jt):
                welded.update(n for n in key if n in reasons)
    print(f"      fasteners welded fixed: {len(reasons)} "
          f"parts (screws/nuts/washers/pins)")
    # a part that is not a screw by its own name, whose weld fixes a joint
    # the mates leave movable, is named with the reason: a wrong folder or
    # config entry shows here and not only as a lost joint
    for name in sorted(welded):
        why, path = reasons[name]
        if why == "name":
            continue
        reason = (f"its folder {_library_folder(path)!r} is a hardware library"
                  if why == "folder" else "a config fastener: entry names it")
        _report.note("inferred", f"{name!r} welded fixed as a fastener "
                     f"({reason}); its mates leave it movable", subject=name)


def apply_config_reference_axes(comps, adjacency, graph, config, sw2cfg,
                                cad_instances=None):
    """CAD reference axes as a PER-JOINT override (`reference_axes:`).

    `axis_joints:` says which pair each axis belongs to.  Skipped when an
    SW2URDF route already supplied the tree (its axes come from the same
    features, via the author's own mapping).  Changes ``comps`` and
    ``adjacency`` in place.

    ``cad_instances`` (:func:`~..name_index.cad_instance_names`) is how
    an entry's ends tell an instance of the CAD from a part moved into a
    sub-assembly (:meth:`~..name_index.NameIndex.pair_end`).

    Raises
    ------
    ConfigError
        When `reference_axes:` is neither auto nor off.
    """
    ra_mode = str((config or {}).get("reference_axes") or "auto").strip().lower()
    # YAML reads a bare `off:` as the boolean False
    ra_mode = {"false": "off", "true": "auto"}.get(ra_mode, ra_mode)
    if ra_mode not in ("auto", "off"):
        raise _config_error(
            f"reference_axes: {ra_mode!r} is not one of auto, off")
    if ra_mode != "off" and sw2cfg is None:
        apply_reference_axis_overrides(
            comps, adjacency, graph.reference_axes,
            (config or {}).get("axis_joints"), cad_instances=cad_instances)


def _move_mate_less_lock(adjacency, pair):
    """Put a mate-less island on the part a `force_fixed:` pair names.

    ``expand._lock_mate_less_children`` locks an island of parts with no
    mate to a part of its choosing; a pair joining a part of that island
    with a part outside it says what the CAD did not, and takes the lock's
    place.  Changes ``adjacency`` in place; nothing when no such lock is
    found.
    """
    for key, rec in adjacency.items():
        island = rec.get("mate_less_island") if rec.get(
            "mate_less_lock") else None
        if island and len([n for n in pair if n in island]) == 1:
            del adjacency[key]
            rec = {k: v for k, v in rec.items()
                   if k not in ("mate_less_of", "mate_less_others")}
            adjacency[pair] = rec
            return


def apply_force_fixed(comps, adjacency, config, cad_names,
                      cad_instances=None):
    """Weld the `force_fixed:` pairs, so the auto tree is rebuilt around them.

    Editing a type in the joints list keeps the old tree shape; this
    re-routes.  A pair joining a part with no mate in an expanded
    sub-assembly to another part puts it on that part
    (:func:`_move_mate_less_lock`).  Marks the ``adjacency`` records in place; a pair that names
    an excluded part or an expanded sub-assembly is skipped with a line.

    Raises
    ------
    ConfigError
        When a pair is no mated pair of parts of the model.
    """
    if not (config and config.get("force_fixed")):
        return
    index = NameIndex(comps, cad_instances=cad_instances)
    for pair in config["force_fixed"]:
        a, b = index.pair_end(str(pair[0])), index.pair_end(str(pair[1]))
        if a is not None and a == b and any(
                index.pair_end(str(end), holder=False) != a
                for end in pair):
            # both ends are parts of one sub-assembly kept whole: the
            # weld holds inside one link
            print(f"      force_fixed: {pair[0]} -- {pair[1]} skipped: "
                  f"both ends lie in '{a}', which this build keeps "
                  "whole")
            continue
        key = frozenset((a, b)) if a and b else None
        gone = [str(end) for end, got in zip(pair, (a, b))
                if got is None and names_cad_part(end, cad_names)]
        if key is not None and key not in adjacency:
            _move_mate_less_lock(adjacency, key)
        if key in adjacency:
            adjacency[key]["force_fixed"] = True
            print(f"      force_fixed: {pair[0]} -- {pair[1]}")
        elif gone:
            # a part of the assembly this model does not hold (excluded),
            # or a sub-assembly it expands: the weld names no part of
            # the model, and is skipped as a joint row naming it is
            expanded = [g for g in gone if index.expanded_members(g)]
            if expanded:
                print(f"      force_fixed: {pair[0]} -- {pair[1]} "
                      f"skipped: {', '.join(repr(g) for g in expanded)} "
                      "names a sub-assembly this build expands -- name "
                      "one of its parts")
            else:
                report_left_out(
                    "force_fixed", f"{pair[0]} -- {pair[1]}: "
                    + ", ".join(repr(g) for g in gone), "weld", "exclude:")
        else:
            raise _config_error(
                f"force_fixed: {pair} is no mated pair of parts of the "
                "model -- fix or remove the entry")


def resolve_joint_rows(comps, adjacency, config, sw2cfg, cad_names,
                       problems, cad_instances=None):
    """The config's `joints:` rows, checked, and the tree they direct.

    The rows are resolved here only without an SW2URDF configuration (with
    one, :func:`sw2urdf_joint_tree` resolves what it leaves over).

    Returns
    -------
    tuple of (list or None, list, dict)
        The directed joints (None without a config or with an SW2URDF
        configuration), the rows as written, and ``id(row)`` -> position.
    """
    directed = None
    # the rows' values were checked with the whole file
    # (configschema.check in build_model)
    user_rows = list(joint_rows_as_written(config))
    row_index = {id(r): i for i, r in enumerate(user_rows)}
    if config and sw2cfg is None:
        directed = resolve_directed(comps, user_rows, adjacency,
                                    row_index=row_index,
                                    cad_names=cad_names,
                                    problems=problems,
                                    cad_instances=cad_instances)
    return directed, user_rows, row_index


def root_settings(config):
    """The config's root link settings (:class:`RootSettings`)."""
    if not config:
        return RootSettings()
    root_link_name = "base_link"
    if has_root_link_name(config):
        # falsy -> keep the component's own link name (no rename)
        root_link_name = root_name_of(config)
    return RootSettings(
        rpy=config.get("root_rpy"),
        xyz=(config.get("root_xyz") if config else None),
        z_offset=(config.get("root_z_offset", 0.0) if config else 0.0),
        link_name=root_link_name)


def sw2urdf_frame_ports(sw2cfg, sw2_bound, comps, anchors):
    """The configuration's component-less links, as ports (empty dummy links).

    Their pose is the authored frame expressed in the parent link's anchor
    as the tree placed it (``anchors``, :func:`_finalize_tree`) -- for the
    root that is the authored frame turned by the root keys, so the frame
    keeps its place on the parts.  One whose parent is not in the model is
    skipped with a note.
    """
    ports = []
    for fl in sw2cfg.get("frame_links") or []:
        parent_comp = fl["parent_component"]
        parent_comp = sw2_bound.get(parent_comp, parent_comp)
        parent_link = next((c.link_name for c in comps
                            if c.name == parent_comp), None)
        if parent_link is None or parent_comp not in anchors:
            _report.note("cad", f"frame link {fl['link_name']!r} parent "
                  f"{parent_comp!r} is not in the model; skipping")
            continue
        rel = matrix_relative(anchors[parent_comp],
                              np.asarray(fl["origin"], float))
        xyz, rpy = matrix_to_xyz_rpy(rel)
        ports.append(Port(name=safe_name(fl["link_name"]),
                          parent_link=parent_link,
                          xyz=list(xyz), rpy=list(rpy),
                          joint_name=safe_name(fl["joint_name"] or "")))
    return ports


def sw2urdf_joint_tree(comps, adjacency, sw2, config, user_rows, row_index,
                       cad_names, problems, cad_instances=None):
    """The directed tree of the SW2URDF configuration, with the user's rows.

    A SW2URDF link that names a component this build expanded (a variant,
    or a user `expand:`) moves its joints to the parts that carry them; a
    joints.yaml row restating a SW2URDF joint takes the parts that joint
    was bound to; parts its expansion exposes ride a link or get an
    inferred joint; the rest of the rows are resolved and merged in.

    Returns
    -------
    tuple of (list, dict)
        The directed joints, the configuration's component -> the part
        bound in its place.  Its frame links are placed once the tree is
        built (:func:`sw2urdf_frame_ports`).
    """
    sw2cfg = sw2.cfg
    # a SW2URDF link names a component this build expanded (a variant,
    # or a user `expand:`): its joints move to the parts that carry them
    sw2_raw = _sw2urdf_directed_joints(sw2cfg)
    sw2_directed, sw2_bound = _sw2urdf_rebind_expanded(
        comps, sw2_raw, adjacency, sw2cfg, user_rows, problems)
    # a joints.yaml row restating a SW2URDF joint (the generated template
    # names its links) takes the parts that joint was bound to; resolved
    # on its own it could land on another part of an expanded link
    claimed, user_rows = _sw2urdf_claim_rows(
        sw2cfg, sw2_raw, sw2_directed, user_rows, row_index)
    sw2_directed = sw2_directed + _sw2urdf_rigid_members(
        comps, sw2cfg, sw2_directed, sw2_bound)
    # parts exposed next to a nested link ride the link that holds the
    # rest of their sub-assembly, as they did while it was kept whole
    mated = _sw2urdf_rigid_mate_riders(
        sw2cfg, sw2.unplaced, sw2.exposed_riders, comps, adjacency)
    if mated:
        print("      !!! SW2URDF config: parts exposed in a sub-assembly "
              "that links moving apart share ride the link of the "
              "siblings they are rigidly mated to: "
              + ", ".join(f"{path!r} -> "
                          f"{sw2cfg['links'][main]['link_name']!r}"
                          for path, main in mated.items()))
    unplaced = [path for path in sw2.unplaced if path not in mated]
    if unplaced:
        print("      !!! SW2URDF config: expanding sub-assemblies for the "
              "parts SW2URDF links name inside them exposes parts no "
              "SW2URDF link lists, in a sub-assembly links that move "
              "apart share, mated rigidly to none of them; each becomes "
              "a link of its own on an inferred joint: "
              + ", ".join(repr(path) for path in unplaced))
    rider_rows = _sw2urdf_exposed_rows(
        comps, {**sw2.exposed_riders, **mated}, sw2_bound, adjacency)
    sw2_directed = sw2_directed + rider_rows
    directed = None
    if config:
        directed = claimed + resolve_directed(
            comps, user_rows, adjacency, row_index=row_index,
            cad_names=cad_names, problems=problems,
            cad_instances=cad_instances)
    directed, _replaced = _sw2urdf_merge_directed(
        sw2_directed, directed or [])
    print("      SW2URDF config: using directed revolute tree "
          f"({len(directed)} joints)")
    return directed, sw2_bound


def marker_base_hint(graph, comps, sw2):
    """The base an SW2URDF marker points at when its tree is not used.

    The only fixed part, or else the part nearest the ``Origin_global``
    frame when no other is within the tie tolerance; None when neither
    decides.  Only asked when nothing else names a base.
    """
    if not (sw2.mode != "off" and sw2.marker and sw2.cfg is None):
        return None
    base_hint = None
    fixed_components = [c for c in comps if c.fixed]
    if len(fixed_components) == 1:
        base_hint = fixed_components[0].name
    else:
        origin = next((cs for cs in graph.coordinate_systems
                       if cs.name == "Origin_global"), None)
        if origin is not None:
            point = origin.document_from_frame_matrix()[:3, 3]
            distances = sorted((np.linalg.norm(c.world[:3, 3] - point), c.name)
                               for c in comps)
            if distances and (len(distances) == 1
                              or distances[1][0] - distances[0][0]
                                  > SW2URDF_BASE_TIE_TOLERANCE):
                base_hint = distances[0][1]
    if base_hint:
        print(f"      base from SW2URDF marker: {base_hint} (authored tree not used)")
    return base_hint


def choose_root(comps, ground, base_hint, adjacency, cad_names, asked_base):
    """The base component, printed, and whether ``base_hint`` named it
    (False: :func:`choose_base` picked it on its own); a `base:` the
    SW2URDF root overrode is noted."""
    base = choose_base(comps, ground, base_hint, adjacency,
                       cad_names=cad_names)
    named = bool(base_hint) and NameIndex(comps).base(base_hint) is base
    print(f"      base link: {base.link_name}")
    if asked_base and NameIndex(comps).base(asked_base) is not base:
        # the add-in's configuration fixes the root: a `base:` (or
        # --base) naming another part is not followed
        _report.note(
            "corrected",
            f"base '{asked_base}' ignored: the SW2URDF add-in "
            f"configuration roots the robot at '{base.link_name}'",
            subject="base")
    return base, named


def config_ports(comps, config, link_index, cad_names, ports):
    """The config's `ports:` placed before ``ports``.

    A port on a link no part makes yet (a mirrored limb's) waits for
    mirror_limbs: it is appended to the returned deferred list, and the
    positions list holds each placed port's place in the config.

    Returns
    -------
    tuple of (list, list, list)
        The ports, the deferred ``(position, entry)`` pairs, the positions.
    """
    deferred_ports, port_positions = [], []
    if config:
        ports = resolve_ports(comps, config.get("ports"), index=link_index,
                              deferred=deferred_ports,
                              positions=port_positions,
                              cad_names=cad_names,
                              # the index holds the config's mirror_limbs:
                              mirror_specs=link_index.mirror_specs) + ports
    return ports, deferred_ports, port_positions


def anchor_frames_of(sw2cfg, sw2_bound, comps, base, base_hint,
                     variant_source):
    """The authored anchor frames, component name -> world matrix, or None.

    The SW2URDF configuration's link frames (CoordSys), so the URDF comes
    out in the frames it declares.  A build variant's source model whose
    base names a sub-assembly the normal build keeps whole roots at the
    part it is fixed by -- in the sub-assembly's own frame, the normal
    build's root frame, which that part need not sit at.  A build whose own
    `expand:` opens the base sub-assembly has no other build to agree with
    and keeps the part's frame.
    """
    anchor_frames = None
    if sw2cfg is not None:
        anchor_frames = {sw2_bound.get(comp, comp): rec["origin"]
                         for comp, rec in sw2cfg["links"].items()
                         if rec.get("origin_name")}
        if anchor_frames:
            print(f"      SW2URDF config: {len(anchor_frames)} authored link "
                  "frame(s) used as anchors")
    if sw2cfg is None and base_hint and variant_source:
        found = NameIndex(comps).base_frame(base_hint)
        if found is not None and found[0] is base and not np.allclose(
                found[1], base.world, atol=1e-12):
            anchor_frames = {**(anchor_frames or {}), base.name: found[1]}
            print(f"      root frame: that of sub-assembly '{base_hint}', "
                  f"which {base.link_name} is fixed in")
    return anchor_frames


def up_axis_of(config):
    """The config's `up_axis:` (``y`` or ``z``), printed when ``z``.

    Raises
    ------
    ValueError
        For any other value.
    """
    up_axis = str((config or {}).get("up_axis", "y")).lower()
    if up_axis not in _VALID_UP_AXES:
        raise ValueError(f"up_axis must be 'y' or 'z', got {up_axis!r}")
    if up_axis == "z":
        print("      up_axis: z (root frame turned from SolidWorks Y-up to Z-up)")
    return up_axis


def cad_coordinate_system_ports(graph, comps, joints, anchors, base, config,
                                sw2, sw2_bound, ports, deferred_ports):
    """``ports`` with the named CAD coordinate systems as frame-only links.

    Done after the tree, not with the config ports, because the pose is
    expressed in the owning link's ANCHOR frame.  A name a port already
    takes (placed or deferred) and the SW2URDF link frames are left out.

    Returns
    -------
    list of Port
    """
    sw2cfg = sw2.cfg
    cs_mode = "auto"
    if config and config.get("coordinate_system_links") is not None:
        cs_mode = config.get("coordinate_system_links")
    consumed = set()
    if sw2cfg is not None:
        consumed = {rec.get("origin_name") for rec in sw2cfg["links"].values()
                    if rec.get("origin_name")}
    taken = {p.name for p in ports} | {e["name"] for _i, e in deferred_ports}
    cad_ports = [p for p in coordinate_system_ports(
        graph, comps, joints, anchors, base, mode=cs_mode, consumed=consumed,
        carried=(_sw2urdf_frame_carriers(sw2cfg, sw2_bound, comps, joints,
                                         sw2.opened)
                 if sw2cfg is not None else None))
        if p.name not in taken]
    if cad_ports:
        print(f"      CAD coordinate systems: {len(cad_ports)} frame-only "
              f"link(s) -- " + ", ".join(f"{p.name} on {p.parent_link}"
                                         for p in cad_ports))
        ports = list(ports) + cad_ports
    return ports


def actuator_names(config):
    """The config's ``actuators:`` and ``not_actuator:`` as
    ``{"extra": ..., "keep": ...}``, the keywords of
    :func:`~.hardware.is_actuator_part`: what the tree, a four-bar's driver
    and the drive review all take for a motor."""
    config = config or {}
    return {"extra": config.get("actuators"),
            "keep": config.get("not_actuator")}


def review_drives(joints, comps, adjacency, config, sw2cfg, closures_out):
    """Tag every movable joint with how likely a motor turns it.

    For the editor to list the likely ones first; nothing changes unless
    `actuated_joints_only:` asks for it, which fixes the others and drops
    them from ``closures_out``.  A joint the SW2URDF configuration defines
    was authored, not inferred from mates: it stays as the author set it.
    Changes ``joints`` and ``closures_out`` in place.
    """
    authored = ({safe_name(str(j["name"])) for j in sw2cfg["joints"]
                 if j.get("name")} if sw2cfg is not None else set())
    names = actuator_names(config)
    decisions = review_joint_drives(joints, comps, adjacency,
                                    authored=authored, **names)
    # a joint a motor turns is driven in its loop, never solved
    motors = {n for n, (cls, _) in decisions.items() if cls == "motor"}
    for lc in closures_out:
        split_loop_joints(lc, motors)
    if config and config.get("actuated_joints_only"):
        made_fixed = set(keep_actuated_joints(
            joints, comps, adjacency, authored=authored, **names))
        # the relay can move no fixed joint: name none in the closures
        for lc in closures_out:
            for side in ("dependent", "independent"):
                lc[side] = [n for n in lc[side] if n not in made_fixed]


def clear_movable_mass_only(comps, joints, base):
    """Clear ``mass_only`` where the link is not a FIXED child.

    Its inertial lumps into the fixed parent on export; a movable or root
    link must keep its geometry, so the flag is cleared (in place) with a
    note saying why rather than emit an invisible movable link.
    """
    from ..link_settings import moving_links

    if not any(c.mass_only for c in comps):
        return
    parent_jtype = {j.child: j.jtype for j in joints}
    moving = moving_links([c.link_name for c in comps], parent_jtype)
    for c in comps:
        if c.mass_only and c.link_name in moving:
            why = ("it is the base link" if c.link_name == base.link_name
                   else f"its joint is '{parent_jtype.get(c.link_name)}', "
                        f"not fixed")
            _report.note(
                "corrected",
                f"mass_only ignored for '{c.link_name}': {why}",
                subject=c.link_name)
            c.mass_only = False


def detected_edges(comps, adjacency):
    """Each mated pair of links with the joint type its mates suggest."""
    name2link = {c.name: c.link_name for c in comps}
    detected = []
    for key, rec in adjacency.items():
        # ``key`` is a frozenset: its iteration order follows the string
        # hash, which differs between processes -- sort for a stable pair
        a, b = edge_ends(key)
        if a in name2link and b in name2link:
            jt, ax = classify_edge(rec.get("types", []), rec.get("axis"))
            detected.append({"between": [name2link[a], name2link[b]],
                             "mates": rec.get("types", []), "suggested": jt})
    return detected


def carry_meshes(comps, graph, policy, meshes_dir, excluded=()):
    """Give each component its mesh, so the URDF writer can reference it.

    Sets ``mesh_file`` in place from the graph where none is set; with
    ``meshes_dir``, writes the posed meshes of instances kept whole there,
    without the parts of them in ``excluded`` (the instance paths
    :func:`from_graph` removed).
    """
    for c in comps:
        # a hidden part kept as a link is not drawn (see make_component)
        if c.mesh_file is None and not c.hidden_support:
            for cs in graph.components:
                if cs.name == c.name:
                    c.mesh_file = cs.mesh_file
                    break
    if meshes_dir:
        _reflect_own_meshes(comps, meshes_dir)
        from ..posed_mesh import pose_whole_instances

        pose_whole_instances(comps, policy.tree, MassModel(policy.tree),
                             meshes_dir, left_out=frozenset(excluded))


def _reflect_own_meshes(comps, meshes_dir):
    """Draw each part of an expanded opposite-hand sub-assembly with the
    reflection of its recorded mesh (``Component.own_reflection``)."""
    from ..limb_mirror import reflected_meshes

    by_signs = {}
    for c in comps:
        if c.own_reflection is not None and c.mesh_file:
            by_signs.setdefault(tuple(c.own_reflection), []).append(c)
    for signs, some in by_signs.items():
        done = reflected_meshes(meshes_dir, (c.mesh_file for c in some), signs)
        for c in some:
            if done.get(c.mesh_file) is None:
                _report.note("cad", f"part '{c.name}' has no mesh: cannot "
                             f"mirror {c.mesh_file}", subject=c.link_name)
            c.mesh_file = done.get(c.mesh_file)


def check_link_name_clash(model, config):
    """Refuse two links that ask for one name.

    Now, before a mirror_limbs entry or a per-link entry that names one of
    them stops on what the clash led to (the URDF writer checks again with
    every link).
    """
    if config and names_section(config, "link_names"):
        from ..names import emitted_names

        emitted_names(model, [], names_section(config, "link_names"), {})


def build_mirror_limbs(model, config, plane_config, sw2cfg, base_hint,
                       anchors, base, meshes_dir, port_positions,
                       cad_names=None):
    """`mirror_limbs:` builds the side that was never modelled.

    It runs after the tree exists, because reflecting a limb needs its link
    frames, and its output then goes back through the per-link overrides,
    so a mass or a frame-only tick set on a generated link behaves exactly
    as it does on an extracted one.  Adds the generated links, joints and
    ports to ``model`` in place.

    Returns
    -------
    list of dict
        The reports of the limbs not generated.
    """
    if not (config and config.get("mirror_limbs")):
        return []
    from ..limb_mirror import mirror_limbs, print_limb_report

    # an SW2URDF configuration roots the robot itself, whatever base:
    planes_of = config if plane_config is None else plane_config
    plane_frame = None if sw2cfg is not None else _mirror_plane_frame(
        model.components, planes_of, base_hint, anchors[base.name])
    if plane_frame is not None:
        print(f"      mirror_limbs: planes of the normal build's root "
              f"frame (base '{planes_of.get('base') or base_hint}'), "
              f"not of this build's root '{base.link_name}'")
    before = len(model.components)
    limb_reports = mirror_limbs(
        model, config["mirror_limbs"], meshes_dir=meshes_dir,
        link_overrides=names_section(config, "link_names"),
        frame=plane_frame,
        joint_names=names_section(config, "joint_names"),
        config_ports=len(port_positions), cad_names=cad_names)
    print_limb_report(limb_reports)
    not_generated = [r for r in limb_reports if r.get("skip")]
    generated = model.components[before:]
    if generated:
        from ..link_settings import moving_links
        from ..linkref import model_index

        # what reaches a copy is what holds on its source, its mass_only
        # checked against the source's joint as clear_movable_mass_only did
        moving = moving_links([c.link_name for c in model.components],
                              {j.child: j.jtype for j in model.joints})
        apply_link_overrides(
            generated, config, warn=False,
            index=model_index(model, names_section(config, "link_names")),
            moving=moving)
    return not_generated


def place_deferred_ports(model, config, deferred_ports, port_positions,
                         cad_names):
    """Place the ports that waited for a generated link, in the config's
    order (``model.ports`` replaced)."""
    if not deferred_ports:
        return
    from ..linkref import model_index

    index = model_index(model, names_section(config, "link_names"))
    placed = list(zip(port_positions, model.ports))
    for i, entry in deferred_ports:
        late = resolve_ports(model.components, [entry], index=index,
                             cad_names=cad_names,
                             mirror_specs=(config or {}).get(
                                 "mirror_limbs"))
        placed += [(i, replace(p, entry=i)) for p in late]
    placed.sort(key=lambda ip: ip[0])
    model.ports = ([p for _i, p in placed]
                   + model.ports[len(port_positions):])


def resolve_joint_names(model, config, cad_names, sw2_compat=False):
    """Resolve the config's joint references against the built joints.

    Sets ``model.split_joint_refs`` and ``model.joint_names``, the mimic
    masters, and re-signs reversed followers, in place; then makes the
    mimic chains' ranges agree.  Under ``sw2urdf_compat`` (``sw2_compat``),
    which reproduces the add-in's own export, a range end the add-in
    authored stays exactly as authored.
    """
    joint_names = name_map(config, "joint_names")
    from ..jointref import JointIndex
    jindex = JointIndex.from_joints(model.joints, joint_names)
    if config:
        model.split_joint_refs = check_joint_refs(config, jindex, cad_names,
                                                  model.components)
    model.joint_names = jindex.resolve_map(joint_names, "joint_names",
                                           keep_unknown=True)
    resolve_mimic_masters(model.joints, joint_names, index=jindex)
    _resign_reversed_followers(model.joints)
    couple_mimic_ranges(model.joints,
                        keep=(RANGE_SW2URDF,) if sw2_compat else ())


def settle_parts(graph, comps, adjacency, config, sw2, weld,
                 cad_instances=None):
    """Name, weld and fix the parts ``from_graph`` made, before any tree.

    In order: the SW2URDF link names and frame links, the add-in's
    inertials (``sw2urdf_compat``), the joints the source declared, the
    fastener welds, the reference-axis overrides and `force_fixed:`.
    Changes the components and ``adjacency`` in place.  ``cad_instances``
    (:func:`~.name_index.cad_instance_names`) goes to the pair ends of
    `axis_joints:` and `force_fixed:`.

    Returns
    -------
    tuple of (list of Component, set of str)
        The components, and the names a joint config may use for a part.
    """
    comps = name_sw2urdf_links(comps, sw2)
    cad_names = config_part_names(graph, sw2.link_names)
    if sw2.compat and sw2.cfg is not None:
        _apply_sw2urdf_inertials(comps, sw2.cfg)
    # Joints the source DECLARED (a CAD joint feature, a user, an agent) are
    # taken as given for their pair; only the remaining pairs are inferred.
    # `use_declared_joints: false` ignores them and infers everything.
    if config is None or config.get("use_declared_joints", True):
        apply_declared_joints(comps, adjacency,
                              getattr(graph, "joints", None) or [])
    # `weld_fasteners: false` keeps the old behaviour
    if weld:
        tag_fasteners(comps, adjacency, config)
    apply_config_reference_axes(comps, adjacency, graph, config, sw2.cfg,
                                cad_instances)
    apply_force_fixed(comps, adjacency, config, cad_names, cad_instances)
    # again: a weld or a `force_fixed:` pair can make one body of two walls
    name_bodies(adjacency, [_fixed_parts(graph)])
    return comps, cad_names


def settled_mate_graph(graph, config, sw2, policy, exclude, **from_graph_args):
    """The parts and mates a joint tree is made from, as ``config`` sets them.

    :func:`from_graph` with the config's limit mates (`use_limit_joints:`),
    fastener rule (`fastener:` / `not_fastener:` / `weld_fasteners:`, which
    also decides which small bosses may be bearings) and `hidden_mass:`, then
    :func:`settle_parts`.  The build and the editor's coupling detection both
    ask here, so that the editor never finds a joint the build does not make.

    Parameters
    ----------
    graph : GraphState
    config : dict or None
        The joint config.
    sw2 : SW2URDFSource
        What :func:`sw2urdf_source` gives for the two.
    policy : RepresentationPolicy
        Which sub-assemblies are kept whole.
    exclude : list of str
        The parts to leave out.
    **from_graph_args
        Passed on to :func:`from_graph`.

    Returns
    -------
    tuple
        The components, the adjacency, the ground, the names a joint config
        may use for a part, and the limit mates on excluded parts that
        nothing holds (for :func:`attach_base_held_limits`).
    """
    weld = True if config is None else config.get("weld_fasteners", True)
    base_held = []
    comps, adjacency, ground = from_graph(
        graph, exclude=exclude, policy=policy,
        use_limit_joints=policy.use_limit_joints, fasteners=policy.fasteners,
        weld_fasteners=weld,
        hidden_mass=config is None or config.get("hidden_mass", True),
        base_held_out=base_held,
        hidden_links=(frozenset(sw2.cfg["links"]) if sw2.cfg
                      else frozenset()),
        **from_graph_args)
    comps, cad_names = settle_parts(graph, comps, adjacency, config, sw2,
                                    weld, cad_instance_names(graph))
    return comps, adjacency, ground, cad_names, base_held


def build_model(graph, robot_name=None, base_hint=None, config=None,
                exclude=None, meshes_dir=None, variant_modes=None,
                plane_config=None, variant_source=False, problems=None):
    # `problems`: a list that takes the ConfigError of each joints: row
    # that cannot be resolved, the row left out (resolve_directed); the
    # first one is raised without it
    # `variant_modes`: a build variant's ``(modes, default)`` when this is
    # the model the variant is collapsed from; its sub-assemblies follow
    # RepresentationPolicy.for_variant_source in place of `expand:` /
    # `no_expand:`
    # `plane_config`: the joint config whose root frame the `mirror_limbs:`
    # planes are planes of, when `config` is a variant's with its
    # `settings:` merged in (see _mirror_plane_frame); `config` otherwise
    # `variant_source`: this is the fully expanded model a build variant is
    # collapsed from (variant.expanded_model), which roots in the normal
    # build's root frame
    from ..configschema import check as check_config
    from ..linkref import reset_absence_log

    if not variant_source:
        # a new build: each skipped reference is said once in it
        reset_absence_log()
    # the whole file against its one description (configschema): every
    # unknown key, value of the wrong kind, section of the wrong shape and
    # child in two rows, refused together as the editor reports them; a
    # quoted number is a float from here on
    check_config(config)
    _check_cad_settings_recorded(graph, config)
    robot_name = robot_name or graph.robot_name
    exclude = list(exclude or [])
    exclude += sectioncfg.exclude_entries(config)

    sw2 = sw2urdf_source(graph, config)
    sw2cfg = sw2.cfg
    policy = representation_policy(graph, config, variant_modes, sw2.hold)

    # without joint rows or an SW2URDF tree the tree is automatic: a limit
    # carried from an excluded part must fit the joint the mates make
    automatic_tree = not joints_section(config) and sw2cfg is None
    excluded = []      # instance paths ``exclude`` removed
    excluded_keys = []  # and their link keys
    hidden_dropped = []  # instance paths of the hidden parts it drops
    comps, adjacency, ground, cad_names, base_held = settled_mate_graph(
        graph, config, sw2, policy, exclude,
        pkg_dir=os.path.dirname(meshes_dir) if meshes_dir else None,
        check_carried=automatic_tree,
        excluded_out=excluded, excluded_keys_out=excluded_keys,
        hidden_out=hidden_dropped)
    # the one answer to "is this name an instance of the CAD" for every
    # section that finds a part moved into a sub-assembly
    cad_instances = cad_instance_names(graph)
    if config:
        check_pattern_refs(config, comps, excluded + excluded_keys,
                           cad_names, expand=variant_modes is None)

    # with `sw2urdf_config: off` the rows an add-in build wrote name its
    # links: they bind to the same parts as when it is followed
    addin = sectioncfg.addin_parts(sw2.addin_names)
    directed, user_rows, row_index = resolve_joint_rows(
        comps, adjacency, sectioncfg.rows_by_part(config, addin), sw2cfg,
        cad_names, problems, cad_instances)
    if config:
        written = config.get("base")
        base_hint = base_hint or (addin.get(written, written)
                                  if isinstance(written, str) else written)
    root = root_settings(config)
    sw2_bound, asked_base = {}, None
    if sw2cfg is not None:
        directed, sw2_bound = sw2urdf_joint_tree(
            comps, adjacency, sw2, config, user_rows, row_index, cad_names,
            problems, cad_instances)
        asked_base = base_hint
        base_hint = sw2_bound.get(sw2cfg["root_link"], sw2cfg["root_link"])
    say_named_inside_whole(comps, user_rows,
                           base_hint if sw2cfg is None else asked_base,
                           policy, cad_instances)
    base_hint = base_hint or getattr(graph, "base", None)
    if not base_hint:
        base_hint = marker_base_hint(graph, comps, sw2) or base_hint

    base, base_named = choose_root(comps, ground, base_hint, adjacency, cad_names,
                       asked_base)
    if base_held:
        attach_base_held_limits(adjacency, base, base_held,
                                check=automatic_tree)
    # the per-link sections and the ports name links as the URDF will (the
    # root's `base_link`, a `link_names:` rename), so they are resolved once
    # the root is known
    link_index = _config_link_index(comps, config, base.link_name,
                                    root.link_name,
                                    excluded=excluded + excluded_keys,
                                    cad_names=cad_names,
                                    cad_instances=cad_instances)
    apply_link_overrides(comps, config, index=link_index)
    # the config's ports come before the SW2URDF frame links
    ports, deferred_ports, port_positions = config_ports(
        comps, config, link_index, cad_names, [])
    closures_out = []
    anchor_frames = anchor_frames_of(sw2cfg, sw2_bound, comps, base,
                                     base_hint, variant_source)
    up_axis = up_axis_of(config)
    anchors = {}
    from ..jointcfg import restates_cad_ranges
    if directed and restates_cad_ranges(config):
        # an older joints.yaml: its row values may restate a CAD range
        # since changed, which the build warns of (config_tree)
        for d in directed:
            d["older_ranges"] = True
    joints = build_tree(comps, adjacency, base, directed=directed,
                        root_rpy=root.rpy, root_z_offset=root.z_offset,
                        root_xyz=root.xyz, closures_out=closures_out,
                        anchor_frames=anchor_frames, anchors_out=anchors,
                        up_axis=up_axis, motors=actuator_names(config))
    if sw2cfg is not None:
        # in the parent's anchor as the tree placed it (the root's is
        # turned by the root keys), as the CAD coordinate systems are
        ports = ports + sw2urdf_frame_ports(sw2cfg, sw2_bound, comps,
                                            anchors)
    ports = cad_coordinate_system_ports(graph, comps, joints, anchors, base,
                                        config, sw2, sw2_bound, ports,
                                        deferred_ports)
    review_drives(joints, comps, adjacency, config, sw2cfg, closures_out)
    report_unstated_riders(comps, adjacency, joints)
    report_unrepresented_couplings(comps, adjacency, joints, closures_out)
    print(f"      joint types: {_joint_type_summary(joints)}")
    clear_movable_mass_only(comps, joints, base)
    _frame_bodiless(comps, joints)
    detected = detected_edges(comps, adjacency)
    carry_meshes(comps, graph, policy, meshes_dir, excluded)
    if ports:
        print(f"      output ports: {', '.join(p.name for p in ports)}")
    lumped = []
    if sw2cfg is not None:
        lumped = lumped_links(sw2urdf_groups(sw2cfg),
                              {c.name: c.link_name for c in comps})
    model = RobotModel(name=robot_name, components=comps, joints=joints,
                       detected_edges=detected, base_link=base.link_name,
                       base_named=base_named,
                       ports=ports,
                       root_link_name=root.link_name or base.link_name,
                       loop_closures=closures_out[0] if closures_out else None,
                       lumped_links=lumped, up_axis=up_axis,
                       sw2urdf_hold=frozenset(sw2.hold or ()),
                       excluded=excluded, excluded_keys=excluded_keys,
                       left_out=[*excluded, *hidden_dropped],
                       cad_names=frozenset(cad_names),
                       cad_instances=cad_instances)
    check_link_name_clash(model, config)
    not_generated = build_mirror_limbs(model, config, plane_config, sw2cfg,
                                       base_hint, anchors, base, meshes_dir,
                                       port_positions, cad_names)
    place_deferred_ports(model, config, deferred_ports, port_positions,
                         cad_names)
    resolve_joint_names(model, config, cad_names, sw2_compat=sw2.compat)
    share_link_settings(model)
    if config:
        from ..linkref import model_index
        check_link_refs(config, model_index(model, names_section(config, "link_names")),
                        cad_names, not_generated, model.components)
    return model
