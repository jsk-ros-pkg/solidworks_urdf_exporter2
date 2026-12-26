"""From the graph to the model: from_graph, link overrides and build_model."""

from __future__ import annotations

import logging
import os

import numpy as np
from skrobot.coordinates.math import matrix_relative

from .. import report as _report
from ..geometry import matrix_to_xyz_rpy
from ..inertia import solidworks_solid_volume
from ..instance_tree import InstanceTree
from ..mass_model import MassModel
from ..mate_relation import classify_edge
from ..name_index import (
    ExcludeList,
    NameIndex,
    cad_part_names,
    instance_names,
    names_cad_part,
)
from ..namecfg import (
    has_root_link_name,
    name_map,
    name_map_dict,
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
)
from .expand import _expand_subassemblies, _hidden_anchors, _lock_mate_less_children
from .hardware import is_fastener_part, keep_actuated_joints, review_joint_drives
from .limits import _attach_limit_joints, _limit_spec, attach_base_held_limits
from .loops import resolve_mimic_masters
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
from .solver import apply_reference_axis_overrides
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
               excluded_keys_out=None):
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
    component ``exclude`` removed, ``excluded_keys_out`` its link key."""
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
                                     lock_rotation=lock_rotation)
    if hidden:
        print(f"      excluding {len(hidden - anchors)} hidden top-level components, "
              f"keeping {len(anchors)} as frame-only joint anchors")
    comps = []
    for cs in included:
        if cs.name in hidden and cs.name not in anchors:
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
                dropped[frozenset((e.a, e.b))] = _edge_rec(e, lock_rotation)
            continue
        adjacency[frozenset((e.a, e.b))] = _edge_rec(e, lock_rotation)
    for pair in locks:
        adjacency.setdefault(pair, _lock_record())
    ground = {g for g in graph.ground if g in names}
    _snap_unsolved_mates(comps, adjacency, pkg_dir=pkg_dir)
    limit_specs = []
    comps, adjacency, ground = _expand_subassemblies(
        graph, comps, adjacency, ground, expand=expand, no_expand=no_expand,
        force_no_expand=force_no_expand, min_radius=strict_min_radius_cfg,
        use_limit_joints=use_limit_joints, limit_specs=limit_specs,
        fasteners=fasteners, weld_fasteners=weld_fasteners,
        hidden_mass=hidden_mass, policy=policy)
    if exclude:
        # Apply `exclude` AGAIN after expansion: the filter at the top of this
        # function only sees top-level graph.components, so a part excluded from
        # INSIDE an expanded sub-assembly (e.g. the editor's Delete on a
        # palm_1__* child) would otherwise be spliced back in here.  Prune the
        # matching components and any adjacency edge / ground entry that
        # referenced them.
        keep = {c.name for c in comps
                if not _excluded(c.name, c.link_name, exclude)}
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
                       getattr(graph, "limit_joints", None) or []] + limit_specs
        n_lim = _attach_limit_joints(
            comps, adjacency, limit_specs, dropped=dropped,
            base_held_out=base_held_out,
            fixed={cs.name for cs in graph.components if cs.fixed},
            check_carried=check_carried)
        if n_lim:
            print(f"      limit-mate joints: {n_lim} "
                  f"(SolidWorks sliders/hinges)")
    _lock_mate_less_children(comps, adjacency, ground)
    return comps, adjacency, ground


# ====================================================================
# Build (no SolidWorks): GraphState + config -> RobotModel
# ====================================================================

def apply_link_overrides(comps, config, warn=True, index=None):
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
    """
    from ..linkref import component_index

    report = print if warn else None

    def warn_(msg):
        if warn:
            print(msg)

    if index is None:
        index = component_index(comps)
    by_ln = {c.link_name: c for c in comps}

    def section_map(name):
        raw = config.get(name) if config else None
        if not raw:
            return {}
        if not isinstance(raw, dict):
            raise _config_error(
                f"{name}: expected a mapping of link to value, got "
                f"{type(raw).__name__}")
        return {key: value for key, value
                in index.resolve_map(raw, name, report=report).items()
                if key in by_ln}

    def section_list(name):
        raw = config.get(name) if config else None
        if not raw:
            return []
        if not isinstance(raw, (list, tuple)):
            raise _config_error(
                f"{name}: expected a list of links, got {type(raw).__name__}")
        return [key for key in index.resolve_keys(raw, name, report=report)
                if key in by_ln]

    # per-link density overrides (kg/m^3) -- the web editor's material
    # setting; wins over the part's SolidWorks material
    for key, v in section_map("densities").items():
        c = by_ln[key]
        # the solid's volume is SolidWorks mass / SolidWorks density,
        # so take it while ``density`` is still the CAD material's
        # (once: a second pass sees the overridden density)
        if not c.density_override and c.sw_volume is None:
            c.sw_volume = solidworks_solid_volume(c)
        c.density = float(v)
        # explicit density => mass is this density x the solid's
        # volume, not the SolidWorks value computed with the CAD
        # material (see urdf_writer._inertial_xml)
        c.density_override = True

    # per-link target mass (kg) -- the web editor's direct-weight setting.
    # Mutually exclusive with a density override: a target mass rescales the
    # inertial to an exact weight, so clear any density override on the same
    # link (mass wins).  Consumed in urdf_writer._inertial_xml via
    # skrobot.utils.inertia.rescale_inertial_to_mass.
    for key, v in section_map("masses").items():
        c = by_ln[key]
        try:
            m = float(v)
        except (TypeError, ValueError):
            raise _config_error(
                f"masses: '{key}' -> {v!r} is not a number") from None
        if not (m > 0):
            raise _config_error(f"masses: '{key}' -> {m} is not positive")
        c.mass_target = m
        c.density_override = False   # mass wins over any density override

    # per-link measured inertial -- the mass editor's fields.  Its fields
    # replace the computed ones in mass_model.link_inertial; it wins over a
    # `masses:` entry on the same link, which is dropped with a warning.
    from ..mass_model import parse_inertial_entry
    masses = section_map("masses")
    for key, v in section_map("inertial").items():
        c = by_ln[key]
        c.inertial_entry = parse_inertial_entry(key, v)
        if key in masses:
            c.mass_target = None
            print(f"      WARNING: link '{key}' has both an `inertial:` and "
                  f"a `masses:` entry; `inertial:` wins and the `masses:` "
                  f"entry ({masses[key]}) is ignored")

    # mass-only links: keep the weight, drop the geometry.  The only-fixed
    # check happens in build_model, once the tree (and so each part's joint)
    # is known.
    for key in section_list("mass_only"):
        by_ln[key].mass_only = True

    # frame-only links: a CAD-only part (dummy axis / locator) whose shape
    # and weight are both fictional -- keep the frame, drop everything else.
    # No only-fixed check, a dummy part is just as fictional when it sits on
    # a revolute joint.
    for key in section_list("frame_only"):
        c = by_ln[key]
        c.frame_only = True
        # a frame carries no weight: drop any mass/density override that
        # would otherwise fight the empty <inertial>
        c.mass_target = None
        c.mass_only = False

    # per-link collision geometry (`collision:`); a malformed entry raises
    from ..collision import apply_collision_config
    apply_collision_config(comps, config, warn=warn, index=index)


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
                       excluded=()):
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

    Returns
    -------
    LinkIndex
    """
    from ..linkref import component_index
    from ..names import component_output_names

    outputs = component_output_names(
        comps, base_link, root_link_name or base_link,
        name_map(config, "link_names"))
    return component_index(comps, outputs, excluded=excluded)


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
    from ..jointcfg import check_keys

    # a top-level key no reader knows (a typo, a row key out of its row)
    # would be ignored without a word: refuse it, naming it
    check_keys(config)
    _check_cad_settings_recorded(graph, config)
    robot_name = robot_name or graph.robot_name
    exclude = list(exclude or [])
    if config and config.get("exclude"):
        exclude += list(config["exclude"])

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
    sw2_compat = sw2_mode == "sw2urdf_compat"

    sw2_present = detect_sw2urdf_reference_geometry(
        graph.components,
        graph.coordinate_systems,
        graph.reference_axes,
    )
    sw2_marker = str(getattr(graph, "sw2urdf_marker", "") or "").strip() or None
    sw2_payload_xml = str(
        getattr(graph, "sw2urdf_config_xml", "") or "").strip() or None
    sw2cfg = None
    sw2_link_names = None
    sw2_force_no_expand = None
    # exposed part path -> main component of the SW2URDF link it rides
    sw2_exposed_riders = {}
    # exposed parts no link of their sub-assembly places
    sw2_unplaced = []
    # instances expanded to expose a part an SW2URDF link names
    sw2_opened = set()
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
    # post-processing runs for whichever route produced the mapping
    if sw2_mode != "off":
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
        else:
            sw2_force_no_expand = set()
            for group in sw2urdf_groups(sw2cfg):
                sw2_force_no_expand.update(group.members)
            held_tree = InstanceTree(graph)
            exposed = parts_exposed_by_hold(held_tree, sw2_force_no_expand)
            sw2_opened = held_part_ancestors(held_tree, sw2_force_no_expand)
            try:
                sw2_link_names = _sw2urdf_sanitized_link_names(
                    sw2cfg, graph.components,
                    opened=sw2_opened,
                    exposed={node.path: node.link_name for node in exposed
                             if node.link_name})
            except ValueError as e:
                if sw2_mode in ("require", "sw2urdf_compat"):
                    raise RuntimeError(
                        f"sw2urdf_config={sw2_mode} but " + str(e)) from e
                logger.warning("      !!! SW2URDF config warning: "
                      f"{e}; falling back to normal mate inference")
                sw2cfg = None
                sw2_link_names = None
                sw2_force_no_expand = None
                sw2_opened = set()
            if sw2cfg is not None:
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

    # Which sub-assemblies are kept whole: the config's `expand:` /
    # `no_expand:`, the SW2URDF links held above, and otherwise whether
    # anything inside moves.  `strict_min_radius:` (metres) moves the
    # fastener/bearing cut-off that welds a small free axis inside a
    # sub-assembly.  A robot built from hobby servos needs it: the default
    # 3 mm reads their 2.4 mm horn boss as a screw.
    if variant_modes is None:
        policy = RepresentationPolicy.from_config(graph, config,
                                                  hold=sw2_force_no_expand)
    else:
        policy = RepresentationPolicy.for_variant_source(
            graph, config, *variant_modes, hold=sw2_force_no_expand)
    overridden = sorted(name for name in sw2_force_no_expand or ()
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

    # SolidWorks LimitDistance/LimitAngle mates ARE the assembly's real DOFs
    # (see from_graph).  On by default; `use_limit_joints: false` falls back to
    # pure geometry, for the mates inside sub-assemblies too.
    use_limit_joints = policy.use_limit_joints
    weld = True if config is None else config.get("weld_fasteners", True)
    # which parts are fasteners also decides which small bosses may be
    # bearings, whether or not the fasteners are welded afterwards
    fastener_rule = policy.fasteners

    base_held = []         # limit mates on excluded parts that nothing holds
    # without joint rows or an SW2URDF tree the tree is automatic: a limit
    # carried from an excluded part must fit the joint the mates make
    automatic_tree = not joints_section(config) and sw2cfg is None
    excluded = []      # instance paths ``exclude`` removed
    excluded_keys = []  # and their link keys
    comps, adjacency, ground = from_graph(
        graph, exclude=exclude, policy=policy,
        use_limit_joints=use_limit_joints, fasteners=fastener_rule,
        weld_fasteners=weld,
        pkg_dir=os.path.dirname(meshes_dir) if meshes_dir else None,
        hidden_mass=config is None or config.get("hidden_mass", True),
        base_held_out=base_held, check_carried=automatic_tree,
        excluded_out=excluded, excluded_keys_out=excluded_keys)

    if sw2cfg is not None and sw2_link_names is not None:
        # links the configuration defines by a coordinate system alone
        comps = comps + _sw2urdf_frame_components(sw2cfg, sw2_link_names)
        for c in comps:
            ln = sw2_link_names.get(c.name)
            if ln:
                if ln != c.link_name:
                    c.component_key = c.link_name
                c.link_name = ln

    # the names a joint config may use for a part of the assembly: an
    # SW2URDF add-in link names its component too, excluded or not (the
    # first build wrote its rows under those names)
    cad_names = cad_part_names(graph)
    if sw2_link_names:
        cad_names = cad_names | {
            str(ln).lower() for ln in sw2_link_names.values() if ln}

    if sw2_compat and sw2cfg is not None:
        _apply_sw2urdf_inertials(comps, sw2cfg)

    # Joints the source DECLARED (a CAD joint feature, a user, an agent) are
    # taken as given for their pair; only the remaining pairs are inferred.
    # `use_declared_joints: false` ignores them and infers everything.
    if config is None or config.get("use_declared_joints", True):
        apply_declared_joints(comps, adjacency,
                              getattr(graph, "joints", None) or [])

    # Standard hardware (screws/nuts/washers/pins) welds RIGIDLY to whatever it
    # fastens: tag it so its concentric-into-tapped-hole mate is never read as a
    # hinge.  On by default; `weld_fasteners: false` keeps the old behaviour,
    # `fastener:`/`not_fastener:` tune the match.
    if weld:
        extra = config.get("fastener") if config else None
        keep = config.get("not_fastener") if config else None
        fastener_names = set()
        for c in comps:
            if is_fastener_part(c.name, c.part_path, extra=extra, keep=keep):
                c.is_fastener = True
                fastener_names.add(c.name)
        if fastener_names:
            for key, rec in adjacency.items():
                if any(n in fastener_names for n in key):
                    rec["fastener"] = True
            print(f"      fasteners welded fixed: {len(fastener_names)} "
                  f"parts (screws/nuts/washers/pins)")

    # CAD reference axes as a PER-JOINT override: `axis_joints:` says which
    # pair each axis belongs to.  Skipped when an SW2URDF route already
    # supplied the tree (its axes come from the same features, via the
    # author's own mapping).
    ra_mode = str((config or {}).get("reference_axes") or "auto").strip().lower()
    # YAML reads a bare `off:` as the boolean False
    ra_mode = {"false": "off", "true": "auto"}.get(ra_mode, ra_mode)
    if ra_mode not in ("auto", "off"):
        raise _config_error(
            f"reference_axes: {ra_mode!r} is not one of auto, off")
    if ra_mode != "off" and sw2cfg is None:
        apply_reference_axis_overrides(
            comps, adjacency, graph.reference_axes,
            (config or {}).get("axis_joints"))

    if config and config.get("force_fixed"):
        # weld these edges and REBUILD the auto tree around them (editing a
        # type in the joints list keeps the old tree shape; this re-routes)
        index = NameIndex(comps)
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
                    print(f"      force_fixed: {pair[0]} -- {pair[1]} "
                          f"skipped: {', '.join(repr(g) for g in gone)} is "
                          "not in this model (excluded)")
            else:
                raise _config_error(
                    f"force_fixed: {pair} is no mated pair of parts of the "
                    "model -- fix or remove the entry")

    directed = None
    root_rpy = None
    ports = []
    root_link_name = "base_link"
    user_rows = list(joint_rows_as_written(config))
    if user_rows:
        from ..jointcfg import check_row_values

        check_row_values(user_rows)
    row_index = {id(r): i for i, r in enumerate(user_rows)}
    if config:
        base_hint = base_hint or config.get("base")
        if sw2cfg is None:
            directed = resolve_directed(comps, user_rows, adjacency,
                                        row_index=row_index,
                                        cad_names=cad_names,
                                        problems=problems)
        root_rpy = config.get("root_rpy")
        if has_root_link_name(config):
            # falsy -> keep the component's own link name (no rename)
            root_link_name = root_name_of(config)

    sw2_bound = {}
    asked_base = None
    if sw2cfg is not None:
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
            sw2cfg, sw2_unplaced, sw2_exposed_riders, comps, adjacency)
        if mated:
            print("      !!! SW2URDF config: parts exposed in a sub-assembly "
                  "that links moving apart share ride the link of the "
                  "siblings they are rigidly mated to: "
                  + ", ".join(f"{path!r} -> "
                              f"{sw2cfg['links'][main]['link_name']!r}"
                              for path, main in mated.items()))
        unplaced = [path for path in sw2_unplaced if path not in mated]
        if unplaced:
            print("      !!! SW2URDF config: expanding sub-assemblies for the "
                  "parts SW2URDF links name inside them exposes parts no "
                  "SW2URDF link lists, in a sub-assembly links that move "
                  "apart share, mated rigidly to none of them; each becomes "
                  "a link of its own on an inferred joint: "
                  + ", ".join(repr(path) for path in unplaced))
        rider_rows = _sw2urdf_exposed_rows(
            comps, {**sw2_exposed_riders, **mated}, sw2_bound, adjacency)
        sw2_directed = sw2_directed + rider_rows
        if config:
            directed = claimed + resolve_directed(
                comps, user_rows, adjacency, row_index=row_index,
                cad_names=cad_names, problems=problems)
        # component-less config links become ports (empty dummy links); their
        # pose is the authored frame expressed in the parent link's anchor
        for fl in sw2cfg.get("frame_links") or []:
            parent_comp = fl["parent_component"]
            parent_rec = sw2cfg["links"].get(parent_comp) or {}
            parent_anchor = np.asarray(
                parent_rec.get("origin", np.eye(4)), float).reshape(4, 4)
            rel = matrix_relative(parent_anchor,
                                  np.asarray(fl["origin"], float))
            xyz, rpy = matrix_to_xyz_rpy(rel)
            parent_comp = sw2_bound.get(parent_comp, parent_comp)
            parent_link = next((c.link_name for c in comps
                                if c.name == parent_comp), None)
            if parent_link is None:
                _report.note("cad", f"frame link {fl['link_name']!r} parent "
                      f"{parent_comp!r} is not in the model; skipping")
                continue
            ports.append(Port(name=safe_name(fl["link_name"]),
                              parent_link=parent_link,
                              xyz=list(xyz), rpy=list(rpy),
                              joint_name=safe_name(fl["joint_name"] or "")))
        asked_base = base_hint
        base_hint = sw2_bound.get(sw2cfg["root_link"], sw2cfg["root_link"])
        directed, replaced = _sw2urdf_merge_directed(
            sw2_directed, directed or [])
        print("      SW2URDF config: using directed revolute tree "
              f"({len(directed)} joints)")
    base_hint = base_hint or getattr(graph, "base", None)
    if not base_hint and sw2_mode != "off" and sw2_marker and sw2cfg is None:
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
    root_z_offset = (config.get("root_z_offset", 0.0) if config else 0.0)
    root_xyz = (config.get("root_xyz") if config else None)

    base = choose_base(comps, ground, base_hint, adjacency,
                       cad_names=cad_names)
    print(f"      base link: {base.link_name}")
    if asked_base and NameIndex(comps).base(asked_base) is not base:
        # the add-in's configuration fixes the root: a `base:` (or
        # --base) naming another part is not followed
        _report.note(
            "corrected",
            f"base '{asked_base}' ignored: the SW2URDF add-in "
            f"configuration roots the robot at '{base.link_name}'",
            subject="base")
    if base_held:
        attach_base_held_limits(adjacency, base, base_held,
                                check=automatic_tree)
    # the per-link sections and the ports name links as the URDF will (the
    # root's `base_link`, a `link_names:` rename), so they are resolved once
    # the root is known
    link_index = _config_link_index(comps, config, base.link_name,
                                    root_link_name,
                                    excluded=excluded + excluded_keys)
    apply_link_overrides(comps, config, index=link_index)
    # a port on a link no part makes yet (a mirrored limb's) waits for
    # mirror_limbs below; the config's ports come before the SW2URDF frame
    # links
    deferred_ports, port_positions = [], []
    if config:
        ports = resolve_ports(comps, config.get("ports"), index=link_index,
                              deferred=deferred_ports,
                              positions=port_positions,
                              cad_names=cad_names,
                              mirror_specs=config.get("mirror_limbs")) + ports
    closures_out = []
    # authored link frames (CoordSys) -> anchors, so the URDF comes out in
    # the frames the SW2URDF config declares
    anchor_frames = None
    if sw2cfg is not None:
        anchor_frames = {sw2_bound.get(comp, comp): rec["origin"]
                         for comp, rec in sw2cfg["links"].items()
                         if rec.get("origin_name")}
        if anchor_frames:
            print(f"      SW2URDF config: {len(anchor_frames)} authored link "
                  "frame(s) used as anchors")
    # a build variant's source model whose base names a sub-assembly the
    # normal build keeps whole roots at the part it is fixed by -- in the
    # sub-assembly's own frame, the normal build's root frame, which that
    # part need not sit at.  A build whose own `expand:` opens the base
    # sub-assembly has no other build to agree with and keeps the part's
    # frame.
    if sw2cfg is None and base_hint and variant_source:
        found = NameIndex(comps).base_frame(base_hint)
        if found is not None and found[0] is base and not np.allclose(
                found[1], base.world, atol=1e-12):
            anchor_frames = {**(anchor_frames or {}), base.name: found[1]}
            print(f"      root frame: that of sub-assembly '{base_hint}', "
                  f"which {base.link_name} is fixed in")
    up_axis = str((config or {}).get("up_axis", "y")).lower()
    if up_axis not in _VALID_UP_AXES:
        raise ValueError(f"up_axis must be 'y' or 'z', got {up_axis!r}")
    if up_axis == "z":
        print("      up_axis: z (root frame turned from SolidWorks Y-up to Z-up)")
    anchors = {}
    joints = build_tree(comps, adjacency, base, directed=directed,
                        root_rpy=root_rpy, root_z_offset=root_z_offset,
                        root_xyz=root_xyz, closures_out=closures_out,
                        anchor_frames=anchor_frames, anchors_out=anchors,
                        up_axis=up_axis)

    # Named CAD coordinate systems -> frame-only links.  Done here, not with the
    # config ports above, because the pose is expressed in the owning link's
    # ANCHOR frame -- which only exists once the tree is built.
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
                                         sw2_opened)
                 if sw2cfg is not None else None))
        if p.name not in taken]
    if cad_ports:
        print(f"      CAD coordinate systems: {len(cad_ports)} frame-only "
              f"link(s) -- " + ", ".join(f"{p.name} on {p.parent_link}"
                                         for p in cad_ports))
        ports = list(ports) + cad_ports

    # a joint the SW2URDF configuration defines was authored, not inferred
    # from mates: it stays as the author set it
    authored = ({safe_name(str(j["name"])) for j in sw2cfg["joints"]
                 if j.get("name")} if sw2cfg is not None else set())
    # every movable joint is tagged with how likely a motor turns it, for
    # the editor to list the likely ones first; nothing changes unless
    # actuated_joints_only asks for it
    review_joint_drives(joints, comps, adjacency,
                        extra=(config or {}).get("actuators"),
                        keep=(config or {}).get("not_actuator"),
                        authored=authored)
    if config and config.get("actuated_joints_only"):
        made_fixed = set(keep_actuated_joints(
            joints, comps, adjacency, extra=config.get("actuators"),
            keep=config.get("not_actuator"), authored=authored))
        # the relay can move no fixed joint: name none in the closures
        for lc in closures_out:
            for side in ("dependent", "independent"):
                lc[side] = [n for n in lc[side] if n not in made_fixed]

    print(f"      joint types: {_joint_type_summary(joints)}")

    # mass-only is valid only on a FIXED child (its inertial lumps into the fixed
    # parent on export); a movable or root link must keep its geometry, so clear
    # the flag there and say why rather than emit an invisible movable link.
    if any(c.mass_only for c in comps):
        parent_jtype = {j.child: j.jtype for j in joints}
        for c in comps:
            if c.mass_only and parent_jtype.get(c.link_name) != "fixed":
                why = ("it is the base link" if c.link_name == base.link_name
                       else f"its joint is '{parent_jtype.get(c.link_name)}', "
                            f"not fixed")
                _report.note(
                    "corrected",
                    f"mass_only ignored for '{c.link_name}': {why}",
                    subject=c.link_name)
                c.mass_only = False
    _frame_bodiless(comps, joints)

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
    # carry the meshes so the URDF writer can reference them
    for c in comps:
        if c.mesh_file is None:
            for cs in graph.components:
                if cs.name == c.name:
                    c.mesh_file = cs.mesh_file
                    break
    if meshes_dir:
        from ..posed_mesh import pose_whole_instances

        pose_whole_instances(comps, policy.tree, MassModel(policy.tree),
                             meshes_dir)
    n_ports = ", ".join(p.name for p in ports)
    if ports:
        print(f"      output ports: {n_ports}")
    lumped = []
    if sw2cfg is not None:
        lumped = lumped_links(sw2urdf_groups(sw2cfg),
                              {c.name: c.link_name for c in comps})
    model = RobotModel(name=robot_name, components=comps, joints=joints,
                       detected_edges=detected, base_link=base.link_name,
                       ports=ports,
                       root_link_name=root_link_name or base.link_name,
                       loop_closures=closures_out[0] if closures_out else None,
                       lumped_links=lumped, up_axis=up_axis,
                       sw2urdf_hold=frozenset(sw2_force_no_expand or ()),
                       excluded=excluded, excluded_keys=excluded_keys)
    # `mirror_limbs:` builds the side that was never modelled.  It runs HERE --
    # after the tree exists, because reflecting a limb needs its link frames --
    # and its output then goes back through the per-link overrides, so a mass or
    # a frame-only tick set on a generated link behaves exactly as it does on an
    # extracted one.  (It used to run in export.build(), after the overrides had
    # already been applied, where those edits were accepted and silently lost.)
    if config and names_section(config, "link_names"):
        from ..names import emitted_names

        # two links asked for one name: refuse it now, before a mirror_limbs
        # entry or a per-link entry that names one of them stops on what the
        # clash led to (the URDF writer checks again with every link)
        emitted_names(model, [], names_section(config, "link_names"), {})
    not_generated = []
    if config and config.get("mirror_limbs"):
        from ..limb_mirror import mirror_limbs, print_limb_report

        # an SW2URDF configuration roots the robot itself, whatever base:
        planes_of = config if plane_config is None else plane_config
        plane_frame = None if sw2cfg is not None else _mirror_plane_frame(
            comps, planes_of, base_hint, anchors[base.name])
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
            config_ports=len(port_positions))
        print_limb_report(limb_reports)
        not_generated = [r for r in limb_reports if r.get("skip")]
        generated = model.components[before:]
        if generated:
            from ..linkref import model_index
            apply_link_overrides(
                generated, config, warn=False,
                index=model_index(model, names_section(config, "link_names")))
    if deferred_ports:
        # the ports waiting for a generated link, in the config's order
        from ..linkref import model_index

        index = model_index(model, names_section(config, "link_names"))
        placed = list(zip(port_positions, model.ports))
        for i, entry in deferred_ports:
            late = resolve_ports(model.components, [entry], index=index,
                                 cad_names=cad_names,
                                 mirror_specs=(config or {}).get(
                                     "mirror_limbs"))
            placed += [(i, p) for p in late]
        placed.sort(key=lambda ip: ip[0])
        model.ports = ([p for _i, p in placed]
                       + model.ports[len(port_positions):])
    joint_names = name_map_dict(config, "joint_names")
    from ..jointref import JointIndex
    jindex = JointIndex.from_joints(model.joints, joint_names)
    if config:
        model.split_joint_refs = check_joint_refs(config, jindex, cad_names,
                                                  model.components)
    model.joint_names = jindex.resolve_map(joint_names, "joint_names",
                                           keep_unknown=True)
    resolve_mimic_masters(model.joints, joint_names, index=jindex)
    _resign_reversed_followers(model.joints)
    share_link_settings(model)
    if config:
        from ..linkref import model_index
        check_link_refs(config, model_index(model, names_section(config, "link_names")),
                        cad_names, not_generated, model.components)
    return model
