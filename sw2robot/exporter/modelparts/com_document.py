"""Reading from SolidWorks (COM): the SW2URDF attribute, reference geometry,
sub-assemblies, other configurations and the graph state.
"""

from __future__ import annotations

import os

import numpy as np

from .. import read_failures
from ..geometry import transform_to_matrix
from ..instance_tree import instanced_file, split_subgraph_key, subgraph_key
from ..state import (
    ORIGIN,
    ComponentState,
    CoordinateSystemState,
    GraphState,
    LimitJoint,
    MateEdge,
    MateGeo,
    OriginMates,
    ReferenceAxisState,
    SourceInfo,
    SubGraph,
    edge_ends,
)
from ..swcom import (
    as_iface,
    raise_if_dead,
    safe_call,
    safe_prop,
    show_configuration,
)
from . import cad_record
from .com_parts import (
    _component_solving,
    _coordsys_owner_component,
    _document_features,
    _props_key,
    _props_of,
    _reference_axis_state,
    _warn_unsolved_mates,
    build_mate_graph,
    component_appearance_color,
    extract_components,
    extract_coordinate_systems,
    extract_limit_joints,
)
from .mass import _read_part_props
from .records import Component, safe_name
from .ties import clearly_below


def _sw2urdf_attribute_string(attribute, parameter_name):
    """String value of one attribute parameter, or None."""
    parameter_obj = safe_call(attribute, "GetParameter", parameter_name)
    parameter = as_iface(parameter_obj, "IParameter")
    value = safe_call(parameter, "GetStringValue")
    if isinstance(value, (tuple, list)):
        value = next((x for x in value if x), None)
    if value is None:
        return None
    try:
        return str(value)
    except (TypeError, ValueError):
        return None             # a value with no text form: no string


def _sw2urdf_attribute_payload_xml(attribute):
    """Best-effort extraction of the SW2URDF attribute payload XML."""
    return _sw2urdf_attribute_string(attribute, "data")


def _version_key(text):
    """Sort key for a dotted version string; unreadable versions sort first."""
    try:
        return tuple(int(part) for part in str(text).strip().split("."))
    except ValueError:
        return ()


# The SW2URDF attribute names, in the order the add-in looks them up
# (ConfigurationSerialization.cs).
_SW2URDF_ATTRIBUTE_NAMES = (
    "URDF Export Configuration (v1.4)",
    "URDF Export Configuration (v1.3)",
    "URDF Export Configuration",
)


def _find_sw2urdf_attribute(features):
    """Return ``(marker, payload_xml)`` for the attribute the add-in reads.

    Like the add-in, only ``Attribute`` features are looked at and they are
    matched by the attribute's own name, not the feature's: the add-in's
    feature-tree folder carries the attribute name, and the attribute feature
    itself need not.  An assembly can keep several of these attributes (the
    add-in leaves the old entry when it saves in a newer format); the first
    name found in ``_SW2URDF_ATTRIBUTE_NAMES`` order wins.
    """
    found = {}
    unnamed = []
    for fi in features:
        if safe_call(fi, "GetTypeName2") != "Attribute":
            continue
        attribute = as_iface(
            safe_call(fi, "GetSpecificFeature2"), "IAttribute")
        name = str(safe_call(attribute, "GetName") or "")
        if name in _SW2URDF_ATTRIBUTE_NAMES:
            found.setdefault(name, attribute)
        else:
            unnamed.append(attribute)
    for name in _SW2URDF_ATTRIBUTE_NAMES:
        if name in found:
            payload = _sw2urdf_attribute_payload_xml(found[name])
            if payload is None:
                print("      WARN: SW2URDF marker found but attribute payload "
                      "could not be read")
            return name, payload
    return _find_sw2urdf_attribute_by_parameters(unnamed)


def _find_sw2urdf_attribute_by_parameters(attributes):
    """Fallback for an add-in attribute whose own name is generic.

    An assembly saved by the add-in can keep the configuration in an
    attribute named ``Default``; only its feature-tree folder carries the
    configuration name.  Such an attribute is recognised by the parameters
    the add-in writes: ``data`` and ``exporterVersion``.  The highest
    ``exporterVersion`` wins, and the marker is the name the add-in would
    have given that version.
    """
    best = None
    for attribute in attributes:
        version = _sw2urdf_attribute_string(attribute, "exporterVersion")
        if version is None:
            continue
        payload = _sw2urdf_attribute_payload_xml(attribute)
        if not payload:
            continue
        key = _version_key(version)
        if best is None or key > best[0]:
            best = (key, version.strip(), payload)
    if best is None:
        return None, None
    _key, version, payload = best
    marker = f"URDF Export Configuration (v{version})"
    if marker not in _SW2URDF_ATTRIBUTE_NAMES:
        marker = _SW2URDF_ATTRIBUTE_NAMES[-1]
    return marker, payload


def extract_sw2urdf_attribute(doc):
    """Return ``(marker, payload_xml)`` for the SW2URDF attribute feature.

    ``(None, None)`` when the document carries no ``URDF Export
    Configuration`` attribute.  Kept separate from the frame readers so the
    frame-refresh path can update the marker without going through them.
    """
    return _find_sw2urdf_attribute(_document_features(doc))


def resolve_sw2urdf_pids(doc, payload_xml):
    """{stored PID name: current component Name2} for the SW2URDF payload.

    The add-in finds a link's components by persistent ID, which survives a
    rename or a component replaced in place; the name recorded inside the ID
    does not.  Each ID is resolved here through SolidWorks, as the add-in
    does, so the build can match the component the ID means now.  An ID
    SolidWorks cannot resolve is left out (the stored name is used, and the
    build says when that fails).
    """
    if not payload_xml:
        return {}
    import pythoncom
    import win32com.client.dynamic
    from win32com.client import VARIANT

    from ..sw2urdf_import import component_pid_blobs

    # Late-bound on purpose: the typed IModelDocExtension wrapper turns the
    # out ErrorCode into a return value and rejects the by-reference VARIANT
    # the late-bound call needs ("Parameter not optional" without it).
    extension = safe_prop(doc, "Extension")
    if extension is None:
        return {}
    ole = getattr(extension, "_oleobj_", None)
    if ole is not None:
        extension = win32com.client.dynamic.Dispatch(ole)
    out = {}
    unresolved = 0
    failure = None
    for raw, names in component_pid_blobs(payload_xml):
        if not names:
            continue
        err = VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, 0)
        try:
            obj = extension.GetObjectByPersistReference3(
                VARIANT(pythoncom.VT_ARRAY | pythoncom.VT_UI1, raw), err)
        except Exception as exc:
            # counted, and told once after the loop with the first failure
            raise_if_dead(exc, "resolving SW2URDF component IDs")
            obj = None
            failure = failure or exc
        current = safe_prop(obj, "Name2") if obj is not None else None
        if not current:
            unresolved += 1
            continue
        for name in names:
            out[name] = str(current)
    renamed = sorted((k, v) for k, v in out.items()
                     if k.split("@", 1)[0] != v.split("/", 1)[0])
    if renamed:
        print(f"      SW2URDF: {len(renamed)} component(s) renamed or replaced "
              "since the configuration was saved: "
              + ", ".join(f"{k.split('@', 1)[0]} -> {v}" for k, v in renamed[:8])
              + (" ..." if len(renamed) > 8 else ""))
    if unresolved:
        print(f"      WARN: SW2URDF: {unresolved} component ID(s) in the "
              "configuration resolve to no component; their stored names "
              "are used" + (f" (SolidWorks: {failure!r})" if failure else ""))
    return out


def extract_reference_geometry(doc):
    """Return reference geometry and SW2URDF marker data in one feature walk.

    Returns
    -------
    tuple
        ``(coordinate_systems, reference_axes, sw2urdf_marker,
        sw2urdf_config_xml)``.
    """
    coordinate_systems = []
    reference_axes = []
    features = _document_features(doc)
    sw2urdf_marker, sw2urdf_config_xml = _find_sw2urdf_attribute(features)

    extension = as_iface(
        safe_prop(doc, "Extension"), "IModelDocExtension")
    for fi in features:
        name = str(safe_prop(fi, "Name") or "")
        kind = safe_call(fi, "GetTypeName2")
        if kind == "CoordSys":
            data = None
            accessed = False
            try:
                transform = safe_call(
                    extension, "GetCoordinateSystemTransformByName", name)
                data = as_iface(safe_call(fi, "GetDefinition"),
                                "ICoordinateSystemFeatureData")
                if data is not None:
                    # SolidWorks' examples access the feature selections before
                    # reading Transform (and OriginEntity needs them too).  Some
                    # releases return the transform without this call, but use
                    # the documented path here.
                    accessed = bool(safe_call(
                        data, "AccessSelections", doc, None))
                if transform is None and data is not None:
                    transform = safe_prop(data, "Transform")
                if transform is None:
                    raise ValueError("coordinate system has no Transform")
                document_from_frame = transform_to_matrix(transform.ArrayData)
                coordinate_systems.append(CoordinateSystemState(
                    name=name,
                    document_from_frame=[
                        float(x) for x in document_from_frame.flatten()
                    ],
                    owner_component=(_coordsys_owner_component(data, doc)
                                     if accessed else None)))
            except Exception as e:
                print(f"      WARN: coordinate system {name!r} could not be "
                      f"read: {e!r}")
            finally:
                if accessed:
                    safe_call(data, "ReleaseSelectionAccess")
        elif kind == "RefAxis":
            try:
                axis = as_iface(safe_call(fi, "GetSpecificFeature2"), "IRefAxis")
                params = np.asarray(
                    list(safe_call(axis, "GetRefAxisParams") or []), float)
                if params.size < 6:
                    raise ValueError("reference axis has no start/end points")
                start = params[:3]
                end = params[3:6]
                direction = start - end
                norm = float(np.linalg.norm(direction))
                if norm <= 1e-12:
                    raise ValueError("reference axis direction is degenerate")
                reference_axes.append(ReferenceAxisState(
                    name=name,
                    document_point=[float(x) for x in start],
                    document_direction=[float(x) for x in direction / norm],
                ))
            except Exception as e:
                print(f"      WARN: reference axis {name!r} could not be "
                      f"read: {e!r}")

    if coordinate_systems:
        print("      coordinate systems: " +
              ", ".join(repr(c.name) for c in coordinate_systems))
    if reference_axes:
        print("      reference axes: " +
              ", ".join(repr(axis.name) for axis in reference_axes))
    if sw2urdf_marker is not None:
        print(f"      SW2URDF marker: {sw2urdf_marker!r}")
    return (coordinate_systems, reference_axes,
            sw2urdf_marker, sw2urdf_config_xml)


def extract_reference_axes(doc):
    """Return named top-level ``RefAxis`` features in the document frame.

    ``IRefAxis.GetRefAxisParams`` returns ``start + end``.  The official
    SolidWorks URDF Exporter computes ``start - end`` before localizing the
    vector into the selected reference coordinate system, so preserve that
    direction convention for compatible collapsed-joint output.
    """
    out = []
    for fi in _document_features(doc):
        if safe_call(fi, "GetTypeName2") != "RefAxis":
            continue
        axis = _reference_axis_state(fi)
        if axis is not None:
            out.append(axis)
    if out:
        print("      reference axes: " +
              ", ".join(repr(axis.name) for axis in out))
    return out


def extract_part_graph(doc, robot_name, part_path):
    """A single ``.SLDPRT`` -> the same ``(comps, adjacency, ground)`` triple
    ``extract_graph`` returns, but with exactly ONE component and no mates.

    A lone part has no assembly structure to infer a kinematic tree from, so the
    result is a trivial one-link robot: the part itself, at the identity pose in
    its own frame, carrying its SolidWorks-native mass/COM/inertia.  The build
    then emits a 1-link, 0-joint URDF -- useful for a static prop / environment
    object / single rigid body you want in a simulator with an accurate inertial.
    ``adjacency`` is empty and the sole component is its own ground (the base)."""
    # _read_part_props guards every COM call in try/except, so pass the raw doc
    # straight in -- an unguarded as_iface() here would import win32com and blow
    # up the cross-platform unit test on macOS/Linux (there is no SolidWorks).
    material, density, sw, appearance = _read_part_props(doc)
    sw = sw or {}
    ln = safe_name(os.path.splitext(os.path.basename(part_path))[0])
    comp = Component(
        name=ln, link_name=ln, part_path=part_path,
        is_subassembly=False, world=np.eye(4), fixed=True, dof=0,
        material=material, density=density, appearance=appearance,
        sw_mass=sw.get("mass"), sw_com=sw.get("com"),
        sw_inertia=sw.get("inertia"))
    return [comp], {}, [comp.name]


def _snap_unsolved_mates(comps, adjacency, pkg_dir=None):
    """Repair components whose saved pose ignores their CONCENTRIC mate.

    The mate's entity data remembers the SOLVED location while the saved
    transform is the dragged one (see :func:`_warn_unsolved_mates`).  The
    sibling instances both detect the outlier and license the fix: they show
    at what distance from the mate axis this part family is supposed to sit,
    so translate the outlier perpendicular to the axis until it matches.
    Rotation about the axis is left untouched."""
    flagged = _warn_unsolved_mates(comps, adjacency, pkg_dir=pkg_dir)
    if not flagged:
        return
    by_name = {c.name: c for c in comps}
    # original positions of every OTHER instance of each part, for the
    # collapse guard below (snapshot before any moves)
    same_part_pos = {}
    for c in comps:
        same_part_pos.setdefault(c.part_path, []).append(
            (c.name, c.world[:3, 3].copy()))
    for top, (off, best, p, d) in flagged.items():
        c = by_name.get(top)
        if c is None:
            continue
        pos = c.world[:3, 3]
        p = np.asarray(p, float)
        d = np.asarray(d, float)
        v = p - pos
        perp = v - d * float(d @ v)          # shortest path onto the axis
        if np.linalg.norm(perp) < 1e-12:
            continue
        move = perp * (1.0 - best / max(off, 1e-12))
        new_pos = pos + move
        # GUARD: the snap must not stack this part onto a SIBLING instance.
        # The same part is sometimes used in different roles (e.g. a finger
        # part as both the proximal AND the middle phalanx); the proximal one
        # legitimately sits the inter-joint distance off the shared mate axis,
        # so the "sibling sits at 0 mm" outlier test mis-fires and would snap
        # it right on top of its neighbour.  A genuine suppressed-mate repair
        # snaps to an EMPTY axis location, never onto another instance -- so if
        # the target coincides with a sibling, keep the exported pose instead.
        clash = min((float(np.linalg.norm(new_pos - q))
                     for nm, q in same_part_pos.get(c.part_path, [])
                     if nm != top), default=np.inf)
        if clearly_below(clash, 0.003):      # 3 mm: a clear overlap, not a repair
            print(f"      skipped auto-correct of '{top}': snapping "
                  f"{np.linalg.norm(move)*1000:.1f} mm would stack it on a "
                  f"sibling instance (same part in a different role) -- "
                  f"keeping the exported pose")
            continue
        c.world[:3, 3] = new_pos
        print(f"      auto-corrected '{top}': moved {np.linalg.norm(move)*1000:.1f} mm "
              f"onto its mate-solved axis (matching sibling instances)")


def _component_states(comps):
    return [ComponentState(
            name=c.name, link_name=c.link_name, part_path=c.part_path,
            is_subassembly=c.is_subassembly,
            world=[float(x) for x in c.world.flatten()],
            fixed=c.fixed, dof=c.dof, mesh_file=c.mesh_file,
            material=c.material, density=c.density,
            appearance=getattr(c, "appearance", None),
            color=getattr(c, "color", None),
            sw_mass=c.sw_mass, sw_com=c.sw_com, sw_inertia=c.sw_inertia,
            sw_mass_overridden=c.sw_mass_overridden,
            mass_inherited_from=getattr(c, "mass_inherited_from", None),
            mass_target=c.mass_target,
            configuration=getattr(c, "configuration", None),
            solving=getattr(c, "solving", None),
            **(getattr(c, "cad", None) or {}))
            for c in comps]


def _mate_edge(a, b, rec):
    """The :class:`MateEdge` of one adjacency record between ``a`` and ``b``."""
    ax = rec.get("axis")
    mates = [MateGeo(**g) for g in rec.get("mates", [])] or None
    return MateEdge(
        a=a, b=b, types=list(rec.get("types", [])),
        axis_point=([float(x) for x in ax[0]] if ax is not None else None),
        axis_dir=([float(x) for x in ax[1]] if ax is not None else None),
        mates=mates, force_fixed=bool(rec.get("force_fixed", False)))


def _mate_edges(adjacency):
    return [_mate_edge(*edge_ends(key), rec) for key, rec in adjacency.items()]


def origin_mates(origin, limit_joints=(), unresolved=()):
    """:class:`OriginMates` of one assembly level.

    Parameters
    ----------
    origin : dict
        ``origin_out`` of :func:`build_mate_graph`.
    limit_joints : list of dict
        ``origin_out`` of :func:`extract_limit_joints`.
    unresolved : iterable of str
        ``unresolved_out`` of :func:`build_mate_graph`.

    Returns
    -------
    OriginMates
        Edges sorted by component, so the file does not depend on the order
        SolidWorks lists components in.
    """
    return OriginMates(
        edges=[_mate_edge(name, ORIGIN, origin[name]) for name in sorted(origin)],
        limit_joints=[LimitJoint(**j) for j in limit_joints],
        unresolved=sorted(unresolved))


def to_graph_state(comps, adjacency, ground, robot_name, source_assembly,
                   assembly_mesh=None, subassemblies=None, deep_worlds=None,
                   hidden=None, limit_joints=None, coordinate_systems=None,
                   subassembly_coordinate_systems=None, reference_axes=None,
                   sw2urdf_marker=None, sw2urdf_config_xml=None,
                   part_coordinate_systems=None, configuration=None,
                   configurations=None, subassembly_limit_joints=None,
                   deep_solving=None, subassembly_configurations=None,
                   origin=None, subassembly_origin=None, deep_colors=None,
                   subassembly_reference_axes=None, part_reference_axes=None):
    """The :class:`GraphState` of an extraction.  ``origin`` and
    ``subassembly_origin`` (keyed as ``subassemblies``) are the
    :class:`OriginMates` of each level; None where they were not read."""
    subs = {}
    for path, (scomps, sadj, sground) in (subassemblies or {}).items():
        subs[path] = SubGraph(configuration=(subassembly_configurations or {})
                              .get(path),
                              components=_component_states(scomps),
                              edges=_mate_edges(sadj),
                              ground=sorted(sground),
                              origin=(subassembly_origin or {}).get(path),
                              coordinate_systems=list(
                                  (subassembly_coordinate_systems or {})
                                  .get(path, [])),
                              reference_axes=list(
                                  (subassembly_reference_axes or {})
                                  .get(path, [])),
                              limit_joints=[
                                  LimitJoint(**j) for j in
                                  (subassembly_limit_joints or {})
                                  .get(path, [])])
    return GraphState(robot_name=robot_name, source_assembly=source_assembly,
                      components=_component_states(comps),
                      edges=_mate_edges(adjacency), ground=sorted(ground),
                      origin=origin,
                      assembly_mesh=assembly_mesh,
                      coordinate_systems=list(coordinate_systems or []),
                      part_coordinate_systems={
                          k: list(v) for k, v in
                          (part_coordinate_systems or {}).items() if v},
                      reference_axes=list(reference_axes or []),
                      part_reference_axes={
                          k: list(v) for k, v in
                          (part_reference_axes or {}).items() if v},
                      sw2urdf_marker=sw2urdf_marker,
                      sw2urdf_config_xml=sw2urdf_config_xml,
                      subassemblies=subs,
                      deep_worlds=deep_worlds or {}, hidden=hidden or [],
                      deep_solving=deep_solving or {},
                      deep_colors=deep_colors or None,
                      limit_joints=[LimitJoint(**j) for j in
                                    (limit_joints or [])],
                      configuration=configuration,
                      configurations=list(configurations or []),
                      source=_solidworks_source())


def _solidworks_source():
    from ... import __version__
    return SourceInfo(cad="solidworks", extractor=f"sw2robot {__version__}")


def capture_deep_worlds(doc, solving_out=None, colors_out=None):
    """(worlds, hidden): full Name2 -> 16-float ROOT-frame transform for
    EVERY component at every depth (GetComponents(False) returns the
    flattened tree), plus the names of components that are HIDDEN.  Records
    the AS-POSED state, so flexible sub-assembly instances keep their own
    internal poses.  Hidden components are omitted from the build, like
    SolidWorks omits them from rendering, except a hidden part a visible
    part's only joint hangs on: that one is kept as a frame-only link (see
    :func:`_hidden_anchors`).

    ``solving_out``, a dict, receives the Solve as mode of every NESTED
    sub-assembly as the root assembly solves it (see
    ``GraphState.deep_solving``): an assembly can set an instance it places
    apart from the default in the instance's parent document.
    ``colors_out``, a dict, receives the appearance set on every NESTED
    component as the root assembly shows it, None where there is none (see
    ``GraphState.deep_colors``)."""
    out, hidden = {}, []
    for c in list(safe_call(doc, "GetComponents", False) or []):
        ct = as_iface(c, "IComponent2")
        name = safe_prop(ct, "Name2")
        if not name:
            continue
        if solving_out is not None and "/" in name and str(
                safe_prop(ct, "GetPathName") or "").lower().endswith(".sldasm"):
            mode = _component_solving(ct)
            if mode is not None:
                solving_out[name] = mode
        if colors_out is not None and "/" in name:
            colors_out[name] = component_appearance_color(ct)
        if safe_call(ct, "GetSuppression") == 0:
            continue            # not in the robot (it may still hold a transform)
        visible = safe_prop(ct, "Visible")
        if not visible:
            hidden.append(name)
            # a hidden component is left out of the build (but for an anchor,
            # which keeps its frame when it has one): no transform is no loss
            td = safe_prop(ct, "Transform2")
            try:
                world = transform_to_matrix(td.ArrayData)
            except Exception as e:
                raise_if_dead(e, "reading a hidden component's placement",
                              name)
                continue
        else:
            world = read_failures.component_world(ct, name)
            if world is None:   # recorded
                continue
        out[name] = [float(x) for x in world.flatten()]
    if hidden:
        print(f"      {len(hidden)} HIDDEN components recorded")
    return out, hidden


def _subgraph_doc(ct, path, sw, opened_docs):
    """The document of a sub-assembly: the one the parent resolved, else a
    throwaway copy (added to ``opened_docs``); None, with a warning, when
    there is neither."""
    md = safe_call(ct, "GetModelDoc2") if ct is not None else None
    if md is None and sw is not None:
        try:
            md = sw.open_copy(path)
            opened_docs.append(md)
        except Exception as e:
            raise_if_dead(e, "opening a sub-assembly", path)
            print(f"      WARN: cannot open sub-assembly "
                  f"{os.path.basename(path)}: {e!r}")
            return None
    if md is None:
        print(f"      WARN: no document for sub-assembly "
              f"{os.path.basename(path)}; internals not extracted")
    return md


def _show_subgraph_config(md, path, cfg):
    """Show the configuration an instance references; whether it was asked
    for without an error.

    The file may be SAVED on a different one, where the children reference
    other configs of their own parts (a hinge clevis plate becomes a 22 mm
    spacer) or are suppressed -- reading the saved-active state then extracts
    the wrong internals."""
    try:
        show_configuration(as_iface(md, "IModelDoc2"), cfg)
    except Exception as e:
        raise_if_dead(e, f"switching to configuration {cfg!r}", path)
        print(f"      WARN: could not switch {os.path.basename(path)} to "
              f"configuration {cfg!r}: {e!r}")
        return False
    return True


def _read_subgraph(md, key, out, progress=None, coordinate_systems_out=None,
                   part_coordinate_systems_out=None, part_frames_scanned=None,
                   limit_joints_out=None, known_props=None, origin_out=None,
                   reference_axes_out=None, part_reference_axes_out=None):
    """Read the internals ``md`` shows into ``out[key]``; return the
    sub-assemblies among them, as ``(part_path, component, configuration)``.
    ``origin_out``, a dict, receives the :class:`OriginMates` of ``key``."""
    path, config = split_subgraph_key(key)
    subcomps = extract_components(
        md, progress=progress, owner_path=path,
        part_coordinate_systems_out=part_coordinate_systems_out,
        part_frames_scanned=part_frames_scanned, known_props=known_props,
        part_reference_axes_out=part_reference_axes_out)
    origin = {} if origin_out is not None else None
    unresolved = set()
    subadj, subground = build_mate_graph(md, subcomps, origin, unresolved)
    out[key] = (subcomps, subadj, subground)
    if coordinate_systems_out is not None:
        coordinate_systems_out[key] = extract_coordinate_systems(
            md, owners=True)
    if reference_axes_out is not None:
        reference_axes_out[key] = extract_reference_axes(md)
    origin_limits = [] if origin_out is not None else None
    if limit_joints_out is not None:
        limit_joints_out[key] = extract_limit_joints(md, subcomps,
                                                     origin_limits, origin)
    if origin_out is not None:
        origin_out[key] = origin_mates(origin, origin_limits, unresolved)
    cad_record.read_assembly(key, md)
    print(f"      sub-assembly {os.path.basename(path)}"
          f"{f' ({config})' if config else ''}: "
          f"{len(subcomps)} children, {len(subadj)} internal mate pairs")
    live = {}
    for c in list(safe_call(md, "GetComponents", True) or []):
        ct = as_iface(c, "IComponent2")
        live[safe_prop(ct, "Name2")] = ct
    return [(sc.part_path, live.get(sc.name),
             getattr(sc, "configuration", None))
            for sc in subcomps if instanced_file(sc)]


def extract_subgraphs(doc, comps, sw=None, progress=None,
                      coordinate_systems_out=None,
                      part_coordinate_systems_out=None,
                      part_frames_scanned=None,
                      limit_joints_out=None, configurations_out=None,
                      others_out=None, origin_out=None,
                      reference_axes_out=None, part_reference_axes_out=None):
    """{part_path: (comps, adjacency, ground)} for every unique sub-assembly
    appearing in ``comps``, RECURSIVELY (each sub-assembly's own internals in
    its own local frame), each in the configuration its first instance
    references.  Prefers the in-memory doc the parent resolved;
    falls back to opening a throwaway copy.  ``progress(link_name)`` is
    forwarded per child component (see :func:`extract_components`) so the load
    indicator shows which part is being read.  ``limit_joints_out``, when
    given, receives ``{part_path: [limit joint spec, ...]}`` for the limit
    mates authored inside each sub-assembly (see :func:`extract_limit_joints`);
    ``configurations_out`` receives ``{part_path: configuration}``, and
    ``others_out`` the ``(part_path, component, configuration)`` of each
    instance in another configuration, for
    :func:`extract_other_configurations`; ``origin_out`` the
    :class:`OriginMates` of each key; ``reference_axes_out`` the
    ``[ReferenceAxisState, ...]`` drawn in each sub-assembly document.
    ``part_reference_axes_out`` is forwarded to :func:`extract_components`
    for the parts inside."""
    live = {}
    for c in list(safe_call(doc, "GetComponents", True) or []):
        ct = as_iface(c, "IComponent2")
        live[safe_prop(ct, "Name2")] = ct

    out = {}
    out_cfg = {}
    opened_docs = []
    work = [(c.part_path, live.get(c.name),
             getattr(c, "configuration", None))
            for c in comps if instanced_file(c)]
    while work:
        path, ct, cfg = work.pop(0)
        if not path:
            continue
        if path in out:
            if (others_out is not None and cfg and out_cfg.get(path)
                    and out_cfg[path] != cfg):
                others_out.append((path, ct, cfg))
            continue
        md = _subgraph_doc(ct, path, sw, opened_docs)
        if md is None:
            continue
        if cfg and _show_subgraph_config(md, path, cfg):
            out_cfg[path] = cfg
        work += _read_subgraph(
            md, path, out, progress=progress,
            coordinate_systems_out=coordinate_systems_out,
            part_coordinate_systems_out=part_coordinate_systems_out,
            part_frames_scanned=part_frames_scanned,
            limit_joints_out=limit_joints_out, origin_out=origin_out,
            reference_axes_out=reference_axes_out,
            part_reference_axes_out=part_reference_axes_out)
    if sw is not None:
        for md in opened_docs:
            sw.close_doc(md)
    if configurations_out is not None:
        configurations_out.update(out_cfg)
    return out


def extract_other_configurations(others, subgraphs, configurations, on_read,
                                 sw=None, comps=(), progress=None,
                                 coordinate_systems_out=None,
                                 part_coordinate_systems_out=None,
                                 part_frames_scanned=None,
                                 limit_joints_out=None, origin_out=None,
                                 reference_axes_out=None,
                                 part_reference_axes_out=None):
    """Add to ``subgraphs`` the internals in each further configuration an
    instance references: the children's configurations, poses and suppression
    differ between them.

    Run it when everything else has been read AND exported.  Showing a
    configuration again after another one can rebuild a part without some of
    its features, so what was read in the first configuration must not need it
    again.  For the same reason each configuration is finished (``on_read``
    exports its meshes) before the next one is shown, and a file whose record
    is known in a configuration is not read in it again.

    Parameters
    ----------
    others : list of tuple
        ``others_out`` of :func:`extract_subgraphs`.
    subgraphs : dict
        Its result; gets ``{key: (comps, adjacency, ground)}`` with the keys
        of :func:`~.instance_tree.subgraph_key`.
    configurations : dict
        Its ``configurations_out``; gets the configuration of each new key.
    on_read : callable
        Called with each new key once ``subgraphs`` holds it, and with the
        components in it whose record was read for it.
    sw : SolidWorks, optional
        Opens a copy of a file whose document the parent does not give.
    comps : list of Component
        The top-level components, whose records are known too.
    progress, coordinate_systems_out, part_coordinate_systems_out, \
    part_frames_scanned, limit_joints_out, origin_out, reference_axes_out, \
    part_reference_axes_out
        As for :func:`extract_subgraphs`.
    """
    from ..mesh import active_config  # lazy: mesh imports model back

    known = {}

    def remember(components):
        for c in components:
            if c.part_path:
                known.setdefault(_props_key(c.part_path, c.configuration), c)

    remember(comps)
    for scomps, _adj, _ground in subgraphs.values():
        remember(scomps)
    opened_docs = []
    unread = set()          # keys whose configuration could not be shown
    work = list(others)
    while work:
        path, ct, cfg = work.pop(0)
        if not path or (path in subgraphs
                        and (not cfg or configurations.get(path) in (None, cfg))):
            continue
        # a file met only inside another configuration has no first one yet
        key = subgraph_key(path, cfg) if path in subgraphs else path
        if key in subgraphs or key in unread:
            continue
        md = _subgraph_doc(ct, path, sw, opened_docs)
        if md is None:
            unread.add(key)
            continue
        if cfg:
            shown = _show_subgraph_config(md, path, cfg)
            if key != path and not (shown and active_config(md) == str(cfg)):
                # internals read now would be another configuration's
                unread.add(key)
                print(f"      WARN: {os.path.basename(path)} does not show "
                      f"its configuration {cfg!r}; its instances in it get "
                      f"the internals of {configurations[path]!r}")
                continue
            if shown:
                configurations[key] = cfg
        work += _read_subgraph(
            md, key, subgraphs, progress=progress,
            coordinate_systems_out=coordinate_systems_out,
            part_coordinate_systems_out=part_coordinate_systems_out,
            part_frames_scanned=part_frames_scanned,
            limit_joints_out=limit_joints_out, origin_out=origin_out,
            reference_axes_out=reference_axes_out,
            part_reference_axes_out=part_reference_axes_out,
            known_props={k: _props_of(c) for k, c in known.items()})
        scomps = subgraphs[key][0]
        fresh = []
        for c in scomps:
            same = known.get(_props_key(c.part_path, c.configuration)) \
                if c.part_path else None
            if same is None:
                fresh.append(c)
            else:
                c.mass_inherited_from = same.mass_inherited_from
        on_read(key, fresh)
        remember(scomps)
    if sw is not None:
        for md in opened_docs:
            sw.close_doc(md)
