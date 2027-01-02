"""SolidWorks assembly (or single part) -> URDF/ROS package, split into two phases.

  extract  (SLOW, needs SolidWorks): open a throwaway copy, pull the CAD graph
           + per-link coloured 3DXML meshes, write ``graph.json``.  Run once.
  build    (FAST, no SolidWorks): graph.json + joint config -> URDF/package.
           Re-run freely while tweaking base / exclude / axes / limits / root.

  export   = extract + build (one shot).

    uv run python -m sw2robot.exporter.export  <assembly.sldasm> [-o OUT] [-n NAME] [--ros-pkg|--ros2 [--visual-format F] [--collision-format F]]
    uv run python -m sw2robot.exporter.extract <assembly.sldasm> [-o OUT] [-n NAME]
    uv run python -m sw2robot.exporter.build   <pkg_dir> [--config c.yaml] [--base ..] [--exclude ..]

A single ``.SLDPRT`` is also accepted anywhere a ``.SLDASM`` is: a lone part has
no mates to infer a kinematic tree from, so it yields a trivial 1-link, 0-joint
URDF carrying the part's SolidWorks-native mass/COM/inertia -- handy for a static
prop / environment object / single rigid body in a simulator.
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import os
import re
import sys
from pathlib import Path

from sw2robot._cached_file import replace_bytes, replace_file
from sw2robot._text_io import open_lf

from . import dropped, jointcfg, read_failures
from .instance_tree import split_subgraph_key
from .link_table import write_link_table
from .mesh import (
    _SAVE_OPTS,
    CadSources,
    _unique_part_names,
    active_config,
    export_failed,
    export_meshes,
    export_part_mesh,
    export_subgraph_meshes,
    save_as_into,
    stamp_3dxml_headers,
    verify_meshes,
)
from .mirror import apply_mirror_mass_inheritance, print_mirror_report
from .model import (
    capture_deep_worlds,
    extract_coordinate_systems,
    extract_frames_and_axes,
    extract_graph,
    extract_limit_joints,
    extract_other_configurations,
    extract_part_graph,
    extract_reference_axes,
    extract_reference_geometry,
    extract_subgraphs,
    extract_sw2urdf_attribute,
    origin_mates,
    resolve_sw2urdf_pids,
    safe_name,
    to_graph_state,
)
from .modelparts import cad_record
from .output_room import check_run_fits
from .state import CoordinateSystemState, GraphState, ReferenceAxisState
from .swcom import (
    SW_DOC_PART,
    SolidWorks,
    SolidWorksUnavailable,
    as_iface,
    doc_type_for,
    ensure_alive,
    extraction_scope,
    safe_call,
    safe_prop,
    saved_in,
    show_configuration,
    solidworks_job_lock,
)
from .urdf_writer import replace_text, write_ros_package
from .write_failure import OutputNotWritten, raise_if_save_refused

logger = logging.getLogger(__name__)

GRAPH_FILE = "graph.json"


def configuration_names(cad_path, sw=None, visible=False):
    """Configuration names in a .SLDASM/.SLDPRT, WITHOUT opening it.

    ``ISldWorks::GetConfigurationNames`` reads them straight off the closed
    file, so a UI can offer the choice up front instead of paying the
    multi-minute assembly load first.  Pass a live ``SolidWorks`` session as
    ``sw`` to reuse it; otherwise a private one is started and shut down.

    Returns ``[]`` when the file has none to report -- callers should treat
    that as "just use the saved-active one", not as an error.  Which one IS
    saved-active is not knowable without opening the document; that is why the
    extract's ``configuration=None`` (keep whatever the file was saved on)
    stays the default.
    """
    cad_path = os.path.abspath(cad_path)
    with solidworks_job_lock():
        if sw is not None:
            names = safe_call(sw.app, "GetConfigurationNames", cad_path)
        else:
            with SolidWorks(visible=visible) as own:
                names = safe_call(own.app, "GetConfigurationNames", cad_path)
    return [str(n) for n in (names or [])]


def _tolerant_console():
    """Don't let a non-ASCII component name (e.g. a Turkish 'gövde') crash a
    print on a legacy console code page (Japanese cp932, ...)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError, OSError):
            pass    # a stream that cannot be reconfigured keeps its encoding


def _pkg_paths(assembly_path, out_dir, robot_name):
    if robot_name is None:
        robot_name = safe_name(os.path.splitext(os.path.basename(assembly_path))[0])
    else:
        robot_name = safe_name(robot_name)
    if out_dir is None:
        out_dir = os.path.join(os.getcwd(), "output")
    pkg_dir = os.path.join(out_dir, robot_name)
    return robot_name, pkg_dir


def _stamp_headers(pkg_dir, _say):
    """Give every .3dxml in the package the author from SW2URDF_3DXML_AUTHOR
    (unset: keep the Windows login SolidWorks wrote) and its own name as the
    title, cached meshes included -- see mesh.stamp_3dxml_headers."""
    paths = [os.path.join(d, f) for d, _, fs in os.walk(pkg_dir)
             for f in fs if f.lower().endswith(".3dxml")]
    n = stamp_3dxml_headers(paths)
    if n:
        _say(f"rewrote the 3DXML header of {n} mesh(es)")


# ---------------------------------------------------------------- extract
def read_other_configurations(sw, others, comps, subgraphs, configurations,
                              meshes_dir, by_path, mesh_prefixes, sources=None,
                              mesh_progress=None, **read):
    """Read and export the sub-assemblies' further configurations, one after
    the other, once the rest of the extract is done with the documents.

    Parameters
    ----------
    sw : SolidWorks
        The session.
    others, configurations : list, dict
        ``others_out`` and ``configurations_out`` of
        :func:`~.model.extract_subgraphs`.
    comps, subgraphs : list, dict
        The top-level components and the sub-graphs read so far; the new ones
        are added to ``subgraphs``.
    meshes_dir : str
        The package's ``meshes`` folder.
    by_path, mesh_prefixes : dict, set
        The meshes and mesh name prefixes of the exports so far.
    sources : CadSources, optional
        The extraction's :class:`~.mesh.CadSources`; made from ``subgraphs``
        when not given.
    mesh_progress : callable, optional
        ``(done, total, name)`` before each part's mesh; see
        :func:`~.mesh.export_subgraph_meshes`.
    **read
        Passed to :func:`~.model.extract_other_configurations`.

    Returns
    -------
    int
        How many meshes were exported or shared.
    """
    counts = []
    if sources is None:
        sources = CadSources(subgraphs)

    def finish(key, fresh):
        # only the records read now: the mirror check reads a part in the
        # configuration its document shows at the moment
        print_mirror_report(apply_mirror_mass_inheritance(
            sw.app, [], {key: (fresh, *subgraphs[key][1:])}))
        counts.append(export_subgraph_meshes(
            sw.app, {key: subgraphs[key]}, meshes_dir, by_path=by_path, used=mesh_prefixes,
            settled=frozenset(by_path), sources=sources,
            progress=mesh_progress))

    extract_other_configurations(others, subgraphs, configurations, finish,
                                 sw=sw, comps=comps, **read)
    return sum(counts)


def _extract_part_into(sw, part_path, pkg_dir, meshes_dir, robot_name, _say):
    """Extraction body for a single ``.SLDPRT``: one link, no joints.

    A lone part carries no assembly structure, so there is nothing to infer a
    kinematic tree from -- we emit a trivial one-link robot with the part's
    SolidWorks-native mass/COM/inertia and its mesh.  See
    :func:`sw2robot.exporter.model.extract_part_graph`."""
    _say(f"opening copy of {os.path.basename(part_path)} (loading the part) ...")
    doc = sw.open_copy(part_path)

    _say("reading part mass properties ...")
    comps, adjacency, ground = extract_part_graph(doc, robot_name, part_path)

    _say("exporting part mesh ...")
    export_part_mesh(doc, comps[0], meshes_dir)
    _stamp_headers(pkg_dir, _say)

    _say("saving graph.json ...")
    (coordinate_systems,
     reference_axes,
     sw2urdf_marker,
     sw2urdf_config_xml) = extract_reference_geometry(doc)
    graph = to_graph_state(
        comps, adjacency, ground, robot_name, part_path,
        coordinate_systems=coordinate_systems,
        reference_axes=reference_axes,
        sw2urdf_marker=sw2urdf_marker,
        sw2urdf_config_xml=sw2urdf_config_xml)
    graph.sw2urdf_pid_names = resolve_sw2urdf_pids(doc, sw2urdf_config_xml)
    graph.read_failures = read_failures.collected()
    graph.save(os.path.join(pkg_dir, GRAPH_FILE))
    sw.close_doc(doc)
    return pkg_dir


PART_FRAMES_CACHE = "part_frames_cache.json"


def _saved_stat(path):
    """``os.stat`` of the file the component ``path`` is saved in
    (:func:`~.swcom.saved_in`: a component kept inside its parent assembly
    is saved in that parent), or None when that file cannot be found."""
    source = saved_in(path)
    if source is None:
        return None
    try:
        return os.stat(source)
    except OSError:
        return None


def _part_frames_cache_load(pkg_dir):
    """``(frames, axes, scanned)`` remembered from an earlier extraction here.

    Walking a part's feature tree looking for ``CoordSys`` features is the
    single most expensive step of an extraction -- 121 s of a measured 410 s run
    on a 62-part assembly, which found zero coordinate systems -- and its answer
    changes only when the part FILE changes.  So cache it across runs keyed on
    (mtime, size), the same rule the mesh cache uses.  ``scanned`` maps
    ``lower-cased path -> path`` and deliberately INCLUDES the parts that have
    no coordinate system: those are the ones worth not walking again.  The
    same walk reads the part's reference axes (``axes``), so they share the
    cache.  A record without the ``axes`` key is from before they were read:
    its part is not ``scanned``, so a scan walks it again, but its frames are
    kept for an extraction that does not scan part files.

    The paths are component identities; (mtime, size) are those of the file
    the part is saved in (:func:`_saved_stat`).
    """
    frames, axes, scanned = {}, {}, {}
    try:
        with open(os.path.join(pkg_dir, PART_FRAMES_CACHE), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return frames, axes, scanned    # no cache / unreadable: just re-scan
    for key, rec in (data.get("parts") or {}).items():
        src = rec.get("path") or key
        st = _saved_stat(src)
        if st is None:
            continue                    # moved or deleted -> re-scan
        if st.st_size != rec.get("size") or st.st_mtime != rec.get("mtime"):
            continue                    # edited -> re-scan
        try:
            got = [CoordinateSystemState(**d) for d in (rec.get("frames") or [])]
            got_axes = [ReferenceAxisState(**d)
                        for d in (rec.get("axes") or [])]
        except (TypeError, ValueError):
            continue                    # stale schema -> re-scan
        if "axes" in rec:
            scanned[key] = src
        if got:
            frames[src] = got
        if got_axes:
            axes[src] = got_axes
    return frames, axes, scanned


def _part_frames_cache_save(pkg_dir, frames, scanned, axes=None):
    """Persist what this run learned so the next extraction can skip the walk.

    Never fails the export: a cache that cannot be written just means the next
    run pays the walk again.

    Frames of a part that is not in ``scanned`` came from a cache without
    axes (:func:`_part_frames_cache_load`); they are written back that way.
    """
    parts = {}
    for key, src in {**{src.lower(): src for src in frames}, **scanned}.items():
        st = _saved_stat(src)
        if st is None:
            continue                    # a temp copy that is already gone
        parts[key] = {
            "path": src,
            "mtime": st.st_mtime,
            "size": st.st_size,
            "frames": [cs.model_dump() for cs in (frames.get(src) or [])],
        }
        if key in scanned:
            parts[key]["axes"] = [
                ax.model_dump() for ax in ((axes or {}).get(src) or [])]
    def write(tmp):
        with open_lf(tmp) as f:
            json.dump({"version": 1, "parts": parts}, f, indent=1)

    try:
        replace_file(os.path.join(pkg_dir, PART_FRAMES_CACHE), write)
    except OSError as e:
        logger.warning(f"      note: part-frame cache not written ({e!r})")


def _extract_into(sw, assembly_path, pkg_dir, meshes_dir, robot_name, _say,
                  _part=None, configuration=None, scan_part_frames=False,
                  snapshot=False):
    """Extraction body against an already-running SolidWorks session.  ``_part``
    (optional) reports the part currently being read, for the load indicator.
    ``configuration`` -- extract THIS assembly configuration instead of the
    file's saved-active one (configs can suppress whole components, e.g. a
    bench-mount frame present in one variant only).  ``snapshot`` -- one
    capture of several (:func:`sw2robot.exporter.snapshots.capture`): the
    configuration must be activated and rebuilt on a copy, or nothing is
    extracted."""
    if doc_type_for(assembly_path) == SW_DOC_PART:
        return _extract_part_into(sw, assembly_path, pkg_dir, meshes_dir,
                                  robot_name, _say)
    _say(f"opening copy of {os.path.basename(assembly_path)} "
         f"(loading the assembly) ...")
    doc = sw.open_copy(assembly_path)
    if snapshot:
        try:
            md = as_iface(doc, "IModelDoc2")
            cfgs = [str(c) for c in (safe_call(md, "GetConfigurationNames") or [])]
            used_cfg = configuration or str(
                md.ConfigurationManager.ActiveConfiguration.Name)
            _activate_configuration(sw, doc, md, cfgs, used_cfg)
            _say(f"extracting configuration {used_cfg!r}")
        except BaseException:
            sw.close_doc(doc)
            raise
        return _capture_assembly(sw, assembly_path, pkg_dir, meshes_dir,
                                 robot_name, _say, _part, scan_part_frames,
                                 doc, cfgs, used_cfg)
    # surface the choice: extracts silently follow the file's SAVED-ACTIVE
    # configuration, which is not necessarily the one on the user's screen
    cfgs, used_cfg = [], None
    try:
        md = as_iface(doc, "IModelDoc2")
        cfgs = [str(c) for c in (safe_call(md, "GetConfigurationNames") or [])]
        active = md.ConfigurationManager.ActiveConfiguration.Name
        if len(cfgs) > 1:
            _say(f"assembly configurations: {cfgs} (saved-active: {active!r})")
        if configuration and configuration != active:
            if show_configuration(md, configuration):
                _say(f"switched to configuration {configuration!r}")
            else:
                print(f"      WARN: configuration {configuration!r} not found; "
                      f"staying on {active!r}")
        # what is ACTUALLY in effect -- a rejected switch must not be recorded
        # as if it had happened
        used_cfg = str(md.ConfigurationManager.ActiveConfiguration.Name)
        if len(cfgs) > 1:
            _say(f"extracting configuration {used_cfg!r}")
    except Exception as e:
        if configuration:
            logger.warning(f"      WARN: could not switch configuration ({e!r})")
    return _capture_assembly(sw, assembly_path, pkg_dir, meshes_dir,
                             robot_name, _say, _part, scan_part_frames, doc,
                             cfgs, used_cfg)


def _activate_configuration(sw, doc, md, names, name):
    """Activate and rebuild configuration ``name`` of ``doc``, a disposable
    copy, or raise: a snapshot must never hold another configuration."""
    if str(safe_prop(doc, "GetTitle")) in getattr(sw, "_reused_titles", set()):
        raise ValueError("Close the open assembly to extract configurations from a copy")
    active = str(md.ConfigurationManager.ActiveConfiguration.Name)
    if name not in names or (active != name
                             and not show_configuration(md, name)):
        raise ValueError(f"cannot activate configuration {name!r}")
    if not md.EditRebuild3():
        raise ValueError(f"cannot rebuild configuration {name!r}")
    if str(md.ConfigurationManager.ActiveConfiguration.Name) != name:
        raise ValueError(f"SolidWorks did not activate configuration {name!r}")


def _save_assembly_mesh(doc, whole, assembly_path, _say):
    """Save the whole assembly's 3DXML to ``whole``; return its file name, or
    None when SolidWorks wrote nothing.  A file that could not be written
    stops the run (:func:`~.mesh.export_failed`)."""
    step = "the full-assembly mesh export"
    try:
        ext = as_iface(doc.Extension, "IModelDocExtension")

        def save(short):
            res = ext.SaveAs(short, 0, _SAVE_OPTS, None, 0, 0)
            ok = res[0] if isinstance(res, (tuple, list)) else res
            if not (ok and os.path.exists(short)):
                raise_if_save_refused(whole, step, short)
                return False
            # this SaveAs does not go through _save_3dxml, so give it the
            # same treatment: a part used with two configurations lands as
            # two same-named Reference3D nodes that collapse into one when
            # the file is read back (see mesh._dedupe_reference_names)
            n_dup = _unique_part_names(short)
            if n_dup:
                _say(f"assembly mesh: disambiguated {n_dup} config "
                     f"variant(s) sharing a part name")
            return True

        if not save_as_into(whole, save, step):
            return None
        return os.path.basename(whole)
    except Exception as e:
        export_failed(e, "the full-assembly mesh export", assembly_path, whole)
        logger.warning(f"      assembly 3dxml raised {e!r}")
        return None


def _in_extraction_scope(fn):
    """Run ``fn`` in :func:`~sw2robot.exporter.swcom.extraction_scope`, so
    what is read once per document (the mate features) is read once per
    extraction."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        with extraction_scope():
            return fn(*args, **kwargs)
    return run


@_in_extraction_scope
def _capture_assembly(sw, assembly_path, pkg_dir, meshes_dir, robot_name,
                      _say, _part, scan_part_frames, doc, cfgs, used_cfg):
    """Read the open ``doc`` into ``pkg_dir`` (graph.json + meshes)."""
    _say("reading components + mates ...")
    # frames authored INSIDE part files, collected during the per-part
    # mass-property read (no extra document loads).  Seeded from the disk cache
    # so an unchanged part file is never walked twice; `scanned` is shared with
    # extract_subgraphs so one part appearing in several sub-assemblies -- or
    # under two referenced configurations -- is walked ONCE.
    part_coordinate_systems, part_reference_axes, part_frames_scanned = \
        _part_frames_cache_load(pkg_dir)
    if part_frames_scanned:
        _say(f"part frames: {len(part_frames_scanned)} unchanged part file(s) "
             f"reused from cache")
    if not scan_part_frames:
        # Loud on purpose.  Skipping this is a real (if usually empty)
        # reduction in what gets extracted, so never let it look like the
        # frames simply were not there -- name the recovery command.
        _say("part frames: NOT scanning .SLDPRT files for coordinate "
             "systems and reference axes (the default -- it is the slowest "
             "step of an extract and most parts have none).  ASSEMBLY-level frames and "
             "reference axes are still read, and cached part frames are "
             "kept.  If a PART authors its own frame or axis, get it with "
             "--part-frames, or without a full re-extract: "
             "sw2urdf-extract <pkg_dir> --refresh frames --attach")
    frames_out = part_coordinate_systems if scan_part_frames else None
    axes_out = part_reference_axes if scan_part_frames else None
    # a component whose file is missing or broken comes back suppressed,
    # like one suppressed on purpose: tell those (read_failures)
    dropped.report_dropped(doc, sw.open_error(assembly_path),
                           sw.search_folders(assembly_path))
    origin, unresolved = {}, set()
    comps, adjacency, ground = extract_graph(
        doc, robot_name, assembly_path, progress=_part,
        part_coordinate_systems_out=frames_out,
        part_frames_scanned=part_frames_scanned, origin_out=origin,
        unresolved_out=unresolved, part_reference_axes_out=axes_out)
    (coordinate_systems,
     reference_axes,
     sw2urdf_marker,
     sw2urdf_config_xml) = extract_reference_geometry(doc)
    sw2urdf_pid_names = resolve_sw2urdf_pids(doc, sw2urdf_config_xml)
    _say(f"found {len(comps)} components, {len(adjacency)} mate pairs")
    if not comps:
        # a SolidWorks that died leaves no components either: say so, not
        # that the part files are missing
        ensure_alive(sw, "reading the components")
        sw.close_doc(doc)
        raise ValueError(
            "no usable components -- SolidWorks opened the assembly but every "
            "component is suppressed or unresolved (see the 'skipped ...' note "
            "above). This almost always means the .SLDASM's referenced part / "
            "sub-assembly files could not be found next to it: a lone .SLDASM "
            "copied into Downloads has no .SLDPRT parts to resolve against. "
            "Open it from its original folder (with its parts present), or use "
            "SolidWorks 'Pack and Go' to gather the assembly + all references "
            "into one folder and point sw2robot at the .SLDASM inside it.")

    _say("reading limit mates (sliders/hinges) ...")
    origin_limits = []
    limit_joints = extract_limit_joints(doc, comps, origin_limits, origin)
    cad_record.read_assembly(None, doc)
    if limit_joints:
        _say(f"found {len(limit_joints)} limit-mate joint(s)")

    # before the sub-assembly walk, which can switch a document the assembly
    # shows to another configuration
    deep_solving, deep_colors = {}, {}
    deep_worlds, hidden = capture_deep_worlds(
        doc, solving_out=deep_solving, colors_out=deep_colors)

    _say("reading sub-assembly internals ...")
    subassembly_coordinate_systems = {}
    subassembly_reference_axes = {}
    subassembly_limit_joints = {}
    subassembly_configurations = {}
    subassembly_origin = {}
    other_configurations = []
    subgraphs = extract_subgraphs(
        doc, comps, sw=sw, progress=_part,
        coordinate_systems_out=subassembly_coordinate_systems,
        limit_joints_out=subassembly_limit_joints,
        origin_out=subassembly_origin,
        configurations_out=subassembly_configurations,
        others_out=other_configurations,
        part_coordinate_systems_out=frames_out,
        part_frames_scanned=part_frames_scanned,
        reference_axes_out=subassembly_reference_axes,
        part_reference_axes_out=axes_out)

    # A SolidWorks mirror copy inherits geometry but not per-body materials or
    # an Override Mass Properties value, so its weight silently falls back to
    # the 1000 kg/m^3 default.  Take the source part's mass properties back --
    # only where the copy's own were never set (see exporter.mirror).  This runs
    # AFTER extract_subgraphs so the sub-assembly internals are corrected too:
    # a movable sub-assembly is expanded at build time and ITS children become
    # the links, while a rigid one keeps a document total that SolidWorks summed
    # from the wrong child density -- both need the fix, from the same plans.
    # Most per-part reads above turn ANY COM failure into "no value", so a
    # SolidWorks that died during one of them leaves only empty-looking parts
    # behind.  Check at each stage that it is still there (see ensure_alive).
    ensure_alive(sw, "reading components, mates and sub-assemblies")
    print_mirror_report(
        apply_mirror_mass_inheritance(sw.app, comps, subgraphs))
    ensure_alive(sw, "the mirror mass check")

    by_path = {}
    mesh_prefixes = set()
    # which files each cached mesh must be as new as: the tree read above
    sources = CadSources(subgraphs)
    def mesh_progress(i, total, name):
        _say(f"exporting mesh {i}/{total}: {name}")

    n = export_meshes(
        sw.app, doc, comps, meshes_dir, progress=mesh_progress,
        by_path=by_path, sources=sources)
    if subgraphs:
        _say("exporting sub-assembly internal meshes ...")
        n += export_subgraph_meshes(sw.app, subgraphs, meshes_dir,
                                    by_path=by_path, used=mesh_prefixes,
                                    sources=sources, progress=mesh_progress)
    ensure_alive(sw, "mesh export")
    _say("exporting full assembly mesh ...")
    # absolute: SolidWorks resolves a relative SaveAs path against its OWN cwd,
    # not ours, so a relative `-o output` dir fails the export (see _save_3dxml)
    whole = os.path.abspath(
        os.path.join(pkg_dir, robot_name + "_assembly.3dxml"))
    whole_rel = _save_assembly_mesh(doc, whole, assembly_path, _say)

    if other_configurations:
        _say("reading sub-assemblies in their other configurations ...")
        n += read_other_configurations(
            sw, other_configurations, comps, subgraphs,
            subassembly_configurations, meshes_dir, by_path, mesh_prefixes,
            sources=sources, mesh_progress=mesh_progress, progress=_part,
            coordinate_systems_out=subassembly_coordinate_systems,
            limit_joints_out=subassembly_limit_joints,
            origin_out=subassembly_origin,
            part_coordinate_systems_out=frames_out,
            part_frames_scanned=part_frames_scanned,
            reference_axes_out=subassembly_reference_axes,
            part_reference_axes_out=axes_out)
        ensure_alive(sw, "reading the other configurations")

    # Read every mesh back and compare it with what the file says it holds.
    # An export that hands geometry to a loader and never checks it can be
    # silently WRONG -- two configuration variants of one part collapsing into
    # one shape, superimposed, with the part COUNT still correct.  This makes
    # that class of failure visible instead of shipping it into the URDF.
    _say("verifying meshes read back whole ...")
    written = sorted(
        os.path.join(meshes_dir, f) for f in os.listdir(meshes_dir)
        if f.lower().endswith(".3dxml"))
    if whole_rel:
        written.append(whole)
    _stamp_headers(pkg_dir, _say)
    verify_meshes(written, say=_say)

    _say(f"{n} meshes exported; saving graph.json ...")

    graph = to_graph_state(comps, adjacency, ground, robot_name,
                           assembly_path, assembly_mesh=whole_rel,
                           subassemblies=subgraphs, deep_worlds=deep_worlds,
                           deep_solving=deep_solving,
                           deep_colors=deep_colors,
                           hidden=hidden, limit_joints=limit_joints,
                           coordinate_systems=coordinate_systems,
                           reference_axes=reference_axes,
                           sw2urdf_marker=sw2urdf_marker,
                           sw2urdf_config_xml=sw2urdf_config_xml,
                           subassembly_coordinate_systems=
                           subassembly_coordinate_systems,
                           subassembly_limit_joints=subassembly_limit_joints,
                           subassembly_configurations=
                           subassembly_configurations,
                           subassembly_reference_axes=
                           subassembly_reference_axes,
                           part_coordinate_systems=part_coordinate_systems,
                           part_reference_axes=part_reference_axes,
                           configuration=used_cfg, configurations=cfgs,
                           origin=origin_mates(origin, origin_limits,
                                               unresolved),
                           subassembly_origin=subassembly_origin)
    graph.sw2urdf_pid_names = sw2urdf_pid_names
    cad_record.apply(graph)
    graph.read_failures = read_failures.collected()
    graph.save(os.path.join(pkg_dir, GRAPH_FILE))
    _part_frames_cache_save(pkg_dir, part_coordinate_systems,
                            part_frames_scanned, part_reference_axes)
    sw.close_doc(doc)
    return pkg_dir


def extract(assembly_path, out_dir=None, robot_name=None, visible=False,
            progress=None, sw=None, configuration=None, attach=False,
            scan_part_frames=False, all_configurations=False):
    """SolidWorks -> graph.json (+ per-link 3DXML).  ``progress(msg)`` -- if
    given -- receives short human-readable status strings at each stage and once
    per exported mesh, so a UI can show how far along the (multi-minute) extract
    is.  Pass an existing ``SolidWorks`` session as ``sw`` to reuse it across
    many assemblies (batch); otherwise a private one is started and shut down.
    ``attach=True`` connects to the USER'S already-running SolidWorks instead
    (their documents are left untouched); if the assembly is already open
    there, the multi-minute reopen is skipped entirely.  No fallback: with no
    running SolidWorks to attach to this raises ``SolidWorksUnavailable``.

    ``scan_part_frames`` -- walk every PART file's feature tree looking for
    coordinate systems.  OFF by default: it is the single most expensive step of
    an extract (measured 90-121 s of a 410 s run on a 62-part assembly, which
    found zero frames) because it costs a COM round trip per feature, whereas
    frames authored in the ASSEMBLY -- the usual place -- are read either way
    and cost one document walk.  When a .SLDPRT does carry its own named frame,
    either pass True or add them afterwards with :func:`refresh_frames`, which
    needs no full re-extract; the skip is announced through ``progress`` so it
    is never a silent loss.  Either way results are cached per part file in
    ``part_frames_cache.json`` (mtime+size keyed), so a repeat extract into the
    same output dir never re-walks an unchanged part.

    ``all_configurations`` -- also capture every other top-level
    configuration of the assembly from a disposable copy
    (:mod:`sw2robot.exporter.snapshots`), so the package can switch between
    them, and build variants from them, without SolidWorks; ``configuration``
    picks the one the package starts on.  OFF by default: each configuration
    costs one more extraction.  Not with ``attach``, which reads the user's
    open document."""
    _tolerant_console()
    import time as _time
    t_state = {"last": _time.time()}

    def _say(msg):
        now = _time.time()
        dt = now - t_state["last"]
        t_state["last"] = now
        stamp = f" [+{dt:.1f}s]" if dt >= 0.05 else ""
        print("[extract] " + msg + stamp)
        if progress:
            progress(msg + stamp)

    # per-part read progress -- a transient "now reading <part>" for the load
    # indicator.  THROTTLED (200+ parts would otherwise flood the log) and routed
    # straight to ``progress`` (not _say): no console line, no timing stamp, and
    # tagged 'reading part:' so the UI shows the name without a stage banner.
    part_state = {"last": 0.0}

    def _part(name):
        if not progress:
            return
        now = _time.time()
        if now - part_state["last"] < 0.2:
            return
        part_state["last"] = now
        progress(f"reading part: {name}")

    assembly_path = os.path.abspath(assembly_path)
    robot_name, pkg_dir = _pkg_paths(assembly_path, out_dir, robot_name)
    # before SolidWorks is asked for anything and anything is written: is
    # the folder short enough for the package (extracted, then built)?
    check_run_fits(pkg_dir, robot_name, "extraction", extract=True)
    meshes_dir = os.path.join(pkg_dir, "meshes")
    os.makedirs(meshes_dir, exist_ok=True)

    # CommandInProgress for the whole extraction: 19x on every COM call, see
    # SolidWorks._begin_api_batch.  Scoped so the user's session never keeps it.
    # The job lock is taken BEFORE the session starts, so the spawned-or-shared
    # decision SolidWorks() makes cannot race another job (see
    # swcom.SW_JOB_MUTEX_NAME).
    if all_configurations and attach:
        raise ValueError("all_configurations captures each configuration from "
                         "a copy; it cannot attach to the open document")

    def run(session):
        from . import snapshots

        if all_configurations and doc_type_for(assembly_path) != SW_DOC_PART:
            names = _assembly_configurations(session, assembly_path)
            if len(names) > 1:
                def one(dest, name):
                    # each configuration's graph keeps its own failed reads
                    with (read_failures.collecting(tell=_say),
                          cad_record.recording(tell=_say)):
                        _extract_into(session, assembly_path, str(dest),
                                      str(dest / "meshes"), robot_name, _say,
                                      _part, configuration=name,
                                      scan_part_frames=scan_part_frames,
                                      snapshot=True)

                return snapshots.capture(pkg_dir, names, configuration, one, _say)
        # failed reads are told once, when the reading ends (read_failures)
        with (read_failures.collecting(tell=_say),
              cad_record.recording(tell=_say)):
            _extract_into(session, assembly_path, pkg_dir, meshes_dir,
                          robot_name, _say, _part, configuration=configuration,
                          scan_part_frames=scan_part_frames)
        # the saved configurations no longer match the package root
        Path(pkg_dir, snapshots.INDEX).unlink(missing_ok=True)

    old_titles = _old_copy_titles(pkg_dir)
    if sw is not None:
        with solidworks_job_lock(progress=_say), sw.api_batch():
            run(sw)
    else:
        with solidworks_job_lock(progress=_say):
            sw_ctx = (SolidWorks(attach=True) if attach
                      else SolidWorks(visible=visible))
            with sw_ctx as sw_own, sw_own.api_batch():
                run(sw_own)

    _drop_old_copy_titles(pkg_dir, old_titles, _say)
    print(f"  graph: {os.path.join(pkg_dir, GRAPH_FILE)}")
    _report_parts_without_mesh(pkg_dir, _say)
    return pkg_dir


#: What an older ``SolidWorks.open_copy`` put into the names of the virtual
#: parts at the top of the assembly: it opened the copy under the title
#: ``<stem>_sw2urdf_<8 random characters>``, and SolidWorks names a virtual
#: part after the document that holds it (``plate^<title>-1``).  Group 1 is
#: the part that changed at every extraction.
_OLD_COPY_TITLE = re.compile(
    r"\^[^\"\\^]*?(_sw2urdf_[a-z0-9_]{8})(?=-\d|\.sld)", re.IGNORECASE)


def _old_copy_titles(pkg_dir):
    """The random parts ``pkg_dir``'s graph.json holds in names (see
    :data:`_OLD_COPY_TITLE`); empty for a new package or a newer one."""
    try:
        text = Path(pkg_dir, GRAPH_FILE).read_text(encoding="utf-8")
    except FileNotFoundError:
        return set()
    except (OSError, UnicodeDecodeError) as e:
        raise OSError(f"cannot read {os.path.join(pkg_dir, GRAPH_FILE)} "
                      f"to carry its names over: {e!r}") from e
    return set(_OLD_COPY_TITLE.findall(text))


def _drop_old_copy_titles(pkg_dir, titles, say):
    """Carry the settings of a package extracted by an older sw2robot over to
    the names this extraction gave: drop each random part ``titles``
    (:func:`_old_copy_titles` before the extraction) from the package's
    ``*.yaml`` files, where the user's settings name links, joints and
    components.  ``plate_robot_sw2urdf_ab12cd34_1`` becomes
    ``plate_robot_1`` -- the name the copy, which now keeps its file's name,
    gives.  The random part is unique to one extraction, so nothing else
    matches it."""
    if not titles:
        return
    for path in sorted(Path(pkg_dir).glob("*.yaml")):
        data = path.read_bytes()
        new = data
        for title in sorted(titles):
            new = new.replace(title.encode("ascii"), b"")
        if new != data:
            replace_bytes(str(path), new)
            say(f"{path.name}: names of virtual parts renamed from the older "
                f"random copy title ({', '.join(sorted(titles))} dropped)")


def _report_parts_without_mesh(pkg_dir, say=print):
    """Tell ``say`` (the console and the editor's job log) which parts of the
    package just extracted have no mesh, and why
    (:func:`~.read_failures.parts_without_geometry`): the last lines of the
    run, so a part left out is not lost in the log."""
    path = os.path.join(pkg_dir, GRAPH_FILE)
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        graph = json.load(f)
    for line, warns in read_failures.geometry_lines(
            read_failures.parts_without_geometry(graph),
            unknown="the log above says why"):
        say(f"{'WARN: ' if warns else ''}{line}")


def _assembly_configurations(sw, assembly_path):
    """The top-level configurations of the closed ``assembly_path``, checked
    (:func:`sw2robot.exporter.snapshots.validate`)."""
    from . import snapshots

    names = [str(n) for n in (safe_call(sw.app, "GetConfigurationNames",
                                        assembly_path) or [])]
    if not names:
        # some sessions only list them on the opened document
        doc = sw.open_copy(assembly_path)
        try:
            md = as_iface(doc, "IModelDoc2")
            names = [str(n) for n in (safe_call(md, "GetConfigurationNames") or [])]
        finally:
            sw.close_doc(doc)
    snapshots.validate(names)
    return names


# ---------------------------------------------------------------- refresh
def _file_key(path):
    """Lower-cased file name of ``path``, split on EITHER separator --
    graph.json carries Windows paths even when it is read on POSIX (the
    build/test path), where os.path.basename would keep the whole string."""
    return str(path).replace("\\", "/").rsplit("/", 1)[-1].lower()


def _live_subassembly_docs(doc):
    """``basename(path).lower() -> open ModelDoc2`` for every loaded
    sub-assembly occurrence in ``doc``, at any depth.  Matched by file name
    because a copied session records temp-dir paths in graph.json while an
    attached one records the originals -- the basename is the stable part."""
    out = {}
    for c in list(safe_call(doc, "GetComponents", False) or []):
        ct = as_iface(c, "IComponent2")
        path = safe_prop(ct, "GetPathName") or ""
        if not str(path).lower().endswith(".sldasm"):
            continue
        key = _file_key(path)
        if key in out:
            continue
        md = safe_call(ct, "GetModelDoc2")
        if md is not None:
            out[key] = md
    return out


def refresh_frames(target, out_dir=None, robot_name=None, visible=False,
                   attach=False, sw=None, progress=None):
    """Partial re-extract: re-read ONLY the named frames -- the top-level
    coordinate systems + reference axes, and those of the already-extracted
    sub-assemblies and parts -- into an existing ``graph.json``.

    Components, mates, mass properties, deep worlds and meshes are left
    untouched, so this is a handful of feature-tree reads instead of a full
    assembly walk: seconds instead of minutes when iterating on frame
    selection (e.g. the PR #178 coordinate-frame work).  Combine with
    ``attach=True`` while the assembly is open in the user's SolidWorks and
    even the document open is skipped.

    ``target`` is either the extracted package dir (the one holding
    ``graph.json``) or the source assembly path (the package dir is then
    derived exactly like :func:`extract` does from ``out_dir``/``robot_name``).
    The frames are read from whatever configuration the document opens with
    (in attach mode: the one on the user's screen); a package holding saved
    configurations (:mod:`sw2robot.exporter.snapshots`) has its active one
    activated on a copy, and that configuration's snapshot is updated too.
    Requires a prior full extract -- there is deliberately NO fallback to
    one."""
    _tolerant_console()
    import time as _time
    t0 = _time.time()

    def _say(msg):
        print("[refresh] " + msg)
        if progress:
            progress(msg)

    target = os.path.abspath(target)
    if os.path.isdir(target):
        pkg_dir = target
        assembly_path = None
    else:
        assembly_path = target
        _, pkg_dir = _pkg_paths(target, out_dir, robot_name)
    graph_path = os.path.join(pkg_dir, GRAPH_FILE)
    if not os.path.exists(graph_path):
        raise FileNotFoundError(
            f"{graph_path} not found -- '--refresh frames' only updates an "
            f"existing extraction; run a full extract once first")
    from . import snapshots

    graph = GraphState.load(graph_path)
    index = snapshots.read(pkg_dir)
    if snapshots.pending(index, graph.configuration) is not None:
        raise ValueError("Build the selected configuration before refreshing its frames")
    if assembly_path is None:
        assembly_path = graph.source_assembly
    if not os.path.exists(assembly_path):
        raise FileNotFoundError(
            f"source assembly not found: {assembly_path}")

    def _refresh_into(sw_sess):
        _say(f"opening {os.path.basename(assembly_path)} (instant when it is "
             f"already open in an attached SolidWorks) ...")
        doc = sw_sess.open_copy(assembly_path)
        try:
            if index:
                md = as_iface(doc, "IModelDoc2")
                _activate_configuration(
                    sw_sess, doc, md,
                    [str(c) for c in (safe_call(md, "GetConfigurationNames") or [])],
                    graph.configuration)
            _say("re-reading coordinate systems + reference axes ...")
            graph.coordinate_systems = extract_coordinate_systems(
                doc, owners=True)
            graph.reference_axes = extract_reference_axes(doc)
            (graph.sw2urdf_marker,
             graph.sw2urdf_config_xml) = extract_sw2urdf_attribute(doc)
            graph.sw2urdf_pid_names = resolve_sw2urdf_pids(
                doc, graph.sw2urdf_config_xml)
            if graph.subassemblies:
                live = _live_subassembly_docs(doc)
                several = {split_subgraph_key(key)[0]
                           for key in graph.subassemblies
                           if split_subgraph_key(key)[1]}
                for key, sub in graph.subassemblies.items():
                    path = split_subgraph_key(key)[0]
                    md = live.get(_file_key(path))
                    if md is None:
                        print(f"      WARN: {os.path.basename(path)} is not "
                              f"loaded in this session; keeping its cached "
                              f"coordinate systems and reference axes")
                        continue
                    # not switched to it: returning a document to a
                    # configuration can ruin its geometry, and an attached
                    # session's documents are the user's
                    if (path in several
                            and active_config(md) != sub.configuration):
                        print(f"      WARN: {os.path.basename(path)} does not "
                              f"show its configuration {sub.configuration!r}; "
                              f"keeping that one's cached coordinate systems "
                              f"and reference axes (extract again to read them)")
                        continue
                    sub.coordinate_systems = extract_coordinate_systems(
                        md, owners=True)
                    sub.reference_axes = extract_reference_axes(md)
            # frames drawn inside PART files: re-read from the loaded part
            # documents.  This session's paths may be temp-dir copies while
            # graph.json holds the originals, so key them back onto the paths
            # the graph already uses (same basename rule as sub-assemblies).
            known = {}
            for cs in graph.components:
                if cs.part_path:
                    known.setdefault(_file_key(cs.part_path), cs.part_path)
            for sub in graph.subassemblies.values():
                for cs in sub.components:
                    if cs.part_path:
                        known.setdefault(_file_key(cs.part_path), cs.part_path)
            # start from what the graph already knows: a part whose document is
            # not loaded in this session keeps its cached frames instead of
            # silently losing them (same rule as the sub-assemblies above)
            part_frames = dict(graph.part_coordinate_systems)
            part_axes = dict(graph.part_reference_axes or {})
            seen_parts, unloaded = set(), 0
            for c in list(safe_call(doc, "GetComponents", False) or []):
                ct = as_iface(c, "IComponent2")
                path = str(safe_prop(ct, "GetPathName") or "")
                if not path or path.lower().endswith(".sldasm"):
                    continue
                key = _file_key(path)
                if key in seen_parts:
                    continue
                seen_parts.add(key)
                md = safe_call(ct, "GetModelDoc2")
                if md is None:
                    unloaded += 1
                    continue
                frames, axes = extract_frames_and_axes(md)
                target = known.get(key, path)
                # read successfully and it has none any more: a frame or axis
                # the author DELETED must disappear from graph.json too
                for found, store in ((frames, part_frames), (axes, part_axes)):
                    if found:
                        store[target] = found
                    else:
                        store.pop(target, None)
            if unloaded:
                print(f"      WARN: {unloaded} part document(s) are not loaded "
                      f"in this session; keeping their cached coordinate "
                      f"systems and reference axes")
            graph.part_coordinate_systems = part_frames
            graph.part_reference_axes = part_axes or None
        finally:
            sw_sess.close_doc(doc)

    # same job lock and job-scoped settings (search folders) as extract();
    # failed reads are told once, when the reading ends (read_failures)
    with read_failures.collecting(tell=_say) as failed:
        if sw is not None:
            with solidworks_job_lock(progress=_say), sw.api_batch():
                _refresh_into(sw)
        else:
            with solidworks_job_lock(progress=_say):
                sw_ctx = (SolidWorks(attach=True) if attach
                          else SolidWorks(visible=visible))
                with sw_ctx as sw_own, sw_own.api_batch():
                    _refresh_into(sw_own)

    # only the frames were read again: what else failed at the extraction stays
    kept = [f for f in graph.read_failures if f.kind != "frame"]
    graph.read_failures = kept + [f for f in read_failures.as_states(failed)
                                  if f not in kept]
    graph.save(graph_path)
    if index:
        graph.save(str(snapshots.snapshot_dir(pkg_dir, index, graph.configuration)
                       / GRAPH_FILE))
    n_sub = sum(len(s.coordinate_systems)
                for s in graph.subassemblies.values())
    n_part = sum(len(v) for v in graph.part_coordinate_systems.values())
    n_axes = sum(len(s.reference_axes or [])
                 for s in graph.subassemblies.values())
    n_axes += sum(len(v) for v in (graph.part_reference_axes or {}).values())
    _say(f"graph.json frames updated in {_time.time() - t0:.1f}s: "
         f"{len(graph.coordinate_systems)} coordinate system(s), "
         f"{len(graph.reference_axes)} reference axis/axes"
         + (f", {n_sub} sub-assembly frame(s)" if graph.subassemblies else "")
         + (f", {n_part} part frame(s)" if n_part else "")
         + (f", {n_axes} sub-assembly or part axis/axes" if n_axes else ""))
    print(f"  graph: {graph_path}")
    return pkg_dir


def _loop_closures_cfg(model, joint_overrides, link_overrides=None):
    """The runtime-IK relay config from ``model.loop_closures``, its links and
    joints named as the URDF names them, and ``frame`` the URDF name of the
    base link, the frame of each closure's ``point`` and ``axis``.

    Parameters
    ----------
    model : RobotModel
    joint_overrides : dict
        The model's ``joint_names`` (keyed by joint id).
    link_overrides : dict, optional
        The config's ``link_names:``.

    Returns
    -------
    dict or None
        ``{closures, dependent, independent, frame}``; None without a
        closed loop.

    Raises
    ------
    ValueError
        When a closure names a link the model does not have.
    """
    lc = getattr(model, "loop_closures", None)
    if not lc:
        return None
    from .linkref import model_known_parts
    from .model import CLOSURE_ROOT_LINK, loop_closure_link_keys, safe_name
    from .names import component_output_names
    from .rigid_groups import lumped_holders
    jo = joint_overrides or {}

    def jn(n):
        return safe_name(jo.get(n, n))

    keys = loop_closure_link_keys(model)
    urdf_links = component_output_names(
        model.components, model.base_link,
        getattr(model, "root_link_name", "") or model.base_link,
        link_overrides, **model_known_parts(model))

    # the URDF writer folds each lumped link into its fixed parent; a closure
    # end on one is on the link that now holds that part.  ``point`` and
    # ``axis`` are in the base link's frame, which no fold moves.
    holders = lumped_holders(model)

    def ln(n):
        key = keys.get(n)
        key = holders.get(key, key) if key is not None else None
        if key not in urdf_links:
            raise ValueError(
                f"closed loop names link {n!r}, which the model does not "
                "have")
        return urdf_links[key]

    closures = []
    for c in lc["closures"]:
        a, b = ln(c["link_a"]), ln(c["link_b"])
        if a == b:
            print(f"      note: the closed loop between {c['link_a']} and "
                  f"{c['link_b']} closes inside {a}, which their lumped "
                  "links fold into; it is rigid there and dropped")
            continue
        closures.append(dict(c, link_a=a, link_b=b))
    if not closures:
        return None
    return {
        "closures": closures,
        "dependent": [jn(n) for n in lc["dependent"]],
        "independent": [jn(n) for n in lc["independent"]],
        "frame": ln(CLOSURE_ROOT_LINK),
    }


# ---------------------------------------------------------------- build
def dropped_geometry_exempt(model, graph=None):
    """Component names whose geometry is missing from the URDF ON PURPOSE.

    A ``frame_only:`` / ``mass_only:`` link has no shape by request, and a
    component the build left out (``exclude:``, hidden in SolidWorks; the
    model's ``left_out``, filled by the build as it drops them) is not in
    the model at all,
    so the dropped-geometry check must not report either as an accidentally
    lost part.  Shared with the editor's export path: the two callers have to
    agree on this or one of them starts warning about links the user
    deliberately stripped.

    Parameters
    ----------
    model : RobotModel
        The built model.  Its ``left_out`` lists the instance paths the build
        left out on purpose, matched there by name or by the component's own
        link name.
    graph : dict or GraphState, optional
        The extract.  Every path of its ``deep_worlds`` at or below one of
        these is exempt too: a sub-assembly left out, or kept as a link
        without shape (a hidden one other parts hang on), takes its parts
        with it.  A part ``exclude:`` takes out of a sub-assembly kept whole
        is in ``left_out`` too; one the build keeps (and reports) is not
        exempt, even when its name holds the pattern.

    Returns
    -------
    set of str
        Component names and instance paths to leave out of the check.
    """
    from .name_index import within

    exempt = {c.name for c in model.components
              if getattr(c, "frame_only", False)
              or getattr(c, "mass_only", False)}
    exempt.update(model.left_out)
    if exempt and graph is not None:
        worlds = (graph.get("deep_worlds") if isinstance(graph, dict)
                  else getattr(graph, "deep_worlds", None)) or {}
        paths = tuple(exempt)
        exempt.update(key for key in worlds
                      if any(within(key, path) for path in paths))
    return exempt


def world_link_root_name(config, world_link=None):
    """The name of the root link ``world_link`` (else the config's
    ``world_link:``) puts above the model's base, None when it puts none.

    The build roots the URDF there (:func:`world_link_kwargs`); whoever
    tells that root from the robot's base asks here."""
    from .urdf_writer import WORLD_LINK_NAME

    if world_link is None:
        world_link = (config.get("world_link") if isinstance(config, dict)
                      else None)
    if not world_link:
        return None
    return world_link if isinstance(world_link, str) else WORLD_LINK_NAME


def world_link_kwargs(graph, config, world_link=None):
    """The ``write_urdf`` / ``render_urdf`` keywords for the URDF's root.

    A `world` root at the CAD assembly origin: ``world_link`` if given, else
    the joint config's ``world_link:``, else off.  Whether the model is
    welded to the CAD origin is a property of the model (a fixture: yes; a
    mobile robot: no), not of the output format, so --isaac does not imply
    it.  A NAME instead of true roots the URDF at a link of that name,
    placed at the assembly coordinate system of that name (a mobile robot's
    base_footprint).  The build and the editor's variant preview both take
    their root from here, so the two agree.

    Raises
    ------
    ValueError
        When the name is no coordinate system of the top assembly.
    """
    if world_link is None:
        world_link = (config.get("world_link") if isinstance(config, dict)
                      and config.get("world_link") is not None else False)
    out = {"world_link": bool(world_link)}
    if isinstance(world_link, str):
        frame = next((cs for cs in graph.coordinate_systems or []
                      if cs.name == world_link), None)
        if frame is None:
            known = sorted(cs.name for cs in graph.coordinate_systems or [])
            raise ValueError(
                f"world_link: {world_link!r} names no coordinate system of "
                f"the top assembly; it has {known}")
        out["world_link_name"] = world_link
        out["world_frame"] = frame.document_from_frame
    return out


def _reporting(fn):
    """Run the build ``fn`` collecting its notes, and write them beside the
    package as the report of the URDF it returns
    (:mod:`sw2robot.exporter.report`)."""
    import functools

    from . import report

    @functools.wraps(fn)
    def wrapper(pkg_dir, *args, **kwargs):
        with report.collecting() as notes:
            urdf_path = fn(pkg_dir, *args, **kwargs)
        # build() returns the URDF path as it joined it onto pkg_dir (relative
        # to the working directory, not to pkg_dir)
        path = report.write_report(pkg_dir, os.path.abspath(urdf_path), notes)
        if notes:
            print(f"  Report: {path}")
        return urdf_path
    return wrapper


def _sharing_meshes(fn):
    """Run the build ``fn`` decoding each mesh file once
    (:func:`~.ros_mesh.shared_meshes`): the dropped-geometry check and the
    packages it writes read the same meshes."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        from .ros_mesh import shared_meshes
        with shared_meshes():
            return fn(*args, **kwargs)
    return wrapper


def package_config(pkg_dir, config_path=None, fresh_config=False):
    """The joint config a build of ``pkg_dir`` uses.

    The one place that decides it: ``config_path`` when given; otherwise the
    package's own ``<robot>.joints.yaml`` (the file the editor saves every
    edit to) when it exists; otherwise None, and the build writes a template
    there.  ``fresh_config`` asks for that template even over an existing
    file (``--fresh-config``).

    Raises
    ------
    OSError, ValueError
        When ``graph.json`` cannot be read (only asked without a config).
    """
    if config_path:
        return config_path
    if fresh_config:
        return None
    robot = GraphState.load(os.path.join(pkg_dir, GRAPH_FILE)).robot_name
    own = os.path.join(pkg_dir, robot + ".joints.yaml")
    return own if os.path.isfile(own) else None


@_reporting
@_sharing_meshes
def build(pkg_dir, config_path=None, base_hint=None, exclude=None,
          ros_pkg=False, density=None, ros_version=1, ros_pkg_name=None,
          ros_urdf_name=None, ros_robot_name=None, collision="copy",
          coacd_quality="balanced", merge_fixed=False, ros_mesh_dir=None,
          check_geometry=True, mujoco=False, mujoco_pkg_name=None,
          mujoco_name=None, mujoco_fixed_base=False, mujoco_actuator="position",
          mujoco_kp=50.0, mujoco_kv=None, mujoco_armature=0.0,
          mujoco_self_collision=False,
          mujoco_backemf_damping=True, visual_format="dae", isaac=False,
          isaac_pkg_name=None, world_link=None, glb_up="z", variant=None,
          collision_format="stl", combine_link_meshes=False,
          share_part_meshes=False, fresh_config=False, options=None):
    """Build the URDF (and the requested packages) from ``pkg_dir``.

    The joint config is the one :func:`package_config` names: without
    ``config_path`` the package's own ``<robot>.joints.yaml`` is used and
    left as it is; a template is written only when there is none, or when
    ``fresh_config`` asks for one.

    With ``variant`` (a name under the joint config's ``variants:``), the
    variant is built instead and written as ``urdf/<robot>_<variant>.urdf``;
    the packages are made from it and named after it.  A variant build
    leaves the normal URDF, the joint template and the sidecar files beside
    the package untouched.

    A package holding saved configurations (:mod:`~.snapshots`) builds the
    one its index marks active, copying its graph and meshes into the
    package first when another one is there.

    The packages' options are ``options`` (a
    :class:`~.package_options.PackageOptions`), or, without it, what the
    package keywords (``ros_pkg`` ... ``share_part_meshes``) mean
    (:meth:`~.package_options.PackageOptions.from_build_kwargs`); giving
    both is a TypeError.
    """
    options = _package_options(
        options, ros_pkg=ros_pkg, ros_version=ros_version,
        ros_pkg_name=ros_pkg_name, ros_urdf_name=ros_urdf_name,
        ros_robot_name=ros_robot_name, collision=collision,
        coacd_quality=coacd_quality, merge_fixed=merge_fixed,
        ros_mesh_dir=ros_mesh_dir, mujoco=mujoco,
        mujoco_pkg_name=mujoco_pkg_name, mujoco_name=mujoco_name,
        mujoco_fixed_base=mujoco_fixed_base, mujoco_actuator=mujoco_actuator,
        mujoco_kp=mujoco_kp, mujoco_kv=mujoco_kv,
        mujoco_armature=mujoco_armature,
        mujoco_self_collision=mujoco_self_collision,
        mujoco_backemf_damping=mujoco_backemf_damping,
        visual_format=visual_format, isaac=isaac,
        isaac_pkg_name=isaac_pkg_name, glb_up=glb_up,
        collision_format=collision_format,
        combine_link_meshes=combine_link_meshes,
        share_part_meshes=share_part_meshes)
    _tolerant_console()
    from . import snapshots

    given = config_path
    config_path = package_config(pkg_dir, config_path, fresh_config)
    if config_path and not given:
        print(f"[build] joint config: {config_path} (the package's own; "
              "--fresh-config writes a new template over it)")
    config_bytes = Path(config_path).read_bytes() if config_path else None
    config = jointcfg.loads(config_bytes.decode("utf-8")) if config_bytes is not None else None
    index = snapshots.read(pkg_dir)
    graph = GraphState.load(os.path.join(pkg_dir, GRAPH_FILE))
    # before anything is written: is the folder short enough for it all?
    from .variant import variant_robot_name
    check_run_fits(
        pkg_dir, graph.robot_name, "build",
        urdf_stem=None if variant is None
        else variant_robot_name(graph.robot_name, variant, config),
        **_run_fits_kwargs(options))
    active = snapshots.pending(index, graph.configuration)
    if active:
        source = snapshots.snapshot_dir(pkg_dir, index, active)
        with snapshots.publication(Path(pkg_dir), source):
            snapshots.activate(pkg_dir, index)
        print(f"[build] configuration {active!r} from its saved snapshot")
        graph = GraphState.load(os.path.join(pkg_dir, GRAPH_FILE))
    # the package files this build reads, recorded in its link table
    from .link_table import build_inputs
    inputs = build_inputs(pkg_dir)
    # what the extraction could not read, in this build's report too
    read_failures.report_in_build(graph)
    robot_name = graph.robot_name
    urdf_path = os.path.join(pkg_dir, "urdf", robot_name + ".urdf")

    # a variant reads its own `density:` (its settings may replace the shared one)
    density_arg = density
    # density (kg/m^3) for the auto-computed link inertias: explicit arg wins,
    # else a top-level `density:` in the joint config, else the writer default.
    if density is None and isinstance(config, dict):
        density = config.get("density")
    from .pipeline import urdf_settings
    # the root link fails here, before any model is built
    root = urdf_settings(graph, config, density=density,
                         world_link=world_link).get("world_link_name")
    if root:
        print(f"[build] root link {root!r} at the assembly coordinate "
              "system of that name")
    if variant is not None:
        return _build_variant(pkg_dir, graph, config, variant, options,
                              base_hint=base_hint, exclude=exclude,
                              density=density_arg, world_link=world_link)
    print("[build] model from graph ...")
    from .pipeline import package_output
    from .ros_sensors import GZ_SENSORS_SIDECAR
    from .ros_source import _own_pkg_names
    # the model, its Gazebo sensors (a rotated one on a frame link of its
    # own), its loop closures and the checked URDF text, made as the variant
    # build makes them (exporter.pipeline); nothing is written before it
    # passed the output check
    out = package_output(graph, config, pkg_dir=pkg_dir, urdf_path=urdf_path,
                         base_hint=base_hint, exclude=exclude, density=density,
                         world_link=world_link,
                         own_pkgs=_own_pkg_names(pkg_dir)).out
    model = out.model
    print(f"      {len(model.components)} links, {len(model.joints)} joints")
    read_failures.report_geometry_in_build(
        graph, dropped_geometry_exempt(model, graph))
    # the working URDF keeps URDF-relative mesh paths (our viewer + skrobot
    # auto-limits resolve those); the portable ROS variant is a SEPARATE package.
    # The working URDF KEEPS each mass-only link (geometry stripped) so it stays
    # selectable in the editor tree; only the exported package folds it away.
    _check_contact_sensors(out.urdf, out.sensors)
    replace_text(urdf_path, out.urdf)
    # which component became which link, which row made which joint: the
    # editor reads it back (never part of an exported package)
    write_link_table(urdf_path, model, out.urdf,
                     None if config_bytes is None
                     else config_bytes.decode("utf-8"), inputs=inputs)
    # (an SW2URDF config's member components, lumped into their configured
    # link, are folded by write_urdf itself)
    # Surface parts that resolved + got a mesh but whose geometry never makes it
    # into the URDF (classic case: a sub-assembly kept as one composed mesh whose
    # 3DXML export config suppresses some children).  Best-effort: warn_dropped_
    # geometry itself returns [] when trimesh/scipy/skrobot are absent, so this
    # is a silent no-op there; the guard only catches unexpected failures and is
    # advisory -- it must never break the build.
    # This check re-decodes every mesh in the package, and on a humanoid that is
    # essentially the whole build: 46.7 s of a 48.1 s rebuild, 197 meshes.  It
    # answers a question about the EXTRACTION and the `expand:` config -- neither
    # of which a per-link edit can change -- so the interactive editor turns it
    # off and it runs when a package is exported instead (webserver._export_zip).
    tmpl = os.path.join(pkg_dir, robot_name + ".joints.yaml")
    if not check_geometry:
        print("      (dropped-geometry check skipped -- it runs on export; "
              f"`python -m sw2robot.exporter.build \"{pkg_dir}\" "
              f"--config \"{tmpl}\"` runs it now)")
    else:
        try:
            import json as _json

            from .validate import warn_dropped_geometry
            with open(os.path.join(pkg_dir, GRAPH_FILE), encoding="utf-8") as _f:
                _graph = _json.load(_f)
            _dropped = warn_dropped_geometry(
                pkg_dir, urdf_path, _graph,
                skip_components=dropped_geometry_exempt(model, _graph))
            if _dropped:
                print("      -> add the parent sub-assembly to the joint "
                      "config's `expand:` list to bring these parts into the "
                      "URDF.")
        except Exception as _e:
            logger.warning(f"      (dropped-geometry check skipped: {_e!r})")
    write_ros_package(model, pkg_dir)
    if not config_path:
        # what this build was told that shapes the robot goes into the
        # template, or a rebuild from it gives another robot
        jointcfg.write_template(model, tmpl, settings={
            "exclude": exclude, "world_link": world_link,
            "density": density_arg})
    elif not os.path.exists(tmpl):
        replace_bytes(tmpl, config_bytes)
    elif not os.path.samefile(config_path, tmpl):
        # The package's copy may hold edits (the editor saves there), so an
        # outside --config never replaces it; say that the two differ.
        with open(tmpl, "rb") as f:
            kept = f.read()
        if kept != config_bytes:
            print(f"      WARN: kept the package's {os.path.basename(tmpl)}, "
                  f"which differs from the --config file this build used "
                  f"({config_path}); copy that file over it to keep it with "
                  f"the package.")

    # Persist any closed-loop data beside the package so a LATER ROS 2 export --
    # the CLI here OR the editor's ZIP download, which both only see the on-disk
    # package, not this model -- can ship the loop-closure relay + its config.
    # Refresh every build; drop stale files once a re-wire removes the loop.
    # (The editor re-runs build() on every edit, so this stays current.)
    import yaml as _yaml
    closures = out.closures
    cside = os.path.join(pkg_dir, "loop_closures.yaml")
    if closures:
        replace_text(cside,
                     "# Closed-loop closures for loop_closure_relay (runtime IK).\n"
                     + _yaml.safe_dump(closures, sort_keys=False,
                                       default_flow_style=None))
    elif os.path.exists(cside):
        os.remove(cside)

    # Persist the mass-only link names beside the package, same rationale as the
    # loop-closure sidecar: the detached ROS export (CLI here OR the editor ZIP)
    # only sees the on-disk package, so it reads this list to know which
    # geometry-less links to fold into their fixed parent.  Names are the final
    # (emitted) URDF link names, so they match the on-disk URDF directly.
    mside = os.path.join(pkg_dir, "mass_only.yaml")
    if out.mass_only:
        replace_text(mside,
                     "# Mass-only links: weight kept, geometry dropped; folded "
                     "into their fixed parent on export.\n"
                     + _yaml.safe_dump(sorted(out.mass_only)))
    elif os.path.exists(mside):
        os.remove(mside)

    # Gazebo sensors (joint config `gazebo_sensors:`), persisted the same way
    # for the ROS 2 export; a malformed entry fails the build here, not later
    # in the export.  Link names are the emitted URDF link names; a rotated
    # sensor names its frame link (placed above).
    sside = os.path.join(pkg_dir, GZ_SENSORS_SIDECAR)
    if out.sensors:
        replace_text(sside,
                     "# Gazebo sensors for the ROS 2 export (joint config "
                     "`gazebo_sensors:`).\n"
                     + _yaml.safe_dump(out.sensors, sort_keys=False))
    elif os.path.exists(sside):
        os.remove(sside)

    # the packages are made from this build's result, not from the sidecar
    # files just written (those are for a later, detached export)
    desc_dir, isaac_dir, mjcf_dir = _write_packages(
        pkg_dir, robot_name, out, options)

    print(f"\nDONE. Package: {pkg_dir}")
    print(f"  URDF:   {urdf_path}")
    if desc_dir:
        print(f"  ROS pkg: {desc_dir}  (ROS {options.ros.version}, "
              f"package:// + .{options.mesh.visual_format})")
    if isaac_dir:
        print(f"  Isaac Sim: {isaac_dir}  (relative refs, PBR .glb + .stl)")
    if mjcf_dir:
        print(f"  MuJoCo: {mjcf_dir}  (MJCF + .stl assets)")
    if not config_path:
        print(f"  Config: {tmpl}  (new template; edit it, re-run "
              "python -m sw2robot.exporter.build, which uses it)")
    print(f"  View:   uv run visualize-urdf \"{urdf_path}\"")
    return urdf_path


def _package_options(options, **kwargs):
    """The :class:`~.package_options.PackageOptions` of :func:`build` /
    :func:`export`: ``options``, else what their package keywords
    ``kwargs`` mean.

    Raises
    ------
    TypeError
        When both are given: one of them would be ignored."""
    from .package_options import PackageOptions
    given = PackageOptions.from_build_kwargs(**kwargs)
    if options is None:
        return given
    if given != PackageOptions.from_build_kwargs():
        raise TypeError("pass the package options either as options= or as "
                        "keywords, not both")
    return options


def _run_fits_kwargs(options):
    """The package names :func:`check_run_fits` checks, from ``options``."""
    return {"ros_pkg": options.ros is not None,
            "ros_pkg_name": options.ros and options.ros.pkg_name,
            "ros_urdf_name": options.mesh.urdf_name,
            "isaac": options.isaac is not None,
            "isaac_pkg_name": options.isaac and options.isaac.pkg_name,
            "mujoco": options.mujoco is not None,
            "mujoco_pkg_name": options.mujoco and options.mujoco.pkg_name,
            "mujoco_name": options.mujoco and options.mujoco.mjcf_name}


def _write_packages(pkg_dir, stem, out, options):
    """Write the packages ``options`` (a
    :class:`~.package_options.PackageOptions`) asks for, of the robot
    ``out`` (the build's :class:`~.pipeline.RobotOutput`, written as
    ``urdf/<stem>.urdf`` of ``pkg_dir``); return their directories (None
    for the ones not asked for).  The robot reaches each writer under the
    keywords of :data:`~.package_options.PACKAGE_INPUTS`."""
    from .package_options import writer_inputs
    robot = writer_inputs(out)
    dest = os.path.dirname(os.path.abspath(pkg_dir))
    desc_dir = None
    if options.ros is not None:
        # a standalone package next to pkg_dir (default <robot_name>_description,
        # or --ros-pkg-name): package:// URLs + COLLADA .dae meshes
        # (RViz/Gazebo-ready).  ros_version 2 also bundles launch/ + rviz/.
        from .ros_export import write_ros_description_package
        # per-link colour overrides (joints.yaml `colors:`) repaint <visual>
        # meshes in the exported package; `materials:` sets the PBR finish of
        # glb visuals (see exporter.pbr)
        desc_dir = write_ros_description_package(
            pkg_dir, stem, dest, options=options, **robot)

    isaac_dir = None
    if options.isaac is not None:
        # a standalone Isaac Sim package next to pkg_dir (default
        # <robot>_isaac): URDF-relative mesh refs, PBR .glb visuals, .stl
        # collision, no ROS build files
        from .ros_export import write_isaac_package
        isaac_dir = write_isaac_package(
            pkg_dir, stem, dest, options=options, **_isaac_inputs(robot))

    mjcf_dir = None
    if options.mujoco is not None:
        # a standalone MuJoCo package next to pkg_dir (default <robot>_mjcf):
        # MJCF + binary-STL assets, with fixed links merged whatever
        # --merge-fixed says, since MuJoCo has no use for one body per screw.
        from .mjcf_export import write_mjcf_package
        mjcf_dir = write_mjcf_package(
            pkg_dir, stem, dest,
            progress=lambda stage, detail: print(f"[mujoco] {detail}"),
            options=options, **_mujoco_inputs(robot))

    return desc_dir, isaac_dir, mjcf_dir


def _isaac_inputs(robot):
    """What the Isaac Sim package takes of the robot: not the Gazebo sensors
    and loop closures, which only a ROS 2 package ships."""
    return {k: v for k, v in robot.items()
            if k not in ("gazebo_sensors", "loop_closures")}


def _mujoco_inputs(robot):
    """What the MuJoCo package takes of the robot: not the Gazebo sensors
    (Gazebo's; MuJoCo has its own IMU sensors) and not the ``materials:``
    (the PBR finish of glb visuals; MuJoCo's are coloured by ``colors:``)."""
    return {k: v for k, v in robot.items()
            if k not in ("gazebo_sensors", "materials")}


def _check_contact_sensors(urdf, sensors):
    """Stop on a contact sensor whose link has no collision to report.

    A contact sensor reports the contacts of its link's collisions; the ROS
    2 export refuses one on a link without any (skrobot's
    ``gz_sensor_elements``), and a variant refuses one whose parts left it
    none (``variant.variant_gz_sensors``).  A link is without collisions when
    every part of it is ``frame_only:`` or ``mass_only:``, or has no mesh.

    Parameters
    ----------
    urdf : str
        The URDF text the build is about to write; ``link`` of each entry is
        one of its link names (:func:`~.ros_export.place_sensor_frames`
        resolved them).
    sensors : list of dict
        The ``gazebo_sensors:`` entries.

    Raises
    ------
    ValueError
        Naming the sensor and its link.
    """
    contacts = [s for s in sensors or [] if s.get("type") == "contact"]
    if not contacts:
        return
    import xml.etree.ElementTree as ET

    robot = ET.fromstring(urdf)
    collisions = {el.get("name"): len(el.findall("collision"))
                  for el in robot.findall("link")}
    for sensor in contacts:
        link = str(sensor.get("link"))
        if collisions.get(link, 1) == 0:
            raise ValueError(
                f"gazebo_sensors: contact sensor {sensor.get('name')!r} is on "
                f"link {link!r}, which has no collision to report (its parts "
                "are frame_only, mass_only or without a mesh); put it on a "
                "link with a collision")


def _build_variant(pkg_dir, graph, config, name, options,
                   base_hint=None, exclude=None, density=None,
                   world_link=None):
    """Write variant ``name`` as ``urdf/<robot>_<name>.urdf`` (+ packages).

    The variant is made by :func:`~.pipeline.variant_output`, the sequence the
    editor's variant preview and export run as well."""
    from .pipeline import package_output
    from .ros_source import _own_pkg_names
    from .variant import variant_robot_name

    stem = variant_robot_name(graph.robot_name, name, config)
    print(f"[build] variant {name!r} from the expanded model ...")
    urdf_path = os.path.join(pkg_dir, "urdf", stem + ".urdf")
    made = package_output(graph, config, name, pkg_dir=pkg_dir,
                          urdf_path=urdf_path,
                          base_hint=base_hint, exclude=exclude,
                          density=density, world_link=world_link,
                          own_pkgs=_own_pkg_names(pkg_dir))
    if made.graph is not graph:
        print(f"[build] variant {name!r} from saved configuration "
              f"{made.graph.configuration!r}")
    graph, out = made.graph, made.out
    model, plan = out.model, out.plan
    read_failures.report_geometry_in_build(
        graph, dropped_geometry_exempt(model, graph))
    for issue in plan.issues:
        print(f"      {issue['severity']}: {issue['message']}")
    print(f"      {len(model.components) - len(model.lumped_links)} links, "
          f"{len(model.joints) - len(model.lumped_links)} joints "
          f"(expanded: {len(out.expanded.components)} links)")
    replace_text(urdf_path, out.urdf)
    write_link_table(urdf_path, model, out.urdf)
    desc_dir, isaac_dir, mjcf_dir = _write_packages(
        pkg_dir, stem, out, options)
    print(f"\nDONE. Variant {name!r} of {pkg_dir}")
    print(f"  URDF:   {urdf_path}")
    for label, path in (("ROS pkg", desc_dir), ("Isaac Sim", isaac_dir),
                        ("MuJoCo", mjcf_dir)):
        if path:
            print(f"  {label}: {path}")
    return urdf_path


# ---------------------------------------------------------------- export
def export(assembly_path, out_dir=None, robot_name=None, visible=False,
           config_path=None, base_hint=None, exclude=None, ros_pkg=False,
           ros_version=1, ros_pkg_name=None, ros_urdf_name=None,
           ros_robot_name=None,
           collision="copy", coacd_quality="balanced", merge_fixed=False,
           ros_mesh_dir=None, configuration=None, attach=False,
           scan_part_frames=False, mujoco=False, mujoco_pkg_name=None,
           mujoco_name=None, mujoco_fixed_base=False,
           mujoco_actuator="position", mujoco_kp=50.0, mujoco_kv=None,
           mujoco_armature=0.0,
           mujoco_self_collision=False, mujoco_backemf_damping=True,
           visual_format="dae", isaac=False, isaac_pkg_name=None,
           world_link=None, glb_up="z", variant=None,
           collision_format="stl", combine_link_meshes=False,
           all_configurations=False, share_part_meshes=False,
           fresh_config=False, options=None):
    """Extract ``assembly_path`` into a package, then :func:`build` it.

    The packages' options are ``options`` or what the package keywords
    mean, as for :func:`build`."""
    options = _package_options(
        options, ros_pkg=ros_pkg, ros_version=ros_version,
        ros_pkg_name=ros_pkg_name, ros_urdf_name=ros_urdf_name,
        ros_robot_name=ros_robot_name, collision=collision,
        coacd_quality=coacd_quality, merge_fixed=merge_fixed,
        ros_mesh_dir=ros_mesh_dir, mujoco=mujoco,
        mujoco_pkg_name=mujoco_pkg_name, mujoco_name=mujoco_name,
        mujoco_fixed_base=mujoco_fixed_base, mujoco_actuator=mujoco_actuator,
        mujoco_kp=mujoco_kp, mujoco_kv=mujoco_kv,
        mujoco_armature=mujoco_armature,
        mujoco_self_collision=mujoco_self_collision,
        mujoco_backemf_damping=mujoco_backemf_damping,
        visual_format=visual_format, isaac=isaac,
        isaac_pkg_name=isaac_pkg_name, glb_up=glb_up,
        collision_format=collision_format,
        combine_link_meshes=combine_link_meshes,
        share_part_meshes=share_part_meshes)
    # the whole run (the build's packages too) before the extraction starts
    _name, pkg = _pkg_paths(os.path.abspath(assembly_path), out_dir,
                            robot_name)
    check_run_fits(pkg, _name, "export", extract=True,
                   **_run_fits_kwargs(options))
    pkg_dir = extract(assembly_path, out_dir, robot_name, visible,
                      configuration=configuration, attach=attach,
                      scan_part_frames=scan_part_frames,
                      all_configurations=all_configurations)
    return build(pkg_dir, config_path=config_path, base_hint=base_hint,
                 fresh_config=fresh_config, exclude=exclude,
                 world_link=world_link, variant=variant, options=options)


# Every option of the `build` and `export` command lines, by argparse dest:
# the joint-config key a build without --config writes it into (see
# jointcfg.TEMPLATE_SETTINGS), or why it is not part of the robot that file
# describes.  A rebuild from the written joints.yaml (the editor's, or
# `build --config`) sees only the package and that file, so an option that
# shapes the robot and is in neither place would be lost; the tests check
# that each option of both parsers is named here.
_PACKAGE = "shapes an exported package, not the package's URDF"
CLI_OPTIONS = {
    "exclude": ("template", "exclude"),
    "world_link": ("template", "world_link"),
    "base": ("template", "base"),  # written as the base the build chose
    "config": ("not robot", "the joint config itself"),
    "fresh_config": ("not robot", "writes a new joint template instead of "
                     "building with the package's own"),
    "variant": ("not robot", "picks one of the --config's variants: and "
                "leaves the joint template untouched"),
    "pkg_dir": ("not robot", "the package being built"),
    "assembly": ("not robot", "the CAD file extracted into the package"),
    "out": ("not robot", "where the package goes"),
    "name": ("not robot", "the robot name, kept in the package's graph"),
    "visible": ("not robot", "how SolidWorks runs"),
    "attach": ("not robot", "how SolidWorks runs"),
    "configuration": ("not robot", "the extraction's CAD configuration, "
                      "kept in the package's graph"),
    "all_configurations": ("not robot", "extra extractions kept as "
                           "snapshots in the package"),
    "part_frames": ("not robot", "an extraction scan; the frames found are "
                    "kept in the package's graph"),
    "help": ("not robot", "prints help"),
    **dict.fromkeys(("ros_pkg", "ros2", "ros_pkg_name", "ros_urdf_name", "ros_robot_name", "ros_mesh_dir", "combine_link_meshes", "share_part_meshes", "visual_format", "collision_format", "glb_up", "isaac", "isaac_pkg_name", "collision", "coacd_quality", "merge_fixed", "mujoco", "mujoco_pkg_name", "mujoco_name", "mujoco_fixed_base", "mujoco_actuator", "mujoco_kp", "mujoco_kv", "mujoco_armature", "mujoco_self_collision", "mujoco_no_backemf_damping"), ("not robot", _PACKAGE)),
}


def _exclude_list(s):
    return [x.strip() for x in s.split(",")] if s else None


def _add_ros_mesh_format_args(parser):
    parser.add_argument("--combine-link-meshes", action="store_true",
                        help="write one visual mesh and one mesh-copy collision mesh per link in ROS packages")
    parser.add_argument("--share-part-meshes", action="store_true",
                        help="reuse repeated part meshes and retain their URDF origins in ROS packages")
    parser.add_argument("--visual-format", choices=("dae", "stl", "glb", "obj"),
                        help="<visual> mesh format of the --ros-pkg/--ros2 "
                             "package: 'dae' (default, RViz-loadable, colours) "
                             "/ 'stl' (colourless; a <material> is emitted "
                             "instead) / 'glb' (glTF with a PBR material per "
                             "link -- metallic/roughness from the part's "
                             "SolidWorks appearance or material, or a "
                             "joints.yaml 'materials:' override; for Isaac "
                             "Sim, three.js) / 'obj' (Wavefront OBJ with a "
                             "companion MTL holding the colours)")
    parser.add_argument("--collision-format", choices=("stl", "glb", "obj"),
                        help="<collision> mesh format of the --ros-pkg/--ros2 "
                             "package for the copied part meshes: 'stl' "
                             "(default) / 'glb' / 'obj' (with a companion "
                             "MTL); the convex hull and CoACD pieces of "
                             "--collision hull/coacd are always STL")


def _ros_mesh_formats(args):
    """The ``(visual, collision)`` mesh formats of the ROS package.

    The two flags only shape the --ros-pkg/--ros2 package, so without one a
    warning on stderr says they are ignored, and the run goes on.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments with ``ros_pkg``, ``ros2``, ``visual_format`` and
        ``collision_format``.

    Returns
    -------
    tuple of str
        The visual format (default ``'dae'``) and the collision format
        (default ``'stl'``).
    """
    if not (args.ros_pkg or args.ros2):
        for flag, value in (("--visual-format", args.visual_format),
                            ("--collision-format", args.collision_format)):
            if value is not None:
                print(f"warning: {flag} only affects the ROS package "
                      "(--ros-pkg/--ros2), which is not being written; "
                      "ignoring it", file=sys.stderr)
    return args.visual_format or "dae", args.collision_format or "stl"


def main():
    from sw2robot._log import configure_cli_logging

    configure_cli_logging()

    args = parser().parse_args()
    visual_format, collision_format = _ros_mesh_formats(args)
    try:
        _export_from_args(args, visual_format, collision_format)
    except (SolidWorksUnavailable, OutputNotWritten) as e:
        # a SolidWorks that could not be reached or died mid-extract: say so
        # and fail, instead of building from a package that is not real
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def parser():
    """The command line of ``export`` (see :data:`CLI_OPTIONS`)."""
    ap = argparse.ArgumentParser(description="extract + build (full export)")
    ap.add_argument("assembly",
                    help="path to a .SLDASM assembly, or a single .SLDPRT part "
                         "(a lone part exports as a 1-link, 0-joint URDF)")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("-n", "--name", default=None)
    ap.add_argument("--visible", action="store_true")
    ap.add_argument("--attach", action="store_true",
                    help="reuse the USER'S already-running SolidWorks instead "
                         "of starting a hidden private instance; if the "
                         "assembly is already open there, the multi-minute "
                         "reopen is skipped entirely.  Errors out (no "
                         "fallback) when no running SolidWorks is found.  "
                         "Without it, a SolidWorks that is already running "
                         "is still used (SolidWorks hands it out instead of "
                         "a new one), but left open and never quit")
    ap.add_argument("--configuration", default=None, metavar="NAME",
                    help="extract this ASSEMBLY configuration instead of the "
                         "file's saved-active one (configs can suppress whole "
                         "components, e.g. a bench-mount frame)")
    ap.add_argument("--all-configurations", action="store_true",
                    help="also capture every other top-level configuration, "
                         "so the package switches between them (and builds "
                         "variants from them) without SolidWorks; one more "
                         "extraction per configuration.  Not with --attach")
    ap.add_argument("--part-frames", action="store_true",
                    help="also scan every PART file for coordinate systems "
                         "and reference axes.  OFF by default: that scan walks every "
                         "feature of every unique part over COM and is the "
                         "single biggest cost of an extract (measured 90-121s "
                         "of a 410s run, finding zero frames), while "
                         "ASSEMBLY-level frames -- the usual place to author "
                         "them -- are read either way.  Needed only when a "
                         ".SLDPRT itself carries a named coordinate system "
                         "or a joint's reference axis; "
                         "'sw2urdf-extract <pkg_dir> --refresh frames' adds "
                         "them later without a full re-extract")
    ap.add_argument("--config", default=None,
                    help="joint-config YAML (default: the package's own "
                         "<robot>.joints.yaml when it exists, kept as it is)")
    ap.add_argument("--fresh-config", action="store_true",
                    help="without --config, build from the CAD defaults and "
                         "write a new <robot>.joints.yaml template over the "
                         "package's own")
    ap.add_argument("--base", default=None)
    ap.add_argument("--exclude", default=None)
    ap.add_argument("--ros-pkg", action="store_true",
                    help="also write a portable <name>_description package "
                         "(package:// URLs + COLLADA .dae meshes) next to the "
                         "output; the working URDF stays mesh-relative")
    ap.add_argument("--ros2", action="store_true",
                    help="make the --ros-pkg an ament_cmake (ROS 2) package "
                         "with launch/ + rviz/ instead of catkin (ROS 1); "
                         "implies --ros-pkg")
    ap.add_argument("--ros-pkg-name", default=None,
                    help="name for the --ros-pkg package (default "
                         "<name>_description); must be a valid ROS package "
                         "name: lowercase letters, digits, underscores")
    ap.add_argument("--ros-urdf-name", default=None,
                    help="stem for the URDF file inside the --ros-pkg package "
                         "(default: the package name)")
    ap.add_argument("--ros-robot-name", default=None,
                    help="name written into the exported URDF's "
                         "<robot name=\"...\"> (default: the URDF stem)")
    ap.add_argument("--ros-mesh-dir", default=None,
                    help="package-relative directory the --ros-pkg meshes go in "
                         "and that the URDF's package:// refs point at (default: "
                         "'meshes'); e.g. 'urdf/mesh' for a different layout")
    _add_ros_mesh_format_args(ap)
    ap.add_argument("--glb-up", choices=("z", "y"), default="z",
                    help="up axis of the --ros-pkg package's .glb meshes: 'z' "
                         "(default, the link frame as it is, for trimesh-based "
                         "loaders such as scikit-robot) / 'y' (the glTF "
                         "convention, for loaders that turn glTF from Y up to "
                         "Z up: Gazebo, RViz 2 from rviz_rendering 15.1.4)")
    ap.add_argument("--isaac", action="store_true",
                    help="also write a standalone <name>_isaac package for "
                         "NVIDIA Isaac Sim: mesh refs relative to the URDF "
                         "(no ROS package path needed), PBR .glb visuals, "
                         ".stl collision, no ROS build files")
    ap.add_argument("--isaac-pkg-name", default=None,
                    help="directory name for the --isaac package "
                         "(default <name>_isaac)")
    ap.add_argument("--world-link", dest="world_link", nargs="?",
                    const=True, default=None, metavar="FRAME",
                    help="add a massless 'world' root link fixed to the base "
                         "at the base's ASSEMBLY pose, so the URDF origin is "
                         "the CAD origin (for fixtures; without it a base "
                         "part sitting above the CAD floor loads that far "
                         "into a simulator's ground). Also `world_link: true` "
                         "in the joint config. With FRAME (e.g. "
                         "base_footprint) the root link is named FRAME and "
                         "sits at the top assembly's coordinate system of "
                         "that name; `world_link: FRAME` in the config")
    ap.add_argument("--no-world-link", dest="world_link", action="store_const",
                    const=False, help="never add the 'world' root link")
    ap.add_argument("--collision",
                    choices=("copy", "hull", "coacd",
                             "primitive", "box", "cylinder", "sphere"),
                    default="copy",
                    help="--ros-pkg <collision> geometry: 'copy' (default) "
                         "reuses the visual mesh as one STL; 'hull' replaces it "
                         "with a single convex hull STL; 'coacd' runs approximate "
                         "convex decomposition into convex part STLs (needs: pip "
                         "install coacd); 'primitive'/'box'/'cylinder'/'sphere' "
                         "fit a native URDF primitive per link, no mesh file "
                         "('primitive' auto-picks the best shape)")
    ap.add_argument("--coacd-quality", choices=("balanced", "fine"),
                    default="balanced",
                    help="CoACD preset for --collision coacd: 'balanced' "
                         "(default, ~5-6 parts/link, ~8-60s) or 'fine' "
                         "(~8 parts, tighter fit, ~2-3x slower)")
    ap.add_argument("--merge-fixed", action="store_true",
                    help="lump fixed-joint child links (with geometry) into "
                         "their parents in the --ros-pkg URDF -- one rigid link "
                         "per moving body; mesh-less coordinate frames are kept")
    ap.add_argument("--mujoco", action="store_true",
                    help="also write a standalone <name>_mjcf package: an MJCF "
                         "MuJoCo model plus binary-STL assets, with fixed links "
                         "merged, per-joint damping derived from the servo "
                         "limits, a contact sphere sized from each foot's own "
                         "contact patch, IMU site + sensors, and a 'home' "
                         "keyframe standing on the floor")
    ap.add_argument("--mujoco-pkg-name", default=None,
                    help="directory name for the --mujoco package "
                         "(default <name>_mjcf)")
    ap.add_argument("--mujoco-name", default=None,
                    help="stem for the .xml inside the --mujoco package "
                         "(default: the robot name)")
    ap.add_argument("--mujoco-fixed-base", action="store_true",
                    help="weld the --mujoco base to the world instead of "
                         "giving it a free joint; for an arm bolted down, not "
                         "a legged robot.  Also turns off the foot contact "
                         "spheres and the IMU sensors, which are legged-robot "
                         "features")
    ap.add_argument("--mujoco-actuator",
                    choices=("position", "velocity", "motor"),
                    default="position",
                    help="--mujoco actuator per joint: 'position' (default) "
                         "tracks a target angle, 'velocity' a target rate, "
                         "'motor' takes direct torque")
    ap.add_argument("--mujoco-kp", type=float, default=50.0,
                    help="proportional gain of the --mujoco-actuator position "
                         "servos (default 50)")
    ap.add_argument("--mujoco-kv", type=float, default=None,
                    help="gain of the --mujoco-actuator velocity servos "
                         "(also the D term of the position ones); default: "
                         "each velocity servo's joint's effort/velocity, the "
                         "motor's torque-speed slope, and 1 for the "
                         "position ones")
    ap.add_argument("--mujoco-armature", type=float, default=0.0,
                    help="rotor inertia reflected through the gearbox, added "
                         "to every --mujoco joint (kg*m^2).  A CAD model "
                         "cannot supply this -- it depends on the motor and "
                         "the gear ratio -- so it defaults to 0")
    ap.add_argument("--mujoco-self-collision", action="store_true",
                    help="keep full self-collision in the --mujoco model.  Off "
                         "by default: neighbouring links of a CAD assembly "
                         "touch by construction, which blows up at spawn time")
    ap.add_argument("--mujoco-no-backemf-damping", action="store_true",
                    help="do not write each joint's effort/velocity damping "
                         "into the --mujoco model.  Use this when the consumer "
                         "brings its own actuator model (an RL framework that "
                         "replaces the MJCF's actuators, say) -- otherwise both "
                         "apply and the joint ends up damped twice")
    ap.add_argument("--variant", default=None, metavar="NAME",
                    help="build the variant NAME of the --config's "
                         "`variants:` (CAD sub-assemblies as single links) "
                         "instead of the normal robot: writes "
                         "urdf/<name>_<NAME>.urdf, and the requested "
                         "packages from it")
    return ap


def _export_from_args(args, visual_format, collision_format):
    from .package_options import PackageOptions
    export(args.assembly, args.out, args.name, args.visible,
           configuration=args.configuration, attach=args.attach,
           all_configurations=args.all_configurations,
           config_path=args.config, fresh_config=args.fresh_config,
           base_hint=args.base, exclude=_exclude_list(args.exclude),
           scan_part_frames=args.part_frames, world_link=args.world_link,
           variant=args.variant,
           **PackageOptions.from_cli_args(
               args, visual_format, collision_format).to_build_kwargs())


if __name__ == "__main__":
    sys.exit(main())
