"""Build the ROS / MuJoCo package zip."""
import logging
import os
import threading

from .jobs import (
    _prog_finish,
    _prog_gen,
    _prog_log,
    _prog_stage,
    _prog_update,
)
from .package import (
    _cad_mode,
    _default_mass_links,
    _default_mass_names,
)
from .package_lock import (
    package_lock,
)
from .urdf_mode import (
    _um,
    _um_colors,
    _um_export_urdf,
)
from .variants import (
    _require_variant,
    _variant_preview_cached,
)
from .yamldoc import (
    _yaml_config,
)

logger = logging.getLogger(__name__)

# Opening an assembly needs its REAL on-disk path (SolidWorks resolves the
# referenced parts relative to it), but a browser never reveals the path of a
# drag&dropped / file-dialog file -- only its name+size+bytes.  Rather than
# guess the path by walking the disk (slow, and the guessed locations are
# environment-specific), the editor opens by an actual path: the 🗄 server-side
# file browser (which lists SolidWorks' recent files for one-click access), or
# 📋 paste-a-full-path.  Both hand the server a real path; no indexing, no walk.


def _read_root_pose(cfg):
    """Current ``root_rpy`` / ``root_xyz`` / ``root_z_offset`` of a joint
    config.

    Parameters
    ----------
    cfg : dict
        The joint config, as :func:`sw2robot.exporter.jointcfg.loads`
        reads it.

    Returns
    -------
    tuple of (list of float, list of float, float)
        rpy, xyz and the z offset; zeros for a key the config lacks.
    """
    def vec(key):
        v = cfg.get(key)
        return [float(x) for x in v] if isinstance(v, list) else [0, 0, 0]

    z = cfg.get("root_z_offset")
    return vec("root_rpy"), vec("root_xyz"), float(z) if z else 0.0


# Build-and-launch one-liner (robot-compiler style).  {pkg} = ROS 2 package
# name, {zip_url} = this server's /api/export/zip URL.  Run with:
#   curl -s http://<host>/api/launch_it.sh | bash
_LAUNCH_IT_SH = r"""#!/bin/bash
set -e
G='\033[0;32m'; R='\033[0;31m'; N='\033[0m'
PKG="{pkg}"
ZIP_URL="{zip_url}"
# safety: PKG must be a plain package name (never empty, a slash or '..'), so the
# scoped removals below can only ever touch <ws>/{{src,build,install}}/$PKG
case "$PKG" in ""|*/*|*..*) echo -e "${{R}}refusing: unsafe package name${{N}}"; exit 1 ;; esac
WS="$(pwd)/${{PKG}}_ws"
echo -e "${{G}}sw2robot: build + launch ${{PKG}}${{N}}  ($WS)"
mkdir -p "$WS/src"
# replace ONLY this package (never wipe the whole workspace) -- any other
# packages or files you keep in ${{PKG}}_ws are left untouched
rm -rf "$WS/src/$PKG" "$WS/build/$PKG" "$WS/install/$PKG"
cd "$WS"
echo -e "${{G}}downloading package zip ...${{N}}"
code=$(curl -sSL -w "%{{http_code}}" -o robot.zip "$ZIP_URL")
if [ "$code" != "200" ]; then echo -e "${{R}}download failed (HTTP $code)${{N}}"; cat robot.zip; rm -f robot.zip; exit 1; fi
( cd src && unzip -oq ../robot.zip ) && rm -f robot.zip
# pick a ROS 2 distro: an already-sourced $ROS_DISTRO wins; else choose by the
# Ubuntu release (focal->foxy, jammy->humble, noble->jazzy) when that distro is
# installed, else fall back to whatever is under /opt/ros.  (Hard-coding humble
# broke `curl | bash` on any non-22.04 box -- no /opt/ros/humble there.)
ros_setup=""
if [ -n "$ROS_DISTRO" ] && [ -f "/opt/ros/$ROS_DISTRO/setup.bash" ]; then
  ros_setup="/opt/ros/$ROS_DISTRO/setup.bash"
else
  codename=$(. /etc/os-release 2>/dev/null && echo "$VERSION_CODENAME")
  case "$codename" in
    focal) cand=foxy ;;
    jammy) cand=humble ;;
    noble) cand=jazzy ;;
    *)     cand= ;;
  esac
  if [ -n "$cand" ] && [ -f "/opt/ros/$cand/setup.bash" ]; then
    ros_setup="/opt/ros/$cand/setup.bash"
  else
    for s in /opt/ros/*/setup.bash; do
      if [ -f "$s" ]; then ros_setup="$s"; break; fi
    done
  fi
fi
if [ -z "$ros_setup" ]; then
  echo -e "${{R}}no ROS 2 found under /opt/ros -- install ROS 2 (or source it) first${{N}}"; exit 1
fi
echo -e "${{G}}using ROS: $ros_setup${{N}}"
source "$ros_setup"
echo -e "${{G}}rosdep + colcon build ...${{N}}"
rosdep install --from-paths src --ignore-src -r -y 2>/dev/null || true
colcon build --symlink-install --packages-select "$PKG"
source install/setup.bash
echo -e "${{G}}launching display.launch.py ...${{N}}"
exec ros2 launch "$PKG" display.launch.py
"""


def _warn_dropped_geometry_on_export(pkg_dir):
    """Print the dropped-geometry warning for the package about to be exported.

    Best-effort by design -- it is advisory, and an export must never fail
    because an optional check could not run.  Reads the package's OWN
    joints.yaml so the ``frame_only:`` / ``mass_only:`` exemptions match what
    the build applied (see exporter.export.dropped_geometry_exempt).
    """
    try:
        import glob as _glob
        import json as _json

        from sw2robot.exporter.export import dropped_geometry_exempt
        from sw2robot.exporter.model import build_model
        from sw2robot.exporter.state import GraphState
        from sw2robot.exporter.validate import warn_dropped_geometry

        graph_path = os.path.join(pkg_dir, "graph.json")
        if not os.path.exists(graph_path):
            return                       # URDF-input mode: no CAD to compare to
        urdf = sorted(_glob.glob(os.path.join(pkg_dir, "urdf", "*.urdf")))
        if not urdf:
            return
        cfgs = sorted(_glob.glob(os.path.join(pkg_dir, "*.joints.yaml")))
        from sw2robot.exporter import jointcfg
        config = jointcfg.load(cfgs[0]) if cfgs else None
        graph = GraphState.load(graph_path)
        import contextlib
        import io as _sio
        with contextlib.redirect_stdout(_sio.StringIO()):   # model log, not ours
            model = build_model(graph, config=config,
                                meshes_dir=os.path.join(pkg_dir, "meshes"))
        with open(graph_path, encoding="utf-8") as f:
            raw = _json.load(f)
        dropped = warn_dropped_geometry(
            pkg_dir, urdf[0], raw,
            skip_components=dropped_geometry_exempt(model, raw))
        if dropped:
            print("      -> add the parent sub-assembly to the joint config's "
                  "`expand:` list to bring these parts into the exported "
                  "package.")
    except Exception as e:
        logger.warning(f"      (dropped-geometry check skipped on export: {e!r})")


def _export_mjcf_zip(pkg_dir, robot_name, options=None, colors=None,
                     progress=None, urdf_text=None, mass_only=None,
                     loop_closures=None):
    """ZIP a MuJoCo package (MJCF + STL assets).

    ``options`` is the :class:`~sw2robot.exporter.package_options.
    PackageOptions` of the export (None: the defaults).  Returns
    ``(pkg, bytes)`` like :func:`_export_zip`, so the same start /
    progress / download plumbing carries either target.  The MuJoCo builder runs
    to completion in one call rather than reporting per mesh, so progress here is
    per stage, not per file.  ``urdf_text`` / ``mass_only`` /
    ``loop_closures`` package a URDF rendered in memory (a build variant)
    instead of the on-disk one and its sidecars.  When MuJoCo is not installed
    the line saying the package was not checked goes to the export's log.
    """
    import io as _io
    import zipfile

    from sw2robot.exporter.mjcf_export import build_mjcf_package

    _warn_dropped_geometry_on_export(pkg_dir)

    stages = {"urdf": 0, "mjcf": 1, "extras": 2}

    def _stage(stage, detail=""):
        if progress:
            progress("mjcf", stages.get(stage, 0), len(stages), detail)

    pkg, files = build_mjcf_package(
        pkg_dir, robot_name, options=options, colors=colors, progress=_stage,
        urdf_text=urdf_text, mass_only=mass_only,
        loop_closures=loop_closures, warn=_prog_log)

    buf = _io.BytesIO()
    n = len(files)
    if progress:
        progress("zip", 0, n)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, (arc, data) in enumerate(files):
            z.writestr(arc, data)
            if progress:
                progress("zip", i + 1, n)
    return pkg, buf.getvalue()


def _export_zip(pkg_dir, robot_name, options=None, colors=None,
                progress=None, should_cancel=None, urdf_text=None,
                mass_only=None, loop_closures=None, gazebo_sensors=None,
                materials=None):
    """ZIP a portable ROS package (package:// URLs) of the
    :class:`~sw2robot.exporter.package_options.PackageOptions` ``options``
    (None: the defaults): named its ``ros.pkg_name`` if given else
    ``<robot_name>_description``; the URDF inside is named
    ``mesh.urdf_name`` if given, else the package name, and its
    ``<robot name>`` is ``mesh.robot_tag`` if given, else the URDF stem.

    ``mesh.visual_format`` (``dae`` default / ``stl`` / ``glb`` / ``obj``)
    and ``mesh.collision_format`` (``stl`` default / ``glb`` / ``obj``)
    pick the mesh format per context, independently.
    ``dae`` visual keeps colour as COLLADA; ``stl`` visual is colourless, so the
    per-link colour is emitted as a URDF ``<material>`` instead (RViz-friendly);
    ``glb`` keeps colour in the mesh (three.js / native-mesh consumers; not
    RViz-loadable).

    ``ros.version`` (1 = catkin, 2 = ament_cmake) selects the build files.
    ``urdf_text`` / ``mass_only`` / ``loop_closures`` / ``gazebo_sensors``
    package a URDF rendered in memory (the build's result,
    :func:`_export_params`) instead of the on-disk one and its sidecars;
    ``materials`` is the joint config's ``materials:`` (PBR finish of ``glb``
    visuals), as the CLI's ``--ros-pkg`` passes it.
    Returns ``(pkg, bytes)`` so the caller can name the download after the
    actual package."""
    from sw2robot.exporter.package_options import PackageOptions, RosOptions
    options = options or PackageOptions(ros=RosOptions())
    options.mesh.check()

    # The per-edit rebuilds skip the dropped-geometry check (it re-decodes every
    # mesh -- 46.7 s of a 48.1 s rebuild on one humanoid -- to answer a question
    # only the extraction and `expand:` can change).  Run it HERE instead, on the
    # way out: shipping a package with parts silently missing is the failure it
    # exists to catch, and this is the last moment to say so.
    _warn_dropped_geometry_on_export(pkg_dir)

    import io as _io
    import zipfile
    from dataclasses import replace

    from sw2robot.exporter.package_options import RosOptions
    from sw2robot.exporter.ros_export import (
        build_ros_description,
        ros_pkg_name,
    )
    from sw2robot.exporter.ros_progress import ExportCancelled
    ros = options.ros or RosOptions()
    pkg = ros_pkg_name(robot_name, ros.pkg_name)
    files = build_ros_description(
        pkg_dir, robot_name, colors=colors, progress=progress,
        should_cancel=should_cancel, urdf_text=urdf_text,
        mass_only=mass_only, loop_closures=loop_closures,
        gazebo_sensors=gazebo_sensors, materials=materials,
        options=replace(options, ros=replace(ros, pkg_name=pkg)))
    buf = _io.BytesIO()
    n = len(files)
    if progress:
        progress("zip", 0, n)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, (arc, data) in enumerate(files):
            if should_cancel and should_cancel():   # stop mid-compression
                raise ExportCancelled()
            # a node under scripts/ must extract executable (0755) so ament's
            # install(PROGRAMS) + `colcon build --symlink-install` leaves a
            # runnable libexec entry that `ros2 launch` can find
            if "/scripts/" in arc and arc.endswith(".py"):
                zi = zipfile.ZipInfo(arc)
                zi.external_attr = 0o755 << 16
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, data)
            else:
                z.writestr(arc, data)
            # DEFLATE on hundreds of mesh files takes seconds -- report per file
            # so the "package + zip" counter moves instead of sitting at 0/N
            if progress:
                progress("zip", i + 1, n)
    return pkg, buf.getvalue()


# ---- async ZIP export (observable, one at a time) ---------------------------
# The sync /api/export/zip blocks the download with no feedback; CoACD-on-export
# is minutes.  The editor instead starts /api/export/zip/start (a background job
# reporting into _prog), watches /api/progress, then fetches the finished bytes
# from /api/export/zip/download.  The sync endpoint stays for the launch_it.sh
# curl one-liner, which needs a direct URL.
_EXPORT_STAGES = ["collision", "convert meshes", "package + zip"]


# the MuJoCo export runs one URDF rebuild and one conversion instead of a
# per-mesh pass, so it reports its own, shorter set of stages
_MJCF_EXPORT_STAGES = ["build MJCF", "package + zip"]


def _export_stages(params):
    return (_MJCF_EXPORT_STAGES if params.get("target") == "mujoco"
            else _EXPORT_STAGES)


_export_out = {"data": None, "fname": None}


_export_lock = threading.Lock()


# cooperative cancel for the async export (checked between links/meshes; CoACD
# is not interruptible mid-link, so a cancel lands at the next boundary)
_export_cancel = threading.Event()


def _parse_export_query(cls, query):
    """Validate the shared /api/export/zip[/start] query params.  Returns
    ``(kwargs_for__export_zip, None)`` or ``(None, (error_str, code))``."""
    if not cls.pkg_dir:
        return None, ("no package open", 400)
    target = (query.get("target") or ["ros"])[0]
    if target not in ("ros", "mujoco"):
        return None, (f"unsupported export target: {target}", 400)
    visual_fmt = (query.get("meshes") or ["dae"])[0]
    collision_fmt = (query.get("colfmt") or ["stl"])[0]
    ros = (query.get("ros") or ["1"])[0]
    if ros not in ("1", "2"):
        return None, (f"unsupported ros version: {ros}", 400)
    collision = (query.get("collision") or ["copy"])[0]
    cquality = (query.get("cquality") or ["balanced"])[0]
    # the values each option takes are the options' (package_options)
    from sw2robot.exporter.package_options import MeshOptions
    try:
        MeshOptions(visual_format=visual_fmt, collision_format=collision_fmt,
                    collision=collision, coacd_quality=cquality).check()
    except ValueError as e:
        return None, (str(e), 400)
    variant = (query.get("variant") or [""])[0].strip()
    if variant and not _cad_mode(cls.pkg_dir):
        return None, ("build variants need the CAD graph.json", 400)
    # the ROS exporter hardcodes the urdf/<robot_name>.urdf + meshes/ layout; in
    # URDF-input mode the opened file may sit elsewhere, so fail clearly instead
    # of with a confusing missing-file 500
    if not _cad_mode(cls.pkg_dir) \
            and os.path.normpath(os.path.join(cls.pkg_dir, cls.urdf_rel)) \
            != os.path.normpath(os.path.join(
                cls.pkg_dir, "urdf", cls.robot_name + ".urdf")):
        return None, ("export needs the standard <pkg>/urdf/<name>.urdf + "
                      "<pkg>/meshes/ layout; open the URDF from inside a "
                      "urdf/ folder", 400)
    if target == "mujoco":
        # the MuJoCo package has no ROS manifests and no per-context mesh
        # format to choose -- MJCF assets are always binary STL -- so only the
        # parameters that mean something there are read
        try:
            armature = float((query.get("armature") or ["0"])[0])
            kp = float((query.get("kp") or ["50"])[0])
        except ValueError:
            return None, ("armature and kp must be numbers", 400)
        params = {
            "target": "mujoco", "collision": collision,
            "coacd_quality": cquality,
            "pkg_name": (query.get("name") or [""])[0].strip() or None,
            "mjcf_name": (query.get("urdf") or [""])[0].strip() or None,
            "floating_base": (query.get("fixedbase") or ["0"])[0] != "1",
            "armature": armature, "actuator_kp": kp,
        }
    else:
        params = {
            "target": "ros",
            "visual_fmt": visual_fmt, "collision_fmt": collision_fmt,
            "ros_version": int(ros), "collision": collision,
            "coacd_quality": cquality,
            "merge_fixed": (query.get("mergefixed") or ["0"])[0] == "1",
            "combine_link_meshes":
                (query.get("combine_link_meshes") or ["0"])[0] == "1",
            "pkg_name": (query.get("name") or [""])[0].strip() or None,
            "urdf_name": (query.get("urdf") or [""])[0].strip() or None,
            "robot_tag": (query.get("robotname") or [""])[0].strip() or None,
            "mesh_dir": (query.get("meshdir") or [""])[0].strip() or None,
        }
    return {"target": target, "variant": variant,
            "options": _params_options(params)}, None


def _export_gate(cls, query):
    """Block export while CAD-mode links still carry an unreviewed default
    SolidWorks mass, so a guessed weight never silently reaches the URDF.

    Bypassed with ``?ack=1`` (the client's "export anyway" after showing the
    list, and the launch_it.sh one-liner).  Returns ``(payload, code)`` to send
    back, or None to let the export proceed."""
    if (query.get("ack") or ["0"])[0] == "1":
        return None
    if not _cad_mode(cls.pkg_dir):
        return None
    flagged = _default_mass_links(cls.pkg_dir, cls.urdf_rel)
    if not flagged:
        return None
    return ({"error": f"{len(flagged)} link(s) still have a default SolidWorks "
                       "mass (no material / unset). Set a mass or density, or "
                       "acknowledge them, before export.",
             "default_mass_links": _default_mass_names(
                 cls.pkg_dir, cls.urdf_rel, flagged)}, 409)


def _export_fname(robot_name, pkg, params):
    mesh = _params_options(params).mesh
    return (f"{robot_name}_glb.zip"
            if params.get("target", "ros") != "mujoco"
            and mesh.visual_format == "glb" and mesh.collision_format == "glb"
            else f"{pkg}.zip")


def _export_target(pkg_dir, robot_name, colors, params, progress=None,
                   should_cancel=None):
    """Run whichever export ``params['target']`` names; return ``(pkg, bytes)``.

    Keeps the target choice in one place, so the sync endpoint, the async job
    and the filename all agree on it.
    """
    options = _params_options(params)
    robot = {k: params[k] for k in _ROBOT_PARAMS if k in params}
    if params.get("target", "ros") == "mujoco":
        # no should_cancel: the MuJoCo builder is a single call, with nothing to
        # interrupt between -- claiming otherwise would just ignore the request
        return _export_mjcf_zip(pkg_dir, robot_name, options=options,
                                colors=colors, progress=progress, **robot)
    return _export_zip(pkg_dir, robot_name, options=options, colors=colors,
                       progress=progress, should_cancel=should_cancel,
                       **robot)


#: what :func:`_export_params` adds to the params and stays there: the robot
#: (``package_options.PACKAGE_INPUTS``) but its ``colors``, which
#: :func:`_export_snapshot` passes on by themselves
def _robot_params():
    from sw2robot.exporter.package_options import PACKAGE_INPUTS
    return tuple(k for k in PACKAGE_INPUTS.values() if k != "colors")


_ROBOT_PARAMS = _robot_params()


#: the export params (the editor's query, by the names
#: :func:`_parse_export_query` read it into) of each option field
_ROS_PARAMS = {"visual_fmt": "visual_format",
               "collision_fmt": "collision_format"}
_SHARED_PARAMS = ("collision", "coacd_quality")
_ROS_ONLY_PARAMS = ("visual_fmt", "collision_fmt", "ros_version",
                    "merge_fixed", "combine_link_meshes", "pkg_name",
                    "urdf_name", "robot_tag", "mesh_dir")
_MUJOCO_PARAMS = ("pkg_name", "mjcf_name", "floating_base", "armature",
                  "actuator_kp")


def _params_options(params):
    """The :class:`~sw2robot.exporter.package_options.PackageOptions` of the
    export ``params``: its ``options``, as :func:`_parse_export_query`
    makes it, else the one its flat keys name (``target``, ``collision``,
    ``coacd_quality``, and for ``ros`` ``visual_fmt``, ``collision_fmt``,
    ``ros_version``, ``merge_fixed``, ``combine_link_meshes``,
    ``pkg_name``, ``urdf_name``, ``robot_tag``, ``mesh_dir``; for
    ``mujoco`` ``pkg_name``, ``mjcf_name``, ``floating_base``,
    ``armature``, ``actuator_kp``), each missing one at the editor's
    default.

    Raises
    ------
    ValueError
        For a value the export does not take (the editor's message).
    TypeError
        For a param the target has no option for: it would be ignored."""
    mujoco_target = params.get("target", "ros") == "mujoco"
    known = {"target", "variant", "options", *_ROBOT_PARAMS,
             *(() if "options" in params else _SHARED_PARAMS),
             *(() if "options" in params else
               _MUJOCO_PARAMS if mujoco_target else _ROS_ONLY_PARAMS)}
    unknown = sorted(set(params) - known)
    if unknown:
        raise TypeError(f"unknown export params: {unknown}")
    if "options" in params:
        return params["options"]
    from sw2robot.exporter.package_options import (
        MeshOptions,
        PackageOptions,
        RosOptions,
        mujoco_options_from_kwargs,
    )
    shared = {k: params[k] for k in _SHARED_PARAMS if k in params}
    if mujoco_target:
        mujoco = mujoco_options_from_kwargs(
            **shared, **{k: params[k] for k in _MUJOCO_PARAMS if k in params})
        mujoco.check()
        return PackageOptions(mesh=MeshOptions(**shared), mujoco=mujoco)
    mesh = MeshOptions(**shared, **{
        _ROS_PARAMS.get(k, k): params[k] for k in _ROS_ONLY_PARAMS
        if k in params and k not in ("ros_version", "pkg_name")})
    ros = RosOptions(**{k: params[k] for k in ("pkg_name",) if k in params},
                     version=params.get("ros_version", 1))
    mesh.check()
    ros.check()
    return PackageOptions(mesh=mesh, ros=ros)


class _VariantExportError(ValueError):
    """A build variant that cannot be exported; carries the plan's issues."""

    def __init__(self, message, validation):
        super().__init__(message)
        self.validation = validation


def _export_params(pkg_dir, urdf_rel, robot_name, params):
    """``(robot name, export params)`` for what ``params`` exports.

    A CAD package is packaged from the build's result, made by the sequence
    the CLI's ``build`` (:func:`~sw2robot.exporter.pipeline.normal_output`)
    or ``build --variant`` (:func:`~sw2robot.exporter.pipeline.
    variant_output`, through the variant preview) runs, not from the files a
    rebuild left on disk; the joint config's ``materials:`` go with it, as
    the CLI's ``--ros-pkg`` passes them.  A URDF opened directly (the
    overlay) is packaged from the overlay rendered in memory
    (:func:`_um_export_params`).  Callers take it under the package's lock,
    through :func:`_export_snapshot`.

    Parameters
    ----------
    pkg_dir, urdf_rel, robot_name : str
        The open package, its URDF and robot name.
    params : dict
        :func:`_parse_export_query`'s result; its ``variant`` names the
        variant (empty: the normal robot).

    Returns
    -------
    (str, dict)
        The robot name (a variant's is ``<robot>_<variant>``, so the package
        is named after it) and the params carrying the in-memory URDF, its
        mass-only links, its Gazebo sensors (a variant's re-placed onto its
        links), its closed-loop data and the ``materials:`` overrides.

    Raises
    ------
    _VariantExportError
        When the variant's plan has errors: nothing is packaged.
    ValueError
        When the joint config does not define the variant, as
        ``build --variant`` refuses it, or when the robot does not build
        (an invalid config, an output that fails the check).
    """
    if not _cad_mode(pkg_dir):
        return robot_name, _um_export_params(pkg_dir, params)
    from .commit import bring_up_to_date

    # the root graph.json the build reads is the active configuration's,
    # and the page shows what is exported
    error = bring_up_to_date(pkg_dir, urdf_rel)
    if error is not None:
        raise ValueError(error)
    if not (params.get("variant") or ""):
        return robot_name, _normal_export_params(pkg_dir, urdf_rel, params)
    from sw2robot.exporter.state import GraphState
    from sw2robot.exporter.variant import variant_robot_name

    name = params.get("variant") or ""
    if not name:
        return robot_name, params
    _require_variant(pkg_dir, urdf_rel, name)
    graph = GraphState.load(os.path.join(pkg_dir, "graph.json"))
    stem = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, stem + ".joints.yaml")
    txt = ""
    if os.path.exists(yml):
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
    variant_robot = variant_robot_name(robot_name, name, _yaml_config(txt))
    preview = _variant_preview_cached(pkg_dir, graph, yml, txt, name,
                                      urdf_rel)
    if preview["urdf"] is None:
        errors = [i["message"] for i in preview["plan"].errors()]
        raise _VariantExportError(
            f"variant {preview['name']!r} cannot be exported: "
            + "; ".join(errors), preview["payload"]["validation"])
    return variant_robot, _robot_export_params(params, preview["out"])


def _um_export_params(pkg_dir, params):
    """:func:`_export_params` for a URDF opened directly: the overlay
    rendered in memory (:func:`_um_export_urdf`) and the sidecars beside it
    read now, so the job never reads the opened file again and nothing
    writes over it.

    Raises
    ------
    ValueError
        When no overlay is loaded for the package, or a sidecar cannot be
        read (:class:`~sw2robot.exporter.package_file.PackageFileError`).
    """
    from sw2robot.exporter.ros_export import (
        _read_loop_closures,
        _read_mass_only,
    )
    from sw2robot.exporter.ros_sensors import _read_gz_sensors
    state = _um["state"]
    if state is None:
        raise ValueError(f"no URDF overlay is loaded for {pkg_dir}")
    out = dict(params, urdf_text=_um_export_urdf(state),
               mass_only=_read_mass_only(pkg_dir),
               loop_closures=_read_loop_closures(pkg_dir))
    if out.get("target") != "mujoco":
        out["gazebo_sensors"] = _read_gz_sensors(pkg_dir)
    return out


def _export_colors(pkg_dir, out):
    """``{link -> '#RRGGBB'}`` the export repaints meshes with: a CAD
    package's are the robot's (:func:`_export_params` put them in ``out``,
    its variant's settings merged in) and are taken out of it here; a URDF's
    are the overlay's."""
    if _cad_mode(pkg_dir):
        return out.pop("colors", None) or {}
    return _um_colors(_um["state"])


def _export_snapshot(pkg_dir, urdf_rel, robot_name, params):
    """``(robot name, export params, colours)``: everything an export
    packages, taken at one moment under the package's lock.

    The job then reads only this and the mesh files (replaced whole), so an
    edit made while it runs is neither in the zip nor lost.  The lock is held
    only while the state is taken, never during the mesh conversion, and
    nothing here waits for another thread (see :mod:`.package_lock`).

    Raises
    ------
    _VariantExportError, ValueError
        As :func:`_export_params`.
    """
    with package_lock(pkg_dir):
        robot, out = _export_params(pkg_dir, urdf_rel, robot_name, params)
        return robot, out, _export_colors(pkg_dir, out)


def _normal_export_params(pkg_dir, urdf_rel, params):
    """:func:`_export_params` for the normal robot of a CAD package: the
    joints.yaml built as the editor's rebuild builds it (:func:`_rebuild`)."""
    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.pipeline import package_output
    from sw2robot.exporter.report import ignoring
    from sw2robot.exporter.ros_source import _own_pkg_names
    from sw2robot.exporter.state import GraphState

    graph = GraphState.load(os.path.join(pkg_dir, "graph.json"))
    stem = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, stem + ".joints.yaml")
    config = jointcfg.load(yml) if os.path.exists(yml) else None
    # the rebuild that made the served URDF already reported this build
    with ignoring():
        out = package_output(graph, config, pkg_dir=pkg_dir,
                             urdf_path=os.path.join(pkg_dir, urdf_rel),
                             own_pkgs=_own_pkg_names(pkg_dir)).out
    return _robot_export_params(params, out)


def _robot_export_params(params, out):
    """``params`` with the robot ``out`` (a
    :class:`~sw2robot.exporter.pipeline.RobotOutput` of
    :func:`~sw2robot.exporter.pipeline.package_output`) by the keywords the
    writers take it as (its ``colors`` among them, which
    :func:`_export_snapshot` takes out); the MuJoCo target takes neither the
    Gazebo sensors nor the ``materials:``."""
    from sw2robot.exporter.package_options import writer_inputs

    robot = writer_inputs(out)
    robot["mass_only"] = set(robot["mass_only"])
    if params.get("target") == "mujoco":
        robot.pop("gazebo_sensors")
        robot.pop("materials")
    return dict(params, **robot)


def _run_export(pkg_dir, robot_name, colors, params, gen):
    """Background ZIP export of the state :func:`_export_snapshot` took
    (``robot_name``, ``colors``, ``params``); stashes the bytes for
    /api/export/zip/download.
    ``gen`` is this job's progress generation: cancelling abandons in-flight
    CoACD parts, so their late progress reports must not touch a newer job."""
    from sw2robot.exporter.ros_progress import ExportCancelled
    _stage_map = {"collision": "collision", "meshes": "convert meshes",
                  "mjcf": "build MJCF", "zip": "package + zip"}

    def _bp(stage, done, total, detail=""):
        if _prog_gen() != gen:      # a newer job owns the panel; drop stale ticks
            return
        # title = the (i18n) stage name (renderProgress maps it), count in the
        # sub line; keep the bar animated (indeterminate) until the first item
        # of a stage completes, so a slow first CoACD part never looks frozen
        name = _stage_map.get(stage, stage)
        _prog_stage(name, frac=((done / total) if (total and done) else None))
        _prog_update(sub=(f"{done}/{total}" if total else (detail or "")))
    try:
        pkg, data = _export_target(pkg_dir, robot_name, colors, params,
                                   progress=_bp,
                                   should_cancel=_export_cancel.is_set)
        fname = _export_fname(robot_name, pkg, params)
        with _export_lock:
            _export_out.update(data=data, fname=fname)
        _prog_finish(result={"ready": True, "fname": fname,
                             "download": "/api/export/zip/download"})
        print(f"[sw2robot.web] export ready: {fname} ({len(data)} bytes)")
    except ExportCancelled:
        _prog_finish(cancelled=True)
        logger.info("[sw2robot.web] export CANCELLED by user")
    except ValueError as e:
        _prog_finish(error=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        _prog_finish(error=f"{type(e).__name__}: {e}")
