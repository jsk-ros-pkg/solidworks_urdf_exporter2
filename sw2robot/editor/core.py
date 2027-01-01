"""Core API for the CAD -> robot-compiler bridge (UI-independent).

Every function here is callable from a CLI, the web editor, or a FastAPI
endpoint with no change -- that is the whole point (see the package docstring).

Pipeline:
    import_module()   #3  CAD package (sw2robot.exporter, no SolidWorks) -> RobotCompilerState
    load_module()     #3  an already-built URDF -> state (no rebuild)
    register_module() #3  drop the module into a robot-compiler registry dir
    rename_joint() / set_limits() / set_mimic() / set_servo() /
    set_axis_flip() / set_joint_type()                         interactive edits
    validate()            list the problems in the current state
    export_ros_package()  #4  state (+edits) -> ROS/MoveIt/Gazebo config ZIP

Hard-invalid edits (rename collision, mimic to a non-chain joint, bad servo id,
bad joint type) raise ``ValueError`` at the setter so a script fails fast; soft
issues (lower>=upper, duplicate servo ids) are surfaced by ``validate()``.
"""

from __future__ import annotations

import io
import math
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from sw2robot._cached_file import replace_bytes, replace_file, replace_text
from sw2robot.exporter.geometry import fmt_joint_num
from sw2robot.exporter.joint_types import (
    URDF_JOINT_TYPES,
    can_mimic,
    has_range,
    is_multi_dof,
    is_single_dof,
    placeholder_range,
    retype_drops,
    takes_axis,
    urdf_axis_xyz,
)
from sw2robot.exporter.package_options import (  # noqa: F401 (BUILD_ONLY_OUTPUTS: re-exported)
    BUILD_ONLY_OUTPUTS,
    PACKAGE_INPUTS,
    writer_inputs,
)
from sw2robot.exporter.urdf_writer import DEFAULT_EFFORT, DEFAULT_VELOCITY

from .state import PHYSICS_FIELDS as _PHYSICS_FIELDS
from .state import RobotCompilerState

__all__ = [
    "SERVO_PROFILES",
    "apply_servo_profile",
    "build_urdf",
    "chain_related",
    "export_ros_package",
    "extract_and_import",
    "import_module",
    "load_edits",
    "load_module",
    "load_state",
    "movable_names",
    "register_module",
    "rename_in_urdf",
    "rename_joint",
    "rename_link",
    "reverse_direction",
    "save_state",
    "set_actuator",
    "set_axis_flip",
    "set_color",
    "set_inertial",
    "set_joint_type",
    "set_limits",
    "set_mass_only",
    "set_mimic",
    "set_servo",
    "state_path",
    "sw_recent_assemblies",
    "sw_session_status",
    "validate",
]

JOINT_TYPES = URDF_JOINT_TYPES
#: what a link or joint name the editor gives may be: letters, digits and
#: underscore, not starting with a digit (the one rule; the editor's
#: server/link_edits.py asks :func:`name_is_valid`)
NAME_PATTERN = re.compile(r"^[A-Za-z_][0-9A-Za-z_]*$")


def name_is_valid(name: str) -> bool:
    """Whether ``name`` may name a link or joint (:data:`NAME_PATTERN`)."""
    return bool(NAME_PATTERN.match(name))


# --------------------------------------------------------------- topology
def movable_names(state: RobotCompilerState) -> list:
    return [j["name"] for j in state.movable_joints()]


def _link_parents(state: RobotCompilerState) -> dict:
    return {jj["child_link"]: jj["parent_link"] for jj in state.joints}


def _link_ancestors(link, link_parents) -> set:
    out, cur = set(), link
    while cur in link_parents:
        cur = link_parents[cur]
        out.add(cur)
    return out


def chain_related(state: RobotCompilerState, joint: str) -> list:
    """Movable joints that are an ancestor OR descendant of ``joint`` in the
    link tree (same kinematic chain) -- the only sensible mimic drivers."""
    by = {j["name"]: j for j in state.movable_joints()}
    if joint not in by:
        return []
    lp = _link_parents(state)
    a = by[joint]["child_link"]
    rel = []
    for k in state.movable_joints():
        if k["name"] == joint:
            continue
        b = k["child_link"]
        if a in _link_ancestors(b, lp) or b in _link_ancestors(a, lp):
            rel.append(k["name"])
    return rel


# --------------------------------------------------------------- persistence
def state_path(state: RobotCompilerState, path=None) -> Path:
    """Default sidecar for an interactive session's edits:
    ``<package_dir>/<robot_name>.sw2robot.json``."""
    if path:
        return Path(path)
    return Path(state.package_dir) / f"{state.robot_name}.sw2robot.json"


def save_state(state: RobotCompilerState, path=None) -> Path:
    """Write the full state (joints + edit overlay) to a JSON sidecar so an
    interactive session survives a restart."""
    p = state_path(state, path)
    p.parent.mkdir(parents=True, exist_ok=True)
    replace_text(p, state.model_dump_json(indent=2))
    return p


# the parsed-URDF keys a sidecar written before the switch to
# skrobot.urdf.ros_config carries (camelCase) -> the ones it uses now
_LEGACY_KEYS = {"parentLink": "parent_link", "childLink": "child_link",
                "lowerLimit": "lower_limit", "upperLimit": "upper_limit",
                "velocityLimit": "velocity_limit",
                "effortLimit": "effort_limit", "hasVisual": "has_visual",
                "hasCollision": "has_collision", "hasInertial": "has_inertial"}


def load_state(path) -> RobotCompilerState:
    """Load a complete state previously written by :func:`save_state`."""
    state = RobotCompilerState.model_validate_json(
        Path(path).read_text(encoding="utf-8"))
    for item in (*state.joints, *state.links):
        for old, new in _LEGACY_KEYS.items():
            if old in item:
                item.setdefault(new, item.pop(old))
    return state


def load_edits(state: RobotCompilerState, path=None) -> int:
    """Merge a saved edit overlay into ``state`` IN PLACE, keeping ``state``'s
    freshly-built joints/URDF.  Only edits whose joint/link still exists are
    applied (so a rebuilt module with changed names is handled gracefully).
    Returns the number of edits applied; 0 if no sidecar exists."""
    p = state_path(state, path)
    if not p.is_file():
        return 0
    saved = load_state(p)
    valid = {j["name"] for j in state.joints}
    n = 0
    for jn, edit in saved.edits.items():
        if jn in valid:
            state.edits[jn] = edit
            n += 1
    valid_links = {l["name"] for l in state.links}
    for ln, ledit in saved.link_edits.items():
        if ln in valid_links:
            state.link_edits[ln] = ledit
            n += 1
    return n


# --------------------------------------------------------------- #3 import
def load_module(urdf_path, package_dir=None) -> RobotCompilerState:
    """Parse an already-built URDF into a state -- NO sw2robot.exporter rebuild.

    ``package_dir`` (for meshes / registration) defaults to the URDF's
    grandparent (the ``<pkg>/urdf/<name>.urdf`` layout)."""
    from skrobot.urdf.ros_config import parse_urdf_content

    urdf_path = Path(urdf_path)
    parsed = parse_urdf_content(urdf_path.read_text(encoding="utf-8"))
    pkg = Path(package_dir) if package_dir else urdf_path.parents[1]
    return RobotCompilerState(
        robot_name=urdf_path.stem, urdf_path=str(urdf_path), package_dir=str(pkg),
        joints=parsed["joints"], links=parsed["links"], root_link=parsed["root_link"])


def import_module(package_dir, config_path=None, base_hint=None,
                  exclude=None, variant=None,
                  fresh_config=False) -> RobotCompilerState:
    """Build the CAD module headlessly (sw2robot.exporter build half, NO
    SolidWorks) from a cached ``graph.json`` package, then load it into a
    state.

    With ``variant`` (a name under the config's ``variants:``) the build
    variant is built and loaded instead; its state is named
    ``<robot>_<variant>``.  Without ``config_path`` the package's own
    joint config is used (:func:`~sw2robot.exporter.export.package_config`)."""
    from sw2robot.exporter.export import build

    urdf_path = build(package_dir, config_path=config_path,
                      base_hint=base_hint, exclude=exclude, variant=variant,
                      fresh_config=fresh_config)
    return load_module(urdf_path, package_dir=package_dir)


def package_inputs(package_dir, config_path=None, base_hint=None,
                   exclude=None, variant=None) -> dict:
    """What a package writer takes from the build of a CAD package.

    The robot is made by the sequence ``build`` (or ``build --variant``)
    runs (:mod:`sw2robot.exporter.pipeline`), so a package written from
    these inputs is the one the CLI's ``build --mujoco`` writes.

    Parameters
    ----------
    package_dir : str
        A package with a ``graph.json``.
    config_path : str, optional
        The joint config; without it the one the build uses
        (:func:`~sw2robot.exporter.export.package_config`).
    base_hint, exclude : optional
        As for :func:`import_module`.
    variant : str, optional
        A build variant of the config.

    Returns
    -------
    dict
        The :data:`PACKAGE_INPUTS` (``urdf_text``, ``mass_only``,
        ``loop_closures``, ``gazebo_sensors``, and the ``colors`` and
        ``materials`` of the config, a variant's settings merged in; None
        without any).

    Raises
    ------
    ValueError
        When the robot does not build (``ConfigError``, ``VariantError``,
        ``OutputInvalid``).
    """
    import os

    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.export import package_config
    from sw2robot.exporter.pipeline import package_output
    from sw2robot.exporter.report import ignoring
    from sw2robot.exporter.ros_source import _own_pkg_names
    from sw2robot.exporter.state import GraphState
    from sw2robot.exporter.variant import variant_robot_name

    graph = GraphState.load(os.path.join(package_dir, "graph.json"))
    config_path = package_config(package_dir, config_path)
    config = jointcfg.load(config_path) if config_path else None
    stem = (variant_robot_name(graph.robot_name, variant, config)
            if variant else graph.robot_name)
    # import_module's build has already reported this robot
    with ignoring():
        out = package_output(
            graph, config, variant, pkg_dir=package_dir,
            urdf_path=os.path.join(package_dir, "urdf", stem + ".urdf"),
            base_hint=base_hint, exclude=exclude,
            own_pkgs=_own_pkg_names(package_dir)).out
    inputs = writer_inputs(out)
    inputs["mass_only"] = set(out.mass_only)
    return inputs


def extract_and_import(assembly_path, out_dir=None, robot_name=None,
                       base_hint=None, config_path=None,
                       visible=False, progress=None,
                       sw=None, configuration=None) -> RobotCompilerState:
    """Drive SolidWorks to extract a live assembly, then build it into a state.

    This is the *whole* CAD->state pipeline in one call (the slow ``extract``
    half PLUS the fast ``build`` half), so the web editor can offer a single
    "Import from SolidWorks" button.  ``extract`` opens a throwaway COPY of
    ``assembly_path`` in its own SolidWorks instance and never touches the
    user's original file (see :class:`sw2robot.exporter.swcom.SolidWorks`).

    SolidWorks/pywin32 are Windows-only and imported lazily, so importing this
    module stays cheap and OS-agnostic (the headless ``build`` path never needs
    them).  ``progress`` -- if given -- is called with short status strings so a
    UI can show what the (multi-minute) extract is doing.

    ``configuration`` -- extract THIS assembly configuration instead of the
    file's saved-active one.  A configuration can suppress whole components and
    point instances at other variants of a part, so it decides what the URDF
    contains; None keeps the file's saved-active one (see
    :func:`sw2robot.exporter.export.configuration_names` for the choices).
    """
    from sw2robot.exporter.export import extract

    if progress:
        progress("reusing the warm SolidWorks session ..." if sw is not None
                 else "starting SolidWorks (this can take a minute) ...")
    pkg_dir = extract(assembly_path, out_dir=out_dir, robot_name=robot_name,
                      visible=visible, progress=progress, sw=sw,
                      configuration=configuration)
    # A re-extract regenerates graph.json but extract() leaves the existing
    # <name>.joints.yaml in place; the build uses it (package_config), so
    # re-extracting refreshes the geometry while keeping the user's work.
    if progress:
        progress("building URDF from the CAD graph ...")
    return import_module(pkg_dir, config_path=config_path, base_hint=base_hint)


def sw_session_status() -> dict:
    """READ-ONLY snapshot of the user's SolidWorks session, for UI guidance.

    Returns ``{running, instances, attachable, active_doc, active_assembly,
    dirty, pin_error}``.  Never saves, closes or modifies anything.

    ``pin_error`` is None, or the message of the :class:`SolidWorksPinError`
    that ``dedicated_pid()`` raises for an unusable ``$SOLIDWORKS_PID`` -- the
    same line an extraction refuses with.  It is decided before anything else,
    whether or not a SolidWorks runs, and nothing is attached to then.

    Empirics on this machine: the user's interactive SolidWorks registers in
    the COM Running Object Table only for processes in the SAME login session
    -- ``attachable`` is therefore True when this server was started from the
    user's own terminal and False from service-like shells, even while
    SolidWorks is visibly running.  ``dirty`` (unsaved changes) is only
    knowable when attachable; extraction always reads the SAVED file on disk,
    so a dirty active document means the user should save first (themselves;
    this tool never saves)."""
    st = {"running": False, "instances": 0, "attachable": False,
          "active_doc": None, "active_assembly": None, "dirty": None,
          "pin_error": None}
    import subprocess

    from sw2robot.exporter.swcom import (
        SolidWorks,
        SolidWorksPinError,
        dedicated_pid,
        safe_prop,
    )
    try:
        dedicated_pid()
    except SolidWorksPinError as e:
        # a status poll answers rather than fails: the page shows this line
        # in its SolidWorks status, and an extraction refuses with it
        st["pin_error"] = str(e)
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq SLDWORKS.exe", "/FO", "CSV",
             "/NH"], capture_output=True, text=True, timeout=15).stdout
        st["instances"] = out.count("SLDWORKS.exe")
        st["running"] = st["instances"] > 0
    except (OSError, subprocess.SubprocessError):
        pass        # no tasklist (not Windows) or it hung: "not running"
    if not st["running"] or st["pin_error"]:
        return st
    try:
        sw = SolidWorks(attach=True)
    except Exception:
        return st          # running but not attachable from this process
    st["attachable"] = True
    try:
        doc = safe_prop(sw.app, "ActiveDoc")
        if doc is not None:
            path = safe_prop(doc, "GetPathName") or safe_prop(doc, "GetTitle")
            st["active_doc"] = path
            if str(path or "").lower().endswith(".sldasm"):
                st["active_assembly"] = path
            flag = safe_prop(doc, "GetSaveFlag")
            st["dirty"] = bool(flag) if flag is not None else None
    finally:
        sw.shutdown()      # attach mode: drops the reference, touches nothing
    return st


def sw_recent_assemblies(limit: int = 10) -> list:
    """Best-effort list of recently-opened ``.sldasm``/``.sldprt`` paths from the
    SolidWorks MRU registry key, newest first -- used only to pre-fill / suggest
    an import path (an approximation of "the CAD file you have open").  Single
    parts are included because a lone ``.SLDPRT`` exports as a 1-link URDF too.
    Returns ``[]`` on any failure (non-Windows, no SolidWorks, key absent)."""
    try:
        import winreg
    except ImportError:
        return []
    out = []
    base = r"Software\SolidWorks"
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, base) as root:
            versions = []
            i = 0
            while True:
                try:
                    name = winreg.EnumKey(root, i)
                except OSError:
                    break
                i += 1
                if name.upper().startswith("SOLIDWORKS "):
                    versions.append(name)
    except OSError:
        return []
    # Newest SolidWorks version first (e.g. "SOLIDWORKS 2025" > "2024").  The MRU
    # lives under "<ver>\Recent File List" as values File1, File2, ... (full
    # paths, parts AND assemblies mixed); keep the .sldasm/.sldprt ones in
    # File-number order so File1 (most-recently-opened) is first.
    for ver in sorted(versions, reverse=True):
        sub = rf"{base}\{ver}\Recent File List"
        items = []
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, sub) as key:
                j = 0
                while True:
                    try:
                        vname, val, _t = winreg.EnumValue(key, j)
                    except OSError:
                        break
                    j += 1
                    if isinstance(val, str) and val.lower().endswith(
                            (".sldasm", ".sldprt")):
                        items.append((vname, val))
        except OSError:
            continue

        def _rank(item):
            digits = "".join(ch for ch in item[0] if ch.isdigit())
            return int(digits) if digits else 1 << 30
        for _vname, val in sorted(items, key=_rank):
            if val not in out:
                out.append(val)
        if out:
            break
    return out[:limit]


def register_module(state: RobotCompilerState, registry_dir) -> Path:
    """Copy the module (URDF + meshes) into a robot-compiler module registry dir
    so ``ModuleRegistry.scan()`` / the server picks it up."""
    registry_dir = Path(registry_dir)
    urdf_dir, meshes_dir = registry_dir / "urdf", registry_dir / "meshes"
    urdf_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir.mkdir(parents=True, exist_ok=True)
    src_meshes = Path(state.package_dir) / "meshes"
    if src_meshes.is_dir():
        for f in src_meshes.iterdir():
            if f.is_file():
                replace_file(meshes_dir / f.name,
                             lambda tmp, f=f: shutil.copy2(f, tmp))
    dst_urdf = urdf_dir / f"{state.robot_name}.urdf"
    replace_file(dst_urdf, lambda tmp: shutil.copy2(state.urdf_path, tmp))
    return dst_urdf


def export_mjcf_package(state: RobotCompilerState, dest_dir, **options) -> Path:
    """Write the MuJoCo package for this module under ``dest_dir``.

    A thin wrapper over :func:`sw2robot.exporter.mjcf_export.write_mjcf_package`
    that supplies the module's own package directory and name, and the per-link
    colour overrides the editor holds, on top of the ``colors`` given (a CAD
    package's: :func:`package_inputs`).  Extra keyword arguments
    (``urdf_text``, ``mass_only``, ``collision``, ``floating_base``,
    ``armature``, ...) go straight through.
    """
    from sw2robot.exporter.mjcf_export import write_mjcf_package

    colors = dict(options.get("colors") or {})
    colors.update(state.link_colors())
    options["colors"] = colors or None
    if options.pop("materials", None):
        # the PBR finish of glb visuals; MuJoCo's meshes are coloured by
        # `colors:`, so these are named, not written
        print("note: materials: not written to the MuJoCo package "
              "(glb visuals only)")
    if options.pop("gazebo_sensors", None):
        # Gazebo sensors are Gazebo's; the MuJoCo package has its own IMU
        # sensors (``imu_sensors``), so these are named, not written
        print("note: gazebo_sensors: not written to the MuJoCo package "
              "(Gazebo only)")
    return Path(write_mjcf_package(state.package_dir, state.robot_name,
                                   dest_dir, **options))


# --------------------------------------------------------------- edits
def _require_joint(state, joint):
    if joint not in {j["name"] for j in state.joints}:
        raise ValueError(f"no such joint: {joint}")


def _require_link(state, link):
    if link not in {l["name"] for l in state.links}:
        raise ValueError(f"no such link: {link}")


def rename_joint(state: RobotCompilerState, joint: str, new_name: str) -> None:
    _require_joint(state, joint)
    new_name = (new_name or "").strip()
    if not name_is_valid(new_name):
        raise ValueError(f"invalid joint name '{new_name}' "
                         f"(letters/digits/underscore, not starting with a digit)")
    for other in (j["name"] for j in state.joints):
        if other != joint and state.effective_name(other) == new_name:
            raise ValueError(f"name '{new_name}' already used by '{other}'")
    state.edit_for(joint).rename = new_name


def rename_link(state: RobotCompilerState, link: str, new_name: str) -> None:
    """Serve and export the link ``link`` (its base-URDF name) as
    ``new_name``, with everything that names it (:func:`rename_in_urdf`)."""
    _require_link(state, link)
    new_name = (new_name or "").strip()
    if not name_is_valid(new_name):
        raise ValueError(f"invalid link name '{new_name}' "
                         f"(letters/digits/underscore, not starting with a digit)")
    for other in (ln["name"] for ln in state.links):
        if other != link and state.effective_link_name(other) == new_name:
            raise ValueError(f"name '{new_name}' already used by '{other}'")
    state.link_edit_for(link).rename = new_name


def set_limits(state: RobotCompilerState, joint: str, lower: float, upper: float) -> None:
    # soft: lower>=upper is allowed transiently (GUI editing) but flagged by
    # validate(); raising here would thrash the two-field GUI editor.
    _require_joint(state, joint)
    e = state.edit_for(joint)
    e.lower, e.upper = float(lower), float(upper)


def set_mimic(state: RobotCompilerState, joint: str, mimic_joint: str,
              multiplier: float = 1.0, offset: float = 0.0) -> None:
    _require_joint(state, joint)
    if mimic_joint not in set(movable_names(state)):
        raise ValueError(f"mimic target '{mimic_joint}' is not a movable joint")
    from sw2robot.exporter.modelparts.loops import check_mimic_ring
    check_mimic_ring(mimic_masters(state), joint, mimic_joint)
    # NOTE: no same-chain restriction -- the parent/child relationship is not
    # always reliably known from CAD, so any movable joint may be a driver.
    e = state.edit_for(joint)
    e.mimic_joint, e.mimic_multiplier, e.mimic_offset = mimic_joint, multiplier, offset


def mimic_masters(state: RobotCompilerState) -> dict:
    """``{joint: master}`` (original names) of the mimics the export writes:
    the overlay's, else the base URDF's own ``<mimic>`` unless the overlay
    takes it away (:func:`clear_mimic`)."""
    return {j: m["joint"] for j, m in _mimics_now(state).items()}


def _mimics_now(state: RobotCompilerState) -> dict:
    """``{joint: {"joint", "multiplier", "offset"}}`` (original names) of
    the mimics the export writes, as :func:`mimic_masters` picks them."""
    out = {}
    try:
        root = ET.parse(state.urdf_path).getroot()
    except (OSError, ET.ParseError):
        root = None
    for je in (root.findall("joint") if root is not None else ()):
        mim = je.find("mimic")
        if mim is not None and mim.get("joint"):
            out[je.get("name")] = {
                "joint": mim.get("joint"),
                "multiplier": float(mim.get("multiplier", 1.0)),
                "offset": float(mim.get("offset", 0.0))}
    for j, e in state.edits.items():
        if e.mimic_joint:
            out[j] = {"joint": e.mimic_joint,
                      "multiplier": e.mimic_multiplier,
                      "offset": e.mimic_offset}
        elif e.taken_away("mimic_joint"):
            out.pop(j, None)
    return out


def clear_mimic(state: RobotCompilerState, joint: str) -> None:
    """Unlink ``joint``: no ``<mimic>``, neither the overlay's nor the one
    the base URDF has."""
    _require_joint(state, joint)
    e = state.edit_for(joint)
    e.take_away("mimic_joint")
    e.mimic_multiplier, e.mimic_offset = 1.0, 0.0


def set_servo(state: RobotCompilerState, joint: str, servo_id: int,
              direction: int = 1, angle_offset: float = 0.0) -> None:
    _require_joint(state, joint)
    if not (0 <= int(servo_id) <= 255):
        raise ValueError(f"servo_id {servo_id} out of range 0..255")
    if direction not in (1, -1):
        raise ValueError("direction must be +1 or -1")
    e = state.edit_for(joint)
    e.servo_id, e.direction, e.angle_offset = int(servo_id), direction, float(angle_offset)


# Servo profiles: model -> actuator + range defaults.
# effort N*m (stall torque), velocity rad/s (no-load), range rad.
# HLS3606M: 6 kg*cm @6V -> 0.588 N*m; 0.09 s/60deg @6V -> ~11.6 rad/s; 360deg.
SERVO_PROFILES = {
    "HLS3606M": {"effort": 0.588, "velocity": 11.6, "lower": -3.14159, "upper": 3.14159},
}


def set_actuator(state: RobotCompilerState, joint: str,
                 effort: float | None = None,
                 velocity: float | None = None) -> None:
    """Set the joint's effort (N*m) and/or velocity (rad/s) limits."""
    _require_joint(state, joint)
    e = state.edit_for(joint)
    if effort is not None:
        e.effort = float(effort)
    if velocity is not None:
        e.velocity = float(velocity)


def _physics_now(state: RobotCompilerState, joint: str) -> dict:
    """``{field: value}`` of ``joint``'s physics as built: the overlay's when
    it holds them (``JointEdit.physics``), else the base URDF's."""
    e = state.edits.get(joint)
    if e is not None and e.physics:
        return {k: getattr(e, k) for k in _PHYSICS_FIELDS}
    out = dict.fromkeys(_PHYSICS_FIELDS)
    root = ET.parse(state.urdf_path).getroot()
    je = next((j for j in root.findall("joint") if j.get("name") == joint),
              None)
    for tag, pairs in _PHYSICS_ELEMENTS:
        el = None if je is None else je.find(tag)
        for attr, fld in pairs:
            if el is not None and el.get(attr) is not None:
                out[fld] = float(el.get(attr))
    return out


def _hold_physics(state: RobotCompilerState, joint: str):
    """The overlay of ``joint``, made to hold its physics (from the base URDF
    the first time) so that they can be changed."""
    now = _physics_now(state, joint)
    e = state.edit_for(joint)
    if not e.physics:
        for k, v in now.items():
            setattr(e, k, v)
        e.physics = True
    return e


def check_joint_physics(state: RobotCompilerState, joint: str,
                        **fields) -> None:
    """Raise ValueError when :func:`set_joint_physics` with ``fields`` would
    leave ``joint`` a ``<safety_controller>`` without ``k_velocity``."""
    from sw2robot.exporter.jointcfg import safety_problem

    now = _physics_now(state, joint)
    keys = ("soft_lower_limit", "soft_upper_limit", "k_position",
            "k_velocity")
    safety = {k: (fields[k] if k in fields else now[k]) for k in keys}
    message = safety_problem(safety)
    if message is not None:
        raise ValueError(f"joint '{joint}': {message}")


def set_joint_physics(state: RobotCompilerState, joint: str, **fields) -> None:
    """Set optional URDF joint physics on the overlay -- ``<dynamics>`` (damping,
    friction), ``<safety_controller>`` (soft_lower_limit, soft_upper_limit,
    k_position, k_velocity) and ``<calibration>`` (cal_rising, cal_falling).

    Pass a field as ``None`` to clear it (drop that attribute); omit it to leave
    it unchanged (as the base URDF has it, until the overlay holds it).
    Unknown keys are ignored.  Raises ValueError, changing
    nothing, when the result is a ``<safety_controller>`` without
    ``k_velocity``, which URDF does not allow."""
    _require_joint(state, joint)
    check_joint_physics(state, joint, **fields)
    e = _hold_physics(state, joint)
    for key, val in fields.items():
        if key not in _PHYSICS_FIELDS:
            continue
        setattr(e, key, None if val is None else float(val))


def apply_servo_profile(state: RobotCompilerState, joint: str,
                        model: str | None) -> dict | None:
    """Record the servo model and, if known, auto-fill effort / velocity / range
    from its profile.  Returns the applied profile (or None)."""
    _require_joint(state, joint)
    e = state.edit_for(joint)
    e.servo_model = model or None
    p = SERVO_PROFILES.get(model or "")
    if p:
        e.effort = p["effort"]
        e.velocity = p["velocity"]
        e.lower = p["lower"]
        e.upper = p["upper"]
    return p


def set_axis_flip(state: RobotCompilerState, joint: str, flip: bool = True) -> None:
    _require_joint(state, joint)
    state.edit_for(joint).flip_axis = bool(flip)


def set_joint_type(state: RobotCompilerState, joint: str, jtype: str) -> None:
    _require_joint(state, joint)
    if jtype not in JOINT_TYPES:
        raise ValueError(f"invalid joint type '{jtype}' (one of {JOINT_TYPES})")
    state.edit_for(joint).jtype = jtype


def _base_range(e, parsed):
    """``(lower, upper)`` the served URDF gives the joint ``parsed`` before
    the edit ``e``'s own limits: the base URDF's, or, for a joint the edit
    gave another type, the placeholder of that type (as :func:`build_urdf`
    writes it)."""
    if e.jtype and e.jtype != parsed.get("type") and has_range(e.jtype):
        return placeholder_range(e.jtype)
    return parsed.get("lower_limit", 0.0), parsed.get("upper_limit", 0.0)


def reverse_direction(state: RobotCompilerState, joint: str) -> None:
    """Reverse the joint's rotation sense: flip the axis AND remap the limits to
    ``[-upper, -lower]`` (negate+swap, so the range stays valid), and the
    overlay's soft limits and calibration edges the same way, and every
    ``<mimic>`` that names its value (its own and its followers').  The
    physical motion range is preserved; the sign of the joint command is
    inverted."""
    from sw2robot.exporter.jointcfg import CALIBRATION_RANGE, SAFETY_RANGE, turned_range

    _require_joint(state, joint)
    # the base's soft limits and calibration edges turn too
    e = _hold_physics(state, joint)
    parsed = next((j for j in state.joints if j["name"] == joint), {})
    e.flip_axis = not e.flip_axis
    for fields, pair in (
            (("soft_lower_limit", "soft_upper_limit"), SAFETY_RANGE),
            (("cal_falling", "cal_rising"), CALIBRATION_RANGE)):
        turned = turned_range({k: getattr(e, f) for k, f in zip(pair, fields)},
                              pair)
        for k, f in zip(pair, fields):
            setattr(e, f, turned.get(k))
    # only revolute/prismatic joints carry a travel range -- don't fabricate a
    # degenerate [0, 0] limit on a continuous/fixed joint that has none
    if has_range(state.effective_type(parsed)):
        base_lo, base_hi = _base_range(e, parsed)
        lo = e.lower if e.lower is not None else base_lo
        hi = e.upper if e.upper is not None else base_hi
        e.lower, e.upper = -hi, -lo
    # the mimics that name this joint's value, its own and its followers',
    # turned for -q as the CAD side turns them (exporter _turned_mimic)
    from sw2robot.exporter.variant import _turned_mimic
    for follower, m in _mimics_now(state).items():
        own, master = follower == joint, m["joint"] == joint
        if not (own or master):
            continue
        t = _turned_mimic(m, own, master)
        fe = state.edit_for(follower)
        fe.mimic_joint = m["joint"]
        fe.mimic_multiplier, fe.mimic_offset = t["multiplier"], t["offset"]


# --------------------------------------------------------------- link edits
_HEX6 = re.compile(r"[0-9a-f]{6}")


def set_color(state: RobotCompilerState, link: str, color: str | None) -> None:
    """Set a link's visual colour as ``#RRGGBB`` (baked into the URDF
    ``<visual><material>`` by :func:`build_urdf`).  ``color=None`` / ``''``
    clears the override (keeping whatever the base URDF carries)."""
    _require_link(state, link)
    color = hex_color(color)
    if color is None:
        if link in state.link_edits:     # clear without creating a stray entry
            state.link_edits[link].color = None
        return
    state.link_edit_for(link).color = color


def hex_color(color) -> str | None:
    """A colour as sent (``'#RRGGBB'``, ``'rrggbb'``, padded or upper case)
    as ``'#rrggbb'``; None for none (``None`` / ``''``, which removes an
    override).

    Raises
    ------
    ValueError
        Not six hex digits.
    """
    if not color:
        return None
    h = str(color).strip().lstrip("#").lower()
    if not _HEX6.fullmatch(h):
        raise ValueError(f"invalid color {color!r}: want #RRGGBB")
    return "#" + h


def set_mass_only(state: RobotCompilerState, link: str, on: bool = True) -> None:
    """Mark a link mass-only: :func:`build_urdf` drops its visual/collision and
    folds its inertial into the fixed parent (weight kept, geometry gone).
    ``on=False`` clears it (without leaving a stray overlay entry)."""
    _require_link(state, link)
    if on:
        state.link_edit_for(link).mass_only = True
    elif link in state.link_edits:
        state.link_edits[link].mass_only = False


def set_inertial(state: RobotCompilerState, link: str,
                 mass: float | None = None,
                 com: list | None = None,
                 inertia: list | None = None) -> None:
    """Override a link's inertial properties (any subset).  ``mass`` kg (> 0),
    ``com`` the inertial-origin ``[x, y, z]``, ``inertia`` the tensor
    ``[ixx, ixy, ixz, iyy, iyz, izz]``.  Unset fields keep the base URDF value;
    pass a value to change just that one."""
    _require_link(state, link)
    # validate EVERYTHING before touching state, so a rejected request leaves no
    # partial override behind (matches the fail-fast contract of the setters)
    mass, com, inertia = inertial_values(mass, com, inertia)
    e = state.link_edit_for(link)
    if mass is not None:
        e.mass = mass
    if com is not None:
        e.com = com
    if inertia is not None:
        e.inertia = inertia


def inertial_values(mass=None, com=None, inertia=None):
    """``(mass, com, inertia)`` of an inertial override, checked and as
    floats; a None is a value not set (the base URDF's is kept).

    Raises
    ------
    ValueError, TypeError
        A value that is not a number, a list of the wrong length, a mass
        that is not finite and > 0, or a tensor no simulator takes.
    """
    if mass is not None:
        mass = float(mass)
        if not math.isfinite(mass) or mass <= 0:
            raise ValueError(f"mass must be a finite number > 0 (got {mass})")
    if com is not None:
        com = [float(x) for x in com]
        if len(com) != 3:
            raise ValueError("com must be [x, y, z]")
        if not all(math.isfinite(x) for x in com):
            raise ValueError(f"com must be finite (got {com})")
    if inertia is not None:
        inertia = [float(x) for x in inertia]
        if len(inertia) != 6:
            raise ValueError("inertia must be [ixx, ixy, ixz, iyy, iyz, izz]")
        # physics sanity (positive-definite + triangle inequality): the same
        # check the exporter applies to generated inertials, so a hand-entered
        # tensor can't export a simulator-breaking link.  The tensor checks are
        # mass-independent, so use a positive placeholder when mass is unset here.
        from skrobot.utils.inertia import validate_inertia
        probs = validate_inertia(mass if mass is not None else 1.0, inertia)
        if probs:
            raise ValueError("invalid inertia: " + "; ".join(probs))
    return mass, com, inertia


# --------------------------------------------------------------- validation
def validate(state: RobotCompilerState) -> list:
    """Return a list of human-readable problems with the current state.  Empty
    list = the module will export to a well-formed URDF."""
    problems = []
    movable = set(movable_names(state))

    # duplicate effective joint names
    seen = {}
    for j in state.joints:
        seen.setdefault(state.effective_name(j["name"]), []).append(j["name"])
    for name, origs in seen.items():
        if len(origs) > 1:
            problems.append(f"duplicate joint name '{name}' ({', '.join(origs)})")

    servo_ids = {}
    for orig, e in state.edits.items():
        if e.lower is not None and e.upper is not None and e.lower >= e.upper:
            problems.append(f"{orig}: lower >= upper ({e.lower} >= {e.upper})")
        if e.servo_id is not None:
            if not (0 <= e.servo_id <= 255):
                problems.append(f"{orig}: servo_id {e.servo_id} out of range 0..255")
            servo_ids.setdefault(e.servo_id, []).append(orig)
        if e.mimic_joint and e.mimic_joint not in movable:
            problems.append(f"{orig}: mimic target '{e.mimic_joint}' is not a movable joint")
        if e.jtype and e.jtype not in JOINT_TYPES:
            problems.append(f"{orig}: invalid joint type '{e.jtype}'")
    for sid, origs in servo_ids.items():
        if len(origs) > 1:
            problems.append(f"servo_id {sid} used by multiple joints ({', '.join(origs)})")
    return problems


# --------------------------------------------------------------- #4 export
def _set_xyz(elem, vec):
    from sw2robot.exporter.geometry import fmt_urdf_vec

    elem.set("xyz", fmt_urdf_vec(vec))


def _hex_to_rgba(hex_color: str) -> str:
    """``#RRGGBB`` -> a URDF ``rgba`` string with opaque alpha."""
    from sw2robot.exporter.colorspec import color_rgba

    r, g, b, _a = color_rgba(hex_color)
    return f"{r:.6g} {g:.6g} {b:.6g} 1"


def _apply_color(link_elem, hex_color: str) -> None:
    """Set ``<material><color rgba>`` on every ``<visual>`` of the link (creating
    the material/color when absent) -- URDF's per-visual colour model.  A no-op
    when the link has no ``<visual>`` (nothing to paint)."""
    rgba = _hex_to_rgba(hex_color)
    mat_name = "color_" + hex_color.lstrip("#")
    for vis in link_elem.findall("visual"):
        mat = vis.find("material")
        if mat is None:
            mat = ET.SubElement(vis, "material")
        mat.set("name", mat_name)
        col = mat.find("color")
        if col is None:
            col = ET.SubElement(mat, "color")
        col.set("rgba", rgba)


def _apply_inertial(link_elem, mass, com, inertia) -> None:
    """Override the subset of ``<inertial>`` (mass / origin xyz / inertia tensor)
    that is not None, creating the ``<inertial>`` and its children as needed.

    A partial edit on a link that has NO ``<inertial>`` would otherwise emit an
    invalid block (URDF requires both ``<mass>`` and ``<inertia>``), so when the
    block is freshly created any field this edit did not supply is backfilled
    with the same neutral placeholder the exporter uses (mass 0.1 kg, diagonal
    inertia 1e-4)."""
    ine = link_elem.find("inertial")
    created = ine is None
    if created:
        ine = ET.SubElement(link_elem, "inertial")
    if com is not None:
        org = ine.find("origin")
        if org is None:
            org = ET.SubElement(ine, "origin")
            org.set("rpy", "0 0 0")
        _set_xyz(org, com)
    if mass is not None:
        m = ine.find("mass")
        if m is None:
            m = ET.SubElement(ine, "mass")
        m.set("value", f"{mass:.8g}")
    if inertia is not None:
        tensor = ine.find("inertia")
        if tensor is None:
            tensor = ET.SubElement(ine, "inertia")
        for k, v in zip(("ixx", "ixy", "ixz", "iyy", "iyz", "izz"), inertia):
            tensor.set(k, f"{v:.8g}")
    if created:                       # guarantee a complete, valid <inertial>
        if ine.find("mass") is None:
            ET.SubElement(ine, "mass").set("value", "0.1")
        if ine.find("inertia") is None:
            tensor = ET.SubElement(ine, "inertia")
            for k in ("ixx", "iyy", "izz"):
                tensor.set(k, "0.0001")
            for k in ("ixy", "ixz", "iyz"):
                tensor.set(k, "0")


def _safe_name(name: str) -> str:
    """Sanitize one URDF identifier (link/joint name) the same way the exporter
    does: keep ``[A-Za-z0-9_]``, collapse every other run to ``_``, never start
    with a digit.  Idempotent on names that are already valid."""
    from sw2robot.exporter.model import safe_name
    return safe_name(name)


# <element>: (urdf attribute, JointEdit field) pairs, in URDF attribute order.
_PHYSICS_ELEMENTS = (
    ("dynamics", (("damping", "damping"), ("friction", "friction"))),
    ("safety_controller", (("soft_lower_limit", "soft_lower_limit"),
                           ("soft_upper_limit", "soft_upper_limit"),
                           ("k_position", "k_position"),
                           ("k_velocity", "k_velocity"))),
    ("calibration", (("rising", "cal_rising"), ("falling", "cal_falling"))),
)


def _apply_joint_physics(je, edit) -> None:
    """Bake the overlay's ``<dynamics>`` / ``<safety_controller>`` /
    ``<calibration>`` onto a movable joint element.  Each element is (re)built
    from the set fields, or removed when the overlay clears them all.  A
    joint whose overlay does not hold its physics keeps the base's."""
    if not edit.physics or not is_single_dof(je.get("type")):
        return
    for tag, pairs in _PHYSICS_ELEMENTS:
        attrs = {attr: getattr(edit, fld) for attr, fld in pairs
                 if getattr(edit, fld) is not None}
        el = je.find(tag)
        if not attrs:
            if el is not None:
                je.remove(el)
            continue
        if el is None:
            el = ET.SubElement(je, tag)
        else:
            el.attrib.clear()
        for attr, val in attrs.items():
            el.set(attr, fmt_joint_num(val))


def _apply_limit(je, edit) -> None:
    """Bake the overlay's range and actuator limits onto a movable joint's
    ``<limit>``.  A taken-away effort / velocity is the URDF writer's
    default, as a joint config without one builds; a continuous joint with
    both taken away has no ``<limit>``, as the writer leaves it."""
    keys = ("effort", "velocity")
    gone = [k for k in keys if edit.taken_away(k)]
    if not is_single_dof(je.get("type")) or not (
            gone or any(v is not None for v in
                        (edit.lower, edit.upper, edit.effort, edit.velocity))):
        return
    lim = je.find("limit")
    if not has_range(je.get("type")) and len(gone) == len(keys):
        if lim is not None:
            je.remove(lim)
        return
    created = lim is None
    if created:
        lim = ET.SubElement(je, "limit")
    defaults = {"effort": DEFAULT_EFFORT, "velocity": DEFAULT_VELOCITY}
    # continuous joints carry no lower/upper, only effort/velocity
    bounds = ("lower", "upper") if has_range(je.get("type")) else ()
    for k in (*bounds, *keys):
        v = getattr(edit, k)
        if v is None and (k in gone or created) and k in defaults:
            v = defaults[k]
        if v is not None:
            lim.set(k, fmt_joint_num(v))


#: Sensor elements whose whole text is the frame (a link) the sensor is in.
_SENSOR_FRAME_TAGS = ("frame_name", "frameName", "gz_frame_id",
                      "ignition_frame_id", "frame_id", "bodyName",
                      "body_name")


def rename_in_urdf(root, joints=None, links=None) -> list[str]:
    """Rename joints and links of the URDF ``root`` in place, with every
    place that names them.

    ``joints`` / ``links`` are ``{old name: new name}``; all are applied at
    once from the old names, so names swapped between two joints (or two
    links) come out right.  Changed: the ``<joint>`` / ``<link>`` names,
    a joint's ``<parent>`` / ``<child>``, ``<mimic joint=>``, the joints of
    every ``<transmission>`` (top-level or in ``<ros2_control>``), the
    joints of ``<ros2_control>``, ``<gazebo reference=>`` (a link first, as
    the SDF converter reads it), a URDF ``<sensor>``'s ``<parent link=>``
    and the frame of a sensor (:data:`_SENSOR_FRAME_TAGS`, or a ros2_control
    ``<param name="frame_id">``).

    A free-form plugin block (``<plugin>`` anywhere) is not guessed at: an
    element in it whose whole text, ``name`` or ``joint`` attribute is an
    old name is left as it is and returned.

    Returns
    -------
    list of str
        ``"<where> still names joint|link '<old>' (now '<new>')"`` for each
        such element, in document order.
    """
    joints = {k: v for k, v in (joints or {}).items() if v != k}
    links = {k: v for k, v in (links or {}).items() if v != k}
    if not joints and not links:
        return []
    parent = {c: p for p in root.iter() for c in p}

    def inside(el, tag):
        while el is not None:
            if el.tag == tag:
                return True
            el = parent.get(el)
        return False

    def swap(el, attr, names):
        v = el.get(attr)
        if v in names:
            el.set(attr, names[v])

    def swap_text(el, names):
        v = (el.text or "").strip()
        if v in names:
            el.text = names[v]

    for le in root.findall("link"):
        swap(le, "name", links)
    for je in root.findall("joint"):
        swap(je, "name", joints)
        for tag in ("parent", "child"):
            for el in je.findall(tag):
                swap(el, "link", links)
        for el in je.findall("mimic"):
            swap(el, "joint", joints)
    for tr in root.iter("transmission"):
        for el in tr.findall("joint"):
            swap(el, "name", joints)
    for rc in root.iter("ros2_control"):
        for el in rc.findall("joint"):
            swap(el, "name", joints)
        for el in rc.iter("param"):
            if el.get("name") == "frame_id" and not inside(el, "plugin"):
                swap_text(el, links)
    for gz in root.iter("gazebo"):
        ref = gz.get("reference")
        if ref in links:
            gz.set("reference", links[ref])
        elif ref in joints:
            gz.set("reference", joints[ref])
    for se in root.iter("sensor"):
        for el in se.findall("parent"):
            swap(el, "link", links)
        for tag in _SENSOR_FRAME_TAGS:
            for el in se.iter(tag):
                if not inside(el, "plugin"):
                    swap_text(el, links)

    notes = []
    for kind, names in (("joint", joints), ("link", links)):
        for pl in root.iter("plugin"):
            for el in pl.iter():
                vals = [(el.text or "").strip(), el.get("name"),
                        el.get("joint")]
                for old in names:
                    if old in vals:
                        notes.append(f"<{el.tag}> in <plugin "
                                     f"{pl.get('name') or ''}> still names "
                                     f"{kind} '{old}' (now '{names[old]}')")
    return notes


def _base_urdf_root(state: RobotCompilerState, base_text=None):
    """The base URDF of ``state`` (``base_text`` when given, else its file)
    parsed with its comments kept."""
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    if base_text is None:
        base_text = Path(state.urdf_path).read_text(encoding="utf-8")
    return ET.fromstring(base_text, parser=parser)


def rename_leftovers(state: RobotCompilerState) -> list[str]:
    """What the overlay's renames leave naming an old name, as
    :func:`rename_in_urdf` returns it."""
    return rename_in_urdf(_base_urdf_root(state), *state.renames())


def build_urdf(state: RobotCompilerState, sanitize: bool = True,
               fold_mass_only: bool = True, base_text: str | None = None
               ) -> str:
    """The CAD URDF with the interactive overlay baked in -- per-joint (rename,
    limits, mimic, axis flip, joint type) AND per-link (colour, inertial) -- so
    the exported package and configs stay consistent.

    With ``sanitize`` (default), link/joint names are passed through
    :func:`skrobot.urdf.sanitize_urdf_names` last, so a CAD-derived URDF is
    guaranteed free of hyphens and other unsafe characters.  Pass
    ``sanitize=False`` when editing a URDF the user opened directly: its names
    are already its own contract (the viewer shows them, edits reference them),
    so they must be preserved verbatim.

    ``fold_mass_only`` (default) lumps each mass-only link into its fixed parent
    -- the export representation.  Pass ``False`` for the editor's served URDF so
    a mass-only link is kept (geometry stripped, link + fixed joint preserved) and
    stays selectable in the joint tree; otherwise it folds away and the user has
    no row left to toggle it back off (mirrors how CAD mode keeps the link).

    ``base_text`` is the URDF the overlay is applied to, when it is not the
    state's file (the build's robot held in memory, :func:`package_inputs`)."""
    # Preserve XML comments on the round trip: a CAD-exported URDF carries
    # per-link ``<!-- sw2robot material=... density=... inertia=... -->``
    # provenance, and the user may open / edit / re-export it here.  The default
    # parser silently drops comments, so use a comment-keeping TreeBuilder; the
    # comment nodes have a non-string tag, so findall("link")/("joint") below
    # still ignore them.
    root = _base_urdf_root(state, base_text)
    for je in root.findall("joint"):
        e = state.edits.get(je.get("name"))
        if e is None or e.is_empty():
            continue
        # a type the base already has is no type edit: it keeps the base's
        # <limit>/<axis>, as a joint changed away and back must be the base
        if e.jtype and e.jtype != je.get("type"):
            je.set("type", e.jtype)
            for tag in retype_drops(e.jtype):
                el = je.find(tag)
                if el is not None:
                    je.remove(el)
            # the base's range was for another type (radians, metres or
            # none): the joint gets the placeholder of its new type, as a
            # CAD build gives a row without lower/upper; a range the edit
            # states is applied over it below
            lim = je.find("limit")
            if has_range(e.jtype) and lim is not None:
                lo, up = placeholder_range(e.jtype)
                lim.set("lower", fmt_joint_num(lo))
                lim.set("upper", fmt_joint_num(up))
        # backfill the <axis> BEFORE the flip, so flipping a joint that this same
        # edit just made movable (it had no axis) still takes effect
        if takes_axis(je.get("type")) and je.find("axis") is None:
            # written out as the axis the joint already had (the URDF
            # default), so the edit does not turn it about another line
            _set_xyz(ET.SubElement(je, "axis"), urdf_axis_xyz(je))
        if e.flip_axis:
            ax = je.find("axis")
            if ax is not None:
                _set_xyz(ax, [-v for v in urdf_axis_xyz(je)])
        _apply_limit(je, e)
        mim = je.find("mimic")
        if e.taken_away("mimic_joint") and mim is not None:
            je.remove(mim)
        elif e.mimic_joint and can_mimic(je.get("type")):
            if mim is None:
                mim = ET.SubElement(je, "mimic")
            mim.set("joint", e.mimic_joint)
            mim.set("multiplier", fmt_joint_num(e.mimic_multiplier))
            mim.set("offset", fmt_joint_num(e.mimic_offset))
        # a joint made movable (e.g. fixed -> revolute) must satisfy URDF's
        # requirement of a <limit> for revolute/prismatic; add a placeholder when
        # the type edit didn't supply one (the <axis> was backfilled above), so
        # the type change alone never yields an invalid URDF.
        ftype = je.get("type")
        if has_range(ftype) and je.find("limit") is None:
            lim = ET.SubElement(je, "limit")
            lo, up = placeholder_range(ftype)
            lim.set("lower", fmt_joint_num(lo))
            lim.set("upper", fmt_joint_num(up))
            lim.set("effort", fmt_joint_num(DEFAULT_EFFORT))
            lim.set("velocity", fmt_joint_num(DEFAULT_VELOCITY))
        # optional <dynamics>/<safety_controller>/<calibration> from the overlay
        _apply_joint_physics(je, e)

    # A scalar mimic cannot follow a joint with several coordinates, and a
    # joint that is not one coordinate itself (fixed, planar, floating)
    # follows nothing; the overlay keeps the coupling, so the joint made
    # movable again follows again (as the CAD build: resolve_mimic_masters).
    multi_dof = {je.get("name") for je in root.findall("joint")
                 if is_multi_dof(je.get("type"))}
    for je in root.findall("joint"):
        mim = je.find("mimic")
        if mim is not None:
            master = mim.get("joint")
            if not can_mimic(je.get("type")) or master in multi_dof:
                je.remove(mim)

    # per-link overlay: visual colour + inertial (keyed by the base-URDF name,
    # applied before the name sanitize so references stay consistent)
    # mass-only is valid only on a fixed child (its inertial lumps into the fixed
    # parent); honour it only there, so a stray flag can't make a movable link
    # invisible.  Joint types are final by now (the overlay loop above ran).
    # only the mass-only path needs the child->joint-type map; skip building it
    # (a full joint sweep) on the common no-mass-only refresh
    any_mass_only = any(led.mass_only for led in state.link_edits.values())
    child_jtype = {je.find("child").get("link"): je.get("type")
                   for je in root.findall("joint")
                   if je.find("child") is not None} if any_mass_only else {}
    mass_only = set()
    for le in root.findall("link"):
        led = state.link_edits.get(le.get("name"))
        if led is None:
            continue
        if led.color:
            _apply_color(le, led.color)
        if led.mass is not None or led.com is not None or led.inertia is not None:
            _apply_inertial(le, led.mass, led.com, led.inertia)
        if led.mass_only and child_jtype.get(le.get("name")) == "fixed":
            for geo in le.findall("visual") + le.findall("collision"):
                le.remove(geo)              # weight kept (inertial), geometry gone
            mass_only.add(le.get("name"))

    # fold the mass-only links into their fixed parent so the weight reaches it
    # (export only; the editor keeps the stripped link so it stays selectable)
    if mass_only and fold_mass_only:
        from sw2robot.exporter.ros_fold import fold_fixed_links
        fold_fixed_links(root, only=mass_only)

    # the overlay is keyed by the base URDF's names: the renames go last
    rename_in_urdf(root, *state.renames())

    # final guarantee: no hyphens/spaces/etc. in any emitted link or joint name
    if sanitize:
        from skrobot.urdf.sanitize import sanitize_urdf_names
        sanitize_urdf_names(root)
    return ET.tostring(root, encoding="unicode")


def _servo_mappings(state: RobotCompilerState, parsed_joints: list) -> list:
    by_name = {j["name"]: j for j in parsed_joints}
    final_name = {
        orig.get("name"): parsed.get("name")
        for orig, parsed in zip(state.joints, parsed_joints)
    }
    out = []
    for orig, e in state.edits.items():
        if e.servo_id is None:
            continue
        eff = final_name.get(orig) or _safe_name(e.rename or orig)
        j = by_name.get(eff, {})
        out.append({
            "jointName": eff, "servoId": e.servo_id, "direction": e.direction,
            "angleOffset": e.angle_offset,
            "minAngle": e.lower if e.lower is not None else j.get("lower_limit", 0.0),
            "maxAngle": e.upper if e.upper is not None else j.get("upper_limit", 0.0),
        })
    return out


def _renamed_inputs(state: RobotCompilerState, *, urdf_text=None,
                    mass_only=None, loop_closures=None, gazebo_sensors=None,
                    colors=None) -> dict:
    """The :func:`build_ros_description` keywords for the inputs of
    :func:`package_inputs`, naming the links and joints as the state exports
    them (its renames), with the state's edits over the build's URDF and its
    colours over the config's."""
    joints, links = state.renames()

    def link(name):
        return links.get(name, name)

    if mass_only is not None:
        mass_only = {link(n) for n in mass_only}
    sensors = [dict(e, link=link(e["link"])) if "link" in e else e
               for e in gazebo_sensors or []]
    if loop_closures:
        loop_closures = dict(
            loop_closures,
            closures=[dict(c, link_a=link(c["link_a"]),
                           link_b=link(c["link_b"]))
                      for c in loop_closures.get("closures") or []],
            **{k: [joints.get(n, n) for n in loop_closures[k]]
               for k in ("dependent", "independent") if k in loop_closures},
            **({"frame": link(loop_closures["frame"])}
               if loop_closures.get("frame") else {}))
    painted = {link(k): v for k, v in (colors or {}).items()}
    painted.update(state.link_colors())
    return {"urdf_text": build_urdf(state, base_text=urdf_text),
            "mass_only": mass_only, "loop_closures": loop_closures or {},
            "gazebo_sensors": sensors, "colors": painted or None}


def _portable_urdf(state: RobotCompilerState, inputs: dict | None = None):
    """The state's URDF with every mesh converted to what ROS loaders read
    (colour ``.dae`` visuals, ``.stl`` collisions) and referenced relative to
    the URDF as ``../meshes/<file>``, plus ``[("meshes/<file>", bytes), ...]``
    -- the same conversion the editor's ROS ZIP export does.

    With ``inputs`` (:func:`package_inputs`) the robot is the build's
    (its URDF, mass-only links, loop closures, Gazebo sensors and
    colours) with the state's edits over it, and the third item is
    ``{"loop_closures": ..., "gz_sensors": (sensors, placements)}`` as
    this URDF has them.  Without, the package's sidecar files are read as
    before and the third item is None."""
    from sw2robot.exporter.ros_export import build_ros_description

    if inputs is None:
        files = build_ros_description(state.package_dir, state.robot_name,
                                      colors=state.link_colors() or None,
                                      urdf_text=build_urdf(state),
                                      url_style="relative")
        carried = None
    else:
        closures, sensors = [], []
        files = build_ros_description(
            state.package_dir, state.robot_name, url_style="relative",
            closures_out=closures, sensors_out=sensors,
            **_renamed_inputs(state, **inputs))
        carried = {"loop_closures": closures[0] if closures else None,
                   "gz_sensors": sensors[0]}
    urdfs = [blob for arc, blob in files if arc.endswith(".urdf")]
    if len(urdfs) != 1:
        raise RuntimeError(f"expected one URDF from the ROS conversion, "
                           f"got {len(urdfs)}")
    meshes = []
    for arc, blob in files:
        _, _, rel = arc.partition("/")
        if rel.startswith("meshes/"):
            meshes.append((rel, blob))
    return urdfs[0].decode("utf-8"), meshes, carried


def export_ros_package(state: RobotCompilerState, out_path,
                       export_options: dict | None = None,
                       strict: bool = False, *, urdf_text=None,
                       mass_only=None, loop_closures=None,
                       gazebo_sensors=None, colors=None,
                       materials=None) -> Path:
    """Produce the final ROS/MoveIt/Gazebo/IL config ZIP via skrobot's
    ``export_all_configs``, with the servo mapping and imitation-learning
    configs -- sw2robot's own -- added as extra files.  ``export_options``
    takes skrobot's ``include_urdf`` / ``include_moveit`` / ``include_gazebo``
    plus ``include_servo_mapping`` / ``include_imitation_learning`` (all on by
    default).  With ``strict=True`` a non-empty ``validate(state)`` raises
    instead of writing a broken package.

    ``urdf_text``, ``mass_only``, ``loop_closures``, ``gazebo_sensors``,
    ``colors`` and ``materials`` are the robot as the build made it
    (:func:`package_inputs`), the state's edits applied over it; the
    ``materials`` are named, not written (this ZIP has no glb visuals).  The
    Gazebo sensors go into ``urdf/ros2_control.xacro`` and the loop
    closures into ``config/loop_closures.yaml``, as in the ROS 2 package
    of ``build``; what this ZIP cannot carry is named in a printed line.
    Given none of them, the robot is the state's URDF file and the
    package's sidecar files."""
    from skrobot.urdf.ros_config import export_all_configs, parse_urdf_content

    from .imitation_generator import generate_il_config
    from .servo_mapping import generate_servo_mapping_yaml

    problems = validate(state)
    if problems and strict:
        raise ValueError("cannot export, state has problems:\n  - "
                         + "\n  - ".join(problems))

    options = dict(export_options or {})
    skrobot_keys = ("include_urdf", "include_moveit", "include_gazebo")
    unknown = set(options) - set(skrobot_keys) - {
        "include_servo_mapping", "include_imitation_learning"}
    if unknown:
        # an option that is ignored would still write the files it was meant
        # to leave out (the camelCase spellings, e.g. includeMoveIt, are gone)
        raise ValueError(f"unknown export_options: {sorted(unknown)}")

    if materials:
        # skrobot's ZIP has no glb visuals for a PBR finish to go on
        print("note: materials: not written to this ZIP (the glb visuals "
              "of `build --ros-pkg` carry them)")
    name = state.robot_name
    given = {"urdf_text": urdf_text, "mass_only": mass_only,
             "loop_closures": loop_closures,
             "gazebo_sensors": gazebo_sensors, "colors": colors}
    inputs = (given if any(v is not None for v in given.values())
              else None)
    urdf, meshes, carried = _portable_urdf(state, inputs)
    parsed = parse_urdf_content(urdf)
    extra = {}
    if options.get("include_servo_mapping", True):
        extra[f"{name}/config/servo_mapping.yaml"] = \
            generate_servo_mapping_yaml(_servo_mappings(state, parsed["joints"]))
    if options.get("include_imitation_learning", True):
        extra[f"{name}/config/il_config.yaml"] = \
            generate_il_config({}, {}, parsed["joints"])
    data = export_all_configs(
        urdf_content=urdf, joints=parsed["joints"],
        planning_groups=[], controllers=[], disabled_collision_pairs=[],
        gazebo_physics={}, gazebo_plugins=[], robot_name=name,
        export_options={k: v for k, v in options.items()
                        if k in skrobot_keys} or None,
        extra_files=extra)
    replaced, added = _carried_files(name, urdf, parsed["joints"], carried,
                                     options)
    if options.get("include_urdf", True):
        # the URDF refers to ../meshes/<file> next to it: ship those files
        added += [(f"{name}/{rel}", blob) for rel, blob in meshes]
    data = _rezip(data, replaced, added)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    replace_bytes(out_path, data)
    return out_path


def _carried_files(name, urdf, joints, carried, options):
    """``(replaced, added)`` for the ZIP of :func:`export_ros_package`:
    ``{arc: text}`` of skrobot's files to write over and ``[(arc, text)]``
    to add, so the ZIP carries the loop closures and Gazebo sensors of
    ``carried`` (:func:`_portable_urdf`), each where the ROS 2 package of
    ``build`` has it.  What it cannot carry is named in a printed line."""
    from sw2robot.exporter.ros_export import _loop_closures_yaml
    from sw2robot.exporter.ros_sensors import _gz_sensor_elements

    replaced, added = {}, []
    if not carried:
        return replaced, added
    closures = carried["loop_closures"]
    if closures and closures.get("closures"):
        added.append((f"{name}/config/loop_closures.yaml",
                      _loop_closures_yaml(closures)))
        print("note: loop_closures: config/loop_closures.yaml holds the "
              "closed loops; this ZIP has no package.xml, so the relay "
              "node (loop_closure_relay.py) is not in it -- `python -m "
              "sw2robot.exporter.build PKG --ros-pkg --ros2` writes a "
              "package that runs it")
    sensors, placements = carried["gz_sensors"]
    if sensors and not options.get("include_gazebo", True):
        print(f"note: gazebo_sensors: {', '.join(s.name for s in sensors)} "
              "not written: include_gazebo is off")
    elif sensors:
        from skrobot.urdf.ros_config.gazebo_generator import (
            generate_ros2_control_xacro,
        )

        # export_all_configs writes this file with these arguments; the
        # sensors go beside its <gazebo> block, as in the ROS 2 package
        root = ET.fromstring(generate_ros2_control_xacro(
            joints, package_name=name))
        root.extend(_gz_sensor_elements(urdf, sensors, placements,
                                        prefix=""))
        root.set("xmlns:xacro", "http://www.ros.org/wiki/xacro")
        ET.indent(root, space="  ")
        replaced[f"{name}/urdf/ros2_control.xacro"] = (
            '<?xml version="1.0"?>\n'
            + ET.tostring(root, encoding="unicode") + "\n")
        print(f"note: gazebo_sensors: {', '.join(s.name for s in sensors)} "
              "in urdf/ros2_control.xacro; this ZIP has no ros_gz_bridge "
              "config, so their topics are not bridged to ROS")
    return replaced, added


def _rezip(data, replaced, added):
    """The ZIP ``data`` with the entries named in ``replaced`` (``{arc:
    content}``) written over in place and ``added`` (``[(arc, content)]``)
    appended."""
    if not replaced and not added:
        return data
    if not replaced:
        buf = io.BytesIO(data)
        with zipfile.ZipFile(buf, "a", zipfile.ZIP_DEFLATED) as zf:
            for arc, blob in added:
                zf.writestr(arc, blob)
        return buf.getvalue()
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as src, \
            zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for info in src.infolist():
            zf.writestr(info, replaced.get(info.filename)
                        or src.read(info.filename))
        for arc, blob in added:
            zf.writestr(arc, blob)
    return out.getvalue()
