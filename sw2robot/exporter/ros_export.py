"""Turn a built package into a portable ROS *description* package.

The in-house URDF (``urdf/<name>.urdf``) references meshes by a path relative to
the URDF (``../meshes/<link>.3dxml`` / ``.glb``).  That loads in our viewer and in
skrobot, but it is NOT a portable ROS package: RViz/Gazebo cannot read 3DXML/GLB,
and ROS tooling expects ``package://<pkg>/...`` URLs.

This module produces a SEPARATE file set -- it never touches the working package --
named ``<robot_name>_description`` with:

* ``<visual>`` meshes as COLLADA ``.dae`` (metres, colours preserved -- unlike STL),
* ``<collision>`` meshes as plain ``.stl`` (lighter, no colour -- the usual ROS
  collision convention),
* ``package://<robot_name>_description/meshes/<link>.{dae,stl}`` references, and
* a ``package.xml`` / ``CMakeLists.txt`` whose package name is that same
  ``<robot_name>_description``.

``build_ros_description`` returns ``[(arcname, bytes), ...]`` so the web server can
zip it in memory and the CLI can write it to disk.
"""

from __future__ import annotations

import copy
import dataclasses
import functools  # noqa: F401
import hashlib  # noqa: F401
import io
import json
import os
import re
import tempfile
import threading  # noqa: F401
import xml.etree.ElementTree as ET

import numpy as np
from skrobot.utils.convex_decomposition import (
    COACD_PRESETS,
    is_coacd_available,
)

from sw2robot._cached_file import make_once, replace_bytes  # noqa: F401
from sw2robot._text_io import open_lf

from . import pbr as _pbr
from ._coacd import convex_decomposition  # noqa: F401
from .collision import is_configured_collision
from .geometry import (
    fmt_urdf_num,
    fmt_urdf_vec,  # noqa: F401
    set_urdf_origin,
    urdf_link_world_poses,
    urdf_origin_matrix,
)
from .joint_types import is_multi_dof, is_single_dof
from .linkref import link_key, urdf_index
from .package_file import PackageFileError
from .ros_collision import (  # noqa: F401
    _COACD_CACHE_VERSION,
    _COLLISION_PALETTE,
    _PRIMITIVE_MODES,
    COLLISION_MODES,
    PREVIEW_COLLISION_MODES,
    _coacd_part_stls,
    _collision_part_stls,
    _collision_preview_meshes,
    _CollisionExpander,
    _CollisionSettings,
    _fit_collision_primitive,
    _hull_part_stls,
    _parallel_cancellable,
    _pool_workers,
    _primitive_geometry_el,
    _warm_coacd,
    _warm_collision_sources,
    _warm_primitive,
    _WarmCounter,
    collision_preview_glbs,
    skrobot_primitive_available,
)
from .ros_fold import (  # noqa: F401
    _GZ_POSED_TAGS,
    MJCF_WORLD_LINK,
    NEGLIGIBLE_INERTIA,
    NEGLIGIBLE_MASS,
    _fixed_parents,
    _folded_into,
    _gz_pose_matrix,
    _moving_bodies,
    _weigh_moving_frames,
    fold_fixed_links,
    fold_gz_sensors,
    fold_loop_closures,
    free_base_link,
    move_gazebo_references,
    root_loop_closures,
    urdf_base_link,
    urdf_root_link,
)

# the mesh part; the names this module does not use stay importable from
# here for the scripts that import them from ros_export
from .ros_mesh import (  # noqa: F401
    _CONVERT,
    _CONVERTIBLE,
    _CTX_FMT,
    _DEFAULT_VISUAL_RGBA,
    _MESH_CACHE_VERSION,
    GLB_CTX_FMT,
    GLB_UP_AXES,
    GLB_Z_TO_Y_UP,
    ISAAC_CTX_FMT,
    OBJ_CTX_FMT,
    URL_STYLES,
    MeshScaleError,
    _apply_uniform_color,
    _baked,
    _collada_meshes,
    _convert_link_mesh,
    _dae_sidecar_images,
    _dae_z_up,
    _decode_mesh_metres,
    _drop_baked_material,
    _face_rgba,
    _first_entry,
    _hex_to_rgba,
    _load_mesh_metres,
    _material_hex,
    _mesh_to_dae_bytes,
    _mesh_to_glb_bytes,
    _mesh_to_obj_files,
    _mesh_to_stl_bytes,
    _MeshCache,
    _MeshLayout,
    _MeshNames,
    _obj_material_name,
    _obj_num,
    _output_names,
    _rgba_attr,
    apply_mesh_scale,
    mesh_element_matrix,
    mesh_scale,
    scaled_mesh_metres,
    share_mesh,
    shared_mesh_metres,
    shared_meshes,
    shared_trimesh_load,
)
from .ros_progress import (
    ExportCancelled,
    _check_cancel,
    _report_progress,
)
from .ros_sensors import (  # noqa: F401
    _FRAMED_SENSOR_TYPES,
    _GZ_LUMP,
    _GZ_POSE_SIZE,
    _GZ_SENSOR_KEYS,
    _XACRO_PREFIX,
    GZ_SENSORS_SIDECAR,
    SENSOR_FRAME_ROTATION_TOLERANCE,
    SENSOR_FRAME_SUFFIX,
    _gz_collision_name,
    _gz_placement,
    _gz_sensor_elements,
    _needs_sensor_frame,
    _place_gz_sensor,
    _read_gz_sensors,
    _rotation_angle,
    _sensor_frame_names,
    _shift_gz_placements,
    _xyz_rpy_matrix,
    gz_sensor_placements,
    gz_sensors_from_config,
    move_gz_sensor,
    place_sensor_frames,
)
from .ros_source import (  # noqa: F401
    _iter_sources,
    _own_pkg_names,
    _resolve_mesh,
    _resolve_package_file,
)
from .sectioncfg import color_entries
from .urdf_writer import (
    CMAKELISTS,
    CMAKELISTS_ROS2,
    CMAKELISTS_ROS2_COUPLED,
    CONTROL_LAUNCH_ROS2,
    DISPLAY_LAUNCH_ROS2,
    LOOP_COUPLING_RELAY_PY,
    LOOP_RELAY_LAUNCH,
    PACKAGE_XML,
    PACKAGE_XML_ROS2,
    PACKAGE_XML_ROS2_COUPLED,
    ROS2_CONTROL_URDF_XACRO,
    ROS2_CONTROL_WORLD_LINK,
    ROS2_CONTROL_XACRO,
    RVIZ_CONFIG_ROS2,
    cmake_install_dirs,
    loop_relay_controllers_yaml,
    loop_relay_fields,
    loop_relay_launch,
)

# package-relative paths of the ROS 2 control configs
_CONTROLLERS_YAML = "config/ros2_controllers.yaml"
# the controller that publishes the joint states of what ros2_control has,
# spawned first; skrobot's generate_controllers_yaml declares it by this name
_JOINT_STATE_BROADCASTER = "joint_state_broadcaster"
_GZ_BRIDGE_YAML = "config/ros_gz_bridge.yaml"


def _translation(d):
    """The 4x4 translation by ``d``."""
    M = np.eye(4)
    M[:3, 3] = d
    return M


def _detach_world_root(urdf_text):
    """``urdf_text`` without a ``world_link`` root, and that root's pose.

    The control xacro declares its own :data:`ROS2_CONTROL_WORLD_LINK` and
    hangs the robot macro from it, so a URDF whose root already has that name
    (built with ``world_link``) would expand to two of them joined to each
    other.  Such a root is a bare link with one fixed joint to the base,
    whose origin is the base's assembly pose.

    Parameters
    ----------
    urdf_text : str
        The package's URDF.

    Returns
    -------
    text : str
        ``urdf_text`` itself when its root is not the world link, else the
        URDF without that link and its joint, rooted at the base.
    origin : tuple of str or None
        ``(xyz, rpy)`` of the removed joint's ``<origin>`` as URDF writes
        them, or ``None`` when nothing was removed.

    Raises
    ------
    ValueError
        If the root has the world link's name but is not a bare link with a
        single fixed joint, so it cannot be dropped without losing part of
        the model.
    """
    # keep the comments (sw2robot's per-link material notes) in the macro
    robot = ET.fromstring(urdf_text, parser=ET.XMLParser(
        target=ET.TreeBuilder(insert_comments=True)))
    joints = robot.findall("joint")
    children = {j.find("child").get("link") for j in joints}
    roots = [el for el in robot.findall("link")
             if el.get("name") not in children]
    if len(roots) != 1 or roots[0].get("name") != ROS2_CONTROL_WORLD_LINK:
        return urdf_text, None
    world = roots[0]
    hangs = [j for j in joints
             if j.find("parent").get("link") == ROS2_CONTROL_WORLD_LINK]
    if len(world) or len(hangs) != 1 or hangs[0].get("type") != "fixed":
        raise ValueError(
            f"the URDF root {ROS2_CONTROL_WORLD_LINK!r} is not a bare link "
            f"with one fixed joint, so the ROS 2 control xacro, which "
            f"declares its own {ROS2_CONTROL_WORLD_LINK!r}, cannot take it "
            f"out of the robot macro")
    hang = hangs[0]
    origin = hang.find("origin")
    xyz = "0 0 0" if origin is None else origin.get("xyz", "0 0 0")
    rpy = "0 0 0" if origin is None else origin.get("rpy", "0 0 0")
    robot.remove(world)
    robot.remove(hang)
    return ET.tostring(robot, encoding="unicode"), (xyz, rpy)


def _set_macro_origin_defaults(xacro_root, xyz, rpy):
    """Make the robot macro's ``xyz`` / ``rpy`` default to ``xyz`` / ``rpy``.

    Those parameters are the origin of the joint from ``parent_link`` to the
    macro's root link, so with these defaults an instance that does not
    place the robot puts it where the URDF's world link did, and one that
    passes its own places the base in ``parent_link`` directly.

    Parameters
    ----------
    xacro_root : lxml.etree._Element
        The ``<robot>`` that skrobot's ``transform_urdf_to_macro`` returns.
    xyz, rpy : str
        The origin, as URDF writes it.

    Raises
    ------
    ValueError
        If the macro has no ``xyz`` or ``rpy`` parameter to set.
    """
    macro = xacro_root.find("{http://ros.org/wiki/xacro}macro")
    params = macro.get("params")
    for name, value in (("xyz", xyz), ("rpy", rpy)):
        params, count = re.subn(rf"(?<!\S){name}:='[^']*'",
                                f"{name}:='{value}'", params)
        if count != 1:
            raise ValueError(
                f"robot macro has no {name}:='...' parameter: {params!r}")
    macro.set("params", params)


def _ros2_control_mimic_joints(urdf_text, names, pkg):
    """``<joint>`` elements of ``<ros2_control>`` for the mimic joints
    ``names`` of ``urdf_text``: state interfaces and the ``mimic`` /
    ``multiplier`` / ``offset`` parameters, no command interface.

    gz sim's default physics (dartsim) does not apply a URDF ``<mimic>``:
    gz_ros2_control holds a mimic joint to its leader only when the joint is
    in ``<ros2_control>``.  Jazzy's ros2_control takes multiplier and offset
    from the URDF ``<mimic>`` of any joint listed there (and refuses one with
    a command interface); Humble's gz_ros2_control and mock components read
    the ``mimic`` and ``multiplier`` parameters and ignore any offset, so a
    mimic with an offset is reported in the build log."""
    mimics = {j.get("name"): j.find("mimic")
              for j in ET.fromstring(urdf_text).findall("joint")}
    out = []
    for name in names:
        mimic = mimics[name]
        multiplier = mimic.get("multiplier", "1")
        offset = mimic.get("offset", "0")
        if float(offset) != 0.0:
            print(f"      WARN: {pkg}: mimic joint {name!r} has offset "
                  f"{offset}; ROS 2 Humble's gz_ros2_control and mock "
                  "components ignore a mimic offset, so there it follows "
                  f"{mimic.get('joint')!r} without it (Jazzy applies it)")
        joint = ET.Element("joint", attrib={"name": "${prefix}" + name})
        for key, value in (("mimic", "${prefix}" + mimic.get("joint")),
                           ("multiplier", multiplier), ("offset", offset)):
            ET.SubElement(joint, "param", attrib={"name": key}).text = value
        for interface in ("position", "velocity"):
            ET.SubElement(joint, "state_interface",
                          attrib={"name": interface})
        out.append(joint)
    return out


def _ros2_control_files(urdf_text, root, pkg, urdf_stem, looped=False,
                        dependent=(), spawn_z=0.0,
                        gz_sensors=(), gz_placements=None):
    """``[(arc, bytes)]``: the xacro and ros2_control half of a ROS 2 package.

    ``urdf/<stem>.urdf.xacro`` is the robot as a macro (skrobot's
    modularize-urdf: ``prefix`` on every name, a ``parent_link`` to hang it
    from), ``urdf/<stem>.ros2_control.xacro`` a position interface for each
    joint a controller can drive, and ``urdf/<stem>_control.urdf.xacro`` +
    ``config/ros2_controllers.yaml`` + ``launch/control.launch.py`` run the two
    under controller_manager.  ``launch/gz_sim.launch.py`` +
    ``config/ros_gz_bridge.yaml`` run the same xacro in Gazebo with
    ``plugin:=gz_ros2_control/GazeboSimSystem``, which also switches on the
    gz_ros2_control system plugin in the ros2_control xacro for models with
    movable joints. Fixed models spawn without controllers. The robot is
    spawned ``spawn_z`` metres up (:func:`_gz_spawn_z`) and ``gz_sensors``
    (``[GzSensor]``, placed by ``gz_placements``) are added to it and
    bridged to ROS.  A fixed joint does not move, so it gets no
    interface; a mimic joint follows its leader, so it gets state
    interfaces and the mimic parameters but no command interface
    (:func:`_ros2_control_mimic_joints`).  A joint a loop closure decides
    (``dependent`` of ``loop_closures.yaml``) is set by the relay, not by a
    controller: it gets no interface either, as it gets no MJCF actuator."""
    from lxml import etree
    from skrobot.urdf import transform_urdf_to_macro
    from skrobot.urdf.modularize_urdf import find_root_link
    from skrobot.urdf.ros_config import (
        GZ_HARDWARE_PLUGIN,
        generate_controllers_yaml,
        generate_gz_sim_launch,
        generate_ros_gz_bridge_yaml,
        gz_ros2_control_xacro_conditional,
        gz_sensor_bridge_topics,
        parse_urdf_content,
    )
    from skrobot.urdf.ros_config.gazebo_generator import build_ros2_control_elements

    # the macro name becomes an XML tag (<xacro:NAME>), which cannot start
    # with a digit the way a URDF file stem may
    macro = re.sub(r"\W", "_", urdf_stem)
    if not re.match(r"[A-Za-z_]", macro):
        macro = "_" + macro
    # a `world_link` root would become a second ${prefix}world under the
    # wrapper's world: the macro starts at the base instead, and its xyz/rpy
    # default to the world-to-base origin so the robot keeps its pose
    urdf_text, root_origin = _detach_world_root(urdf_text)
    fd, tmp = tempfile.mkstemp(suffix=".urdf")
    try:
        with open_lf(fd) as f:
            f.write(urdf_text)
        xacro_root, _name = transform_urdf_to_macro(
            tmp, find_root_link(tmp), no_prefix=False, macro_name=macro)
    finally:
        os.remove(tmp)
    if root_origin is not None:
        _set_macro_origin_defaults(xacro_root, *root_origin)
    robot_xacro = etree.tostring(xacro_root, pretty_print=True,
                                 xml_declaration=True, encoding="utf-8")

    moving = [j for j in parse_urdf_content(urdf_text)["joints"]
              if is_single_dof(j["type"])]
    dependent = set(dependent)
    driven = [j for j in moving
              if not j["is_mimic"] and j["name"] not in dependent]
    joints = [j["name"] for j in driven]
    has_movable_joints = any(j.get("type") != "fixed" for j in root.findall("joint"))
    # every name is ${prefix}-ed and the plugin is a xacro parameter, so the
    # macro can be instantiated twice and pointed at real hardware
    ros2_control, gazebo = build_ros2_control_elements(
        ["${prefix}" + n for n in joints], package_name=pkg,
        controllers_file=os.path.basename(_CONTROLLERS_YAML),
        name="${prefix}" + macro, hardware_plugin="${plugin}",
        joint_limits={"${prefix}" + j["name"]: (j["lower_limit"],
                                                j["upper_limit"])
                      for j in driven if j["type"] != "continuous"
                      and j["lower_limit"] < j["upper_limit"]})
    ros2_control.extend(_ros2_control_mimic_joints(
        urdf_text, [j["name"] for j in moving if j["is_mimic"]], pkg))
    ET.indent(ros2_control, space="  ", level=2)
    gazebo = gz_ros2_control_xacro_conditional(gazebo)
    if not has_movable_joints:
        # Keep the existing mock and real hardware entry points. Gazebo needs
        # no controller manager for a fixed model, but may still have sensors.
        hardware_only = ET.Element("xacro:unless", value=gazebo.attrib["value"])
        hardware_only.append(ros2_control)
        ros2_control = hardware_only
        del gazebo[:]
    # sensors only exist in Gazebo, so they sit in the same conditional
    gazebo.extend(_gz_sensor_elements(urdf_text, gz_sensors, gz_placements)
                  if gz_sensors else [])
    ET.indent(gazebo, space="  ", level=2)
    # the one list of controllers: declared in the config, spawned in this
    # order by control.launch.py and gz_sim.launch.py; with a loop the
    # broadcaster feeds the relay (loop_relay_controllers_yaml)
    controllers = generate_controllers_yaml(
        [{"name": "joint_trajectory_controller", "joints": joints}]
        if joints else [])
    if looped:
        controllers += loop_relay_controllers_yaml(_JOINT_STATE_BROADCASTER)
    spawn = [_JOINT_STATE_BROADCASTER] + (
        ["joint_trajectory_controller"] if joints else [])
    unsupported = [f"{j.get('name')} ({j.get('type')})"
                   for j in root.findall("joint")
                   if is_multi_dof(j.get("type"))]
    if unsupported:
        # URDF-to-SDF conversion can silently weld these joints.
        message = "Gazebo URDF spawning cannot preserve these joints: " + ", ".join(unsupported)
        gz_launch = f"def generate_launch_description():\n    raise RuntimeError({message!r})\n"
    else:
        gz_launch = generate_gz_sim_launch(
            package_name=pkg, robot_name=urdf_stem,
            description_file=f"urdf/{urdf_stem}_control.urdf.xacro",
            xacro_args={"plugin": GZ_HARDWARE_PLUGIN},
            spawn_pose=(0.0, 0.0, spawn_z, 0.0, 0.0, 0.0),
            controllers=spawn if has_movable_joints else [],
            bridge_config=_GZ_BRIDGE_YAML,
            rviz_config=f"rviz/{urdf_stem}.rviz",
            after_controllers_launch=LOOP_RELAY_LAUNCH if looped else None)
    files = [
        (f"{pkg}/urdf/{urdf_stem}.urdf.xacro", robot_xacro),
        (f"{pkg}/urdf/{urdf_stem}.ros2_control.xacro",
         ROS2_CONTROL_XACRO.format(
             macro=macro,
             ros2_control=ET.tostring(ros2_control, encoding="unicode"),
             gazebo=ET.tostring(gazebo, encoding="unicode"))
         .encode("utf-8")),
        (f"{pkg}/urdf/{urdf_stem}_control.urdf.xacro",
         ROS2_CONTROL_URDF_XACRO.format(name=pkg, robot=urdf_stem, macro=macro,
                                        world=ROS2_CONTROL_WORLD_LINK)
         .encode("utf-8")),
        (f"{pkg}/{_CONTROLLERS_YAML}", controllers.encode("utf-8")),
        (f"{pkg}/launch/control.launch.py",
         CONTROL_LAUNCH_ROS2.format(
             name=pkg, robot=urdf_stem, controllers=json.dumps(spawn),
             **loop_relay_fields(looped, pkg, urdf_stem,
                                 broadcaster=_JOINT_STATE_BROADCASTER))
         .encode("utf-8")),
        (f"{pkg}/launch/gz_sim.launch.py", gz_launch.encode("utf-8")),
        (f"{pkg}/{_GZ_BRIDGE_YAML}",
         generate_ros_gz_bridge_yaml(gz_sensor_bridge_topics(gz_sensors))
         .encode("utf-8")),
    ]
    if looped:
        # what gz_sim.launch.py includes once the controllers are active
        files.append((f"{pkg}/{LOOP_RELAY_LAUNCH}",
                      loop_relay_launch(pkg, urdf_stem,
                                        _JOINT_STATE_BROADCASTER)
                      .encode("utf-8")))
    # xacro opens entry points and includes with the locale's default encoding.
    # Character references preserve Unicode in XML attributes and text while
    # keeping diagnostic comments readable as ASCII.
    return [
        (name, data.decode("utf-8").encode("ascii", "xmlcharrefreplace")
         if name.endswith(".xacro") else data)
        for name, data in files
    ]


def _gz_spawn_z(files, urdf_arc, pkg):
    """Height to spawn the package's world-fixed robot at in Gazebo, metres.

    A robot spawned through the empty world's ground plane explodes on the
    first contact, and one fixed to ``world`` can also swing a link into
    it, so this is skrobot's ``gz_spawn_height(any_pose=True)``: clear of
    the ground for every joint value.  The package exists only as ``files``
    (``[(arc, bytes)]``) here, so the URDF at ``urdf_arc`` is measured as
    text and its collision meshes are read from ``files``; geometry from
    other packages is not measured."""
    import trimesh
    from skrobot.urdf.ros_config import gz_spawn_height

    by_arc = dict(files)
    prefix = f"package://{pkg}/"
    # links that share a collision file name it once each: parse it once
    parsed = {}

    def vertices(filename):
        if not filename.startswith(prefix):
            return None
        data = by_arc.get(f"{pkg}/{filename[len(prefix):]}")
        if data is None:
            return None
        file_type = os.path.splitext(filename)[1][1:].lower()
        if (data, file_type) in parsed:
            return parsed[data, file_type]
        mesh = trimesh.load(io.BytesIO(data), force="mesh",
                            file_type=file_type)
        # gz_spawn_height wants metres before <mesh scale>
        if mesh.units:
            mesh = mesh.convert_units("meter")
        parsed[data, file_type] = mesh.vertices
        return mesh.vertices

    return gz_spawn_height(by_arc[urdf_arc].decode("utf-8"), any_pose=True,
                           mesh_loader=vertices)


def _with_exec_depends(package_xml, depends):
    """``package_xml`` with an ``<exec_depend>`` for each of ``depends`` it
    does not list yet, just before ``<export>``."""
    missing = [d for d in depends
               if f"<exec_depend>{d}</exec_depend>" not in package_xml]
    lines = "".join(f"  <exec_depend>{d}</exec_depend>\n" for d in missing)
    return package_xml.replace("  <export>\n", lines + "  <export>\n", 1)


def _loop_closures_yaml(closures):
    """Serialise the loop-closure config (closures + driven/solved joint split)
    to the IK relay's config YAML."""
    import yaml
    head = ("# Closed-loop closures for loop_closure_relay (runtime IK).\n"
            "# independent = driven joints (sliders); dependent = solved by IK\n"
            "# so each closure's cut joint (of its type: revolute or\n"
            "# prismatic) closes again.\n")
    return head + yaml.safe_dump(closures, sort_keys=False,
                                 default_flow_style=None)


def _tf_marker_scale(root, pkg_dir, own_pkgs, cache):
    """TF axis ("Marker Scale") sized to the model: the median visual-mesh
    diagonal (a typical part's size), floored at 0.02 m and capped at 1.0, so
    RViz triads match the parts instead of dwarfing a small robot."""
    sizes = []
    for link in root.findall("link"):
        vis = link.find("visual")
        me = vis.find(".//mesh") if vis is not None else None
        if me is None:
            continue
        _b, src, _e = _resolve_mesh(pkg_dir, me.get("filename"),
                                    own_pkgs=own_pkgs)
        if src is None:
            continue
        res = cache.measure(src, mesh_scale(me))
        if res is not None and res[0] > 0.0:
            sizes.append(res[0])
    if not sizes:
        return 1.0
    sizes.sort()
    return round(min(1.0, max(0.02, sizes[len(sizes) // 2])), 4)


def _rviz_view(root, pkg_dir, own_pkgs, cache):
    """RViz grid cell + orbit camera that frame the whole model at zero pose.

    Each visual mesh counts as a ball (its centroid, half its bounding-box
    diagonal) placed by the zero-pose link frames; the camera looks at the
    centre of their union box from 1.8x its diagonal, and the grid cell is the
    power of ten below that diagonal.  Returns the template's format fields
    (RViz's own 1 m cell / 10 m view at the origin when nothing measures)."""
    import numpy as np
    poses = urdf_link_world_poses(root)
    lo = hi = None
    for link in root.findall("link"):
        for vis in link.findall("visual"):
            me = vis.find(".//mesh")
            if me is None:
                continue
            _b, src, _e = _resolve_mesh(pkg_dir, me.get("filename"),
                                        own_pkgs=own_pkgs)
            res = cache.measure(src, mesh_scale(me)) \
                if src is not None else None
            if res is None or res[0] <= 0.0:
                continue
            size, centroid = res
            M = poses.get(link.get("name"), np.eye(4)) \
                @ urdf_origin_matrix(vis.find("origin"))
            c = (M @ np.append(centroid, 1.0))[:3]
            lo = c - size / 2 if lo is None else np.minimum(lo, c - size / 2)
            hi = c + size / 2 if hi is None else np.maximum(hi, c + size / 2)
    if lo is None:
        return {"cell_size": 1, "distance": 10, "fx": 0, "fy": 0, "fz": 0}
    diag = float(np.linalg.norm(hi - lo))
    focal = (lo + hi) / 2
    return {"cell_size": fmt_urdf_num(10.0 ** np.floor(np.log10(diag))),
            "distance": fmt_urdf_num(round(1.8 * diag, 4)),
            "fx": fmt_urdf_num(round(float(focal[0]), 4)),
            "fy": fmt_urdf_num(round(float(focal[1]), 4)),
            "fz": fmt_urdf_num(round(float(focal[2]), 4))}


def _is_scaled(mesh):
    return mesh_scale(mesh) is not None


def _part_frame_blocks(root, resolve):
    """Find repeated part sources, counting visual and collision uses separately."""
    keep = set()
    for context in ("visual", "collision"):
        uses = {}
        for block in root.findall(f"link/{context}"):
            meshes = list(block.iter("mesh"))
            if len(meshes) != 1:
                continue
            _, src, _ = resolve(meshes[0].get("filename"))
            if src is not None:
                uses.setdefault(os.path.normcase(os.path.abspath(src)), []).append(block)
        for blocks in uses.values():
            if len(blocks) > 1:
                keep.update(blocks)
    return keep


def _bake_origins(root, pkg_dir, own_pkgs, cache, shifts=None, part_frames=()):
    """Normalise link origins for the portable package (MuJoCo-friendly):

    * bake every ``<visual>``/``<collision>`` ``<origin>`` into its mesh and set
      the origin to exactly ``0 0 0`` (skrobot ``--force-zero-origin``), which
      also clears the floating-point noise tools dislike, and
    * RE-CENTRE each FIXED link's frame on its visual geometry, so a sub-assembly
      whose CAD origin sits far from its parts (the frame floating ~1 m away)
      gets its frame moved onto the mesh -- the parent joint, child joints and
      inertial origin absorb the shift, so every world pose is unchanged.

    Repeated part blocks listed in part_frames keep their local mesh vertices
    and URDF placement.

    Returns ``(bake, tf_scale)`` where ``bake`` is ``{id(mesh_el): 4x4}`` so the
    mesh converter bakes the matching transform into each mesh's vertices, and
    ``tf_scale`` is a TF axis ("Marker Scale") sized to the model (the median
    visual-mesh diagonal, capped at 1.0) so RViz triads do not dwarf small parts.
    ``shifts``, when a dict, receives ``{link name: d}`` for every re-centred
    link (its new frame is the old one translated by ``d``, in that frame).
    Best effort: a link whose mesh cannot be loaded keeps its (zeroed) origin and
    is not re-centred."""
    import numpy as np
    bake = {}
    sizes = []
    child_joint, child_lists = {}, {}
    for j in root.findall("joint"):
        c, p = j.find("child").get("link"), j.find("parent").get("link")
        child_joint[c] = j
        child_lists.setdefault(p, []).append(j)

    for link in root.findall("link"):
        name = link.get("name")
        pj = child_joint.get(name)
        fixed = (pj is not None and pj.get("type") == "fixed"
                 and not any(block in part_frames for block in link))
        vis = link.find("visual")
        v_mat = urdf_origin_matrix(vis.find("origin")) if vis is not None \
            else np.eye(4)
        d = np.zeros(3)
        if vis is not None:
            me = vis.find(".//mesh")
            if me is not None:
                _b, src, _e = _resolve_mesh(pkg_dir, me.get("filename"),
                                            own_pkgs=own_pkgs)
                if src is not None:
                    # size + centroid of the scaled mesh, once (disk-cached)
                    res = cache.measure(src, mesh_scale(me))
                    if res is not None:
                        size, centroid = res
                        sizes.append(size)
                        if fixed:              # centroid in link frame
                            d = (v_mat @ np.append(centroid, 1.0))[:3]
        moved = float(np.linalg.norm(d)) > 1e-9
        t_neg = np.eye(4)
        t_neg[:3, 3] = -d
        if moved:
            if shifts is not None:
                shifts[name] = d
            # F' = F . T(+d): parent joint . T(+d); child joints, inertial . T(-d)
            t_pos = np.eye(4)
            t_pos[:3, 3] = d
            set_urdf_origin(pj, urdf_origin_matrix(pj.find("origin")) @ t_pos)
            for cj in child_lists.get(name, []):
                set_urdf_origin(cj, t_neg @ urdf_origin_matrix(cj.find("origin")))
            inel = link.find("inertial")
            if inel is not None:
                set_urdf_origin(inel, t_neg @ urdf_origin_matrix(inel.find("origin")))
        for ctx in ("visual", "collision"):
            for block in link.findall(ctx):
                if block in part_frames:
                    continue
                vb = urdf_origin_matrix(block.find("origin"))
                mb = t_neg @ vb                # bake into the mesh
                if next(block.iter("mesh"), None) is None:
                    # a primitive has no vertices to bake: its <origin> IS
                    # its pose, so it only follows the re-centred frame
                    set_urdf_origin(block, mb)
                    continue
                # only bake when it actually moves vertices; an identity (or pure
                # FP-noise) origin just gets zeroed -- no lossy mesh round-trip,
                # so a verbatim .dae copy (+ its sidecar textures) is preserved
                if not np.allclose(mb, np.eye(4), atol=1e-7):
                    for mesh_el in block.iter("mesh"):
                        bake[id(mesh_el)] = mb
                o = block.find("origin")
                if o is None:
                    o = ET.SubElement(block, "origin")
                o.set("xyz", "0 0 0")
                o.set("rpy", "0 0 0")
    sizes = [s for s in sizes if s > 0.0]
    tf_scale = 1.0
    if sizes:
        sizes.sort()
        tf_scale = round(min(1.0, max(0.02, sizes[len(sizes) // 2])), 4)
    return bake, tf_scale


def _read_mass_only(pkg_dir):
    """The mass-only link names build() persisted beside the package (final URDF
    link names), or an empty set when there are none / no sidecar.

    Raises
    ------
    PackageFileError
        The sidecar exists but cannot be read or is not a list of names (it
        would otherwise ship those links with their meshes, unnoticed).
    """
    import yaml
    side = os.path.join(pkg_dir, "mass_only.yaml")
    try:
        with open(side, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except FileNotFoundError:
        return set()
    except (OSError, yaml.YAMLError) as e:
        raise PackageFileError(side, e) from e
    if data is None:
        return set()
    if not isinstance(data, list):
        raise PackageFileError(side, f"it holds a {type(data).__name__}, "
                                     "not a list of link names")
    return {str(x) for x in data}


def _read_loop_closures(pkg_dir):
    """The loop-closure data build() persisted beside the package, or None
    when there is no sidecar or it holds no closures.

    Raises
    ------
    PackageFileError
        The sidecar exists but cannot be read or is not a mapping (the ZIP
        would otherwise ship without its closures, unnoticed).
    """
    import yaml
    side = os.path.join(pkg_dir, "loop_closures.yaml")
    try:
        with open(side, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except FileNotFoundError:
        return None
    except (OSError, yaml.YAMLError) as e:
        raise PackageFileError(side, e) from e
    if data is None:
        return None
    if not isinstance(data, dict):
        raise PackageFileError(side, f"it holds a {type(data).__name__}, "
                                     "not a mapping")
    return data if data.get("closures") else None


def _ship_textures(root, pkg_dir, own_pkgs, layout, files, errors):
    """Copy every ``<material>``'s ``<texture filename>`` of the opened
    package's own into the exported package and point the URDF at the copy,
    in place, as :func:`_dress_mesh_block` does for a mesh.

    A texture keeps its path within the package (``textures/red.png`` stays
    ``textures/red.png``); one already shipped (a mesh, a ``.dae`` sidecar)
    is not written twice.  A texture of another package or a URL is left as
    it is.  A missing file goes to ``errors``."""
    shipped = dict(files)
    for texture in root.iter("texture"):
        ref = texture.get("filename")
        rel, src = _resolve_package_file(pkg_dir, ref, own_pkgs=own_pkgs)
        if rel is None:
            continue
        try:
            with open(src, "rb") as f:
                data = f.read()
        except OSError as e:
            errors.append(f"texture {ref!r}: cannot read {src} ({e!r})")
            continue
        arc = f"{layout.pkg}/{rel}"
        if arc not in shipped:
            files.append((arc, data))
            shipped[arc] = data
        elif shipped[arc] != data:
            errors.append(f"texture {ref!r}: {arc} is already another file "
                          "of the package")
            continue
        texture.set("filename", layout.package_url(rel))


def ros_pkg_name(robot_name, pkg_name=None):
    """The ROS package name to emit: an explicit ``pkg_name`` (validated) or the
    default ``<robot_name>_description``.  catkin/ament require a name starting
    with a lowercase letter and containing only lowercase, digits and
    underscores.

    The default is SANITIZED to that form (a SolidWorks assembly like 'Assem1'
    -> 'assem1_description'), since the assembly name often has capitals; an
    EXPLICIT name is validated strictly and rejected if malformed, so a typo
    surfaces instead of silently changing."""
    if not pkg_name:
        base = re.sub(r"[^a-z0-9_]", "_", robot_name.lower()).strip("_")
        if not base or not base[0].isalpha():
            base = "robot_" + base if base else "robot"
        return f"{base}_description"
    pkg = pkg_name.strip()
    if not re.fullmatch(r"[a-z][a-z0-9_]*", pkg):
        raise ValueError(
            f"invalid ROS package name {pkg_name!r}: must start with a "
            "lowercase letter and contain only lowercase letters, digits and "
            "underscores (e.g. 'bambu_a1_description')")
    return pkg


def ros_urdf_stem(pkg, urdf_name=None):
    """The URDF file stem to emit inside the package: an explicit ``urdf_name``
    (validated) or, when blank, the package name itself -- so the package ships
    ``<pkg>/urdf/<pkg>.urdf`` by default instead of leaking the SolidWorks
    assembly name."""
    if not urdf_name:
        return pkg
    stem = urdf_name.strip()
    if stem.lower().endswith(".urdf"):
        stem = stem[:-5]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", stem):
        raise ValueError(
            f"invalid URDF name {urdf_name!r}: use letters, digits, '_', '-' "
            "or '.' and start with a letter or digit (e.g. 'bambu_a1')")
    return stem


def ros_robot_tag(urdf_stem, robot_tag=None):
    """The name the exported URDF's ``<robot name="...">`` carries: an explicit
    ``robot_tag`` (validated) or, when blank, the URDF stem.

    The on-disk URDF keeps whatever the CAD import produced (a SolidWorks
    assembly like ``Assem1``), so an export that renames the package and the
    URDF file used to leave that stale name inside the ``<robot>`` tag.  Tying
    the default to the stem keeps the three names consistent, and the explicit
    form covers the ROS convention of a ``fetch`` robot in
    ``fetch_description/urdf/fetch.urdf``."""
    if not robot_tag or not robot_tag.strip():
        return urdf_stem
    tag = robot_tag.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", tag):
        raise ValueError(
            f"invalid robot name {robot_tag!r}: use letters, digits, '_', '-' "
            "or '.' and start with a letter or digit (e.g. 'bambu_a1')")
    return tag


def ros_mesh_dir(mesh_dir=None):
    """The package-relative directory the exported meshes go in (and that the
    URDF's ``package://<pkg>/...`` refs point at): an explicit ``mesh_dir`` or the
    default ``meshes``.

    The relative path from the package root to the meshes differs between robots
    (``meshes``, ``urdf/mesh``, ...), so it is settable.  A leading/trailing slash
    is trimmed and back-slashes are accepted as separators; the path must stay
    inside the package -- no absolute path and no ``..`` segment -- and each
    segment may use only letters, digits, ``_``, ``-`` and ``.``."""
    if not mesh_dir or not mesh_dir.strip():
        return "meshes"
    raw = mesh_dir.strip().replace("\\", "/").strip("/")
    parts = raw.split("/") if raw else []
    if not parts or any(
            p in ("", ".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", p)
            for p in parts):
        raise ValueError(
            f"invalid mesh directory {mesh_dir!r}: use a package-relative path "
            "of letters, digits, '_', '-', '.' separated by '/' (e.g. 'meshes' "
            "or 'urdf/mesh')")
    return "/".join(parts)


def _check_output_options(ros_version, url_style, glb_up):
    """Raise ValueError for a ``ros_version``, ``url_style`` or ``glb_up``
    that :func:`build_ros_description` does not know."""
    if ros_version not in (1, 2):
        raise ValueError(f"unsupported ros_version: {ros_version}")
    if url_style not in URL_STYLES:
        raise ValueError(f"unsupported url_style: {url_style!r} "
                         f"(use one of {URL_STYLES})")
    if glb_up not in GLB_UP_AXES:
        raise ValueError(f"unsupported glb_up: {glb_up!r} "
                         f"(use one of {GLB_UP_AXES})")


def _check_collision_options(collision, coacd_quality):
    """Raise ValueError for an unknown ``collision`` mode or CoACD preset, or
    when the mode needs an optional dependency that is missing."""
    if collision not in COLLISION_MODES:
        raise ValueError(f"unsupported collision mode: {collision!r} "
                         f"(use one of {COLLISION_MODES})")
    if collision == "coacd":
        if coacd_quality not in COACD_PRESETS:
            raise ValueError(
                f"unsupported coacd_quality: {coacd_quality!r} "
                f"(use one of {sorted(COACD_PRESETS)})")
        if not is_coacd_available():
            raise ValueError(
                "CoACD collision decomposition needs the optional 'coacd' "
                "package -- install it with: pip install coacd")
    if collision in _PRIMITIVE_MODES and not skrobot_primitive_available():
        raise ValueError(
            "primitive collision fitting needs scikit-robot with the per-mesh "
            "primitive API -- install/upgrade it with: pip install -U "
            "scikit-robot")


@dataclasses.dataclass(frozen=True)
class _MeshSettings:
    """The options that decide each mesh's conversion: the per-context
    formats, the collision mode, combining and sharing, the glb up axis,
    the resolved ``colors`` / ``materials`` overrides and the named
    ``<material>`` definitions an inline material may refer to."""
    ctx_fmt: tuple
    collision: str
    combine_link_meshes: bool
    share_part_meshes: bool
    glb_up: str
    colors: dict | None
    materials: dict | None
    named_materials: dict
    # every name a visual's colour may refer to: named_materials over the
    # robot-level definitions, for every format
    colour_materials: dict


def _read_urdf(pkg_dir, robot_name, urdf_text):
    """Parse ``urdf_text``, else the on-disk ``urdf/<robot_name>.urdf``,
    keeping its XML comments; return the ``<robot>`` element.

    The default parser drops comments, which both loses the per-link
    ``<!-- sw2robot ... -->`` provenance and leaves a blank, whitespace-only
    line where each comment was (its surrounding indentation merges into the
    link's text).  Comment nodes have a non-string tag, so findall()/iter()
    traversals ignore them."""
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    if urdf_text is not None:
        return ET.fromstring(urdf_text, parser=parser)
    urdf_path = os.path.join(pkg_dir, "urdf", robot_name + ".urdf")
    return ET.parse(urdf_path, parser=parser).getroot()


def _robot_materials(root):
    """The robot-level ``<material>`` definitions of ``root`` by name: what a
    name-only ``<material name=.../>`` of a visual refers to (URDF)."""
    return {mat.get("name"): mat for mat in root.findall("material")}


def _define_inline_materials(root, ctx_fmt, combine_link_meshes):
    """The named ``<material>`` definitions a visual's material may refer to,
    for OBJ visuals and combined link meshes (both bake the colour and drop
    the visual's material).

    Returns ``(named_materials, material_copies)``: ``{name: element}``, and
    the definitions copied from an inline material to ``root`` (which this
    appends them to) because some other visual refers to it by name only.
    Neither is needed otherwise: ``({}, [])``; the colour of a dae / glb
    visual is resolved against :func:`_robot_materials` alone."""
    named_materials = {}
    material_copies = []
    if combine_link_meshes or ("visual", "obj") in ctx_fmt:
        named_materials = _robot_materials(root)
        inline = root.findall("link/visual/material")
        references = {mat.get("name") for mat in inline if not len(mat)}
        for mat in inline:
            name = mat.get("name")
            if name and name in references and name not in named_materials and len(mat):
                # A primitive can still reference the definition after the OBJ visual
                # bakes its colour and drops its inline material.
                definition = copy.deepcopy(mat)
                named_materials[name] = definition
                material_copies.append(definition)
                root.append(definition)
    return named_materials, material_copies


def _fold_links(root, merge_fixed, mass_only):
    """Fold links into their fixed parents, in place: every fixed-joint child
    with geometry and the mass-only links when ``merge_fixed``, else only
    the mass-only links."""
    if merge_fixed:
        # lump ALL fixed-joint children with geometry into their parents
        # (and the mass-only ones too) BEFORE the mesh conversion /
        # collision loop runs; each folded part's blocks keep its name and
        # finish for the loop below
        _pbr.fold_keeping_parts(root, force_merge=mass_only)
    elif mass_only:
        # fold ONLY the mass-only links, leaving the rest of the fixed
        # tree intact
        fold_fixed_links(root, only=mass_only)


def _fold_tree(root, merge_fixed, mass_only, free_root, keep_closures,
               loop_closures, gazebo_sensors, gz_sensors, gz_placements):
    """Fold the links (:func:`_fold_links`) and give a moving link without
    an ``<inertial>`` a negligible one, both in ``root`` in place, printing
    a note naming those; move the sensors and (``keep_closures``: a ROS 2
    package, or a caller that asked for the closures) the loop-closure ends
    on a folded link onto the link it becomes part of.

    Returns ``(loop_closures, gazebo_sensors, gz_sensors, gz_placements)``
    as they are after the fold."""
    if loop_closures and keep_closures:
        # the relay reads each closure from the root, which neither the fold
        # nor the re-centring below moves
        loop_closures = root_loop_closures(loop_closures, root)
    links_before = {el.get("name") for el in root.findall("link")}
    fixed_before = _fixed_parents(root)
    if gz_sensors:
        # a sensor on a folded link moves onto the link it becomes part of
        gazebo_sensors = fold_gz_sensors(
            root, gazebo_sensors, lambda: _fold_links(root, merge_fixed, mass_only))
        gz_sensors = gz_sensors_from_config(gazebo_sensors)
        gz_placements = gz_sensor_placements(gazebo_sensors)
    else:
        _fold_links(root, merge_fixed, mass_only)
    weighed = _weigh_moving_frames(root, free_root)
    if weighed:
        print(f"note: {len(weighed)} link(s) with no <inertial> on a moving "
              f"joint given a negligible one ({NEGLIGIBLE_MASS:g} kg): "
              f"{', '.join(weighed)}")
    if loop_closures and keep_closures:
        # a closure end on a folded link moves onto the link it becomes part
        # of, which the shipped relay finds in the URDF
        loop_closures = fold_loop_closures(
            loop_closures, links_before, fixed_before,
            {el.get("name") for el in root.findall("link")})
    return loop_closures, gazebo_sensors, gz_sensors, gz_placements


def _place_meshes(root, pkg_dir, own_pkgs, cache, zero_origins,
                  share_part_meshes, gazebo_sensors, gz_placements):
    """Frame the RViz view, then (``zero_origins``) bake the visual/collision
    origins into the meshes and re-centre fixed links on their geometry, in
    ``root`` in place.

    Returns ``(rviz_view, bake, tf_scale, gz_placements)``: ``bake`` maps
    ``id(mesh_el)`` to the 4x4 transform baked into it, and the sensor
    placements follow the links that moved."""
    # framed before the baking below moves any link frame (world poses do not
    # change, but the visual origins it reads are zeroed)
    rviz_view = _rviz_view(root, pkg_dir, own_pkgs, cache)
    if zero_origins:
        shifts = {}
        part_frames = _part_frame_blocks(
            root, lambda ref: _resolve_mesh(pkg_dir, ref, own_pkgs=own_pkgs)
        ) if share_part_meshes else ()
        bake, tf_scale = _bake_origins(root, pkg_dir, own_pkgs, cache,
                                       shifts=shifts, part_frames=part_frames)
        gz_placements = _shift_gz_placements(gz_placements, gazebo_sensors,
                                             shifts)
        links = {el.get("name") for el in root.findall("link")}
        move_gazebo_references(root, links, (), lambda name: (
            name, _translation(-np.asarray(shifts.get(name, np.zeros(3)), float))))
    else:
        bake, tf_scale = {}, _tf_marker_scale(root, pkg_dir, own_pkgs, cache)
    return rviz_view, bake, tf_scale, gz_placements


def _sensor_collisions(gz_sensors, gz_placements, combine_link_meshes):
    """``{(link, collision name)}`` of the collisions a contact sensor names:
    a combined link mesh leaves them their own blocks."""
    return {
        (sensor.link, name)
        for sensor in gz_sensors
        for name in (gz_placements.get(sensor.name, {}).get("collisions") or ())
    } if combine_link_meshes else set()


def _verbatim(job):
    """Whether ``job`` ships its source byte-for-byte: already the target
    format, no colour override, no bake (no trimesh round-trip, so it needs
    no load).  Never an obj: its MTL is always written, named after the
    output."""
    return (job["fmt"] != "obj"
            and job["src"].lower().endswith(f".{job['fmt']}")
            and not job["color"] and job["transform"] is None
            and not job.get("pbr"))


class _MeshPlanner:
    """Plans each mesh's conversion and output name, in tree order, and
    points the URDF's ``<mesh>`` elements at them.

    One job per unique (src, fmt, colour, bake[, pbr]) key; mesh elements
    sharing a key share its single conversion + output name (so a source
    reused by N links is loaded + converted once).  Remembers the jobs by
    key in ``jobs`` and their first-seen order (the file order) in
    ``order``; takes names from ``names`` and appends failures to
    ``errors``."""

    def __init__(self, settings, pkg_dir, own_pkgs, bake, sensor_collisions,
                 layout, names, errors):
        self.settings = settings
        self.pkg_dir = pkg_dir
        self.own_pkgs = own_pkgs
        self.bake = bake
        self.sensor_collisions = sensor_collisions
        self.layout = layout
        self.names = names
        self.errors = errors
        self.jobs = {}
        self.order = []

    def plan_link(self, link, link_prov, own_key, folded):
        """Plan every mesh of ``link``, changing its blocks in place.

        colour / finish overrides are keyed by the link's canonical key
        ``own_key``; a folded link's blocks answer to the part they came
        from (``folded``), and take that part's appearance / material (see
        pbr.stamp_parts), else ``link_prov``."""
        s = self.settings
        bake = self.bake
        for ctx, fmt in s.ctx_fmt:
            link_parts = []
            combine = s.combine_link_meshes and (ctx == "visual" or s.collision == "copy")
            for block in link.findall(ctx):
                material_color = (
                    _material_hex(block, s.colour_materials)
                    if ctx == "visual" else None
                )
                if (ctx == "collision" and s.collision != "copy"
                        and not is_configured_collision(block)):
                    continue               # handled by the collision expanders
                for mesh in block.iter("mesh"):
                    base, src, _ext = _resolve_mesh(self.pkg_dir, mesh.get("filename"),
                                                    own_pkgs=self.own_pkgs)
                    if base is None:
                        continue           # not a convertible ref -- leave as-is
                    if src is None:
                        self.errors.append(f"no source mesh for '{base}'")
                        continue
                    keys = _pbr.part_keys(block, own_key, folded)
                    override = _first_entry(s.colors, keys)
                    # without an override, a <visual> takes the colour the
                    # build wrote from graph.json (a part whose mesh has none)
                    color = override or material_color
                    transform = bake.get(id(mesh))
                    if transform is not None:
                        # the origin is baked into the vertices: so is the
                        # <mesh scale>, which goes from the URDF
                        transform = mesh_element_matrix(mesh, transform)
                    if fmt == "glb" and s.glb_up == "y":
                        transform = GLB_Z_TO_Y_UP if transform is None else GLB_Z_TO_Y_UP @ transform
                    tkey = None if transform is None else tuple(
                        round(float(x), 7) for x in transform.flatten())
                    # every glb (collision too, so a uniform-glb package keeps
                    # one file per part: a collision loader ignores materials)
                    pbr = None
                    if fmt == "glb":
                        prov = _pbr.part_identity(block) or link_prov
                        pbr = _pbr.resolve(
                            appearance=prov.get("appearance"),
                            material=prov.get("material"),
                            override=_first_entry(s.materials, keys))
                    if (combine and block.find("geometry/mesh") is mesh
                            and len(block.findall("geometry/*")) == 1
                            and (ctx != "collision"
                                 or (link.get("name"), block.get("name")) not in self.sensor_collisions)):
                        placed = bake.get(id(mesh))
                        if placed is None:
                            placed = urdf_origin_matrix(block.find("origin"))
                        placed = mesh_element_matrix(mesh, placed)
                        if fmt == "glb" and s.glb_up == "y":
                            placed = GLB_Z_TO_Y_UP @ placed
                        link_parts.append((block, (src, placed, color, pbr)))
                        continue
                    job = self._job(mesh, base, src, fmt, color, transform,
                                    tkey, pbr)
                    _dress_mesh_block(block, mesh, ctx, fmt, job["name"],
                                      color, override, bake, self.layout,
                                      s.named_materials)
            if link_parts:
                self._combine(link, ctx, fmt, link_parts)

    def _job(self, mesh, base, src, fmt, color, transform, tkey, pbr):
        """The job of one mesh's conversion, made and named when its key is
        new."""
        pkey = None if pbr is None else (
            pbr["metallic"], pbr["roughness"], pbr["preset"])
        key = (os.path.abspath(src), fmt, color, tkey, pkey)
        if self.settings.share_part_meshes:
            key = (os.path.normcase(os.path.realpath(src)), *key[1:],
                   id(mesh) if _is_scaled(mesh) else None)
        job = self.jobs.get(key)
        if job is None:
            name = self.names.allocate(base, fmt)
            job = self.jobs[key] = {"base": base, "src": src, "fmt": fmt,
                                    "color": color, "transform": transform,
                                    "pbr": pbr, "name": name}
            self.order.append(key)
        return job

    def _combine(self, link, ctx, fmt, link_parts):
        """Plan one mesh of ``link``'s ``ctx`` parts ``[(block, part)]`` and
        put one block for it where the first was, removing theirs."""
        base = re.sub(r"[^\w.-]", "_", link.get("name"))
        if ctx == "collision" and self.names.key(f"{base}.{fmt}") in self.names.used:
            base += "_collision"
        name = self.names.allocate(base, fmt)
        parts = [part for _, part in link_parts]
        key = (link.get("name"), ctx)
        job = {"base": base, "fmt": fmt, "name": name}
        src, transform, color, pbr = parts[0]
        if len(parts) == 1 and np.array_equal(transform, np.eye(4)):
            job.update(src=src, transform=None, color=color, pbr=pbr)
        else:
            job["parts"] = parts
        self.jobs[key] = job
        self.order.append(key)
        block = ET.Element(ctx)
        geometry = ET.SubElement(block, "geometry")
        ET.SubElement(geometry, "mesh", filename=self.layout.url(name))
        set_urdf_origin(block, np.eye(4))
        if ctx == "visual" and fmt == "stl":
            rgbas = [_hex_to_rgba(part[2]) for part in parts]
            rgbas = [_DEFAULT_VISUAL_RGBA if c is None else c
                     for c in rgbas]
            rgba = rgbas[0]
            if any(not np.array_equal(c, rgba) for c in rgbas[1:]):
                # one <material> per <visual>: an STL carries no colour
                print(f"      WARN: link {link.get('name')!r}: its parts "
                      f"have different colours, but a combined STL "
                      f"visual takes the first part's; use dae, obj "
                      f"or glb to keep them")
            stem = name.rsplit(".", 1)[0]
            mat = ET.SubElement(block, "material", name=f"{stem}_material")
            ET.SubElement(mat, "color", rgba=_rgba_attr(rgba))
        elif ctx == "collision" and link_parts[0][0].get("name"):
            block.set("name", link_parts[0][0].get("name"))
        link.insert(list(link).index(link_parts[0][0]), block)
        for part_block, _ in link_parts:
            link.remove(part_block)


def _dress_mesh_block(block, mesh, ctx, fmt, name, color, override, bake,
                      layout, named_materials):
    """Point ``mesh`` at its output file ``name`` and give its ``block`` the
    ``<material>`` its format needs, both in place: a baked mesh loses its
    ``<mesh scale>``, an OBJ visual whose colour goes to the MTL drops its
    material, a ``colors:`` override repaints an existing one, and an STL
    visual gets one."""
    mesh.set("filename", layout.url(name))
    if bake.get(id(mesh)) is not None:
        mesh.attrib.pop("scale", None)  # baked in above
    # STL carries no colour, so a <visual> STL would render grey
    # in RViz.  Emit a URDF <material> instead: the per-link colour
    # override if set, else a default colour.  dae/glb keep their
    # colour in the mesh and get no <material>.
    if ctx == "visual" and fmt == "obj" and _hex_to_rgba(color) is not None:
        _drop_baked_material(block, named_materials)
    existing = block.find("material/color")
    override_rgba = _hex_to_rgba(override)
    if ctx == "visual" and existing is not None \
            and override_rgba is not None:
        # the graph's colour is already a <material>; a
        # `colors:` override still wins over it, in every
        # format (the MuJoCo converter prefers a <material>
        # to the colour baked into a dae/glb)
        existing.set("rgba", _rgba_attr(override_rgba))
    if ctx == "visual" and fmt == "stl" \
            and block.find("material") is None:
        rgba = _hex_to_rgba(color)
        if rgba is None:
            rgba = _DEFAULT_VISUAL_RGBA
        mat = ET.SubElement(block, "material")
        # name off the UNIQUE mesh output name, not the raw
        # basename: two links whose visual meshes come from
        # different sources sharing a basename (part.stl vs
        # part_2.stl) would otherwise both emit
        # <material name="part_material">, and urdfdom/RViz
        # treat material names as a global map -- the second
        # link would inherit the first's colour.
        mat.set("name", f"{name.rsplit('.', 1)[0]}_material")
        ET.SubElement(mat, "color").set("rgba", _rgba_attr(rgba))


def _plan_meshes(root, expander, planner, should_cancel):
    """Expand each link's collisions (``expander``) and plan its meshes
    (``planner``), link by link in tree order; both change ``root`` in
    place."""
    _check_cancel(should_cancel)       # cancel requested during collision warm?
    for link in root.findall("link"):
        _check_cancel(should_cancel)
        # resolved before the expansion replaces any block
        link_prov = _pbr.provenance(link)
        own_key = link_key(link)
        folded = {_pbr.part_identity(b).get("part") for b in link} - {None}
        expander.expand(link)
        planner.plan_link(link, link_prov, own_key, folded)


def _drop_unused_material_copies(root, material_copies):
    """Remove from ``root`` (in place) each definition of
    :func:`_define_inline_materials` that nothing refers to by name any
    more: every such reference was an OBJ visual whose colour went to the
    MTL."""
    referenced = {mat.get("name") for mat in root.iter("material")
                  if not len(mat)}
    for definition in material_copies:
        if definition.get("name") not in referenced:
            root.remove(definition)


def _raise_export_errors(errors):
    """Raise one RuntimeError naming every failure in ``errors``, if any."""
    if errors:
        raise RuntimeError("ROS description export failed: " + "; ".join(errors))


def _convert_meshes(planner, cache, layout, names, files, errors, progress,
                    should_cancel):
    """Produce each planned job's bytes once, in plan order, and append the
    files to ``files``; a failure goes to ``errors``.  A verbatim ``.dae``
    brings the sidecar textures it names, each once (``names.used``)."""
    # serial: the disk cache makes a re-export near-instant and the in-memory
    # load-once means visual + collision share a single load
    n_jobs = len(planner.order)
    for i, key in enumerate(planner.order):
        _check_cancel(should_cancel)
        job = planner.jobs[key]
        _report_progress(progress, "meshes", i, n_jobs, job["base"])
        fmt = job["fmt"]
        stem = job["name"].rsplit(".", 1)[0]
        try:
            if "parts" in job:
                data = _convert_link_mesh(cache, job["parts"], fmt, stem,
                                          lambda: _check_cancel(should_cancel))
            elif _verbatim(job):
                src = job["src"]
                # ship the mesh verbatim + any sidecar textures a .dae references
                with open(src, "rb") as f:
                    data = f.read()
                if fmt == "dae":
                    dae_dir = os.path.dirname(src)
                    for rel in _dae_sidecar_images(src):
                        img = os.path.normpath(os.path.join(dae_dir, rel))
                        arc = layout.arc(rel)
                        if os.path.exists(img) and arc not in names.used:
                            with open(img, "rb") as fh:
                                files.append((arc, fh.read()))
                            names.used.add(arc)
            else:
                data = cache.convert(job["src"], fmt, job["color"], job["transform"],
                                     pbr=job.get("pbr"), stem=stem)
        except ExportCancelled:
            raise
        except Exception as e:
            errors.append(f"{job['base']}: {fmt} convert failed ({e!r})")
            continue
        if fmt == "obj":
            data, mtl = data
            files.append((layout.arc(job["name"]), data))
            files.append((layout.arc(f"{stem}.mtl"), mtl))
            continue
        files.append((layout.arc(job["name"]), data))
    _report_progress(progress, "meshes", n_jobs, n_jobs)


def _urdf_text(root):
    """The URDF file's text for ``root``, with its XML declaration and a
    final newline."""
    new_urdf = '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode")
    if not new_urdf.endswith("\n"):
        new_urdf += "\n"
    return new_urdf


def _add_cmake_lists(files, pkg, template):
    """Append ``<pkg>/CMakeLists.txt`` from ``template``, installing the
    directories of the files already in ``files`` (:func:`cmake_install_dirs`),
    so it names what the package ships whatever its mesh directory."""
    prefix = f"{pkg}/"
    rels = [arc[len(prefix):] for arc, _ in files if arc.startswith(prefix)]
    files.append((f"{pkg}/CMakeLists.txt",
                  template.format(name=pkg,
                                  install_dirs=cmake_install_dirs(rels))
                  .encode("utf-8")))


def _add_ros2_files(files, root, new_urdf, pkg, urdf_stem, email, tf_scale,
                    rviz_view, loop_closures, gz_sensors, gz_placements):
    """Append the ROS 2 package's own files to ``files`` (which already holds
    the URDF and meshes, read for the Gazebo spawn height): package.xml,
    the display launch and RViz config, the ros2_control /
    Gazebo files and, with a loop closure, its config and relay node.
    Return the CMakeLists.txt template the package takes, which the caller
    fills in once every other file is written (:func:`_add_cmake_lists`)."""
    # RViz draws the robot relative to its fixed frame, so that is the
    # URDF's root: the link no joint has as its child.  The first link
    # written is the root only when the base part's name sorts first.
    fixed_frame = urdf_root_link(root) or "base_link"
    # a detected kinematic loop ships the IK relay node + closure config, and
    # every launch file that starts robot_state_publisher puts the relay in
    # front of it (loop_relay_fields; linear <mimic> alone can't track a
    # loop); a plain robot keeps the simpler source -> RSP
    coupled = bool(loop_closures and loop_closures.get("closures"))
    pkg_xml = PACKAGE_XML_ROS2_COUPLED if coupled else PACKAGE_XML_ROS2
    cmake = CMAKELISTS_ROS2_COUPLED if coupled else CMAKELISTS_ROS2
    from skrobot.urdf.ros_config import GZ_SIM_EXEC_DEPENDS
    files.append((f"{pkg}/package.xml",
                  _with_exec_depends(pkg_xml.format(name=pkg, email=email),
                                     GZ_SIM_EXEC_DEPENDS)
                  .encode("utf-8")))
    files.append((f"{pkg}/launch/display.launch.py",
                  DISPLAY_LAUNCH_ROS2.format(name=pkg, robot=urdf_stem,
                                             **loop_relay_fields(coupled, pkg,
                                                               urdf_stem))
                  .encode("utf-8")))
    files.append((f"{pkg}/rviz/{urdf_stem}.rviz",
                  RVIZ_CONFIG_ROS2.format(fixed_frame=fixed_frame,
                                          tf_scale=tf_scale, **rviz_view)
                  .encode("utf-8")))
    # Multi-DOF travel is unbounded and this package cannot spawn it in
    # Gazebo. Still emit the description and the non-Gazebo launch files.
    supports_gz = not any(is_multi_dof(j.get("type"))
                          for j in root.findall("joint"))
    spawn_z = (_gz_spawn_z(files, f"{pkg}/urdf/{urdf_stem}.urdf", pkg)
               if supports_gz else 0.0)
    files.extend(_ros2_control_files(new_urdf, root, pkg, urdf_stem,
                                     looped=coupled,
                                     dependent=(loop_closures or {}).get(
                                         "dependent") or (),
                                     spawn_z=spawn_z, gz_sensors=gz_sensors,
                                     gz_placements=gz_placements))
    if coupled:
        files.append((f"{pkg}/config/loop_closures.yaml",
                      _loop_closures_yaml(loop_closures).encode("utf-8")))
        files.append((f"{pkg}/scripts/loop_closure_relay.py",
                      LOOP_COUPLING_RELAY_PY.encode("utf-8")))
    return cmake


def build_ros_description(pkg_dir, robot_name, email="auto@example.com",
                          ctx_fmt=_CTX_FMT, ros_version=1, pkg_name=None,
                          urdf_name=None, robot_tag=None, colors=None,
                          collision="copy",
                          coacd_quality="balanced", merge_fixed=False,
                          mesh_dir=None, loop_closures=None,
                          zero_origins=True, progress=None, should_cancel=None,
                          materials=None, url_style="package", glb_up="z",
                          gazebo_sensors=None, mass_only=None, urdf_text=None, combine_link_meshes=False,
                          share_part_meshes=False, free_root=False,
                          closures_out=None, sensors_out=None, options=None):
    """``pkg_dir`` (a built package) -> ``[(arcname, bytes), ...]`` for a portable
    ROS package, all behind ``package://`` URLs.  The package is named
    ``pkg_name`` if given (validated, see :func:`ros_pkg_name`), else
    ``<robot_name>_description``.  The URDF inside is named ``urdf_name`` if
    given, else the package name (so ``<pkg>/urdf/<pkg>.urdf`` by default).

    ``robot_tag`` is the name written into the URDF's ``<robot name="...">``: an
    explicit value, else the URDF stem (see :func:`ros_robot_tag`), so renaming
    the package no longer leaves the CAD assembly name inside the tag.

    ``mesh_dir`` is the package-relative directory the meshes go in and that the
    URDF's ``package://<pkg>/...`` refs point at (validated, see
    :func:`ros_mesh_dir`); it defaults to ``meshes`` but may be set to match a
    robot whose mesh layout differs (e.g. ``urdf/mesh``).

    ``ctx_fmt`` maps each URDF context to a mesh format; the default emits
    ``<visual>`` as colour ``.dae`` and ``<collision>`` as plain ``.stl`` (the
    usual ROS split).  Pass :data:`GLB_CTX_FMT` for a uniform ``.glb`` package.

    ``colors`` is an optional ``{link key -> '#RRGGBB'}`` map that repaints
    that link's ``<visual>`` mesh a solid colour, overriding its CAD colours;
    collision STL is colourless and unaffected.  A key is resolved to one link
    by :class:`~sw2robot.exporter.linkref.LinkIndex`: the canonical key (the
    component's link name, the URDF's ``key=`` stamp), or its SolidWorks
    name, URDF name or a mesh only it uses (with a note).  A mesh several
    links share names none of them, with a warning.

    ``materials`` is an optional ``{link name -> preset | {metallic, roughness}}``
    map of PBR overrides for ``glb`` visuals (see :mod:`pbr`); a link without
    one gets its finish from the SolidWorks appearance / material recorded in
    its ``<!-- sw2robot ... -->`` comment, else the default.  Only ``glb``
    output carries it: ``.dae`` and ``.stl`` have no PBR to write.

    ``glb_up`` -- ``"z"`` (default) writes ``.glb`` vertices in the link frame,
    Z up, which trimesh-based loaders (scikit-robot, Isaac Sim through its
    URDF-to-USD conversion) take as they are.  ``"y"`` turns them to the
    glTF convention, Y up, for loaders that turn glTF content from Y up to
    Z up on load (Gazebo, RViz 2 from rviz_rendering 15.1.4) and would
    otherwise lay a Z-up mesh on its side.  Only ``.glb`` files are turned.

    ``url_style`` -- ``"package"`` (default) writes ``package://<pkg>/...``
    mesh refs, ``"relative"`` writes ``../<mesh_dir>/...`` relative to the
    URDF file (Isaac Sim, plain loaders).

    Set combine_link_meshes to combine visuals and mesh-copy collisions per
    link. Primitives and contact-sensor collisions keep their own blocks.

    Set share_part_meshes to reuse repeated compatible part meshes and
    retain their URDF origins. The default bakes mesh origins to zero.

    Set free_root when the URDF is on its way to a free-base model (MuJoCo's
    free joint): the body that gets it (:func:`free_base_link`) then moves
    and needs some mass, see :func:`_weigh_moving_frames`.  The ROS and Isaac packages leave it off.

    ``collision`` chooses how ``<collision>`` geometry is produced: ``'copy'``
    (default) reuses the visual mesh as one STL (the current behaviour);
    ``'hull'`` replaces each ``<collision>``'s mesh with a single convex hull
    STL (the "simple collision" alternative -- one convex shape per link, what
    path planning usually wants); ``'coacd'`` runs CoACD approximate convex
    decomposition, replacing each ``<collision>``'s mesh with a *set* of convex
    part STLs (better for high-fidelity physics); ``'primitive'`` / ``'box'`` /
    ``'cylinder'`` / ``'sphere'`` fit a native URDF primitive per ``<collision>``
    (no mesh file at all -- the lightest collision, ``'primitive'`` auto-picks
    the best of box/cylinder/sphere by voxel IoU).  ``coacd_quality``
    (``'balanced'`` | ``'fine'``) picks the CoACD preset and is ignored for the
    other modes.  ``'coacd'`` needs the optional ``coacd`` package (its absence
    raises a clear error); the primitive modes use ``scikit-robot``, a core
    dependency (a version predating the per-mesh primitive API also raises a
    clear error).  ``'hull'`` has no extra dependency.  CoACD
    decomposition is cached under ``meshes/.coacd_cache``.

    ``ros_version`` picks the build system: ``1`` (default) writes a catkin
    ``package.xml`` (format 2) + ``CMakeLists.txt``; ``2`` writes an ament_cmake
    ``package.xml`` (format 3) + ``CMakeLists.txt`` and bundles a
    ``launch/display.launch.py`` + ``rviz/<urdf>.rviz`` so the package runs with
    ``ros2 launch <name> display.launch.py``.

    ``loop_couplings`` (ROS 2 only) is an optional ``[{driver, followers:[{joint,
    poly}]}]`` list describing closed-loop (four-bar) couplings: when present the
    package additionally ships ``config/loop_couplings.yaml``, a
    ``loop_coupling_relay`` node, and a launch wired GUI -> relay ->
    robot_state_publisher so the loop follows its exact (cubic) coupling -- the
    linear URDF ``<mimic>`` alone tracks a general four-bar only approximately.

    Reads the on-disk ``urdf/<robot_name>.urdf`` (which already carries the
    editor's applied edits).  A missing/unconvertible mesh aborts the export
    before any entries are emitted, so a half-rewritten package never ships.

    ``gazebo_sensors`` (ROS 2 only) is the joint config's ``gazebo_sensors:``
    list (see :func:`gz_sensors_from_config`); ``None`` reads the copy build()
    left beside the package.  Each sensor goes into the Gazebo half of the
    ros2_control xacro and is bridged to ROS by ``gz_sim.launch.py``.

    ``urdf_text``, when given, is the URDF to package instead of the on-disk
    ``urdf/<robot_name>.urdf`` (a model rendered in memory, written as if at
    that path, so its mesh references resolve the same way).

    ``mass_only`` is the set of (emitted) mass-only link names to fold into
    their fixed parents; ``None`` reads the list build() left beside the
    package.

    ``progress`` -- if given -- is called ``progress(stage, done, total, detail)``
    as work advances, with ``stage`` one of ``"collision"`` (per unique
    CoACD/primitive source warmed) or ``"meshes"`` (per unique mesh converted),
    so a UI can show a live per-stage bar.

    ``closures_out`` -- if given, a list -- gets the loop-closure config as
    this URDF has it (each ``point``/``axis`` in its root link's frame, each
    end on a link it keeps), whatever ``ros_version``; nothing without one.
    ``sensors_out`` -- if given, a list -- gets ``(gz_sensors,
    gz_placements)``: the Gazebo sensors as this URDF has them (on the
    links they fold into, placed in the re-centred frames), whatever
    ``ros_version``, for a caller that writes them elsewhere
    (:func:`_gz_sensor_elements`).

    ``should_cancel`` -- if given -- is a zero-arg predicate checked between
    links/meshes; once it returns true the build raises :class:`ExportCancelled`
    (CoACD is not interruptible mid-link, so a cancel lands at the next
    boundary).

    ``options`` -- a :class:`~.package_options.PackageOptions` -- gives the
    package's options (its ``mesh`` and ``ros``) instead of their keywords
    (``ros_version``, ``pkg_name``, ``urdf_name``, ``robot_tag``,
    ``collision``, ``coacd_quality``, ``merge_fixed``, ``mesh_dir``,
    ``ctx_fmt``, ``glb_up``, ``combine_link_meshes``,
    ``share_part_meshes``)."""
    mesh, ros = _ros_options(options, ros_version=ros_version,
                             pkg_name=pkg_name, urdf_name=urdf_name,
                             robot_tag=robot_tag, collision=collision,
                             coacd_quality=coacd_quality,
                             merge_fixed=merge_fixed, mesh_dir=mesh_dir,
                             ctx_fmt=ctx_fmt, glb_up=glb_up,
                             combine_link_meshes=combine_link_meshes,
                             share_part_meshes=share_part_meshes)
    ros_version, pkg_name, urdf_name, robot_tag = (
        ros.version, ros.pkg_name, mesh.urdf_name, mesh.robot_tag)
    collision, coacd_quality, merge_fixed, mesh_dir = (
        mesh.collision, mesh.coacd_quality, mesh.merge_fixed, mesh.mesh_dir)
    ctx_fmt, glb_up = mesh.ctx_fmt, mesh.glb_up
    combine_link_meshes, share_part_meshes = (
        mesh.combine_link_meshes, mesh.share_part_meshes)
    _check_output_options(ros_version, url_style, glb_up)
    if gazebo_sensors is None:
        gazebo_sensors = _read_gz_sensors(pkg_dir)
    # malformed entries fail here, before any mesh work
    gz_sensors = (gz_sensors_from_config(gazebo_sensors)
                  if ros_version == 2 or sensors_out is not None else [])
    gz_placements = gz_sensor_placements(gazebo_sensors)
    _check_collision_options(collision, coacd_quality)
    collision_settings = _CollisionSettings(
        collision, coacd_quality, os.path.join(pkg_dir, "meshes", ".coacd_cache"))
    if loop_closures is None:
        # the editor's ZIP export calls us directly (no model); pick up the
        # loop-closure data build() persisted beside the package so the ZIP
        # ships the IK relay node + closure config too
        loop_closures = _read_loop_closures(pkg_dir)
    pkg = ros_pkg_name(robot_name, pkg_name)
    urdf_stem = ros_urdf_stem(pkg, urdf_name)
    robot_tag_name = ros_robot_tag(urdf_stem, robot_tag)
    layout = _MeshLayout(pkg, ros_mesh_dir(mesh_dir), url_style)
    # the opened package's own name(s) -- only package:// refs to one of these
    # are vendored/repointed; refs to other ROS packages are left untouched
    own_pkgs = _own_pkg_names(pkg_dir)
    root = _read_urdf(pkg_dir, robot_name, urdf_text)
    # the parsed <robot name> is the CAD assembly name; the export renames it so
    # the package, the .urdf file and the robot inside agree
    root.set("name", robot_tag_name)
    _check_cancel(should_cancel)       # cancelled before any heavy work
    # Mass-only links (weight kept, geometry dropped) are folded into their fixed
    # parent on every export, independent of merge_fixed; build() persisted their
    # (final) names beside the package so this detached step knows them.
    if mass_only is None:
        mass_only = _read_mass_only(pkg_dir)
    mass_only = set(mass_only)
    named_materials, material_copies = _define_inline_materials(
        root, ctx_fmt, combine_link_meshes)
    # `colors:` / `materials:` name a link by its canonical key, or by
    # another name of it (see exporter.linkref); resolve them once, against
    # the links as built, before any fold moves blocks between them
    index = urdf_index(root, os.path.join(pkg_dir, "graph.json"))
    colors = index.resolve_map(color_entries(colors), "colors")
    materials = index.resolve_map(materials, "materials")
    loop_closures, gazebo_sensors, gz_sensors, gz_placements = _fold_tree(
        root, merge_fixed, mass_only, free_root,
        ros_version == 2 or closures_out is not None, loop_closures,
        gazebo_sensors, gz_sensors, gz_placements)
    # load each source mesh ONCE and reuse it (size measurement + visual .dae +
    # collision .stl all share one load); disk-cache converted bytes + the size
    # measurement so a re-export of an unchanged model touches no trimesh at all
    cache = _MeshCache(os.path.join(pkg_dir, "meshes", ".mesh_cache"))
    rviz_view, bake, tf_scale, gz_placements = _place_meshes(
        root, pkg_dir, own_pkgs, cache, zero_origins, share_part_meshes,
        gazebo_sensors, gz_placements)

    files = []
    errors = []
    names = _MeshNames(casefold=combine_link_meshes)
    expander = _CollisionExpander(collision_settings, pkg_dir, own_pkgs, bake,
                                  layout, names, files, errors)
    _warm_collision_sources(root, pkg_dir, own_pkgs, collision_settings,
                            expander.primitives, progress, should_cancel)
    planner = _MeshPlanner(
        _MeshSettings(ctx_fmt, collision, combine_link_meshes,
                      share_part_meshes, glb_up, colors, materials,
                      named_materials,
                      {**_robot_materials(root), **named_materials}),
        pkg_dir, own_pkgs, bake,
        _sensor_collisions(gz_sensors, gz_placements, combine_link_meshes),
        layout, names, errors)
    _plan_meshes(root, expander, planner, should_cancel)
    _drop_unused_material_copies(root, material_copies)
    _raise_export_errors(errors)
    _convert_meshes(planner, cache, layout, names, files, errors, progress,
                    should_cancel)
    _ship_textures(root, pkg_dir, own_pkgs, layout, files, errors)
    _raise_export_errors(errors)

    if closures_out is not None and loop_closures:
        # the closures as this package's URDF has them (root frame, folded
        # ends), for a caller that converts this URDF further (MuJoCo)
        closures_out.append(loop_closures)
    if sensors_out is not None:
        sensors_out.append((gz_sensors, gz_placements))
    new_urdf = _urdf_text(root)
    files.append((f"{pkg}/urdf/{urdf_stem}.urdf", new_urdf.encode("utf-8")))
    if ros_version == 2:
        cmake = _add_ros2_files(files, root, new_urdf, pkg, urdf_stem, email,
                                tf_scale, rviz_view, loop_closures, gz_sensors,
                                gz_placements)
    else:
        files.append((f"{pkg}/package.xml",
                      PACKAGE_XML.format(name=pkg, email=email).encode("utf-8")))
        cmake = CMAKELISTS
    _add_cmake_lists(files, pkg, cmake)
    # nothing leaves as a package that ROS would refuse to load or that names
    # a mesh the package does not ship
    from .output_gate import require_valid_files
    require_valid_files(files)
    return files


def write_ros_description_package(pkg_dir, robot_name, dest_dir,
                                  email="auto@example.com", ros_version=1,
                                  pkg_name=None, urdf_name=None, robot_tag=None,
                                  colors=None,
                                  collision="copy",
                                  coacd_quality="balanced",
                                  merge_fixed=False, mesh_dir=None,
                                  loop_closures=None, zero_origins=True,
                                  ctx_fmt=None, materials=None, glb_up="z",
                                  gazebo_sensors=None, mass_only=None,
                                  urdf_text=None, combine_link_meshes=False,
                                  share_part_meshes=False, free_root=False,
                                  closures_out=None, options=None):
    """Write the ROS package under ``dest_dir`` and return its directory path.
    The package is named ``pkg_name`` if given, else ``<robot_name>_description``;
    the URDF inside is named ``urdf_name`` if given, else the package name, and
    its ``<robot name>`` is ``robot_tag`` if given, else the URDF stem.
    ``ros_version`` (1 = catkin, 2 = ament_cmake), ``colors`` (per-link colour
    overrides), ``collision`` / ``coacd_quality`` (CoACD collision-mesh
    decomposition), ``merge_fixed`` (lump fixed-joint children into parents),
    ``mesh_dir`` (package-relative mesh directory, default ``meshes``) and
    ``loop_couplings`` (ROS 2 closed-loop relay node + config), ``ctx_fmt``
    (per-context mesh format, default ``.dae`` visual + ``.stl`` collision)
    ``materials`` (per-link PBR overrides for ``glb`` visuals) and ``glb_up``
    (``"y"`` writes ``.glb`` in the glTF Y-up convention), ``gazebo_sensors``,
    ``mass_only``, ``urdf_text`` and ``free_root`` (the base is free, so
    the body that gets the free joint moves: see
    :func:`_weigh_moving_frames`) and ``closures_out`` are passed through
    to :func:`build_ros_description`.  ``options`` (a
    :class:`~.package_options.PackageOptions`) stands for the option
    keywords, as there."""
    mesh, ros = _ros_options(options, ros_version=ros_version,
                             pkg_name=pkg_name, urdf_name=urdf_name,
                             robot_tag=robot_tag, collision=collision,
                             coacd_quality=coacd_quality,
                             merge_fixed=merge_fixed, mesh_dir=mesh_dir,
                             ctx_fmt=ctx_fmt, glb_up=glb_up,
                             combine_link_meshes=combine_link_meshes,
                             share_part_meshes=share_part_meshes)
    from dataclasses import replace

    from .package_options import PackageOptions
    pkg = ros_pkg_name(robot_name, ros.pkg_name)
    files = build_ros_description(
        pkg_dir, robot_name, email=email, colors=colors,
        loop_closures=loop_closures, zero_origins=zero_origins,
        materials=materials, gazebo_sensors=gazebo_sensors,
        mass_only=mass_only, urdf_text=urdf_text, free_root=free_root,
        closures_out=closures_out,
        options=PackageOptions(mesh=mesh, ros=replace(ros, pkg_name=pkg)))
    _write_files(dest_dir, files)
    return os.path.join(os.path.abspath(dest_dir), pkg)


def _ros_options(options, **kwargs):
    """``(MeshOptions, RosOptions)`` of a ROS writer: those of ``options``
    (a :class:`~.package_options.PackageOptions`), else those its option
    keywords ``kwargs`` mean.

    Raises
    ------
    TypeError
        When both are given: one of them would be ignored."""
    from .package_options import RosOptions, ros_options_from_kwargs
    given = ros_options_from_kwargs(**kwargs)
    if options is None:
        return given
    if given != ros_options_from_kwargs():
        raise TypeError("pass the package options either as options= or as "
                        "keywords, not both")
    return options.mesh, options.ros or RosOptions()


def _write_files(dest_dir, files):
    """Write the package ``files`` (``(arc, bytes)``) under ``dest_dir``,
    after :func:`~.write_failure.check_room` found room for every one of
    them: names that come from the links are known only here, and a package
    too long for its folder is not written at all."""
    from .write_failure import check_room
    root = os.path.abspath(dest_dir)
    from sw2robot._cached_file import replace_files, write_bytes
    targets = [(arc, os.path.join(root, *arc.split("/")), data)
               for arc, data in files]
    check_room(root, [dst for _arc, dst, _data in targets], "package export")

    def writer(arc, data):
        def write(tmp):
            write_bytes(tmp, data)
            # a node under scripts/ must be executable: ament's
            # install(PROGRAMS) copies 0755, but `colcon build
            # --symlink-install` SYMLINKS back to this source file, so a
            # 0644 source leaves a non-executable libexec entry that
            # `ros2 launch` cannot find
            if "/scripts/" in arc and arc.endswith(".py"):
                os.chmod(tmp, 0o755)
        return write

    # all files are written first and put in place only when every one is
    # whole: a build that fails leaves the earlier package as it was
    replace_files([(dst, writer(arc, data)) for arc, dst, data in targets])


ISAAC_README = """# {pkg}

A URDF for NVIDIA Isaac Sim, written by sw2robot.

* `urdf/{urdf}.urdf` -- mesh references are RELATIVE to this file
  (`../{mesh}/...`), so no ROS package path is needed.
* `{mesh}/*.glb` -- the <visual> meshes, one glTF primitive per CAD colour,
  each with a PBR material (baseColorFactor = that colour; metallic /
  roughness from the part's SolidWorks appearance or material, or a
  `materials:` override).
* `{mesh}/*.stl` -- the <collision> meshes (no colour, as collision needs none).

To get it into Isaac Sim WITH the finishes, convert the URDF to USD with
scikit-robot (`skrobot.export.usd.urdf_to_usd`, which binds a
UsdPreviewSurface per finish) and open that USD.  Isaac Sim 6.0's own URDF
importer accepts the glb geometry but writes the meshes with no material and
no colour.  Add a dome light with an HDRI before judging the metals: a PBR
metal shows only what it reflects.
"""


def isaac_pkg_name(robot_name, pkg_name=None):
    """The Isaac Sim package's name: an explicit ``pkg_name`` (validated as
    by :func:`ros_pkg_name`) or ``<robot_name>_isaac``, sanitized."""
    if pkg_name:
        return ros_pkg_name(robot_name, pkg_name)
    # <robot>_isaac, not ..._description
    return ros_pkg_name(robot_name + "_isaac", None)[:-len("_description")]


def write_isaac_package(pkg_dir, robot_name, dest_dir, pkg_name=None,
                        urdf_name=None, robot_tag=None, colors=None,
                        materials=None, collision="copy",
                        coacd_quality="balanced", merge_fixed=False,
                        mesh_dir=None, zero_origins=True, mass_only=None,
                        options=None, urdf_text=None):
    """Write an Isaac Sim package under ``dest_dir``; return its directory.

    The layout is the ROS description package's (``urdf/`` + ``meshes/``)
    without ``package.xml`` / ``CMakeLists.txt`` -- Isaac Sim is not a ROS
    workspace -- with ``<mesh filename>`` relative to the URDF file, ``.glb``
    visuals that carry a PBR material (:data:`ISAAC_CTX_FMT`, :mod:`pbr`) and
    ``.stl`` collision.  The package is named ``pkg_name`` if given, else
    ``<robot_name>_isaac``; ``urdf_name`` / ``robot_tag`` / ``colors`` /
    ``materials`` / ``collision`` / ``merge_fixed`` / ``mesh_dir`` /
    ``mass_only`` / ``urdf_text`` are as for
    :func:`write_ros_description_package`.

    ``options`` (a :class:`~.package_options.PackageOptions`) gives
    ``pkg_name`` (its ``isaac``) and the others (its ``mesh``: the mesh
    formats, ``glb_up`` and the ROS-only mesh options are not used)
    instead of the keywords."""
    from .package_options import (
        IsaacOptions,
        MeshOptions,
        PackageOptions,
        RosOptions,
        ctx_formats,
    )
    given = (MeshOptions(collision=collision, coacd_quality=coacd_quality,
                         merge_fixed=merge_fixed, mesh_dir=mesh_dir,
                         urdf_name=urdf_name, robot_tag=robot_tag),
             IsaacOptions(pkg_name=pkg_name))
    if options is None:
        mesh, isaac = given
    elif given != (MeshOptions(), IsaacOptions()):
        raise TypeError("pass the package options either as options= or as "
                        "keywords, not both")
    else:
        mesh, isaac = options.mesh, options.isaac or IsaacOptions()
    pkg = isaac_pkg_name(robot_name, isaac.pkg_name)
    urdf_stem = ros_urdf_stem(pkg, mesh.urdf_name)
    isaac_formats = ctx_formats(ISAAC_CTX_FMT)
    isaac_mesh = MeshOptions(
        collision=mesh.collision, coacd_quality=mesh.coacd_quality,
        merge_fixed=mesh.merge_fixed, mesh_dir=mesh.mesh_dir,
        visual_format=isaac_formats[0], collision_format=isaac_formats[1],
        urdf_name=mesh.urdf_name, robot_tag=mesh.robot_tag)
    files = build_ros_description(
        pkg_dir, robot_name, colors=colors, zero_origins=zero_origins,
        materials=materials, url_style="relative", mass_only=mass_only,
        urdf_text=urdf_text, options=PackageOptions(mesh=isaac_mesh,
                               ros=RosOptions(version=1, pkg_name=pkg)))
    files = [(arc, data) for arc, data in files
             if not arc.endswith(("/package.xml", "/CMakeLists.txt"))]
    files.append((f"{pkg}/README.md",
                  ISAAC_README.format(pkg=pkg, urdf=urdf_stem,
                                      mesh=ros_mesh_dir(mesh.mesh_dir)).encode("utf-8")))
    _write_files(dest_dir, files)
    return os.path.join(os.path.abspath(dest_dir), pkg)
