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

import contextlib
import copy
import dataclasses
import functools
import hashlib
import io
import json
import os
import re
import tempfile
import threading
import xml.etree.ElementTree as ET

import numpy as np
from skrobot.utils.convex_decomposition import (
    COACD_PRESETS,
    is_coacd_available,
)

from sw2robot._cached_file import make_once, replace_bytes, write_bytes
from sw2robot._text_io import open_lf

from . import pbr as _pbr
from ._coacd import convex_decomposition
from .collision import is_configured_collision
from .geometry import (
    fmt_urdf_num,
    fmt_urdf_vec,
    set_urdf_origin,
    urdf_link_world_poses,
    urdf_origin_matrix,
)
from .inertia import mesh_to_metres
from .joint_types import is_multi_dof, is_single_dof
from .linkref import LinkIndex, graph_components, link_key
from .package_file import PackageFileError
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

# fallback <material> colour for an STL <visual> with no per-link override (STL
# carries no colour, so without this RViz would show the link in its default grey)
_DEFAULT_VISUAL_RGBA = (191, 191, 191, 255)   # neutral light grey (~0.75)

# package-relative paths of the ROS 2 control configs
_CONTROLLERS_YAML = "config/ros2_controllers.yaml"
# the controller that publishes the joint states of what ros2_control has,
# spawned first; skrobot's generate_controllers_yaml declares it by this name
_JOINT_STATE_BROADCASTER = "joint_state_broadcaster"
_GZ_BRIDGE_YAML = "config/ros_gz_bridge.yaml"
# build() writes the joint config's `gazebo_sensors:` here, beside the
# package, for the ROS export (CLI or editor ZIP) that only sees the package
GZ_SENSORS_SIDECAR = "gazebo_sensors.yaml"
_GZ_SENSOR_KEYS = ("name", "type", "link", "topic", "update_rate", "pose",
                   "collisions")
# a sensor pose: x y z (m) and roll pitch yaw (rad) in its link's frame
_GZ_POSE_SIZE = 6


def gz_sensors_from_config(entries):
    """The joint config's ``gazebo_sensors:`` list -> ``[GzSensor]``.

    Each entry is ``{name, type, link}`` plus optional ``topic`` (default
    ``/<name>``) and ``update_rate`` (Hz, default 100); ``type`` is ``imu``
    or ``contact``.  ``link`` is a link of the exported URDF.  Two optional
    keys place the sensor (see :func:`gz_sensor_placements`): ``pose``,
    ``[x, y, z, roll, pitch, yaw]`` in the link's frame, and ``collisions``,
    the URDF ``name`` of the link's collisions a contact sensor reports
    (default: all of them).  Raises ``ValueError`` naming the entry for
    anything malformed."""
    from skrobot.urdf.ros_config import GzSensor

    if not entries:
        return []
    if not isinstance(entries, list):
        raise ValueError("gazebo_sensors: must be a list of "
                         "{name, type, link[, topic, update_rate]}")
    sensors = []
    for i, entry in enumerate(entries):
        where = f"gazebo_sensors[{i}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{where}: must be a mapping, not {entry!r}")
        unknown = sorted(set(entry) - set(_GZ_SENSOR_KEYS))
        if unknown:
            raise ValueError(f"{where}: unknown key(s) {unknown}; "
                             f"use {list(_GZ_SENSOR_KEYS)}")
        missing = [k for k in ("name", "type", "link") if not entry.get(k)]
        if missing:
            raise ValueError(f"{where}: missing {missing}")
        kwargs = {k: str(entry[k]) for k in ("name", "type", "link")}
        if entry.get("topic"):
            kwargs["topic"] = str(entry["topic"])
        if entry.get("update_rate") is not None:
            kwargs["update_rate"] = float(entry["update_rate"])
        try:
            sensors.append(GzSensor(**kwargs))
        except ValueError as e:
            raise ValueError(f"{where}: {e}") from None
        _gz_placement(entry, where)
    return sensors


def _gz_placement(entry, where):
    pose = entry.get("pose")
    if pose is not None:
        if not isinstance(pose, (list, tuple)) or len(pose) != _GZ_POSE_SIZE:
            raise ValueError(f"{where}: pose must be [x, y, z, roll, pitch, "
                             "yaw]")
        try:
            pose = [float(v) for v in pose]
        except (TypeError, ValueError):
            raise ValueError(f"{where}: pose must be numbers") from None
    collisions = entry.get("collisions")
    if collisions is not None:
        if entry.get("type") != "contact":
            raise ValueError(f"{where}: collisions applies to a contact "
                             "sensor only")
        if (not isinstance(collisions, list) or not collisions
                or not all(isinstance(c, str) and c for c in collisions)):
            raise ValueError(f"{where}: collisions must be a list of "
                             "collision names")
    return {"pose": pose, "collisions": collisions}


# a sensor pose turning less than this (rad) about any axis is a translation
# only, and the sensor stays on its link
SENSOR_FRAME_ROTATION_TOLERANCE = 1e-9
# the frame link a rotated sensor gets is named <sensor name><suffix>
SENSOR_FRAME_SUFFIX = "_frame"
# the <inertial> a link with none gets on a moving joint (kg, kg m^2): a
# simulator needs some mass on a moving body (see _weigh_moving_frames)
NEGLIGIBLE_MASS = 1e-6
NEGLIGIBLE_INERTIA = 1e-9
# the URDF root name scikit-robot's urdf_to_mjcf takes as MuJoCo's own world
# body: it makes no body of it (see free_base_link)
MJCF_WORLD_LINK = "world"
# Gazebo sensor types that report readings in a frame (their gz_frame_id)
_FRAMED_SENSOR_TYPES = ("imu",)


def place_sensor_frames(model, entries, link_overrides=None,
                        joint_overrides=None, cad_names=None):
    """Give each rotated sensor a frame link of its own.

    A sensor reports its readings in the frame its ``gz_frame_id`` names.
    When its ``pose`` turns it relative to the link carrying it, that link
    is not the frame of its readings, so the sensor gets a fixed, frame-only
    link ``<name>_frame`` at its full pose (a port of ``model``, kept by every
    export like the other coordinate frames) and moves onto it with no pose.
    A translation-only pose stays as it is.  Only sensor types that report
    in a frame (an IMU) are moved; a contact sensor reports the contacts of
    its link's collisions and stays on that link.

    Parameters
    ----------
    model : RobotModel
        The model the URDF is written from; the frame links are appended to
        its ``ports``.
    entries : list of dict
        ``gazebo_sensors:`` entries.  ``link`` is a URDF link name, else
        resolved through :class:`~.linkref.LinkIndex` (a link's key,
        SolidWorks name, old key or the mesh only it uses) and replaced by
        that link's URDF name.
    link_overrides, joint_overrides : dict, optional
        The config's ``link_names`` / ``joint_names`` renames.
    cad_names : set of str, optional
        :func:`~.name_index.cad_part_names` of the graph.  A sensor whose
        ``link`` names no link of the model but a part this build does not
        make (:func:`~.name_index.names_unbuilt_link`: one the saved
        configuration being built suppresses, say) is skipped with a log
        line, as a port on such a part is.

    Returns
    -------
    list of dict
        The entries, rotated sensors moved onto their frame links, those on
        a part this build does not make left out.

    Raises
    ------
    ValueError
        When a sensor's ``link`` names no link of the model and no part
        this build leaves out,
        or a frame link's or its joint's name is already taken.
    """
    import numpy as np

    from .geometry import matrix_to_xyz_rpy
    from .linkref import (
        component_index,
        report_left_out,
        unknown_line,
        unknown_stops,
    )
    from .model import Port
    from .namecfg import rename_inverse
    from .names import emitted_names

    out = []
    for entry in entries or []:
        pose = entry.get("pose")
        needs_frame = _needs_sensor_frame(entry)
        ref = entry.get("link")
        ports = list(model.ports)
        links, joints = emitted_names(model, ports, link_overrides or {},
                                      joint_overrides or {})
        if ref is not None and str(ref) not in links.values():
            # not a URDF link name: a link's key (or another name of it)
            outputs = {key[1]: name for key, name in links.items()
                       if key[0] == "comp"}
            # a link_names display name stands for its link key
            ref_key = rename_inverse({"link_names": link_overrides or {}},
                                     "link_names").get(str(ref), ref)
            index = component_index(
                model.components, outputs,
                excluded=list(getattr(model, "excluded", ()))
                + list(getattr(model, "excluded_keys", ())),
                cad_names=cad_names)
            found = index.match(ref)
            gone = (index.presence(ref_key) if found.how == "none"
                    else None)
            subject = f"{entry.get('name')!r} on link {ref!r}"
            if found.key in outputs:
                if found.note:
                    print(f"note: gazebo_sensors: {found.note}")
                entry = dict(entry, link=outputs[found.key])
            elif gone is not None and gone.state == "left_out":
                report_left_out("gazebo_sensors", subject, "sensor",
                                gone.why)
                continue
            elif gone is not None:
                # the sidecar would name a link the URDF does not have, and
                # the ROS export refuses that later (_gz_sensor_elements);
                # say so now, as for a turned sensor below
                message = unknown_line(
                    "gazebo_sensors", subject,
                    "a link which the model does not have; its links are "
                    f"{sorted(set(links.values()))}")
                if unknown_stops("gazebo_sensors"):
                    raise ValueError(message)
                print("      WARN: " + message)
                continue
            else:
                print(f"      WARN: gazebo_sensors: {entry.get('name')!r}: "
                      f"{found.note}")
        if not needs_frame:
            out.append(entry)
            continue
        carrier = None
        offset = np.eye(4)
        for key, emitted in links.items():
            if emitted != entry.get("link"):
                continue
            if key[0] == "comp":
                carrier = key[1]
            else:
                port = ports[key[1]]
                carrier = port.parent_link
                offset = _xyz_rpy_matrix(port.xyz, port.rpy)
        if carrier is None:
            raise ValueError(
                f"gazebo_sensors: {entry.get('name')!r} is on link "
                f"{entry.get('link')!r}, which the model does not have")
        frame, joint = _sensor_frame_names(entry, links.values(),
                                           joints.values())
        xyz, rpy = matrix_to_xyz_rpy(
            offset @ _xyz_rpy_matrix(pose[:3], pose[3:]))
        model.ports.append(Port(name=frame, parent_link=carrier,
                                xyz=list(xyz), rpy=list(rpy),
                                joint_name=joint))
        moved = {k: v for k, v in entry.items() if k != "pose"}
        moved["link"] = frame
        out.append(moved)
    return out


def _needs_sensor_frame(entry):
    """Whether ``entry`` is a sensor reporting in a frame (an IMU) that its
    ``pose`` turns relative to its link, so it needs a frame link of its own
    (see :func:`place_sensor_frames`).

    Parameters
    ----------
    entry : dict
        A ``gazebo_sensors:`` entry.

    Returns
    -------
    bool
    """
    pose = entry.get("pose")
    return bool(entry.get("type") in _FRAMED_SENSOR_TYPES and pose
                and _rotation_angle(pose[3:]) > SENSOR_FRAME_ROTATION_TOLERANCE)


def _sensor_frame_names(entry, links, joints):
    """The frame link and joint names a turned sensor gets.

    Parameters
    ----------
    entry : dict
        A ``gazebo_sensors:`` entry.
    links, joints : iterable of str
        The link and joint names already taken.

    Returns
    -------
    tuple of str
        ``(<name>_frame, <name>_frame_joint)``.

    Raises
    ------
    ValueError
        When either name is already taken.
    """
    frame = f"{entry['name']}{SENSOR_FRAME_SUFFIX}"
    joint = f"{frame}_joint"
    if frame in set(links) or joint in set(joints):
        raise ValueError(
            f"gazebo_sensors: {entry['name']!r} needs a frame link "
            f"{frame!r} (joint {joint!r}) for its rotated pose, and the "
            "model already has that name; rename the sensor")
    return frame, joint


def move_gz_sensor(entry, link, offset, collisions=None):
    """A ``gazebo_sensors:`` entry moved onto the link its link is part of.

    The sensor keeps its name; its ``pose`` becomes the sensor's frame in
    ``link``: ``offset`` composed with the sensor's own pose.  An entry
    already on ``link`` at the identity keeps its pose as it is.

    Parameters
    ----------
    entry : dict
        A ``gazebo_sensors:`` entry.
    link : str
        The URDF name of the link the sensor moves onto.
    offset : numpy.ndarray
        4x4 pose of the entry's link in ``link``'s frame.
    collisions : list of str, optional
        The URDF ``name`` of the collisions a contact sensor reports there;
        replaces the entry's ``collisions``.

    Returns
    -------
    dict
        The moved entry (a new dict).
    """
    from .geometry import matrix_to_xyz_rpy

    moved = dict(entry)
    if link != entry.get("link") or not np.allclose(offset, np.eye(4)):
        own = entry.get("pose") or [0.0] * _GZ_POSE_SIZE
        xyz, rpy = matrix_to_xyz_rpy(
            offset @ _xyz_rpy_matrix(own[:3], own[3:]))
        moved["link"] = link
        moved["pose"] = [float(v) for v in (*xyz, *rpy)]
    if collisions is not None:
        moved["collisions"] = list(collisions)
    return moved


def _fixed_parents(root):
    """``{fixed child: (parent, 4x4 child pose in the parent)}`` for the
    URDF's fixed joints, read before a fold drops them."""
    up = {}
    for joint in root.findall("joint"):
        if joint.get("type") == "fixed":
            up[joint.find("child").get("link")] = (
                joint.find("parent").get("link"),
                urdf_origin_matrix(joint.find("origin")))
    return up


def free_base_link(root):
    """The link whose body gets the free joint when the URDF is converted to
    MJCF with a free base, or None when no body gets one.

    This is where scikit-robot's ``urdf_to_mjcf(floating_base=True)`` puts
    its ``<freejoint>``.  A root named :data:`MJCF_WORLD_LINK` is MuJoCo's own
    world body, not a body of the model: its only child gets the free joint
    (a ``world_link:`` root), and with several children it is ambiguous, so
    none does and the robot stays welded.  A root of any other name (a
    ``world_link:`` named after a frame included) is a body and gets it
    itself.

    Parameters
    ----------
    root : xml.etree.ElementTree.Element
        The ``<robot>`` element, as it goes to the converter.

    Returns
    -------
    str or None
    """
    top = urdf_root_link(root)
    if top != MJCF_WORLD_LINK:
        return top
    children = [joint.find("child").get("link")
                for joint in root.findall("joint")
                if joint.find("parent").get("link") == top]
    return children[0] if len(children) == 1 else None


def urdf_base_link(root):
    """The model's base link: the URDF's root, or, when that root is a
    ``world_link:`` root, the one link it holds.

    A ``world_link:`` root (``world``, or a coordinate system such as a
    ``base_footprint`` on the floor) is a bare link -- no visual, collision
    or inertial -- with one fixed joint to the base, as the URDF writer
    writes it.  It only places the robot; the base link is the robot's own
    body, the one an IMU sits on.

    Parameters
    ----------
    root : xml.etree.ElementTree.Element
        The ``<robot>`` element.

    Returns
    -------
    str or None
        None when the URDF has no root link.
    """
    top = urdf_root_link(root)
    link = next((ln for ln in root.findall("link") if ln.get("name") == top),
                None)
    if link is None or len(link):
        return top
    hangs = [joint for joint in root.findall("joint")
             if joint.find("parent").get("link") == top]
    if len(hangs) != 1 or hangs[0].get("type") != "fixed":
        return top
    return hangs[0].find("child").get("link")


def _moving_bodies(root, free_root=False):
    """The links that head a moving body of the output, each with the links
    held to it by fixed joints (one rigid body in a simulator).

    A body moves when its head is the child of a joint that is not fixed, or
    when ``free_root`` says the base is free and its head is the link that
    gets MuJoCo's free joint (:func:`free_base_link`; the joint is added on
    the way to the MJCF and is in no joint of the URDF).

    Returns
    -------
    dict of str to list of str
        ``{head link: [head link, its fixed descendants...]}``.
    """
    moving = [joint.find("child").get("link") for joint in root.findall("joint")
              if joint.get("type") != "fixed"]
    heads = {name: [name] for name in moving}
    base = free_base_link(root) if free_root else None
    if base is not None and base not in heads:
        fixed_children = {}
        for joint in root.findall("joint"):
            if joint.get("type") == "fixed":
                fixed_children.setdefault(
                    joint.find("parent").get("link"), []).append(
                    joint.find("child").get("link"))
        group, todo = [], [base]
        while todo:
            name = todo.pop()
            if name in group:
                continue
            group.append(name)
            todo.extend(fixed_children.get(name, ()))
        heads[base] = group
    return heads


def _weigh_moving_frames(root, free_root=False):
    """Give each moving body with no ``<inertial>`` a negligible one
    (:data:`NEGLIGIBLE_MASS`, :data:`NEGLIGIBLE_INERTIA`) on its head link.

    A ``frame_only:`` link (or a hidden part kept as a frame) has no
    ``<inertial>`` by request.  On a fixed joint that is fine, but on a
    moving one MuJoCo refuses the model (``mjMINVAL``) and Gazebo's
    URDF-to-SDF converter drops the link and every link below it.  Which
    bodies move is :func:`_moving_bodies`'s answer; ``free_root`` counts the
    body that gets a free-base model's free joint among them.  That body is
    weighed only when none of the links fixed to it has mass; a link on a
    moving joint is weighed when it has none itself.  Returns the names of
    the links given one."""
    bodies = _moving_bodies(root, free_root)
    links = {link.get("name"): link for link in root.findall("link")}
    weighed = []
    for link in root.findall("link"):
        group = bodies.get(link.get("name"))
        if group is None or any(
                links[n].find("inertial") is not None
                for n in group if n in links):
            continue
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(inertial, "mass", value=f"{NEGLIGIBLE_MASS:g}")
        i = f"{NEGLIGIBLE_INERTIA:g}"
        ET.SubElement(inertial, "inertia", ixx=i, ixy="0", ixz="0", iyy=i,
                      iyz="0", izz=i)
        weighed.append(link.get("name"))
    return weighed


def _folded_into(name, up, kept):
    """The link ``name`` is part of once its fixed links are folded.

    Parameters
    ----------
    name : str
        A link of the URDF before the fold.
    up : dict
        :func:`_fixed_parents` of the URDF before the fold.
    kept : collection of str
        The link names left after the fold.

    Returns
    -------
    tuple of (str, numpy.ndarray)
        The surviving link and the 4x4 pose of ``name`` in its frame.
    """
    # a link is folded into its fixed parent, up to the one left
    target, offset = name, np.eye(4)
    while target not in kept:
        target, step = up[target]
        offset = step @ offset
    return target, offset


def root_loop_closures(closures, root):
    """The loop-closure config with each ``point`` and ``axis`` in the frame
    of the URDF's root link.

    build() gives them in the frame of the model's base link, named by the
    config's ``frame``; the relay (``loop_closure_relay.py``) reads them in
    the frame its forward kinematics start from, the root.  The two differ
    under a ``world_link:`` root.  The root is no fixed child, so neither a
    fold nor the re-centring of fixed links (:func:`_bake_origins`) moves
    it, and the result holds for the URDF as shipped.  Without ``frame``
    they are taken to be in the root's frame already.

    Parameters
    ----------
    closures : dict
        ``{closures, dependent, independent, frame}`` as build() writes it.
    root : xml.etree.ElementTree.Element
        The ``<robot>`` element, before any fold or re-centring.

    Returns
    -------
    dict
        The config with ``frame`` the root link.

    Raises
    ------
    ValueError
        When ``frame`` names a link the URDF does not have.
    """
    top = urdf_root_link(root)
    frame = closures.get("frame") or top
    poses = urdf_link_world_poses(root)
    if frame not in poses:
        raise ValueError(
            f"loop_closures: frame {frame!r} is no link of the URDF; the "
            "relay cannot place the closures")
    M = np.linalg.inv(np.asarray(poses[top], float)) @ np.asarray(
        poses[frame], float)
    out = []
    for closure in closures.get("closures") or []:
        point = M @ np.append(np.asarray(closure["point"], float), 1.0)
        axis = M[:3, :3] @ np.asarray(closure["axis"], float)
        # + 0.0 writes a rounded -0.0 as 0.0
        out.append(dict(closure,
                        point=[round(float(x), 8) + 0.0 for x in point[:3]],
                        axis=[round(float(x), 8) + 0.0 for x in axis]))
    return dict(closures, closures=out, frame=top)


def fold_loop_closures(closures, links, up, kept):
    """The loop-closure config with each end on the link it is folded into.

    Merging fixed links (the editor's merge fixed links, or the
    ``mass_only:`` fold) drops links a closure end may name; the relay
    (``loop_closure_relay.py``) has to find both ends in the URDF.  A
    closure's ``point`` and ``axis`` are in the root link's frame, which no
    fold moves, so only the link names change.

    Parameters
    ----------
    closures : dict
        ``{closures, dependent, independent}`` as build() writes it.
    links : collection of str
        The link names before the fold.
    up : dict
        :func:`_fixed_parents` of the URDF before the fold.
    kept : collection of str
        The link names left after the fold.

    Returns
    -------
    dict
        The config with ``link_a`` / ``link_b`` naming surviving links.

    Raises
    ------
    ValueError
        When a closure end names a link the URDF does not have.
    """
    out = []
    for i, closure in enumerate(closures.get("closures") or []):
        moved = dict(closure)
        for end in ("link_a", "link_b"):
            name = str(closure.get(end))
            if name not in links:
                raise ValueError(
                    f"loop_closures: closure {i} has {end} {name!r}, which "
                    "the URDF does not have; the relay cannot close the loop "
                    "on it")
            moved[end] = _folded_into(name, up, kept)[0]
        out.append(moved)
    return dict(closures, closures=out)


def fold_gz_sensors(root, entries, fold):
    """Fold the URDF's fixed links, moving the sensors on the links folded
    away onto the links they become part of.

    ``fold`` merges fixed children into their parents (the editor's merge
    fixed links, or the ``mass_only:`` fold), which drops their links.  A
    sensor on one moves onto the surviving ancestor it was folded into, at
    the same place (:func:`move_gz_sensor`), as a build variant moves a
    sensor on a part it folds (:func:`~.variant.variant_gz_sensors`).  A
    contact sensor whose link shares a link with other collisions once
    folded reports only its own link's collisions: they get its link's name
    when they have none.  An IMU the move turns gets a frame link
    ``<name>_frame`` (:func:`place_sensor_frames`).

    Parameters
    ----------
    root : xml.etree.ElementTree.Element
        The ``<robot>`` element, modified in place.
    entries : list of dict
        The ``gazebo_sensors:`` entries; ``link`` is a URDF link name.
    fold : callable
        Zero-argument callable folding ``root`` in place.

    Returns
    -------
    list of dict
        The entries as placed on the folded URDF.

    Raises
    ------
    ValueError
        For a contact sensor on a link with no collision of its own whose
        link is folded or receives others' collisions, or a turned IMU whose
        frame link name is taken.
    """
    from .geometry import set_urdf_origin

    links = {el.get("name"): el for el in root.findall("link")}
    up = _fixed_parents(root)
    own = {name: link.findall("collision") for name, link in links.items()}
    fold()
    kept = {el.get("name"): el for el in root.findall("link")}
    out = []
    for entry in entries or []:
        name = str(entry.get("link"))
        if name not in links:
            out.append(entry)       # _gz_sensor_elements names the mistake
            continue
        target, offset = _folded_into(name, up, kept)
        collisions = None
        mine = own[name]
        shared = ([id(c) for c in kept[target].findall("collision")]
                  != [id(c) for c in mine])
        if entry.get("type") == "contact" and shared \
                and not entry.get("collisions"):
            if not mine:
                raise ValueError(
                    f"gazebo_sensors: contact sensor {entry.get('name')!r} "
                    f"is on {name!r}, which has no collision to report once "
                    f"folded into {target!r}")
            for block in mine:
                if not block.get("name"):
                    block.set("name", name)
            collisions = list(dict.fromkeys(b.get("name") for b in mine))
        moved = move_gz_sensor(entry, target, offset, collisions)
        if target != name and _needs_sensor_frame(moved):
            frame, joint_name = _sensor_frame_names(
                moved, [el.get("name") for el in root.findall("link")],
                [el.get("name") for el in root.findall("joint")])
            pose = moved.pop("pose")
            ET.SubElement(root, "link", name=frame)
            joint = ET.SubElement(root, "joint", name=joint_name,
                                  type="fixed")
            ET.SubElement(joint, "parent", link=target)
            ET.SubElement(joint, "child", link=frame)
            set_urdf_origin(joint, _xyz_rpy_matrix(pose[:3], pose[3:]))
            moved["link"] = frame
        out.append(moved)
    return out


#: children of a ``<gazebo reference>`` block that carry their own
#: ``<pose>`` in the link's frame, so they can follow the link's frame
_GZ_POSED_TAGS = ("sensor", "light", "projector")


def _gz_pose_matrix(pose):
    """The 4x4 of a ``<pose>`` element (``x y z roll pitch yaw`` in the
    frame of its link), or None for one this cannot read (another frame
    named by ``relative_to``, a quaternion, degrees, not six numbers)."""
    if pose is None:
        return np.eye(4)
    if pose.attrib:
        return None
    try:
        values = [float(v) for v in (pose.text or "").split()]
    except ValueError:
        return None
    if len(values) != _GZ_POSE_SIZE:
        return None
    return _xyz_rpy_matrix(values[:3], values[3:])


def move_gazebo_references(root, links, joints, place):
    """Re-point the URDF's ``<gazebo reference>`` blocks, in place, after its
    links were folded or their frames moved.

    ``place(name)`` answers for a link of ``links`` the link it is now part
    of and the 4x4 pose of its old frame in that link's frame (for the fold,
    :func:`_folded_into`; for a re-centred link, itself and ``T(-d)``).  A
    block then names that link, and each posed child (a sensor, light or
    projector) keeps its place in the robot.  What cannot follow is dropped
    with a warning, never left naming nothing: a link property (``<mu1>``,
    ``<material>`` ...) of a link folded away, which would apply to the
    whole link it joined; a pose this cannot read; and a block on a joint
    the fold removed.  A block whose reference named nothing before is the
    URDF's own and is left as it is.

    Parameters
    ----------
    root : xml.etree.ElementTree.Element
        The ``<robot>`` element after the change.
    links, joints : collection of str
        The link and joint names before the change.
    place : callable
        ``place(link name) -> (link name, 4x4)``.
    """
    from .geometry import matrix_to_xyz_rpy

    joints_now = {el.get("name") for el in root.findall("joint")}
    for block in root.findall("gazebo"):
        ref = block.get("reference")
        if ref is None or (ref not in links and ref not in joints):
            continue
        if ref not in links:
            if ref not in joints_now:
                print(f"      WARN: <gazebo reference={ref!r}> dropped: the "
                      "fixed joint it names was folded away")
                root.remove(block)
            continue
        target, M = place(ref)
        moved = not np.allclose(M, np.eye(4), atol=1e-12)
        if target == ref and not moved:
            continue
        for child in list(block):
            if not isinstance(child.tag, str):
                continue                   # a comment
            if child.tag not in _GZ_POSED_TAGS:
                if target != ref:
                    print(f"      WARN: <gazebo reference={ref!r}>: <{child.tag}> "
                          f"dropped: {ref!r} was folded into {target!r}, and "
                          "a property of the link would apply to all of it")
                    block.remove(child)
                continue
            pose = child.find("pose")
            P = _gz_pose_matrix(pose)
            if P is None:
                print(f"      WARN: <gazebo reference={ref!r}>: "
                      f"<{child.tag} name={child.get('name')!r}> dropped: its "
                      f"<pose> cannot be moved with the link's frame")
                block.remove(child)
                continue
            if pose is None:
                pose = ET.Element("pose")
                child.insert(0, pose)
            xyz, rpy = matrix_to_xyz_rpy(M @ P)
            pose.text = f"{fmt_urdf_vec(xyz)} {fmt_urdf_vec(rpy)}"
        if not any(isinstance(c.tag, str) for c in block):
            root.remove(block)
            continue
        block.set("reference", target)


def fold_fixed_links(root, **merge_kwargs):
    """Fold fixed-joint children into their parents, in place, carrying what
    names a folded link with it: skrobot's ``merge_fixed_links`` moves the
    visuals, collisions and inertials, and the ``<gazebo reference>`` blocks
    follow (:func:`move_gazebo_references`).

    Every fold of a URDF goes through here (the export's merge fixed links
    and mass-only links, the editor's rendered and merged URDF, a CAD
    build's lumped links), so none leaves a block naming a link that is gone.

    Parameters
    ----------
    root : xml.etree.ElementTree.Element
        The ``<robot>`` element, modified in place.
    **merge_kwargs
        Passed to ``merge_fixed_links`` (``keep_frames``, ``force_merge``,
        ``only``).

    Returns
    -------
    int
        How many links were folded away.
    """
    from skrobot.urdf import merge_fixed_links

    links = {el.get("name") for el in root.findall("link")}
    joints = {el.get("name") for el in root.findall("joint")}
    up = _fixed_parents(root)
    merged = merge_fixed_links(root, **merge_kwargs)
    kept = {el.get("name") for el in root.findall("link")}
    move_gazebo_references(root, links, joints,
                           lambda name: _folded_into(name, up, kept))
    return merged


def _xyz_rpy_matrix(xyz, rpy):
    from skrobot.coordinates.math import rpy2homogeneous

    M = rpy2homogeneous(*[float(v) for v in rpy])
    M[:3, 3] = [float(v) for v in xyz]
    return M


def _translation(d):
    """The 4x4 translation by ``d``."""
    M = np.eye(4)
    M[:3, 3] = d
    return M


def _rotation_angle(rpy):
    """The angle (rad) the rotation of ``rpy`` turns by."""
    import numpy as np

    R = _xyz_rpy_matrix([0.0, 0.0, 0.0], rpy)[:3, :3]
    return float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))


def _shift_gz_placements(placements, entries, shifts):
    """Keep each sensor where it was when the package re-centres its link.

    A re-centred link's frame moves by ``d`` (see :func:`_bake_origins`); a
    sensor on it gets the pose ``T(-d) @ pose`` in the new frame, so it
    measures at the same place in the robot."""
    import numpy as np

    from .geometry import matrix_to_xyz_rpy, urdf_origin_matrix

    out = dict(placements)
    for entry in entries or []:
        d = shifts.get(str(entry.get("link")))
        if d is None:
            continue
        name = str(entry["name"])
        placement = dict(out.get(name) or {"pose": None, "collisions": None})
        pose = placement.get("pose") or [0.0] * _GZ_POSE_SIZE
        el = ET.Element("origin", xyz=" ".join(map(str, pose[:3])),
                        rpy=" ".join(map(str, pose[3:])))
        moved = np.eye(4)
        moved[:3, 3] = -np.asarray(d, float)
        xyz, rpy = matrix_to_xyz_rpy(moved @ urdf_origin_matrix(el))
        placement["pose"] = [float(v) for v in (*xyz, *rpy)]
        out[name] = placement
    return out


def gz_sensor_placements(entries):
    """``{sensor name: {"pose": [6] or None, "collisions": [...] or None}}``
    for the joint config's ``gazebo_sensors:`` list (validated as by
    :func:`gz_sensors_from_config`)."""
    return {str(entry["name"]): _gz_placement(entry, f"gazebo_sensors[{i}]")
            for i, entry in enumerate(entries or [])}


def _read_gz_sensors(pkg_dir):
    """The ``gazebo_sensors:`` entries build() persisted beside the package,
    or ``[]`` when there is no sidecar."""
    side = os.path.join(pkg_dir, GZ_SENSORS_SIDECAR)
    if not os.path.isfile(side):
        return []
    import yaml
    with open(side, encoding="utf-8") as f:
        return yaml.safe_load(f) or []


def _gz_sensor_elements(urdf_text, sensors, placements=None,
                        prefix="${prefix}"):
    """``<gazebo>`` sensor blocks (and their system plugins) for the ros2_control
    xacro macro, every link name ``prefix``-ed as the robot macro writes it
    (``""`` for a ros2_control xacro that is no macro).

    Gazebo's collision names follow the link and joint names, and the macro
    hangs the robot from a ``world`` link, so they are worked out on a copy
    of the URDF renamed and hung the same way.

    ``placements`` (:func:`gz_sensor_placements`) adds each sensor's
    ``<pose>`` in its link's frame and narrows a contact sensor to the
    collisions of the link whose URDF ``name`` it lists."""
    from skrobot.urdf.ros_config import build_gz_sensor_elements

    src = ET.fromstring(urdf_text)
    links = [el.get("name") for el in src.findall("link")]
    for sensor in sensors:
        if sensor.link not in links:
            raise ValueError(
                f"gazebo_sensors: {sensor.name!r} is on link {sensor.link!r}, "
                f"which the exported URDF does not have; its links are "
                f"{sorted(links)}")
    pre = prefix
    renamed = ET.Element("robot", attrib={"name": src.get("name", "robot")})
    ET.SubElement(renamed, "link", attrib={"name": "world"})
    children = {j.find("child").get("link") for j in src.findall("joint")}
    root_link = next(n for n in links if n not in children)
    hang = ET.SubElement(renamed, "joint", attrib={
        "name": f"world_to_{pre}{root_link}_joint", "type": "fixed"})
    ET.SubElement(hang, "parent", attrib={"link": "world"})
    ET.SubElement(hang, "child", attrib={"link": pre + root_link})
    for el in src:
        if el.tag not in ("link", "joint", "gazebo"):
            continue
        el = copy.deepcopy(el)
        if el.tag == "gazebo":
            if el.get("reference"):
                el.set("reference", pre + el.get("reference"))
        else:
            el.set("name", pre + el.get("name"))
            for end in ("parent", "child"):
                node = el.find(end)
                if node is not None:
                    node.set("link", pre + node.get("link"))
        renamed.append(el)
    elements = build_gz_sensor_elements(
        renamed, [dataclasses.replace(s, link=pre + s.link) for s in sensors])
    for sensor, gazebo in zip(sensors, elements):
        _place_gz_sensor(gazebo.find("sensor"), sensor, renamed,
                         pre + sensor.link, (placements or {}).get(sensor.name))
    return elements


_GZ_LUMP = "_fixed_joint_lump__"
_XACRO_PREFIX = "${prefix}"


def _gz_collision_name(target, name):
    """The name Gazebo gives a collision of the ``${prefix}``-ed link
    ``target``, from skrobot's ``gz_collision_names`` ``name`` for it.

    SDFormat's URDF parser (``CreateCollisions`` / ``CreateCollision`` in
    ``parser_urdf.cc``) names the n-th collision of a merged link
    ``<base>_collision`` (``_<n>`` added for n above 0), ``<base>`` being the
    URDF collision's name or the link it came from, and puts
    ``<link>_fixed_joint_lump__`` in front only when that name does not
    already start with the link's name.  ``gz_collision_names`` always puts
    it there, so a folded part whose name starts with the link's (what a
    build variant gives) is reported under a name Gazebo never creates.

    The link's name is only known once the macro's ``prefix`` is, so a name
    that starts with the unprefixed link name becomes a xacro expression
    making the same test.  Without the prefix (a xacro that is no macro)
    the test is made here.

    Parameters
    ----------
    target : str
        The merged link, ``${prefix}<link>`` or ``<link>``.
    name : str
        ``gz_collision_names``' name of one of its collisions.

    Returns
    -------
    str
        The collision's Gazebo name, possibly a ``${...}`` xacro expression.
    """
    lump = target + _GZ_LUMP
    if not name.startswith(lump):
        return name
    base = name[len(lump):]
    if not target.startswith(_XACRO_PREFIX):
        # no macro, so no ``prefix`` to evaluate: the link's name is known
        return base if base.startswith(target) else name
    bare = target[len(_XACRO_PREFIX):]
    if not base.startswith(bare):
        return name
    lumped = bare + _GZ_LUMP + base
    return (f"${{{base!r} if {base!r}.startswith(prefix + {bare!r}) "
            f"else prefix + {lumped!r}}}")


def _place_gz_sensor(element, sensor, robot, link, placement):
    """Add ``placement``'s pose to the ``<sensor>`` element and narrow its
    contact collisions to the listed ones; ValueError naming the sensor when
    none of them is on ``link``."""
    from skrobot.urdf.ros_config import gz_collision_names, gz_lumped_link

    if not placement:
        return
    if placement.get("pose") is not None:
        pose = ET.Element("pose")
        pose.text = " ".join(f"{v:.9g}" for v in placement["pose"])
        element.insert(0, pose)
    wanted = placement.get("collisions")
    if not wanted:
        return
    link_el = next(el for el in robot.findall("link") if el.get("name") == link)
    named = [c.get("name") for c in link_el.findall("collision")]
    target = gz_lumped_link(robot, link)
    gz_names = [_gz_collision_name(target, name)
                for name in gz_collision_names(robot, link)]
    chosen = [gz for gz, given in zip(gz_names, named) if given in wanted]
    if not chosen:
        raise ValueError(
            f"gazebo_sensors: contact sensor {sensor.name!r} reports the "
            f"collisions {wanted} of link {sensor.link!r}, which has none "
            f"of them (its collisions are named {named})")
    contact = element.find("contact")
    topic = contact.find("topic")
    for old in contact.findall("collision"):
        contact.remove(old)
    for i, name in enumerate(chosen):
        col = ET.Element("collision")
        col.text = name
        contact.insert(i, col)
    if topic is not None:
        contact.remove(topic)
        contact.append(topic)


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
    gz_ros2_control system plugin in the ros2_control xacro; the robot is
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
            controllers=spawn,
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

# extensions we convert; anything else (already .dae/.stl, abs URLs) is left alone
# source mesh formats we can load + reconvert: CAD output (.3dxml mm, .glb m)
# plus the common URDF mesh formats (.stl/.dae/.obj, already in metres), so a
# URDF opened for re-export ships as a normal <name>_description package too.
_CONVERTIBLE = (".3dxml", ".glb", ".stl", ".dae", ".obj")


def _load_mesh_metres(src):
    """Load a mesh (``.3dxml`` is mm, everything else is already metres), flatten
    any scene to a single geometry, and return it pinned to metres."""
    return _decode_mesh_metres(src)[0]


class MeshScaleError(ValueError):
    """A URDF ``<mesh scale>`` that is not three finite, nonzero numbers."""


def mesh_scale(mesh_el):
    """The ``scale`` of a URDF ``<mesh>`` element: three floats, or ``None``
    when it is absent or ``1 1 1``.

    The shape of a ``<mesh>`` is its file's vertices (metres) times this
    scale, then its block's ``<origin>`` (:func:`mesh_element_matrix`); every
    reader of an element's mesh asks here.

    Raises
    ------
    MeshScaleError
        When the attribute is not three finite numbers, or one is zero (the
        mesh would be flattened and its inverse is needed to keep it in the
        URDF).
    """
    import math
    text = mesh_el.get("scale")
    if text is None:
        return None
    where = f"(<mesh filename={mesh_el.get('filename')!r}>)"
    try:
        scale = tuple(float(x) for x in text.split())
    except ValueError:
        scale = ()
    if len(scale) != 3 or not all(math.isfinite(v) for v in scale):
        raise MeshScaleError(f"mesh scale must have three finite components, "
                             f"got {text!r} {where}")
    if any(v == 0 for v in scale):
        raise MeshScaleError(f"mesh scale must be nonzero on every axis, "
                             f"got {text!r} {where}")
    return None if scale == (1.0, 1.0, 1.0) else scale


def mesh_element_matrix(mesh_el, placement):
    """4x4 that takes a ``<mesh>`` element's file vertices (metres) to where
    ``placement`` (its block's ``<origin>``, or a baked one) puts them:
    ``placement @ diag(scale)``.  A negative scale mirrors; trimesh turns
    the faces back outward when it applies such a matrix."""
    import numpy as np
    placement = np.asarray(placement, float)
    scale = mesh_scale(mesh_el)
    if scale is None:
        return placement
    return placement @ np.diag([*scale, 1.0])


def apply_mesh_scale(mesh, scale):
    """``mesh`` (changed in place) times a :func:`mesh_scale`; ``None``
    leaves it as it is."""
    if scale is not None:
        import numpy as np
        mesh.apply_transform(np.diag([*map(float, scale), 1.0]))
    return mesh


def scaled_mesh_metres(src, scale):
    """The mesh file ``src`` in metres times ``scale`` (:func:`mesh_scale`):
    the shape a ``<mesh>`` element has before its ``<origin>``.  A new mesh
    each call."""
    return apply_mesh_scale(_load_mesh_metres(src), scale)


# Meshes decoded inside shared_meshes(): (abspath, size, mtime) -> what
# _decode_mesh_metres returned.  A build reads each source in several places
# (the dropped-geometry check, the RViz view, the origin baking, the
# conversion), and decoding it again for each was most of a large build.
_shared_decoded = {}
_shared_depth = 0
_shared_guard = threading.Lock()


@contextlib.contextmanager
def shared_meshes():
    """Within this block :func:`shared_mesh_metres` decodes each mesh file once
    and hands every later caller the same mesh; the meshes are dropped when
    the outermost block ends."""
    global _shared_depth
    with _shared_guard:
        _shared_depth += 1
    try:
        yield
    finally:
        with _shared_guard:
            _shared_depth -= 1
            if not _shared_depth:
                _shared_decoded.clear()


def _shared_key(src):
    st = os.stat(src)
    return os.path.abspath(src), st.st_size, st.st_mtime_ns


def shared_mesh_metres(src):
    """``(mesh, plain)`` of :func:`_decode_mesh_metres`, decoded once inside
    :func:`shared_meshes` (outside it, every call decodes).  The mesh is
    shared by every caller: read it or ``copy()`` it, never change it."""
    if not _shared_depth:
        return _decode_mesh_metres(src)
    key = _shared_key(src)
    decoded = _shared_decoded.get(key)
    if decoded is None:
        decoded = _shared_decoded[key] = _decode_mesh_metres(src)
    return decoded


def shared_trimesh_load(path):
    """``trimesh.load(path, force="mesh")``, loaded once inside
    :func:`shared_meshes` like :func:`shared_mesh_metres`: never change it."""
    import trimesh

    if not _shared_depth:
        return trimesh.load(path, force="mesh")
    key = ("trimesh.load", *_shared_key(path))
    mesh = _shared_decoded.get(key)
    if mesh is None:
        mesh = _shared_decoded[key] = trimesh.load(path, force="mesh")
    return mesh


def share_mesh(src, decoded):
    """Keep ``decoded`` (``_decode_mesh_metres(src)`` run elsewhere, e.g. in
    a worker process) for the callers of :func:`shared_mesh_metres`."""
    if _shared_depth:
        _shared_decoded.setdefault(_shared_key(src), decoded)


def _decode_mesh_metres(src):
    """``(mesh, plain)``: the mesh :func:`_load_mesh_metres` returns, and
    whether it was loaded from the file as it is -- False when the texture
    images of a ``.3dxml`` were dropped first."""
    import trimesh

    loaded = None
    if str(src).lower().endswith(".3dxml"):
        # without its texture images, or trimesh may drop every face colour of
        # a part with a textured face (see textures.colour_only_3dxml); the
        # images are read from the original file by the glb writer
        from . import textures as _textures
        plain = _textures.colour_only_3dxml(src)
        if plain is not None:
            loaded = trimesh.load(plain, file_type="3dxml")
    loaded_plain = loaded is None
    if loaded is None:
        loaded = trimesh.load(src)
    if isinstance(loaded, trimesh.Scene):
        # to_geometry() is trimesh's current single-mesh flatten; fall back to
        # the older dump() on versions that predate it
        if hasattr(loaded, "to_geometry"):
            mesh = loaded.to_geometry()
        elif hasattr(loaded, "to_mesh"):
            mesh = loaded.to_mesh()
        else:
            mesh = loaded.dump(concatenate=True)
    else:
        mesh = loaded
    return mesh_to_metres(mesh, src), loaded_plain


def _hex_to_rgba(hex_color):
    """``'#RRGGBB'`` / ``'#RRGGBBAA'`` (the leading ``#`` optional) -> a uint8
    ``[R, G, B, A]`` numpy array, or ``None`` for a missing/malformed value."""
    if not hex_color:
        return None
    import numpy as np

    h = str(hex_color).strip().lstrip("#")
    if len(h) == 6:
        h += "ff"
    if len(h) != 8:
        return None
    try:
        return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4, 6)],
                        dtype=np.uint8)
    except ValueError:
        return None


def _first_entry(entries, keys):
    """The first set value of ``entries`` (a ``colors:`` / ``materials:``
    mapping) under ``keys``, or None.

    Parameters
    ----------
    entries : dict
    keys : list of str
        Most specific first.

    Returns
    -------
    object or None
    """
    for key in keys:
        value = entries.get(key)
        if value:
            return value
    return None


def _drop_baked_material(block, named_materials):
    """Drop the ``<material>`` of an OBJ ``<visual>`` whose colour went to the MTL.

    A ``<texture>`` is not baked, so it stays: an inline ``<material>`` with
    one keeps the element and loses only its ``<color>``, and a name-only
    reference to a definition with one is kept as it is.

    Parameters
    ----------
    block : xml.etree.ElementTree.Element
        The ``<visual>`` element.
    named_materials : dict
        Root-level ``<material>`` definitions by name.
    """
    material = block.find("material")
    if material is None:
        return
    if material.find("texture") is not None:
        for color in material.findall("color"):
            material.remove(color)
        return
    definition = named_materials.get(material.get("name")) if not len(material) else None
    if definition is not None and definition.find("texture") is not None:
        return
    block.remove(material)


def _material_hex(block, named_materials=None):
    """The ``<material><color rgba>`` of a URDF ``<visual>`` as ``'#RRGGBBAA'``,
    or ``None`` when the block has none. Resolve named colours when a material
    lookup is provided. graph.json's per-part ``color`` reaches
    the export this way: the build writes it as that material."""
    material = block.find("material")
    if material is None:
        return None
    color = material.find("color")
    if color is None and named_materials:
        definition = named_materials.get(material.get("name"))
        if definition is not None:
            color = definition.find("color")
    if color is None or not color.get("rgba"):
        return None
    try:
        vals = [float(v) for v in color.get("rgba").split()]
    except ValueError:
        return None
    if len(vals) != 4:
        return None
    return "#" + "".join(f"{round(max(0.0, min(1.0, v)) * 255):02x}"
                         for v in vals)


def _apply_uniform_color(mesh, hex_color):
    """Repaint every face of ``mesh`` one solid colour (dropping any original
    texture/material), so a per-link override wins in every output format.  A
    falsy/invalid ``hex_color`` leaves the mesh untouched."""
    rgba = _hex_to_rgba(hex_color)
    if rgba is None:
        return mesh
    import numpy as np
    import trimesh

    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh, face_colors=np.tile(rgba, (len(mesh.faces), 1)))
    return mesh


def _baked(mesh, transform):
    """Apply a 4x4 ``<origin>`` transform into the mesh vertices (so the URDF
    origin can be set to identity -- what MuJoCo wants)."""
    if transform is not None:
        import numpy as np
        mesh.apply_transform(np.asarray(transform, float))
    return mesh


def _dae_z_up(data):
    """Patch the trimesh COLLADA asset without reserializing the mesh."""
    before, asset_start, rest = data.partition(b"<asset>")
    asset, asset_end, after = rest.partition(b"</asset>")
    asset, count = re.subn(rb"(<up_axis>)[XYZ]_UP(</up_axis>)",
                           rb"\g<1>Z_UP\2", asset)
    if not asset_start or not asset_end or count != 1:
        raise ValueError("Expected one up_axis in the trimesh COLLADA asset")
    return before + asset_start + asset + asset_end + after


def _mesh_to_dae_bytes(src, color=None, transform=None, mesh=None, pbr=None):
    """COLLADA (.dae) bytes in metres, with colours baked into materials.
    ``color`` (``'#RRGGBB'``) overrides the mesh's own colours; ``transform``
    (4x4) is baked into the vertices so the URDF origin can be zeroed.  ``mesh``
    (a preloaded, OWNED-and-mutable trimesh) skips the per-call ``trimesh.load``
    so one source loaded once can feed several conversions."""
    m = mesh if mesh is not None else _load_mesh_metres(src)
    meshes = _collada_meshes(_apply_uniform_color(_baked(m, transform), color))
    if len(meshes) == 1:
        data = meshes[0].export(file_type="dae")
    else:
        from trimesh.exchange.dae import export_collada
        data = export_collada(meshes)
    return _dae_z_up(data)


def _mesh_to_stl_bytes(src, color=None, transform=None, mesh=None, pbr=None):
    """STL bytes in metres (colour is dropped -- collision geometry needs none,
    so ``color`` is accepted for a uniform converter signature but ignored).
    ``transform`` (4x4) is baked into the vertices.  ``mesh`` (preloaded) skips
    the per-call ``trimesh.load``."""
    m = mesh if mesh is not None else _load_mesh_metres(src)
    return _baked(m, transform).export(file_type="stl")


def _mesh_to_glb_bytes(src, color=None, transform=None, mesh=None, pbr=None):
    """GLB bytes in metres, keeping the original material/texture (for
    three.js / skrobot / Isaac Sim consumers, not RViz).  ``color``
    (``'#RRGGBB'``) overrides the mesh's own colours; ``transform`` (4x4) is
    baked in.  ``mesh`` (preloaded) skips the per-call ``trimesh.load``.

    ``pbr`` -- ``{"metallic", "roughness"[, "preset"]}`` from
    :func:`pbr.resolve` -- turns the mesh into one primitive per colour, each
    with a glTF PBR material (``baseColorFactor`` = that colour, the given
    metallic / roughness), so every loader keeps both the colours and the
    finish; see :func:`pbr.glb_with_materials`.  Without it the file carries
    vertex colours and no material (which the glTF spec renders as a fully
    rough metal).

    Faces textured in SolidWorks (a ``.3dxml`` source, no ``color`` override)
    keep their image: they become primitives with a ``baseColorTexture`` and the
    part's finish (``pbr``, or the ``default`` preset when none is given) --
    see :mod:`sw2robot.exporter.textures`."""
    m = mesh if mesh is not None else _load_mesh_metres(src)
    textured = []
    if color is None and str(src).lower().endswith(".3dxml"):
        from . import textures as _textures
        patches = _textures.read_3dxml_textures(src)
        if patches:
            m, textured = _textures.split_textured(m, patches)
            for piece in textured:
                _baked(piece, transform)
    if m is not None:
        m = _apply_uniform_color(_baked(m, transform), color)
    if textured:
        finish = pbr or _pbr.resolve()
        return _pbr.glb_with_materials(m, finish["metallic"], finish["roughness"],
                                       name=finish.get("preset"), textured=textured)
    if pbr:
        return _pbr.glb_with_materials(m, pbr["metallic"], pbr["roughness"],
                                       name=pbr.get("preset"))
    return m.export(file_type="glb")


def _obj_num(value, digits):
    """``value`` in fixed point with at most ``digits`` decimals, trailing
    zeros dropped and no ``-0`` (so equal geometry gives equal bytes)."""
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _obj_material_name(stem, rgba):
    """``<stem>_<RRGGBB>`` plus ``_a<alpha percent>`` when not opaque."""
    r, g, b, a = (int(c) for c in rgba)
    name = f"{stem}_{r:02X}{g:02X}{b:02X}"
    if a < 255:
        name += f"_a{round(a * 100 / 255)}"
    return name


def _mesh_to_obj_files(src, color=None, transform=None, mesh=None, pbr=None,
                       stem="mesh"):
    """``(obj_bytes, mtl_bytes)`` in metres: one MTL material per face colour.

    The OBJ starts with ``mtllib <stem>.mtl`` and lists its faces grouped by
    colour, one ``usemtl`` each; the MTL names every material
    ``<stem>_<RRGGBB>[_a<pct>]``, so two meshes never share a material name or
    an MTL file.  Each material writes ``Ka`` = ``Kd`` (sRGB, 0-1), ``Ks 0 0 0``
    / ``Ns 0`` (an appearance carries no usable specular term, see
    :mod:`sw2robot.exporter.pbr`), ``d`` = alpha and ``illum 1``.  A mesh with no
    colour gets the default visual grey.  Both files are UTF-8 with LF and the
    same geometry always gives the same bytes.

    trimesh's own OBJ export is not used: it writes vertex colours and no MTL,
    which most simulators ignore.  ``color`` / ``transform`` / ``mesh`` / ``pbr``
    are as in :func:`_mesh_to_dae_bytes` (``pbr`` is ignored)."""
    m = mesh if mesh is not None else _load_mesh_metres(src)
    m = _apply_uniform_color(_baked(m, transform), color)
    rgba = _face_rgba(m)
    if rgba is None or len(rgba) != len(m.faces):
        rgba = np.tile(np.array(_DEFAULT_VISUAL_RGBA, np.uint8),
                       (len(m.faces), 1))
    colours, inverse = np.unique(rgba, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)

    obj = [f"mtllib {stem}.mtl"]
    obj += ["v " + " ".join(_obj_num(float(x), 9) for x in v)
            for v in m.vertices]
    obj += ["vn " + " ".join(_obj_num(float(x), 6) for x in n)
            for n in m.vertex_normals]
    mtl = []
    names = set()
    for i, colour in enumerate(colours):
        name, n = _obj_material_name(stem, colour), 1
        while name in names:           # two alphas rounding to one percent
            n += 1
            name = f"{_obj_material_name(stem, colour)}_{n}"
        names.add(name)
        obj.append(f"usemtl {name}")
        for face in m.faces[inverse == i]:
            obj.append("f " + " ".join(f"{k + 1}//{k + 1}" for k in face))
        kd = " ".join(_obj_num(c / 255.0, 6) for c in colour[:3])
        mtl += [f"newmtl {name}", f"Ka {kd}", f"Kd {kd}", "Ks 0 0 0", "Ns 0",
                f"d {_obj_num(colour[3] / 255.0, 6)}", "illum 1", ""]
    return (("\n".join(obj) + "\n").encode("utf-8"),
            "\n".join(mtl).encode("utf-8"))


_CONVERT = {"dae": _mesh_to_dae_bytes, "stl": _mesh_to_stl_bytes,
            "glb": _mesh_to_glb_bytes, "obj": _mesh_to_obj_files}


def _convert_link_mesh(cache, parts, fmt, stem, check_cancel):
    """Put the placed parts into one file while keeping their mesh colours."""
    import trimesh

    scene = trimesh.Scene() if fmt == "glb" else None
    meshes = []
    for src, transform, color, pbr in parts:
        check_cancel()
        if scene is not None:
            data = cache.convert(src, fmt, color, transform, pbr=pbr)
            part_scene = trimesh.load_scene(io.BytesIO(data), file_type="glb")
            for node in part_scene.graph.nodes_geometry:
                matrix, geometry = part_scene.graph[node]
                scene.add_geometry(part_scene.geometry[geometry], transform=matrix)
        else:
            mesh = _baked(cache.copy(src), transform)
            if fmt != "stl":
                mesh = _apply_uniform_color(mesh, color)
                rgba = _face_rgba(mesh)
                mesh.visual.face_colors = rgba if rgba is not None else np.tile(
                    _DEFAULT_VISUAL_RGBA, (len(mesh.faces), 1))
            meshes.append(mesh)
    if scene is not None:
        return scene.export(file_type="glb")
    kwargs = {"stem": stem} if fmt == "obj" else {}
    return _CONVERT[fmt](None, mesh=trimesh.util.concatenate(meshes), **kwargs)


def _output_names(name, fmt):
    """The file names one converted mesh ``name`` occupies: an obj also
    takes ``<stem>.mtl`` beside it."""
    if fmt == "obj":
        return [name, name.rsplit(".", 1)[0] + ".mtl"]
    return [name]

# default: <visual> as colour COLLADA, <collision> as plain STL (the ROS split)
_CTX_FMT = (("visual", "dae"), ("collision", "stl"))
# a uniform GLB variant (both contexts) for native-mesh / three.js consumers
GLB_CTX_FMT = (("visual", "glb"), ("collision", "glb"))
# OBJ + MTL in both contexts: the coloured format MuJoCo, Drake, Isaac Sim's
# URDF importer and assimp-based viewers all read
OBJ_CTX_FMT = (("visual", "obj"), ("collision", "obj"))
#: turns a link frame's Z-up vertices to glTF's Y up (-90 deg about X):
#: (x, y, z) -> (x, z, -y), what a loader that turns glTF from Y up to Z up
#: undoes (see ``glb_up`` in :func:`build_ros_description`)
#: the ``glb_up`` choices
GLB_UP_AXES = ("z", "y")
GLB_Z_TO_Y_UP = np.array([[1.0, 0.0, 0.0, 0.0],
                          [0.0, 0.0, 1.0, 0.0],
                          [0.0, -1.0, 0.0, 0.0],
                          [0.0, 0.0, 0.0, 1.0]])
# Isaac Sim: PBR .glb visuals (consumed by scikit-robot urdf_to_usd; Isaac Sim 6.0
# own URDF importer drops glb materials), plain .stl collision
ISAAC_CTX_FMT = (("visual", "glb"), ("collision", "stl"))
#: how ``<mesh filename>`` is written: ``package`` (``package://<pkg>/...``,
#: ROS) or ``relative`` (``../<mesh_dir>/...`` from the URDF file, what Isaac
#: Sim's importer and most non-ROS loaders resolve without a package path)
URL_STYLES = ("package", "relative")


# ----------------------------------------------------------- mesh cache + reuse
# The slow part of an export is per-source mesh work: trimesh's load (a 3DXML is
# a zipped XML the loader parses) plus the format conversion.  Two things speed
# it up, both here: (1) load each source ONCE and reuse it (a 'copy()' costs ~ms
# vs the ~100-200ms load -- the same source feeds the size measurement, the
# visual .dae and the collision .stl); (2) disk-cache the converted bytes + the
# geometry measurements keyed by source CONTENT, so a re-export (ros.zip then
# ros2.zip, or the same model again) skips trimesh entirely.
#
# NB the mesh path is deliberately SERIAL: trimesh's 3DXML loader and the
# COLLADA exporter are pure-Python (GIL-bound), so a thread pool over them only
# oversubscribes and runs ~2x SLOWER (measured).  CoACD below is different (a
# compiled lib that releases the GIL) and IS parallelised.

def _pool_workers(n_items, max_workers=None):
    """Worker count for a CoACD pool over ``n_items``: ``cpu_count - 2`` (capped
    at 8, floored at 1), never more than the work available."""
    cap = max_workers or min(8, max(1, (os.cpu_count() or 2) - 2))
    return max(1, min(cap, n_items))


def _parallel_cancellable(func, items, should_cancel=None, max_workers=None):
    """Concurrent fan-out (thread pool) for GIL-releasing work (CoACD /
    primitive fitting).  ``func`` MUST NOT raise (catch + return a sentinel);
    results are not collected.

    Without ``should_cancel`` it simply runs every item and returns.  With one,
    it returns promptly -- raising :class:`ExportCancelled` within ~0.2 s once
    ``should_cancel`` turns true -- WITHOUT waiting for the tasks already
    running (they finish in the background, since a CoACD part can't be
    interrupted mid-run; its result is just cached), and drops the not-yet-
    started ones."""
    items = list(items)
    if not items:
        return
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    ex = ThreadPoolExecutor(max_workers=_pool_workers(len(items), max_workers))
    pending = {ex.submit(func, x) for x in items}
    try:
        while pending:
            if should_cancel and should_cancel():
                raise ExportCancelled()
            _done, pending = wait(pending, timeout=0.2,
                                  return_when=FIRST_COMPLETED)
    finally:
        # don't block on in-flight tasks when cancelling; drop unstarted ones
        ex.shutdown(wait=False, cancel_futures=True)


# bump when the converted-bytes / measurement cache layout changes (stale caches
# under a previous version are then ignored rather than mis-read)
# -- v2: glb visuals carry per-colour PBR materials instead of COLOR_0
# -- v3: faces textured in SolidWorks keep their image in the glb
# -- v4: a part with textured faces keeps its other faces' colours
# -- v5: a mesh with no colour gets the default grey in a dae, not black
# -- v6: obj entries are an .obj + .mtl pair keyed by the output stem
# -- v7: DAE assets declare the Z-up orientation of their link-frame vertices
_MESH_CACHE_VERSION = 7


class _MeshCache:
    """Per-export mesh cache: load each source's trimesh ONCE (the dominant
    cost), hand out cheap mutable copies for conversion, and disk-cache both the
    converted bytes and the geometry measurements (keyed by source CONTENT) under
    ``cache_dir`` so a re-export of an unchanged model needs no trimesh at all.
    Used serially within one export (the mesh path is GIL-bound, see above)."""

    def __init__(self, cache_dir):
        self._cache_dir = cache_dir
        self._meshes = {}          # abspath -> trimesh (in-memory, load-once)
        self._shas = {}            # abspath -> source content sha1 (read-once)

    def sha(self, src):
        """The source file's content sha1 (memoised) -- the disk-cache key, so an
        edited mesh invalidates its cache while a moved/renamed one still hits."""
        key = os.path.abspath(src)
        h = self._shas.get(key)
        if h is None:
            with open(src, "rb") as f:
                h = hashlib.sha1(f.read()).hexdigest()
            self._shas[key] = h
        return h

    def _ensure(self, src):
        key = os.path.abspath(src)
        m = self._meshes.get(key)
        if m is None:
            m = self._meshes[key] = shared_mesh_metres(src)[0]
        return m

    def copy(self, src):
        """An independent, mutable copy of the source mesh (each conversion bakes
        a different colour/transform, so they cannot share one object)."""
        return self._ensure(src).copy()

    def measure(self, src, scale=None):
        """``(size, centroid)`` -- ``size`` = bounding-box diagonal in metres,
        ``centroid`` a 3-vector -- of the source mesh times ``scale`` (a
        :func:`mesh_scale`), disk-cached by source content so a re-export's
        origin baking needs no trimesh load.  ``None`` if the mesh won't load."""
        import numpy as np
        scaled = "" if scale is None else hashlib.sha1(
            json.dumps([float(v) for v in scale]).encode()).hexdigest()[:12]
        path = os.path.join(
            self._cache_dir,
            f"{self.sha(src)}{'.' + scaled if scaled else ''}"
            f".measure{_MESH_CACHE_VERSION}.json")

        def read(p):
            try:
                with open(p) as f:
                    d = json.load(f)
                return float(d[0]), np.asarray(d[1:4], float)
            except (OSError, ValueError, IndexError, TypeError):
                return None

        made = []

        def write(tmp):
            m = self._ensure(src)
            if scale is not None:
                m = apply_mesh_scale(m.copy(), scale)
            made.append((float(np.linalg.norm(m.extents)),
                         np.asarray(m.centroid, float)))
            size, centroid = made[0]
            write_bytes(tmp, json.dumps([size, *centroid.tolist()])
                        .encode("utf-8"))

        try:
            make_once(path, write, fresh=lambda p: read(p) is not None)
        except OSError:
            if not made:
                return None
        except Exception:
            # the mesh won't load (trimesh raises many kinds): it is measured
            # as absent here, and its conversion reports the failure
            return None
        if made:
            return made[0]
        return read(path)

    def convert(self, src, fmt, color, transform, pbr=None, stem=None):
        """Converted mesh bytes (``_CONVERT[fmt]``), disk-cached by source content
        + conversion params so a re-export skips the trimesh re-conversion.

        ``obj`` returns ``(obj_bytes, mtl_bytes)``; its files name the MTL and
        the materials after ``stem`` (the output file stem), so ``stem`` is part
        of the cache key and both files are cached."""
        tkey = None if transform is None else tuple(
            round(float(x), 7) for x in transform.flatten())
        pkey = None if not pbr else [pbr["metallic"], pbr["roughness"],
                                     pbr.get("preset")]
        h = hashlib.sha1(self.sha(src).encode())
        h.update(json.dumps([fmt, color, tkey, pkey, _MESH_CACHE_VERSION]
                            + ([stem] if fmt == "obj" else []),
                            sort_keys=True).encode())
        base = os.path.join(self._cache_dir, h.hexdigest()[:16])
        exts = (".obj", ".mtl") if fmt == "obj" else (f".{fmt}",)

        def read():
            try:
                parts = []
                for ext in exts:
                    with open(base + ext, "rb") as f:
                        parts.append(f.read())
                return tuple(parts) if fmt == "obj" else parts[0]
            except OSError:
                return None

        cached = read()
        if cached is not None:
            return cached
        made = []

        def converted():
            if not made:
                kwargs = {"stem": stem} if fmt == "obj" else {}
                made.append(_CONVERT[fmt](
                    src, color=color, transform=transform,
                    mesh=self.copy(src), pbr=pbr, **kwargs))
            return made[0]

        # each file is made once: a thread asking for the same conversion
        # waits for the first and reads its files
        try:
            for i, ext in enumerate(exts):
                make_once(base + ext, lambda tmp, i=i: write_bytes(
                    tmp, converted()[i] if fmt == "obj" else converted()))
        except OSError:
            pass
        if made:
            return made[0]
        cached = read()
        return cached if cached is not None else converted()


# ----------------------------------------------------- CoACD collision meshes
# Optionally replace each <collision>'s single (concave) mesh with a set of
# convex parts via CoACD (approximate convex decomposition).  Convex collision
# geometry is what physics engines (Gazebo/Bullet/MuJoCo) actually want; reusing
# the visual mesh works but is slow and can mis-collide on concave shapes.
#
# CoACD is an OPTIONAL dependency (the `coacd` extra) and decomposition is slow
# (tens of seconds per link), so this is opt-in and the result is cached on disk
# keyed by the source mesh content + parameters -- a re-export is then instant.
#
# The quality presets are skrobot's ``COACD_PRESETS``: measured on the
# feetech_hand parts, 'balanced' costs ~8-60 s per part and 'fine' several times
# that in exchange for a tighter fit.

# bump when the decomposition output format changes so stale caches are ignored
_COACD_CACHE_VERSION = 1

def _coacd_part_stls(src, quality, cache_dir, overrides=None, scale=None):
    """``[stl_bytes, ...]`` -- the source mesh ``src`` times ``scale`` (a
    :func:`mesh_scale`) decomposed into convex collision parts (each a
    watertight STL in metres) per the ``quality`` preset.

    ``overrides`` are explicit CoACD parameters (``threshold``,
    ``max_convex_hull``) on top of the preset -- a link's own settings from
    the joint config's ``collision:``.

    Cached under ``cache_dir/<key>/`` keyed by the source file content + params,
    so repeated exports of an unchanged mesh skip the slow CoACD run."""
    params = COACD_PRESETS[quality]
    overrides = dict(overrides or {})
    with open(src, "rb") as f:
        src_bytes = f.read()
    h = hashlib.sha1(src_bytes)
    keyed = [quality, params, _COACD_CACHE_VERSION]
    if overrides:
        keyed.append(overrides)
    if scale is not None:
        keyed.append({"scale": [float(v) for v in scale]})
    h.update(json.dumps(keyed, sort_keys=True).encode())
    key = h.hexdigest()[:16]
    part_dir = os.path.join(cache_dir, key)
    manifest = os.path.join(part_dir, "parts.json")

    def _read_cache():
        try:
            with open(manifest) as f:
                names = json.load(f)
            return [open(os.path.join(part_dir, n), "rb").read() for n in names]
        except (OSError, ValueError):
            return None         # missing/corrupt/partial -- needs a (re)build

    out = []

    def write(tmp):
        # each part is put in place whole; parts.json, the file that says the
        # parts are there, is put in place last
        parts = convex_decomposition(scaled_mesh_metres(src, scale), quality,
                                     **overrides)
        names = []
        for i, part in enumerate(parts):
            part.units = "meter"
            data = part.export(file_type="stl")
            name = f"part_{i}.stl"
            replace_bytes(os.path.join(part_dir, name), data)
            out.append(data)
            names.append(name)
        with open_lf(tmp) as f:
            json.dump(names, f)

    # one thread per key runs CoACD: when several links share ONE source mesh
    # (e.g. 5 instances of the same servo) the others wait and read its files
    make_once(manifest, write, fresh=lambda _p: _read_cache() is not None)
    return out if out else _read_cache()


def _hull_part_stls(src, scale=None):
    """``[stl_bytes]`` -- the source mesh ``src`` times ``scale`` (a
    :func:`mesh_scale`) reduced to a SINGLE watertight convex hull (one STL in
    metres). """
    hull = scaled_mesh_metres(src, scale).convex_hull
    hull.units = "meter"
    return [hull.export(file_type="stl")]


def _collision_part_stls(src, mode, quality, cache_dir, scale=None):
    """``[stl_bytes, ...]`` -- the convex collision part(s) for ``src`` per the
    selected ``mode``: ``"coacd"`` runs CoACD approximate convex decomposition
    (many parts, slow, disk-cached under ``cache_dir``); ``"hull"`` returns a
    single convex hull (fast, no optional dep).  The single-vs-many distinction
    is the only difference downstream consumers see."""
    if mode == "hull":
        return _hull_part_stls(src, scale)
    return _coacd_part_stls(src, quality, cache_dir, scale=scale)


# ------------------------------------------------ primitive collision shapes
# Optionally replace each <collision>'s mesh with a fitted URDF primitive
# (<box>/<cylinder>/<sphere>) instead of a mesh file -- the lightest collision
# geometry there is (native URDF primitives, no STL), for path planning where a
# coarse convex bound per link is enough.  The fitting lives UPSTREAM in
# scikit-robot (fit_primitive_to_mesh + primitive_params_to_origin); we only
# place the result.  scikit-robot is a core dependency, but a version predating
# the per-mesh primitive API still raises a clear error, like coacd.

# collision-mode string -> primitive_type for fit_primitive_to_mesh
# (None = auto-pick box/cylinder/sphere by voxel IoU)
_PRIMITIVE_MODES = {"primitive": None, "box": "box",
                    "cylinder": "cylinder", "sphere": "sphere"}
# every supported <collision> mode (single source of truth for the CLI + web)
COLLISION_MODES = ("copy", "hull", "coacd", *_PRIMITIVE_MODES)
# modes that produce a viewer preview / need generation (everything but 'copy')
PREVIEW_COLLISION_MODES = ("hull", "coacd", *_PRIMITIVE_MODES)


def skrobot_primitive_available():
    """True if scikit-robot exposes the per-mesh primitive-fitting API (the
    release that ships ``skrobot.utils.primitive_fitting``)."""
    import importlib.util
    try:
        return importlib.util.find_spec(
            "skrobot.utils.primitive_fitting") is not None
    except (ImportError, ValueError):
        return False


def _fit_collision_primitive(src, primitive_type, scale=None):
    """``(params, M)`` for the source mesh ``src`` times ``scale`` (a
    :func:`mesh_scale`) fitted to a URDF primitive:
    ``params`` is scikit-robot's primitive dict (type + dimensions) and ``M`` is
    the 4x4 primitive-origin transform in the mesh (source) frame.  ``oriented=
    None`` lets scikit-robot pick the tighter of an axis-aligned / oriented fit
    (and, when ``primitive_type`` is None, the best of box/cylinder/sphere) by
    voxel IoU."""
    from skrobot.coordinates.math import rpy2homogeneous
    from skrobot.utils import fit_primitive_to_mesh, primitive_params_to_origin
    mesh = scaled_mesh_metres(src, scale)
    params = fit_primitive_to_mesh(mesh, primitive_type=primitive_type,
                                   oriented=None)
    xyz, rpy = primitive_params_to_origin(params)
    M = rpy2homogeneous(*rpy)
    M[:3, 3] = xyz
    return params, M


def _primitive_geometry_el(params):
    """A URDF ``<geometry>`` element for a fitted primitive dict.  The shape's
    centre + rotation are carried by the ``<collision>``'s ``<origin>``, so the
    geometry here is axis-aligned at the origin."""
    geo = ET.Element("geometry")
    t = params["type"]
    if t == "box":
        ET.SubElement(geo, "box").set("size", fmt_urdf_vec(params["extents"]))
    elif t == "sphere":
        ET.SubElement(geo, "sphere").set("radius", fmt_urdf_num(params["radius"]))
    elif t in ("cylinder", "capsule"):
        cyl = ET.SubElement(geo, "cylinder")
        cyl.set("radius", fmt_urdf_num(params["radius"]))
        length = float(params["height"])
        if t == "capsule":            # URDF has no capsule; fold the caps in
            length += 2 * float(params["radius"])
        cyl.set("length", fmt_urdf_num(length))
    else:
        raise ValueError(f"unsupported primitive type: {t!r}")
    return geo


def _collision_preview_meshes(src, mode, quality, cache_dir, scale=None):
    """``[trimesh, ...]`` for a link's collision preview, in the frame of the
    source mesh times ``scale`` (a :func:`mesh_scale`):
    the convex STL part(s) for ``coacd``/``hull``, or the single fitted primitive
    mesh for a primitive mode."""
    import trimesh

    if mode in _PRIMITIVE_MODES:
        from skrobot.utils.primitive_fitting import create_primitive_mesh
        params, _M = _fit_collision_primitive(src, _PRIMITIVE_MODES[mode],
                                              scale)
        return [create_primitive_mesh(params)]
    return [trimesh.load(io.BytesIO(d), file_type="stl")
            for d in _collision_part_stls(src, mode, quality, cache_dir,
                                          scale)]


# a fixed high-contrast palette so adjacent convex parts read apart in the viewer.
# NO red/salmon: red is the self-collision highlight colour, so a red preview part
# (a single-part hull is always palette[0]) would read as a collision.
_COLLISION_PALETTE = (
    (55, 126, 184), (77, 175, 74), (152, 78, 163), (255, 127, 0),
    (210, 210, 40), (166, 86, 40), (247, 129, 191), (102, 194, 165),
    (141, 160, 203), (153, 153, 153),
)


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


def collision_preview_glbs(pkg_dir, robot_name, quality="balanced", progress=None,
                       urdf_path=None, should_cancel=None, on_start=None,
                       max_workers=None, mode="coacd", urdf_text=None):
    """Build a colour-coded convex-collision preview GLB per link under
    ``meshes/.coacd_cache/preview/`` (the convex part(s), each a distinct colour,
    the collision ``<origin>`` baked in so the GLB sits at the link frame).

    ``mode`` selects the geometry: ``"coacd"`` (default) runs CoACD approximate
    convex decomposition into many parts -- shares the on-disk part cache with
    the ROS export, so generating the preview also warms a later ``collision=
    'coacd'`` export; ``"hull"`` produces a single convex hull per link (fast,
    no optional dependency); ``"primitive"`` / ``"box"`` / ``"cylinder"`` /
    ``"sphere"`` fit a native URDF primitive per link (needs scikit-robot).

    Links are processed CONCURRENTLY in a thread pool -- CoACD releases the GIL,
    so this scales with cores (measured ~4x on a 12-core box).  ``max_workers``
    defaults to ``cpu_count - 2`` (capped at 8).

    ``on_start(link_name)`` (optional) is called when a link's decomposition
    begins -- with the pool, several links are in flight at once, so a watcher
    can track the set.  ``progress(done, total, link_name, rel_glb_or_None)`` is
    called when a link FINISHES (``done`` = links finished so far, ``rel_glb``
    the package-relative GLB path or None for links with no mesh).  Both may be
    called from worker threads; keep them quick + thread-safe.  Returns
    ``{link_name: rel_glb}`` for the links that produced one.

    ``should_cancel`` is an optional zero-arg predicate; once it returns true no
    further links are started (in-flight ones finish -- CoACD can't be
    interrupted mid-link).  Raises a clear error if CoACD is unavailable.

    ``urdf_text``, when given, is the URDF to preview instead of the file at
    ``urdf_path`` (a state the caller took, as ``build_ros_description``'s)."""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import numpy as np
    import trimesh

    if mode == "coacd":
        if quality not in COACD_PRESETS:
            raise ValueError(f"unsupported coacd_quality: {quality!r} "
                             f"(use one of {sorted(COACD_PRESETS)})")
        if not is_coacd_available():
            raise ValueError(
                "CoACD collision decomposition needs the optional 'coacd' "
                "package -- install it with: pip install coacd")
    elif mode in _PRIMITIVE_MODES:
        if not skrobot_primitive_available():
            raise ValueError(
                "primitive collision fitting needs scikit-robot with the "
                "per-mesh primitive API -- install/upgrade it with: pip install "
                "-U scikit-robot")
    elif mode != "hull":
        raise ValueError(f"unsupported collision mode: {mode!r} "
                         f"(use one of {PREVIEW_COLLISION_MODES})")
    cache_dir = os.path.join(pkg_dir, "meshes", ".coacd_cache")
    preview_dir = os.path.join(cache_dir, "preview")
    os.makedirs(preview_dir, exist_ok=True)
    own_pkgs = _own_pkg_names(pkg_dir)
    if urdf_text is not None:
        root = ET.fromstring(urdf_text)
    else:
        urdf_path = urdf_path or os.path.join(pkg_dir, "urdf", robot_name + ".urdf")
        root = ET.parse(urdf_path).getroot()
    links = root.findall("link")
    total = len(links)
    if max_workers is None:
        max_workers = max(1, min(8, (os.cpu_count() or 2) - 2))

    # resolve each link's collision mesh sources up front (cheap, no CoACD), so
    # the pool tasks are pure decomposition work
    mesh_links, plain_links = [], []
    for i, link in enumerate(links):
        name = link.get("name") or f"link{i}"
        blocks = []
        for block in link.findall("collision"):
            ms = list(block.iter("mesh"))
            if len(ms) != 1 or is_configured_collision(block):
                continue                   # `collision:` set it -- not ours
            _b, src, _e = _resolve_mesh(pkg_dir, ms[0].get("filename"),
                                        own_pkgs=own_pkgs)
            if src:
                blocks.append((src, mesh_scale(ms[0]),
                               urdf_origin_matrix(block.find("origin"))))
        (mesh_links if blocks else plain_links).append((name, blocks))

    out = {}
    lock = threading.Lock()
    state = {"done": 0}

    def _finish(name, rel):
        with lock:
            state["done"] += 1
            d = state["done"]
            if rel:
                out[name] = rel
        if progress:
            progress(d, total, name, rel)

    def _decompose(item):
        name, blocks = item
        if should_cancel and should_cancel():
            return name, None
        if on_start:
            on_start(name)
        scene = trimesh.Scene()
        part_i = 0
        for src, scale, mat in blocks:
            for part in _collision_preview_meshes(src, mode, quality, cache_dir,
                                                  scale):
                part.apply_transform(mat)
                rgb = _COLLISION_PALETTE[part_i % len(_COLLISION_PALETTE)]
                part.visual = trimesh.visual.ColorVisuals(
                    mesh=part,
                    face_colors=np.tile([*rgb, 255], (len(part.faces), 1)))
                scene.add_geometry(part)
                part_i += 1
        if not part_i:
            return name, None
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        replace_bytes(os.path.join(preview_dir, safe + ".glb"),
                      scene.export(file_type="glb"))
        return name, f"meshes/.coacd_cache/preview/{safe}.glb"

    # links without a convertible mesh just advance the counter
    for name, _blocks in plain_links:
        _finish(name, None)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_decompose, m): m for m in mesh_links}
        for fut in as_completed(futs):
            name, rel = fut.result()
            _finish(name, rel)
            if should_cancel and should_cancel():
                for f in futs:        # drop not-yet-started links (running ones
                    f.cancel()        # can't be killed; the pool waits for them)
                break
    return out


def _face_rgba(mesh):
    """Per-face uint8 RGBA of ``mesh`` (a copy), or ``None`` when it carries no
    colour.  A texture is baked to colours first and vertex colours are
    averaged per face."""
    import numpy as np
    from trimesh.visual import color as vcolor

    if getattr(mesh.visual, "kind", None) == "texture":
        mesh.visual = mesh.visual.to_color()
    kind = getattr(mesh.visual, "kind", None)
    if kind == "vertex":
        vertex_colors = np.asarray(mesh.visual.vertex_colors)
        if vertex_colors.ndim == 1:
            # a texture with no UV coordinates (a COLLADA material's one
            # diffuse colour) bakes to a single RGBA for the whole mesh
            return np.tile(vertex_colors.astype(np.uint8), (len(mesh.faces), 1))
        face_colors = vcolor.vertex_to_face_color(vertex_colors, mesh.faces)
    elif kind == "face":
        face_colors = mesh.visual.face_colors
    else:
        return None
    return np.array(face_colors, dtype=np.uint8)


def _collada_meshes(mesh):
    """Meshes to hand to trimesh's DAE writer, with texture colours baked into
    material-coloured geometry because COLLADA texture export is not supported."""
    import numpy as np

    face_colors = _face_rgba(mesh)                        # copy: clamped below
    if face_colors is None:
        # no colour at all (a plain STL): trimesh would write a material with
        # no diffuse, which COLLADA readers take as black -- use the same
        # default grey an STL <visual> gets instead
        mesh.visual.face_colors = np.tile(np.array(_DEFAULT_VISUAL_RGBA, np.uint8),
                                          (len(mesh.faces), 1))
        return [mesh]

    if len(face_colors) != len(mesh.faces):
        return [mesh]
    # A pure-black COLLADA material (diffuse 0,0,0) renders as a RED fallback in
    # RViz2/Ogre instead of black; lift near-black faces to a dark grey so black
    # CAD parts stay (almost) black rather than flashing red.  Alpha and any
    # genuinely coloured face are left untouched.
    if face_colors.shape[1] >= 3:
        black = (face_colors[:, :3] < 12).all(axis=1)
        face_colors[black, :3] = 12
    unique, inverse = np.unique(face_colors, axis=0, return_inverse=True)
    if len(unique) <= 1:
        mesh.visual.face_colors = np.tile(unique[0], (len(mesh.faces), 1))
        return [mesh]

    out = []
    for i, rgba in enumerate(unique):
        faces = np.nonzero(inverse == i)[0]
        part = mesh.submesh([faces], append=True, repair=False)
        part.visual.face_colors = np.tile(rgba, (len(part.faces), 1))
        part.units = mesh.units
        out.append(part)
    return out


def _rgba_attr(rgba):
    """uint8 ``[r,g,b,a]`` -> a URDF ``<color rgba>`` string of 0..1 floats."""
    vals = [max(0.0, min(1.0, float(c) / 255.0)) for c in rgba]
    return " ".join(f"{v:.4g}" for v in vals)


def _dae_sidecar_images(dae_path):
    """Relative sidecar image paths a COLLADA ``.dae`` references via
    ``<init_from>`` (textures), so a verbatim copy can ship them too.  Best
    effort: ``[]`` when the file does not parse as XML."""
    try:
        root = ET.parse(dae_path).getroot()
    except (OSError, ET.ParseError):
        # the .dae itself still ships verbatim; only the textures it names
        # cannot be listed, and a file that does not parse is the mesh's
        # own problem, seen when it is loaded
        return []
    out = []
    for el in root.iter():
        if not el.tag.endswith("init_from"):
            continue
        ref = (el.text or "").strip()
        if not ref:                              # COLLADA 1.5 nests <ref>
            child = next((c for c in el if c.tag.endswith("ref")), None)
            ref = (child.text or "").strip() if child is not None else ""
        ref = ref.replace("\\", "/")
        if ref.startswith("file://"):
            ref = ref[len("file://"):]
        # only relative sidecars next to the mesh; skip absolute (incl. Windows
        # drive), URL and parent-escaping refs
        if (ref and "://" not in ref and not ref.startswith("/")
                and not re.match(r"^[A-Za-z]:", ref) and ".." not in ref):
            out.append(ref)
    return out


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


def _own_pkg_names(pkg_dir):
    """The names by which the opened package may refer to its OWN meshes: the
    ROS manifest ``<name>`` (authoritative) plus the directory basename (a
    fallback / second accepted alias).  A ``package://<name>/...`` ref counts as
    ours only when ``<name>`` is one of these."""
    names = {os.path.basename(os.path.normpath(pkg_dir))}
    mani = os.path.join(pkg_dir, "package.xml")
    try:
        n = ET.parse(mani).getroot().findtext("name")
    except FileNotFoundError:
        return names
    except (OSError, ET.ParseError) as e:
        # without the manifest's name, refs to our own meshes would be
        # taken for another package's
        raise PackageFileError(mani, e) from e
    if n and n.strip():
        names.add(n.strip())
    return names


def _resolve_package_file(pkg_dir, ref, own_pkgs=None):
    """``(rel, source_path)`` for a file ref of the opened package's own, or
    ``(None, None)`` when the ref points outside it; ``rel`` is the path
    within the package (``/``-separated) and ``source_path`` the file on disk.

    Resolve the ref to a path-within-the-package, preserving subdirectories:
      - package://<pkg>/<rest>      -> <rest>  (a URDF opened for re-export)
      - relative '../meshes/x.dae'  -> 'meshes/x.dae'  (the CAD working URDF)
    Other schemes (http://, file://) are external -- left untouched.  A
    ``package://<pkg>`` ref is only treated as ours when ``<pkg>`` is in
    ``own_pkgs`` (the opened package's names); a ref to ANOTHER ROS package is an
    external dependency and is left as-is even if a same-named file happens to
    exist here.  The one place that decides which refs of a URDF name the
    package's own files: meshes (:func:`_resolve_mesh`) and material textures
    (:func:`_ship_textures`) both ask it.
    """
    if not ref:
        return None, None
    ref = ref.replace("\\", "/")           # tolerate Windows-style separators
    root = os.path.normpath(pkg_dir)
    if "://" in ref:
        if not ref.startswith("package://"):
            return None, None
        ref_pkg, _, rel = ref.split("://", 1)[1].partition("/")
        if own_pkgs is not None and ref_pkg not in own_pkgs:
            return None, None              # another package's file -- leave it
        base_dir = root                    # package:// is relative to the pkg root
    else:
        if ref.startswith("/") or re.match(r"^[A-Za-z]:", ref):
            return None, None              # absolute path -> external, leave it
        rel = ref                          # keep '../' so the escape check is real
        base_dir = os.path.join(root, "urdf")   # the CAD/working URDF lives here
    src = os.path.normpath(os.path.join(base_dir, *rel.split("/")))
    try:
        escapes = os.path.commonpath([root, src]) != root
    except ValueError:                     # different drive (Windows) -> external
        escapes = True
    if escapes:
        return None, None                  # a '..' escaping the package -> external
    return os.path.relpath(src, root).replace(os.sep, "/"), src


def _resolve_mesh(pkg_dir, ref, own_pkgs=None):
    """``(base, source_path, ext)`` for a URDF mesh ref, or ``(None, ...)`` when it
    is not one of our convertible meshes; ``source_path`` is None if the file is
    missing.  Which refs are ours is :func:`_resolve_package_file`'s answer.
    """
    rel, src = _resolve_package_file(pkg_dir, ref, own_pkgs=own_pkgs)
    if rel is None:
        return None, None, None
    base, ext = os.path.splitext(os.path.basename(rel))
    if ext.lower() not in _CONVERTIBLE:
        return None, None, None
    if not os.path.exists(src):
        # the URDF may name one extension while only the other was produced
        # (a sub-assembly composed to .glb, say); accept whichever exists
        stem = os.path.splitext(src)[0]
        for alt_ext in _CONVERTIBLE:
            if os.path.exists(stem + alt_ext):
                src = stem + alt_ext
                break
        else:
            # external refs were already returned above; reaching here means an
            # OWN mesh (relative, or package:// matching own_pkg) is missing -- a
            # real error the caller surfaces as 'no source mesh'
            return base, None, ext
    return base, src, ext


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


def _iter_sources(root, pkg_dir, own_pkgs, contexts, skip_configured=False,
                  scaled=False):
    """Yield the resolved source-mesh path for every convertible ``<mesh>`` under
    the given URDF ``contexts`` (``'visual'`` / ``'collision'``) -- used to warm
    the mesh cache (load + measure + convert) in parallel before the serial
    passes.  External/missing refs are skipped (they have no local source), and
    with ``skip_configured`` so are the collisions the joint config's
    ``collision:`` set (a global collision mode leaves those alone).  With
    ``scaled``, each item is ``(src, mesh_scale(mesh))`` instead."""
    for link in root.findall("link"):
        for ctx in contexts:
            for block in link.findall(ctx):
                if skip_configured and is_configured_collision(block):
                    continue
                for mesh in block.iter("mesh"):
                    _b, src, _e = _resolve_mesh(pkg_dir, mesh.get("filename"),
                                                own_pkgs=own_pkgs)
                    if src is not None:
                        yield (src, mesh_scale(mesh)) if scaled else src


class ExportCancelled(Exception):
    """Raised out of :func:`build_ros_description` when ``should_cancel`` turns
    true, so a caller (the editor's async export) can report a clean cancel
    rather than a half-built package."""


def urdf_root_link(root):
    """The root link of a parsed URDF: the first ``<link>``, in document
    order, that no ``<joint>`` has as its child.

    Parameters
    ----------
    root : xml.etree.ElementTree.Element
        The ``<robot>`` element.

    Returns
    -------
    str or None
        None when the URDF has no link, or every link is some joint's child.
    """
    children = {c.get("link") for c in root.findall("joint/child")}
    return next((ln.get("name") for ln in root.findall("link")
                 if ln.get("name") and ln.get("name") not in children), None)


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


def _check_cancel(should_cancel):
    """Raise :class:`ExportCancelled` once ``should_cancel()`` is true.

    Cooperative: checked between links/meshes (CoACD itself is not
    interruptible mid-link, so a cancel lands at the next boundary)."""
    if should_cancel and should_cancel():
        raise ExportCancelled()


def _report_progress(progress, stage, done, total, detail=""):
    """Call ``progress(stage, done, total, detail)`` when there is one; stage
    in {"collision", "meshes"}.  A caller (the editor's async export) maps it
    onto its UI."""
    if progress:
        try:
            progress(stage, done, total, detail)
        except Exception:
            pass    # a broken progress display must not stop the export


@dataclasses.dataclass(frozen=True)
class _MeshLayout:
    """Where a package's meshes go: the package name, its mesh directory
    and the ``url_style`` the URDF names them with."""
    pkg: str
    mesh_rel: str
    url_style: str

    def url(self, name):
        """The URDF ``<mesh filename>`` of the mesh file ``name``."""
        return self.package_url(f"{self.mesh_rel}/{name}")

    def package_url(self, rel):
        """The URDF filename of the package file at ``rel`` (a path within
        the package), in the ``url_style``."""
        if self.url_style == "relative":
            return f"../{rel}"
        return f"package://{self.pkg}/{rel}"

    def arc(self, name):
        """The package archive name of the mesh file ``name``."""
        return f"{self.pkg}/{self.mesh_rel}/{name}"


class _MeshNames:
    """Hands out the package's mesh file names, each once.

    Remembers in ``used`` every name given out, with all the files its
    format writes (:func:`_output_names`), casefolded when ``casefold``
    (combined link meshes); the sidecar images of a verbatim ``.dae`` add
    their archive names there as they are."""

    def __init__(self, casefold):
        self.casefold = casefold
        self.used = set()

    def key(self, name):
        """``name`` as ``used`` holds it."""
        return name.casefold() if self.casefold else name

    def allocate(self, base, fmt):
        """``<base>.<fmt>``, or ``<base>_<i>.<fmt>`` with the first ``i`` from
        2 whose files are all free; the name is taken from then on."""
        name, i = f"{base}.{fmt}", 1
        while any(self.key(n) in self.used for n in _output_names(name, fmt)):
            i += 1
            name = f"{base}_{i}.{fmt}"
        self.used.update(self.key(n) for n in _output_names(name, fmt))
        return name


@dataclasses.dataclass(frozen=True)
class _CollisionSettings:
    """How ``<collision>`` geometry is made: the ``collision`` mode, the
    CoACD preset and the CoACD disk cache directory."""
    mode: str
    quality: str
    cache_dir: str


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


class _CollisionExpander:
    """Replaces each link's convertible ``<collision>`` mesh with what the
    collision mode makes of it: convex part STLs (``hull``, ``coacd``) or a
    fitted URDF primitive (``primitive``, ``box``, ...).

    Remembers the part names per (source, mode, quality, scale) in ``parts``
    and the fitted ``(params, M)`` per (source, mode, scale) in
    ``primitives``, so a source shared by several links is built once.
    Appends the part files to ``files`` and each failure to ``errors``."""

    def __init__(self, settings, pkg_dir, own_pkgs, bake, layout, names,
                 files, errors):
        self.settings = settings
        self.pkg_dir = pkg_dir
        self.own_pkgs = own_pkgs
        self.bake = bake
        self.layout = layout
        self.names = names
        self.files = files
        self.errors = errors
        self.parts = {}
        self.primitives = {}

    def expand(self, link):
        """Expand ``link``'s collisions in place as the mode asks."""
        if self.settings.mode in ("coacd", "hull"):
            self._expand_parts(link)
        elif self.settings.mode in _PRIMITIVE_MODES:
            self._expand_primitives(link)

    def _source(self, block):
        """``(mesh_el, base, src)`` of a ``<collision>`` to convert, or None:
        a configured collision, primitive, multi-mesh or external ref is
        left as it is, and a missing source is an error."""
        if is_configured_collision(block):
            return None
        meshes = list(block.iter("mesh"))
        if len(meshes) != 1:
            return None                    # primitive or multi-mesh -- leave it
        base, src, _ext = _resolve_mesh(self.pkg_dir, meshes[0].get("filename"),
                                        own_pkgs=self.own_pkgs)
        if base is None:
            return None                    # external ref -- leave as-is
        if src is None:
            self.errors.append(f"no source mesh for '{base}'")
            return None
        return meshes[0], base, src

    def _emit(self, base, src, scale):
        # build the convex collision part STL(s) for a source mesh times its
        # <mesh scale> per the selected `collision` mode; returns the emitted
        # mesh names (one per part -- a single hull, or N CoACD parts), or
        # None on error.
        s = self.settings
        key = (os.path.abspath(src), s.mode, s.quality, scale)
        if key in self.parts:
            return self.parts[key]
        try:
            blobs = _collision_part_stls(src, s.mode, s.quality,
                                         s.cache_dir, scale)
        except Exception as e:
            self.errors.append(f"{base}: {s.mode} collision failed ({e!r})")
            return None
        names = []
        for i, data in enumerate(blobs):
            # hull is one part per link, so name it for what it is; CoACD parts
            # keep their indexed names
            stem = f"{base}_collision_hull" if s.mode == "hull" \
                else f"{base}_collision_{i}"
            name = self.names.allocate(stem, "stl")
            self.files.append((self.layout.arc(name), data))
            names.append(name)
        self.parts[key] = names
        return names

    def _expand_parts(self, link):
        # replace each <collision> whose single mesh is a convertible source with
        # the convex collision part(s) (one block per part -- a single hull, or N
        # CoACD parts), preserving its <origin>.  Blocks we can't convert
        # (primitive geometry, external/missing mesh, multi-mesh) are left to the
        # normal per-mesh path, and so are the ones the joint config's
        # `collision:` set (they are already what the user asked for).
        for block in list(link.findall("collision")):
            found = self._source(block)
            if found is None:
                continue
            mesh, base, src = found
            names = self._emit(base, src, mesh_scale(mesh))
            if not names:
                continue
            m_bake = self.bake.get(id(mesh))
            idx = list(link).index(block)
            link.remove(block)
            # deep-copy the original block per part so <origin> + formatting carry
            for k, name in enumerate(names):
                nb = copy.deepcopy(block)
                if m_bake is not None:         # parts are in the source frame:
                    set_urdf_origin(nb, m_bake)  # carry the bake transform here
                part_mesh = next(nb.iter("mesh"))
                part_mesh.set("filename", self.layout.url(name))
                # the parts already carry the <mesh scale>
                part_mesh.attrib.pop("scale", None)
                link.insert(idx + k, nb)

    def _fit(self, base, src, scale):
        # fit (once per source+scale+mode) the primitive for `src` times its
        # <mesh scale>; (params, M) or None
        mode = self.settings.mode
        key = (os.path.abspath(src), mode, scale)
        if key in self.primitives:
            return self.primitives[key]
        try:
            res = _fit_collision_primitive(src, _PRIMITIVE_MODES[mode], scale)
        except Exception as e:
            self.errors.append(f"{base}: {mode} collision failed ({e!r})")
            return None
        self.primitives[key] = res
        return res

    def _expand_primitives(self, link):
        # replace each convertible <collision>'s mesh with a fitted URDF primitive
        # (<box>/<cylinder>/<sphere>), no mesh file: swap the <geometry> element
        # and set the block <origin> to the primitive pose in the link frame.
        # Blocks we can't fit (multi-mesh, external/missing, primitive already)
        # and the ones the joint config's `collision:` set are left untouched.
        for block in list(link.findall("collision")):
            found = self._source(block)
            if found is None:
                continue
            mesh, base, src = found
            res = self._fit(base, src, mesh_scale(mesh))
            if res is None:
                continue
            params, M = res
            # the primitive is fitted to the scaled mesh; place it in the link
            # frame via the bake transform (origins were zeroed) or, when origins
            # are kept, via the block's own <origin>
            m_bake = self.bake.get(id(mesh))
            base_M = m_bake if m_bake is not None \
                else urdf_origin_matrix(block.find("origin"))
            geo = block.find("geometry")
            new_geo = _primitive_geometry_el(params)
            if geo is not None:                # stdlib ElementTree: no .replace()
                gi = list(block).index(geo)
                block.remove(geo)
                block.insert(gi, new_geo)
            else:
                block.append(new_geo)
            set_urdf_origin(block, np.asarray(base_M, float) @ M)


class _WarmCounter:
    """Counts the collision sources warmed by the pool's threads, under a
    lock, and reports each to ``progress`` as ``done`` of ``total``."""

    def __init__(self, progress, total):
        self.progress = progress
        self.total = total
        self.lock = threading.Lock()
        self.done = 0

    def tick(self, item):
        with self.lock:
            self.done += 1
            done = self.done
        _report_progress(self.progress, "collision", done, self.total,
                         os.path.basename(item[0]))


def _warm_coacd(settings, counter, should_cancel, item):
    """Run CoACD on one ``(src, scale)`` to fill its disk cache."""
    if should_cancel and should_cancel():
        return                      # drain the pool fast once cancelled
    src, scale = item
    try:
        _coacd_part_stls(src, settings.quality, settings.cache_dir,
                         scale=scale)
    except Exception:
        pass                        # the real error resurfaces in _CollisionExpander._emit
    counter.tick(item)


def _warm_primitive(settings, primitives, counter, should_cancel, item):
    """Fit the primitive of one ``(src, scale)`` into ``primitives`` (changed
    in place)."""
    if should_cancel and should_cancel():
        return                      # drain the pool fast once cancelled
    src, scale = item
    key = (os.path.abspath(src), settings.mode, scale)
    if key not in primitives:
        try:
            primitives[key] = _fit_collision_primitive(
                src, _PRIMITIVE_MODES[settings.mode], scale)
        except Exception:
            pass                # the real error resurfaces in expansion
    counter.tick(item)


def _warm_collision_sources(root, pkg_dir, own_pkgs, settings, primitives,
                            progress, should_cancel):
    """Do the slow per-source collision work for every unique collision
    source in parallel, so the serial expansion is all cache hits: CoACD
    fills its disk cache, primitive fits go into ``primitives`` (changed in
    place).  'hull' is fast and not disk-cached: nothing to warm."""
    if settings.mode == "coacd":
        # CoACD is the heaviest per-mesh op (and releases the GIL)
        worker = _warm_coacd
    elif settings.mode in _PRIMITIVE_MODES:
        # primitive fitting voxelises the mesh (auto mode scores several
        # candidates by IoU) -- a few hundred ms per unique source
        worker = functools.partial(_warm_primitive, primitives=primitives)
    else:
        return
    srcs = list(set(
        _iter_sources(root, pkg_dir, own_pkgs, ("collision",),
                      skip_configured=True, scaled=True)))
    _report_progress(progress, "collision", 0, len(srcs))
    counter = _WarmCounter(progress, len(srcs))
    _parallel_cancellable(
        lambda item: worker(settings, counter=counter,
                            should_cancel=should_cancel, item=item),
        srcs, should_cancel)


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
    index = LinkIndex.from_urdf(
        root, graph_components(os.path.join(pkg_dir, "graph.json")))
    colors = index.resolve_map(colors, "colors")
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
    check_room(root, [os.path.join(root, *arc.split("/"))
                      for arc, _data in files], "package export")
    for arc, data in files:
        dst = os.path.join(root, *arc.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(data)
        # a node under scripts/ must be executable: ament's install(PROGRAMS)
        # copies 0755, but `colcon build --symlink-install` SYMLINKS back to
        # this source file, so a 0644 source leaves a non-executable libexec
        # entry that `ros2 launch` cannot find
        if "/scripts/" in arc and arc.endswith(".py"):
            os.chmod(dst, 0o755)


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
