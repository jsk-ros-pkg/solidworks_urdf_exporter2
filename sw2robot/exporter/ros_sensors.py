"""Gazebo sensors of the exported packages.

Split out of :mod:`sw2robot.exporter.ros_export`, which still exports every
name here: reading the ``gazebo_sensors:`` entries (and the sidecar
:data:`GZ_SENSORS_SIDECAR`), their placements, the frame links of rotated
sensors, the ``<gazebo>`` blocks and Gazebo's collision names.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import xml.etree.ElementTree as ET

import numpy as np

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
                cad_names=cad_names,
                cad_instances=getattr(model, "cad_instances", None))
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


def _xyz_rpy_matrix(xyz, rpy):
    from skrobot.coordinates.math import rpy2homogeneous

    M = rpy2homogeneous(*[float(v) for v in rpy])
    M[:3, 3] = [float(v) for v in xyz]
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
