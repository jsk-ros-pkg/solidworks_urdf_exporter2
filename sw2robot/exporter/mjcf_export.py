"""MuJoCo (MJCF) export.

The URDF a CAD export produces is not yet a MuJoCo model, and the gap is not
just a file format.  Everything here exists because a robot that loads in RViz
still fails, or trains badly, in MuJoCo:

* **The model has to compile.**  A CAD assembly is one link per screw, with
  per-geometry origins and material-split sub-meshes.  So the URDF is first
  rebuilt with fixed links merged and origins baked (the same machinery the ROS
  export uses), and only then converted.
* **The feet have to make clean contact.**  MuJoCo collides a mesh through its
  convex hull, and the hull of a flat bracket end gives contact points that jump
  around under a walking policy.  Each foot therefore gets a sphere sized from
  its own contact patch, tangent to the real lowest point.
* **The task has to find its sensors.**  A locomotion task reads an IMU site and
  named sensors; without them the model loads and the task does not run.

Entry point: :func:`write_mjcf_package`.

The URDF -> MJCF conversion itself is :func:`skrobot.urdf.urdf_to_mjcf`, and so
is the home keyframe: this module asks it for ``home_base_height='auto'`` (a
home keyframe whose base height is measured so nothing starts below the floor).
The joints' damping -- each servo's own ``effort / velocity``, the torque-speed
slope of its actual motor (with a velocity servo, also that servo's gain), a
small numerical damping on a joint no servo drives, plus the URDF's
``<dynamics>`` -- is written here (:func:`_apply_joint_dynamics_file`).
What stays here is what needs to know what the links MEAN -- which of them are
feet, and where the IMU goes -- plus preparing the converter's input.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from sw2robot._text_io import open_lf

from .joint_types import is_multi_dof, is_rotary, is_single_dof
from .ros_export import write_ros_description_package
from .ros_fold import urdf_base_link

# MuJoCo geom groups the converter emits: 2 = visual (no contact), 3 =
# collision.  The extras below follow the same convention, and put sites on 4 so
# a viewer can toggle them separately.
_COLLISION_GROUP = "3"
_SITE_GROUP = "4"

# Sensor names the common MuJoCo locomotion tasks (mjlab's velocity task among
# them) look up on the base body.  They are part of the interface, not a
# preference, so they are spelled out here rather than derived.
_IMU_SITE = "imu_in_body"
_SENSORS = (("gyro", "imu_ang_vel"), ("velocimeter", "imu_lin_vel"),
            ("accelerometer", "imu_lin_acc"))
_ANGMOM_SENSOR = "root_angmom"

# A foot's contact patch is measured from the vertices sitting within this band
# above the link's lowest point -- whichever of the two is larger, so a thin
# bracket end and a tall foot are both measured sensibly.
_PATCH_BAND_M = 5e-4        # 0.5 mm
_PATCH_BAND_FRACTION = 0.05  # or 5% of the link's own height
_MIN_FOOT_RADIUS = 1e-3     # 1 mm: below this a contact sphere is pointless

_SITE_MARKER_SIZE = "0.005"

# The integrator written on <option>: the one MuJoCo integrates velocity-
# dependent forces (actuator ``kv``, joint damping) implicitly with, at the cost
# of Euler's (https://mujoco.readthedocs.io/en/stable/computation/index.html).
MJCF_INTEGRATOR = "implicitfast"

# A URDF capsule (cylinder + two end spheres) is recognised when the spheres'
# radius and centres match the cylinder's to within this: the MJCF converter
# prints 9 significant digits, so a real capsule matches far more tightly.
CAPSULE_MATCH_TOLERANCE_M = 1e-6
CAPSULE_MATCH_TOLERANCE_RELATIVE = 1e-4

# A URDF's principal moments may break A + B >= C by this fraction of C and
# still be read as rounding: the URDF prints 6 significant digits per tensor
# entry.  Beyond it the inertia itself is wrong.
_TRIANGLE_TOLERANCE = 1e-5


def mjcf_pkg_name(robot_name, pkg_name=None):
    """Directory name for the exported MuJoCo package.

    Defaults to ``<robot_name>_mjcf``.  Unlike a ROS package name this only has
    to be a usable directory name, so the validation is just that: no separators
    and no relative-path games.
    """
    if pkg_name and pkg_name.strip():
        pkg = pkg_name.strip()
    else:
        base = re.sub(r"[^A-Za-z0-9_.-]", "_", robot_name).strip("_")
        pkg = (base or "robot") + "_mjcf"
    if pkg in (".", "..") or "/" in pkg or "\\" in pkg:
        raise ValueError(f"invalid MuJoCo package name: {pkg_name!r}")
    return pkg


def mjcf_model_stem(robot_name, mjcf_name=None):
    """Stem of the ``.xml`` inside the package (default: the robot's name)."""
    if not mjcf_name:
        base = re.sub(r"[^A-Za-z0-9_.-]", "_", robot_name).strip("_")
        return base or "robot"
    stem = mjcf_name.strip()
    if stem.lower().endswith(".xml"):
        stem = stem[:-4]
    if not stem or "/" in stem or "\\" in stem:
        raise ValueError(f"invalid MJCF name: {mjcf_name!r}")
    return stem


# --------------------------------------------------------------- MJCF geometry
def _floats(text, default):
    if not text:
        return np.asarray(default, dtype=float)
    return np.asarray([float(v) for v in text.split()], dtype=float)


def _quat_matrix(quat):
    """MuJoCo quaternion (w x y z) -> rotation matrix."""
    from skrobot.coordinates.math import quaternion2matrix
    return quaternion2matrix(np.asarray(quat, dtype=float))


def _axis_rotation(axis, angle):
    """Rotation of ``angle`` radians about ``axis`` (Rodrigues)."""
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm == 0.0:
        return np.eye(3)
    axis = axis / norm
    skew = np.array([[0.0, -axis[2], axis[1]],
                     [axis[2], 0.0, -axis[0]],
                     [-axis[1], axis[0], 0.0]])
    return (np.eye(3) + np.sin(angle) * skew
            + (1.0 - np.cos(angle)) * (skew @ skew))


# qpos width of each MJCF joint type; a hinge or slide is one angle/offset
_QPOS_WIDTH = {"free": 7, "ball": 4, "hinge": 1, "slide": 1}


# a closed loop's cut joint (one DOF: see close_loops) is held in MuJoCo by
# its type: a rotary one by two ``connect`` points on its axis (the turn
# about it stays free); a slide by a small body on ``link_b`` that slides
# along the axis, welded to ``link_a`` (MuJoCo has no equality that leaves a
# slide free)
# distance of the second point on a hinge's axis (m), as the ROS 2 relay
# takes it
_AXIS_POINT_M = 0.03


def _fmt(values):
    return " ".join(f"{float(v):.9g}" for v in values)


def _joint_qpos_index(worldbody, joint_el):
    """Index of ``joint_el``'s first qpos entry (joints in body-tree order)."""
    at = 0
    for el in worldbody.iter():
        if el is joint_el:
            return at
        if el.tag == "freejoint":
            at += _QPOS_WIDTH["free"]
        elif el.tag == "joint":
            at += _QPOS_WIDTH[el.get("type", "hinge")]
    raise ValueError(f"joint {joint_el.get('name')!r} is not in the body tree")


def _share_inertial(link_body, link_pose, slide_body, slide_pose, share):
    """Give ``slide_body`` the fraction ``share`` of ``link_body``'s inertia.

    The slide body that holds a cut slide is welded to ``link_body``
    (``link_a``) and so moves with it: mass carried by the slide body is
    still that link's mass, and splitting it leaves the model's mass,
    centre of mass and inertia what the CAD gives.  It is split rather than
    made up because MuJoCo softens an equality by the inverse weight of
    its bodies (``body_invweight0``): a nearly massless slide body makes the
    weld that holds the slide hold almost nothing, and the loop opens by
    millimetres when it is loaded.  ``link_body`` keeps what is not shared
    out; the caller lowers it once for all of its slide bodies.

    Raises
    ------
    ValueError
        When ``link_body`` has no mass to share.
    """
    from skrobot.coordinates.math import matrix2quaternion

    inertial = link_body.find("inertial")
    mass = float(inertial.get("mass", 0.0)) if inertial is not None else 0.0
    if mass <= 0.0 or not inertial.get("diaginertia"):
        raise ValueError(
            f"link {link_body.get('name')!r} holds a cut slide of a closed "
            "loop but has no mass and diagonal inertia in the MJCF, which "
            "the body that holds the slide takes its share from")
    # the inertial frame, link frame -> slide body frame
    in_link = np.eye(4)
    in_link[:3, :3] = _quat_matrix(_floats(inertial.get("quat"), (1, 0, 0, 0)))
    in_link[:3, 3] = _floats(inertial.get("pos"), (0, 0, 0))
    in_slide = np.linalg.inv(slide_pose) @ link_pose @ in_link
    ET.SubElement(slide_body, "inertial", pos=_fmt(in_slide[:3, 3]),
                  quat=_fmt(matrix2quaternion(in_slide[:3, :3])),
                  mass=f"{mass * share:.9g}", diaginertia=_fmt(
                      _floats(inertial.get("diaginertia"), ()) * share))


def _carrying_body(link, urdf_root, bodies):
    """The body of the MJCF that carries ``link``: its own, or, when the
    converter folded it into its fixed parent, that parent's.  ``link``
    itself when no body does."""
    fixed_parent = {j.find("child").get("link"): j.find("parent").get("link")
                    for j in urdf_root.findall("joint")
                    if j.get("type") == "fixed"}
    at = link
    while at not in bodies and at in fixed_parent:
        at = fixed_parent[at]
    return at if at in bodies else link


def _has_mass(body):
    """Whether ``body`` has the mass and diagonal inertia that
    :func:`_share_inertial` can share out."""
    inertial = body.find("inertial")
    return (inertial is not None and inertial.get("diaginertia") is not None
            and float(inertial.get("mass", 0.0)) > 0.0)


def _rigid_mass_body(name, worldbody):
    """The body with mass nearest to body ``name`` in its rigid group (the
    bodies joined to it without a joint), or None when none has mass.

    A link that carries no mass itself (a hidden part kept as a frame, a
    ``frame_only:`` link, a part of mass 0) moves with the bodies it is
    fixed to: the nearest of them with mass, up the fixed parents first,
    then the children without a joint (breadth first).
    """
    parent = {child: body for body in worldbody.iter("body")
              for child in body.findall("body")}
    start = next(b for b in worldbody.iter("body") if b.get("name") == name)
    rigid = (lambda b: b.find("joint") is None
             and b.find("freejoint") is None)
    at = start
    while True:
        if _has_mass(at):
            return at.get("name")
        if not rigid(at) or at not in parent:
            break
        at = parent[at]
    seen, level = {id(start)}, [start]
    while level:
        level = [c for b in level for c in b.findall("body")
                 if rigid(c) and id(c) not in seen]
        for c in level:
            if _has_mass(c):
                return c.get("name")
            seen.add(id(c))
    return None


def _loop_joints(worldbody, la, lb):
    """Names of the joints on the body-tree path between ``la`` and ``lb``:
    the joints of the loop that a cut between the two closes."""
    parent = {child: body for body in worldbody.iter("body")
              for child in body.findall("body")}
    by_name = {b.get("name"): b for b in worldbody.iter("body")}

    def up(name):
        chain, body = [], by_name[name]
        while body is not None:
            chain.append(body)
            body = parent.get(body)
        return chain

    pa, pb = up(la), up(lb)
    common = set(map(id, pa)) & set(map(id, pb))
    path = [b for b in pa + pb if id(b) not in common]
    return {j.get("name") for b in path for j in b.findall("joint")}


def close_loops(root, urdf_root, closures):
    """Hold every recorded closed loop of the model closed, in place.

    ``closures`` is the loop-closure config as the converted URDF has it
    (:func:`~.ros_export.build_ros_description`'s ``closures_out``): each cut
    joint, its ``point`` and ``axis`` in the frame of the link ``frame``.
    Each is held by its type (a hinge by two ``connect`` points, a slide by
    a body on ``link_b`` welded to ``link_a``'s rigid group that takes a
    share of the inertia of that group's nearest body with mass --
    :func:`_rigid_mass_body`, :func:`_share_inertial` -- or, when that
    whole group has no mass, the other way round), at the pose the body tree is written in
    (qpos0), where the CAD closes the loop.  The
    loop's ``dependent`` joints are decided by the loop alone, as the ROS 2
    relay decides them: a linear joint equality (``<mimic>``) that drives
    one is dropped, since it only approximates the loop and would fight the
    exact closure, and so is its actuator (its damping is the loop joint's,
    not its motor's: :func:`_apply_joint_dynamics_file`).

    Returns
    -------
    list of str
        One line per closure, naming how it is held.

    Raises
    ------
    ValueError
        When a closure names a link no body has, cuts a joint type this
        cannot hold, or cuts a slide with no mass on either side.
    """
    from .geometry import urdf_link_world_poses
    from .ros_fold import urdf_root_link

    worldbody = root.find("worldbody")
    bodies = {b.get("name"): b for b in worldbody.iter("body")}
    poses = urdf_link_world_poses(urdf_root)
    frame = closures.get("frame") or urdf_root_link(urdf_root)
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    # a cut joint is as rigid as the joints of the tree: the stiffest closure
    # MuJoCo integrates stably, a time constant of two timesteps (its
    # default, 0.02 s, lets a light linkage open by millimetres as it moves)
    solref = _fmt((LOOP_CONSTRAINT_STEPS * _timestep(root), 1.0))
    # each slide body takes an equal share of the inertia of the body it is
    # welded to, that body keeping one too (see _share_inertial)
    ends = [tuple(_carrying_body(c[k], urdf_root, bodies)
                  for k in ("link_a", "link_b"))
            for c in closures.get("closures") or []]
    # a cut slide: (body it slides on, body welded to, body sharing its
    # inertia); the weld goes to link_a's rigid group, else link_b's
    holders = {}
    for i, (c, (la, lb)) in enumerate(zip(closures.get("closures") or [],
                                          ends)):
        kind = c.get("type", "revolute")
        if is_rotary(kind) or not is_single_dof(kind) or not (
                la in bodies and lb in bodies):
            continue
        mass_a = _rigid_mass_body(la, worldbody)
        mass_b = None if mass_a else _rigid_mass_body(lb, worldbody)
        if mass_a:
            holders[i] = (lb, la, mass_a)
        elif mass_b:
            holders[i] = (la, lb, mass_b)
        else:
            raise ValueError(
                f"the cut slide of the closed loop between {la!r} and {lb!r} "
                "has no mass on either side: neither link nor any body fixed "
                "to it has mass and diagonal inertia in the MJCF, which the "
                "body that holds the slide takes its share from; give one of "
                "the two rigid groups a mass")
    slides_on = {}
    for _on, _to, m in holders.values():
        slides_on[m] = slides_on.get(m, 0) + 1
    # the home pose (closed_home closed every loop in it), before any slide
    # body adds its joint
    home_frames = (_world_frames(worldbody, _home_angles(root))
                   if slides_on else {})
    lines = []
    for i, c in enumerate(closures.get("closures") or []):
        la, lb = ends[i]
        # the frame need not be a body (a fixed base's world link): only
        # its pose is read
        missing = [n for n in (la, lb) if n not in bodies or n not in poses]
        missing += [] if frame in poses else [frame]
        if missing:
            raise ValueError(
                f"loop closure {la!r} - {lb!r} names {missing}, which the "
                "MuJoCo model has no body for; the loop cannot be closed")
        kind = c.get("type", "revolute")
        to_frame = np.asarray(poses[frame], float)
        point = (to_frame @ np.append(np.asarray(c["point"], float), 1.0))[:3]
        axis = to_frame[:3, :3] @ np.asarray(c["axis"], float)
        axis = axis / (np.linalg.norm(axis) or 1.0)
        inv_a = np.linalg.inv(np.asarray(poses[la], float))
        if not is_single_dof(kind):
            raise ValueError(
                f"loop closure {la!r} - {lb!r} cuts a {kind!r} joint, which "
                "the MuJoCo export cannot hold closed (it holds one-DOF "
                "joints)")
        if is_rotary(kind):
            for q in (point, point + axis * _AXIS_POINT_M):
                ET.SubElement(equality, "connect", body1=la, body2=lb,
                              anchor=_fmt((inv_a @ np.append(q, 1.0))[:3]),
                              solref=solref)
            lines.append(f"`{la}` - `{lb}` ({kind}): two `connect` points "
                         "on its axis")
        else:
            on, to, carrier = holders[i]
            inv_on = np.linalg.inv(np.asarray(poses[on], float))
            inv_to = np.linalg.inv(np.asarray(poses[to], float))
            name = f"{la}__{lb}_loop{i}"
            body = ET.SubElement(
                bodies[on], "body", name=name,
                pos=_fmt((inv_on @ np.append(point, 1.0))[:3]))
            slide_pose = np.array(poses[on], float)
            slide_pose[:3, 3] = point
            share = 1.0 / (slides_on[carrier] + 1)
            _share_inertial(bodies[carrier],
                            np.asarray(poses[carrier], float), body,
                            slide_pose, share)
            joint = ET.SubElement(body, "joint", name=name, type="slide",
                                  axis=_fmt(inv_on[:3, :3] @ axis))
            # the slide's travel at home: where the welded side's point of
            # the cut is along the axis from the other's (0 at qpos0, where
            # it closes)
            (rt, pt), (ro, po) = home_frames[to], home_frames[on]
            travel = float(
                (rt @ (inv_to @ np.append(point, 1.0))[:3] + pt
                 - ro @ (inv_on @ np.append(point, 1.0))[:3] - po)
                @ (ro @ inv_on[:3, :3] @ axis)) + 0.0
            # every other keyframe gets the new slide at 0, the pose it
            # closes in
            at = _joint_qpos_index(worldbody, joint)
            for key in root.iter("key"):
                if key.get("qvel") or key.get("act"):
                    raise ValueError(
                        f"keyframe {key.get('name')!r} holds qvel/act, which "
                        f"the slide body {name!r} would shift")
                if key.get("qpos") is not None:
                    qpos = key.get("qpos").split()
                    qpos.insert(at, _fmt((travel,)) if key is _home_key(root)
                                else "0")
                    key.set("qpos", " ".join(qpos))
            # all-zero quaternion: the relative pose at qpos0
            ET.SubElement(equality, "weld", body1=name, body2=carrier,
                          relpose="0 0 0 0 0 0 0", solref=solref)
            lines.append(f"`{la}` - `{lb}` ({kind}): a body sliding on "
                         f"`{on}`, welded to `{carrier}`")
    # each body that shared its inertia keeps what its slide bodies left it
    for la, n in slides_on.items():
        inertial = bodies[la].find("inertial")
        inertial.set("mass", f"{float(inertial.get('mass')) / (n + 1):.9g}")
        inertial.set("diaginertia", _fmt(
            _floats(inertial.get("diaginertia"), ()) / (n + 1)))
    dependent = set(closures.get("dependent") or [])
    members = set()
    for la, lb in ends:
        members.update(_loop_joints(worldbody, la, lb))
    for el in list(equality.findall("joint")):
        if el.get("joint1") in dependent:
            equality.remove(el)
        elif el.get("joint1") in members:
            # a <mimic> to a joint outside the loop drives it: as stiff as
            # the loop it moves, else the loop joints' damping holds the
            # light linkage back by tenths of a radian
            el.set("solref", solref)
    actuators = root.find("actuator")
    if actuators is not None:
        gone = [i for i, el in enumerate(actuators)
                if el.get("joint") in dependent]
        for i in reversed(gone):
            actuators.remove(actuators[i])
        for key in root.iter("key"):
            if gone and key.get("ctrl"):
                ctrl = key.get("ctrl").split()
                key.set("ctrl", " ".join(v for i, v in enumerate(ctrl)
                                         if i not in gone))
    if dependent:
        lines.append("joints the loop decides, with no actuator or joint "
                     "equality of their own: " + ", ".join(
                         f"`{n}`" for n in sorted(dependent)))
    return lines


# the closures of the home pose are solved to this gap (m) ...
_HOME_CLOSED_M = 1e-9
# ... and a home pose left open by more than this (m) is refused
_HOME_OPEN_M = 1e-6


def _urdf_poses_at(urdf_root, angles):
    """``{link: 4x4 world pose}`` of a URDF at the joint values ``angles``.

    A movable joint missing from ``angles`` is at 0.  The URDF's own tree,
    from its root at the identity, every joint origin read by
    :func:`~.geometry.urdf_origin_matrix`.
    """
    from .geometry import urdf_origin_matrix

    children = {}
    for j in urdf_root.findall("joint"):
        children.setdefault(j.find("parent").get("link"), []).append(j)
    child_links = {j.find("child").get("link")
                   for j in urdf_root.findall("joint")}
    poses = {}
    stack = [(ln.get("name"), np.eye(4)) for ln in urdf_root.findall("link")
             if ln.get("name") not in child_links]
    while stack:
        link, pose = stack.pop()
        poses[link] = pose
        for j in children.get(link, ()):
            t = pose @ urdf_origin_matrix(j.find("origin"))
            kind = j.get("type")
            value = float(angles.get(j.get("name"), 0.0))
            if is_single_dof(kind) and value:
                ax_el = j.find("axis")
                axis = _floats(None if ax_el is None else ax_el.get("xyz"),
                               (1, 0, 0))
                motion = np.eye(4)
                if is_rotary(kind):
                    motion[:3, :3] = _axis_rotation(axis, value)
                else:
                    motion[:3, 3] = axis * value
                t = t @ motion
            stack.append((j.find("child").get("link"), t))
    return poses


def closed_home(urdf_path, urdf_root, closures, home=None):
    """The ``home`` pose with every closed loop of ``closures`` closed.

    The converter decides the start value of each joint (``home``, else the
    value of its range nearest 0, a ``<mimic>`` follower where its mimic
    puts it: ``skrobot``'s ``_home_angles``); the joints a loop decides
    (``closures['dependent']``) are then solved so that each cut joint is
    closed with every other joint held there -- the linear ``<mimic>`` the
    URDF has for them is exact at 0 only.  Passed back to the converter as
    its ``home``, so the keyframe and the base height it measures are of the
    closed pose.

    Parameters
    ----------
    urdf_path : str
        The URDF the converter reads.
    urdf_root : xml.etree.ElementTree.Element
        Its root.
    closures : dict
        The loop-closure config as that URDF has it (see :func:`close_loops`).
    home : dict or None
        ``{joint name: value}`` asked for.

    Returns
    -------
    dict
        ``{joint name: value}`` of every hinge and slide joint.

    Raises
    ------
    ValueError
        When the loops cannot be closed with the other joints at their home
        values.
    """
    from skrobot.utils.mjcf_converter import _expand_home, _home_angles
    from skrobot.utils.urdf import URDF

    from .ros_fold import urdf_root_link

    urdf = URDF.load(urdf_path)
    angles = dict(_home_angles(_expand_home(dict(home or {}), urdf), urdf))
    asked = set(home or ())
    dependent = [n for n in closures.get("dependent") or []
                 if n in angles and n not in asked]
    cuts = closures.get("closures") or []
    if not dependent or not cuts:
        return angles
    zero = _urdf_poses_at(urdf_root, {})
    frame = closures.get("frame") or urdf_root_link(urdf_root)
    ends = []
    for c in cuts:
        to_world = zero[frame]
        point = (to_world @ np.append(np.asarray(c["point"], float), 1.0))[:3]
        axis = to_world[:3, :3] @ np.asarray(c["axis"], float)
        axis = axis / (np.linalg.norm(axis) or 1.0)
        pts = [point, point + axis * _AXIS_POINT_M]
        rotary = is_rotary(c.get("type", "revolute"))
        if not rotary:                        # the turn about it is held too
            off = np.cross(axis, [1.0, 0.0, 0.0])
            if np.linalg.norm(off) < 0.1:
                off = np.cross(axis, [0.0, 1.0, 0.0])
            pts.append(point + off / np.linalg.norm(off) * _AXIS_POINT_M)
        local = [[(np.linalg.inv(zero[c[k]]) @ np.append(q, 1.0))[:3]
                  for q in pts] for k in ("link_a", "link_b")]
        ends.append((c["link_a"], c["link_b"], local, axis, rotary))

    def gaps(values):
        poses = _urdf_poses_at(urdf_root, {**angles, **dict(
            zip(dependent, values))})
        out = []
        for la, lb, (pa, pb), axis, rotary in ends:
            d = [(poses[la] @ np.append(a, 1.0))[:3]
                 - (poses[lb] @ np.append(b, 1.0))[:3] for a, b in zip(pa, pb)]
            if not rotary:                    # free to slide along the axis
                along = poses[lb][:3, :3] @ (np.linalg.inv(zero[lb])[:3, :3]
                                              @ axis)
                d = [v - (d[0] @ along) * along for v in d]
            out.extend(d)
        return np.concatenate(out)

    q = np.array([angles[n] for n in dependent], float)
    r = gaps(q)
    for _ in range(100):
        if np.abs(r).max() < _HOME_CLOSED_M:
            break
        jac = np.empty((r.size, q.size))
        for i in range(q.size):
            dq = np.zeros(q.size)
            dq[i] = 1e-7
            jac[:, i] = (gaps(q + dq) - r) / 1e-7
        step = np.linalg.lstsq(jac, -r, rcond=None)[0]
        q = q + step
        r = gaps(q)
    open_m = float(np.abs(r).max())
    if open_m > _HOME_OPEN_M:
        raise ValueError(
            f"the closed loops of {urdf_path} stay {open_m * 1e3:.3g} mm "
            f"open in the home pose ({', '.join(dependent)} solved, every "
            "other joint at its home value): the home pose cannot close them")
    angles.update((n, float(v) + 0.0) for n, v in zip(dependent, q))
    return angles


def _close_loops_file(mjcf_path, urdf_root, closures):
    tree = ET.parse(mjcf_path)
    lines = close_loops(tree.getroot(), urdf_root, closures)
    ET.indent(tree, space="  ")
    with open(mjcf_path, "wb") as stream:
        tree.write(stream, encoding="utf-8", xml_declaration=False)
    return lines


def _home_key(root):
    """The ``home`` ``<key>`` the converter wrote, or None."""
    keyframe = root.find("keyframe")
    if keyframe is None:
        return None
    return next((k for k in keyframe.findall("key")
                 if k.get("name") == "home"), None)


def _home_angles(root):
    """``{joint name: qpos}`` of every hinge and slide joint at ``home``.

    The ``home`` keyframe is the converter's decision of the start pose (a
    joint it does not name starts at the value of its range nearest to 0, a
    mimic joint where its equality puts it, a joint a closed loop decides
    where the loop puts it: :func:`closed_home`), so the pose is read from it
    rather than decided a second time here.  qpos is laid out in the order the
    joints appear in the body tree: a free joint takes 7 entries, a ball 4, a
    hinge or slide 1; a planar or floating URDF joint is several MJCF joints
    and so several entries.  Without a ``home`` key every joint is at its
    ``ref``, the pose the body tree is written in.
    """
    worldbody = root.find("worldbody")
    joints = [] if worldbody is None else [
        el for el in worldbody.iter() if el.tag in ("joint", "freejoint")]
    key = _home_key(root)
    if key is None or not key.get("qpos"):
        return {j.get("name"): float(j.get("ref", 0.0)) for j in joints
                if j.tag == "joint" and j.get("type", "hinge")
                in ("hinge", "slide")}
    qpos = [float(v) for v in key.get("qpos").split()]
    angles = {}
    at = 0
    for joint in joints:
        kind = "free" if joint.tag == "freejoint" else joint.get("type",
                                                                 "hinge")
        width = _QPOS_WIDTH[kind]
        if kind in ("hinge", "slide"):
            angles[joint.get("name")] = qpos[at]
        at += width
    if at != len(qpos):
        raise ValueError(f"the home keyframe holds {len(qpos)} qpos values, "
                         f"the joints of the model take {at}")
    return angles


def _world_frames(worldbody, angles):
    """``{body name: (R, p)}`` in world coordinates at the pose ``angles``.

    ``angles`` is :func:`_home_angles`: the qpos of every hinge and slide
    joint.  Every joint of a body is applied in turn, as MuJoCo does -- a
    planar or floating joint is several of them, and at a non-zero pose taking
    only the first would leave the body where the others did not move it.  A
    hinge turns the body about its anchor (the joint's ``pos``), by its qpos
    less its ``ref``.

    The floating base sits at the origin: this is used to work out how high that
    base has to start for the feet to rest on the ground, so it must be measured
    from a base at zero.
    """
    frames = {}

    def walk(parent_el, parent_R, parent_p):
        for body in parent_el.findall("body"):
            rot = parent_R @ _quat_matrix(_floats(body.get("quat"), (1, 0, 0, 0)))
            pos = parent_p + parent_R @ _floats(body.get("pos"), (0, 0, 0))
            for joint in body.findall("joint"):
                kind = joint.get("type", "hinge")
                if kind not in ("hinge", "slide"):
                    continue
                angle = (angles[joint.get("name")]
                         - float(joint.get("ref", 0.0)))
                axis = _floats(joint.get("axis"), (0, 0, 1))
                if kind == "slide":
                    pos = pos + rot @ (axis * angle)
                else:
                    anchor = _floats(joint.get("pos"), (0, 0, 0))
                    turned = rot @ _axis_rotation(axis, angle)
                    pos = pos + rot @ anchor - turned @ anchor
                    rot = turned
            frames[body.get("name")] = (rot, pos)
            walk(body, rot, pos)

    walk(worldbody, np.eye(3), np.zeros(3))
    return frames


def _same_point(a, b, radius):
    """True when two geom positions agree to within the capsule-matching
    tolerance (absolute, plus a fraction of the capsule's radius)."""
    return bool(np.linalg.norm(np.asarray(a) - np.asarray(b))
                <= CAPSULE_MATCH_TOLERANCE_M
                + CAPSULE_MATCH_TOLERANCE_RELATIVE * radius)


def merge_capsules(root):
    """Turn each collision cylinder with a sphere of its radius on each end of
    its axis back into one native ``capsule`` geom.

    URDF has no capsule, so a joint-config capsule primitive reaches the
    converter as exactly that cylinder + two spheres (see
    :func:`sw2robot.exporter.collision.urdf_shapes`).  Their union IS the
    capsule, so the merge changes no geometry; MuJoCo just gets the shape it
    collides fastest and smoothest.

    Parameters
    ----------
    root : xml.etree.ElementTree.Element
        The MJCF ``<mujoco>`` element, changed in place.

    Returns
    -------
    int
        Number of capsules made.
    """
    made = 0
    for body in root.iter("body"):
        geoms = [g for g in body.findall("geom")
                 if g.get("group") == _COLLISION_GROUP]
        spheres = [g for g in geoms if g.get("type") == "sphere"]
        for cyl in [g for g in geoms if g.get("type") == "cylinder"]:
            radius, half = _floats(cyl.get("size"), (0.0, 0.0))[:2]
            pos = _floats(cyl.get("pos"), (0.0, 0.0, 0.0))
            axis = _quat_matrix(_floats(cyl.get("quat"),
                                        (1.0, 0.0, 0.0, 0.0)))[:, 2]
            caps = []
            for end in (pos + half * axis, pos - half * axis):
                match = next(
                    (s for s in spheres if s not in caps
                     and abs(_floats(s.get("size"), (0.0,))[0] - radius)
                     <= CAPSULE_MATCH_TOLERANCE_RELATIVE * radius
                     and _same_point(_floats(s.get("pos"), (0.0, 0.0, 0.0)),
                                     end, radius)), None)
                if match is None:
                    break
                caps.append(match)
            if len(caps) != 2:
                continue
            for cap in caps:
                body.remove(cap)
                spheres.remove(cap)
            cyl.set("type", "capsule")
            made += 1
    return made


def _merge_capsules_file(mjcf_path):
    """:func:`merge_capsules` on an MJCF file; returns the count."""
    tree = ET.parse(mjcf_path)
    made = merge_capsules(tree.getroot())
    if made:
        ET.indent(tree, space="  ")
        with open(mjcf_path, "wb") as stream:
            tree.write(stream, encoding="utf-8", xml_declaration=False)
    return made


def _mesh_vertices(asset_dir, filename, scale=None):
    import trimesh
    mesh = trimesh.load(os.path.join(asset_dir, filename), process=False)
    vertices = np.asarray(mesh.vertices, dtype=float)
    if scale is not None:
        vertices = vertices * np.asarray(scale, dtype=float)
    return vertices


def _collision_points(body_el, frame, mesh_files, asset_dir):
    """World-frame vertices of every collision geom on ``body_el``."""
    body_R, body_p = frame
    points = []
    for geom in body_el.findall("geom"):
        if geom.get("group") != _COLLISION_GROUP:
            continue
        geom_R = _quat_matrix(_floats(geom.get("quat"), (1, 0, 0, 0)))
        geom_p = _floats(geom.get("pos"), (0, 0, 0))
        gtype = geom.get("type")
        if gtype == "mesh":
            entry = mesh_files.get(geom.get("mesh"))
            if entry is None:
                continue
            local = _mesh_vertices(asset_dir, entry[0], entry[1])
        elif gtype == "box":
            half = _floats(geom.get("size"), (0, 0, 0))
            local = np.array([[sx * half[0], sy * half[1], sz * half[2]]
                              for sx in (-1, 1) for sy in (-1, 1)
                              for sz in (-1, 1)], dtype=float)
        elif gtype == "sphere":
            radius = float(_floats(geom.get("size"), (0,))[0])
            local = np.array([[0.0, 0.0, -radius], [0.0, 0.0, radius]])
        elif gtype == "cylinder":
            size = _floats(geom.get("size"), (0, 0))
            radius, half_length = float(size[0]), float(size[1])
            local = np.array([[sx * radius, sy * radius, sz * half_length]
                              for sx in (-1, 1) for sy in (-1, 1)
                              for sz in (-1, 1)], dtype=float)
        else:
            continue
        if len(local) == 0:
            continue
        points.append((body_R @ (geom_R @ local.T + geom_p[:, None])).T + body_p)
    if not points:
        return np.zeros((0, 3))
    return np.vstack(points)


def _mesh_file_map(root):
    """``{asset name: (filename, scale or None)}`` from the MJCF ``<asset>``."""
    asset = root.find("asset")
    if asset is None:
        return {}
    out = {}
    for mesh in asset.findall("mesh"):
        scale = mesh.get("scale")
        out[mesh.get("name")] = (
            mesh.get("file"),
            None if scale is None else _floats(scale, (1, 1, 1)))
    return out


def _leaf_bodies(worldbody):
    """Bodies with no child body: the ends of every kinematic chain."""
    return [b for b in worldbody.iter("body") if b.find("body") is None]


def _contact_patch(points):
    """``(centre_xy, lowest_z, radius)`` of the ground-contact patch.

    The patch is the footprint of the vertices nearest the bottom of the link;
    the radius is half its narrower side, so the sphere fits inside the real
    contact face instead of bulging out of it.
    """
    if len(points) == 0:
        return None
    z_min = float(points[:, 2].min())
    z_max = float(points[:, 2].max())
    band = max(_PATCH_BAND_M, _PATCH_BAND_FRACTION * (z_max - z_min))
    bottom = points[points[:, 2] <= z_min + band]
    if len(bottom) == 0:
        return None
    lo = bottom[:, :2].min(axis=0)
    hi = bottom[:, :2].max(axis=0)
    radius = 0.5 * float(min(hi - lo))
    if radius < _MIN_FOOT_RADIUS:
        return None
    return (lo + hi) / 2.0, z_min, radius


# --------------------------------------------------------------- MJCF surgery
def _add_foot_contacts(root, frames, mesh_files, asset_dir, foot_bodies,
                       tags=None):
    """Add a named contact sphere and a site to each foot.

    The sphere is ``<tag>_toe`` and the site is ``<tag>``, where ``tag``
    defaults to the body's own name.  A task config selects contacts by these
    names, and its convention is often the LEG rather than the link -- a body
    called ``FL_foot`` wanting ``FL_toe`` and ``FL`` -- which no exporter can
    guess, so ``tags`` lets the caller say it.

    Returns ``{body name: (radius, lowest world z)}`` for the feet that got one.
    """
    tags = tags or {}
    added = {}
    for body in foot_bodies:
        name = body.get("name")
        tag = tags.get(name, name)
        frame = frames.get(name)
        if frame is None:
            continue
        points = _collision_points(body, frame, mesh_files, asset_dir)
        patch = _contact_patch(points)
        if patch is None:
            continue
        centre_xy, z_min, radius = patch
        body_R, body_p = frame
        centre_world = np.array([centre_xy[0], centre_xy[1], z_min + radius])
        touch_world = np.array([centre_xy[0], centre_xy[1], z_min])
        centre_local = body_R.T @ (centre_world - body_p)
        touch_local = body_R.T @ (touch_world - body_p)

        geom_name = f"{tag}_toe"
        if not any(g.get("name") == geom_name for g in body.findall("geom")):
            ET.SubElement(body, "geom", {
                "name": geom_name,
                "type": "sphere",
                "size": f"{radius:.9g}",
                "pos": " ".join(f"{v:.9g}" for v in centre_local),
                "group": _COLLISION_GROUP,
                "rgba": "0.1 0.1 0.1 1",
            })
        # site names are global, and the converter has already written every
        # frame link (a tool tip, a CAD coordinate system) as a site: one
        # named like this foot's tag would leave the task reading the frame
        # instead of the touch point, so that is refused, not papered over
        taken = [s for s in root.iter("site") if s.get("name") == tag]
        ours = [s for s in body.findall("site") if s.get("name") == tag
                and np.allclose(_floats(s.get("pos"), (0, 0, 0)), touch_local,
                                atol=1e-9)]
        if taken and not ours:
            raise ValueError(
                f"foot site name {tag!r} is already taken by a frame link of "
                "the same name; rename that link or pass another tag in "
                "foot_links")
        if not taken:
            ET.SubElement(body, "site", {
                "name": tag,
                "pos": " ".join(f"{v:.9g}" for v in touch_local),
                "size": _SITE_MARKER_SIZE, "group": _SITE_GROUP,
                "rgba": "1 0 0 1",
            })
        added[tag] = (radius, z_min)
    return added


def _add_imu(root, base_body):
    """IMU site on the base plus the sensors a locomotion task reads by name."""
    if base_body is None:
        return False
    if not any(s.get("name") == _IMU_SITE for s in base_body.findall("site")):
        ET.SubElement(base_body, "site", {
            "name": _IMU_SITE, "pos": "0 0 0",
            "size": _SITE_MARKER_SIZE, "group": _SITE_GROUP,
            "rgba": "0 1 0 1",
        })
    sensor = root.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(root, "sensor")
    existing = {s.get("name") for s in sensor}
    for tag, name in _SENSORS:
        if name not in existing:
            ET.SubElement(sensor, tag, {"name": name, "site": _IMU_SITE})
    if _ANGMOM_SENSOR not in existing:
        ET.SubElement(sensor, "subtreeangmom",
                      {"name": _ANGMOM_SENSOR, "body": base_body.get("name")})
    return True


def _base_body(worldbody, base_link=None):
    """The body of the model's base link ``base_link``
    (:func:`~.ros_export.urdf_base_link`), or the first body under
    ``<worldbody>`` when no name is given; None when it holds no body.

    Under a ``world_link:`` root named after a frame the converter makes
    that root the first body, with the base link welded below it, so the
    first body is not the base then.

    Raises
    ------
    ValueError
        When ``base_link`` names no body of the model.
    """
    bodies = worldbody.findall("body")
    if not bodies:
        # no body at all: nothing to hold an IMU, and whether such a model
        # may leave is the output gate's call (require_loadable_mjcf)
        return None
    if base_link is None:
        return bodies[0]
    body = next((b for b in worldbody.iter("body")
                 if b.get("name") == base_link), None)
    if body is None:
        raise ValueError(f"base link {base_link!r} is no body of the MJCF; "
                         "the IMU has nowhere to go")
    return body


def _measured(root):
    """Read back what the converter derived: per-joint damping and base height.

    The damping is :func:`_apply_joint_dynamics_file`'s and the base height
    ``urdf_to_mjcf``'s (``home_base_height='auto'``), so the numbers are taken
    from the model written rather than recomputed and risk disagreeing.
    """
    damping = {}
    for body in root.iter("body"):
        for joint in body.findall("joint"):
            if joint.get("damping"):
                damping[joint.get("name")] = float(joint.get("damping"))
    base_height = 0.0
    if next(root.iter("freejoint"), None) is not None:
        key = _home_key(root)
        if key is not None and key.get("qpos"):
            base_height = float(key.get("qpos").split()[2])
    return damping, base_height


def _urdf_dynamics(joint_el):
    """``(damping, friction)`` of a URDF ``<joint>``'s ``<dynamics>``; 0 when absent."""
    dyn = joint_el.find("dynamics")
    if dyn is None:
        return 0.0, 0.0
    return (float(dyn.get("damping") or 0.0),
            float(dyn.get("friction") or 0.0))


# the velocity gain of a joint whose servo has no torque-speed slope (no
# effort / velocity, or back-EMF damping off), the converter's own default
VELOCITY_KV_UNDAMPED = 1.0

# MuJoCo's own <option timestep> when the model states none (the converter
# writes none): https://mujoco.readthedocs.io/en/stable/XMLreference.html#option
MUJOCO_DEFAULT_TIMESTEP = 0.002

# the time constant MuJoCo gives a constraint that states none (the mimic
# equalities the converter writes; solref's default):
# https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters
MUJOCO_DEFAULT_CONSTRAINT_TIME = 0.02
# the time constant a closed loop is held with, in timesteps (close_loops)
LOOP_CONSTRAINT_STEPS = 2
# the damping of a joint a closed loop decides, as a fraction of the
# back-EMF damping its own effort / velocity would give
# (see :func:`loop_joint_damping`)
LOOP_JOINT_DAMPING_FRACTION = 0.1


def _timestep(root):
    """The timestep (s) of an MJCF model."""
    option = root.find("option")
    if option is None or not option.get("timestep"):
        return MUJOCO_DEFAULT_TIMESTEP
    return float(option.get("timestep"))


def _servo_damping(joint_el):
    """Back-EMF damping of the servo driving a URDF ``<joint>``; 0 when none.

    The one rule for it: a joint's ``effort / velocity`` (the converter's
    :func:`~skrobot.utils.mjcf_converter._backemf_damping`, the torque-speed
    slope of the motor driving it).  Asked only for a joint an actuator of the
    MJCF drives: a joint without one (a ``<mimic>`` follower, moved by its
    equality) has no motor, and its URDF ``<limit>`` (often defaults) says
    nothing about one -- it gets :func:`passive_joint_damping` instead.
    """
    from types import SimpleNamespace

    from skrobot.utils.mjcf_converter import _backemf_damping

    limit_el = joint_el.find("limit")
    if limit_el is None:
        return 0.0
    return _backemf_damping(SimpleNamespace(
        effort=float(limit_el.get("effort") or 0.0),
        velocity=float(limit_el.get("velocity") or 0.0))) or 0.0


def passive_joint_damping(inertia, constraint_time):
    """Damping a joint that no servo drives gets in MuJoCo.

    Such a joint (a ``<mimic>`` follower) has no motor, so no back-EMF slope -- but with no damping at all MuJoCo
    lets it ring against the constraint that moves it, and a light linkage
    diverges.  A MuJoCo constraint pulls like a spring and damper with the
    rate ``2 / constraint_time``; the joint gets that same rate,
    ``2 * inertia / constraint_time``.  It then follows the constraint
    about two time constants behind (0.04 s for a follower).  A motor's
    slope on a follower is far larger against a light link: it made the
    joint lag by seconds.  A closed loop's joint has its own rule,
    :func:`loop_joint_damping`.

    Parameters
    ----------
    inertia : float
        What the joint moves (:func:`joint_inertia`, armature included):
        kg*m^2 about a hinge, kg along a slide.
    constraint_time : float
        The time constant of the constraint that moves it (s).

    Returns
    -------
    float
        N*m*s/rad on a hinge, N*s/m on a slide.  This is a numerical
        necessity of MuJoCo, not a property of the CAD.
    """
    return 2.0 * inertia / constraint_time


def loop_joint_damping(joint_el):
    """Damping of a joint a closed loop decides; 0 when its URDF ``<limit>``
    gives no effort and velocity to take it from.

    No servo drives it either, but its own inertia is no measure here
    (:func:`passive_joint_damping`): the loop puts the driver's torque on
    parts of a few grams, which rang up and diverged with so little, and one
    that carries a whole arm froze with so much.  It gets
    :data:`LOOP_JOINT_DAMPING_FRACTION` of the slope its own ``effort /
    velocity`` give; the whole slope, reflected through the loop, would hold
    the driver back.  Like the other, not a property of the CAD.
    """
    return LOOP_JOINT_DAMPING_FRACTION * _servo_damping(joint_el)


def joint_inertia(urdf_root, joint_name):
    """What a URDF joint moves at the zero pose: kg*m^2 about a hinge's axis,
    kg along a slide.

    The joint's child link and every link below it, each inertia taken about
    the joint's axis -- the diagonal of MuJoCo's mass matrix at that pose
    (``dof_M0``), without armature.  Read from the URDF so it is the same
    with or without MuJoCo installed.
    """
    from .geometry import urdf_origin_matrix

    joints = {j.get("name"): j for j in urdf_root.findall("joint")}
    links = {link.get("name"): link for link in urdf_root.findall("link")}
    below = {}
    for j in joints.values():
        below.setdefault(j.find("parent").get("link"), []).append(j)
    joint = joints[joint_name]
    axis_el = joint.find("axis")
    axis = np.array([float(v) for v in (
        axis_el.get("xyz") if axis_el is not None else "1 0 0").split()])
    axis = axis / np.linalg.norm(axis)
    slide = joint.get("type") == "prismatic"
    total = 0.0
    # child link frames relative to the joint's frame (the child's frame at
    # the zero pose)
    stack = [(joint.find("child").get("link"), np.eye(4))]
    while stack:
        name, pose = stack.pop()
        inertial = links[name].find("inertial") if name in links else None
        mass_el = inertial.find("mass") if inertial is not None else None
        if mass_el is not None:
            mass = float(mass_el.get("value"))
            if slide:
                total += mass
            else:
                frame = pose @ urdf_origin_matrix(inertial.find("origin"))
                el = inertial.find("inertia")
                k = {key: float(el.get(key) or 0.0) if el is not None
                     else 0.0 for key in
                     ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}
                tensor = np.array([[k["ixx"], k["ixy"], k["ixz"]],
                                   [k["ixy"], k["iyy"], k["iyz"]],
                                   [k["ixz"], k["iyz"], k["izz"]]])
                rot, com = frame[:3, :3], frame[:3, 3]
                total += float(axis @ rot @ tensor @ rot.T @ axis) \
                    + mass * float(com @ com - (axis @ com) ** 2)
        for child in below.get(name, ()):
            stack.append((child.find("child").get("link"),
                          pose @ urdf_origin_matrix(child.find("origin"))))
    return total


def _apply_joint_dynamics_file(mjcf_path, urdf_root, *, backemf_damping,
                               velocity_kv=None, armature=0.0,
                               loop_joints=()):
    """Write each joint's damping and friction onto its MJCF ``<joint>``.

    This is the one place the MJCF's joint damping is decided (the converter
    is asked for none).  A joint an actuator drives gets its servo's damping
    (:func:`_servo_damping`, when ``backemf_damping``), the motor's
    torque-speed slope; a joint none drives gets
    :func:`passive_joint_damping` of its own inertia (``armature``
    included), one of ``loop_joints`` :func:`loop_joint_damping`.  Added to either is the URDF's ``<dynamics damping>``;
    ``<dynamics friction>`` becomes ``frictionloss``.  The pinned converter
    reads no ``<dynamics>``.

    A ``<velocity>`` actuator on a joint with a slope ``b`` becomes that
    motor: ``b * cmd - b * v``, the ``- b * v`` being the joint damping and
    ``b * cmd`` a plain ``<general>`` gain.  It reaches the commanded speed
    without load, gives the effort at stall, and slows under load along the
    motor's slope; ``|b * cmd|`` never exceeds the effort inside its
    ``ctrlrange``, so the force clamp never acts, and the damping stays where
    MuJoCo integrates it implicitly (a ``kv`` whose force is clamped is not).
    ``velocity_kv`` instead keeps every ``<velocity>`` servo with that gain;
    a servo without a slope keeps :data:`VELOCITY_KV_UNDAMPED`.

    Returns ``(dynamics, passive)``: ``{joint name: (damping, friction)}`` of
    the URDF ``<dynamics>`` values written, and ``{joint name: damping}`` of
    the passive damping added.
    """
    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    actuators = root.find("actuator")
    servos = {a.get("joint"): a for a in (
        actuators if actuators is not None else ()) if a.get("joint")}
    mjcf_joints = {j.get("name"): j for body in root.iter("body")
                   for j in body.findall("joint")}
    written = {}
    passive = {}
    for joint_el in urdf_root.findall("joint"):
        name = joint_el.get("name")
        joint = mjcf_joints.get(name)
        if joint is None:
            continue
        damping, friction = _urdf_dynamics(joint_el)
        if damping or friction:
            written[name] = (damping, friction)
        servo_el = servos.get(name)
        if servo_el is None:
            extra = (loop_joint_damping(joint_el) if name in loop_joints
                     else passive_joint_damping(
                         joint_inertia(urdf_root, name) + armature,
                         MUJOCO_DEFAULT_CONSTRAINT_TIME))
            passive[name] = extra
        else:
            extra = _servo_damping(joint_el) if backemf_damping else 0.0
            if servo_el.tag == "velocity":
                _set_velocity_servo(servo_el, extra, velocity_kv)
        total = damping + extra
        if total:
            joint.set("damping", f"{total:.9g}")
        if friction:
            joint.set("frictionloss", f"{friction:.9g}")
    ET.indent(tree, space="  ")
    with open(mjcf_path, "wb") as stream:
        tree.write(stream, encoding="utf-8", xml_declaration=False)
    return written, passive


def _set_velocity_servo(servo_el, slope, velocity_kv):
    """Make a converter ``<velocity>`` actuator the motor of slope ``slope``
    (see :func:`_apply_joint_dynamics_file`)."""
    if velocity_kv is not None or not slope:
        kv = VELOCITY_KV_UNDAMPED if velocity_kv is None else velocity_kv
        servo_el.set("kv", f"{kv:.9g}")
        return
    servo_el.tag = "general"
    servo_el.attrib.pop("kv", None)
    servo_el.set("gainprm", f"{slope:.9g}")
    servo_el.set("biastype", "none")


def add_rl_extras(mjcf_path, *, foot_contacts=True,
                  imu_sensors=True, foot_links=None, base_link=None):
    """Add to a converted MJCF the parts that are specific to THIS robot.

    ``base_link`` names the body the IMU goes on, the URDF's base link
    (:func:`~.ros_export.urdf_base_link`); without it, the first body.

    Everything derivable from the URDF alone -- servo damping, the home
    keyframe and its base height -- is the converter's job and is already done
    by the time this runs.  What is left needs to know what the links MEAN: which
    of them are feet, and where the IMU goes.

    A contact sphere is tangent to its foot's lowest point, so it never reaches
    below the geometry the base height was measured against and the home pose
    still rests exactly on the floor.

    Returns a report dict describing the model, so callers (and the tests) can
    see the derived numbers instead of having to re-measure them.
    """
    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"{mjcf_path} has no <worldbody>")

    asset_dir = os.path.join(os.path.dirname(os.path.abspath(mjcf_path)),
                             _meshdir(root))
    mesh_files = _mesh_file_map(root)
    angles = _home_angles(root)
    frames = _world_frames(worldbody, angles)

    damping, base_height = _measured(root)
    report = {"damping": damping, "feet": {}, "imu": False,
              "base_height": base_height,
              "off_zero": _off_zero(root, angles)}

    if foot_contacts:
        tags = dict(foot_links) if isinstance(foot_links, dict) else {}
        if foot_links:
            wanted = set(foot_links)
            bodies = [b for b in worldbody.iter("body")
                      if b.get("name") in wanted]
        else:
            bodies = _leaf_bodies(worldbody)
        report["feet"] = _add_foot_contacts(root, frames, mesh_files,
                                            asset_dir, bodies, tags=tags)

    if imu_sensors:
        report["imu"] = _add_imu(root, _base_body(worldbody, base_link))

    ET.indent(tree, space="  ")
    with open(mjcf_path, "wb") as stream:
        tree.write(stream, encoding="utf-8", xml_declaration=False)
    return report


def _principal_moments(inertia_el):
    """Ascending principal moments of a URDF ``<inertia>`` element."""
    ixx, ixy, ixz, iyy, iyz, izz = (float(inertia_el.get(k, 0.0)) for k in (
        "ixx", "ixy", "ixz", "iyy", "iyz", "izz"))
    tensor = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
    return np.linalg.eigvalsh(tensor)


def balance_inertias(root, urdf_root):
    """Make every ``<inertial diaginertia>`` satisfy MuJoCo's A + B >= C.

    The converter already brings the URDF's principal moments to A + B >= C,
    but prints them to 9 significant digits, and that rounding can leave C a
    hair above A + B -- which MuJoCo refuses.  Such a C is lowered to exactly
    A + B, the smallest change that satisfies MuJoCo.  A URDF whose own
    moments break the inequality by more than its printed precision explains
    has a wrong inertia in the CAD, and is refused here naming the link,
    rather than silently replaced.

    Returns
    -------
    list of str
        One line per corrected link, with the size of the change.

    Raises
    ------
    ValueError
        Naming the link whose URDF inertia breaks the triangle inequality.
    """
    urdf_inertia = {}
    for link in urdf_root.findall("link"):
        inertia = link.find("inertial/inertia")
        if inertia is not None:
            urdf_inertia[link.get("name")] = inertia
    notes = []
    for body in root.iter("body"):
        name = body.get("name")
        if name in urdf_inertia:
            lo, mid, hi = _principal_moments(urdf_inertia[name])
            if hi - (lo + mid) > _TRIANGLE_TOLERANCE * abs(hi):
                raise ValueError(
                    f"link '{name}': its URDF inertia breaks the triangle "
                    f"inequality A + B >= C (principal moments {lo:.6g}, "
                    f"{mid:.6g}, {hi:.6g}: C exceeds A + B by "
                    f"{hi - lo - mid:.3g} kg m^2); MuJoCo cannot hold it -- "
                    "check the part's mass properties in the CAD")
        inertial = body.find("inertial")
        if inertial is None or not inertial.get("diaginertia"):
            continue
        moments = [float(v) for v in inertial.get("diaginertia").split()]
        order = np.argsort(moments)
        a, b, c = (moments[i] for i in order)
        if a + b >= c:
            continue
        moments[order[2]] = a + b
        inertial.set("diaginertia",
                     " ".join(repr(float(v)) for v in moments))
        notes.append(f"link '{name}': largest principal moment lowered by "
                     f"{c - (a + b):.3g} kg m^2 ({(c - (a + b)) / c:.2g} of "
                     "it) to satisfy MuJoCo's A + B >= C")
    return notes


def _balance_inertias_file(mjcf_path, urdf_root):
    tree = ET.parse(mjcf_path)
    notes = balance_inertias(tree.getroot(), urdf_root)
    if notes:
        tree.write(mjcf_path, encoding="utf-8", xml_declaration=False)
    return notes


_THIN_MESH = re.compile(r"mesh volume is too small: (\S+)")
_FLAT_MESH = re.compile(r"mesh surface area is too small: (\S+)")


def _shell_thin_meshes_file(mjcf_path):
    """Change only the meshes MuJoCo itself refuses, until the model compiles.

    MuJoCo computes every mesh's volume and surface area at compile time, even
    when the body takes its inertia from ``<inertial>`` and the geom
    contributes nothing.  MuJoCo is asked, one compile at a time, and decides
    which meshes it refuses; nothing here re-derives its thresholds:

    * a mesh too thin for a volume ("mesh volume is too small") gets
      ``inertia="shell"``;
    * a mesh with no surface area to speak of ("mesh surface area is too
      small") is left out, with every geom that shows it.  Shell inertia does
      not help such a mesh, and a piece without area has nothing to show: a
      ``.glb`` keeps one piece per body or colour, and a sliver of a detailed
      part comes out as a few degenerate triangles.

    Every body here carries the URDF's ``<inertial>``, so neither change
    touches a mass or an inertia, and a body whose geometry was all such
    pieces stays in the model with its mass.  Without MuJoCo installed nothing
    is done; the export says so once (:func:`_produce_mjcf_package`).

    Returns
    -------
    list of str
        Notes on what was changed: one line per mesh given shell inertia, one
        line saying how many meshes were left out.
    """
    from .output_gate import mujoco_module
    mujoco = mujoco_module()
    if mujoco is None:
        return []
    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    asset = root.find("asset")
    meshes = {m.get("name"): m for m in root.iter("mesh")}
    notes, dropped = [], []
    while True:
        try:
            mujoco.MjModel.from_xml_path(mjcf_path)
            break
        except ValueError as exc:
            thin = _THIN_MESH.search(str(exc))
            flat = _FLAT_MESH.search(str(exc))
            match = thin or flat
            mesh = meshes.get(match.group(1)) if match else None
            if mesh is None or (thin and mesh.get("inertia") == "shell"):
                break   # not ours to fix; the output gate reports it
        if thin:
            mesh.set("inertia", "shell")
            notes.append(f"mesh '{mesh.get('name')}' encloses too little "
                         "volume for MuJoCo; its inertia set to shell (the "
                         "body's inertia is the URDF's <inertial>)")
        else:
            name = meshes.pop(mesh.get("name")).get("name")
            asset.remove(mesh)
            # the package ships no file its model does not use
            stl = os.path.join(os.path.dirname(mjcf_path), _meshdir(root),
                               mesh.get("file") or "")
            shared = any(m.get("file") == mesh.get("file")
                         for m in meshes.values())
            if not shared and os.path.isfile(stl):
                os.remove(stl)
            for parent in list(root.iter()):
                for geom in parent.findall("geom"):
                    if geom.get("type") == "mesh" and geom.get("mesh") == name:
                        parent.remove(geom)
            dropped.append(name)
        tree.write(mjcf_path, encoding="utf-8", xml_declaration=False)
    if dropped:
        notes.append(f"{len(dropped)} mesh piece(s) with too little surface "
                     "area for MuJoCo left out of the model, with their geoms "
                     "(the bodies keep their URDF <inertial>): "
                     + ", ".join(dropped))
    return notes


def _meshdir(root):
    compiler = root.find("compiler")
    if compiler is None:
        return "assets"
    return compiler.get("meshdir") or "assets"


def _set_model_name(mjcf_path, robot_name):
    """Name the MJCF after the assembly, not after the staging URDF's stem."""
    tree = ET.parse(mjcf_path)
    tree.getroot().set("model", robot_name)
    with open(mjcf_path, "wb") as stream:
        tree.write(stream, encoding="utf-8", xml_declaration=False)


# ------------------------------------------------------------------- the export
_README = """# {pkg}

MuJoCo model exported by sw2robot from the SolidWorks assembly `{robot}`.

    mjcf/{stem}.xml   the model
    mjcf/assets/      its binary-STL mesh assets

Load it with:

    import mujoco
    model = mujoco.MjModel.from_xml_path("mjcf/{stem}.xml")
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)   # the "home" keyframe

What the exporter derived from the CAD, rather than guessed:

{notes}
"""


class MeshUnreadableError(ValueError):
    """A mesh the URDF names cannot be read: MuJoCo's converter would leave
    it out of the model without failing."""


def _check_meshes_readable(urdf_path, urdf_root):
    """Raise :class:`MeshUnreadableError` naming the link when a mesh file
    its ``<visual>`` or ``<collision>`` names cannot be read as a mesh with
    faces, as a damaged source mesh fails the ROS export."""
    import trimesh

    urdf_dir = os.path.dirname(urdf_path)
    # package://<pkg>/<rel>: the URDF is <pkg>/urdf/<name>.urdf
    packages = os.path.dirname(os.path.dirname(urdf_dir))
    done = set()
    for link in urdf_root.findall("link"):
        for mesh in link.findall("./*/geometry/mesh"):
            ref = mesh.get("filename") or ""
            if ref.startswith("package://"):
                path = os.path.join(packages, ref[len("package://"):])
            else:
                path = os.path.join(urdf_dir, ref)
            path = os.path.normpath(path)
            if path in done:
                continue
            try:
                loaded = trimesh.load(path, force="mesh")
                faces = len(loaded.faces)
            except Exception as e:
                # trimesh raises many kinds for a damaged file
                raise MeshUnreadableError(
                    f"link {link.get('name')!r}: mesh {ref!r} cannot be "
                    f"read ({e!r})") from e
            if not faces:
                raise MeshUnreadableError(
                    f"link {link.get('name')!r}: mesh {ref!r} has no faces")
            done.add(path)


def write_mjcf_package(pkg_dir, robot_name, dest_dir, *, pkg_name=None,
                       mjcf_name=None, collision="copy",
                       coacd_quality="balanced", merge_fixed=True, colors=None,
                       loop_closures=None, floating_base=True,
                       actuator="position", actuator_kp=50.0, actuator_kv=None,
                       armature=0.0, self_collision=False, add_ground=True,
                       backemf_damping=True, foot_contacts=None,
                       foot_links=None, imu_sensors=None, home=None,
                       progress=None, mass_only=None, urdf_text=None,
                       warn=None, options=None):
    """Write a MuJoCo package under ``dest_dir`` and return its directory.

    Parameters
    ----------
    pkg_dir : str
        A built sw2robot package directory (the one holding ``urdf/`` and
        ``meshes/``), the same input :func:`write_ros_description_package`
        takes.
    robot_name : str
        The robot/URDF name inside ``pkg_dir``.
    dest_dir : str
        Where the ``<robot>_mjcf`` directory is created.
    collision, coacd_quality, merge_fixed, colors, loop_closures, mass_only,
    urdf_text
        Passed through to the URDF rebuild; see
        :func:`sw2robot.exporter.ros_export.build_ros_description`.
        ``merge_fixed`` defaults to True here because MuJoCo has no use for one
        body per screw.
    floating_base : bool
        Give the base a free joint.  On for a legged robot; turn it off for an
        arm bolted to a table.
    actuator : {'position', 'velocity', 'motor'}
        Actuator type emitted per joint.
    actuator_kp : float
        Gain of the position actuators.
    actuator_kv : float or None
        Velocity gain: the D term of the position actuators (1 when None),
        and the gain of the velocity actuators.  ``None`` gives each
        velocity actuator its joint's own ``effort / velocity`` (the motor's
        torque-speed slope, see :func:`_apply_joint_dynamics_file`).
    armature : float
        Rotor inertia reflected through the gearbox, added to every joint.  A
        CAD model cannot supply this -- it depends on the motor and gear ratio
        -- so it defaults to 0 and is left to the caller.
    self_collision : bool
        Keep full self-collision.  Off by default: neighbouring links of a CAD
        assembly touch by construction, which blows up at spawn time.
    backemf_damping : bool
        Derive each joint's damping from its own ``effort / velocity`` limits.
        Turn it OFF when the consumer supplies its own actuator model (mjlab's
        ``viscous_damping``, for one) -- otherwise both apply and the joint is
        damped twice.
    foot_contacts : bool or None
        Add a contact sphere + site to each chain end.  Defaults to
        ``floating_base``: it is a legged-robot thing.
    foot_links : list of str, dict, or None
        Use exactly these links as feet instead of auto-detecting chain ends.
        A dict maps each link to the name its contact sphere and site take:
        ``{'FL_foot': 'FL'}`` emits ``FL_toe`` and ``FL``, which is the
        convention locomotion task configs usually match on.
    imu_sensors : bool or None
        Add the IMU site and named sensors.  Defaults to ``floating_base``.
    home : dict or None
        ``{joint name: angle}`` for the ``home`` keyframe, passed to the
        converter; it puts a joint not named here at the value of its range
        nearest to 0, and a mimic joint where its equality puts it.  The foot
        contacts are placed for the pose the keyframe then holds.
        The base height in that keyframe is computed so nothing starts below the
        floor.
    warn : callable or None
        Called with the one line saying the package was not checked with
        MuJoCo, when MuJoCo is not installed; printed by default.

    options : PackageOptions or None
        A :class:`~.package_options.PackageOptions` whose ``mujoco`` gives
        ``pkg_name``, ``mjcf_name``, ``collision``, ``coacd_quality``,
        ``merge_fixed``, ``floating_base``, ``actuator``, ``actuator_kp``,
        ``actuator_kv``, ``armature``, ``self_collision`` and
        ``backemf_damping`` instead of those keywords.

    Returns
    -------
    str
        Path to the written package directory.

    Raises
    ------
    TypeError
        When ``options`` and one of the keywords it stands for are given.
    """
    opts = _mujoco_options(options, pkg_name=pkg_name, mjcf_name=mjcf_name,
                           collision=collision, coacd_quality=coacd_quality,
                           merge_fixed=merge_fixed,
                           floating_base=floating_base, actuator=actuator,
                           actuator_kp=actuator_kp, actuator_kv=actuator_kv,
                           armature=armature, self_collision=self_collision,
                           backemf_damping=backemf_damping)
    from .ros_export import _write_files

    # made in a folder of its own, then put in place as the ROS package is:
    # a conversion that fails leaves the earlier package as it was
    pkg, files = _built_mjcf_files(
        pkg_dir, robot_name, opts, colors=colors,
        loop_closures=loop_closures, add_ground=add_ground,
        foot_contacts=foot_contacts, foot_links=foot_links,
        imu_sensors=imu_sensors, home=home, progress=progress,
        mass_only=mass_only, urdf_text=urdf_text, warn=warn)
    _write_files(dest_dir, files)
    return os.path.join(os.path.abspath(dest_dir), pkg)


def _mujoco_options(options, **kwargs):
    """The :class:`~.package_options.MujocoOptions` of a MuJoCo writer:
    ``options.mujoco``, else what its keywords ``kwargs`` mean.

    Raises
    ------
    TypeError
        When both are given: one of them would be ignored."""
    from .package_options import MujocoOptions, mujoco_options_from_kwargs
    given = mujoco_options_from_kwargs(**kwargs)
    if options is None:
        return given
    if given != MujocoOptions():
        raise TypeError("pass the package options either as options= or as "
                        "keywords, not both")
    return options.mujoco or MujocoOptions()


#: the keywords of :func:`write_mjcf_package` that
#: :class:`~.package_options.MujocoOptions` stands for
_OPTION_KEYWORDS = ("pkg_name", "mjcf_name", "collision", "coacd_quality",
                    "merge_fixed", "floating_base", "actuator", "actuator_kp",
                    "actuator_kv", "armature", "self_collision",
                    "backemf_damping")


def build_mjcf_package(pkg_dir, robot_name, *, options=None, **kwargs):
    """The same package as :func:`write_mjcf_package`, as in-memory files.

    Takes the keywords of :func:`write_mjcf_package` (``options`` among
    them) but ``dest_dir``.  Returns ``(pkg, [(arcname, bytes), ...])`` so
    a caller that ships a download -- the web editor -- does not have to
    invent a directory to write into first.  ``arcname`` is
    package-relative-with-prefix, matching what
    :func:`sw2robot.exporter.ros_export.build_ros_description` returns.
    """
    opts = _mujoco_options(options, **{k: kwargs.pop(k)
                                       for k in _OPTION_KEYWORDS
                                       if k in kwargs})
    return _built_mjcf_files(pkg_dir, robot_name, opts, **kwargs)


def _built_mjcf_files(pkg_dir, robot_name, opts, **kwargs):
    """``(pkg, files)`` of :func:`build_mjcf_package` for the
    :class:`~.package_options.MujocoOptions` ``opts``."""
    pkg = mjcf_pkg_name(robot_name, opts.pkg_name)
    out_dir = tempfile.mkdtemp(prefix="sw2robot-mjcf-out-")
    try:
        out_root = os.path.join(out_dir, pkg)
        _produce_mjcf_package(pkg_dir, robot_name, out_root, opts, pkg=pkg,
                              **kwargs)
        files = []
        for dirpath, _dirs, names in os.walk(out_root):
            for name in sorted(names):
                path = os.path.join(dirpath, name)
                arc = os.path.relpath(path, out_dir).replace(os.sep, "/")
                with open(path, "rb") as f:
                    files.append((arc, f.read()))
        return pkg, files
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def _produce_mjcf_package(pkg_dir, robot_name, out_root, opts, *, pkg,
                          colors=None, loop_closures=None, add_ground=True,
                          foot_contacts=None, foot_links=None,
                          imu_sensors=None, home=None, progress=None,
                          mass_only=None, urdf_text=None, warn=None):
    """Fill ``out_root`` with the MuJoCo package of the
    :class:`~.package_options.MujocoOptions` ``opts``; return the extras
    report.

    ``warn`` gets the line :func:`~.output_gate.mujoco_unchecked_line` once
    when MuJoCo is not installed (default: printed): the MuJoCo steps are
    then skipped, and this is the one place that says so.
    """
    from skrobot.urdf import urdf_to_mjcf

    from .output_gate import mujoco_module, mujoco_unchecked_line

    mjcf_name, collision, coacd_quality, merge_fixed = (
        opts.mjcf_name, opts.collision, opts.coacd_quality, opts.merge_fixed)
    floating_base, actuator, actuator_kp, actuator_kv = (
        opts.floating_base, opts.actuator, opts.kp, opts.kv)
    armature, self_collision, backemf_damping = (
        opts.armature, opts.self_collision, opts.backemf_damping)

    if foot_contacts is None:
        foot_contacts = floating_base
    if imu_sensors is None:
        imu_sensors = floating_base

    stem = mjcf_model_stem(robot_name, mjcf_name)
    mjcf_dir = os.path.join(out_root, "mjcf")
    asset_dir = os.path.join(mjcf_dir, "assets")
    mjcf_path = os.path.join(mjcf_dir, stem + ".xml")

    def _report(stage, detail=""):
        if progress is not None:
            progress(stage, detail)

    # 1. rebuild the URDF the way MuJoCo wants it: fixed links merged, origins
    #    baked, meshes in a format trimesh can read.  This is the ROS export's
    #    job and it already does it well, so it runs into a scratch directory
    #    rather than being reimplemented here.
    _report("urdf", "rebuilding URDF for MuJoCo")
    staging = tempfile.mkdtemp(prefix="sw2robot-mjcf-")
    try:
        # the staging package's own name never reaches the output, so it is
        # left at the ROS default rather than derived from a MuJoCo package
        # name that need not be a legal ROS one
        # the closures come back as this URDF has them (folded ends, the
        # root's frame), the ones the ROS 2 package's relay closes
        closures_out = []
        ros_pkg = write_ros_description_package(
            pkg_dir, robot_name, staging, colors=colors,
            collision=collision, coacd_quality=coacd_quality,
            merge_fixed=merge_fixed, loop_closures=loop_closures,
            zero_origins=True, mass_only=mass_only, urdf_text=urdf_text,
            free_root=floating_base, closures_out=closures_out)
        urdf_dir = os.path.join(ros_pkg, "urdf")
        urdfs = sorted(f for f in os.listdir(urdf_dir) if f.endswith(".urdf"))
        if not urdfs:
            raise RuntimeError(f"no URDF was written under {urdf_dir}")
        urdf_path = os.path.join(urdf_dir, urdfs[0])
        urdf_root = ET.parse(urdf_path).getroot()
        unsupported = [f"{j.get('name')} ({j.get('type')})"
                       for j in urdf_root.findall("joint")
                       if is_multi_dof(j.get("type"))]
        if unsupported:
            raise ValueError("MuJoCo conversion cannot preserve these URDF joints: "
                             + ", ".join(unsupported))

        # 2. URDF -> MJCF, with the two things the converter can derive from
        #    that URDF on its own: each joint's back-EMF damping, and the base
        #    height at which the home pose rests on the floor.  The collision
        #    meshes are already the ones `collision` asked for, CoACD parts
        #    included, so it must not decompose them a second time.
        #    The actuators' velocity gain and the back-EMF damping are
        #    integrated implicitly only under ``implicitfast`` (or
        #    ``implicit``); MuJoCo's default Euler takes the actuator ``kv``
        #    explicitly, and on a light link that diverges within a few steps.
        _check_meshes_readable(urdf_path, urdf_root)
        _report("mjcf", "converting to MJCF")
        os.makedirs(asset_dir, exist_ok=True)
        urdf_to_mjcf(
            urdf_path, mjcf_path, mesh_dir=asset_dir,
            floating_base=floating_base,
            add_position_actuators=True, actuator_type=actuator,
            actuator_kp=actuator_kp,
            actuator_kv=VELOCITY_KV_UNDAMPED if actuator_kv is None
            else actuator_kv,
            add_actuator_forcerange=True,
            joint_armature=armature,
            # every joint's damping is decided in _apply_joint_dynamics_file
            joint_damping=0.0,
            add_ground=add_ground, self_collision=self_collision,
            integrator=MJCF_INTEGRATOR,
            home=closed_home(urdf_path, urdf_root, closures_out[0], home)
            if closures_out else dict(home or {}),
            home_base_height="auto",
            convex_decompose_collision=False)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    # a closed loop is held by its cut joint, not by the linear <mimic>
    loops = (_close_loops_file(mjcf_path, urdf_root, closures_out[0])
             if closures_out else [])
    # joint-config capsules reach the converter as cylinder + two spheres
    # (URDF has none); MuJoCo has a native capsule, so give it that
    _merge_capsules_file(mjcf_path)
    # before anything reads the damping back (the report, the README)
    dynamics, passive = _apply_joint_dynamics_file(
        mjcf_path, urdf_root, backemf_damping=backemf_damping,
        velocity_kv=actuator_kv, armature=armature,
        loop_joints=(closures_out[0].get("dependent") or ())
        if closures_out else ())
    _set_model_name(mjcf_path, robot_name)
    for line in _balance_inertias_file(mjcf_path, urdf_root):
        print(f"      NOTE: {line}")
    has_mujoco = mujoco_module() is not None
    if has_mujoco:
        for line in _shell_thin_meshes_file(mjcf_path):
            print(f"      NOTE: {line}")

    # 3. the parts that need to know what the links MEAN: which are feet, and
    #    where the IMU goes.
    _report("extras", "adding foot contacts and sensors")
    report = add_rl_extras(
        mjcf_path, foot_contacts=foot_contacts,
        foot_links=foot_links, imu_sensors=imu_sensors,
        base_link=urdf_base_link(urdf_root))
    if dynamics:
        report["dynamics"] = dynamics
    if passive:
        report["passive_damping"] = passive
    if loops:
        report["loops"] = loops
    # nothing leaves as a MuJoCo package that MuJoCo refuses to load
    from .output_gate import require_loadable_mjcf
    what = f"{pkg}/mjcf/{os.path.basename(mjcf_path)}"
    if has_mujoco:
        require_loadable_mjcf(mjcf_path, what=what)
    else:
        line = mujoco_unchecked_line(what)
        if warn is None:
            print(f"      {line}")
        else:
            warn(line)

    with open_lf(os.path.join(out_root, "README.md")) as f:
        f.write(_README.format(pkg=pkg, robot=robot_name, stem=stem,
                               notes=_readme_notes(report)))
    return report


def _off_zero(root, angles):
    """``{joint name: home qpos}`` of the joints whose range leaves out 0."""
    out = {}
    for joint in root.iter("joint"):
        name = joint.get("name")
        if name not in angles or joint.get("limited") == "false":
            continue
        if not joint.get("range"):
            continue
        low, high = _floats(joint.get("range"), (0, 0))
        if not low <= 0.0 <= high:
            out[name] = angles[name]
    return out


def _readme_notes(report):
    lines = []
    damping = report.get("damping") or {}
    if damping:
        # a robot built from identical servos gets one value on every joint, so
        # grouping keeps this to a line instead of a wall of joint names
        by_value = {}
        for name, value in damping.items():
            by_value.setdefault(round(value, 9), []).append(name)
        source = ("as written, the URDF's `<dynamics damping>` included"
                  if report.get("dynamics")
                  else "from each joint's own `effort / velocity`")
        lines.append(
            f"* joint damping {source} "
            "(N*m*s/rad): "
            + ", ".join("{:.4g} on {} joint{}".format(
                value, len(names), "" if len(names) == 1 else "s")
                for value, names in sorted(by_value.items())))
    passive = report.get("passive_damping") or {}
    if passive:
        # numerical, not from the CAD: say so where the damping is listed
        lines.append(
            "* added by the export, not from the CAD: the joints no servo "
            "drives get a small damping (a mimic follower 2 * its inertia / "
            "the time constant of its equality, a joint a closed loop decides "
            f"{LOOP_JOINT_DAMPING_FRACTION:g} of its own `effort / velocity`), "
            "without which MuJoCo lets them ring (included in the line "
            "above): "
            + ", ".join(
                f"`{name}` {value:.4g}"
                for name, value in sorted(passive.items())))
    dynamics = report.get("dynamics") or {}
    if dynamics:
        # the damping line above already holds these; this names their source
        lines.append(
            "* the URDF's `<dynamics>` (damping in the line above, "
            "friction as `frictionloss`): " + ", ".join(
                f"`{name}` damping {d:.4g} friction {f:.4g}"
                for name, (d, f) in sorted(dynamics.items())))
    feet = report.get("feet") or {}
    if feet:
        lines.append("* contact spheres sized from each foot's own contact "
                     "patch: " + ", ".join(
                         f"`{k}_toe` r={v[0]:.4g} m"
                         for k, v in sorted(feet.items())))
    loops = report.get("loops") or []
    if loops:
        lines.append("* closed loops held closed at the cut joint, as the "
                     "CAD closes them: " + "; ".join(loops))
    if report.get("imu"):
        lines.append("* IMU site `{}` and sensors `{}`, `{}`".format(
            _IMU_SITE, "`, `".join(n for _t, n in _SENSORS), _ANGMOM_SENSOR))
    lines.append("* `home` keyframe with the base at {:.4g} m, the height at "
                 "which nothing is below the floor".format(
                     report.get("base_height", 0.0)))
    off_zero = report.get("off_zero") or {}
    if off_zero:
        lines.append(
            "* joints whose range leaves out 0, so they start at another "
            "angle than 0: " + ", ".join(
                f"`{name}` at {value:.4g}"
                for name, value in sorted(off_zero.items()))
            + ".  Start the model from the `home` keyframe: a plain "
            "`MjData` starts at the zero pose of the CAD, outside those "
            "ranges")
    return "\n".join(lines)
