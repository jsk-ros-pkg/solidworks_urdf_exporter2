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
is anything derivable from the URDF alone: this module asks it for
``joint_damping='backemf'`` (each joint damped by its own ``effort / velocity``,
the torque-speed slope of its actual servo) and ``home_base_height='auto'`` (a
home keyframe whose base height is measured so nothing starts below the floor).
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

from .joint_types import is_multi_dof
from .ros_export import urdf_base_link, write_ros_description_package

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
    mimic joint where its equality puts it), so the pose is read from it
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

    These are ``urdf_to_mjcf``'s doing (``joint_damping='backemf'`` and
    ``home_base_height='auto'``), so the numbers are taken from the model it
    wrote rather than recomputed here and risk disagreeing with it.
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


def _apply_joint_dynamics_file(mjcf_path, urdf_root, *, backemf_damping):
    """Write each joint's URDF ``<dynamics>`` onto its MJCF ``<joint>``.

    The pinned converter reads no ``<dynamics>``, so this is the one place the
    MJCF gets them.  ``friction`` becomes ``frictionloss``; ``damping`` is the
    joint's own viscous damping, on top of the motor's back-EMF damping when
    that is on.  Both are written as absolute values computed from the URDF --
    the back-EMF part by the converter's own rule -- never added to what the
    converter wrote, so a converter that one day reads ``<dynamics>`` itself
    cannot make them count twice.  A file whose joints carry no dynamics is
    not rewritten, so it stays byte for byte what the converter wrote.

    Returns ``{joint name: (damping, friction)}`` of the URDF values written.
    """
    from types import SimpleNamespace

    from skrobot.utils.mjcf_converter import _backemf_damping

    wanted = {}
    for joint_el in urdf_root.findall("joint"):
        damping, friction = _urdf_dynamics(joint_el)
        if damping or friction:
            wanted[joint_el.get("name")] = (joint_el, damping, friction)
    written = {}
    if not wanted:
        return written
    tree = ET.parse(mjcf_path)
    for body in tree.getroot().iter("body"):
        for joint in body.findall("joint"):
            entry = wanted.get(joint.get("name"))
            if entry is None:
                continue
            joint_el, damping, friction = entry
            written[joint.get("name")] = (damping, friction)
            total = damping
            limit_el = joint_el.find("limit")
            if backemf_damping and limit_el is not None:
                backemf = _backemf_damping(SimpleNamespace(
                    effort=float(limit_el.get("effort") or 0.0),
                    velocity=float(limit_el.get("velocity") or 0.0)))
                total += backemf or 0.0
            if total:
                joint.set("damping", f"{total:.9g}")
            if friction:
                joint.set("frictionloss", f"{friction:.9g}")
    ET.indent(tree, space="  ")
    with open(mjcf_path, "wb") as stream:
        tree.write(stream, encoding="utf-8", xml_declaration=False)
    return written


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


def write_mjcf_package(pkg_dir, robot_name, dest_dir, *, pkg_name=None,
                       mjcf_name=None, collision="copy",
                       coacd_quality="balanced", merge_fixed=True, colors=None,
                       loop_closures=None, floating_base=True,
                       actuator="position", actuator_kp=50.0, actuator_kv=1.0,
                       armature=0.0, self_collision=False, add_ground=True,
                       backemf_damping=True, foot_contacts=None,
                       foot_links=None, imu_sensors=None, home=None,
                       progress=None, mass_only=None, urdf_text=None,
                       warn=None):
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
    actuator_kp, actuator_kv : float
        Gains for the position / velocity actuators.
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

    Returns
    -------
    str
        Path to the written package directory.
    """
    pkg = mjcf_pkg_name(robot_name, pkg_name)
    out_root = os.path.join(os.path.abspath(dest_dir), pkg)
    _produce_mjcf_package(
        pkg_dir, robot_name, out_root, pkg=pkg, mjcf_name=mjcf_name,
        collision=collision, coacd_quality=coacd_quality,
        merge_fixed=merge_fixed, colors=colors, loop_closures=loop_closures,
        floating_base=floating_base, actuator=actuator,
        actuator_kp=actuator_kp, actuator_kv=actuator_kv, armature=armature,
        self_collision=self_collision, add_ground=add_ground,
        backemf_damping=backemf_damping, foot_contacts=foot_contacts,
        foot_links=foot_links, imu_sensors=imu_sensors, home=home,
        progress=progress, mass_only=mass_only, urdf_text=urdf_text,
        warn=warn)
    return out_root


def build_mjcf_package(pkg_dir, robot_name, *, pkg_name=None, **kwargs):
    """The same package as :func:`write_mjcf_package`, as in-memory files.

    Returns ``(pkg, [(arcname, bytes), ...])`` so a caller that ships a download
    -- the web editor -- does not have to invent a directory to write into
    first.  ``arcname`` is package-relative-with-prefix, matching what
    :func:`sw2robot.exporter.ros_export.build_ros_description` returns.
    """
    pkg = mjcf_pkg_name(robot_name, pkg_name)
    out_dir = tempfile.mkdtemp(prefix="sw2robot-mjcf-out-")
    try:
        out_root = os.path.join(out_dir, pkg)
        _produce_mjcf_package(pkg_dir, robot_name, out_root, pkg=pkg, **kwargs)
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


def _produce_mjcf_package(pkg_dir, robot_name, out_root, *, pkg,
                          mjcf_name=None, collision="copy",
                          coacd_quality="balanced", merge_fixed=True,
                          colors=None, loop_closures=None, floating_base=True,
                          actuator="position", actuator_kp=50.0,
                          actuator_kv=1.0, armature=0.0, self_collision=False,
                          add_ground=True, backemf_damping=True,
                          foot_contacts=None, foot_links=None,
                          imu_sensors=None, home=None, progress=None,
                          mass_only=None, urdf_text=None, warn=None):
    """Fill ``out_root`` with the MuJoCo package; return the extras report.

    ``warn`` gets the line :func:`~.output_gate.mujoco_unchecked_line` once
    when MuJoCo is not installed (default: printed): the MuJoCo steps are
    then skipped, and this is the one place that says so.
    """
    from skrobot.urdf import urdf_to_mjcf

    from .output_gate import mujoco_module, mujoco_unchecked_line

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
        ros_pkg = write_ros_description_package(
            pkg_dir, robot_name, staging, colors=colors,
            collision=collision, coacd_quality=coacd_quality,
            merge_fixed=merge_fixed, loop_closures=loop_closures,
            zero_origins=True, mass_only=mass_only, urdf_text=urdf_text,
            free_root=floating_base)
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
        _report("mjcf", "converting to MJCF")
        os.makedirs(asset_dir, exist_ok=True)
        urdf_to_mjcf(
            urdf_path, mjcf_path, mesh_dir=asset_dir,
            floating_base=floating_base,
            add_position_actuators=True, actuator_type=actuator,
            actuator_kp=actuator_kp, actuator_kv=actuator_kv,
            add_actuator_forcerange=True,
            joint_armature=armature,
            joint_damping="backemf" if backemf_damping else 0.0,
            add_ground=add_ground, self_collision=self_collision,
            integrator=MJCF_INTEGRATOR,
            home=dict(home or {}), home_base_height="auto",
            convex_decompose_collision=False)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    # joint-config capsules reach the converter as cylinder + two spheres
    # (URDF has none); MuJoCo has a native capsule, so give it that
    _merge_capsules_file(mjcf_path)
    # before anything reads the damping back (the report, the README)
    dynamics = _apply_joint_dynamics_file(mjcf_path, urdf_root,
                                          backemf_damping=backemf_damping)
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
