"""Build the MuJoCo scenes of the swing-up task from the sw2robot export.

The robot comes from ``examples/hook_robot`` through sw2robot: a copy of the
package is built (the hook's collision is the capsule chain of its joint
config) and written as MJCF with ``write_mjcf_package``.  Around it this
script adds a horizontal bar and the simulation settings, scales the arms,
and writes into ``--out`` (default ``models/``):

``scene_cpu.xml``
    The robot with its visual meshes, mesh collisions for the body and the
    arms, the 12 hook capsules, and the bar.  Used for evaluation and
    rendering with CPU MuJoCo.
``scene_mjx.xml``
    The same model for training with MJX: no visual geoms, and the body and
    arm collision meshes replaced by their bounding boxes (both are boxes in
    the CAD, so nothing changes).  Every contact is capsule-capsule or
    capsule-box, which MJX supports.
``hang.json``
    The hanging pose (the bar's point in the base frame and the pitch that
    puts the centre of mass under the bar), the arm joint signs, the mass,
    and the inertia about the bar.

Run it in an environment with sw2robot and mujoco installed::

    python build_scene.py
"""
import argparse
import json
import math
import os
import shutil
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from sw2robot.exporter.export import build
from sw2robot.exporter.mjcf_export import write_mjcf_package

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = os.path.dirname(HERE)
ROBOT = "hook_robot"
# names in the exported model
BASE_BODY = "base_link"
HOOK_JOINT = "body_1__hook_1"   # fixed joint body -> hook; its origin is the
                                # centre of the hook's arc
ARM_BODIES = ("arm_1", "arm_2")
ARM_JOINTS = ("body_1__arm_1", "body_1__arm_2")
# files of the example that are not part of the extracted package
NOT_PACKAGE = ("cad", "rl", "urdf", "package.xml", "CMakeLists.txt")

# simulation
TIMESTEP = 0.001                # s
INTEGRATOR = "implicitfast"
# contact time constant and damping ratio for every geom.  MuJoCo's default
# (0.02 1) is too soft here: under the centrifugal load of a fast spin the
# 5 mm bar sinks through the 8 mm wire of the hook
SOLREF = "0.004 1"

# the bar: a capsule along world Y
BAR_RADIUS = 0.005              # m
BAR_HALF_LENGTH = 0.12          # m
BAR_HEIGHT = 0.6                # m
BAR_QUAT = "0.7071068 -0.7071068 0 0"   # local Z -> world Y
BAR_RGBA = "0.55 0.6 0.7 1"

# arm servos (position actuators), sized for the CAD arms; scaled with the
# arms' inertia about their joint so the servo bandwidth stays the same
ARM_KP = 0.5                    # N m / rad
ARM_KV = 0.01                   # N m s / rad

# the arms in simulation: ARM_LENGTH_SCALE times longer (stretched along the
# arm), ARM_MASS_SCALE times heavier.  The CAD arms are too light to pump
# the body over the bar within an 8 rad/s servo speed limit
ARM_LENGTH_SCALE = 2.0
ARM_MASS_SCALE = 4.0
ARM_AXIS = 2                    # the arm points along its body's local Z

# hanging pose search: the bar starts at the arc centre and moves up (in
# the base frame) until it touches the inside of the arc
HANG_SEARCH_MAX = 0.03          # m
HANG_BISECT_STEPS = 40
HANG_GAP = 0.0002               # m, left between bar and hook at rest

OFFSCREEN_SIZE = 480            # px, for render.py
LIGHT = {"pos": "0 -1 1.5", "dir": "0 0.6 -1", "diffuse": "0.8 0.8 0.8"}
SKY = {"type": "skybox", "builtin": "gradient", "rgb1": "0.95 0.96 0.98",
       "rgb2": "0.75 0.78 0.82", "width": "64", "height": "64"}
GRAVITY = 9.81


def export_mjcf(work):
    """Build a copy of the example and write its MJCF.

    Parameters
    ----------
    work : str
        Scratch directory.

    Returns
    -------
    xml_path : str
        The exported MJCF (its meshes in ``assets/`` beside it).
    hook_origin : numpy.ndarray
        Origin of the hook in the base frame: the centre of its arc.
    """
    pkg = os.path.join(work, ROBOT)
    shutil.copytree(EXAMPLE, pkg, ignore=shutil.ignore_patterns(*NOT_PACKAGE))
    build(pkg, config_path=os.path.join(pkg, f"{ROBOT}.joints.yaml"),
          check_geometry=False)
    urdf = ET.parse(os.path.join(pkg, "urdf", f"{ROBOT}.urdf")).getroot()
    joint = next(j for j in urdf.findall("joint")
                 if j.get("name") == HOOK_JOINT)
    hook_origin = np.array([float(v) for v in
                            joint.find("origin").get("xyz").split()])
    out = write_mjcf_package(
        pkg, ROBOT, os.path.join(work, "mjcf"), floating_base=True,
        actuator="position", actuator_kp=ARM_KP, actuator_kv=ARM_KV,
        backemf_damping=False, foot_contacts=False, imu_sensors=False,
        add_ground=False)
    return os.path.join(out, "mjcf", f"{ROBOT}.xml"), hook_origin


def add_bar(root):
    """Simulation options, a light, a background and the bar."""
    for key in root.findall("keyframe"):
        root.remove(key)
    opt = root.find("option")
    opt.set("timestep", str(TIMESTEP))
    opt.set("integrator", INTEGRATOR)
    robot_geom = root.find("default").find("geom")
    robot_geom.set("solref", SOLREF)
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth=str(OFFSCREEN_SIZE),
                  offheight=str(OFFSCREEN_SIZE))
    ET.SubElement(root.find("asset"), "texture", **SKY)
    world = root.find("worldbody")
    world.insert(0, ET.Element("light", **LIGHT))
    # collides with the robot (and only with it): its contype is the robot's
    # conaffinity and the other way round
    world.insert(1, ET.Element(
        "geom", name="bar", type="capsule",
        size=f"{BAR_RADIUS} {BAR_HALF_LENGTH}", pos=f"0 0 {BAR_HEIGHT}",
        quat=BAR_QUAT, contype=robot_geom.get("conaffinity"),
        conaffinity=robot_geom.get("contype"), rgba=BAR_RGBA))


def body_inertia(model, name):
    """Mass, centre of mass and inertia tensor (at the COM) of a body.

    Parameters
    ----------
    model : mujoco.MjModel
    name : str

    Returns
    -------
    mass : float
    com : numpy.ndarray
        Body frame.
    inertia : numpy.ndarray
        (3, 3), body frame axes.
    """
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.body_iquat[bid])
    rot = rot.reshape(3, 3)
    inertia = rot @ np.diag(model.body_inertia[bid]) @ rot.T
    return float(model.body_mass[bid]), model.body_ipos[bid].copy(), inertia


def scale_arm(mass, com, inertia, length, heavier):
    """Inertial of an arm stretched ``length`` times along its axis and made
    ``heavier`` times heavier (uniformly).

    The second-moment tensor about the joint, J = sum m r r^T, becomes
    heavier * S J S with S = diag(1, 1, length).

    Parameters
    ----------
    mass : float
    com : numpy.ndarray
    inertia : numpy.ndarray
        (3, 3), at the COM.
    length, heavier : float

    Returns
    -------
    mass : float
    com : numpy.ndarray
    inertia : numpy.ndarray
        (3, 3), at the new COM.
    gain : float
        Ratio of the arm's inertia about its joint axis, new / old.
    """
    stretch = np.ones(3)
    stretch[ARM_AXIS] = length
    stretch = np.diag(stretch)
    second = 0.5 * np.trace(inertia) * np.eye(3) - inertia \
        + mass * np.outer(com, com)
    mass2 = heavier * mass
    com2 = stretch @ com
    second2 = heavier * stretch @ second @ stretch
    at_com2 = second2 - mass2 * np.outer(com2, com2)
    inertia2 = np.trace(at_com2) * np.eye(3) - at_com2

    def about_joint(j):
        return (np.trace(j) * np.eye(3) - j)[1, 1]

    return mass2, com2, inertia2, about_joint(second2) / about_joint(second)


def scale_arms(root, model, length, heavier):
    """Stretch and weigh down both arms in the MJCF tree, and scale their
    servo gains.

    Returns
    -------
    float
        The gain scale.
    """
    meshes = {m.get("name"): m for m in root.find("asset").findall("mesh")}
    gain = None
    for arm in ARM_BODIES:
        body = next(b for b in root.iter("body") if b.get("name") == arm)
        mass, com, inertia, gain = scale_arm(*body_inertia(model, arm),
                                             length, heavier)
        inertial = body.find("inertial")
        for key in ("diaginertia", "quat"):
            inertial.attrib.pop(key, None)
        inertial.set("pos", " ".join(f"{v:.9g}" for v in com))
        inertial.set("mass", f"{mass:.9g}")
        inertial.set("fullinertia", " ".join(f"{v:.9g}" for v in (
            inertia[0, 0], inertia[1, 1], inertia[2, 2],
            inertia[0, 1], inertia[0, 2], inertia[1, 2])))
        # the arm meshes are in the arm's body frame: stretching the mesh
        # stretches the arm about its joint
        for geom in body.findall("geom"):
            if geom.get("type") != "mesh":
                continue
            if (np.any(np.array(geom.get("pos", "0 0 0").split(), float))
                    or geom.get("quat", "1 0 0 0").split() != ["1", "0", "0", "0"]):
                raise ValueError(f"{geom.get('name')}: mesh not in the body "
                                 "frame; cannot stretch it")
            scale = np.ones(3)
            scale[ARM_AXIS] = length
            meshes[geom.get("mesh")].set("scale", " ".join(f"{v:g}" for v in scale))
    for act in root.find("actuator"):
        act.set("kp", f"{ARM_KP * gain:.9g}")
        act.set("kv", f"{ARM_KV * gain:.9g}")
    return gain


def mjx_tree(root, model):
    """The MJX scene: no visual geoms, collision meshes as boxes.

    Parameters
    ----------
    root : xml.etree.ElementTree.Element
        A copy of the CPU scene; edited in place.
    model : mujoco.MjModel
        The compiled CPU scene (for the mesh vertices).
    """
    for body in root.iter("body"):
        for geom in list(body.findall("geom")):
            if geom.get("type") != "mesh":
                continue
            if geom.get("contype") == "0":
                body.remove(geom)
                continue
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                    geom.get("name"))
            mid = model.geom_dataid[gid]
            start = model.mesh_vertadr[mid]
            verts = model.mesh_vert[start:start + model.mesh_vertnum[mid]]
            lo, hi = verts.min(0), verts.max(0)
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, model.geom_quat[gid])
            centre = model.geom_pos[gid] + rot.reshape(3, 3) @ (0.5 * (lo + hi))
            del geom.attrib["mesh"]
            geom.set("type", "box")
            geom.set("size", " ".join(f"{v:.9g}" for v in 0.5 * (hi - lo)))
            geom.set("pos", " ".join(f"{v:.9g}" for v in centre))
            geom.set("quat", " ".join(f"{v:.9g}" for v in model.geom_quat[gid]))
    root.remove(root.find("asset"))


def rot_y(angle):
    """Rotation matrix about +Y."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def place(model, data, bar_point, pitch):
    """Put the base so that ``bar_point`` (base frame) is on the bar axis,
    turned by ``pitch`` about the bar; arms at 0."""
    mujoco.mj_resetData(model, data)
    data.qpos[:3] = np.array([0.0, 0.0, BAR_HEIGHT]) - rot_y(pitch) @ bar_point
    data.qpos[3:7] = [math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]
    mujoco.mj_forward(model, data)


def hang(model, arc_centre):
    """Where the robot hangs at rest.

    Parameters
    ----------
    model : mujoco.MjModel
        The CPU scene.
    arc_centre : numpy.ndarray
        Centre of the hook's arc, base frame.

    Returns
    -------
    dict
        The contents of ``hang.json``.
    """
    data = mujoco.MjData(model)
    bar = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bar")
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BASE_BODY)
    up = np.array([0.0, 0.0, 1.0])

    def touching(dz):
        place(model, data, arc_centre + dz * up, 0.0)
        return any(bar in (c.geom1, c.geom2) and c.dist < 0
                   for c in data.contact[:data.ncon])

    if touching(0.0) or not touching(HANG_SEARCH_MAX):
        raise RuntimeError("the bar does not fit inside the hook's arc")
    lo, hi = 0.0, HANG_SEARCH_MAX
    for _ in range(HANG_BISECT_STEPS):
        mid = 0.5 * (lo + hi)
        if touching(mid):
            hi = mid
        else:
            lo = mid
    bar_point = arc_centre + (lo - HANG_GAP) * up
    place(model, data, bar_point, 0.0)
    # turn about the bar until the COM is straight below it
    com = data.subtree_com[base] - data.qpos[:3] - bar_point
    pitch = math.atan2(com[0], -com[2])
    place(model, data, bar_point, pitch)
    com = data.subtree_com[base]
    r_com = math.hypot(com[0], com[2] - BAR_HEIGHT)
    # inertia about the bar axis: each body's own plus parallel axis
    inertia = 0.0
    for bid in range(1, model.nbody):
        rot = data.ximat[bid].reshape(3, 3)
        own = (rot @ np.diag(model.body_inertia[bid]) @ rot.T)[1, 1]
        p = data.xipos[bid]
        inertia += own + model.body_mass[bid] * (
            p[0] ** 2 + (p[2] - BAR_HEIGHT) ** 2)
    signs = []
    for name in ARM_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        signs.append(float(np.sign(model.jnt_axis[jid][1])))
    return {"bar_point_base": bar_point.tolist(), "pitch0": pitch,
            "arc_centre": arc_centre.tolist(), "bar_height": BAR_HEIGHT,
            "arm_sign": signs, "mass": float(model.body_subtreemass[base]),
            "r_com": r_com, "I_bar": float(inertia)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "models"))
    ap.add_argument("--arm-length", type=float, default=ARM_LENGTH_SCALE,
                    help="arm length factor (1 = as in the CAD)")
    ap.add_argument("--arm-mass", type=float, default=ARM_MASS_SCALE,
                    help="arm mass factor (1 = as in the CAD)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        xml_path, arc_centre = export_mjcf(work)
        shutil.copytree(os.path.join(os.path.dirname(xml_path), "assets"),
                        os.path.join(args.out, "assets"), dirs_exist_ok=True)
        tree = ET.parse(xml_path)
    root = tree.getroot()
    root.find("compiler").set("meshdir", "assets")
    add_bar(root)
    cpu_path = os.path.join(args.out, "scene_cpu.xml")
    tree.write(cpu_path)
    # scale the arms using the inertia the exporter wrote
    gain = scale_arms(root, mujoco.MjModel.from_xml_path(cpu_path),
                      args.arm_length, args.arm_mass)
    tree.write(cpu_path)
    model = mujoco.MjModel.from_xml_path(cpu_path)

    mjx_root = ET.fromstring(ET.tostring(root))
    mjx_tree(mjx_root, model)
    mjx_path = os.path.join(args.out, "scene_mjx.xml")
    ET.ElementTree(mjx_root).write(mjx_path)
    mjx_model = mujoco.MjModel.from_xml_path(mjx_path)
    if not math.isclose(mjx_model.body_subtreemass[1],
                        model.body_subtreemass[1]):
        raise RuntimeError("the MJX scene's mass differs from the CPU scene's")

    info = hang(model, arc_centre)
    info.update(timestep=TIMESTEP, solref=SOLREF,
                arm_length_scale=args.arm_length,
                arm_mass_scale=args.arm_mass, arm_gain_scale=gain)
    with open(os.path.join(args.out, "hang.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"wrote {cpu_path}, {mjx_path}")
    print(f"mass {info['mass'] * 1e3:.1f} g, COM {info['r_com'] * 1e3:.1f} mm "
          f"below the bar, inertia about the bar {info['I_bar']:.3g} kg m^2, "
          f"rest pitch {math.degrees(info['pitch0']):.1f} deg, "
          f"servo gains x{gain:.2f}")


if __name__ == "__main__":
    main()
