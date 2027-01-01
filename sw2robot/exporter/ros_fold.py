"""Folding fixed and mass-only links of an exported URDF.

Split out of :mod:`sw2robot.exporter.ros_export`, which still exports every
name here: merging fixed and mass-only links into their parents together with
what hangs on them (loop closures, Gazebo sensors, ``<gazebo reference>``
blocks), and the root and base link of a URDF.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from .geometry import (
    fmt_urdf_vec,
    urdf_link_world_poses,
    urdf_origin_matrix,
)
from .ros_sensors import (
    _GZ_POSE_SIZE,
    _needs_sensor_frame,
    _sensor_frame_names,
    _xyz_rpy_matrix,
    move_gz_sensor,
)

# the <inertial> a link with none gets on a moving joint (kg, kg m^2): a
# simulator needs some mass on a moving body (see _weigh_moving_frames)
NEGLIGIBLE_MASS = 1e-6


NEGLIGIBLE_INERTIA = 1e-9


# the URDF root name scikit-robot's urdf_to_mjcf takes as MuJoCo's own world
# body: it makes no body of it (see free_base_link)
MJCF_WORLD_LINK = "world"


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
