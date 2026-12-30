"""Generate the other half of a symmetric robot from the half that exists in CAD.

Modelling both arms and both legs is duplicated work, and keeping the two copies
in step through a redesign is worse.  Given an assembly that holds the torso plus
ONE arm and ONE leg, this builds the missing side by reflecting each limb through
the robot's sagittal plane -- links, joints, inertials and meshes -- so the URDF
comes out whole while the CAD stays half the size.

Nothing here touches SolidWorks: it runs at BUILD time on the finished
``RobotModel``, which means it also works on a package rebuilt from a cached
``graph.json``, and a mirrored limb costs nothing to regenerate after the real
side changes.

The frames
----------
Reflecting a link's world pose alone does not give a usable frame: ``M @ W`` has
determinant -1, i.e. it is left-handed, and no ``rpy`` describes it.  Every link
therefore gets a LOCAL reflection ``S`` as well::

    anchor' = M @ anchor @ S

which is proper again (``det = (-1)(+1)(-1) = +1``).  ``S`` is a gauge choice --
any improper orthogonal matrix restores handedness -- and taking the same
diagonal as ``M`` keeps each mirrored frame pointing where a reader expects.
Because ``S`` reflects the link's OWN axes, everything expressed in that frame
has to be reflected with it: the inertial, the visual origin, and the mesh.

The joint-axis sign
-------------------
This is the one place a mirror generator usually goes wrong.  For an improper
``Q``, ``Q R(a, θ) Qᵀ = R(-Q a, θ)`` -- the extra minus is what makes a rotation
axis an *axial* vector.  Working the frames through gives, for the axis as URDF
stores it (in the child frame):

* **revolute / continuous**: ``a' = -S @ a``
* **prismatic**: ``a' = S @ a`` (a translation axis is an ordinary vector, no
  sign flip)

With those, joint limits carry over UNCHANGED and the two sides share one
convention: driving the left and right joint to the same ``q`` puts the robot in
a mirror-symmetric pose.  Get the revolute sign wrong instead and the generated
limb still looks right at zero and bends backwards everywhere else -- which is
why :func:`mirror_axis` is pinned by its own tests.

What this cannot do
-------------------
The generated side is a perfect mirror by construction, so it is only as true as
the robot's symmetry.  A cable tray on one side, a gripper that exists only on
the right, a connector facing one way -- none of that is knowable from the half
that was modelled, and it is not invented here.  Every generated link is named in
the build log and carries ``mirrored_from``, so nothing looks like it came from
CAD when it did not.
"""

from __future__ import annotations

import logging
import os
import posixpath

import numpy as np
from skrobot.coordinates.math import rpy2homogeneous

from sw2robot._cached_file import Source, input_key

from . import report
from .geometry import matrix_to_xyz_rpy
from .joint_types import is_rotary
from .jointref import JointIdentity, JointIndex
from .mirror import reflect_inertial
from .posed_mesh import derived_mesh_path
from .state import package_path

logger = logging.getLogger(__name__)

# Which base_link plane the limbs are reflected through.  A humanoid's sagittal
# plane is the XZ one (y -> -y) for the usual x-forward / z-up convention, so
# that is the default; the others are here because "the robot's own convention"
# is not something to assume.
PLANES = {
    "xz": (1.0, -1.0, 1.0),
    "yz": (-1.0, 1.0, 1.0),
    "xy": (1.0, 1.0, -1.0),
}
DEFAULT_PLANE = "xz"


def _reflection(signs):
    """4x4 homogeneous reflection from a per-axis sign triple."""
    M = np.eye(4)
    M[:3, :3] = np.diag(np.asarray(signs, float))
    return M


def origin_matrix(xyz, rpy):
    """A URDF ``<origin>`` as a 4x4."""
    M = np.asarray(rpy2homogeneous(*[float(v) for v in (rpy or [0, 0, 0])]),
                   float).copy()
    M[:3, 3] = [float(v) for v in (xyz or [0, 0, 0])]
    return M


def link_anchors(joints, root):
    """``{link name -> 4x4 in the root's frame}`` from the joint tree.

    The model stores each joint's origin relative to its parent, so the absolute
    frames are recovered by composing down the tree.  A link whose parent has not
    been placed yet is deferred rather than skipped, so joint ORDER in the model
    does not matter.  Links unreachable from ``root`` are simply absent.
    """
    anchors = {root: np.eye(4)}
    pending = list(joints)
    while pending:
        progressed = False
        still = []
        for joint in pending:
            parent = anchors.get(joint.parent)
            if parent is None:
                still.append(joint)
                continue
            anchors[joint.child] = parent @ origin_matrix(joint.xyz, joint.rpy)
            progressed = True
        pending = still
        if not progressed:
            break
    return anchors


def subtree_links(joints, root):
    """``root`` plus every link below it, in breadth-first order.

    Breadth-first matters downstream: a parent is always emitted before its
    children, so the generated joints can be appended in a valid order.
    """
    children = {}
    for joint in joints:
        children.setdefault(joint.parent, []).append(joint.child)
    out, queue, seen = [], [root], {root}
    while queue:
        link = queue.pop(0)
        out.append(link)
        for child in children.get(link, ()):
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return out


def _driver(parent_of, link):
    """The nearest movable joint at or above ``link``, or None."""
    while link in parent_of:
        up = parent_of[link]
        if up.jtype != "fixed":
            return up
        link = up.parent
    return None


def shared_actuator(joints, limb_root, attach_to=None):
    """The joint that would drive BOTH the limb and its mirrored copy, or None.

    ``mirror_limbs`` hangs the copy off the limb root's own parent, which is
    right when that parent is rigidly attached to the base -- and a silent trap
    when it is not.  A quadruped keeps its hip servos in the torso, so rooting
    the mirror at the leg gives the copy no hip of its own: it bolts onto the
    same horn as the original and the one hip joint swings both legs.  (The
    same sharing is CORRECT for a pair of gripper jaws on one wrist, so this is
    reported, not refused.)

    ``attach_to`` is the spec's own attachment override.  Hanging the copy on
    the OTHER side's existing mount is the way out of the trap without cloning
    that mount: the copy is then driven by the far side's own joint, which is
    not shared with anything, so nothing is reported.

    Returns ``{"joint", "suggest"}`` -- the shared joint, and the link to root
    the mirror at instead so the copy brings its own actuator -- or None.
    """
    parent_of = {j.child: j for j in joints}
    joint = parent_of.get(limb_root)
    if joint is None:
        return None
    mine = _driver(parent_of, attach_to or joint.parent)
    if mine is None:
        return None                      # rigidly grounded: nothing is shared
    # shared only when that SAME joint also drives the limb being copied
    if _driver(parent_of, joint.parent) is not mine:
        return None
    return {"joint": mine.name, "suggest": mine.child}


def suggest_attach(poses, parent_of, limb_root, plane, tol=0.002):
    """The far side's EXISTING mount for ``limb_root``, or None.

    Robots that get mirrored are symmetric, so the mount the copy belongs on is
    usually already modelled -- a quadruped's torso carries all four hip servos
    even when two legs are missing.  Where that mount is, is not a guess: it is
    wherever the source's own parent lands when reflected.  Look for a link
    already sitting there, and it is the ``attach_to:`` the user would have
    typed.

    ``poses`` maps link name -> 4x4 world pose, ``parent_of`` child -> parent.
    Position only: the counterpart's ORIENTATION follows whatever convention the
    CAD used to place that side (this quad's legs are rotated copies, not
    reflections), so requiring the rotation to match too would reject the very
    mounts this is meant to find.

    Returns None rather than a doubtful answer -- when nothing sits at the
    reflected point, when more than one link does, or when the source's own
    parent is the match (a parent ON the plane is its own reflection, and the
    default attachment is already right).
    """
    signs = PLANES.get(str(plane or "").lower())
    parent = parent_of.get(limb_root)
    if signs is None or parent is None or parent not in poses:
        return None
    kids = {}
    for child, par in parent_of.items():
        kids.setdefault(par, []).append(child)
    subtree, queue = set(), [limb_root]
    while queue:
        n = queue.pop()
        if n in subtree:
            continue
        subtree.add(n)
        queue.extend(kids.get(n, ()))

    target = np.asarray(poses[parent], dtype=float)[:3, 3] * np.asarray(signs)
    near = [n for n, T in poses.items()
            if n not in subtree
            and float(np.linalg.norm(np.asarray(T, dtype=float)[:3, 3]
                                     - target)) <= tol]
    if len(near) != 1:
        return None                  # nothing there, or ambiguous -- don't guess
    return None if near[0] == parent else near[0]


def mirror_axis(axis, signs, jtype):
    """A joint axis, reflected, in the mirrored child's frame.

    A rotation axis picks up the extra minus sign that makes it an axial vector;
    a prismatic axis does not.  See the module docstring -- this is the sign that
    decides whether the generated limb bends with its twin or against it.
    """
    if axis is None:
        return None
    reflected = np.asarray(signs, float) * np.asarray(axis, float)
    if is_rotary(jtype):        # its axis is an AXIAL vector (module docstring)
        reflected = -reflected
    return [round(float(v), 8) for v in reflected]


def mirror_mesh_file(src_path, dst_path, signs):
    """Write ``src_path`` reflected through the plane ``signs`` as a ``.glb``.

    A reflection turns every triangle inside out, so the winding has to end up
    flipped -- a mesh whose normals point into the solid renders black in RViz
    and reads as inside-out to anything that trusts them.

    Do NOT simply call ``invert()`` here: trimesh's ``apply_transform`` already
    flips the winding itself when the matrix determinant is negative, so an
    unconditional inversion undoes its work and ships exactly the broken mesh it
    was meant to prevent.  (That is not a hypothetical -- it shipped, and showed
    up as a signed volume of -3.85 cm^3 on a 3.85 cm^3 part.)  Check the signed
    volume instead and only correct it when it really is negative, which holds
    whichever way a future trimesh decides to behave.

    The output is glb rather than the source format because trimesh cannot write
    the 3DXML the SolidWorks step produces, and because glb is what the rest of
    this package already treats as "geometry, in metres".  Referencing the
    original file with a negative ``<mesh scale>`` instead was rejected: it is
    legal XML that several consumers silently mis-handle, which is exactly the
    kind of half-working that is worse than an extra file.

    An existing output at least as new as its source is REUSED.  Without that
    the reflection re-runs on every build, and every build is every edit in
    the editor: six limb meshes cost 13.6 s of a 13.8 s rebuild.  The gate
    cannot tell which source or plane wrote the file, so each needs its own
    ``dst_path``: :func:`mirror_limbs` names it with
    :func:`~.posed_mesh.derived_mesh_path` from
    :func:`~sw2robot._cached_file.input_key` of the source's content and the
    plane, so a file under that name holds exactly those inputs.

    Returns the path written or reused, or None when the source could not be
    loaded.
    """
    from sw2robot._cached_file import make_once, write_bytes

    from .mesh import _cache_is_fresh
    from .ros_export import _load_mesh_metres

    if _cache_is_fresh(dst_path, src_path):
        return dst_path
    try:
        mesh = _load_mesh_metres(src_path)
    except Exception as e:
        logger.warning(f"      WARN: cannot mirror mesh {os.path.basename(src_path)}: "
              f"{e!r}")
        return None
    mesh.apply_transform(_reflection(signs))
    try:
        if mesh.is_volume and mesh.volume < 0:
            mesh.invert()
    except Exception:                  # open / non-watertight: nothing to judge
        pass
    mesh.units = "meter"
    # put in place whole: another build (the editor's, a variant's) may read
    # the file while this one writes it
    return make_once(
        dst_path, lambda tmp: write_bytes(tmp, mesh.export(file_type="glb")),
        fresh=lambda p: _cache_is_fresh(p, src_path))


# Reflecting a limb's meshes is the only expensive part of this module, and the
# one part that never touches shared state.  Two or more of them go to a process
# POOL for the same reason mesh._verify_parallel does: the 3DXML loader is pure
# Python, so threads only fight over the GIL.  Six leg meshes took 64.7 s the
# first time a limb was generated; after that the mtime cache makes it free.
# Gate the pool on BYTES, not on how many files there are: the work is
# proportional to the geometry decoded, and spawning twelve interpreters to
# reflect an arm's three small meshes (1.5 MB total) turned 1.6 s into 2.8 s,
# while the leg's six (18.9 MB) went 64.7 s -> 8.6 s.  4 MB sits between the two
# with room on either side.
_MIRROR_POOL_MIN_BYTES = 4 * 1024 * 1024
_MIRROR_POOL_MAX_WORKERS = 8


def _mirror_one(job):
    """``((src, dst, signs)) -> (dst, written_or_None)``; a module-level
    function so a process pool can pickle it."""
    src, dst, signs = job
    return dst, mirror_mesh_file(src, dst, signs)


def _mirror_meshes(jobs):
    """Reflect several meshes, in parallel when that is possible and worth it.

    Returns ``{dst: written path or None}``.  Falls back to serial on any pool
    failure rather than raising: a machine that cannot spawn -- a sandbox, a
    frozen build without ``freeze_support()`` -- must still be able to build.
    """
    jobs = list(jobs)
    if not jobs:
        return {}
    workers = min(os.cpu_count() or 1, _MIRROR_POOL_MAX_WORKERS, len(jobs))
    try:
        sizes = {j[0]: os.path.getsize(j[0]) for j in jobs}
    except OSError:
        sizes = {}
    if (len(jobs) >= 2 and workers >= 2
            and sum(sizes.values()) >= _MIRROR_POOL_MIN_BYTES):
        # biggest first: one 10 s mesh among six decides whether the run ends
        # at 10 s or at 10 s plus everything else
        ordered = sorted(jobs, key=lambda j: -sizes.get(j[0], 0))
        try:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=workers) as pool:
                return dict(pool.map(_mirror_one, ordered))
        except Exception as e:
            logger.warning(f"      note: mirroring meshes fell back to one core ({e!r})")
    return dict(_mirror_one(j) for j in jobs)


def _rename(name, rules, prefix=None):
    """The generated link's name: a prefix, or a substring substitution.

    Substituting a side marker (``right`` -> ``left``) reads best, but it only
    works when the limb's links actually carry one.  On a robot whose limb parts
    are named after the part and told apart by an instance number --
    ``joint_frame_y_link_4`` next to ``joint_frame_y_link_5`` -- there is no
    shared substring to swap, and every such robot would be locked out.  A
    prefix always yields a fresh name, so it is the fallback that always works.
    """
    if prefix:
        return f"{prefix}{name}"
    for src, dst in (rules or {}).items():
        if src in name:
            return name.replace(src, dst, 1)
    return name


def mirrored_name(spec, name, shown=None, joint=False):
    """The name ``mirror_limbs:`` entry ``spec`` gives the copy of link or
    joint ``name``: the one rule for both.

    A ``rename`` is applied to the key ``name`` when one of its patterns
    appears there (a config written for the part names keeps its names),
    else to ``shown``, the name it is shown by (its ``link_names:`` or
    ``joint_names:`` entry): a link renamed ``front_left_thigh`` mirrors to
    ``front_right_thigh`` with ``{left: right}``, a joint shown as
    ``front_left_hip`` to ``front_right_hip``.  A ``prefix`` is put before
    the key.  When nothing applies, a link keeps ``name`` (the caller
    refuses it) and a joint gets ``name`` with ``__mirrored``.

    Parameters
    ----------
    spec : dict
        One ``mirror_limbs:`` entry.
    name : str
    shown : str, optional
    joint : bool, optional
        ``name`` is a joint's.

    Returns
    -------
    str
    """
    rules = spec.get("rename") or {}
    prefix = str(spec.get("prefix") or "")
    if prefix or any(src and src in name for src in rules) or not shown:
        new = _rename(name, rules, prefix)
    else:
        new = _rename(shown, rules)
        new = name if new == shown else new
    if joint and (not new or new == name):
        return f"{name}__mirrored"
    return new


def mirrored_link_name(spec, name, shown=None):
    """The name ``mirror_limbs:`` entry ``spec`` gives the copy of link
    ``name`` shown as ``shown`` (:func:`mirrored_name`).

    Parameters
    ----------
    spec : dict
        One ``mirror_limbs:`` entry.
    name : str
    shown : str, optional

    Returns
    -------
    str
    """
    return mirrored_name(spec, name, shown)


def mirror_source_names(spec, name):
    """The link names whose copy ``mirror_limbs:`` entry ``spec`` names
    ``name`` (:func:`mirrored_link_name` of each is ``name``).

    Parameters
    ----------
    spec : dict
    name : str

    Returns
    -------
    list of str
    """
    name = str(name)
    prefix = str(spec.get("prefix") or "")
    if prefix:
        cands = [name[len(prefix):]] if name.startswith(prefix) else []
    else:
        cands = [name.replace(dst, src, 1)
                 for src, dst in (spec.get("rename") or {}).items()
                 if dst in name]
    return [c for c in cands if c and mirrored_link_name(spec, c) == name]


def mirrored_joint_name(spec, name, shown=None):
    """The name ``mirror_limbs:`` entry ``spec`` gives the copy of joint
    ``name`` shown as ``shown`` (:func:`mirrored_name`).

    Parameters
    ----------
    spec : dict
    name : str
    shown : str, optional
        The joint's ``joint_names:`` entry.

    Returns
    -------
    str
    """
    return mirrored_name(spec, name, shown, joint=True)


def mirror_joint_source_names(spec, name):
    """The joint names whose copy ``mirror_limbs:`` entry ``spec`` names
    ``name`` (:func:`mirrored_joint_name` of each is ``name``).

    Parameters
    ----------
    spec : dict
    name : str

    Returns
    -------
    list of str
    """
    name = str(name)
    cands = mirror_source_names(spec, name)
    if name.endswith("__mirrored"):
        cands.append(name[:-len("__mirrored")])
    return [c for c in dict.fromkeys(cands)
            if c and mirrored_joint_name(spec, c) == name]


def reflected_meshes(meshes_dir, mesh_files, signs):
    """Each of ``mesh_files`` reflected by ``signs`` in its own frame.

    The one place a build writes a reflected mesh: a ``mirror_limbs:``
    copy's links and the parts of an expanded opposite-hand sub-assembly
    both take theirs from here.  The output is named by the source's
    content and the plane: every saved configuration builds into the one
    meshes/ folder, and the reuse check looks only at size and mtime, so a
    name from the file name alone handed one configuration's (or one
    plane's) reflection to the other.

    Parameters
    ----------
    meshes_dir : str
        The package's ``meshes`` folder.
    mesh_files : iterable of str or None
        Package-relative meshes; None and repeats are skipped.
    signs : sequence of 3 numbers
        The per-axis reflection: one plane (a value of :data:`PLANES`) or
        all three axes (a point reflection, which a part of an
        opposite-hand sub-assembly may be).

    Returns
    -------
    dict
        ``{mesh_file: package-relative reflected mesh, or None when it
        could not be reflected (said in the log)}``.
    """
    signs = tuple(float(v) for v in signs)
    # the axes kept: a plane's key of PLANES, "o" for the point reflection
    plane = "".join(a for a, v in zip("xyz", signs) if v > 0) or "o"
    jobs, dst_of = {}, {}
    for mesh_file in mesh_files:
        if not mesh_file or mesh_file in dst_of:
            continue
        src = package_path(os.path.dirname(meshes_dir), mesh_file)
        try:
            key = input_key(Source(src), plane)
        except OSError as e:
            # going on is right: the link is still built without geometry
            # and the caller reports it, as for a mesh that cannot be
            # reflected
            logger.warning(f"      WARN: cannot mirror mesh {src}: {e!r}")
            dst_of[mesh_file] = None
            continue
        dst = derived_mesh_path(meshes_dir, src, f"__mirrored_{plane}_", key)
        dst_of[mesh_file] = dst
        jobs[dst] = (src, dst, signs)
    written = _mirror_meshes(jobs.values())
    return {mf: (posixpath.join("meshes", os.path.basename(dst))
                 if dst and written.get(dst) else None)
            for mf, dst in dst_of.items()}


def reflect_own_frame(out, comp, signs, source_link=None):
    """Set on ``out`` everything ``comp`` holds in its own frame, reflected
    through the plane ``signs`` of that frame: its visual origin, its
    collision, its centre of mass and tensor and the weight it carries.

    The one reflection of a link's contents: a ``mirror_limbs:`` copy
    (:func:`_mirrored_component`) and a part of an expanded opposite-hand
    sub-assembly (``modelparts.expand``) both go through here; the mesh
    file is reflected by :func:`reflected_meshes`.
    """
    S = _reflection(signs)
    visual = S @ origin_matrix(comp.visual_xyz, comp.visual_rpy) @ S
    out.visual_xyz, out.visual_rpy = matrix_to_xyz_rpy(visual)
    if getattr(comp, "collision", None) is not None:
        out.collision = reflect_collision(comp.collision, signs, source_link)
    if comp.sw_com is not None and comp.sw_inertia is not None:
        _mass, com, inertia = reflect_inertial(
            comp.sw_mass or 0.0, comp.sw_com, comp.sw_inertia, signs)
        out.sw_com, out.sw_inertia = com, list(inertia)
    carried = getattr(comp, "carried_mass", None)
    if carried:
        _mass, com, inertia = reflect_inertial(
            carried["mass"], carried["com"], carried["inertia"], signs)
        out.carried_mass = {"mass": carried["mass"], "com": com,
                            "inertia": inertia}


def _mirrored_component(comp, source_link, new_name, signs, mesh_file):
    """A copy of ``comp`` with everything in its own frame reflected."""
    import copy as _copy

    out = _copy.copy(comp)
    out.name = f"{comp.name}__mirrored"
    out.link_name = new_name
    out.mesh_file = mesh_file
    out.mirrored_from = source_link
    out.component_key = None
    reflect_own_frame(out, comp, signs, source_link)
    # the pieces only steer an expansion, which a mirrored copy is past;
    # left in place they would sit on the unmirrored side
    out.carried_pieces = None
    # the plane the copy's own frame is reflected through: an `inertial:`
    # entry of the source reaches the copy reflected by it
    # (link_settings.effective_link_settings, reflect_inertial_entry)
    out.mirror_signs = tuple(int(v) for v in signs)
    # the source's `inertial:` entry, in the source's frame: the second
    # pass of apply_link_overrides puts on what holds for the copy
    out.inertial_entry = None
    if isinstance(getattr(comp, "inertial_override", None), dict):
        ov = comp.inertial_override
        _mass, com, inertia = reflect_inertial(
            ov["mass"], ov["com"], ov["inertia"], signs)
        out.inertial_override = {"mass": ov["mass"], "com": com,
                                 "inertia": inertia}
    return out


def reflect_collision(spec, signs, source_link):
    """The ``collision:`` of a source link, as it holds for its
    ``mirror_limbs:`` copy reflected through ``signs``
    (:meth:`~.collision.LinkCollision.mirrored`).

    Parameters
    ----------
    spec : LinkCollision
    signs : sequence of 3 ints
        The copy's per-axis reflection.
    source_link : str

    Returns
    -------
    LinkCollision
    """
    return spec.mirrored(_reflection(signs), source_link)


def reflect_inertial_entry(entry, signs):
    """An ``inertial:`` entry of a source link, as it holds for its
    ``mirror_limbs:`` copy reflected through ``signs``.

    The entry is written in the source's link frame and the copy's link
    frame is that frame reflected by ``S = diag(signs)``
    (:func:`_mirrored_component`), so each field maps by itself: the mass
    is kept, the centre of mass is ``S @ com`` and the tensor ``S I S``
    (:func:`~.mirror.reflect_inertial`).  A field the entry omits stays
    omitted: on the copy it keeps the value the build computes, which is
    the source's computed value reflected.

    Parameters
    ----------
    entry : dict
        The entry, checked (:func:`~.mass_model.parse_inertial_entry`).
    signs : sequence of 3 ints
        The copy's per-axis reflection.

    Returns
    -------
    dict
        The fields of ``entry``, reflected.
    """
    from .mass_model import INERTIA_FIELDS

    # every field is reflected on its own (S is diagonal), so the absent
    # ones may stand at zero and be dropped again
    mass, com, inertia = reflect_inertial(
        entry.get("mass", 0.0), entry.get("com", (0.0, 0.0, 0.0)),
        [entry.get(k, 0.0) for k in INERTIA_FIELDS], signs)
    reflected = {"mass": mass, "com": com, **dict(zip(INERTIA_FIELDS, inertia))}
    return {k: reflected[k] for k in entry}


def _in_frame(poses, frame):
    """``poses`` (link -> 4x4 in the root link's frame) in ``frame``,
    or as they are when ``frame`` is None."""
    if frame is None:
        return poses
    inv = np.linalg.inv(frame)
    return {link: inv @ pose for link, pose in poses.items()}


def _sharing_to_report(joints, anchors, limb_root, plane, attach_to):
    """The shared-actuator warning, or None when there is nothing to say.

    Sharing the parent's joint is only a MISTAKE when the model already holds
    the mount the copy should have used -- a quadruped's spare hip servo.  Two
    arms on one chest joint, or two jaws on one wrist, share by design and there
    is no second mount anywhere: warning about those would fire on every
    humanoid arm ever mirrored, which is the main thing this feature is for.

    So: report only when the limb is driven by its twin's joint AND a free
    counterpart mount exists.  Then the advice is concrete -- use that mount.
    """
    sh = shared_actuator(joints, limb_root, attach_to)
    if sh is None:
        return None
    parent_of = {j.child: j.parent for j in joints}
    mount = suggest_attach(anchors, parent_of, limb_root, plane)
    if mount is None:
        return None                  # nowhere better to put it: stay quiet
    return {"joint": sh["joint"], "attach_to": mount}


def _mirror_mimics(new_joints, joint_ids, index):
    """Point each generated joint's ``<mimic>`` at its master's twin.

    A joint copied from a follower carries the follower's mimic, which names
    the SOURCE limb's master: the copy would then turn with the other side.
    When the master is one of the limb's own joints the copy follows the
    master's copy instead, with the same multiplier, offset and polynomial
    (the two sides share one joint convention, see the module docstring).
    A master outside the limb is kept as it is.

    Parameters
    ----------
    new_joints : list of Joint
        The limb's generated joints; a remapped ``mimic`` dict is replaced,
        never mutated (the source joint shares it).
    joint_ids : dict
        ``{source joint id: generated joint id}`` for the limb's joints.
    index : JointIndex
        The index of the model's joints before the copy, so a master named
        by its display name or by its pair the other way round resolves to
        the id ``joint_ids`` is keyed by.
    """
    for joint in new_joints:
        mimic = joint.mimic
        if not isinstance(mimic, dict) or not mimic.get("joint"):
            continue
        master = str(mimic["joint"])
        if master not in joint_ids:
            master = index.match(master).key
        if master in joint_ids:
            joint.mimic = dict(mimic, joint=joint_ids[master])


def _mirror_loop_closures(closures, names, joint_ids, M, base_link):
    """``loop_closures`` with the closed loops of a mirrored limb added.

    A loop whose closing hinge joins two links of the limb is closed on the
    copy as well: its hinge point and axis reflected through the plane, its
    ends the copy's links.  The copy's joints take the source joints' roles
    (dependent or independent).  A loop that leaves the limb is not copied:
    which link its copy would close to is not known.

    Parameters
    ----------
    closures : dict or None
        :attr:`RobotModel.loop_closures`; not mutated.
    names : dict
        ``{source link: generated link}`` for the limb's links.
    joint_ids : dict
        ``{source joint id: generated joint id}`` for the limb's joints.
    M : numpy.ndarray
        The 4x4 reflection in the root link's frame (the closures' frame).
    base_link : str
        The model's root link.

    Returns
    -------
    dict or None
        The closures to keep; None when there were none.
    """
    if not closures:
        return closures
    from .model import loop_closure_link_name

    closure_names = {loop_closure_link_name(src, base_link):
                     loop_closure_link_name(new, base_link)
                     for src, new in names.items()}
    added = []
    for closure in closures.get("closures") or ():
        a = closure_names.get(closure["link_a"])
        b = closure_names.get(closure["link_b"])
        if a is None or b is None:
            continue
        point = M @ np.append(np.asarray(closure["point"], float), 1.0)
        axis = M[:3, :3] @ np.asarray(closure["axis"], float)
        added.append(dict(closure, link_a=a, link_b=b,
                          point=[round(float(x), 8) for x in point[:3]],
                          axis=[round(float(x), 8) for x in axis]))

    def with_twins(ids):
        return sorted(set(ids) | {joint_ids[i] for i in ids
                                  if i in joint_ids})

    return dict(closures,
                closures=list(closures.get("closures") or ()) + added,
                dependent=with_twins(closures.get("dependent") or ()),
                independent=with_twins(closures.get("independent") or ()))


def _mirror_frames(ports, names, anchors, mirrored_anchors, M, spec):
    """The frame links of a limb, reflected onto its copy.

    The copy of a frame sits at the reflected point with its x and z axes
    reflected; y is the one turned around to keep it right-handed.  +Z is
    the direction a frame points in (a camera's view, a tool's approach), so
    it has to come out as the mirror image whichever plane is used.

    Parameters
    ----------
    ports : list of Port
        The frames that may be copied; those on other links are left out.
    names : dict
        ``{source link: generated link}`` for the limb's links.
    anchors, mirrored_anchors : dict
        ``{source link: 4x4}`` of the source links and of their copies, in
        the root link's frame.
    M : numpy.ndarray
        The 4x4 reflection in the root link's frame.
    spec : dict
        The ``mirror_limbs:`` entry, for the names (:func:`mirrored_name`).

    Returns
    -------
    list of Port
    """
    from dataclasses import replace

    flip_y = _reflection(PLANES["xz"])
    out = []
    for port in ports:
        link = port.parent_link
        if link not in names:
            continue
        pose = M @ anchors[link] @ origin_matrix(port.xyz, port.rpy) @ flip_y
        xyz, rpy = matrix_to_xyz_rpy(
            np.linalg.inv(mirrored_anchors[link]) @ pose)
        out.append(replace(
            port, parent_link=names[link], xyz=list(xyz), rpy=list(rpy),
            name=mirrored_name(spec, port.name, joint=True),
            joint_name=mirrored_name(spec, port.joint_name, joint=True)
            if port.joint_name else "",
            # another frame than the source's, as its component is
            cad_frame=(f"{port.cad_frame[0]}__mirrored", port.cad_frame[1])
            if port.cad_frame else ()))
    return out


def mirror_limbs(model, specs, meshes_dir=None, link_overrides=None,
                 frame=None, joint_names=None, config_ports=0,
                 cad_names=None):
    """Add a mirrored copy of each limb named in ``specs`` to ``model``.

    ``specs`` is the ``mirror_limbs:`` block of joints.yaml::

        mirror_limbs:
          - root: right_arm_0        # the link the limb hangs from
            plane: xz                # base_link plane to reflect through
            rename: {right: left}    # substring substitution for the new names
          # ...or, when the limb's links carry no side marker to swap:
          - root: shoulder_link_1
            plane: yz
            prefix: mirrored_        # prepended to every generated name
            attach_to: right_hip_out # OPTIONAL: hang the copy here instead of
                                     # on the source's own parent

    The limb's own attachment joint is regenerated too, so the mirrored limb
    hangs off the same parent at the reflected pose -- or off ``attach_to`` when
    the spec names one.  That matters when the other side's MOUNT is already
    modelled and only the limb itself is missing: a quadruped's torso carries
    all four hip servos, so mirroring a leg onto its own parent either clones a
    servo that already exists or leaves both legs on one horn.  Naming the far
    side's horn puts the copy where the CAD has it, with no duplicate.

    ``root`` and ``attach_to`` resolve through
    :class:`~.linkref.LinkIndex`, as the per-link keys do: the link's key,
    its SolidWorks name, an old key, its URDF name (``link_overrides`` are
    the config's ``link_names:``) or the mesh only it uses.

    ``frame`` (4x4, in the root link's frame) is the frame whose planes
    ``plane`` names, when that is not the root link's own: a build rooted
    at another part than the joint config's ``base:`` reflects through the
    config's plane all the same.  The copy's own frames keep the gauge of
    ``plane``.

    A ``<mimic>`` inside the limb follows the generated twin of its master
    (``joint_names`` is the config's ``joint_names:``, so a master named by
    its display name is found too), and a closed loop inside the limb gets a
    closure of its own in ``model.loop_closures``: a four-bar's copy is
    driven by the copy's driver.  A master outside the limb is kept.

    Parts the limb lumps into one link (``model.lumped_links``) are lumped on
    the copy as well, so both sides come out with the same links.

    The frame links the CAD gives the limb (named coordinate systems, an
    SW2URDF configuration's links without parts) are copied with it.  The
    first ``config_ports`` of ``model.ports`` are the config's own
    ``ports:`` entries and are not: the config names every one it wants,
    on a generated link too.

    A ``root`` or ``attach_to`` naming a part the CAD has but this build
    leaves out (``cad_names`` is :func:`~.name_index.cad_part_names` of the
    graph) skips the entry as every section skips such a reference
    (:meth:`~.linkref.LinkIndex.presence`): its report has ``left_out``.

    An entry's ``root`` or ``attach_to`` may name a link another entry
    generates: a quadruped modelled with one leg gets its fourth leg as the
    copy of a copy (a reflection of a reflection is a half turn, which no
    one entry gives).  Each entry works on the model as the entries done
    before it left it, and an entry waits for the one that makes the link
    it names, whatever their order; entries that wait for each other in a
    circle are refused, saying so.  The copy of a copy is recorded as a
    copy of the link from CAD (``mirrored_from``), its frame reflected
    through both planes (``mirror_signs``).

    Links and joints are named by one rule (:func:`mirrored_name`): a
    ``rename`` applies to the key, else to the ``link_names:`` /
    ``joint_names:`` name.  A joint whose name changed by that (it was
    ``<key>__mirrored``) keeps the old name in ``former_names``, and a
    reference under it still finds the joint.

    ``model`` is mutated; the return value is a list of report records for
    :func:`print_limb_report`, in the order of ``specs``.
    """
    if not specs:
        return []
    from .linkref import model_index

    def index_now():
        return model_index(model, link_overrides, cad_names=cad_names,
                           mirror_specs=specs)

    # an entry may name a link another entry generates (the copy of a
    # copy: a reflection of a reflection is a half turn, which no one
    # entry gives); it is done once that entry is, whatever their order
    pending = [i for i, spec in enumerate(specs) if isinstance(spec, dict)]
    reports = {}
    while pending:
        index = index_now()
        waits = {i: _waits_for(model, specs, i, pending, index)
                 for i in pending}
        ready = [i for i in pending if not waits[i]]
        if not ready:
            break
        for i in ready:
            reports[i] = _mirror_limb(
                model, specs[i], i, index_now(), meshes_dir, frame,
                joint_names, config_ports)
        pending = [i for i in pending if waits[i]]
    for i in pending:
        reports[i] = {"root": specs[i].get("root"),
                      "skip": _waiting_why(specs, i, waits)}
    return [reports[i] for i in sorted(reports)]


def _waits_for(model, specs, i, pending, index):
    """The other pending ``mirror_limbs:`` entries entry ``i`` waits for:
    those that may generate the link its ``root`` or ``attach_to`` names
    when no link of the model has that name yet.

    An entry ``j`` may generate ``ref`` when ``ref`` is the copy's name
    (:func:`mirror_source_names`) of a link in the limb ``j`` copies, or
    of any link while ``j``'s own root is not there yet.

    Returns
    -------
    list of int
    """
    keys = {c.link_name for c in model.components}
    out = []
    for ref in (specs[i].get("root"), specs[i].get("attach_to")):
        if not ref or index.match(ref).key in keys:
            continue
        for j in pending:
            if j == i:
                continue
            sources = mirror_source_names(specs[j], ref)
            if not sources:
                continue
            root = index.match(specs[j].get("root")).key \
                if specs[j].get("root") is not None else None
            if root not in keys:
                out.append(j)
                continue
            limb = set(subtree_links(model.joints, root))
            if any(index.match(src).key in limb for src in sources):
                out.append(j)
    return list(dict.fromkeys(out))


def _waiting_why(specs, i, waits):
    """Why entry ``i`` was not generated: the entries it waits for wait,
    in the end, for each other."""
    chain, j = [i], waits[i][0]
    while j not in chain and waits.get(j):
        chain.append(j)
        j = waits[j][0]

    def name(k):
        return f"entry {k + 1} (root {specs[k].get('root')!r})"
    if j == i:
        return ("it depends on the copies of other entries in a circle: "
                + " needs ".join(name(k) for k in [*chain, i])
                + "; no order generates them")
    return (f"it needs the copy {name(waits[i][0])} makes, which depends "
            f"on other entries in a circle and is not generated")


def _mirror_limb(model, spec, spec_index, index, meshes_dir, frame,
                 joint_names, config_ports):
    """Generate the copy one ``mirror_limbs:`` entry asks for
    (:func:`mirror_limbs`), on the model as the entries before it left it.

    Returns
    -------
    dict
        The entry's report record.
    """
    by_link = {c.link_name: c for c in model.components}
    parent_of = {j.child: j for j in model.joints}
    root = next((c.link_name for c in model.components
                 if c.link_name not in parent_of), model.base_link)
    anchors = link_anchors(model.joints, root)
    limb_root = spec.get("root")
    plane = str(spec.get("plane") or DEFAULT_PLANE).lower()
    prefix = str(spec.get("prefix") or "")
    attach_to = spec.get("attach_to") or None
    if plane not in PLANES:
        return {"root": limb_root,
                "skip": f"unknown plane {plane!r}; expected one of "
                        + ", ".join(sorted(PLANES))}
    # root / attach_to name a link as the other per-link keys do
    found = index.match(limb_root) if limb_root is not None else None
    gone = (index.presence(limb_root)
            if found is not None and found.how == "none" else None)
    if gone is not None and gone.state == "left_out":
        return {"root": limb_root, "skip": gone.why,
                "left_out": f"root '{limb_root}'"}
    if found is None or found.key not in by_link:
        why = ("no such link in the model"
               if found is None or found.how == "none" else found.note)
        return {"root": limb_root, "skip": why}
    if found.note:
        print(f"note: mirror_limbs root: {found.note}")
    limb_root = found.key
    if limb_root not in parent_of:
        return {"root": limb_root,
                "skip": "it is the robot's root, so there is no "
                        "attachment joint to mirror"}
    if attach_to is not None:
        found = index.match(attach_to)
        gone = (index.presence(attach_to) if found.how == "none"
                else None)
        if gone is not None and gone.state == "left_out":
            return {"root": limb_root, "skip": gone.why,
                    "left_out": f"attach_to '{attach_to}'"}
        if found.key not in by_link:
            why = (f"attach_to: {attach_to!r} is not a link in the model"
                   if found.how == "none"
                   else f"attach_to: {found.note}")
            return {"root": limb_root, "skip": why}
        if found.note:
            print(f"note: mirror_limbs attach_to: {found.note}")
        attach_to = found.key
    signs = PLANES[plane]
    S = _reflection(signs)
    M = _reflection(signs)
    if frame is not None:
        M = frame @ M @ np.linalg.inv(frame)

    links = [ln for ln in subtree_links(model.joints, limb_root)
             if ln in anchors]
    # before the copy's joints join model.joints
    alone = _part_alone(model.joints, limb_root, links)
    if attach_to in links:
        # it would hang off a link inside its own copy -- a cycle, or a
        # parent that does not exist until the copy is made
        return {"root": limb_root,
                "skip": f"attach_to: {attach_to!r} is inside the "
                            f"limb being mirrored"}
    # the names the links are shown by: a rename applies to them when
    # it does not to the key
    shown = {k: n for n, k in index.outputs().items()}
    names = {ln: mirrored_link_name(spec, ln, shown.get(ln))
             for ln in links}
    taken = set(by_link) | set(shown.values())
    clashes = [ln for ln, new in names.items()
               if new == ln or new in taken]
    if clashes:
        return {
            "root": limb_root,
            "skip": f"`{'prefix' if prefix else 'rename'}` leaves "
                    f"{len(clashes)} name(s) unchanged or colliding (e.g. "
                    f"{names[clashes[0]]!r}); a mirrored link cannot share "
                    f"a name with a real one"}
    # the joints' names by the same rule, from the names they are shown by
    joint_index = JointIndex.from_joints(
        model.joints, joint_names if isinstance(joint_names, dict) else None)
    joint_shown = {}
    for ref, disp in (joint_names if isinstance(joint_names, dict)
                      else {}).items():
        key = joint_index.match(ref).key
        if key is not None and disp:
            joint_shown.setdefault(key, str(disp))
    joint_new = {ln: mirrored_joint_name(spec, parent_of[ln].name,
                                         joint_shown.get(parent_of[ln].name))
                 for ln in links}
    joint_taken = (set(joint_index.ends) | set(joint_shown.values())
                   | set(joint_index.former))
    joint_clashes = [new for new in joint_new.values() if new in joint_taken]
    if joint_clashes or len(set(joint_new.values())) < len(joint_new):
        return {
            "root": limb_root,
            "skip": f"`{'prefix' if prefix else 'rename'}` gives a joint a "
                    f"name another joint has (e.g. "
                    f"{(joint_clashes or list(joint_new.values()))[0]!r}); "
                    f"a rename that matches the joints' names "
                    f"(joint_names:) or a prefix gives distinct ones"}

    # Without somewhere to write the reflected meshes there is no honest
    # answer: reusing the source's mesh file would draw the generated limb
    # with the ORIGINAL hand's geometry, and dropping it would produce links
    # that silently have no shape.  Refuse the limb and say why.
    if any(by_link[ln].mesh_file for ln in links) and not meshes_dir:
        return {
            "root": limb_root,
            "skip": "no meshes directory to write the reflected geometry "
                    "into (build_model needs meshes_dir=)"}

    mirrored_anchors = {ln: M @ anchors[ln] @ S for ln in links}
    # collect the distinct meshes FIRST so they can be reflected together;
    # several links of one limb often share a mesh file
    mesh_cache = reflected_meshes(
        meshes_dir, (by_link[link].mesh_file for link in links), signs) \
        if meshes_dir else {}

    added_mass = 0.0
    for link in links:
        comp = by_link[link]
        mesh_file = comp.mesh_file
        if mesh_file and meshes_dir:
            mesh_file = mesh_cache.get(mesh_file)
            if mesh_file is None:
                # the reflection failed (mirror_mesh_file printed why, in
                # a worker process maybe): the link keeps its mass and
                # frame but has no geometry, so the report says so
                report.note(
                    "cad", f"mirrored link '{names[link]}' has no mesh: "
                    f"cannot mirror {os.path.basename(comp.mesh_file)} "
                    f"of '{link}'", subject=names[link])
        new = _mirrored_component(comp, link, names[link], signs, mesh_file)
        new.mirror_spec = spec_index
        if comp.mirrored_from is not None:
            # the copy of a copy is a copy of the link from CAD, its frame
            # reflected through both planes: what holds on that link
            # reaches it as it reaches a first copy (link_settings)
            new.mirrored_from = comp.mirrored_from
            new.mirror_signs = tuple(
                int(a * b) for a, b in zip(comp.mirror_signs, signs))
        model.components.append(new)
        by_link[new.link_name] = new
        added_mass += float(comp.sw_mass or 0.0)
        if getattr(comp, "carried_mass", None):
            added_mass += float(comp.carried_mass["mass"])

    # the limb's own joints, source id -> generated id: a coupling inside
    # the limb (a four-bar's <mimic> followers, its loop closure) couples
    # the copy to the copy, not to the side it was reflected from
    joint_ids = {}
    new_joints = []
    for link in links:
        joint = parent_of[link]
        parent_anchor = mirrored_anchors.get(joint.parent)
        if parent_anchor is None:            # the attachment joint
            new_parent = attach_to or joint.parent
            parent_anchor = anchors[new_parent]
        else:
            new_parent = names[joint.parent]
        rel = np.linalg.inv(parent_anchor) @ mirrored_anchors[link]
        xyz, rpy = matrix_to_xyz_rpy(rel)
        import copy as _copy
        new_joint = _copy.copy(joint)
        new_joint.name = joint_new[link]
        # the name the copy had while the rule looked at the key only
        former = mirrored_joint_name(spec, joint.name)
        new_joint.former_names = (former,) if former != new_joint.name \
            else ()
        new_joint.parent = new_parent
        new_joint.child = names[link]
        # a generated joint is who its generated name says
        new_joint.identity = JointIdentity(new_joint.parent,
                                           new_joint.child,
                                           new_joint.name)
        new_joint.xyz, new_joint.rpy = xyz, rpy
        new_joint.axis = mirror_axis(joint.axis, signs, joint.jtype)
        # the CAD axis line is a WORLD-frame debug record of a real mate;
        # this joint has no mate behind it, so leave it empty rather than
        # reflecting a number that points at nothing
        new_joint.sw_axis_point = None
        new_joint.sw_axis_dir = None
        new_joint.geo_note = f"mirrored from {joint.name}"
        joint_ids[joint.name] = new_joint.name
        new_joints.append(new_joint)
    _mirror_mimics(new_joints, joint_ids, joint_index)
    model.joints.extend(new_joints)
    model.loop_closures = _mirror_loop_closures(
        model.loop_closures, names, joint_ids, M, model.base_link)

    # a part folded into its parent's link is folded on the copy too.  A
    # limb rooted at such a part hangs outside itself: its copy keeps its
    # own link
    lumped = set(model.lumped_links)
    model.lumped_links = [*model.lumped_links, *(
        names[ln] for ln in links
        if ln in lumped and parent_of[ln].parent in names)]

    model.ports = [*model.ports, *_mirror_frames(
        model.ports[config_ports:], names, anchors, mirrored_anchors, M,
        spec)]

    return {"root": limb_root, "plane": plane, "links": len(links),
        "mass": added_mass,
            "part_alone": alone,
            "names": [names[ln] for ln in links],
            "attach_to": attach_to,
            "shared": _sharing_to_report(
                model.joints, _in_frame(anchors, frame),
                limb_root, plane, attach_to)}


def _part_alone(joints, limb_root, links):
    """Whether the limb from ``limb_root`` is that one part although its
    rigid body has more: the root hangs on a fixed joint, has nothing below
    it, and the body's other parts are fixed children of the same link (a
    rigid body writes its parts as fixed children of its root link)."""
    if len(links) != 1:
        return False
    up = next((j for j in joints if j.child == limb_root), None)
    if up is None or up.jtype != "fixed":
        return False
    return any(j.parent == up.parent and j.child != limb_root
               and j.jtype == "fixed" for j in joints)


def print_limb_report(reports):
    """Print what :func:`mirror_limbs` generated, or say nothing."""
    from .linkref import report_left_out

    for r in reports:
        if r.get("left_out"):
            # a part this build leaves out: skipped in the form of every
            # section, once per build
            report_left_out("mirror_limbs", r["left_out"], "copy",
                            r["skip"])
            continue
        if r.get("skip"):
            print(f"      mirror_limbs '{r['root']}': NOT generated -- "
                  f"{r['skip']}")
            continue
        print(f"      mirror_limbs: generated {r['links']} link(s) from "
              f"'{r['root']}' through the {r['plane']} plane "
              f"(+{r['mass']:.3f} kg): {', '.join(r['names'])}")
        if r.get("part_alone"):
            print(f"        mirror_limbs '{r['root']}': the limb is this "
                  f"part alone -- it is a fixed part of a rigid body whose "
                  f"other parts hang beside it, not below it; naming the "
                  f"moving link of the limb copies all of it")
        sh = r.get("shared")
        if sh:
            report.note(
                "inferred",
                f"the copy hangs off the same parent as '{r['root']}', which "
                f"joint '{sh['joint']}' drives -- so that one joint now moves "
                f"BOTH limbs.  The mount the copy belongs on is already in "
                f"the model: set attach_to: {sh['attach_to']}",
                subject=r["root"], indent="        ")
    if any(not r.get("skip") for r in reports):
        print("        these links have NO CAD behind them -- they are exact "
              "reflections, so anything genuinely asymmetric is not modelled")


__all__ = [
    "DEFAULT_PLANE",
    "PLANES",
    "link_anchors",
    "mirror_axis",
    "mirror_limbs",
    "mirror_mesh_file",
    "origin_matrix",
    "print_limb_report",
    "shared_actuator",
    "subtree_links",
    "suggest_attach",
]
