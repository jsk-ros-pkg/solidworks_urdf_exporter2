"""The collision model behind the live check and the preview."""
import logging
import os

from sw2robot.exporter import joint_types

from .jobs import (
    _coll,
    _coll_lock,
    _coll_preview_job,
    _coll_preview_lock,
    _prog_finish,
    _prog_stage,
    _prog_update,
)
from .package import (
    _cad_mode,
)
from .package_lock import (
    package_lock,
)
from .urdf_mode import (
    _um,
    _um_export_urdf,
    _um_live_urdf,
)

logger = logging.getLogger(__name__)

# scikit-robot (>=0.5.4) gives a URDF planar / floating joint as many
# coordinates as joint_types.dof says (PlanarJoint [u, v, theta],
# FloatingJoint [x, y, z, rx, ry, rz]).


def _collision_key(pkg_dir, urdf_rel):
    # Both editor modes must use the current geometry and joint overrides.
    urdf_path, _ = _um_live_urdf(pkg_dir, urdf_rel)
    return urdf_path, os.stat(urdf_path).st_mtime_ns


def _select_collision_model(key):
    """Invalidate any previous pose context under _coll_lock when the URDF
    changed, and note its planar and floating joints for the build to check."""
    import xml.etree.ElementTree as ET

    if _coll["key"] == key:
        return
    _coll.update(key=key, ctx=None, building=False, error=None, multi_dof={})
    try:
        joints = ET.parse(key[0]).getroot().findall("joint")
        _coll["multi_dof"] = {j.get("name", ""): j.get("type") for j in joints
                              if joint_types.is_multi_dof(j.get("type"))}
    except (OSError, ET.ParseError) as e:
        _coll["error"] = str(e)


def _set_collision_pose(joints, angles):
    """Pose the collision model: ``angles`` maps a joint name to its value, a
    list of coordinates for a planar or floating joint (scikit-robot's order).
    A joint missing from ``angles`` goes to zero; a value that does not fit
    the joint leaves it where it was."""
    import numpy as np

    for name, j in joints.items():
        value = angles.get(name)
        try:
            if j.joint_dof > 1:
                q = (np.zeros(j.joint_dof) if value is None
                     else np.asarray(value, dtype=float))
                if q.shape == (j.joint_dof,) and np.all(np.isfinite(q)):
                    j.joint_angle(q)
            else:
                j.joint_angle(float(0.0 if value is None else value))
        except (TypeError, ValueError):
            pass    # a value the page sent that is no angle: joint stays put


def _link_poses(robot, names):
    """``{link: 4x4 list}``: each named link's pose in the root link's frame."""
    links = {link.name: link for link in robot.link_list}
    root_inv = robot.root_link.copy_worldcoords().inverse_transformation()
    return {n: root_inv.copy_worldcoords().transform(
                links[n].copy_worldcoords()).T().tolist()
            for n in names if n in links}


def _build_collision(urdf_path, key, pkg_dir=None, multi_dof=None):
    try:
        import numpy as np
        from skrobot.models.urdf import RobotModelFromURDF

        from .. import autoinit
        # skrobot (>=0.3.16) resolves package:// meshes itself (ament/rospkg +
        # the sourced ROS env), so the URDF loads directly -- no pre-resolved
        # temp copy needed.
        robot = RobotModelFromURDF(urdf_file=urdf_path)
        loaded = {j.name: j for j in robot.joint_list}
        for name, jtype in (multi_dof or {}).items():
            # scikit-robot >=0.5.4 loads both types as joints; one that did
            # not load with all its coordinates is an error, not a
            # model whose pose would quietly differ from the editor's
            dof = getattr(loaded.get(name), "joint_dof", None)
            if dof != joint_types.dof(jtype):
                raise RuntimeError(
                    f"scikit-robot loaded {jtype} joint {name!r} with "
                    f"{dof} coordinates, not {joint_types.dof(jtype)}")
        meshes = autoinit.link_meshes(robot)
        # prefer the CoACD convex parts (generated via the export panel) when
        # present: accurate AND convex-fast, so no exact-mesh confirm is needed.
        # Otherwise fall back to hull broadphase + exact-mesh verification, which
        # matches the exact-mesh limit sweep (fat hulls alone light up red before
        # the joint reaches its limit).
        parts = {}
        if pkg_dir:
            preview = os.path.join(pkg_dir, "meshes", ".coacd_cache", "preview")
            # GLBs outlive the job, including late writes after cancellation.
            # Only the current job can vouch for their link frames.
            with _coll_preview_lock:
                current = [name for name in meshes if name in _coll_preview_job["parts"]]
            if current:
                parts = autoinit.load_collision_parts(preview, current)
        if parts:
            sc = autoinit.SelfCollision(robot, meshes, parts=parts)
        else:
            sc = autoinit.SelfCollision(robot, meshes, confirm=True)
        joints = {}
        for j in robot.joint_list:
            if type(j).__name__ in ("RotationalJoint", "LinearJoint"):
                try:    # widen limits: the page may preview beyond them
                    j.min_angle, j.max_angle = -4 * np.pi, 4 * np.pi
                except (AttributeError, TypeError, ValueError):
                    pass    # a joint that refuses: previews within its range
                joints[j.name] = j
            elif j.name in (multi_dof or {}):
                joints[j.name] = j
        with _coll_lock:
            if _coll["key"] == key:      # not re-targeted meanwhile
                _coll.update(ctx={"sc": sc, "joints": joints, "robot": robot},
                             building=False, error=None)
        print(f"[sw2robot.web] collision model ready: "
              f"{len(parts)} CoACD-part links + "
              f"{len(meshes) - len(parts)} hulls, "
              f"{len(sc.baseline)} baseline pairs")
    except Exception as e:
        with _coll_lock:
            if _coll["key"] == key:
                _coll.update(ctx=None, building=False, error=repr(e))
        logger.error(f"[sw2robot.web] collision model FAILED: {e!r}")


def _preview_urdf_text(pkg_dir, urdf_rel):
    """The URDF text a collision preview reads, taken under the package's lock
    when it starts: the built URDF of a CAD package, the overlay rendered in
    memory for a URDF opened directly (as the export packages it).  Nothing
    is written to the package to get it.

    Raises
    ------
    OSError
        When the CAD package's URDF cannot be read.
    ValueError
        When no overlay is loaded for a URDF package.
    """
    with package_lock(pkg_dir):
        if _cad_mode(pkg_dir):
            with open(os.path.join(pkg_dir, *urdf_rel.split("/")),
                      encoding="utf-8") as f:
                return f.read()
        if _um["state"] is None:
            raise ValueError(f"no URDF overlay is loaded for {pkg_dir}")
        return _um_export_urdf(_um["state"])


def _run_coll_preview_job(pkg_dir, robot_name, urdf_text, quality, mode="coacd"):
    """Background collision preview of ``urdf_text`` (see
    :func:`_preview_urdf_text`)."""
    from sw2robot.exporter.ros_collision import collision_preview_glbs

    def _on_start(link):                  # a link's decomposition began
        with _coll_preview_lock:
            if link not in _coll_preview_job["inflight"]:
                _coll_preview_job["inflight"].append(link)
            _coll_preview_job["current"] = link
        _prog_update(sub=link)

    def _progress(done, total, link, rel):    # a link finished
        with _coll_preview_lock:
            if _coll_preview_job.get("invalidated"):
                return
            _coll_preview_job["done"] = done
            _coll_preview_job["total"] = total
            if link in _coll_preview_job["inflight"]:
                _coll_preview_job["inflight"].remove(link)
            if rel:
                _coll_preview_job["parts"][link] = "/pkg/" + rel
            parts = dict(_coll_preview_job["parts"])
        # unified progress: one stage, frac per link; the client reads
        # result.parts each poll and pops each mesh into the viewer as it lands
        _prog_stage("build collision preview",
                    frac=(done / total) if total else None,
                    label=(f"{done}/{total} links" if total else None))
        _prog_update(result={"parts": parts, "mode": mode})

    def _should_cancel():
        with _coll_preview_lock:
            return _coll_preview_job["cancel"]
    try:
        collision_preview_glbs(pkg_dir, robot_name, quality=quality, mode=mode,
                               progress=_progress, on_start=_on_start,
                               should_cancel=_should_cancel,
                               urdf_text=urdf_text)
        with _coll_preview_lock:
            stopped = _coll_preview_job["cancel"]
            _coll_preview_job.update(running=False, current=None, inflight=[],
                              cancelled=stopped)
            parts = dict(_coll_preview_job["parts"])
        # the live self-collision model can now use these convex parts -- drop
        # the current one so the next /api/collision/init rebuilds with them
        with _coll_lock:
            _coll.update(key=None, ctx=None)
        _prog_finish(result={"parts": parts, "mode": mode}, cancelled=stopped)
        print(f"[sw2robot.web] collision preview "
              f"{'cancelled' if stopped else 'ready'}: "
              f"{len(parts)} links")
    except Exception as e:
        with _coll_preview_lock:
            _coll_preview_job.update(running=False, error=repr(e))
        _prog_finish(error=repr(e))
        logger.error(f"[sw2robot.web] collision preview FAILED: {e!r}")
