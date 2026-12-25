"""Requests about collision: the live check, its settings and the preview of the parts."""
import json
import os
import threading
import time

from sw2robot.exporter.collision import COLLISION_KEY

from .collision import (
    _build_collision,
    _collision_key,
    _link_poses,
    _preview_urdf_text,
    _run_coll_preview_job,
    _select_collision_model,
    _set_collision_pose,
)
from .commit import (
    edit_package,
    want_setting,
)
from .jobs import (
    _coll,
    _coll_lock,
    _coll_preview_job,
    _coll_preview_lock,
    _invalidate_preview_parts,
    _prog_finish,
    _prog_start,
    _reset_coll_preview_job,
)
from .package import (
    _cad_mode,
)
from .package_lock import (
    holding_open_package,
)
from .variants import (
    _collision_payload,
    _set_link_collision_yaml,
)
from .yamldoc import (
    _parse_doc,
    _yaml_config,
)


class CollisionRoutes:
    """Requests about collision: the live check, its settings and the preview of the parts.

    Mixed into sw2robot.editor.webserver._Handler, which has the request and the answers."""

    def _get_collision_config(self, path, query, cls):
        """GET /api/collision_config"""
        # per-link collision geometry (`collision:`) for the panel
        if not cls.pkg_dir or not _cad_mode(cls.pkg_dir):
            return self._send_json(
                {"error": "collision geometry is set in a CAD "
                          "package's joints.yaml"}, 400)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        txt = open(yml, encoding="utf-8").read() \
            if os.path.exists(yml) else ""
        try:
            return self._send_json(_collision_payload(
                txt, cls.pkg_dir, cls.urdf_rel))
        except ValueError as e:
            return self._send_json({"error": str(e)}, 400)

    def _get_collision_init(self, path, query, cls):
        """GET /api/collision/init"""
        if not cls.pkg_dir:
            return self._send_json({"error": "no package open"}, 400)
        key = _collision_key(cls.pkg_dir, cls.urdf_rel)
        with _coll_lock:
            _select_collision_model(key)
            if (_coll["ctx"] is None and not _coll["building"]
                    and not _coll["error"]):
                _coll["building"] = True
                threading.Thread(target=_build_collision,
                                 args=(key[0], key, cls.pkg_dir,
                                       dict(_coll["multi_dof"])),
                                 daemon=True).start()
            ready = _coll["ctx"] is not None
            return self._send_json({
                "ready": ready, "building": _coll["building"],
                "error": _coll["error"],
                "baseline": (len(_coll["ctx"]["sc"].baseline)
                             if ready else None)})

    def _get_collision_preview_init(self, path, query, cls):
        """GET /api/collision/preview/init"""
        cls = type(self)
        if not cls.pkg_dir:
            return self._send_json({"error": "no package open"}, 400)
        from sw2robot.exporter.ros_export import PREVIEW_COLLISION_MODES
        mode = (query.get("mode") or ["coacd"])[0]
        if mode not in PREVIEW_COLLISION_MODES:
            return self._send_json(
                {"error": f"unsupported collision mode: {mode}"}, 400)
        # quality only affects CoACD, but validate it regardless so a
        # malformed value is never silently accepted (and echoed back)
        # for hull
        quality = (query.get("quality") or ["balanced"])[0]
        if quality not in ("balanced", "fine"):
            return self._send_json(
                {"error": f"unsupported collision quality: {quality}"},
                400)
        # same standard-layout requirement as the ZIP export: the
        # generator reads urdf/<name>.urdf + meshes/
        if not _cad_mode(cls.pkg_dir) \
                and os.path.normpath(os.path.join(cls.pkg_dir, cls.urdf_rel)) \
                != os.path.normpath(os.path.join(
                    cls.pkg_dir, "urdf", cls.robot_name + ".urdf")):
            return self._send_json(
                {"error": "collision generation needs the standard "
                 "<pkg>/urdf/<name>.urdf + <pkg>/meshes/ layout"}, 400)
        with _coll_preview_lock:
            if _coll_preview_job["running"]:
                return self._send_json({"error": "already running"}, 409)
        try:
            with holding_open_package(lambda: cls.pkg_dir) as pkg_dir:
                robot_name = cls.robot_name
                urdf_text = _preview_urdf_text(pkg_dir, cls.urdf_rel)
        except (OSError, ValueError) as e:
            return self._send_json(
                {"error": f"cannot read the URDF to preview: {e}"}, 400)
        if not _prog_start("collision", ["build collision preview"]):
            return self._send_json(
                {"error": "a job is already running"}, 409)
        _reset_coll_preview_job()
        with _coll_preview_lock:
            _coll_preview_job.update(running=True, quality=quality, mode=mode)
        try:
            threading.Thread(
                target=_run_coll_preview_job,
                args=(pkg_dir, robot_name, urdf_text, quality,
                      mode),
                daemon=True).start()
        except Exception as e:
            # release the guard the never-started worker can't (see the
            # export /start handler for why)
            with _coll_preview_lock:
                _coll_preview_job.update(running=False)
            _prog_finish(error=f"{type(e).__name__}: {e}")
            return self._send_json(
                {"error": f"failed to start collision preview: {e}"}, 500)
        return self._send_json(
            {"running": True, "quality": quality, "mode": mode})

    def _get_collision_preview_cancel(self, path, query, cls):
        """GET /api/collision/preview/cancel"""
        # request stop; the job ends at the next link boundary (CoACD
        # itself is not interruptible mid-link)
        with _coll_preview_lock:
            if _coll_preview_job["running"]:
                _coll_preview_job["cancel"] = True
        return self._send_json({"cancelling": True})

    def _post_collision(self, parsed):
        """POST /api/collision"""
        _t0 = time.time()
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        angles = body.get("angles") or {}
        cls = type(self)
        if not cls.pkg_dir:
            return self._send_json({"error": "no package open"}, 400)
        key = _collision_key(cls.pkg_dir, cls.urdf_rel)
        _t1 = time.time()
        with _coll_lock:
            _select_collision_model(key)
            ctx = _coll["ctx"]
            if ctx is None:
                return self._send_json({"ready": False})
            _set_collision_pose(ctx["joints"], angles)
            pairs = sorted(tuple(sorted(p))
                           for p in ctx["sc"].new_pairs())
            # the posed links in the root link's frame, for a
            # caller checking that its pose is the one collided
            poses = _link_poses(ctx["robot"],
                                body.get("link_poses") or ())
        _t2 = time.time()
        links = sorted({l for p in pairs for l in p})
        if os.environ.get("SW2ROBOT_TIME_COLLISION"):
            print(f"[sw2robot.web] /api/collision read={_t1-_t0:.3f}s "
                  f"compute={_t2-_t1:.3f}s", flush=True)
        return self._send_json({"ready": True, "pairs": pairs,
                                "links": links, "link_poses": poses})

    def _post_set_collision(self, parsed):
        """POST /api/set_collision"""
        # one link's `collision:` entry (mode + primitives); entry
        # None clears it.  Validated, saved with an undo step, and
        # rebuilt -- a build the entry breaks (a missing file, CoACD
        # not installed) rolls the config back and says why.
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        link = body.get("link")
        if not cls.pkg_dir or not link:
            return self._send_json({"error": "no package/link"}, 400)
        if not _cad_mode(cls.pkg_dir):
            return self._send_json(
                {"error": "collision geometry is set in a CAD "
                          "package's joints.yaml"}, 400)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": "joints.yaml not found"}, 400)
        with open(yml, encoding="utf-8") as f:
            before = f.read()
        try:
            doc = _parse_doc(before)
            key, entry = _set_link_collision_yaml(
                doc, link, body.get("entry"), key=body.get("key"),
                pkg_dir=cls.pkg_dir)
        except ValueError as e:
            return self._send_json({"error": str(e)}, 400)
        txt = doc.text
        if txt == before:
            return self._send_json({"link": link, "key": key,
                                    "entry": entry, "changed": False})
        # the entry reaches the link it names (key), as the build
        # resolves it, and changes no other link
        err = edit_package(
            cls.pkg_dir, yml, txt,
            body.get("label") or f"collision of {link[:30]}",
            cls.urdf_rel, kind="link", wants=[want_setting(
                link, key, COLLISION_KEY,
                (_yaml_config(txt).get(COLLISION_KEY) or {}).get(key)
                if entry else None)]).error
        if err is not None:
            return self._send_json(
                {"error": f"rebuild failed, collision of {link} not "
                          f"changed: {err}"}, 400)
        _invalidate_preview_parts()
        print(f"[sw2robot.web] set_collision: {link} ({key}) -> {entry}")
        return self._send_json({"link": link, "key": key,
                                "entry": entry, "changed": True})

    def _post_collision_fit(self, parsed):
        """POST /api/collision/fit"""
        # fit primitives to a link's mesh (or a box of it); returns
        # them for the panel to add -- nothing is saved here
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        link = body.get("link")
        if not cls.pkg_dir or not link:
            return self._send_json({"error": "no package/link"}, 400)
        import xml.etree.ElementTree as ET

        from sw2robot.exporter import collision_fit as F
        try:
            urdf_path = os.path.join(cls.pkg_dir, cls.urdf_rel)
            mesh = F.link_mesh(ET.parse(urdf_path).getroot(),
                               cls.pkg_dir, link)
            region = body.get("region")
            if region:
                mesh = F.crop_to_box(mesh, region.get("center"),
                                     region.get("half_extents"))
            taken = set(body.get("taken") or [])
            method = body.get("method")
            if method == "spheres":
                prims = F.fit_spheres(
                    mesh, max_error=body.get("max_error"),
                    count=body.get("count"), taken=taken)
            elif method == "capsules":
                prims = F.fit_capsule_chain(
                    mesh, segments=body.get("segments"),
                    max_error=body.get("max_error"), taken=taken)
            else:
                return self._send_json(
                    {"error": f"method must be 'spheres' or "
                              f"'capsules', got {method!r}"}, 400)
            report = F.fit_report(mesh, prims)
        except (ValueError, TypeError) as e:
            return self._send_json({"error": str(e)}, 400)
        print(f"[sw2robot.web] collision fit: {link} {method} -> "
              f"{len(prims)} primitive(s), {report}")
        return self._send_json(
            {"link": link, "primitives": [p.to_config() for p in prims],
             "report": report})
