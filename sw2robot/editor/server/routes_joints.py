"""Requests about joints: range, effort, axis, type, mimic, and the search for ranges."""
import json
import os
import threading

from sw2robot.exporter.joint_types import (
    can_mimic,
    has_range,
    is_editor_type,
    is_single_dof,
)
from sw2robot.exporter.modelparts.loops import MimicRingError
from sw2robot.exporter.names import (
    joint_ids_by_child,
    package_names,
)

from .autolimits import (
    _limjob,
    _limjob_cancel,
    _limjob_lock,
    _run_auto_limits,
)
from .commit import (
    Want,
    _joint_frames_reply,
    _rebuilt_joints,
    edit_package,
    want_joint,
    want_joint_named,
)
from .jobs import (
    _invalidate_preview_parts,
    _prog_finish,
    _prog_start,
)
from .joint_rows import (
    _flip_in_package_yaml,
    _joint_type_refusal,
    _live_rows,
    _repoint_mimic_masters,
    _row_by_child,
    _set_joint_limit,
    _set_joint_physics_yaml,
    _set_mimic_yaml,
    _unsaved_joint_edits,
    _UnsavedJointEdit,
)
from .joint_values import (
    _axis_of,
    _axis_reversed,
    _limit_in_joint,
    _mimic_in_joint,
    _physics_in_joint,
    _range_type,
    _requested_limit,
)
from .package import (
    _cad_mode,
    _joint_reviewed_ids,
    _parse_urdf,
    _refuse_shapeless_with_collision,
)
from .urdf_mode import (
    _um_live_urdf,
    _um_set_axis,
    _um_set_limits,
    _um_set_mimic,
    _um_set_physics,
    _um_set_types,
)
from .yamldoc import (
    _parse_doc,
)


def _type_is(t):
    """``check(joint)``: the rebuilt joint has type ``t``."""
    return lambda j: j is not None and j.get("type") == t


class JointRoutes:
    """Requests about joints: range, effort, axis, type, mimic, and the search for ranges.

    Mixed into sw2robot.editor.webserver._Handler, which has the request and the answers."""

    def _get_auto_limits(self, path, query, cls):
        """GET /api/auto_limits"""
        # SUBPROCESS sweep (avoids the GIL convoy; see _run_auto_limits).
        # Started ASYNC so the page can poll /api/auto_limits/status for
        # per-joint progress while it runs (the sweep is in the child
        # process, so polling no longer thrashes its GIL).  One at a time.
        if not cls.pkg_dir:
            return self._send_json({"error": "no package open"}, 400)
        # parse + materialize BEFORE claiming the job, so a bad step/max
        # or a live-URDF write failure can't wedge the "running" flag
        # (no worker would start to clear it)
        try:
            step = float((query.get("step") or ["10"])[0])
            mx = float((query.get("max") or ["360"])[0])  # ±2π
            # backoff margins from the colliding edge: deg / mm
            margin_deg = float((query.get("margin_deg") or ["2"])[0])
            margin_mm = float((query.get("margin_mm") or ["2"])[0])
        except ValueError:
            return self._send_json({"error": "bad step/max/margin"}, 400)
        # URDF-input mode: sweep the live overlay (type edits included)
        try:
            pkg = cls.pkg_dir
            _, rel = _um_live_urdf(cls.pkg_dir, cls.urdf_rel)
        except Exception as e:
            return self._send_json(
                {"error": f"could not prepare URDF: {e}"}, 500)
        with _limjob_lock:
            if _limjob["running"]:
                return self._send_json(
                    {"error": "a limit sweep is already running"}, 409)
            _limjob.update(running=True, log=[], error=None,
                           results=None, n=0, total=0, joint=None,
                           phase="loading", proc=None)
        if not _prog_start("limits", ["load model", "sweep joints"]):
            with _limjob_lock:
                _limjob.update(running=False)
            return self._send_json(
                {"error": "a job is already running"}, 409)
        _limjob_cancel.clear()

        # NB: must NOT be named `_job` -- that shadows the module-global
        # `_job` (the extraction job) across this whole method and breaks
        # the /api/extract* handlers with an UnboundLocalError.
        def _sweep_job():
            try:
                results, err = _run_auto_limits(
                    pkg, rel, step, mx, margin_deg, margin_mm)
            except Exception as e:           # never leave it "running"
                results, err = None, f"{type(e).__name__}: {e}"
            cancelled = err == "__cancelled__"
            with _limjob_lock:
                _limjob.update(results=results,
                               error=None if cancelled else err,
                               running=False)
            _prog_finish(error=None if cancelled else err,
                         cancelled=cancelled,
                         result={"results": results})

        try:
            threading.Thread(target=_sweep_job, daemon=True).start()
        except Exception as e:
            # release the guard the never-started worker can't (see the
            # export /start handler for why)
            with _limjob_lock:
                _limjob.update(running=False)
            _prog_finish(error=f"{type(e).__name__}: {e}")
            return self._send_json(
                {"error": f"failed to start sweep: {e}"}, 500)
        return self._send_json({"started": True})

    def _get_auto_limits_cancel(self, path, query, cls):
        """GET /api/auto_limits/cancel"""
        # kill the sweep subprocess (no partial result -- user aborts)
        with _limjob_lock:
            running, proc = _limjob["running"], _limjob["proc"]
        if running:
            _limjob_cancel.set()
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
        return self._send_json({"cancelling": running})

    def _get_auto_limits_status(self, path, query, cls):
        """GET /api/auto_limits/status"""
        with _limjob_lock:
            return self._send_json(
                {"running": _limjob["running"], "n": _limjob["n"],
                 "total": _limjob["total"], "joint": _limjob["joint"],
                 "phase": _limjob["phase"], "error": _limjob["error"],
                 "results": _limjob["results"],
                 "done": not _limjob["running"]})

    def _post_set_limits(self, parsed):
        """POST /api/set_limits"""
        # CAD mode: the range goes into joints.yaml, the package is
        # rebuilt, and a joint counts as applied when the rebuilt URDF
        # has the range; URDF mode edits the overlay.
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        limits = body.get("limits") or []
        # the auto-limits sweep marks its request: a continuous joint it
        # found a range for is saved revolute (_range_type)
        sweep = bool(body.get("sweep"))
        if not cls.pkg_dir:
            return self._send_json({"error": "no package open"}, 400)
        # the type check is made on the URDF the editor serves (the edits
        # made so far included), for both kinds of package, before the way
        # of saving is chosen; a bound not sent keeps what that URDF has
        _, served_rel = _um_live_urdf(cls.pkg_dir, cls.urdf_rel)
        _, served = _rebuilt_joints(cls.pkg_dir, served_rel)
        try:
            parsed_limits = [
                (lm.get("child"),
                 *((0.0, 0.0) if lm.get("continuous") else
                   _requested_limit(lm, served.get(lm.get("child")))),
                 bool(lm.get("continuous")))
                for lm in limits]
        except ValueError as e:
            return self._send_json({"error": str(e)}, 400)
        new_type = {}
        for c, _lo, _hi, cont in parsed_limits:
            have = (served[c].get("type")
                    if served.get(c) is not None else None)
            if not cont and _range_type(have, sweep) != have:
                new_type[c] = _range_type(have, sweep)
        refusal = _joint_type_refusal(
            cls.pkg_dir, served_rel,
            [c for c, _lo, _hi, cont in parsed_limits
             if not cont and c not in new_type],
            has_range, "a range")
        if refusal is not None:
            return self._send_json({"error": refusal}, 409)
        if not _cad_mode(cls.pkg_dir):
            return self._um_reply(_um_set_limits, limits, sweep)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": "joints.yaml not found"}, 400)
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
        names = package_names(txt, cls.pkg_dir)
        linv = names.link_row_refs
        doc = _parse_doc(txt)
        changed_yaml = False
        no_row = []
        live = _live_rows(cls.pkg_dir, txt)
        for child, lo, hi, cont in parsed_limits:
            ky = _set_joint_limit(doc, linv.get(child, child),
                                  lo, hi, cont, live, new_type.get(child))
            changed_yaml = changed_yaml or bool(ky)
            if not ky:
                no_row.append(child)
        unsaved = _unsaved_joint_edits(cls.pkg_dir, cls.urdf_rel,
                                       no_row, "limits")
        if unsaved and not changed_yaml:
            return self._send_json(
                {"error": "; ".join(unsaved.values())}, 409)
        res = edit_package(
            cls.pkg_dir, yml, doc.text,
            f"limits x{len(parsed_limits) - len(no_row)}",
            cls.urdf_rel, kind="joint", wants=[
                want_joint(child, child,
                           lambda j, lo=lo, hi=hi, cont=cont:
                           _limit_in_joint(j, lo, hi, cont), names.link_display)
                for child, lo, hi, cont in parsed_limits
                if child not in no_row])
        if res.error is not None:
            return self._send_json(
                {"error": f"rebuild failed, joints.yaml not "
                          f"changed: {res.error}"}, 500)
        applied, missed = res.applied, res.missed + no_row
        print(f"[sw2robot.web] set_limits: {len(applied)} applied, "
              f"{len(missed)} not matched")
        return self._send_json({**res.reply(), "missed": missed,
                                "not_saved": list(unsaved.values())})

    def _post_set_physics(self, parsed):
        """POST /api/set_physics"""
        # effort/velocity + <dynamics>/<safety_controller>/<calibration>
        # per joint (matched by child).  An item carries only the
        # fields to change: a null field clears it, one not sent is kept.  CAD mode saves it to
        # joints.yaml and rebuilds (applied = in the rebuilt URDF); URDF
        # mode edits the overlay (same split as /api/set_limits).
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        items = body.get("physics") or []
        if not cls.pkg_dir:
            return self._send_json({"error": "no package open"}, 400)
        # checked on the served URDF before the way of saving is chosen,
        # as /api/set_limits does
        refusal = _joint_type_refusal(
            cls.pkg_dir, _um_live_urdf(cls.pkg_dir, cls.urdf_rel)[1],
            [it.get("child") for it in items],
            is_single_dof, "physics")
        if refusal is not None:
            return self._send_json({"error": refusal}, 409)
        if not _cad_mode(cls.pkg_dir):
            return self._um_reply(_um_set_physics, items)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": "joints.yaml not found"}, 400)
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
        names = package_names(txt, cls.pkg_dir)
        linv = names.link_row_refs
        doc = _parse_doc(txt)
        changed_yaml = False
        no_row = []
        live = _live_rows(cls.pkg_dir, txt)
        for it in items:
            child = it.get("child")
            ky = _set_joint_physics_yaml(
                doc, linv.get(child, child), it, live)
            changed_yaml = changed_yaml or bool(ky)
            if not ky:
                no_row.append(child)
        unsaved = _unsaved_joint_edits(cls.pkg_dir, cls.urdf_rel,
                                       no_row, "physics")
        if unsaved and not changed_yaml:
            return self._send_json(
                {"error": "; ".join(unsaved.values())}, 409)
        res = edit_package(
            cls.pkg_dir, yml, doc.text,
            f"physics x{len(items) - len(no_row)}", cls.urdf_rel,
            kind="joint", wants=[
                want_joint(it.get("child"), it.get("child"),
                           lambda j, it=it: _physics_in_joint(j, it),
                           names.link_display)
                for it in items if it.get("child") not in no_row])
        if res.error is not None:
            return self._send_json(
                {"error": f"rebuild failed, joints.yaml not "
                          f"changed: {res.error}"}, 500)
        applied, missed = res.applied, res.missed + no_row
        print(f"[sw2robot.web] set_physics: {len(applied)} applied, "
              f"{len(missed)} not matched")
        return self._send_json({**res.reply(), "missed": missed,
                                "not_saved": list(unsaved.values())})

    def _post_set_axis(self, parsed):
        """POST /api/set_axis"""
        # reverse one or more joints' + direction (axis negated, limits
        # swapped, mimic negated; frame kept).  joints: [<urdf joint
        # name>, ...].  Self-inverse.  CAD mode records it as
        # `flip_axis` in joints.yaml (with that file's limits / mimic
        # converted) and rebuilds; a joint counts as flipped when its
        # rebuilt axis is the old one negated.
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        names = body.get("joints") or []
        if not cls.pkg_dir:
            return self._send_json({"error": "no package open"}, 400)
        if not _cad_mode(cls.pkg_dir):
            return self._um_reply(_um_set_axis, names)
        pkg = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, pkg + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": f"{pkg}.joints.yaml not found -- a flip "
                          f"is kept there; re-extract this package "
                          f"once"}, 400)
        with open(yml, encoding="utf-8") as f:
            ytxt = f.read()
        with open(os.path.join(cls.pkg_dir, cls.urdf_rel),
                  encoding="utf-8") as f:
            utxt = f.read()
        by_name, _ = _rebuilt_joints(cls.pkg_dir, cls.urdf_rel)
        before = {jn: _axis_of(by_name.get(jn)) for jn in names}
        unsaved = []
        try:
            ydoc = _parse_doc(ytxt)
            live = _live_rows(cls.pkg_dir, ytxt)
            for jn in names:
                try:
                    _flip_in_package_yaml(ydoc, utxt, jn,
                                          cls.pkg_dir, live)
                except _UnsavedJointEdit as e:
                    unsaved.append(str(e))
        except Exception as e:
            return self._send_json(
                {"error": f"flip failed: {e}"}, 500)
        if unsaved:
            # refused, as a limit edit on such a joint is: nothing
            # is written, so the joints with a row are not flipped
            # either
            return self._send_json({"error": "; ".join(unsaved)},
                                   409)
        res = edit_package(
            cls.pkg_dir, yml, ydoc.text,
            f"flip axis x{len(names)}", cls.urdf_rel, kind="joint",
            wants=[want_joint_named(
                jn, jn, lambda j, jn=jn: _axis_reversed(
                    before[jn], _axis_of(j))) for jn in names])
        if res.error is not None:
            return self._send_json(
                {"error": f"rebuild failed, joints.yaml not "
                          f"changed: {res.error}"}, 500)
        applied, missed = res.applied, res.missed
        print(f"[sw2robot.web] set_axis: {len(applied)} flipped, "
              f"{len(missed)} not matched")
        return self._send_json({**res.reply(), "not_saved": []})

    def _post_set_types(self, parsed):
        """POST /api/set_types"""
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        changes = body.get("changes") or []
        if not cls.pkg_dir:
            return self._send_json({"error": "no package open"}, 400)
        if not _cad_mode(cls.pkg_dir):
            return self._um_reply(_um_set_types, changes)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": f"{name}.joints.yaml not found -- this "
                          f"package predates config templates; "
                          f"re-extract it once"}, 400)
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
        names = package_names(txt, cls.pkg_dir)
        linv = names.link_row_refs
        doc = _parse_doc(txt)
        applied, missed = [], []
        # "mass_only" is a front-end-only joint type: it maps to a fixed
        # joint PLUS the child component on the `mass_only:` list (weight
        # kept, geometry dropped).  Picking any real type clears it.
        live = _live_rows(cls.pkg_dir, txt)
        mass_add, mass_remove = set(), set()
        for ch in changes:
            c, t = ch.get("child"), ch.get("type")
            c = linv.get(c, c)
            if not is_editor_type(t) or not c:
                missed.append(ch)
                continue
            eff = "fixed" if t == "mass_only" else t
            # match by CHILD only: in a spanning tree each link is
            # a child exactly once, and the URDF renames the root
            # link to base_link while the yaml keeps the component
            # name -- so the parent is NOT a reliable key
            row = _row_by_child(doc, c, live)
            if row is not None:
                doc.set_type(row, eff)
                (mass_add if t == "mass_only" else mass_remove).add(c)
            (applied if row is not None else missed).append(ch)
        if mass_add:
            _refuse_shapeless_with_collision(
                cls.pkg_dir, cls.urdf_rel, txt, mass_add, "mass_only")
        if mass_add or mass_remove:
            doc.update_list("mass_only", add=sorted(mass_add),
                            remove=sorted(mass_remove))
        if mass_add:
            # as /api/set_mass_only: mass-only leaves frame-only
            doc.update_list("frame_only", remove=sorted(mass_add))
        txt = doc.text
        if applied:
            res = edit_package(
                cls.pkg_dir, yml, txt, f"joint type x{len(applied)}",
                cls.urdf_rel, kind="joint", wants=[
                    want_joint(i, ch.get("child"), _type_is(
                        "fixed" if ch.get("type") == "mass_only"
                        else ch.get("type")), names.link_display)
                    for i, ch in enumerate(applied)])
            if res.error is not None:
                return self._send_json(
                    {"error": f"rebuild failed, joints.yaml not "
                              f"changed: {res.error}"}, 500)
            _invalidate_preview_parts()
            missed += [applied[i] for i in res.missed]
            applied = [applied[i] for i in res.applied]
        print(f"[sw2robot.web] set_types: {len(applied)} applied, "
              f"{len(missed)} not matched")
        by_name, _ = _rebuilt_joints(cls.pkg_dir, cls.urdf_rel)
        return self._send_json(
            {"applied": [c.get("name") for c in applied],
             "missed": [c.get("name") for c in missed],
             **_joint_frames_reply(by_name)})

    def _post_set_mimic(self, parsed):
        """POST /api/set_mimic"""
        # changes: [{child, master, multiplier, offset}] to link a
        # follower joint to a driver, or {child, clear: true} to unlink.
        # CAD mode saves to joints.yaml and rebuilds; a change counts as
        # applied when the rebuilt URDF has it.
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        changes = body.get("changes") or []
        if not cls.pkg_dir:
            return self._send_json({"error": "no package open"}, 400)
        if not _cad_mode(cls.pkg_dir):
            return self._um_reply(_um_set_mimic, changes)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": f"{name}.joints.yaml not found -- re-extract "
                          f"this package once"}, 400)
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
        names = package_names(txt, cls.pkg_dir)
        linv = names.link_row_refs
        # store each master by its joint key, which a later rename of
        # the master leaves alone (the build maps it to the URDF name);
        # masters an older editor stored by URDF name move over too
        parsed_urdf = _parse_urdf(cls.pkg_dir, cls.urdf_rel)
        # a joint that is not one scalar (fixed, planar, floating) neither
        # follows nor leads a mimic: the same can_mimic the overlay asks
        no_mimic = [j for j in (parsed_urdf or {}).get("joints", [])
                    if not can_mimic(j["type"])]
        no_mimic_names = {j["name"] for j in no_mimic}
        no_mimic_children = {j["child_link"] for j in no_mimic}
        jkeys = package_names(txt).stale_joint_displays()
        doc = _parse_doc(txt)
        n_old = _repoint_mimic_masters(doc, jkeys)
        live = _live_rows(cls.pkg_dir, txt)
        changed_yaml = bool(n_old)
        wanted = []            # (change, (master, mult, off, clear))
        no_row, saved_any = [], False
        for ch in changes:
            child = ch.get("child")
            master = ch.get("master")
            clear = bool(ch.get("clear"))
            if not child or (not clear and (
                not master or master in no_mimic_names
                or child in no_mimic_children
            )):
                wanted.append((ch, None))
                continue
            mult = float(ch.get("multiplier", 1.0))
            off = float(ch.get("offset", 0.0))
            try:
                ky = _set_mimic_yaml(doc, linv.get(child, child),
                                     jkeys.get(master, master), mult,
                                     off, clear, live=live)
            except MimicRingError as e:
                # refused before the build, which would drop every mimic
                # on the ring; nothing of this request is saved
                shown = doc.get(("joint_names",))
                shown = shown if isinstance(shown, dict) else {}
                return self._send_json(e.reply(
                    child, lambda k, shown=shown: str(shown.get(k, k))), 409)
            changed_yaml = changed_yaml or bool(ky)
            if ky:
                saved_any = True
            else:
                no_row.append(child)
            wanted.append((ch, (master, mult, off, clear)))
        unsaved = _unsaved_joint_edits(cls.pkg_dir, cls.urdf_rel,
                                       no_row, "mimic")
        if unsaved and not saved_any:
            return self._send_json(
                {"error": "; ".join(unsaved.values())}, 409)
        served_joints = {j["name"] for j in (parsed_urdf or {}).get(
            "joints", [])}
        jid_of = joint_ids_by_child(cls.pkg_dir, cls.urdf_rel, txt)
        by_id = {}
        for jn in served_joints:
            by_id.setdefault(names.joint_key(jn), jn)
        for c, jid in jid_of.items():
            by_id.setdefault(jid, next(
                (j["name"] for j in parsed_urdf["joints"]
                 if j["child_link"] == c), jid))
        # a master the request names by its key is checked by the name
        # the build emits for it
        wanted = [(ch, want if want is None or want[0] in served_joints
                   else (by_id.get(want[0], want[0]), *want[1:]))
                  for ch, want in wanted]
        wants = [want_joint(i, ch.get("child"),
                            lambda j, want=want: _mimic_in_joint(j, *want),
                            names.link_display)
                 for i, (ch, want) in enumerate(wanted)
                 if want is not None and ch.get("child") not in no_row]
        res = edit_package(
            cls.pkg_dir, yml, doc.text,
            f"mimic x{len(changes) - len(no_row)}", cls.urdf_rel,
            kind="joint", wants=wants)
        if res.error is not None:
            return self._send_json(
                {"error": f"rebuild failed, joints.yaml not "
                          f"changed: {res.error}"}, 500)
        applied = [wanted[i][0] for i in res.applied]
        missed = [ch for i, (ch, _w) in enumerate(wanted)
                  if i not in res.applied]
        print(f"[sw2robot.web] set_mimic: {len(applied)} applied, "
              f"{len(missed)} not matched")
        return self._send_json(
            {"applied": [c.get("child") for c in applied],
             "missed": [c.get("child") for c in missed],
             "reasons": {wanted[i][0].get("child"): r
                         for i, r in res.reasons.items()},
             "not_saved": list(unsaved.values())})

    def _post_redetect_couplings(self, parsed):
        """POST /api/redetect_couplings"""
        # Re-run the AUTO closed-loop (four-bar) detection on the cached
        # CAD graph and MERGE the resulting <mimic> couplings into the
        # existing joints.yaml -- keeping the user's types/renames/base/
        # limits.  A re-extract reuses the config (directed path) and so
        # never re-detects; this is the non-destructive way to pick the
        # couplings up on a package built before the feature existed.
        cls = type(self)
        if not cls.pkg_dir:
            return self._send_json({"error": "no package open"}, 400)
        if not _cad_mode(cls.pkg_dir):
            return self._send_json(
                {"error": "re-detect needs the CAD graph.json "
                          "(re-extract this package once)"}, 400)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        gj = os.path.join(cls.pkg_dir, "graph.json")
        if not (os.path.exists(yml) and os.path.exists(gj)):
            return self._send_json(
                {"error": "joints.yaml / graph.json missing -- "
                          "re-extract this package once"}, 400)

        from sw2robot.exporter import jointcfg as _jointcfg
        from sw2robot.exporter import model as _M
        from sw2robot.exporter.state import GraphState
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
        cfg = _jointcfg.loads(txt) or {}
        # detect on the AUTO tree, but rooted at the user's chosen base
        # so the joint names line up with their config
        graph = GraphState.load(gj)
        comps, adjacency, _gnd = _M.from_graph(
            graph, exclude=list(cfg.get("exclude") or []),
            expand=cfg.get("expand"), no_expand=cfg.get("no_expand"),
            pkg_dir=cls.pkg_dir)
        base = _M.choose_base(comps, _gnd, cfg.get("base"), adjacency)
        joints = _M.build_tree(comps, adjacency, base)
        by_name = {j.name: j for j in joints}
        doc = _parse_doc(txt)
        applied, missed, drivers = [], [], {}
        for j in joints:
            m = j.mimic
            if not (m and m.get("poly")):
                continue
            try:
                ky = _set_mimic_yaml(
                    doc, j.child, m["joint"], m.get("multiplier", 1.0),
                    m.get("offset", 0.0), False, poly=m.get("poly"))
            except MimicRingError:
                missed.append(j.child)    # the user's mimics already drive it
                continue
            # the follower's real swing (the loop constrains it)
            if j.lower is not None and j.upper is not None:
                _set_joint_limit(doc, j.child, j.lower, j.upper,
                                 False)
            drivers[m["joint"]] = True
            (applied if ky else missed).append(j.child)
        # the driver's travel is bounded by the four-bar toggle, not the
        # default +-pi -- push that limit too
        for dn in drivers:
            dj = by_name.get(dn)
            if dj is not None and dj.lower is not None \
                    and dj.upper is not None:
                _set_joint_limit(doc, dj.child, dj.lower, dj.upper,
                                 False)
        txt = doc.text
        if not applied:
            return self._send_json({"detected": 0, "applied": [],
                                    "missed": missed})
        # each follower gets its mimic, each driver the range written
        display = package_names(txt, cls.pkg_dir).link_display
        wants = [want_joint(c, c, lambda j: j is not None
                            and j.find("mimic") is not None, display)
                 for c in applied]
        for dn in drivers:
            dj = by_name.get(dn)
            if dj is not None and dj.lower is not None \
                    and dj.upper is not None and dj.child not in applied:
                wants.append(want_joint(
                    dj.child, dj.child,
                    lambda j, lo=dj.lower, hi=dj.upper:
                    _limit_in_joint(j, lo, hi, False), display))
        err = edit_package(
            cls.pkg_dir, yml, txt, f"re-detect mimic x{len(applied)}",
            cls.urdf_rel, kind="joint", wants=wants).error
        if err is not None:
            return self._send_json(
                {"error": f"rebuild failed, joints.yaml not "
                          f"changed: {err}"}, 500)
        print(f"[sw2robot.web] redetect_couplings: {len(applied)} "
              f"applied, {len(missed)} not matched")
        return self._send_json(
            {"detected": len(applied) + len(missed),
             "applied": applied, "missed": missed})

    def _post_set_joint_reviewed(self, parsed):
        """POST /api/set_joint_reviewed"""
        # acknowledge that one of the classifier's guesses has been
        # looked at: clears its attention badge without changing the
        # model, so no rebuild is needed.  Mirrors
        # /api/set_mass_reviewed; stored as `joint_reviewed:`.
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        link = body.get("link")
        on = bool(body.get("reviewed", True))
        if not cls.pkg_dir or not link:
            return self._send_json({"error": "no package/link"}, 400)
        if not _cad_mode(cls.pkg_dir):
            return self._send_json(
                {"error": "joint review is a CAD-mode concept"}, 400)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": "joints.yaml not found"}, 400)
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
        # stored by the id of the link's parent joint (the browser
        # sends the link's display name), which neither a rename
        # nor a re-root changes; an entry an older editor wrote for
        # the same joint (its child component) is replaced
        jid_of = joint_ids_by_child(cls.pkg_dir, cls.urdf_rel, txt)
        jid = jid_of.get(link)
        if jid is None:
            # the component name instead of the display name
            inv = package_names(txt, cls.pkg_dir).link_keys
            jid = next((v for d, v in jid_of.items()
                        if inv.get(d, d) == link), None)
        if jid is None:
            return self._send_json(
                {"error": f"'{link}' has no parent joint"}, 400)
        old = _joint_reviewed_ids(txt).get(jid, [])
        doc = _parse_doc(txt)
        jrev = doc.update_list("joint_reviewed",
                               add=[jid] if on else (),
                               remove=[*old, jid])
        txt = doc.text
        edit_package(cls.pkg_dir, yml, txt,
                     f"review joint {jid[:30]}", cls.urdf_rel, kind="review",
                     wants=[Want(jid, lambda b, a: set(),
                                 lambda _b, a: (jid in _joint_reviewed_ids(
                                     a.text)) == on,
                                 f"joint_reviewed: the saved list does not "
                                 f"{'hold' if on else 'drop'} '{jid}'")])
        print(f"[sw2robot.web] set_joint_reviewed: {jid} on={on}")
        return self._send_json({"link": link, "joint": jid,
                                "reviewed": on,
                                "joint_reviewed": jrev})
