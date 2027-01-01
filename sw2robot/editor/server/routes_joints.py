"""Requests about joints: range, effort, axis, type, mimic, and the search for ranges."""
import os
import threading

from sw2robot.exporter import sectioncfg
from sw2robot.exporter.joint_types import (
    has_range,
    is_single_dof,
)
from sw2robot.exporter.modelparts.loops import MimicRingError
from sw2robot.exporter.namecfg import shown_name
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
    want_joint,
    want_joint_named,
)
from .edit_front import (
    Answer,
    Edit,
    Save,
    refuse,
    run_edit,
    with_requests,
)
from .jobs import (
    _invalidate_preview_parts,
    _prog_finish,
    _prog_start,
)
from .joint_edits import (
    JOINT_REQUESTS,
    decide_axis,
    decide_limits,
    decide_mimic,
    decide_physics,
    decide_types,
    type_reply,
)
from .joint_rows import (
    SourceValueKept,
    _flip_in_package_yaml,
    _joint_type_refusal,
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
)
from .link_edits import mass_only_lists
from .package import (
    _cad_mode,
    _joint_reviewed_ids,
    _refuse_shapeless_with_collision,
)
from .urdf_mode import (
    _um,
    _um_live_urdf,
    _um_served,
    _um_set_axis,
    _um_set_limits,
    _um_set_mimic,
    _um_set_physics,
    _um_set_types,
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
        return run_edit(self, JOINT_EDITS["set_limits"])

    def _post_set_physics(self, parsed):
        """POST /api/set_physics"""
        return run_edit(self, JOINT_EDITS["set_physics"])

    def _post_set_axis(self, parsed):
        """POST /api/set_axis"""
        return run_edit(self, JOINT_EDITS["set_axis"])

    def _post_set_types(self, parsed):
        """POST /api/set_types"""
        return run_edit(self, JOINT_EDITS["set_types"])

    def _post_set_mimic(self, parsed):
        """POST /api/set_mimic"""
        return run_edit(self, JOINT_EDITS["set_mimic"])

    def _post_redetect_couplings(self, parsed):
        """POST /api/redetect_couplings"""
        return run_edit(self, JOINT_EDITS["redetect_couplings"])

    def _post_set_joint_reviewed(self, parsed):
        """POST /api/set_joint_reviewed"""
        return run_edit(self, JOINT_EDITS["set_joint_reviewed"])


# --- the edits (see edit_front.py) -------------------------------------------

def _served(ctx):
    """``(by_name, by_child)`` of the URDF the editor serves (the edits made
    so far included), for both kinds of package: the built URDF of a CAD
    package, the in-memory overlay of a plain URDF (:func:`_um_served`),
    which needs no file written beside it."""
    if _cad_mode(ctx.pkg_dir) or _um["state"] is None:
        return _rebuilt_joints(ctx.pkg_dir, ctx.urdf_rel)
    return _um_served(_um["state"])


def _limits_before(ctx, body):
    """The ranges asked (:func:`decide_limits`), checked on the served URDF
    for both kinds of package before the way of saving is chosen: a range
    on a joint that has none is refused."""
    try:
        served = _served(ctx)
        decided = decide_limits(body.get("limits") or [], served,
                                bool(body.get("sweep")))
    except ValueError as e:
        raise refuse(str(e)) from e
    refusal = _joint_type_refusal(
        served,
        [d.key for d in decided
         if not d.values["continuous"] and d.values["type"] is None],
        has_range, "a range")
    if refusal is not None:
        raise refuse(refusal, 409)
    return decided


def _unsaved_or_refuse(ctx, no_row, changed_yaml, what):
    """The edits joints.yaml has no row for (:func:`_unsaved_joint_edits`);
    a request of which nothing could be saved is refused."""
    unsaved = _unsaved_joint_edits(ctx.pkg_dir, ctx.urdf_rel, no_row, what)
    if unsaved and not changed_yaml:
        raise refuse("; ".join(unsaved.values()), 409)
    return unsaved


def _save_rows(ctx, decided, write, what):
    """Write each decided change that is not missed with ``write(doc, row
    ref, decided)``; -> ``(written, no_row, unsaved)``, ``no_row`` the
    children missed or without a row."""
    linv = ctx.names.link_row_refs
    written, no_row, changed_yaml = [], [], False
    for d in decided:
        ky = None if d.missed else write(ctx.doc, linv.get(d.key, d.key), d)
        changed_yaml = changed_yaml or bool(ky)
        (written if ky else no_row).append(d)
    unsaved = _unsaved_or_refuse(ctx, [d.key for d in no_row],
                                 changed_yaml, what)
    return written, [d.key for d in no_row], unsaved


def _row_reply(route, unsaved, no_row):
    def reply(res):
        applied, missed = res.applied, res.missed + no_row
        print(f"[sw2robot.web] {route}: {len(applied)} applied, "
              f"{len(missed)} not matched")
        return {**res.reply(), "missed": missed,
                "not_saved": list(unsaved.values())}
    return reply


def _set_limits(ctx, body):
    # the range goes into joints.yaml, the package is rebuilt, and a joint
    # counts as applied when the rebuilt URDF has the range
    live = ctx.live
    written, no_row, unsaved = _save_rows(
        ctx, ctx.before, lambda doc, row, d: _set_joint_limit(
            doc, row, d.values["lower"], d.values["upper"],
            d.values["continuous"], live, d.values["type"]), "limits")
    return Save(
        _rows_label("limits", len(written)), "joint", [
            want_joint(d.key, d.key,
                       lambda j, v=d.values: _limit_in_joint(
                           j, v["lower"], v["upper"], v["continuous"]),
                       ctx.names.link_display)
            for d in written], _row_reply("set_limits", unsaved, no_row))


def _physics_before(ctx, body):
    """Checked on the served URDF before the way of saving is chosen, as
    /api/set_limits does."""
    from sw2robot.exporter.jointcfg import stated_limit_problem
    for it in body.get("physics") or []:
        problem = stated_limit_problem(effort=it.get("effort"),
                                       velocity=it.get("velocity"))
        if problem is not None:
            raise refuse(f"{it.get('child')}: {problem}")
    refusal = _joint_type_refusal(
        _served(ctx),
        [it.get("child") for it in body.get("physics") or []],
        is_single_dof, "physics")
    if refusal is not None:
        raise refuse(refusal, 409)


def _set_physics(ctx, body):
    # effort/velocity + <dynamics>/<safety_controller>/<calibration> per
    # joint (matched by child).  Applied = in the rebuilt URDF.  Only the
    # fields sent are written: the row keeps the others itself.
    live = ctx.live
    try:
        written, no_row, unsaved = _save_rows(
            ctx, decide_physics(body.get("physics") or [], _served(ctx)),
            lambda doc, row, d: _set_joint_physics_yaml(
                doc, row, d.values["sent"], live), "physics")
    except SourceValueKept as e:
        # nothing of this request is saved
        raise refuse(str(e), 409) from e
    return Save(
        _rows_label("physics", len(written)), "joint", [
            want_joint(d.key, d.key,
                       lambda j, it=d.item: _physics_in_joint(j, it),
                       ctx.names.link_display)
            for d in written], _row_reply("set_physics", unsaved, no_row))


def _set_axis(ctx, body):
    # reverse one or more joints' + direction (axis negated, limits
    # swapped, mimic negated; frame kept).  joints: [<urdf joint name>,
    # ...].  Self-inverse.  Recorded as `flip_axis` in joints.yaml (with
    # that file's limits / mimic converted); a joint counts as flipped when
    # its rebuilt axis is the old one negated.
    joints = body.get("joints") or []
    with open(os.path.join(ctx.pkg_dir, ctx.urdf_rel),
              encoding="utf-8") as f:
        utxt = f.read()
    served = _rebuilt_joints(ctx.pkg_dir, ctx.urdf_rel)
    before = {jn: _axis_of(served[0].get(jn)) for jn in joints}
    unsaved = []
    try:
        ydoc = ctx.doc
        live = ctx.live
        for d in decide_axis(joints, served):
            if d.missed:
                continue
            try:
                _flip_in_package_yaml(ydoc, utxt, d.key, ctx.pkg_dir, live)
            except _UnsavedJointEdit as e:
                unsaved.append(str(e))
    except Exception as e:
        raise refuse(f"flip failed: {e}", 500) from e
    if unsaved:
        # refused, as a limit edit on such a joint is: nothing is written,
        # so the joints with a row are not flipped either
        raise refuse("; ".join(unsaved), 409)

    def reply(res):
        applied, missed = res.applied, res.missed
        print(f"[sw2robot.web] set_axis: {len(applied)} flipped, "
              f"{len(missed)} not matched")
        return {**res.reply(), "not_saved": []}
    return Save(
        _rows_label("flip axis", len(joints)), "joint",
        [want_joint_named(jn, jn, lambda j, jn=jn: _axis_reversed(
            before[jn], _axis_of(j))) for jn in joints], reply)


def _set_types(ctx, body):
    names = ctx.names
    linv = names.link_row_refs
    doc = ctx.doc
    applied, missed = [], []
    live = ctx.live
    mass_add, mass_remove = set(), set()
    for d in decide_types(body.get("changes") or []):
        c = linv.get(d.key, d.key)
        # match by CHILD only: in a spanning tree each link is a child
        # exactly once, and the URDF renames the root link to base_link
        # while the yaml keeps the component name -- so the parent is NOT a
        # reliable key
        row = None if d.missed else _row_by_child(doc, c, live)
        if row is not None:
            doc.set_type(row, d.values["type"])
            (mass_add if d.values["mass_only"] else mass_remove).add(c)
        (applied if row is not None else missed).append(d)
    if mass_add:
        _refuse_shapeless_with_collision(
            ctx.pkg_dir, ctx.urdf_rel, ctx.txt, mass_add, "mass_only")
    for name, (add, remove) in mass_only_lists(mass_add,
                                               mass_remove).items():
        if add or remove:
            doc.update_list(name, add=add, remove=remove)

    def answer(applied, missed):
        print(f"[sw2robot.web] set_types: {len(applied)} applied, "
              f"{len(missed)} not matched")
        served = _rebuilt_joints(ctx.pkg_dir, ctx.urdf_rel)
        return {"applied": type_reply(applied, served),
                "missed": type_reply(missed, served),
                **_joint_frames_reply(served[0])}
    if not applied:
        # nothing to save: answered without a rebuild
        raise Answer(answer(applied, missed))

    def reply(res):
        _invalidate_preview_parts()
        return answer([applied[i] for i in res.applied],
                      missed + [applied[i] for i in res.missed])
    return Save(
        _rows_label("joint type", len(applied)), "joint", [
            want_joint(i, d.key, _type_is(d.values["type"]),
                       names.link_display)
            for i, d in enumerate(applied)], reply)


def _set_mimic(ctx, body):
    # changes: [{child, master, multiplier, offset}] to link a follower
    # joint to a driver, or {child, clear: true} to unlink.  A change
    # counts as applied when the rebuilt URDF has it.
    changes = body.get("changes") or []
    txt = ctx.txt
    names = ctx.names
    linv = names.link_row_refs
    served = _rebuilt_joints(ctx.pkg_dir, ctx.urdf_rel)
    decided = decide_mimic(changes, served)
    # store each master by its joint key, which a later rename of the
    # master leaves alone (the build maps it to the URDF name); masters an
    # older editor stored by URDF name move over too
    jkeys = package_names(txt).stale_joint_displays()
    doc = ctx.doc
    _repoint_mimic_masters(doc, jkeys)
    live = ctx.live
    no_row, saved_any = [], False
    for d in decided:
        if d.missed:
            continue
        v = d.values
        try:
            ky = _set_mimic_yaml(doc, linv.get(d.key, d.key),
                                 jkeys.get(v["master"], v["master"]),
                                 v["multiplier"], v["offset"], v["clear"],
                                 live=live)
        except MimicRingError as e:
            # refused before the build, which would drop every mimic on
            # the ring; nothing of this request is saved
            raise Answer(e.reply(
                d.key,
                lambda k: str(shown_name(doc.data, "joint_names", k))),
                409) from e
        if ky:
            saved_any = True
        else:
            no_row.append(d.key)
    unsaved = _unsaved_or_refuse(ctx, no_row, saved_any, "mimic")
    # a master the request names by its key is checked by the name the
    # build emits for it
    jid_of = joint_ids_by_child(ctx.pkg_dir, ctx.urdf_rel, txt)
    by_id = {}
    for jn in served[0]:
        by_id.setdefault(names.joint_key(jn), jn)
    for c, jid in jid_of.items():
        j = served[1].get(c)
        by_id.setdefault(jid, j.get("name") if j is not None else jid)

    def emitted(master):
        return master if master in served[0] else by_id.get(master, master)
    wants = [want_joint(i, d.key, lambda j, v=d.values: _mimic_in_joint(
                 j, emitted(v["master"]), v["multiplier"], v["offset"],
                 v["clear"]), names.link_display)
             for i, d in enumerate(decided)
             if not d.missed and d.key not in no_row]

    def reply(res):
        applied = [decided[i].item for i in res.applied]
        missed = [d.item for i, d in enumerate(decided)
                  if i not in res.applied]
        print(f"[sw2robot.web] set_mimic: {len(applied)} applied, "
              f"{len(missed)} not matched")
        return {"applied": [c.get("child") for c in applied],
                "missed": [c.get("child") for c in missed],
                "reasons": {decided[i].key: r
                            for i, r in res.reasons.items()},
                "not_saved": list(unsaved.values())}
    return Save(_rows_label("mimic", len(changes) - len(no_row)), "joint",
                wants, reply)


def _redetect_couplings(ctx, body):
    # Re-run the AUTO closed-loop (four-bar) detection on the cached CAD
    # graph and MERGE the resulting <mimic> couplings into the existing
    # joints.yaml -- keeping the user's types/renames/base/limits.  A
    # re-extract reuses the config (directed path) and so never
    # re-detects; this is the non-destructive way to pick the couplings up
    # on a package built before the feature existed.
    from sw2robot.exporter import jointcfg as _jointcfg
    from sw2robot.exporter import model as _M
    from sw2robot.exporter.modelparts.assemble import (
        representation_policy,
        settled_mate_graph,
        sw2urdf_source,
    )
    from sw2robot.exporter.modelparts.limits import attach_base_held_limits
    from sw2robot.exporter.state import GraphState
    cfg = _jointcfg.loads(ctx.txt) or {}
    # detect on the AUTO tree of the parts and mates the build uses, but
    # rooted at the user's chosen base so the joint names line up with
    # their config
    graph = GraphState.load(os.path.join(ctx.pkg_dir, "graph.json"))
    sw2 = sw2urdf_source(graph, cfg)
    policy = representation_policy(graph, cfg, None, sw2.hold)
    comps, adjacency, ground, _names, base_held = settled_mate_graph(
        graph, cfg, sw2, policy, sectioncfg.exclude_entries(cfg),
        pkg_dir=ctx.pkg_dir, check_carried=True)
    base = _M.choose_base(comps, ground, cfg.get("base"), adjacency)
    if base_held:
        attach_base_held_limits(adjacency, base, base_held, check=True)
    joints = _M.build_tree(comps, adjacency, base,
                           motors=_M.actuator_names(cfg))
    by_name = {j.name: j for j in joints}
    doc = ctx.doc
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
            _set_joint_limit(doc, j.child, j.lower, j.upper, False)
        drivers[m["joint"]] = True
        (applied if ky else missed).append(j.child)
    # the driver's travel is bounded by the four-bar toggle, not the
    # default +-pi -- push that limit too
    for dn in drivers:
        dj = by_name.get(dn)
        if dj is not None and dj.lower is not None \
                and dj.upper is not None:
            _set_joint_limit(doc, dj.child, dj.lower, dj.upper, False)
    if not applied:
        raise Answer({"detected": 0, "applied": [], "missed": missed})
    # each follower gets its mimic, each driver the range written; the
    # names are those of the edited text
    display = package_names(doc.text, ctx.pkg_dir).link_display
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

    def reply(_res):
        print(f"[sw2robot.web] redetect_couplings: {len(applied)} "
              f"applied, {len(missed)} not matched")
        return {"detected": len(applied) + len(missed),
                "applied": applied, "missed": missed}
    return Save(f"re-detect mimic x{len(applied)}", "joint", wants, reply)


def _set_joint_reviewed(ctx, body):
    # acknowledge that one of the classifier's guesses has been looked at:
    # clears its attention badge without changing the model, so no rebuild
    # is needed.  Mirrors /api/set_mass_reviewed; stored as
    # `joint_reviewed:`.
    link = body.get("link")
    on = bool(body.get("reviewed", True))
    txt = ctx.txt
    # stored by the id of the link's parent joint (the browser sends the
    # link's display name), which neither a rename nor a re-root changes;
    # an entry an older editor wrote for the same joint (its child
    # component) is replaced
    jid_of = joint_ids_by_child(ctx.pkg_dir, ctx.urdf_rel, txt)
    jid = jid_of.get(link)
    if jid is None:
        # the component name instead of the display name
        inv = ctx.names.link_keys
        jid = next((v for d, v in jid_of.items()
                    if inv.get(d, d) == link), None)
    if jid is None:
        raise refuse(f"'{link}' has no parent joint")
    old = _joint_reviewed_ids(txt).get(jid, [])
    jrev = ctx.doc.update_list("joint_reviewed",
                               add=[jid] if on else (),
                               remove=[*old, jid])

    def reply(_res):
        print(f"[sw2robot.web] set_joint_reviewed: {jid} on={on}")
        return {"link": link, "joint": jid, "reviewed": on,
                "joint_reviewed": jrev}
    return Save(
        f"review joint {jid[:30]}", "review",
        [Want(jid, lambda b, a: set(),
              lambda _b, a: (jid in _joint_reviewed_ids(a.text)) == on,
              f"joint_reviewed: the saved list does not "
              f"{'hold' if on else 'drop'} '{jid}'")], reply)


def _rows_label(what, n):
    """The undo label of a joint edit of ``n`` rows, on both kinds of
    package."""
    return f"{what} x{n}"


def _sent_label(what, field):
    """``label(body)`` of a plain-URDF joint edit: ``_rows_label`` of the
    rows the body sends in ``field``."""
    return lambda b: _rows_label(what, len(b.get(field) or []))


#: The joint edits: the CAD function and the plain-URDF one of each.
JOINT_EDITS = with_requests({
    "set_limits": Edit(
        label=_sent_label("limits", "limits"),
        cad=_set_limits, before=_limits_before,
        urdf=(_um_set_limits, lambda b: (b.get("limits") or [],
                                         bool(b.get("sweep"))))),
    "set_physics": Edit(
        label=_sent_label("physics", "physics"),
        cad=_set_physics, before=_physics_before,
        urdf=(_um_set_physics, lambda b: (b.get("physics") or [],))),
    "set_axis": Edit(
        label=_sent_label("flip axis", "joints"),
        cad=_set_axis,
        urdf=(_um_set_axis, lambda b: (b.get("joints") or [],)),
        missing="{name}.joints.yaml not found -- a flip is kept there; "
                "re-extract this package once"),
    "set_types": Edit(
        label=_sent_label("joint type", "changes"),
        cad=_set_types,
        urdf=(_um_set_types, lambda b: (b.get("changes") or [],)),
        missing="{name}.joints.yaml not found -- this package predates "
                "config templates; re-extract it once"),
    "set_mimic": Edit(
        label=_sent_label("mimic", "changes"),
        cad=_set_mimic,
        urdf=(_um_set_mimic, lambda b: (b.get("changes") or [],)),
        missing="{name}.joints.yaml not found -- re-extract this package "
                "once"),
    "redetect_couplings": Edit(
        cad=_redetect_couplings,
        urdf="re-detect needs the CAD graph.json (re-extract this package "
             "once)",
        missing="joints.yaml / graph.json missing -- re-extract this "
                "package once",
        also_needs=("graph.json",), reads_body=False),
    "set_joint_reviewed": Edit(
        cad=_set_joint_reviewed,
        urdf="joint review is a CAD-mode concept",
        needs=lambda b: b.get("link"), needs_message="no package/link"),
}, JOINT_REQUESTS)
