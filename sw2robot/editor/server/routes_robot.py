"""Requests about the whole robot: base, root pose, names, ports, variants, undo and history."""
import copy
import os
import urllib.parse

from sw2robot.editor.core import name_is_valid
from sw2robot.exporter.model import (
    safe_name,
    unique_name,
)
from sw2robot.exporter.modelparts.loops import MimicRingError
from sw2robot.exporter.namecfg import name_map, names_section, root_link_name
from sw2robot.exporter.names import (
    package_names,
    port_entry_names,
    rename_inverse,
)
from sw2robot.exporter.sectioncfg import port_joint_name, port_names

from .commit import (
    HistoryConflict,
    Robot,
    Want,
    _hist,
    edit_package,
    step_history,
    want_ports,
    want_root,
    want_root_frame,
)
from .edit_front import (
    SAME_AS_CAD,
    Answer,
    Edit,
    Save,
    refuse,
    run_edit,
    with_requests,
)
from .export import (
    _read_root_pose,
)
from .jobs import (
    _invalidate_preview_parts,
)
from .joint_rows import (
    _built_model,
    _canonical_tree_payload,
    _model_parts,
    _model_root,
    _port_named,
    _rename_port,
    _repoint_mimic_masters,
    _rot_z_to,
    _zdir_to_rpy,
)
from .link_edits import (
    LINK_REQUESTS,
    decide_rename,
    decide_reset_names,
    invalid_name_message,
    rename_reply,
    rename_request,
    reset_names_reply,
)
from .mirror import (
    _ROOT_POSE_PLANE_ATOL,
    _keep_mirror_planes,
    _mirrored_limb_holding,
    _MirrorPlaneMoved,
    _reroot_rows,
    settings_naming,
)
from .package import (
    _cad_mode,
    _load_graph,
    _urdf_names,
    _urdf_view_tables,
)
from .urdf_mode import (
    SW2URDF_MODES,
    _sw2urdf_status,
    _um,
    _um_drop_no_edits,
    _um_meaning,
    _um_overlay_json,
    _um_put_back,
    _um_rename,
    _um_reset_names,
    _um_restore,
    _um_save,
)
from .variant_edits import (
    _apply_variant_body,
    _tidy_spec,
)
from .variants import (
    _VARIANT_PREVIEW_CACHE_LOCK,
    _VARIANT_PREVIEW_URDF,
    _save_variant_yaml,
    _variant_preview_cached,
    _variant_preview_rel,
)
from .yamldoc import (
    _parse_doc,
    _read_cfg,
    _yaml_config,
)


def _port_parent(robot, port):
    """The link the port ``port`` of ``robot`` hangs from."""
    return robot.by_child[port].find("parent").get("link")


def _ports_on(robot, link):
    """How many ports of ``robot`` hang from ``link``."""
    return sum(_port_parent(robot, n) == link for n in robot.ports())


class RobotRoutes:
    """Requests about the whole robot: base, root pose, names, ports, variants, undo and history.

    Mixed into sw2robot.editor.webserver._Handler, which has the request and the answers."""

    # -- build variants (the sub-assembly mode) ---------------------------
    def _variant_inputs(self):
        """``(graph, joints.yaml path, its text)`` of the open CAD package;
        ValueError when there is none, a PackageFileError naming the
        graph.json that cannot be read."""
        cls = type(self)
        if not cls.pkg_dir:
            raise ValueError("no package open")
        if not _cad_mode(cls.pkg_dir):
            raise ValueError("build variants need the CAD graph.json")
        graph = _load_graph(cls.pkg_dir)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        txt = ""
        if os.path.exists(yml):
            with open(yml, encoding="utf-8") as f:
                txt = f.read()
        return graph, yml, txt

    def _variant_get(self, path, variant):
        from sw2robot.exporter.variant import (
            VariantError,
            variant_names,
            variant_robot_name,
        )

        cls = type(self)
        if path == "/api/subassemblies" and cls.pkg_dir \
                and not _cad_mode(cls.pkg_dir):
            return self._send_json({"subassemblies": [], "variants": [],
                                    "mode": "urdf"})
        try:
            graph, yml, txt = self._variant_inputs()
            if path == "/api/canonical_tree":
                payload = _canonical_tree_payload(
                    graph, txt, os.path.join(cls.pkg_dir, "meshes"))
                payload["mode"] = "cad"
                return self._send_json(payload)
            preview = _variant_preview_cached(
                cls.pkg_dir, graph, yml, txt,
                variant or cls.default_variant or "", cls.urdf_rel)
            if preview["name"] not in variant_names(preview["config"]):
                # a new variant: refuse a name whose packages would take
                # another's before the panel offers to save it
                variant_robot_name(graph.robot_name, preview["name"],
                                   preview["config"])
        except (ValueError, VariantError) as e:
            return self._send_json({"error": str(e)}, 400)
        payload = preview["payload"]
        payload["mode"] = "cad"
        if path != "/api/collapsed_preview_urdf":
            return self._send_json(payload)
        if preview["urdf"] is None:
            return self._send_json({
                "error": "the variant has unresolved errors",
                "validation": payload["validation"],
                "collapse_plan": payload["collapse_plan"]}, 400)
        rel = _variant_preview_rel(cls.urdf_rel, preview["name"])
        with _VARIANT_PREVIEW_CACHE_LOCK:
            _VARIANT_PREVIEW_URDF[(cls.pkg_dir, rel)] = (
                preview["urdf"], set(preview["mass_only"]))
        return self._send_json({
            "ok": True, "variant": preview["name"],
            "urdf": "/pkg/" + urllib.parse.quote(rel),
            "collapse_plan": payload["collapse_plan"],
            "preview_counts": payload["preview_counts"],
            # what the views that speak about the robot on screen (mass
            # total, heat map) read, of THIS URDF, not of the built one
            "mass_only": sorted(preview["mass_only"]),
            **_urdf_view_tables(cls.pkg_dir, cls.urdf_rel, rel,
                                preview["urdf"], preview["model"])})

    def _variant_post(self, path):
        from sw2robot.exporter.variant import (
            VariantError,
            has_legacy_keys,
            unparse_variant,
            variant_names,
            variant_robot_name,
            variant_spec,
        )

        cls = type(self)
        body = self.json_body()
        if not isinstance(body, dict):
            return self._send_json({"error": "body must be a JSON object"},
                                   400)
        try:
            graph, yml, txt = self._variant_inputs()
            if not os.path.exists(yml):
                raise ValueError("joints.yaml not found -- re-extract once")
            preview = _variant_preview_cached(
                cls.pkg_dir, graph, yml, txt,
                body.get("variant") or cls.default_variant or "",
                cls.urdf_rel)
            spec = copy.deepcopy(preview["spec"])
            counts = _apply_variant_body(path, spec, preview, body)
            _tidy_spec(spec)
            cfg = preview["config"]
            changed = (unparse_variant(spec) != unparse_variant(
                preview["spec"]) or preview["name"] not in variant_names(cfg)
                or has_legacy_keys(cfg))
            new_txt = txt
            if changed:
                doc = _parse_doc(txt)
                _save_variant_yaml(doc, preview["name"], spec, graph,
                                   preview["known_links"])
                new_txt = doc.text
                # refuse an edit whose variant no longer parses before
                # writing it: written, it would break every later request
                variant_spec(_yaml_config(new_txt), preview["name"], graph,
                             preview["known_links"])
                variant_robot_name(graph.robot_name, preview["name"],
                                   _yaml_config(new_txt))
                edit_package(cls.pkg_dir, yml, new_txt,
                             f"variant {preview['name']}: "
                             f"{path.rsplit('/', 1)[-1]}", cls.urdf_rel, kind="variant")
            fresh = _variant_preview_cached(cls.pkg_dir, graph, yml, new_txt,
                                            preview["name"], cls.urdf_rel)
        except (ValueError, VariantError) as e:
            return self._send_json({"error": str(e)}, 400)
        payload = fresh["payload"]
        payload.update(counts)
        payload.update({"ok": True, "changed": changed, "rebuilt": False,
                        "mode": "cad"})
        print(f"[sw2robot.web] {path.rsplit('/', 1)[-1]}: variant "
              f"{preview['name']} (changed={changed})")
        return self._send_json(payload)

    def _um_reply(self, label, fn, *args):
        """Run a URDF-mode edit and JSON-reply, turning a refusal of the
        setter (a ValueError) into a 400 the editor surfaces.  A field of the
        wrong type never reaches the setter (:func:`edit_front._run` refuses
        it first), so any other error is the server's own and answered 500.

        The one place that keeps or drops an edit.  Once the edit succeeds
        and the robot it means differs from before (:func:`_um_meaning`), the
        pre-edit overlay becomes an undo step, kept as ``(label(), overlay)``
        like a CAD package's history (``label`` is asked only now, for a
        request the setter took), and the overlay is saved to the
        sidecar, without the entries that change nothing
        (:func:`_um_drop_no_edits`).  An edit that changes nothing puts the
        overlay back as it was and writes nothing, so the sidecar (or its
        absence) stays as it was, no undo step is added and the redo steps
        are kept.  The setters do not save; one whose reply reads the overlay
        returns a function of the state, called here on the overlay that is
        kept."""
        st = _um["state"]
        snap = _um_overlay_json(st) if st is not None else None
        meant = _um_meaning(st) if st is not None else None
        try:
            result = fn(_um["state"], *args)
        except MimicRingError as e:
            return self._send_json(
                e.reply(getattr(e, "child", e.follower), _um["state"].effective_name), 409)
        except ValueError as e:
            return self._send_json({"error": str(e)}, 400)
        notes = []
        if snap is not None:
            now = _um_meaning(st)
            if meant != now:
                _um["undo"].append((label(), snap))
                del _um["undo"][:-50]
                _um["redo"].clear()
                _um_drop_no_edits(st, now)
                notes = _um_save(st)
            else:
                st = _um_put_back(snap)
        if callable(result):
            result = result(st)
        if notes:
            # shown by the page as warnings (edit-queue.js), as a CAD
            # edit's notes are (edit_front._run)
            result = {**result, "notes": notes}
        return self._send_json(result)

    def _get_root_pose(self, path, query, cls):
        """GET /api/root_pose"""
        cls = type(self)
        if not cls.pkg_dir:
            return self._send_json({"error": "no package open"}, 400)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        txt = open(yml, encoding="utf-8").read() \
            if os.path.exists(yml) else ""
        cfg = _read_cfg(txt)
        rpy, xyz, z0 = _read_root_pose(cfg)
        xyz = [xyz[0], xyz[1], xyz[2] + z0]
        base = cfg.get("base")
        return self._send_json({"rpy": rpy, "xyz": xyz,
                                "base": str(base) if base else None})

    def _get_subassemblies(self, path, query, cls):
        """GET /api/subassemblies and the other views of the variants."""
        return self._variant_get(
            path, (query.get("variant") or [""])[0])

    def _get_history(self, path, query, cls):
        """GET /api/history"""
        cls = type(self)
        if cls.pkg_dir and not _cad_mode(cls.pkg_dir):   # URDF-mode stack
            h = _um
        else:
            h = _hist(cls.pkg_dir) if cls.pkg_dir else {"undo": [],
                                                        "redo": []}
        return self._send_json(
            {"undo": [l for l, _t in h["undo"]],
             "redo": [l for l, _t in h["redo"]]})

    def _post_set_base(self, parsed):
        """POST /api/set_base"""
        return run_edit(self, ROBOT_EDITS["set_base"])

    def _post_set_root_pose(self, parsed):
        """POST /api/set_root_pose"""
        return run_edit(self, ROBOT_EDITS["set_root_pose"])

    def _post_set_sw2urdf_mode(self, parsed):
        """POST /api/set_sw2urdf_mode"""
        # How much of the classic add-in's embedded configuration to
        # follow (joints.yaml `sw2urdf_config:`).  'sw2urdf_compat'
        # its OWN export -- authored axis signs and its mass/inertia --
        # and needs the serialized payload, so refuse it up front with
        # the reason rather than letting the rebuild fail deep inside.
        cls = type(self)
        body = self.json_body()
        mode = str(body.get("mode") or "").strip().lower()
        if mode not in SW2URDF_MODES:
            return self._send_json(
                {"error": f"unknown mode {body.get('mode')!r}; "
                          f"use one of {', '.join(SW2URDF_MODES)}"}, 400)
        if not cls.pkg_dir:
            return self._send_json({"error": "no package open"}, 400)
        status = _sw2urdf_status(cls.pkg_dir, cls.urdf_rel)
        if mode == "sw2urdf_compat" and not status["payload"]:
            return self._send_json(
                {"error": "this package carries no embedded SW2URDF "
                          "payload to migrate"
                          + (" -- the assembly is add-in configured "
                             "but the payload was not captured; "
                             "re-extract it" if status["marker"]
                             else ""),
                 "sw2urdf": status}, 400)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": "joints.yaml not found"}, 400)
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
        doc = _parse_doc(txt)
        doc.set_section("sw2urdf_config", mode, at="start")
        # the add-in's configuration roots the robot at its own root
        # link, in the frame it authored, whatever base: says: a
        # mirrored limb is reflected through a plane of that frame
        planes = []
        if _cad_mode(cls.pkg_dir):
            try:
                planes = _keep_mirror_planes(
                    os.path.join(cls.pkg_dir, "graph.json"),
                    _yaml_config(txt), doc,
                    instead="keep the SW2URDF mode")
            except _MirrorPlaneMoved as e:
                return self._send_json(
                    {"error": f"{e}; joints.yaml not changed"}, 409)
            except ValueError:
                # the edit does not build: the rebuild below
                # refuses it with the reason, as without a mirror
                planes = []
        txt = doc.text
        err = edit_package(
            cls.pkg_dir, yml, txt, f"sw2urdf_config: {mode}",
            cls.urdf_rel, kind="sw2urdf").error
        if err is not None:
            return self._send_json(
                {"error": f"rebuild failed, joints.yaml not "
                          f"changed: {err}"}, 500)
        print(f"[sw2robot.web] set_sw2urdf_mode: {mode}")
        if planes:
            print("[sw2robot.web] set_sw2urdf_mode: mirror planes "
                  "renamed for the new root frame: "
                  + ", ".join(planes))
        return self._send_json(
            {"sw2urdf": _sw2urdf_status(cls.pkg_dir, cls.urdf_rel),
             "mirror_planes_renamed": planes})

    def _post_rename(self, parsed):
        """POST /api/rename"""
        return run_edit(self, ROBOT_EDITS["rename"])

    def _post_add_port(self, parsed):
        """POST /api/add_port"""
        return run_edit(self, ROBOT_EDITS["add_port"])

    def _post_remove_port(self, parsed):
        """POST /api/remove_port"""
        return run_edit(self, ROBOT_EDITS["remove_port"])

    def _post_reset_names(self, parsed):
        """POST /api/reset_names"""
        return run_edit(self, ROBOT_EDITS["reset_names"])

    def _post_undo(self, parsed):
        """POST /api/undo, /api/redo"""
        cls = type(self)
        if not cls.pkg_dir:
            return self._send_json({"error": "no package open"}, 400)
        src = "undo" if parsed.path.endswith("undo") else "redo"
        dst = "redo" if src == "undo" else "undo"
        if not _cad_mode(cls.pkg_dir):       # URDF-input mode: overlay stack
            if not _um[src]:
                return self._send_json({"error": f"nothing to {src}"}, 400)
            label, snap = _um[src].pop()
            _um[dst].append((label, _um_overlay_json(_um["state"])))
            notes = _um_restore(snap)
            _invalidate_preview_parts()
            print(f"[sw2robot.web] {src}: {label}")
            return self._send_json(
                {"done": src, "label": label, "undo": len(_um["undo"]),
                 "redo": len(_um["redo"]),
                 **({"notes": notes} if notes else {})})
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        try:
            label, err, note = step_history(cls.pkg_dir, yml, src)
        except HistoryConflict as e:
            # file and history are as they were: the user decides
            return self._send_json({"error": str(e)}, 409)
        if label is None:
            return self._send_json({"error": f"nothing to {src}"},
                                   400)
        if err is not None:
            # the step did not take: file and history as they were
            return self._send_json(
                {"error": f"rebuild failed, {src} not done: {err}"},
                500)
        h = _hist(cls.pkg_dir)
        _invalidate_preview_parts()
        print(f"[sw2robot.web] {src}: {label}"
              + (f" ({note})" if note else ""))
        return self._send_json(
            {"done": src, "label": label,
             "undo": len(h["undo"]), "redo": len(h["redo"]),
             **({"note": note} if note else {})})


# --- the edits (see edit_front.py) -------------------------------------------

def _set_base(ctx, body):
    """Re-root the robot at ``body["link"]`` (a CAD package and a plain URDF
    one with a joints.yaml)."""
    new_root = body.get("link")
    txt = ctx.txt
    # a renamed link comes back as its display name -> component
    inv = ctx.names.link_row_refs
    new_root = inv.get(new_root, new_root)
    if _cad_mode(ctx.pkg_dir):
        try:
            parts = _model_parts(ctx.pkg_dir, txt)
            limb = _mirrored_limb_holding(ctx.pkg_dir, txt, new_root)
        except ValueError as e:
            raise refuse(str(e)) from e
        if new_root not in parts:
            # a link the build makes without a part of its own
            # (a mirrored copy, a port, a frame): `base:` names a
            # part, and the build would keep the old root
            raise refuse(f"'{body.get('link')}' is not a part of the "
                         f"assembly (a generated link, a port or a "
                         f"frame), so it cannot be the root")
        if limb is not None:
            raise refuse(f"'{body.get('link')}' is in the limb "
                         f"mirror_limbs copies from '{limb}': as the "
                         f"root, that limb would hold the rest of the "
                         f"robot and the copy with it.  Turn that "
                         f"mirrored limb off first", 409)
    # a directed joints list must stay a tree rooted at `base:`
    # or _config_parent_map drops edges.  FIRST compute the
    # path new_root -> old_root from the original text, THEN
    # flip those entries (flipping while walking ping-pongs on
    # the entry just flipped)
    doc = ctx.doc
    up = {str(r.child): str(r.parent) for r in doc.rows()
          if r.parent is not None and r.child is not None}
    path, cur, seen = [], new_root, set()
    while cur in up and cur not in seen:
        seen.add(cur)
        path.append((up[cur], cur))      # original (parent,child)
        cur = up[cur]
    # each row keeps its joint id (pinned with `name:`) and
    # the relative motion its range allows
    graph_path = (os.path.join(ctx.pkg_dir, "graph.json")
                  if _cad_mode(ctx.pkg_dir) else None)
    try:
        flips, ranges_reversed = _reroot_rows(graph_path, doc, path)
    except ValueError as e:
        raise refuse(str(e)) from e
    if flips != len(path):
        raise refuse(f"re-root inconsistent: {flips}/{len(path)} edges "
                     f"flipped", 500)
    # a commented-out `# base:` line becomes the entry
    doc.set_section("base", new_root, at="start", uncomment=True)
    # root_rpy/root_xyz were authored relative to the OLD base;
    # carrying them onto a new base puts the origin in a
    # nonsense place -- re-rooting starts from the new
    # component's own frame (undo restores the whole yaml)
    for key in ("root_rpy", "root_xyz", "root_z_offset"):
        doc.remove_section(key)
    planes = []
    if graph_path:
        try:
            planes = _keep_mirror_planes(graph_path, _yaml_config(txt), doc)
        except ValueError as e:
            raise refuse(f"{e}; joints.yaml not changed", 409) from e
        # the build may root elsewhere whatever `base:` says (the
        # SW2URDF add-in's configuration keeps its own root):
        # writing the flipped rows would then mirror their ranges
        try:
            roots = _model_root(ctx.pkg_dir, doc.text)
        except ValueError as e:
            raise refuse(f"re-root: {e}; joints.yaml not changed") from e
        if new_root not in roots:
            raise refuse(f"the build keeps the root at "
                         f"'{', '.join(sorted(roots))}' whatever "
                         f"`base:` says (a SW2URDF add-in "
                         f"configuration fixes it), so "
                         f"'{body.get('link')}' cannot be the "
                         f"root; joints.yaml not changed", 409)

    def reply(res):
        dropped, frame_moved = res.followed.dropped, res.followed.moved
        _invalidate_preview_parts()
        print(f"[sw2robot.web] set_base: {new_root} "
              f"({flips} edges re-rooted)")
        if ranges_reversed:
            print("[sw2robot.web] set_base: range and mimic turned "
                  "around to keep the motion of: "
                  + ", ".join(ranges_reversed))
        if dropped:
            print("[sw2robot.web] set_base: dropped the parent/joint "
                  "settings of variant root links: " + ", ".join(dropped))
        if frame_moved:
            print("[sw2robot.web] set_base: re-expressed in the new "
                  "link frames: " + ", ".join(frame_moved))
        if planes:
            print("[sw2robot.web] set_base: mirror planes renamed "
                  "for the new base link: " + ", ".join(planes))
        return {"base": new_root, "flipped": flips,
                "ranges_reversed": ranges_reversed,
                "variant_root_settings_dropped": dropped,
                "frame_settings_moved": frame_moved,
                "mirror_planes_renamed": planes}
    # the poses in the moved link frames and the settings of the
    # variants' new root follow in edit_package (follow_edit)
    return Save(f"re-root to {new_root}", "root", [want_root(
        new_root, Robot.served(ctx.pkg_dir, ctx.urdf_rel), new_root)],
        reply)


def _set_root_pose(ctx, body):
    """Click-to-align: origin at ``xyz``, +Z along ``zdir`` (both in the
    CURRENT root frame), composed with the existing
    root_rpy/root_xyz/root_z_offset."""
    import numpy as np
    from skrobot.coordinates.math import rpy2homogeneous

    from sw2robot.exporter.geometry import matrix_to_xyz_rpy
    from sw2robot.exporter.jointsdoc import Flow, format_number
    txt = ctx.txt
    doc = ctx.doc
    rpy0, xyz0, z0 = _read_root_pose(doc.data or {})
    M_old = rpy2homogeneous(*rpy0)
    M_old[:3, 3] = (M_old[:3, :3]
                    @ (np.asarray(xyz0, float)
                       + np.asarray([0, 0, z0], float)))
    M_cur = M_old.copy()        # the pose the root has now
    p = np.asarray(body.get("xyz") or [0, 0, 0], float)
    zdir = body.get("zdir")
    D = np.eye(4)
    if body.get("absolute"):
        # numeric fields: replace instead of composing.  yaml
        # semantics: rotate first, then translate in the
        # rotated frame (matches _finalize_tree)
        M_old = np.eye(4)
        D = rpy2homogeneous(*(body["absolute"].get("rpy") or [0, 0, 0]))
        D[:3, 3] = D[:3, :3] @ np.asarray(
            body["absolute"].get("xyz") or [0, 0, 0], float)
        p = D[:3, 3].copy()     # the late D[:3,3]=p must not
        zdir = None             # clobber the absolute shift
    elif body.get("rpy") is not None:
        # +-90 deg style rotation delta about the CURRENT axes
        D = rpy2homogeneous(*body["rpy"])
    if zdir is not None:
        # MINIMAL rotation taking +Z onto zdir (Rodrigues), so
        # an already-aligned normal changes nothing -- a basis
        # built from an arbitrary 'up' would add a surprise yaw
        # (shared with /api/add_port via _rot_z_to)
        D[:3, :3] = _rot_z_to(zdir)
    D[:3, 3] = p
    M_new = M_old @ D
    R_new = M_new[:3, :3]
    xyz_new = R_new.T @ M_new[:3, 3]
    _, rpy_new = matrix_to_xyz_rpy(M_new)
    for key, val in (("root_rpy", rpy_new), ("root_xyz", xyz_new)):
        doc.set_section(
            key, Flow([format_number(x, ".6g") for x in val]), at="start")
    doc.remove_section("root_z_offset")
    # a mirrored limb is reflected through a plane of the root
    # frame: turning or shifting that frame would move the copy
    # against the side it mirrors, though a root frame change
    # moves no link against another (the viewer only re-seats
    # the robot) -- name the same plane in the new frame
    planes = []
    if _cad_mode(ctx.pkg_dir):
        try:
            planes = _keep_mirror_planes(
                os.path.join(ctx.pkg_dir, "graph.json"),
                _yaml_config(txt), doc,
                instead="keep the root frame",
                atol=_ROOT_POSE_PLANE_ATOL)
        except ValueError as e:
            raise refuse(f"{e}; joints.yaml not changed", 409) from e
    # asking for the pose the root already has moves nothing
    moved = not np.allclose(M_new, M_cur, atol=1e-6)

    def reply(_res):
        _invalidate_preview_parts()
        print(f"[sw2robot.web] set_root_pose: xyz={p.tolist()} "
              f"zdir={zdir}")
        if planes:
            print("[sw2robot.web] set_root_pose: mirror planes "
                  "renamed for the new root frame: " + ", ".join(planes))
        return {"rpy": list(rpy_new), "xyz": list(xyz_new),
                "mirror_planes_renamed": planes}
    return Save("root frame change", "root_pose",
                [want_root_frame("root", moved)], reply)


#: The undo label of resetting every name, on both kinds of package.
_RESET_NAMES_LABEL = "reset all names"


def _rename_label(kind, old, new):
    """The undo label of a rename (an empty ``new`` resets the name), on
    both kinds of package."""
    if not new:
        return f"reset {kind} name {old}"
    return f"rename {kind} {old}->{new}"


def _rename_before(ctx, body):
    try:
        rename_request(body)
    except ValueError as e:
        raise refuse(str(e)) from e


def _rename(ctx, body):
    """Rename a link or joint to a user-chosen name, stored as a
    component->display overlay in joints.yaml (link_names / joint_names;
    the root uses root_link_name), applied at build."""
    kind = body.get("kind")
    tag = "link" if kind == "link" else "joint"
    cur = _urdf_names(ctx.pkg_dir, ctx.urdf_rel, tag)
    try:
        d = decide_rename(body, {n: n for n in cur}, "cad")
    except ValueError as e:
        raise refuse(str(e)) from e
    old, new, reset = d.values["old"], d.values["new"], d.values["reset"]
    if d.values["unchanged"]:
        raise Answer(rename_reply(d))
    txt = ctx.txt
    doc = ctx.doc
    if kind == "joint":
        # a mimic an older editor stored by the master's URDF name
        # would keep that name through the rename / reset; give it
        # the joint key, which neither changes
        _repoint_mimic_masters(doc, package_names(txt).stale_joint_displays())
    served = Robot.served(ctx.pkg_dir, ctx.urdf_rel)
    served.text = txt
    if kind == "link" and old == served.root and old != served.base:
        # a world_link: root: `root_link_name:` names the base below
        # it, and the root's own name is world_link:'s to give
        raise refuse(f"'{old}' is the root link `world_link:` puts "
                     f"above the robot; its name comes from "
                     f"`world_link:` in joints.yaml, not from a "
                     f"rename; joints.yaml not changed", 409)
    is_root = kind == "link" and old == served.base
    mapkey = "link_names" if kind == "link" else "joint_names"
    key = rename_inverse(_read_cfg(txt), mapkey).get(old, old)
    port = _port_named(doc, kind, old)
    if port is not None:
        # a port's link and joint are named by its `ports:`
        # entry, which `link_names:` / `joint_names:` do not reach
        commit_label = (f"{'reset' if reset else 'rename'} "
                        f"{kind} name {old}")
        _rename_port(doc, port, kind, None if reset else new)
    elif reset:
        commit_label = _rename_label(kind, old, new)
        if is_root:
            # the template's commented line stays
            doc.remove_section("root_link_name")
        else:
            doc.remove_map_entry(mapkey, key)
    else:
        commit_label = _rename_label(kind, old, new)
        if is_root:
            # the root's display name; the template's commented
            # `# root_link_name:` line becomes the entry
            doc.set_section("root_link_name", new, at="start",
                            uncomment=True)
        else:
            doc.set_map_entry(mapkey, key, new, at="start")

    # the rebuilt URDF must carry the new name: a rename the build
    # does not apply is not kept
    names_of = (lambda r: r.links) if tag == "link" \
        else (lambda r: r.by_name)

    def reset_done(_b, after):
        # back to the name the build gives it: gone, or the default
        # is the name it had (the saved file renames it no more)
        if old not in names_of(after):
            return True
        cfg = after.cfg
        if port is not None:
            field = "name" if kind == "link" else "joint_name"
            return not any(isinstance(p, dict) and p.get(field) == old
                           for p in cfg.get("ports") or ())
        if is_root:
            return not root_link_name(cfg)
        return key not in name_map(cfg, mapkey)
    wants = [Want(
        old, lambda b, a: set(), reset_done,
        f"the build still names a {kind} '{old}'")] if reset else [Want(
        new, lambda b, a: set(),
        lambda b, after: ((after.link_of(key) == new
                           or (is_root and after.base == new)
                           # a port's link has no part to resolve
                           or (port is not None and new in after.links))
                          if tag == "link"
                          else new in after.by_name and old in b.by_name
                          and after.by_name[new].find("child").get(
                              "link") == after.link_of(
                                  b.by_name[old].find("child").get(
                                      "link"))),
        f"the build did not name a {kind} '{new}'")]

    def reply(_res):
        if kind == "link":
            _invalidate_preview_parts()
        print(f"[sw2robot.web] "
              f"{'reset' if reset else 'rename'} {kind}: {old}"
              f"{'' if reset else ' -> ' + new}")
        return rename_reply(d)
    return Save(commit_label, "rename", wants, reply)


def _add_port(ctx, body):
    """Click-to-add a coordinate-only link (robot-compiler dummy_link
    port): origin at ``xyz``, +Z along ``zdir``, both in the clicked LINK's
    frame.  Appended to ``ports:`` and auto-named by build (dummy_link,
    dummy_link2 ...).  Mirrors set_root_pose but targets a link instead of
    the root."""
    link = body.get("link")
    doc = ctx.doc
    # the rest of joints.yaml is keyed by the COMPONENT link name;
    # reverse-map the on-screen (display) name so resolve_ports'
    # LinkIndex finds the tip link
    comp = ctx.names.link_keys.get(link, link)
    # the build resolves a port's parent among the model's links
    # before it adds the ports, so a port on another port would
    # be skipped (its link is the entry's `name`, by default
    # dummy_link, dummy_link2 ...)
    port_links = {name for name, _joint in port_names(doc.data)}
    if link in port_links or comp in port_links:
        raise refuse(f"'{link}' is a port, not a link of the assembly; "
                     f"add the port on the link it hangs from")

    # each a list of 3 finite numbers already (link_edits.LINK_REQUESTS)
    def _vec3(v, default):
        return [float(x) for x in (default if v is None else v)]

    xyz = _vec3(body.get("xyz"), [0, 0, 0])
    # full orientation: prefer an explicit rpy (the gizmo sends one),
    # else derive it from the +Z direction (the click-on-face flow)
    if body.get("rpy") is not None:
        rpy = _vec3(body.get("rpy"), None)
    else:
        rpy = _zdir_to_rpy(_vec3(body.get("zdir"), [0, 0, 1]))
    # optional user-chosen names for the dummy_link + its fixed joint
    pname = (body.get("name") or "").strip()
    jname = (body.get("joint_name") or "").strip()
    for label, nm in (("name", pname), ("joint_name", jname)):
        if nm and not name_is_valid(nm):
            raise refuse(invalid_name_message(nm, label))
    from sw2robot.exporter.jointsdoc import Flow, format_number

    def fmt(v):
        return Flow([format_number(x, ".6g") for x in v])

    item = {"parent": comp, "xyz": fmt(xyz), "rpy": fmt(rpy)}
    if pname:
        item["name"] = pname
    if jname:
        item["joint_name"] = jname
    doc.append_list_item("ports", item)

    def port_added(b, a):
        # one port more, hanging from the link asked, named as asked --
        # or as the build numbers that name when another link has it
        # (the new port is the last link it names)
        new = a.ports() - b.ports()
        parent = a.link_of(comp)
        return len(a.ports()) == len(b.ports()) + 1 and any(
            a.by_child[n].find("parent").get("link") == parent
            and (not pname or n == unique_name(
                safe_name(pname), set(a.links) - {n}))
            for n in new)

    def reply(_res):
        print(f"[sw2robot.web] add_port: parent={comp} "
              f"name={pname or '(auto)'} xyz={xyz} rpy={rpy}")
        return {"ok": True, "parent": comp, "name": pname,
                "xyz": xyz, "rpy": rpy}
    return Save(f"add port on {comp[:30]}", "port", [want_ports(
        pname or comp, port_added,
        f"the rebuilt robot has no new port on '{comp}'")], reply)


def _shown_port_names(ctx, written):
    """``[(link, joint)]`` of each ``ports:`` entry as the build emits them
    (:func:`~sw2robot.exporter.names.port_entry_names`); an entry the
    build skips, or a package without the CAD graph, as ``written``
    (:func:`~sw2robot.exporter.sectioncfg.port_names`) gives it."""
    if not _cad_mode(ctx.pkg_dir):
        return list(written)
    try:
        model = _built_model(ctx.pkg_dir, ctx.txt)
    except ValueError as e:
        raise refuse(str(e)) from e
    cfg = ctx.doc.data
    built = port_entry_names(model, names_section(cfg, "link_names"),
                             names_section(cfg, "joint_names"))
    return [built.get(i, names) for i, names in enumerate(written)]


def _remove_port(ctx, body):
    """Drop a previously-added dummy_link port by its emitted name.

    The ports after it without a ``name:`` would be numbered one place
    lower (:func:`~sw2robot.exporter.sectioncfg.port_name`), so they get
    the name they have written in first: every other port keeps its link
    and joint.  An entry naming the port (a sensor, ``link_names:``, a port
    on it ...) would follow it to nothing: the removal is refused and the
    entries named."""
    pname = body.get("name")
    doc = ctx.doc
    written = port_names(doc.data)
    shown = _shown_port_names(ctx, written)
    idx = next((i for i, (link, _joint) in enumerate(shown)
                if link == pname), None)
    if idx is None:
        raise refuse(f"no port '{pname}'")
    users = settings_naming(doc.data, {pname, written[idx][0]},
                            {shown[idx][1], written[idx][1]})
    if users:
        raise refuse(f"port '{pname}' is used by "
                     + ", ".join(f"{sec}: {key}" if isinstance(key, str)
                                 else f"{sec}[{key}]"
                                 for sec, key in users)
                     + "; remove or change those entries first")
    ports = (doc.data or {}).get("ports") or []
    for i in range(idx + 1, len(ports)):
        entry = ports[i]
        if not isinstance(entry, dict):
            continue
        link, joint = shown[i]
        if not entry.get("name") or str(entry["name"]) != link:
            doc.set_value(("ports", i, "name"), link)
        if not entry.get("joint_name") and port_joint_name(link) != joint:
            doc.set_value(("ports", i, "joint_name"), joint)
    doc.remove_list_item("ports", idx)

    def reply(_res):
        print(f"[sw2robot.web] remove_port: {pname}")
        return {"ok": True, "name": pname}
    return Save(f"remove port {pname}", "port", [want_ports(
        pname, lambda b, a: pname in b.ports()
        and a.ports() == b.ports() - {pname} and _ports_on(
                a, _port_parent(b, pname)) == _ports_on(
                b, _port_parent(b, pname)) - 1,
        f"the rebuilt robot still has port '{pname}'")], reply)


def _reset_names(ctx, body):
    """Drop ALL rename overlays: every link/joint back to its default."""
    txt = ctx.txt
    # only the rename overlays -- root_link_name is also a module
    # config (the base_link input port), so a renamed root is reset
    # individually, not wiped here
    doc = ctx.doc
    shown = _read_cfg(txt)
    d = decide_reset_names({
        tag: (shown.get(f"{tag}_names") or {})
        if doc.has((f"{tag}_names",)) else None
        for tag in ("link", "joint")})
    if d.missed:
        raise Answer(reset_names_reply(d))
    _repoint_mimic_masters(doc, package_names(txt).stale_joint_displays())
    doc.remove_section("link_names")
    doc.remove_section("joint_names")
    # no name link_names: / joint_names: gave is left (a default name
    # that happens to be one of them aside)
    gone = d.values["gone"]

    def reply(_res):
        _invalidate_preview_parts()
        print("[sw2robot.web] reset all names to default")
        return reset_names_reply(d)
    return Save(_RESET_NAMES_LABEL, "rename", [Want(
        "names", lambda b, a: set(),
        lambda _b, a: not (gone["link"] & set(a.links)
                           or gone["joint"] & set(a.by_name)),
        "the build still gives a link or joint a name of "
        "link_names: / joint_names:")], reply)


def _link(body):
    return body.get("link")


#: The robot edits: the CAD function and the plain-URDF one of each.
ROBOT_EDITS = with_requests({
    "set_base": Edit(
        cad=_set_base, urdf=SAME_AS_CAD,
        needs=_link, needs_message="no package/link"),
    "set_root_pose": Edit(cad=_set_root_pose, urdf=SAME_AS_CAD),
    "rename": Edit(
        cad=_rename, before=_rename_before,
        urdf=(_um_rename, lambda b: (b,)),
        label=lambda b: _rename_label(*rename_request(b)),
        missing="joints.yaml not found -- re-extract once"),
    "add_port": Edit(
        cad=_add_port, urdf=SAME_AS_CAD,
        needs=_link, needs_message="no package/link"),
    "remove_port": Edit(
        cad=_remove_port, urdf=SAME_AS_CAD,
        needs=lambda b: b.get("name"), needs_message="no package/name"),
    "reset_names": Edit(
        cad=_reset_names, urdf=(_um_reset_names, lambda _b: ()),
        label=lambda _b: _RESET_NAMES_LABEL,
        reads_body=False),
}, LINK_REQUESTS)
