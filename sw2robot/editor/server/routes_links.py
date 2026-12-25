"""Requests about links: mass, material, colour, exclusion and mirrored limbs."""
import contextlib
import json
import os
import re

from sw2robot.exporter.jointcfg import (
    ConfigError,
)
from sw2robot.exporter.link_table import link_parts
from sw2robot.exporter.names import (
    config_link_index,
    config_link_keys,
    config_link_numbers,
    joint_ids_by_child,
    package_names,
)

from .commit import (
    Want,
    _close,
    _rebuild,
    bare,
    edit_package,
    inertial_is,
    link_el,
    package_instance_names,
    want_link,
    want_links,
    want_mirror,
    want_setting,
)
from .jobs import (
    _invalidate_preview_parts,
)
from .joint_rows import (
    _built_model,
    _mimic_ring_links,
    _part_names,
    frames_riding_on,
)
from .mirror import (
    _keep_mirror_planes,
    _MirrorPlaneMoved,
)
from .package import (
    _cad_mode,
    _config_inertial_entries,
    _default_mass_links,
    _default_mass_names,
    _joint_drives_from_urdf,
    _joint_notes,
    _joint_notes_from_urdf,
    _joint_reviewed_ids,
    _link_mirror_sources,
    _link_nodes,
    _link_table,
    _load_graph,
    _read_mirror_limbs,
    _refuse_shapeless_with_collision,
    _urdf_child_joint_types,
    _urdf_link_inertials,
    _urdf_link_masses,
    _urdf_link_mesh_bytes,
    _urdf_link_names,
    _viewer_colors,
)
from .urdf_mode import (
    _um,
    _um_components,
    _um_set_color,
    _um_set_inertial,
)
from .yamldoc import (
    _parse_doc,
    _read_cfg,
    _set_number_override,
    _yaml_config,
)


class LinkRoutes:
    """Requests about links: mass, material, colour, exclusion and mirrored limbs.

    Mixed into sw2robot.editor.webserver._Handler, which has the request and the answers."""

    def _get_mirror_attach_suggest(self, path, query, cls):
        """GET /api/mirror_attach_suggest"""
        # Where the mirrored limb's mount ALREADY is, so the panel can
        # offer it rather than making the user find the far side's
        # counterpart by eye.  Read-only and cheap (no rebuild): it
        # reads the URDF the editor is already serving.
        cls = type(self)
        link = (query.get("link") or [""])[0]
        plane = (query.get("plane") or ["xz"])[0]
        if not cls.pkg_dir or not link:
            return self._send_json({"error": "no package/link"}, 400)
        urdf = os.path.join(cls.pkg_dir,
                            *str(cls.urdf_rel).split("/"))
        if not os.path.exists(urdf):
            return self._send_json({"attach_to": None})
        import xml.etree.ElementTree as _ET

        from sw2robot.exporter.geometry import urdf_link_world_poses
        from sw2robot.exporter.limb_mirror import suggest_attach
        root_el = _ET.parse(urdf).getroot()
        parent_of = {}
        for j in root_el.findall("joint"):
            c, pa = j.find("child"), j.find("parent")
            if c is not None and pa is not None \
                    and c.get("link") not in parent_of:
                parent_of[c.get("link")] = pa.get("link")
        poses = urdf_link_world_poses(root_el)
        return self._send_json({
            "attach_to": suggest_attach(poses, parent_of, link, plane)})

    def _get_components(self, path, query, cls):
        """GET /api/components"""
        cls = type(self)
        if not cls.pkg_dir:
            return self._send_json({"error": "no package open"}, 400)
        if not _cad_mode(cls.pkg_dir):       # URDF-input mode
            return self._send_json(_um_components(
                _um["state"], cls.pkg_dir, cls.urdf_rel))
        # a broken graph.json answers the error that names it (the
        # dispatcher's), not an empty panel
        gs = _load_graph(cls.pkg_dir)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        # read joints.yaml once and reuse for every block below
        yml_txt = (open(yml, encoding="utf-8").read()
                   if os.path.exists(yml) else "")
        ycfg = _read_cfg(yml_txt)

        def _names(key):
            v = ycfg.get(key)
            return [str(x) for x in v] if isinstance(v, list) else []

        # each per-link key resolved to the link the build applies
        # it to
        link_index = config_link_index(
            cls.pkg_dir, cls.urdf_rel, gs.components)
        overrides = config_link_numbers(link_index, ycfg, "densities")
        mass_overrides = config_link_numbers(
            link_index, ycfg, "masses")
        inertial_entries = _config_inertial_entries(link_index, ycfg)
        reviewed = config_link_keys(
            link_index, ycfg, ("mass_reviewed",))
        frame_only = config_link_keys(
            link_index, ycfg, ("frame_only",))
        # the per-joint entries are keyed by joint id (the row's
        # `name:`, else parent__child), which a rename or a re-root
        # does not change; each link shows its parent joint's
        jid_of = joint_ids_by_child(cls.pkg_dir, cls.urdf_rel, yml_txt)
        jreviewed = set(_joint_reviewed_ids(yml_txt))
        # joints whose joints.yaml mimic is on a ring: the build dropped it,
        # so the URDF has no <mimic> and only these let the page unlink it
        mimic_rings = _mimic_ring_links(yml_txt, jid_of)
        # why each joint came out as it did + whether it is one of the
        # guesses the user should check (see _JOINT_ATTENTION).  Prefer
        # the URDF copy: the yaml one freezes once a package has a
        # config, and the editor always rebuilds with one.
        jindex = package_names(yml_txt).joint_index
        jnotes = {}
        for child, rec in _joint_notes(yml_txt).items():
            jid = jindex.resolve(child, by_child=True)[0]
            if jid:
                jnotes[jid] = rec
        for child, rec in _joint_notes_from_urdf(
                cls.pkg_dir, cls.urdf_rel).items():
            if child in jid_of:
                jnotes[jid_of[child]] = rec
        jdrives = _joint_drives_from_urdf(cls.pkg_dir, cls.urdf_rel)
        # `colors:` is keyed by component key (or another name of
        # the link); the viewer applies it by URDF link name
        colors = _viewer_colors(cls.pkg_dir, cls.urdf_rel)
        # the actual per-link mass in the built URDF (after density /
        # target-mass resolution) + which links still need review
        urdf_masses = _urdf_link_masses(cls.pkg_dir, cls.urdf_rel)
        urdf_inertials = _urdf_link_inertials(cls.pkg_dir,
                                              cls.urdf_rel)
        mesh_bytes, mesh_missing = _urdf_link_mesh_bytes(
            cls.pkg_dir, cls.urdf_rel)
        joint_types = _urdf_child_joint_types(cls.pkg_dir, cls.urdf_rel)
        default_links = _default_mass_links(cls.pkg_dir, cls.urdf_rel)
        # Key by the FINAL display link name (what the viewer/URDF uses),
        # and cover EVERY built link -- composed sub-assembly children and
        # renamed links included -- so the mass editor lists them all, not
        # just top-level graph components.  Resolve each display name back
        # through the rename map to its graph component for material etc.
        inv = package_names(yml_txt, cls.pkg_dir).link_keys
        mirror_sources = _link_mirror_sources(cls.pkg_dir, cls.urdf_rel)
        # the component each built link holds -- a part of an expanded
        # sub-assembly, an SW2URDF add-in link's component -- as the
        # build recorded it (its link table)
        nodes = _link_nodes(cls.pkg_dir, cls.urdf_rel, gs)
        # every built link, not just the ones carrying an <inertial>:
        # a frame-only link has none and would otherwise drop out of the
        # metadata that drives its own checkbox
        names = _urdf_link_names(cls.pkg_dir, cls.urdf_rel) \
            or list(urdf_masses) or [c.link_name for c in gs.components]
        links = {}
        for dl in names:
            key = inv.get(dl, dl)
            # the key the config, the build and the save name this link
            # by -- the link table's, for a part, a link of several parts,
            # a part of an expanded sub-assembly and a generated copy alike.
            # Every per-link setting of the row is looked up by it; only
            # what the CAD part itself says (material, SolidWorks mass, path)
            # needs a component behind the link
            ck, held = nodes.get(dl, (key, []))
            node = held[0] if held else None
            c = node.record if node is not None else None
            cur = urdf_masses.get(dl)
            if cur is None and c is not None:
                cur = c.sw_mass
            jid = jid_of.get(dl)
            links[dl] = {
                "material": c.material if c else None,
                "density": c.density if c else None,
                "name": node.path if c else None,
                "override": overrides.get(ck),
                "color": colors.get(dl),
                "sw_mass": c.sw_mass if c else None,
                "current_mass": cur,
                "mass": mass_overrides.get(ck),
                # the `inertial:` entry (measured values) and the
                # centre of mass and tensor the URDF carries now
                "inertial": inertial_entries.get(ck),
                "urdf_inertial": urdf_inertials.get(dl),
                "mass_overridden_in_sw": bool(
                    getattr(c, "sw_mass_overridden", False)) if c else False,
                # set when this link is a SolidWorks mirror copy whose
                # weight was taken from the part it was mirrored from
                "mass_inherited_from": (
                    getattr(c, "mass_inherited_from", None) if c else None),
                # set when this LINK itself was generated by
                # `mirror_limbs:` -- there is no CAD part behind it, so
                # the material/name columns are empty by nature
                "mirrored_from": mirror_sources.get(dl),
                "default_mass": (ck in default_links) if c else False,
                "reviewed": ck in reviewed,
                "parent_joint": joint_types.get(dl),
                # the per-link "export this part's shape/weight" switch
                # (off = a bare coordinate frame in the URDF)
                "frame_only": ck in frame_only,
                # keyed by the parent joint's id, so a renamed link
                # or a re-rooted joint keeps its note and its
                # acknowledgement
                "joint_note": (jnotes.get(jid) or {}).get("note"),
                "joint_attention": (
                    None if jid in jreviewed
                    else (jnotes.get(jid) or {}).get("attention")),
                "joint_reviewed": jid is not None
                and jid in jreviewed,
                # how likely a motor turns its parent joint (motor /
                # authored / shaft / hardware / free / unknown)
                "joint_drive": (jdrives.get(dl) or {}).get("drive"),
                "joint_drive_why": (jdrives.get(dl) or {}).get("why"),
                # where the link's part sits in the CAD assembly: its
                # instance path cut into Name2 segments, the top assembly's
                # component first; None for a link with no part behind it.
                # The tree groups its rows by it; the build does not read it
                "cad_path": node.path.split("/") if c else None}
        excluded = _names("exclude")
        # raw colour overrides keyed by URDF/viewer link name (composed
        # sub-links like 'linkB_1__part_1' are NOT in `links`, which is
        # built per top-level component, so the viewer keys colours off
        # this map directly instead of compMeta)
        # mass-only links (final URDF link names, so they match the
        # viewer's link names directly) from the build sidecar
        from sw2robot.exporter.report import read_report
        from sw2robot.exporter.ros_export import _read_mass_only
        return self._send_json({"links": links,
                                "excluded": excluded,
                                "colors": colors,
                                "default_mass_links": _default_mass_names(
                                    cls.pkg_dir, cls.urdf_rel,
                                    default_links),
                                # actual mass of EVERY built URDF link
                                # (incl. composed/merged sub-links that
                                # aren't top-level graph components) so
                                # the mass editor can list them all
                                "urdf_masses": urdf_masses,
                                # visual mesh file size per link, for
                                # the heat view's "file size" metric
                                "urdf_mesh_bytes": mesh_bytes,
                                "urdf_mesh_missing": mesh_missing,
                                "mimic_rings": mimic_rings,
                                "mass_only": sorted(
                                    _read_mass_only(cls.pkg_dir)),
                                # the `mirror_limbs:` entries, so a link
                                # panel can show "this limb is mirrored"
                                # and offer to undo it
                                "mirror_limbs": _read_mirror_limbs(
                                    cls.pkg_dir, cls.urdf_rel),
                                # what the last build inferred or
                                # corrected on its own
                                "build_report": read_report(
                                    cls.pkg_dir, cls.urdf_rel)})

    def _post_set_exclude(self, parsed):
        """POST /api/set_exclude"""
        # exclude COMPONENT(s) from the built URDF entirely (yaml
        # `exclude:` list), or restore.  {name} or {names: [...]} (a
        # whole subtree, deleted in one rebuild); {clear: true} restores.
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        names = body.get("names")
        if names is None and body.get("name") is not None:
            names = [body.get("name")]
        names = [x for x in (names or []) if x]
        if not cls.pkg_dir or (not names and not body.get("clear")):
            return self._send_json({"error": "no package/name"}, 400)
        pkg = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, pkg + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": "joints.yaml not found"}, 400)
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
        linv = package_names(txt, cls.pkg_dir).link_keys    # renamed link -> component
        names = [linv.get(x, x) for x in names]
        if body.get("on", True) and not body.get("clear"):
            # a link of several parts (an SW2URDF add-in link) goes whole:
            # every part its table lists with the one named
            names = link_parts(_link_table(cls.pkg_dir, cls.urdf_rel),
                               names, package_instance_names(cls.pkg_dir))
        if (_cad_mode(cls.pkg_dir) and body.get("on", True)
                and not body.get("clear")):
            from sw2robot.exporter.state import GraphState

            try:
                model = _built_model(cls.pkg_dir, txt)
            except ValueError as e:
                return self._send_json({"error": str(e)}, 400)
            known = _part_names(model)
            # a frame goes with its part when that part is excluded
            # too: `exclude:` names only the part, and the frame's
            # entry stays so that restoring the part brings it back
            riding = frames_riding_on(model, names)
            names = [x for x in names if x not in riding]
            gs = GraphState.load(
                os.path.join(cls.pkg_dir, "graph.json"))
            known |= {c.name for c in gs.components}
            known |= {c.link_name for c in gs.components}
            unknown = [x for x in names if x not in known]
            if unknown:
                # a link the build makes without a part (a mirrored
                # copy, a port, a frame): `exclude:` names parts, so
                # the link would stay
                return self._send_json(
                    {"error": f"not a part of the assembly (a "
                              f"generated link, a port or a "
                              f"frame), so it cannot be excluded: "
                              f"{', '.join(unknown)}"}, 400)
        commit_label = (
            "restore excluded" if body.get("clear")
            else (f"exclude {names[0][:30]}"
                  + (f" +{len(names) - 1}" if len(names) > 1
                     else "")))
        was_excluded = [str(x) for x in
                        (_yaml_config(txt) or {}).get("exclude") or []]
        # a freshly created exclude: block goes at the top of the file
        doc = _parse_doc(txt)
        excluded = doc.update_list(
            "exclude", clear=bool(body.get("clear", False)),
            add=names if body.get("on", True) else (),
            remove=names, at="start")
        # without a base: the root is the mate-graph hub, which an
        # exclusion can move to another part, and a mirrored limb is
        # reflected through a plane of the root frame
        planes = []
        if _cad_mode(cls.pkg_dir):
            try:
                planes = _keep_mirror_planes(
                    os.path.join(cls.pkg_dir, "graph.json"),
                    _yaml_config(txt), doc,
                    instead="make a part the root first")
            except _MirrorPlaneMoved as e:
                return self._send_json(
                    {"error": f"{e}; joints.yaml not changed"}, 409)
            except ValueError:
                # the edit does not build: the rebuild below
                # refuses it with the reason, as without a mirror
                planes = []
        txt = doc.text
        # excluded: no link of these parts is left; restored: the build
        # takes out no part of each any more
        on = body.get("on", True) and not body.get("clear")
        back = was_excluded if body.get("clear") else names
        wants = [want_links(
            x, [x], lambda _b, a, x=x: not (
                a.links_of_part(x) if on else a.excludes(x)),
            reason=(f"the rebuilt robot still has a link of '{x}'" if on
                    else f"the build still leaves out a part of '{x}'"))
            for x in back]
        err = edit_package(
            cls.pkg_dir, yml, txt, commit_label,
            cls.urdf_rel, kind="exclude", wants=wants).error
        if err is not None:
            return self._send_json(
                {"error": f"rebuild failed, joints.yaml not "
                          f"changed: {err}"}, 500)
        _invalidate_preview_parts()
        print(f"[sw2robot.web] set_exclude: {names} "
              f"on={body.get('on', True)} clear={body.get('clear')}")
        if planes:
            print("[sw2robot.web] set_exclude: mirror planes renamed "
                  "for the new root: " + ", ".join(planes))
        return self._send_json({"excluded": excluded,
                                "mirror_planes_renamed": planes})

    def _post_set_material(self, parsed):
        """POST /api/set_material"""
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        link = body.get("link")
        density = body.get("density")     # None = remove override
        if not cls.pkg_dir or not link:
            return self._send_json({"error": "no package/link"}, 400)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": "joints.yaml not found"}, 400)
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
        link = package_names(txt, cls.pkg_dir).link_keys.get(link, link)
        doc = _parse_doc(txt)
        _set_number_override(doc, "densities", link, density)
        if density:
            # a density and a target mass are two ways to define the
            # same weight -- keep them mutually exclusive per link
            _set_number_override(doc, "masses", link, None)
        txt = doc.text

        def weighed(_b, a):
            # the build weighs the link with the density asked: it says so
            # in the link's stamp (what mass that gives is the build's
            # business -- a mesh's volume, or SolidWorks' mass scaled)
            if density is None:
                return True
            got = a.stamps.get(a.link_of(link), {}).get("density")
            return got is not None and _close(float(got), float(density))
        err = edit_package(
            cls.pkg_dir, yml, txt, f"material of {link[:30]}",
            cls.urdf_rel, kind="link", wants=[want_setting(
                link, link, "densities",
                None if density is None else float(density),
                weighed,
                f"the rebuilt link '{link}' does not weigh what density "
                f"{density} gives")]).error
        if err is not None:
            return self._send_json(
                {"error": f"rebuild failed, joints.yaml not "
                          f"changed: {err}"}, 500)
        print(f"[sw2robot.web] set_material: {link} -> {density}")
        return self._send_json({"link": link, "density": density})

    def _post_set_masses(self, parsed):
        """POST /api/set_masses"""
        # per-link TARGET mass (kg): rescales the inertial to an exact
        # weight (issue #29).  Mirrors set_material but writes a `masses:`
        # block; mutually exclusive with a density override, so setting a
        # mass clears any `densities:` entry for the link.  None removes it.
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        link = body.get("link")
        mass = body.get("mass")           # None = remove override
        if not cls.pkg_dir or not link:
            return self._send_json({"error": "no package/link"}, 400)
        if mass is not None:
            try:
                mass = float(mass)
            except (TypeError, ValueError):
                return self._send_json(
                    {"error": f"mass {body.get('mass')!r} is not a number"},
                    400)
            if not (mass > 0):
                return self._send_json(
                    {"error": "mass must be positive"}, 400)
        if not _cad_mode(cls.pkg_dir):
            return self._send_json(
                {"error": "target mass is only editable in CAD mode; "
                          "use set_inertial in URDF-input mode"}, 400)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": "joints.yaml not found"}, 400)
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
        link = package_names(txt, cls.pkg_dir).link_keys.get(link, link)
        doc = _parse_doc(txt)
        _set_number_override(doc, "masses", link, mass)
        if mass is not None:
            _set_number_override(doc, "densities", link, None)
        txt = doc.text
        err = edit_package(
            cls.pkg_dir, yml, txt, f"mass of {link[:30]}",
            cls.urdf_rel, kind="link", wants=[want_setting(
                link, link, "masses", mass,
                lambda b, a: mass is None or inertial_is(
                    link_el(a, link), {"mass": mass}),
                f"the rebuilt link '{link}' does not weigh {mass} kg")]
        ).error
        if err is not None:
            return self._send_json(
                {"error": f"rebuild failed, joints.yaml not "
                          f"changed: {err}"}, 500)
        print(f"[sw2robot.web] set_masses: {link} -> {mass}")
        return self._send_json({"link": link, "mass": mass})

    def _post_set_link_inertial(self, parsed):
        """POST /api/set_link_inertial"""
        # the joint config's `inertial:` entry of a link: any of mass,
        # com, ixx..izz, in the link frame as the URDF writes it.
        # `inertial: null` clears the entry (back to the CAD values).
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        link = body.get("link")
        entry = body.get("inertial")
        if not cls.pkg_dir or not link:
            return self._send_json({"error": "no package/link"}, 400)
        if not _cad_mode(cls.pkg_dir):
            return self._send_json(
                {"error": "the inertial entry is only editable in "
                          "CAD mode; use set_inertial in URDF-input "
                          "mode"}, 400)
        from sw2robot.exporter.jointsdoc import Flow, format_number
        from sw2robot.exporter.mass_model import parse_inertial_entry
        if entry is not None:
            try:
                entry = parse_inertial_entry(link, entry)
            except ConfigError as e:
                return self._send_json({"error": str(e)}, 400)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": "joints.yaml not found"}, 400)
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
        link = package_names(txt, cls.pkg_dir).link_keys.get(link, link)
        doc = _parse_doc(txt)
        if entry:
            def num(v):
                return format_number(v, ".10g")
            doc.set_map_entry("inertial", link, Flow({
                k: Flow([num(x) for x in v]) if k == "com" else num(v)
                for k, v in entry.items()}), at="start")
        else:
            doc.remove_map_entry("inertial", link)
        txt = doc.text
        err = edit_package(
            cls.pkg_dir, yml, txt, f"inertial of {link[:30]}",
            cls.urdf_rel, kind="link", wants=[want_link(
                link, link,
                lambda _b, a: not entry or inertial_is(link_el(a, link), entry),
                f"the rebuilt link '{link}' does not have the inertial "
                f"asked")]).error
        if err is not None:
            return self._send_json(
                {"error": f"rebuild failed, joints.yaml not "
                          f"changed: {err}"}, 500)
        print(f"[sw2robot.web] set_link_inertial: {link} -> {entry}")
        return self._send_json({"link": link, "inertial": entry})

    def _post_set_mass_reviewed(self, parsed):
        """POST /api/set_mass_reviewed"""
        # acknowledge (or un-acknowledge) that a link's default SW mass
        # has been reviewed -- clears the export gate for it WITHOUT
        # changing any geometry, so no rebuild is needed.  Stored as a
        # `mass_reviewed:` list in joints.yaml.  {link} or {links:
        # [...]}: a list is one edit, so one undo takes it back.
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        links = body.get("links")
        if links is None:
            links = [body.get("link")]
        links = [x for x in links if x]
        on = bool(body.get("reviewed", True))
        if not cls.pkg_dir or not links:
            return self._send_json({"error": "no package/link"}, 400)
        if not _cad_mode(cls.pkg_dir):
            return self._send_json(
                {"error": "mass review is a CAD-mode concept"}, 400)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": "joints.yaml not found"}, 400)
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
        keys = package_names(txt, cls.pkg_dir).link_keys
        links = list(dict.fromkeys(keys.get(x, x) for x in links))
        if on:
            from sw2robot.exporter.state import GraphState

            gs = GraphState.load(
                os.path.join(cls.pkg_dir, "graph.json"))
            # only links are reviewed: the ones a CAD component
            # became, as the build recorded them (its link table)
            known = set()
            for key, held in _link_nodes(cls.pkg_dir, cls.urdf_rel,
                                         gs).values():
                if held:
                    known.update((key, held[0].path))
            unknown = [x for x in links if x not in known]
            if unknown:
                # only a part's SolidWorks mass is judged
                # (_default_mass_links): a mirror_limbs copy takes
                # its source's mass, and a port has none
                return self._send_json(
                    {"error": f"not a part of the assembly (a "
                              f"generated link, a port or a "
                              f"frame), so no SolidWorks mass to "
                              f"review: "
                              f"{', '.join(repr(x) for x in unknown)}"},
                    400)
        doc = _parse_doc(txt)
        reviewed = doc.update_list("mass_reviewed",
                                   add=links if on else (),
                                   remove=links)
        txt = doc.text
        edit_package(cls.pkg_dir, yml, txt,
                     f"review mass of {links[0][:30]}"
                     + (f" +{len(links) - 1}" if len(links) > 1
                        else ""), cls.urdf_rel, kind="review",
                     wants=[Want(x, lambda b, a: set(),
                                 lambda _b, a, x=x: (a.link_of(x) in a.setting(
                                     "mass_reviewed")) == on,
                                 f"mass_reviewed: the saved list does not "
                                 f"{'hold' if on else 'drop'} link '{x}'")
                            for x in links])
        print(f"[sw2robot.web] set_mass_reviewed: {links} on={on}")
        return self._send_json({"link": links[0], "links": links,
                                "reviewed": on,
                                "mass_reviewed": reviewed})

    def _post_set_mass_only(self, parsed):
        """POST /api/set_mass_only"""
        # toggle a link's mass-only flag (keep the weight, drop the
        # geometry).  Stored in the `mass_only:` list; the build enforces
        # "fixed child only" and warns otherwise.  Rebuilds.
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        link = body.get("link")
        on = bool(body.get("on", True))
        if not cls.pkg_dir or not link:
            return self._send_json({"error": "no package/link"}, 400)
        if not _cad_mode(cls.pkg_dir):
            return self._send_json(
                {"error": "mass-only is edited via set_types in "
                          "URDF-input mode"}, 400)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": "joints.yaml not found"}, 400)
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
        link = package_names(txt, cls.pkg_dir).link_keys.get(link, link)
        if on:
            _refuse_shapeless_with_collision(
                cls.pkg_dir, cls.urdf_rel, txt, [link], "mass_only")
        doc = _parse_doc(txt)
        doc.update_list("mass_only", add=[link] if on else (),
                        remove=() if on else [link])
        if on:
            # mass-only and frame-only are two ways to drop the
            # shape, and the build lets frame-only win: asking for
            # the weight back is leaving frame-only, in the same edit
            doc.update_list("frame_only", remove=[link])
        txt = doc.text
        from sw2robot.exporter.ros_export import _read_mass_only

        def mass_only(_b, a):
            # what the build does for it: mass-only it is or is not; the
            # build keeps it off on a link that does not hang on a fixed
            # joint (it warns), which the reply's `applied` says
            name = a.link_of(link)
            listed = name in _read_mass_only(cls.pkg_dir)
            j = a.by_child.get(name)
            return listed == on or (on and j is not None
                                    and j.get("type") != "fixed")
        err = edit_package(
            cls.pkg_dir, yml, txt, f"mass-only {link[:30]}",
            cls.urdf_rel, kind="link", wants=[want_link(
                link, link, mass_only,
                f"the rebuilt link '{link}' is "
                f"{'not ' if on else ''}mass-only")]).error
        if err is not None:
            return self._send_json(
                {"error": f"rebuild failed, joints.yaml not "
                          f"changed: {err}"}, 500)
        applied = link in _read_mass_only(cls.pkg_dir)
        _invalidate_preview_parts()
        print(f"[sw2robot.web] set_mass_only: {link} on={on} "
              f"applied={applied}")
        return self._send_json({"link": link, "on": on,
                                "applied": applied})

    def _post_set_frame_only(self, parsed):
        """POST /api/set_frame_only"""
        # toggle a link's frame-only flag: the link stays in the tree
        # (it may carry a joint axis) but exports as a BARE FRAME -- no
        # visual, no collision, no inertial.  For CAD-only parts whose
        # shape and weight are both fictional, e.g. a 'dummy_axis'.
        # Stored in the `frame_only:` list.  Rebuilds.
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        link = body.get("link")
        on = bool(body.get("on", True))
        if not cls.pkg_dir or not link:
            return self._send_json({"error": "no package/link"}, 400)
        if not _cad_mode(cls.pkg_dir):
            return self._send_json(
                {"error": "frame-only needs a CAD package (graph.json)"},
                400)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": "joints.yaml not found"}, 400)
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
        link = package_names(txt, cls.pkg_dir).link_keys.get(link, link)
        if on:
            _refuse_shapeless_with_collision(
                cls.pkg_dir, cls.urdf_rel, txt, [link], "frame_only")
        doc = _parse_doc(txt)
        doc.update_list("frame_only", add=[link] if on else (),
                        remove=() if on else [link])
        if on:
            # a frame has no weight either: drop a mass-only entry the
            # build would otherwise keep in the file but ignore
            doc.update_list("mass_only", remove=[link])
        txt = doc.text
        err = edit_package(
            cls.pkg_dir, yml, txt, f"frame-only {link[:30]}",
            cls.urdf_rel, kind="link", wants=[want_link(
                link, link, lambda _b, a: bare(link_el(a, link)) == on,
                f"the rebuilt link '{link}' "
                + ("still has a shape or a weight" if on
                   else "has no shape and no weight"))]).error
        if err is not None:
            return self._send_json(
                {"error": f"rebuild failed, joints.yaml not "
                          f"changed: {err}"}, 500)
        _invalidate_preview_parts()
        print(f"[sw2robot.web] set_frame_only: {link} on={on}")
        return self._send_json({"link": link, "on": on})

    def _post_set_mirror_limb(self, parsed):
        """POST /api/set_mirror_limb"""
        # Generate the limb on the other side of the robot from this one
        # (`mirror_limbs:`), or drop a previously generated one.  For an
        # assembly that only models torso + one arm + one leg.
        #
        # The build is the only thing that can say whether generation
        # actually worked -- a rename that collides, a plane that does
        # not fit, a limb whose meshes cannot be written all come back as
        # a refusal there.  So capture the build's own report and, if it
        # refused, ROLL THE CONFIG BACK and hand the reason to the user:
        # a green toast over a robot that did not change is exactly the
        # kind of silent success this editor should never show.
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        link = body.get("link")
        on = bool(body.get("on", True))
        plane = str(body.get("plane") or "xz").lower()
        src = (body.get("rename_from") or "").strip()
        dst = (body.get("rename_to") or "").strip()
        prefix = (body.get("prefix") or "").strip()
        attach_to = (body.get("attach_to") or "").strip()
        if not cls.pkg_dir or not link:
            return self._send_json({"error": "no package/link"}, 400)
        if not _cad_mode(cls.pkg_dir):
            return self._send_json(
                {"error": "mirroring a limb needs a CAD package "
                          "(graph.json)"}, 400)
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": "joints.yaml not found"}, 400)
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
        doc = _parse_doc(txt)
        comp = package_names(txt, cls.pkg_dir).link_keys.get(link, link)
        specs = _read_mirror_limbs(cls.pkg_dir, cls.urdf_rel)
        idx = next((i for i, sp in enumerate(specs)
                    if sp.get("root") in (link, comp)), None)
        if on:
            if idx is not None:
                return self._send_json(
                    {"error": f"'{link}' already mirrors a limb"}, 400)
            # a prefix always yields a fresh name, so it is what a
            # robot whose limb links carry no side marker to swap uses
            if not prefix:
                if not src or not dst or src == dst:
                    return self._send_json(
                        {"error": "give a prefix, or a rename_from / "
                                  "rename_to pair that differs -- the "
                                  "generated links need names of their "
                                  "own"}, 400)
                if src not in comp:
                    return self._send_json(
                        {"error": f"'{src}' does not appear in "
                                  f"'{comp}', so the rename would leave "
                                  f"the generated links unnamed"}, 400)
            from sw2robot.exporter.jointsdoc import Flow
            commit_label = f"mirror limb {comp[:30]}"
            item = {"root": comp, "plane": plane}
            if prefix:
                item["prefix"] = prefix
            else:
                item["rename"] = Flow({src: dst})
            if attach_to:
                item["attach_to"] = attach_to
            doc.append_list_item("mirror_limbs", item)
        else:
            if idx is None:
                return self._send_json(
                    {"error": f"'{link}' does not mirror a limb"}, 400)
            commit_label = f"un-mirror limb {comp[:30]}"
            # the position in the list as written (specs skips
            # malformed entries)
            raw = doc.get(("mirror_limbs",)) or []
            pos = next(i for i, sp in enumerate(raw)
                       if isinstance(sp, dict)
                       and sp.get("root") in (link, comp))
            doc.remove_list_item("mirror_limbs", pos)
        txt = doc.text
        import io as _io

        buf = _io.StringIO()
        refused = []

        def _build_checked():
            # a build that refuses the limb still succeeds: treat
            # its refusal as a failed rebuild, so the file goes back
            with contextlib.redirect_stdout(buf):
                _rebuild(cls.pkg_dir, yml)
            hit = re.search(
                r"mirror_limbs '[^']*': NOT generated -- (.*)",
                buf.getvalue())
            if on and hit:
                refused.append(hit.group(1).strip())
                raise ValueError(refused[-1])

        err = edit_package(cls.pkg_dir, yml, txt, commit_label,
                           cls.urdf_rel, build=_build_checked, kind="mirror",
                           wants=[want_mirror(comp, comp, on)]).error
        out = buf.getvalue()
        print(out, end="")
        if refused:
            return self._send_json({"error": refused[-1]}, 400)
        if err is not None:
            return self._send_json(
                {"error": f"rebuild failed, joints.yaml not "
                          f"changed: {err}"}, 500)
        _invalidate_preview_parts()
        print(f"[sw2robot.web] set_mirror_limb: {comp} on={on} "
              f"plane={plane} "
              + (f"prefix={prefix}" if prefix else f"{src}->{dst}"))
        # The limb generated fine, but it may hang off a parent that a
        # joint already drives -- the copy then rides the original's
        # actuator and the robot silently has half the DOF the user
        # expected.  Pass the build's warning up so the panel can say
        # so at the moment they press the button.
        shared = re.search(
            r"WARN: the copy hangs off the same parent as '"
            + re.escape(comp)
            + r"', which joint '([^']*)' drives"
              r".*?set attach_to: (\S+)", out, re.S)
        return self._send_json({"ok": True, "link": comp, "on": on,
                                "plane": plane,
                                "prefix": prefix or None,
                                "attach_to": attach_to or None,
                                "shared_joint": (shared.group(1)
                                                 if shared else None),
                                "suggest_attach_to": (shared.group(2)
                                                      if shared
                                                      else None),
                                "rename": ({src: dst}
                                           if on and not prefix
                                           else None)})

    def _post_set_color(self, parsed):
        """POST /api/set_color"""
        # per-link visual colour override, stored as a `colors:` block in
        # joints.yaml ({component name -> '#RRGGBB'}).  The viewer paints
        # it client-side and the exporter bakes it into the <visual>
        # .dae/.glb at export time; the rebuild here refuses an entry the
        # build does not accept (a port or frame names no link or part)
        # before it is kept.
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        link = body.get("link")
        color = body.get("color")         # None / '' removes the override
        if not cls.pkg_dir or not link:
            return self._send_json({"error": "no package/link"}, 400)
        if not _cad_mode(cls.pkg_dir):
            return self._um_reply(_um_set_color, link, color)
        norm = None
        if color:
            h = str(color).strip().lstrip("#").lower()
            if not re.fullmatch(r"[0-9a-f]{6}", h):
                return self._send_json(
                    {"error": f"invalid color {color!r}: want #RRGGBB"},
                    400)
            norm = "#" + h
        name = os.path.splitext(os.path.basename(cls.urdf_rel))[0]
        yml = os.path.join(cls.pkg_dir, name + ".joints.yaml")
        if not os.path.exists(yml):
            return self._send_json(
                {"error": "joints.yaml not found"}, 400)
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
        comp = package_names(txt, cls.pkg_dir).link_keys.get(link, link)
        doc = _parse_doc(txt)
        if norm:
            # written quoted: a bare '#...' is a YAML comment
            doc.set_map_entry("colors", comp, norm, at="start")
        else:
            doc.remove_map_entry("colors", comp)
        txt = doc.text
        # the colour acts where the viewer paints it (and the export bakes
        # it): the colours resolved to the links they reach
        err = edit_package(
            cls.pkg_dir, yml, txt, f"color of {comp[:30]}",
            cls.urdf_rel, kind="link", wants=[want_link(
                comp, comp, lambda _b, a: _viewer_colors(
                    cls.pkg_dir, cls.urdf_rel).get(a.link_of(comp)) == norm,
                f"the viewer does not paint link '{comp}' "
                f"{norm or 'its own colour'}")]).error
        if err is not None:
            return self._send_json(
                {"error": f"rebuild failed, joints.yaml not "
                          f"changed: {err}"}, 500)
        print(f"[sw2robot.web] set_color: {comp} -> {norm}")
        return self._send_json({"link": comp, "color": norm})

    def _post_set_inertial(self, parsed):
        """POST /api/set_inertial"""
        # per-link inertial override (mass / com / inertia).  URDF-input
        # mode only: a CAD package derives inertia from the mesh + density
        # at build time, so it has no overlay to write to here.
        cls = type(self)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if not cls.pkg_dir:
            return self._send_json({"error": "no package open"}, 400)
        if _cad_mode(cls.pkg_dir):
            return self._send_json(
                {"error": "inertial editing is only available in "
                          "URDF-input mode"}, 400)
        return self._um_reply(_um_set_inertial, body)
