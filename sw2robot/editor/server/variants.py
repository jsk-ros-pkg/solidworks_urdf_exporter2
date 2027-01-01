"""What a variant of the robot looks like: its links and joints, before a build."""
import copy
import hashlib
import os
import posixpath
import re
import threading

from sw2robot.exporter.instance_tree import (
    find_subgraph,
)
from sw2robot.exporter.link_settings import OWN
from sw2robot.exporter.names import (
    package_names,
)

from .joint_rows import (
    _tree_rows_payload,
)
from .package import (
    _cad_mode,
    _joints_yaml_path,
    _link_mirror_signs,
    _link_mirror_sources,
    _load_graph,
    _package_variant_names,
    _urdf_child_joint_types,
    _urdf_link_names,
)
from .yamldoc import (
    _yaml_config,
)

_VARIANT_PREVIEW_CACHE = {}


_VARIANT_PREVIEW_CACHE_LOCK = threading.Lock()


_VARIANT_PREVIEW_CACHE_MAX = 8


# (pkg_dir, served path) -> (a variant preview URDF rendered in memory, its
# emitted mass-only link names)
_VARIANT_PREVIEW_URDF = {}


def _variant_name(cfg, requested=""):
    """The variant the editor works on: the requested one, else the first
    the config defines, else the default name for a new one."""
    from sw2robot.exporter.variant import LEGACY_VARIANT_NAME, variant_names

    if requested:
        return str(requested)
    names = variant_names(cfg)
    return names[0] if names else LEGACY_VARIANT_NAME


def _editor_variant_spec(cfg, graph, name, known_links=(), source=False):
    """``name``'s settings; a variant the config does not define yet starts
    from the defaults (every sub-assembly one link).  ``source``: read
    before the expanded model is built (:func:`~sw2robot.exporter.variant.
    source_spec`)."""
    from sw2robot.exporter.variant import (
        VariantSpec,
        source_spec,
        variant_names,
        variant_spec,
    )

    if name not in variant_names(cfg):
        return VariantSpec(name=name)
    if source:
        return source_spec(cfg, name, graph)
    return variant_spec(cfg, name, graph=graph, known_links=known_links)


# ---- per-link collision geometry (`collision:`, see exporter.collision) ----
def _collision_payload(txt, pkg_dir=None, urdf_rel=None):
    """What the editor's collision panel reads: every configured link's
    entry keyed by its URDF link name, plus the choices the panel offers."""
    from skrobot.utils.convex_decomposition import COACD_PRESETS

    from sw2robot.exporter import collision as C

    cfg = _yaml_config(txt)
    raw = cfg.get(C.COLLISION_KEY) or {}
    specs = C.parse_collision_config(raw)
    names = package_names(txt, pkg_dir, urdf_rel)
    display = names.link_display
    links = {display(key): {"key": key, "entry": spec.to_config(),
                            "from": OWN}
             for key, spec in specs.items()}
    links.update(_copied_collisions(cfg, names, pkg_dir, urdf_rel, links))
    return {"links": links, "modes": list(C.MODES),
            "default_mode": C.DEFAULT_MODE, "combines": list(C.COMBINES),
            "default_combine": C.DEFAULT_COMBINE,
            "types": {k: list(v) for k, v in C.PRIMITIVE_SIZE_KEYS.items()},
            "coacd_qualities": sorted(COACD_PRESETS)}


def _copied_collisions(cfg, names, pkg_dir, urdf_rel, own):
    """The ``collision:`` that holds for each ``mirror_limbs:`` copy of the
    served URDF without an entry of its own (in ``own``, by URDF link
    name): its source's, reflected, as the build writes it
    (:func:`~sw2robot.exporter.link_settings.effective_link_settings`).

    Returns
    -------
    dict
        ``{URDF link name: {"key", "entry", "from": "source", "source"}}``.
    """
    from sw2robot.exporter.link_settings import (
        COLLISION,
        SOURCE,
        effective_link_settings,
        moving_links,
        resolved_link_rows,
    )
    from sw2robot.exporter.names import config_link_index

    sources = _link_mirror_sources(pkg_dir, urdf_rel)
    copies = {dl: src for dl, src in sources.items() if dl not in own}
    if not copies:
        return {}
    graph = _load_graph(pkg_dir)
    index = config_link_index(pkg_dir, urdf_rel,
                              graph.components if graph else [])
    rows = resolved_link_rows(cfg, index)
    signs = _link_mirror_signs(pkg_dir, urdf_rel)
    key_of = names.link_keys
    moving = {key_of.get(dl, dl) for dl in moving_links(
        _urdf_link_names(pkg_dir, urdf_rel),
        _urdf_child_joint_types(pkg_dir, urdf_rel))}
    out = {}
    for dl, src in copies.items():
        key = key_of.get(dl, dl)
        held = effective_link_settings(rows, key, src, moving,
                                       signs.get(dl)).get(COLLISION)
        if held is not None and held[1] == SOURCE:
            out[dl] = {"key": key, "entry": held[0].to_config(),
                       "from": SOURCE, "source": src}
    return out


def _link_collision_key(doc, link, key=None, pkg_dir=None):
    """The ``collision:`` key of URDF link ``link`` in ``doc`` (a
    JointsDoc): ``key`` when the section has it, else the key ``pkg_dir``'s
    names give the link."""
    from sw2robot.exporter import collision as C

    raw = (doc.data or {}).get(C.COLLISION_KEY) or {}
    if not key or key not in raw:
        key = package_names(doc.text, pkg_dir).link_keys.get(link, link)
    return key


def _normal_link_collision(entry, key):
    """``entry`` (one link's ``collision:`` mapping, or None) as the
    section saves it; ``{}`` for none or all defaults.  CollisionConfigError
    for a malformed entry."""
    from sw2robot.exporter import collision as C

    if entry is None:
        return {}
    return C.parse_link_collision(entry, f"{C.COLLISION_KEY}.{key}").to_config()


def _link_collision_entry(doc, link, key=None, pkg_dir=None):
    """``(key, entry)`` of link ``link``'s ``collision:`` entry as ``doc``
    holds it, normalised (``{}`` for none)."""
    from sw2robot.exporter import collision as C

    key = _link_collision_key(doc, link, key, pkg_dir)
    raw = ((doc.data or {}).get(C.COLLISION_KEY) or {}).get(key)
    return key, _normal_link_collision(raw, key)


def _set_link_collision_yaml(doc, link, entry, key=None, pkg_dir=None):
    """Set link ``link``'s ``collision:`` entry to ``entry`` (None or
    all-defaults removes it).

    ``link`` is the URDF link name; ``key`` the config key the entry already
    has, if any (it may be a SolidWorks name).  ``pkg_dir``'s built URDF
    maps ``link`` to its key (:meth:`~sw2robot.exporter.names.PackageNames.link_key`).  ``doc`` (a
    JointsDoc) is edited in place; only the entries of ``collision:`` that
    change are rewritten.  Returns ``(key, normalised entry)``;
    CollisionConfigError for a malformed entry."""
    from sw2robot.exporter import collision as C

    raw = dict((doc.data or {}).get(C.COLLISION_KEY) or {})
    key = _link_collision_key(doc, link, key, pkg_dir)
    normal = _normal_link_collision(entry, key)
    if normal:
        raw[key] = normal
    else:
        raw.pop(key, None)
    doc.set_section(C.COLLISION_KEY, raw or None)
    return key, normal


def _save_variant_yaml(doc, name, spec, graph, known_links=()):
    """Set variant ``name`` to ``spec`` in ``doc`` (a JointsDoc, edited in
    place).

    Only the ``variants:`` block changes, and in it only what differs.  The
    deprecated top-level sub-assembly keys are converted into their variant
    and removed, so the file keeps only the new form."""
    from sw2robot.exporter.variant import (
        LEGACY_KEYS,
        LEGACY_VARIANT_NAME,
        VARIANTS_KEY,
        has_legacy_keys,
        migrate_legacy,
        unparse_variant,
    )

    cfg = _yaml_config(doc.text)
    raw = dict(cfg.get(VARIANTS_KEY) or {})
    if has_legacy_keys(cfg) and LEGACY_VARIANT_NAME not in raw:
        raw[LEGACY_VARIANT_NAME] = migrate_legacy(cfg, graph, known_links)
    raw[name] = unparse_variant(spec)
    for key in LEGACY_KEYS:
        doc.remove_section(key)
    doc.set_section(VARIANTS_KEY, raw)


def _subassemblies_payload(rows, name, cfg):
    """The sub-assembly panel rows of variant ``name``."""
    from sw2robot.exporter.variant import variant_names

    names = variant_names(cfg)
    return {
        "variant": name,
        # the panel also lists the variant it works on before it is saved;
        # the export box offers only the ones the joint config defines
        "variants": names if name in names else [*names, name],
        "defined_variants": names,
        "subassemblies": [{
            "name": r["name"], "link_name": r["link_name"], "path": r["path"],
            "children": r["children"], "internal_edges": r["internal_edges"],
            "movable": r["movable"], "override": r["mode"],
            "mode_source": r["mode_source"], "expanded": not r["collapsed"],
            "reason": r["reason"],
        } for r in rows],
    }


# the joint config's origin kinds, in the panel's words
_FRAME_SOURCE_OF_KIND = {
    "link": "origin_link",
    "subassembly_coordinate_system": "subassembly_coordinate_system",
    "coordinate_system": "top_level_coordinate_system",
}


_KIND_OF_FRAME_SOURCE = {v: k for k, v in _FRAME_SOURCE_OF_KIND.items()}


_FRAME_ISSUES = ("invalid_origin_link", "unresolved_coordinate_frame")


_AXIS_ISSUES = ("unresolved_reference_axis", "origin_off_axis",
                "missing_axis")


_TYPE_ISSUES = ("missing_limits", "missing_axis")


_CHOICE_ISSUES = ("multiple_parents", "ambiguous_boundary",
                  "invalid_boundary_joint", "unknown_boundary_joint",
                  "stale_parent")


_LOOP_ISSUES = ("cycle", "multiple_parents", "ambiguous_boundary")


def _issue_text(plan, link, codes):
    return "; ".join(i["message"] for i in plan.issues
                     if i.get("link") == link and i["code"] in codes)


def _variant_preview(graph, yml_txt, variant="", pkg_dir=None, urdf_rel=None):
    """Plan (and, when it resolves, build) a variant for the editor.

    Returns a dict with ``payload`` (what the panels show), ``spec``,
    ``plan``, ``expanded`` (the expanded model), ``model`` (the variant
    model, or None while the plan has errors), ``urdf`` (the variant's
    URDF text, rendered in memory when ``pkg_dir`` is given, else None),
    ``mass_only`` (its emitted mass-only link names), ``sensors`` (the
    config's Gazebo sensors placed on the variant) and ``closures`` (its
    loop-closure data), all from :func:`~sw2robot.exporter.pipeline.
    variant_output`, the sequence ``build --variant`` runs.
    """
    from sw2robot.exporter.joint_types import is_movable
    from sw2robot.exporter.model import safe_name
    from sw2robot.exporter.pipeline import package_output
    from sw2robot.exporter.ros_source import _own_pkg_names
    from sw2robot.exporter.variant import JOINT_TYPES

    cfg = _yaml_config(yml_txt)
    name = _variant_name(cfg, variant)
    # as `build --variant` does: the variant's saved configuration and its
    # settings, and `mirror_limbs:` writes its reflected meshes into the
    # package (reused while fresh, as the normal build does), resolved and
    # made where every way out makes it (exporter.pipeline.package_output),
    # the expanded model included, its problems collected as the plan's
    # issues for the panels; the spec is read from what it resolved
    render = bool(pkg_dir and urdf_rel)

    def spec_of(resolved_graph, merged):
        return lambda known: _editor_variant_spec(
            merged, resolved_graph, name, known or (), source=known is None)

    made = package_output(
        graph, cfg, name, pkg_dir=pkg_dir, spec_of=spec_of, collect=True,
        urdf_path=(os.path.join(pkg_dir, *str(urdf_rel).split("/"))
                   if render else None),
        own_pkgs=_own_pkg_names(pkg_dir) if render else ())
    graph, cfg, out = made.graph, made.config, made.out
    plan, expanded, model = out.plan, out.expanded, out.model
    known = [c.link_name for c in expanded.components]
    # settings under a kept sub-assembly's own link name, keyed as planned
    spec = plan.spec
    urdf, mass_only, sensors = out.urdf, out.mass_only, out.sensors
    emitted = out.emitted

    def link_name(g):
        return emitted["links"].get(g) or safe_name(g)

    def joint_name(j):
        return emitted["joints"].get(j) or safe_name(j)

    joints = {j.name: j for j in expanded.joints}
    go = plan.group_of
    groups = plan.groups
    # by name: the link of one an SW2URDF link keeps whole has that link's name
    rows = {r["name"]: r for r in plan.rows if r["collapsed"]}
    top_frames = sorted(f.name for f in
                        getattr(graph, "coordinate_systems", None) or [])
    top_axes = sorted(a.name for a in
                      getattr(graph, "reference_axes", None) or [])
    subs = getattr(graph, "subassemblies", None) or {}
    instances = {c.name: c for c in getattr(graph, "components", None) or []}

    def link_spec(g):
        return spec.links.get(g)

    def configured_joint(g):
        ls = link_spec(g)
        return ls.joint if ls is not None and ls.joint is not None else None

    def boundary_type(g):
        if g in plan.joints:
            return plan.joints[g]["type"]
        js = configured_joint(g)
        b = plan.boundary.get(g)
        return (js.type if js is not None and js.type else
                joints[b].jtype if b else "fixed")

    def touches_collapsed(g):
        b = plan.boundary.get(g)
        parent = go[joints[b].parent] if b else ""
        return (groups[g]["subassembly"] is not None
                or (parent in groups
                    and groups[parent]["subassembly"] is not None)
                or len(groups[g]["members"]) > 1
                or link_spec(g) is not None)

    links_out = [{"link_name": g, "name": info["subassembly"] or g,
                  "collapsed": info["subassembly"] is not None,
                  "member_links": list(info["members"])}
                 for g, info in groups.items()]
    joints_out = []
    for g, b in plan.boundary.items():
        joints_out.append({"name": b, "parent": go[joints[b].parent],
                           "child": g, "type": boundary_type(g),
                           "source_name": b})

    # frames: every collapsed link, and any link with a saved origin
    frame_choices = []
    for g, info in groups.items():
        ls = link_spec(g)
        if info["subassembly"] is None and (ls is None or ls.origin is None):
            continue
        kind, fname = ls.origin if ls is not None and ls.origin else ("", "")
        inst = instances.get(info["subassembly"] or "")
        sub = find_subgraph(subs, inst)
        used = plan.origins.get(g)
        error = _issue_text(plan, g, _FRAME_ISSUES)
        if used is None:
            selection = "manual" if kind else "auto"
        elif g == plan.base_link and not kind:
            selection = "base_link"
        else:
            selection = "manual" if used[2] == "manual" else "auto"
        frame_choices.append({
            "subassembly": info["subassembly"] or g,
            "link_name": g,
            "configured_source": _FRAME_SOURCE_OF_KIND.get(kind, ""),
            "configured_frame_name": fname if kind != "link" else "",
            "configured_origin_link": fname if kind == "link" else "",
            "selected_origin_source": "user" if kind == "link" else "",
            "stale_origin_link": (fname if kind == "link"
                                  and fname not in info["members"] else ""),
            "selected_frame_source": (_FRAME_SOURCE_OF_KIND[used[0]]
                                      if used else ""),
            "selected_frame_name": used[1] if used else "",
            "selection": selection,
            "resolved": used is not None and not error,
            "error": error,
            "origin_links": list(info["members"]),
            "subassembly_coordinate_systems": sorted(
                f.name for f in getattr(sub, "coordinate_systems", None)
                or []),
            "top_level_coordinate_systems": top_frames,
        })
    frame_by_link = {c["link_name"]: c for c in frame_choices}

    parent_choices, driver_choices, axis_choices, type_choices = [], [], [], []
    for g, info in groups.items():
        if g == plan.base_link:
            continue
        ls = link_spec(g)
        js = configured_joint(g)
        cands = info.get("candidates", [])
        drivers = set(info.get("drivers", []))
        b = plan.boundary.get(g, "")
        parent = go[joints[b].parent] if b else ""
        by_parent = {}
        for c in cands:
            p = go[joints[c].parent]
            if p != g:
                by_parent.setdefault(p, []).append(c)
        configured_parent = ls.parent if ls is not None and ls.parent else ""
        if len(by_parent) > 1 or configured_parent:
            parent_choices.append({
                "subassembly": info["subassembly"] or g, "link_name": g,
                "selected_parent": configured_parent,
                "parents": [{"link": p, "joints": sorted(js_)}
                            for p, js_ in sorted(by_parent.items())],
            })
        source = js.source if js is not None and js.source else ""
        needs_choice = bool(_issue_text(plan, g, _CHOICE_ISSUES))
        if len(cands) > 1 or source or g in plan.promoted or needs_choice:
            driver_choices.append({
                "edge": g, "link_name": g, "parent": parent, "child": g,
                "subassembly": info["subassembly"] or "",
                "selected_driver_joint": source,
                "auto_driver_joint": "" if source else b,
                "effective_driver_joint": b,
                "requires_explicit_selection": needs_choice,
                "candidates": [{
                    "source_joint": c, "joint": c,
                    "parent": go[joints[c].parent],
                    "child": go[joints[c].child],
                    "source_parent": joints[c].parent,
                    "source_child": joints[c].child,
                    "type": joints[c].jtype,
                    "role": "driver" if c in drivers else "boundary",
                    "movable": is_movable(joints[c].jtype),
                } for c in cands] + ([{
                    "source_joint": source, "joint": source, "parent": "",
                    "child": "", "source_parent": "", "source_child": "",
                    "type": "", "role": "stale", "movable": False,
                }] if source and source not in cands else []),
            })
        if not b or not touches_collapsed(g):
            continue
        jtype = boundary_type(g)
        ref = js.axis_reference if js is not None and js.axis_reference \
            else ""
        applies = is_movable(jtype)
        axis_error = _issue_text(plan, g, _AXIS_ISSUES)
        if applies or ref:
            axis_choices.append({
                "edge": g, "parent": parent, "child": g, "joint_type": jtype,
                "applies": applies,
                "configured_source": "top_level_reference_axis" if ref else "",
                "configured_axis_name": ref,
                "selected_axis_source": ("" if axis_error else
                                         "top_level_reference_axis" if ref
                                         else "normal_joint"),
                "selected_axis_name": ref or b,
                "normal_source_joint": b,
                "selection": "manual" if ref else "default",
                "resolved": not axis_error, "error": axis_error,
                "top_level_reference_axes": top_axes,
            })
        resolved = plan.joints.get(g, {})
        type_choices.append({
            "edge": g, "link_name": g, "parent": parent, "child": g,
            "source_joint": b, "source_type": joints[b].jtype,
            "configured_type": js.type if js is not None and js.type else "",
            "type": jtype, "types": list(JOINT_TYPES),
            **{k: resolved.get(k) for k in ("lower", "upper", "effort",
                                             "velocity")},
            **{f"configured_{k}": getattr(js, k) if js is not None else None
               for k in ("lower", "upper", "effort", "velocity")},
            "error": _issue_text(plan, g, _TYPE_ISSUES),
        })

    def joint_row(name):
        j = joints.get(name)
        return {"joint": name, "source_joint": name,
                "parent": go[j.parent] if j else "",
                "child": go[j.child] if j else ""}

    cycle_choices = []
    for issue in plan.issues:
        if issue["code"] not in _LOOP_ISSUES:
            continue
        cands = list(issue.get("candidates") or [])
        cycle_choices.append({
            "links": list(issue.get("links") or [issue.get("link")]),
            "joints": cands, "source_joints": cands,
            "candidates": [joint_row(c) for c in cands],
            "selected_source_joint": "", "stale": False,
        })
    for d in spec.drop_joints:
        cycle_choices.append({
            "links": [], "joints": [d], "source_joints": [d],
            "candidates": [joint_row(d)], "selected_source_joint": d,
            "stale": d not in joints,
        })

    collapsed = []
    for g, info in groups.items():
        row = rows.get(info["subassembly"])
        if row is None:
            continue
        inside = set(info["members"])
        frame = frame_by_link.get(g, {})
        collapsed.append({
            "name": row["name"], "link_name": g, "override": row["mode"],
            "reason": row["reason"], "path": row["path"],
            "member_links": list(info["members"]),
            "member_components": [c.name for c in expanded.components
                                  if c.link_name in inside],
            "internal_joints": [j.name for j in expanded.joints
                                if j.parent in inside and j.child in inside],
            "boundary_joint": plan.boundary.get(g, ""),
            "selected_frame_source": frame.get("selected_frame_source", ""),
            "selected_frame_name": frame.get("selected_frame_name", ""),
            "frame_selection": frame.get("selection", ""),
            "frame_error": frame.get("error", ""),
            "stale_origin_link": frame.get("stale_origin_link", ""),
        })

    issues = list(plan.issues)
    payload = {
        "variant": name,
        "base_link": plan.base_link,
        "links": links_out,
        "joints": joints_out,
        "tree_rows": _tree_rows_payload(plan.base_link, links_out, joints_out),
        "validation": {"ok": plan.ok, "issue_count": len(issues),
                       "issues": issues},
        "collapsed_subassemblies": collapsed,
        "parent_choices": parent_choices,
        "frame_choices": frame_choices,
        "driver_joint_choices": driver_choices,
        "joint_axis_choices": axis_choices,
        "joint_type_choices": type_choices,
        "cycle_break_choices": cycle_choices,
        "canonical_counts": {"links": len(expanded.components),
                             "joints": len(expanded.joints)},
        "preview_counts": {"links": len(groups),
                           "joints": len(plan.boundary)},
        "collapse_plan": {
            "ready_for_urdf": plan.ok,
            "blocking_issue_count": len(plan.errors()),
            "base_link": plan.base_link,
            "joints": [{"name": joint_name(r["name"]),
                        "parent": link_name(r["parent"]),
                        "child": link_name(r["child"]),
                        "type": r["type"], "source_joint": r["name"]}
                       for r in joints_out],
        },
    }
    payload.update(_subassemblies_payload(plan.rows, name, cfg))
    return {"payload": payload, "spec": spec, "plan": plan, "name": name,
            "sensors": sensors, "graph": graph,
            "expanded": expanded, "model": model, "urdf": urdf,
            "mass_only": mass_only, "closures": out.closures,
            "known_links": known, "config": cfg, "out": out}


def _file_signature(path):
    try:
        st = os.stat(path)
        return (os.path.abspath(path), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (os.path.abspath(path), None, None)


def _variant_preview_cached(pkg_dir, graph, yml_path, yml_txt="",
                            variant="", urdf_rel=None):
    """:func:`_variant_preview` behind a small process-local cache.

    The panel, the tree and the preview robot ask for the same variant in
    quick succession; graph.json + joints.yaml content + variant name key
    the cache.  Callers get their own copy of the payload."""
    from sw2robot.exporter.snapshots import INDEX

    graph_path = os.path.join(pkg_dir, "graph.json")
    digest = hashlib.sha256((yml_txt or "").encode("utf-8")).hexdigest()
    # the index too: a variant may be built from a saved configuration
    key = (_file_signature(graph_path),
           _file_signature(os.path.join(pkg_dir, INDEX)),
           os.path.abspath(yml_path), digest,
           str(variant or ""), str(urdf_rel or ""))
    with _VARIANT_PREVIEW_CACHE_LOCK:
        cached = _VARIANT_PREVIEW_CACHE.get(key)
    if cached is None:
        cached = _variant_preview(graph, yml_txt, variant, pkg_dir=pkg_dir,
                                  urdf_rel=urdf_rel)
        with _VARIANT_PREVIEW_CACHE_LOCK:
            if len(_VARIANT_PREVIEW_CACHE) >= _VARIANT_PREVIEW_CACHE_MAX:
                _VARIANT_PREVIEW_CACHE.pop(next(iter(_VARIANT_PREVIEW_CACHE)))
            _VARIANT_PREVIEW_CACHE[key] = cached
    out = dict(cached)
    out["payload"] = copy.deepcopy(cached["payload"])
    return out


def _require_variant(pkg_dir, urdf_rel, name):
    """Check that the joint config of the package defines variant ``name``.

    Raises
    ------
    ValueError
        For a package without a CAD graph, or a name the config does not
        define (the message lists the names it does).
    """
    if not _cad_mode(pkg_dir):
        raise ValueError(f"--variant {name}: build variants need a CAD "
                         f"package (graph.json); {pkg_dir} has none")
    names = _package_variant_names(pkg_dir, urdf_rel)
    if name not in names:
        yml = _joints_yaml_path(pkg_dir, urdf_rel)
        raise ValueError(f"--variant {name}: no variant {name!r} in {yml}; "
                         f"it defines {names}")


def _variant_preview_rel(urdf_rel, name):
    """The served (never written) path of a variant's preview URDF."""
    stem = os.path.splitext(os.path.basename(urdf_rel))[0]
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    return posixpath.join(posixpath.dirname(urdf_rel),
                          f".{stem}.{safe}.variant-preview.urdf")
