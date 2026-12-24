"""Every joint edit of the editor, on every joint, under settings of
joints.yaml, changes that joint to the asked value and nothing else.

Each case builds a package under one setting, serves it with the editor and
posts one kind of edit for each joint it applies to, one joint at a time
(each edit is undone before the next).  For each edit:

1. Answered as saved: the edited joint has the asked value in the served
   URDF, and no other joint changed in anything but what the edit must
   change (a follower's mimic when its master is flipped or renamed).  A
   change of type may move the child's frame and with it the origins below,
   so for a type edit the world poses of the parts at zero are compared
   instead of the origins.
2. Refused or "missed": joints.yaml is byte for byte what it was.  A joint
   ``mirror_limbs:`` generated has no row, so every edit of it must be
   refused; every other edit must be saved.
3. The saved joints.yaml, built again in a fresh copy of the package, gives
   the joints of the served URDF.
4. Undo gives back the joints.yaml and the URDF of before; redo those of
   after.

The expected values come from the edit asked and the URDF before it.  Which
rows the build turned around is read from joints.yaml and the URDF (a row
whose ``child:`` is the joint's parent link), not from the editor.

The settings (:data:`SETTINGS`) use the ``rig`` assembly of
:mod:`test_editor_name_invariants_generated`, and examples/jefy and
examples/quadruped for a root inside a limb.
"""
import contextlib
import io
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import addin_parts
import numpy as np
import pytest
import test_editor_name_invariants_generated as rigmod
import yaml
from test_config_invariants import (
    _fk,
    _model,
    _origin,
    _part_poses,
    _post,
    _serve,
)

pytestmark = pytest.mark.generated

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
MOVABLE = ("revolute", "prismatic", "continuous")
NEW_NAME = "edited_joint"
RANGE = (-0.3, 0.8)
PHYSICS = {"effort": 7.5, "velocity": 2.5, "damping": 0.3,
           "friction": 0.1, "soft_lower_limit": -0.2,
           "soft_upper_limit": 0.4, "k_position": 5.0, "k_velocity": 2.0,
           "cal_rising": 0.05, "cal_falling": -0.05}
MIMIC = (0.5, 0.1)


# ----------------------------------------------------------------- settings
# name -> (package, rig settings or base: line, link to Make root, turned)
# jefy holds some hundred fixed joints of fasteners: there only the movable
# joints and those Make root turned are edited (:data:`ALL_JOINTS`)
SETTINGS = {
    "as_built": ("rig", {}, None, False),
    "base_inner": ("rig", {"base": "inner"}, None, True),
    "make_root": ("rig", {}, "grip_1__finger_1", True),
    "expanded": ("rig", {"grip": "expand", "rack": "expand"}, None, False),
    "not_expanded": ("rig", {"grip": "no_expand", "rack": "no_expand"},
                     None, False),
    "excluded": ("rig", {"exclude": "inner"}, None, False),
    "renamed": ("rig", {"names": "all_inner", "joint_names": True}, None,
                False),
    "mirrored": ("rig", {"mirror": "on"}, None, False),
    "base_inner+renamed": ("rig", {"base": "inner", "names": "all_inner",
                                   "joint_names": True}, None, True),
    "make_root+excluded": ("rig", {"exclude": "part"}, "grip_1__finger_1",
                           True),
    "make_root+expanded": ("rig", {"grip": "expand", "rack": "expand"},
                           "grip_1__palm_1", True),
    "base_part+mirrored": ("rig", {"base": "part", "mirror": "on"}, None,
                           True),
    "base_part+not_expanded": ("rig", {"base": "part",
                                       "grip": "no_expand"}, None, True),
    "jefy_make_root": ("jefy", None, "leg_left_krs_1__leg_link1_krs_1",
                       True),
    "quadruped_base": ("quadruped", "shin_1", None, True),
    # an SW2URDF add-in link of two parts (tests/addin_parts.py)
    "addin_two_parts": ("addin_parts", None, None, False),
}

ALL_JOINTS = {s for s, v in SETTINGS.items() if v[0] != "jefy"}

KINDS = ("type", "range", "physics", "flip", "rename", "rename_reset",
         "mimic_set", "mimic_clear")

# "setting-kind" -> what goes wrong on main
BROKEN = {
    # the same on the add-in arm with one part per link: its joints are
    # continuous, with no range to edit and physics the edit cannot undo
    "addin_two_parts-range": "continuous joints only: no range edit",
    "addin_two_parts-physics": "a physics edit of a continuous joint is "
                               "not given back by undo",
}


def _params():
    out = []
    for setting in SETTINGS:
        for kind in KINDS:
            cid = f"{setting}-{kind}"
            marks = ([pytest.mark.xfail(reason=BROKEN[cid], strict=True)]
                     if cid in BROKEN else [])
            out.append(pytest.param(setting, kind, id=cid, marks=marks))
    return out


def _build(pkg):
    from sw2robot.exporter.export import build

    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), config_path=str(pkg / f"{pkg.name}.joints.yaml"),
              check_geometry=False)


def _package(tmp_path, setting):
    name, cfg, _root, _turned = SETTINGS[setting]
    if name == "rig":
        combo = {k: v for k, v in cfg.items() if k != "joint_names"}
        pkg = rigmod._package(tmp_path, combo)
        if cfg.get("joint_names"):
            yml = _yml(pkg)
            doc = yaml.safe_load(yml.read_text(encoding="utf-8"))
            doc["joint_names"] = {
                f"{r['parent']}__{r['child']}": f"j_{r['child']}"
                for r in doc["joints"]}
            yml.write_text(yaml.safe_dump(doc, sort_keys=False),
                           encoding="utf-8")
            _build(pkg)
        return pkg
    pkg = tmp_path / name
    if name == "addin_parts":
        from sw2robot.exporter.export import build

        addin_parts.make_package(pkg)
        with contextlib.redirect_stdout(io.StringIO()):
            build(str(pkg), check_geometry=False)
        return pkg
    shutil.copytree(EXAMPLES / name, pkg)
    if cfg is not None:
        yml = _yml(pkg)
        lines = [f"base: {cfg}" if ln.startswith("base:") else ln
                 for ln in yml.read_text(encoding="utf-8").splitlines()]
        yml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _build(pkg)
    return pkg


def _yml(pkg):
    return pkg / f"{pkg.name}.joints.yaml"


def _urdf(pkg):
    return pkg / "urdf" / f"{pkg.name}.urdf"


# --------------------------------------------------------------------- URDF
def _f(elem, attr):
    if elem is None or elem.get(attr) is None:
        return None
    return round(float(elem.get(attr)), 5) + 0.0


def _vec(v):
    return tuple(round(float(x), 4) + 0.0 for x in v)


def _joints(urdf):
    """``{ident: {field: value}}`` of every joint of ``urdf``, the ident
    the unordered pair of link keys."""
    from sw2robot.exporter.linkref import link_key

    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.parse(str(urdf), parser).getroot()
    key = {ln.get("name"): link_key(ln) for ln in root.findall("link")}
    out = {}
    for j in root.findall("joint"):
        lim, dyn = j.find("limit"), j.find("dynamics")
        saf, cal = j.find("safety_controller"), j.find("calibration")
        mim, ax = j.find("mimic"), j.find("axis")
        parent = key[j.find("parent").get("link")]
        child = key[j.find("child").get("link")]
        out[frozenset((parent, child))] = {
            "name": j.get("name"), "type": j.get("type"),
            "link": j.find("child").get("link"),
            "parent": parent, "child": child,
            "lower": _f(lim, "lower"), "upper": _f(lim, "upper"),
            "effort": _f(lim, "effort"), "velocity": _f(lim, "velocity"),
            "dynamics": (_f(dyn, "damping"), _f(dyn, "friction")),
            "safety": tuple(_f(saf, k) for k in (
                "soft_lower_limit", "soft_upper_limit", "k_position",
                "k_velocity")),
            "calibration": (_f(cal, "rising"), _f(cal, "falling")),
            "axis": None if ax is None else _vec(ax.get("xyz").split()),
            "origin": _vec(_origin(j.find("origin")).ravel()),
            "mimic": None if mim is None else (
                mim.get("joint"), _f(mim, "multiplier") or 1.0,
                _f(mim, "offset") or 0.0)}
    return out


def _generated(pkg):
    """Joint idents whose child ``mirror_limbs:`` generated."""
    from sw2robot.exporter.linkref import link_key
    from sw2robot.exporter.pbr import provenance

    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.parse(str(_urdf(pkg)), parser).getroot()
    keys = {link_key(ln) for ln in root.findall("link")
            if "mirrored_from" in provenance(ln)}
    return {i for i, j in _joints(_urdf(pkg)).items() if j["child"] in keys}


def _turned(pkg):
    """Names of the joints whose ``joints:`` row names the URDF joint's
    parent as ``child:``."""
    doc = yaml.safe_load(_yml(pkg).read_text(encoding="utf-8"))
    rows = {(r.get("parent"), r.get("child")) for r in doc.get("joints")
            or [] if isinstance(r, dict)}
    return sorted(j["name"] for j in _joints(_urdf(pkg)).values()
                  if (j["child"], j["parent"]) in rows)


def _default_name(pkg, joint):
    """The name ``joint`` (as before any edit) has without a rename: its
    row's ``name:``, else ``<parent>__<child>`` of the row, the way the row
    is written; a joint without a row keeps its name."""
    doc = yaml.safe_load(_yml(pkg).read_text(encoding="utf-8"))
    ends = {joint["parent"], joint["child"]}
    for r in doc.get("joints") or []:
        if isinstance(r, dict) and {r.get("parent"), r.get("child")} == ends:
            return r.get("name") or f"{r['parent']}__{r['child']}"
    return joint["name"]


def _poses(pkg):
    """World poses of the parts at zero, relative to the root's part (or
    the root link)."""
    model = _model(_urdf(pkg))
    world = _fk(model, {})
    ref = model.root if model.root in model.parts else next(iter(
        model.parts))
    return _part_poses(model, world, ref)


# -------------------------------------------------------------------- edits
def _edits(kind, joints, target, generated):
    """The posts of one edit of ``target`` (before it: ``setup``), what the
    target must have after it, and the fields it may change.

    Returns
    -------
    tuple or None
        ``(setup, post, want, free)``: ``setup`` a list of posts, ``post``
        ``(path, body)``, ``want`` ``{field: value}``, ``free`` the fields
        of the target and the mimic of its followers that may change.
        None when ``kind`` does not apply to ``target``.
    """
    j = joints[target]
    child, name = j["link"], j["name"]
    movable = j["type"] in MOVABLE
    if kind == "type":
        new = "continuous" if j["type"] == "fixed" else "fixed"
        if not movable and j["type"] != "fixed":
            return None
        return ([], ("/api/set_types", {"changes": [
            {"child": child, "type": new, "name": name}]}),
            {"type": new}, "type")
    if kind == "range":
        if j["type"] not in ("revolute", "prismatic"):
            return None
        return ([], ("/api/set_limits", {"limits": [
            {"child": child, "lower": RANGE[0], "upper": RANGE[1]}]}),
            {"lower": RANGE[0], "upper": RANGE[1]}, ())
    if kind == "physics":
        if not movable:
            return None
        p = PHYSICS
        return ([], ("/api/set_physics", {"physics": [
            {"child": child, **p}]}),
            {"effort": p["effort"], "velocity": p["velocity"],
             "dynamics": (p["damping"], p["friction"]),
             "safety": (p["soft_lower_limit"], p["soft_upper_limit"],
                        p["k_position"], p["k_velocity"]),
             "calibration": (p["cal_rising"], p["cal_falling"])}, ())
    if kind == "flip":
        if not movable:
            return None
        want = {"axis": tuple(-x + 0.0 for x in j["axis"])}
        if j["lower"] is not None:
            want.update(lower=-j["upper"] + 0.0, upper=-j["lower"] + 0.0)
        return ([], ("/api/set_axis", {"joints": [name]}), want,
                ("mimic", "followers"))
    if kind == "rename":
        return ([], ("/api/rename", {"kind": "joint", "old": name,
                                     "new": NEW_NAME}),
                {"name": NEW_NAME}, ("followers",))
    if kind == "rename_reset":
        setup = [("/api/rename", {"kind": "joint", "old": name,
                                  "new": NEW_NAME})]
        return (setup, ("/api/rename", {"kind": "joint", "old": NEW_NAME,
                                        "new": ""}),
                None, ("followers",))
    if kind in ("mimic_set", "mimic_clear"):
        if not movable or j["mimic"] is not None:
            return None
        master = _master(joints, target, generated)
        if master is None:
            return None
        body = {"child": child, "master": master,
                "multiplier": MIMIC[0], "offset": MIMIC[1]}
        if kind == "mimic_set":
            return ([], ("/api/set_mimic", {"changes": [body]}),
                    {"mimic": (master, *MIMIC)}, ())
        if target in generated:
            return None
        return ([("/api/set_mimic", {"changes": [body]})],
                ("/api/set_mimic", {"changes": [
                    {"child": child, "clear": True}]}),
                {"mimic": None}, ())
    raise AssertionError(kind)


def _master(joints, target, generated):
    """A movable joint for ``target`` to follow: one that does not follow,
    is not generated and is not ``target``'s parent or child joint, the
    first by name."""
    t = joints[target]
    names = sorted(
        j["name"] for i, j in joints.items()
        if i != target and i not in generated and j["type"] in MOVABLE
        and j["mimic"] is None and t["parent"] not in (j["parent"],
                                                       j["child"]))
    return names[0] if names else None


def _check(pkg, joints, target, want, free, kind, before_pose,
           generated):
    """Rule 1 for a saved edit."""
    out = []
    after = _joints(_urdf(pkg))
    j0 = joints[target]
    j1 = after.get(target)
    label = f"joint {j0['name']!r}"
    if j1 is None:
        return [f"{label} is not in the URDF after the edit"]
    if want is None:   # rename reset: the name before the setup
        want = {}
    for k, v in want.items():
        if j1[k] != v:
            out.append(f"{label}: {k} is {j1[k]}, not {v}")
    if kind == "type":
        keep = ("name", "parent", "child")
    else:
        keep = [k for k in j0 if k not in want and k not in free]
    for k in keep:
        if j1[k] != j0[k]:
            out.append(f"{label}: {k} changed from {j0[k]} to {j1[k]}")
    for ident, old in joints.items():
        # a joint mirror_limbs: generated follows its source by design
        if ident == target or ident in generated:
            continue
        new = after.get(ident)
        if new is None:
            out.append(f"joint {old['name']!r}, not edited, is gone")
            continue
        skip = set()
        if kind == "type":
            skip.add("origin")
        if "followers" in free and old["mimic"] is not None \
                and old["mimic"][0] == j0["name"]:
            skip.add("mimic")
        diff = [k for k in old if k not in skip and old[k] != new[k]]
        if diff:
            out.append(f"joint {old['name']!r}, not edited, changed "
                       f"{diff}: {[(old[k], new[k]) for k in diff]}")
    if kind == "type":
        now = _poses(pkg)
        moved = [k for k in before_pose if k not in now or not np.allclose(
            before_pose[k], now[k], atol=1e-5)]
        if moved:
            out.append(f"type of {label}: parts moved at zero: {moved}")
    return out


def _rebuilt(pkg, tmp_path):
    """Rule 3: the joints a fresh build of the saved joints.yaml gives."""
    shadow = tmp_path / "shadow" / pkg.name
    if shadow.exists():
        shutil.rmtree(shadow)
    shutil.copytree(pkg, shadow)
    shutil.rmtree(shadow / "urdf")
    _build(shadow)
    return _joints(_urdf(shadow))


def _undo_redo(pkg, url, y0, u0, y1, u1):
    """Rule 4; leaves the package as before the edit."""
    out = []
    yml, urdf = _yml(pkg), _urdf(pkg)
    code, reply = _post(url, "/api/undo", {})
    if code != 200:
        return [f"undo refused: {reply}"]
    if yml.read_bytes() != y0:
        out.append("undo did not give back joints.yaml")
    if _joints(urdf) != u0:
        out.append("undo did not give back the URDF")
    code, reply = _post(url, "/api/redo", {})
    if code != 200:
        return [*out, f"redo refused: {reply}"]
    if yml.read_bytes() != y1:
        out.append("redo did not give joints.yaml of after")
    if _joints(urdf) != u1:
        out.append("redo did not give the URDF of after")
    code, reply = _post(url, "/api/undo", {})
    assert code == 200, reply
    return out


@pytest.mark.parametrize("setting,kind", _params())
def test_joint_edit_changes_only_that_joint(setting, kind, tmp_path):
    _name, _cfg, root, turned = SETTINGS[setting]
    pkg = _package(tmp_path, setting)
    yml = _yml(pkg)
    out, posted, refused, saved = [], 0, 0, 0
    with _serve(pkg) as url:
        swapped = set()
        if root is not None:
            first = _joints(_urdf(pkg))
            code, reply = _post(url, "/api/set_base", {"link": root})
            assert code == 200, reply
            # Make root writes the rows the new way round: the joints it
            # turned are those whose parent and child swapped
            now = _joints(_urdf(pkg))
            swapped = {i for i in first
                       if i in now and first[i]["parent"] == now[i]["child"]}
            assert swapped, f"{setting} turns no joint"
        elif turned:
            assert _turned(pkg), f"{setting} turns no row"
        base = _joints(_urdf(pkg))
        generated = _generated(pkg)
        todo = []
        for ident in sorted(base, key=lambda i: base[i]["name"]):
            e = _edits(kind, base, ident, generated)
            if e is None or (setting not in ALL_JOINTS and ident not in
                             swapped and base[ident]["type"] not in MOVABLE):
                continue
            todo.append((ident, e))
        for ident, (setup, post, want, free) in todo:
            label = f"{kind} of {base[ident]['name']!r}"
            for path, body in setup:
                code, reply = _post(url, path, body)
                assert code == 200 and not reply.get("missed"), \
                    (label, "setup", reply)
            joints = _joints(_urdf(pkg))
            if kind == "rename_reset":
                want = {"name": _default_name(pkg, base[ident])}
            y0, u0 = yml.read_bytes(), joints
            pose0 = _poses(pkg)
            code, reply = _post(url, *post)
            posted += 1
            # a rename is kept by joint, not in a row
            needs_row = ident in generated and not kind.startswith("rename")
            if code != 200 or reply.get("missed"):
                refused += 1
                if yml.read_bytes() != y0:
                    out.append(f"{label}: refused, but joints.yaml changed")
                # a fixed joint the mates hold rigid may stay fixed
                rigid = kind == "type" and base[ident]["type"] == "fixed"
                if not needs_row and not rigid:
                    out.append(f"{label}: refused ({code} "
                               f"{str(reply)[:200]})")
            else:
                saved += 1
                if needs_row:
                    out.append(f"{label}: a generated joint, but saved")
                out += [f"{label}: {x}" for x in _check(
                    pkg, joints, ident, want, free, kind, pose0,
                    generated)]
                after = _joints(_urdf(pkg))
                rebuilt = _rebuilt(pkg, tmp_path)
                if rebuilt != after:
                    diff = [after[i]["name"] for i in after
                            if rebuilt.get(i) != after[i]]
                    out.append(f"{label}: a fresh build differs at {diff}")
                out += [f"{label}: {x}" for x in _undo_redo(
                    pkg, url, y0, u0, yml.read_bytes(), after)]
            for _ in setup:
                code, reply = _post(url, "/api/undo", {})
                assert code == 200, reply
            if _joints(_urdf(pkg)) != base:
                out.append(f"{label}: undo did not give back the package")
                break
    # every applicable joint was posted, and something was
    assert posted == len(todo) and posted > 0, (posted, len(todo))
    assert saved > 0
    if not kind.startswith("rename"):
        assert refused >= len([i for i, _e in todo if i in generated])
    assert not out, f"{setting} {kind}\n" + "\n".join(out)
