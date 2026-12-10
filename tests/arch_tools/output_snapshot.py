"""Snapshot every output the build, the variants, the editor's exports and its
edit API make, and diff two snapshots.

A refactoring that should not change behaviour is checked by taking a
snapshot before and after it and diffing them: every difference is either a
fixed bug or an intended change, and is explained one by one.  ::

    uv run --extra ui --extra test python -m tests.arch_tools.output_snapshot \
        snapshot outputs/snap_before
    # ... change the code ...
    uv run --extra ui --extra test python -m tests.arch_tools.output_snapshot \
        snapshot outputs/snap_after
    uv run python -m tests.arch_tools.output_snapshot \
        diff outputs/snap_before outputs/snap_after

Cases are every checked-in example and generated models
(``gen:<links>:<seed>``, see :func:`bench_editor.generated_tree`).  Per case
the snapshot holds, each under its own folder:

``build/``
    ``export.build`` with ROS 2 and MuJoCo packages (the package directory
    after the build: URDF, joints.yaml, sidecars, packages).
``variant-<name>/``
    ``export.build(variant=<name>)`` for each variant of the joint config.
``zip-ros[-<variant>]/``, ``zip-mujoco[-<variant>]/``
    The editor's ``/api/export/zip`` for the normal robot and each variant,
    unpacked.
``edits/``
    A fixed script of the editor's state-changing calls on the CAD package:
    each response (``NN-<label>.json``), the served URDF after it
    (``NN-<label>.urdf``), and, at the end, joints.yaml and a full rebuild of
    it (``rebuilt.urdf``), so the served and rebuilt robots can be compared.

Text files are stored as they are, with the temporary package path replaced
by ``<PKG>``; binary files (meshes) as ``<name>.sha256`` holding their hash
(DAE ``<created>`` / ``<modified>`` stamps are removed before hashing).
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import yaml

from .bench_editor import (
    EXAMPLES_DIR,
    REPO_ROOT,
    _call,
    _free_port,
    _pick_targets,
    _served_urdf,
    generated_tree,
)

TEXT_EXT = {".urdf", ".xacro", ".xml", ".yaml", ".yml", ".json", ".srdf",
            ".sdf", ".txt", ".py", ".rviz", ".launch", ".cfg", ".md",
            ".mjcf", ".dae", ".sh", ".cmake"}
BINARY_TEXT = {".dae"}        # text, but stored hashed: large and noisy
DEFAULT_GEN = ("gen:40:0", "gen:40:1")


def _norm_bytes(rel, data):
    if rel.endswith(".dae"):
        # pycollada stamps the time and names effects / materials with
        # random uuid4 hex ids: renumber them in order of appearance
        data = re.sub(rb"<(created|modified)>[^<]*</\1>", b"", data)
        ids = {}
        data = re.sub(rb"\b[0-9a-f]{32}\b",
                      lambda m: ids.setdefault(m.group(0),
                                               b"id%d" % len(ids)), data)
    return data


def _store(dst_root, rel, data, pkg):
    """Write one output file into the snapshot (text, or its hash)."""
    ext = os.path.splitext(rel)[1].lower()
    dst = Path(dst_root) / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if ext in TEXT_EXT and ext not in BINARY_TEXT:
        try:
            txt = data.decode("utf-8")
        except UnicodeDecodeError:
            txt = None
        if txt is not None:
            if pkg:
                txt = txt.replace(str(pkg), "<PKG>")
            dst.write_text(txt, encoding="utf-8")
            return
    h = hashlib.sha256(_norm_bytes(rel, data)).hexdigest()
    Path(str(dst) + ".sha256").write_text(f"{h} {len(data)}\n")


def _store_tree(src, dst, pkg, skip=()):
    for root, dirs, files in os.walk(src):
        # ``skip``: top-level folders only (the input meshes, not the
        # packages' own)
        dirs[:] = sorted(d for d in dirs
                         if not (Path(root) == Path(src) and d in skip))
        for f in sorted(files):
            p = Path(root) / f
            rel = p.relative_to(src).as_posix()
            _store(dst, rel, p.read_bytes(), pkg)


def _case_source(case, work):
    """(name, source package dir) of a case."""
    if case.startswith("gen:"):
        _, n, seed = case.split(":")
        src = generated_tree(str(Path(work) / f"src_{n}_{seed}"), int(n),
                             seed=int(seed))
        return f"gen{n}_s{seed}", Path(src)
    return case, EXAMPLES_DIR / case


def _fresh_copy(src, dst):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(
        "urdf", "cad", "rl", "*_description", "*_mjcf", "README.md",
        "build_cad.py"))
    return dst


def _config(pkg):
    cfgs = sorted(Path(pkg).glob("*.joints.yaml"))
    return cfgs[0] if cfgs else None


def _variants(pkg):
    cfg = _config(pkg)
    if cfg is None:
        return []
    data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
    return sorted((data.get("variants") or {}).keys())


def _record_error(dst, stage, exc):
    p = Path(dst) / stage / "ERROR.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")


def _build_stage(src, work, dst, stage, variant=None):
    from sw2robot.exporter.export import build

    pkg = _fresh_copy(src, Path(work) / stage)
    cfg = _config(pkg)
    try:
        build(str(pkg), config_path=str(cfg) if cfg else None,
              check_geometry=False, ros_pkg=True, ros_version=2,
              mujoco=True, variant=variant)
    except Exception as exc:          # the refusal is the output
        _record_error(dst, stage, exc)
    _store_tree(pkg, Path(dst) / stage, pkg, skip=("meshes",))
    return pkg


def _server():
    from sw2robot.editor import webserver

    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    return httpd, f"http://127.0.0.1:{port}"


def _zip_stage(base, dst, stage, query, pkg):
    url = base + "/api/export/zip?" + urllib.parse.urlencode(
        dict(query, ack="1"))
    try:
        with urllib.request.urlopen(url, timeout=900) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        p = Path(dst) / stage / "ERROR.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"HTTP {e.code}: "
                     f"{e.read().decode(errors='replace')}\n",
                     encoding="utf-8")
        return
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in sorted(z.infolist(), key=lambda i: i.filename):
            if info.is_dir():
                continue
            _store(Path(dst) / stage, info.filename, z.read(info), pkg)


def _edit_script(t):
    """The fixed sequence of edits (label, path, body); every request is the
    forward half of :func:`bench_editor._edits`, on a second joint/link where
    an edit would otherwise hide the next one."""
    c, j, m = t["child"], t["joint"], t["master"]
    script = [
        ("set_limits", "/api/set_limits",
         {"limits": [{"child": c, "lower": -0.4, "upper": 0.35}]}),
        ("set_physics", "/api/set_physics",
         {"physics": [{"child": c, "effort": 3.0, "velocity": 2.0,
                       "damping": 0.1, "friction": 0.05}]}),
        ("set_axis", "/api/set_axis", {"joints": [j]}),
    ]
    if m is not None:      # a second movable joint to couple this one to
        script += [
            ("set_mimic", "/api/set_mimic",
             {"changes": [{"child": c, "master": m, "multiplier": -0.5,
                           "offset": 0.1}]}),
            ("rename_master", "/api/rename",
             {"kind": "joint", "old": m, "new": m + "_m"}),
        ]
    script += [
        ("rename_joint", "/api/rename",
         {"kind": "joint", "old": j, "new": j + "_r"}),
        ("rename_link", "/api/rename",
         {"kind": "link", "old": c, "new": c + "_r"}),
        ("set_masses", "/api/set_masses", {"link": c + "_r", "mass": 0.2}),
        ("set_color", "/api/set_color", {"link": c + "_r",
                                         "color": "#ff0000"}),
    ]
    if m is not None:
        script.append(("unmimic", "/api/set_mimic",
                       {"changes": [{"child": c + "_r", "clear": True}]}))
    script += [
        ("set_types", "/api/set_types",
         {"changes": [{"child": c + "_r", "type": "fixed"}]}),
        ("reset_link_name", "/api/rename",
         {"kind": "link", "old": c + "_r", "new": ""}),
    ]
    return script


def _edits_stage(base, dst, pkg):
    from sw2robot.editor import webserver
    from sw2robot.exporter.export import build

    cls = webserver._Handler
    out = Path(dst) / "edits"
    out.mkdir(parents=True, exist_ok=True)
    targets = _pick_targets(_served_urdf(cls.pkg_dir, cls.urdf_rel))
    if targets is None:
        (out / "SKIPPED.txt").write_text("no movable joint\n")
        return
    (out / "targets.json").write_text(json.dumps(targets, indent=1) + "\n")
    for i, (label, path, body) in enumerate(_edit_script(targets)):
        _, status, payload = _call(base, path, body)
        (out / f"{i:02d}-{label}.json").write_text(
            json.dumps({"status": status, "response": payload}, indent=1,
                       sort_keys=True) + "\n")
        _store(out, f"{i:02d}-{label}.urdf",
               Path(cls.pkg_dir, cls.urdf_rel).read_bytes(), pkg)
    cfg = _config(pkg)
    _store(out, "final.joints.yaml", cfg.read_bytes(), pkg)
    build(str(pkg), config_path=str(cfg), check_geometry=False)
    _store(out, "rebuilt.urdf", Path(cls.pkg_dir, cls.urdf_rel).read_bytes(),
           pkg)


def snapshot_case(case, out_dir, work):
    """Write the snapshot of one case under ``out_dir/<name>``."""
    from sw2robot.editor import webserver

    name, src = _case_source(case, work)
    dst = Path(out_dir) / name
    built = _build_stage(src, work, dst, "build")
    variants = _variants(built)
    for v in variants:
        _build_stage(built, work, dst, f"variant-{v}", variant=v)
    # the editor works on the built package (its joints.yaml is now there)
    pkg = Path(work) / "editor"
    shutil.copytree(built, pkg, ignore=shutil.ignore_patterns(
        "*_description", "*_mjcf"))
    httpd, base = _server()
    try:
        _, status, r = _call(base, f"/api/open?path={pkg}")
        if status != 200 or r.get("mode") != "cad":
            raise RuntimeError(f"{name}: /api/open answered {status} {r}")
        for v in ["", *variants]:
            sfx = f"-{v}" if v else ""
            _zip_stage(base, dst, f"zip-ros{sfx}",
                       {"target": "ros", "ros": "2", "variant": v}, pkg)
            _zip_stage(base, dst, f"zip-mujoco{sfx}",
                       {"target": "mujoco", "variant": v}, pkg)
        _edits_stage(base, dst, pkg)
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None
    return dst


def snapshot(out_dir, cases):
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    scratch = REPO_ROOT / "outputs"
    scratch.mkdir(exist_ok=True)
    for case in cases:
        with tempfile.TemporaryDirectory(dir=scratch) as work:
            print(f"[snapshot] {case}", flush=True)
            snapshot_case(case, out_dir, work)


def _files(root):
    root = Path(root)
    return {p.relative_to(root).as_posix(): p for p in root.rglob("*")
            if p.is_file()}


def diff(a, b, max_lines=40, out=None):
    """Print the differences between two snapshots.

    Returns
    -------
    int
        Number of files that differ, are missing or are new.
    """
    fa, fb = _files(a), _files(b)
    n = 0
    lines = []
    for rel in sorted(set(fa) | set(fb)):
        if rel not in fb:
            lines.append(f"--- only in A: {rel}")
            n += 1
            continue
        if rel not in fa:
            lines.append(f"+++ only in B: {rel}")
            n += 1
            continue
        da, db = fa[rel].read_bytes(), fb[rel].read_bytes()
        if da == db:
            continue
        n += 1
        lines.append(f"*** differs: {rel}")
        ud = list(difflib.unified_diff(
            da.decode(errors="replace").splitlines(),
            db.decode(errors="replace").splitlines(), "A/" + rel, "B/" + rel,
            lineterm="", n=1))
        lines += ud[:max_lines]
        if len(ud) > max_lines:
            lines.append(f"    ... {len(ud) - max_lines} more diff lines")
    lines.append(f"{n} file(s) differ out of {len(set(fa) | set(fb))}")
    text = "\n".join(lines)
    print(text)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    return n


def default_cases():
    ex = sorted(p.name for p in EXAMPLES_DIR.iterdir()
                if (p / "graph.json").is_file())
    return ex + list(DEFAULT_GEN)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("out")
    s.add_argument("--cases", default="",
                   help="comma list (example names, gen:<links>:<seed>); "
                        "default: every example and " + ",".join(DEFAULT_GEN))
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--max-lines", type=int, default=40)
    d.add_argument("--out")
    args = ap.parse_args(argv)
    if args.cmd == "snapshot":
        cases = (args.cases.split(",") if args.cases else default_cases())
        snapshot(args.out, cases)
        return 0
    return 1 if diff(args.a, args.b, args.max_lines, args.out) else 0


if __name__ == "__main__":
    raise SystemExit(main())
