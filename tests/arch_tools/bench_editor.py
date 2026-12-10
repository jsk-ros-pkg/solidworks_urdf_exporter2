"""Time the editor's state-changing CAD-mode API calls and the full build.

Not a test: a measuring script, run before and after a change to the editor's
edit path so their response times can be compared::

    uv run --extra ui --extra test python -m tests.arch_tools.bench_editor \
        --out outputs/bench.json

Each package -- every checked-in example, and generated models of N links
made with :class:`~sw2robot.exporter.graph_builder.GraphBuilder` -- is built
once, opened in an in-process editor server, and each edit is sent ``repeat``
times (alternating with its inverse, so the package returns to where it was);
the median wall time of the HTTP round trip is reported.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import statistics
import tempfile
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "examples"


def generated_tree(out_dir, n_links, seed=0):
    """Write a GraphBuilder package of ``n_links`` box links in a random tree.

    Parameters
    ----------
    out_dir : str
        Directory the package is written under.
    n_links : int
        Number of parts (links), including the grounded base.
    seed : int
        Seed of the tree shape and joint types.

    Returns
    -------
    str
        The package directory.
    """
    import trimesh

    from sw2robot.exporter.graph_builder import GraphBuilder

    rng = np.random.default_rng(seed)
    g = GraphBuilder(f"gen{n_links}", unit="m", cad="trimesh")
    poses = [np.eye(4)]
    g.add_part("p0", trimesh.creation.box((0.04, 0.04, 0.02)), fixed=True,
               density=1000)
    for i in range(1, n_links):
        parent = int(rng.integers(max(0, i - 4), i))
        pose = poses[parent].copy()
        pose[:3, 3] += [0.0, 0.0, 0.03]
        poses.append(pose)
        g.add_part(f"p{i}", trimesh.creation.box((0.03, 0.03, 0.02)),
                   pose=pose, density=1000)
        jtype = ("revolute", "prismatic", "continuous", "fixed")[
            int(rng.integers(0, 4))]
        axis_dir = [[1, 0, 0], [0, 1, 0], [0, 0, 1]][int(rng.integers(0, 3))]
        kw = {}
        if jtype in ("revolute", "prismatic"):
            kw = {"lower": -0.5, "upper": 0.5}
        if jtype != "fixed":
            kw["axis_dir"] = axis_dir
            kw["axis_point"] = list(pose[:3, 3])
        g.add_joint(f"p{parent}", f"p{i}", jtype, **kw)
    return g.write(out_dir)


def _free_port():
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _call(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            payload = json.loads(r.read() or b"{}")
            status = r.status
    except urllib.error.HTTPError as e:
        payload = {"error": e.read().decode(errors="replace")[:200]}
        status = e.code
    return time.perf_counter() - t0, status, payload


def _served_urdf(pkg, urdf_rel):
    return ET.parse(os.path.join(pkg, urdf_rel)).getroot()


def _pick_targets(root):
    """Joints and links to edit: the movable joint deepest in the file (the
    typical case of a long list), its sibling for mimic, a link."""
    movable = [j for j in root.findall("joint")
               if j.get("type") in ("revolute", "prismatic")]
    if not movable:
        return None
    j = movable[len(movable) // 2]
    master = movable[len(movable) // 2 - 1] if len(movable) > 1 else None
    child = j.find("child").get("link")
    return {"joint": j.get("name"), "child": child,
            "master": master.get("name") if master is not None else None,
            "jtype": j.get("type")}


def _edits(t):
    """(label, forward request, inverse request) for each edit API."""
    c = t["child"]
    edits = [
        ("set_limits",
         ("/api/set_limits", {"limits": [{"child": c, "lower": -0.4,
                                          "upper": 0.4}]}),
         ("/api/set_limits", {"limits": [{"child": c, "lower": -0.3,
                                          "upper": 0.3}]})),
        ("set_physics",
         ("/api/set_physics", {"physics": [{"child": c, "effort": 3.0,
                                            "velocity": 2.0}]}),
         ("/api/set_physics", {"physics": [{"child": c, "effort": 4.0,
                                            "velocity": 2.5}]})),
        ("set_axis",
         ("/api/set_axis", {"joints": [t["joint"]]}),
         ("/api/set_axis", {"joints": [t["joint"]]})),
        ("rename_joint",
         ("/api/rename", {"kind": "joint", "old": t["joint"],
                          "new": t["joint"] + "_r"}),
         ("/api/rename", {"kind": "joint", "old": t["joint"] + "_r",
                          "new": t["joint"]})),
        ("rename_link",
         ("/api/rename", {"kind": "link", "old": c, "new": c + "_r"}),
         ("/api/rename", {"kind": "link", "old": c + "_r", "new": c})),
        ("set_types",
         ("/api/set_types", {"changes": [{"child": c, "type": "fixed"}]}),
         ("/api/set_types", {"changes": [{"child": c, "type": t["jtype"]}]})),
        ("set_masses",
         ("/api/set_masses", {"link": c, "mass": 0.2}),
         ("/api/set_masses", {"link": c, "mass": None})),
        ("set_color",
         ("/api/set_color", {"link": c, "color": "#ff0000"}),
         ("/api/set_color", {"link": c, "color": None})),
    ]
    if t["master"] is not None:
        edits.append((
            "set_mimic",
            ("/api/set_mimic", {"changes": [{"child": c, "master": t["master"],
                                             "multiplier": 1.0,
                                             "offset": 0.0}]}),
            ("/api/set_mimic", {"changes": [{"child": c, "clear": True}]})))
    return edits


def bench_package(name, src_pkg, repeat, work):
    """Build ``src_pkg`` into ``work``, open it, time each edit.

    Returns
    -------
    dict
        ``{"package", "links", "joints", "build_s", "rebuild_s", "open_s",
        "edits"}``;
        ``edits`` maps a label to ``{"median_s", "times_s", "statuses"}``.
    """
    from sw2robot.editor import webserver
    from sw2robot.exporter.export import build

    pkg = Path(work) / name
    shutil.copytree(src_pkg, pkg, ignore=shutil.ignore_patterns(
        "urdf", "cad", "rl", "*_description", "*_mjcf"))
    cfgs = sorted(pkg.glob("*.joints.yaml"))
    t0 = time.perf_counter()
    build(str(pkg), config_path=str(cfgs[0]) if cfgs else None,
          check_geometry=False)
    build_s = time.perf_counter() - t0
    if not cfgs:
        # the template the first build wrote; build again with it, as the
        # editor does
        cfgs = sorted(pkg.glob("*.joints.yaml"))
    # the editor's rebuild: build again with the package's joints.yaml
    # (webserver._rebuild), now that the meshes are written
    t0 = time.perf_counter()
    build(str(pkg), config_path=str(cfgs[0]), check_geometry=False)
    rebuild_s = time.perf_counter() - t0

    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        open_s, status, r = _call(base, f"/api/open?path={pkg}")
        if status != 200 or r.get("mode") != "cad":
            raise RuntimeError(f"{name}: /api/open answered {status} {r}")
        cls = webserver._Handler
        root = _served_urdf(cls.pkg_dir, cls.urdf_rel)
        targets = _pick_targets(root)
        out = {"package": name, "links": len(root.findall("link")),
               "joints": len(root.findall("joint")),
               "build_s": round(build_s, 3),
               "rebuild_s": round(rebuild_s, 3), "open_s": round(open_s, 3),
               "targets": targets, "edits": {}}
        if targets is None:
            return out
        for label, fwd, inv in _edits(targets):
            times, statuses = [], []
            for k in range(repeat):
                path, body = fwd if k % 2 == 0 else inv
                dt, st, _ = _call(base, path, body)
                times.append(dt)
                statuses.append(st)
            if repeat % 2 == 1:      # leave the package as it was
                _call(base, *inv)
            out["edits"][label] = {
                "median_s": round(statistics.median(times), 4),
                "times_s": [round(x, 4) for x in times],
                "statuses": statuses}
        return out
    finally:
        httpd.shutdown()
        httpd.server_close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="outputs/bench.json")
    ap.add_argument("--repeat", type=int, default=4)
    ap.add_argument("--sizes", default="100,300",
                    help="link counts of the generated models")
    ap.add_argument("--examples", default="all",
                    help="comma list of examples, 'all' or 'none'")
    args = ap.parse_args(argv)

    with tempfile.TemporaryDirectory(dir=REPO_ROOT / "outputs"
                                     if (REPO_ROOT / "outputs").is_dir()
                                     else None) as work:
        srcs = []
        if args.examples != "none":
            names = (sorted(p.name for p in EXAMPLES_DIR.iterdir()
                            if (p / "graph.json").is_file())
                     if args.examples == "all"
                     else args.examples.split(","))
            srcs += [(n, EXAMPLES_DIR / n) for n in names]
        for n in [int(s) for s in args.sizes.split(",") if s]:
            gen_dir = Path(work) / "gen_src"
            srcs.append((f"gen{n}", Path(generated_tree(str(gen_dir), n))))
        results = []
        for name, src in srcs:
            r = bench_package(name, src, args.repeat, work)
            results.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "edits"}))
            for label, e in r["edits"].items():
                print(f"  {label:14s} {e['median_s']:8.3f}s {e['statuses']}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
