"""A setting on a ``mirror_limbs:`` copy of a joint whose ``joints:`` row a
variant's expanded model cannot place.

The expanded model leaves such a row out and reports why; the copy of its
joint is then not made under its normal name either.  A ``joint_names:`` key
or a mimic naming that copy is one the normal build resolves, so the
sub-assembly view must show the real problem (200, ``validation.ok`` false)
rather than refuse the copy's name as naming nothing.  A misspelt name is
still refused, in the normal build and in the view.
"""
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import yaml

from sw2robot.exporter.state import SCHEMA_VERSION

EYE = np.eye(4).flatten().tolist()
COPY = "m2_box_1__plug_1"


def _world(xyz):
    T = np.eye(4)
    T[:3, 3] = xyz
    return T.flatten().tolist()


def _component(name, path, world=None, fixed=False, sub=False):
    return {"name": name, "link_name": name.replace("-", "_"),
            "part_path": path, "is_subassembly": sub,
            "world": world or EYE, "fixed": fixed, "sw_mass": 0.1,
            "sw_com": [0.0, 0.0, 0.0],
            "sw_inertia": [1e-4, 0.0, 0.0, 1e-4, 0.0, 1e-4]}


def _lock(owners):
    """A LOCK mate: no axis between the two parts."""
    return {"a": owners[0].split("/")[0], "b": owners[1].split("/")[0],
            "types": ["LOCK"], "force_fixed": False,
            "mates": [{"type": "LOCK", "etypes": [3, 3],
                       "points": [[0, 0, 0], [0, 0, 0]],
                       "dirs": [[0, 0, 1], [0, 0, 1]],
                       "radii": [None, None], "owners": list(owners)}]}


def _planes(owners):
    """Three coincident planes: no axis between the two parts."""
    mates = [{"type": "COINCIDENT", "etypes": [3, 3],
              "points": [list(p), list(p)], "dirs": [list(d), list(d)],
              "radii": [None, None], "owners": list(owners)}
             for p, d in (((0, 0, 0.03), (0, 0, 1)),
                          ((0.01, 0, 0.03), (1, 0, 0)),
                          ((0, 0.01, 0.03), (0, 1, 0)))]
    return {"a": owners[0], "b": owners[1], "types": ["COINCIDENT"] * 3,
            "mates": mates, "force_fixed": False}


def _graph():
    box = {"components": [_component("a-1", "C:/cad/A.SLDPRT", fixed=True),
                          _component("b-1", "C:/cad/B.SLDPRT",
                                     _world((0, 0, 0.01)))],
           "edges": [_lock(("a-1", "b-1"))], "ground": ["a-1"],
           "coordinate_systems": [], "limit_joints": []}
    top = [_component("base-1", "C:/cad/Base.SLDPRT", fixed=True),
           _component("box-1", "C:/cad/Box.SLDASM", _world((0, 0, 0.02)),
                      sub=True),
           _component("plug-1", "C:/cad/Plug.SLDPRT",
                      _world((0, 0.05, 0.03)))]
    # the plug's mates name the sub-assembly, none of its parts, and have
    # no axis: kept whole, the box makes the plug's joint; expanded, no
    # part of it does
    edges = [_lock(("base-1", "box-1/a-1")), _planes(("box-1", "plug-1"))]
    return {"schema_version": SCHEMA_VERSION, "robot_name": "rig",
            "source_assembly": "rig.SLDASM", "components": top,
            "edges": edges, "ground": [],
            "subassemblies": {"C:/cad/Box.SLDASM": box},
            "deep_worlds": {}, "hidden": [], "limit_joints": [],
            "joints": []}


def _free_port():
    import socket
    s = socket.socket()
    s.bind(("", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _get(base, path):
    try:
        with urllib.request.urlopen(base + path) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _post(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _write_pkg(tmp_path):
    pkg = tmp_path / "rig"
    pkg.mkdir()
    (pkg / "graph.json").write_text(json.dumps(_graph()))
    cfg = pkg / "rig.joints.yaml"
    cfg.write_text(yaml.safe_dump({
        "base": "base_1",
        "joints": [{"parent": "box_1", "child": "plug_1", "type": "fixed"}],
        "variants": {"v": {"default": "expand"}}}, sort_keys=False))
    return pkg, cfg


@pytest.fixture
def server(tmp_path):
    pytest.importorskip("skrobot")
    from sw2robot.editor import webserver
    from sw2robot.exporter.export import build

    pkg, cfg = _write_pkg(tmp_path)
    build(str(pkg), config_path=str(cfg), check_geometry=False)
    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        assert _get(base, f"/api/open?path={pkg}")[1]["mode"] == "cad"
        yield base, pkg
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


def _view(base):
    return _get(base, "/api/subassemblies?variant=v")


def _shows_the_real_problem(base):
    code, r = _view(base)
    assert code == 200, r
    assert r["validation"]["ok"] is False
    text = json.dumps(r["validation"])
    assert "box_1" in text and "plug_1" in text
    assert "names no joint" not in text


@pytest.mark.parametrize("rename_first", [True, False])
def test_a_renamed_copy_leaves_the_view_its_real_problem(server,
                                                         rename_first):
    base, _pkg = server
    code, r = _post(base, "/api/set_mirror_limb",
                    {"link": "plug_1", "on": True, "plane": "xy",
                     "prefix": "m2_"})
    assert code == 200, r
    steps = [("/api/rename", {"kind": "joint", "old": COPY, "new": "n80"}),
             ("/api/set_types",
              {"changes": [{"child": "plug_1", "type": "prismatic"}]})]
    if not rename_first:
        steps.reverse()
    code, r = _post(base, *steps[0])
    assert code == 200, r
    if steps[0][0] == "/api/set_types":
        _shows_the_real_problem(base)        # before the rename
    code, r = _post(base, *steps[1])
    assert code == 200, r
    _shows_the_real_problem(base)


def _build_cfg(tmp_path, extra, variant=None):
    from sw2robot.exporter.export import build

    pkg, cfg = _write_pkg(tmp_path)
    data = yaml.safe_load(cfg.read_text())
    data["joints"][0].update(type="prismatic", lower=0.0, upper=0.01,
                             axis_dir=[0, 0, 1])
    data["mirror_limbs"] = [{"root": "plug_1", "plane": "xy",
                             "prefix": "m2_"}]
    data.update(extra)
    cfg.write_text(yaml.safe_dump(data, sort_keys=False), newline="\n")
    build(str(pkg), config_path=str(cfg), check_geometry=False)
    return pkg, cfg


def _preview(pkg, cfg):
    from sw2robot.editor.server.package import _load_graph
    from sw2robot.editor.server.variants import _variant_preview

    # without the explicit axis the expanded model cannot place the row
    data = yaml.safe_load(cfg.read_text())
    del data["joints"][0]["axis_dir"]
    return _variant_preview(_load_graph(str(pkg)),
                            yaml.safe_dump(data, sort_keys=False), "v")


@pytest.mark.parametrize("extra", [
    {"joint_names": {COPY: "n80"}},
    {"masses": {"m2_plug_1": 0.3}},
    {"joints_extra": None},
], ids=["joint_names", "masses", "mimic"])
def test_settings_on_the_copy_leave_the_plan_its_problem(tmp_path, extra):
    pytest.importorskip("skrobot")
    if "joints_extra" in extra:
        extra = {"joints": [
            {"parent": "box_1", "child": "plug_1", "type": "prismatic",
             "lower": 0.0, "upper": 0.01, "axis_dir": [0, 0, 1]},
            {"parent": "base_1", "child": "box_1", "type": "prismatic",
             "lower": 0.0, "upper": 0.01, "axis_dir": [0, 0, 1],
             "mimic": {"joint": COPY}}]}
    pkg, cfg = _build_cfg(tmp_path, extra)
    out = _preview(pkg, cfg)
    messages = [i["message"] for i in out["plan"].issues]
    assert any("plug_1" in m and "names no joint" not in m
               for m in messages), messages
    assert out["model"] is None or messages


def test_a_misspelt_copy_is_still_refused(tmp_path):
    pytest.importorskip("skrobot")
    from sw2robot.exporter.jointcfg import ConfigError

    bad = {"joint_names": {"m2_box_1__plugx": "n80"}}
    (tmp_path / "normal").mkdir()
    with pytest.raises(ConfigError, match="names no joint"):
        _build_cfg(tmp_path / "normal", bad)
    (tmp_path / "view").mkdir()
    pkg, cfg = _build_cfg(tmp_path / "view", {})
    data = yaml.safe_load(cfg.read_text())
    data.update(bad)
    cfg.write_text(yaml.safe_dump(data, sort_keys=False), newline="\n")
    with pytest.raises(ConfigError, match="names no joint"):
        _preview(pkg, cfg)
