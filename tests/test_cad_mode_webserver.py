"""Integration tests for the CAD-mode edit endpoints that were migrated off the
full ``build()`` rebuild onto an instant in-place URDF edit (set_limits,
set_mimic) -- the same pattern flip/rename already use.  joints.yaml is still
written (persistence / re-extract / undo); the served URDF reflects the edit
without recomputing inertia.

Drives a real in-process HTTP server against a freshly-built copy of the
committed fingertip example (which HAS a graph.json, so it is a CAD package).
"""

import json
import shutil
import threading
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FINGERTIP = REPO_ROOT / "examples" / "fingertip"

REV_JOINT = "fingertip_front_2__fingertip_back_1"
FIXED_JOINT = "fingertip_front_2__screwlock_male_hard_jointbase_v4_1"
TIP_LINK = "fingertip_back_1"
SCREW_LINK = "screwlock_male_hard_jointbase_v4_1"


def _require_fixture():
    if not (FINGERTIP / "graph.json").is_file():
        pytest.skip("missing fingertip fixture")


@pytest.fixture(scope="module")
def _built_cad(tmp_path_factory):
    """Build the fingertip CAD package ONCE (graph.json + meshes + urdf +
    joints.yaml)."""
    _require_fixture()
    from sw2robot.exporter.export import build

    pkg = tmp_path_factory.mktemp("cad")
    (pkg / "meshes").mkdir()
    shutil.copy2(FINGERTIP / "graph.json", pkg / "graph.json")
    for f in (FINGERTIP / "meshes").iterdir():
        if f.is_file():
            shutil.copy2(f, pkg / "meshes" / f.name)
    build(str(pkg))
    return pkg


@pytest.fixture
def server(_built_cad, tmp_path):
    from sw2robot.editor import webserver

    pkg = tmp_path / "pkg"
    shutil.copytree(_built_cad, pkg)
    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        r = _get_json(base, f"/api/open?path={pkg}")
        assert r.get("mode") == "cad"             # CAD package (has graph.json)
        yield base, pkg
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


def _free_port():
    import socket
    s = socket.socket()
    s.bind(("", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _get(base, path):
    with urllib.request.urlopen(base + path) as r:
        return r.read().decode("utf-8")


def _get_json(base, path):
    return json.loads(_get(base, path))


def _post(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _served_urdf(base):
    return ET.fromstring(_get(base, _get_json(base, "/api/info")["urdf"]))


# ------------------------------------------------- saved configurations
def test_package_without_saved_configurations_offers_no_switch(server):
    base, _pkg = server
    info = _get_json(base, "/api/info")
    assert info["offline_configurations"] == []
    assert info["configuration_warning"] is None
    status, result = _post(base, "/api/configuration", {"configuration": "Default"})
    assert status == 400 and "unknown offline configuration" in result["error"]


@pytest.mark.parametrize("bad", ["snapshots: [", "active: A\nsnapshots: {A: a, a: b}"])
def test_offline_abnormal_index_keeps_model_available(server, bad):
    base, pkg = server
    (pkg / "configurations.yaml").write_text(bad, encoding="utf-8")
    info = _get_json(base, "/api/info")
    assert info["offline_configurations"] == []
    assert "configurations.yaml" in info["configuration_warning"]
    assert _served_urdf(base).tag == "robot"
    status, result = _post(base, "/api/configuration", {"configuration": "A"})
    assert status >= 400 and result["error"] in info["configuration_warning"]


def _two_snapshots(pkg):
    """Save the package's graph as two configurations, the second without
    the last component."""
    from sw2robot.exporter import snapshots

    graph = json.loads((pkg / "graph.json").read_bytes())
    for component in graph["components"]:
        if component.get("mesh_file"):
            component["mesh_file"] = component["mesh_file"].replace("\\", "/")
    paths = {"Default": f"{snapshots.STORE}/0", "三輪": f"{snapshots.STORE}/1"}
    for name, rel in paths.items():
        shutil.copytree(pkg / "meshes", pkg / rel / "meshes")
        state = dict(graph, configuration=name, configurations=list(paths))
        if name == "三輪":
            state["components"] = graph["components"][:-1]
        (pkg / rel / "graph.json").write_text(json.dumps(state), encoding="utf-8")
    index = {"active": "Default", "snapshots": paths}
    snapshots.write(pkg, index)
    snapshots.activate(pkg, index)
    return index, paths, len(graph["components"])


def test_offline_switch_rebuilds_from_the_saved_snapshot(server):
    base, pkg = server
    _index, _paths, n = _two_snapshots(pkg)
    info = _get_json(base, "/api/info")
    assert info["offline_configurations"] == ["Default", "三輪"]
    links = len(_served_urdf(base).findall("link"))
    status, result = _post(base, "/api/configuration", {"configuration": "三輪"})
    assert status == 200 and result["configuration"] == "三輪"
    assert len(_served_urdf(base).findall("link")) == links - 1
    status, result = _post(base, "/api/configuration", {"configuration": "Default"})
    assert status == 200 and result["configuration"] == "Default"
    assert len(_served_urdf(base).findall("link")) == links


@pytest.mark.parametrize("broken, cause", [(None, "graph.json"), (b"{", "Expecting"),
                                            (b"{}", "mismatched"),
                                            ('{"configuration":"三輪"}'.encode(), "robot_name")])
def test_offline_switch_error_and_recovery(server, broken, cause):
    from sw2robot.exporter import snapshots

    base, pkg = server
    index, paths, _n = _two_snapshots(pkg)
    target = pkg / paths["三輪"] / "graph.json"
    original = target.read_bytes()
    target.unlink()
    if broken is not None:
        target.write_bytes(broken)
    assert _post(base, "/api/configuration", {"configuration": "default"})[0] == 400
    status, result = _post(base, "/api/configuration", {"configuration": "三輪"})
    assert status == 500 and cause in result["error"]
    assert "三輪" in result["error"] and "graph.json" in result["error"]
    assert snapshots.read(pkg) == index
    assert _get_json(base, "/api/info")["configuration"] == "Default"
    target.write_bytes(original)
    status, result = _post(base, "/api/configuration", {"configuration": "三輪"})
    assert status == 200 and result["configuration"] == "三輪"


def test_offline_switch_rejects_malformed_json(server):
    base, _pkg = server
    req = urllib.request.Request(base + "/api/configuration", data=b"{",
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req)
    assert err.value.code == 400
    assert "Invalid JSON" in json.loads(err.value.read())["error"]


def _joint(root, name):
    return next(j for j in root.findall("joint") if j.get("name") == name)


def _joints_yaml(pkg):
    return (pkg / "fingertip.joints.yaml").read_text(encoding="utf-8")


def _link(root, name):
    return next(l for l in root.findall("link") if l.get("name") == name)


def test_redetect_couplings_respects_export_fastener_rule(tmp_path):
    from test_loop_mimic import _parallelogram

    from sw2robot.editor import webserver
    from sw2robot.exporter.jointcfg import write_template
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.urdf_writer import write_urdf

    graph = _parallelogram()
    graph.save(str(tmp_path / "graph.json"))
    config = {"fastener": ["inlink"]}
    assert sum(bool(j.mimic) for j in build_model(graph).joints) == 2
    exported = build_model(graph, config=config)
    assert all(j.mimic is None for j in exported.joints)
    (tmp_path / "urdf").mkdir()
    write_urdf(exported, str(tmp_path / "urdf" / "t.urdf"))
    path = tmp_path / "t.joints.yaml"
    write_template(exported, str(path))
    with path.open("a", encoding="utf-8") as stream:
        stream.write("\nfastener: [inlink]\n")
    before = path.read_bytes()

    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{port}"
        assert _get_json(base, f"/api/open?path={tmp_path}")["mode"] == "cad"
        code, result = _post(base, "/api/redetect_couplings", {})
        assert code == 200, result
        assert result == {"detected": 0, "applied": [], "missed": []}
        assert path.read_bytes() == before
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


# --------------------------------------------------------------- set_mass_only
def test_set_mass_only_drops_geometry_in_working_urdf(server):
    """Toggling mass-only on a fixed child strips its visual/collision from the
    served URDF straight away (weight kept), and clears it back on toggle-off."""
    base, _pkg = server
    assert _link(_served_urdf(base), SCREW_LINK).find("visual") is not None

    code, r = _post(base, "/api/set_mass_only", {"link": SCREW_LINK, "on": True})
    assert code == 200 and r["applied"] is True
    scr = _link(_served_urdf(base), SCREW_LINK)
    assert scr.find("visual") is None and scr.find("collision") is None
    assert scr.find("inertial") is not None            # weight kept
    # /api/components reports it mass-only + parent_joint fixed (drives the UI)
    comp = _get_json(base, "/api/components")
    assert SCREW_LINK in comp["mass_only"]
    assert comp["links"][SCREW_LINK]["parent_joint"] == "fixed"

    code, r = _post(base, "/api/set_mass_only", {"link": SCREW_LINK, "on": False})
    assert code == 200 and r["applied"] is False
    assert _link(_served_urdf(base), SCREW_LINK).find("visual") is not None


# -------------------------------------------------------------- set_frame_only
def test_set_frame_only_exports_a_bare_frame_and_toggles_back(server):
    """The per-link geometry checkbox: OFF exports the link as a bare frame --
    no visual, no collision, no inertial -- while keeping it (and its joint) in
    the tree.  ON restores all three."""
    base, pkg = server
    before = _link(_served_urdf(base), TIP_LINK)
    assert before.find("visual") is not None
    assert before.find("inertial") is not None

    code, r = _post(base, "/api/set_frame_only", {"link": TIP_LINK, "on": True})
    assert code == 200 and r["on"] is True
    root = _served_urdf(base)
    tip = _link(root, TIP_LINK)
    assert tip.find("visual") is None and tip.find("collision") is None
    assert tip.find("inertial") is None          # unlike mass-only
    # the link and its joint stay in the tree (it still carries the axis)
    assert _joint(root, REV_JOINT).find("child").get("link") == TIP_LINK
    # parse, don't grep: the generated joints.yaml DOCUMENTS `frame_only:` in a
    # comment, so a substring check would pass without any list being written
    import yaml as _yaml
    assert _yaml.safe_load(_joints_yaml(pkg))["frame_only"] == [TIP_LINK]
    # /api/components reports it, which is what re-checks the box in the UI
    assert _get_json(base, "/api/components")["links"][TIP_LINK]["frame_only"]

    code, r = _post(base, "/api/set_frame_only", {"link": TIP_LINK, "on": False})
    assert code == 200 and r["on"] is False
    after = _link(_served_urdf(base), TIP_LINK)
    assert after.find("visual") is not None and after.find("inertial") is not None
    assert not (_yaml.safe_load(_joints_yaml(pkg)).get("frame_only") or [])
    assert not _get_json(base, "/api/components")["links"][TIP_LINK]["frame_only"]


# --------------------------------------------------------------- set_limits
def test_set_limits_reflected_without_rebuild(server):
    base, pkg = server
    # capture the link inertia before, to confirm the edit did NOT recompute it
    tip_inertia = next(l.find("inertial/inertia").attrib
                       for l in _served_urdf(base).findall("link")
                       if l.get("name") == TIP_LINK)

    code, r = _post(base, "/api/set_limits",
                    {"limits": [{"child": TIP_LINK, "lower": -0.3,
                                 "upper": 0.7, "continuous": False}]})
    assert code == 200 and r["applied"] == [TIP_LINK]

    lim = _joint(_served_urdf(base), REV_JOINT).find("limit")
    assert float(lim.get("lower")) == -0.3 and float(lim.get("upper")) == 0.7
    # inertia untouched -> the slow build() rebuild was skipped
    after_inertia = next(l.find("inertial/inertia").attrib
                         for l in _served_urdf(base).findall("link")
                         if l.get("name") == TIP_LINK)
    assert after_inertia == tip_inertia
    # joints.yaml persisted the limit (survives re-extract / undo)
    assert "-0.30000" in _joints_yaml(pkg) and "0.70000" in _joints_yaml(pkg)


def test_set_limits_then_undo(server):
    """Undo still works across the new instant edit: it restores joints.yaml and
    rebuilds, so the original limit comes back in the served URDF."""
    base, _pkg = server
    orig_lo = _joint(_served_urdf(base), REV_JOINT).find("limit").get("lower")

    _post(base, "/api/set_limits",
          {"limits": [{"child": TIP_LINK, "lower": -0.3, "upper": 0.7,
                       "continuous": False}]})
    assert float(_joint(_served_urdf(base), REV_JOINT)
                 .find("limit").get("lower")) == -0.3

    code, r = _post(base, "/api/undo", {})
    assert code == 200 and r.get("done") == "undo"
    assert _joint(_served_urdf(base), REV_JOINT).find("limit").get("lower") == orig_lo


# --------------------------------------------------------------- set_mimic
def test_mass_only_keeps_stripped_link_in_working_urdf(server):
    """CAD mode: marking a fixed child mass-only writes type: fixed + the
    mass_only: list and rebuilds.  The working URDF KEEPS the link (so it stays
    selectable in the tree) but with its geometry stripped; the export folds it."""
    base, pkg = server
    code, _ = _post(base, "/api/set_types",
                    {"changes": [{"child": SCREW_LINK, "type": "mass_only"}]})
    assert code == 200
    # reported to the front-end + persisted in joints.yaml
    assert SCREW_LINK in _get_json(base, "/api/components")["mass_only"]
    assert "mass_only:" in _joints_yaml(pkg)
    # working URDF: link present (selectable) but geometry dropped
    screw = next((l for l in _served_urdf(base).findall("link")
                  if l.get("name") == SCREW_LINK), None)
    assert screw is not None
    assert screw.find("visual") is None and screw.find("collision") is None
    # switching back to a real type restores the geometry and clears the flag
    code, _ = _post(base, "/api/set_types",
                    {"changes": [{"child": SCREW_LINK, "type": "fixed"}]})
    assert code == 200
    assert SCREW_LINK not in _get_json(base, "/api/components")["mass_only"]
    screw = next(l for l in _served_urdf(base).findall("link")
                 if l.get("name") == SCREW_LINK)
    assert screw.find("visual") is not None


def test_mass_only_folds_in_merged_view_matching_export(server):
    """CAD mode: the plain editor view keeps the mass-only link (selectable), but
    the "merge fixed" preview (?merged=1) folds it into its fixed parent -- so the
    preview matches what the ROS export produces instead of leaving a stray
    geometry-less link behind."""
    base, pkg = server
    code, _ = _post(base, "/api/set_types",
                    {"changes": [{"child": SCREW_LINK, "type": "mass_only"}]})
    assert code == 200
    # plain view: link + its fixed joint kept (so the joint row stays)
    plain = _served_urdf(base)
    assert SCREW_LINK in {l.get("name") for l in plain.findall("link")}
    assert FIXED_JOINT in {j.get("name") for j in plain.findall("joint")}
    # merged view: the mass-only link folds away (weight lumped into the parent)
    merged = ET.fromstring(_get(base, _get_json(base, "/api/info")["urdf"]
                                + "?merged=1"))
    assert SCREW_LINK not in {l.get("name") for l in merged.findall("link")}
    assert FIXED_JOINT not in {j.get("name") for j in merged.findall("joint")}


def test_variant_preview_urdf_is_rendered_in_memory(server):
    base, pkg = server
    before = sorted(p.name for p in (pkg / "urdf").iterdir())

    r = _get_json(base, "/api/collapsed_preview_urdf")
    assert r["ok"] is True and r["variant"] == "collapsed"
    assert r["urdf"].endswith(".collapsed.variant-preview.urdf")
    # served from memory: nothing is written beside the package's URDF
    assert sorted(p.name for p in (pkg / "urdf").iterdir()) == before

    preview = ET.fromstring(_get(base, r["urdf"]))
    normal = _served_urdf(base)
    assert preview.get("name") == "fingertip_collapsed"
    # the fingertip has no sub-assemblies: its variant is the same robot
    assert {l.get("name") for l in preview.findall("link")} == {
        l.get("name") for l in normal.findall("link")}
    assert {j.get("name") for j in preview.findall("joint")} == {
        j.get("name") for j in normal.findall("joint")}


def test_variant_preview_urdf_rejects_invalid_joints_yaml(server):
    base, pkg = server
    (pkg / "fingertip.joints.yaml").write_text(
        "joints: [unterminated\n", encoding="utf-8")

    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(base + "/api/collapsed_preview_urdf")

    assert caught.value.code == 400
    payload = json.loads(caught.value.read().decode("utf-8"))
    assert "invalid joints.yaml" in payload["error"]


def test_set_mimic_reflected_without_rebuild(server):
    base, pkg = server
    # make the fixed joint movable first (set_types still uses build() in CAD --
    # type changes can re-derive the axis), so it can drive a mimic
    code, _ = _post(base, "/api/set_types",
                    {"changes": [{"child": SCREW_LINK, "type": "revolute"}]})
    assert code == 200

    code, r = _post(base, "/api/set_mimic",
                    {"changes": [{"child": TIP_LINK, "master": FIXED_JOINT,
                                  "multiplier": 0.5, "offset": 0.1}]})
    assert code == 200 and r["applied"] == [TIP_LINK]
    mim = _joint(_served_urdf(base), REV_JOINT).find("mimic")
    assert mim is not None
    assert mim.get("joint") == FIXED_JOINT
    assert float(mim.get("multiplier")) == 0.5 and float(mim.get("offset")) == 0.1
    assert "mimic" in _joints_yaml(pkg)

    # unlink removes it again
    code, r = _post(base, "/api/set_mimic",
                    {"changes": [{"child": TIP_LINK, "clear": True}]})
    assert code == 200
    assert _joint(_served_urdf(base), REV_JOINT).find("mimic") is None


def test_joint_drives_are_read_from_the_urdf(tmp_path):
    from sw2robot.editor.webserver import _joint_drives_from_urdf
    (tmp_path / "r.urdf").write_text(
        '<robot name="r"><link name="a"/><link name="b"/>'
        '<joint name="j" type="revolute"><parent link="a"/><child link="b"/>'
        '<!-- sw2robot-drive: motor; turned by a motor (XL430_1) -->'
        '</joint></robot>', encoding="utf-8")
    assert _joint_drives_from_urdf(str(tmp_path), "r.urdf") == {
        "b": {"drive": "motor", "why": "turned by a motor (XL430_1)"}}


def test_set_limits_of_a_small_range_is_reported_applied(server):
    """joints.yaml keeps a range to five decimals, so a rebuilt URDF has
    0.17453 for an asked 0.1745329 (10 degrees).  The edit is reported as
    applied: the answer compares what the file can hold, not the unrounded
    value."""
    import math
    base, pkg = server
    ten = math.radians(10)
    code, r = _post(base, "/api/set_limits",
                    {"limits": [{"child": TIP_LINK, "lower": -ten,
                                 "upper": ten, "continuous": False}]})
    assert code == 200 and r["applied"] == [TIP_LINK], r
    lim = _joint(_served_urdf(base), REV_JOINT).find("limit")
    assert float(lim.get("lower")) == -0.17453
    assert float(lim.get("upper")) == 0.17453


def test_components_carry_the_build_report(server):
    """The editor shows what the last rebuild inferred on its own."""
    base, _pkg = server
    notes = _get_json(base, "/api/components")["build_report"]
    assert any(n["subject"] == SCREW_LINK and n["kind"] == "inferred"
               for n in notes), notes


@pytest.mark.parametrize("joint_type", ["planar", "floating"])
def test_cad_multi_dof_joint_round_trip(server, joint_type):
    import yaml

    from sw2robot.exporter.export import build

    base, pkg = server
    before = _joint(_served_urdf(base), REV_JOINT)
    code, response = _post(
        base, "/api/set_types",
        {"changes": [{"name": REV_JOINT, "child": TIP_LINK, "type": joint_type}]},
    )
    assert code == 200, response
    assert response["applied"], response
    assert any(row["type"] == joint_type and row["child"] == TIP_LINK
               for row in yaml.safe_load(_joints_yaml(pkg))["joints"])
    for rebuild in (False, True):
        if rebuild:
            build(str(pkg), config_path=str(pkg / "fingertip.joints.yaml"))
        joint = _joint(_served_urdf(base), REV_JOINT)
        assert joint.get("type") == joint_type
        assert joint.find("limit") is None
        if joint_type == "planar":
            normal = tuple(map(float, joint.find("axis").get("xyz").split()))
            expected = tuple(map(float, before.find("axis").get("xyz").split()))
            assert normal == pytest.approx(expected)
        else:
            assert joint.find("axis") is None


def test_multi_dof_ros_description_and_simulator_limits(server):
    from sw2robot.exporter.check import check_package
    from sw2robot.exporter.mjcf_export import write_mjcf_package
    from sw2robot.exporter.ros_export import build_ros_description

    base, pkg = server
    code, response = _post(
        base, "/api/set_types",
        {"changes": [
            {"name": REV_JOINT, "child": TIP_LINK, "type": "planar"},
            {"name": FIXED_JOINT, "child": SCREW_LINK, "type": "floating"},
        ]},
    )
    assert code == 200, response
    assert [a["name"] for a in response["applied"]] == [REV_JOINT, FIXED_JOINT]
    report = check_package(str(pkg), config_path=pkg / "fingertip.joints.yaml",
                           screw_check=False)
    assert {f["subjects"][0] for f in report["findings"]
            if f["code"] == "joint-scalar-control-unsupported"} == {
                REV_JOINT, FIXED_JOINT}

    files = dict(build_ros_description(str(pkg), "fingertip", ros_version=2))
    prefix = "fingertip_description/"
    root = ET.fromstring(files[prefix + "urdf/fingertip_description.urdf.xacro"])
    for name, kind in ((REV_JOINT, "planar"), (FIXED_JOINT, "floating")):
        assert any(j.get("name") == "${prefix}" + name and j.get("type") == kind
                   for j in root.iter("joint"))
        assert name.encode() not in files[prefix + "config/ros2_controllers.yaml"]
    assert b"/clock" in files[prefix + "config/ros_gz_bridge.yaml"]
    namespace = {}
    exec(files[prefix + "launch/gz_sim.launch.py"], namespace)
    with pytest.raises(RuntimeError, match=r"Gazebo.*(planar.*floating|floating.*planar)"):
        namespace["generate_launch_description"]()
    with pytest.raises(ValueError, match=r"MuJoCo.*(planar.*floating|floating.*planar)"):
        write_mjcf_package(str(pkg), "fingertip", str(pkg / "mjcf-test"))


def test_planar_mate_normal_and_flip_survive_rebuild(server):
    from test_classify_geo import O, X, coinc_planes, dup
    from test_expand import _edge

    from sw2robot.exporter.export import build
    from sw2robot.exporter.state import GraphState

    base, pkg = server
    graph_path = pkg / "graph.json"
    graph = GraphState.load(str(graph_path))
    index = next(i for i, edge in enumerate(graph.edges)
                 if {edge.a, edge.b} == {"fingertip_back-1", "fingertip_front-2"})
    edge = graph.edges[index]
    graph.edges[index] = _edge(edge.a, edge.b, dup(coinc_planes(O, X)))
    graph.save(str(graph_path))
    code, result = _post(
        base, "/api/set_types",
        {"changes": [{"name": REV_JOINT, "child": TIP_LINK, "type": "planar"}]},
    )
    assert code == 200, result
    assert [a["name"] for a in result["applied"]] == [REV_JOINT], result

    def normal():
        joint = _joint(_served_urdf(base), REV_JOINT)
        return tuple(map(float, joint.find("axis").get("xyz").split()))

    assert normal() == pytest.approx([1, 0, 0])
    code, result = _post(base, "/api/set_axis", {"joints": [REV_JOINT]})
    assert code == 200 and result["applied"] == [REV_JOINT], result
    assert normal() == pytest.approx([-1, 0, 0])
    build(str(pkg), config_path=str(pkg / "fingertip.joints.yaml"))
    assert normal() == pytest.approx([-1, 0, 0])

    code, result = _post(base, "/api/set_mimic", {
        "changes": [{"child": TIP_LINK, "master": FIXED_JOINT},
                    {"child": SCREW_LINK, "master": REV_JOINT}],
    })
    assert code == 200 and result["missed"] == [TIP_LINK, SCREW_LINK], result
    assert _joint(_served_urdf(base), REV_JOINT).find("mimic") is None


def _wait_collision_ready(base):
    import time

    deadline = time.monotonic() + 30
    while True:
        ready = _get_json(base, "/api/collision/init")
        if ready["ready"]:
            return ready
        assert not ready["error"], ready
        assert time.monotonic() < deadline, ready
        time.sleep(0.05)


@pytest.mark.parametrize("kind,dof", [("planar", 3), ("floating", 6)])
def test_live_collision_moves_multi_dof_after_type_edit(server, kind, dof):
    base, _ = server
    _wait_collision_ready(base)
    code, result = _post(
        base, "/api/set_types",
        {"changes": [{"name": REV_JOINT, "child": TIP_LINK, "type": kind}]},
    )
    assert code == 200, result
    assert [a["name"] for a in result["applied"]] == [REV_JOINT], result
    # the scalar model of the old URDF is not used for the new one
    code, result = _post(base, "/api/collision", {"angles": {REV_JOINT: 0.05}})
    assert code == 200 and result == {"ready": False}, result
    _wait_collision_ready(base)
    pose = [0.001 * (i + 1) for i in range(dof)]
    code, result = _post(base, "/api/collision", {
        "angles": {REV_JOINT: pose}, "link_poses": [TIP_LINK]})
    assert code == 200 and result["ready"] is True, result
    assert TIP_LINK in result["link_poses"]


def test_bulk_material_one_history_entry_and_exact_undo_redo(server):
    import yaml

    base, pkg = server
    path = pkg / "fingertip.joints.yaml"
    links = [TIP_LINK, SCREW_LINK]
    # Include a pre-existing mass override that changing density must undo.
    assert _post(base, "/api/set_masses", {"link": TIP_LINK, "mass": 0.42})[0] == 200
    before = path.read_bytes()
    depth = len(_get_json(base, "/api/history")["undo"])
    code, result = _post(base, "/api/set_material", {"links": links, "density": 1850})
    assert code == 200, result
    assert set(result["links"]) == set(links)
    after = path.read_bytes()
    densities = yaml.safe_load(after)["densities"]
    assert all(densities[link] == 1850 for link in links)
    assert len(_get_json(base, "/api/history")["undo"]) == depth + 1
    assert _post(base, "/api/undo", {})[0] == 200
    assert path.read_bytes() == before
    assert _post(base, "/api/redo", {})[0] == 200
    assert path.read_bytes() == after



@pytest.mark.parametrize("links", [[], "abc", [None], [""], {"a": 1}, [TIP_LINK, None]])
def test_bulk_material_bad_links_write_nothing(server, links):
    base, pkg = server
    path = pkg / "fingertip.joints.yaml"
    before = path.read_bytes()
    history = _get_json(base, "/api/history")
    assert _post(base, "/api/set_material", {"links": links, "density": 1850})[0] == 400
    assert path.read_bytes() == before
    assert _get_json(base, "/api/history") == history
