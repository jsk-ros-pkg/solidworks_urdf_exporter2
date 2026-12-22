"""Build-time sub-assembly expansion (_expand_subassemblies) on a synthetic
graph: a 'servo unit' sub-assembly whose horn turns inside, mounted on a
base plate.  Expansion must splice the children in, keep the internal
revolute, and re-attach the mounting mate to the owning child."""
import base64
import json
import socket
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

import numpy as np
import pytest
from test_classify_geo import O, Z, coinc_planes, conc, dup

from sw2robot.exporter.model import build_model, from_graph
from sw2robot.exporter.state import (
    ComponentState,
    CoordinateSystemState,
    GraphState,
    MateEdge,
    MateGeo,
    ReferenceAxisState,
    SubGraph,
)


def _comp(name, link, xyz=(0, 0, 0), sub=False, path=None):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(name=name, link_name=link, part_path=path,
                          is_subassembly=sub,
                          world=[float(x) for x in w.flatten()])


def _edge(a, b, mates_, owners_of=None):
    geos = []
    for m in mates_:
        g = MateGeo(**m)
        if owners_of:
            g.owners = [owners_of.get(i, "") for i in range(len(m["points"]))]
        geos.append(g)
    ax = None
    for m in mates_:
        if m["type"] == "CONCENTRIC":
            ax = (m["points"][0], m["dirs"][0])
            break
    return MateEdge(a=a, b=b, types=[m["type"] for m in mates_],
                    axis_point=ax[0] if ax else None,
                    axis_dir=ax[1] if ax else None, mates=geos)


def make_graph():
    # sub-assembly internals (local frame): case (grounded) + horn, hinge
    sub = SubGraph(
        components=[_comp("case-1", "case_1"),
                    _comp("horn-1", "horn_1", xyz=(0, 0, 0.02))],
        edges=[_edge("case-1", "horn-1",
                     dup(conc(O, Z), coinc_planes([0, 0, 0.02], Z)))],
        ground=["case-1"])
    # top level: plate + servo instance shifted +0.1 in x
    inst = _comp("servo-1", "servo_1", xyz=(0.1, 0, 0), sub=True,
                 path="X:/fake/servo_unit.SLDASM")
    plate = _comp("plate-1", "plate_1")
    # mounting mate: bolt pair into the CASE (owners point inside the sub)
    mount = _edge("plate-1", "servo-1",
                  dup(conc([0.11, 0, 0], Z), conc([0.09, 0, 0], Z),
                      coinc_planes([0.1, 0, 0], Z)))
    for g in mount.mates:
        g.owners = ["plate-1", "servo-1/case-1"]
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=[plate, inst], edges=[mount],
                      ground=["plate-1"],
                      subassemblies={"X:/fake/servo_unit.SLDASM": sub})


def make_coordinate_frame_graph():
    graph = make_graph()
    sub_frame = np.eye(4)
    sub_frame[:3, 3] = [0.0, 0.02, 0.03]
    top_frame = np.eye(4)
    top_frame[:3, :3] = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    top_frame[:3, 3] = [0.3, 0.4, 0.5]
    graph.coordinate_systems = [CoordinateSystemState(
        name="top_servo_frame",
        document_from_frame=[float(x) for x in top_frame.flatten()])]
    graph.reference_axes = [ReferenceAxisState(
        name="fl_hip",
        document_point=[0.3, 0.4, 0.5],
        document_direction=[0.0, -1.0, 0.0])]
    graph.subassemblies["X:/fake/servo_unit.SLDASM"].coordinate_systems = [
        CoordinateSystemState(
            name="servo_mount_frame",
            document_from_frame=[float(x) for x in sub_frame.flatten()])]
    return graph


def _free_port():
    s = socket.socket()
    s.bind(("", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _post_json(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _get_json(base, path):
    with urllib.request.urlopen(base + path) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def test_expand_splices_children():
    comps, adj, ground = from_graph(make_graph())
    names = {c.name for c in comps}
    assert names == {"plate-1", "servo-1/case-1", "servo-1/horn-1"}
    assert frozenset(("servo-1/case-1", "servo-1/horn-1")) in adj
    # mount re-attached to the owning child; the dead instance name must not
    # appear as an edge endpoint anywhere
    assert frozenset(("plate-1", "servo-1/case-1")) in adj
    assert not any("servo-1" in key for key in adj)


def test_expand_transforms_geometry():
    comps, adj, ground = from_graph(make_graph())
    horn = next(c for c in comps if c.name == "servo-1/horn-1")
    # local (0,0,0.02) + instance offset (0.1,0,0)
    assert np.allclose(horn.world[:3, 3], [0.1, 0, 0.02])
    rec = adj[frozenset(("servo-1/case-1", "servo-1/horn-1"))]
    p, d = rec["axis"]
    assert np.allclose(p, [0.1, 0, 0])      # hinge axis moved with instance
    assert np.allclose(d, [0, 0, 1])


def test_expanded_model_has_internal_revolute():
    model = build_model(make_graph())
    types = {j.name: j.jtype for j in model.joints}
    rev = [n for n, t in types.items() if t == "revolute"]
    assert len(rev) == 1 and "horn" in rev[0]
    fixed = [n for n, t in types.items() if t == "fixed"]
    assert len(fixed) == 1 and "case" in fixed[0]


def test_no_expand_override_keeps_instance():
    comps, adj, ground = from_graph(make_graph(), no_expand=["servo"])
    assert {c.name for c in comps} == {"plate-1", "servo-1"}


def test_no_expand_reuses_fully_expanded_directed_tree():
    cfg = {
        # This is the fully-expanded tree written by the rename/joints panel.
        # no_expand should collapse only the sub-assembly boundary, not discard
        # the saved tree and attach the preserved instance somewhere arbitrary.
        "base": "plate-1",
        "no_expand": ["servo"],
        "joints": [
            {"parent": "plate-1", "child": "servo-1/case-1",
             "type": "fixed"},
            {"parent": "servo-1/case-1", "child": "servo-1/horn-1",
             "type": "revolute"},
        ],
    }
    model = build_model(make_graph(), config=cfg)
    assert {c.name for c in model.components} == {"plate-1", "servo-1"}
    assert [(j.parent, j.child, j.jtype) for j in model.joints] == [
        ("plate_1", "servo_1", "fixed")
    ]


def test_no_expand_maps_expanded_base_hint_to_preserved_instance():
    cfg = {
        "base": "servo-1/case-1",
        "no_expand": ["servo"],
        "joints": [
            {"parent": "plate-1", "child": "servo-1/case-1",
             "type": "fixed"},
            {"parent": "servo-1/case-1", "child": "servo-1/horn-1",
             "type": "revolute"},
        ],
    }
    model = build_model(make_graph(), config=cfg)
    assert model.base_link == "servo_1"


def test_canonical_tree_payload_reports_subassembly_membership():
    from sw2robot.editor.webserver import _canonical_tree_payload

    payload = _canonical_tree_payload(
        make_graph(), "base: plate-1\nno_expand:\n- servo\n")
    link_names = {x["link_name"] for x in payload["links"]}
    assert "servo_1" not in link_names
    assert {"servo_1__case_1", "servo_1__horn_1"} <= link_names
    sub = payload["subassemblies"][0]
    assert sub["name"] == "servo-1"
    assert set(sub["member_links"]) == {"servo_1__case_1", "servo_1__horn_1"}
    assert {j["child"] for j in sub["internal_joints"]} == {"servo_1__horn_1"}
    assert {j["child"] for j in sub["boundary_joints"]} == {"servo_1__case_1"}


def test_canonical_tree_payload_keeps_directed_tree_edits():
    from sw2robot.editor.webserver import _canonical_tree_payload

    txt = """
base: plate-1
joints:
  - parent: plate-1
    child:  servo-1/case-1
    type:   fixed
  - parent: servo-1/case-1
    child:  servo-1/horn-1
    type:   fixed
"""
    sub = _canonical_tree_payload(make_graph(), txt)["subassemblies"][0]
    assert [(j["parent"], j["child"], j["type"])
            for j in sub["internal_joints"]] == [
        ("servo_1__case_1", "servo_1__horn_1", "fixed")]


def test_variant_preview_collapses_every_subassembly_by_default():
    from sw2robot.editor.webserver import _variant_preview

    payload = _variant_preview(make_graph(), "base: plate-1\n")["payload"]
    assert payload["variant"] == "collapsed"
    assert payload["variants"] == ["collapsed"]
    assert payload["canonical_counts"] == {"links": 3, "joints": 2}
    assert payload["preview_counts"] == {"links": 2, "joints": 1}
    assert [(r["link"], r["depth"], r["joint_type"], r["collapsed"])
            for r in payload["tree_rows"]] == [
        ("plate_1", 0, "root", False), ("servo_1", 1, "fixed", True)]
    sub = payload["collapsed_subassemblies"][0]
    assert (sub["name"], sub["link_name"], sub["override"]) == (
        "servo-1", "servo_1", "no_expand")
    assert sub["member_links"] == ["servo_1__case_1", "servo_1__horn_1"]
    assert sub["internal_joints"] == ["servo_1__case_1__servo_1__horn_1"]
    assert payload["validation"] == {"ok": True, "issue_count": 0,
                                     "issues": []}
    assert payload["collapse_plan"]["ready_for_urdf"] is True
    row = payload["subassemblies"][0]
    assert (row["override"], row["mode_source"], row["expanded"]) == (
        "no_expand", "default", False)


def test_variant_preview_uses_the_expanded_base_as_root():
    from sw2robot.editor.webserver import _variant_preview

    payload = _variant_preview(make_graph(), "base: servo-1/case-1\n")[
        "payload"]
    assert payload["base_link"] == "servo_1"
    frame = payload["frame_choices"][0]
    assert (frame["selected_frame_name"], frame["selection"]) == (
        "servo_1__case_1", "base_link")


def test_variant_preview_reports_errors_instead_of_failing():
    from sw2robot.editor.webserver import _variant_preview

    txt = """
base: plate-1
variants:
  collapsed:
    subassemblies: {gone-1: expand}
    links:
      servo_1:
        origin: {coordinate_system: missing}
    drop_joints: [missing_joint]
"""
    preview = _variant_preview(make_coordinate_frame_graph(), txt)
    codes = {i["code"] for i in preview["payload"]["validation"]["issues"]}
    assert codes == {"unknown_subassembly", "unknown_drop_joint"}
    assert preview["model"] is None
    assert preview["payload"]["collapse_plan"]["ready_for_urdf"] is False
    stale = [c for c in preview["payload"]["cycle_break_choices"]
             if c["stale"]]
    assert [c["selected_source_joint"] for c in stale] == ["missing_joint"]


def test_saving_a_variant_keeps_the_rest_of_the_file():
    from sw2robot.editor.webserver import (
        _parse_doc,
        _save_variant_yaml,
        _yaml_config,
    )
    from sw2robot.exporter.variant import parse_variant

    txt = ("# robot\nbase: plate-1\nvariants:\n  old:\n    default: auto\n"
           "no_expand:\n- servo\n# tail\n")
    spec = parse_variant("modules", {"subassemblies": {"Assembly #2-1":
                                                       "expand"}})
    doc = _parse_doc(txt)
    _save_variant_yaml(doc, "modules", spec, make_graph())
    out = doc.text
    assert out.startswith("# robot\nbase: plate-1\nvariants:\n")
    assert out.endswith("no_expand:\n- servo\n# tail\n")
    cfg = _yaml_config(out)
    assert cfg["variants"] == {
        "old": {"default": "auto"},
        "modules": {"subassemblies": {"Assembly #2-1": "expand"}}}
    assert cfg["no_expand"] == ["servo"]


def test_saving_a_variant_replaces_a_block_with_a_column0_comment():
    """A commented-out entry at column 0 inside ``variants:`` does not end
    the block: the whole block is replaced, so the edit is not lost under a
    duplicate key, and a comment above the next key stays with it."""
    from sw2robot.editor.webserver import (
        _parse_doc,
        _save_variant_yaml,
        _yaml_config,
    )
    from sw2robot.exporter.variant import parse_variant

    txt = ("base: plate-1\nvariants:\n  modules:\n    subassemblies:\n"
           "#      servo-1: auto\n      servo-1: no_expand\n"
           "# next key\nno_expand: []\n")
    spec = parse_variant("modules", {"subassemblies": {"servo-1": "expand"}})
    doc = _parse_doc(txt)
    _save_variant_yaml(doc, "modules", spec, make_graph())
    out = doc.text
    assert out.count("modules:") == 1
    assert out.endswith("# next key\nno_expand: []\n")
    assert _yaml_config(out)["variants"] == {
        "modules": {"subassemblies": {"servo-1": "expand"}}}


def test_saving_converts_the_deprecated_keys():
    from sw2robot.editor.webserver import (
        _parse_doc,
        _save_variant_yaml,
        _yaml_config,
    )
    from sw2robot.exporter.variant import LEGACY_KEYS, VariantSpec

    txt = ("base: plate-1\nsubassembly_modes:\n  servo-1: expand\n"
           "subassembly_cycle_break_joints:\n- a_joint\nno_expand: []\n")
    doc = _parse_doc(txt)
    _save_variant_yaml(doc, "other", VariantSpec("other"), make_graph())
    out = doc.text
    cfg = _yaml_config(out)
    assert not any(k in cfg for k in LEGACY_KEYS)
    assert cfg["variants"] == {
        "collapsed": {"subassemblies": {"servo-1": "expand"},
                      "drop_joints": ["a_joint"]},
        "other": {}}
    assert cfg["base"] == "plate-1" and cfg["no_expand"] == []


def test_variant_edits_never_change_the_normal_model(tmp_path):
    with _server(tmp_path, make_coordinate_frame_graph(),
                 "base: plate-1\nno_expand:\n- servo\n") as (base, yml):
        before = _normal_tree(make_coordinate_frame_graph(),
                              yml.read_text(encoding="utf-8"))
        for path, body in (
                ("/api/set_subassembly_mode",
                 {"name": "servo-1", "mode": "expand"}),
                ("/api/set_subassembly_mode",
                 {"name": "servo-1", "mode": "no_expand"}),
                ("/api/set_collapsed_preview_choices", {
                    "frames": [{"link": "servo_1",
                                "source": "top_level_coordinate_system",
                                "frame_name": "top_servo_frame"}],
                    "axes": [], "types": [{
                        "link": "servo_1", "type": "revolute",
                        "lower": -1, "upper": 1}]})):
            code, payload = _post_json(base, path, body)
            assert code == 200, payload
        after = _normal_tree(make_coordinate_frame_graph(),
                             yml.read_text(encoding="utf-8"))
        assert after == before


def test_variant_choices_apply_atomically_and_build(tmp_path):
    import yaml

    with _server(tmp_path, make_coordinate_frame_graph(),
                 "base: plate-1\n") as (base, yml):
        bad = {"frames": [{"link": "servo_1",
                           "source": "top_level_coordinate_system",
                           "frame_name": "top_servo_frame"}],
               "types": [{"link": "servo_1", "type": "ball"}]}
        code, payload = _post_json(
            base, "/api/set_collapsed_preview_choices", bad)
        assert code == 400 and "joint type must be one of" in payload["error"]
        assert yml.read_text(encoding="utf-8") == "base: plate-1\n"

        code, payload = _post_json(
            base, "/api/set_collapsed_preview_choices", {
                "frames": [{"link": "servo_1",
                            "source": "top_level_coordinate_system",
                            "frame_name": "top_servo_frame"}],
                "types": [{"link": "servo_1", "type": "revolute",
                           "lower": -0.5, "upper": 0.5}]})
        assert code == 200, payload
        assert (payload["frames_applied"], payload["types_applied"]) == (1, 1)
        # a revolute joint needs an axis: the plan says so
        assert [i["code"] for i in payload["validation"]["issues"]] == [
            "missing_axis"]
        axis = payload["joint_axis_choices"][0]
        assert axis["top_level_reference_axes"] == ["fl_hip"]
        code, payload = _post_json(
            base, "/api/set_collapsed_preview_choices", {"axes": [{
                "link": "servo_1", "source": "top_level_reference_axis",
                "axis_name": "fl_hip"}]})
        assert code == 200, payload
        assert payload["validation"]["ok"] is True
        assert yaml.safe_load(yml.read_text(encoding="utf-8"))[
            "variants"] == {"collapsed": {"links": {"servo_1": {
                "origin": {"coordinate_system": "top_servo_frame"},
                "joint": {"type": "revolute", "lower": -0.5, "upper": 0.5,
                          "axis_reference": "fl_hip"}}}}}

        # the preview robot is the variant, rendered in memory
        code, preview = _get_json(base, "/api/collapsed_preview_urdf")
        assert code == 200, preview
        assert preview["urdf"].endswith(".collapsed.variant-preview.urdf")
        urdf_dir = yml.parent / "urdf"
        assert sorted(p.name for p in urdf_dir.iterdir()) == ["t.urdf"]
        with urllib.request.urlopen(base + preview["urdf"]) as r:
            robot = ET.fromstring(r.read())
        joint = robot.find("joint")
        assert (joint.get("type"), joint.find("child").get("link")) == (
            "revolute", "servo_1")


@pytest.mark.parametrize("path, body, message", [
    ("/api/set_subassembly_mode", {"name": "nope-1", "mode": "expand"},
     "no CAD sub-assembly"),
    ("/api/set_subassembly_mode", {"name": "servo-1", "mode": "maybe"},
     "mode must be one of"),
    ("/api/set_subassembly_parent", {"link": "servo_1", "parent": "x"},
     "not a parent candidate"),
    ("/api/set_subassembly_origin_link",
     {"link": "servo_1", "origin_link": "plate_1"}, "not a origin_link"),
    ("/api/set_subassembly_driver_joint",
     {"link": "servo_1", "source_joint": "x"}, "not a boundary joint"),
    ("/api/set_subassembly_cycle_break", {"source_joint": "x"},
     "not a cycle-break candidate"),
    ("/api/set_collapsed_preview_choices",
     {"frames": [{"link": "servo_1"}, {"link": "servo_1"}]}, "duplicate"),
])
def test_variant_endpoints_reject_non_candidates(tmp_path, path, body,
                                                 message):
    with _server(tmp_path, make_graph(), "base: plate-1\n") as (base, yml):
        code, payload = _post_json(base, path, body)
        assert code == 400 and message in payload["error"], payload
        assert yml.read_text(encoding="utf-8") == "base: plate-1\n"


def test_origin_link_and_modes_round_trip(tmp_path):
    import yaml

    with _server(tmp_path, make_graph(), "base: plate-1\n") as (base, yml):
        code, payload = _post_json(
            base, "/api/set_subassembly_origin_link",
            {"link": "servo_1", "origin_link": "servo_1__horn_1"})
        assert code == 200, payload
        frame = payload["frame_choices"][0]
        assert (frame["configured_origin_link"], frame["selection"]) == (
            "servo_1__horn_1", "manual")
        code, payload = _post_json(
            base, "/api/set_subassembly_mode",
            {"name": "servo-1", "mode": "auto", "variant": "modules"})
        assert code == 200, payload
        assert payload["variants"] == ["collapsed", "modules"]
        # auto expands the moving servo: nothing is collapsed in "modules"
        assert payload["collapsed_subassemblies"] == []
        code, payload = _post_json(
            base, "/api/set_subassembly_origin_link",
            {"link": "servo_1", "origin_link": "auto"})
        assert code == 200, payload
        assert yaml.safe_load(yml.read_text(encoding="utf-8"))[
            "variants"] == {"collapsed": {},
                            "modules": {"subassemblies": {"servo-1": "auto"}}}


def test_legacy_keys_are_read_and_saved_as_a_variant(tmp_path):
    import yaml

    legacy = ("base: plate-1\nsubassembly_modes:\n  servo-1: no_expand\n"
              "subassembly_origin_links:\n  servo-1: servo_1__horn_1\n")
    with _server(tmp_path, make_graph(), legacy) as (base, yml):
        code, payload = _get_json(base, "/api/collapse_preview")
        assert code == 200, payload
        assert payload["frame_choices"][0]["configured_origin_link"] == \
            "servo_1__horn_1"
        code, payload = _post_json(
            base, "/api/set_subassembly_mode",
            {"name": "servo-1", "mode": "no_expand"})
        assert code == 200 and payload["changed"] is True
        cfg = yaml.safe_load(yml.read_text(encoding="utf-8"))
        assert set(cfg) == {"base", "variants"}
        assert cfg["variants"]["collapsed"] == {
            "subassemblies": {"servo-1": "no_expand"},
            "links": {"servo_1": {"origin": {"link": "servo_1__horn_1"}}}}


def test_invalid_joints_yaml_is_a_clear_error(tmp_path):
    with _server(tmp_path, make_graph(), "base: [\n") as (base, _yml):
        try:
            urllib.request.urlopen(base + "/api/collapse_preview")
        except urllib.error.HTTPError as e:
            assert e.code == 400
            assert "invalid joints.yaml" in json.loads(e.read())["error"]
        else:
            raise AssertionError("expected HTTP 400")


def test_variant_preview_cache_reuses_identical_input(tmp_path, monkeypatch):
    from sw2robot.editor import webserver
    from sw2robot.editor.server import variants

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "graph.json").write_text("{}", encoding="utf-8")
    yml = pkg / "robot.joints.yaml"
    calls = []

    def fake(_graph, txt, variant="", pkg_dir=None, urdf_rel=None):
        calls.append(txt)
        return {"payload": {"txt": txt}, "name": variant}

    monkeypatch.setattr(variants, "_variant_preview", fake)
    webserver._VARIANT_PREVIEW_CACHE.clear()
    for txt in ("base: a\n", "base: a\n", "base: b\n"):
        out = webserver._variant_preview_cached(str(pkg), object(), str(yml),
                                                txt)
        assert out["payload"] == {"txt": txt}
        out["payload"]["txt"] = "mutated"       # callers get their own copy
    assert calls == ["base: a\n", "base: b\n"]
    webserver._VARIANT_PREVIEW_CACHE.clear()


class _server:
    """The editor server on a package holding ``graph`` and joints.yaml
    ``txt``; yields ``(base URL, joints.yaml path)``."""

    def __init__(self, tmp_path, graph, txt):
        self.pkg = tmp_path / "pkg"
        (self.pkg / "urdf").mkdir(parents=True)
        (self.pkg / "urdf" / "t.urdf").write_text(
            '<robot name="t"><link name="base_link"/></robot>',
            encoding="utf-8")
        graph.save(self.pkg / "graph.json")
        self.yml = self.pkg / "t.joints.yaml"
        self.yml.write_text(txt, encoding="utf-8")

    def __enter__(self):
        from sw2robot.editor import webserver

        handler = webserver._Handler
        self.old = (handler.pkg_dir, handler.urdf_rel, handler.robot_name,
                    handler.root_dir)
        handler.pkg_dir = str(self.pkg)
        handler.urdf_rel = "urdf/t.urdf"
        handler.robot_name = "t"
        handler.root_dir = str(self.pkg)
        self.httpd, port = webserver._bind_free_port(handler, _free_port())
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever,
                         kwargs={"poll_interval": 0.01}, daemon=True).start()
        return f"http://127.0.0.1:{port}", self.yml

    def __exit__(self, *exc):
        from sw2robot.editor import webserver

        self.httpd.shutdown()
        self.httpd.server_close()
        handler = webserver._Handler
        (handler.pkg_dir, handler.urdf_rel, handler.robot_name,
         handler.root_dir) = self.old


def _normal_tree(graph, txt):
    import yaml

    model = build_model(graph, config=yaml.safe_load(txt))
    return (sorted(c.link_name for c in model.components),
            sorted((j.parent, j.child, j.jtype) for j in model.joints))


def test_rigid_subassembly_not_expanded():
    g = make_graph()
    # make the internals rigid: bolt pair instead of a hinge
    g.subassemblies["X:/fake/servo_unit.SLDASM"].edges = [
        _edge("case-1", "horn-1",
              dup(conc([0.005, 0, 0], Z), conc([-0.005, 0, 0], Z),
                  coinc_planes(O, Z)))]
    comps, adj, ground = from_graph(g)
    assert {c.name for c in comps} == {"plate-1", "servo-1"}


def test_old_graph_without_subassemblies_unchanged():
    g = make_graph()
    g.subassemblies = {}
    comps, adj, ground = from_graph(g)
    assert {c.name for c in comps} == {"plate-1", "servo-1"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def _conc_r(p, r, d=Z):
    m = conc(p, d)
    m["radii"] = [r, r]
    return m


def test_strict_small_radius_is_fastener():
    from sw2robot.exporter.model import classify_edge_geo
    jt, ax, note = classify_edge_geo(dup(_conc_r(O, 0.0011)), strict=True)
    assert jt == "fixed" and "fastener" in note


def test_strict_large_radius_stays_revolute():
    from sw2robot.exporter.model import classify_edge_geo
    jt, ax, note = classify_edge_geo(dup(_conc_r(O, 0.017)), strict=True)
    assert jt == "revolute"


def test_nonstrict_small_radius_unchanged():
    from sw2robot.exporter.model import classify_edge_geo
    jt, ax, note = classify_edge_geo(dup(_conc_r(O, 0.0011)), strict=False)
    assert jt == "revolute"   # top-level behaviour (feetech pins) unchanged


def test_nested_movable_triggers_parent_expansion():
    g = make_graph()
    sub = g.subassemblies["X:/fake/servo_unit.SLDASM"]
    # make the direct internals rigid...
    sub.edges = []
    sub.components[1].is_subassembly = True
    sub.components[1].part_path = "X:/fake/inner.SLDASM"
    # ...but give the nested grandchild a real hinge
    inner = SubGraph(
        components=[_comp("shaft-1", "shaft_1"),
                    _comp("wheel-1", "wheel_1")],
        edges=[_edge("shaft-1", "wheel-1",
                     dup(_conc_r(O, 0.01), coinc_planes(O, Z)))],
        ground=[])
    g.subassemblies["X:/fake/inner.SLDASM"] = inner
    comps, adj, ground = from_graph(g)
    names = {c.name for c in comps}
    assert "servo-1/horn-1/shaft-1" in names    # two levels expanded


def test_coaxial_duplicate_demoted_inside_instance():
    # servo unit: output bearing (r=10mm) + far-side flange (r=4mm) on the
    # SAME axis -> only the big one stays a joint
    g = make_graph()
    sub = g.subassemblies["X:/fake/servo_unit.SLDASM"]
    sub.components.append(_comp("flange-1", "flange_1", xyz=(0, 0, -0.01)))
    sub.edges = [
        _edge("case-1", "horn-1", dup(_conc_r(O, 0.010))),
        _edge("case-1", "flange-1", dup(_conc_r([0, 0, -0.01], 0.004))),
    ]
    model = build_model(g)
    rev = [j for j in model.joints if j.jtype == "revolute"]
    assert len(rev) == 1 and "horn" in rev[0].name
    notes = [j.geo_note or "" for j in model.joints if j.jtype == "fixed"]
    assert any("coaxial support bearing" in n for n in notes)


def test_flexible_instance_uses_deep_worlds():
    # flexible instance: the horn has TURNED 90deg about its own hinge axis
    # (motion along the joint DOF).  Expansion must adopt the as-posed world;
    # the hinge axis stays the same world line (a rotation maps its own axis
    # onto itself)
    g = make_graph()
    Rz = np.array([[0, -1, 0, 0], [1, 0, 0, 0],
                   [0, 0, 1, 0], [0, 0, 0, 1]], float)
    T_inst = np.eye(4); T_inst[:3, 3] = [0.1, 0, 0]
    local = np.eye(4); local[:3, 3] = [0, 0, 0.02]
    posed = T_inst @ Rz @ local
    g.deep_worlds = {"servo-1/horn-1": [float(x) for x in posed.flatten()]}
    comps, adj, ground = from_graph(g)
    horn = next(c for c in comps if c.name == "servo-1/horn-1")
    assert np.allclose(horn.world, posed)
    rec = adj[frozenset(("servo-1/case-1", "servo-1/horn-1"))]
    p, d = rec["axis"]
    assert np.allclose(np.abs(d), [0, 0, 1])       # axis still vertical
    assert np.allclose(p[:2], [0.1, 0])            # through the instance


def test_rigid_instance_keeps_composed_transform():
    g = make_graph()
    # deep world consistent with composed (instance offset 0.1x): no change
    Tw = np.eye(4); Tw[:3, 3] = [0.1, 0, 0.02]
    g.deep_worlds = {"servo-1/horn-1": [float(x) for x in Tw.flatten()]}
    comps, adj, ground = from_graph(g)
    horn = next(c for c in comps if c.name == "servo-1/horn-1")
    assert np.allclose(horn.world[:3, 3], [0.1, 0, 0.02])


def test_hidden_components_excluded():
    g = make_graph()
    g.hidden = ["servo-1/horn-1"]
    comps, adj, ground = from_graph(g)
    assert "servo-1/horn-1" not in {c.name for c in comps}
    g2 = make_graph()
    g2.hidden = ["plate-1"]
    comps2, _, _ = from_graph(g2)
    assert "plate-1" not in {c.name for c in comps2}


def test_exclude_applies_after_subassembly_expansion():
    # excluding a part that only exists AFTER sub-assembly expansion (what the
    # editor's Delete sends for a sub-assembly child) must remove it -- the
    # top-level exclude filter never sees it, so the post-expansion pass does.
    comps, adj, ground = from_graph(make_graph(), exclude=["servo-1/horn-1"])
    names = {c.name for c in comps}
    assert "servo-1/horn-1" not in names
    assert names == {"plate-1", "servo-1/case-1"}
    # the removed child no longer appears on any adjacency edge
    assert not any("horn-1" in n for key in adj for n in key)
    # a top-level exclude still works (regression guard)
    comps2, _, _ = from_graph(make_graph(), exclude=["plate-1"])
    assert "plate-1" not in {c.name for c in comps2}


def test_excluded_matches_component_or_link_name():
    # the editor's Delete may send the raw component name OR the sanitised link
    # name; both must match (they differ by '.'/'/'/'-' vs '_').  Real vial case.
    from sw2robot.exporter.model import _excluded
    from sw2robot.exporter.name_index import ExcludeList
    comp = "vial_phi30_all.SLDPRT-2/vial_phi30-1"
    link = "vial_phi30_all_SLDPRT_2__vial_phi30_1"
    full = {comp.lower(), link.lower()}

    def excl(*entries):
        return ExcludeList.of(entries, full)

    assert _excluded(comp, link, excl(link))          # link-name form
    assert _excluded(comp, link, excl(comp))          # component-name form
    assert not _excluded(comp, link, excl("unrelated"))
    assert not _excluded(comp, link,
                         excl("vial_phi30_all_sldprt_1__vial_phi30_1"))


def _numbered_graph():
    """Parts Foo-1 and Foo-10 ... Foo-12 on a plate, and two copies of a
    sub-assembly, Asm-1 and Asm-10, each holding Foo-1 and Foo-10."""
    sub = SubGraph(components=[_comp("Foo-1", "Foo_1"),
                               _comp("Foo-10", "Foo_10")],
                   ground=["Foo-1"])
    top = [_comp("plate-1", "plate_1")]
    top += [_comp(f"Foo-{i}", f"Foo_{i}") for i in (1, 10, 11, 12)]
    top += [_comp(n, n.replace("-", "_"), sub=True,
                  path="X:/fake/asm.SLDASM") for n in ("Asm-1", "Asm-10")]
    return GraphState(robot_name="t", source_assembly="t.SLDASM",
                      components=top, ground=["plate-1"],
                      subassemblies={"X:/fake/asm.SLDASM": sub})


def _kept(exclude):
    comps, _, _ = from_graph(_numbered_graph(), exclude=exclude,
                             expand=["Asm"])
    return {c.name for c in comps}


ALL_NUMBERED = {"plate-1", "Foo-1", "Foo-10", "Foo-11", "Foo-12",
                "Asm-1/Foo-1", "Asm-1/Foo-10", "Asm-10/Foo-1",
                "Asm-10/Foo-10"}


@pytest.mark.parametrize("entry, gone", [
    # the full name of an instance (what the editor's Delete writes) is
    # that instance only, never one whose name merely contains it
    ("Foo-1", {"Foo-1"}),
    ("foo-1", {"Foo-1"}),
    ("Foo_1", {"Foo-1"}),
    ("Asm-1/Foo-1", {"Asm-1/Foo-1"}),
    ("Asm_1__Foo_1", {"Asm-1/Foo-1"}),
    # a sub-assembly instance takes what lies inside it, not Asm-10's
    ("Asm-1", {"Asm-1/Foo-1", "Asm-1/Foo-10"}),
    ("Asm_1", {"Asm-1/Foo-1", "Asm-1/Foo-10"}),
    # any other entry keeps matching part of a name
    ("Foo", ALL_NUMBERED - {"plate-1"}),
    ("/Foo-1", {"Asm-1/Foo-1", "Asm-1/Foo-10", "Asm-10/Foo-1",
                "Asm-10/Foo-10"}),
])
def test_exclude_names_an_instance_exactly_else_part_of_a_name(entry, gone):
    assert _kept([entry]) == ALL_NUMBERED - gone


def test_snap_not_fooled_by_multi_mate_single_instance():
    # ONE cover mated to two boards: hole A on its origin axis (0mm), hole B
    # 20mm away -- legitimate design, must NOT be "corrected"
    import numpy as np

    from sw2robot.exporter.model import Component, _warn_unsolved_mates
    def comp(name, path, xyz):
        w = np.eye(4); w[:3, 3] = xyz
        return Component(name=name, link_name=name.replace("-", "_"),
                         part_path=path, is_subassembly=False,
                         world=w, fixed=False, dof=None)
    cover = comp("cover-1", "X:/cover.SLDPRT", (0, 0, 0))
    b1 = comp("board-1", "X:/board.SLDPRT", (0, 0, 0.01))
    b2 = comp("board-2", "X:/board.SLDPRT", (0.02, 0, 0.02))
    def edge(owner_pt):
        return {"types": ["CONCENTRIC"]*2,
                "axis": None,
                "mates": [{"type": "CONCENTRIC", "etypes": [4, 4],
                           "points": [list(owner_pt)]*2,
                           "dirs": [[0, 0, 1]]*2, "radii": [0.002]*2,
                           "owners": ["cover-1", ""]}]*2}
    adj = {frozenset(("cover-1", "board-1")): edge((0, 0, 0)),
           frozenset(("cover-1", "board-2")): edge((0.02, 0, 0))}
    flagged = _warn_unsolved_mates([cover, b1, b2], adj)
    assert "cover-1" not in flagged


def test_snap_still_fires_for_true_stale_sibling():
    import numpy as np

    from sw2robot.exporter.model import Component, _warn_unsolved_mates
    def comp(name, path, xyz):
        w = np.eye(4); w[:3, 3] = xyz
        return Component(name=name, link_name=name.replace("-", "_"),
                         part_path=path, is_subassembly=False,
                         world=w, fixed=False, dof=None)
    # two blades, each ONE mate; blade-2 sits 80mm off its axis
    bl1 = comp("blade-1", "X:/b.SLDPRT", (0.1, 0, 0))
    bl2 = comp("blade-2", "X:/b.SLDPRT", (0.18, 0.05, 0))
    arm1 = comp("arm-1", "X:/a.SLDPRT", (0.1, 0, 0))
    arm2 = comp("arm-2", "X:/a.SLDPRT", (0.1, 0.1, 0))
    def edge(owner, axis_pt):
        return {"types": ["CONCENTRIC"]*2, "axis": None,
                "mates": [{"type": "CONCENTRIC", "etypes": [4, 4],
                           "points": [list(axis_pt)]*2,
                           "dirs": [[0, 0, 1]]*2, "radii": [0.003]*2,
                           "owners": [owner, ""]}]*2}
    adj = {frozenset(("blade-1", "arm-1")): edge("blade-1", (0.1, 0, 0)),
           frozenset(("blade-2", "arm-2")): edge("blade-2", (0.1, 0.1, 0))}
    flagged = _warn_unsolved_mates([bl1, bl2, arm1, arm2], adj)
    assert "blade-2" in flagged and "blade-1" not in flagged


def _adj_rec(mates_):
    from sw2robot.exporter.model import _edge_rec
    return _edge_rec(_edge("a", "b", mates_))


def test_loop_locked_hinge_demoted():
    # A-B looks like a hinge, but A-C and B-C are HARD fixed -> the loop
    # locks the hinge (what SolidWorks drag shows)
    import numpy as np

    from sw2robot.exporter.model import Component, _auto_parent_map
    def comp(name, xyz):
        w = np.eye(4); w[:3, 3] = xyz
        return Component(name=name, link_name=name, part_path=None,
                         is_subassembly=False, world=w, fixed=False,
                         dof=None)
    A, B, C = comp("A", (0, 0, 0)), comp("B", (0.05, 0, 0)), comp("C", (0, 0.05, 0))
    hinge = dup(conc(O, Z), coinc_planes(O, Z))
    rigid = dup(conc([0.0, 0, 0], Z), conc([0.02, 0, 0], Z),
                coinc_planes(O, Z))     # bolt pattern: fully constrained
    from sw2robot.exporter.model import _edge_rec
    def rec(ms):
        e = _edge("x", "y", ms)
        return _edge_rec(e)
    adj = {frozenset(("A", "B")): rec(hinge),
           frozenset(("A", "C")): rec(rigid),
           frozenset(("B", "C")): rec(rigid)}
    parent_of, info = _auto_parent_map([A, B, C], adj, A)
    types = {k: v["type"] for k, v in info.items()}
    assert all(t == "fixed" for t in types.values())
    assert any("globally locked" in (v.get("note") or "")
               for v in info.values())


def test_loop_with_offset_fastener_also_locks():
    # the loop edge is a single small fastener on a DIFFERENT axis: two
    # non-collinear axes on one part -> SolidWorks drag cannot rotate it,
    # so the global solve demotes the hinge too
    import numpy as np

    from sw2robot.exporter.model import Component, _auto_parent_map
    def comp(name, xyz):
        w = np.eye(4); w[:3, 3] = xyz
        return Component(name=name, link_name=name, part_path=None,
                         is_subassembly=False, world=w, fixed=False,
                         dof=None)
    A, B, C = comp("A", (0, 0, 0)), comp("B", (0.05, 0, 0)), comp("C", (0, 0.05, 0))
    from sw2robot.exporter.model import _edge_rec
    def rec(ms, strict=False):
        r = _edge_rec(_edge("x", "y", ms))
        if strict: r["strict"] = True
        return r
    hinge = dup(conc(O, Z), coinc_planes(O, Z))
    rigid = dup(conc([0.0, 0, 0], Z), conc([0.02, 0, 0], Z),
                coinc_planes(O, Z))
    soft = rec(dup(_conc_r([0, 0.02, 0], 0.0012, d=[1, 0, 0])), strict=True)
    adj = {frozenset(("A", "B")): rec(hinge),
           frozenset(("A", "C")): rec(rigid),
           frozenset(("B", "C")): soft}
    parent_of, info = _auto_parent_map([A, B, C], adj, A)
    types = {k: v["type"] for k, v in info.items()}
    assert all(t == "fixed" for t in types.values())


def test_isolated_hinge_survives_global_solve():
    # a hinge with NO other path stays movable under the global solve
    import numpy as np

    from sw2robot.exporter.model import Component, _auto_parent_map
    def comp(name, xyz):
        w = np.eye(4); w[:3, 3] = xyz
        return Component(name=name, link_name=name, part_path=None,
                         is_subassembly=False, world=w, fixed=False,
                         dof=None)
    A, B = comp("A", (0, 0, 0)), comp("B", (0.05, 0, 0))
    from sw2robot.exporter.model import _edge_rec
    adj = {frozenset(("A", "B")):
           _edge_rec(_edge("x", "y", dup(conc(O, Z), coinc_planes(O, Z))))}
    parent_of, info = _auto_parent_map([A, B], adj, A)
    assert [v["type"] for v in info.values()] == ["revolute"]


def test_unmated_subassembly_hangs_from_its_fixed_child():
    """A hinge unit placed with Fix (no outside mates): the case fixed inside
    the unit stays put and the arm turns, even when the ARM sits nearer the
    origin -- hanging the unit from the arm would swing the case instead."""
    hcase = _comp("HCase-1", "HCase_1", xyz=(0.3, 0, 0))
    hcase.fixed = True
    arm = _comp("Arm-1", "Arm_1", xyz=(-0.25, 0, 0))
    hinge = [0.0, 0, 0]
    sub = SubGraph(
        components=[hcase, arm],
        edges=[_edge("HCase-1", "Arm-1",
                     dup(conc(hinge, Z), coinc_planes(hinge, Z)))],
        ground=[])
    base = _comp("base-1", "base_1", xyz=(0, 0, -0.5))
    base.fixed = True
    inst = _comp("Hinge-1", "Hinge_1", sub=True, path="X:/fake/hinge.SLDASM")
    inst.fixed = True
    graph = GraphState(robot_name="t", source_assembly="t.SLDASM",
                       components=[base, inst], edges=[], ground=["base-1"],
                       subassemblies={"X:/fake/hinge.SLDASM": sub})
    model = build_model(graph, base_hint="base_1")
    by_child = {j.child: j for j in model.joints}
    assert by_child["Hinge_1__HCase_1"].parent == "base_1"
    assert by_child["Hinge_1__HCase_1"].jtype == "fixed"
    assert by_child["Hinge_1__Arm_1"].parent == "Hinge_1__HCase_1"
    assert by_child["Hinge_1__Arm_1"].jtype == "revolute"


def test_mode_change_drops_the_settings_of_the_links_it_removes(tmp_path):
    """Expanding a collapsed module removes its link, and collapsing an
    expanded one removes its member links: their settings go with them
    instead of naming no link of the variant."""
    import yaml

    def variant(yml):
        return yaml.safe_load(yml.read_text(encoding="utf-8"))["variants"]

    with _server(tmp_path, make_coordinate_frame_graph(),
                 "base: plate-1\n") as (base, yml):
        code, payload = _post_json(
            base, "/api/set_collapsed_preview_choices", {
                "types": [{"link": "servo_1", "type": "revolute",
                           "lower": -1, "upper": 1}]})
        assert code == 200, payload
        assert "servo_1" in variant(yml)["collapsed"]["links"]

        code, payload = _post_json(base, "/api/set_subassembly_mode",
                                   {"name": "servo-1", "mode": "expand"})
        assert code == 200, payload
        assert "unknown_link" not in [
            i["code"] for i in payload["validation"]["issues"]]
        assert variant(yml) == {
            "collapsed": {"subassemblies": {"servo-1": "expand"}}}

        # the panel offers settings only for collapsed links; a member
        # link's setting comes from the joints.yaml
        yml.write_text(yaml.safe_dump({"base": "plate-1", "variants": {
            "collapsed": {"subassemblies": {"servo-1": "expand"},
                          "links": {"servo_1__horn_1": {"joint": {
                              "lower": -1, "upper": 1}}}}}}),
                       encoding="utf-8")
        code, payload = _post_json(base, "/api/set_subassembly_mode",
                                   {"name": "servo-1", "mode": "no_expand"})
        assert code == 200, payload
        assert "unknown_link" not in [
            i["code"] for i in payload["validation"]["issues"]]
        assert variant(yml) == {
            "collapsed": {"subassemblies": {"servo-1": "no_expand"}}}


def test_type_edit_keeps_limits_the_row_leaves_out(tmp_path):
    """The panel sends only type, lower and upper: effort and velocity
    written in the joints.yaml survive the edit, and an empty value sent
    still clears its limit."""
    import yaml

    txt = yaml.safe_dump({"base": "plate-1", "variants": {"collapsed": {
        "links": {"servo_1": {"joint": {
            "type": "revolute", "lower": -0.5, "upper": 0.5,
            "effort": 5.0, "velocity": 2.0}}}}}})
    with _server(tmp_path, make_coordinate_frame_graph(), txt) as (base, yml):
        code, payload = _post_json(
            base, "/api/set_collapsed_preview_choices", {
                "types": [{"link": "servo_1", "type": "revolute",
                           "lower": "-1", "upper": ""}]})
        assert code == 200, payload
        assert yaml.safe_load(yml.read_text(encoding="utf-8"))["variants"][
            "collapsed"]["links"]["servo_1"]["joint"] == {
                "type": "revolute", "lower": -1.0,
                "effort": 5.0, "velocity": 2.0}


def test_reference_axis_replaces_a_written_axis(tmp_path):
    """Picking a reference axis for a link whose joints.yaml gives ``axis:``
    replaces it, instead of saving both (which no longer parses and broke
    every later request)."""
    import yaml

    txt = yaml.safe_dump({"base": "plate-1", "variants": {"collapsed": {
        "links": {"servo_1": {"joint": {
            "type": "revolute", "lower": -1, "upper": 1,
            "axis": [0.0, 0.0, 1.0]}}}}}})
    with _server(tmp_path, make_coordinate_frame_graph(), txt) as (base, yml):
        code, payload = _post_json(
            base, "/api/set_collapsed_preview_choices", {"axes": [{
                "link": "servo_1", "source": "top_level_reference_axis",
                "axis_name": "fl_hip"}]})
        assert code == 200, payload
        joint = yaml.safe_load(yml.read_text(encoding="utf-8"))["variants"][
            "collapsed"]["links"]["servo_1"]["joint"]
        assert joint["axis_reference"] == "fl_hip" and "axis" not in joint
        with urllib.request.urlopen(base + "/api/subassemblies") as r:
            assert r.status == 200


def test_an_edit_whose_variant_does_not_parse_is_not_written(tmp_path,
                                                             monkeypatch):
    """Should an edit ever produce a variant that does not parse, it is
    refused before the joints.yaml is written."""
    from sw2robot.editor import webserver

    def both(spec, preview, row):
        joint = webserver._edit_link(spec, "servo_1").joint
        joint.axis, joint.axis_reference = [0.0, 0.0, 1.0], "fl_hip"

    monkeypatch.setitem(webserver._VARIANT_BATCH_EDITS, "axes", both)
    with _server(tmp_path, make_coordinate_frame_graph(),
                 "base: plate-1\n") as (base, yml):
        code, payload = _post_json(
            base, "/api/set_collapsed_preview_choices",
            {"axes": [{"link": "servo_1"}]})
        assert code == 400
        assert "not both" in payload["error"]


@pytest.mark.parametrize("value", ["nan", "-inf", "inf"])
def test_type_edit_refuses_a_limit_that_is_not_finite(tmp_path, value):
    with _server(tmp_path, make_coordinate_frame_graph(),
                 "base: plate-1\n") as (base, yml):
        code, payload = _post_json(
            base, "/api/set_collapsed_preview_choices", {
                "types": [{"link": "servo_1", "type": "revolute",
                           "lower": value, "upper": "1"}]})
        assert code == 400 and "finite" in payload["error"]
        assert yml.read_text(encoding="utf-8") == "base: plate-1\n"


def test_re_rooting_drops_the_settings_of_a_variant_root(tmp_path):
    """A link that becomes a variant's root has no parent or boundary joint:
    its settings, which the panel offers no row to clear, are dropped."""
    import yaml

    txt = yaml.safe_dump({"base": "plate-1", "variants": {"collapsed": {
        "links": {"servo_1": {"joint": {"type": "fixed"}}}}}})
    with _server(tmp_path, make_coordinate_frame_graph(), txt) as (base, yml):
        code, payload = _post_json(base, "/api/set_base",
                                   {"link": "servo_1__case_1"})
        assert code == 200, payload
        assert payload["variant_root_settings_dropped"] == [
            "collapsed: servo_1"]
        cfg = yaml.safe_load(yml.read_text(encoding="utf-8"))
        assert cfg["base"] == "servo_1__case_1"
        assert cfg["variants"] == {"collapsed": {}}
        with urllib.request.urlopen(base + "/api/subassemblies") as r:
            issues = json.loads(r.read())["validation"]["issues"]
        assert "root_link_joint" not in [i["code"] for i in issues]


def test_mate_less_child_moves_with_its_sub_assembly():
    # a wheel: the hub is fixed to the sub-assembly's frame, the roller is a
    # pattern instance with no mate; the wheel turns on the plate
    sub = SubGraph(
        components=[_comp("hub-1", "hub_1"),
                    _comp("roller-1", "roller_1", xyz=(0, 0.02, 0))],
        edges=[], ground=["hub-1"])
    inst = _comp("wheel-1", "wheel_1", xyz=(0.1, 0, 0), sub=True,
                 path="X:/fake/wheel.SLDASM")
    plate = _comp("plate-1", "plate_1")
    axle = _edge("plate-1", "wheel-1", dup(conc([0.1, 0, 0], Z)))
    for g in axle.mates:
        g.owners = ["plate-1", "wheel-1/hub-1"]
    graph = GraphState(robot_name="t", source_assembly="t.SLDASM",
                       components=[plate, inst], edges=[axle],
                       ground=["plate-1"],
                       subassemblies={"X:/fake/wheel.SLDASM": sub})
    model = build_model(graph, config={"expand": ["wheel"]})
    parent = {j.child: (j.parent, j.jtype) for j in model.joints}
    assert parent["wheel_1__roller_1"] == ("wheel_1__hub_1", "fixed")
    axle_joint = [j for j in model.joints
                  if {j.parent, j.child} == {"plate_1", "wheel_1__hub_1"}]
    assert [j.jtype for j in axle_joint] in (["revolute"], ["continuous"])


@pytest.mark.parametrize("hidden", [False, True])
def test_a_sub_assembly_with_no_loaded_part_is_kept_whole(hidden, capsys):
    # every part suppressed, or the referenced file missing: the extract
    # records no part (or only hidden ones), so there is nothing to expand
    parts = [_comp("board-1", "board_1")] if hidden else []
    sub = SubGraph(components=parts, edges=[], ground=[])
    inst = _comp("kit-1", "kit_1", xyz=(0.1, 0, 0), sub=True,
                 path="X:/fake/kit.SLDASM")
    plate = _comp("plate-1", "plate_1")
    graph = GraphState(robot_name="t", source_assembly="t.SLDASM",
                       components=[plate, inst], edges=[],
                       ground=["plate-1"],
                       hidden=["kit-1/board-1"] if hidden else [],
                       subassemblies={"X:/fake/kit.SLDASM": sub})
    model = build_model(graph, config={"expand": ["kit"]})
    assert {c.link_name for c in model.components} == {"plate_1", "kit_1"}
    assert "'kit-1' has no loaded parts" in capsys.readouterr().out


def test_an_axis_joint_replaces_the_mate_less_lock():
    from sw2robot.exporter.model import apply_reference_axis_overrides
    sub = SubGraph(
        components=[_comp("hub-1", "hub_1"),
                    _comp("flap-1", "flap_1", xyz=(0, 0.02, 0))],
        edges=[], ground=["hub-1"])
    inst = _comp("unit-1", "unit_1", sub=True, path="X:/fake/unit.SLDASM")
    plate = _comp("plate-1", "plate_1")
    graph = GraphState(robot_name="t", source_assembly="t.SLDASM",
                       components=[plate, inst], edges=[], ground=["plate-1"],
                       subassemblies={"X:/fake/unit.SLDASM": sub})
    comps, adj, _ = from_graph(graph, expand=["unit"])
    lock = frozenset(("unit-1/hub-1", "unit-1/flap-1"))
    assert adj[lock]["mate_less_lock"]
    axis = ReferenceAxisState(name="hinge", document_point=[0, 0.02, 0],
                              document_direction=[1, 0, 0])
    assert apply_reference_axis_overrides(
        comps, adj, [axis],
        [{"axis": "hinge", "parent": "plate-1", "child": "unit-1/flap-1"}]) == 1
    assert lock not in adj
    assert frozenset(("plate-1", "unit-1/flap-1")) in adj


def test_mate_less_child_locks_to_a_nested_frame_fixed_unit():
    # gripper: a servo with no mate inside, and a frame sub-assembly fixed to
    # the gripper's own frame; once both expand, the servo keeps its place
    # against the frame's own frame-fixed part
    frame = SubGraph(components=[_comp("bar-1", "bar_1")], edges=[],
                     ground=["bar-1"])
    gripper = SubGraph(
        components=[_comp("servo-1", "servo_1", xyz=(0, 0.02, 0)),
                    _comp("frame-1", "frame_1", sub=True,
                          path="X:/fake/frame.SLDASM")],
        edges=[], ground=["frame-1"])
    inst = _comp("grip-1", "grip_1", xyz=(0.1, 0, 0), sub=True,
                 path="X:/fake/gripper.SLDASM")
    graph = GraphState(robot_name="t", source_assembly="t.SLDASM",
                       components=[_comp("plate-1", "plate_1"), inst],
                       edges=[], ground=["plate-1"],
                       subassemblies={"X:/fake/gripper.SLDASM": gripper,
                                      "X:/fake/frame.SLDASM": frame})
    _, adj, _ = from_graph(graph, expand=["grip", "frame"])
    lock = adj[frozenset(("grip-1/frame-1/bar-1", "grip-1/servo-1"))]
    assert lock["types"] == ["LOCK"]


def test_mate_less_island_uses_another_frame_fixed_child():
    # two parts both fixed to the unit's frame: the one with no mate at all
    # keeps its place against the other, not against the robot's base
    # (SolidWorks' Fix on each, not the sub-assembly's ground list)
    arm, cap = _comp("arm-1", "arm_1"), _comp("cap-1", "cap_1", xyz=(0, 0.02, 0))
    arm.fixed = cap.fixed = True
    sub = SubGraph(components=[arm, cap], edges=[], ground=[])
    inst = _comp("unit-1", "unit_1", sub=True, path="X:/fake/unit.SLDASM")
    mount = _edge("plate-1", "unit-1", dup(conc([0, 0.02, 0], Z)))
    for g in mount.mates:
        g.owners = ["plate-1", "unit-1/cap-1"]
    graph = GraphState(robot_name="t", source_assembly="t.SLDASM",
                       components=[_comp("plate-1", "plate_1"), inst],
                       edges=[mount], ground=["plate-1"],
                       subassemblies={"X:/fake/unit.SLDASM": sub})
    _, adj, _ = from_graph(graph, expand=["unit"])
    assert adj[frozenset(("unit-1/arm-1", "unit-1/cap-1"))]["types"] \
        == ["LOCK"]


_SW2URDF_NS = ('xmlns:z="http://schemas.microsoft.com/2003/10/Serialization/" '
       'xmlns:i="http://www.w3.org/2001/XMLSchema-instance"')


def _sw2urdf_pids(*names):
    raw = (len(names) * 8 + 8).to_bytes(4, "little") \
        + len(names).to_bytes(4, "little")
    for name in names:
        raw += (b"\xff\xfe\xff" + bytes([len(name)])
                + name.encode("utf-16-le"))
    return base64.b64encode(raw).decode()


def _sw2urdf_link(name, pids, children=(), joint=None):
    """One <Link> of the add-in's payload.  ``joint`` is
    ``(name, type, axis_name, coordsys_name)`` (absent on the root)."""
    joint_xml = ""
    if joint:
        jname, jtype, axis, coordsys = joint
        joint_xml = f'''<URDFElement i:type="Joint">
          <Attributes>
            <Attribute z:Id="{name}1"><AttributeType>name</AttributeType><Value>{jname}</Value></Attribute>
            <Attribute z:Id="{name}2"><AttributeType>type</AttributeType><Value>{jtype}</Value></Attribute>
          </Attributes>
          <ChildElements/>
          <ElementName>joint</ElementName>
          <AxisName>{axis or ""}</AxisName>
          <CoordinateSystemName>{escape(coordsys or "")}</CoordinateSystemName>
          <NameAttribute z:Ref="{name}1"/>
          <TypeAttribute z:Ref="{name}2"/>
        </URDFElement>'''
    kids = "".join(children)
    return f'''<Link{"" if joint else " " + _SW2URDF_NS}>
  <Attributes>
    <Attribute><AttributeType>name</AttributeType><Value>{name}</Value></Attribute>
  </Attributes>
  <ChildElements>{joint_xml}</ChildElements>
  <ElementName>link</ElementName>
  <Children>{kids}</Children>
  <SWComponentPIDs><base64Binary>{_sw2urdf_pids(*pids)}</base64Binary></SWComponentPIDs>
</Link>'''


def test_variant_auto_collapses_authored_rigid_subassembly():
    from sw2robot.exporter.variant import build_variant

    graph = make_graph()
    sub = next(iter(graph.subassemblies.values()))
    sub.components.extend([
        _comp("bracket-1", "bracket_1", xyz=(0.1, 0, 0)),
        _comp("brace-1", "brace_1", xyz=(0.05, 0.02, 0)),
    ])
    sub.edges = [
        _edge("case-1", "horn-1",
              dup(_conc_r(O, 0.005), coinc_planes(O, Z))),
        _edge("bracket-1", "horn-1",
              dup(_conc_r([0.1, 0, 0], 0.005))),
        _edge("case-1", "brace-1",
              dup(_conc_r(O, 0.005), coinc_planes(O, Z))),
        _edge("bracket-1", "brace-1",
              dup(_conc_r([0.1, 0.04, 0], 0.005))),
    ]
    graph.sw2urdf_config_xml = _sw2urdf_link("base_link", ["plate-1@t"], children=[
        _sw2urdf_link("module", ["servo-1@t"],
              joint=("module_mount", "fixed", None, None)),
    ])
    config = {
        "sw2urdf_config": "require",
        "variants": {
            "automatic": {"default": "auto"},
            "collapsed": {"default": "no_expand"},
        },
    }

    _, collapsed = build_variant(graph, config, "collapsed")
    assert len(collapsed.groups) == 2

    model, plan = build_variant(graph, config, "automatic")

    assert model.joints
    assert {joint.jtype for joint in model.joints} == {"fixed"}
    assert plan.rows[0]["collapsed"], plan.rows[0]["reason"]
    # the SW2URDF link holds the instance, as in the normal build
    assert plan.rows[0]["reason"] == "one link (SW2URDF link)"
    assert plan.groups.keys() == collapsed.groups.keys()


def test_variant_auto_expands_a_moving_subassembly_whose_joints_are_set_fixed():
    """A joint row that makes a turning pair fixed does not make ``auto``
    keep the sub-assembly whole: ``auto`` follows what moves inside, as the
    normal build does."""
    from sw2robot.exporter.variant import build_variant

    config = {
        "base": "plate-1",
        "joints": [
            {"parent": "plate-1", "child": "servo-1/case-1",
             "type": "fixed"},
            {"parent": "servo-1/case-1", "child": "servo-1/horn-1",
             "type": "fixed"},
        ],
        "variants": {"automatic": {"default": "auto"}},
    }

    model, plan = build_variant(make_graph(), config, "automatic")

    assert {joint.jtype for joint in model.joints} == {"fixed"}
    row = plan.rows[0]
    assert not row["collapsed"], row["reason"]
    assert row["reason"] == "expanded (auto: moves inside)"
    assert row["movable"]


def _bolt(a, b, owner_b, point):
    """Two offset pins and a face: ``a`` fixed to part ``owner_b`` of ``b``."""
    x, y, z = point
    edge = _edge(a, b, dup(conc([x + 0.01, y, z], Z), conc([x - 0.01, y, z], Z),
                           coinc_planes(point, Z)))
    for g in edge.mates:
        g.owners = [a, owner_b]
    return edge


def make_held_rider_graph():
    """A sub-assembly an SW2URDF link holds next to a bracket, its case
    bolted to the bracket and its horn to a propeller that turns on that
    link: expanded, its two parts hang from different links."""
    graph = make_graph()
    graph.components += [_comp("bracket-1", "bracket_1", xyz=(0.1, 0.05, 0)),
                         _comp("prop-1", "prop_1", xyz=(0.1, 0, 0.05))]
    graph.edges = [
        _bolt("plate-1", "bracket-1", "bracket-1", [0.1, 0.05, 0]),
        _bolt("bracket-1", "servo-1", "servo-1/case-1", [0.1, 0.03, 0.01]),
        _bolt("prop-1", "servo-1", "servo-1/horn-1", [0.1, 0, 0.04]),
    ]
    frame = np.eye(4)
    frame[:3, 3] = (0.1, 0, 0.05)
    graph.coordinate_systems = [CoordinateSystemState(
        name="prop_frame",
        document_from_frame=[float(x) for x in frame.flatten()])]
    graph.reference_axes = [ReferenceAxisState(
        name="prop_axis", document_point=[0.1, 0, 0.05],
        document_direction=[0, 0, 1.0])]
    graph.sw2urdf_config_xml = _sw2urdf_link(
        "base_link", ["plate-1@t"], children=[
            _sw2urdf_link("module", ["bracket-1@t", "servo-1@t"],
                          joint=("module_mount", "fixed", None, None),
                          children=[_sw2urdf_link(
                              "prop", ["prop-1@t"],
                              joint=("prop_spin", "continuous", "prop_axis",
                                     "prop_frame"))]),
        ])
    return graph


def _tree(model):
    return ({c.link_name for c in model.components},
            {(j.parent, j.child, j.jtype) for j in model.joints})


def test_variant_keeps_an_sw2urdf_held_instance_whole_before_its_tree():
    """The model a variant collapses from keeps an instance the SW2URDF
    configuration holds whole, as the normal build does, so ``auto`` and
    ``no_expand`` do not have to fold parts that hang from different links;
    ``expand`` still expands it."""
    from sw2robot.exporter.variant import build_variant

    config = {
        "sw2urdf_config": "require",
        "variants": {
            "automatic": {"default": "auto"},
            "folded": {"default": "no_expand"},
            "open": {"default": "auto",
                     "subassemblies": {"servo-1": "expand"}},
        },
    }
    normal = build_model(make_held_rider_graph(), config=config)
    assert "servo-1" in normal.sw2urdf_hold
    assert "servo_1" in {c.link_name for c in normal.components}

    for name, reason in (("automatic", "one link (SW2URDF link)"),
                         ("folded", "one link (no_expand)")):
        model, plan = build_variant(make_held_rider_graph(), config, name)
        assert _tree(model) == _tree(normal), name
        assert plan.rows[0]["reason"] == reason

    model, plan = build_variant(make_held_rider_graph(), config, "open")
    links = {c.link_name for c in model.components}
    assert {"servo_1__case_1", "servo_1__horn_1"} <= links
    assert "servo_1" not in links
    assert not plan.rows[0]["collapsed"]
