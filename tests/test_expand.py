"""Build-time sub-assembly expansion (_expand_subassemblies) on a synthetic
graph: a 'servo unit' sub-assembly whose horn turns inside, mounted on a
base plate.  Expansion must splice the children in, keep the internal
revolute, and re-attach the mounting mate to the owning child."""
import json
import socket
import threading
import urllib.error
import urllib.request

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


def test_canonical_tree_payload_ignores_subassembly_modes():
    from sw2robot.editor.webserver import _canonical_tree_payload

    payload = _canonical_tree_payload(
        make_graph(),
        "base: plate-1\nno_expand:\n- servo\n"
        "subassembly_modes:\n  servo-1: no_expand\n")
    link_names = {x["link_name"] for x in payload["links"]}
    assert "servo_1" not in link_names
    assert {"servo_1__case_1", "servo_1__horn_1"} <= link_names

    sub = payload["subassemblies"][0]
    assert sub["name"] == "servo-1"
    assert set(sub["member_links"]) == {"servo_1__case_1",
                                        "servo_1__horn_1"}
    assert {j["child"] for j in sub["internal_joints"]} == {
        "servo_1__horn_1"}
    assert {j["child"] for j in sub["boundary_joints"]} == {
        "servo_1__case_1"}


def test_canonical_tree_payload_keeps_directed_tree_edits():
    from sw2robot.editor.webserver import _canonical_tree_payload

    txt = """
base: plate-1
no_expand:
- servo
joints:
  - parent: plate-1
    child:  servo-1/case-1
    type:   fixed
  - parent: servo-1/case-1
    child:  servo-1/horn-1
    type:   fixed
"""
    payload = _canonical_tree_payload(make_graph(), txt)
    sub = payload["subassemblies"][0]
    assert [(j["parent"], j["child"], j["type"])
            for j in sub["internal_joints"]] == [
        ("servo_1__case_1", "servo_1__horn_1", "fixed")
    ]


def test_collapse_preview_replaces_no_expand_subassembly_members():
    from sw2robot.editor.webserver import _collapse_preview_payload

    txt = "base: plate-1\nno_expand:\n- servo\n"
    payload = _collapse_preview_payload(make_graph(), txt)
    assert payload["canonical_counts"] == {"links": 3, "joints": 2}
    assert payload["preview_counts"] == {"links": 2, "joints": 1}
    assert {x["link_name"] for x in payload["links"]} == {
        "plate_1", "servo_1"}
    assert payload["collapsed_subassemblies"][0]["name"] == "servo-1"
    assert set(payload["collapsed_subassemblies"][0]["member_links"]) == {
        "servo_1__case_1", "servo_1__horn_1"}
    assert [(j["parent"], j["child"], j["type"])
            for j in payload["joints"]] == [
        ("plate_1", "servo_1", "fixed")
    ]
    assert [j["source_name"] for j in payload["dropped_internal_joints"]] == [
        "servo_1__case_1__servo_1__horn_1"
    ]
    assert [(r["link"], r["depth"], r["joint_type"], r["collapsed"])
            for r in payload["tree_rows"]] == [
        ("plate_1", 0, "root", False),
        ("servo_1", 1, "fixed", True),
    ]
    assert payload["tree_rows"][1]["member_links"] == [
        "servo_1__case_1", "servo_1__horn_1"]
    plan = payload["collapse_plan"]
    assert plan["ready_for_urdf"] is True
    assert plan["blocking_issue_count"] == 0
    assert len(plan["collapsed_subassemblies"]) == 1
    plan_sub = plan["collapsed_subassemblies"][0]
    assert {key: plan_sub[key] for key in (
        "name", "link", "member_links", "member_components",
        "selected_parent", "selected_origin_link",
    )} == {
        "name": "servo-1",
        "link": "servo_1",
        "member_links": ["servo_1__case_1", "servo_1__horn_1"],
        "member_components": ["servo-1/case-1", "servo-1/horn-1"],
        "selected_parent": "",
        "selected_origin_link": "",
    }
    assert plan_sub["selected_driver_joint"] == ""
    assert plan_sub["auto_driver_joint"] == "plate_1__servo_1"
    assert plan["link_replacements"] == [
        {"source_link": "servo_1__case_1", "collapsed_link": "servo_1"},
        {"source_link": "servo_1__horn_1", "collapsed_link": "servo_1"},
    ]
    assert [(j["source_joint"], j["decision"])
            for j in plan["dropped_joints"]] == [
        ("servo_1__case_1__servo_1__horn_1",
         "dropped_internal_to_collapsed_subassembly"),
    ]


def test_collapse_preview_uses_expanded_base_as_collapsed_origin():
    from sw2robot.editor.webserver import (
        _collapse_preview_payload,
        _set_subassembly_origin_link_yaml,
    )

    txt = """
base: servo-1/case-1
no_expand:
- servo
joints:
  - parent: plate-1
    child:  servo-1/case-1
    type:   fixed
  - parent: servo-1/case-1
    child:  servo-1/horn-1
    type:   revolute
"""
    payload = _collapse_preview_payload(make_graph(), txt)
    assert payload["base_link"] == "servo_1"

    collapsed = payload["collapsed_subassemblies"][0]
    assert collapsed["selected_origin_link"] == "servo_1__case_1"
    assert collapsed["selected_origin_source"] == "canonical_base"

    plan = payload["collapse_plan"]
    servo_link = next(l for l in plan["links"] if l["link"] == "servo_1")
    assert servo_link["selected_origin_link"] == "servo_1__case_1"
    assert servo_link["selected_origin_source"] == "canonical_base"

    txt = _set_subassembly_origin_link_yaml(
        txt, make_graph(), "servo-1", "servo_1__horn_1")
    payload = _collapse_preview_payload(make_graph(), txt)
    collapsed = payload["collapsed_subassemblies"][0]
    assert collapsed["configured_origin_link"] == "servo_1__horn_1"
    assert collapsed["selected_origin_link"] == "servo_1__case_1"
    assert collapsed["selected_origin_source"] == "canonical_base"


def test_collapse_preview_lists_subassembly_driver_joint_candidates():
    from sw2robot.editor.webserver import (
        _collapse_preview_payload,
        _collapsed_driver_joints,
        _set_collapsed_driver_joint_yaml,
    )

    graph = make_graph()
    txt = "base: plate-1\nno_expand:\n- servo\n"
    payload = _collapse_preview_payload(graph, txt)
    choices = payload["driver_joint_choices"]
    assert len(choices) == 1
    assert choices[0]["edge"] == "plate_1__servo_1"
    assert choices[0]["parent"] == "plate_1"
    assert choices[0]["child"] == "servo_1"
    assert choices[0]["auto_driver_joint"] == \
        "plate_1__servo_1"
    assert choices[0]["effective_driver_joint"] == "plate_1__servo_1"
    assert [(c["source_joint"], c["role"], c["type"],
             c["source_kind"])
            for c in choices[0]["candidates"]] == [
        ("plate_1__servo_1", "normal_exact_edge", "fixed", "normal"),
    ]

    txt = _set_collapsed_driver_joint_yaml(
        txt, "plate_1__servo_1", "plate_1__servo_1")
    assert _collapsed_driver_joints(txt) == {
        "plate_1__servo_1": "plate_1__servo_1"
    }
    payload = _collapse_preview_payload(graph, txt)
    assert payload["driver_joint_choices"][0]["selected_driver_joint"] == \
        "plate_1__servo_1"
    plan_joint = payload["collapse_plan"]["joints"][0]
    assert plan_joint["driver_source_joint"] == \
        "plate_1__servo_1"
    assert plan_joint["driver_type"] == "fixed"


def test_driver_joint_endpoints_validate_reset_and_save(tmp_path):
    from sw2robot.editor import webserver

    graph = make_graph()
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "urdf").mkdir()
    (pkg / "urdf" / "t.urdf").write_text("""
<robot name="t">
  <link name="plate_1"/>
  <link name="servo_1"/>
  <joint name="plate_1__servo_1" type="fixed">
    <parent link="plate_1"/><child link="servo_1"/>
  </joint>
</robot>
""", encoding="utf-8")
    graph.save(pkg / "graph.json")
    yml = pkg / "t.joints.yaml"
    yml.write_text("""
base: plate-1
no_expand:
- servo
subassembly_driver_joints:
  servo-1: removed_joint
""", encoding="utf-8")

    old_state = (
        webserver._Handler.pkg_dir,
        webserver._Handler.urdf_rel,
        webserver._Handler.robot_name,
        webserver._Handler.root_dir,
    )
    webserver._Handler.pkg_dir = str(pkg)
    webserver._Handler.urdf_rel = "urdf/t.urdf"
    webserver._Handler.robot_name = "t"
    webserver._Handler.root_dir = str(pkg)
    httpd, port = webserver._bind_free_port(
        webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        code, payload = _get_json(base, "/api/collapse_preview")
        assert code == 200, payload
        choice = payload["driver_joint_choices"][0]
        assert choice["selected_driver_joint"] == "removed_joint"
        assert choice["effective_driver_joint"] == ""
        assert choice["requires_explicit_selection"] is True
        assert "driver_source_joint" not in \
            payload["collapse_plan"]["joints"][0]
        stale = next(c for c in choice["candidates"]
                     if c["source_joint"] == "removed_joint")
        assert stale["role"] == "stale"

        code, payload = _post_json(
            base, "/api/set_subassembly_driver_joint",
            {"name": "servo-1", "source_joint": "not_a_candidate"})
        assert code == 400
        assert "not a driver joint candidate" in payload["error"]

        code, payload = _post_json(
            base, "/api/set_subassembly_driver_joint",
            {"name": "servo-1", "source_joint": "auto"})
        assert code == 200
        assert payload["source_joint"] == ""
        assert webserver._subassembly_driver_joints(
            yml.read_text(encoding="utf-8")) == {}

        selected = "plate_1__servo_1"
        code, payload = _post_json(
            base, "/api/set_collapsed_driver_joint",
            {"edge": "plate_1__servo_1", "source_joint": selected})
        assert code == 200, payload
        assert payload["source_joint"] == selected
        assert webserver._collapsed_driver_joints(
            yml.read_text(encoding="utf-8")) == {
                "plate_1__servo_1": selected}
    finally:
        httpd.shutdown()
        httpd.server_close()
        (
            webserver._Handler.pkg_dir,
            webserver._Handler.urdf_rel,
            webserver._Handler.robot_name,
            webserver._Handler.root_dir,
        ) = old_state
def test_collapse_driver_joint_choices_are_unique_per_edge():
    from sw2robot.editor.webserver import (
        _collapse_driver_joint_choices,
        _collapse_plan_payload,
    )

    joints = [
        {"name": "parent__sub", "parent": "parent", "child": "sub",
         "type": "fixed", "source_name": "parent__sub__a",
         "decision": "kept_boundary"},
        {"name": "parent__sub", "parent": "parent", "child": "sub",
         "type": "fixed", "source_name": "parent__sub__b",
         "decision": "kept_boundary"},
    ]
    current = [
        {"name": "parent__sub", "parent": "parent", "child": "sub",
         "type": "revolute"},
    ]
    collapsed = [{
        "name": "sub-1",
        "link_name": "sub",
        "member_links": ["sub__a", "sub__b"],
    }]
    choices = _collapse_driver_joint_choices(
        joints, current, collapsed, {"sub__a": "sub", "sub__b": "sub"},
        {}, {})
    assert len(choices) == 1
    assert choices[0]["edge"] == "parent__sub"
    assert choices[0]["auto_driver_joint"] == "parent__sub"

    plan = _collapse_plan_payload(
        "parent",
        [{"link_name": "parent"},
         {"link_name": "sub", "collapsed": True,
          "member_links": ["sub__a", "sub__b"]}],
        joints, collapsed, {"sub__a": "sub", "sub__b": "sub"},
        [], [], [], {"issues": []}, choices)
    assert [(row["parent"], row["child"]) for row in plan["joints"]] == [
        ("parent", "sub")]
    duplicate = next(
        row for row in plan["dropped_joints"]
        if row["decision"] == "dropped_duplicate_boundary")
    assert duplicate["source_joint"] == "parent__sub__b"


def test_collapse_preview_drops_duplicate_boundary_edges():
    from sw2robot.editor.webserver import _collapse_preview_payload

    payload = _collapse_preview_payload(
        make_coordinate_frame_graph(), """
base: plate-1
no_expand:
- servo
subassembly_frame_sources:
  servo-1: top_level_coordinate_system
subassembly_frame_names:
  servo-1: top_servo_frame
joints:
  - parent: plate-1
    child:  servo-1/case-1
    type:   fixed
  - parent: plate-1
    child:  servo-1/horn-1
    type:   fixed
""")

    plan = payload["collapse_plan"]
    assert [(row["parent"], row["child"]) for row in plan["joints"]] == [
        ("plate_1", "servo_1")]
    assert payload["preview_counts"] == {"links": 2, "joints": 1}
    duplicates = [
        row for row in plan["dropped_joints"]
        if row["decision"] == "dropped_duplicate_boundary"]
    assert len(duplicates) == 1
    assert plan["ready_for_urdf"] is True


def test_collapse_driver_joint_fuzzy_matches_require_explicit_selection():
    from sw2robot.editor.webserver import (
        _collapse_driver_joint_choices,
        _collapse_plan_payload,
    )

    boundary = {
        "name": "base__sub", "parent": "base", "child": "sub",
        "type": "fixed", "source_name": "cad_boundary",
        "decision": "kept_boundary",
    }
    current = [
        {"name": "base__motor__sub__hinge", "parent": "base_mount",
         "child": "sub_link", "type": "revolute"},
        {"name": "baseframe__subframe", "parent": "baseframe",
         "child": "subframe", "type": "revolute"},
    ]
    collapsed = [{
        "name": "sub-1", "link_name": "sub", "member_links": ["sub__part"],
    }]
    choices = _collapse_driver_joint_choices(
        [boundary], current, collapsed, {"sub__part": "sub"}, {}, {})

    assert [c["source_joint"] for c in choices[0]["candidates"]] == [
        "base__motor__sub__hinge"]
    assert choices[0]["auto_driver_joint"] == ""
    assert choices[0]["effective_driver_joint"] == ""
    assert choices[0]["requires_explicit_selection"] is True

    plan = _collapse_plan_payload(
        "base",
        [{"link_name": "base"},
         {"link_name": "sub", "collapsed": True,
          "member_links": ["sub__part"]}],
        [boundary], collapsed, {"sub__part": "sub"}, [], [], [],
        {"issue_count": 0}, choices)
    assert "driver_source_joint" not in plan["joints"][0]


def test_collapse_driver_joint_fuzzy_match_applies_after_user_selection():
    from sw2robot.editor.webserver import (
        _collapse_driver_joint_choices,
        _collapse_plan_payload,
    )

    boundary = {
        "name": "base__sub", "parent": "base", "child": "sub",
        "type": "fixed", "source_name": "cad_boundary",
        "decision": "kept_boundary",
    }
    selected = "base__motor__sub__hinge"
    collapsed = [{
        "name": "sub-1", "link_name": "sub", "member_links": ["sub__part"],
    }]
    choices = _collapse_driver_joint_choices(
        [boundary], [{"name": selected, "parent": "base_mount",
                     "child": "sub_link", "type": "revolute"}],
        collapsed, {"sub__part": "sub"}, {"base__sub": selected}, {})

    assert choices[0]["selected_driver_joint"] == selected
    assert choices[0]["effective_driver_joint"] == selected
    assert choices[0]["requires_explicit_selection"] is False
    plan = _collapse_plan_payload(
        "base",
        [{"link_name": "base"},
         {"link_name": "sub", "collapsed": True,
          "member_links": ["sub__part"]}],
        [boundary], collapsed, {"sub__part": "sub"}, [], [], [],
        {"issue_count": 0}, choices)
    assert plan["joints"][0]["driver_source_joint"] == selected


def test_collapse_preview_keeps_expanded_override():
    from sw2robot.editor.webserver import _collapse_preview_payload

    txt = "base: plate-1\nexpand:\n- servo\n"
    payload = _collapse_preview_payload(make_graph(), txt)
    assert payload["collapsed_subassemblies"] == []
    assert payload["preview_counts"] == payload["canonical_counts"]
    assert [(r["link"], r["depth"], r["joint_type"], r["collapsed"])
            for r in payload["tree_rows"]] == [
        ("plate_1", 0, "root", False),
        ("servo_1__case_1", 1, "fixed", False),
        ("servo_1__horn_1", 2, "revolute", False),
    ]


def test_collapse_preview_applies_subassembly_parent_override():
    from sw2robot.editor.webserver import (
        _collapse_preview_payload,
        _set_subassembly_origin_link_yaml,
        _set_subassembly_parent_override_yaml,
        _tree_rows_from_collapse_plan,
    )

    graph = make_graph()
    graph.components.append(_comp("bracket-1", "bracket_1", xyz=(0, 0.1, 0)))
    txt = """
base: plate-1
no_expand:
- servo
joints:
  - parent: plate-1
    child:  servo-1/case-1
    type:   fixed
  - parent: bracket-1
    child:  servo-1/horn-1
    type:   fixed
  - parent: plate-1
    child:  bracket-1
    type:   fixed
"""
    payload = _collapse_preview_payload(graph, txt)
    choices = payload["parent_choices"]
    assert choices[0]["subassembly"] == "servo-1"
    assert [p["link"] for p in choices[0]["parents"]] == [
        "bracket_1", "plate_1"]
    assert {
        i["code"] for i in payload["validation"]["issues"]
    } >= {"multiple_parents", "multiple_boundary_parents",
          "disconnected_members"}

    txt = _set_subassembly_parent_override_yaml(
        txt, graph, "servo-1", "bracket_1")
    payload = _collapse_preview_payload(graph, txt)
    assert payload["parent_choices"][0]["selected_parent"] == "bracket_1"
    assert [(j["parent"], j["child"]) for j in payload["joints"]] == [
        ("bracket_1", "servo_1"),
        ("plate_1", "bracket_1"),
    ]
    assert "multiple_boundary_parents" not in {
        i["code"] for i in payload["validation"]["issues"]
    }
    plan = payload["collapse_plan"]
    assert plan["version"] == 1
    assert plan["base_link"] == payload["base_link"]
    assert plan["ready_for_urdf"] is False
    assert plan["blocking_issue_count"] == 1
    servo_link = next(l for l in plan["links"] if l["link"] == "servo_1")
    assert servo_link["kind"] == "collapsed_subassembly"
    assert servo_link["source_subassembly"] == "servo-1"
    assert servo_link["selected_parent"] == "bracket_1"
    assert servo_link["member_links"] == [
        "servo_1__case_1", "servo_1__horn_1"]
    assert [(j["parent"], j["child"], j["source_joint"], j["decision"])
            for j in plan["joints"]] == [
        ("bracket_1", "servo_1", "bracket_1__servo_1__horn_1",
         "kept_boundary"),
        ("plate_1", "bracket_1", "plate_1__bracket_1",
         "kept_expanded"),
    ]
    assert [(j["source_joint"], j["decision"])
            for j in plan["dropped_joints"]] == [
        ("plate_1__servo_1__case_1", "dropped_parent_override")
    ]
    assert payload["tree_rows"] == _tree_rows_from_collapse_plan(plan)
    assert payload["group_choices"][0]["subassembly"] == "servo-1"
    assert [g["origin_link"] for g in payload["group_choices"][0]["groups"]] == [
        "servo_1__case_1", "servo_1__horn_1"]
    assert "disconnected_members" in {
        i["code"] for i in payload["validation"]["issues"]
    }

    txt = _set_subassembly_origin_link_yaml(
        txt, graph, "servo-1", "servo_1__horn_1")
    payload = _collapse_preview_payload(graph, txt)
    assert payload["group_choices"][0]["selected_origin_link"] == \
        "servo_1__horn_1"
    anchored = next(
        i for i in payload["validation"]["issues"]
        if i["code"] == "disconnected_members")
    assert anchored["severity"] == "info"
    assert anchored["origin_link"] == "servo_1__horn_1"
    plan = payload["collapse_plan"]
    assert plan["ready_for_urdf"] is True
    assert plan["blocking_issue_count"] == 0


def test_collapse_preview_reports_stale_subassembly_origin_link():
    from sw2robot.editor.webserver import _collapse_preview_payload

    txt = """
base: plate-1
no_expand:
- servo
subassembly_origin_links:
  servo-1: missing_link
"""
    payload = _collapse_preview_payload(make_graph(), txt)
    choices = payload["group_choices"]
    assert choices[0]["subassembly"] == "servo-1"
    assert choices[0]["selected_origin_link"] == ""
    assert choices[0]["stale_origin_link"] == "missing_link"
    assert payload["collapsed_subassemblies"][0]["selected_origin_link"] == ""
    assert payload["collapsed_subassemblies"][0]["stale_origin_link"] == \
        "missing_link"
    issue = next(
        i for i in payload["validation"]["issues"]
        if i["code"] == "invalid_origin_link")
    assert issue["origin_link"] == "missing_link"


def test_collapse_preview_resolves_all_three_coordinate_frame_options():
    from sw2robot.editor.webserver import _collapse_preview_payload

    graph = make_coordinate_frame_graph()
    base_txt = "base: plate-1\nno_expand:\n- servo\n"

    representative = _collapse_preview_payload(graph, base_txt)
    choice = representative["frame_choices"][0]
    assert choice["selected_frame_source"] == "origin_link"
    assert choice["selected_frame_name"] == "servo_1__case_1"
    assert choice["selection"] == "auto"
    assert choice["resolved"] is True
    representative_T = np.asarray(
        choice["selected_frame_transform"]).reshape(4, 4)
    assert np.allclose(representative_T[:3, 3], [0.1, 0.0, 0.0])

    subassembly_txt = base_txt + """
subassembly_frame_sources:
  servo-1: subassembly_coordinate_system
subassembly_frame_names:
  servo-1: servo_mount_frame
"""
    subassembly = _collapse_preview_payload(graph, subassembly_txt)
    choice = subassembly["frame_choices"][0]
    assert choice["selected_frame_source"] == \
        "subassembly_coordinate_system"
    assert choice["selected_frame_name"] == "servo_mount_frame"
    subassembly_T = np.asarray(
        choice["selected_frame_transform"]).reshape(4, 4)
    assert np.allclose(subassembly_T[:3, 3], [0.1, 0.02, 0.03])

    top_txt = base_txt + """
subassembly_frame_sources:
  servo-1: top_level_coordinate_system
subassembly_frame_names:
  servo-1: top_servo_frame
"""
    top = _collapse_preview_payload(graph, top_txt)
    choice = top["frame_choices"][0]
    assert choice["selected_frame_source"] == "top_level_coordinate_system"
    assert choice["selected_frame_name"] == "top_servo_frame"
    top_T = np.asarray(choice["selected_frame_transform"]).reshape(4, 4)
    assert np.allclose(top_T[:3, 3], [0.3, 0.4, 0.5])
    assert np.allclose(top_T[:3, :3], np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ]))
    plan_link = next(
        row for row in top["collapse_plan"]["links"]
        if row["link"] == "servo_1")
    assert plan_link["configured_frame_source"] == \
        "top_level_coordinate_system"
    assert plan_link["selected_frame_name"] == "top_servo_frame"
    assert plan_link["selected_frame_transform"] == \
        choice["selected_frame_transform"]


def test_collapse_frame_choices_reuse_normal_root_transform():
    from sw2robot.editor.webserver import _collapse_frame_choices

    graph = make_coordinate_frame_graph()
    instance = next(c for c in graph.components if c.name == "servo-1")
    cad_from_subassembly = np.eye(4)
    cad_from_subassembly[:3, :3] = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    cad_from_subassembly[:3, 3] = [0.8, -0.4, 0.2]
    instance.world = [float(x) for x in cad_from_subassembly.flatten()]

    normal_root_from_cad = np.eye(4)
    normal_root_from_cad[:3, :3] = np.array([
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
    ])
    normal_root_from_cad[:3, 3] = [0.3, 0.1, -0.2]
    canonical = {
        "root_from_cad": [
            float(x) for x in normal_root_from_cad.flatten()],
        "link_frames": {},
    }
    collapsed = [{
        "name": "servo-1",
        "link_name": "servo_1",
        "member_links": ["servo_1__case_1"],
    }]

    local_choice = _collapse_frame_choices(
        graph, collapsed, canonical,
        {"servo-1": "subassembly_coordinate_system"},
        {"servo-1": "servo_mount_frame"},
    )[0]
    local_frame = graph.subassemblies[
        instance.part_path].coordinate_systems[0].document_from_frame_matrix()
    assert np.asarray(local_choice["selected_frame_transform"]).reshape(
        4, 4) == pytest.approx(
            normal_root_from_cad @ cad_from_subassembly @ local_frame)

    top_choice = _collapse_frame_choices(
        graph, collapsed, canonical,
        {"servo-1": "top_level_coordinate_system"},
        {"servo-1": "top_servo_frame"},
    )[0]
    top_frame = graph.coordinate_systems[0].document_from_frame_matrix()
    assert np.asarray(top_choice["selected_frame_transform"]).reshape(
        4, 4) == pytest.approx(normal_root_from_cad @ top_frame)


def test_resolved_cad_frame_unblocks_disconnected_member_groups():
    from sw2robot.editor.webserver import _collapse_preview_payload

    graph = make_coordinate_frame_graph()
    graph.components.append(
        _comp("bracket-1", "bracket_1", xyz=(0.0, 0.1, 0.0)))
    payload = _collapse_preview_payload(graph, """
base: plate-1
no_expand:
- servo
subassembly_parent_overrides:
  servo-1: bracket_1
subassembly_frame_sources:
  servo-1: top_level_coordinate_system
subassembly_frame_names:
  servo-1: top_servo_frame
joints:
  - parent: plate-1
    child:  servo-1/case-1
    type:   fixed
  - parent: bracket-1
    child:  servo-1/horn-1
    type:   fixed
  - parent: plate-1
    child:  bracket-1
    type:   fixed
""")

    issue = next(
        row for row in payload["validation"]["issues"]
        if row["code"] == "disconnected_members")
    assert issue["severity"] == "info"
    assert issue["origin_link"] == ""
    assert issue["frame_source"] == "top_level_coordinate_system"
    assert issue["frame_name"] == "top_servo_frame"
    assert "framed at top_servo_frame" in issue["message"]
    assert payload["collapse_plan"]["ready_for_urdf"] is True
    assert payload["collapse_plan"]["blocking_issue_count"] == 0


def test_missing_saved_coordinate_frame_blocks_preview_urdf():
    from sw2robot.editor.webserver import _collapse_preview_payload

    payload = _collapse_preview_payload(
        make_coordinate_frame_graph(), """
base: plate-1
no_expand:
- servo
subassembly_frame_sources:
  servo-1: top_level_coordinate_system
subassembly_frame_names:
  servo-1: removed_frame
""")

    choice = payload["frame_choices"][0]
    assert choice["resolved"] is False
    assert "removed_frame" in choice["error"]
    issue = next(
        row for row in payload["validation"]["issues"]
        if row["code"] == "unresolved_coordinate_frame")
    assert issue["severity"] == "error"
    assert issue["frame_name"] == "removed_frame"
    assert payload["collapse_plan"]["ready_for_urdf"] is False


def test_set_subassembly_frame_yaml_preserves_origin_link_choice():
    from sw2robot.editor.webserver import (
        _set_subassembly_frame_yaml,
        _subassembly_frame_names,
        _subassembly_frame_sources,
        _subassembly_origin_links,
    )

    graph = make_coordinate_frame_graph()
    txt = _set_subassembly_frame_yaml(
        "", graph, "servo-1", "origin_link", "servo_1__horn_1")
    assert _subassembly_origin_links(txt) == {
        "servo-1": "servo_1__horn_1"
    }

    txt = _set_subassembly_frame_yaml(
        txt, graph, "servo-1", "subassembly_coordinate_system",
        "servo_mount_frame")
    assert _subassembly_frame_sources(txt) == {
        "servo-1": "subassembly_coordinate_system"
    }
    assert _subassembly_frame_names(txt) == {
        "servo-1": "servo_mount_frame"
    }
    assert _subassembly_origin_links(txt) == {
        "servo-1": "servo_1__horn_1"
    }

    txt = _set_subassembly_frame_yaml(
        txt, graph, "servo-1", "origin_link", "")
    assert _subassembly_frame_sources(txt) == {}
    assert _subassembly_frame_names(txt) == {}
    assert _subassembly_origin_links(txt) == {}


def test_collapse_preview_resolves_top_level_reference_joint_axis():
    from sw2robot.editor.webserver import _collapse_preview_payload

    current_joints = [{
        "name": "plate_1__servo_1",
        "parent": "plate_1",
        "child": "servo_1",
        "type": "revolute",
    }]
    payload = _collapse_preview_payload(
        make_coordinate_frame_graph(), """
base: plate-1
no_expand:
- servo
collapsed_joint_axis_sources:
  plate_1__servo_1: top_level_reference_axis
collapsed_joint_axis_names:
  plate_1__servo_1: fl_hip
""", current_joints=current_joints)

    choice = payload["joint_axis_choices"][0]
    assert choice["edge"] == "plate_1__servo_1"
    assert choice["joint_type"] == "revolute"
    assert choice["applies"] is True
    assert choice["selected_axis_source"] == "top_level_reference_axis"
    assert choice["selected_axis_name"] == "fl_hip"
    assert choice["selected_axis_direction"] == pytest.approx(
        [0.0, -1.0, 0.0])
    plan_joint = payload["collapse_plan"]["joints"][0]
    assert plan_joint["configured_axis_source"] == \
        "top_level_reference_axis"
    assert plan_joint["selected_axis_name"] == "fl_hip"
    assert plan_joint["selected_axis_direction"] == pytest.approx(
        [0.0, -1.0, 0.0])


def test_missing_reference_joint_axis_blocks_collapsed_urdf():
    from sw2robot.editor.webserver import _collapse_preview_payload

    current_joints = [{
        "name": "plate_1__servo_1",
        "parent": "plate_1",
        "child": "servo_1",
        "type": "revolute",
    }]
    payload = _collapse_preview_payload(
        make_coordinate_frame_graph(), """
base: plate-1
no_expand:
- servo
collapsed_joint_axis_sources:
  plate_1__servo_1: top_level_reference_axis
collapsed_joint_axis_names:
  plate_1__servo_1: removed_axis
""", current_joints=current_joints)

    issue = next(
        row for row in payload["validation"]["issues"]
        if row["code"] == "unresolved_reference_axis")
    assert issue["joint"] == "plate_1__servo_1"
    assert issue["axis_name"] == "removed_axis"
    assert payload["collapse_plan"]["ready_for_urdf"] is False


def test_reference_joint_axes_only_cover_collapsed_boundary_edges():
    from sw2robot.editor.webserver import _collapse_preview_payload

    graph = make_coordinate_frame_graph()
    graph.components.append(
        _comp("bracket-1", "bracket_1", xyz=(0.0, 0.1, 0.0)))
    graph.edges.append(_edge(
        "plate-1", "bracket-1",
        dup(conc([0.0, 0.1, 0.0], Z))))
    current_joints = [
        {
            "name": "plate_1__servo_1",
            "parent": "plate_1",
            "child": "servo_1",
            "type": "revolute",
        },
        {
            "name": "plate_1__bracket_1",
            "parent": "plate_1",
            "child": "bracket_1",
            "type": "revolute",
        },
    ]

    payload = _collapse_preview_payload(
        graph, "base: plate-1\nno_expand:\n- servo\n",
        current_joints=current_joints)

    driver_edges = {
        choice["edge"] for choice in payload["driver_joint_choices"]
    }
    axis_edges = {
        choice["edge"] for choice in payload["joint_axis_choices"]
    }
    assert driver_edges == {"plate_1__servo_1"}
    assert axis_edges == driver_edges
    assert "plate_1__bracket_1" not in axis_edges


def test_set_collapsed_joint_axis_yaml_is_isolated_from_normal_joint():
    from sw2robot.editor.webserver import (
        _collapsed_joint_axis_names,
        _collapsed_joint_axis_sources,
        _set_collapsed_joint_axis_yaml,
    )

    txt = "joints:\n- parent: base\n  child: arm\n  type: revolute\n"
    txt = _set_collapsed_joint_axis_yaml(
        txt, "base__arm", "top_level_reference_axis", "fl_hip")
    assert _collapsed_joint_axis_sources(txt) == {
        "base__arm": "top_level_reference_axis"
    }
    assert _collapsed_joint_axis_names(txt) == {"base__arm": "fl_hip"}
    assert "axis_dir" not in txt
    assert "parent: base" in txt

    txt = _set_collapsed_joint_axis_yaml(
        txt, "base__arm", "normal_joint")
    assert _collapsed_joint_axis_sources(txt) == {}
    assert _collapsed_joint_axis_names(txt) == {}
    assert "parent: base" in txt


def test_set_collapsed_preview_choices_endpoint_applies_atomically(tmp_path):
    from sw2robot.editor import webserver

    graph = make_coordinate_frame_graph()
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "urdf").mkdir()
    graph.save(pkg / "graph.json")
    yml = pkg / "t.joints.yaml"
    yml.write_text(
        "base: plate-1\nno_expand:\n- servo\n", encoding="utf-8")
    (pkg / "urdf" / "t.urdf").write_text("""<robot name="t">
  <link name="plate_1"/><link name="servo_1"/>
  <joint name="plate_1__servo_1" type="revolute">
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <parent link="plate_1"/><child link="servo_1"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
</robot>
""", encoding="utf-8")

    old_state = (
        webserver._Handler.pkg_dir,
        webserver._Handler.urdf_rel,
        webserver._Handler.robot_name,
        webserver._Handler.root_dir,
    )
    webserver._Handler.pkg_dir = str(pkg)
    webserver._Handler.urdf_rel = "urdf/t.urdf"
    webserver._Handler.robot_name = "t"
    webserver._Handler.root_dir = str(pkg)
    httpd, port = webserver._bind_free_port(
        webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{port}"
        code, payload = _post_json(
            base, "/api/set_collapsed_preview_choices", {
                "frames": [{
                    "name": "servo-1",
                    "source": "top_level_coordinate_system",
                    "frame_name": "top_servo_frame",
                }],
                "drivers": [{
                    "edge": "plate_1__servo_1",
                    "source_joint": "plate_1__servo_1",
                }],
                "axes": [{
                    "edge": "plate_1__servo_1",
                    "source": "top_level_reference_axis",
                    "axis_name": "fl_hip",
                }],
            })
        assert code == 200
        assert payload["ok"] is True
        assert payload["frames_applied"] == 1
        assert payload["drivers_applied"] == 1
        assert payload["axes_applied"] == 1
        assert payload["frame_choices"][0]["selected_frame_name"] == \
            "top_servo_frame"
        assert payload["joint_axis_choices"][0]["selected_axis_name"] == \
            "fl_hip"
        saved = yml.read_text(encoding="utf-8")
        assert "servo-1: top_level_coordinate_system" in saved
        assert "servo-1: top_servo_frame" in saved
        assert "collapsed_driver_joints:" in saved
        assert "plate_1__servo_1: plate_1__servo_1" in saved
        assert "plate_1__servo_1: top_level_reference_axis" in saved
        assert "plate_1__servo_1: fl_hip" in saved

        code, payload = _post_json(
            base, "/api/set_collapsed_preview_choices", {
                "drivers": [{
                    "edge": "plate_1__servo_1",
                    "source_joint": "",
                }],
            })
        assert code == 200
        assert payload["frames_applied"] == 0
        assert payload["drivers_applied"] == 1
        assert payload["axes_applied"] == 0
        saved_after_driver = yml.read_text(encoding="utf-8")
        assert "collapsed_driver_joints:" not in saved_after_driver
        assert "servo-1: top_level_coordinate_system" in saved_after_driver
        assert "servo-1: top_servo_frame" in saved_after_driver
        assert "plate_1__servo_1: top_level_reference_axis" in \
            saved_after_driver
        assert "plate_1__servo_1: fl_hip" in saved_after_driver

        before_invalid = saved_after_driver
        code, payload = _post_json(
            base, "/api/set_collapsed_preview_choices", {
                "frames": [{
                    "name": "servo-1",
                    "source": "origin_link",
                    "frame_name": "",
                }],
                "axes": [{
                    "edge": "plate_1__servo_1",
                    "source": "top_level_reference_axis",
                    "axis_name": "not_in_cad",
                }],
            })
        assert code == 400
        assert "not a top-level reference axis candidate" in \
            payload["error"]
        assert yml.read_text(encoding="utf-8") == before_invalid
    finally:
        httpd.shutdown()
        httpd.server_close()
        (
            webserver._Handler.pkg_dir,
            webserver._Handler.urdf_rel,
            webserver._Handler.robot_name,
            webserver._Handler.root_dir,
        ) = old_state


def test_collapsed_coordinate_choices_do_not_change_normal_model():
    base_config = {
        "base": "plate-1",
        "expand": [""],
    }
    with_preview_choices = {
        **base_config,
        "subassembly_frame_sources": {
            "servo-1": "top_level_coordinate_system",
        },
        "subassembly_frame_names": {
            "servo-1": "top_servo_frame",
        },
        "collapsed_joint_axis_sources": {
            "plate_1__servo_1__case_1": "top_level_reference_axis",
        },
        "collapsed_joint_axis_names": {
            "plate_1__servo_1__case_1": "fl_hip",
        },
    }

    normal = build_model(make_coordinate_frame_graph(), config=base_config)
    configured = build_model(
        make_coordinate_frame_graph(), config=with_preview_choices)

    assert normal.base_link == configured.base_link
    assert [component.name for component in normal.components] == \
        [component.name for component in configured.components]
    assert len(normal.joints) == len(configured.joints)
    for expected, actual in zip(normal.joints, configured.joints, strict=True):
        assert (expected.name, expected.parent, expected.child,
                expected.jtype) == \
            (actual.name, actual.parent, actual.child, actual.jtype)
        assert np.allclose(expected.xyz, actual.xyz)
        assert np.allclose(expected.rpy, actual.rpy)
        assert np.allclose(expected.axis, actual.axis)
        assert (expected.lower, expected.upper) == \
            (actual.lower, actual.upper)


def test_set_subassembly_origin_link_rejects_non_candidate(tmp_path):
    from sw2robot.editor import webserver

    graph = make_graph()
    graph.components.append(_comp("bracket-1", "bracket_1", xyz=(0, 0.1, 0)))
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "urdf").mkdir()
    graph.save(pkg / "graph.json")
    yml = pkg / "t.joints.yaml"
    yml.write_text("""
base: plate-1
no_expand:
- servo
joints:
  - parent: plate-1
    child:  servo-1/case-1
    type:   fixed
  - parent: bracket-1
    child:  servo-1/horn-1
    type:   fixed
  - parent: plate-1
    child:  bracket-1
    type:   fixed
""", encoding="utf-8")

    old_state = (
        webserver._Handler.pkg_dir,
        webserver._Handler.urdf_rel,
        webserver._Handler.robot_name,
        webserver._Handler.root_dir,
    )
    webserver._Handler.pkg_dir = str(pkg)
    webserver._Handler.urdf_rel = "urdf/t.urdf"
    webserver._Handler.robot_name = "t"
    webserver._Handler.root_dir = str(pkg)
    httpd, port = webserver._bind_free_port(
        webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        code, payload = _post_json(
            f"http://127.0.0.1:{port}",
            "/api/set_subassembly_origin_link",
            {"name": "servo-1", "origin_link": "not_a_member"})
        assert code == 400
        assert "not a member origin link candidate" in payload["error"]
        assert "subassembly_origin_links" not in yml.read_text(
            encoding="utf-8")
    finally:
        httpd.shutdown()
        httpd.server_close()
        (
            webserver._Handler.pkg_dir,
            webserver._Handler.urdf_rel,
            webserver._Handler.robot_name,
            webserver._Handler.root_dir,
        ) = old_state


def test_collapse_preview_ignores_stale_subassembly_parent_override():
    from sw2robot.editor.webserver import _collapse_preview_payload

    graph = make_graph()
    graph.components.append(_comp("bracket-1", "bracket_1", xyz=(0, 0.1, 0)))
    txt = """
base: plate-1
no_expand:
- servo
subassembly_parent_overrides:
  servo-1: missing_parent
joints:
  - parent: plate-1
    child:  servo-1/case-1
    type:   fixed
  - parent: bracket-1
    child:  servo-1/horn-1
    type:   fixed
  - parent: plate-1
    child:  bracket-1
    type:   fixed
"""
    payload = _collapse_preview_payload(graph, txt)
    assert payload["parent_choices"][0]["selected_parent"] == ""
    assert payload["collapsed_subassemblies"][0]["selected_parent"] == ""
    assert {
        (j["parent"], j["child"]) for j in payload["joints"]
    } >= {
        ("plate_1", "servo_1"),
        ("bracket_1", "servo_1"),
    }
    assert "multiple_boundary_parents" in {
        i["code"] for i in payload["validation"]["issues"]
    }
    plan = payload["collapse_plan"]
    assert plan["ready_for_urdf"] is False
    servo_link = next(l for l in plan["links"] if l["link"] == "servo_1")
    assert servo_link["selected_origin_link"] == ""


def test_collapse_preview_can_reset_subassembly_parent_override_to_auto():
    from sw2robot.editor.webserver import (
        _collapse_preview_payload,
        _set_subassembly_parent_override_yaml,
        _subassembly_parent_overrides,
    )

    graph = make_graph()
    graph.components.append(_comp("bracket-1", "bracket_1", xyz=(0, 0.1, 0)))
    txt = """
base: plate-1
no_expand:
- servo
joints:
  - parent: plate-1
    child:  servo-1/case-1
    type:   fixed
  - parent: bracket-1
    child:  servo-1/horn-1
    type:   fixed
  - parent: plate-1
    child:  bracket-1
    type:   fixed
"""
    txt = _set_subassembly_parent_override_yaml(
        txt, graph, "servo-1", "bracket_1")
    txt = _set_subassembly_parent_override_yaml(txt, graph, "servo-1", "")
    assert _subassembly_parent_overrides(txt) == {}

    payload = _collapse_preview_payload(graph, txt)
    assert payload["parent_choices"][0]["selected_parent"] == ""
    assert {
        (j["parent"], j["child"]) for j in payload["joints"]
    } >= {
        ("plate_1", "servo_1"),
        ("bracket_1", "servo_1"),
    }


def test_validate_collapsed_tree_reports_multiple_parents_and_cycles():
    from sw2robot.editor.webserver import _validate_collapsed_tree

    links = [{"link_name": n} for n in ("base", "alt", "arm")]
    joints = [
        {"name": "base__arm", "parent": "base", "child": "arm",
         "type": "fixed", "source_name": "j1"},
        {"name": "alt__arm", "parent": "alt", "child": "arm",
         "type": "fixed", "source_name": "j2"},
        {"name": "arm__base", "parent": "arm", "child": "base",
         "type": "fixed", "source_name": "j3"},
    ]
    payload = _validate_collapsed_tree("base", links, joints, [])
    codes = {i["code"] for i in payload["issues"]}
    assert {"multiple_parents", "cycle"} <= codes
    multi = next(i for i in payload["issues"]
                 if i["code"] == "multiple_parents")
    assert multi["parents"] == ["alt", "base"]
    assert multi["source_joints"] == ["j1", "j2"]
    cycle = next(i for i in payload["issues"] if i["code"] == "cycle")
    assert cycle["links"] == ["base", "arm", "base"]
    assert cycle["source_joints"] == ["j1", "j3"]
    assert cycle["candidates"] == [
        {"joint": "base__arm", "source_joint": "j1",
         "parent": "base", "child": "arm"},
        {"joint": "arm__base", "source_joint": "j3",
         "parent": "arm", "child": "base"},
    ]
    assert payload["ok"] is False


def test_collapse_preview_applies_cycle_break_before_choices(monkeypatch):
    from sw2robot.editor import webserver

    links = [{"link_name": n} for n in ("base", "arm")]
    joints = [
        {"name": "base__arm", "parent": "base", "child": "arm",
         "type": "fixed", "source_name": "j1"},
        {"name": "arm__base", "parent": "arm", "child": "base",
         "type": "fixed", "source_name": "j2"},
    ]
    monkeypatch.setattr(webserver, "_canonical_tree_payload", lambda *_: {
        "base_link": "base",
        "links": links,
        "joints": joints,
        "subassemblies": [],
    })
    monkeypatch.setattr(webserver, "_subassemblies_payload", lambda *_: {
        "subassemblies": [],
    })

    unresolved = webserver._collapse_preview_payload(
        object(), "", current_joints=[])
    assert any(i["code"] == "cycle"
               for i in unresolved["validation"]["issues"])
    assert unresolved["collapse_plan"]["ready_for_urdf"] is False

    payload = webserver._collapse_preview_payload(
        object(), "subassembly_cycle_break_joints:\n- arm__base\n",
        current_joints=[])

    assert [j["source_name"] for j in payload["joints"]] == ["base__arm"]
    assert not any(i["code"] == "cycle"
                   for i in payload["validation"]["issues"])
    assert payload["cycle_break_choices"] == [{
        "links": [],
        "joints": [],
        "source_joints": ["arm__base"],
        "selected_source_joint": "arm__base",
        "stale": True,
        "candidates": [{
            "joint": "arm__base",
            "source_joint": "arm__base",
            "parent": "",
            "child": "",
        }],
    }]
    assert payload["collapse_plan"]["ready_for_urdf"] is True
    assert [(j["source_joint"], j["decision"])
            for j in payload["collapse_plan"]["dropped_joints"]] == [
        ("arm__base", "dropped_cycle_break"),
    ]


def test_collapse_plan_rejects_unreachable_second_root(monkeypatch):
    from sw2robot.editor import webserver

    monkeypatch.setattr(webserver, "_canonical_tree_payload", lambda *_: {
        "base_link": "base",
        "links": [{"name": n, "link_name": n}
                  for n in ("base", "arm", "orphan")],
        "joints": [{
            "name": "base__arm", "parent": "base", "child": "arm",
            "type": "fixed",
        }],
        "subassemblies": [],
    })
    monkeypatch.setattr(webserver, "_subassemblies_payload", lambda *_: {
        "subassemblies": [],
    })

    payload = webserver._collapse_preview_payload(
        object(), "", current_joints=[])

    issues = {i["code"]: i for i in payload["validation"]["issues"]}
    assert issues["invalid_roots"]["roots"] == ["base", "orphan"]
    assert issues["unreachable_links"]["links"] == ["orphan"]
    assert payload["collapse_plan"]["ready_for_urdf"] is False


def test_subassembly_cycle_break_yaml_adds_and_resets_source_joint():
    from sw2robot.editor.webserver import (
        _set_subassembly_cycle_break_joint_yaml,
        _subassembly_cycle_break_joints,
    )

    txt = _set_subassembly_cycle_break_joint_yaml("", "j2", True)
    assert _subassembly_cycle_break_joints(txt) == {"j2"}

    txt = _set_subassembly_cycle_break_joint_yaml(txt, "", False, "j2")
    assert _subassembly_cycle_break_joints(txt) == set()


def test_directed_cycle_reports_self_loop():
    from sw2robot.editor.webserver import _directed_cycle_reports

    reports = _directed_cycle_reports(
        "base", [{"link_name": "base"}], [{
            "name": "base__base", "parent": "base", "child": "base",
            "type": "fixed", "source_name": "self_joint",
        }])

    assert len(reports) == 1
    assert reports[0]["links"] == ["base", "base"]
    assert reports[0]["source_joints"] == ["self_joint"]


def test_cycle_break_shared_candidate_resolves_two_cycles():
    from sw2robot.editor.webserver import _directed_cycle_reports

    links = [{"link_name": n} for n in ("base", "arm", "tip")]
    joints = [
        {"name": "base__arm", "parent": "base", "child": "arm",
         "source_name": "shared"},
        {"name": "arm__base", "parent": "arm", "child": "base",
         "source_name": "short_return"},
        {"name": "arm__tip", "parent": "arm", "child": "tip",
         "source_name": "to_tip"},
        {"name": "tip__base", "parent": "tip", "child": "base",
         "source_name": "long_return"},
    ]

    reports = _directed_cycle_reports("base", links, joints)
    assert len(reports) == 2
    assert all("shared" in r["source_joints"] for r in reports)

    kept = [j for j in joints if j["source_name"] != "shared"]
    assert _directed_cycle_reports("base", links, kept) == []
def test_collapsed_preview_urdf_lumps_member_visuals():
    import xml.etree.ElementTree as ET

    from sw2robot.editor.webserver import _collapsed_preview_urdf_text

    urdf = """<?xml version="1.0"?>
<robot name="demo">
  <link name="base"/>
  <link name="sub_a">
    <visual><origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="../meshes/a.stl"/></geometry></visual>
  </link>
  <link name="sub_b">
    <visual><origin xyz="0 0 0.5" rpy="0 0 0"/>
      <geometry><mesh filename="../meshes/b.stl"/></geometry></visual>
  </link>
  <link name="outside"/>
  <joint name="base__sub_a" type="fixed">
    <origin xyz="1 0 0" rpy="0 0 0"/>
    <parent link="base"/><child link="sub_a"/>
  </joint>
  <joint name="sub_a__sub_b" type="revolute">
    <origin xyz="0 2 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <parent link="sub_a"/><child link="sub_b"/>
    <limit lower="-0.5" upper="0.5" effort="2" velocity="3"/>
  </joint>
  <joint name="sub_b__outside" type="fixed">
    <origin xyz="0 0 3" rpy="0 0 0"/>
    <parent link="sub_b"/><child link="outside"/>
  </joint>
</robot>
"""
    plan = {
        "version": 1,
        "base_link": "base",
        "ready_for_urdf": True,
        "links": [
            {"link": "base", "name": "base", "kind": "expanded_link"},
            {"link": "sub", "name": "sub", "kind": "collapsed_subassembly",
             "member_links": ["sub_a", "sub_b"],
             "selected_origin_link": "sub_a"},
            {"link": "outside", "name": "outside", "kind": "expanded_link"},
        ],
        "joints": [
            {"name": "base__sub", "parent": "base", "child": "sub",
             "type": "fixed", "source_joint": "base__sub_a",
             "driver_source_joint": "sub_a__sub_b",
             "driver_type": "revolute",
             "decision": "kept_boundary"},
            {"name": "sub__outside", "parent": "sub", "child": "outside",
             "type": "fixed", "source_joint": "sub_b__outside",
             "decision": "kept_boundary"},
        ],
        "dropped_joints": [
            {"name": "sub_a__sub_b", "parent": "sub", "child": "sub",
             "type": "fixed", "source_joint": "sub_a__sub_b",
             "decision": "dropped_internal_to_collapsed_subassembly"},
        ],
        "collapsed_subassemblies": [],
        "link_replacements": [
            {"source_link": "sub_a", "collapsed_link": "sub"},
            {"source_link": "sub_b", "collapsed_link": "sub"},
        ],
    }
    root = ET.fromstring(_collapsed_preview_urdf_text(urdf, plan))

    assert {x.get("name") for x in root.findall("link")} == {
        "base", "sub", "outside"}
    assert {x.get("name") for x in root.findall("joint")} == {
        "base__sub", "sub__outside"}
    sub = next(x for x in root.findall("link") if x.get("name") == "sub")
    visuals = sub.findall("visual")
    assert len(visuals) == 2
    meshes = [v.find(".//mesh").get("filename") for v in visuals]
    assert meshes == ["../meshes/a.stl", "../meshes/b.stl"]
    assert visuals[0].find("origin").get("xyz") == "0 0 0"
    assert visuals[1].find("origin").get("xyz") == "0 2 0.5"
    sub_out = next(j for j in root.findall("joint")
                   if j.get("name") == "sub__outside")
    assert sub_out.find("parent").get("link") == "sub"
    assert sub_out.find("child").get("link") == "outside"
    assert sub_out.find("origin").get("xyz") == "0 2 3"
    base_sub = next(j for j in root.findall("joint")
                    if j.get("name") == "base__sub")
    assert base_sub.get("type") == "revolute"
    assert base_sub.find("origin").get("xyz") == "1 0 0"
    assert base_sub.find("axis").get("xyz") == "0 0 1"
    assert base_sub.find("limit").get("lower") == "-0.5"


def test_collapsed_preview_urdf_uses_selected_coordinate_frame():
    import xml.etree.ElementTree as ET

    from sw2robot.editor.webserver import (
        _collapsed_preview_urdf_text,
        _urdf_origin_matrix,
    )

    expanded_urdf = """<robot name="demo">
  <link name="base"/>
  <link name="member">
    <visual><origin xyz="0.25 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="../meshes/member.stl"/></geometry></visual>
  </link>
  <joint name="base__member" type="fixed">
    <origin xyz="1 0 0" rpy="0 0 0"/>
    <parent link="base"/><child link="member"/>
  </joint>
</robot>
"""
    normal_urdf = """<robot name="demo">
  <link name="base"/>
  <link name="normal_child"/>
  <joint name="normal_driver" type="revolute">
    <origin xyz="1 0 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <parent link="base"/><child link="normal_child"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
</robot>
"""
    selected_frame = np.eye(4)
    selected_frame[:3, :3] = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    selected_frame[:3, 3] = [0.5, 0.0, 0.0]
    plan = {
        "version": 1,
        "base_link": "base",
        "ready_for_urdf": True,
        "links": [
            {"link": "base", "name": "base", "kind": "expanded_link"},
            {"link": "sub", "name": "sub",
             "kind": "collapsed_subassembly",
             "member_links": ["member"],
             "selected_origin_link": "member",
             "selected_frame_transform": [
                 float(x) for x in selected_frame.flatten()],
             },
        ],
        "joints": [{
            "name": "base__sub", "parent": "base", "child": "sub",
            "type": "fixed", "source_joint": "base__member",
            "driver_source_joint": "normal_driver",
            "driver_type": "revolute", "decision": "kept_boundary",
        }],
        "dropped_joints": [],
        "collapsed_subassemblies": [],
        "link_replacements": [
            {"source_link": "member", "collapsed_link": "sub"},
        ],
    }

    root = ET.fromstring(_collapsed_preview_urdf_text(
        expanded_urdf, plan, driver_urdf_text=normal_urdf))
    joint = next(j for j in root.findall("joint")
                 if j.get("name") == "base__sub")
    sub = next(link for link in root.findall("link")
               if link.get("name") == "sub")
    visual = sub.find("visual")

    joint_T = _urdf_origin_matrix(joint.find("origin"))
    visual_T = _urdf_origin_matrix(visual.find("origin"))
    original_mesh_T = np.eye(4)
    original_mesh_T[:3, 3] = [1.25, 0.0, 0.0]
    assert joint_T == pytest.approx(selected_frame, abs=1e-6)
    assert joint_T @ visual_T == pytest.approx(original_mesh_T, abs=1e-6)
    axis = np.asarray([
        float(v) for v in joint.find("axis").get("xyz").split()
    ])
    assert axis == pytest.approx([0.0, -1.0, 0.0], abs=1e-9)


def test_collapsed_preview_urdf_uses_top_reference_axis_direction():
    import xml.etree.ElementTree as ET

    from sw2robot.editor.webserver import (
        _collapsed_preview_urdf_text,
        _urdf_origin_matrix,
    )

    expanded_urdf = """<robot name="demo">
  <link name="base"/><link name="member"/>
  <joint name="base__member" type="fixed">
    <origin xyz="1 0 0" rpy="0 0 0"/>
    <parent link="base"/><child link="member"/>
  </joint>
</robot>
"""
    normal_urdf = """<robot name="demo">
  <link name="base"/><link name="normal_child"/>
  <joint name="normal_driver" type="revolute">
    <origin xyz="1 0 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <parent link="base"/><child link="normal_child"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
</robot>
"""
    selected_frame = np.eye(4)
    selected_frame[:3, :3] = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    selected_frame[:3, 3] = [0.5, 0.0, 0.0]
    plan = {
        "version": 1,
        "base_link": "base",
        "ready_for_urdf": True,
        "links": [
            {"link": "base", "name": "base", "kind": "expanded_link"},
            {"link": "sub", "name": "sub",
             "kind": "collapsed_subassembly",
             "member_links": ["member"],
             "selected_frame_transform": [
                 float(x) for x in selected_frame.flatten()]},
        ],
        "joints": [{
            "name": "base__sub", "parent": "base", "child": "sub",
            "type": "fixed", "source_joint": "base__member",
            "driver_source_joint": "normal_driver",
            "driver_type": "revolute",
            "selected_axis_source": "top_level_reference_axis",
            "selected_axis_name": "fl_hip",
            # Top/root-frame +Y becomes child-frame +X after the +90deg Z frame.
            "selected_axis_direction": [0.0, 1.0, 0.0],
            "decision": "kept_boundary",
        }],
        "dropped_joints": [],
        "collapsed_subassemblies": [],
        "link_replacements": [
            {"source_link": "member", "collapsed_link": "sub"},
        ],
    }

    root = ET.fromstring(_collapsed_preview_urdf_text(
        expanded_urdf, plan, driver_urdf_text=normal_urdf))
    joint = root.find("joint")

    assert joint.get("type") == "revolute"
    # A Reference Axis supplies direction only. The collapsed child frame is
    # still the joint origin, matching the official SolidWorks exporter.
    assert _urdf_origin_matrix(joint.find("origin")) == pytest.approx(
        selected_frame, abs=1e-7)
    assert joint.find("axis").get("xyz") == "1 0 0"
    assert joint.find("limit").get("lower") == "-1"


def test_collapsed_preview_urdf_maps_canonical_base_origin_to_urdf_root():
    import xml.etree.ElementTree as ET

    from sw2robot.editor.webserver import _collapsed_preview_urdf_text

    expanded_urdf = """<?xml version="1.0"?>
<robot name="demo">
  <link name="base_link">
    <visual><origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="../meshes/base.stl"/></geometry></visual>
  </link>
  <link name="sub_b">
    <visual><origin xyz="0 0 0.5" rpy="0 0 0"/>
      <geometry><mesh filename="../meshes/b.stl"/></geometry></visual>
  </link>
  <joint name="base_link__sub_b" type="fixed">
    <origin xyz="0 2 0" rpy="0 0 0"/>
    <parent link="base_link"/><child link="sub_b"/>
  </joint>
</robot>
"""
    plan = {
        "version": 1,
        "base_link": "sub",
        "ready_for_urdf": True,
        "links": [
            {"link": "sub", "name": "sub", "kind": "collapsed_subassembly",
             "member_links": ["sub_a", "sub_b"],
             "selected_origin_link": "sub_a",
             "selected_origin_source": "canonical_base"},
        ],
        "joints": [],
        "dropped_joints": [],
        "collapsed_subassemblies": [],
        "link_replacements": [
            {"source_link": "sub_a", "collapsed_link": "sub"},
            {"source_link": "sub_b", "collapsed_link": "sub"},
        ],
    }

    root = ET.fromstring(_collapsed_preview_urdf_text(expanded_urdf, plan))
    link = next(x for x in root.findall("link")
                if x.get("name") == "base_link")
    visuals = link.findall("visual")
    assert [v.find(".//mesh").get("filename") for v in visuals] == [
        "../meshes/base.stl", "../meshes/b.stl"]
    assert visuals[0].find("origin").get("xyz") == "0 0 0"
    assert visuals[1].find("origin").get("xyz") == "0 2 0.5"


def test_collapsed_preview_urdf_uses_normal_driver_joint_source():
    import xml.etree.ElementTree as ET

    from sw2robot.editor.webserver import _collapsed_preview_urdf_text

    expanded_urdf = """<?xml version="1.0"?>
<robot name="demo">
  <link name="base"/>
  <link name="sub_a">
    <visual><origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="../meshes/a.stl"/></geometry></visual>
  </link>
  <link name="sub_b">
    <visual><origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="../meshes/b.stl"/></geometry></visual>
  </link>
  <joint name="base__sub_a" type="fixed">
    <origin xyz="1 0 0" rpy="0 0 0"/>
    <parent link="base"/><child link="sub_a"/>
  </joint>
  <joint name="sub_a__sub_b" type="fixed">
    <origin xyz="0 2 0" rpy="0 0 0"/>
    <parent link="sub_a"/><child link="sub_b"/>
  </joint>
</robot>
"""
    normal_urdf = """<?xml version="1.0"?>
<robot name="demo">
  <link name="base"/>
  <link name="sub"/>
  <joint name="base__sub" type="revolute">
    <origin xyz="1 0 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <parent link="base"/><child link="sub"/>
    <limit lower="-1" upper="1" effort="4" velocity="5"/>
  </joint>
</robot>
"""
    plan = {
        "version": 1,
        "base_link": "base",
        "ready_for_urdf": True,
        "links": [
            {"link": "base", "name": "base", "kind": "expanded_link"},
            {"link": "sub", "name": "sub", "kind": "collapsed_subassembly",
             "member_links": ["sub_a", "sub_b"],
             "selected_origin_link": "sub_a"},
        ],
        "joints": [
            {"name": "base__sub", "parent": "base", "child": "sub",
             "type": "fixed", "source_joint": "base__sub_a",
             "driver_source_joint": "base__sub",
             "driver_type": "revolute",
             "decision": "kept_boundary"},
        ],
        "dropped_joints": [],
        "collapsed_subassemblies": [],
        "link_replacements": [
            {"source_link": "sub_a", "collapsed_link": "sub"},
            {"source_link": "sub_b", "collapsed_link": "sub"},
        ],
    }
    root = ET.fromstring(_collapsed_preview_urdf_text(
        expanded_urdf, plan, driver_urdf_text=normal_urdf))
    sub = next(x for x in root.findall("link") if x.get("name") == "sub")
    assert len(sub.findall("visual")) == 2
    joint = next(x for x in root.findall("joint")
                 if x.get("name") == "base__sub")
    assert joint.get("type") == "revolute"
    assert joint.find("axis").get("xyz") == "1 0 0"
    assert joint.find("limit").get("effort") == "4"


def test_collapsed_preview_urdf_reexpresses_driver_axis_in_collapsed_frame():
    import xml.etree.ElementTree as ET

    from sw2robot.editor.webserver import _collapsed_preview_urdf_text

    expanded_urdf = """<robot name="demo">
  <link name="base"/>
  <link name="member_origin"/>
  <joint name="base__member_origin" type="fixed">
    <origin xyz="0 0 0" rpy="0 0 -1.5707963267948966"/>
    <parent link="base"/><child link="member_origin"/>
  </joint>
</robot>
"""
    normal_urdf = """<robot name="demo">
  <link name="base"/>
  <link name="normal_child"/>
  <joint name="normal_driver" type="revolute">
    <origin xyz="0 0 0" rpy="0 0 1.5707963267948966"/>
    <axis xyz="1 0 0"/>
    <parent link="base"/><child link="normal_child"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
</robot>
"""
    plan = {
        "version": 1,
        "base_link": "base",
        "ready_for_urdf": True,
        "links": [
            {"link": "base", "name": "base", "kind": "expanded_link"},
            {"link": "sub", "name": "sub", "kind": "collapsed_subassembly",
             "member_links": ["member_origin"],
             "selected_origin_link": "member_origin"},
        ],
        "joints": [
            {"name": "base__sub", "parent": "base", "child": "sub",
             "type": "fixed", "source_joint": "base__member_origin",
             "driver_source_joint": "normal_driver",
             "driver_type": "revolute", "decision": "kept_boundary"},
        ],
        "dropped_joints": [],
        "collapsed_subassemblies": [],
        "link_replacements": [
            {"source_link": "member_origin", "collapsed_link": "sub"},
        ],
    }

    root = ET.fromstring(_collapsed_preview_urdf_text(
        expanded_urdf, plan, driver_urdf_text=normal_urdf))
    joint = next(j for j in root.findall("joint")
                 if j.get("name") == "base__sub")
    axis = np.asarray([float(v) for v in
                       joint.find("axis").get("xyz").split()])

    assert axis == pytest.approx([-1.0, 0.0, 0.0], abs=1e-9)


def _preview_urdfs(pkg, graph, yml, stem="t"):
    """Normal build, then the /api/collapsed_preview_urdf path; returns
    (normal root, preview root, mesh_report)."""
    import xml.etree.ElementTree as ET

    from sw2robot.editor import webserver
    from sw2robot.exporter.export import build

    graph.save(str(pkg / "graph.json"))
    yml_path = pkg / f"{stem}.joints.yaml"
    yml_path.write_text(yml, encoding="utf-8")
    urdf_rel = f"urdf/{stem}.urdf"
    build(str(pkg), config_path=str(yml_path), check_geometry=False)
    plan = webserver._collapse_preview_payload(
        graph, yml, current_joints=webserver._current_urdf_joints(
            str(pkg), urdf_rel))["collapse_plan"]
    assert plan["ready_for_urdf"]
    path, _rel, report = webserver._write_collapsed_preview_urdf(
        str(pkg), urdf_rel, plan, graph=graph, yml_txt=yml)
    return (ET.parse(pkg / "urdf" / f"{stem}.urdf").getroot(),
            ET.parse(path).getroot(), report)


@pytest.mark.parametrize("renames", [
    "",
    "link_names:\n  servo_1__case_1: housing\n  servo_1__horn_1: spindle\n",
    "link_names:\n  servo_1__horn_1: spindle\n",
], ids=["no-renames", "both-members", "horn-only"])
def test_collapsed_preview_urdf_keeps_renamed_member_visuals(tmp_path, renames):
    graph = make_graph()
    for c in graph.components + \
            graph.subassemblies["X:/fake/servo_unit.SLDASM"].components:
        c.mesh_file = f"meshes/{c.link_name}.stl"
    yml = "base: plate-1\nsubassembly_modes:\n  servo-1: no_expand\n" + renames

    _normal, preview, report = _preview_urdfs(tmp_path, graph, yml)

    servo = next(x for x in preview.findall("link")
                 if x.get("name") == "servo_1")
    assert len(servo.findall("visual")) == 2
    assert report[0]["missing_links"] == []
    assert report[0]["visuals"] == 2


def test_collapsed_preview_takes_a_renamed_joint_from_the_expanded_source(
        tmp_path):
    # the normal build keeps the servo as one link (mount joint
    # plate_1__servo_1); the preview expands it, and the horn joint is renamed
    # to that same name: it must still come from the expanded URDF
    yml = ("base: plate-1\nno_expand:\n- servo-1\n"
           "subassembly_modes:\n  servo-1: expand\n"
           "joint_names:\n  servo_1__case_1__servo_1__horn_1: plate_1__servo_1\n")

    normal, preview, _report = _preview_urdfs(tmp_path, make_graph(), yml)

    assert [j.get("type") for j in normal.findall("joint")
            if j.get("name") == "plate_1__servo_1"] == ["fixed"]
    horn = next(j for j in preview.findall("joint")
                if j.find("child").get("link") == "servo_1__horn_1")
    assert horn.get("type") == "revolute"
    assert horn.find("limit") is not None
    assert horn.find("axis") is not None


def test_collapsed_preview_mesh_report_lists_members_not_found():
    from sw2robot.editor.webserver import _collapsed_preview_mesh_report

    urdf = """<robot name="r">
  <link name="housing"><visual/></link>
</robot>
"""
    plan = {"links": [{
        "link": "servo_1", "kind": "collapsed_subassembly",
        "member_links": ["servo_1__case_1", "servo_1__horn_1"]}]}

    report = _collapsed_preview_mesh_report(
        urdf, plan, source_names={"links": {"servo_1__case_1": "housing"}})

    assert report[0]["missing_links"] == ["servo_1__horn_1"]
    assert report[0]["visuals"] == 1


def test_quadruped_collapsed_preview_matches_normal_urdf(tmp_path):
    # the tutorial renames every link and joint; with no sub-assembly to
    # collapse, the preview must be the normal robot under the plan's names
    import shutil
    import xml.etree.ElementTree as ET
    from pathlib import Path

    import yaml

    from sw2robot.exporter.state import GraphState

    src = Path(__file__).resolve().parent.parent / "examples" / "quadruped"
    shutil.copytree(src / "meshes", tmp_path / "meshes")
    yml = (src / "quadruped.joints.yaml").read_text(encoding="utf-8")
    graph = GraphState.load(str(src / "graph.json"))

    normal, preview, report = _preview_urdfs(
        tmp_path, graph, yml, stem="quadruped")

    assert report == []
    # the preview keeps the plan's names (base -> base_link, as before)
    shown = yaml.safe_load(yml)["link_names"]
    normal_links = {x.get("name"): x for x in normal.findall("link")}
    normal_joints = {j.find("child").get("link"): j
                     for j in normal.findall("joint")}

    def body(el, skip=()):
        return [" ".join(ET.tostring(c, encoding="unicode").split())
                for c in el if c.tag not in skip]

    assert sum(len(x.findall("visual")) for x in preview.findall("link")) == 9
    assert len(preview.findall("link")) == len(normal_links)
    for link in preview.findall("link"):
        name = link.get("name")
        assert body(link) == body(normal_links[shown.get(name, name)])
    assert len(preview.findall("joint")) == len(normal_joints)
    for joint in preview.findall("joint"):
        twin = normal_joints[shown[joint.find("child").get("link")]]
        assert joint.get("type") == twin.get("type") == "revolute"
        # origin, axis and limit, compared as written
        assert body(joint, ("parent", "child")) == \
            body(twin, ("parent", "child")), joint.get("name")


def test_collapse_preview_http_cache_reuses_identical_input(tmp_path, monkeypatch):
    from sw2robot.editor import webserver

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "graph.json").write_text("{}", encoding="utf-8")
    yml = pkg / "robot.joints.yaml"
    yml.write_text("base: a\n", encoding="utf-8")
    calls = {"n": 0}

    def fake_payload(_graph, txt, current_joints=None):
        calls["n"] += 1
        assert current_joints is None
        return {"txt": txt, "calls": calls["n"]}

    monkeypatch.setattr(webserver, "_collapse_preview_payload", fake_payload)
    webserver._COLLAPSE_PREVIEW_CACHE.clear()

    first = webserver._collapse_preview_payload_cached(
        str(pkg), object(), str(yml), yml.read_text(encoding="utf-8"))
    second = webserver._collapse_preview_payload_cached(
        str(pkg), object(), str(yml), yml.read_text(encoding="utf-8"))

    assert calls["n"] == 1
    assert first == second == {"txt": "base: a\n", "calls": 1}

    yml.write_text("base: b\n", encoding="utf-8")
    third = webserver._collapse_preview_payload_cached(
        str(pkg), object(), str(yml), yml.read_text(encoding="utf-8"))
    assert calls["n"] == 2
    assert third == {"txt": "base: b\n", "calls": 2}


def test_collapse_preview_cache_reads_normal_urdf_joints(tmp_path, monkeypatch):
    from sw2robot.editor import webserver

    pkg = tmp_path / "pkg"
    urdf_dir = pkg / "urdf"
    urdf_dir.mkdir(parents=True)
    (pkg / "graph.json").write_text("{}", encoding="utf-8")
    yml = pkg / "robot.joints.yaml"
    yml.write_text("base: base\n", encoding="utf-8")
    urdf = urdf_dir / "robot.urdf"
    urdf.write_text("""<?xml version="1.0"?>
<robot name="r">
  <link name="base"/>
  <link name="sub"/>
  <joint name="base__sub" type="revolute">
    <parent link="base"/><child link="sub"/>
  </joint>
</robot>
""", encoding="utf-8")

    seen = {}

    def fake_payload(_graph, txt, current_joints=None):
        seen["txt"] = txt
        seen["current_joints"] = current_joints
        return {"ok": True}

    monkeypatch.setattr(webserver, "_collapse_preview_payload", fake_payload)
    webserver._COLLAPSE_PREVIEW_CACHE.clear()

    payload = webserver._collapse_preview_payload_cached(
        str(pkg), object(), str(yml), yml.read_text(encoding="utf-8"),
        "urdf/robot.urdf")

    assert payload == {"ok": True}
    assert seen["current_joints"] == [{
        "name": "base__sub",
        "parent": "base",
        "child": "sub",
        "type": "revolute",
    }]


def test_validate_collapsed_tree_reports_disconnected_members():
    from sw2robot.editor.webserver import _validate_collapsed_tree

    collapsed = [{
        "name": "sub-1",
        "link_name": "sub_1",
        "member_links": ["sub_1__a", "sub_1__b"],
        "internal_joints": [],
        "boundary_joints": [],
    }]
    payload = _validate_collapsed_tree(
        "base",
        [{"link_name": "base"}, {"link_name": "sub_1"}],
        [{"name": "base__sub_1", "parent": "base", "child": "sub_1",
          "type": "fixed"}],
        collapsed)
    issue = payload["issues"][0]
    assert issue["code"] == "disconnected_members"
    assert issue["subassembly"] == "sub-1"
    assert issue["components"] == [["sub_1__a"], ["sub_1__b"]]


def test_subassemblies_payload_defaults_to_no_expand():
    from sw2robot.editor.webserver import _subassemblies_payload

    payload = _subassemblies_payload(make_graph())
    rows = payload["subassemblies"]
    assert len(rows) == 1
    assert rows[0]["name"] == "servo-1"
    assert rows[0]["children"] == 2
    assert rows[0]["internal_edges"] == 1
    assert rows[0]["movable"] is True
    assert rows[0]["expanded"] is False
    assert rows[0]["override"] == "no_expand"
    assert rows[0]["mode_source"] == "default"


def test_subassemblies_payload_reports_no_expand_override():
    from sw2robot.editor.webserver import _subassemblies_payload

    payload = _subassemblies_payload(make_graph(), "no_expand:\n- servo\n")
    rows = payload["subassemblies"]
    assert len(rows) == 1
    assert rows[0]["expanded"] is False
    assert rows[0]["override"] == "no_expand"
    assert rows[0]["mode_source"] == "legacy"


def test_subassemblies_payload_keeps_legacy_expand_override():
    from sw2robot.editor.webserver import _subassemblies_payload

    payload = _subassemblies_payload(make_graph(), "expand:\n- servo\n")
    row = payload["subassemblies"][0]
    assert row["expanded"] is True
    assert row["override"] == "expand"
    assert row["mode_source"] == "legacy"


def test_set_subassembly_mode_yaml_round_trips_exact_name():
    from sw2robot.editor.webserver import (
        _set_subassembly_mode_yaml,
        _subassemblies_payload,
        _subassembly_modes,
    )

    txt, members = _set_subassembly_mode_yaml("", make_graph(), "servo-1",
                                              "no_expand")
    assert members["expand"] == []
    assert members["no_expand"] == []
    assert _subassembly_modes(txt) == {"servo-1": "no_expand"}
    row = _subassemblies_payload(make_graph(), txt)["subassemblies"][0]
    assert row["expanded"] is False
    assert row["override"] == "no_expand"

    txt, members = _set_subassembly_mode_yaml(txt, make_graph(), "servo-1",
                                              "expand")
    assert members["expand"] == []
    assert members["no_expand"] == []
    assert _subassembly_modes(txt) == {"servo-1": "expand"}
    row = _subassemblies_payload(make_graph(), txt)["subassemblies"][0]
    assert row["expanded"] is True
    assert row["override"] == "expand"

    txt, members = _set_subassembly_mode_yaml(txt, make_graph(), "servo-1",
                                              "auto")
    assert members["expand"] == []
    assert members["no_expand"] == []
    assert _subassembly_modes(txt) == {"servo-1": "auto"}
    row = _subassemblies_payload(make_graph(), txt)["subassemblies"][0]
    assert row["override"] == "auto"
    assert row["expanded"] is True


def test_exact_subassembly_mode_overrides_shared_legacy_substring():
    from sw2robot.editor.webserver import (
        _set_subassembly_mode_yaml,
        _subassemblies_payload,
    )

    g = make_graph()
    inst2 = _comp("servo-2", "servo_2", xyz=(0.2, 0, 0), sub=True,
                  path="X:/fake/servo_unit.SLDASM")
    g.components.append(inst2)
    txt, members = _set_subassembly_mode_yaml(
        "no_expand:\n- servo\n", g, "servo-1", "expand")

    assert members["retained_shared_legacy_modes"] == ["servo"]
    rows = {row["name"]: row for row in
            _subassemblies_payload(g, txt)["subassemblies"]}
    assert rows["servo-1"]["override"] == "expand"
    assert rows["servo-1"]["mode_source"] == "saved"
    assert rows["servo-2"]["override"] == "no_expand"
    assert rows["servo-2"]["mode_source"] == "legacy"


def test_subassembly_settings_quote_a_cad_name_with_hash():
    """A CAD instance name such as ``Assembly #2-1`` is written as a quoted
    key.  Unquoted, `` #`` starts a comment: the saved mode read back as
    'Assembly', and a second save made joints.yaml unparseable."""
    import yaml

    from sw2robot.editor.webserver import (
        _set_subassembly_mode_yaml,
        _set_subassembly_parent_override_yaml,
        _subassemblies_payload,
        _subassembly_parent_overrides,
    )

    graph = make_graph()
    graph.components.append(_comp("Assembly #2-1", "Assembly_2_1",
                                  xyz=(0.3, 0, 0), sub=True,
                                  path="X:/fake/servo_unit.SLDASM"))
    txt, _ = _set_subassembly_mode_yaml(
        "base: plate-1\n", graph, "Assembly #2-1", "expand")
    assert txt == ("subassembly_modes:\n  'Assembly #2-1': expand\n"
                   "base: plate-1\n")
    txt, _ = _set_subassembly_mode_yaml(txt, graph, "servo-1", "expand")
    txt, _ = _set_subassembly_mode_yaml(txt, graph, "Assembly #2-1", "auto")
    assert yaml.safe_load(txt)["subassembly_modes"] == {
        "servo-1": "expand", "Assembly #2-1": "auto"}
    rows = {row["name"]: (row["override"], row["mode_source"]) for row in
            _subassemblies_payload(graph, txt)["subassemblies"]}
    assert rows == {"Assembly #2-1": ("auto", "saved"),
                    "servo-1": ("expand", "saved")}

    txt = _set_subassembly_parent_override_yaml(
        txt, graph, "Assembly #2-1", "plate_1")
    assert _subassembly_parent_overrides(txt) == {"Assembly #2-1": "plate_1"}
    txt = _set_subassembly_parent_override_yaml(txt, graph, "Assembly #2-1", "")
    assert "subassembly_parent_overrides" not in yaml.safe_load(txt)


@pytest.mark.parametrize("spelled", ["Assembly #2-1", "'Assembly #2-1'",
                                     '"Assembly #2-1"'],
                         ids=["plain", "single", "double"])
def test_yaml_map_entry_found_in_any_key_spelling(spelled):
    """Replace and remove find a key written plain (what older versions wrote
    for this name), single- or double-quoted, so no duplicate is left."""
    import yaml

    from sw2robot.editor.webserver import (
        _remove_yaml_map_entry,
        _upsert_yaml_map,
    )

    txt = (f"subassembly_modes:\n  {spelled}: expand\n  servo-1: auto\n"
           "base: plate-1\n")
    out = _upsert_yaml_map(txt, "subassembly_modes", "Assembly #2-1",
                           "no_expand")
    assert out == ("subassembly_modes:\n  servo-1: auto\n"
                   "  'Assembly #2-1': no_expand\nbase: plate-1\n")
    assert yaml.safe_load(out)["subassembly_modes"] == {
        "servo-1": "auto", "Assembly #2-1": "no_expand"}
    out = _remove_yaml_map_entry(txt, "subassembly_modes", "Assembly #2-1")
    assert out == "subassembly_modes:\n  servo-1: auto\nbase: plate-1\n"
    assert yaml.safe_load(out)["subassembly_modes"] == {"servo-1": "auto"}


def test_yaml_map_keys_stay_plain_unless_needed():
    """Sanitized link / joint names stay plain (existing files do not churn);
    a quote inside a name is doubled and still round-trips."""
    import yaml

    from sw2robot.editor.webserver import (
        _remove_yaml_map_entry,
        _upsert_yaml_map,
    )

    out = _upsert_yaml_map("base: z\n", "collapsed_driver_joints",
                           "plate_1__servo_1", "plate_1__servo_1")
    assert out == ("collapsed_driver_joints:\n"
                   "  plate_1__servo_1: plate_1__servo_1\nbase: z\n")
    out = _upsert_yaml_map(out, "subassembly_modes", "O'Brien-1", "expand")
    assert "  'O''Brien-1': expand\n" in out
    assert yaml.safe_load(out)["subassembly_modes"] == {"O'Brien-1": "expand"}
    out = _remove_yaml_map_entry(out, "subassembly_modes", "O'Brien-1")
    assert "subassembly_modes" not in yaml.safe_load(out)


def test_preview_default_no_expand_does_not_change_normal_model():
    import yaml

    from sw2robot.editor.webserver import (
        _collapse_preview_payload,
        _set_subassembly_mode_yaml,
    )
    from sw2robot.exporter.model import build_model

    graph = make_graph()
    txt, _ = _set_subassembly_mode_yaml(
        "base: plate-1\n", graph, "servo-1", "no_expand")

    preview = _collapse_preview_payload(graph, txt)
    assert {row["link_name"] for row in preview["links"]} == {
        "plate_1", "servo_1"}
    normal = build_model(graph, config=yaml.safe_load(txt))
    assert {component.link_name for component in normal.components} == {
        "plate_1", "servo_1__case_1", "servo_1__horn_1"}


def _normal_tree(graph, txt):
    import yaml

    model = build_model(graph, config=yaml.safe_load(txt))
    return (sorted(c.link_name for c in model.components),
            sorted((j.parent, j.child, j.jtype) for j in model.joints))


@pytest.mark.parametrize("rule", ["no_expand:\n- servo-1\n",
                                  "no_expand: [servo-1]\n"],
                         ids=["block", "flow"])
@pytest.mark.parametrize("mode", ["no_expand", "expand", "auto"])
def test_preview_mode_keeps_no_expand_and_normal_model(mode, rule):
    """The preview-only mode writes subassembly_modes and nothing else: the
    ``no_expand:`` rule stays byte-for-byte (block or flow style), so the
    normal build (which never reads subassembly_modes) does not change."""
    from sw2robot.editor.webserver import (
        _set_subassembly_mode_yaml,
        _subassemblies_payload,
    )

    graph = make_graph()
    before = "base: plate-1\n" + rule
    txt, members = _set_subassembly_mode_yaml(before, graph, "servo-1", mode)

    assert txt == f"subassembly_modes:\n  servo-1: {mode}\n" + before
    assert members["no_expand"] == ["servo-1"]
    assert members["expand"] == []
    assert _normal_tree(graph, txt) == _normal_tree(graph, before)
    assert _normal_tree(graph, before)[0] == ["plate_1", "servo_1"]
    row = _subassemblies_payload(graph, txt)["subassemblies"][0]
    assert (row["override"], row["mode_source"]) == (mode, "saved")


def test_preview_mode_keeps_sibling_substring_rule():
    """``expand: [servo-1]`` also matches servo-10.  Setting servo-1's preview
    mode must not delete that rule, so servo-10 stays expanded in the normal
    build and keeps its legacy row in the preview."""
    from sw2robot.editor.webserver import (
        _set_subassembly_mode_yaml,
        _subassemblies_payload,
    )

    graph = make_graph()
    graph.subassemblies["X:/fake/servo_unit.SLDASM"].edges = [
        _edge("case-1", "horn-1",                  # rigid: only expand opens it
              dup(conc([0.005, 0, 0], Z), conc([-0.005, 0, 0], Z),
                  coinc_planes(O, Z)))]
    graph.components.append(_comp("servo-10", "servo_10", xyz=(0.3, 0, 0),
                                  sub=True, path="X:/fake/servo_unit.SLDASM"))
    mount = _edge("plate-1", "servo-10",
                  dup(conc([0.31, 0, 0], Z), conc([0.29, 0, 0], Z),
                      coinc_planes([0.3, 0, 0], Z)))
    for g in mount.mates:
        g.owners = ["plate-1", "servo-10/case-1"]
    graph.edges.append(mount)
    before = "base: plate-1\nexpand:\n- servo-1\n"
    txt, members = _set_subassembly_mode_yaml(
        before, graph, "servo-1", "no_expand")

    assert txt.endswith(before)
    assert members["expand"] == ["servo-1"]
    assert members["retained_shared_legacy_modes"] == ["servo-1"]
    links = _normal_tree(graph, txt)[0]
    assert links == _normal_tree(graph, before)[0]
    assert {"servo_1__case_1", "servo_10__case_1"} <= set(links)
    rows = {row["name"]: row for row in
            _subassemblies_payload(graph, txt)["subassemblies"]}
    assert (rows["servo-1"]["override"], rows["servo-1"]["mode_source"]) == (
        "no_expand", "saved")
    assert (rows["servo-10"]["override"], rows["servo-10"]["mode_source"]) == (
        "expand", "legacy")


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
    comp = "vial_phi30_all.SLDPRT-2/vial_phi30-1"
    link = "vial_phi30_all_SLDPRT_2__vial_phi30_1"
    assert _excluded(comp, link, [link.lower()])      # link-name form
    assert _excluded(comp, link, [comp.lower()])      # component-name form
    assert not _excluded(comp, link, ["unrelated"])
    assert not _excluded(comp, link, ["vial_phi30_all_sldprt_1__vial_phi30_1"])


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
