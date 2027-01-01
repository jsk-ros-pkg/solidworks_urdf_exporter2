import base64
import json

import numpy as np
import pytest

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    CoordinateSystemState,
    GraphState,
    MateEdge,
    ReferenceAxisState,
)
from sw2robot.exporter.sw2urdf_import import reconstruct_sw2urdf_config


def _m4(xyz):
    mat = np.eye(4)
    mat[:3, 3] = np.asarray(xyz, float)
    return [float(x) for x in mat.flatten()]


def _comp(name, xyz):
    return ComponentState(
        name=name,
        link_name=name.replace("-", "_"),
        world=_m4(xyz),
    )


def _coord(name, xyz):
    return CoordinateSystemState(
        name=name,
        document_from_frame=_m4(xyz),
    )


def _axis(name, point, direction):
    return ReferenceAxisState(
        name=name,
        document_point=[float(x) for x in point],
        document_direction=[float(x) for x in direction],
    )


def _edge(a, b, point, direction, mtype="CONCENTRIC"):
    return MateEdge(
        a=a,
        b=b,
        types=[mtype],
        axis_point=[float(x) for x in point],
        axis_dir=[float(x) for x in direction],
        mates=[],
    )


def _graph(include_knee_axis=True):
    comps = [
        _comp("base_link-1", [0.0, 0.0, 0.0]),
        _comp("hip_link-1", [0.0, 0.0, 0.1]),
        _comp("shin-1", [0.0, 0.0, 0.2]),
    ]
    coords = [
        _coord("base_origin", [0.0, 0.0, 0.0]),
        _coord("hip_origin", [0.0, 0.0, 0.1]),   # hip_link-1 -> hip_origin
        _coord("shin_origin", [0.0, 0.0, 0.2]),  # shin-1 -> shin_origin
    ]
    axes = [
        _axis("hip_y", [0.0, 0.0, 0.1], [-1.0, 0.0, 0.0]),
    ]
    if include_knee_axis:
        axes.append(_axis("knee_p", [0.0, 0.0, 0.2], [0.0, -2.0, 0.0]))
    edges = [
        _edge("base_link-1", "hip_link-1", [0.0, 0.0, 0.1], [1.0, 0.0, 0.0]),
        _edge("hip_link-1", "shin-1", [0.0, 0.0, 0.2], [0.0, 1.0, 0.0]),
        # Off-axis contact edge; must NOT be chosen as shin's parent.
        _edge("base_link-1", "shin-1", [0.2, 0.0, 0.2], [0.0, 0.0, 1.0],
              mtype="COINCIDENT"),
    ]
    return GraphState(
        robot_name="sw2",
        source_assembly="sw2.SLDASM",
        components=comps,
        edges=edges,
        ground=["base_link-1"],
        coordinate_systems=coords,
        reference_axes=axes,
    )


def _graph_convention_free(marker=None):
    graph = _graph(include_knee_axis=True)
    graph.coordinate_systems = [
        _coord("Origin_global", [0.0, 0.0, 0.0]),
        _coord("frameA", [0.0, 0.0, 0.1]),
        _coord("frameB", [0.0, 0.0, 0.2]),
    ]
    graph.sw2urdf_marker = marker
    return graph


def _reconstruct(graph):
    return reconstruct_sw2urdf_config(
        graph.components,
        graph.coordinate_systems,
        graph.reference_axes,
        graph.edges,
        graph.ground,
    )


def test_sw2urdf_detection_and_reconstruction():
    graph = _graph(include_knee_axis=True)
    cfg = _reconstruct(graph)
    assert cfg is not None
    assert cfg["root_link"] == "base_link-1"

    # Both origin naming forms are accepted:
    # - hip_link-1 -> hip_origin (drop _link)
    # - shin-1 -> shin_origin (exact stem)
    assert cfg["links"]["hip_link-1"]["origin_name"] == "hip_origin"
    assert cfg["links"]["shin-1"]["origin_name"] == "shin_origin"

    by_name = {joint["name"]: joint for joint in cfg["joints"]}
    assert set(by_name) == {"hip_y", "knee_p"}

    # Child assignment is by axis-line distance to origins.
    assert by_name["hip_y"]["child"] == "hip_link-1"
    assert by_name["knee_p"]["child"] == "shin-1"
    assert by_name["hip_y"]["axis_origin_distance"] == pytest.approx(0.0)
    assert by_name["knee_p"]["axis_origin_distance"] == pytest.approx(0.0)

    # Parent selection rejects the off-axis contact edge base<->shin.
    assert by_name["hip_y"]["parent"] == "base_link-1"
    assert by_name["knee_p"]["parent"] == "hip_link-1"

    # Sign normalization: largest-|component| must be positive.
    np.testing.assert_allclose(by_name["hip_y"]["axis_direction"], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(by_name["knee_p"]["axis_direction"], [0.0, 1.0, 0.0])
    assert by_name["hip_y"]["flipped"] is True
    assert by_name["knee_p"]["flipped"] is True


def test_sw2urdf_detection_negative_without_origins():
    graph = _graph(include_knee_axis=True)
    graph.coordinate_systems = []
    assert _reconstruct(graph) is None


def test_sw2urdf_geometric_route_with_marker():
    graph = _graph_convention_free(marker="URDF Export Configuration (v1.4)")
    model = build_model(graph, config={"sw2urdf_config": "auto"})
    by_name = {j.name: j for j in model.joints}
    assert set(by_name) == {"hip_y", "knee_p"}
    assert by_name["hip_y"].parent == "base_link"
    assert by_name["hip_y"].child == "hip_link"
    assert by_name["knee_p"].parent == "hip_link"
    assert by_name["knee_p"].child == "shin"


def test_sw2urdf_geometric_route_not_attempted_without_marker():
    graph = _graph_convention_free(marker=None)
    model = build_model(graph, config={"sw2urdf_config": "auto"})
    assert [j.name for j in model.joints] == [
        "base_link_1__hip_link_1",
        "hip_link_1__shin_1",
    ]


def test_sw2urdf_geometric_route_falls_back_when_axis_has_no_edge():
    graph = _graph_convention_free(marker="URDF Export Configuration (v1.4)")
    graph.reference_axes = [
        _axis("hip_y", [0.0, 0.0, 0.1], [-1.0, 0.0, 0.0]),
        _axis("knee_p", [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]),
    ]
    model = build_model(graph, config={"sw2urdf_config": "auto"})
    assert [j.name for j in model.joints] == [
        "base_link_1__hip_link_1",
        "hip_link_1__shin_1",
    ]


def test_sw2urdf_require_vs_auto_fallback():
    # Trigger detection but force inconsistency: shin has no axis.
    graph = _graph(include_knee_axis=False)

    model = build_model(graph, config={"sw2urdf_config": "auto"})
    assert len(model.joints) == len(model.components) - 1

    with pytest.raises(RuntimeError, match="sw2urdf_config=require"):
        build_model(graph, config={"sw2urdf_config": "require"})


def test_sw2urdf_user_joint_echo_keeps_config_and_merges_limits():
    # The generated joints.yaml snapshots the applied tree; feeding it back
    # (same parent/child/type) must keep the configured joint name/axis and
    # only take the user's explicit limits.
    graph = _graph(include_knee_axis=True)
    cfg = {"sw2urdf_config": "auto", "joints": [
        {"parent": "base_link-1", "child": "hip_link-1", "type": "revolute",
         "lower": -0.5, "upper": 0.5},
    ]}
    model = build_model(graph, config=cfg)
    by_name = {j.name: j for j in model.joints}
    assert "hip_y" in by_name and "knee_p" in by_name
    assert by_name["hip_y"].lower == -0.5
    assert by_name["hip_y"].upper == 0.5


def test_sw2urdf_user_joint_rewire_overrides_config():
    # A user entry that re-wires a configured child (different parent/type)
    # replaces that configured joint; the others stay.
    graph = _graph(include_knee_axis=True)
    cfg = {"sw2urdf_config": "auto", "joints": [
        {"parent": "base_link-1", "child": "shin-1", "type": "fixed"},
    ]}
    model = build_model(graph, config=cfg)
    by_name = {j.name: j for j in model.joints}
    assert "hip_y" in by_name
    assert "knee_p" not in by_name
    fixed = [j for j in model.joints if j.jtype == "fixed"]
    assert len(fixed) == 1
    assert fixed[0].child == "shin"


def test_sw2urdf_marker_defaults_none_on_older_graph_json():
    payload = json.loads(_graph(include_knee_axis=True).model_dump_json())
    payload.pop("sw2urdf_marker", None)
    payload.pop("sw2urdf_config_xml", None)
    graph = GraphState.model_validate_json(json.dumps(payload))
    assert graph.sw2urdf_marker is None
    assert graph.sw2urdf_config_xml is None


def test_sw2urdf_link_name_collision_falls_back():
    # A non-SW2URDF component whose link name equals a reconstructed stem
    # must not silently produce duplicate URDF link names.
    graph = _graph(include_knee_axis=True)
    stray = _comp("stray-9", [0.5, 0.5, 0.5])
    stray.link_name = "shin"
    graph.components.append(stray)

    model = build_model(graph, config={"sw2urdf_config": "auto"})
    joint_names = {j.name for j in model.joints}
    assert not joint_names & {"hip_y", "knee_p"}

    with pytest.raises(RuntimeError, match="sw2urdf_config=require"):
        build_model(graph, config={"sw2urdf_config": "require"})


# ------------------------------------------- the add-in's default frame names
#
# The add-in's dialog names the root frame 'Origin_global' and, per joint,
# 'Origin_<joint>' (the joint frame) and 'Axis_<joint>' (its axis).  The name
# route reads those without the payload.


def _addin_graph(components, joints, root):
    """``joints``: {joint: (parent, child, origin_xyz, axis_point, axis_dir)}."""
    for comp in components:
        comp.fixed = comp.name == root
    coords = [_coord("Origin_global", [0.0, 0.0, 0.0])]
    axes = []
    edges = []
    for joint, (parent, child, origin, point, direction) in joints.items():
        coords.append(_coord(f"Origin_{joint}", origin))
        axes.append(_axis(f"Axis_{joint}", point, direction))
        edges.append(_edge(parent, child, origin, direction))
    return GraphState(
        robot_name="sw2", source_assembly="sw2.SLDASM",
        components=components, edges=edges, ground=[root],
        coordinate_systems=coords, reference_axes=axes,
        sw2urdf_marker="URDF Export Configuration (v1.4)",
    )


def _two_segment_arm(dist_origin=(0.0, 0.0, 0.3)):
    # Two instances of ONE part: segment-1 and segment-2.
    return _addin_graph(
        [_comp("base-1", [0.0, 0.0, 0.0]),
         _comp("segment-1", [0.0, 0.0, 0.1]),
         _comp("segment-2", [0.0, 0.0, 0.3])],
        {"prox_joint": ("base-1", "segment-1", [0.0, 0.0, 0.1],
                        [0.0, 0.0, 0.1], [1.0, 0.0, 0.0]),
         "dist_joint": ("segment-1", "segment-2", list(dist_origin),
                        [0.0, 0.0, 0.3], [1.0, 0.0, 0.0])},
        root="base-1")


@pytest.mark.parametrize("mate_offset", [0.0, 0.05])
def test_addin_names_tell_collinear_wheel_axes_apart_by_the_joint_origin(mate_offset):
    """Mirrored wheels share ONE axis line, and here both Axis_ features are
    defined at the same point, so only the Origin_<joint> position says which
    wheel each joint drives."""
    graph = _addin_graph(
        [_comp("chassis-1", [0.0, 0.0, 0.0]),
         _comp("left_wheel-1", [0.0, 0.1, 0.0]),
         _comp("right_wheel-1", [0.0, -0.1, 0.0])],
        {"left_joint": ("chassis-1", "left_wheel-1", [0.0, 0.1, 0.0],
                        [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
         "right_joint": ("chassis-1", "right_wheel-1", [0.0, -0.1, 0.0],
                         [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])},
        root="chassis-1")
    graph.edges[0].axis_point = [0.0, 0.1 + mate_offset, 0.0]
    graph.edges[1].axis_point = [0.0, -0.1 - mate_offset, 0.0]
    cfg = _reconstruct(graph)
    assert cfg is not None
    assert cfg["root_link"] == "chassis-1"
    assert {j["name"]: (j["parent"], j["child"]) for j in cfg["joints"]} == {
        "left_joint": ("chassis-1", "left_wheel-1"),
        "right_joint": ("chassis-1", "right_wheel-1"),
    }
    assert cfg["links"]["chassis-1"]["origin_name"] == "Origin_global"
    assert cfg["links"]["left_wheel-1"]["origin_name"] == "Origin_left_joint"
    assert cfg["links"]["right_wheel-1"]["origin_name"] == "Origin_right_joint"


def test_addin_names_decline_a_joint_origin_off_its_axis(capsys):
    """Origin_<joint> must lie on Axis_<joint>; when it does not, the add-in
    branch declines and says which frame is off, rather than guess."""
    graph = _two_segment_arm(dist_origin=(0.0, 0.05, 0.3))
    capsys.readouterr()
    assert _reconstruct(graph) is None
    out = capsys.readouterr().out
    assert "SW2URDF config warning" in out
    assert "Origin_dist_joint" in out


def test_addin_names_warn_about_unpaired_frames(capsys):
    graph = _two_segment_arm()
    graph.coordinate_systems.append(_coord("Origin_lonely", [0.0, 0.0, 0.0]))
    graph.reference_axes.append(_axis("Axis_orphan", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]))
    cfg = _reconstruct(graph)
    assert cfg is not None
    assert {joint["name"] for joint in cfg["joints"]} == {"prox_joint", "dist_joint"}
    out = capsys.readouterr().out
    assert "SW2URDF config warning: add-in frame Axis_orphan has no Origin_orphan" in out
    assert "SW2URDF config warning: add-in frame Origin_lonely has no Axis_lonely" in out


def test_addin_names_give_two_instances_of_one_part_distinct_links():
    """segment-1 and segment-2 share the stem 'segment'; that is two links,
    not a link name collision."""
    graph = _two_segment_arm()
    cfg = _reconstruct(graph)
    assert cfg is not None
    assert cfg["root_link"] == "base-1"
    assert {j["name"]: (j["parent"], j["child"]) for j in cfg["joints"]} == {
        "prox_joint": ("base-1", "segment-1"),
        "dist_joint": ("segment-1", "segment-2"),
    }
    names = [cfg["links"][c]["link_name"] for c in ("base-1", "segment-1", "segment-2")]
    assert len(set(names)) == 3, names

    model = build_model(graph, config={"sw2urdf_config": "auto"})
    assert {j.name for j in model.joints} == {"prox_joint", "dist_joint"}
    assert len({c.link_name for c in model.components}) == len(model.components)


def _pid_blob(name):
    raw = (b"\x10\x00\x00\x00\x01\x00\x00\x00" + b"\xff\xfe\xff"
           + bytes([len(name)]) + name.encode("utf-16-le"))
    return base64.b64encode(raw).decode()


def _payload_xml():
    # Minimal SW2URDF DataContract payload: base_link -> hip_link, one
    # revolute joint naming its RefAxis/CoordSys features explicitly.
    return f'''<Link xmlns:z="http://schemas.microsoft.com/2003/10/Serialization/" xmlns:i="http://www.w3.org/2001/XMLSchema-instance">
  <Attributes>
    <Attribute><AttributeType>name</AttributeType><Value>base_link</Value></Attribute>
  </Attributes>
  <ChildElements/>
  <ElementName>link</ElementName>
  <Children>
    <Link>
      <Attributes>
        <Attribute><AttributeType>name</AttributeType><Value>hip_link</Value></Attribute>
      </Attributes>
      <ChildElements>
        <URDFElement i:type="Joint">
          <Attributes>
            <Attribute z:Id="j1"><AttributeType>name</AttributeType><Value>hip_y</Value></Attribute>
            <Attribute z:Id="j2"><AttributeType>type</AttributeType><Value>revolute</Value></Attribute>
          </Attributes>
          <ChildElements/>
          <ElementName>joint</ElementName>
          <AxisName>hip_y</AxisName>
          <CoordinateSystemName>frameA</CoordinateSystemName>
          <NameAttribute z:Ref="j1"/>
          <TypeAttribute z:Ref="j2"/>
        </URDFElement>
      </ChildElements>
      <ElementName>link</ElementName>
      <Children/>
      <SWComponentPIDs><base64Binary>{_pid_blob("hip_link-1@asm")}</base64Binary></SWComponentPIDs>
    </Link>
  </Children>
  <SWComponentPIDs><base64Binary>{_pid_blob("base_link-1@asm")}</base64Binary></SWComponentPIDs>
</Link>'''


def _payload_graph(config_xml):
    # Convention-free coordsys names and NO marker: neither the name route
    # nor the geometric route can apply, so only the payload route can
    # produce the configured joint names.
    graph = GraphState(
        robot_name="sw2", source_assembly="sw2.SLDASM",
        components=[_comp("base_link-1", [0.0, 0.0, 0.0]),
                    _comp("hip_link-1", [0.0, 0.0, 0.1])],
        edges=[_edge("base_link-1", "hip_link-1",
                     [0.0, 0.0, 0.1], [1.0, 0.0, 0.0])],
        ground=["base_link-1"],
        coordinate_systems=[_coord("Origin_global", [0.0, 0.0, 0.0]),
                            _coord("frameA", [0.0, 0.0, 0.1])],
        reference_axes=[_axis("hip_y", [0.0, 0.0, 0.1], [-1.0, 0.0, 0.0])],
        sw2urdf_config_xml=config_xml,
    )
    return graph


def test_sw2urdf_payload_route_wins_without_naming_convention():
    model = build_model(_payload_graph(_payload_xml()),
                        config={"sw2urdf_config": "auto"})
    by_name = {j.name: j for j in model.joints}
    assert set(by_name) == {"hip_y"}
    assert by_name["hip_y"].jtype == "revolute"
    assert by_name["hip_y"].parent == "base_link"
    assert by_name["hip_y"].child == "hip_link"
    # axis from the NAMED RefAxis feature, sign-normalized to +X
    np.testing.assert_allclose(by_name["hip_y"].axis, [1.0, 0.0, 0.0])


def test_sw2urdf_payload_follows_a_renamed_component():
    # The hip was replaced after the configuration was saved: the PID still
    # stores "hip_link-1", the assembly now has "hip_link_v2-1".  SolidWorks
    # resolves the PID to the new component at extract time.
    graph = _payload_graph(_payload_xml())
    graph.components[1].name = "hip_link_v2-1"
    graph.components[1].link_name = "hip_link_v2-1"
    graph.edges = [_edge("base_link-1", "hip_link_v2-1",
                         [0.0, 0.0, 0.1], [1.0, 0.0, 0.0])]
    model = build_model(graph, config={"sw2urdf_config": "auto"})
    assert [j.name for j in model.joints] != ["hip_y"]  # the stored name fails

    graph.sw2urdf_pid_names = {"hip_link-1@asm": "hip_link_v2-1"}
    model = build_model(graph, config={"sw2urdf_config": "auto"})
    by_name = {j.name: j for j in model.joints}
    assert set(by_name) == {"hip_y"}
    assert by_name["hip_y"].child == "hip_link"


def test_component_pid_blobs_lists_every_stored_id():
    from sw2robot.exporter.sw2urdf_import import component_pid_blobs

    blobs = component_pid_blobs(_payload_xml())
    assert sorted(n for _, names in blobs for n in names) == [
        "base_link-1@asm", "hip_link-1@asm"]
    assert all(isinstance(raw, bytes) and raw for raw, _ in blobs)
    assert component_pid_blobs("<not xml") == []


def test_sw2urdf_payload_malformed_falls_back():
    model = build_model(_payload_graph("<not-a-link/>"),
                        config={"sw2urdf_config": "auto"})
    assert [j.name for j in model.joints] == ["base_link_1__hip_link_1"]


def test_sw2urdf_payload_scoped_coordsys_resolves_via_subassembly():
    # The add-in may reference a CoordSys inside a link sub-assembly; the
    # payload then scopes the name as "frameA <hip_link-1>".  It must resolve
    # through that component's sub-assembly frames (composed with the
    # component world), not fall back to the axis point: the sub coordsys
    # here sits 0.02 ALONG the axis, so the joint anchor lands at x=0.02.
    from sw2robot.exporter.state import SubGraph

    xml = _payload_xml().replace(
        "<CoordinateSystemName>frameA</CoordinateSystemName>",
        "<CoordinateSystemName>frameA &lt;hip_link-1&gt;"
        "</CoordinateSystemName>")
    graph = _payload_graph(xml)
    graph.coordinate_systems = [_coord("Origin_global", [0.0, 0.0, 0.0])]
    for c in graph.components:
        if c.name == "hip_link-1":
            c.part_path = r"C:\cad\hip_link.SLDASM"
    graph.subassemblies = {
        r"C:\cad\hip_link.SLDASM": SubGraph(coordinate_systems=[
            _coord("frameA", [0.02, 0.0, 0.0])]),
    }
    model = build_model(graph, config={"sw2urdf_config": "auto"})
    by_name = {j.name: j for j in model.joints}
    assert set(by_name) == {"hip_y"}
    np.testing.assert_allclose(by_name["hip_y"].xyz, [0.02, 0.0, 0.1],
                               atol=1e-12)



def test_sw2urdf_payload_scoped_coordsys_uses_the_instance_configuration():
    # the scoped instance uses its file in configuration "outboard": the
    # frame must come from that configuration's internals, not from the
    # ones stored under the path alone (the file's first configuration)
    from sw2robot.exporter.instance_tree import subgraph_key
    from sw2robot.exporter.state import SubGraph

    xml = _payload_xml().replace(
        "<CoordinateSystemName>frameA</CoordinateSystemName>",
        "<CoordinateSystemName>frameA &lt;hip_link-1&gt;"
        "</CoordinateSystemName>")
    graph = _payload_graph(xml)
    graph.coordinate_systems = [_coord("Origin_global", [0.0, 0.0, 0.0])]
    path = r"C:\cad\carrier.SLDASM"
    for c in graph.components:
        if c.name == "hip_link-1":
            c.part_path = path
            c.configuration = "outboard"
    graph.subassemblies = {
        path: SubGraph(configuration="inboard", coordinate_systems=[
            _coord("frameA", [-0.04, 0.0, 0.0])]),
        subgraph_key(path, "outboard"): SubGraph(
            configuration="outboard", coordinate_systems=[
                _coord("frameA", [0.04, 0.0, 0.0])]),
    }
    model = build_model(graph, config={"sw2urdf_config": "auto"})
    by_name = {j.name: j for j in model.joints}
    np.testing.assert_allclose(by_name["hip_y"].xyz, [0.04, 0.0, 0.1],
                               atol=1e-12)


def _pid_blob2(*names):
    raw = b"\x10\x00\x00\x00\x02\x00\x00\x00"
    for name in names:
        raw += (b"\xff\xfe\xff" + bytes([len(name)])
                + name.encode("utf-16-le"))
    return base64.b64encode(raw).decode()


def test_sw2urdf_payload_multi_component_link_gets_fixed_members():
    # SW2URDF allows several loose components per link: the first PID acts
    # as the main (tree) component, the rest become rigid FIXED children.
    xml = _payload_xml().replace(
        _pid_blob("hip_link-1@asm"),
        _pid_blob2("hip_link-1@asm", "bracket-1@asm"))
    graph = _payload_graph(xml)
    graph.components.append(_comp("bracket-1", [0.0, 0.1, 0.1]))
    model = build_model(graph, config={"sw2urdf_config": "auto"})
    by_name = {j.name: j for j in model.joints}
    assert "hip_y" in by_name
    fixed = [j for j in model.joints if j.jtype == "fixed"]
    assert len(fixed) == 1
    assert fixed[0].parent == "hip_link"
    assert fixed[0].child == "bracket_1"


def _expanded_link_graph():
    # hip_link-1 is a sub-assembly: a horn turning on the base and a bracket
    # fixed to the sub-assembly's frame with it
    from test_classify_geo import X, conc, dup

    from sw2robot.exporter.state import MateGeo, SubGraph

    graph = _payload_graph(_payload_xml())
    hip = next(c for c in graph.components if c.name == "hip_link-1")
    hip.is_subassembly = True
    hip.part_path = r"C:\cad\hip_link.SLDASM"
    graph.subassemblies = {hip.part_path: SubGraph(
        components=[_comp("horn-1", [0.0, 0.0, 0.0]),
                    _comp("bracket-1", [0.0, 0.0, 0.03])],
        edges=[], ground=["horn-1", "bracket-1"])}
    geos = [MateGeo(**m) for m in dup(conc([0.0, 0.0, 0.1], X))]
    for g in geos:
        g.owners = ["base_link-1", "hip_link-1/horn-1"]
    graph.edges = [MateEdge(a="base_link-1", b="hip_link-1",
                            types=[g.type for g in geos],
                            axis_point=[0.0, 0.0, 0.1], axis_dir=X,
                            mates=geos)]
    return graph


def test_sw2urdf_joint_moves_to_the_part_of_an_expanded_link():
    # a variant expands every sub-assembly, the SW2URDF link components
    # too: the joint must land on the part that carries it, not vanish
    model = build_model(_expanded_link_graph(),
                        config={"sw2urdf_config": "auto",
                                "expand": ["hip_link"]})
    by_name = {j.name: j for j in model.joints}
    assert by_name["hip_y"].jtype == "revolute"
    assert by_name["hip_y"].parent == "base_link"
    assert by_name["hip_y"].child == "hip_link_1__horn_1"
    np.testing.assert_allclose(by_name["hip_y"].axis, [1.0, 0.0, 0.0])
    parent = {j.child: (j.parent, j.jtype) for j in model.joints}
    assert parent["hip_link_1__bracket_1"] == ("hip_link_1__horn_1", "fixed")


def _bolted_across_the_joint(graph):
    """The bracket inside hip_link-1 is also bolted to the base."""
    from test_classify_geo import Z, conc, dup

    from sw2robot.exporter.state import MateGeo

    geos = [MateGeo(**m) for m in dup(conc([0.01, 0.0, 0.03], Z),
                                      conc([-0.01, 0.0, 0.03], Z))]
    for g in geos:
        g.owners = ["base_link-1", "hip_link-1/bracket-1"]
    graph.edges[0].mates.extend(geos)
    graph.edges[0].types.extend(g.type for g in geos)
    return graph


def test_an_expanded_sw2urdf_link_stays_rigid():
    # SW2URDF makes the whole sub-assembly one link: a part of it bolted to
    # the parent link must still move with the link, not stay on the parent
    model = build_model(_bolted_across_the_joint(_expanded_link_graph()),
                        config={"sw2urdf_config": "auto",
                                "expand": ["hip_link"]})
    parent = {j.child: (j.parent, j.jtype) for j in model.joints}
    assert parent["hip_link_1__horn_1"] == ("base_link", "revolute")
    assert parent["hip_link_1__bracket_1"] == ("hip_link_1__horn_1", "fixed")


def test_a_config_row_naming_sw2urdf_links_keeps_the_sw2urdf_joint():
    # the generated joints.yaml restates each SW2URDF joint by link name;
    # with the link expanded the row must still mean that joint -- its
    # limits apply to it -- and not join another part of the link
    model = build_model(
        _bolted_across_the_joint(_expanded_link_graph()),
        config={"sw2urdf_config": "auto", "expand": ["hip_link"],
                "joints": [{"parent": "base_link", "child": "hip_link",
                            "type": "revolute", "lower": -0.4,
                            "upper": 0.7}]})
    into = [(j.name, j.child, j.jtype) for j in model.joints
            if j.child.startswith("hip_link_1__")
            and not j.parent.startswith("hip_link_1__")]
    assert into == [("hip_y", "hip_link_1__horn_1", "revolute")]
    hip = next(j for j in model.joints if j.name == "hip_y")
    assert (hip.lower, hip.upper) == (pytest.approx(-0.4),
                                      pytest.approx(0.7))


def test_sw2urdf_payload_shared_component_fails_partition_check():
    # A component claimed by TWO links (transmission-style config) cannot
    # form a URDF tree; the payload route must fail loudly and fall back.
    xml = _payload_xml().replace(
        _pid_blob("hip_link-1@asm"),
        _pid_blob2("hip_link-1@asm", "base_link-1@asm"))
    graph = _payload_graph(xml)
    model = build_model(graph, config={"sw2urdf_config": "auto"})
    assert [j.name for j in model.joints] == ["base_link_1__hip_link_1"]


def _fixed_hip(xml):
    return xml.replace("<Value>revolute</Value>", "<Value>fixed</Value>")


def test_a_fixed_link_listing_a_held_component_keeps_the_rest():
    # A holder listed both in the base link and in a fixed accessory link
    # stays with the base; the accessory keeps its own component.
    xml = _fixed_hip(_payload_xml().replace(
        _pid_blob("hip_link-1@asm"),
        _pid_blob2("base_link-1@asm", "hip_link-1@asm")))
    model = build_model(_payload_graph(xml), config={"sw2urdf_config": "auto"})
    by_name = {j.name: j for j in model.joints}
    assert by_name["hip_y"].jtype == "fixed"
    assert (by_name["hip_y"].parent, by_name["hip_y"].child) == (
        "base_link", "hip_link")


def test_a_fixed_link_inside_a_held_component_becomes_a_frame():
    # A sensor link naming only a part of the component its mount already
    # holds: no component is left for it, so it is a frame on the mount.
    xml = _fixed_hip(_payload_xml().replace(
        _pid_blob("hip_link-1@asm"), _pid_blob("base_link-1@asm")))
    model = build_model(_payload_graph(xml), config={"sw2urdf_config": "auto"})
    assert "hip_link" in {p.name for p in model.ports}
    assert model.base_link == "base_link"


def test_joints_sharing_a_name_get_unique_names():
    from sw2robot.exporter.sw2urdf_import import reconstruct_sw2urdf_config_from_payload

    def link(name, parent, comp):
        return {"link_name": name, "parent_link_name": parent,
                "components": [f"{comp}@asm"], "main_component": None,
                "joint": {"name": "fixed", "type": "fixed"}}

    graph = GraphState(
        robot_name="r", source_assembly="r.SLDASM",
        components=[_comp("base-1", [0, 0, 0]), _comp("a-1", [0.1, 0, 0]),
                    _comp("b-1", [0.2, 0, 0])],
        coordinate_systems=[_coord("Origin_global", [0, 0, 0])])
    payload = {"root": {"link_name": "base", "components": ["base-1@asm"],
                        "main_component": None},
               "links": [link("a", "base", "a-1"), link("b", "base", "b-1")]}
    cfg = reconstruct_sw2urdf_config_from_payload(
        payload, graph.components, graph.coordinate_systems, [])
    assert sorted(j["name"] for j in cfg["joints"]) == ["fixed", "fixed_2"]


def test_sw2urdf_payload_limits_mirrored_on_axis_flip():
    # The synthetic hip_y axis points -X, so normalization flips it to +X;
    # payload limits are expressed in the ORIGINAL joint coordinate and must
    # be mirrored: (lower, upper) -> (-upper, -lower).
    xml = _payload_xml().replace(
        "<ElementName>joint</ElementName>",
        '''<ChildElements><URDFElement z:Id="LIM" i:type="Limit">
          <Attributes>
            <Attribute z:Id="L1"><AttributeType>lower</AttributeType><Value i:type="a:double" xmlns:a="http://www.w3.org/2001/XMLSchema">-1.0</Value></Attribute>
            <Attribute z:Id="L2"><AttributeType>upper</AttributeType><Value i:type="a:double" xmlns:a="http://www.w3.org/2001/XMLSchema">0.5</Value></Attribute>
          </Attributes>
          <ChildElements/><ElementName>limit</ElementName>
          <LowerAttribute z:Ref="L1"/><UpperAttribute z:Ref="L2"/>
        </URDFElement></ChildElements><ElementName>joint</ElementName>
        <Limit z:Ref="LIM"/>''',
        1)
    graph = _payload_graph(xml)
    model = build_model(graph, config={"sw2urdf_config": "auto"})
    by_name = {j.name: j for j in model.joints}
    assert "hip_y" in by_name
    np.testing.assert_allclose(by_name["hip_y"].axis, [1.0, 0.0, 0.0])
    assert by_name["hip_y"].lower == pytest.approx(-0.5)
    assert by_name["hip_y"].upper == pytest.approx(1.0)


def test_sw2urdf_config_off_accepts_the_yaml_boolean():
    """`sw2urdf_config: off` is the spelling the generated joints.yaml
    documents, and YAML turns a bare `off` into the boolean False -- which
    used to be rejected as an unknown mode, leaving the embedded config
    APPLIED when the user had asked for the opposite."""
    import yaml

    graph = _graph_convention_free(marker="URDF Export Configuration (v1.4)")
    cfg = yaml.safe_load("sw2urdf_config: off\n")
    assert cfg == {"sw2urdf_config": False}

    applied = build_model(graph, config={"sw2urdf_config": "auto"})
    assert {j.name for j in applied.joints} == {"hip_y", "knee_p"}

    off = build_model(graph, config=cfg)
    assert [j.name for j in off.joints] == [
        "base_link_1__hip_link_1",
        "hip_link_1__shin_1",
    ]
    # and the boolean TRUE keeps the default
    on = build_model(graph, config=yaml.safe_load("sw2urdf_config: yes\n"))
    assert {j.name for j in on.joints} == {"hip_y", "knee_p"}


# ----------------------------------------------------- sw2urdf_compat mode


def _doubles(values):
    return "".join(f"<double>{v}</double>" for v in values)


def _axis_element(xyz):
    return f'''<URDFElement i:type="Axis">
          <Attributes>
            <Attribute><AttributeType>xyz</AttributeType>
              <Value i:type="ArrayOfdouble">{_doubles(xyz)}</Value></Attribute>
          </Attributes>
          <ChildElements/><ElementName>axis</ElementName>
        </URDFElement>'''


def _inertial_element(mass, com, inertia):
    keys = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
    cells = "".join(
        f'<Attribute><AttributeType>{k}</AttributeType>'
        f'<Value i:type="double">{v}</Value></Attribute>'
        for k, v in zip(keys, inertia))
    return f'''<URDFElement i:type="Inertial">
        <Attributes/>
        <ChildElements>
          <URDFElement i:type="Origin">
            <Attributes>
              <Attribute><AttributeType>xyz</AttributeType>
                <Value i:type="ArrayOfdouble">{_doubles(com)}</Value></Attribute>
              <Attribute><AttributeType>rpy</AttributeType>
                <Value i:type="ArrayOfdouble">{_doubles((0, 0, 0))}</Value></Attribute>
            </Attributes>
            <ChildElements/><ElementName>origin</ElementName>
          </URDFElement>
          <URDFElement i:type="Mass">
            <Attributes><Attribute><AttributeType>value</AttributeType>
              <Value i:type="double">{mass}</Value></Attribute></Attributes>
            <ChildElements/><ElementName>mass</ElementName>
          </URDFElement>
          <URDFElement i:type="Inertia">
            <Attributes>{cells}</Attributes>
            <ChildElements/><ElementName>inertia</ElementName>
          </URDFElement>
        </ChildElements>
        <ElementName>inertial</ElementName>
      </URDFElement>'''


_ROOT_INERTIAL = (2.5, (0.01, 0.02, 0.03), (0.4, 0.0, 0.0, 0.5, 0.0, 0.6))
_HIP_INERTIAL = (0.75, (0.0, 0.0, -0.04), (0.1, 0.01, 0.0, 0.2, 0.0, 0.3))


def _payload_xml_full(axis_xyz=(-1.0, 0.0, 0.0)):
    """The fixture payload with what a real add-in export also carries: the
    authored joint axis (with its sign) and a complete inertial per link."""
    return f'''<Link xmlns:z="http://schemas.microsoft.com/2003/10/Serialization/" xmlns:i="http://www.w3.org/2001/XMLSchema-instance">
  <Attributes>
    <Attribute><AttributeType>name</AttributeType><Value>base_link</Value></Attribute>
  </Attributes>
  <ChildElements>{_inertial_element(*_ROOT_INERTIAL)}</ChildElements>
  <ElementName>link</ElementName>
  <Children>
    <Link>
      <Attributes>
        <Attribute><AttributeType>name</AttributeType><Value>hip_link</Value></Attribute>
      </Attributes>
      <ChildElements>
        {_inertial_element(*_HIP_INERTIAL)}
        <URDFElement i:type="Joint">
          <Attributes>
            <Attribute z:Id="j1"><AttributeType>name</AttributeType><Value>hip_y</Value></Attribute>
            <Attribute z:Id="j2"><AttributeType>type</AttributeType><Value>revolute</Value></Attribute>
          </Attributes>
          <ChildElements>
            {_axis_element(axis_xyz)}
            <URDFElement z:Id="LIM" i:type="Limit">
              <Attributes>
                <Attribute z:Id="L1"><AttributeType>lower</AttributeType><Value i:type="double">-1.0</Value></Attribute>
                <Attribute z:Id="L2"><AttributeType>upper</AttributeType><Value i:type="double">0.5</Value></Attribute>
              </Attributes>
              <ChildElements/><ElementName>limit</ElementName>
              <LowerAttribute z:Ref="L1"/><UpperAttribute z:Ref="L2"/>
            </URDFElement>
          </ChildElements>
          <ElementName>joint</ElementName>
          <AxisName>hip_y</AxisName>
          <CoordinateSystemName>frameA</CoordinateSystemName>
          <NameAttribute z:Ref="j1"/>
          <TypeAttribute z:Ref="j2"/>
          <Limit z:Ref="LIM"/>
        </URDFElement>
      </ChildElements>
      <ElementName>link</ElementName>
      <Children/>
      <SWComponentPIDs><base64Binary>{_pid_blob("hip_link-1@asm")}</base64Binary></SWComponentPIDs>
    </Link>
  </Children>
  <SWComponentPIDs><base64Binary>{_pid_blob("base_link-1@asm")}</base64Binary></SWComponentPIDs>
</Link>'''


def test_sw2urdf_compat_keeps_the_authored_axis_sign_and_limits():
    """`auto` normalises the undirected RefAxis to a canonical sign and
    mirrors the payload limits to match; `sw2urdf_compat` reproduces the
    own export instead, so the axis keeps its authored -X and the limits are
    written exactly as the author left them."""
    graph = _payload_graph(_payload_xml_full(axis_xyz=(-1.0, 0.0, 0.0)))

    auto = {j.name: j for j in build_model(
        graph, config={"sw2urdf_config": "auto"}).joints}
    np.testing.assert_allclose(auto["hip_y"].axis, [1.0, 0.0, 0.0])
    assert auto["hip_y"].lower == pytest.approx(-0.5)
    assert auto["hip_y"].upper == pytest.approx(1.0)

    compat = {j.name: j for j in build_model(
        graph, config={"sw2urdf_config": "sw2urdf_compat"}).joints}
    np.testing.assert_allclose(compat["hip_y"].axis, [-1.0, 0.0, 0.0])
    assert compat["hip_y"].lower == pytest.approx(-1.0)
    assert compat["hip_y"].upper == pytest.approx(0.5)


def test_sw2urdf_compat_takes_the_payload_inertial():
    """The add-in stores the mass properties it computed from the CAD, in the
    link frame.  `sw2urdf_compat` emits those; `auto` keeps deriving its own."""
    graph = _payload_graph(_payload_xml_full())

    auto = build_model(graph, config={"sw2urdf_config": "auto"})
    assert all(c.inertial_override is None for c in auto.components)

    model = build_model(graph, config={"sw2urdf_config": "sw2urdf_compat"})
    by_link = {c.link_name: c for c in model.components}
    hip = by_link["hip_link"].inertial_override
    assert hip["mass"] == pytest.approx(_HIP_INERTIAL[0])
    np.testing.assert_allclose(hip["com"], _HIP_INERTIAL[1])
    np.testing.assert_allclose(hip["inertia"], _HIP_INERTIAL[2])
    assert by_link["base_link"].inertial_override["mass"] == pytest.approx(
        _ROOT_INERTIAL[0])


def test_sw2urdf_compat_skips_the_inertial_of_a_bundled_link(capsys):
    """A link bundling extra components leaves them as separate fixed links
    that carry their own inertial, so the add-in's whole-link value must NOT
    be copied onto the main component -- that would double-count."""
    xml = _payload_xml_full().replace(
        _pid_blob("hip_link-1@asm"),
        _pid_blob2("hip_link-1@asm", "bracket-1@asm"))
    graph = _payload_graph(xml)
    graph.components.append(_comp("bracket-1", [0.0, 0.1, 0.1]))

    model = build_model(graph, config={"sw2urdf_config": "sw2urdf_compat"})
    by_link = {c.link_name: c for c in model.components}
    assert by_link["hip_link"].inertial_override is None
    assert by_link["base_link"].inertial_override is not None
    assert "compat inertial skipped" in capsys.readouterr().out


def test_sw2urdf_compat_refuses_a_graph_without_the_payload():
    """sw2urdf_compat reproduces the add-in's OWN output, which only the payload
    route can do -- without a payload it must fail rather than quietly
    reconstruct something close."""
    graph = _graph(include_knee_axis=True)
    graph.sw2urdf_config_xml = None
    with pytest.raises(RuntimeError, match="sw2urdf_compat"):
        build_model(graph, config={"sw2urdf_config": "sw2urdf_compat"})


def test_the_build_log_counts_continuous_joints():
    from types import SimpleNamespace

    from sw2robot.exporter.model import _joint_type_summary

    joints = [SimpleNamespace(jtype=t) for t in
              ("continuous", "continuous", "revolute", "fixed")]
    assert _joint_type_summary(joints) == \
        "1 revolute, 2 continuous, 0 prismatic, 1 fixed"
    # without continuous joints the line reads as it always did
    assert _joint_type_summary(joints[2:]) == \
        "1 revolute, 0 prismatic, 1 fixed"


def test_actuated_joints_only_leaves_an_sw2urdf_joint_alone():
    # no motor anywhere, yet the configuration's author defined the hip
    model = build_model(_payload_graph(_payload_xml()),
                        config={"sw2urdf_config": "auto",
                                "actuated_joints_only": True})
    by_name = {j.name: j for j in model.joints}
    assert by_name["hip_y"].jtype == "revolute"


def test_sw2urdf_geometric_tied_assignment_of_collinear_axes_is_ambiguous(capsys):
    # Two axes on one line, each pair's mate geometry on that line too.  Both ways of giving
    # the axes to the pairs cost the same (0.2 + 0.2 == 0.3 + 0.1), so step 1 must refuse to
    # pick one instead of guessing.
    from sw2robot.exporter.sw2urdf_import.geometric import (
        reconstruct_sw2urdf_config_geometric,
    )
    comps = [
        _comp("body-1", [0.0, 0.0, 0.0]),
        _comp("left-1", [0.2, 0.0, 0.1]),
        _comp("right-1", [0.3, 0.0, 0.1]),
    ]
    coords = [_coord("Origin_global", [0.0, 0.0, 0.0])]
    axes = [
        _axis("axis_a", [0.0, 0.0, 0.1], [1.0, 0.0, 0.0]),
        _axis("axis_b", [0.1, 0.0, 0.1], [1.0, 0.0, 0.0]),
    ]
    edges = [
        _edge("body-1", "left-1", [0.2, 0.0, 0.1], [1.0, 0.0, 0.0]),
        _edge("body-1", "right-1", [0.3, 0.0, 0.1], [1.0, 0.0, 0.0]),
    ]
    capsys.readouterr()
    cfg = reconstruct_sw2urdf_config_geometric(comps, coords, axes, edges, ["body-1"])
    out = capsys.readouterr().out
    assert cfg is None
    assert "geometric step 1 failed" in out
    assert "ambiguous" in out


def test_sw2urdf_geometric_more_axes_than_pairs_says_so(capsys):
    # Two axes on one line but only one mate pair on it: the axes cannot each get their
    # own pair, which is not a tie between two assignments.
    from sw2robot.exporter.sw2urdf_import.geometric import (
        reconstruct_sw2urdf_config_geometric,
    )
    comps = [_comp("body-1", [0.0, 0.0, 0.0]), _comp("left-1", [0.2, 0.0, 0.1])]
    coords = [_coord("Origin_global", [0.0, 0.0, 0.0])]
    axes = [
        _axis("axis_a", [0.0, 0.0, 0.1], [1.0, 0.0, 0.0]),
        _axis("axis_b", [0.1, 0.0, 0.1], [1.0, 0.0, 0.0]),
    ]
    edges = [_edge("body-1", "left-1", [0.2, 0.0, 0.1], [1.0, 0.0, 0.0])]
    capsys.readouterr()
    cfg = reconstruct_sw2urdf_config_geometric(comps, coords, axes, edges, ["body-1"])
    out = capsys.readouterr().out
    assert cfg is None
    assert "cannot each get their own component pair (2 axes, 1 distinct pairs" in out
    assert "ambiguous" not in out


def test_sw2urdf_geometric_copy_outside_the_tree_keeps_bare_link_name():
    # A second copy of the shin that no axis reaches is not a link of the tree, so the
    # shin in the tree keeps its bare name.
    from sw2robot.exporter.sw2urdf_import.geometric import (
        reconstruct_sw2urdf_config_geometric,
    )
    graph = _graph_convention_free(marker="URDF Export Configuration (v1.4)")
    graph.components.append(_comp("shin-2", [1.0, 1.0, 1.0]))
    cfg = reconstruct_sw2urdf_config_geometric(
        graph.components, graph.coordinate_systems, graph.reference_axes,
        graph.edges, graph.ground)
    assert cfg is not None
    assert "shin-2" not in cfg["links"]
    assert cfg["links"]["shin-1"]["link_name"] == "shin"


def _compat_hip(config, **hip):
    """``hip_link``'s inertial as the URDF writes it, in a build of the
    payload graph with ``config`` and ``hip`` set on its part."""
    from sw2robot.exporter.mass_model import link_inertial

    graph = _payload_graph(_payload_xml_full())
    for field, value in hip.items():
        setattr(graph.components[1], field, value)
    model = build_model(graph, config=config)
    (comp,) = [c for c in model.components if c.link_name == "hip_link"]
    return comp, link_inertial(comp, None, None)


def test_sw2urdf_compat_scales_the_payload_inertial_by_a_densities_entry():
    """A `densities:` entry wins over the add-in's numbers: without a
    SolidWorks solid, the add-in's inertial is scaled by the new density
    over the material's, the com kept, and the URDF comment's density is
    the one used.  Without the entry the add-in's values stay as they are."""
    compat = {"sw2urdf_config": "sw2urdf_compat"}
    _, plain = _compat_hip(compat, density=1000.0)
    assert plain["method"] == "sw2urdf"
    assert plain["mass"] == _HIP_INERTIAL[0]
    assert plain["inertia"] == _HIP_INERTIAL[2]

    comp, dense = _compat_hip(dict(compat, densities={"hip_link": 2000.0}),
                              density=1000.0)
    assert dense["method"] == "sw2urdf_volume"
    assert dense["mass"] == pytest.approx(2 * _HIP_INERTIAL[0])
    np.testing.assert_allclose(dense["com"], _HIP_INERTIAL[1])
    np.testing.assert_allclose(dense["inertia"],
                               [2 * v for v in _HIP_INERTIAL[2]])
    assert comp.density == 2000.0


def test_sw2urdf_compat_densities_entry_matches_the_default_mode():
    """With a SolidWorks solid, a `densities:` entry gives in compat mode
    what it gives in the default mode: density x the solid's volume."""
    solid = {"density": 1000.0, "sw_mass": 0.5, "sw_com": [0.0, 0.0, 0.01],
             "sw_inertia": [1e-3, 0.0, 0.0, 2e-3, 0.0, 3e-3]}
    dens = {"densities": {"hip_link": 3000.0}}
    _, auto = _compat_hip(dict(dens, sw2urdf_config="auto"), **solid)
    _, compat = _compat_hip(dict(dens, sw2urdf_config="sw2urdf_compat"),
                            **solid)
    assert compat["method"] == auto["method"] == "solidworks_volume"
    assert compat["mass"] == pytest.approx(1.5)
    assert compat["mass"] == pytest.approx(auto["mass"])
    np.testing.assert_allclose(compat["com"], auto["com"])
    np.testing.assert_allclose(compat["inertia"], auto["inertia"])


# ------------------------------- a generated joints.yaml under sw2urdf_compat
#
# A build without the line gives the add-in's axis the canonical sign and
# turns its range with it; the joints.yaml it writes must not hold that sign
# as if a person had chosen it, or adding `sw2urdf_config: sw2urdf_compat`
# to the file reverses the joint against the add-in's own URDF.


def _hip_row(**values):
    return dict({"parent": "base_link-1", "child": "hip_link-1",
                 "type": "revolute", "name": "hip_y"}, **values)


def _compat_joint(row):
    graph = _payload_graph(_payload_xml_full(axis_xyz=(-1.0, 0.0, 0.0)))
    model = build_model(graph, config={"sw2urdf_config": "sw2urdf_compat",
                                       "joints": [row]})
    return {j.name: j for j in model.joints}["hip_y"]


def _mated_against_the_canonical_sign():
    """The payload graph with the hinge's mate along the authored -X: the
    canonical +X a build outside compat gives the joint differs from the
    mate's, so the template it writes states ``axis_dir``."""
    graph = _payload_graph(_payload_xml_full(axis_xyz=(-1.0, 0.0, 0.0)))
    graph.edges = [_edge("base_link-1", "hip_link-1",
                         [0.0, 0.0, 0.1], [-1.0, 0.0, 0.0])]
    return graph


def _template(graph, path):
    import yaml

    from sw2robot.exporter import jointcfg

    jointcfg.write_template(
        build_model(graph, config={"sw2urdf_config": "auto"}), str(path))
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_a_template_switched_to_compat_gives_the_authored_sign(tmp_path,
                                                               capsys):
    graph = _mated_against_the_canonical_sign()
    cfg = _template(graph, tmp_path / "robot.joints.yaml")
    (row,) = [r for r in cfg["joints"] if r.get("name") == "hip_y"]
    # the template states the sign of the mode it was built in, and leaves
    # the range to the add-in's
    assert row["axis_dir"] == [1, 0, 0]
    assert "lower" not in row and "upper" not in row
    capsys.readouterr()
    hip = {j.name: j for j in build_model(
        graph, config=dict(cfg, sw2urdf_config="sw2urdf_compat")).joints}[
            "hip_y"]
    np.testing.assert_allclose(hip.axis, [-1.0, 0.0, 0.0])
    assert (hip.lower, hip.upper) == pytest.approx((-1.0, 0.5))
    # the normal case after adding the line: information, not a warning
    (line,) = [ln for ln in capsys.readouterr().out.splitlines()
               if "hip_y (axis_dir)" in ln]
    assert "WARN" not in line and "!!!" not in line
    assert "flip_axis: true" in line


def test_an_older_template_row_keeps_the_authored_sign_in_compat(capsys):
    # what earlier versions wrote: the canonical +X and the range turned
    hip = _compat_joint(_hip_row(axis_dir=[1.0, 0.0, 0.0],
                                 lower=-0.5, upper=1.0))
    np.testing.assert_allclose(hip.axis, [-1.0, 0.0, 0.0])
    assert (hip.lower, hip.upper) == pytest.approx((-1.0, 0.5))
    out = capsys.readouterr().out
    assert "hip_y (axis_dir, lower, upper)" in out
    assert "flip_axis" in out


def test_a_flip_in_compat_turns_the_authored_axis(capsys):
    # the editor's flip: flip_axis with the range in the flipped sense
    hip = _compat_joint(_hip_row(flip_axis=True, lower=-0.5, upper=1.0))
    np.testing.assert_allclose(hip.axis, [1.0, 0.0, 0.0])
    assert (hip.lower, hip.upper) == pytest.approx((-0.5, 1.0))
    # on a row an earlier version wrote, the flip turns the authored sign
    hip = _compat_joint(_hip_row(flip_axis=True, axis_dir=[1.0, 0.0, 0.0],
                                 lower=-0.5, upper=1.0))
    np.testing.assert_allclose(hip.axis, [1.0, 0.0, 0.0])
    assert (hip.lower, hip.upper) == pytest.approx((-0.5, 1.0))


def test_a_range_of_the_rows_own_stays_in_compat():
    hip = _compat_joint(_hip_row(lower=-0.25, upper=0.25))
    np.testing.assert_allclose(hip.axis, [-1.0, 0.0, 0.0])
    assert (hip.lower, hip.upper) == pytest.approx((-0.25, 0.25))


def _urdf_joint(pkg, name):
    import xml.etree.ElementTree as ET

    (urdf,) = (pkg / "urdf").glob("*.urdf")
    joint = next(j for j in ET.parse(urdf).getroot().iter("joint")
                 if j.get("name") == name)
    return (joint.get("type"),
            [float(x) for x in joint.find("axis").get("xyz").split()],
            [float(x) for x in joint.find("origin").get("xyz").split()])


@pytest.mark.parametrize("compat", [False, True])
@pytest.mark.parametrize("jtype", ["prismatic", "continuous"])
def test_an_editor_type_change_keeps_the_add_in_joints_axis(tmp_path, compat,
                                                            jtype):
    """Changing only the type of an add-in joint in the editor replaces the
    add-in's joint with the row; the row's axis and range are still what
    the build wrote, so the joint keeps its axis, sign and origin in the
    default mode, and the authored sign under sw2urdf_compat."""
    import contextlib
    import io

    from test_config_invariants import _post, _serve

    from sw2robot.exporter.export import build

    pkg = tmp_path / "robot"
    pkg.mkdir()
    _mated_against_the_canonical_sign().save(str(pkg / "graph.json"))
    with contextlib.redirect_stdout(io.StringIO()):
        build(str(pkg), check_geometry=False)
    with _serve(pkg) as base:
        if compat:
            code, reply = _post(base, "/api/set_sw2urdf_mode",
                                {"mode": "sw2urdf_compat"})
            assert code == 200, reply
        _, axis, origin = _urdf_joint(pkg, "hip_y")
        np.testing.assert_allclose(axis, [-1.0 if compat else 1.0, 0, 0])
        code, reply = _post(base, "/api/set_types", {"changes": [
            {"child": "hip_link", "type": jtype}]})
        assert code == 200, reply
    got_type, got_axis, got_origin = _urdf_joint(pkg, "hip_y")
    assert got_type == jtype
    np.testing.assert_allclose(got_axis, axis)
    np.testing.assert_allclose(got_origin, origin)
