"""SW2URDF payload joints whose reference axis lives in a nested document (#89).

The add-in names an axis drawn inside a sub-assembly or part by that
component's instance path: ``"prismatic_axis <sub-1>"``.  Its payload carries
no axis vector for such a joint (the add-in computes it at export time), so
the payload route must find the axis in the component's own document and
move it into the assembly frame with the instance's world transform -- the
same lookup a nested coordinate system already gets (#69).
"""

import base64
from xml.sax.saxutils import escape

import numpy as np
import pytest

from sw2robot.exporter.instance_tree import subgraph_key
from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    CoordinateSystemState,
    GraphState,
    ReferenceAxisState,
    SubGraph,
)

_NS = ('xmlns:z="http://schemas.microsoft.com/2003/10/Serialization/" '
       'xmlns:i="http://www.w3.org/2001/XMLSchema-instance"')

SUB = r"C:\cad\slide_module.SLDASM"
CARRIAGE = r"C:\cad\carriage.SLDPRT"

# sub-1 is turned 90 degrees about Z and moved 1 m along X: its local X is
# the assembly's Y, so an axis read without the instance transform points
# the wrong way and sits in the wrong place.
_SUB_WORLD = np.array([[0.0, -1.0, 0.0, 1.0],
                       [1.0, 0.0, 0.0, 0.0],
                       [0.0, 0.0, 1.0, 0.0],
                       [0.0, 0.0, 0.0, 1.0]])
_LOCAL_POINT = [0.2, 0.0, 0.05]
_LOCAL_DIR = [1.0, 0.0, 0.0]
_WORLD_POINT = [1.0, 0.2, 0.05]
_WORLD_DIR = [0.0, 1.0, 0.0]


def _flat(mat):
    return [float(x) for x in np.asarray(mat, float).flatten()]


def _m4(xyz):
    mat = np.eye(4)
    mat[:3, 3] = np.asarray(xyz, float)
    return _flat(mat)


def _axis(name):
    return ReferenceAxisState(name=name, document_point=list(_LOCAL_POINT),
                              document_direction=list(_LOCAL_DIR))


def _pids(*names):
    raw = (len(names) * 8 + 8).to_bytes(4, "little") \
        + len(names).to_bytes(4, "little")
    for name in names:
        raw += (b"\xff\xfe\xff" + bytes([len(name)])
                + name.encode("utf-16-le"))
    return base64.b64encode(raw).decode()


def _link(name, pids, children=(), joint=None):
    """One <Link> of the add-in's payload.  ``joint`` is
    ``(name, type, axis_name)``; the joint carries no axis vector, as the
    add-in leaves it for a joint whose axis is a nested reference axis."""
    joint_xml = ""
    if joint:
        jname, jtype, axis = joint
        joint_xml = f'''<URDFElement i:type="Joint">
          <Attributes>
            <Attribute z:Id="{name}1"><AttributeType>name</AttributeType><Value>{jname}</Value></Attribute>
            <Attribute z:Id="{name}2"><AttributeType>type</AttributeType><Value>{jtype}</Value></Attribute>
          </Attributes>
          <ChildElements/>
          <ElementName>joint</ElementName>
          <AxisName>{escape(axis or "")}</AxisName>
          <CoordinateSystemName></CoordinateSystemName>
          <NameAttribute z:Ref="{name}1"/>
          <TypeAttribute z:Ref="{name}2"/>
        </URDFElement>'''
    kids = "".join(children)
    return f'''<Link{"" if joint else " " + _NS}>
  <Attributes>
    <Attribute><AttributeType>name</AttributeType><Value>{name}</Value></Attribute>
  </Attributes>
  <ChildElements>{joint_xml}</ChildElements>
  <ElementName>link</ElementName>
  <Children>{kids}</Children>
  <SWComponentPIDs><base64Binary>{_pids(*pids)}</base64Binary></SWComponentPIDs>
</Link>'''


def _payload(child_pid, axis_name):
    return _link("base_link", ["base-1@robot"], children=[
        _link("slider", [child_pid],
              joint=("slide", "prismatic", axis_name)),
    ])


def _build(graph):
    model = build_model(graph, config={"sw2urdf_config": "require",
                                       "up_axis": "y"})
    return next(j for j in model.joints if j.name == "slide")


def _assert_along_world_axis(joint):
    assert joint.jtype == "prismatic"
    axis = np.asarray(joint.axis, float)
    # the sign is canonicalised outside compat mode; the line is what counts
    alignment = abs(float(np.dot(axis / np.linalg.norm(axis), _WORLD_DIR)))
    assert np.isclose(alignment, 1.0), joint.axis
    np.testing.assert_allclose(joint.xyz, _WORLD_POINT, atol=1e-9)


def test_axis_inside_a_sub_assembly_drives_the_joint():
    graph = GraphState(
        robot_name="robot", source_assembly="robot.SLDASM",
        components=[
            ComponentState(name="base-1", link_name="base_1", world=_m4([0, 0, 0])),
            ComponentState(name="sub-1", link_name="sub_1",
                           world=_flat(_SUB_WORLD), part_path=SUB,
                           is_subassembly=True)],
        ground=["base-1"],
        coordinate_systems=[CoordinateSystemState(
            name="Origin_global", document_from_frame=_m4([0, 0, 0]))],
        sw2urdf_config_xml=_payload("sub-1@robot", "prismatic_axis <sub-1>"),
        subassemblies={SUB: SubGraph(
            components=[ComponentState(name="carriage-1",
                                       link_name="carriage_1",
                                       world=_m4([0, 0, 0]),
                                       part_path=CARRIAGE)],
            ground=["carriage-1"],
            reference_axes=[_axis("prismatic_axis")])})

    _assert_along_world_axis(_build(graph))


def test_axis_inside_a_part_drives_the_joint():
    # the same axis drawn in a PART document, the part placed directly in
    # the top assembly
    graph = GraphState(
        robot_name="robot", source_assembly="robot.SLDASM",
        components=[
            ComponentState(name="base-1", link_name="base_1", world=_m4([0, 0, 0])),
            ComponentState(name="carriage-1", link_name="carriage_1",
                           world=_flat(_SUB_WORLD), part_path=CARRIAGE)],
        ground=["base-1"],
        coordinate_systems=[CoordinateSystemState(
            name="Origin_global", document_from_frame=_m4([0, 0, 0]))],
        sw2urdf_config_xml=_payload("carriage-1@robot",
                                    "prismatic_axis <carriage-1>"),
        part_reference_axes={CARRIAGE: [_axis("prismatic_axis")]})

    _assert_along_world_axis(_build(graph))


def test_axis_inside_a_part_of_a_sub_assembly_drives_the_joint():
    # the add-in scopes it by the full instance path of the nested part
    graph = GraphState(
        robot_name="robot", source_assembly="robot.SLDASM",
        components=[
            ComponentState(name="base-1", link_name="base_1", world=_m4([0, 0, 0])),
            ComponentState(name="sub-1", link_name="sub_1",
                           world=_flat(_SUB_WORLD), part_path=SUB,
                           is_subassembly=True)],
        ground=["base-1"],
        coordinate_systems=[CoordinateSystemState(
            name="Origin_global", document_from_frame=_m4([0, 0, 0]))],
        sw2urdf_config_xml=_payload("sub-1@robot",
                                    "prismatic_axis <sub-1/carriage-1>"),
        subassemblies={SUB: SubGraph(
            components=[ComponentState(name="carriage-1",
                                       link_name="carriage_1",
                                       world=_m4([0, 0, 0]),
                                       part_path=CARRIAGE)],
            ground=["carriage-1"])},
        part_reference_axes={CARRIAGE: [_axis("prismatic_axis")]})

    _assert_along_world_axis(_build(graph))


def test_a_top_level_axis_is_still_found_first():
    # unchanged behaviour: an axis of the top assembly, named plainly
    graph = GraphState(
        robot_name="robot", source_assembly="robot.SLDASM",
        components=[
            ComponentState(name="base-1", link_name="base_1", world=_m4([0, 0, 0])),
            ComponentState(name="sub-1", link_name="sub_1",
                           world=_flat(_SUB_WORLD), part_path=SUB,
                           is_subassembly=True)],
        ground=["base-1"],
        coordinate_systems=[CoordinateSystemState(
            name="Origin_global", document_from_frame=_m4([0, 0, 0]))],
        reference_axes=[ReferenceAxisState(
            name="slide_axis", document_point=list(_WORLD_POINT),
            document_direction=list(_WORLD_DIR))],
        sw2urdf_config_xml=_payload("sub-1@robot", "slide_axis"),
        subassemblies={SUB: SubGraph(
            components=[ComponentState(name="carriage-1",
                                       link_name="carriage_1",
                                       world=_m4([0, 0, 0]),
                                       part_path=CARRIAGE)],
            ground=["carriage-1"])})

    _assert_along_world_axis(_build(graph))


MODULE = r"C:\cad\module.SLDASM"


def _nested_graph(axis_name, subassemblies, configuration=None, **fields):
    """module-1, unmoved, holds slide-1, turned and moved as _SUB_WORLD."""
    return GraphState(
        robot_name="robot", source_assembly="robot.SLDASM",
        components=[
            ComponentState(name="base-1", link_name="base_1",
                           world=_m4([0, 0, 0])),
            ComponentState(name="module-1", link_name="module_1",
                           world=_m4([0, 0, 0]), part_path=MODULE,
                           is_subassembly=True)],
        ground=["base-1"],
        coordinate_systems=[CoordinateSystemState(
            name="Origin_global", document_from_frame=_m4([0, 0, 0]))],
        sw2urdf_config_xml=_payload("module-1@robot", axis_name),
        subassemblies={
            MODULE: SubGraph(
                components=[ComponentState(
                    name="slide-1", link_name="slide_1",
                    world=_flat(_SUB_WORLD), part_path=SUB,
                    is_subassembly=True, configuration=configuration)],
                ground=["slide-1"]),
            **subassemblies}, **fields)


def _other_axis(name):
    return ReferenceAxisState(name=name, document_point=[0.0, 0.0, 0.0],
                              document_direction=[0.0, 0.0, 1.0])


def test_axis_of_a_sub_assembly_inside_a_sub_assembly():
    _assert_along_world_axis(_build(_nested_graph(
        "prismatic_axis <module-1/slide-1>",
        {SUB: SubGraph(reference_axes=[_axis("prismatic_axis")])})))


def test_a_nested_instance_is_read_where_the_assembly_poses_it():
    # a flexible module-1 holds slide-1 elsewhere than its own file does
    graph = _nested_graph(
        "prismatic_axis <module-1/slide-1>",
        {SUB: SubGraph(reference_axes=[_axis("prismatic_axis")])},
        deep_worlds={"module-1/slide-1": _flat(_SUB_WORLD)})
    graph.subassemblies[MODULE].components[0].world = _m4([0, 0, 3])
    _assert_along_world_axis(_build(graph))


def test_a_nested_instance_is_read_in_its_own_configuration():
    _assert_along_world_axis(_build(_nested_graph(
        "prismatic_axis <module-1/slide-1>",
        {SUB: SubGraph(configuration="short",
                       reference_axes=[_other_axis("prismatic_axis")]),
         subgraph_key(SUB, "long"): SubGraph(
             configuration="long",
             reference_axes=[_axis("prismatic_axis")])},
        configuration="long")))


@pytest.mark.parametrize("axis_name", [
    "prismatic_axis <slide-1>",             # no such instance at top level
    "prismatic_axis <module-2/slide-1>",    # nor in this module
    "prismatic_axis <module-1>",            # the module draws none
    "another_axis <module-1/slide-1>",      # nor an axis of this name
])
def test_an_axis_that_is_not_there_is_not_replaced_by_another(
        axis_name, capsys):
    # a top-level axis of the bare name is another axis
    graph = _nested_graph(
        axis_name, {SUB: SubGraph(reference_axes=[_axis("prismatic_axis")])},
        reference_axes=[_other_axis("prismatic_axis"),
                        _other_axis("another_axis")])
    with pytest.raises(RuntimeError):
        _build(graph)
    out = capsys.readouterr().out
    assert f"reference axis {axis_name!r} is missing" in out
    assert "has no usable axis data" in out


def test_two_axes_of_one_name_are_not_chosen_between(capsys):
    graph = _nested_graph(
        "prismatic_axis <module-1/slide-1>",
        {SUB: SubGraph(reference_axes=[_axis("prismatic_axis"),
                                       _other_axis("prismatic_axis")])})
    with pytest.raises(RuntimeError):
        _build(graph)
    assert "names 2 different axes" in capsys.readouterr().out


def test_a_graph_without_nested_axes_saves_without_their_keys(tmp_path):
    path = tmp_path / "graph.json"
    graph = _nested_graph("", {})
    graph.save(path)
    assert "part_reference_axes" not in path.read_text(encoding="utf-8")
    assert path.read_text(encoding="utf-8").count('"reference_axes"') == 1
    loaded = GraphState.load(path)
    assert loaded.part_reference_axes is None
    assert loaded.subassemblies[MODULE].reference_axes is None
