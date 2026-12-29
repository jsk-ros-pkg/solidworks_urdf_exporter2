"""SW2URDF payload links that carry no component (frame-only links).

The add-in lets a link be only a coordinate system: a ``base_link`` that is
the assembly's mount frame, or a grouping link such as ``group_01`` whose
children carry the parts.  The payload stores such a link with an empty
``SWComponentPIDs``.  The configured tree must survive: the frame link sits
at its coordinate system, joins its parent with the configured joint, and its
children hang from it.
"""
import base64

import numpy as np

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    CoordinateSystemState,
    GraphState,
    ReferenceAxisState,
)


def _m4(xyz):
    mat = np.eye(4)
    mat[:3, 3] = np.asarray(xyz, float)
    return [float(x) for x in mat.flatten()]


def _comp(name, xyz):
    return ComponentState(name=name, link_name=name.replace("-", "_"),
                          world=_m4(xyz))


def _coord(name, xyz):
    return CoordinateSystemState(name=name, document_from_frame=_m4(xyz))


def _pid_blob(name):
    raw = (b"\x10\x00\x00\x00\x01\x00\x00\x00" + b"\xff\xfe\xff"
           + bytes([len(name)]) + name.encode("utf-16-le"))
    return base64.b64encode(raw).decode()


_IDS = iter(range(1, 100000))


def _joint(name, jtype, coordsys, axis=""):
    a, b = next(_IDS), next(_IDS)
    return f'''<ChildElements>
        <URDFElement i:type="Joint">
          <Attributes>
            <Attribute z:Id="a{a}"><AttributeType>name</AttributeType><Value>{name}</Value></Attribute>
            <Attribute z:Id="a{b}"><AttributeType>type</AttributeType><Value>{jtype}</Value></Attribute>
          </Attributes>
          <ChildElements/>
          <ElementName>joint</ElementName>
          <AxisName>{axis}</AxisName>
          <CoordinateSystemName>{coordsys}</CoordinateSystemName>
          <NameAttribute z:Ref="a{a}"/>
          <TypeAttribute z:Ref="a{b}"/>
        </URDFElement>
      </ChildElements>'''


def _link(name, pid, joint, children=()):
    pids = (f"<SWComponentPIDs><base64Binary>{_pid_blob(pid)}</base64Binary>"
            "</SWComponentPIDs>" if pid else "<SWComponentPIDs/>")
    return f'''<Link>
      <Attributes>
        <Attribute><AttributeType>name</AttributeType><Value>{name}</Value></Attribute>
      </Attributes>
      {joint}
      <ElementName>link</ElementName>
      <Children>{"".join(children)}</Children>
      {pids}
    </Link>'''


def _payload(root):
    return root.replace(
        "<Link>",
        '<Link xmlns:z="http://schemas.microsoft.com/2003/10/Serialization/" '
        'xmlns:i="http://www.w3.org/2001/XMLSchema-instance">', 1)


def _group_payload():
    """base_link (frame) -> group_01 (frame) -> post_01, slider_01."""
    return _payload(_link(
        "base_link", None, _joint("", "", "Origin_global"), [
            _link("group_01", None,
                  _joint("group_01_joint", "fixed", "group_frame"), [
                      _link("post_01", "post-1@unit",
                            _joint("post_01_joint", "fixed",
                                   "post_frame")),
                      _link("slider_01", "slider-1@unit",
                            _joint("slider_01_joint", "prismatic",
                                   "slider_frame", "slider_axis")),
                  ]),
        ]))


def _group_graph(xml):
    return GraphState(
        robot_name="unit", source_assembly="unit.SLDASM",
        components=[_comp("post-1", [1.0, 0.0, 0.0]),
                    _comp("slider-1", [1.0, 0.5, 0.0])],
        edges=[],
        ground=["post-1"],
        coordinate_systems=[_coord("Origin_global", [0.0, 0.0, 0.0]),
                            _coord("group_frame", [1.0, 0.0, 0.0]),
                            _coord("post_frame", [1.0, 0.0, 0.2]),
                            _coord("slider_frame", [1.0, 0.5, 0.0])],
        reference_axes=[ReferenceAxisState(
            name="slider_axis", document_point=[1.0, 0.5, 0.0],
            document_direction=[1.0, 0.0, 0.0])],
        sw2urdf_config_xml=xml,
    )


def _build(xml, **config):
    return build_model(_group_graph(xml),
                       config={"sw2urdf_config": "require", "up_axis": "y",
                               **config})


def test_frame_root_and_grouping_link_keep_the_configured_tree():
    model = _build(_group_payload())
    assert model.base_link == "base_link"
    tree = {j.name: (j.parent, j.child, j.jtype) for j in model.joints}
    assert tree == {
        "group_01_joint": ("base_link", "group_01", "fixed"),
        "post_01_joint": ("group_01", "post_01", "fixed"),
        "slider_01_joint": ("group_01", "slider_01", "prismatic"),
    }
    # a grouping link with children is a link of the tree, not a port
    assert "group_01" not in {p.name for p in model.ports}


def test_frame_links_sit_at_their_coordinate_systems():
    model = _build(_group_payload())
    by_name = {j.name: j for j in model.joints}
    np.testing.assert_allclose(by_name["group_01_joint"].xyz, [1.0, 0.0, 0.0],
                               atol=1e-9)
    np.testing.assert_allclose(by_name["post_01_joint"].xyz,
                               [0.0, 0.0, 0.2], atol=1e-9)
    np.testing.assert_allclose(by_name["slider_01_joint"].xyz, [0.0, 0.5, 0.0],
                               atol=1e-9)
    np.testing.assert_allclose(by_name["slider_01_joint"].axis, [1.0, 0.0, 0.0])


def test_frame_links_carry_no_geometry():
    model = _build(_group_payload())
    frames = {c.link_name: c for c in model.components
              if c.link_name in ("base_link", "group_01")}
    assert set(frames) == {"base_link", "group_01"}
    for comp in frames.values():
        assert comp.frame_only
        assert comp.mesh_file is None


def test_a_component_less_leaf_is_still_a_port():
    xml = _payload(_link(
        "base_link", "post-1@unit", _joint("", "", "post_frame"), [
            _link("tool0", None, _joint("tool0_joint", "fixed",
                                        "slider_frame")),
        ]))
    graph = _group_graph(xml)
    graph.components = graph.components[:1]
    model = build_model(graph, config={"sw2urdf_config": "require"})
    assert "tool0" in {p.name for p in model.ports}


def test_zero_payload_mass_is_not_reported(capsys):
    from sw2robot.exporter.sw2urdf_import import parse_sw2urdf_payload

    zero = '''<ChildElements>
        <URDFElement i:type="Inertial">
          <Attributes/>
          <ChildElements>
            <URDFElement i:type="Mass">
              <Attributes>
                <Attribute><AttributeType>value</AttributeType><Value>0</Value></Attribute>
              </Attributes>
            </URDFElement>
          </ChildElements>
        </URDFElement>
      </ChildElements>'''
    xml = _payload(_link("base_link", None, zero))
    parsed = parse_sw2urdf_payload(xml)
    assert parsed["root"]["inertial"] is None
    assert "not positive" not in capsys.readouterr().out


def _zero_mass_inertial():
    return '''<ChildElements>
        <URDFElement i:type="Inertial">
          <Attributes/>
          <ChildElements>
            <URDFElement i:type="Mass">
              <Attributes>
                <Attribute><AttributeType>value</AttributeType><Value>0</Value></Attribute>
              </Attributes>
            </URDFElement>
          </ChildElements>
        </URDFElement>
      </ChildElements>'''


def test_zero_payload_mass_on_a_part_link_is_reported(capsys):
    """A 0 on a link with parts may mean the add-in never computed it."""
    from sw2robot.exporter.sw2urdf_import import parse_sw2urdf_payload

    xml = _payload(_link("base_link", "post-1@unit", _zero_mass_inertial()))
    parsed = parse_sw2urdf_payload(xml)
    assert parsed["root"]["inertial"] is None
    assert "not positive" in capsys.readouterr().out


def test_frame_link_without_coordinate_system_is_reported(capsys):
    """A frame link with no CoordSys and no axis falls back with a warning."""
    xml = _payload(_link(
        "base_link", None, _joint("", "", "Origin_global"), [
            _link("group_01", None, _joint("group_01_joint", "fixed", ""), [
                _link("post_01", "post-1@unit",
                      _joint("post_01_joint", "fixed", "post_frame")),
                _link("slider_01", "slider-1@unit",
                      _joint("slider_01_joint", "prismatic",
                             "slider_frame", "slider_axis")),
            ]),
        ]))
    model = _build(xml)
    by_name = {j.name: j for j in model.joints}
    # it still sits on its parent, as before
    np.testing.assert_allclose(by_name["group_01_joint"].xyz, [0.0, 0.0, 0.0],
                               atol=1e-9)
    warnings = [line for line in capsys.readouterr().out.splitlines()
                if "SW2URDF config warning" in line and "group_01" in line]
    assert warnings, "frame link placed on its parent without a warning"


def _port_on_root(**config):
    xml = _payload(_link(
        "base_link", "post-1@unit", _joint("", "", "post_frame"), [
            _link("tool0", None, _joint("tool0_joint", "fixed",
                                        "slider_frame")),
        ]))
    graph = _group_graph(xml)
    graph.components = graph.components[:1]
    model = build_model(graph, config={"sw2urdf_config": "require",
                                       **config})
    port = next(p for p in model.ports if p.name == "tool0")
    from sw2robot.exporter.modelparts.config_tree import rpy2homogeneous
    mat = rpy2homogeneous(*port.rpy)
    mat[:3, 3] = port.xyz
    return mat


def test_a_frame_link_on_the_root_follows_the_root_keys():
    """Turning or moving the root frame changes only the frame the robot is
    described in: the frame link keeps its place on the root's parts."""
    from sw2robot.exporter.modelparts.config_tree import _config_root_turn
    plain = _port_on_root(up_axis="y")
    for keys in ({"up_axis": "y", "root_rpy": [0.0, 0.0, 1.5708],
                  "root_xyz": [0.1, 0.0, 0.0]},
                 {"up_axis": "z"},
                 {"up_axis": "z", "root_rpy": [0.3, 0.0, 1.2],
                  "root_xyz": [0.05, -0.02, 0.1]}):
        turned = _port_on_root(**keys)
        np.testing.assert_allclose(
            turned, np.linalg.inv(_config_root_turn(keys)) @ plain,
            atol=1e-9, err_msg=str(keys))
