"""An SW2URDF Mimic element that names no joint.

The add-in can keep a joint's Mimic element with a multiplier and an
offset set but its required ``joint`` attribute empty.  Such a mimic has no
master: the joint is not coupled, and no ``<mimic>`` may be written for it
(a ``<mimic>`` naming an empty or made-up joint is invalid URDF).
"""
from test_sw2urdf_payload_frame_links import (
    _IDS,
    _group_graph,
    _joint,
    _link,
    _payload,
)

from sw2robot.exporter.model import build_model
from sw2robot.exporter.urdf_writer import write_urdf

_TYPED = 'xmlns:a="http://www.w3.org/2001/XMLSchema"'


def _mimic(joint_value):
    a, b, c = next(_IDS), next(_IDS), next(_IDS)
    return f'''<URDFElement z:Id="m{a}" i:type="Mimic">
          <Attributes>
            <Attribute z:Id="m{a}j"><AttributeType>joint</AttributeType>
              <IsRequired>true</IsRequired>{joint_value}</Attribute>
            <Attribute z:Id="m{b}"><AttributeType>multiplier</AttributeType>
              <IsRequired>false</IsRequired>
              <Value i:type="a:double" {_TYPED}>1</Value></Attribute>
            <Attribute z:Id="m{c}"><AttributeType>offset</AttributeType>
              <IsRequired>false</IsRequired>
              <Value i:type="a:double" {_TYPED}>0</Value></Attribute>
          </Attributes>
          <ChildElements/>
          <ElementName>mimic</ElementName>
        </URDFElement>'''


def _joint_with_mimic(name, jtype, coordsys, axis, mimic):
    a, b = next(_IDS), next(_IDS)
    return f'''<ChildElements>
        <URDFElement i:type="Joint">
          <Attributes>
            <Attribute z:Id="a{a}"><AttributeType>name</AttributeType><Value>{name}</Value></Attribute>
            <Attribute z:Id="a{b}"><AttributeType>type</AttributeType><Value>{jtype}</Value></Attribute>
          </Attributes>
          <ChildElements>{mimic}</ChildElements>
          <ElementName>joint</ElementName>
          <AxisName>{axis}</AxisName>
          <CoordinateSystemName>{coordsys}</CoordinateSystemName>
          <NameAttribute z:Ref="a{a}"/>
          <TypeAttribute z:Ref="a{b}"/>
        </URDFElement>
      </ChildElements>'''


def _build(joint_value, tmp_path):
    xml = _payload(_link(
        "base_link", "post-1@unit", _joint("", "", "post_frame"), [
            _link("slider_01", "slider-1@unit",
                  _joint_with_mimic("slider_01_joint", "prismatic",
                                    "slider_frame", "slider_axis",
                                    _mimic(joint_value))),
        ]))
    model = build_model(_group_graph(xml),
                        config={"sw2urdf_config": "require", "up_axis": "y"})
    urdf = tmp_path / "unit.urdf"
    write_urdf(model, str(urdf))
    return model, urdf.read_text()


def test_a_mimic_with_an_empty_joint_is_not_written(tmp_path, capsys):
    empty = f'<Value i:type="a:string" {_TYPED}/>'
    model, urdf = _build(empty, tmp_path)
    slider = next(j for j in model.joints if j.name == "slider_01_joint")
    assert slider.jtype == "prismatic"
    assert not slider.mimic
    assert "<mimic" not in urdf
    assert "names no joint" in capsys.readouterr().out


def test_a_mimic_with_a_nil_joint_is_not_written(tmp_path):
    model, urdf = _build('<Value i:nil="true"/>', tmp_path)
    slider = next(j for j in model.joints if j.name == "slider_01_joint")
    assert not slider.mimic
    assert "<mimic" not in urdf
