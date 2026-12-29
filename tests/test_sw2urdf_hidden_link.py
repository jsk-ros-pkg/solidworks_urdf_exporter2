"""A hidden part the SW2URDF add-in configured as a link stays that link.

The build used to drop hidden top-level parts before it applied the
add-in's link tree, keeping only those visible parts hang on (as bare
frames).  A hidden part the add-in made a link then lost its authored joint
(the row was skipped as naming a part "not in this model"), or, when kept,
the mass the add-in computed for it even under ``sw2urdf_compat``.  Like
every hidden part it is not drawn.
"""

import pytest
from test_classify_geo import (
    X,
    conc,
)
from test_sw2urdf_nested_links import _comp, _coord, _edge, _geos, _link

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import GraphState, ReferenceAxisState

ARM_MASS = 0.25


def _inertial(mass):
    a = ('xmlns:a="http://schemas.microsoft.com/2003/10/Serialization/'
         'Arrays"')
    d = 'xmlns:a="http://www.w3.org/2001/XMLSchema"'

    def vec(name, vals):
        items = "".join(f"<a:double>{v}</a:double>" for v in vals)
        return (f'<Attribute><AttributeType>{name}</AttributeType>'
                f'<Value i:type="a:ArrayOfdouble" {a}>{items}</Value>'
                f'</Attribute>')

    def num(name, val):
        return (f'<Attribute><AttributeType>{name}</AttributeType>'
                f'<Value i:type="a:double" {d}>{val}</Value></Attribute>')

    inertia = "".join(num(k, v) for k, v in (
        ("ixx", 1e-4), ("ixy", 0), ("ixz", 0), ("iyy", 2e-4), ("iyz", 0),
        ("izz", 3e-4)))
    return f'''<URDFElement i:type="Inertial"><Attributes/><ChildElements>
<URDFElement i:type="Origin"><Attributes>{vec("xyz", [0.01, 0, 0])}{vec("rpy", [0, 0, 0])}</Attributes><ChildElements/><ElementName>origin</ElementName></URDFElement>
<URDFElement i:type="Mass"><Attributes>{num("value", mass)}</Attributes><ChildElements/><ElementName>mass</ElementName></URDFElement>
<URDFElement i:type="Inertia"><Attributes>{inertia}</Attributes><ChildElements/><ElementName>inertia</ElementName></URDFElement>
</ChildElements><ElementName>inertial</ElementName></URDFElement>'''


def _with_inertial(link_xml, mass):
    return link_xml.replace("<ChildElements>",
                            "<ChildElements>" + _inertial(mass), 1)


def _graph(hidden):
    """``base-1`` (grounded) with ``arm-1`` turning on it about X; the
    add-in's payload makes ``arm-1`` the link ``arm`` on ``arm_joint``."""
    arm = _with_inertial(
        _link("arm", ["arm-1@assembly"],
              joint=("arm_joint", "revolute", "arm_axis", "arm_frame")),
        ARM_MASS)
    payload = _with_inertial(
        _link("base_link", ["base-1@assembly"], children=[arm]), 1.0)
    graph = GraphState(
        robot_name="assembly", source_assembly="assembly.SLDASM",
        components=[_comp("base-1", [0.0, 0.0, 0.0]),
                    _comp("arm-1", [0.0, 0.0, 0.1])],
        ground=["base-1"],
        coordinate_systems=[_coord("Origin_global", [0.0, 0.0, 0.0]),
                            _coord("arm_frame", [0.0, 0.0, 0.1])],
        reference_axes=[ReferenceAxisState(
            name="arm_axis", document_point=[0.0, 0.0, 0.1],
            document_direction=X)],
        sw2urdf_config_xml=payload)
    graph.edges = [_edge("base-1", "arm-1",
                         _geos(["base-1", "arm-1"], conc([0.0, 0.0, 0.1], X)),
                         [0.0, 0.0, 0.1], X)]
    graph.hidden = list(hidden)
    return graph


@pytest.mark.parametrize("mode", ["require", "sw2urdf_compat"])
def test_hidden_link_keeps_its_authored_joint(mode):
    model = build_model(_graph(["arm-1"]), config={"sw2urdf_config": mode})
    joint = next(j for j in model.joints if j.name == "arm_joint")
    assert (joint.parent, joint.child, joint.jtype) == (
        "base_link", "arm", "revolute")
    arm = next(c for c in model.components if c.link_name == "arm")
    assert arm.mesh_file is None          # hidden: not drawn


def test_hidden_link_is_a_frame_in_the_default_mode():
    model = build_model(_graph(["arm-1"]),
                        config={"sw2urdf_config": "require"})
    arm = next(c for c in model.components if c.link_name == "arm")
    assert arm.frame_only


def test_hidden_link_carries_the_addin_mass_in_compat():
    model = build_model(_graph(["arm-1"]),
                        config={"sw2urdf_config": "sw2urdf_compat"})
    arm = next(c for c in model.components if c.link_name == "arm")
    assert not arm.frame_only
    assert arm.inertial_override["mass"] == pytest.approx(ARM_MASS)


def test_visible_link_unchanged():
    model = build_model(_graph([]), config={"sw2urdf_config": "require"})
    arm = next(c for c in model.components if c.link_name == "arm")
    assert not arm.frame_only and not arm.hidden_support
