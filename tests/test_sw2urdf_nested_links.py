"""SW2URDF payload links naming components inside sub-assemblies.

The add-in lets a link pick any component of the feature tree, at any
depth.  The payload route used to bind every link to the TOP-LEVEL component
on its PID path, so links naming parts of one sub-assembly collapsed into
that sub-assembly: two siblings failed the partition check, and a fixed
accessory turned into a frame.  A link must bind to the component it names,
with the sub-assemblies on the path expanded for it.
"""

import base64
from xml.sax.saxutils import escape

import numpy as np
import pytest
from test_classify_geo import X, Z, conc, dup

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    CoordinateSystemState,
    GraphState,
    MateEdge,
    MateGeo,
    ReferenceAxisState,
    SubGraph,
)

_NS = ('xmlns:z="http://schemas.microsoft.com/2003/10/Serialization/" '
       'xmlns:i="http://www.w3.org/2001/XMLSchema-instance"')


def _m4(xyz):
    mat = np.eye(4)
    mat[:3, 3] = np.asarray(xyz, float)
    return [float(x) for x in mat.flatten()]


def _comp(name, xyz, part_path=None, sub=False):
    return ComponentState(name=name, link_name=name.replace("-", "_"),
                          world=_m4(xyz), part_path=part_path,
                          is_subassembly=sub)


def _coord(name, xyz):
    return CoordinateSystemState(name=name, document_from_frame=_m4(xyz))


def _pids(*names):
    raw = (len(names) * 8 + 8).to_bytes(4, "little") \
        + len(names).to_bytes(4, "little")
    for name in names:
        raw += (b"\xff\xfe\xff" + bytes([len(name)])
                + name.encode("utf-16-le"))
    return base64.b64encode(raw).decode()


def _link(name, pids, children=(), joint=None):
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
    return f'''<Link{"" if joint else " " + _NS}>
  <Attributes>
    <Attribute><AttributeType>name</AttributeType><Value>{name}</Value></Attribute>
  </Attributes>
  <ChildElements>{joint_xml}</ChildElements>
  <ElementName>link</ElementName>
  <Children>{kids}</Children>
  <SWComponentPIDs><base64Binary>{_pids(*pids)}</base64Binary></SWComponentPIDs>
</Link>'''


def _geos(owners, *mates):
    geos = [MateGeo(**m) for m in dup(*mates)]
    for g in geos:
        g.owners = list(owners)
    return geos


def _edge(a, b, geos, point, direction):
    return MateEdge(a=a, b=b, types=[g.type for g in geos],
                    axis_point=point, axis_dir=direction, mates=geos)


MODULE = r"rotor_module.SLDASM"
ROTOR = r"rotor.SLDPRT"
BLOCKS = r"block_module.SLDASM"


def _graph(config_xml):
    """A base plate with two sub-assemblies on it:

    - ``module-1``: a rotor turning about X on the base, with two screws
      fixed to the rotor (all three are parts of the module);
    - ``blocks-1``: two blocks, each fixed to the base, both parts of the
      one block module.
    """
    graph = GraphState(
        robot_name="assembly", source_assembly="assembly.SLDASM",
        components=[_comp("base-1", [0.0, 0.0, 0.0]),
                    _comp("module-1", [0.0, 0.0, 0.1], MODULE, sub=True),
                    _comp("blocks-1", [0.5, 0.0, 0.0], BLOCKS, sub=True)],
        ground=["base-1"],
        coordinate_systems=[_coord("Origin_global", [0.0, 0.0, 0.0])],
        reference_axes=[ReferenceAxisState(
            name="rotor_axis", document_point=[0.0, 0.0, 0.1],
            document_direction=X)],
        sw2urdf_config_xml=config_xml)
    graph.subassemblies = {
        MODULE: SubGraph(
            components=[_comp("rotor-1", [0.0, 0.0, 0.0], ROTOR),
                        _comp("screw-1", [0.01, 0.0, 0.02]),
                        _comp("screw-2", [-0.01, 0.0, 0.02])],
            ground=["rotor-1", "screw-1", "screw-2"],
            coordinate_systems=[_coord("rotor_frame", [0.0, 0.0, 0.0])]),
        BLOCKS: SubGraph(
            components=[_comp("block-1", [0.0, 0.1, 0.0]),
                        _comp("block-2", [0.0, -0.1, 0.0])],
            ground=["block-1", "block-2"]),
    }
    graph.edges = [
        _edge("base-1", "module-1",
              _geos(["base-1", "module-1/rotor-1"],
                    conc([0.0, 0.0, 0.1], X)),
              [0.0, 0.0, 0.1], X),
        _edge("base-1", "blocks-1",
              _geos(["base-1", "blocks-1/block-1"],
                    conc([0.5, 0.1, 0.0], Z), conc([0.52, 0.1, 0.0], Z))
              + _geos(["base-1", "blocks-1/block-2"],
                      conc([0.5, -0.1, 0.0], Z), conc([0.52, -0.1, 0.0], Z)),
              [0.5, 0.0, 0.0], Z),
    ]
    return graph


def _payload():
    rotor = "module-1@assembly/rotor-1@rotor_module"
    return _link("base_link", ["base-1@assembly"], children=[
        _link("rotor", [rotor],
              joint=("rotor_joint", "revolute", "rotor_axis",
                     "rotor_frame <module-1>"),
              children=[
                  _link("screw_01", ["module-1@assembly/screw-1@rotor_module"],
                        joint=("screw_01_joint", "fixed", None, None)),
                  _link("screw_02", ["module-1@assembly/screw-2@rotor_module"],
                        joint=("screw_02_joint", "fixed", None, None)),
              ]),
        _link("block_01", ["blocks-1@assembly/block-1@block_module"],
              joint=("block_01_joint", "fixed", None, None)),
        _link("block_02", ["blocks-1@assembly/block-2@block_module"],
              joint=("block_02_joint", "fixed", None, None)),
    ])


def _model():
    return build_model(_graph(_payload()),
                       config={"sw2urdf_config": "require"})


def test_links_bind_to_the_nested_components_they_name():
    model = _model()
    link_of = {c.name: c.link_name for c in model.components}
    assert link_of["module-1/rotor-1"] == "rotor"
    assert link_of["module-1/screw-1"] == "screw_01"
    assert link_of["module-1/screw-2"] == "screw_02"
    assert link_of["blocks-1/block-1"] == "block_01"
    assert link_of["blocks-1/block-2"] == "block_02"


def test_nested_links_keep_the_configured_tree():
    model = _model()
    by_name = {j.name: j for j in model.joints}
    assert (by_name["rotor_joint"].parent, by_name["rotor_joint"].child,
            by_name["rotor_joint"].jtype) == ("base_link", "rotor",
                                                "revolute")
    np.testing.assert_allclose(by_name["rotor_joint"].axis, X)
    for screw in ("screw_01", "screw_02"):
        j = by_name[f"{screw}_joint"]
        assert (j.parent, j.child, j.jtype) == ("rotor", screw, "fixed")
    for block in ("block_01", "block_02"):
        j = by_name[f"{block}_joint"]
        assert (j.parent, j.child, j.jtype) == ("base_link", block, "fixed")
    # none of them is left as a component-less frame (port)
    links = {"rotor", "screw_01", "screw_02", "block_01", "block_02"}
    assert not links & {p.name for p in model.ports}


def test_a_nested_link_inside_a_link_held_whole_stays_a_frame():
    # A fixed link naming a part of a component another link holds WHOLE
    # stays as before (a frame), not a second owner of that part.
    xml = _link("base_link", ["base-1@assembly"], children=[
        _link("module", ["module-1@assembly"],
              joint=("module_joint", "fixed", None, None),
              children=[_link("screw_01",
                              ["module-1@assembly/screw-1@rotor_module"],
                              joint=("screw_01_joint", "fixed", None, None))]),
    ])
    model = build_model(_graph(xml), config={"sw2urdf_config": "require"})
    assert "screw_01" in {p.name for p in model.ports}
    assert "module" in {c.link_name for c in model.components}


def test_a_coordinate_system_inside_a_nested_part_anchors_its_link():
    # the add-in scopes a coordinate system drawn in a nested part's own
    # document by that part's instance path: "<name> <module-1/rotor-1>"
    xml = _payload().replace("rotor_frame &lt;module-1&gt;",
                             "rotor_mount &lt;module-1/rotor-1&gt;")
    graph = _graph(xml)
    graph.part_coordinate_systems = {
        ROTOR: [_coord("rotor_mount", [0.0, 0.0, 0.03])]}
    model = build_model(graph, config={"sw2urdf_config": "require",
                                       "up_axis": "y"})
    joint = next(j for j in model.joints if j.name == "rotor_joint")
    np.testing.assert_allclose(joint.xyz, [0.0, 0.0, 0.13], atol=1e-9)


def test_nested_link_can_reuse_the_expanded_assembly_name():
    graph = _graph(_payload().replace(">rotor<", ">module_1<"))
    model = build_model(graph, config={"sw2urdf_config": "require"})
    assert ("module-1/rotor-1", "module_1") in {
        (c.name, c.link_name) for c in model.components}


def _fixed_tree(*groups):
    return _link("base_link", ["base-1@assembly"], children=[
        _link(name, parts, joint=(name + "_joint", "fixed", None, None))
        for name, parts in groups])


def test_redundant_child_does_not_expand_a_whole_instance():
    graph = _graph(_fixed_tree(("unit", ["module-1/rotor-1", "module-1"])))
    model = build_model(graph, config={"sw2urdf_config": "require"})
    assert ("module-1", "unit") in {(c.name, c.link_name) for c in model.components}


def test_later_fixed_link_overlapping_a_claimed_part_stays_a_frame():
    graph = _graph(_fixed_tree(("part", ["module-1/rotor-1"]),
                               ("unit", ["module-1"])))
    model = build_model(graph, config={"sw2urdf_config": "require"})
    assert "unit" in {p.name for p in model.ports}
    assert ("module-1/rotor-1", "part") in {
        (c.name, c.link_name) for c in model.components}


def test_hidden_child_binds_to_the_visible_ancestor_with_a_warning(capsys):
    graph = _graph(_fixed_tree(("unit", ["module-1/rotor-1"])))
    graph.hidden = ["module-1/rotor-1"]
    model = build_model(graph, config={"sw2urdf_config": "require"})
    assert ("module-1", "unit") in {(c.name, c.link_name) for c in model.components}
    out = capsys.readouterr().out
    assert "'module-1/rotor-1' is hidden" in out
    assert "bound to 'module-1'" in out


def test_a_part_of_an_unextracted_subassembly_binds_to_it_with_a_warning(capsys):
    graph = _graph(_fixed_tree(("unit", ["blocks-1/block-1"])))
    del graph.subassemblies[BLOCKS]
    model = build_model(graph, config={"sw2urdf_config": "require"})
    assert ("blocks-1", "unit") in {(c.name, c.link_name)
                                    for c in model.components}
    out = capsys.readouterr().out
    assert "'blocks-1' has no extracted parts" in out
    assert "bound to 'blocks-1'" in out


def test_a_renamed_nested_part_is_found_through_pid_names():
    stored = "module-1@assembly/rotor-7@rotor_module"
    graph = _graph(_payload().replace(
        _pids("module-1@assembly/rotor-1@rotor_module"), _pids(stored)))
    graph.sw2urdf_pid_names = {stored: "module-1/rotor-1"}
    model = build_model(graph, config={"sw2urdf_config": "require"})
    assert ("module-1/rotor-1", "rotor") in {
        (c.name, c.link_name) for c in model.components}


def test_no_expand_on_an_instance_a_link_reaches_into_is_reported(capsys):
    # The held part wins (the link cannot exist otherwise), but the user's
    # no_expand is not dropped silently.
    model = build_model(_graph(_payload()),
                        config={"sw2urdf_config": "require",
                                "no_expand": ["module-1"]})
    assert ("module-1/rotor-1", "rotor") in {
        (c.name, c.link_name) for c in model.components}
    out = capsys.readouterr().out
    assert "`no_expand:` is overridden" in out
    assert "'module-1'" in out


def test_variant_no_expand_on_an_instance_a_link_reaches_into_is_an_issue():
    from sw2robot.exporter.variant import build_variant

    config = {"sw2urdf_config": "require",
              "variants": {"folded": {
                  "subassemblies": {"module-1": "no_expand"}}}}
    # blocks-1 is no_expand by the variant's default only: not reported
    _, plan = build_variant(_graph(_payload()), config, "folded")
    row = next(r for r in plan.rows if r["name"] == "module-1")
    assert not row["collapsed"]
    assert row["reason"] == "expanded (SW2URDF link inside)"
    issues = [i for i in plan.issues if i["code"] == "no_expand_overridden"]
    assert [i["subassembly"] for i in issues] == ["module-1"]
    assert issues[0]["severity"] == "warning"


def _rotor_only(name="rotor"):
    rotor = "module-1@assembly/rotor-1@rotor_module"
    return _link("base_link", ["base-1@assembly"], children=[
        _link(name, [rotor],
              joint=("rotor_joint", "revolute", "rotor_axis",
                     "rotor_frame <module-1>"))])


def test_parts_exposed_next_to_a_nested_link_are_reported(capsys):
    model = build_model(_graph(_rotor_only()),
                        config={"sw2urdf_config": "require"})
    names = {c.name for c in model.components}
    assert {"module-1/screw-1", "module-1/screw-2"} <= names
    out = capsys.readouterr().out
    assert "no SW2URDF link lists" in out
    assert "'module-1/screw-1'" in out and "'module-1/screw-2'" in out


def test_a_link_named_like_an_exposed_part_is_refused():
    graph = _graph(_link("base_link", ["base-1@assembly"], children=[
        _link("rotor", ["module-1@assembly/rotor-1@rotor_module"],
              joint=("rotor_joint", "revolute", "rotor_axis",
                     "rotor_frame <module-1>")),
        _link("module_1__screw_1", ["blocks-1@assembly"],
              joint=("blocks_joint", "fixed", None, None))]))
    with pytest.raises(RuntimeError, match="collides"):
        build_model(graph, config={"sw2urdf_config": "require"})


def _mapping(graph, payload):
    from sw2robot.exporter.sw2urdf_import import reconstruct_sw2urdf_config_from_payload

    return reconstruct_sw2urdf_config_from_payload(
        payload, graph.components, graph.coordinate_systems, graph.reference_axes,
        subassemblies=graph.subassemblies)


@pytest.mark.parametrize("payload", [{}, {"root": {}, "links": []},
                                     {"root": {"link_name": "base"}, "links": [{}]}])
def test_incomplete_payload_is_reported(payload, capsys):
    assert _mapping(_graph(_payload()), payload) is None
    assert "payload step 1 failed" in capsys.readouterr().out


@pytest.mark.parametrize("path", ["absent-1/rotor-1", "module-1//rotor-1"])
def test_broken_nested_reference_does_not_claim_the_assembly(path, capsys):
    from sw2robot.exporter.sw2urdf_import import parse_sw2urdf_payload

    xml = _fixed_tree(("part", [path]))
    assert _mapping(_graph(xml), parse_sw2urdf_payload(xml)) is None
    assert "resolved to zero components" in capsys.readouterr().out


def test_duplicate_nested_link_name_is_reported(capsys):
    from sw2robot.exporter.sw2urdf_import import parse_sw2urdf_payload

    xml = _fixed_tree(("part", ["module-1/rotor-1"]),
                      ("part", ["module-1/screw-1"]))
    assert _mapping(_graph(xml), parse_sw2urdf_payload(xml)) is None
    assert "duplicate link name" in capsys.readouterr().out


def test_non_ascii_nested_instance_keeps_its_link():
    name = "\u8ef8-1"
    graph = _graph(_fixed_tree(("shaft", ["module-1/" + name])))
    graph.subassemblies[MODULE].components[0].name = name
    graph.subassemblies[MODULE].ground[0] = name
    graph.edges = []
    model = build_model(graph, config={"sw2urdf_config": "require"})
    assert ("module-1/" + name, "shaft") in {
        (c.name, c.link_name) for c in model.components}


@pytest.mark.parametrize(("value", "problem"), [
    (0.0, "zero-length direction"),
    (float("nan"), "malformed direction"),
    (1e308, "malformed direction"),
])
def test_unusable_nested_joint_axis_is_reported(value, problem, capsys):
    from sw2robot.exporter.sw2urdf_import import parse_sw2urdf_payload

    graph = _graph(_payload())
    graph.reference_axes[0].document_direction = [value, 0.0, 0.0]
    assert _mapping(graph, parse_sw2urdf_payload(_payload())) is None
    assert problem in capsys.readouterr().out


def test_a_stale_member_is_dropped_and_the_link_kept(capsys):
    # a part renamed or replaced after the configuration was saved leaves
    # its PID entry behind: the link keeps the entries that still resolve
    from sw2robot.exporter.sw2urdf_import import parse_sw2urdf_payload

    xml = _fixed_tree(("pair", ["module-1/missing-1", "module-1/rotor-1"]))
    mapping = _mapping(_graph(xml), parse_sw2urdf_payload(xml))
    assert mapping is not None
    assert mapping["links"]["module-1/rotor-1"]["link_name"] == "pair"
    assert mapping["links"]["module-1/rotor-1"]["extra_components"] == []
    message = capsys.readouterr().out
    assert "drops unresolved component references" in message
    assert "module-1/missing-1" in message


def test_a_stale_top_level_member_is_dropped_and_the_link_kept(capsys):
    from sw2robot.exporter.sw2urdf_import import parse_sw2urdf_payload

    xml = _fixed_tree(("pair", ["absent-1", "blocks-1"]))
    mapping = _mapping(_graph(xml), parse_sw2urdf_payload(xml))
    assert mapping is not None
    assert mapping["links"]["blocks-1"]["link_name"] == "pair"
    message = capsys.readouterr().out
    assert "drops unresolved component references" in message
    assert "absent-1" in message


def test_a_lone_stale_nested_entry_binds_to_its_ancestor(capsys):
    from sw2robot.exporter.sw2urdf_import import parse_sw2urdf_payload

    xml = _fixed_tree(("part", ["module-1/missing-1"]))
    mapping = _mapping(_graph(xml), parse_sw2urdf_payload(xml))
    assert mapping is not None
    assert mapping["links"]["module-1"]["link_name"] == "part"
    message = capsys.readouterr().out
    assert "'module-1/missing-1'" in message
    assert "bound to its nearest existing ancestor 'module-1'" in message


def test_a_stale_entry_keeps_the_configured_tree_under_require(capsys):
    stale = "module-1@assembly/rotor-9@rotor_module"
    xml = _payload().replace(
        _pids("module-1@assembly/rotor-1@rotor_module"),
        _pids("module-1@assembly/rotor-1@rotor_module", stale))
    model = build_model(_graph(xml), config={"sw2urdf_config": "require"})
    joint = next(j for j in model.joints if j.name == "rotor_joint")
    assert (joint.parent, joint.child, joint.jtype) == ("base_link", "rotor",
                                                        "revolute")
    assert "drops unresolved component references" in capsys.readouterr().out


def _loose_screws(graph):
    """Unground the module's screws and mate screw-1 rigidly to the base.

    Mate inference alone then welds screw-1 to the base, across the rotor's
    joint, though it belongs to the module the rotor turns.
    """
    graph.subassemblies[MODULE].ground = ["rotor-1"]
    graph.edges.append(_edge(
        "base-1", "module-1",
        _geos(["base-1", "module-1/screw-1"],
              conc([0.01, 0.0, 0.12], Z), conc([0.03, 0.0, 0.12], Z)),
        [0.01, 0.0, 0.12], Z))
    return graph


def test_exposed_siblings_ride_the_link_that_holds_their_module(capsys):
    model = build_model(_loose_screws(_graph(_rotor_only())),
                        config={"sw2urdf_config": "require"})
    link_of = {c.name: c.link_name for c in model.components}
    parent = {j.child: (j.parent, j.jtype) for j in model.joints}
    for screw in ("module-1/screw-1", "module-1/screw-2"):
        assert parent[link_of[screw]] == ("rotor", "fixed")
    out = capsys.readouterr().out
    assert "no SW2URDF link lists" in out
    assert "'module-1/screw-1' -> 'rotor'" in out


def test_exposed_siblings_ride_a_rigid_cluster_of_links():
    # the rotor and a fixed accessory link both hold parts of the module:
    # they move as one, so the unlisted screw rides the first of them
    xml = _link("base_link", ["base-1@assembly"], children=[
        _link("rotor", ["module-1@assembly/rotor-1@rotor_module"],
              joint=("rotor_joint", "revolute", "rotor_axis",
                     "rotor_frame <module-1>"),
              children=[_link("screw_02",
                              ["module-1@assembly/screw-2@rotor_module"],
                              joint=("screw_02_joint", "fixed", None,
                                     None))])])
    model = build_model(_loose_screws(_graph(xml)),
                        config={"sw2urdf_config": "require"})
    link_of = {c.name: c.link_name for c in model.components}
    parent = {j.child: (j.parent, j.jtype) for j in model.joints}
    assert parent[link_of["module-1/screw-1"]] == ("rotor", "fixed")


SCREW = r"screw.SLDPRT"


def _framed_screws(graph, *frames):
    for comp in graph.subassemblies[MODULE].components[1:]:
        comp.part_path = SCREW
    graph.part_coordinate_systems = {
        SCREW: [_coord(name, [0.0, 0.0, 0.005]) for name in frames]}
    return graph


def test_frames_in_exposed_parts_keep_their_names(capsys):
    graph = _framed_screws(_graph(_rotor_only()), "support_ce")
    # one screw only carries a frame of a name of its own
    graph.subassemblies[MODULE].components[2].part_path = None
    model = build_model(graph, config={"sw2urdf_config": "require"})
    ports = {p.name: p.parent_link for p in model.ports}
    assert ports["support_ce"] == "rotor"


def test_repeated_frames_in_exposed_parts_are_named_by_their_link():
    graph = _framed_screws(_graph(_rotor_only()), "support_ce")
    model = build_model(graph, config={"sw2urdf_config": "require"})
    ports = {p.name: p.parent_link for p in model.ports}
    assert ports["rotor_support_ce"] == "rotor"
    assert ports["rotor_support_ce_2"] == "rotor"


def test_a_stale_entry_does_not_bind_to_an_ancestor_another_link_reaches_into(
        capsys):
    # the connection frame's own part is gone; its sub-assembly holds the
    # rotor another link names, so binding there would share components
    xml = _link("base_link", ["base-1@assembly"], children=[
        _link("rotor", ["module-1@assembly/rotor-1@rotor_module"],
              joint=("rotor_joint", "revolute", "rotor_axis",
                     "rotor_frame <module-1>"),
              children=[_link("connector",
                              ["module-1@assembly/plug-1@rotor_module"],
                              joint=("connector_joint", "fixed", None,
                                     None))])])
    model = build_model(_graph(xml), config={"sw2urdf_config": "require"})
    assert "connector" in {p.name for p in model.ports}
    joint = next(j for j in model.joints if j.name == "rotor_joint")
    assert (joint.parent, joint.child) == ("base_link", "rotor")
    out = capsys.readouterr().out
    assert "plug-1" in out
    assert "lies inside ['module-1']" in out
    assert "emitted as a frame" in out


def test_repeated_frame_names_are_prefixed_without_a_build_note(capsys):
    graph = _framed_screws(_graph(_rotor_only()), "support_ce")
    build_model(graph, config={"sw2urdf_config": "require"})
    assert "used by more than one frame" not in capsys.readouterr().out


def test_frames_of_a_nested_fixed_link_keep_the_names_of_its_cluster():
    # a fixed SW2URDF link naming a part of the module the rotor link reaches
    # into: its frames are named after the rotor, as when the module was one
    # link
    xml = _link("base_link", ["base-1@assembly"], children=[
        _link("rotor", ["module-1@assembly/rotor-1@rotor_module"],
              joint=("rotor_joint", "revolute", "rotor_axis",
                     "rotor_frame <module-1>"),
              children=[_link("sensor",
                              ["module-1@assembly/screw-2@rotor_module"],
                              joint=("sensor_joint", "fixed", None,
                                     None))])])
    graph = _framed_screws(_graph(xml), "support_ce")
    model = build_model(graph, config={"sw2urdf_config": "require"})
    ports = {p.name: p.parent_link for p in model.ports}
    assert ports.get("rotor_support_ce") == "rotor"
    assert ports.get("rotor_support_ce_2") == "rotor"


def test_frames_of_a_listed_member_keep_the_names_of_its_link():
    xml = _link("base_link", ["base-1@assembly"], children=[
        _link("rotor", ["module-1@assembly/rotor-1@rotor_module",
                        "module-1@assembly/screw-1@rotor_module"],
              joint=("rotor_joint", "revolute", "rotor_axis",
                     "rotor_frame <module-1>"))])
    graph = _framed_screws(_graph(xml), "support_ce")
    model = build_model(graph, config={"sw2urdf_config": "require"})
    ports = {p.name: p.parent_link for p in model.ports}
    assert ports.get("rotor_support_ce") == "rotor"
    assert ports.get("rotor_support_ce_2") == "rotor"


def test_a_joint_config_naming_the_instance_keeps_it_whole(capsys):
    # the user's joints.yaml was written against the instance kept whole;
    # expanding it for the nested SW2URDF link would leave the row no part
    row = {"parent": "blocks_1", "child": "module_1", "type": "revolute"}
    model = build_model(_graph(_rotor_only()),
                        config={"sw2urdf_config": "require", "joints": [row]})
    assert ("module-1", "rotor") in {(c.name, c.link_name)
                                     for c in model.components}
    out = capsys.readouterr().out
    assert "names as a joint end" in out
    assert "bound to 'module-1'" in out


def test_a_part_shared_by_links_moving_apart_rides_its_rigid_mate():
    # rotor and a second moving link both reach into the module; the
    # unlisted screw is bolted to the rotor inside it, so it rides the rotor
    xml = _link("base_link", ["base-1@assembly"], children=[
        _link("rotor", ["module-1@assembly/rotor-1@rotor_module"],
              joint=("rotor_joint", "revolute", "rotor_axis",
                     "rotor_frame <module-1>")),
        _link("spinner", ["module-1@assembly/screw-2@rotor_module"],
              joint=("spinner_joint", "revolute", "rotor_axis", None))])
    graph = _loose_screws(_graph(xml))
    graph.subassemblies[MODULE].edges = [_edge(
        "screw-1", "rotor-1",
        _geos(["screw-1", "rotor-1"],
              conc([0.01, 0.0, 0.02], Z), conc([0.01, 0.01, 0.02], Z)),
        [0.01, 0.0, 0.02], Z)]
    model = build_model(graph, config={"sw2urdf_config": "require"})
    link_of = {c.name: c.link_name for c in model.components}
    parent = {j.child: (j.parent, j.jtype) for j in model.joints}
    assert parent[link_of["module-1/screw-1"]] == ("rotor", "fixed")


def _frame_names(xml, reverse, mode):
    graph = _framed_screws(_graph(xml), "support_ce")
    comps = graph.subassemblies[MODULE].components
    if reverse:
        comps[1:] = comps[:0:-1]
    model = build_model(graph, config={"sw2urdf_config": mode})
    return {p.cad_frame[0]: p.name for p in model.ports
            if p.cad_frame and p.cad_frame[0].startswith("module-1/screw")}


@pytest.mark.parametrize("reverse", [False, True])
def test_repeated_frames_are_numbered_in_graph_order_without_sw2urdf(reverse):
    # the module is kept whole: both frames hang off its link, the first
    # screw in the graph's component order keeping the unnumbered name
    first, second = (("module-1/screw-2", "module-1/screw-1") if reverse
                     else ("module-1/screw-1", "module-1/screw-2"))
    assert _frame_names("", reverse, "off") == {
        first: "module_1_support_ce", second: "module_1_support_ce_2"}


@pytest.mark.parametrize("reverse", [False, True])
def test_repeated_frames_of_exposed_parts_are_numbered_in_graph_order(reverse):
    # carried onto the rotor, the frames keep the order the graph gives
    # their parts, as when the module was kept whole on that link
    first, second = (("module-1/screw-2", "module-1/screw-1") if reverse
                     else ("module-1/screw-1", "module-1/screw-2"))
    assert _frame_names(_rotor_only(), reverse, "require") == {
        first: "rotor_support_ce", second: "rotor_support_ce_2"}
