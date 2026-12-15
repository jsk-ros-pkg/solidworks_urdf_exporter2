"""A fold variant lumps the parts an opened sub-assembly exposes.

An SW2URDF link naming a part inside a sub-assembly opens that
sub-assembly, and its other parts ride the link on fixed rows.  A variant
that keeps sub-assemblies whole folds those riders into the link they ride,
as it folds the parts of a sub-assembly it keeps whole; the nested link
itself stays.
"""
import xml.etree.ElementTree as ET

from test_sw2urdf_nested_links import MODULE, _comp, _graph, _rotor_only

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import SubGraph
from sw2robot.exporter.urdf_writer import write_urdf
from sw2robot.exporter.variant import build_variant

PACK = r"nut_pack.SLDASM"
RIDERS = {"module_1__screw_1", "module_1__screw_2",
          "module_1__pack_1__nut_1", "module_1__pack_1__nut_2"}


def _opened_graph():
    """The rotor module of ``_rotor_only`` with a nested nut pack: an
    SW2URDF link names the rotor, nothing lists the screws or the nuts."""
    graph = _graph(_rotor_only())
    sub = graph.subassemblies[MODULE]
    sub.components.append(_comp("pack-1", [0.0, 0.01, 0.02], PACK, sub=True))
    sub.ground.append("pack-1")
    graph.subassemblies[PACK] = SubGraph(
        components=[_comp("nut-1", [0.0, 0.0, 0.0]),
                    _comp("nut-2", [0.0, 0.0, 0.01])],
        ground=["nut-1", "nut-2"])
    return graph


def _config(mode):
    return {"sw2urdf_config": "require",
            "variants": {"v": {"default": mode}}}


def _urdf_links(model, tmp_path):
    """The URDF's links, less the frame-only links of its ports."""
    path = tmp_path / "v.urdf"
    write_urdf(model, str(path))
    ports = {p.name for p in model.ports}
    return {link.get("name") for link in ET.parse(path).getroot()
            .findall("link")} - ports


def test_fold_variant_lumps_the_parts_an_opened_subassembly_exposes(
        tmp_path):
    model, plan = build_variant(_opened_graph(), _config("no_expand"), "v")
    row = next(r for r in plan.rows if r["name"] == "module-1")
    assert row["reason"] == "expanded (SW2URDF link inside)"
    assert RIDERS <= set(plan.groups["rotor"]["members"])
    assert RIDERS <= set(model.lumped_links)
    assert _urdf_links(model, tmp_path) == {"base_link", "rotor", "blocks_1"}
    rotor = next(j for j in model.joints if j.name == "rotor_joint")
    assert (rotor.parent, rotor.child, rotor.jtype) == (
        "base_link", "rotor", "revolute")


def test_auto_variant_lumps_them_when_nothing_moves_inside(tmp_path):
    model, plan = build_variant(_opened_graph(), _config("auto"), "v")
    row = next(r for r in plan.rows if r["name"] == "module-1")
    assert not row["movable"]
    assert _urdf_links(model, tmp_path) == {"base_link", "rotor", "blocks_1"}


def test_expand_variant_keeps_a_link_per_part(tmp_path):
    model, _plan = build_variant(_opened_graph(), _config("expand"), "v")
    assert not RIDERS & set(model.lumped_links)
    assert RIDERS <= _urdf_links(model, tmp_path)


def test_normal_build_is_unchanged():
    model = build_model(_opened_graph(), config={"sw2urdf_config": "require"})
    assert sorted((j.parent, j.child, j.jtype) for j in model.joints) == [
        ("base_link", "blocks_1", "fixed"),
        ("base_link", "rotor", "revolute"),
        ("rotor", "module_1__pack_1", "fixed"),
        ("rotor", "module_1__screw_1", "fixed"),
        ("rotor", "module_1__screw_2", "fixed"),
    ]
    assert model.lumped_links == []
