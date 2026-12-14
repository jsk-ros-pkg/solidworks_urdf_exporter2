"""A build variant keeps a sub-assembly whole or expands it as the normal
build does.

A variant in ``auto`` mode expands an instance when something inside it
moves.  It judges that by the joint config's ``strict_min_radius:`` and
``use_limit_joints:``, as the normal build does, so ``auto`` keeps the joints
the normal build has.  The graphs are synthetic.
"""
import numpy as np
import pytest

from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import (
    ComponentState,
    GraphState,
    LimitJoint,
    MateEdge,
    MateGeo,
    SubGraph,
)
from sw2robot.exporter.variant import parse_variant, subassembly_rows

Z = [0.0, 0.0, 1.0]
O = [0.0, 0.0, 0.0]
CYL, PLANE = 4, 3
AUTO = {"variants": {"auto": {"default": "auto"}}}
MOVABLE = ("revolute", "continuous", "prismatic")


def _comp(name, xyz=(0, 0, 0), part_path=None):
    w = np.eye(4)
    w[:3, 3] = xyz
    c = ComponentState(name=name, link_name=name.replace("-", "_"),
                       world=[float(x) for x in w.flatten()], fixed=False)
    if part_path:
        c.is_subassembly = True
        c.part_path = part_path
    return c


def _mount(inst, part, xyz):
    """A face of ``base`` against a face of ``part`` in ``inst``."""
    face = MateGeo(type="COINCIDENT", etypes=[PLANE, PLANE],
                   points=[list(xyz)] * 2, dirs=[Z, Z], radii=[None, None],
                   owners=["base", f"{inst}/{part}"])
    return MateEdge(a="base", b=inst, types=["COINCIDENT"], mates=[face])


def _graph(sub, part_path, limit_joints=None):
    base = _comp("base")
    base.fixed = True
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[base, _comp("unit-1", (0.1, 0, 0), part_path)],
        edges=[_mount("unit-1", "case-1", (0.1, 0, 0))], ground=["base"],
        limit_joints=limit_joints or [],
        subassemblies={part_path: sub})


def _small_boss_unit():
    """A case and a horn on a 2.4 mm boss, free to turn and slide: a screw
    under the default radius cut-off, a bearing under 2 mm."""
    case, horn = _comp("case-1"), _comp("horn-1")
    case.fixed = True
    conc = MateGeo(type="CONCENTRIC", etypes=[CYL, CYL], points=[O, O],
                   dirs=[Z, Z], radii=[0.0024, 0.0024])
    sub = SubGraph(components=[case, horn],
                   edges=[MateEdge(a="case-1", b="horn-1",
                                   types=["CONCENTRIC"], mates=[conc])],
                   ground=["case-1"])
    return _graph(sub, "unit.SLDASM")


def _limit_slider_unit():
    """A case and a slider held by a limit DISTANCE mate only."""
    case, slider = _comp("case-1"), _comp("slider-1", (0, 0.05, 0))
    case.fixed = True
    sub = SubGraph(
        components=[case, slider],
        edges=[MateEdge(a="case-1", b="slider-1", types=["DISTANCE"])],
        ground=["case-1"],
        limit_joints=[LimitJoint(a="slider-1", b="case-1", type="prismatic",
                                 axis_point=[0, 0, 0], axis_dir=[0, 1, 0],
                                 lower=-0.05, upper=0.15)])
    return _graph(sub, "unit.SLDASM")


def _variant(graph, config):
    pytest.importorskip("skrobot")
    from sw2robot.exporter.variant import build_variant

    return build_variant(graph, {**config, **AUTO}, "auto")


def _movable(model):
    return sorted(j.jtype for j in model.joints if j.jtype in MOVABLE)


def _links(model):
    return sorted(c.link_name for c in model.components)


def _variant_links(graph, config):
    """The links the variant writes: its groups (a group's members are
    folded into one link when it is written)."""
    _model, plan = _variant(graph, config)
    return sorted(set(plan.group_of.values()))


def test_auto_reads_the_radius_cut_off_of_the_config():
    config = {"strict_min_radius": 0.002}
    normal = build_model(_small_boss_unit(), config=config)
    assert _movable(normal) == ["revolute"]
    model, _plan = _variant(_small_boss_unit(), config)
    assert _movable(model) == ["revolute"]


def test_auto_reads_use_limit_joints_of_the_config():
    config = {"use_limit_joints": False}
    normal = build_model(_limit_slider_unit(), config=config)
    assert _links(normal) == ["base", "unit_1"]
    assert _variant_links(_limit_slider_unit(), config) == _links(normal)


def test_with_the_defaults_auto_still_matches_the_normal_build():
    for graph in (_small_boss_unit(), _limit_slider_unit()):
        normal = build_model(graph)
        assert _variant_links(graph, {}) == _links(normal)


def _rows(graph, mode):
    spec = parse_variant("v", {"default": mode})
    return {r["name"]: r for r in subassembly_rows(graph, spec)}


@pytest.mark.parametrize("mode", ["auto", "expand"])
def test_an_instance_with_nothing_to_expand_is_one_link(mode):
    graph = _small_boss_unit()
    graph.components.append(_comp("ghost-1", (0.3, 0, 0), "ghost.SLDASM"))
    graph.components.append(_comp("empty-1", (0.4, 0, 0), "unit.SLDASM"))
    graph.hidden = ["empty-1/case-1", "empty-1/horn-1"]
    rows = _rows(graph, mode)
    assert rows["ghost-1"]["collapsed"]
    assert rows["ghost-1"]["reason"] == "one link (no parts extracted)"
    assert rows["empty-1"]["collapsed"]
    assert rows["empty-1"]["reason"] == "one link (no loaded parts)"
    # the expanded model the variant groups keeps both whole
    links = _links(build_model(graph, config={"expand": [""]}))
    assert "ghost_1" in links and "empty_1" in links
