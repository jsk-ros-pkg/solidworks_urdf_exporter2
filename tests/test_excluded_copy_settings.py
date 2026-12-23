"""A setting keyed by an excluded part goes with it, not to a copy of it.

Copies of one part share the first copy's mesh (``arm_1.stl``), so once
``arm_1`` is excluded its name is the mesh of ``arm_2`` alone.  The rule
"the name of a mesh only that link uses" must not hand ``arm_1``'s settings
to ``arm_2``; it still applies to a name that is no part of the assembly.
"""

import numpy as np
import pytest

from sw2robot.exporter.linkref import LinkIndex
from sw2robot.exporter.model import Component, build_model, to_graph_state


def _component(name, link_name, *, fixed=False, mesh_file=None):
    return Component(
        name=name, link_name=link_name, part_path=None, is_subassembly=False,
        world=np.eye(4), fixed=fixed, dof=0, mesh_file=mesh_file,
        sw_mass=1.0, sw_com=[0, 0, 0], sw_inertia=[1, 0, 0, 1, 0, 1],
    )


def _graph(copies=2):
    comps = [_component("base-1", "base", fixed=True,
                        mesh_file="meshes/base.stl"),
             _component("plate-1", "plate", mesh_file="meshes/plate_mesh.stl")]
    comps += [_component(f"arm-{i}", f"arm_{i}", mesh_file="meshes/arm_1.stl")
              for i in range(1, copies + 1)]
    return to_graph_state(comps, {}, ["base-1"], "demo", "demo.SLDASM")


def _config(copies=2, **extra):
    children = ["plate"] + [f"arm_{i}" for i in range(1, copies + 1)]
    cfg = {"base": "base",
           "joints": [{"parent": "base", "child": c, "type": "fixed"}
                      for c in children]}
    cfg.update(extra)
    return cfg


def _arms(model):
    return {c.link_name: c for c in model.components
            if c.link_name.startswith("arm_")}


@pytest.mark.parametrize("gone, kept", [("arm_1", "arm_2"),
                                        ("arm_2", "arm_1")])
def test_settings_of_an_excluded_copy_go_with_it(gone, kept):
    model = build_model(_graph(), config=_config(
        exclude=[gone], masses={gone: 0.7}, densities={gone: 100.0},
        frame_only=[gone], mass_only=[gone], ports=[{"parent": gone}]))
    arm = _arms(model)[kept]
    assert gone not in _arms(model)
    assert arm.mass_target is None
    assert not arm.density_override
    assert not arm.frame_only and not arm.mass_only
    assert model.ports == []


def test_a_port_on_the_excluded_first_of_three_copies_goes_with_it():
    model = build_model(_graph(3), config=_config(
        3, exclude=["arm_1"], ports=[{"parent": "arm_1"}]))
    assert model.ports == []


def test_settings_come_back_with_the_part():
    model = build_model(_graph(), config=_config(masses={"arm_1": 0.7}))
    arms = _arms(model)
    assert arms["arm_1"].mass_target == 0.7
    assert arms["arm_2"].mass_target is None


def test_a_mesh_name_that_is_no_part_still_names_its_link():
    model = build_model(_graph(), config=_config(masses={"plate_mesh": 0.3}))
    plate = next(c for c in model.components if c.link_name == "plate")
    assert plate.mass_target == 0.3


def test_the_urdf_index_does_not_read_an_excluded_part_as_a_mesh():
    import xml.etree.ElementTree as ET

    root = ET.fromstring(
        '<robot name="demo"><link name="arm_2"><visual><geometry>'
        '<mesh filename="meshes/arm_1.stl"/></geometry></visual></link>'
        '</robot>')
    comps = _graph().components
    index = LinkIndex.from_urdf(root, comps)
    assert index.resolve("arm_1")[0] is None
    assert index.resolve("arm-1")[0] is None
