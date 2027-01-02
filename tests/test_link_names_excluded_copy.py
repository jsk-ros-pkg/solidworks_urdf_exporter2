"""A ``link_names:`` entry of a part the build excludes renames no other
link, not even a copy that shares the excluded part's mesh; restoring the
part brings its own name back.
"""
import contextlib
import io
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from sw2robot.exporter.pipeline import normal_output
from sw2robot.exporter.state import ComponentState, GraphState


def _at(x=0.0):
    m = np.eye(4)
    m[0, 3] = x
    return [float(v) for v in m.ravel()]


def _part(name, x=0.0, mesh=None, **kw):
    return ComponentState(
        name=name, link_name=name.replace("-", "_"), part_path="p.SLDPRT",
        world=_at(x), sw_mass=0.1, sw_com=[0, 0, 0],
        sw_inertia=[1e-4, 0, 0, 1e-4, 0, 1e-4],
        mesh_file=mesh, **kw)


def _graph():
    # two copies of one arm share the mesh named after the first copy
    return GraphState(
        robot_name="r", source_assembly="r.SLDASM",
        components=[_part("base-1", fixed=True),
                    _part("arm-1", 0.1, mesh="meshes/arm_1.stl"),
                    _part("arm-2", -0.1, mesh="meshes/arm_1.stl")],
        ground=["base-1"], base="base-1")


_STL = """solid arm
facet normal 0 0 1
outer loop
vertex 0 0 0
vertex 0.01 0 0
vertex 0 0.01 0
endloop
endfacet
endsolid arm
"""


def _link_names(tmp_path, cfg):
    (tmp_path / "meshes").mkdir()
    (tmp_path / "meshes" / "arm_1.stl").write_text(_STL, newline="\n")
    (tmp_path / "urdf").mkdir()
    with contextlib.redirect_stdout(io.StringIO()):
        built = normal_output(_graph(), cfg,
                              urdf_path=str(tmp_path / "urdf" / "r.urdf"))
    root = ET.fromstring(built.urdf)
    return {link.get("name") for link in root.findall("link")}


def test_excluded_renamed_copy_gives_its_name_to_no_other_copy(tmp_path):
    names = _link_names(tmp_path, {"link_names": {"arm_1": "left_arm"},
                         "exclude": ["arm_1"]})
    assert "left_arm" not in names
    assert "arm_2" in names


def test_restored_copy_gets_its_own_name_back(tmp_path):
    names = _link_names(tmp_path, {"link_names": {"arm_1": "left_arm"}})
    assert {"left_arm", "arm_2"} <= names


@pytest.mark.parametrize("section, value", [("masses", 5.0),
                                            ("colors", [1, 0, 0, 1])])
def test_per_link_row_of_excluded_copy_reaches_no_other_copy(section, value):
    with contextlib.redirect_stdout(io.StringIO()):
        model = normal_output(_graph(), {section: {"arm_1": value},
                                         "exclude": ["arm_1"]}).model
    arm = next(c for c in model.components if c.link_name == "arm_2")
    assert arm.color is None
    assert not arm.mass_override
