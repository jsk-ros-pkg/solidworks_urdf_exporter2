"""The output gate refuses numbers no robot can have, and the joints.yaml
readers refuse a negative effort or velocity where they refuse ``lower``
above ``upper`` (one rule: :func:`~sw2robot.exporter.jointcfg.limit_problem`).

A negative ``effort:`` in a joints.yaml row used to end in a successful
build and ``<limit effort="-5"/>`` in the URDF.
"""
import os

import numpy as np
import pytest
import trimesh

from sw2robot.exporter import output_gate
from sw2robot.exporter.graph_builder import GraphBuilder
from sw2robot.exporter.jointcfg import ConfigError, limit_problem
from sw2robot.exporter.output_gate import OutputInvalid


def _urdf(joint_type="prismatic", limit='lower="-0.1" upper="0.2" '
          'effort="1" velocity="1"', axis="0 0 1", mass="1",
          inertia=(1, 0, 0, 1, 0, 1)):
    ixx, ixy, ixz, iyy, iyz, izz = inertia
    lim = f"<limit {limit}/>" if limit is not None else ""
    return (
        '<robot name="r"><link name="base"/>'
        '<link name="arm"><inertial>'
        f'<mass value="{mass}"/>'
        f'<inertia ixx="{ixx}" ixy="{ixy}" ixz="{ixz}" iyy="{iyy}" '
        f'iyz="{iyz}" izz="{izz}"/></inertial></link>'
        f'<joint name="slide" type="{joint_type}"><parent link="base"/>'
        f'<child link="arm"/><axis xyz="{axis}"/>{lim}</joint></robot>')


def _gate(text):
    output_gate.require_valid("r.urdf", text, lambda ref: True,
                              model_rules=True)


@pytest.mark.parametrize("text, names", [
    (_urdf(limit='lower="0.2" upper="-0.1" effort="1" velocity="1"'),
     ["Joint 'slide'", "lower 0.2 is above upper -0.1"]),
    (_urdf(limit='lower="-0.1" upper="0.2" effort="-5" velocity="1"'),
     ["Joint 'slide'", "effort -5 is negative"]),
    (_urdf(limit='lower="-0.1" upper="0.2" effort="1" velocity="-5"'),
     ["Joint 'slide'", "velocity -5 is negative"]),
    (_urdf("continuous", limit='effort="-5" velocity="1"'),
     ["Joint 'slide'", "effort -5 is negative"]),
    (_urdf(mass="-1"), ["Link 'arm'", "<mass> -1 is negative"]),
    (_urdf(axis="0 0 2"), ["Joint 'slide'", "has length 2"]),
    (_urdf("continuous", limit=None, axis="0.5 0 0"),
     ["Joint 'slide'", "has length 0.5"]),
    (_urdf(inertia=(1, 0, 0, 1, 0, -0.5)),
     ["Link 'arm'", "negative principal moment -0.5"]),
    (_urdf(inertia=(1, 2, 0, 1, 0, 1)),
     ["Link 'arm'", "negative principal moment -1"]),
], ids=["lower above upper", "negative effort", "negative velocity",
        "continuous negative effort", "negative mass", "long axis",
        "short axis", "negative moment", "indefinite tensor"])
def test_an_impossible_number_is_refused(text, names):
    with pytest.raises(OutputInvalid) as e:
        _gate(text)
    assert len(e.value.problems) == 1
    for name in names:
        assert name in str(e.value)


@pytest.mark.parametrize("text", [
    _urdf(),
    _urdf(limit='lower="0.1" upper="0.1" effort="0" velocity="0"'),
    _urdf(mass="0", inertia=(0, 0, 0, 0, 0, 0)),
    # rounding in the file
    _urdf(axis="0.7071 0.7071 0"),
    _urdf(inertia=(1, 0, 0, 1, 0, -1e-7)),
    _urdf(inertia=(1, 0, 0, 1, 0, 0)),
    # a fixed joint's axis is not used
    _urdf("fixed", limit=None, axis="0 0 0"),
], ids=["good", "no travel, zero effort and velocity", "zero mass",
        "rounded axis", "rounded moment", "flat body", "fixed axis"])
def test_allowed_numbers_pass(text):
    _gate(text)


def test_a_users_own_urdf_keeps_urdfdoms_rules_only():
    text = _urdf(limit='lower="-0.1" upper="0.2" effort="-5" velocity="1"')
    output_gate.require_valid("r.urdf", text, lambda ref: True)
    output_gate.require_valid_files([("p/urdf/r.urdf", text.encode())])


def test_limit_problem_is_one_rule():
    assert limit_problem(0.1, 0.1, 0.0, 0.0) is None
    assert "lower" in limit_problem(1, 0)
    assert "effort" in limit_problem(effort=-1)
    assert "velocity" in limit_problem(velocity=-1)


# ---- a build of a small assembly ------------------------------------------

def _pose(xyz):
    T = np.eye(4)
    T[:3, 3] = xyz
    return T


def _package(tmp_path):
    g = GraphBuilder("slider", unit="m", cad="trimesh")
    box = trimesh.creation.box(extents=[0.04, 0.02, 0.02])
    g.add_part("base", box, fixed=True, density=1000)
    g.add_part("arm", box, pose=_pose([0, 0.05, 0]), density=1000)
    g.add_joint("base", "arm", "prismatic", axis_dir=[0, 0, 1],
                lower=-0.1, upper=0.2, name="slide")
    return g.write(str(tmp_path))


def _urdf_files(pkg):
    return [f for _, _, fs in os.walk(pkg) for f in fs
            if f.endswith(".urdf")]


@pytest.mark.parametrize("key", ["effort", "velocity"])
def test_a_negative_row_value_stops_the_build(tmp_path, key):
    from sw2robot.exporter.export import build
    pkg = _package(tmp_path)
    yml = os.path.join(pkg, "slider.joints.yaml")
    with open(yml, "w", encoding="utf-8", newline="\n") as f:
        f.write("joints:\n- {parent: base, child: arm, type: prismatic, "
                f"axis: [0, 0, 1], lower: -0.1, upper: 0.2, {key}: -5}}\n")
    with pytest.raises(ConfigError) as e:
        build(pkg, config_path=yml, check_geometry=False)
    assert "base -> arm" in str(e.value)
    assert f"{key} -5 is negative" in str(e.value)
    assert _urdf_files(pkg) == []


def test_a_negative_number_from_elsewhere_is_stopped_by_the_gate(
        tmp_path, monkeypatch):
    """A wrong number no reader checked, planted in the rendered URDF."""
    import xml.etree.ElementTree as ET

    from sw2robot.exporter import pipeline
    from sw2robot.exporter.export import build
    real = pipeline.render_urdf

    def negative_effort(*a, **k):
        urdf, mass_only = real(*a, **k)
        root = ET.fromstring(urdf)
        for limit in root.iter("limit"):
            limit.set("effort", "-5")
        return ET.tostring(root, encoding="unicode"), mass_only

    monkeypatch.setattr(pipeline, "render_urdf", negative_effort)
    pkg = _package(tmp_path)
    with pytest.raises(OutputInvalid) as e:
        build(pkg, check_geometry=False)
    assert "Joint 'slide' <limit>: effort -5 is negative" in str(e.value)
    assert _urdf_files(pkg) == []


def test_a_variant_joint_with_a_negative_velocity_is_refused():
    from sw2robot.exporter.variant import VariantError, _parse_joint
    with pytest.raises(VariantError, match="velocity -5 is negative"):
        _parse_joint({"velocity": -5}, "variants.v.links.arm.joint")


@pytest.mark.parametrize("key", ["effort", "velocity"])
def test_the_editor_refuses_a_negative_physics_edit(key):
    """Refused before anything is saved, on both kinds of package."""
    from sw2robot.editor.server.edit_front import Answer
    from sw2robot.editor.server.routes_joints import JOINT_EDITS
    before = JOINT_EDITS["set_physics"].before
    with pytest.raises(Answer) as e:
        before(None, {"physics": [{"child": "arm", key: -5.0}]})
    assert e.value.status == 400
    assert e.value.payload["error"] == f"arm: {key} -5 is negative; " \
        "make it 0 or more"
