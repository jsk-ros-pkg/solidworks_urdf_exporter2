"""Joint limits and physics attributes keep their configured precision.

``<limit>``, ``<dynamics>``, ``<safety_controller>`` and ``<calibration>``
keep their numeric values through URDF and YAML serialization.
"""

import xml.etree.ElementTree as ET
from types import SimpleNamespace


def _joint(**kw):
    from sw2robot.exporter.model import Joint
    base = {"name": "base__slide", "parent": "base", "child": "slide",
            "jtype": "prismatic", "axis": [1, 0, 0],
            "lower": 0.0, "upper": 2.123456789}
    base.update(kw)
    return Joint(**base)


def _xml(joint):
    from sw2robot.exporter import urdf_writer as uw
    return ET.fromstring("<robot>" + uw._joint_xml(joint) + "</robot>")[0]


def test_limit_keeps_ten_significant_digits():
    frag = _xml(_joint(upper=12.345678, effort=123.456789,
                       velocity=0.123456789))
    lim = frag.find("limit")
    assert lim.get("lower") == "0"
    assert lim.get("upper") == "12.345678"
    assert lim.get("effort") == "123.456789"
    assert lim.get("velocity") == "0.123456789"


def test_limit_round_trips_width_mate_travel():
    lim = _xml(_joint()).find("limit")
    assert float(lim.get("upper")) == 2.123456789


def test_joint_config_template_round_trips_limits(tmp_path):
    from sw2robot.exporter import jointcfg

    joint = _joint(lower=-1e-7, mate_types=[], geo_note=None)
    model = SimpleNamespace(base_link="base", joints=[joint], detected_edges=[])
    path = tmp_path / "robot.joints.yaml"
    jointcfg.write_template(model, path)
    entry = jointcfg.load(path)["joints"][0]
    assert entry["lower"] == -1e-7
    assert entry["upper"] == 2.123456789


def test_continuous_limit_keeps_precision():
    frag = _xml(_joint(jtype="continuous", lower=None, upper=None,
                       effort=7.1234567, velocity=1.0000001))
    lim = frag.find("limit")
    assert lim.get("effort") == "7.1234567"
    assert lim.get("velocity") == "1.0000001"


def test_physics_attributes_keep_precision():
    frag = _xml(_joint(dynamics={"damping": 0.12345678},
                       safety={"soft_upper_limit": 2.123456789},
                       calibration={"rising": 1.23456789}))
    assert frag.find("dynamics").get("damping") == "0.12345678"
    assert frag.find("safety_controller").get(
        "soft_upper_limit") == "2.123456789"
    assert frag.find("calibration").get("rising") == "1.23456789"

def test_exported_joint_values_round_trip():
    value = 1.2345678901234567
    frag = _xml(_joint(upper=value, effort=value, velocity=value,
                       dynamics={"damping": value, "friction": value},
                       safety={"soft_upper_limit": value},
                       calibration={"rising": value},
                       mimic={"joint": "master", "multiplier": value, "offset": -value}))
    expected = {
        "limit": {"upper": value, "effort": value, "velocity": value},
        "dynamics": {"damping": value, "friction": value},
        "safety_controller": {"soft_upper_limit": value},
        "calibration": {"rising": value},
        "mimic": {"multiplier": value, "offset": -value},
    }
    for tag, attrs in expected.items():
        for key, number in attrs.items():
            assert float(frag.find(tag).get(key)) == number, (tag, key)


def test_joint_config_physics_and_mimic_round_trip(tmp_path):
    from sw2robot.exporter import jointcfg

    value = 1.2345678901234567
    joint = _joint(upper=value, effort=value, velocity=1e-12,
                   dynamics={"damping": value, "friction": 1e-9},
                   safety={"soft_upper_limit": value},
                   calibration={"rising": value},
                   mimic={"joint": "master", "multiplier": value, "offset": -value},
                   mate_types=[], geo_note=None)
    model = SimpleNamespace(base_link="base", joints=[joint], detected_edges=[])
    path = tmp_path / "robot.joints.yaml"
    jointcfg.write_template(model, path)
    entry = jointcfg.load(path)["joints"][0]
    assert entry["upper"] == value
    assert entry["effort"] == value
    assert entry["velocity"] == 1e-12
    assert entry["dynamics"] == joint.dynamics
    assert entry["safety_controller"] == joint.safety
    assert entry["calibration"] == joint.calibration
    assert entry["mimic"] == joint.mimic


def test_editor_joint_overlay_values_round_trip(tmp_path):
    from sw2robot.editor.core import build_urdf
    from sw2robot.editor.state import JointEdit, RobotCompilerState

    path = tmp_path / "robot.urdf"
    path.write_text(
        '<robot name="test"><link name="base"/><link name="slide"/>'
        '<joint name="slide_joint" type="prismatic">'
        '<parent link="base"/><child link="slide"/></joint></robot>',
        encoding="utf-8",
    )
    value = 1.2345678901234567
    edit = JointEdit(
        lower=-value, upper=value, effort=value, velocity=value,
        damping=value, friction=value, soft_upper_limit=value, cal_rising=value,
        mimic_joint="master", mimic_multiplier=value, mimic_offset=-value,
    )
    state = RobotCompilerState(
        robot_name="test", urdf_path=str(path), package_dir=str(tmp_path),
        edits={"slide_joint": edit},
    )
    frag = ET.fromstring(build_urdf(state, sanitize=False)).find("joint")
    expected = {
        "limit": {"lower": -value, "upper": value, "effort": value, "velocity": value},
        "dynamics": {"damping": value, "friction": value},
        "safety_controller": {"soft_upper_limit": value},
        "calibration": {"rising": value},
        "mimic": {"multiplier": value, "offset": -value},
    }
    for tag, attrs in expected.items():
        for key, number in attrs.items():
            assert float(frag.find(tag).get(key)) == number, (tag, key)
