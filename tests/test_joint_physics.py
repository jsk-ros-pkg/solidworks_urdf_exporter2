"""Joint physics (imported from the classic SW2URDF exporter): optional URDF
``<dynamics>`` (damping/friction), ``<safety_controller>`` (soft limits +
k_position/k_velocity), ``<calibration>`` (rising/falling), plus editable
``<limit effort/velocity>``.  Three surfaces must agree:

- exporter build path:  joints.yaml -> resolve_directed -> Joint -> urdf_writer
- editor overlay path:  JointEdit -> core.build_urdf
- CAD-mode web edit:    /api/set_physics -> joints.yaml patch + served-URDF patch

These are pure unit tests (no SolidWorks, no server); the CAD-mode integration
lives in test_cad_mode_webserver-style suites and is exercised end-to-end there.
"""

import types
import xml.etree.ElementTree as ET

import yaml


# ----------------------------------------------------- exporter: urdf_writer
def _rev_joint(**kw):
    from sw2robot.exporter.model import Joint
    base = {"name": "a__b", "parent": "a", "child": "b", "jtype": "revolute",
            "axis": [0, 0, 1], "lower": -1.0, "upper": 1.0}
    base.update(kw)
    return Joint(**base)


def test_urdf_writer_emits_all_physics():
    from sw2robot.exporter import urdf_writer as uw
    j = _rev_joint(effort=5.0, velocity=2.0,
                   dynamics={"damping": 0.1, "friction": 0.05},
                   safety={"soft_lower_limit": -0.9, "soft_upper_limit": 0.9,
                           "k_position": 100, "k_velocity": 10},
                   calibration={"rising": 0.0})
    frag = ET.fromstring("<robot>" + uw._joint_xml(j) + "</robot>")[0]
    lim = frag.find("limit")
    assert lim.get("effort") == "5" and lim.get("velocity") == "2"
    dyn = frag.find("dynamics")
    assert dyn.get("damping") == "0.1" and dyn.get("friction") == "0.05"
    saf = frag.find("safety_controller")
    assert saf.get("soft_lower_limit") == "-0.9"
    assert saf.get("k_position") == "100" and saf.get("k_velocity") == "10"
    assert frag.find("calibration").get("rising") == "0"


def test_urdf_writer_defaults_when_unset():
    from sw2robot.exporter import urdf_writer as uw
    frag = ET.fromstring("<robot>" + uw._joint_xml(_rev_joint()) + "</robot>")[0]
    lim = frag.find("limit")
    assert lim.get("effort") == "10" and lim.get("velocity") == "3.14"
    assert frag.find("dynamics") is None
    assert frag.find("safety_controller") is None
    assert frag.find("calibration") is None


def test_urdf_writer_continuous_effort_only():
    from sw2robot.exporter import urdf_writer as uw
    j = _rev_joint(jtype="continuous", lower=None, upper=None, effort=7.0)
    frag = ET.fromstring("<robot>" + uw._joint_xml(j) + "</robot>")[0]
    lim = frag.find("limit")
    assert lim is not None and lim.get("effort") == "7"
    assert lim.get("lower") is None            # continuous carries no endpoints


# ------------------------------------------------- exporter: config parsing
def test_physics_from_cfg_reads_and_drops_none():
    from sw2robot.exporter.model import physics_from_cfg
    got = physics_from_cfg({
        "effort": 5, "velocity": 2,
        "dynamics": {"damping": 0.1},
        "safety_controller": {"k_position": 100,     # URDF spelling
                              "k_velocity": 10},
        "calibration": {"rising": 0.0, "falling": None},
    })
    assert got["effort"] == 5.0 and got["velocity"] == 2.0
    assert got["dynamics"] == {"damping": 0.1}
    assert got["safety"] == {"k_position": 100.0, "k_velocity": 10.0}
    assert got["calibration"] == {"rising": 0.0}   # falling=None dropped


def test_physics_from_cfg_safety_alias_and_empty():
    from sw2robot.exporter.model import physics_from_cfg
    assert physics_from_cfg({"safety": {"k_velocity": 3}})["safety"] == \
        {"k_velocity": 3.0}
    empty = physics_from_cfg({"type": "revolute"})
    assert all(empty[k] is None for k in empty)


# ------------------------------------------------- exporter: joints.yaml write
def test_write_template_roundtrips_physics(tmp_path):
    from sw2robot.exporter import jointcfg
    from sw2robot.exporter.model import physics_from_cfg
    j = _rev_joint(effort=5.0, velocity=2.0,
                   dynamics={"damping": 0.1, "friction": 0.0},
                   safety={"soft_lower_limit": -0.9, "k_position": 100,
                           "k_velocity": 10},
                   calibration={"rising": 0.0, "falling": 0.0},
                   mate_types=[], geo_note=None)
    model = types.SimpleNamespace(base_link="a", joints=[j], detected_edges=[])
    p = tmp_path / "r.joints.yaml"
    jointcfg.write_template(model, str(p))
    entry = yaml.safe_load(p.read_text())["joints"][0]
    back = physics_from_cfg(entry)
    assert back["effort"] == 5.0 and back["velocity"] == 2.0
    assert back["dynamics"] == {"damping": 0.1, "friction": 0.0}
    assert back["safety"] == {"soft_lower_limit": -0.9, "k_position": 100.0,
                              "k_velocity": 10.0}
    assert back["calibration"] == {"rising": 0.0, "falling": 0.0}


# ------------------------------------------------------ editor overlay path
def _state(tmp_path, urdf):
    from sw2robot.editor.state import RobotCompilerState
    p = tmp_path / "t.urdf"
    p.write_text(urdf, encoding="utf-8")
    return RobotCompilerState(
        robot_name="t", urdf_path=str(p), package_dir=str(tmp_path),
        joints=[{"name": "j1", "type": "revolute"}],
        links=[{"name": "base"}, {"name": "arm"}], root_link="base")


_URDF = """<?xml version="1.0"?>
<robot name="t">
  <link name="base"/>
  <link name="arm"/>
  <joint name="j1" type="revolute">
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <parent link="base"/><child link="arm"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="10" velocity="3.14"/>
  </joint>
</robot>"""


def test_overlay_applies_and_clears_physics(tmp_path):
    from sw2robot.editor import core
    st = _state(tmp_path, _URDF)
    core.set_actuator(st, "j1", effort=5.0, velocity=2.0)
    core.set_joint_physics(st, "j1", damping=0.1, friction=0.02,
                           soft_lower_limit=-0.9, soft_upper_limit=0.9,
                           k_position=100, k_velocity=10, cal_rising=0.0)
    j = ET.fromstring(core.build_urdf(st, sanitize=False)).find("joint")
    assert j.find("limit").get("effort") == "5"
    assert j.find("dynamics").get("damping") == "0.1"
    assert j.find("safety_controller").get("k_position") == "100"
    assert j.find("calibration").get("rising") == "0"

    # clearing just dynamics removes <dynamics>, keeps the rest
    core.set_joint_physics(st, "j1", damping=None, friction=None)
    j2 = ET.fromstring(core.build_urdf(st, sanitize=False)).find("joint")
    assert j2.find("dynamics") is None
    assert j2.find("safety_controller") is not None
    assert j2.find("calibration") is not None


_URDF_PHYS = _URDF.replace(
    '<limit lower="-1" upper="1" effort="10" velocity="3.14"/>',
    '<limit lower="-1" upper="1" effort="10" velocity="3.14"/>'
    '<dynamics damping="0.5"/>'
    '<safety_controller soft_lower_limit="-0.8" soft_upper_limit="0.6"'
    ' k_position="5" k_velocity="2"/>')


def test_base_physics_kept_until_the_overlay_holds_them(tmp_path):
    """An edit of something else keeps the base URDF's physics; a physics
    edit takes them over, so a field not sent keeps the base's value."""
    from sw2robot.editor import core
    st = _state(tmp_path, _URDF_PHYS)
    core.rename_joint(st, "j1", "swing")
    j = ET.fromstring(core.build_urdf(st, sanitize=False)).find("joint")
    assert j.find("dynamics").get("damping") == "0.5"
    assert j.find("safety_controller").get("k_velocity") == "2"
    core.set_joint_physics(st, "j1", friction=0.1)
    j = ET.fromstring(core.build_urdf(st, sanitize=False)).find("joint")
    assert j.find("dynamics").attrib == {"damping": "0.5", "friction": "0.1"}
    core.set_joint_physics(st, "j1", damping=None, friction=None)
    j = ET.fromstring(core.build_urdf(st, sanitize=False)).find("joint")
    assert j.find("dynamics") is None


def test_reverse_direction_turns_the_base_soft_limits(tmp_path):
    from sw2robot.editor import core
    st = _state(tmp_path, _URDF_PHYS)
    core.reverse_direction(st, "j1")
    sc = ET.fromstring(core.build_urdf(st, sanitize=False)).find(
        "joint").find("safety_controller")
    assert (sc.get("soft_lower_limit"), sc.get("soft_upper_limit")) == (
        "-0.6", "0.8")


def test_sidecar_without_physics_flag_still_holds_its_physics():
    from sw2robot.editor.state import JointEdit
    assert JointEdit.model_validate({"damping": None}).physics is False
    assert JointEdit.model_validate({"damping": 0.2}).physics is True
    assert JointEdit.model_validate(
        {"damping": 0.2, "physics": False}).physics is False


def test_overlay_physics_skipped_on_fixed(tmp_path):
    from sw2robot.editor import core
    st = _state(tmp_path, _URDF)
    core.set_joint_physics(st, "j1", damping=0.1)
    core.set_joint_type(st, "j1", "fixed")
    j = ET.fromstring(core.build_urdf(st, sanitize=False)).find("joint")
    assert j.find("dynamics") is None            # not emitted on a fixed joint


# ---------------------------------------------------- CAD-mode web patchers
_YAML = """base: base_link
joints:
  - parent: base
    child:  arm
    type:   revolute # mates: concentric
    lower: -1.00000
    upper: 1.00000
  - parent: arm
    child:  tip
    type:   fixed

# --- reference (do not touch) ---
#   base <-> arm
"""

_FULL = {"child": "arm", "effort": 5.0, "velocity": 2.0, "damping": 0.1,
         "friction": None, "soft_lower_limit": -0.9, "soft_upper_limit": 0.9,
         "k_position": 100, "k_velocity": 10, "cal_rising": 0.0,
         "cal_falling": None}
# every field sent, and emptied: what clears a joint's physics
_CLEARED = {k: None for k in _FULL if k != "child"} | {"child": "arm"}


def test_yaml_patch_insert_idempotent_clear():
    from sw2robot.editor import webserver as ws
    from sw2robot.exporter.model import physics_from_cfg

    doc = ws._parse_doc(_YAML)
    n = ws._set_joint_physics_yaml(doc, "arm", _FULL)
    out = doc.text
    assert n == 1
    entry = next(j for j in yaml.safe_load(out)["joints"]
                 if j["child"] == "arm")
    back = physics_from_cfg(entry)
    assert back["effort"] == 5.0 and back["velocity"] == 2.0
    assert back["dynamics"] == {"damping": 0.1}          # friction=None dropped
    assert back["safety"]["k_position"] == 100.0
    assert back["calibration"] == {"rising": 0.0}
    # the reference comment block is preserved untouched
    assert "# --- reference (do not touch) ---" in out
    # replay is stable (idempotent)
    ws._set_joint_physics_yaml(doc, "arm", _FULL)
    assert doc.text == out
    # clearing drops every physics line again
    ws._set_joint_physics_yaml(doc, "arm", _CLEARED)
    cleared = doc.text
    assert cleared == _YAML
    assert "dynamics:" not in cleared and "effort:" not in cleared
    assert "calibration:" not in cleared


def test_physics_judged_from_the_built_joint():
    """The editor reports a physics edit as applied when the built joint
    has every value set and none of the cleared ones."""
    from sw2robot.editor import webserver as ws

    def joint(inner):
        return ET.fromstring(
            '<joint name="j" type="revolute"><child link="arm"/>'
            f'{inner}</joint>')

    full = joint('<limit lower="-1" upper="1" effort="5" velocity="2"/>'
                 '<dynamics damping="0.1"/>'
                 '<safety_controller soft_lower_limit="-0.9" '
                 'soft_upper_limit="0.9" k_position="100" k_velocity="10"/>'
                 '<calibration rising="0"/>')
    assert ws._physics_in_joint(full, _FULL)
    # a value the build rounded to six significant digits still matches
    assert ws._physics_in_joint(full, dict(_FULL, damping=0.1000001))
    # a cleared field the joint still has, or a value it lacks, does not
    assert not ws._physics_in_joint(full, _CLEARED)
    assert not ws._physics_in_joint(full, dict(_FULL, effort=6.0))
    assert not ws._physics_in_joint(
        joint('<limit lower="-1" upper="1" effort="5" velocity="2"/>'),
        _FULL)
    assert ws._physics_in_joint(
        joint('<limit lower="-1" upper="1" effort="5" velocity="2"/>'),
        {"child": "arm"})
    assert not ws._physics_in_joint(None, _FULL)
