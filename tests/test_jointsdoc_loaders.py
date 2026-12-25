"""Every kind of JointsDoc edit writes the same text whether the joints.yaml
is read with libyaml or with the Python loader.

The edits are placed by the marks of the tree read after each change, so a
mark that differs between the two loaders (text outside ASCII or outside
the BMP, CRLF) would put the next edit somewhere else.
"""

import pytest
import yaml

from sw2robot.exporter import jointcfg
from sw2robot.exporter.jointsdoc import JointsDoc, Raw

TEXT = """\
# robot: base -> arm -> plate  (é, 😀)
base: base

joints:
  # the shoulder 😀
  - parent: base   # ü
    child: arm
    type: revolute  # mates: concentric
    lower: -1.5
    upper: 2.25
    axis_dir: [0, 0, 1]
    note: |
      straße 😀
      second line

  - parent: arm
    child: plate  # 平板
    type: prismatic
    lower: 0
    upper: 0.1
    mimic: {joint: base__arm, multiplier: 2, offset: 0.5}
    list: [a, b]

joint_names:
  base__arm: shoulder  # 肩
mass_only: [plate]
# trailing 😀
"""


def _edits(doc):
    doc.reverse_row(doc.row(child="plate").index, axis_point=(0, 0, 0.5))
    doc.reverse_row(doc.row(child="arm").index, axis_point=(0.1, 0, 0))
    doc.swap_parent_child(1)
    doc.set_row_value(0, "upper", 3.5)
    doc.remove_row_key(1, "list")
    doc.set_limits(1, -0.25, 0.75)
    doc.set_mimic(1, "shoulder", -1, 0.25)
    doc.set_type(0, "continuous")
    doc.set_physics(0, effort=12.5, velocity=3)
    doc.set_name(1, "elbow 😀")
    doc.set_map_entry("joint_names", "arm__plate", "elbow")
    doc.update_list("mass_only", add=["arm"])
    doc.set_section("base", "plate", at="start")
    doc.set_value(("joints", 0, "comment"), Raw("'ü 😀'  # 😀"))
    doc.reverse_row(0)
    doc.clear_limits(0)
    doc.clear_name(1)
    return doc.text


def _off(monkeypatch):
    monkeypatch.setattr(jointcfg, "_CStrictLoader", None)
    monkeypatch.setattr(jointcfg, "_CCollectingLoader", None)


@pytest.mark.skipif(not hasattr(yaml, "CSafeLoader"), reason="no libyaml")
@pytest.mark.parametrize("nl", ["\n", "\r\n"])
def test_edits_write_the_same_text_with_both_loaders(monkeypatch, nl):
    text = TEXT.replace("\n", nl)
    used = []
    real = jointcfg.read_yaml

    def seen(t, step, collecting=False):
        return real(t, lambda ld: (used.append(type(ld)), step(ld))[1],
                    collecting)

    monkeypatch.setattr(jointcfg, "read_yaml", seen)
    with_c = _edits(JointsDoc(text))
    assert used and all(issubclass(t, yaml.CSafeLoader) for t in used)
    used.clear()
    _off(monkeypatch)
    with_python = _edits(JointsDoc(text))
    assert used and not any(issubclass(t, yaml.CSafeLoader) for t in used)
    assert with_c == with_python
    assert with_c != text
    assert jointcfg.loads(with_c) == yaml.load(
        with_c, Loader=jointcfg.StrictLoader)
