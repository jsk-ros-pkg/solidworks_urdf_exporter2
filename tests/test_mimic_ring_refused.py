"""A mimic whose master already follows the follower is refused.

Linking two joints with mimic the other way round (or round a ring of
three) used to be saved: the joints.yaml then held a ring of mimics, the
build dropped every mimic on it, and the page, reading the URDF, offered no
unlink.  Whether mimics form a ring is now decided in one place
(``loops.mimic_rings``), which the build, the CAD editor's joints.yaml
writer and the URDF editor's ``core.set_mimic`` all ask; the editors refuse
the closing mimic before anything is saved and name the ring.  A ring an
older version already wrote is reported to the page so it can be unlinked.
"""

import pytest

from sw2robot.exporter.modelparts.loops import (
    MimicRingError,
    check_mimic_ring,
    mimic_rings,
)

ROWS = """\
joints:
- parent: base
  child: arm
  type: revolute
- parent: arm
  child: plate
  type: revolute
- parent: base
  child: wheel
  type: revolute
"""
ARM, PLATE, WHEEL = "base__arm", "arm__plate", "base__wheel"


def _doc(txt=ROWS):
    from sw2robot.editor.server.yamldoc import _parse_doc
    return _parse_doc(txt)


def _link(doc, child, master):
    from sw2robot.editor.server.joint_rows import _set_mimic_yaml
    return _set_mimic_yaml(doc, child, master, 1.0, 0.0, False)


def _unlink(doc, child):
    from sw2robot.editor.server.joint_rows import _set_mimic_yaml
    return _set_mimic_yaml(doc, child, None, 1.0, 0.0, True)


# ------------------------------------------------------------ the one rule
def test_rings_are_found_once_each_and_chains_are_not():
    assert mimic_rings({"a": "b", "b": "c"}) == []
    assert mimic_rings({"a": "a"}) == [["a"]]
    assert mimic_rings({"a": "b", "b": "a", "c": "a"}) == [["a", "b"]]
    assert mimic_rings({"a": "b", "b": "c", "c": "a"}) == [["a", "b", "c"]]


def test_check_names_the_ring_from_the_follower():
    with pytest.raises(MimicRingError) as e:
        check_mimic_ring({"b": "c", "c": "a"}, "a", "b")
    assert e.value.ring == ["a", "b", "c"]
    assert "already follows" in str(e.value)
    with pytest.raises(MimicRingError, match="itself"):
        check_mimic_ring({}, "a", "a")
    check_mimic_ring({"b": "c"}, "a", "b")          # a chain stays allowed


# ------------------------------------------------------- CAD joints.yaml
def test_two_joint_ring_is_refused_and_the_first_mimic_stays():
    doc = _doc()
    assert _link(doc, "plate", ARM)
    before = doc.text
    with pytest.raises(MimicRingError) as e:
        _link(doc, "arm", PLATE)
    assert e.value.ring == [ARM, PLATE]
    assert doc.text == before


def test_three_joint_ring_is_refused():
    doc = _doc()
    _link(doc, "plate", ARM)
    _link(doc, "wheel", PLATE)
    with pytest.raises(MimicRingError) as e:
        _link(doc, "arm", WHEEL)
    assert e.value.ring == [ARM, WHEEL, PLATE]


def test_a_joint_following_itself_is_refused():
    with pytest.raises(MimicRingError):
        _link(_doc(), "arm", ARM)


def test_a_chain_is_allowed():
    doc = _doc()
    _link(doc, "plate", ARM)
    _link(doc, "wheel", PLATE)
    from sw2robot.editor.server.joint_rows import _mimic_masters
    assert _mimic_masters(doc)[0] == {PLATE: ARM, WHEEL: PLATE}


def test_unlink_then_relink_the_other_way_round_is_allowed():
    doc = _doc()
    _link(doc, "plate", ARM)
    _unlink(doc, "plate")
    _link(doc, "arm", PLATE)
    from sw2robot.editor.server.joint_rows import _mimic_masters
    assert _mimic_masters(doc)[0] == {ARM: PLATE}


def test_ring_already_in_joints_yaml_is_shown_for_unlinking():
    from sw2robot.editor.server.joint_rows import _mimic_ring_links
    txt = ROWS.replace(
        "  child: arm\n  type: revolute\n",
        f"  child: arm\n  type: revolute\n  mimic:\n    joint: {PLATE}\n")
    txt = txt.replace(
        "  child: plate\n  type: revolute\n",
        f"  child: plate\n  type: revolute\n  mimic:\n    joint: {ARM}\n")
    txt += "joint_names:\n  base__arm: shoulder\n"
    jid_of = {"arm": ARM, "plate": PLATE, "wheel": WHEEL}
    assert _mimic_ring_links(txt, jid_of) == {
        "arm": ["shoulder", PLATE], "plate": ["shoulder", PLATE]}
    # unlinking one breaks the ring
    doc = _doc(txt)
    _unlink(doc, "arm")
    assert _mimic_ring_links(doc.text, jid_of) == {}


# --------------------------------------------------------- plain URDF
URDF = """<robot name="r">
  <link name="base"/><link name="arm"/><link name="plate"/><link name="wheel"/>
  <joint name="j_arm" type="revolute"><parent link="base"/><child link="arm"/>
    <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
  <joint name="j_plate" type="revolute"><parent link="arm"/><child link="plate"/>
    <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
  <joint name="j_wheel" type="revolute"><parent link="base"/><child link="wheel"/>
    <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/>
    <mimic joint="j_arm"/></joint>
</robot>
"""


@pytest.fixture
def state(tmp_path):
    from sw2robot.editor import core
    (tmp_path / "urdf").mkdir()
    path = tmp_path / "urdf" / "r.urdf"
    path.write_text(URDF, encoding="utf-8")
    return core.load_module(str(path), str(tmp_path))


def _um(state, *changes):
    from sw2robot.editor.server.urdf_mode import _um_set_mimic
    return _um_set_mimic(state, list(changes))


def test_urdf_ring_with_the_files_own_mimic_is_refused(state):
    from sw2robot.editor import core
    # j_wheel already follows j_arm in the URDF itself
    with pytest.raises(MimicRingError) as e:
        _um(state, {"child": "arm", "master": "j_wheel"})
    assert e.value.ring == ["j_arm", "j_wheel"]
    assert core.mimic_masters(state) == {"j_wheel": "j_arm"}


def test_urdf_changes_that_only_together_make_a_ring_are_all_refused(state):
    from sw2robot.editor import core
    with pytest.raises(MimicRingError):
        _um(state, {"child": "plate", "master": "j_arm"},
            {"child": "arm", "master": "j_plate"})
    assert core.mimic_masters(state) == {"j_wheel": "j_arm"}


def test_urdf_chain_and_relink_the_other_way_round_are_allowed(state):
    from sw2robot.editor import core
    r = _um(state, {"child": "plate", "master": "j_wheel"})
    assert r["applied"] == ["plate"]
    r = _um(state, {"child": "plate", "clear": True},
            {"child": "wheel", "master": "j_plate"})
    assert r["applied"] == ["plate", "wheel"]
    assert core.mimic_masters(state)["j_wheel"] == "j_plate"


def test_urdf_self_mimic_is_refused(state):
    with pytest.raises(MimicRingError, match="itself"):
        _um(state, {"child": "arm", "master": "j_arm"})
