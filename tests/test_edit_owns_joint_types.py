"""A joint edit may not change the type of a joint it is not coupled to.

Setting one joint to planar may change any joint's frame or name (the build
chooses its tree by the types), but when another joint went from revolute to
fixed with it, that change is not the edit's and the save is refused.
"""
import xml.etree.ElementTree as ET

from sw2robot.editor.server.commit import EDIT_KINDS, Robot


def _robot(t_arm, t_plate):
    return Robot(ET.fromstring(f"""<robot name="r">
      <link name="base"/><link name="arm"/><link name="plate"/>
      <joint name="arm_joint" type="{t_arm}"><parent link="base"/>
        <child link="arm"/></joint>
      <joint name="plate_joint" type="{t_plate}"><parent link="base"/>
        <child link="plate"/></joint>
    </robot>"""))


def test_retyping_one_joint_does_not_own_another_type():
    before, after = _robot("revolute", "fixed"), _robot("fixed", "planar")
    owned = {("joint", "plate_joint")}
    may = EDIT_KINDS["joint"](before, after, owned)
    assert ("joint", "arm_joint") in before.changed(after)
    assert ("joint", "arm_joint") not in may


def test_retyping_one_joint_still_lets_others_move():
    before, after = _robot("revolute", "fixed"), _robot("revolute", "planar")
    may = EDIT_KINDS["joint"](before, after, {("joint", "plate_joint")})
    assert ("joint", "arm_joint") in may
