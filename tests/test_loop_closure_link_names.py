"""The loop-closure relay config names its links as the URDF does.

``config/loop_closures.yaml`` of the ROS 2 package tells the relay which two
links the cut hinge joins.  The relay looks them up in the URDF, so a link
renamed by ``link_names:`` (or a root renamed by ``root_link_name:``) has to
appear there under its URDF name, as the joint lists already do.
"""
import xml.etree.ElementTree as ET

import numpy as np
from test_loop_mimic import _parallelogram

from sw2robot.exporter.export import _loop_closures_cfg
from sw2robot.exporter.model import Component, Joint, RobotModel
from sw2robot.exporter.pipeline import normal_output

RENAMES = {"inlink": "crank", "coupler": "shank", "outlink": "rocker"}


def _urdf_links(urdf):
    return {link.get("name") for link in ET.fromstring(urdf).iter("link")}


def test_renamed_links_name_the_closure_ends_as_the_urdf_does(tmp_path):
    out = normal_output(_parallelogram(), {"link_names": RENAMES},
                        urdf_path=str(tmp_path / "urdf" / "t.urdf"))
    links = _urdf_links(out.urdf)
    (closure,) = out.closures["closures"]
    ends = {closure["link_a"], closure["link_b"]}
    assert ends <= links
    assert ends == {"shank", "rocker"}


def _comp(name, link, xyz):
    w = np.eye(4)
    w[:3, 3] = xyz
    return Component(name=name, link_name=link, part_path=None,
                     is_subassembly=False, world=w, fixed=False, dof=0)


def test_a_closure_on_the_renamed_root_names_the_root_link():
    comps = [_comp("plate-1", "plate", (0, 0, 0)),
             _comp("arm-1", "arm", (0.1, 0, 0))]
    joints = [Joint("plate__arm", "plate", "arm", "revolute",
                    xyz=[0.1, 0, 0], axis=[0, 0, 1], lower=-1, upper=1)]
    model = RobotModel(
        name="t", components=comps, joints=joints, base_link="plate",
        root_link_name="torso",
        loop_closures={"closures": [{"link_a": "base_link", "link_b": "arm",
                                     "point": [0.1, 0.0, 0.0],
                                     "axis": [0.0, 0.0, 1.0]}],
                       "dependent": ["plate__arm"], "independent": []})
    cfg = _loop_closures_cfg(model, {}, {"arm": "forearm"})
    (closure,) = cfg["closures"]
    assert (closure["link_a"], closure["link_b"]) == ("torso", "forearm")
