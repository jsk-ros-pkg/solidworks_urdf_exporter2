"""A mirrored limb has the same links as the limb it was copied from.

Several parts can form one link: the model lists the extra ones in
``lumped_links`` and the URDF writer folds them into their parents.  The
copies of those parts were not listed, so the source side came out as one
link and the generated side as one link per part.
"""
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from sw2robot.exporter.limb_mirror import mirror_limbs
from sw2robot.exporter.model import Component, Joint, RobotModel
from sw2robot.exporter.urdf_writer import write_urdf

PREFIX = "left_"


def _comp(link, mass):
    return Component(name=f"{link}-1", link_name=link, part_path="p.SLDPRT",
                     is_subassembly=False, world=np.eye(4), fixed=False,
                     dof=None, sw_mass=mass, sw_com=[0.05, 0.02, 0.0],
                     sw_inertia=[0.1, 0.0, 0.0, 0.2, 0.0, 0.3])


def _joint(parent, child, jtype, xyz):
    return Joint(name=f"{parent}__{child}", parent=parent, child=child,
                 jtype=jtype, xyz=xyz, rpy=[0.0, 0.0, 0.0],
                 axis=None if jtype == "fixed" else [0.0, 0.0, 1.0],
                 lower=None if jtype == "fixed" else -1.0,
                 upper=None if jtype == "fixed" else 1.0)


def _model():
    """A torso with one arm whose link is a frame, a cover and its bolt."""
    return RobotModel(
        name="r", base_link="torso",
        components=[_comp("torso", 5.0), _comp("arm", 1.0),
                    _comp("cover", 0.5), _comp("bolt", 0.1),
                    _comp("hand", 0.3)],
        joints=[_joint("torso", "arm", "revolute", [0.0, -0.2, 0.0]),
                _joint("arm", "cover", "fixed", [0.0, -0.1, 0.0]),
                _joint("cover", "bolt", "fixed", [0.0, 0.0, 0.1]),
                _joint("arm", "hand", "revolute", [0.0, -0.3, 0.0])],
        lumped_links=["cover", "bolt"])


def _masses(model, tmp_path):
    path = tmp_path / "pkg" / "urdf" / "r.urdf"
    path.parent.mkdir(parents=True)
    write_urdf(model, str(path))
    return {link.get("name"): float(link.find("inertial/mass").get("value"))
            for link in ET.parse(path).getroot().findall("link")}


def test_the_copy_folds_the_parts_its_source_folds(tmp_path):
    model = _model()
    mirror_limbs(model, [{"root": "arm", "plane": "xz", "prefix": PREFIX}])
    masses = _masses(model, tmp_path)
    assert set(masses) == {"base_link", "arm", "hand",
                           PREFIX + "arm", PREFIX + "hand"}
    assert masses[PREFIX + "arm"] == pytest.approx(1.6)
    assert masses[PREFIX + "arm"] == pytest.approx(masses["arm"])


def test_a_copied_part_on_its_own_keeps_its_link(tmp_path):
    """The limb IS a folded part: the copy is what the config asked for, so
    it is not folded away into the link it hangs from."""
    model = _model()
    mirror_limbs(model, [{"root": "cover", "plane": "xz", "prefix": PREFIX}])
    masses = _masses(model, tmp_path)
    assert set(masses) == {"base_link", "arm", "hand", PREFIX + "cover"}
    assert masses[PREFIX + "cover"] == pytest.approx(0.6)
