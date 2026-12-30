"""Single steps of the SW2URDF payload route, each on inputs made here."""

import numpy as np

from sw2robot.exporter.instance_tree import InstanceTree
from sw2robot.exporter.state import ComponentState
from sw2robot.exporter.sw2urdf_import.bridge import (
    _ComponentPaths,
    _fixed_link_pids,
    _mirror_flipped_joints,
    _named_by_link,
    _oriented_joint_axis,
    _shared_components,
    _unique_joint_name,
)


def _paths(*names, keep_whole=()):
    comps = [ComponentState(name=n, link_name=n.replace("-", "_"),
                            world=np.eye(4).ravel().tolist())
             for n in names]
    tree = InstanceTree({"components": comps, "subassemblies": {}},
                        pose_roots=False)
    return _ComponentPaths(tree, keep_whole=keep_whole)


def test_unique_joint_name_numbers_a_name_used_again(capsys):
    used = set()
    assert _unique_joint_name(used, "fixed", "arm") == "fixed"
    assert _unique_joint_name(used, "fixed", "plate") == "fixed_2"
    assert _unique_joint_name(used, "fixed", "cover") == "fixed_3"
    assert used == {"fixed", "fixed_2", "fixed_3"}
    assert "the joint to 'plate' is named 'fixed_2'" in capsys.readouterr().out


def test_shared_components_counts_a_part_inside_a_link_held_whole():
    # "arm" holds the sub-assembly "arm-1" whole; "plate" names a part in it
    shared = _shared_components({"base": "base-1", "arm": "arm-1",
                                 "plate": "arm-1/plate-1"},
                                {"base-1": [], "arm-1": [],
                                 "arm-1/plate-1": []})
    assert shared == {"arm-1/plate-1": ["arm", "plate"]}
    assert _shared_components({"base": "base-1", "arm": "arm-1"},
                              {"base-1": ["plate-1"], "arm-1": []}) == {}


def test_mirror_flipped_joints_turns_limits_and_mimic_of_the_follower():
    joints = [
        {"name": "drive", "flipped": True, "lower": -1.0, "upper": 2.0},
        {"name": "follow", "flipped": False,
         "mimic": {"joint": "drive", "multiplier": 2.0, "offset": 0.5}},
    ]
    _mirror_flipped_joints(joints)
    assert (joints[0]["lower"], joints[0]["upper"]) == (-2.0, 1.0)
    # only the driver turned: the coupling changes sign, the offset does not
    assert joints[1]["mimic"] == {"joint": "drive", "multiplier": -2.0,
                                  "offset": 0.5}


def test_component_paths_warn_once_per_rebound_path(capsys):
    paths = _paths("base-1", "arm-1", keep_whole=("arm-1",))
    assert paths.path("arm-1@robot/plate-1@arm") == "arm-1"
    assert paths.path("arm-1@robot/plate-1@arm") == "arm-1"
    out = capsys.readouterr().out
    assert out.count("lies inside 'arm-1'") == 1


def test_fixed_link_leaves_a_claimed_part_to_its_first_link(capsys):
    paths = _paths("base-1", "arm-1", "plate-1")
    named = _named_by_link([{"link_name": "base", "components": ["base-1"]},
                            {"link_name": "arm", "components": ["arm-1"]}],
                           paths)
    kept = _fixed_link_pids(paths, named, "plate", ["plate-1", "arm-1"],
                            {"base-1", "arm-1"})
    assert kept == ["plate-1"]
    assert "also lists parts of ['arm-1']" in capsys.readouterr().out
    # nothing of its own left: the link becomes a frame
    assert _fixed_link_pids(paths, named, "cover", ["arm-1"],
                            {"base-1", "arm-1"}) is None


def _arm_joint(stored_vector, authored_axis, compat=False):
    """Axis and flip of an ``arm`` joint on ``base``, child frame rotated."""
    # Child frame turned 90 deg about z: joint-frame y is document -x.
    origin = np.eye(4)
    origin[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    return _oriented_joint_axis(np.asarray(stored_vector, float), authored_axis,
                       origin, "arm", compat)


def test_flip_follows_the_authored_axis_not_the_reference_vector():
    # The add-in authored y (document -x).  Whichever way the reference
    # line's vector points, the written axis is +x, opposite to the
    # authored one, so the range must be mirrored in both cases.
    for stored in ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]):
        axis, flipped = _arm_joint(stored, [0.0, 1.0, 0.0])
        assert list(axis) == [1.0, 0.0, 0.0]
        assert flipped is True
    # Authored -y (document +x): written +x agrees, nothing is mirrored.
    for stored in ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]):
        axis, flipped = _arm_joint(stored, [0.0, -1.0, 0.0])
        assert list(axis) == [1.0, 0.0, 0.0]
        assert flipped is False


def test_compat_keeps_the_authored_sign_and_never_mirrors():
    for stored in ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]):
        axis, flipped = _arm_joint(stored, [0.0, 1.0, 0.0], compat=True)
        assert list(axis) == [-1.0, 0.0, 0.0]
        assert flipped is False


def test_default_range_about_the_authored_axis_is_kept():
    joints = []
    for stored in ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]):
        axis, flipped = _arm_joint(stored, [0.0, 1.0, 0.0])
        joints.append({"name": f"arm{len(joints)}", "flipped": flipped,
                       "lower": -0.3, "upper": 1.2, "axis": axis})
    _mirror_flipped_joints(joints)
    for j in joints:
        # written +x is authored -: range about +x is the mirror
        assert (j["lower"], j["upper"]) == (-1.2, 0.3)
