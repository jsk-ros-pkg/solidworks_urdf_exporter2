"""``mirror_limbs:`` with several entries on one limb.

A reflection of a reflection is a half turn, so the fourth leg of a robot
modelled with one leg is the copy of a copy: an entry whose ``root`` is a
link an earlier entry generated.  That entry was refused as "the robot's
root", because the joints were read once, before any entry ran.

The copies' joints were named by the rename applied to the joint's key
only, while the links' names also follow the name they are shown by: two
renames on one limb gave every copy ``<key>__mirrored`` and the build
stopped on duplicate joint names.
"""
import numpy as np
import pytest
import yaml
from test_loop_mimic import _comp, _graph, _hinge_z
from test_mirror_limb_mimic import _fk

from sw2robot.exporter import jointcfg
from sw2robot.exporter.jointref import JointIndex
from sw2robot.exporter.model import build_model

# one leg on the +x +y corner of the base: the hip at H, the knee at K,
# the foot point F on the plate
H, K, F = (1.0, 1.0, 0.0), (2.0, 1.0, 0.0), (3.0, 1.0, 0.0)
XZ, YZ = np.diag([1.0, -1.0, 1.0]), np.diag([-1.0, 1.0, 1.0])


def _one_leg():
    base = _comp("base", fixed=True)
    arm, plate = _comp("arm", H), _comp("plate", K)
    return _graph([base, arm, plate],
                  [_hinge_z("base", "arm", H), _hinge_z("arm", "plate", K)],
                  ground=["base"])


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    graph = _one_leg()
    path = tmp_path_factory.mktemp("chained") / "joints.yaml"
    jointcfg.write_template(build_model(graph, base_hint="base"), str(path))
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["link_names"] = {"arm": "front_left_arm", "plate": "front_left_plate"}
    cfg["joint_names"] = {"base__arm": "front_left_hip",
                          "arm__plate": "front_left_knee"}
    return graph, cfg


def _build(template, specs, **extra):
    graph, cfg = template
    return build_model(graph, config={**cfg, "mirror_limbs": specs, **extra})


def _foot(model, plate, q, point=F):
    """``point`` (in the base frame at rest), carried by link ``plate`` to
    joint values ``q``."""
    rest, moved = _fk(model, {}), _fk(model, q)
    p = np.append(np.asarray(point, float), 1.0)
    return (moved[plate] @ np.linalg.inv(rest[plate]) @ p)[:3]


def _joint_of(model, child):
    return next(j for j in model.joints if j.child == child)


CHAIN = [{"root": "arm", "plane": "xz", "prefix": "r_"},
         {"root": "arm", "plane": "yz", "prefix": "b_"},
         {"root": "r_arm", "plane": "yz", "prefix": "b_"}]


def _check_four_legs(model):
    legs = {"": np.eye(3), "r_": XZ, "b_": YZ, "b_r_": YZ @ XZ}
    for prefix in legs:
        assert f"{prefix}plate" in {c.link_name for c in model.components}
    # the same value on every leg's joints is the mirror-symmetric pose
    q = {}
    for prefix in legs:
        q[_joint_of(model, f"{prefix}arm").name] = 0.3
        q[_joint_of(model, f"{prefix}plate").name] = -0.5
    src_rest = _foot(model, "plate", {})
    src_moved = _foot(model, "plate", q)
    assert np.allclose(src_rest, F)
    assert not np.allclose(src_moved, F)
    for prefix, R in legs.items():
        # the copy's plate carries the reflected foot where the reflection
        # of the source's foot goes
        foot = R @ np.asarray(F)
        assert np.allclose(_fk(model, {})[f"{prefix}plate"][:3, 3],
                           R @ np.asarray(K), atol=1e-9), prefix
        assert np.allclose(_foot(model, f"{prefix}plate", q, foot),
                           R @ src_moved, atol=1e-9), prefix


def test_a_generated_limb_is_mirrored_again(template):
    model = _build(template, CHAIN)
    _check_four_legs(model)
    # the fourth leg hangs on the base, as the copy it was made from
    assert _joint_of(model, "b_r_arm").parent == "base"
    r_hip, br_hip = _joint_of(model, "r_arm"), _joint_of(model, "b_r_arm")
    assert (br_hip.lower, br_hip.upper) == (r_hip.lower, r_hip.upper)
    by_link = {c.link_name: c for c in model.components}
    # the copy of a copy is a copy of the CAD link, reflected through both
    # planes: what holds on that link reaches it as it reaches a first copy
    assert by_link["b_r_arm"].mirrored_from == "arm"
    assert by_link["b_r_arm"].mirror_signs == (-1, -1, 1)
    assert by_link["b_r_arm"].sw_mass == by_link["arm"].sw_mass


def test_entries_in_another_order(template):
    model = _build(template, [CHAIN[2], CHAIN[1], CHAIN[0]])
    _check_four_legs(model)


def test_a_mass_on_the_source_reaches_the_copy_of_a_copy(template):
    model = _build(template, CHAIN, masses={"arm": 0.7})
    by_link = {c.link_name: c for c in model.components}
    assert by_link["b_r_arm"].mass_target == pytest.approx(0.7)
    assert by_link["r_arm"].mass_target == pytest.approx(0.7)


def test_entries_that_wait_for_each_other_are_refused(template, capsys):
    model = _build(template, [{"root": "r_arm", "plane": "yz", "prefix": "b_"},
                              {"root": "b_arm", "plane": "xz",
                               "prefix": "r_"}])
    out = capsys.readouterr().out
    assert "circle" in out
    assert not any(c.mirrored_from for c in model.components)


def _names(model):
    return ({c.link_name for c in model.components if c.mirrored_from},
            {j.name for j in model.joints if j.geo_note
             and j.geo_note.startswith("mirrored from")})


def test_two_renames_give_distinct_joint_names(template):
    model = _build(template, [
        {"root": "arm", "plane": "xz", "rename": {"left": "right"}},
        {"root": "arm", "plane": "yz", "rename": {"front": "rear"}}])
    links, joints = _names(model)
    assert links == {"front_right_arm", "front_right_plate",
                     "rear_left_arm", "rear_left_plate"}
    assert joints == {"front_right_hip", "front_right_knee",
                      "rear_left_hip", "rear_left_knee"}


def test_three_renames_on_one_limb(template):
    model = _build(template, [
        {"root": "arm", "plane": "xz", "rename": {"left": "right"}},
        {"root": "arm", "plane": "yz", "rename": {"front": "rear"}},
        {"root": "arm", "plane": "xy", "rename": {"front_left": "low_left"}}])
    _links, joints = _names(model)
    assert joints == {"front_right_hip", "front_right_knee",
                      "rear_left_hip", "rear_left_knee",
                      "low_left_hip", "low_left_knee"}


def test_a_rename_the_joint_names_do_not_match_keeps_its_names(template):
    graph, cfg = template
    model = build_model(graph, config={
        **cfg, "joint_names": {},
        "mirror_limbs": [{"root": "arm", "plane": "xz",
                          "rename": {"left": "right"}}]})
    _links, joints = _names(model)
    assert joints == {"base__arm__mirrored", "arm__plate__mirrored"}


def test_the_former_joint_name_still_finds_the_copy(template):
    graph, cfg = template
    spec = [{"root": "arm", "plane": "xz", "rename": {"left": "right"}}]
    names = {**cfg["joint_names"], "base__arm__mirrored": "right_hip_motor"}
    model = build_model(graph, config={**cfg, "joint_names": names,
                                       "mirror_limbs": spec})
    hip = _joint_of(model, "front_right_arm")
    assert hip.name == "front_right_hip"
    assert hip.former_names == ("base__arm__mirrored",)
    assert model.joint_names.get("front_right_hip") == "right_hip_motor"
    m = JointIndex.from_joints(model.joints).match("base__arm__mirrored")
    assert m.key == "front_right_hip"
