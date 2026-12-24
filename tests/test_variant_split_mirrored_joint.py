"""A setting that names a joint or link of a mirrored limb whose root a
variant splits.

The normal build keeps the ``arm-1`` sub-assembly (``plate`` + ``pin``,
welded) whole as the link ``arm_1``, hinged on ``base_1`` and carrying
``hand_1``; ``mirror_limbs:`` copies the limb from ``arm_1`` as
``mirrored_arm_1`` / ``mirrored_hand_1`` with the joints
``mirrored_base_1__arm_1`` / ``mirrored_arm_1__hand_1``.  A variant that
expands ``arm-1`` has no link ``arm_1``, so the entry makes no copy there:
every link and joint of the copied limb is a name of the normal build this
build does not make.  The expanded build leaves a setting naming one to the
variant, which reports it (the editor's sub-assembly view stays open); a
misspelt name is still refused.
"""
import contextlib
import io

import pytest
import yaml
from test_classify_geo import Z, coinc_planes, conc, dup
from test_expand import _comp, _edge
from test_variant_split_mirrored_link import _get, _post

from sw2robot.exporter.state import GraphState, SubGraph

SUB = "X:/fake/arm.SLDASM"
NAME = "t"
MIRROR = [{"root": "arm_1", "plane": "xz", "prefix": "mirrored_"}]
VARIANT = {"open": {"subassemblies": {"arm-1": "expand"}}}
JOINT = "base_1__arm_1"
COPY = "mirrored_base_1__arm_1"


def _hinge(a, b, p, owners):
    edge = _edge(a, b, dup(conc(p, Z), coinc_planes(p, Z)))
    for g in edge.mates:
        g.owners = list(owners)
    return edge


def _graph():
    pin_at = (0.1, 0.0, 0.1)
    weld = conc(pin_at, Z)
    weld["radii"] = [0.0015, 0.0015]
    plate = _comp("plate-1", "plate_1", xyz=(0.1, 0.05, 0.1),
                  path="X:/fake/plate.SLDPRT")
    plate.fixed = True
    sub = SubGraph(
        components=[_comp("pin-1", "pin_1", xyz=pin_at,
                          path="X:/fake/pin.SLDPRT"), plate],
        edges=[_edge("pin-1", "plate-1", dup(weld, coinc_planes(pin_at, Z)))],
        ground=["plate-1"])
    base = _comp("base-1", "base_1", path="X:/fake/base.SLDPRT")
    base.fixed = True
    arm = _comp("arm-1", "arm_1", xyz=(0.1, 0.05, 0.1), sub=True, path=SUB)
    hand = _comp("hand-1", "hand_1", xyz=(0.2, 0.05, 0.1),
                 path="X:/fake/hand.SLDPRT")
    return GraphState(
        robot_name=NAME, source_assembly=f"{NAME}.SLDASM",
        components=[base, arm, hand],
        edges=[_hinge("base-1", "arm-1", [0.1, 0.05, 0.1],
                      ["base-1", "arm-1/plate-1"]),
               _hinge("arm-1", "hand-1", [0.2, 0.05, 0.1],
                      ["arm-1/plate-1", "hand-1"])],
        ground=["base-1"], subassemblies={SUB: sub})


def _config(**extra):
    return {"base": "base_1", "mirror_limbs": MIRROR, "variants": VARIANT,
            **extra}


def _mimic_rows(master):
    return [{"parent": "base_1", "child": "arm_1"},
            {"parent": "arm_1", "child": "hand_1",
             "mimic": {"joint": master}}]


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def _setting(kind, joint):
    if kind == "joint_names":
        return {"joint_names": {joint: "renamed"}}
    return {"joints": _mimic_rows(joint)}


@pytest.mark.parametrize("kind", ["joint_names", "mimic"])
def test_a_joint_setting_on_a_copy_reaches_the_variant_check(tmp_path, kind):
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.pipeline import variant_output
    from sw2robot.exporter.variant import VariantError

    graph = _graph()
    cfg = _config(**_setting(kind, COPY))
    normal = _quiet(build_model, graph, config=cfg,
                    meshes_dir=str(tmp_path))
    assert COPY in {j.name for j in normal.joints}
    with pytest.raises(VariantError) as e:
        _quiet(variant_output, graph, cfg, "open", meshes_dir=str(tmp_path))
    assert (f"{COPY!r} names a joint of the normal build that this variant "
            "does not make") in str(e.value)
    out = _quiet(variant_output, graph, cfg, "open",
                 meshes_dir=str(tmp_path), collect=True)
    assert [i["code"] for i in out.plan.issues] == ["unmade_joint_setting"]


@pytest.mark.parametrize("kind", ["joint_names", "mimic"])
def test_a_joint_setting_on_the_original_builds_the_variant(tmp_path, kind):
    from sw2robot.exporter.pipeline import variant_output

    cfg = _config(**_setting(kind, JOINT))
    out = _quiet(variant_output, _graph(), cfg, "open",
                 meshes_dir=str(tmp_path), collect=True)
    assert out.plan.issues == []


@pytest.mark.parametrize("kind", ["joint_names", "mimic"])
@pytest.mark.parametrize("variant", [None, "open"])
def test_a_misspelt_copy_of_a_joint_is_still_refused(tmp_path, kind,
                                                      variant):
    from sw2robot.exporter.jointcfg import ConfigError
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.pipeline import variant_output

    cfg = _config(**_setting(kind, "mirrored_base_1__arm1"))
    with pytest.raises(ConfigError, match="names no joint and no joints"):
        if variant is None:
            _quiet(build_model, _graph(), config=cfg,
                   meshes_dir=str(tmp_path))
        else:
            _quiet(variant_output, _graph(), cfg, variant,
                   meshes_dir=str(tmp_path))


@pytest.mark.parametrize("link", ["mirrored_arm_1", "mirrored_hand_1"])
def test_a_port_on_a_copy_in_a_split_limb_reaches_the_variant_check(
        tmp_path, link):
    from sw2robot.exporter.pipeline import variant_output
    from sw2robot.exporter.variant import VariantError

    cfg = _config(ports=[{"parent": link, "xyz": [0, 0, 0.01]}])
    with pytest.raises(VariantError) as e:
        _quiet(variant_output, _graph(), cfg, "open",
               meshes_dir=str(tmp_path))
    assert f"is on {link!r}, a link of the normal build none of whose " \
        "parts this variant makes" in str(e.value)


@pytest.mark.parametrize("spec, joint", [
    ({"prefix": "m_"}, "base__arm"),
    ({"rename": {"right": "left"}}, "right_hip"),
    ({"rename": {"right": "left"}}, "hip"),       # the __mirrored fallback
])
def test_a_joint_copy_name_leads_back_to_its_source(spec, joint):
    from sw2robot.exporter.limb_mirror import (
        mirror_joint_source_names,
        mirrored_joint_name,
    )

    assert mirror_joint_source_names(
        spec, mirrored_joint_name(spec, joint)) == [joint]


# the package's joints.yaml rows give the joints these URDF names
@pytest.mark.parametrize("first", ["edit", "expand"])
@pytest.mark.parametrize("joint, copy", [("arm_1__base_1", False),
                                         ("mirrored_arm_1__base_1", True)])
def test_subassembly_view_reports_a_joint_rename_on_a_split_copy(
        tmp_path, joint, copy, first):
    pytest.importorskip("skrobot")
    from test_issue_steps_variant_preview import _editor

    from sw2robot.exporter.export import build

    pkg = tmp_path / NAME
    pkg.mkdir()
    _graph().save(str(pkg / "graph.json"))
    _quiet(build, str(pkg))
    (yml,) = pkg.glob("*.joints.yaml")
    cfg = yaml.safe_load(yml.read_text())
    cfg["base"] = "base_1"
    cfg["mirror_limbs"] = MIRROR
    with open(yml, "w", newline="\n") as f:
        f.write(yaml.safe_dump(cfg, sort_keys=False))
    _quiet(build, str(pkg), config_path=str(yml), check_geometry=False)

    with _editor(pkg) as base:
        def rename():
            st, out = _post(base, "/api/rename", {
                "kind": "joint", "old": joint, "new": "n14"})
            assert st == 200, out

        def expand():
            st, out = _post(base, "/api/set_subassembly_mode", {
                "name": "arm-1", "mode": "expand", "variant": "open"})
            assert st == 200, out

        for step in ((rename, expand) if first == "edit"
                     else (expand, rename)):
            step()
        st, view = _get(base, "/api/subassemblies?variant=open")
        assert st == 200, view
        issues = view["validation"]["issues"]
        if copy:
            assert [i["code"] for i in issues] == ["unmade_joint_setting"]
            assert repr(joint) in issues[0]["message"]
        else:
            assert issues == []
        st, out = _post(base, "/api/set_subassembly_mode", {
            "name": "arm-1", "mode": "auto", "variant": "open"})
        assert st == 200, out

