"""A build rooted elsewhere than the joint config's ``base:`` reflects a
mirrored limb through the config's plane all the same.

``mirror_limbs:`` names a plane of the root frame the joint config's
``base:`` gives the normal build.  Two builds root at another part without
any edit to the file: ``--base`` naming another part, and a build variant's
source model, which expands a sub-assembly the normal build keeps whole and
roots at the part it is fixed by.  Reflecting through the same-named plane
of that other root frame would put the copy somewhere else against the
limb it mirrors.
"""

import contextlib
import io
import shutil

import numpy as np
import pytest
import yaml
from test_config_invariants import ROOT
from test_root_pose_keeps_mirrored_limb import _turned
from test_variant_base_subassembly import _graph as _chassis_graph

from sw2robot.exporter.limb_mirror import PLANES
from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import GraphState
from sw2robot.exporter.variant import build_variant, expanded_model, link_frames

EXAMPLE = ROOT / "examples" / "hook_robot"


def _reflection(model, plane):
    """The reflection carrying each mirrored link of ``model`` onto its
    source, in CAD world (see ``_copy_reflection``)."""
    S = np.diag([*PLANES[plane], 1.0])
    frames = link_frames(model)
    found = [frames[c.link_name] @ S @ np.linalg.inv(frames[c.mirrored_from])
             for c in model.components if getattr(c, "mirrored_from", None)]
    assert found
    return found[0]


def test_another_base_reflects_through_the_config_plane(tmp_path):
    shutil.copytree(EXAMPLE / "meshes", tmp_path / "meshes")
    graph = GraphState.load(str(EXAMPLE / "graph.json"))
    cfg = yaml.safe_load((EXAMPLE / "hook_robot.joints.yaml").read_text())
    cfg["mirror_limbs"] = [{"root": "arm_1", "plane": "xz",
                            "prefix": "mirrored_"}]
    models = {}
    for hint in (None, "arm_2"):
        with contextlib.redirect_stdout(io.StringIO()):
            models[hint] = build_model(graph, config=cfg, base_hint=hint,
                                       meshes_dir=str(tmp_path / "meshes"))
    assert models["arm_2"].base_link == "arm_2"
    np.testing.assert_allclose(_reflection(models["arm_2"], "xz"),
                               _reflection(models[None], "xz"), atol=1e-9)


def test_a_variant_reflects_through_the_normal_build_plane():
    """The chassis sub-assembly is kept whole by the normal build; the part
    it is fixed by sits turned a quarter in it."""
    graph = _chassis_graph()
    sub = next(iter(graph.subassemblies.values()))
    plate = next(c for c in sub.components if c.name == "plate-1")
    plate.world = [float(v) for v in _turned(np.pi / 2).flatten()]
    cfg = {"base": "chassis_1", "variants": {"modules": {}},
           "mirror_limbs": [{"root": "arm_1", "plane": "xz",
                             "prefix": "mirrored_"}]}
    with contextlib.redirect_stdout(io.StringIO()):
        normal = build_model(graph, config=cfg)
        expanded = expanded_model(graph, cfg)
        _variant, plan = build_variant(graph, cfg, "modules", model=expanded)
    assert plan.ok
    assert expanded.base_link == "chassis_1__plate_1"
    np.testing.assert_allclose(_reflection(expanded, "xz"),
                               _reflection(normal, "xz"), atol=1e-9)


def _turned_chassis(yaw, xyz=(0.0, 0.0, 0.0)):
    """The chassis graph with the part the sub-assembly is fixed by turned
    ``yaw`` about Z and moved ``xyz`` inside it (off the sub-assembly's
    origin)."""
    graph = _chassis_graph()
    sub = next(iter(graph.subassemblies.values()))
    plate = next(c for c in sub.components if c.name == "plate-1")
    w = _turned(yaw)
    w[:3, 3] = xyz
    plate.world = [float(v) for v in w.flatten()]
    return graph


def _arm_joint(model):
    return next(j for j in model.joints if j.child.endswith("arm_1"))


@pytest.mark.parametrize("yaw, xyz", [(np.pi / 2, (0, 0, 0)),
                                      (0.0, (0.02, -0.01, 0.005)),
                                      (0.3, (0.02, -0.01, 0.0))])
def test_a_variant_roots_in_the_normal_build_frame(yaw, xyz):
    """The part a base sub-assembly is fixed by need not sit at the
    sub-assembly's origin; the variant roots in the sub-assembly's frame
    all the same, so its joint origins are the normal build's."""
    graph = _turned_chassis(yaw, xyz)
    cfg = {"base": "chassis_1", "variants": {"modules": {}}}
    with contextlib.redirect_stdout(io.StringIO()):
        normal = build_model(graph, config=cfg)
        expanded = expanded_model(graph, cfg)
        variant, plan = build_variant(graph, cfg, "modules", model=expanded)
    assert plan.ok
    for model in (expanded, variant):
        np.testing.assert_allclose(_arm_joint(model).xyz,
                                   _arm_joint(normal).xyz, atol=1e-9)
        np.testing.assert_allclose(_arm_joint(model).rpy,
                                   _arm_joint(normal).rpy, atol=1e-9)
        np.testing.assert_allclose(link_frames(model)[model.base_link],
                                   link_frames(normal)[normal.base_link],
                                   atol=1e-9)


def test_variant_settings_turning_the_root_keep_the_plane():
    """``settings: {root_rpy: ...}`` turns the variant's root frame; the
    copy still mirrors through the plane of the normal build's."""
    from sw2robot.exporter.pipeline import variant_output
    from sw2robot.exporter.variant import variant_inputs

    graph = _chassis_graph()
    mirror = [{"root": "arm_1", "plane": "xz", "prefix": "mirrored_"}]
    shared = {"base": "chassis_1", "mirror_limbs": mirror,
              "variants": {"v": {"settings": {
                  "root_rpy": [0.0, 0.0, np.pi / 2]}}}}
    with contextlib.redirect_stdout(io.StringIO()):
        normal = build_model(graph, config=shared)
        source, merged, _meshes = variant_inputs(graph, shared, "v")
        out = variant_output(source, merged, "v", plane_config=shared)
    assert out.plan.ok
    assert merged["root_rpy"] == [0.0, 0.0, np.pi / 2]
    np.testing.assert_allclose(_reflection(out.expanded, "xz"),
                               _reflection(normal, "xz"), atol=1e-9)
    copy = link_frames(out.model)["mirrored_arm_1"]
    np.testing.assert_allclose(
        copy[:3, 3], link_frames(normal)["mirrored_arm_1"][:3, 3], atol=1e-9)


def test_another_base_with_the_config_base_excluded_is_refused(tmp_path):
    """With ``--base`` naming another part and the config's ``base:``
    excluded, the planes have no frame: the build says so instead of
    reflecting through the ``--base`` part's."""
    from sw2robot.exporter.jointcfg import ConfigError

    shutil.copytree(EXAMPLE / "meshes", tmp_path / "meshes")
    graph = GraphState.load(str(EXAMPLE / "graph.json"))
    cfg = yaml.safe_load((EXAMPLE / "hook_robot.joints.yaml").read_text())
    cfg["mirror_limbs"] = [{"root": "arm_1", "plane": "xz",
                            "prefix": "mirrored_"}]
    cfg["exclude"] = ["hook-1"]
    with contextlib.redirect_stdout(io.StringIO()), \
            pytest.raises(ConfigError, match=r"mirror_limbs: .*base 'body_1'"):
        build_model(graph, config=cfg, base_hint="arm_2", exclude=["body-1"],
                    meshes_dir=str(tmp_path / "meshes"))


def test_a_build_expanding_its_own_base_keeps_the_part_frame():
    """Only a variant's source model has a normal build to agree with; a
    build whose own ``expand:`` opens the base sub-assembly still roots in
    the frame of the part it is fixed by."""
    graph = _turned_chassis(np.pi / 2, (0.02, -0.01, 0.0))
    with contextlib.redirect_stdout(io.StringIO()):
        model = build_model(graph, config={"base": "chassis_1",
                                           "expand": ["chassis"]})
    assert model.base_link == "chassis_1__plate_1"
    plate = next(c for c in model.components
                 if c.link_name == model.base_link)
    np.testing.assert_allclose(link_frames(model)[model.base_link],
                               plate.world, atol=1e-9)
