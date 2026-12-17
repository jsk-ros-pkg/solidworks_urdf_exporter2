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
