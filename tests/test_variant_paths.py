"""``build --variant`` and the editor's variant preview are one path.

The editor's preview (and its variant export, which packages the preview's
URDF) made the variant on its own and passed on the raw ``joint_names:``
where the build passes the ones the model resolved by joint id: a rename
keyed by a row's pair written the other way round was applied by the build
and lost in the preview.  Both now run :func:`sw2robot.exporter.pipeline.
variant_output`; the preview's URDF must be the file the build writes.
"""
import os
import shutil

import pytest
import yaml

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "examples")


def _package(tmp_path, name, **changes):
    src = os.path.join(EXAMPLES, name)
    if not os.path.isfile(os.path.join(src, "graph.json")):
        pytest.skip(f"missing {name} example")
    pkg = tmp_path / name
    shutil.copytree(src, pkg, ignore=shutil.ignore_patterns("cad"))
    yml = pkg / f"{name}.joints.yaml"
    cfg = yaml.safe_load(yml.read_text(encoding="utf-8"))
    cfg.update(changes)
    yml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return pkg, yml


def _both(pkg, yml, variant):
    """``(build --variant's URDF text, the editor preview's)``."""
    from sw2robot.editor import webserver
    from sw2robot.exporter.export import build
    from sw2robot.exporter.state import GraphState

    pytest.importorskip("skrobot")
    graph = GraphState.load(str(pkg / "graph.json"))
    build(str(pkg), config_path=str(yml), check_geometry=False)
    with open(build(str(pkg), config_path=str(yml), variant=variant,
                    check_geometry=False), encoding="utf-8") as f:
        cli = f.read()
    preview = webserver._variant_preview(
        graph, yml.read_text(encoding="utf-8"), variant, pkg_dir=str(pkg),
        urdf_rel=f"urdf/{graph.robot_name}.urdf")
    return cli, preview


def test_a_rename_keyed_by_the_reversed_pair_reaches_the_preview(tmp_path):
    pkg, yml = _package(tmp_path, "hook_robot", variants={"v": {}},
                        joint_names={"arm_1__body_1": "shoulder"})
    cli, preview = _both(pkg, yml, "v")
    assert '<joint name="shoulder"' in cli
    assert preview["urdf"] == cli


def test_the_preview_of_an_example_variant_is_the_built_variant(tmp_path):
    pkg, yml = _package(tmp_path, "jefy")
    cli, preview = _both(pkg, yml, "modules")
    assert preview["urdf"] == cli
