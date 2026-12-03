"""Parts folded into one link (a build variant, ``merge_fixed``, the MuJoCo
package) keep their own PBR finish and ``colors:`` entry (issue #334)."""
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "jefy"
# one of the eight polished-aluminium servo cases, and the mesh they share
CASE = "body_servo_krs_1__KRS3300_1__KRS3300_scale_1"
CASE_MESH = "KRS3300_scale"
CASE_FINISH = "aluminum_polished"
RED = "#ff0000"
RED_RGBA = (1.0, 0.0, 0.0, 1.0)
STAMP = "sw2robot part="


def _jefy(root):
    """A copy of examples/jefy with a ``colors:`` entry for one case."""
    pkg = root / "jefy"
    shutil.copytree(EXAMPLE, pkg, ignore=shutil.ignore_patterns("cad"))
    config = pkg / "jefy.joints.yaml"
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["colors"] = {CASE: RED}
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return pkg, str(config)


def _case_materials(isaac_dir):
    """``[(preset names, colours)]`` of every servo-case glb in a package."""
    from sw2robot.exporter.pbr import glb_materials

    out = []
    for path in sorted((isaac_dir / "meshes").glob(f"*{CASE_MESH}*.glb")):
        materials = glb_materials(path.read_bytes())
        out.append(({m[0] for m in materials},
                    {tuple(m[1]) for m in materials}))
    return out


def _assert_cases_keep_their_finish(isaac_dir):
    cases = _case_materials(isaac_dir)
    assert cases, f"no servo-case glb in {isaac_dir}"
    assert all(names == {CASE_FINISH} for names, _colours in cases), cases
    red = [colours for _names, colours in cases if RED_RGBA in colours]
    assert red == [{RED_RGBA}], cases


@pytest.fixture(scope="module")
def isaac_packages(tmp_path_factory):
    pytest.importorskip("skrobot")
    from sw2robot.exporter.export import build

    out = {}
    for label, kwargs in (("normal", {}), ("modules", {"variant": "modules"}),
                          ("merged", {"merge_fixed": True})):
        root = tmp_path_factory.mktemp(f"jefy_{label}")
        pkg, config = _jefy(root)
        build(str(pkg), config_path=config, check_geometry=False, isaac=True,
              **kwargs)
        name = "jefy_modules" if label == "modules" else "jefy"
        out[label] = (pkg, root / f"{name}_isaac")
    return out


def test_normal_package_keeps_case_finish_and_colour(isaac_packages):
    pkg, isaac_dir = isaac_packages["normal"]
    _assert_cases_keep_their_finish(isaac_dir)
    # nothing is folded, so the URDFs carry no part stamps
    assert STAMP not in (pkg / "urdf" / "jefy.urdf").read_text()
    for urdf in (isaac_dir / "urdf").glob("*.urdf"):
        assert STAMP not in urdf.read_text()


def test_variant_folded_cases_keep_finish_and_colour(isaac_packages):
    pkg, isaac_dir = isaac_packages["modules"]
    _assert_cases_keep_their_finish(isaac_dir)
    # the case is folded into the body module, its blocks name it
    robot = ET.parse(pkg / "urdf" / "jefy_modules.urdf").getroot()
    assert CASE not in {link.get("name") for link in robot.findall("link")}
    assert f'part="{CASE}"' in (pkg / "urdf" / "jefy_modules.urdf").read_text()


def test_merge_fixed_cases_keep_finish_and_colour(isaac_packages):
    _pkg, isaac_dir = isaac_packages["merged"]
    _assert_cases_keep_their_finish(isaac_dir)


def test_mujoco_package_honours_folded_part_colour(tmp_path):
    pytest.importorskip("skrobot")
    from sw2robot.exporter.export import build

    pkg, config = _jefy(tmp_path)
    build(str(pkg), config_path=config, check_geometry=False, mujoco=True)
    mjcf = ET.parse(tmp_path / "jefy_mjcf" / "mjcf" / "jefy.xml").getroot()
    red = " ".join(f"{c:g}" for c in RED_RGBA)
    cases = [g for g in mjcf.iter("geom")
             if CASE_MESH in (g.get("mesh") or "")]
    assert cases
    # the MuJoCo package always merges fixed links, so this is a folded part
    assert len([g for g in cases if g.get("rgba") == red]) == 1
