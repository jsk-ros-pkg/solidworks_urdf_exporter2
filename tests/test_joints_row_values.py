"""A joints.yaml row's type and limits are checked before the build uses them.

A ``type:`` outside fixed / revolute / continuous / prismatic went into the
URDF as written (urdfdom refuses the file), and ``lower:`` above ``upper:``
gave a joint with no travel, both without a word.  The build now stops with
:class:`~sw2robot.exporter.jointcfg.ConfigError` naming the row, as a
variant's ``joint:`` does (:mod:`sw2robot.exporter.variant`).
"""

import contextlib
import io
import shutil
from pathlib import Path

import pytest

from sw2robot.exporter.jointcfg import ConfigError, check_row_values

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "quadruped"
KNEE = ("    child:  shin_1\n    type:   revolute\n"
        "    lower: -2.5\n    upper: 2.5\n")


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    pkg = tmp_path_factory.mktemp("pkg") / "quadruped"
    (pkg / "meshes").mkdir(parents=True)
    shutil.copy(EXAMPLE / "graph.json", pkg / "graph.json")
    for mesh in (EXAMPLE / "meshes").iterdir():
        shutil.copy(mesh, pkg / "meshes" / mesh.name)
    txt = (EXAMPLE / "quadruped.joints.yaml").read_text(encoding="utf-8")
    assert txt.count(KNEE) == 1
    return pkg, txt


def _build(pkg, txt):
    from sw2robot.exporter.export import build

    yml = pkg / "edited.joints.yaml"
    yml.write_text(txt, encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        return build(str(pkg), config_path=str(yml), check_geometry=False)


@pytest.mark.parametrize("row, message", [
    ("    child:  shin_1\n    type:   hinge\n"
     "    lower: -2.5\n    upper: 2.5\n", "'hinge'"),
    ("    child:  shin_1\n    type:   revolute\n"
     "    lower: 2.5\n    upper: -2.5\n", "lower 2.5 is above upper -2.5"),
    ("    child:  shin_1\n    type:   revolute\n"
     "    lower: low\n    upper: 2.5\n", "lower must be a number"),
], ids=["unknown type", "lower above upper", "lower not a number"])
def test_a_bad_row_value_stops_the_build(pkg, row, message):
    pkg, txt = pkg
    with pytest.raises(ConfigError, match="thigh_1 -> shin_1") as e:
        _build(pkg, txt.replace(KNEE, row))
    assert message in str(e.value)


def test_good_rows_build(pkg):
    pkg, txt = pkg
    assert Path(_build(pkg, txt)).is_file()


def test_check_row_values_takes_what_the_build_takes():
    check_row_values([
        {"parent": "a", "child": "b"},
        {"parent": "a", "child": "c", "type": "continuous"},
        {"between": ["a", "d"], "type": "prismatic", "lower": 0, "upper": 0},
        {"parent": "a", "child": "e", "type": "revolute", "lower": -1},
        "not a row",
    ])
