"""A base that is the child of a joints.yaml row keeps that row's joint.

The rows define the tree from the root they were written for.  With another
base (``base:`` edited by hand, ``build --base``) the rows from the base up
are read the other way round -- the URDF the editor's make-root gives
(``/api/set_base`` rewrites those rows) -- instead of the row into the base
being dropped, which fixed the part above the base to it and lost the joint.
"""

import contextlib
import io
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "quadruped"
NEW_BASE = "shin_1"     # below two rows: body_1 -> thigh_1 -> shin_1
# the hip with a one-sided range and a follower, the knee with an
# asymmetric range and a mimic of its own: every value the turn converts
HIP = ("    child:  thigh_1\n    type:   revolute\n"
       "    lower: -1.57\n    upper: 1.57\n")
HIP_NOW = "    child:  thigh_1\n    type:   revolute\n    lower: -0.4\n"
KNEE = ("    child:  shin_1\n    type:   revolute\n"
        "    lower: -2.5\n    upper: 2.5\n")
KNEE_NOW = ("    child:  shin_1\n    type:   revolute\n"
            "    lower: -0.29671\n    upper: 2.00713\n"
            "    mimic:\n      joint: body_1__thigh_2\n"
            "      multiplier: 0.5\n      offset: 0.1\n")
REAR_HIP = ("    child:  thigh_3\n    type:   revolute\n"
            "    lower: -1.57\n    upper: 1.57\n")
FOLLOWER = ("    mimic:\n      joint: body_1__thigh_1\n"
            "      multiplier: -0.5\n      offset: 0.2\n")


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    pkg = tmp_path_factory.mktemp("pkg") / "quadruped"
    (pkg / "meshes").mkdir(parents=True)
    shutil.copy(EXAMPLE / "graph.json", pkg / "graph.json")
    for mesh in (EXAMPLE / "meshes").iterdir():
        shutil.copy(mesh, pkg / "meshes" / mesh.name)
    txt = (EXAMPLE / "quadruped.joints.yaml").read_text(encoding="utf-8")
    for old, new in ((HIP, HIP_NOW), (KNEE, KNEE_NOW),
                     (REAR_HIP, REAR_HIP + FOLLOWER)):
        assert txt.count(old) == 1
        txt = txt.replace(old, new)
    assert "\nbase: body_1\n" in txt
    return pkg, txt


def _build(pkg, txt, name):
    from sw2robot.exporter.export import build

    yml = pkg / f"{name}.joints.yaml"
    yml.write_text(txt, encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        urdf = build(str(pkg), config_path=str(yml), check_geometry=False)
    # the comments name the config the URDF was built from
    return re.sub(r"<!--.*?-->", "", Path(urdf).read_text(), flags=re.S)


def _made_root(pkg, txt):
    """``txt`` after the editor's make-root of NEW_BASE (/api/set_base)."""
    from sw2robot.editor.webserver import _parse_doc, _reroot_rows

    doc = _parse_doc(txt)
    up = {str(r.child): str(r.parent) for r in doc.rows()
          if r.parent is not None and r.child is not None}
    path, cur = [], NEW_BASE
    while cur in up:
        path.append((up[cur], cur))
        cur = up[cur]
    flips, _converted = _reroot_rows(str(pkg / "graph.json"), doc, path)
    assert flips == 2
    doc.set_section("base", NEW_BASE, at="start", uncomment=True)
    return doc.text


def test_the_rows_into_the_base_keep_their_joints(pkg):
    pkg, txt = pkg
    robot = ET.fromstring(_build(pkg, txt.replace(
        "\nbase: body_1\n", f"\nbase: {NEW_BASE}\n"), "by_hand"))
    joints = {j.get("name"): j for j in robot.findall("joint")}
    for name in ("front_left_hip", "front_left_knee"):    # joint_names:
        assert joints[name].get("type") == "revolute", name


def test_another_base_builds_what_make_root_writes(pkg):
    pkg, txt = pkg
    by_hand = _build(pkg, txt.replace("\nbase: body_1\n",
                                      f"\nbase: {NEW_BASE}\n"), "by_hand")
    made_root = _build(pkg, _made_root(pkg, txt), "made_root")
    assert by_hand.replace("by_hand", "X") == made_root.replace("made_root",
                                                                "X")
