"""A base no joints.yaml row names is held where its mates hold it.

A config may list only the joints that move and leave bolted parts out;
the build hangs those on the configured link their mates bond them to
(model._unlisted_riders).  Written as ``base:`` (by hand, or the editor's
make-root on such a part), the part must carry the robot the same way: the
tree of the normal base turned around at it, so the joints between it and
the old root still move.  It used to fix the old root to it directly.
"""

import contextlib
import io
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "jefy"
OLD_BASE = "body_servo_krs_1__body_krs_1"
NEW_BASE = "leg_left_krs_1__foot_left_krs_1"     # in no row
HIP = ("body_servo_krs_1__KRS3300_4__KRS3300_scale_1__"
       "body_servo_krs_1__KRS3300_4__small_diameter_hornB_1")


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    pkg = tmp_path_factory.mktemp("pkg") / "jefy"
    (pkg / "meshes").mkdir(parents=True)
    shutil.copy(EXAMPLE / "graph.json", pkg / "graph.json")
    for mesh in (EXAMPLE / "meshes").iterdir():
        shutil.copy(mesh, pkg / "meshes" / mesh.name)
    txt = (EXAMPLE / "jefy.joints.yaml").read_text(encoding="utf-8")
    assert f"\nbase: {OLD_BASE}\n" in txt and NEW_BASE not in txt
    return pkg, txt


def _tree(pkg, txt, name):
    from sw2robot.exporter.export import build

    yml = pkg / f"{name}.joints.yaml"
    yml.write_text(txt, encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        urdf = build(str(pkg), config_path=str(yml), check_geometry=False)
    text = Path(urdf).read_text(encoding="utf-8")
    # links by key: the root is written as root_link_name, its key stamped
    key = dict(re.findall(r'<link name="([^"]*)">\s*'
                          r'<!-- sw2robot key="([^"]*)"', text))
    robot = ET.fromstring(text)
    return {key.get(c, c): (key.get(p, p), j.get("name"), j.get("type"))
            for j in robot.findall("joint")
            for c, p in [(j.find("child").get("link"),
                          j.find("parent").get("link"))]}


def _path(tree, link):
    out = []
    while link in tree:
        parent, name, jtype = tree[link]
        out.append((name, jtype))
        link = parent
    return out, link


def test_the_old_root_hangs_from_the_base_through_its_joints(pkg):
    pkg, txt = pkg
    tree = _tree(pkg, txt.replace(f"\nbase: {OLD_BASE}\n",
                                  f"\nbase: {NEW_BASE}\n"), "by_hand")
    path, root = _path(tree, OLD_BASE)
    assert root == NEW_BASE
    # the hip the foot's leg rides is between them, still a revolute
    assert (HIP, "revolute") in path, path


def test_the_joints_on_the_way_keep_their_ids(pkg):
    """The joints between the two bases -- rows turned around and the
    bonds the base hangs on -- join the same parts under the same id."""
    pkg, txt = pkg
    normal = _tree(pkg, txt, "normal")
    turned = _tree(pkg, txt.replace(f"\nbase: {OLD_BASE}\n",
                                    f"\nbase: {NEW_BASE}\n"), "by_hand")
    path, _root = _path(turned, OLD_BASE)
    names = {name for name, _t in path}
    by_pair = {frozenset((c, p)): n for c, (p, n, _t) in normal.items()}
    turned_pairs = {n: frozenset((c, p)) for c, (p, n, _t) in turned.items()}
    assert len(names) >= 4
    for name in names:
        assert by_pair.get(turned_pairs[name]) == name, name
