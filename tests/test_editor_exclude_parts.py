"""Deleting a part in the editor (``/api/set_exclude``) and restoring it.

The edit entry (``commit.edit_package``) owns, for each ``exclude:`` entry,
every link that holds a part the entry takes away, as the build reads the
entry over its link table: a sub-assembly the build expands is held by
several links, none of which holds it alone.  A link that hung from a
removed one may hang from another kept link afterwards, under another joint
name: that joint is the link's, found by its child.  A restore is kept once
the build takes out no part of the entry any more.
"""
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import test_editor_name_invariants_generated as rigmod
import yaml
from test_config_invariants import _post, _serve

from sw2robot.exporter.state import GraphState

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = [ROOT / "examples" / n
            for n in ("quadruped", "hook_robot", "fingertip", "jefy")] + [
    ROOT / "tests" / "fixtures" / "issue541_cart"]
BASE_REFUSED = "names a part this build excludes"


def _links(pkg):
    root = ET.parse(next((pkg / "urdf").glob("*.urdf"))).getroot()
    return {lk.get("name") for lk in root.findall("link")}


def _joints(pkg):
    root = ET.parse(next((pkg / "urdf").glob("*.urdf"))).getroot()
    return {j.find("child").get("link"): (j.get("name"),
                                          j.find("parent").get("link"))
            for j in root.findall("joint")}


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    return rigmod._package(tmp_path_factory.mktemp("rig"), {}, pinned=True)


@pytest.fixture
def served(rig, tmp_path):
    pkg = tmp_path / rig.name
    shutil.copytree(rig, pkg)
    with _serve(pkg) as base:
        yield pkg, base


@pytest.mark.parametrize("restore", [{"name": "grip-1", "on": False},
                                     {"clear": True}])
def test_a_sub_assembly_of_several_links_is_deleted_and_restored(
        served, restore):
    pkg, base = served
    grip = {n for n in _links(pkg) if n.startswith("grip_1__")}
    assert len(grip) == 2          # palm and finger, none holds `grip` alone
    code, reply = _post(base, "/api/set_exclude", {"name": "grip-1"})
    assert code == 200, reply
    assert not grip & _links(pkg)
    code, reply = _post(base, "/api/set_exclude", restore)
    assert code == 200, reply
    assert grip <= _links(pkg)


def test_a_part_mated_to_two_others_hangs_on_the_kept_one(served):
    pkg, base = served
    # the pin hangs from the plate; without it, from another kept link, on
    # a joint of another name
    joint, parent = _joints(pkg)["pin_1"]
    assert parent == "plate_1"
    code, reply = _post(base, "/api/set_exclude", {"name": "plate-1"})
    assert code == 200, reply
    assert "plate_1" not in _links(pkg)
    assert _joints(pkg)["pin_1"][0] != joint
    code, reply = _post(base, "/api/set_exclude",
                        {"name": "plate-1", "on": False})
    assert code == 200, reply
    assert _joints(pkg)["pin_1"][1] == "plate_1"


def test_a_restore_keeps_what_another_entry_still_excludes(served):
    pkg, base = served
    for name in ("grip-1/finger-1", "grip-1"):
        code, reply = _post(base, "/api/set_exclude", {"name": name})
        assert code == 200, reply
    code, reply = _post(base, "/api/set_exclude",
                        {"name": "grip-1", "on": False})
    assert code == 200, reply
    assert "grip_1__palm_1" in _links(pkg)
    assert "grip_1__finger_1" not in _links(pkg)


def test_a_hidden_part_is_deleted_and_restored(tmp_path):
    import json

    from sw2robot.exporter.export import build

    pkg = tmp_path / rigmod.ROBOT
    shutil.copytree(rigmod._package(tmp_path / "src", {}), pkg)
    graph = json.loads((pkg / "graph.json").read_text(encoding="utf-8"))
    graph["hidden"] = ["plate-1"]          # the build makes no link of it
    (pkg / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    build(str(pkg), config_path=str(pkg / f"{rigmod.ROBOT}.joints.yaml"),
          check_geometry=False)
    with _serve(pkg) as base:
        for body in ({"name": "plate-1"}, {"name": "plate-1", "on": False}):
            code, reply = _post(base, "/api/set_exclude", body)
            assert code == 200, (body, reply)


# ----------------------------------------------------------------- examples
def _example(src, dst):
    from sw2robot.exporter.export import build

    pkg = dst / src.name
    shutil.copytree(src, pkg, ignore=shutil.ignore_patterns("cad", "rl"))
    yml = next(pkg.glob("*.joints.yaml"))
    build(str(pkg), config_path=str(yml), check_geometry=False)
    return pkg


def _components(pkg):
    """The example's top-level components, parts and sub-assemblies."""
    return [str(c.name)
            for c in GraphState.load(str(pkg / "graph.json")).components]


def _delete_and_restore(src, tmp_path):
    pkg = _example(src, tmp_path)
    yml = next(pkg.glob("*.joints.yaml"))
    base_link = str(yaml.safe_load(yml.read_text(encoding="utf-8"))
                    .get("base") or "")
    names = _components(pkg)
    links = _links(pkg)
    comps = {str(c.name): c.link_name for c in
             GraphState.load(str(pkg / "graph.json")).components}
    failures = []
    with _serve(pkg) as base:
        for i, name in enumerate(names):
            code, reply = _post(base, "/api/set_exclude", {"name": name})
            if base_link and (base_link == comps[name]
                              or base_link.startswith(comps[name] + "__")):
                if code != 409 or BASE_REFUSED not in reply.get("error", ""):
                    failures.append((name, "base", code, reply))
                continue
            if code != 200:
                failures.append((name, "delete", code, reply))
                continue
            back = {"clear": True} if i % 2 else {"name": name, "on": False}
            code, reply = _post(base, "/api/set_exclude", back)
            if code != 200 or _links(pkg) != links:
                failures.append((name, "restore", code, reply))
    return failures


@pytest.mark.parametrize("src", EXAMPLES, ids=lambda p: p.name)
def test_every_component_of_an_example_is_deleted_and_restored(
        src, tmp_path):
    # the base part, or a sub-assembly holding it, is refused
    assert _delete_and_restore(src, tmp_path) == []
