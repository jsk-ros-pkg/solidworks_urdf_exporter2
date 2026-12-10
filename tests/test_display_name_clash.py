"""A display name joints.yaml asks for twice stops the build, named.

Two links (joints) whose names come out alike are told apart with ``_2``.
For two names the config asks for -- ``link_names:`` / ``joint_names:``
values, the root's name -- that meant the URDF silently did not carry the
asked-for name on one of them.  The editor's rename refuses the same name
("already names another link"); the build now refuses it too, naming the
name and both links.  A name asked for that is another link's own name
takes it, and that link gets the ``_2`` (whatever their order).
"""

import contextlib
import io
import re
import shutil
from pathlib import Path

import pytest
import yaml

from sw2robot.exporter.jointcfg import ConfigError

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "quadruped"


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    pkg = tmp_path_factory.mktemp("pkg") / "quadruped"
    (pkg / "meshes").mkdir(parents=True)
    shutil.copy(EXAMPLE / "graph.json", pkg / "graph.json")
    for mesh in (EXAMPLE / "meshes").iterdir():
        shutil.copy(mesh, pkg / "meshes" / mesh.name)
    cfg = yaml.safe_load((EXAMPLE / "quadruped.joints.yaml").read_text(
        encoding="utf-8"))
    assert cfg["link_names"]["thigh_1"] == "front_left_thigh"
    assert cfg["joint_names"]["body_1__thigh_1"] == "front_left_hip"
    return pkg, cfg


def _build(pkg, cfg):
    from sw2robot.exporter.export import build

    yml = pkg / "t.joints.yaml"
    yml.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        return Path(build(str(pkg), config_path=str(yml),
                          check_geometry=False)).read_text(encoding="utf-8")


@pytest.mark.parametrize("change, message", [
    (lambda c: c["link_names"].update(thigh_2="front_left_thigh"),
     r"link name 'front_left_thigh' is asked for link 'thigh_1' and link "
     r"'thigh_2'"),
    (lambda c: c.update(root_link_name="front_left_thigh"),
     r"link name 'front_left_thigh' is asked for link 'body_1' and link "
     r"'thigh_1'"),
    (lambda c: c["link_names"].update(thigh_1="base_link"),
     r"link name 'base_link' is asked for link 'body_1' and link 'thigh_1'"),
    (lambda c: c["joint_names"].update(body_1__thigh_2="front_left_hip"),
     r"joint name 'front_left_hip' is asked for joint 'body_1__thigh_1' and "
     r"joint 'body_1__thigh_2'"),
], ids=["two links", "root and a link", "the root's default name",
         "two joints"])
def test_a_name_asked_for_twice_stops_the_build(pkg, change, message):
    pkg, cfg = pkg
    cfg = yaml.safe_load(yaml.safe_dump(cfg))
    change(cfg)
    with pytest.raises(ConfigError, match=message):
        _build(pkg, cfg)


def test_swapped_names_build(pkg):
    pkg, cfg = pkg
    cfg = yaml.safe_load(yaml.safe_dump(cfg))
    cfg["link_names"]["thigh_1"], cfg["link_names"]["thigh_2"] = (
        cfg["link_names"]["thigh_2"], cfg["link_names"]["thigh_1"])
    text = _build(pkg, cfg)
    assert re.search(r'<link name="front_right_thigh">\s*'
                     r'<!-- sw2robot key="thigh_1"', text)
    assert "_thigh_2" not in text


def test_an_asked_name_wins_over_a_parts_own_name(pkg):
    """``body_1`` is the root (``base_link``), so its own name is free: a
    link renamed to it takes it.  The rename of a part to the name another
    part already has by default keeps the rename, as #467 relies on."""
    pkg, cfg = pkg
    cfg = yaml.safe_load(yaml.safe_dump(cfg))
    del cfg["link_names"]["shin_1"]            # shin_1 keeps its own name
    cfg["link_names"]["thigh_4"] = "shin_1"    # ... which a rename asks for
    text = _build(pkg, cfg)
    assert re.search(r'<link name="shin_1">\s*<!-- sw2robot key="thigh_4"',
                     text)
    assert re.search(r'<link name="shin_1_2">\s*<!-- sw2robot key="shin_1"',
                     text)


def test_a_name_asked_for_twice_is_named_before_what_it_leads_to(pkg):
    """The clash leaves the mirror_limbs root (the renamed link's name)
    naming nothing, so the limb is not made and an entry on its copy names
    nothing too: the build stops on the clash, not on that entry."""
    pkg, cfg = pkg
    cfg = yaml.safe_load(yaml.safe_dump(cfg))
    cfg["mirror_limbs"] = [{"root": "front_left_thigh", "plane": "xz",
                            "prefix": "m_"}]
    cfg["densities"] = {"m_thigh_1": 1000.0}
    _build(pkg, cfg)                           # builds before the clash
    cfg["link_names"]["thigh_2"] = "front_left_thigh_x"
    cfg["link_names"]["thigh_1"] = "front_left_thigh_x"
    with pytest.raises(ConfigError, match=r"link name 'front_left_thigh_x' "
                                          r"is asked for link 'thigh_1' and "
                                          r"link 'thigh_2'"):
        _build(pkg, cfg)


def test_the_link_index_names_links_as_the_urdf_does(pkg):
    """A rename that takes another part's own name pushes that part to
    ``_2`` in the URDF.  The index the per-link settings and the sensors
    resolve names through gives the same names, so ``shin_1_2`` is the
    part ``shin_1`` there too, not the renamed one."""
    from sw2robot.exporter.linkref import model_index
    from sw2robot.exporter.model import build_model
    from sw2robot.exporter.state import GraphState

    pkg, cfg = pkg
    cfg = yaml.safe_load(yaml.safe_dump(cfg))
    del cfg["link_names"]["shin_1"]
    cfg["link_names"]["thigh_4"] = "shin_1"
    text = _build(pkg, cfg)
    urdf = dict((key, name) for name, key in re.findall(
        r'<link name="([^"]+)">\s*<!-- sw2robot key="([^"]+)"', text))
    assert urdf["thigh_4"] == "shin_1" and urdf["shin_1"] == "shin_1_2"
    with contextlib.redirect_stdout(io.StringIO()):
        model = build_model(GraphState.load(str(pkg / "graph.json")),
                            config=cfg)
    index = model_index(model, cfg["link_names"])
    assert index.match("shin_1_2").key == "shin_1"
    assert {k: e.output for k, e in index.entries.items()
            if k in urdf} == {k: urdf[k] for k in index.entries if k in urdf}
