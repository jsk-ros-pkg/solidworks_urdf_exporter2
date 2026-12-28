"""What holds for a link ``mirror_limbs:`` generates, before and after it
exists: its rows are known by name on the first pass of the per-link
settings, and its ``collision:`` is its source's, reflected, unless it has
its own -- one answer (``link_settings``) for the build and the editor.
"""
import contextlib
import io

import numpy as np
import pytest
import yaml

from sw2robot.exporter import link_settings as ls
from sw2robot.exporter.collision import parse_link_collision
from sw2robot.exporter.jointcfg import ConfigError

MIRROR = [{"root": "arm", "plane": "xz", "prefix": "m_"}]
BOX = {"combine": "replace", "primitives": [
    {"name": "b0", "type": "box", "size": [0.01, 0.02, 0.03],
     "xyz": [0.0, 0.015, 0.0]}]}


def _eye():
    return list(np.eye(4).flatten())


def _package(tmp_path, **extra):
    """A package of base -> arm -> plate (plate fixed to arm), arm
    mirrored, built with ``extra`` in its config; its build output."""
    from sw2robot.exporter.export import build
    from sw2robot.exporter.state import ComponentState, GraphState

    pkg = tmp_path / "pkg"
    pkg.mkdir()

    def state(name, mass):
        return ComponentState(name=name, link_name=name, world=_eye(),
                              material="ABS", density=1040.0, sw_mass=mass,
                              sw_com=[0.01, 0.02, 0.0],
                              sw_inertia=[1, 0, 0, 1, 0, 1])

    GraphState(robot_name="demo", source_assembly="x.SLDASM",
               components=[state("base", 5.0), state("arm", 1.0),
                           state("plate", 0.5)]).save(str(pkg / "graph.json"))
    cfg = {"base": "base",
           "joints": [{"parent": "base", "child": "arm", "type": "revolute",
                       "axis_dir": [0, 0, 1]},
                      {"parent": "arm", "child": "plate", "type": "fixed"}],
           "mirror_limbs": MIRROR, **extra}
    (pkg / "demo.joints.yaml").write_text(yaml.safe_dump(cfg),
                                          encoding="utf-8")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        build(str(pkg), config_path=str(pkg / "demo.joints.yaml"))
    return pkg, out.getvalue()


def _urdf(pkg):
    return (pkg / "urdf" / "demo.urdf").read_text(encoding="utf-8")


def _link_block(urdf, name):
    start = urdf.index(f'<link name="{name}">')
    return urdf[start:urdf.index("</link>", start)]


@pytest.mark.parametrize("section,row", [
    ("masses", {"m_arm": 0.2}), ("densities", {"m_arm": 2000}),
    ("frame_only", ["m_plate"]), ("mass_only", ["m_plate"])])
def test_a_row_on_a_copy_is_not_called_absent(tmp_path, section, row):
    _pkg, out = _package(tmp_path, **{section: row})
    assert "names no link" not in out


def test_a_row_on_a_copy_is_applied(tmp_path):
    pkg, _out = _package(tmp_path, masses={"m_arm": 0.2})
    assert 'mass value="0.2"' in _link_block(_urdf(pkg), "m_arm")


def test_a_misspelt_copy_still_stops_the_build(tmp_path):
    with pytest.raises(ConfigError, match="'m_arm_9' names no link"):
        _package(tmp_path, masses={"m_arm_9": 0.2})


@pytest.mark.parametrize("section", ["frame_only", "mass_only"])
def test_a_shapeless_copy_drops_the_source_collision(tmp_path, section):
    pkg, _out = _package(tmp_path, collision={"plate": BOX},
                         **{section: ["m_plate"]})
    urdf = _urdf(pkg)
    assert "<collision" not in _link_block(urdf, "m_plate")
    assert "<collision" in _link_block(urdf, "plate")


def test_a_shapeless_copy_with_its_own_collision_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="'m_plate' is frame_only"):
        _package(tmp_path, collision={"plate": BOX, "m_plate": BOX},
                 frame_only=["m_plate"])


def test_the_source_collision_reaches_a_copy_reflected():
    rows = {"collision": {"arm": parse_link_collision(BOX, "arm")}}
    held = ls.effective_link_settings(rows, "m_arm", "arm", (), (1, -1, 1))
    spec, origin = held["collision"]
    assert origin == ls.SOURCE
    assert spec.primitives[0].xyz[1] == pytest.approx(-0.015)
    # the copy's own entry wins
    rows["collision"]["m_arm"] = parse_link_collision(BOX, "m_arm")
    held = ls.effective_link_settings(rows, "m_arm", "arm", (), (1, -1, 1))
    assert held["collision"][1] == ls.OWN


def test_the_panel_shows_what_holds_for_a_copy(tmp_path):
    from sw2robot.editor.server.variants import _collision_payload

    pkg, _out = _package(tmp_path, collision={"arm": BOX})
    txt = (pkg / "demo.joints.yaml").read_text(encoding="utf-8")
    links = _collision_payload(txt, str(pkg), "urdf/demo.urdf")["links"]
    assert links["arm"]["from"] == ls.OWN
    copy = links["m_arm"]
    assert copy["from"] == ls.SOURCE and copy["source"] == "arm"
    assert copy["entry"]["primitives"][0]["xyz"][1] == pytest.approx(-0.015)
    # what the panel shows is what the URDF holds for the copy
    assert "<collision" in _link_block(_urdf(pkg), "m_arm")
