"""A colour value is read by one reader (``exporter.colorspec``).

``colors:`` in joints.yaml, ``GraphBuilder.add_part(color=)`` and the mesh
writers accept the same forms -- ``'#RRGGBB'``, ``'#RRGGBBAA'``, 3 or 4
numbers in 0..1 -- and any other colour stops the build with the entry's
link, its value and what is accepted, instead of being ignored or ending an
export in a traceback.
"""
import contextlib
import io
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh
import yaml

from sw2robot.exporter.graph_builder import GraphBuilder
from sw2robot.exporter.jointcfg import ConfigError
from sw2robot.exporter.sectioncfg import colors_section


def _package(tmp_path):
    g = GraphBuilder("c", cad="code")
    g.add_part("base", trimesh.creation.box((0.1, 0.1, 0.02)), fixed=True,
               density=1000)
    g.add_part("arm", trimesh.creation.box((0.02, 0.02, 0.1)),
               pose=np.eye(4), density=1000)
    g.add_joint("base", "arm", "revolute", axis_dir=[0, 0, 1],
                lower=-1.0, upper=1.0)
    return g.write(str(tmp_path))


def _config(tmp_path, colors):
    cfg = tmp_path / "colors.yaml"
    cfg.write_text(yaml.safe_dump({"colors": colors}), encoding="utf-8")
    return str(cfg)


def _ros_rgba(pkg, colors):
    from sw2robot.exporter.ros_export import build_ros_description
    with contextlib.redirect_stdout(io.StringIO()):
        files = dict(build_ros_description(
            pkg, "c", ctx_fmt=(("visual", "stl"), ("collision", "stl")),
            colors=colors))
    urdf = next(v for k, v in files.items() if k.endswith(".urdf"))
    root = ET.fromstring(urdf)
    return {link.get("name"): [float(v) for v in
                               link.find("visual/material/color")
                               .get("rgba").split()]
            for link in root.findall("link") if link.find("visual") is not None}


BAD = ["red", "#0f0", [0, 0, 2], [0, 1], "#zzzzzz", 5, None]


@pytest.mark.parametrize("value", BAD, ids=repr)
def test_a_bad_colour_is_refused_by_the_config_check(value):
    from sw2robot.exporter import configschema
    cfg = {"colors": {"arm": value}}
    with pytest.raises(ConfigError) as e:
        colors_section(cfg)
    msg = str(e.value)
    assert "colors" in msg and "arm" in msg and repr(value) in msg
    assert "#RRGGBB" in msg and "0..1" in msg
    assert configschema.problems(cfg) == [msg]


@pytest.mark.parametrize("value", ["red", "#0f0", [0, 0, 2]], ids=repr)
def test_the_build_stops_on_a_bad_colour(tmp_path, value):
    from sw2robot.exporter.export import build
    pkg = _package(tmp_path)
    with pytest.raises(ConfigError, match="colors: arm"):
        build(pkg, config_path=_config(tmp_path, {"arm": value}))


@pytest.mark.parametrize("value, rgba", [
    ("#0000ff", [0, 0, 1, 1]),
    ("#0000ff80", [0, 0, 1, 0x80 / 255]),
    ([0, 0, 1], [0, 0, 1, 1]),
    ([0.0, 1.0, 0.0, 0.5], [0, 1, 0, 0x80 / 255]),
], ids=repr)
def test_every_accepted_form_reaches_the_ros_package(tmp_path, value, rgba):
    from sw2robot.exporter.export import build
    pkg = _package(tmp_path)
    cfg = _config(tmp_path, {"arm": value})
    build(pkg, config_path=cfg)
    colors = colors_section(yaml.safe_load(open(cfg, encoding="utf-8")))
    got = _ros_rgba(pkg, colors)
    np.testing.assert_allclose(got["arm"], rgba, atol=2e-3)
    # the writer's own entry reads the value as given, too
    np.testing.assert_allclose(_ros_rgba(pkg, {"arm": value})["arm"], rgba,
                               atol=2e-3)


def test_the_writer_refuses_a_bad_colour_given_directly(tmp_path):
    from sw2robot.exporter.export import build
    pkg = _package(tmp_path)
    build(pkg)
    with pytest.raises(ConfigError, match="colors: arm: 'red'"):
        _ros_rgba(pkg, {"arm": "red"})


def test_a_hex_colour_is_kept_as_written():
    assert colors_section({"colors": {"arm": "#FF0000", "plate": [0, 0, 1]}}) \
        == {"arm": "#FF0000", "plate": "#0000ff"}


def test_builder_and_config_read_colours_alike():
    from sw2robot.exporter.colorspec import color_rgba
    for value in BAD:
        with pytest.raises(ValueError):
            color_rgba(value)
        if value is None:
            continue             # add_part(color=None) is "no colour"
        with pytest.raises(ValueError):
            GraphBuilder("r").add_part(
                "a", trimesh.creation.box((1, 1, 1)), color=value)


def test_no_module_parses_a_hex_colour_itself():
    """Only colorspec turns hex digits into a colour: a new copy fails here."""
    import re
    root = os.path.join(os.path.dirname(__file__), "..", "sw2robot")
    found = []
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            if not name.endswith(".py") or name == "colorspec.py":
                continue
            path = os.path.join(dirpath, name)
            text = open(path, encoding="utf-8").read()
            if re.search(r"int\(h\[i:i \+ 2\], 16\)", text):
                found.append(os.path.relpath(path, root))
    assert found == []
