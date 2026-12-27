"""A list or mapping section of the wrong shape is refused alike by the
build and by the editor.

``joints:``, ``colors:``, ``frame_only:``, ``mass_only:``, ``exclude:``,
``link_names:`` and ``joint_names:`` each have one reader
(:mod:`sw2robot.exporter.sectioncfg`, :mod:`sw2robot.exporter.namecfg`).
The build (``build_model``) and the editor (the problems it shows from
``jointcfg.text_problems``, and its panels' readers) ask that reader, so a
malformed value gives the same ``ConfigError`` text in both, and a
well-formed or empty one the same value.
"""

import contextlib
import io

import numpy as np
import pytest

from sw2robot.editor.server.package import _read_colors, _read_frame_only
from sw2robot.exporter import jointcfg, namecfg, sectioncfg
from sw2robot.exporter.model import build_model
from sw2robot.exporter.state import ComponentState, GraphState, MateEdge, MateGeo

Z = [0.0, 0.0, 1.0]
O = [0.0, 0.0, 0.0]
ROWS = "joints:\n  - {parent: base, child: arm}\n  - {parent: arm, child: plate}\n"


def _comp(name, x=0.0, fixed=False):
    w = np.eye(4)
    w[0, 3] = x
    return ComponentState(name=name, link_name=name,
                          world=[float(v) for v in w.flatten()], fixed=fixed)


def _hinge(a, b):
    mates = [MateGeo(type="CONCENTRIC", etypes=[4, 4], points=[O, O],
                     dirs=[Z, Z], radii=[0.01, 0.01]),
             MateGeo(type="COINCIDENT", etypes=[3, 3], points=[O, O],
                     dirs=[Z, Z], radii=[None, None])]
    return MateEdge(a=a, b=b, types=[m.type for m in mates], mates=mates)


def _graph():
    return GraphState(
        robot_name="t", source_assembly="t.SLDASM",
        components=[_comp("base", fixed=True), _comp("arm", 0.1),
                    _comp("plate", 0.2)],
        edges=[_hinge("base", "arm"), _hinge("arm", "plate")],
        ground=["base"])


def _build(cfg):
    with contextlib.redirect_stdout(io.StringIO()):
        return build_model(_graph(), config=cfg)


def _text(line):
    """A whole config with ``line`` added (``joints:`` lines replace the
    rows)."""
    rows = "" if line.startswith("joints:") else ROWS
    return f"base: base\n{rows}{line}\n"


LIST_OF_LINKS = "expected a list of links, got "
NAMES = "expected a mapping of key to display name "
MALFORMED = [
    ("link_names: [arm]",
     "link_names: " + NAMES + "(link_names: {arm: upper_arm}), got list"),
    ("link_names: arm",
     "link_names: " + NAMES + "(link_names: {arm: upper_arm}), got str"),
    ("joint_names: [base__arm]",
     "joint_names: " + NAMES + "(joint_names: {base__arm: shoulder}), "
     "got list"),
    ("joints: {arm: plate}", "'joints' must be a list, got dict"),
    ("joints: arm", "'joints' must be a list, got str"),
    ("colors: [arm]", "colors: expected a mapping of link to colour "
     "(colors: {arm: '#ff0000'}), got list"),
    ("colors: '#ff0000'", "colors: expected a mapping of link to colour "
     "(colors: {arm: '#ff0000'}), got str"),
    ("frame_only: {arm: 1}", "frame_only: " + LIST_OF_LINKS + "dict"),
    ("frame_only: arm", "frame_only: " + LIST_OF_LINKS + "str"),
    ("mass_only: {arm: 1}", "mass_only: " + LIST_OF_LINKS + "dict"),
    ("exclude: arm",
     "exclude: expected a list of parts (exclude: [arm, plate]), got str"),
    ("exclude: 5",
     "exclude: expected a list of parts (exclude: [arm, plate]), got int"),
]


@pytest.mark.parametrize("line, message", MALFORMED)
def test_build_and_editor_refuse_alike(line, message):
    text = _text(line)
    cfg = jointcfg.loads(text)
    with pytest.raises(jointcfg.ConfigError) as built:
        _build(cfg)
    assert str(built.value) == message
    # the editor's problems panel names the same thing
    assert [m for _, m in jointcfg.text_problems(text)] == [message]


# (line, the reader, what it answers): every reader of the section gives
# this one value
ACCEPTED = [
    ("link_names:", lambda c: namecfg.name_map(c, "link_names"), {}),
    ("link_names: {}", lambda c: namecfg.name_map(c, "link_names"), {}),
    ("joint_names: ''", lambda c: namecfg.name_map(c, "joint_names"), {}),
    ("joints:", sectioncfg.joint_rows, []),
    ("joints: []", sectioncfg.joint_rows_as_written, []),
    ("colors:", sectioncfg.colors_map, {}),
    ("colors: {arm: '#ff0000'}", sectioncfg.colors_map,
     {"arm": "#ff0000"}),
    ("frame_only:", sectioncfg.frame_only_set, set()),
    ("frame_only: [arm]", sectioncfg.frame_only_set, {"arm"}),
    ("exclude:", sectioncfg.exclude_names, []),
    ("exclude: [plate]", sectioncfg.exclude_names, ["plate"]),
    # a mapping: its keys, as the build has always read it
    ("exclude: {plate: 1}", sectioncfg.exclude_names, ["plate"]),
]


@pytest.mark.parametrize("line, reader, want", ACCEPTED)
def test_accepted_forms(line, reader, want):
    text = _text(line)
    cfg = jointcfg.loads(text)
    assert reader(cfg) == want
    if not line.startswith("joints:"):
        _build(cfg)
    assert jointcfg.text_problems(text) == []


def test_exclude_mapping_excludes_its_keys_in_build_and_editor():
    cfg = jointcfg.loads(_text("exclude: {plate: 1}"))
    model = _build(cfg)
    assert "plate" not in {c.name for c in model.components}


def _package(tmp_path, line):
    (tmp_path / "t.joints.yaml").write_text(_text(line), encoding="utf-8",
                                            newline="\n")
    return str(tmp_path), "urdf/t.urdf"


@pytest.mark.parametrize("line, read", [
    ("colors: [arm]", _read_colors),
    ("frame_only: {arm: 1}", _read_frame_only),
])
def test_editor_and_build_load_from_file(tmp_path, line, read):
    pkg, urdf = _package(tmp_path, line)
    message = dict(MALFORMED)[line]
    with pytest.raises(jointcfg.ConfigError) as editor:
        read(pkg, urdf)
    assert str(editor.value) == message
    with pytest.raises(jointcfg.ConfigError) as built:
        _build(jointcfg.load(str(tmp_path / "t.joints.yaml")))
    assert str(built.value) == message


def test_well_formed_file_reads_the_same(tmp_path):
    pkg, urdf = _package(tmp_path, "colors: {arm: '#ff0000'}")
    assert _read_colors(pkg, urdf) == {"arm": "#ff0000"}
    pkg, urdf = _package(tmp_path, "frame_only: [arm]")
    assert _read_frame_only(pkg, urdf) == {"arm"}
