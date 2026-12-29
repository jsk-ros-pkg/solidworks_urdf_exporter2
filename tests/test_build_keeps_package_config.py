"""A build without a config uses the package's own joints.yaml and keeps it.

The editor saves every edit to ``<package>/<robot>.joints.yaml``.  Every door
that reaches ``build()`` without ``--config`` (``sw2robot``,
``python -m sw2robot.exporter.build``, ``sw2urdf``, the MCP tools) must build
the edited robot and leave that file as it is; a template is written only when
there is none, or when ``--fresh-config`` asks for one.
"""
import contextlib
import io

import numpy as np

from sw2robot.exporter.state import ComponentState, GraphState, MateEdge, MateGeo

PIN = [0.1, 0.0, 0.0]


def _comp(name, xyz=(0, 0, 0), fixed=False):
    w = np.eye(4)
    w[:3, 3] = xyz
    return ComponentState(name=name, link_name=name, fixed=fixed,
                          world=[float(x) for x in w.flatten()])


def _package(tmp_path):
    edge = MateEdge(a="base", b="arm", types=["CONCENTRIC", "COINCIDENT"],
                    mates=[
        MateGeo(type="CONCENTRIC", etypes=[4, 4], points=[PIN, PIN],
                dirs=[[0, 0, 1], [0, 0, 1]], radii=[0.004, 0.004]),
        MateGeo(type="COINCIDENT", etypes=[3, 3], points=[PIN, PIN],
                dirs=[[0, 0, 1], [0, 0, 1]], radii=[None, None]),
    ])
    graph = GraphState(robot_name="rig", source_assembly="rig.sldasm",
                       components=[_comp("base", fixed=True),
                                   _comp("arm", PIN)],
                       edges=[edge], ground=["base"])
    pkg = tmp_path / "rig"
    pkg.mkdir()
    graph.save(str(pkg / "graph.json"))
    return pkg


def _quiet(fn, *a, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = fn(*a, **kw)
    return result, out.getvalue()


def _edited(pkg):
    """The package after a first build, with an edit saved to its config."""
    from sw2robot.exporter.export import build

    _quiet(build, str(pkg), check_geometry=False)
    yml = pkg / "rig.joints.yaml"
    assert yml.is_file()          # no config yet: the template is written
    edited = yml.read_text(encoding="utf-8") + "\njoint_names:\n  base__arm: elbow\n"
    yml.write_text(edited, encoding="utf-8", newline="\n")
    return yml, edited


def test_build_without_config_keeps_the_saved_edits(tmp_path):
    from sw2robot.exporter.export import build

    pkg = _package(tmp_path)
    yml, edited = _edited(pkg)
    urdf, log = _quiet(build, str(pkg), check_geometry=False)
    assert yml.read_text(encoding="utf-8") == edited
    assert '<joint name="elbow"' in open(urdf, encoding="utf-8").read()
    assert str(yml) in log        # the log names the file it used


def test_headless_cli_without_config_keeps_the_saved_edits(tmp_path):
    from sw2robot.editor import cli

    pkg = _package(tmp_path)
    yml, edited = _edited(pkg)
    state, _ = _quiet(cli.run, [str(pkg), "--state-out",
                                str(tmp_path / "s.json")])
    assert yml.read_text(encoding="utf-8") == edited
    assert "elbow" in {j["name"] for j in state.joints}


def test_build_cli_without_config_keeps_the_saved_edits(tmp_path, monkeypatch):
    from sw2robot.exporter import build as build_cli

    pkg = _package(tmp_path)
    yml, edited = _edited(pkg)
    monkeypatch.setattr("sys.argv", ["build", str(pkg)])
    rc, _ = _quiet(build_cli.main)
    assert rc == 0
    assert yml.read_text(encoding="utf-8") == edited


def test_fresh_config_writes_a_new_template(tmp_path):
    from sw2robot.exporter.export import build

    pkg = _package(tmp_path)
    yml, edited = _edited(pkg)
    urdf, _ = _quiet(build, str(pkg), check_geometry=False, fresh_config=True)
    assert yml.read_text(encoding="utf-8") != edited
    assert '<joint name="elbow"' not in open(urdf, encoding="utf-8").read()


def test_package_config_is_the_one_place_that_decides(tmp_path):
    from sw2robot import mcp_server
    from sw2robot.exporter.export import package_config

    pkg = _package(tmp_path)
    assert package_config(str(pkg)) is None
    yml, _ = _edited(pkg)
    assert package_config(str(pkg)) == str(yml)
    assert package_config(str(pkg), fresh_config=True) is None
    assert package_config(str(pkg), "other.yaml") == "other.yaml"
    assert mcp_server._package_config(str(pkg), None) == str(yml)

