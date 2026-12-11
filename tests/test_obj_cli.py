"""The ``--visual-format`` / ``--collision-format`` flags of the build and export CLIs.

Both CLIs pass the formats on to ``build`` / ``export``; the flags only shape
the ROS package, so without ``--ros-pkg`` / ``--ros2`` they warn and the run
goes on.
"""

import sys
from importlib import import_module

import pytest


@pytest.mark.parametrize("command, positional", [("build", ["pkg"]), ("export", ["robot.sldasm"])])
@pytest.mark.parametrize("options, formats", [
    ([], ("dae", "stl")),
    (["--visual-format", "obj"], ("obj", "stl")),
    (["--collision-format", "obj"], ("dae", "obj")),
    (["--visual-format", "obj", "--collision-format", "obj"], ("obj", "obj")),
])
def test_ros_package_gets_the_requested_mesh_formats(monkeypatch, command, positional,
                                                     options, formats):
    cli = import_module(f"sw2robot.exporter.{command}")
    calls = []
    monkeypatch.setattr(cli, command, lambda *args, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(sys, "argv", [command, *positional, "--ros-pkg", *options])

    cli.main()

    assert len(calls) == 1
    assert (calls[0]["visual_format"], calls[0]["collision_format"]) == formats


@pytest.mark.parametrize("command, positional", [("build", "pkg"), ("export", "robot.sldasm")])
@pytest.mark.parametrize("format_option", ["--visual-format", "--collision-format"])
def test_mesh_format_without_ros_package_warns_and_still_runs(monkeypatch, capsys, command,
                                                              positional, format_option):
    cli = import_module(f"sw2robot.exporter.{command}")
    calls = []
    monkeypatch.setattr(cli, command, lambda *args, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(sys, "argv", [command, positional, format_option, "obj"])

    cli.main()

    assert len(calls) == 1
    assert calls[0]["ros_pkg"] is False
    err = capsys.readouterr().err
    assert "warning" in err
    assert f"{format_option} only affects the ROS package" in err


def test_visual_format_help_explains_every_format(monkeypatch, capsys):
    cli = import_module("sw2robot.exporter.export")
    monkeypatch.setattr(sys, "argv", ["export", "--help"])

    with pytest.raises(SystemExit):
        cli.main()

    help_text = " ".join(capsys.readouterr().out.split())
    for phrase in ("RViz-loadable", "a <material> is emitted instead",
                   "PBR material per link", "companion MTL holding the colours",
                   "CoACD pieces of --collision hull/coacd are always STL"):
        assert phrase in help_text
