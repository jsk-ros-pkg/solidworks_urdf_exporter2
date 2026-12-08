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
def test_ros_mesh_formats(monkeypatch, command, positional, options, formats):
    cli = import_module(f"sw2robot.exporter.{command}")
    calls = []
    monkeypatch.setattr(cli, command, lambda *args, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(sys, "argv", [command, *positional, "--ros-pkg", *options])

    cli.main()

    assert len(calls) == 1
    assert (calls[0]["visual_format"], calls[0]["collision_format"]) == formats
