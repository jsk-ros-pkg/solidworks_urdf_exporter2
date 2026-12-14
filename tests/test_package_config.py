"""Regression coverage for package-local build settings."""
from pathlib import Path

import numpy as np
import pytest

from sw2robot.exporter import export
from sw2robot.exporter.state import ComponentState, GraphState


@pytest.mark.parametrize("entry_point", ["export", "build"])
def test_external_config_is_packaged(tmp_path, monkeypatch, entry_point):
    package = tmp_path / "demo"
    package.mkdir()
    GraphState(
        robot_name="demo",
        source_assembly="demo.SLDASM",
        components=[ComponentState(name="base", link_name="base", fixed=True,
                                   world=np.eye(4).ravel().tolist())],
    ).save(str(package / "graph.json"))
    config = tmp_path / "custom.yaml"
    contents = b"# Keep this comment\nbase: base\ncoordinate_system_links: off\n"
    config.write_bytes(contents)

    if entry_point == "export":
        monkeypatch.setattr(export, "extract", lambda *args, **kwargs: package)
        urdf = export.export("demo.SLDASM", config_path=config)
    else:
        urdf = export.build(package, config_path=config)

    assert Path(urdf).is_file()
    bundled = package / "demo.joints.yaml"
    assert bundled.read_bytes() == contents
    export.build(package, config_path=bundled)
    assert bundled.read_bytes() == config.read_bytes() == contents


def test_external_config_keeps_an_edited_package_copy(tmp_path, capsys):
    package = tmp_path / "demo"
    package.mkdir()
    GraphState(
        robot_name="demo",
        source_assembly="demo.SLDASM",
        components=[ComponentState(name="base", link_name="base", fixed=True,
                                   world=np.eye(4).ravel().tolist())],
    ).save(str(package / "graph.json"))
    edited = b"# edited in the package\nbase: base\ncoordinate_system_links: off\n"
    bundled = package / "demo.joints.yaml"
    bundled.write_bytes(edited)
    trial = tmp_path / "trial.yaml"
    trial.write_bytes(b"# a trial config\nbase: base\ncoordinate_system_links: off\n")

    urdf = export.build(package, config_path=trial)

    assert Path(urdf).is_file()
    assert bundled.read_bytes() == edited
    assert "kept the package's demo.joints.yaml" in capsys.readouterr().out
