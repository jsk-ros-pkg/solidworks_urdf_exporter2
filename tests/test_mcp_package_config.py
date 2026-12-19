"""The MCP tools build a package with its own joint config.

The editor saves every edit to ``<package>/<robot>.joints.yaml``.  A build
without a config writes a fresh template over that file, so a tool called with
only ``package_dir`` must build with the package's file and leave it as it is.
"""
import importlib
import os
import shutil

import pytest

from sw2robot import mcp_server

EXAMPLE = os.path.join(os.path.dirname(__file__), "..", "examples",
                       "hook_robot")
CONFIG = "hook_robot.joints.yaml"


def _import_extra(name):
    """Import an optional dependency, skipping when it is absent -- unless CI
    lists it in SW2ROBOT_REQUIRE_EXTRAS, where a broken install must fail."""
    required = os.environ.get("SW2ROBOT_REQUIRE_EXTRAS", "").split(",")
    if name in required:
        return importlib.import_module(name)
    return pytest.importorskip(name)


def _package(tmp_path):
    pkg = tmp_path / "hook_robot"
    shutil.copytree(EXAMPLE, pkg)
    edited = (pkg / CONFIG).read_bytes()
    assert edited.count(b"type: capsule") == 12
    return pkg, edited


def _collisions(pkg):
    urdf = (pkg / "urdf" / "hook_robot.urdf").read_text(encoding="utf-8")
    return urdf.count("<collision")


def test_build_package_keeps_the_edited_config(tmp_path):
    pkg, edited = _package(tmp_path)
    result = mcp_server.build_package(str(pkg))
    assert (pkg / CONFIG).read_bytes() == edited
    assert result["report"]["ok"], result["report"]["findings"]
    built_with_default = _collisions(pkg)

    mcp_server.build_package(str(pkg), config_path=str(pkg / CONFIG))
    assert _collisions(pkg) == built_with_default


def test_simulate_package_keeps_the_edited_config(tmp_path):
    _import_extra("mujoco")
    pkg, edited = _package(tmp_path)
    result = mcp_server.simulate_package(str(pkg), seconds=0.1)
    assert (pkg / CONFIG).read_bytes() == edited
    mjcf = open(result["mjcf"], encoding="utf-8").read()
    assert 'type="capsule"' in mjcf


def test_without_a_package_config_the_template_is_written(tmp_path):
    pkg, _ = _package(tmp_path)
    (pkg / CONFIG).unlink()
    mcp_server.build_package(str(pkg))
    assert (pkg / CONFIG).exists()
