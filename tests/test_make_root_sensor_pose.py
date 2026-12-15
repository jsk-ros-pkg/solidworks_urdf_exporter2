"""Make root keeps ``gazebo_sensors:`` on their parts.

A sensor's ``pose`` is written in its link's frame, as a port's is.  Make
root moves the frames of the links between the new root and the old one
while the parts stay, so the pose is re-expressed in the new frame, and a
``link`` that would name another link after the re-root (``base_link``
moves to the new root) is pointed at its link's key.
"""

import numpy as np
import pytest
import yaml
from test_config_invariants import ROOT, _build, _copy_example, _ok, _serve

EXAMPLE = ROOT / "examples" / "quadruped"
POSE = [0.01, 0.02, 0.03, 0.0, 0.0, 0.25]
# the body's pose above in the front-left shin's chain after Make root
# moves the body's frame to the front-left hip
MOVED = [-0.075, -0.04, 0.03, 0.0, 0.0, 0.25]
NEW_ROOT = "front_left_shin"


def _package(tmp_path, extra):
    """The quadruped with ``extra`` appended to its joints.yaml, built.

    Parameters
    ----------
    tmp_path : pathlib.Path
    extra : str
        YAML text to append.

    Returns
    -------
    pathlib.Path
        The package directory.
    """
    pkg = tmp_path / EXAMPLE.name
    _copy_example(EXAMPLE, pkg)
    yml = pkg / f"{pkg.name}.joints.yaml"
    yml.write_text(yml.read_text(encoding="utf-8") + extra, encoding="utf-8")
    _build(pkg)
    return pkg


def _config(pkg):
    return yaml.safe_load(
        (pkg / f"{pkg.name}.joints.yaml").read_text(encoding="utf-8"))


def _make_root(pkg):
    with _serve(pkg) as base:
        return _ok(base, "/api/set_base", {"link": NEW_ROOT})


def test_make_root_moves_a_sensor_pose_as_a_port(tmp_path):
    """A sensor and a port at the same pose on the body stay together."""
    pkg = _package(tmp_path, (
        "gazebo_sensors:\n"
        f"  - {{name: body_imu, type: imu, link: body_1, pose: {POSE}}}\n"
        "ports:\n"
        f"  - {{parent: body_1, name: probe, xyz: {POSE[:3]}, "
        f"rpy: {POSE[3:]}}}\n"))
    reply = _make_root(pkg)
    assert "sensor body_imu" in reply["frame_settings_moved"]
    cfg = _config(pkg)
    port = cfg["ports"][0]
    sensor = cfg["gazebo_sensors"][0]
    assert sensor["link"] == "body_1"
    np.testing.assert_allclose(sensor["pose"], port["xyz"] + port["rpy"],
                               atol=1e-6)
    np.testing.assert_allclose(sensor["pose"], MOVED, atol=1e-6)


@pytest.mark.parametrize("link", ["base_link", "body_1"])
def test_make_root_moves_sensors_without_ports(tmp_path, link):
    """Sensors alone (no ports or collision shapes) are moved, and one on
    ``base_link`` stays on the body when that name moves to the new root."""
    pkg = _package(tmp_path, (
        "gazebo_sensors:\n"
        f"  - {{name: body_imu, type: imu, link: {link}, pose: {POSE}}}\n"
        f"  - {{name: body_origin, type: imu, link: {link}}}\n"))
    reply = _make_root(pkg)
    assert {"sensor body_imu", "sensor body_origin"} <= set(
        reply["frame_settings_moved"])
    imu, origin = _config(pkg)["gazebo_sensors"]
    assert imu["link"] == origin["link"] == "body_1"
    np.testing.assert_allclose(imu["pose"], MOVED, atol=1e-6)
    # no pose is the link's frame: the body's old frame in its new one
    np.testing.assert_allclose(origin["pose"], [-0.085, -0.06, 0, 0, 0, 0],
                               atol=1e-6)
