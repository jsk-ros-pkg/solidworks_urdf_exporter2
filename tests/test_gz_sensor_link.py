"""A ``gazebo_sensors:`` entry whose ``link`` names no link stops the build.

build() writes the sensors beside the package for the ROS 2 export, which
refuses a sensor on a link the URDF does not have.  The build already
stopped for an IMU turned by its ``pose`` (it needs the link to hang a frame
from); every other sensor on a missing link was written to the sidecar
without a word, so the mistake surfaced only at export time.
"""

import shutil
from pathlib import Path

import pytest
import yaml

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "fingertip"


def _package(tmp_path):
    pkg = tmp_path / "fingertip"
    (pkg / "meshes").mkdir(parents=True)
    shutil.copy(EXAMPLE / "graph.json", pkg / "graph.json")
    for mesh in (EXAMPLE / "meshes").iterdir():
        if mesh.is_file():
            shutil.copy(mesh, pkg / "meshes" / mesh.name)
    cfg = yaml.safe_load((EXAMPLE / "fingertip.joints.yaml")
                         .read_text(encoding="utf-8"))
    return pkg, cfg


def _build(pkg, cfg):
    from sw2robot.exporter.export import build

    yml = pkg / "fingertip.joints.yaml"
    yml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return build(str(pkg), config_path=str(yml), check_geometry=False)


@pytest.mark.parametrize("entry", [
    {"type": "contact"},
    {"type": "imu"},
    {"type": "imu", "pose": [0.01, 0.0, 0.0, 0.0, 0.0, 0.0]},
    {"type": "imu", "pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.5]},
], ids=["contact", "imu", "imu-moved", "imu-turned"])
def test_a_sensor_on_no_link_stops_the_build(tmp_path, entry):
    pkg, cfg = _package(tmp_path)
    cfg["gazebo_sensors"] = [dict(entry, name="probe",
                                  link="fingertip_frnot_2")]
    with pytest.raises(ValueError, match="fingertip_frnot_2"):
        _build(pkg, cfg)
    assert not (pkg / "gazebo_sensors.yaml").exists()


def test_a_sensor_named_by_its_key_reaches_the_sidecar(tmp_path):
    pkg, cfg = _package(tmp_path)
    cfg["link_names"] = {"fingertip_front_2": "front"}
    cfg["gazebo_sensors"] = [{"name": "probe", "type": "contact",
                              "link": "fingertip_front_2"}]
    _build(pkg, cfg)
    side = yaml.safe_load((pkg / "gazebo_sensors.yaml")
                          .read_text(encoding="utf-8"))
    assert [e["link"] for e in side] == ["front"]
