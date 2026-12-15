"""Generated packages use LF on every platform."""

from pathlib import Path

import trimesh

from sw2robot.exporter.export import build
from sw2robot.exporter.graph_builder import GraphBuilder
from sw2robot.exporter.ros_export import OBJ_CTX_FMT, write_ros_description_package


def test_synthetic_export_uses_lf(tmp_path):
    robot = GraphBuilder("lf_robot", cad="trimesh")
    robot.add_part("base", trimesh.creation.box(), fixed=True)
    package = Path(robot.write(str(tmp_path / "source")))
    build(package)
    write_ros_description_package(package, "lf_robot", tmp_path / "ros1")
    write_ros_description_package(package, "lf_robot", tmp_path / "ros2",
                                  ros_version=2, ctx_fmt=OBJ_CTX_FMT)

    # STL is the only binary format emitted by these exports.
    text_files = sorted(path for path in tmp_path.rglob("*")
                        if path.is_file() and path.suffix.lower() != ".stl")
    assert {".urdf", ".json", ".xml", ".txt"} <= {path.suffix for path in text_files}
    crlf_files = [path.relative_to(tmp_path).as_posix() for path in text_files
                  if b"\r\n" in path.read_bytes()]
    assert not crlf_files, f"Generated files contain CRLF: {crlf_files}"
