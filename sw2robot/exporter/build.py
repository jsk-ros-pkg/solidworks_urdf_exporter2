"""CLI: build URDF from a cached graph.json (fast, no SolidWorks).

    uv run python -m sw2robot.exporter.build <pkg_dir> [--config c.yaml | --fresh-config] [--base S] [--exclude a,b] [--ros-pkg] [--ros2] [--visual-format F] [--collision-format F] [--mujoco] [--variant NAME]
"""
from __future__ import annotations

import argparse
import sys

from .export import (
    _add_ros_mesh_format_args,
    _exclude_list,
    _ros_mesh_formats,
    build,
)
from .write_failure import OutputNotWritten


def main():
    args = parser().parse_args()
    visual_format, collision_format = _ros_mesh_formats(args)
    exclude = _exclude_list(args.exclude)
    try:
        _build_from_args(args, visual_format, collision_format, exclude)
    except OutputNotWritten as e:
        # an output that cannot be written (or a folder too long for them):
        # one line, and a failed run
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def parser():
    """The command line of ``build`` (see export.CLI_OPTIONS)."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pkg_dir", help="package dir containing graph.json")
    ap.add_argument("--config", default=None,
                    help="joint-config YAML (default: the package's own "
                         "<robot>.joints.yaml when it exists, kept as it is)")
    ap.add_argument("--fresh-config", action="store_true",
                    help="without --config, build from the CAD defaults and "
                         "write a new <robot>.joints.yaml template over the "
                         "package's own")
    ap.add_argument("--base", default=None)
    ap.add_argument("--exclude", default=None)
    ap.add_argument("--ros-pkg", action="store_true")
    ap.add_argument("--ros2", action="store_true",
                    help="make --ros-pkg an ament_cmake (ROS 2) package with "
                         "launch/ + rviz/ instead of catkin; implies --ros-pkg")
    ap.add_argument("--ros-pkg-name", default=None,
                    help="name for the --ros-pkg package (default "
                         "<name>_description); lowercase letters/digits/_ only")
    ap.add_argument("--ros-urdf-name", default=None,
                    help="stem for the URDF inside --ros-pkg (default: pkg name)")
    ap.add_argument("--ros-robot-name", default=None,
                    help="<robot name> inside the --ros-pkg URDF "
                         "(default: the URDF stem)")
    ap.add_argument("--ros-mesh-dir", default=None,
                    help="package-relative mesh directory for --ros-pkg "
                         "(default: 'meshes'); e.g. 'urdf/mesh'")
    _add_ros_mesh_format_args(ap)
    ap.add_argument("--collision",
                    choices=("copy", "hull", "coacd",
                             "primitive", "box", "cylinder", "sphere"),
                    default="copy",
                    help="<collision> geometry for the exported packages; see "
                         "sw2urdf --collision")
    ap.add_argument("--coacd-quality", choices=("balanced", "fine"),
                    default="balanced",
                    help="CoACD preset for --collision coacd")
    ap.add_argument("--mujoco", action="store_true",
                    help="also write a standalone <name>_mjcf package: an MJCF "
                         "MuJoCo model plus binary-STL assets")
    ap.add_argument("--mujoco-pkg-name", default=None,
                    help="directory name for --mujoco (default <name>_mjcf)")
    ap.add_argument("--mujoco-name", default=None,
                    help="stem for the .xml inside --mujoco "
                         "(default: the robot name)")
    ap.add_argument("--mujoco-fixed-base", action="store_true",
                    help="weld the --mujoco base to the world (an arm bolted "
                         "down), instead of a free joint; also turns off the "
                         "foot contact spheres and IMU sensors")
    ap.add_argument("--mujoco-actuator",
                    choices=("position", "velocity", "motor"),
                    default="position",
                    help="--mujoco actuator per joint (default: position)")
    ap.add_argument("--mujoco-kp", type=float, default=50.0,
                    help="gain of the --mujoco position servos (default 50)")
    ap.add_argument("--mujoco-kv", type=float, default=None,
                    help="gain of the --mujoco-actuator velocity servos "
                         "(also the D term of the position ones); default: "
                         "each velocity servo is its joint's motor, of "
                         "torque-speed slope effort/velocity, and the "
                         "position ones get 1")
    ap.add_argument("--mujoco-armature", type=float, default=0.0,
                    help="reflected rotor inertia on every --mujoco joint "
                         "(kg*m^2); not derivable from CAD, so default 0")
    ap.add_argument("--mujoco-self-collision", action="store_true",
                    help="keep full self-collision in the --mujoco model")
    ap.add_argument("--mujoco-no-backemf-damping", action="store_true",
                    help="do not write each joint's effort/velocity damping "
                         "into the --mujoco model; for a consumer that brings "
                         "its own actuator model")
    ap.add_argument("--variant", default=None, metavar="NAME",
                    help="build the variant NAME of the --config's "
                         "`variants:` instead (CAD sub-assemblies as single "
                         "links): writes urdf/<robot>_<NAME>.urdf, and the "
                         "requested packages from it")
    return ap


def _build_from_args(args, visual_format, collision_format, exclude):
    build(args.pkg_dir, config_path=args.config, base_hint=args.base,
          fresh_config=args.fresh_config,
          exclude=exclude, ros_pkg=args.ros_pkg or args.ros2,
          ros_version=2 if args.ros2 else 1, ros_pkg_name=args.ros_pkg_name,
          ros_urdf_name=args.ros_urdf_name, ros_robot_name=args.ros_robot_name,
          ros_mesh_dir=args.ros_mesh_dir,
          visual_format=visual_format, collision_format=collision_format,
          collision=args.collision, coacd_quality=args.coacd_quality,
          mujoco=args.mujoco, mujoco_pkg_name=args.mujoco_pkg_name,
          mujoco_name=args.mujoco_name,
          mujoco_fixed_base=args.mujoco_fixed_base,
          mujoco_actuator=args.mujoco_actuator, mujoco_kp=args.mujoco_kp,
          mujoco_kv=args.mujoco_kv,
          mujoco_armature=args.mujoco_armature,
          mujoco_self_collision=args.mujoco_self_collision,
          mujoco_backemf_damping=not args.mujoco_no_backemf_damping,
          variant=args.variant, combine_link_meshes=args.combine_link_meshes,
          share_part_meshes=args.share_part_meshes)


if __name__ == "__main__":
    sys.exit(main())
