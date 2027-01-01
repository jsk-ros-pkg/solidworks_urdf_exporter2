"""The options of a package export, stated once.

An export writes up to three packages from one built robot: a ROS
description package, an Isaac Sim package and a MuJoCo package.  What each
of them is told is held here, in frozen dataclasses, so that every entry
point -- the ``build`` / ``export`` command lines, :func:`~.export.build`,
:func:`~.export.export`, the editor's ``/api/export/zip`` query and the
``sw2robot`` command line -- makes one :class:`PackageOptions` and hands it
on whole to the writers (:func:`~.ros_export.write_ros_description_package`,
:func:`~.ros_export.write_isaac_package`,
:func:`~.mjcf_export.write_mjcf_package`).  A field added here and not
handed on fails ``tests/test_package_options.py``.

The robot itself (its URDF text, mass-only links, loop closures and Gazebo
sensors) is not an option: it is a
:class:`~sw2robot.exporter.pipeline.RobotOutput`, passed to the writers
separately under the keywords of :data:`PACKAGE_INPUTS`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

#: The fields of a :class:`~sw2robot.exporter.pipeline.RobotOutput` that a
#: package writer takes, and the keyword it takes each as.
PACKAGE_INPUTS = {"urdf": "urdf_text", "mass_only": "mass_only",
                  "closures": "loop_closures", "sensors": "gazebo_sensors",
                  "colors": "colors", "materials": "materials"}
#: the fields that say how the robot was made: no package ships them
BUILD_ONLY_OUTPUTS = ("model", "settings", "emitted")

#: ``<visual>`` mesh formats of the ROS package
VISUAL_FORMATS = ("dae", "stl", "glb", "obj")
#: ``<collision>`` mesh formats of the ROS package (copied part meshes)
COLLISION_FORMATS = ("stl", "glb", "obj")
#: the ROS versions: 1 = catkin, 2 = ament_cmake
ROS_VERSIONS = (1, 2)
#: the CoACD presets of ``collision="coacd"``
COACD_QUALITIES = ("balanced", "fine")
#: the actuator types of the MuJoCo package
MUJOCO_ACTUATORS = ("position", "velocity", "motor")


def writer_inputs(out) -> dict:
    """The :data:`PACKAGE_INPUTS` of the
    :class:`~sw2robot.exporter.pipeline.RobotOutput` ``out``, by the
    keyword a package writer takes each as."""
    return {kw: getattr(out, f) for f, kw in PACKAGE_INPUTS.items()}


def collision_modes():
    """The ``collision`` choices (:data:`~.ros_export.COLLISION_MODES`)."""
    from .ros_collision import COLLISION_MODES
    return COLLISION_MODES


@dataclass(frozen=True)
class MeshOptions:
    """How the meshes and links of the ROS and Isaac Sim packages are made.

    ``visual_format`` / ``collision_format`` / ``glb_up`` /
    ``combine_link_meshes`` / ``share_part_meshes`` shape the ROS package
    only (Isaac Sim always writes ``.glb`` visuals and ``.stl`` collision).
    ``urdf_name`` and ``robot_tag`` name the URDF file and its
    ``<robot name>`` in the ROS and Isaac Sim packages.  ``merge_fixed``
    defaults to False here; MuJoCo has its own (:class:`MujocoOptions`).
    """

    collision: str = "copy"
    coacd_quality: str = "balanced"
    merge_fixed: bool = False
    mesh_dir: str | None = None
    visual_format: str = "dae"
    collision_format: str = "stl"
    glb_up: str = "z"
    combine_link_meshes: bool = False
    share_part_meshes: bool = False
    urdf_name: str | None = None
    robot_tag: str | None = None

    def check(self):
        """Raise ValueError for a value the editor's export refuses.

        The messages are the editor's answers to its query; the writers
        (:func:`~.ros_export.build_ros_description`) check the same sets
        with their own messages, which the command lines show."""
        _choice("visual mesh format", self.visual_format, VISUAL_FORMATS)
        _choice("collision mesh format", self.collision_format,
                COLLISION_FORMATS)
        _choice("collision mode", self.collision, collision_modes())
        _choice("collision quality", self.coacd_quality, COACD_QUALITIES)

    @property
    def ctx_fmt(self):
        """The ``ctx_fmt`` of :func:`~.ros_export.build_ros_description`."""
        # a context a caller's ``ctx_fmt`` left out stays out
        return tuple((context, fmt) for context, fmt in (
            ("visual", self.visual_format),
            ("collision", self.collision_format)) if fmt is not None)


@dataclass(frozen=True)
class RosOptions:
    """The ROS description package (default ``<robot>_description``)."""

    version: int = 1
    pkg_name: str | None = None

    def check(self):
        _choice("ros version", self.version, ROS_VERSIONS)


@dataclass(frozen=True)
class IsaacOptions:
    """The Isaac Sim package (default ``<robot>_isaac``)."""

    pkg_name: str | None = None


@dataclass(frozen=True)
class MujocoOptions:
    """The MuJoCo package (default ``<robot>_mjcf``).

    ``merge_fixed`` defaults to True, not to :class:`MeshOptions`'s False:
    MuJoCo has no use for one body per screw, so the build's
    ``--merge-fixed`` does not reach it."""

    pkg_name: str | None = None
    mjcf_name: str | None = None
    collision: str = "copy"
    coacd_quality: str = "balanced"
    merge_fixed: bool = True
    floating_base: bool = True
    actuator: str = "position"
    kp: float = 50.0
    kv: float | None = None
    armature: float = 0.0
    self_collision: bool = False
    backemf_damping: bool = True

    def check(self):
        _choice("collision mode", self.collision, collision_modes())
        _choice("collision quality", self.coacd_quality, COACD_QUALITIES)


@dataclass(frozen=True)
class PackageOptions:
    """Which packages an export writes, and how.

    A target left ``None`` is not written."""

    mesh: MeshOptions = field(default_factory=MeshOptions)
    ros: RosOptions | None = None
    isaac: IsaacOptions | None = None
    mujoco: MujocoOptions | None = None

    @classmethod
    def from_build_kwargs(cls, *, ros_pkg=False, ros_version=1,
                          ros_pkg_name=None, ros_urdf_name=None,
                          ros_robot_name=None, collision="copy",
                          coacd_quality="balanced", merge_fixed=False,
                          ros_mesh_dir=None, mujoco=False,
                          mujoco_pkg_name=None, mujoco_name=None,
                          mujoco_fixed_base=False,
                          mujoco_actuator="position", mujoco_kp=50.0,
                          mujoco_kv=None, mujoco_armature=0.0,
                          mujoco_self_collision=False,
                          mujoco_backemf_damping=True, visual_format="dae",
                          isaac=False, isaac_pkg_name=None, glb_up="z",
                          collision_format="stl", combine_link_meshes=False,
                          share_part_meshes=False):
        """The options the package keywords of :func:`~.export.build` and
        :func:`~.export.export` mean, with the same defaults.

        ``collision`` / ``coacd_quality`` go to every package; MuJoCo keeps
        its own ``merge_fixed`` of True."""
        return cls(
            mesh=MeshOptions(
                collision=collision, coacd_quality=coacd_quality,
                merge_fixed=merge_fixed, mesh_dir=ros_mesh_dir,
                visual_format=visual_format,
                collision_format=collision_format, glb_up=glb_up,
                combine_link_meshes=combine_link_meshes,
                share_part_meshes=share_part_meshes,
                urdf_name=ros_urdf_name, robot_tag=ros_robot_name),
            ros=RosOptions(version=ros_version, pkg_name=ros_pkg_name)
            if ros_pkg else None,
            isaac=IsaacOptions(pkg_name=isaac_pkg_name) if isaac else None,
            mujoco=MujocoOptions(
                pkg_name=mujoco_pkg_name, mjcf_name=mujoco_name,
                collision=collision, coacd_quality=coacd_quality,
                floating_base=not mujoco_fixed_base,
                actuator=mujoco_actuator, kp=mujoco_kp, kv=mujoco_kv,
                armature=mujoco_armature,
                self_collision=mujoco_self_collision,
                backemf_damping=mujoco_backemf_damping) if mujoco else None)

    def to_build_kwargs(self):
        """The package keywords of :func:`~.export.build` that stand for
        these options; :meth:`from_build_kwargs` of them gives them back
        (a MuJoCo ``collision`` / ``coacd_quality`` other than the shared
        one, or a MuJoCo ``merge_fixed`` of False, has no keyword there)."""
        mesh = self.mesh
        ros = self.ros or RosOptions()
        isaac = self.isaac or IsaacOptions()
        mj = self.mujoco or MujocoOptions()
        return {
            "ros_pkg": self.ros is not None, "ros_version": ros.version,
            "ros_pkg_name": ros.pkg_name, "ros_urdf_name": mesh.urdf_name,
            "ros_robot_name": mesh.robot_tag, "collision": mesh.collision,
            "coacd_quality": mesh.coacd_quality,
            "merge_fixed": mesh.merge_fixed, "ros_mesh_dir": mesh.mesh_dir,
            "mujoco": self.mujoco is not None,
            "mujoco_pkg_name": mj.pkg_name, "mujoco_name": mj.mjcf_name,
            "mujoco_fixed_base": not mj.floating_base,
            "mujoco_actuator": mj.actuator, "mujoco_kp": mj.kp,
            "mujoco_kv": mj.kv, "mujoco_armature": mj.armature,
            "mujoco_self_collision": mj.self_collision,
            "mujoco_backemf_damping": mj.backemf_damping,
            "visual_format": mesh.visual_format,
            "isaac": self.isaac is not None,
            "isaac_pkg_name": isaac.pkg_name, "glb_up": mesh.glb_up,
            "collision_format": mesh.collision_format,
            "combine_link_meshes": mesh.combine_link_meshes,
            "share_part_meshes": mesh.share_part_meshes}

    @classmethod
    def from_cli_args(cls, args, visual_format, collision_format):
        """The options of the ``build`` / ``export`` command lines.

        ``visual_format`` / ``collision_format`` are what
        :func:`~.export._ros_mesh_formats` made of the two flags.  An option
        a command line does not offer keeps its default."""
        def arg(name, default):
            return getattr(args, name, default)

        return cls.from_build_kwargs(
            ros_pkg=args.ros_pkg or args.ros2,
            ros_version=2 if args.ros2 else 1,
            ros_pkg_name=args.ros_pkg_name,
            ros_urdf_name=args.ros_urdf_name,
            ros_robot_name=args.ros_robot_name,
            collision=args.collision, coacd_quality=args.coacd_quality,
            merge_fixed=arg("merge_fixed", False),
            ros_mesh_dir=args.ros_mesh_dir,
            mujoco=args.mujoco, mujoco_pkg_name=args.mujoco_pkg_name,
            mujoco_name=args.mujoco_name,
            mujoco_fixed_base=args.mujoco_fixed_base,
            mujoco_actuator=args.mujoco_actuator, mujoco_kp=args.mujoco_kp,
            mujoco_kv=args.mujoco_kv, mujoco_armature=args.mujoco_armature,
            mujoco_self_collision=args.mujoco_self_collision,
            mujoco_backemf_damping=not args.mujoco_no_backemf_damping,
            visual_format=visual_format, collision_format=collision_format,
            isaac=arg("isaac", False),
            isaac_pkg_name=arg("isaac_pkg_name", None),
            glb_up=arg("glb_up", "z"),
            combine_link_meshes=args.combine_link_meshes,
            share_part_meshes=args.share_part_meshes)


def ros_options_from_kwargs(*, ros_version=1, pkg_name=None, urdf_name=None,
                            robot_tag=None, collision="copy",
                            coacd_quality="balanced", merge_fixed=False,
                            mesh_dir=None, ctx_fmt=None, glb_up="z",
                            combine_link_meshes=False,
                            share_part_meshes=False):
    """``(MeshOptions, RosOptions)`` for the keywords of
    :func:`~.ros_export.build_ros_description` (``ctx_fmt`` None: ``.dae``
    visuals, ``.stl`` collision)."""
    visual, collision_format = ctx_formats(
        ctx_fmt or (("visual", "dae"), ("collision", "stl")))
    return (MeshOptions(collision=collision, coacd_quality=coacd_quality,
                        merge_fixed=merge_fixed, mesh_dir=mesh_dir,
                        visual_format=visual,
                        collision_format=collision_format, glb_up=glb_up,
                        combine_link_meshes=combine_link_meshes,
                        share_part_meshes=share_part_meshes,
                        urdf_name=urdf_name, robot_tag=robot_tag),
            RosOptions(version=ros_version, pkg_name=pkg_name))


#: the :class:`MujocoOptions` field each option keyword of
#: :func:`~.mjcf_export.write_mjcf_package` sets, where the names differ
MUJOCO_KEYWORDS = {"actuator_kp": "kp", "actuator_kv": "kv"}


def mujoco_options_from_kwargs(**kwargs):
    """The :class:`MujocoOptions` for the option keywords of
    :func:`~.mjcf_export.write_mjcf_package`."""
    return MujocoOptions(**{MUJOCO_KEYWORDS.get(k, k): v
                            for k, v in kwargs.items()})


def ctx_formats(ctx_fmt):
    """``(visual, collision)`` mesh formats of a ``ctx_fmt`` of
    :func:`~.ros_export.build_ros_description` (``((context, format),
    ...)``)."""
    visual = collision = None
    for context, fmt in ctx_fmt:
        if context == "visual":
            visual = fmt
        elif context == "collision":
            collision = fmt
    return visual, collision


def _choice(what, value, allowed):
    if value not in allowed:
        raise ValueError(f"unsupported {what}: {value}")
