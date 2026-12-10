"""One path from a CAD graph and a joint config to the robot that is written.

``build --variant``, the editor's variant preview and the editor's variant
export used to make the variant each in their own way, and differed in the
settings they passed on (the ``joint_names:`` the model resolved, the root
link, the output check).  :func:`variant_output` is the one sequence all of
them run:

1. the expanded model (:func:`~.variant.expanded_model`);
2. the plan (:func:`~.variant.plan_variant`) and the variant's ports;
3. the variant model (:func:`~.variant.variant_model`) and its Gazebo
   sensors (placed on its links, rotated ones on frame links);
4. the URDF text (:func:`~.urdf_writer.render_urdf`), the mass-only links and
   the loop-closure data, from the model alone;
5. the output check (:mod:`~.output_gate`).

A caller that writes files (the CLI) gets every failure as an exception; the
editor, which shows a plan's problems in its panels, asks for them as issues
of the plan instead (``collect=True``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from .model import RobotModel
from .variant import VariantPlan, VariantSpec


@dataclass
class VariantOutput:
    """What :func:`variant_output` made.

    Attributes
    ----------
    spec : VariantSpec
    plan : VariantPlan
        With the issues of the later steps when they were collected.
    expanded : RobotModel
        The expanded model, its ports those of the variant once the plan
        resolved.
    model : RobotModel or None
        The variant model; None while the plan has errors.
    urdf : str or None
        The URDF text; None without a model or when it was not rendered.
    mass_only : set of str
        Emitted names of the mass-only links.
    sensors : list
        The config's Gazebo sensors placed on the variant's links.
    closures : dict
        The loop-closure data of the variant (empty without loops).
    emitted : dict
        ``{"links": {...}, "joints": {...}}``: the URDF name of each model
        link and joint (:func:`~.urdf_writer.render_urdf`).
    """

    spec: VariantSpec
    plan: VariantPlan
    expanded: RobotModel
    model: RobotModel | None = None
    urdf: str | None = None
    mass_only: set = field(default_factory=set)
    sensors: list = field(default_factory=list)
    closures: dict = field(default_factory=dict)
    emitted: dict = field(default_factory=lambda: {"links": {}, "joints": {}})


def urdf_settings(graph, config, density=None, world_link=None):
    """The :func:`~.urdf_writer.render_urdf` keywords a joint config gives.

    Parameters
    ----------
    graph : GraphState
    config : dict or None
    density : float, optional
        Overrides the config's ``density:``.
    world_link : str, optional
        Overrides the config's ``world_link:``.

    Returns
    -------
    dict

    Raises
    ------
    ValueError
        When the root link cannot be placed (:func:`~.export.world_link_kwargs`).
    """
    from .export import world_link_kwargs

    cfg = config if isinstance(config, dict) else {}
    if density is None:
        density = cfg.get("density")
    kwargs = {} if density is None else {"density": float(density)}
    if isinstance(config, dict):
        kwargs["link_overrides"] = cfg.get("link_names") or {}
        kwargs["joint_overrides"] = cfg.get("joint_names") or {}
    kwargs.update(world_link_kwargs(graph, config, world_link))
    return kwargs


def variant_output(graph, config, name, *, urdf_path=None, meshes_dir=None,
                   base_hint=None, exclude=None, density=None,
                   world_link=None, spec=None, own_pkgs=(), collect=False,
                   normal_model: Callable[[], RobotModel] | None = None,
                   expanded=None, place_sensors=True):
    """Make variant ``name`` of ``config``, as every caller writes it.

    Parameters
    ----------
    graph : GraphState
    config : dict
        The joint config.
    name : str
        The variant.
    urdf_path : str, optional
        Where the URDF is (or would be) written: it locates the package's
        meshes.  Without it nothing is rendered (``urdf`` stays None).
    meshes_dir : str, optional
        The package's meshes (``mirror_limbs:`` writes its reflections there).
    base_hint, exclude : optional
        As for :func:`~.model.build_model`.
    density, world_link : optional
        Override the config's (:func:`urdf_settings`).
    spec : VariantSpec, optional
        The variant's settings; read from ``config`` when omitted.
    own_pkgs : iterable of str
        The package's own ROS package names, for the output check.
    collect : bool
        Record a failure after the plan as an error issue of the plan and
        stop there (the editor), instead of raising it.
    normal_model : callable, optional
        Returns the normal build's model; one is built (once) when omitted.
    expanded : RobotModel, optional
        The expanded model, already built; built when omitted.
    place_sensors : bool
        False leaves the config's Gazebo sensors out (``sensors`` stays
        empty, no frame link is added): the model alone.

    Returns
    -------
    VariantOutput

    Raises
    ------
    VariantError, ValueError
        Without ``collect``: an unresolvable plan, a port or sensor that
        cannot be placed, an output that fails the check.
    """
    from .export import _loop_closures_cfg
    from .output_gate import file_exists_resolver, require_valid
    from .ros_export import gz_sensors_from_config, place_sensor_frames
    from .urdf_writer import render_urdf
    from .variant import (
        expanded_model,
        plan_variant,
        quiet_normal_model,
        variant_gz_sensors,
        variant_model,
        variant_ports,
        variant_spec,
    )

    cfg = config if isinstance(config, dict) else {}
    if expanded is None:
        expanded = expanded_model(graph, config, base_hint=base_hint,
                                  exclude=exclude, meshes_dir=meshes_dir)
    known = [c.link_name for c in expanded.components]
    if spec is None:
        spec = variant_spec(config, name, graph=graph, known_links=known)
    built = []

    def normal():
        # the normal build, made once and only when something needs it
        if normal_model is not None:
            return normal_model()
        if not built:
            built.append(quiet_normal_model(
                graph, config, base_hint=base_hint, exclude=exclude,
                meshes_dir=meshes_dir))
        return built[0]

    plan = plan_variant(expanded, graph, spec, config, normal_model=normal)
    out = VariantOutput(spec=spec, plan=plan, expanded=expanded)

    def failed(code, error):
        if not collect:
            raise error
        plan.issues.append({"severity": "error", "code": code,
                            "message": str(error)})
        return out

    if not plan.ok:
        if collect:
            return out
        variant_model(expanded, plan)       # raises the plan's VariantError
    try:
        expanded = replace(expanded, ports=variant_ports(expanded, plan, cfg,
                                                         normal))
    except ValueError as e:
        return failed("port", e)
    out.expanded = expanded
    # `joint_names:` as the expanded build resolved it (keyed by joint id)
    model = variant_model(expanded, plan, name=f"{expanded.name}_{name}",
                          joint_names=expanded.joint_names)
    try:
        sensors = (cfg.get("gazebo_sensors") or []) if place_sensors else []
        gz_sensors_from_config(sensors)
        if sensors:
            sensors = variant_gz_sensors(sensors, normal(), expanded, plan,
                                         model, cfg.get("link_names"))
            sensors = place_sensor_frames(model, sensors,
                                          cfg.get("link_names"),
                                          model.joint_names)
    except ValueError as e:
        return failed("gazebo_sensor", e)
    out.model, out.sensors = model, sensors
    out.closures = _loop_closures_cfg(model, model.joint_names) or {}
    if urdf_path is None:
        return out
    try:
        kwargs = urdf_settings(graph, config, density=density,
                               world_link=world_link)
    except ValueError as e:
        out.model = None
        return failed("world_link", e)
    if isinstance(config, dict):
        kwargs["joint_overrides"] = model.joint_names
    urdf, mass_only = render_urdf(model, urdf_path,
                                  emitted_names=out.emitted, **kwargs)
    try:
        require_valid(urdf_path, urdf,
                      file_exists_resolver(urdf_path, own_pkgs))
    except ValueError as e:
        out.model = None
        return failed("output", e)
    out.urdf, out.mass_only = urdf, set(mass_only)
    return out
