"""One path from a CAD graph and a joint config to the robot that is written.

The normal build, ``build --variant``, the editor's variant preview and the
editor's variant export used to make their robot each in their own way, and
differed in the settings they passed on (the ``joint_names:`` the model
resolved, the root link, the output check).  Two functions now make it, and
share their last steps:

* :func:`normal_output`: the model (:func:`~.model.build_model`);
* :func:`variant_output`: the expanded model (:func:`~.variant.expanded_model`),
  the plan (:func:`~.variant.plan_variant`) and the variant's ports, the
  variant model (:func:`~.variant.variant_model`);

then, for both, the config's Gazebo sensors placed on the model's links
(rotated ones on frame links), the loop-closure data, the URDF text
(:func:`~.urdf_writer.render_urdf`) with its mass-only links, and the output
check (:mod:`~.output_gate`).  The result is a :class:`RobotOutput`, from
which a caller writes the URDF, the sidecar files and the packages, without
reading back what it wrote.

A caller that writes files (the CLI) gets every failure as an exception; the
editor, which shows a plan's problems in its panels, asks for them as issues
of the plan instead (``collect=True``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from .export import _loop_closures_cfg, world_link_kwargs
from .model import RobotModel, build_model
from .name_index import cad_part_names
from .namecfg import name_map, names_section
from .output_gate import file_exists_resolver, require_valid
from .ros_sensors import gz_sensors_from_config, place_sensor_frames
from .sectioncfg import colors_section, materials_section
from .urdf_writer import render_urdf
from .variant import (
    VariantPlan,
    VariantSpec,
    check_inputs,
    expanded_model,
    plan_variant,
    quiet_normal_model,
    source_spec,
    variant_gz_sensors,
    variant_model,
    variant_ports,
    variant_spec,
)


@dataclass(kw_only=True)
class RobotOutput:
    """What :func:`normal_output` made.

    Attributes
    ----------
    model : RobotModel or None
        None while a variant's plan has errors, or once the output failed.
    urdf : str or None
        The URDF text; None without a model or when it was not rendered.
    settings : dict
        The :func:`~.urdf_writer.render_urdf` keywords it was rendered with
        (:func:`urdf_settings`).
    mass_only : set of str
        Emitted names of the mass-only links.
    sensors : list
        The config's Gazebo sensors placed on the model's links.
    closures : dict
        The loop-closure data (empty without loops).
    emitted : dict
        ``{"links": {...}, "joints": {...}}``: the URDF name of each model
        link and joint (:func:`~.urdf_writer.render_urdf`).
    colors : dict or None
        The config's ``colors:`` (None without any), which repaint the
        package's visual meshes.
    materials : dict or None
        The config's ``materials:`` (None without any), the PBR finish of
        the package's glb visuals.
    """

    model: RobotModel | None = None
    urdf: str | None = None
    settings: dict = field(default_factory=dict)
    mass_only: set = field(default_factory=set)
    sensors: list = field(default_factory=list)
    closures: dict = field(default_factory=dict)
    emitted: dict = field(default_factory=lambda: {"links": {}, "joints": {}})
    colors: dict | None = None
    materials: dict | None = None


@dataclass(kw_only=True)
class VariantOutput(RobotOutput):
    """What :func:`variant_output` made: a :class:`RobotOutput` and

    Attributes
    ----------
    spec : VariantSpec
    plan : VariantPlan
        With the issues of the later steps when they were collected.
    expanded : RobotModel
        The expanded model, its ports those of the variant once the plan
        resolved.
    """

    spec: VariantSpec
    plan: VariantPlan
    expanded: RobotModel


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
    cfg = config if isinstance(config, dict) else {}
    if density is None:
        density = cfg.get("density")
    kwargs = {} if density is None else {"density": float(density)}
    if isinstance(config, dict):
        kwargs["link_overrides"] = name_map(cfg, "link_names")
        kwargs["joint_overrides"] = name_map(cfg, "joint_names")
    kwargs.update(world_link_kwargs(graph, config, world_link))
    return kwargs


def render_output(out, urdf_path, settings, own_pkgs=()):
    """Render ``out.model`` to URDF text and check it, as it is written to
    ``urdf_path``; fill ``out.urdf``, ``out.settings``, ``out.mass_only`` and
    ``out.emitted``.

    Parameters
    ----------
    out : RobotOutput
        With its model.
    urdf_path : str
        Where the URDF is (or would be) written: it locates the package's
        meshes.
    settings : dict
        :func:`urdf_settings`.  Its ``joint_overrides`` are replaced by the
        model's own ``joint_names`` (keyed by joint id, a reversed row's pair
        resolved).
    own_pkgs : iterable of str
        The package's own ROS package names, for the output check.

    Raises
    ------
    OutputInvalid
        When the URDF fails the output check (``out.urdf`` stays None).
    """
    kwargs = dict(settings)
    if "joint_overrides" in kwargs:
        kwargs["joint_overrides"] = out.model.joint_names
    out.settings = kwargs
    urdf, mass_only = render_urdf(out.model, urdf_path,
                                  emitted_names=out.emitted, **kwargs)
    require_valid(urdf_path, urdf, file_exists_resolver(urdf_path, own_pkgs),
                  model_rules=True)
    out.urdf, out.mass_only = urdf, set(mass_only)


def _looks(cfg):
    """The ``colors`` and ``materials`` of a :class:`RobotOutput`, read
    from the joint config it is made from (a variant's: its settings merged
    in)."""
    return {"colors": colors_section(cfg) or None,
            "materials": materials_section(cfg) or None}


@dataclass(frozen=True)
class PackageInputs:
    """What :func:`package_output` resolved and made.

    Attributes
    ----------
    graph : GraphState
        The graph the robot is made from (a variant's saved configuration's,
        when it names one).
    config : dict or None
        The joint config, a variant's ``settings:`` merged in.
    meshes_dir : str or None
        The package's meshes folder (None without a package).
    out : RobotOutput
        The robot; a package writer takes it through
        :func:`~.package_options.writer_inputs`.
    """

    graph: object
    config: dict | None
    meshes_dir: str | None
    out: RobotOutput


def package_output(graph, config, variant=None, *, pkg_dir=None,
                   spec_of=None, **kwargs):
    """Resolve variant ``variant`` (None or empty: the normal robot) of a
    package and make its robot: the one place every way out (``build``,
    ``build --variant``, the editor's export and variant preview,
    ``sw2robot --export``) gets the robot and what its packages take from
    the joint config.

    Parameters
    ----------
    graph : GraphState
        The package's graph.
    config : dict or None
        The joint config as saved (the shared settings).
    variant : str, optional
        A variant of ``config``; its configuration and ``settings:`` are
        resolved here (:func:`~.variant.variant_inputs`).
    pkg_dir : str, optional
        The package; its ``meshes/`` is the meshes folder.
    spec_of : callable, optional
        For a variant: ``spec_of(graph, config)`` with the graph and the
        merged config resolved here returns the ``spec`` of
        :func:`variant_output` (the editor reads it its own way).
    **kwargs
        Passed to :func:`normal_output` or :func:`variant_output`.

    Returns
    -------
    PackageInputs

    Raises
    ------
    VariantError, ValueError
        As :func:`~.variant.variant_inputs`, :func:`normal_output` and
        :func:`variant_output`.
    """
    import os

    from .variant import variant_inputs

    if not variant:
        meshes_dir = os.path.join(pkg_dir, "meshes") if pkg_dir else None
        out = normal_output(graph, config, meshes_dir=meshes_dir, **kwargs)
        return PackageInputs(graph, config, meshes_dir, out)
    source, merged, meshes_dir = variant_inputs(graph, config, variant,
                                                pkg_dir)
    if spec_of is not None:
        kwargs["spec"] = spec_of(source, merged)
    out = variant_output(source, merged, variant, meshes_dir=meshes_dir,
                         plane_config=config, **kwargs)
    return PackageInputs(source, merged, meshes_dir, out)


def normal_output(graph, config, *, urdf_path=None, meshes_dir=None,
                  base_hint=None, exclude=None, density=None,
                  world_link=None, own_pkgs=()):
    """Make the robot of ``config`` (no variant), as every caller writes it.

    Parameters
    ----------
    graph : GraphState
    config : dict or None
        The joint config.
    urdf_path : str, optional
        Where the URDF is (or would be) written.  Without it nothing is
        rendered (``urdf`` stays None).
    meshes_dir : str, optional
        The package's meshes (``mirror_limbs:`` writes its reflections there).
    base_hint, exclude : optional
        As for :func:`~.model.build_model`.
    density, world_link : optional
        Override the config's (:func:`urdf_settings`).
    own_pkgs : iterable of str
        The package's own ROS package names, for the output check.

    Returns
    -------
    RobotOutput

    Raises
    ------
    ValueError
        A config the model cannot be built from (``ConfigError``), a root
        link or a Gazebo sensor that cannot be placed, an output that fails
        the check (``OutputInvalid``).
    """
    cfg = config if isinstance(config, dict) else {}
    # the root link is checked before the model is built, as it always was
    settings = urdf_settings(graph, config, density=density,
                             world_link=world_link)
    model = build_model(graph, base_hint=base_hint, config=config,
                        exclude=exclude, meshes_dir=meshes_dir)
    sensors = cfg.get("gazebo_sensors") or []
    gz_sensors_from_config(sensors)
    # a rotated sensor gets a frame link of its own, which has to be in the
    # model before it is rendered
    sensors = place_sensor_frames(model, sensors, names_section(cfg, "link_names"),
                                  model.joint_names, cad_part_names(graph))
    out = RobotOutput(model=model, settings=settings, sensors=sensors,
                      closures=_loop_closures_cfg(model, model.joint_names,
                                                  names_section(cfg, "link_names"))
                      or {}, **_looks(cfg))
    if urdf_path is not None:
        render_output(out, urdf_path, settings, own_pkgs)
    return out


def variant_output(graph, config, name, *, urdf_path=None, meshes_dir=None,
                   base_hint=None, exclude=None, density=None,
                   world_link=None, spec=None, own_pkgs=(), collect=False,
                   normal_model: Callable[[], RobotModel] | None = None,
                   expanded=None, place_sensors=True, plane_config=None):
    """Make variant ``name`` of ``config``, as every caller writes it.

    Parameters
    ----------
    graph : GraphState
        The variant's graph (:func:`~.variant.variant_inputs`).
    config : dict
        The joint config, the variant's ``settings`` merged in
        (:func:`~.variant.variant_inputs`).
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
    spec : VariantSpec or callable, optional
        The variant's settings; read from ``config`` when omitted.  A
        callable is asked ``spec(None)`` for the settings the expanded model
        is built from (:func:`~.variant.source_spec`) and ``spec(known)``,
        with the expanded model's link names, for the variant's
        (:func:`~.variant.variant_spec`).
    own_pkgs : iterable of str
        The package's own ROS package names, for the output check.
    collect : bool
        Record a problem of the settings as an error issue of the plan
        instead of raising it (the editor): a ``joints:`` row the expanded
        model cannot place (the row left out of it), or a failure after the
        plan (and stop there).
    normal_model : callable, optional
        Returns the normal build's model; one is built (once) when omitted.
    expanded : RobotModel, optional
        The expanded model, already built; built when omitted.
    place_sensors : bool
        False leaves the config's Gazebo sensors out (``sensors`` stays
        empty, no frame link is added): the model alone.
    plane_config : dict, optional
        The joint config before the variant's ``settings:`` were merged
        in; the ``mirror_limbs:`` planes are planes of its root frame
        (:func:`~.variant.expanded_model`).  ``config`` when omitted.

    Returns
    -------
    VariantOutput

    Raises
    ------
    VariantError, ValueError
        Without ``collect``: an unresolvable plan, a port or sensor that
        cannot be placed, an output that fails the check.
    """
    cfg = config if isinstance(config, dict) else {}
    spec_of = spec if callable(spec) else None
    # the rows the expanded model cannot place, recorded below
    problems = [] if collect else None
    if expanded is None:
        source = (spec_of(None) if spec_of is not None else spec
                  if spec is not None else source_spec(config, name, graph))
        expanded = expanded_model(graph, config, base_hint=base_hint,
                                  exclude=exclude, meshes_dir=meshes_dir,
                                  spec=source, plane_config=plane_config,
                                  problems=problems)
    known = [c.link_name for c in expanded.components]
    if spec_of is not None:
        spec = spec_of(known)
    elif spec is None:
        spec = variant_spec(config, name, graph=graph, known_links=known)
    # a variant's configuration and settings are resolved by the caller
    # (variant.variant_inputs), never silently ignored here
    check_inputs(graph, config, spec)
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
    out = VariantOutput(spec=spec, plan=plan, expanded=expanded,
                        **_looks(cfg))

    def failed(code, error):
        # the one place a problem of the settings becomes a plan issue
        if not collect:
            raise error
        plan.issues.append({"severity": "error", "code": code,
                            "message": str(error)})
        return out

    for e in problems or ():
        failed("joint_config", e)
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
                                         model, names_section(cfg, "link_names"))
            sensors = place_sensor_frames(model, sensors,
                                          names_section(cfg, "link_names"),
                                          model.joint_names,
                                          cad_part_names(graph))
    except ValueError as e:
        return failed("gazebo_sensor", e)
    out.model, out.sensors = model, sensors
    out.closures = _loop_closures_cfg(model, model.joint_names,
                                      names_section(cfg, "link_names")) or {}
    if urdf_path is None:
        return out
    try:
        settings = urdf_settings(graph, config, density=density,
                                 world_link=world_link)
    except ValueError as e:
        out.model = None
        return failed("world_link", e)
    try:
        render_output(out, urdf_path, settings, own_pkgs)
    except ValueError as e:
        out.model = None
        return failed("output", e)
    return out
