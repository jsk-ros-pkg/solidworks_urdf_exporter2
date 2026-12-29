"""The check every URDF passes before it leaves a build, a variant or an export.

A URDF that the ROS parser (urdfdom: ``check_urdf``, robot_state_publisher)
refuses, or that names a mesh the output does not contain, is not written as a
success with a warning: :func:`require_valid` raises :class:`OutputInvalid`
listing every problem.  The rules are scikit-robot's
``validate_urdf_structure(parser_rules=True)`` (link and joint references,
one root, no cycle, what urdfdom rejects, a ``<mimic>`` of a missing joint)
plus the mesh and material texture references, resolved the way the consumer of each output
resolves them,
and, for a URDF the build makes (:func:`require_valid` with
``model_rules=True``), the rules the model itself keeps
(:func:`model_problems`): a ``<mimic>`` only between joints of one
coordinate (:func:`~.joint_types.can_mimic`), no ring of mimics
(:func:`~.modelparts.loops.mimic_rings`) and numbers that make sense
(:func:`number_problems`: limits, masses, axes, inertia tensors).  A plain URDF the user brings is
the user's own file and is held to urdfdom's rules only.

Mesh references are resolved the way the consumer of each output resolves them:

* the working URDF (``<pkg>/urdf/<robot>.urdf``) and the Isaac Sim package:
  relative to the URDF file;
* a ROS package: ``package://<pkg>/<path>`` inside that package.

A ``package://`` reference to another package is an external dependency and is
not checked, nor is a ``http://`` / ``file://`` / absolute one.

A MuJoCo package's MJCF must load in MuJoCo (:func:`require_loadable_mjcf`).
"""
from __future__ import annotations

import os
import posixpath
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable


class OutputInvalid(ValueError):
    """An output about to be written breaks a rule its consumers hold it to.

    A ``ValueError``, like the other errors that stop a build over what the
    package or its joint config asks for (``ConfigError``, ``VariantError``).

    Parameters
    ----------
    what : str
        Which output (a path or a package member).
    problems : list of str
        One line per problem.
    kind : str
        The format, for the message.
    """

    def __init__(self, what: str, problems: list[str], kind: str = "URDF"):
        self.what = what
        self.problems = list(problems)
        super().__init__(
            f"{what} is not a valid {kind} ({len(self.problems)} problem"
            f"{'' if len(self.problems) == 1 else 's'}):\n  - "
            + "\n  - ".join(self.problems))


def structure_problems(urdf_text: str) -> list[str]:
    """The errors of ``validate_urdf_structure(parser_rules=True)``.

    Parameters
    ----------
    urdf_text : str
        The URDF document.

    Returns
    -------
    list of str
        One line per error; empty when the URDF is valid.
    """
    from skrobot.urdf import validate_urdf_structure
    try:
        result = validate_urdf_structure(urdf_text, parser_rules=True)
    except ET.ParseError as e:
        return [f"not well-formed XML: {e}"]
    return list(result.errors)


def _parse(urdf_text: str) -> ET.Element | None:
    """The root of ``urdf_text``, None when it is not well-formed XML
    (:func:`structure_problems` reports that)."""
    try:
        return ET.fromstring(urdf_text)
    except ET.ParseError:
        return None


def model_problems(urdf_text: str | ET.Element) -> list[str]:
    """Rules every URDF the build makes keeps beyond urdfdom's.

    A ``<mimic>`` is only on a joint of one coordinate, and names a master
    of one coordinate (:func:`~.joint_types.can_mimic`); mimics form no
    ring (:func:`~.modelparts.loops.mimic_rings`).  A mimic of a missing
    joint or of the joint itself is :func:`structure_problems`'s.  Its
    numbers make sense (:func:`number_problems`).

    Parameters
    ----------
    urdf_text : str or Element
        The URDF document, or its parsed root.

    Returns
    -------
    list of str
        One line per problem; empty when the rules hold.
    """
    from .joint_types import can_mimic
    from .modelparts.loops import mimic_rings
    root = (urdf_text if isinstance(urdf_text, ET.Element)
            else _parse(urdf_text))
    if root is None:
        return []
    type_of = {j.get("name"): j.get("type") for j in root.findall("joint")}
    problems = []
    master_of = {}
    for joint in root.findall("joint"):
        mimic = joint.find("mimic")
        if mimic is None or mimic.get("joint") is None:
            continue
        name, master = joint.get("name"), mimic.get("joint")
        if master not in type_of or master == name:
            continue                   # structure_problems reports it
        master_of[name] = master
        if not can_mimic(type_of[name]):
            problems.append(
                f"Joint '{name}' is {type_of[name]} but has a <mimic> of "
                f"'{master}': only a joint of one coordinate can follow "
                "another; drop the mimic or make the joint move")
        if not can_mimic(type_of[master]):
            problems.append(
                f"Joint '{name}' mimics '{master}', which is "
                f"{type_of[master]}: a master must be a joint of one "
                "coordinate; drop the mimic or make the master move")
    for ring in mimic_rings(master_of):
        if len(ring) > 1:              # one joint: structure_problems
            problems.append(
                "Joints " + " -> ".join(f"'{j}'" for j in ring + ring[:1])
                + " follow each other in a ring of mimics; drop one mimic")
    return problems + number_problems(root)


# How far an axis's length may be from 1, and a principal moment below 0
# against the largest one, from the rounding of the numbers in the file.
AXIS_LENGTH_TOLERANCE = 1e-3
INERTIA_TOLERANCE = 1e-4


def _number(el, attr):
    """``el``'s attribute ``attr`` as a float, None when it is missing or
    not a number (urdfdom's rules, :func:`structure_problems`, say that)."""
    try:
        return float(el.get(attr))
    except (TypeError, ValueError):
        return None


def number_problems(root: ET.Element) -> list[str]:
    """The numbers of a URDF the build makes that no robot can have.

    A ``<limit>`` keeps :func:`~.jointcfg.limit_problem` (``lower`` and
    ``upper`` only on a revolute or prismatic joint), a ``<mass>`` is not
    negative, the ``<axis>`` of a joint that has one
    (:func:`~.joint_types.takes_axis`) has length 1 and an inertia tensor has no
    negative principal moment, both within the rounding of the file
    (:data:`AXIS_LENGTH_TOLERANCE`, :data:`INERTIA_TOLERANCE`).  Nothing is
    repaired: each problem is reported.

    Parameters
    ----------
    root : Element
        The parsed URDF.

    Returns
    -------
    list of str
        One line per problem; empty when the numbers hold.
    """
    import numpy as np

    from .joint_types import has_range, takes_axis
    from .jointcfg import limit_problem
    problems = []
    for joint in root.findall("joint"):
        name, jtype = joint.get("name"), joint.get("type")
        limit = joint.find("limit")
        if limit is not None:
            ranged = has_range(jtype)
            problem = limit_problem(
                _number(limit, "lower") if ranged else None,
                _number(limit, "upper") if ranged else None,
                _number(limit, "effort"), _number(limit, "velocity"))
            if problem is not None:
                problems.append(f"Joint '{name}' <limit>: {problem}")
        axis = joint.find("axis")
        if takes_axis(jtype) and axis is not None:
            try:
                xyz = [float(v) for v in (axis.get("xyz") or "").split()]
            except ValueError:
                xyz = []
            if len(xyz) == 3:
                length = float(np.linalg.norm(xyz))
                if abs(length - 1.0) > AXIS_LENGTH_TOLERANCE:
                    problems.append(
                        f"Joint '{name}' <axis xyz=\"{axis.get('xyz')}\"> "
                        f"has length {length:g}, not 1; give a unit vector")
    for link in root.findall("link"):
        name = link.get("name")
        inertial = link.find("inertial")
        if inertial is None:
            continue
        mass_el = inertial.find("mass")
        mass = None if mass_el is None else _number(mass_el, "value")
        if mass is not None and mass < 0:
            problems.append(f"Link '{name}' <mass> {mass:g} is negative; "
                            "make it 0 or more")
        inertia = inertial.find("inertia")
        if inertia is None:
            continue
        six = [_number(inertia, k)
               for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")]
        if None in six:
            continue
        ixx, ixy, ixz, iyy, iyz, izz = six
        moments = np.linalg.eigvalsh(np.array(
            [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]))
        largest = float(np.max(np.abs(moments)))
        if float(moments[0]) < -INERTIA_TOLERANCE * largest:
            problems.append(
                f"Link '{name}' <inertia> has a negative principal moment "
                f"{float(moments[0]):g} (moments "
                + ", ".join(f"{float(m):g}" for m in moments)
                + "); give a tensor whose principal moments are 0 or more")
    return problems


def _mesh_refs(urdf_text: str | ET.Element) -> list[tuple[str, str]]:
    """``(link name, filename)`` of every ``<mesh>`` in the URDF."""
    root = (urdf_text if isinstance(urdf_text, ET.Element)
            else _parse(urdf_text))
    if root is None:
        return []
    refs = []
    for link in root.findall("link"):
        for mesh in link.iter("mesh"):
            refs.append((link.get("name"), mesh.get("filename") or ""))
    return refs


def texture_problems(root: ET.Element,
                     exists: Callable[[str], bool | None]) -> list[str]:
    """``<material>`` textures of ``root`` that do not resolve, as
    :func:`mesh_problems` for the meshes (``exists`` is the same)."""
    problems = []
    for material in root.iter("material"):
        for texture in material.findall("texture"):
            ref = texture.get("filename") or ""
            if ref and exists(ref) is False:
                problems.append(
                    f"Material '{material.get('name')}' texture '{ref}' is "
                    "not in the output")
    return problems


def mesh_problems(urdf_text: str | ET.Element,
                  exists: Callable[[str], bool | None]) -> list[str]:
    """Mesh references of ``urdf_text`` that do not resolve.

    Parameters
    ----------
    urdf_text : str or Element
        The URDF document, or its parsed root.
    exists : callable
        ``exists(filename)`` is True when the reference resolves, False when
        it should and does not, and None when it is external (not checked).

    Returns
    -------
    list of str
        One line per missing mesh.
    """
    problems = []
    for link, ref in _mesh_refs(urdf_text):
        if not ref:
            problems.append(f"Link '{link}' has a <mesh> with no filename")
            continue
        if exists(ref) is False:
            problems.append(
                f"Link '{link}' mesh '{ref}' is not in the output")
    return problems


def _is_external(ref: str) -> bool:
    return ("://" in ref and not ref.startswith("package://")) \
        or ref.startswith("/") or (len(ref) > 1 and ref[1] == ":")


def file_exists_resolver(urdf_path: str,
                         own_packages: Iterable[str] = ()
                         ) -> Callable[[str], bool | None]:
    """Resolve mesh references of a URDF written at ``urdf_path``.

    Parameters
    ----------
    urdf_path : str
        The URDF file.  A relative reference is resolved against its folder.
    own_packages : iterable of str
        Package names whose ``package://<name>/<path>`` references resolve to
        ``<urdf folder>/../<path>`` (the ``<pkg>/urdf/<robot>.urdf`` layout).

    Returns
    -------
    callable
        The ``exists`` argument of :func:`mesh_problems`.
    """
    urdf_dir = os.path.dirname(os.path.abspath(urdf_path))
    pkg_root = os.path.dirname(urdf_dir)
    own = set(own_packages)

    def exists(ref: str) -> bool | None:
        # normalised: `<urdf folder>/../meshes/x` resolves even before the
        # URDF folder exists (a URDF checked before it is written)
        ref = ref.replace("\\", "/")
        if ref.startswith("package://"):
            name, _, rel = ref[len("package://"):].partition("/")
            if name not in own:
                return None
            return os.path.isfile(os.path.normpath(
                os.path.join(pkg_root, *rel.split("/"))))
        if _is_external(ref):
            return None
        return os.path.isfile(os.path.normpath(
            os.path.join(urdf_dir, *ref.split("/"))))
    return exists


def archive_resolver(urdf_arc: str, members: Iterable[str]
                     ) -> Callable[[str], bool | None]:
    """Resolve mesh references of the URDF at ``urdf_arc`` in a file set.

    Parameters
    ----------
    urdf_arc : str
        The URDF's path in the set, ``<pkg>/urdf/<robot>.urdf``.
    members : iterable of str
        Every path in the set (``/``-separated, relative to the set's root).

    Returns
    -------
    callable
        The ``exists`` argument of :func:`mesh_problems`.  The package of
        ``package://<pkg>/...`` is the first component of ``urdf_arc``.
    """
    names = set(members)
    pkg = urdf_arc.split("/", 1)[0]
    urdf_dir = posixpath.dirname(urdf_arc)

    def exists(ref: str) -> bool | None:
        ref = ref.replace("\\", "/")
        if ref.startswith("package://"):
            name, _, rel = ref[len("package://"):].partition("/")
            if name != pkg:
                return None
            return posixpath.normpath(f"{pkg}/{rel}") in names
        if _is_external(ref):
            return None
        return posixpath.normpath(posixpath.join(urdf_dir, ref)) in names
    return exists


def require_valid(what: str, urdf_text: str,
                  exists: Callable[[str], bool | None],
                  model_rules: bool = False) -> None:
    """Raise :class:`OutputInvalid` unless ``urdf_text`` passes the gate.

    Parameters
    ----------
    what : str
        Names the output in the error.
    urdf_text : str
        The URDF document.
    exists : callable
        See :func:`mesh_problems`.
    model_rules : bool
        Also hold it to :func:`model_problems`: a URDF the build made, not
        one the user brought.
    """
    root = _parse(urdf_text)
    problems = structure_problems(urdf_text)
    if root is not None:
        problems += mesh_problems(root, exists)
        problems += texture_problems(root, exists)
        if model_rules:
            problems += model_problems(root)
    if problems:
        raise OutputInvalid(what, problems)


def require_valid_file(urdf_path: str,
                       own_packages: Iterable[str] = ()) -> None:
    """:func:`require_valid` for a URDF on disk (see
    :func:`file_exists_resolver`)."""
    with open(urdf_path, encoding="utf-8") as f:
        text = f.read()
    require_valid(urdf_path, text,
                  file_exists_resolver(urdf_path, own_packages))


def require_valid_files(files: list[tuple[str, bytes]]) -> None:
    """:func:`require_valid` for every ``urdf/*.urdf`` member of a file set
    (``(path, bytes)`` pairs, as the ROS package builder returns them)."""
    members = [arc for arc, _ in files]
    for arc, data in files:
        parts = arc.split("/")
        if len(parts) == 3 and parts[1] == "urdf" and arc.endswith(".urdf"):
            require_valid(arc, data.decode("utf-8"),
                          archive_resolver(arc, members))


# what installs MuJoCo: the ``sim`` extra of pyproject.toml
MUJOCO_INSTALL = "pip install 'sw2robot[sim]'"


def mujoco_module():
    """The ``mujoco`` module, or None when it is not installed.

    The one place that decides whether the MuJoCo steps of an export (the
    load check here, the thin-mesh correction of
    :mod:`sw2robot.exporter.mjcf_export`) can run.
    """
    try:
        import mujoco
    except ImportError:
        return None
    return mujoco


def mujoco_unchecked_line(what: str) -> str:
    """The line an export says, once, when MuJoCo is not installed."""
    return (f"WARN: {what} was not checked with MuJoCo and its thin meshes "
            f"were not adjusted: MuJoCo is not installed ({MUJOCO_INSTALL}); "
            "MuJoCo may refuse to load it")


def mjcf_problems(mjcf_path: str) -> list[str] | None:
    """Why MuJoCo refuses to load the MJCF at ``mjcf_path``.

    Parameters
    ----------
    mjcf_path : str
        The model file; its assets are resolved as MuJoCo resolves them.

    Returns
    -------
    list of str or None
        MuJoCo's error, or empty when the model loads; None when MuJoCo is
        not installed (nothing was checked).
    """
    mujoco = mujoco_module()
    if mujoco is None:
        return None
    try:
        mujoco.MjModel.from_xml_path(mjcf_path)
    except ValueError as e:
        return [str(e).strip()]
    return []


def require_loadable_mjcf(mjcf_path: str, what: str | None = None) -> bool:
    """Raise :class:`OutputInvalid` unless MuJoCo loads ``mjcf_path``.

    Parameters
    ----------
    mjcf_path : str
    what : str, optional
        Names the output in the error and the console line (a package
        member staged in a temporary folder); ``mjcf_path`` by default.

    Returns
    -------
    bool
        False when MuJoCo is not installed: the model was not checked.  The
        caller says so (:func:`mujoco_unchecked_line`), once per export.
    """
    what = what or mjcf_path
    problems = mjcf_problems(mjcf_path)
    if problems is None:
        return False
    if problems:
        raise OutputInvalid(what, problems, kind="MJCF")
    return True
