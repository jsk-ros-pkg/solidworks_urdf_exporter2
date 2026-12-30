"""Read what a package folder holds: its URDF, links, masses, notes and colours."""
import json
import logging
import os
import posixpath
import re
import urllib.parse

from sw2robot.exporter import sectioncfg
from sw2robot.exporter.names import (
    config_link_index,
    config_link_keys,
    package_names,
    served_link_index,
    served_urdf_path,
)
from sw2robot.exporter.package_file import (
    PackageFileError,
)
from sw2robot.exporter.sectioncfg import colors_map, frame_only_set

from .commit import (
    JointsYamlRefused,
)
from .yamldoc import (
    _read_cfg,
    _yaml_config,
)

logger = logging.getLogger(__name__)


def _graph_origin(pkg_dir):
    """``(source CAD file, configuration)`` this package was extracted from.

    The file is None unless it is still reachable -- that is what a re-extract
    would re-open, so an unreachable one must not offer the choice.  The
    configuration is None on packages from before it was recorded; re-extracting
    those falls back to the file's saved-active one, as they were built."""
    try:
        with open(os.path.join(pkg_dir or "", "graph.json"),
                  encoding="utf-8") as f:
            g = json.load(f)
        src, cfg = g.get("source_assembly"), g.get("configuration")
    except (OSError, ValueError, TypeError):
        return None, None
    return (src if src and os.path.isfile(src) else None), cfg


# the sidecar mesh.py writes next to the meshes, recording which
# (part file, configuration) produced each one
_MESH_MANIFEST = "cache_manifest.json"


def _clear_mesh_cache(pkg_dir):
    """Invalidate the package's mesh cache; return (meshes invalidated, bytes).

    It does NOT delete the meshes -- it deletes only
    ``meshes/cache_manifest.json``, the record of which (part, configuration)
    each mesh came from.  Without a record a mesh is of unknown configuration,
    which ``mesh._cache_holds_config`` refuses to reuse, so the next extract
    re-exports every one of them from SolidWorks -- the whole point of the
    button -- while the existing meshes stay on disk.

    That difference matters: the re-extract can fail (SolidWorks busy, the
    assembly's references unresolvable), and deleting first would leave the
    user with a package that renders nothing and no way back.  This way a
    failed re-extract costs time, not data.

    graph.json (the extraction result) and <name>.joints.yaml (the user's joint
    edits) are not cache and are never touched."""
    meshes = os.path.join(pkg_dir, "meshes")
    if not os.path.isdir(meshes):
        return 0, 0
    n = size = 0
    for f in os.listdir(meshes):
        p = os.path.join(meshes, f)
        if os.path.isfile(p) and f != _MESH_MANIFEST:
            try:
                size += os.path.getsize(p)
                n += 1
            except OSError:
                pass
    manifest = os.path.join(meshes, _MESH_MANIFEST)
    try:
        os.remove(manifest)
    except FileNotFoundError:
        pass                      # already invalid; the re-extract redoes them
    except OSError as e:
        logger.warning(f"[sw2robot.web] could not invalidate the mesh cache: {e!r}")
        return 0, 0
    return n, size


def _cad_robot_name(pkg_dir):
    """The robot a CAD package builds: graph.json's ``robot_name``.

    ``build`` writes that robot to ``urdf/<robot_name>.urdf`` and a variant
    of it to ``urdf/<robot_name>_<variant>.urdf``; the editor reads its
    joint config from ``<robot_name>.joints.yaml``.

    Parameters
    ----------
    pkg_dir : str
        A package directory holding graph.json.

    Returns
    -------
    str
        The robot name.

    Raises
    ------
    ValueError
        When graph.json cannot be read or names no robot.
    """
    gj = os.path.join(pkg_dir, "graph.json")
    try:
        with open(gj, encoding="utf-8") as f:
            name = json.load(f).get("robot_name")
    except (OSError, ValueError, AttributeError) as e:
        raise ValueError(f"cannot read the robot name from {gj}: {e}") from e
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{gj} names no robot (robot_name: {name!r})")
    return name


def _resolve_package(path):
    """Accept a package dir, a dir containing urdf/, or a .urdf path; return
    ``(pkg_dir, urdf_rel)`` or raise ValueError.

    A CAD package (one with graph.json) is the robot graph.json names:
    ``urdf/<robot_name>.urdf``, whichever other URDFs (build variants)
    ``urdf/`` holds, and whether or not that one has been built yet (see
    :func:`_build_missing_base_urdf`).  Its other ``.urdf`` files are
    refused (:func:`_require_cad_robot_urdf`).  Any other directory opens
    its alphabetically first URDF."""
    path = os.path.abspath(os.path.expanduser(str(path).strip().strip('"')))
    if path.lower().endswith(".urdf") and not os.path.isdir(path):
        urdf_dir = os.path.dirname(path)
        pkg = os.path.dirname(urdf_dir) \
            if os.path.basename(urdf_dir).lower() == "urdf" else urdf_dir
        rel = os.path.relpath(path, pkg).replace("\\", "/")
        if not os.path.isfile(path) and not _cad_mode(pkg):
            raise ValueError(f"not a package dir or .urdf file: {path}")
        if _cad_mode(pkg):
            # the base robot's URDF opens before it is built, as the folder
            # does (_build_missing_base_urdf)
            _require_cad_robot_urdf(pkg, rel)
            # the base robot's own path, as the folder opens it
            return pkg, posixpath.join("urdf", _cad_robot_name(pkg) + ".urdf")
        return pkg, rel
    if os.path.isdir(path):
        cad, rel = _dir_opens(path)
        if cad:
            # built or not: an extracted package before its first build
            # (_build_missing_base_urdf builds it on open)
            return path, posixpath.join("urdf", _cad_robot_name(path) + ".urdf")
        if rel is not None:
            return path, rel
        raise ValueError(f"no *.urdf under {path}")
    raise ValueError(f"not a package dir or .urdf file: {path}")


def _dir_opens(path):
    """What the directory ``path`` opens as -- the one rule for which folder
    is a package, followed both by :func:`_resolve_package` (opening it) and
    by :func:`_dir_is_package` (the Open dialog's and /api/packages' flag).

    A folder with graph.json is a CAD package, built or not; any other
    folder opens its alphabetically first ``*.urdf`` DIRECTLY in
    ``path/urdf/`` or in ``path`` itself.  No file is read: which robot a
    CAD package holds (graph.json's ``robot_name``) is asked on open only,
    so a broken graph.json is still a package and reports its error then.

    Returns
    -------
    tuple of (bool, str or None)
        ``(True, None)`` for a CAD package; ``(False, rel)`` with the
        package-relative path of the URDF a plain folder opens; ``(False,
        None)`` when the folder opens nothing.

    Raises
    ------
    OSError
        When ``path`` or its ``urdf/`` cannot be listed.
    """
    if _cad_mode(path):
        return True, None
    for sub in ("urdf", "."):
        d = os.path.normpath(os.path.join(path, sub))
        if os.path.isdir(d):
            # skip dotfiles -- e.g. the hidden .<name>.live.urdf overlay copy
            urdfs = sorted(f for f in os.listdir(d)
                           if f.lower().endswith(".urdf")
                           and not f.startswith("."))
            if urdfs:
                rel = os.path.relpath(os.path.join(d, urdfs[0]), path)
                return False, rel.replace("\\", "/")
    return False, None


def _package_variant_names(pkg_dir, urdf_rel):
    """The build variants the joint config of ``urdf_rel``'s robot defines.

    Raises
    ------
    PackageFileError
        When the joint config exists but cannot be read.
    ValueError
        When it is not a valid joint config.
    """
    from sw2robot.exporter.variant import variant_names

    yml = _joints_yaml_path(pkg_dir, urdf_rel)
    try:
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
    except FileNotFoundError:
        txt = ""
    except OSError as e:
        raise PackageFileError(yml, e) from e
    return variant_names(_yaml_config(txt))


def _require_cad_robot_urdf(pkg_dir, urdf_rel):
    """Refuse a ``.urdf`` of a CAD package that is not the robot graph.json
    names: the editor works from the graph and that robot's joint config,
    so any other file (a build variant's URDF, a stray copy) would show one
    robot and edit and export another.

    ``urdf/<robot_name>.urdf`` passes, built or not (file names compared
    the way the file system does, so case alone differs on Windows only).

    Raises
    ------
    ValueError
        For any other file; for a variant the joint config defines, the
        message gives the command and the editor steps that open it.
    """
    robot = _cad_robot_name(pkg_dir)
    base = posixpath.join("urdf", robot + ".urdf")
    if os.path.normcase(urdf_rel) == os.path.normcase(base):
        return
    full = os.path.join(pkg_dir, *urdf_rel.split("/"))
    stem = os.path.splitext(os.path.basename(urdf_rel))[0]
    if posixpath.dirname(urdf_rel) == "urdf":
        for name in _package_variant_names(pkg_dir, base):
            if os.path.normcase(stem) == os.path.normcase(f"{robot}_{name}"):
                raise ValueError(
                    f"{full} is the build variant {name!r} of robot "
                    f"{robot!r}; the editor opens it from its package: "
                    f"sw2robot-web \"{pkg_dir}\" --variant {name}  (or open "
                    f"{pkg_dir}, click 'sub-assemblies', choose variant "
                    f"{name!r}, then 'preview collapse' and 'preview robot')")
    raise ValueError(
        f"{full} is not the robot of its package: {pkg_dir} holds robot "
        f"{robot!r} (graph.json), opened as {base} or as the folder itself")


def _build_missing_base_urdf(pkg_dir, urdf_rel):
    """Build a CAD package's robot URDF when only its variants were built.

    The editor shows ``urdf_rel`` and rebuilds it on every edit, so a
    package where ``build --variant`` wrote only ``<robot>_<variant>.urdf``
    gets its robot built from its joint config before it is opened.

    Parameters
    ----------
    pkg_dir, urdf_rel : str
        :func:`_resolve_package`'s result.

    Returns
    -------
    bool
        True when the URDF was built, False when there was nothing to do
        (it exists, or the package has no CAD graph to build from).

    Raises
    ------
    ValueError
        When the build fails or does not write ``urdf_rel``.
    """
    full = os.path.join(pkg_dir, *urdf_rel.split("/"))
    if os.path.isfile(full) or not _cad_mode(pkg_dir):
        return False
    from sw2robot.exporter.export import build

    print(f"[sw2robot.web] {urdf_rel} has not been built; building it from "
          "graph.json")
    try:
        # the build uses the package's own joints.yaml (package_config)
        build(pkg_dir, check_geometry=False)
    except Exception as e:
        raise ValueError(f"could not build {full}: {e}") from e
    if not os.path.isfile(full):
        raise ValueError(f"the build of {pkg_dir} did not write {full}")
    return True


def _dir_is_package(path):
    """True when the folder ``path`` is a package -- :func:`_dir_opens`
    decides, as it does for :func:`_resolve_package`: a CAD package
    (graph.json, built or not), or a ``*.urdf`` DIRECTLY in ``path/urdf/``
    or in ``path`` itself.  A bare ``urdf/`` subdirectory is not enough --
    CAD folders often carry an unrelated ``urdf/`` tree, and flagging them
    as packages makes the file browser open them instead of navigating.

    Reads no file, so listing a folder of large extracted packages does
    not parse their graphs."""
    if not os.path.isdir(path):
        return False
    try:
        cad, rel = _dir_opens(path)
    except OSError:
        # a folder that cannot be listed (no permission; on Windows e.g.
        # System Volume Information in every drive's root) is not known to
        # be a package.  The caller lists it as a folder to navigate into,
        # and entering it reports this error (GET /api/fs), so answering
        # here must not stop the listing of its parent.
        return False
    return cad or rel is not None


def _cad_mode(pkg_dir):
    """True when the package has a CAD graph (the joints.yaml + build() path);
    False for a plain URDF opened directly (the overlay path)."""
    return bool(pkg_dir) and os.path.exists(os.path.join(pkg_dir, "graph.json"))


# --- reading a package file: "missing" is not "broken" ----------------------
def _load_graph(pkg_dir):
    """The package's CAD graph (graph.json); None when there is no package or
    no graph.json.  The one place the editor reads it as a whole and tells a
    missing graph from a broken one.

    Raises
    ------
    PackageFileError
        The file exists but cannot be read or is not a valid graph.
    """
    if not pkg_dir:
        return None
    from sw2robot.exporter.state import GraphState
    gj = os.path.join(pkg_dir, "graph.json")
    try:
        return GraphState.load(gj)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise PackageFileError(gj, e) from e


def _joints_yaml_path(pkg_dir, urdf_rel):
    """The package's ``<robot>.joints.yaml`` path, None without a package."""
    if not pkg_dir or not urdf_rel:
        return None
    name = os.path.splitext(os.path.basename(urdf_rel))[0]
    return os.path.join(pkg_dir, name + ".joints.yaml")


def _joint_cfg_of_text(txt, where="joints.yaml"):
    """The joint config held by ``txt`` (``{}`` for an empty one).

    Raises
    ------
    ConfigError
        The text is not valid YAML, repeats a key, or is not a mapping; the
        message names ``where``.
    """
    import yaml

    from sw2robot.exporter import jointcfg as _jointcfg
    try:
        cfg = _jointcfg.loads(txt or "")
    except (yaml.YAMLError, _jointcfg.ConfigError) as e:
        raise _jointcfg.ConfigError(f"{where} cannot be read: {e}") from e
    if not isinstance(cfg, dict):
        raise _jointcfg.ConfigError(
            f"{where} cannot be read: it holds a {type(cfg).__name__}, "
            "not a mapping")
    return cfg


def _load_joint_cfg(pkg_dir, urdf_rel):
    """The package's joint config; ``{}`` when there is no package or no
    joints.yaml.  The one place the readers below load it from.

    Raises
    ------
    ConfigError
        The file exists but cannot be read or is invalid (names the path).
    """
    yml = _joints_yaml_path(pkg_dir, urdf_rel)
    if yml is None:
        return {}
    try:
        with open(yml, encoding="utf-8") as f:
            txt = f.read()
    except FileNotFoundError:
        return {}
    except OSError as e:
        from sw2robot.exporter import jointcfg as _jointcfg
        raise _jointcfg.ConfigError(f"{yml} cannot be read: {e}") from e
    return _joint_cfg_of_text(txt, yml)


def _load_urdf_root(pkg_dir, urdf_rel, comments=False):
    """The root element of the package's built URDF; None when there is no
    package or no such file.  ``comments`` keeps the XML comments (the
    build's notes live there).

    Raises
    ------
    PackageFileError
        The file exists but cannot be read or parsed.
    """
    import xml.etree.ElementTree as ET
    if not pkg_dir or not urdf_rel:
        return None
    path = os.path.join(pkg_dir, urdf_rel)
    parser = (ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
              if comments else None)
    try:
        return ET.parse(path, parser=parser).getroot()
    except FileNotFoundError:
        return None
    except (OSError, ET.ParseError) as e:
        raise PackageFileError(path, e) from e


def _refuse_shapeless_with_collision(pkg_dir, urdf_rel, txt, keys, which):
    """Refuse to make the links ``keys`` ``which`` (``frame_only`` or
    ``mass_only``) when a ``collision:`` entry names one: such a link has
    no geometry, and the build refuses a collision for it.

    Parameters
    ----------
    pkg_dir, urdf_rel : str
        The package and its served URDF.
    txt : str
        joints.yaml as it is now.
    keys : iterable of str
        The links' keys.
    which : str
        The setting, for the message.

    Raises
    ------
    JointsYamlRefused
        A ``collision:`` entry names one of ``keys``; nothing is written.
    """
    from sw2robot.exporter.state import GraphState

    cfg = _read_cfg(txt)
    if not cfg.get("collision"):
        return
    graph = GraphState.load(os.path.join(pkg_dir, "graph.json"))
    index = config_link_index(pkg_dir, urdf_rel, graph.components)
    busy = sorted(set(keys) & config_link_keys(index, cfg, ("collision",)))
    if busy:
        raise JointsYamlRefused([
            f"collision: link {k!r} has a collision: entry, and {which} "
            f"drops its geometry; remove the collision: entry first"
            for k in busy])


def _read_frame_only(pkg_dir, urdf_rel):
    """The component names listed under ``frame_only:`` in the package's
    joints.yaml; empty set when there is no package/config/block."""
    cfg = _load_joint_cfg(pkg_dir, urdf_rel)
    return frame_only_set(cfg)


def _read_colors(pkg_dir, urdf_rel):
    """``{component link name -> '#RRGGBB'}`` from the package's joints.yaml
    ``colors:`` block; empty when there is no package/config/block."""
    return colors_map(_load_joint_cfg(pkg_dir, urdf_rel))


def _viewer_colors(pkg_dir, urdf_rel):
    """``{URDF link name -> '#RRGGBB'}``: the ``colors:`` block resolved to
    the links it means (see :class:`~sw2robot.exporter.linkref.LinkIndex`)
    and keyed by the name the viewer shows them under.  An entry naming no
    single link is left out, as the export leaves it out; the build reports
    it.  Without a built URDF, the block as stored."""
    raw = _read_colors(pkg_dir, urdf_rel)
    index = (served_link_index(pkg_dir, served_urdf_path(pkg_dir, urdf_rel))
             if raw else None)
    if index is None:
        return raw
    by_key = index.resolve_map(raw, "colors", report=None)
    return {name: by_key[key] for name, key in index.outputs().items()
            if key in by_key}


# SolidWorks uses this density (kg/m^3) when a part has no material assigned, so
# a mass computed from it is a silent guess -- see _default_mass_links.
_DEFAULT_SW_DENSITY = 1000.0


def _links_without_inertial(pkg_dir, urdf_rel):
    """Names of the built URDF's links that have no ``<inertial>``."""
    root = _load_urdf_root(pkg_dir, urdf_rel)
    if root is None:
        return []
    return [link.get("name") for link in root.findall("link")
            if link.find("inertial") is None]


def _link_table(pkg_dir, urdf_rel):
    """The table of the served URDF: which components each link holds, which
    row made each joint (:mod:`sw2robot.exporter.link_table`), as its build
    wrote it, or rebuilt from graph.json and joints.yaml for a package built
    before the table existed.  Empty without a URDF or a graph.json.

    Parameters
    ----------
    pkg_dir, urdf_rel : str
        The package and its served URDF.

    Returns
    -------
    dict
    """
    from sw2robot.exporter.link_table import package_table

    if not pkg_dir or not urdf_rel:
        return {}
    return package_table(pkg_dir, served_urdf_path(pkg_dir, urdf_rel)) or {}


def _link_mirror_signs(pkg_dir, urdf_rel):
    """``{URDF link name: per-axis signs}`` of the links ``mirror_limbs:``
    generated, as the build recorded them in the served URDF's table
    (:func:`_link_table`): the reflection of the source's link frame into
    the copy's, which a source's ``inertial:`` entry reaches the copy by
    (:func:`~sw2robot.exporter.link_settings.effective_link_settings`)."""
    return {name: tuple(entry["mirror_signs"])
            for name, entry in (_link_table(pkg_dir, urdf_rel).get("links")
                                or {}).items()
            if entry.get("mirror_signs")}


def _link_nodes(pkg_dir, urdf_rel, graph):
    """``{URDF link name: (key, instance nodes)}`` of the served URDF's
    links, as its table (:func:`_link_table`) says; the nodes are the CAD
    components the link holds, its own first and then the parts folded
    into it (an SW2URDF add-in link of several parts), empty for a link no
    component of ``graph`` is behind (generated by ``mirror_limbs:``, a
    frame or a port).

    Parameters
    ----------
    pkg_dir, urdf_rel : str
        The package and its served URDF.
    graph : GraphState

    Returns
    -------
    dict
    """
    return _table_nodes(_link_table(pkg_dir, urdf_rel), graph)


def _table_nodes(table, graph):
    """``{URDF link name: (key, instance nodes)}`` as the link table
    ``table`` says (see :func:`_link_nodes`)."""
    from sw2robot.exporter.instance_tree import InstanceTree

    tree = InstanceTree(graph)
    out = {}
    for name, entry in ((table or {}).get("links") or {}).items():
        paths = entry.get("components") or []
        nodes = [tree.find(p) for p in paths]
        if not nodes or nodes[0] is None:
            nodes = []
        out[name] = (entry.get("key") or name,
                     [n for n in nodes if n is not None])
    return out


def _default_mass_links(pkg_dir, urdf_rel, view=None):
    """Link names whose mass looks like an unreviewed SolidWorks *default*.

    A part with no material assigned still gets a mass from SolidWorks' default
    density (~1000 kg/m^3), which then flows into the URDF labelled as an exact
    value -- a silent error.  A link is flagged when its material is unset OR its
    density is the SW default, UNLESS the user has resolved it: a per-link mass
    (`masses:`) or density (`densities:`) override, a manual SolidWorks mass
    override (``sw_mass_overridden``), or an explicit acknowledgement
    (`mass_reviewed:`).  A mirror copy that already took its source part's mass
    properties (``mass_inherited_from``) is resolved too -- its material really
    is unset, but the weight it carries is the source's real one, not a
    default.  A sub-assembly link never carries a material of its own -- its
    SolidWorks mass is the sum of its parts' -- so it is judged by those parts
    (recursively) when their extract is available.  Returns an empty set for a
    non-CAD / missing package.

    ``view`` is ``(root, table)`` of another URDF of the package than the
    built one (a variant's preview, rendered in memory): its links are
    judged instead, by the same rule.  The config's overrides are the
    package's either way."""
    if not pkg_dir or not urdf_rel:
        return set()
    gs = _load_graph(pkg_dir)
    if gs is None:
        return set()
    cfg = _load_joint_cfg(pkg_dir, urdf_rel)
    # override / acknowledgement keys name a link as any per-link key does
    settled = config_link_keys(
        config_link_index(pkg_dir, urdf_rel, gs.components), cfg,
        ("densities", "masses", "inertial", "mass_reviewed"))

    def _resolved(c):
        if getattr(c, "mass_inherited_from", None):
            return True
        return bool(getattr(c, "sw_mass_overridden", False))

    # a link generated by `mirror_limbs:` has no component here at all, so it can
    # never be flagged -- but say so explicitly rather than leaving it to the
    # fact that the loop below only walks gs.components

    def _default_mass(node):
        c = node.record
        if node.is_subassembly:
            # default only if one of its parts is (config overrides name URDF
            # links, so inside a collapsed sub-assembly only the SolidWorks-side
            # resolutions apply).  Internals that were not extracted -- or a
            # cyclic reference -- cannot be judged, so they stay flagged.
            if node.subgraph is None or not node.children:
                return True
            return any(
                _default_mass(p) for p in node.children
                if not (getattr(p.record, "mass_inherited_from", None)
                        or getattr(p.record, "sw_mass_overridden", False)))
        material_unset = not c.material
        density_default = (c.density is not None
                           and abs(c.density - _DEFAULT_SW_DENSITY) < 1.0)
        return material_unset or density_default

    # only links are reviewed, each by the components the build made it of
    # (its table): an SW2URDF add-in link of several parts is flagged when
    # one of them has a default mass, unless the link, or that part under
    # its own name, is resolved.  A link without an <inertial>
    # (frame-only) carries no mass to review
    if view is None:
        massless = set(_links_without_inertial(pkg_dir, urdf_rel))
        link_nodes = _link_nodes(pkg_dir, urdf_rel, gs)
    else:
        root, table = view
        massless = {ln.get("name") for ln in root.findall("link")
                    if ln.find("inertial") is None}
        link_nodes = _table_nodes(table, gs)
    flagged = set()
    for name, (key, nodes) in link_nodes.items():
        if not nodes or name in massless or key in settled:
            continue
        if any(_default_mass(node) for i, node in enumerate(nodes)
               if not _resolved(node.record)
               and (i == 0 or node.record.link_name not in settled)):
            flagged.add(key)
    return flagged


def _default_mass_names(pkg_dir, urdf_rel, keys, table=None):
    """``keys`` (as :func:`_default_mass_links` returns them) under the names
    the built URDF gives their links, sorted: a renamed link is listed as the
    row the user sees, not by its key.  A key with no URDF name stays itself.
    With the link ``table`` of another URDF, the names are that URDF's."""
    if table is not None:
        names = {e.get("key") or n: n
                 for n, e in (table.get("links") or {}).items()}
        return sorted(names.get(k, k) for k in keys)
    index = served_link_index(pkg_dir, served_urdf_path(pkg_dir, urdf_rel)) \
        if keys else None
    names = ({key: name for name, key in index.outputs().items()}
             if index is not None else {})
    return sorted(names.get(k, k) for k in keys)


def _urdf_link_names(pkg_dir, urdf_rel):
    """Every ``<link name=...>`` in the built URDF, in document order.

    ``_urdf_link_masses`` only reports links that HAVE an ``<inertial>``, so a
    frame-only link would vanish from the editor's per-link metadata (and with
    it the checkbox that turns it back on).  Empty without a built URDF."""
    root = _load_urdf_root(pkg_dir, urdf_rel)
    if root is None:
        return []
    return [ln.get("name") for ln in root.findall("link") if ln.get("name")]


def _urdf_link_masses(pkg_dir, urdf_rel):
    """``{link name -> mass (kg)}`` parsed from the built URDF's ``<inertial>``.

    This is the *actual* mass each link carries in the output (after SW-native /
    density / target-mass resolution), so the editor can show the true value
    rather than the raw CAD estimate.  Empty without a built URDF."""
    root = _load_urdf_root(pkg_dir, urdf_rel)
    if root is None:
        return {}
    return _root_link_masses(root)


def _root_link_masses(root):
    """``{link name -> mass (kg)}`` of the parsed URDF ``root``'s
    ``<inertial>`` (see :func:`_urdf_link_masses`)."""
    out = {}
    for ln in root.findall("link"):
        mass = ln.find("inertial/mass")
        if mass is None:
            continue
        try:
            out[ln.get("name")] = float(mass.get("value"))
        except (TypeError, ValueError):
            pass
    return out


def _urdf_link_inertials(pkg_dir, urdf_rel):
    """``{link name -> {'com': [x, y, z], 'ixx': .., ... 'izz': ..}}`` from
    the built URDF's ``<inertial>``: what the mass editor shows next to a
    link's ``inertial:`` fields.  Empty without a built URDF."""
    root = _load_urdf_root(pkg_dir, urdf_rel)
    if root is None:
        return {}
    out = {}
    for ln in root.findall("link"):
        el = ln.find("inertial")
        if el is None:
            continue
        try:
            origin = el.find("origin")
            com = [float(v) for v in (origin.get("xyz") if origin is not None
                                      else "0 0 0").split()]
            tensor = el.find("inertia")
            out[ln.get("name")] = {
                "com": com, **{k: float(tensor.get(k, 0.0)) for k in
                               ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}}
        except (AttributeError, TypeError, ValueError):
            continue
    return out


def _config_inertial_entries(index, cfg):
    """``{link key: entry}`` of the joint config's ``inertial:`` section,
    resolved as the build resolves it; an entry that is not a mapping is
    left out."""
    raw = sectioncfg.link_map(cfg, sectioncfg.INERTIAL)
    return {key: value for key, value
            in index.resolve_map(raw, "inertial", report=None).items()
            if isinstance(value, dict)}


def _urdf_link_mesh_bytes(pkg_dir, urdf_rel):
    """On-disk size of each link's ``<visual>`` mesh files, from the built URDF.

    Returns ``({link name -> bytes}, [links with an unresolvable mesh])``.  This
    is the load / package-size cost of a link, which the viewer cannot see:
    the same triangles weigh several times more as text COLLADA than as GLB.
    A link any of whose visual meshes cannot be found is reported in the second
    list and left OUT of the sizes, rather than given a partial number that
    would rank it lighter than it is.  ``<collision>`` meshes are not counted.
    Both empty without a built URDF.
    """
    root = _load_urdf_root(pkg_dir, urdf_rel)
    if root is None:
        return {}, []
    return _root_link_mesh_bytes(pkg_dir, urdf_rel, root)


def _root_link_mesh_bytes(pkg_dir, urdf_rel, root):
    """:func:`_urdf_link_mesh_bytes` of the parsed URDF ``root``, served as
    ``urdf_rel`` (its relative mesh paths resolve from there)."""
    from ..package_uri import resolve_package_uri
    path = os.path.join(pkg_dir, urdf_rel)
    urdf_dir = os.path.dirname(path)
    sizes, missing = {}, []
    for ln in root.findall("link"):
        name = ln.get("name")
        total, ok, any_mesh = 0, True, False
        for mesh in ln.findall("visual/geometry/mesh"):
            any_mesh = True
            fn = mesh.get("filename") or ""
            if fn.startswith("package://"):
                local = resolve_package_uri(fn, pkg_dir)
            elif fn.startswith("file://"):
                from urllib.request import url2pathname
                local = url2pathname(urllib.parse.urlsplit(fn).path)
            else:
                local = os.path.join(urdf_dir, fn) if fn else None
            if not local or not os.path.isfile(local):
                ok = False
                continue
            total += os.path.getsize(local)
        if not any_mesh:
            continue
        if ok:
            sizes[name] = total
        else:
            missing.append(name)
    return sizes, missing


# Why a joint came out the way it did, and whether the user should check it.
# The classifier's reason is emitted as a `<!-- sw2robot-note: ... -->` comment
# inside each <joint> (exporter/urdf_writer) and as a trailing comment on the
# `type:` line of joints.yaml (exporter/jointcfg.write_template).  The URDF is
# the live copy -- every build rewrites it -- while the yaml template is only
# written when the build has no --config, so its notes freeze once a package is
# configured.  Changing either format silently empties the parser below, so the
# two must move together.  A YAML round-trip is not an option: every reader
# here is yaml.safe_load, which drops comments, and ruamel is not a dependency.
_JOINT_NOTE_RE = re.compile(
    r"(?m)^\s*child:\s*(\S+)\s*$\n"
    r"\s*type:\s*(\S+)[^\n#]*#\s*(.*)$")


# Reasons worth a second pair of eyes, worst first: (substring, why).
# Everything else the classifier can say -- a clean 1-DOF rotation, an
# author-drawn reference axis, a type the config set deliberately -- is a
# statement, not a guess, and is deliberately NOT flagged.
_JOINT_ATTENTION = (
    ("under-constrained",
     "the mates leave motion the classifier could not name; welded shut"),
    ("fastener welded fixed",
     "welded because the part NAME looks like hardware"),
    ("some mates unmodelled",
     "a mate type the classifier cannot model was ignored"),
    ("mirror", "copied from a mirrored twin"),
)


def _classify_note(note):
    note = (note or "").strip()
    if not note:
        return None
    why = next((msg for key, msg in _JOINT_ATTENTION if key in note), None)
    return {"note": note, "attention": why}


def _joint_notes_from_urdf(pkg_dir, urdf_rel):
    """``{child link -> {"note", "attention"}}`` from the built URDF."""
    root = _load_urdf_root(pkg_dir, urdf_rel, comments=True)
    if root is None:
        return {}
    out = {}
    for j in root.findall("joint"):
        child = j.find("child")
        if child is None or not child.get("link"):
            continue
        for node in j:
            if not callable(node.tag):          # comments have a callable tag
                continue
            text = (node.text or "").strip()
            if text.startswith("sw2robot-note:"):
                rec = _classify_note(text.split(":", 1)[1])
                if rec:
                    out[child.get("link")] = rec
    return out


def _joint_drives_from_urdf(pkg_dir, urdf_rel):
    """``{child link -> {"drive", "why"}}``: how likely a motor turns each
    movable joint, from the ``<!-- sw2robot-drive: class; reason -->``
    comment the build writes (exporter.model.review_joint_drives).  Empty for
    a URDF built before it existed."""
    root = _load_urdf_root(pkg_dir, urdf_rel, comments=True)
    if root is None:
        return {}
    out = {}
    for j in root.findall("joint"):
        child = j.find("child")
        if child is None or not child.get("link"):
            continue
        for node in j:
            text = (node.text or "").strip() if callable(node.tag) else ""
            if text.startswith("sw2robot-drive:"):
                drive, _, why = text.split(":", 1)[1].partition(";")
                out[child.get("link")] = {"drive": drive.strip(),
                                          "why": why.strip()}
    return out


def _joint_reviewed_ids(yml_txt):
    """The joint ids ``joint_reviewed:`` lists.

    An entry is a joint id; an older editor wrote the child component,
    which still resolves to the one row with that child.

    Parameters
    ----------
    yml_txt : str

    Returns
    -------
    dict
        ``{joint id: [entries naming it]}``.
    """
    cfg = _joint_cfg_of_text(yml_txt)
    entries = cfg.get("joint_reviewed")
    if not isinstance(entries, list):
        return {}
    index = package_names(yml_txt).joint_index
    out = {}
    for e in entries:
        key = index.resolve(str(e), by_child=True)[0] or str(e)
        out.setdefault(key, []).append(e)
    return out


def _joint_notes(yml_txt):
    """The joints.yaml copy -- the fallback for packages built before the
    note was written into the URDF."""
    out = {}
    for child, _jtype, note in _JOINT_NOTE_RE.findall(yml_txt or ""):
        rec = _classify_note(note)
        if rec:
            out[child] = rec
    return out


def _read_mirror_limbs(pkg_dir, urdf_rel):
    """The joints.yaml ``mirror_limbs:`` entries, or ``[]``.

    Only well-formed entries are returned: the client uses ``root`` to decide
    which link already generates a limb, and a malformed entry would make it
    offer to "undo" something it cannot find.
    """
    specs = _load_joint_cfg(pkg_dir, urdf_rel).get("mirror_limbs") or []
    if not isinstance(specs, list):
        return []
    return [s for s in specs if isinstance(s, dict) and s.get("root")]


def _link_mirror_sources(pkg_dir, urdf_rel):
    """``{link name -> the link it was mirrored from}`` from the built URDF.

    A link generated by ``mirror_limbs:`` exists only in the build -- there is no
    graph.json component behind it -- so every per-link lookup in this file
    (material, SolidWorks name, default-mass flag) comes back empty for it and it
    renders as a broken extraction.  The URDF's own provenance comment is where
    that fact survives; see urdf_writer._provenance_comment.  Empty without a built
    URDF.
    """
    root = _load_urdf_root(pkg_dir, urdf_rel, comments=True)
    if root is None:
        return {}
    out = {}
    for link in root.findall("link"):
        for node in link:
            if not callable(node.tag):          # comments have a callable tag
                continue
            m = re.search(r'mirrored_from="([^"]*)"', node.text or "")
            if m and link.get("name"):
                out[link.get("name")] = m.group(1)
    return out


def _urdf_child_joint_types(pkg_dir, urdf_rel):
    """``{child link name -> parent joint type}`` from the built URDF, so the
    mass editor can offer mass-only only on a fixed child without needing the
    client's live robot.  Empty without a built URDF."""
    root = _load_urdf_root(pkg_dir, urdf_rel)
    if root is None:
        return {}
    out = {}
    for j in root.findall("joint"):
        child = j.find("child")
        if child is not None and child.get("link"):
            out[child.get("link")] = j.get("type")
    return out


def _parse_urdf(pkg_dir, urdf_rel):
    """Parse the served URDF via the editor's one canonical parser
    (``parse_urdf_content``) -- the same code path ``core.load_module`` uses --
    so link/joint listing and root-link detection don't drift between the
    server and the rest of the editor.  Returns the parsed dict, or None when
    there is no such file; raises :class:`PackageFileError` when there is one
    that cannot be read or parsed."""
    from skrobot.urdf.ros_config import parse_urdf_content
    path = os.path.join(pkg_dir, urdf_rel)
    try:
        with open(path, encoding="utf-8") as f:
            txt = f.read()
    except FileNotFoundError:
        return None
    except OSError as e:
        raise PackageFileError(path, e) from e
    try:
        return parse_urdf_content(txt)
    except Exception as e:      # the parser raises whatever the XML trips
        raise PackageFileError(path, e) from e


def _urdf_names(pkg_dir, urdf_rel, tag):
    """Current ``<link>``/``<joint>`` names in the served URDF (the source of
    truth for what's on screen), for the rename collision check + root detect."""
    parsed = _parse_urdf(pkg_dir, urdf_rel)
    if parsed is None:
        return []
    return [e["name"] for e in parsed["links" if tag == "link" else "joints"]]


def _urdf_root_link(pkg_dir, urdf_rel):
    """The root link name (the link that is never a joint's child)."""
    parsed = _parse_urdf(pkg_dir, urdf_rel)
    return parsed["root_link"] if parsed else None


def _list_packages(root):
    out = []
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root), key=str.lower):
        d = os.path.join(root, name)
        # the same flag as the Open dialog's; what it holds is read on open
        if _dir_is_package(d):
            out.append({"name": name, "path": os.path.abspath(d)})
    return out


def _urdf_view_tables(pkg_dir, urdf_rel, served_rel, urdf_text, model):
    """The per-link tables the editor's views (mass total, heat map) read,
    of a URDF of the package other than the built one -- a variant's
    preview, rendered in memory as ``urdf_text`` from ``model`` and served
    as ``served_rel`` -- by the rules ``/api/components`` gives the built
    URDF ``urdf_rel``'s (whose config the overrides come from).

    Returns
    -------
    dict
        ``urdf_masses``, ``urdf_mesh_bytes``, ``urdf_mesh_missing`` and
        ``default_mass_links``, as ``/api/components`` names them.
    """
    import xml.etree.ElementTree as ET

    from sw2robot.exporter.link_table import link_table

    root = ET.fromstring(urdf_text)
    table = link_table(model, urdf_text)
    mesh_bytes, mesh_missing = _root_link_mesh_bytes(pkg_dir, served_rel,
                                                     root)
    flagged = _default_mass_links(pkg_dir, urdf_rel, view=(root, table))
    return {"urdf_masses": _root_link_masses(root),
            "urdf_mesh_bytes": mesh_bytes,
            "urdf_mesh_missing": mesh_missing,
            "default_mass_links": _default_mass_names(
                pkg_dir, urdf_rel, flagged, table=table)}
