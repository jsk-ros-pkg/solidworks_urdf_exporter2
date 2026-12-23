"""Read what a package folder holds: its URDF, links, masses, notes and colours."""
import contextlib
import json
import os
import posixpath
import re
import urllib.parse

from sw2robot.exporter.names import (
    config_link_index,
    config_link_keys,
    package_names,
    served_link_index,
    served_urdf_path,
)

from .commit import (
    JointsYamlRefused,
)
from .yamldoc import (
    _read_cfg,
)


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
        print(f"[sw2robot.web] could not invalidate the mesh cache: {e!r}")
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
    :func:`_build_missing_base_urdf`).  Any other directory opens its
    alphabetically first URDF."""
    path = os.path.abspath(os.path.expanduser(str(path).strip().strip('"')))
    if os.path.isfile(path) and path.lower().endswith(".urdf"):
        urdf_dir = os.path.dirname(path)
        pkg = os.path.dirname(urdf_dir) \
            if os.path.basename(urdf_dir).lower() == "urdf" else urdf_dir
        return pkg, os.path.relpath(path, pkg).replace("\\", "/")
    if os.path.isdir(path):
        for sub in ("urdf", "."):
            d = os.path.normpath(os.path.join(path, sub))
            if os.path.isdir(d):
                # skip dotfiles -- e.g. the hidden .<name>.live.urdf overlay copy
                urdfs = sorted(f for f in os.listdir(d)
                               if f.lower().endswith(".urdf")
                               and not f.startswith("."))
                if urdfs:
                    if _cad_mode(path):
                        return path, posixpath.join(
                            "urdf", _cad_robot_name(path) + ".urdf")
                    rel = os.path.relpath(os.path.join(d, urdfs[0]), path)
                    return path, rel.replace("\\", "/")
        raise ValueError(f"no *.urdf under {path}")
    raise ValueError(f"not a package dir or .urdf file: {path}")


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

    stem = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, stem + ".joints.yaml")
    config = yml if os.path.exists(yml) else None
    print(f"[sw2robot.web] {urdf_rel} has not been built; building it from "
          f"graph.json{' and ' + yml if config else ''}")
    try:
        build(pkg_dir, config_path=config, check_geometry=False)
    except Exception as e:
        raise ValueError(f"could not build {full}: {e}") from e
    if not os.path.isfile(full):
        raise ValueError(f"the build of {pkg_dir} did not write {full}")
    return True


def _dir_is_package(path):
    """True when :func:`_resolve_package` would open ``path``: a ``*.urdf``
    sits DIRECTLY in ``path/urdf/`` or in ``path`` itself.  A bare ``urdf/``
    subdirectory is not enough -- CAD folders often carry an unrelated
    ``urdf/`` tree (e.g. an old export one level deeper), and flagging them
    as packages makes the file browser open them instead of navigating."""
    for sub in ("urdf", "."):
        d = os.path.normpath(os.path.join(path, sub))
        try:
            names = os.listdir(d)
        except OSError:
            continue
        if any(n.lower().endswith(".urdf") and not n.startswith(".")
               for n in names):
            return True
    return False


def _cad_mode(pkg_dir):
    """True when the package has a CAD graph (the joints.yaml + build() path);
    False for a plain URDF opened directly (the overlay path)."""
    return bool(pkg_dir) and os.path.exists(os.path.join(pkg_dir, "graph.json"))


# --- joint/link rename overlay (joints.yaml link_names / joint_names) --------
_VALID_NAME = re.compile(r"^[A-Za-z_][0-9A-Za-z_]*$")


def _link_components(graph, cfg, pkg_dir=None):
    """The components the build makes links of: the graph's top-level ones
    plus the parts of every sub-assembly it expands, each keyed by its
    ``link_name`` (the key a URDF link is stamped with).

    Parameters
    ----------
    graph : GraphState
    cfg : dict
        The joint config (its ``exclude:`` / ``expand:`` / ``no_expand:``).
    pkg_dir : str, optional
        The package, whose meshes decide what the build decides from them
        (a copy mated through another feature of its part keeps its pose).

    Returns
    -------
    list of Component
        Top-level components first; an expanded part follows them.
    """
    import io

    from sw2robot.exporter import model as _M

    with contextlib.redirect_stdout(io.StringIO()):
        built, _adjacency, _ground = _M.from_graph(
            graph, exclude=list(cfg.get("exclude") or []),
            expand=cfg.get("expand"), no_expand=cfg.get("no_expand"),
            pkg_dir=pkg_dir)
    seen = {c.link_name for c in graph.components}
    return list(graph.components) + [c for c in built
                                      if c.link_name not in seen]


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
    if not pkg_dir or not urdf_rel:
        return set()
    name = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, name + ".joints.yaml")
    if not os.path.exists(yml):
        return set()
    try:
        from sw2robot.exporter import jointcfg as _jointcfg
        with open(yml, encoding="utf-8") as f:
            cfg = _jointcfg.loads(f.read()) or {}
    except Exception:
        return set()
    return {str(x) for x in (cfg.get("frame_only") or [])}


def _read_colors(pkg_dir, urdf_rel):
    """``{component link name -> '#RRGGBB'}`` from the package's joints.yaml
    ``colors:`` block; empty when there is no package/config/block."""
    if not pkg_dir or not urdf_rel:
        return {}
    name = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, name + ".joints.yaml")
    if not os.path.exists(yml):
        return {}
    from sw2robot.exporter import jointcfg as _jointcfg
    try:
        cfg = _jointcfg.loads(open(yml, encoding="utf-8").read()) or {}
    except Exception:
        return {}
    colors = cfg.get("colors")
    return colors if isinstance(colors, dict) else {}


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
    import xml.etree.ElementTree as ET

    try:
        root = ET.parse(os.path.join(pkg_dir, urdf_rel)).getroot()
    except (OSError, ET.ParseError):
        return []
    return [link.get("name") for link in root.findall("link")
            if link.find("inertial") is None]


def _link_component_keys(pkg_dir, urdf_rel):
    """``{component key: [URDF link keys]}`` of the links an SW2URDF add-in
    configuration renamed (``base_link``): the build stamps each with the
    graph's key of the component it holds (``component=``).  Empty when no
    link was renamed so, or there is no URDF to read.

    Parameters
    ----------
    pkg_dir, urdf_rel : str
        The package and its served URDF.

    Returns
    -------
    dict
    """
    import xml.etree.ElementTree as ET

    from sw2robot.exporter.linkref import link_key
    from sw2robot.exporter.pbr import provenance

    path = served_urdf_path(pkg_dir, urdf_rel) if pkg_dir else None
    if not path or not os.path.isfile(path):
        return {}
    try:
        root = ET.parse(path, ET.XMLParser(
            target=ET.TreeBuilder(insert_comments=True))).getroot()
    except (OSError, ET.ParseError):
        return {}
    out = {}
    for link in root.findall("link"):
        component = provenance(link).get("component")
        if component:
            out.setdefault(component, []).append(link_key(link))
    return out


def _default_mass_links(pkg_dir, urdf_rel):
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
    non-CAD / missing package."""
    if not pkg_dir or not urdf_rel:
        return set()
    gj = os.path.join(pkg_dir, "graph.json")
    if not os.path.exists(gj):
        return set()
    from sw2robot.exporter.instance_tree import InstanceTree
    from sw2robot.exporter.state import GraphState
    try:
        gs = GraphState.load(gj)
    except Exception:
        return set()
    name = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, name + ".joints.yaml")
    cfg = {}
    if os.path.exists(yml):
        from sw2robot.exporter import jointcfg as _jointcfg
        try:
            cfg = _jointcfg.loads(open(yml, encoding="utf-8").read()) or {}
        except Exception:
            cfg = {}
    if not isinstance(cfg, dict):
        cfg = {}
    # override / acknowledgement keys name a link as any per-link key does
    settled = config_link_keys(
        config_link_index(pkg_dir, urdf_rel, gs.components), cfg,
        ("densities", "masses", "inertial", "mass_reviewed"))

    def _resolved(c, link):
        if link in settled:
            return True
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

    # a link without an <inertial> (frame-only) carries no mass to review
    index = config_link_index(pkg_dir, urdf_rel, gs.components)
    massless = config_link_keys(
        index, {"links": _links_without_inertial(pkg_dir, urdf_rel)}, ("links",))

    # a sub-assembly the build expanded is no URDF link: its parts are, so
    # they are judged (and resolved by their own keys) one by one.  A renamed
    # part keeps its key, so the URDF's links are told by their keys
    urdf_links = set(index.outputs().values())

    def _expanded(node):
        return (node.is_subassembly and node.link_name not in urdf_links
                and any(ch.link_name in urdf_links for ch in node.children))

    flagged = set()

    def _visit(node, link):
        if _expanded(node):
            for ch in node.children:
                if ch.link_name is not None:
                    _visit(ch, ch.link_name)
            return
        if link in massless or _resolved(node.record, link):
            return
        if _default_mass(node):
            flagged.add(link)

    # a component an SW2URDF add-in link holds is judged under that link
    addin = _link_component_keys(pkg_dir, urdf_rel)
    for node in InstanceTree(gs).roots:
        for link in addin.get(node.record.link_name,
                              [node.record.link_name]):
            _visit(node, link)
    return flagged


def _default_mass_names(pkg_dir, urdf_rel, keys):
    """``keys`` (as :func:`_default_mass_links` returns them) under the names
    the built URDF gives their links, sorted: a renamed link is listed as the
    row the user sees, not by its key.  A key with no URDF name stays itself."""
    index = served_link_index(pkg_dir, served_urdf_path(pkg_dir, urdf_rel)) \
        if keys else None
    names = ({key: name for name, key in index.outputs().items()}
             if index is not None else {})
    return sorted(names.get(k, k) for k in keys)


def _urdf_link_names(pkg_dir, urdf_rel):
    """Every ``<link name=...>`` in the built URDF, in document order.

    ``_urdf_link_masses`` only reports links that HAVE an ``<inertial>``, so a
    frame-only link would vanish from the editor's per-link metadata (and with
    it the checkbox that turns it back on).  Empty on any parse failure."""
    if not pkg_dir or not urdf_rel:
        return []
    path = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(path):
        return []
    import xml.etree.ElementTree as ET
    try:
        root = ET.parse(path).getroot()
    except Exception:
        return []
    return [ln.get("name") for ln in root.findall("link") if ln.get("name")]


def _urdf_link_masses(pkg_dir, urdf_rel):
    """``{link name -> mass (kg)}`` parsed from the built URDF's ``<inertial>``.

    This is the *actual* mass each link carries in the output (after SW-native /
    density / target-mass resolution), so the editor can show the true value
    rather than the raw CAD estimate.  Empty on any parse failure."""
    if not pkg_dir or not urdf_rel:
        return {}
    path = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(path):
        return {}
    import xml.etree.ElementTree as ET
    out = {}
    try:
        root = ET.parse(path).getroot()
    except Exception:
        return {}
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
    link's ``inertial:`` fields.  Empty on any parse failure."""
    if not pkg_dir or not urdf_rel:
        return {}
    path = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(path):
        return {}
    import xml.etree.ElementTree as ET
    try:
        root = ET.parse(path).getroot()
    except Exception:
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
    raw = cfg.get("inertial")
    if not isinstance(raw, dict):
        return {}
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
    Both empty on any parse failure.
    """
    if not pkg_dir or not urdf_rel:
        return {}, []
    path = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(path):
        return {}, []
    import xml.etree.ElementTree as ET

    from ..package_uri import resolve_package_uri
    try:
        root = ET.parse(path).getroot()
    except Exception:
        return {}, []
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
    if not pkg_dir or not urdf_rel:
        return {}
    path = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(path):
        return {}
    import xml.etree.ElementTree as ET
    out = {}
    try:
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        root = ET.parse(path, parser=parser).getroot()
    except Exception:
        return {}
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
    if not pkg_dir or not urdf_rel:
        return {}
    path = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(path):
        return {}
    import xml.etree.ElementTree as ET
    try:
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        root = ET.parse(path, parser=parser).getroot()
    except Exception:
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
    from sw2robot.exporter import jointcfg as _jointcfg

    try:
        cfg = _jointcfg.loads(yml_txt) or {}
    except Exception:
        return {}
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
    if not pkg_dir or not urdf_rel:
        return []
    name = os.path.splitext(os.path.basename(urdf_rel))[0]
    yml = os.path.join(pkg_dir, name + ".joints.yaml")
    if not os.path.exists(yml):
        return []
    from sw2robot.exporter import jointcfg as _jointcfg
    try:
        specs = (_jointcfg.loads(open(yml, encoding="utf-8").read())
                 or {}).get("mirror_limbs") or []
    except Exception:
        return []
    return [s for s in specs if isinstance(s, dict) and s.get("root")]


def _link_mirror_sources(pkg_dir, urdf_rel):
    """``{link name -> the link it was mirrored from}`` from the built URDF.

    A link generated by ``mirror_limbs:`` exists only in the build -- there is no
    graph.json component behind it -- so every per-link lookup in this file
    (material, SolidWorks name, default-mass flag) comes back empty for it and it
    renders as a broken extraction.  The URDF's own provenance comment is where
    that fact survives; see urdf_writer._provenance_comment.  Empty on any parse
    failure.
    """
    if not pkg_dir or not urdf_rel:
        return {}
    path = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(path):
        return {}
    import xml.etree.ElementTree as ET
    out = {}
    try:
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        root = ET.parse(path, parser=parser).getroot()
    except Exception:
        return {}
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
    client's live robot.  Empty on any parse failure."""
    if not pkg_dir or not urdf_rel:
        return {}
    path = os.path.join(pkg_dir, urdf_rel)
    if not os.path.exists(path):
        return {}
    import xml.etree.ElementTree as ET
    out = {}
    try:
        root = ET.parse(path).getroot()
    except Exception:
        return {}
    for j in root.findall("joint"):
        child = j.find("child")
        if child is not None and child.get("link"):
            out[child.get("link")] = j.get("type")
    return out


def _parse_urdf(pkg_dir, urdf_rel):
    """Parse the served URDF via the editor's one canonical parser
    (``parse_urdf_content``) -- the same code path ``core.load_module`` uses --
    so link/joint listing and root-link detection don't drift between the
    server and the rest of the editor.  Returns the parsed dict or None."""
    from skrobot.urdf.ros_config import parse_urdf_content
    try:
        with open(os.path.join(pkg_dir, urdf_rel), encoding="utf-8") as f:
            return parse_urdf_content(f.read())
    except Exception:
        return None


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
        try:
            pkg, _rel = _resolve_package(d)
            out.append({"name": name, "path": pkg})
        except (ValueError, OSError):
            continue
    return out
