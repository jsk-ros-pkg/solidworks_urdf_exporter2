"""Which CAD component became which URDF link, and which ``joints:`` row
made which joint.

The build knows both from its model; the editor reads them back instead of
working them out again from names.  :func:`link_table` makes the table of a
model and the URDF written from it; the build writes it beside that URDF
(:func:`table_path`, never part of an exported package).  A package built
before the table existed has none: :func:`package_table` then rebuilds it in
memory from ``graph.json`` and the joint config, with the same function.

The table (a dict, stored as JSON)::

    {"links": {URDF link name: {"key": canonical key,
                                "components": [graph instance paths],
                                    # the link's own first, then the
                                    # parts folded into it
                                "expanded": bool,   # a part of an expanded
                                                    # sub-assembly
                                "collapsed": bool,  # a sub-assembly kept
                                                    # whole
                                "renamed": bool,    # name != key
                                "mirrored_from": str or None,
                                "mirror_signs": [3 ints],
                                    # only of a mirrored link: the
                                    # reflection of the source's link frame
                                    # into the copy's
                                "addin": bool}},    # named by an SW2URDF
                                                    # add-in configuration
     "joints": {URDF joint name: {"child": child link key,
                                  "parent": parent link key,
                                  "row": position in joints: or None,
                                  "reversed": bool,  # the row read the
                                                     # other way round
                                                     # (sense_reversed)
                                  "range": {"lower": end, "upper": end}
                                           or None,  # see below
                                  "source": [str]}},  # of effort,
                                          # velocity, mimic: those a
                                          # source besides joints.yaml
                                          # states (jointcfg.over_source)
     "excluded": {graph instance path: link key},  # the components
                                          # ``exclude:`` took out
     "frames": {frame link name: [owner instance path, frame name]},
                                          # the CAD coordinate systems'
                                          # frame links (Port.cad_frame)
     "config": digest of the joint config text the build read,
     "inputs": the package files the build read (:func:`build_inputs`),
     "urdf": digest of the URDF text it was written with}

``"range"`` says, for a joint with a travel range (revolute, prismatic;
None for the others), where each end of it comes from, so that "free, no
range in the CAD" can be told from a real range.  Each end is
``{"source": s}`` (:func:`~.joint_types.range_end`), ``s`` one of:

* ``"limit_mate"`` -- a SolidWorks limit mate, named in ``"mate"``;
* ``"declared"`` -- a joint the CAD graph declares with its range;
* ``"sw2urdf"`` -- an SW2URDF add-in configuration saved in the CAD
  (``modelparts/sw2urdf.py``);
* ``"config"`` -- stated in the joint config (``joints.yaml``);
* ``"computed"`` -- worked out by the build (the closed-loop analysis of
  ``modelparts/loops.py``, a mimic follower's reach);
* ``"none"`` -- nothing gives one: the number in the URDF is only the
  placeholder URDF needs (:func:`~.joint_types.placeholder_range`), and the
  build's ``joints.yaml`` leaves that end out.

The two ends can differ (one stated in the config, the other from a limit
mate).  The build writes a limit mate's, a declared joint's and an add-in's
range into ``joints.yaml``; read back, an end whose row value is the value
that source gives for it (compared as the build writes it, oriented and
turned the same way) keeps that source, and only a value that differs is
``"config"`` (:func:`~.jointcfg.row_range_origin`), so a build from the
``joints.yaml`` the build wrote says the same origins as the first.  So
does a computed range: the follower's row records under ``mimic: over:``
the master range it was worked out over, and an end that is what the build
works out over that range (the master's range in the file, for a row
without ``over``) is ``"computed"`` again, and follows an edited master
range (:func:`~.modelparts.loops.couple_mimic_ranges`).  A ``joints.yaml``
written by an older build holds its
placeholders as plain numbers, which read back as ``"config"`` too.

A table whose ``"urdf"`` is not the digest of the URDF beside it (the URDF
was written again without it, or put back from elsewhere), that cannot be
read, or that has no ``"frames"``, no joint ``"range"`` or ``"source"`` or a
mirrored link without its ``"mirror_signs"`` (an older build's), is not
trusted: :func:`package_table` rebuilds it as for a package without one.
"""
import contextlib
import hashlib
import io
import json
import os

from sw2robot._cached_file import replace_text

from .state import package_path

TABLE_SUFFIX = ".links.json"


def _outputs(urdf_text):
    """``{key: emitted name}`` of the links of a URDF text."""
    import xml.etree.ElementTree as ET

    from .linkref import link_key

    root = ET.fromstring(urdf_text, ET.XMLParser(
        target=ET.TreeBuilder(insert_comments=True)))
    return {link_key(ln): ln.get("name") for ln in root.findall("link")}


def link_table(model, urdf_text):
    """The table of ``model`` and the URDF text written from it.

    Parameters
    ----------
    model : sw2robot.exporter.model.Model
    urdf_text : str or None
        None when no URDF was written yet: each link then has its key for
        its name.

    Returns
    -------
    dict
        See the module docstring.  Only links of the URDF are listed; a
        part the writer folded into another link (``model.lumped_links``)
        is listed with that link.
    """
    from .rigid_groups import lumped_holders

    outputs = (_outputs(urdf_text) if urdf_text is not None
               else {c.link_name: c.link_name for c in model.components})
    holders = lumped_holders(model)
    links = {}
    for c in model.components:
        name = outputs.get(c.link_name)
        if name is None or c.link_name in holders:
            continue
        entry = links.setdefault(name, {
            "key": c.link_name, "components": [],
            "expanded": bool(getattr(c, "instance_links", None)),
            "collapsed": bool(getattr(c, "is_subassembly", False)),
            "renamed": name != c.link_name,
            "mirrored_from": getattr(c, "mirrored_from", None),
            "addin": bool(getattr(c, "component_key", None))})
        if getattr(c, "mirror_signs", None):
            entry["mirror_signs"] = list(c.mirror_signs)
        entry["components"].append(str(c.name))
    by_key = {e["key"]: e for e in links.values()}
    for c in model.components:
        entry = by_key.get(holders.get(c.link_name))
        if entry is not None:
            entry["components"].append(str(c.name))
    joints = {j.name: {"child": j.child, "parent": j.parent, "row": j.row,
                       "reversed": bool(j.sense_reversed),
                       "range": _range_of(j),
                       "source": list(getattr(j, "source_stated", ()))}
              for j in model.joints}
    from .modelparts.records import safe_name

    # the frame links of CAD coordinate systems (coordinate_system_ports,
    # and their mirrored copies): one frame keeps its ``cad_frame`` whatever
    # name the build gives it (a name used by several frames gets the link's
    # name in front)
    frames = {safe_name(p.name): [str(x) for x in p.cad_frame]
              for p in model.ports if getattr(p, "cad_frame", ())}
    return {"links": links, "joints": joints,
            "excluded": {str(n): str(k) for n, k in zip(
                model.excluded, model.excluded_keys)},
            "frames": frames}


def _range_of(joint):
    """The ``"range"`` entry of ``joint``: where each end of its range comes
    from, None for a joint without one."""
    from .joint_types import has_range

    origin = getattr(joint, "range_origin", None)
    if not has_range(joint.jtype) or joint.lower is None \
            or joint.upper is None:
        return None
    if not origin:
        # every joint the tree builds carries its origin; one that does not
        # was made elsewhere and its range is not known to be stated
        raise ValueError(f"joint {joint.name!r} has a range but no origin")
    return {end: dict(origin[end]) for end in ("lower", "upper")}


def excluded_parts(table, name, full_names):
    """The parts of each link of ``table`` that the ``exclude:`` entry
    ``name`` takes away, as the build reads the entry
    (:class:`~.name_index.ExcludeList`): a sub-assembly's name takes every
    part inside it, whichever links the build made of them.

    Parameters
    ----------
    table : dict or None
        A link table (:func:`link_table`).
    name : str
        One ``exclude:`` entry.
    full_names : set of str
        :func:`~.name_index.instance_names` of the graph the table was
        built from.

    Returns
    -------
    dict
        ``{URDF link name: [its components the entry takes]}``, only the
        links with at least one.
    """
    from .name_index import ExcludeList

    exclude = ExcludeList.of([name], full_names)
    out = {}
    for link, entry in ((table or {}).get("links") or {}).items():
        parts = [str(p) for p in entry.get("components") or ()]
        # the link's own component is the first; its key is that
        # component's link name, which an entry may name instead
        taken = [p for i, p in enumerate(parts) if exclude.names(
            p, entry.get("key", "") if i == 0 else "")]
        if taken:
            out[link] = taken
    return out


def excluded_by(table, name, full_names, besides=()):
    """The components the build of ``table`` took out of its model that the
    ``exclude:`` entry ``name`` names and none of the entries ``besides``
    does (each read as :func:`excluded_parts` reads it): empty once the
    entry takes nothing out, even a part the build makes no link of for
    another reason (a hidden one).

    Parameters
    ----------
    table : dict or None
    name : str
    full_names : set of str
        As for :func:`excluded_parts`.
    besides : iterable of str, optional
        The other ``exclude:`` entries.

    Returns
    -------
    list of str
    """
    from .name_index import ExcludeList

    exclude = ExcludeList.of([name], full_names)
    others = ExcludeList.of(besides, full_names)
    return [p for p, key in ((table or {}).get("excluded") or {}).items()
            if exclude.names(p, key) and not others.names(p, key)]


def link_parts(table, names, full_names):
    """``names`` with every other part of the links they name.

    Parameters
    ----------
    table : dict or None
        A link table (:func:`link_table`).
    names : iterable of str
        Graph instance paths (the names ``exclude:`` takes); other
        names are kept as they are.
    full_names : set of str
        As for :func:`excluded_parts`.

    Returns
    -------
    list of str
        ``names`` in order, each followed by the parts (``"components"``)
        of the links it takes parts of (:func:`excluded_parts`) that it does
        not take itself and that are not given yet.
    """
    links = (table or {}).get("links") or {}
    out = []
    for name in names:
        out.append(name)
        for link, taken in excluded_parts(table, name, full_names).items():
            out.extend(str(p) for p in links[link].get("components") or ()
                       if str(p) not in taken)
    return list(dict.fromkeys(out))


def table_path(urdf_path):
    """Where the build of ``urdf_path`` writes its table.

    Parameters
    ----------
    urdf_path : str

    Returns
    -------
    str
        ``<urdf stem>.links.json`` beside the URDF.
    """
    return os.path.splitext(str(urdf_path))[0] + TABLE_SUFFIX


def config_digest(yml_txt):
    """The digest of a joint config text a table records it was built from.

    Parameters
    ----------
    yml_txt : str or None

    Returns
    -------
    str or None
        None for a build without a joint config.
    """
    if yml_txt is None:
        return None
    return hashlib.sha256(yml_txt.encode("utf-8")).hexdigest()


def urdf_digest(urdf_text):
    """The digest of a URDF text a table records it was written with.

    Parameters
    ----------
    urdf_text : str

    Returns
    -------
    str
    """
    return hashlib.sha256(urdf_text.encode("utf-8")).hexdigest()


def build_inputs(pkg_dir):
    """What a build reads from ``pkg_dir`` besides its joint config and
    ``configurations.yaml``, as a table records it (``"inputs"``).

    ``{"graph": SHA-256 of graph.json's bytes, "meshes": SHA-256 of the
    name and size of each mesh file graph.json names, those of its
    sub-assemblies too}``.  graph.json counts
    by its content, so a copied or unzipped package is the same; the meshes
    by their size only, so that asking is cheap on a package with hundreds
    of meshes (an extraction that writes new meshes writes graph.json too).
    A mesh that is missing counts as size -1.

    Raises
    ------
    OSError
        graph.json cannot be read.
    ValueError
        graph.json is not JSON.
    """
    gj = os.path.join(pkg_dir, "graph.json")
    with open(gj, "rb") as f:
        raw = f.read()
    data = json.loads(raw)
    data = data if isinstance(data, dict) else {}
    documents = data.get("subassemblies")
    documents = documents.values() if isinstance(documents, dict) else ()
    names = {data.get("assembly_mesh")}
    for state in (data, *documents):
        parts = state.get("components") if isinstance(state, dict) else None
        names.update(c.get("mesh_file") for c in
                     (parts if isinstance(parts, list) else ())
                     if isinstance(c, dict))
    meshes = hashlib.sha256()
    for name in sorted(n for n in names if isinstance(n, str) and n):
        try:
            size = os.path.getsize(package_path(pkg_dir, name))
        except FileNotFoundError:
            size = -1
        meshes.update(f"{name}\0{size}\n".encode("utf-8", "surrogatepass"))
    return {"graph": hashlib.sha256(raw).hexdigest(),
            "meshes": meshes.hexdigest()}


def inputs_current(table, pkg_dir):
    """Whether the package files the build of ``table`` read are those on
    disk (:func:`build_inputs`).  A table of an older build records none:
    it counts as current (it is rebuilt at the next edit, which records
    them), so such a package is not rebuilt on every load.

    Raises
    ------
    OSError, ValueError
        As :func:`build_inputs`.
    """
    recorded = table.get("inputs")
    if recorded is None:
        return True
    return recorded == build_inputs(pkg_dir)


def write_link_table(urdf_path, model, urdf_text, yml_txt=None, inputs=None):
    """Write the table of ``model`` beside ``urdf_path``, with the digest
    (``"config"``, :func:`config_digest`) of the joint config text
    ``yml_txt`` it was built from: its rows are those of that text; and the
    digest (``"urdf"``, :func:`urdf_digest`) of ``urdf_text``: it is the
    table of that URDF only.

    Parameters
    ----------
    urdf_path : str
    model : sw2robot.exporter.model.Model
    urdf_text : str
    yml_txt : str, optional
    inputs : dict, optional
        :func:`build_inputs` of the package as the build read it; a table
        without it counts as current (:func:`inputs_current`).
    """
    table = {**link_table(model, urdf_text),
             "config": config_digest(yml_txt),
             "urdf": urdf_digest(urdf_text)}
    if inputs is not None:
        table["inputs"] = inputs
    replace_text(table_path(urdf_path),
                 json.dumps(table, indent=1, ensure_ascii=False) + "\n")


def rebuilt_table(pkg_dir, urdf_path, yml_txt):
    """The table rebuilt in memory from ``pkg_dir``'s graph.json and the
    joint config text ``yml_txt``, for the URDF ``urdf_path``.

    Parameters
    ----------
    pkg_dir : str
    urdf_path : str or None
        The URDF the model is matched to (its links' names); none built
        yet when missing.
    yml_txt : str

    Returns
    -------
    dict or None
        None without a graph.json; its ``"config"`` is the digest of
        ``yml_txt``.
    """
    from . import jointcfg
    from .model import build_model
    from .state import GraphState

    gj = os.path.join(pkg_dir, "graph.json")
    if not os.path.isfile(gj):
        return None
    config = (jointcfg.loads(yml_txt) if yml_txt else None) or {}
    with contextlib.redirect_stdout(io.StringIO()):  # model log
        model = build_model(GraphState.load(gj), config=config,
                            meshes_dir=os.path.join(pkg_dir, "meshes"))
    urdf_text = None
    if urdf_path and os.path.isfile(urdf_path):
        with open(urdf_path, encoding="utf-8") as f:
            urdf_text = f.read()
    return {**link_table(model, urdf_text), "config": config_digest(yml_txt)}


def _written_table(urdf_path):
    """The table the build wrote beside ``urdf_path`` when it is the table of
    the URDF text on disk, else None."""
    if not urdf_path:
        return None
    try:
        with open(table_path(urdf_path), encoding="utf-8") as f:
            table = json.load(f)
        with open(urdf_path, encoding="utf-8") as f:
            urdf_text = f.read()
    except (OSError, ValueError):
        return None
    if not isinstance(table, dict) or table.get("urdf") != urdf_digest(
            urdf_text) or "frames" not in table or not _joints_complete(
            table) or not _has_mirror_signs(table):
        # not this URDF's, or written by a build that did not record its
        # frame links, its joints' range origins, what their source states
        # or its mirrored links' reflections yet
        return None
    return table


def _joints_complete(table):
    """Every joint of ``table`` records its ``"parent"``, ``"range"`` and
    ``"source"`` (an older build's table does not)."""
    joints = table.get("joints")
    return isinstance(joints, dict) and all(
        isinstance(j, dict) and "range" in j and "source" in j
        and "parent" in j
        for j in joints.values())


def _has_mirror_signs(table):
    """Every mirrored link of ``table`` records its ``"mirror_signs"`` (an
    older build's table does not)."""
    links = table.get("links")
    return isinstance(links, dict) and all(
        isinstance(e, dict) and (not e.get("mirrored_from")
                                 or e.get("mirror_signs"))
        for e in links.values())


def package_table(pkg_dir, urdf_path, yml_path=None):
    """The table of the URDF ``urdf_path`` of ``pkg_dir``: the one its build
    wrote, else rebuilt from graph.json and ``yml_path``.

    The written table is used only when it records the digest of the URDF
    text on disk (:func:`urdf_digest`): a URDF written again without it (an
    older sw2robot's build) or put back from elsewhere, or a table that
    cannot be read, gets the rebuilt one.

    Parameters
    ----------
    pkg_dir : str
    urdf_path : str or None
        The URDF; with none built yet the links are named by their keys.
    yml_path : str, optional
        The joint config; the package's ``<robot>.joints.yaml`` when
        omitted.

    Returns
    -------
    dict or None
        None when there is no graph.json to make it from.
    """
    if not pkg_dir:
        return None
    table = _written_table(urdf_path)
    if table is not None:
        return table
    if yml_path is None and urdf_path:
        stem = os.path.splitext(os.path.basename(urdf_path))[0]
        yml_path = os.path.join(pkg_dir, stem + ".joints.yaml")
    txt = ""
    if yml_path and os.path.isfile(yml_path):
        with open(yml_path, encoding="utf-8") as f:
            txt = f.read()
    return rebuilt_table(pkg_dir, urdf_path, txt)
