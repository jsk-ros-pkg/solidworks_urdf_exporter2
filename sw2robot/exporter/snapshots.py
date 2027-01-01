"""Saved assembly configurations, so a package switches between them offline.

An extraction that captures every top-level configuration of an assembly
keeps each one's extraction products (``graph.json``, ``meshes/``, the part
frame cache and the whole-assembly mesh) in a numbered folder under
:data:`STORE`, and lists them in :data:`INDEX`::

    active: Default                       # the one the package root holds
    snapshots:                            # exact CAD name -> its folder
      Default: .sw2robot-configurations/0
      Three legs: .sw2robot-configurations/1

The package root keeps the layout every reader already knows: the active
configuration's products are copied there (:func:`activate`), so the build,
the editor and the exports read one configuration as before.  CAD names are
data, never path components: a name may hold characters no file name can.
"""
import json
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import yaml

from sw2robot._cached_file import replace_bytes, replace_files
from sw2robot.exporter.write_failure import temporary_folder

INDEX = "configurations.yaml"
STORE = ".sw2robot-configurations"
GRAPH_FILE = "graph.json"
# the extraction products beside graph.json that belong to one configuration
_SIDE_FILES = ("part_frames_cache.json",)


def validate(names):
    """Refuse configuration names that cannot key the index.

    Parameters
    ----------
    names : iterable of str
        SolidWorks configuration names.

    Raises
    ------
    ValueError
        On an empty name, a non-string, or two names that differ only in
        case (one file system folds them together).
    """
    seen = set()
    for name in names:
        if not isinstance(name, str) or not name.strip() or name.casefold() in seen:
            raise ValueError(f"empty or duplicate SolidWorks configuration: {name!r}")
        seen.add(name.casefold())


def read(pkg):
    """The package's index, or ``{}`` when it has none.

    Parameters
    ----------
    pkg : str or Path
        The package directory.

    Returns
    -------
    dict
        ``{"active": name, "snapshots": {name: folder}}`` or ``{}``.

    Raises
    ------
    ValueError
        When the index exists but is malformed.
    """
    path = Path(pkg, INDEX)
    if not path.is_file():
        return {}
    try:
        index = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid {INDEX}: {exc}") from exc
    paths = index.get("snapshots") if isinstance(index, dict) else None
    if not isinstance(paths, dict) or not paths:
        raise ValueError(f"missing snapshots in {INDEX}")
    validate(paths)
    if not isinstance(index.get("active"), str) or index["active"] not in paths:
        raise ValueError(f"unknown active configuration in {INDEX}")
    if sorted(str(p) for p in paths.values()) != sorted(f"{STORE}/{i}" for i in range(len(paths))):
        raise ValueError(f"invalid snapshot paths in {INDEX}")
    return index


def write(pkg, index):
    """Write the index (UTF-8, LF, CAD names as they are)."""
    replace_bytes(Path(pkg, INDEX), yaml.safe_dump(
        index, allow_unicode=True, sort_keys=False).encode("utf-8"))


def snapshot_dir(pkg, index, name):
    """The folder holding configuration ``name``'s products.

    Raises
    ------
    ValueError
        When the index has no configuration ``name``.
    """
    paths = index.get("snapshots") or {}
    if name not in paths:
        raise ValueError(f"no saved configuration {name!r}; the package has {list(paths)}")
    return Path(pkg, paths[name])


def saved_graphs(graph_path):
    """``(name, folder)`` of every saved configuration of the package that
    holds ``graph_path`` (its root graph.json or one snapshot's), or ``[]``
    when the package saved no configurations.

    Raises
    ------
    ValueError
        When the package's index exists but is malformed.
    """
    folder = Path(graph_path).parent
    store = folder.parent
    pkg = store.parent if store.name == STORE else folder
    index = read(pkg)
    return [(name, snapshot_dir(pkg, index, name))
            for name in index.get("snapshots") or {}]


@contextmanager
def publication(pkg, source):
    """Restore the package files ``source`` would overwrite if any step of
    publishing it fails."""
    with temporary_folder(pkg, prefix=".sw2robot_") as tmp:
        backup = Path(tmp)
        touched = []
        for path in source.rglob("*"):
            if path.is_file():
                rel = path.relative_to(source)
                dest = pkg / rel
                if dest.is_file():
                    (backup / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dest, backup / rel)
                touched.append(rel)
        committed = False
        try:
            yield
            committed = True
        finally:
            if not committed:
                kept = [rel for rel in touched if (backup / rel).is_file()]
                replace_files([(pkg / rel,
                                lambda t, s=backup / rel: shutil.copy2(s, t))
                               for rel in kept])
                for rel in touched:
                    if rel not in kept:
                        (pkg / rel).unlink(missing_ok=True)


def load_graph(source, name):
    """Configuration ``name``'s graph.json in ``source``, checked.

    Raises
    ------
    ValueError
        When it is unreadable, of another configuration, or names a mesh the
        folder does not hold.
    """
    try:
        graph = json.loads((source / GRAPH_FILE).read_bytes())
    except (ValueError, OSError) as exc:
        raise ValueError(f"Cannot read graph.json for {name!r}: {exc}") from exc
    if (not isinstance(graph, dict) or graph.get("configuration") != name
            or not (source / "meshes").is_dir()):
        raise ValueError(f"incomplete or mismatched snapshot for {name!r} (graph.json or meshes)")
    if not isinstance(graph.get("robot_name"), str) or not graph["robot_name"]:
        raise ValueError(f"invalid robot_name in graph.json for {name!r}")
    components = graph.get("components", [])
    if not isinstance(components, list) or not all(isinstance(c, dict) for c in components):
        raise ValueError(f"invalid components in graph.json for {name!r}")
    for component in components:
        mesh = component.get("mesh_file")
        if mesh is not None and not isinstance(mesh, str):
            raise ValueError(f"invalid mesh_file in graph.json for {name!r}")
        if mesh and not (source / mesh.replace("\\", "/")).is_file():
            raise ValueError(f"missing mesh {mesh!r} for configuration {name!r}")
    return graph


def pending(index, configuration):
    """The saved configuration a build has to activate first: the index's
    active one when the package root holds another (``configuration``, the
    root graph.json's), else None.  The one rule for "the root is not the
    active configuration", asked by the build, the check and the editor.

    Parameters
    ----------
    index : dict
        :func:`read`'s result (``{}`` for a package without saved
        configurations).
    configuration : str or None
        The configuration recorded in the package root's graph.json.

    Returns
    -------
    str or None
    """
    if index and index["active"] != configuration:
        return index["active"]
    return None


def load_state(pkg, index, name):
    """Configuration ``name``'s graph read from its snapshot, without
    copying anything into the package root.

    Its mesh paths are made relative to the package, so whatever reads them
    from the package (the model, the URDF in ``urdf/``) finds the snapshot's
    meshes.

    Returns
    -------
    GraphState

    Raises
    ------
    ValueError
        When the index has no such configuration, or its snapshot is
        incomplete (:func:`load_graph`).
    """
    from sw2robot.exporter.state import GraphState

    source = snapshot_dir(pkg, index, name)
    load_graph(source, name)
    snapshot = GraphState.load(str(source / GRAPH_FILE))
    prefix = source.relative_to(pkg).as_posix() + "/"
    for comp in [*snapshot.components,
                 *(c for sub in snapshot.subassemblies.values()
                   for c in sub.components)]:
        if comp.mesh_file:
            comp.mesh_file = prefix + comp.mesh_file
    if snapshot.assembly_mesh:
        snapshot.assembly_mesh = prefix + snapshot.assembly_mesh
    return snapshot


def activate(pkg, index):
    """Copy the active configuration's products into the package root, where
    every graph and mesh reader looks."""
    pkg = Path(pkg)
    name = index["active"]
    source = snapshot_dir(pkg, index, name)
    graph = load_graph(source, name)
    # Only publish extraction products. Never copy settings or generated URDFs.
    for path in source.iterdir():
        if path.name == "meshes":
            for mesh in path.rglob("*.3dxml"):
                (pkg / mesh.relative_to(source)).with_suffix(".3dxml.glb").unlink(missing_ok=True)
            replace_files([(pkg / "meshes" / mesh.relative_to(path),
                            lambda t, s=mesh: shutil.copy2(s, t))
                           for mesh in sorted(path.rglob("*"))
                           if mesh.is_file()])
        elif path.name in _SIDE_FILES or path.name == graph["robot_name"] + "_assembly.3dxml":
            replace_bytes(pkg / path.name, path.read_bytes())
    replace_bytes(pkg / GRAPH_FILE, (source / GRAPH_FILE).read_bytes())


def capture(pkg, names, selected, extract_one, say):
    """Extract every configuration into a staging folder, then publish them
    together: a failure leaves the previous snapshots and package untouched.

    Parameters
    ----------
    pkg : str or Path
        The package directory.
    names : list of str
        The assembly's top-level configurations, in CAD order.
    selected : str or None
        The configuration the package root should hold; None keeps the one
        the file was saved on (the first extraction reports it).
    extract_one : callable
        ``extract_one(dest, name)`` extracts configuration ``name`` (None:
        the saved-active one) into folder ``dest``.
    say : callable
        Progress messages.
    """
    pkg = Path(pkg)
    validate(names)
    if selected is not None and selected not in names:
        raise ValueError(f"unknown SolidWorks configuration {selected!r}; "
                         f"the assembly has {names}")
    paths = {name: f"{STORE}/{i}" for i, name in enumerate(names)}
    with temporary_folder(pkg, prefix=".sw2robot_") as tmp:
        stage = Path(tmp)
        remaining = list(names)
        active = None
        while remaining:
            requested = remaining[0] if active is not None else selected
            start = time.monotonic()
            work = stage / "capture"
            (work / "meshes").mkdir(parents=True)
            cache = pkg / "part_frames_cache.json"
            if cache.is_file():
                shutil.copy2(cache, work / cache.name)
            extract_one(work, requested)
            graph = json.loads((work / GRAPH_FILE).read_bytes())
            actual = graph["configuration"]
            if set(graph.get("configurations", [])) != set(names):
                raise ValueError("SolidWorks configuration list changed during extraction")
            if actual not in remaining or (requested is not None and requested != actual):
                raise ValueError(f"requested {requested!r}, extracted {actual!r}")
            remaining.remove(actual)
            active = active or actual
            target = stage / paths[actual]
            target.parent.mkdir(exist_ok=True)
            work.rename(target)
            say(f"configuration {actual!r} extracted in {time.monotonic() - start:.3f} s")
        index = {"active": active, "snapshots": paths}
        store = pkg / STORE
        old = stage / "old"
        with publication(pkg, stage / paths[active]):
            if store.exists():
                store.rename(old)
            committed = False
            try:
                (stage / STORE).rename(store)
                activate(pkg, index)
                write(pkg, index)
                committed = True
            finally:
                if not committed:
                    if store.exists():
                        store.rename(stage / "failed")
                    if old.exists():
                        old.rename(store)
    return index
