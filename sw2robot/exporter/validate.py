"""Post-build validation: warn when a RESOLVED component's geometry is silently
missing from the final URDF.

The classic cause is a sub-assembly kept as ONE composed mesh whose 3DXML export
ran in a configuration that suppresses some children -- those children have an
exported per-part mesh AND a world in graph.json, yet no geometry of theirs ends
up in the render.  Nothing warned about that before; this does.

Geometry-based so it catches every mechanism, not just config suppression: it
places each component's own exported mesh at the component's world and checks
whether the assembled URDF actually has surface there.
"""
import logging
import os
import xml.etree.ElementTree as ET

import numpy as np

from .inertia import mesh_scale_to_metres
from .instance_tree import InstanceTree, instances_subassembly
from .mass_model import MassModel
from .posed_mesh import file_mesh_stem
from .state import package_path

logger = logging.getLogger(__name__)

# Below this many meshes a pool costs more to start than it saves, and past
# this many workers the vertex arrays coming back cost more than the extra
# core earns (a humanoid ships a few hundred MB of them through the pipe).
_PREFETCH_MIN = 8
_PREFETCH_MAX_WORKERS = 8


def _load_glb_verts(path):
    """Vertices of the mesh at ``path`` (or its .glb sibling) in metres, or
    None.

    A ``.3dxml`` is tessellated in millimetres, so its vertices are scaled to
    metres to match the poses they are placed with.

    Returned read-only: callers memoise this (see :func:`warn_dropped_geometry`)
    so the array is shared, and a mutation would corrupt every other user."""
    verts = None
    try:
        import trimesh
    except ImportError:         # trimesh is optional: no check without it
        return None
    stem = os.path.splitext(path)[0]
    for cand in (path, stem + ".3dxml.glb", stem + ".glb", path + ".glb"):
        if os.path.exists(cand):
            try:
                m = trimesh.load(cand, force="mesh")
                if len(m.vertices):
                    verts = (np.asarray(m.vertices, float)
                             * mesh_scale_to_metres(cand))
                    verts.setflags(write=False)
                    break
            except Exception:
                # trimesh raises many kinds on a bad file: try the next
                # candidate; with none, the part reads as dropped and the
                # warning names it
                pass
    return verts


def _decode(path):
    """``(decoded, verts)`` for ``path``: ``decoded`` the rest of the build's
    decode of a ``.3dxml`` (:func:`ros_export.shared_mesh_metres`, so that it
    is decoded once per build), else None; ``verts`` what
    :func:`_load_glb_verts` returns, None when ``decoded`` gives the same.

    Only a mesh loaded from the file as it is has :func:`_load_glb_verts`'s
    vertices: one whose texture images were dropped first is loaded here
    again."""
    decoded = None
    if path.lower().endswith(".3dxml") and os.path.isfile(path):
        try:
            from .ros_export import shared_mesh_metres
            decoded = shared_mesh_metres(path)
        except Exception:
            pass    # the file is loaded directly below; a failure shows there
    if _same_verts(decoded):
        return decoded, None
    return decoded, _load_glb_verts(path)


def _same_verts(decoded):
    return decoded is not None and decoded[1] and len(decoded[0].vertices) > 0


def _verts_of(path, decoded, verts):
    """The read-only vertices of what :func:`_decode` returned for ``path``,
    the decoded mesh kept for the rest of the build."""
    if decoded is not None:
        from .ros_export import share_mesh
        share_mesh(path, decoded)
    if verts is None and _same_verts(decoded):
        verts = np.array(decoded[0].vertices, float)
    if verts is not None:
        verts.setflags(write=False)
    return verts


def _origin_mat(el):
    from .geometry import urdf_origin_matrix
    return urdf_origin_matrix(el)


def warn_dropped_geometry(pkg_dir, urdf_path, graph, tol_mm=0.1, min_frac=0.15,
                          skip_components=None):
    """Print a WARNING per component whose geometry is absent from the URDF.

    ``tol_mm`` -- how close (millimetres) a part's own vertices must lie to the
    URDF's surface to count as drawn.  A drawn part's vertices coincide with
    the URDF's to float precision, while a dropped part still touches its
    neighbours: a millimetre already lets a small part read as present.
    Only visuals that can draw the part count: its own mesh file and files
    that are no part's own, never a neighbouring part's file, however many
    vertices the two share.

    ``skip_components`` -- component names (or graph paths) whose geometry
    was left out ON PURPOSE (the ``frame_only:`` / ``mass_only:`` links and
    the components removed with ``exclude:``).  Without it they read
    as accidentally dropped parts and the warning tells the user to expand a
    sub-assembly that has nothing to do with it.

    Returns the list of dropped component names (empty if all present, and
    when the check cannot align the URDF with the CAD scene, which it says)."""
    skip_components = {str(s) for s in (skip_components or ())}
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return []                       # scipy/trimesh optional -- skip silently
    meshes_dir = os.path.join(pkg_dir, "meshes")
    # The URDF names the same mesh from every link instance that shares it, so
    # loading on demand re-decodes the same files over and over: on a humanoid
    # this check loaded 229 distinct meshes 1380 times, and that decoding was
    # very nearly the whole build phase.  One dict for the duration of the check.
    _seen = {}

    def _verts(path):
        if path not in _seen:
            _seen[path] = _verts_of(path, *_decode(path))
        return _seen[path]

    def _prefetch(paths):
        """Decode many meshes into the memo at once, in parallel where we can.

        Decoding is pure Python and never touches SolidWorks, so it is one of
        the few stages that can use more than one core.  It has to be PROCESSES
        (the loader is Python-bound and threads only contend on the GIL), and
        the win survives shipping the vertex arrays back: measured on a
        humanoid's meshes, 75s serial against 28s over eight workers, with
        identical arrays.  Best-effort throughout -- anything that goes wrong
        just leaves the memo empty and ``_verts`` loads on demand as before.

        SPAWN, not the POSIX default of fork: a build also runs inside the web
        editor's server, and forking a process that holds threads can hand the
        child a lock no one will ever release.  Spawn costs a little startup and
        cannot deadlock that way."""
        want = [p for p in dict.fromkeys(paths) if p and p not in _seen]
        if len(want) < _PREFETCH_MIN:
            return
        workers = min(os.cpu_count() or 1, _PREFETCH_MAX_WORKERS)
        if workers < 2:
            return
        try:
            # biggest first: one whole-assembly mesh dwarfs the rest, and left
            # to last it would be a straggler no other worker can help with
            want.sort(key=lambda p: -os.path.getsize(p)
                      if os.path.exists(p) else 0)
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers,
                                     mp_context=ctx) as pool:
                for path, got in zip(want, pool.map(_decode, want)):
                    # pickling drops the read-only flag _load_glb_verts set
                    _seen[path] = _verts_of(path, *got)
        except Exception as e:
            logger.warning(f"      note: mesh decode fell back to one core ({e!r})")

    # --- assembled scene point cloud, in the URDF root frame ---------------
    try:
        from skrobot.models.urdf import RobotModelFromURDF
    except ImportError:         # optional, as scipy above
        return []
    # strip visuals so skrobot loads even with .3dxml refs, then FK link frames
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    _prefetch(os.path.join(meshes_dir, os.path.basename(me.get("filename") or ""))
              for link in root.findall("link")
              for vis in link.findall("visual")
              for me in [vis.find("geometry/mesh")] if me is not None)
    link_mesh = {}          # link name -> [(glb_verts, visual_origin, mesh file)]
    for link in root.findall("link"):
        items = []
        for vis in link.findall("visual"):
            me = vis.find("geometry/mesh")
            if me is None:
                continue
            fn = os.path.basename(me.get("filename") or "")
            verts = _verts(os.path.join(meshes_dir, fn))
            if verts is not None:
                items.append((verts, _origin_mat(vis.find("origin")), fn))
        if items:
            link_mesh[link.get("name")] = items
    for link in root.findall("link"):
        for tag in ("visual", "collision"):
            for e in link.findall(tag):
                link.remove(e)
    rb = RobotModelFromURDF(urdf=ET.tostring(root, encoding="unicode"))
    L = {l.name: l for l in rb.link_list}
    # each link's world pose once: the alignment votes below need it again
    # for every visual
    link_world = {ln: L[ln].worldcoords().T() for ln in link_mesh if ln in L}
    pts_of_file = {}        # mesh file -> [vertices placed in the URDF scene]
    for ln, items in link_mesh.items():
        if ln not in link_world:
            continue
        W = link_world[ln]
        for verts, vo, fn in items:
            T = W @ vo
            pts_of_file.setdefault(fn, []).append(
                (T[:3, :3] @ verts.T).T + T[:3, 3])
    if not pts_of_file:
        return []

    # The URDF is rooted at base_link (skrobot frame); graph worlds are in the
    # SolidWorks world frame.  Recover the align transform from a present
    # visual whose part is known, so component placements below land in the
    # URDF scene frame.
    # Link names carry component names transliterated (#52), the graph keeps
    # them as authored: compare both through the same transliteration, or a
    # non-ASCII path such as `<CJK>-1/<CJK>-2` reads as `12` and never
    # matches its link (#71).
    import re as _re

    from anyascii import anyascii

    def _san(s):
        return _re.sub(r"[^a-z0-9]", "", anyascii(s).lower())
    # one part name can recur in two sub-assemblies, on two different files,
    # so an instance's component is found by walking down its path
    tree = InstanceTree(graph, descend_unflagged=True)
    dwld = tree.posed_worlds
    # Which part a visual draws: the URDF names each visual's mesh after the
    # part (or kept sub-assembly) it came from, so a file no other part uses
    # names it, whatever the link is called.  A renamed link, a part lumped
    # into another part's link and a `mirror_limbs:` copy (drawn from its own
    # __mirrored file) cannot mislead that.  Identical parts share one file;
    # among those, the link's name still picks the part, when it picks one
    # (the same part name can recur in two sub-assemblies).
    subassemblies = graph.get("subassemblies") or {}

    def _component(key):
        """The graph component of the instance at ``key``, walked down its
        path (None when the path does not resolve)."""
        node = tree.find(key)
        return node.record if node is not None else None

    def _mesh_file(key):
        """Mesh file of the instance at ``key`` (see :func:`_component`)."""
        comp = _component(key)
        return comp.get("mesh_file") if comp is not None else None

    parts_of_file = {}                  # mesh file -> deep_worlds keys
    for key in dwld:
        mf = _mesh_file(key)
        if mf:
            parts_of_file.setdefault(
                os.path.basename(package_path(pkg_dir, mf)), []).append(key)

    # each instance's whole path and part name, sanitized once: a part can
    # have hundreds of copies (screws), and every visual is looked up
    sanitized = {key: (_san(key), _san(key.split("/")[-1])) for key in dwld}

    def _named(sln, key, whole):
        path, part = sanitized[key]
        name = path if whole else part
        return len(part) >= 6 and (sln.endswith(name) or name.endswith(sln))

    keys_of_file = {}                   # mesh file -> what _keys_of found

    def _keys_of(fn):
        """The instances a visual on mesh file ``fn`` may draw.  A
        sub-assembly redrawn with its parts posed is the one whose own mesh
        it replaced (see :mod:`~.posed_mesh`); both are in its frame.
        Worked out once per file: a file that is no part's own walks every
        file."""
        if fn in parts_of_file:
            return parts_of_file[fn]
        if fn not in keys_of_file:
            stem = os.path.splitext(fn)[0]
            source = file_mesh_stem(stem)
            keys_of_file[fn] = [] if source == stem else [
                key for mf, keys in parts_of_file.items()
                if os.path.splitext(mf)[0] == source for key in keys]
        return keys_of_file[fn]

    def _part_drawn(ln, fn):
        keys = _keys_of(fn)
        if len(keys) == 1:
            return keys[0]
        # identical parts: the link's name against each instance's whole path
        # (an expanded sub-assembly's part link carries it), exactly and then
        # as an ending, then against the part name alone
        sln = _san(ln)
        for match in (lambda key: sanitized[key][0] == sln,
                      lambda key: _named(sln, key, whole=True),
                      lambda key: _named(sln, key, whole=False)):
            named = [key for key in keys if match(key)]
            if len(named) == 1:
                return named[0]
        return None

    # Every visual whose part is known proposes an alignment, and normally they
    # all agree.  One that does not is a part whose pose the build changed (it
    # moves a part saved off its mate axis back onto it, while graph.json
    # keeps the saved pose) or a part taken for an identical one.  Keep the
    # alignment the most visuals whose file names their part agree on (a
    # name can be off by one: links renamed from 0 over parts numbered from
    # 1), then the most visuals; on a tie, one whose link is also named after
    # its part, then the first.
    votes = []                  # [alignment, by file, visuals, named]
    inv_world = {}              # instance key -> inverse of its graph world
    for ln, items in link_mesh.items():
        if ln not in link_world:
            continue
        for _mesh, vo, fn in items:
            key = _part_drawn(ln, fn)
            if key is None:
                continue
            # scene pose of this mesh vs its part's graph world
            W = link_world[ln] @ vo
            if key not in inv_world:
                inv_world[key] = np.linalg.inv(
                    np.array(dwld[key], float).reshape(4, 4))
            T = W @ inv_world[key]
            by_file = int(len(_keys_of(fn)) == 1)
            named = _named(_san(ln), key, whole=False)
            for vote in votes:
                if np.abs(T - vote[0]).max() <= 1e-3:      # 1 mm, at any origin
                    vote[1] += by_file
                    vote[2] += 1
                    vote[3] = vote[3] or named
                    break
            else:
                votes.append([T, by_file, 1, named])
    # With no visual paired with its part there is nothing to align on.  The
    # identity is still tried (a model whose root sits at the CAD origin needs
    # no alignment), but an alignment under which no part at all is drawn is
    # no alignment: it is reported as such, not as every part missing (#71).
    T_align = (max(votes, key=lambda vote: vote[1:])[0] if votes
               else np.eye(4))

    # --- every LEAF component with an exported mesh + its world -------------
    # sub-assembly roots are represented by their composed mesh OR their
    # expanded children, so skip them (checking their composed mesh at the SA
    # world false-positives whenever the SA was expanded).
    mesh_of = {}
    for sa in (graph.get("subassemblies") or {}).values():
        for c in sa.get("components", []):
            if c.get("mesh_file") and not instances_subassembly(c):
                mesh_of[c["name"]] = c["mesh_file"]
    for c in graph.get("components", []):
        if c.get("mesh_file") and not instances_subassembly(c):
            mesh_of[c["name"]] = c["mesh_file"]

    def _leaf_mesh(key):
        """Mesh file of the LEAF instance at ``key``, or None for a
        sub-assembly root or a part with no mesh.  Walked down the path, as
        the visuals that can draw the part are told apart by this file; a
        path the graph does not resolve looks the part name up instead."""
        node = tree.find(key)
        if node is None:
            return mesh_of.get(key.split("/")[-1])
        if node.is_subassembly:
            return None
        return node.record.get("mesh_file")

    _prefetch(package_path(pkg_dir, mf)
              for k in dwld
              for mf in [_leaf_mesh(k)] if mf)

    # Which visuals can draw a part.  A part's own mesh file holds that part
    # and nothing else, so a visual on ANOTHER part's file cannot be drawing
    # it -- yet parts that touch share vertices: the quadruped's hip axles sit
    # in its thighs' holes, so 41% of the body's vertices are also thigh
    # vertices, and a lost body read as drawn (#374).  So a part is looked for
    # only on its own file and on files that are no part's own (a kept
    # sub-assembly's composed mesh, a `mirror_limbs:` copy, a merged mesh),
    # which may hold it.
    def _file_of(mf):
        return os.path.basename(package_path(pkg_dir, mf))

    part_files = {_file_of(c["mesh_file"])
                  for comps in ([graph.get("components") or []]
                                + [sa.get("components") or []
                                   for sa in subassemblies.values()])
                  for c in comps
                  if c.get("mesh_file") and not instances_subassembly(c)}
    open_pts = [p for fn, pts in pts_of_file.items() if fn not in part_files
                for p in pts]
    open_kd = cKDTree(np.vstack(open_pts)) if open_pts else None
    own_kd = {}             # part's own mesh file -> its placed vertices' tree

    tol = tol_mm / 1000.0
    # Only ``d < tol`` is used, so the trees need not search past it: twice
    # the tolerance as the bound leaves every distance below ``tol`` exact
    # (the nearest vertex within the bound is the nearest one), and any
    # farther point reads as inf, which compares the same way.
    bound = 2.0 * tol

    def _nearest(fn, wp):
        """Distance from each of ``wp`` to the nearest vertex of a visual
        that can draw the part whose own mesh file is ``fn``, exact below
        ``tol``; a point at ``tol`` or farther may read as any value not
        below it (inf past ``bound``)."""
        d = np.full(len(wp), np.inf)
        if open_kd is not None:
            d = np.minimum(d, open_kd.query(
                wp, distance_upper_bound=bound)[0])
        if fn in pts_of_file:
            if fn not in own_kd:
                own_kd[fn] = cKDTree(np.vstack(pts_of_file[fn]))
            # the points the first tree already found near need no second look
            todo = ~(d < tol)
            if todo.any():
                d[todo] = np.minimum(d[todo], own_kd[fn].query(
                    wp[todo], distance_upper_bound=bound)[0])
        return d

    mass = MassModel(tree)

    def _placed(key, world):
        """Where the part at ``key`` the graph records is: a part of an
        opposite-hand configuration is reflected in its own frame
        (:meth:`~.mass_model.MassModel.own_reflection`)."""
        world = np.array(world, float).reshape(4, 4)
        node = tree.find(key)
        try:
            signs = mass.own_reflection(node) if node is not None else None
        except ValueError:
            signs = None    # the build places such a part turned, too
        return world if signs is None else world @ np.diag([*signs, 1.0])

    rng = np.random.RandomState(0)
    dropped = []
    drawn = 0
    for key, wl in dwld.items():
        nm2 = key.split("/")[-1]
        mf = _leaf_mesh(key)
        if not mf:
            continue
        if nm2 in skip_components or key in skip_components:
            continue        # geometry-free on purpose (frame-only / mass-only)
        verts = _verts(package_path(pkg_dir, mf))
        if verts is None:
            continue
        W = T_align @ _placed(key, wl)
        sample = verts[rng.choice(len(verts), min(60, len(verts)), replace=False)]
        wp = (W[:3, :3] @ sample.T).T + W[:3, 3]
        d = _nearest(_file_of(mf), wp)
        frac = float((d < tol).mean())
        if frac < min_frac:
            dropped.append(nm2)
        else:
            drawn += 1
    if not votes and dropped and not drawn:
        print(f"      note: dropped-geometry check cannot check this URDF: no "
              f"alignment -- no visual could be paired with the component it "
              f"draws, so {len(dropped)} component instance(s) were not "
              f"checked")
        return []
    # de-dup, keep order
    seen = set()
    uniq = [d for d in dropped if not (d in seen or seen.add(d))]
    if uniq:
        print(f"      WARNING: {len(uniq)} component(s) have geometry that is "
              f"MISSING from the URDF (likely hidden in a non-expanded "
              f"sub-assembly whose composed mesh omits them -- add them to "
              f"`expand:`):")
        for nm2 in uniq:
            print(f"        - {nm2}")
    return uniq
