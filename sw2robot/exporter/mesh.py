"""Export each link's geometry to a coloured .3dxml (part-local coordinates).

Meshes are emitted ONCE per unique part file (instances share geometry).  We
prefer the already-loaded ``GetModelDoc2`` of a component; when that is not
available (sub-assemblies, lightweight parts) we open the referenced file
directly with the full-load flag.  Nothing is ever saved -- exports use the
Copy option so the source documents are never dirtied, and opened files are
closed afterwards.
"""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import shutil
import tempfile
import threading
import xml.etree.ElementTree as ET
import zipfile
from xml.sax.saxutils import escape as xml_escape

from sw2robot._cached_file import remove_folder, replace_file
from sw2robot._text_io import open_lf

from . import read_failures, write_failure
from .instance_tree import instances_subassembly, split_subgraph_key
from .pbr import mesh_to_glb
from .swcom import (
    SW_DOC_PART,
    SW_OPEN_SILENT,
    SW_SAVEAS_COPY,
    SW_SAVEAS_SILENT,
    _win_path_key,
    as_iface,
    component_identity,
    doc_type_for,
    is_dead_com_error,
    is_embedded,
    open_doc6,
    raise_if_dead,
    safe_call,
    safe_prop,
    saved_in,
    session_path,
    show_configuration,
)
from .write_failure import (
    OutputNotWritten,
    raise_if_not_written,
    raise_if_save_refused,
    write_room,
)

_SAVE_OPTS = SW_SAVEAS_SILENT | SW_SAVEAS_COPY  # 3
# SolidWorks' SaveAs writes no file at a path over 256 characters: it returns
# swFileSaveError_e 2048 (swFileSaveAsNameExceedsMaxPathLength) and writes
# NOTHING.  That looked like flaky mesh export -- on one humanoid, 97 of 287
# meshes "randomly" failed, and which ones changed between runs -- but it is
# exactly deterministic: every file written was <=245 chars and every file
# refused was >=257, and the set moved only because two output directories
# differed by a character.  So SaveAs never sees the package's path: it writes
# in a short folder of ours (see save_as_into), and only Python's limit
# (write_failure.longest_path) applies to the package.  This one matters only
# when the system temp folder itself is that long.
_SAVE_AS_MAX_PATH = 256
# The longest file name (one path component) NTFS and most POSIX file systems
# take; binds only when long paths are on (write_failure.longest_path).
_MAX_NAME = 255
# a 3DXML below this is just the empty-document envelope (no tessellation);
# lightweight sub-assemblies produce ~850 B files that LOOK successful
_MIN_MESH_BYTES = 2000

# Opening certain (usually imported/downloaded) part files CRASHES the whole
# SolidWorks process; every later COM call then fails with RPC disconnect.
# Remember the files that were in flight when a crash happened so the batch
# retry (fresh session) skips just their meshes instead of dying again.
_crash_suspects = set()
_recent_opens = []
# meshes/<file>.glb -> source part path, for per-part meshes persisted while
# composing a sub-assembly (so two parts that sanitize to the same name never
# clobber each other across the several compose passes in one extract)
_persisted = {}


# The fewest characters of a mesh name's stem a cut keeps (hash included):
# the shortest mesh name mesh_out_path may produce is this plus the extension.
SHORTEST_CUT = 10


def mesh_out_path(meshes_dir, base, ext=".3dxml"):
    """``meshes_dir/<base><ext>``, with ``base`` shortened if writing the
    result would breach the longest path this process can write
    (:func:`~.write_failure.longest_mesh_path`, asked of :func:`~.write_failure.
    write_room`, so the temporary file beside it fits too) or the name
    :data:`_MAX_NAME`.

    The names are generated (``<sub-assembly>__<link>``), so they get long
    exactly where assemblies nest deeply -- and the output directory the user
    picked eats into the same budget.  Truncating with a hash of the full name
    keeps them unique and, crucially, STABLE across runs, so the mesh cache
    still recognises its own files.  A name that already fits is returned
    untouched, so ordinary exports keep the names they have always had.  A
    folder too long for even the shortest cut name (:data:`SHORTEST_CUT`) is
    refused before a run starts (:mod:`~.output_room`)."""
    limit = write_failure.longest_mesh_path()
    whole = os.path.join(meshes_dir, base + ext)
    if write_room(whole) <= limit and len(base + ext) <= _MAX_NAME:
        return whole
    # a cut name is at least SHORTEST_CUT + len(ext) characters, never
    # shorter than its temporary file's, so it fits when its length does
    keep = min(limit - len(os.path.abspath(meshes_dir)) - 1,
               _MAX_NAME) - len(ext)
    digest = hashlib.md5(base.encode("utf-8")).hexdigest()[:8]
    if keep < SHORTEST_CUT:           # the directory alone is already hopeless
        print(f"      WARN: {meshes_dir} is too deep for mesh names; "
              f"exports may fail -- use a shorter -o path")
        keep = SHORTEST_CUT
    return os.path.join(meshes_dir, base[:keep - 9] + "_" + digest + ext)


def _open_doc(app, path):
    """OpenDoc6 with crash bookkeeping; None on (non-fatal) failure."""
    if path in _crash_suspects:
        print(f"  (skipping {os.path.basename(path)} -- it crashed "
              f"SolidWorks earlier; no mesh)")
        return None
    _recent_opens.append(path)
    del _recent_opens[:-2]                  # keep the last two
    try:
        doc, _err, _warn = open_doc6(app, path, doc_type_for(path),
                                     SW_OPEN_SILENT | 0x80)
        return doc
    except Exception as e:
        if is_dead_com_error(e):
            _crash_suspects.update(_recent_opens)
            print(f"  SolidWorks DIED around "
                  f"{os.path.basename(path)}; blacklisting recent file(s) "
                  f"for the retry: "
                  f"{[os.path.basename(p) for p in _recent_opens]}")
            raise_if_dead(e, "mesh export (opening the file)", path)
        print(f"  open failed for {os.path.basename(path)}: {e!r}")
        return None


_REF3D = re.compile(rb"<Reference3D\b[^>]*>")
_XML_NAME = re.compile(rb'\bname="([^"]*)"')


def _dedupe_reference_names(raw):
    """``(xml, renamed)`` -- make every ``Reference3D`` name in a 3DXML
    structure unique, keeping the first of each.

    SolidWorks writes ONE tessellation per CONFIGURATION, so a part used with
    two configurations lands in the file as two ``Reference3D`` nodes carrying
    the SAME name.  That is valid -- the structure is driven by ``id``, and the
    name is only a label -- but trimesh's reader re-keys geometry BY NAME
    ("remap geometry names from id numbers to the name string",
    trimesh/exchange/threedxml.py), so the second silently overwrites the
    first and every instance is then drawn with whichever variant survived: a
    mirrored bracket on the wrong side, a spacer 8 mm short.  Both the editor's
    viewer and the ROS export read these files through trimesh.

    Renaming the duplicates costs nothing structurally and fixes all of them.
    The suffix is appended to the RAW attribute bytes, so an XML-escaped or
    CJK name is never re-encoded."""
    seen = {}
    n = 0

    def sub(m):
        nonlocal n
        tag = m.group(0)
        mn = _XML_NAME.search(tag)
        if mn is None:
            return tag
        raw_name = mn.group(1)
        seen[raw_name] = seen.get(raw_name, 0) + 1
        if seen[raw_name] == 1:
            return tag
        n += 1
        new = raw_name + b"__" + str(seen[raw_name]).encode()
        return tag[:mn.start(1)] + new + tag[mn.end(1):]

    return _REF3D.sub(sub, raw), n


# the 3DXML <Header> SolidWorks writes into the root structure file:
#   <Header><SchemaVersion>4.2</SchemaVersion><Title>~sw2robot</Title>
#   <Author>WINDOWS-LOGIN</Author><Generator>SOLIDWORKS 2024 SP5.0</Generator>
#   <Created>2026-10-30</Created></Header>
_HEADER = re.compile(rb"<Header>.*?</Header>", re.S)
# what the exporter's temp SaveAs name leaves in <Title> (see _save_3dxml)
_TEMP_TITLE = b"~sw2robot"
# the author to stamp on every 3DXML in a package; unset keeps what SolidWorks
# wrote (the Windows login), set-but-empty clears it
AUTHOR_ENV = "SW2URDF_3DXML_AUTHOR"


def _header_field(header, tag, value):
    """``header`` with ``<tag>`` holding ``value`` (raw, already-escaped
    bytes), added before ``</Header>`` if SolidWorks left it out."""
    field = re.compile(rb"<%s>.*?</%s>|<%s\s*/>" % (tag, tag, tag), re.S)
    new = b"<%s>%s</%s>" % (tag, value, tag)
    if field.search(header):
        return field.sub(lambda m: new, header, count=1)
    return header.replace(b"</Header>", new + b"</Header>", 1)


def _set_header(raw, author=None, title=None):
    """``(xml, changed)`` -- the root structure ``raw`` with its ``<Header>``
    ``<Author>`` set to ``author`` and a ``<Title>`` that is the exporter's
    temp file name (``~sw2robot``) replaced by ``title``.

    SolidWorks fills ``<Author>`` with the Windows login of whoever exported,
    so a package committed to a public repository publishes it; nothing in the
    SaveAs options controls it.  ``None`` leaves a field as it is.  Text is
    XML-escaped and UTF-8 encoded, the encoding SolidWorks declares."""
    m = _HEADER.search(raw)
    if m is None:
        return raw, False
    header = m.group(0)
    if author is not None:
        header = _header_field(header, b"Author",
                               xml_escape(author).encode("utf-8"))
    if title is not None and re.search(
            rb"<Title>%s</Title>" % re.escape(_TEMP_TITLE), header):
        header = _header_field(header, b"Title",
                               xml_escape(title).encode("utf-8"))
    if header == m.group(0):
        return raw, False
    return raw[:m.start()] + header + raw[m.end():], True


def set_3dxml_header(path, author=None):
    """Rewrite the ``<Header>`` of the 3DXML at ``path`` in place: ``author``
    as its ``<Author>`` (``None`` = keep), and the temp ``~sw2robot`` title
    replaced by the file's own name.  Returns whether the file changed.
    Best-effort like :func:`_unique_part_names`."""
    title = os.path.splitext(os.path.basename(path))[0]
    changed = _rewrite_root(
        path, lambda raw: _set_header(raw, author=author, title=title)[0])
    return bool(changed)


def stamp_3dxml_headers(paths, author=None):
    """:func:`set_3dxml_header` over ``paths``; ``author`` defaults to the
    ``SW2URDF_3DXML_AUTHOR`` environment variable (unset = keep SolidWorks'
    value).  Returns how many files changed.

    Run over the finished package, not inside the SaveAs, so meshes reused
    from the cache get the same author as freshly exported ones."""
    if author is None:
        author = os.environ.get(AUTHOR_ENV)
    return sum(set_3dxml_header(p, author=author) for p in paths)


def _rewrite_root(path, fix):
    """Apply ``fix(raw) -> raw`` to the root structure file of the 3DXML at
    ``path`` (the one ``Manifest.xml`` names) and rewrite the archive in place
    if it changed.  Returns True when rewritten, False when ``fix`` changed
    nothing or the file could not be read or written -- any failure leaves the
    original untouched."""
    try:
        with zipfile.ZipFile(path) as z:
            root_name = None
            try:
                man = ET.fromstring(z.read("Manifest.xml"))
                root_name = next(
                    (e.text for e in man.iter()
                     if e.tag.split("}")[-1] == "Root" and e.text), None)
            except KeyError:
                pass
            if root_name is None or root_name not in z.namelist():
                return False
            raw = z.read(root_name)
            fixed = fix(raw)
            if fixed == raw:
                return False
            items = [(i, z.read(i.filename)) for i in z.infolist()]
    except (OSError, zipfile.BadZipFile, ET.ParseError) as e:
        print(f"    could not inspect {os.path.basename(path)}: {e!r}")
        return False

    def write(tmp):
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as out:
            for info, data in items:
                zi = zipfile.ZipInfo(info.filename, _safe_date(info.date_time))
                zi.compress_type = info.compress_type
                zi.external_attr = info.external_attr
                out.writestr(zi, fixed if info.filename == root_name else data)

    try:
        replace_file(path, write)
    except OSError as e:
        print(f"    could not rewrite {os.path.basename(path)}: {e!r}")
        return False
    return True


def _unique_part_names(path):
    """Rewrite ``path`` in place so no two ``Reference3D`` share a name.

    Returns how many were renamed (0 = the file was already unambiguous and
    nothing was rewritten).  Best-effort: any failure leaves the original file
    untouched, since a mesh with ambiguous names still beats no mesh."""
    renamed = 0

    def fix(raw):
        nonlocal renamed
        fixed, renamed = _dedupe_reference_names(raw)
        return fixed

    return renamed if _rewrite_root(path, fix) else 0


def _declared_counts(path):
    """``(tessellations, part instances)`` the 3DXML itself declares, or None.

    Read straight from the file's own product structure, so it is what
    SolidWorks says it wrote -- the yardstick a loader has to match."""
    try:
        with zipfile.ZipFile(path) as z:
            man = ET.fromstring(z.read("Manifest.xml"))
            root_name = next(
                (e.text for e in man.iter()
                 if e.tag.split("}")[-1] == "Root" and e.text), None)
            if root_name is None or root_name not in z.namelist():
                return None
            root = ET.fromstring(z.read(root_name))
    except (OSError, KeyError, StopIteration, zipfile.BadZipFile,
            ET.ParseError):
        return None

    def tag(e):
        return e.tag.split("}")[-1]

    # a Reference3D that owns an InstanceRep carries geometry; one that does
    # not is a sub-assembly node and draws nothing itself
    with_geometry = set()
    for e in root.iter():
        if tag(e) == "InstanceRep":
            for ch in e:
                if tag(ch) == "IsAggregatedBy":
                    with_geometry.add(ch.text)
    # An Instance3D element is written once under its parent reference, but a
    # sub-assembly instanced k times repeats every placement inside it k
    # times -- and the loader yields one node per EXPANDED placement.  So walk
    # the instance tree down from the root and count leaves, not elements.
    children = {}
    instanced = set()
    root_id = None
    for e in root.iter():
        t = tag(e)
        if t == "ProductStructure":
            root_id = e.get("root") or root_id
        elif t == "Instance3D":
            parent = child = None
            for ch in e:
                if tag(ch) == "IsAggregatedBy":
                    parent = ch.text
                elif tag(ch) == "IsInstanceOf":
                    child = ch.text
            if child is not None:
                children.setdefault(parent, []).append(child)
                instanced.add(child)
    if root_id is not None:
        # an Instance3D with no parent recorded hangs off the root
        children.setdefault(root_id, []).extend(children.pop(None, []))
        roots = [root_id]
    else:
        roots = [r for r in children if r not in instanced]

    placements = {}

    def leaves(ref, seen=()):
        if ref in placements:
            return placements[ref]
        if ref in seen:                 # a malformed, cyclic tree
            return 0
        n = sum((c in with_geometry) + leaves(c, (*seen, ref))
                for c in children.get(ref, ()))
        placements[ref] = n
        return n

    return len(with_geometry), sum(leaves(r) for r in roots)


def verify_mesh(path):
    """``None`` if the mesh reads back whole, else a one-line complaint.

    The export hands geometry to a third-party loader and never sees it again,
    so anything the loader drops or merges is silently WRONG output: two
    configuration variants of one part collapsed into one shape, superimposed,
    and the part COUNT still looked right, which is why it went unnoticed.
    Comparing the file's own declared counts against what the loader returns
    turns that class of failure -- not just the one we know about -- into a
    visible one."""
    declared = _declared_counts(path)
    if declared is None:
        return None                     # not a structured 3DXML; nothing to check
    n_geom, n_inst = declared
    try:
        import trimesh
        scene = trimesh.load(path)
    except Exception as e:
        return f"{os.path.basename(path)}: could not be read back ({e!r})"
    got_geom = len(getattr(scene, "geometry", {}) or {})
    got_nodes = len(getattr(getattr(scene, "graph", None),
                            "nodes_geometry", []) or [])
    if got_geom != n_geom:
        return (f"{os.path.basename(path)}: declares {n_geom} shape(s) but "
                f"reads back as {got_geom} -- geometry was merged or dropped")
    # A single-PART export has no Instance3D at all: the root reference IS the
    # geometry, and the loader still yields one node.  Only an assembly, which
    # does declare its instances, can be checked this way.
    if n_inst and got_nodes != n_inst:
        return (f"{os.path.basename(path)}: declares {n_inst} instance(s) but "
                f"reads back as {got_nodes} -- placements were lost")
    return None


def _verify_one(path):
    """``(path, complaint or None)`` -- never raises, so one bad mesh cannot
    take down a pool worker (or the export)."""
    try:
        return path, verify_mesh(path)
    except Exception as e:
        return path, f"{os.path.basename(path)}: verification raised {e!r}"


# Below this many meshes a pool costs more to start than it saves.
_VERIFY_POOL_MIN = 6
# More workers stop paying: the wall clock floors at the single biggest mesh
# (measured, one whole-assembly 3DXML was 8s of a 20.7s total), so past this the
# extra interpreter startups are pure loss.
_VERIFY_POOL_MAX_WORKERS = 8


def _verify_parallel(paths):
    """``{path: complaint or None}``, or None when a pool is not usable here.

    Reading the meshes back is the one stage of an export that never touches
    SolidWorks, so it is the only one that can use more than one core.  It has
    to be PROCESSES: measured over 69 meshes, threads made it **7x slower**
    (20.7 s -> 149 s at 12 threads) because the 3DXML loader is pure Python and
    the workers only fight over the GIL, while 12 processes gave 1.96x.  The
    biggest file is submitted first so it is not left as a lone straggler.

    Returns None (caller falls back to serial) rather than raising: a machine
    that cannot spawn -- sandbox, exhausted handles, a frozen build whose
    launcher lacks ``multiprocessing.freeze_support()`` -- must still export.
    """
    if len(paths) < _VERIFY_POOL_MIN:
        return None
    workers = min(os.cpu_count() or 1, _VERIFY_POOL_MAX_WORKERS)
    if workers < 2:
        return None
    try:
        # longest first: with one 8s mesh among 69, scheduling order decides
        # whether the run ends at 8s or at 8s + everything else
        ordered = sorted(paths, key=lambda p: -os.path.getsize(p))
    except OSError:
        ordered = list(paths)
    try:
        from sw2robot._process_pool import process_pool
        with process_pool(workers) as pool:
            return dict(pool.map(_verify_one, ordered))
    except Exception as e:
        print(f"      note: mesh verification fell back to one core ({e!r})")
        return None


def verify_meshes(paths, say=None):
    """Check every written mesh reads back whole; return the complaints."""
    paths = list(paths)
    done = _verify_parallel(paths)
    bad = []
    # report in the caller's order, not the order the pool happened to finish
    for p in paths:
        if done is not None:
            problem = done.get(p)
        else:
            _, problem = _verify_one(p)
        if problem:
            bad.append(problem)
            print(f"      MESH FIDELITY: {problem}")
    if say:
        # plain ASCII: this can reach a cp932 console that has not been through
        # _tolerant_console(), and a status line must never raise
        say(f"verified {len(paths)} mesh(es)"
            + (f" -- {len(bad)} PROBLEM(S), see the log" if bad
               else " -- all read back whole"))
    return bad


def _safe_date(dt):
    """A zip date these files can actually be written with.  SolidWorks stamps
    3DXML entries with impossible dates (day 0, month 13), which zipfile
    refuses to pack -- fall back to the DOS epoch rather than lose the entry."""
    try:
        y, mo, d, h, mi, s = dt
        if 1980 <= y <= 2107 and 1 <= mo <= 12 and 1 <= d <= 31 \
                and 0 <= h <= 23 and 0 <= mi <= 59 and 0 <= s <= 59:
            return dt
    except (TypeError, ValueError):
        pass
    return (1980, 1, 1, 0, 0, 0)


class _Rejected(Exception):
    """A written mesh is not kept (too small, or refused); nothing replaced."""


# the temp file name SolidWorks' SaveAs writes a 3DXML to: its stem is the
# _TEMP_TITLE the header stamping replaces
_SAVE_AS_NAME = _TEMP_TITLE.decode() + ".3dxml"


def _keep_if_big(export, min_bytes):
    """A ``write`` for :func:`replace_file` that runs ``export(tmp)`` and
    refuses (:class:`_Rejected`) a file of ``min_bytes`` or fewer."""
    def write(tmp):
        export(tmp)
        if not (os.path.exists(tmp) and os.path.getsize(tmp) > min_bytes):
            raise _Rejected("too small")
    return write


# SolidWorks saves one file at a time
_SAVE_AS_LOCK = threading.Lock()


def save_as_into(out_path, save_as, step):
    """Have SolidWorks' SaveAs write ``out_path``, at a short path of ours.

    Every SaveAs goes through here.  ``save_as(short)`` runs SaveAs on
    ``short``: the fixed name :data:`_SAVE_AS_NAME` (SaveAs picks the format
    by the extension and writes the file's stem into ``<Title>``, see
    :data:`_TEMP_TITLE`) in a new folder of ours in the system temp folder,
    so SolidWorks' own path limit (:data:`_SAVE_AS_MAX_PATH`) never meets the
    package's path, and an absolute one (SolidWorks resolves a relative path
    against its own working directory).  ``save_as`` may fix the file there,
    and returns whether it is to be kept.  The kept file is then copied next
    to ``out_path`` and put in place by :func:`replace_file`: the temp folder
    may be on another drive, where ``os.replace`` cannot move it, and a
    reader never sees a half-written file.  The temp folder is removed
    whatever happens (a SolidWorks that died mid-SaveAs included), by
    :func:`remove_folder`: a removal Windows refuses (a virus scanner or
    SolidWorks still holds the file) is retried, and one still refused is
    reported and the folder left, never changing what this returns or
    raises.  A folder a dead run left is not removed here: whether another
    run's SaveAs still uses it cannot be told.

    Returns whether ``out_path`` was written.  Raises
    :class:`OutputNotWritten` naming ``out_path`` when it cannot be written
    (the folder refuses it, the disk is full, the path is too long), or when
    the temp folder is too long for SaveAs; whatever ``save_as`` raised
    otherwise."""
    out_path = os.path.abspath(out_path)
    with _SAVE_AS_LOCK:
        # in tempfile.gettempdir(), the system temp folder
        folder = tempfile.mkdtemp(prefix="sw2robot_")
        try:
            short = os.path.join(folder, _SAVE_AS_NAME)
            if len(short) > _SAVE_AS_MAX_PATH:
                raise OutputNotWritten(
                    step, out_path,
                    f"SolidWorks cannot save at {short}: the temporary "
                    f"folder is longer than its {_SAVE_AS_MAX_PATH}-character "
                    f"limit; set TEMP to a shorter folder")
            if not save_as(short):
                return False
            try:
                replace_file(out_path,
                             lambda tmp: shutil.copyfile(short, tmp))
            except OSError as e:
                raise OutputNotWritten(step, out_path, e) from e
            return True
        finally:
            remove_folder(folder)


def _save_3dxml(model_doc, out_path):
    # write at a short temp path and put the file in place on success
    # (save_as_into, the one choke point every 3DXML export goes through): a
    # SolidWorks crash mid-SaveAs must not leave a partial file that later
    # passes the size-based reuse checks.
    out_path = os.path.abspath(out_path)
    ext = as_iface(model_doc.Extension, "IModelDocExtension")

    def write(tmp):
        res = ext.SaveAs(tmp, 0, _SAVE_OPTS, None, 0, 0)
        ok = bool(res[0]) if isinstance(res, (tuple, list)) else bool(res)
        if not (ok and os.path.exists(tmp)):
            # no file: a part without geometry, or a refused write that
            # SaveAs reported only by its result
            raise_if_save_refused(out_path, "mesh export", tmp)
        if not (ok and os.path.exists(tmp)
                and os.path.getsize(tmp) >= _MIN_MESH_BYTES):
            # say WHY: a res=True but tiny file is the empty-envelope failure
            # mode (hollow/lightweight doc), distinct from SaveAs refusing
            sz = os.path.getsize(tmp) if os.path.exists(tmp) else -1
            raise _Rejected(f"res={res} size={sz}")
        # one tessellation per configuration means same-named Reference3D
        # nodes, which collapse to one geometry in trimesh -- see
        # _dedupe_reference_names.  Every 3DXML we write goes through here.
        n = _unique_part_names(tmp)
        if n:
            print(f"    {os.path.basename(out_path)}: disambiguated {n} "
                  f"config variant(s) sharing a part name")
        return True

    try:
        save_as_into(out_path, write, "mesh export")
    except _Rejected as e:
        print(f"    3dxml rejected for {os.path.basename(out_path)}: {e}")
        return False
    _TEXTURES_OF[_texture_key(out_path)] = _texture_files(model_doc)
    return True


def _mtime_or_none(path):
    """``os.path.getmtime(path)``, or None when the file cannot be read."""
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


class CadSources:
    """The files the shape of each component comes from, for one extraction.

    A part's shape comes from the file it is saved in
    (:func:`~.swcom.saved_in`).  A sub-assembly's comes from its ``.SLDASM``
    AND every part and assembly below it, at any depth: saving a part inside
    it leaves the ``.SLDASM`` as it was.  The tree is the one the extraction
    already read (``subgraphs`` of :func:`~.model.extract_subgraphs`, keyed
    by file, or by file and configuration), so no COM call is made here; the
    dict is read when asked, so keys added later (other configurations) count.
    Each file's mtime is read once per instance, i.e. once per extraction.
    """

    def __init__(self, subgraphs=None):
        self._subgraphs = subgraphs if subgraphs is not None else {}
        self._children = None
        self._indexed = -1
        self._mtimes = {}

    def _children_of(self, path):
        if self._indexed != len(self._subgraphs):
            self._children = {}
            for key, value in self._subgraphs.items():
                file, _config = split_subgraph_key(key)
                kids = self._children.setdefault(_texture_key(file), [])
                kids += [c.part_path for c in value[0] if c.part_path]
            self._indexed = len(self._subgraphs)
        return self._children.get(_texture_key(path), ())

    def below(self, path):
        """The component identities below ``path`` at any depth (not
        ``path`` itself); empty for a part."""
        seen, out, work = {_texture_key(path)}, [], [path]
        while work:
            for child in self._children_of(work.pop()):
                key = _texture_key(child)
                if key not in seen:
                    seen.add(key)
                    out.append(child)
                    work.append(child)
        return out

    def mtime(self, file):
        key = _texture_key(file)
        if key not in self._mtimes:
            self._mtimes[key] = _mtime_or_none(file)
        return self._mtimes[key]


def _cache_is_fresh(cand, source_path, sources=None):
    """Whether a cached mesh may be reused instead of made again.

    This is THE rule for reusing a file made from CAD; every reuse asks it.
    Reuse only when the cache is real geometry (``>= _MIN_MESH_BYTES``) AND at
    least as new as every file its shape comes from.  The reuse-by-name
    shortcut speeds up re-runs, but keyed on the name alone it also survives a
    CAD EDIT: the edited part re-exports to the same ``<name>.3dxml`` the old
    (stale) file already occupies, so without this mtime gate the change is
    silently masked until the user wipes ``%TEMP%\\sw2robot\\output``.

    The files are the one ``source_path`` is saved in
    (:func:`~.swcom.saved_in`: for a component kept inside its parent
    assembly, that parent) and, with ``sources`` (a :class:`CadSources`),
    the files of everything below it -- for a sub-assembly, its parts and
    assemblies at any depth.  Without ``sources`` only the first is known.

    If the own file's mtime can't be read (part moved/renamed away), fall back
    to reusing the cache -- we could not re-export it anyway.  Not so for a
    component kept inside its parent: when the parent's file cannot be found
    its age is unknown, and the cache is not fresh.  A file BELOW that cannot
    be found is left out: SolidWorks cannot load it either, so a new export
    would not hold its newer shape, and a machine missing one library folder
    would otherwise export every sub-assembly again on every run."""
    try:
        if not (os.path.exists(cand)
                and os.path.getsize(cand) >= _MIN_MESH_BYTES):
            return False
        made = os.path.getmtime(cand)
    except OSError:
        return False
    mtime = sources.mtime if sources is not None else _mtime_or_none
    source = saved_in(source_path)
    if source is None:
        return False
    own = mtime(source)
    if own is None:
        return not is_embedded(source_path)
    if made < own:
        return False
    for child in (sources.below(source_path) if sources is not None else ()):
        file = saved_in(child)
        when = mtime(file) if file is not None else None
        if when is not None and made < when:
            return False
    return True


# meshes/<MANIFEST>: which (part file, configuration) produced each cached
# mesh.  The cache is keyed on the LINK NAME, and a .3dxml carries no record of
# the configuration it was tessellated from -- so after the user switches a
# part (or the assembly) to another configuration, the previous config's mesh
# sits at exactly the filename the new one would take, passes the mtime gate
# (the .SLDPRT itself did not change) and is reused: the export then MIXES
# geometry from two configurations.  The manifest makes the cached config
# checkable, so a config change invalidates just the meshes it affects.
_CACHE_MANIFEST = "cache_manifest.json"


def _manifest_load(meshes_dir):
    try:
        with open(os.path.join(meshes_dir, _CACHE_MANIFEST),
                  encoding="utf-8") as f:
            man = json.load(f)
        return man if isinstance(man, dict) else {}
    except (OSError, ValueError):
        return {}


# the image files each 3DXML's textures came from: :func:`_save_3dxml` notes them
# (it has the document), :func:`_manifest_record` keeps them with their mtimes.
# A texture appearance references its image by path and the 3DXML embeds a copy,
# so an image changed on disk leaves the part file -- and the mtime gate --
# untouched: the cached mesh kept the old image (a washer's retextured faces).
_TEXTURES_OF = {}


def _texture_key(path):
    """The key a mesh's noted textures are kept under: the callers pass the
    same file as an absolute (``_save_3dxml``) or a relative path."""
    return os.path.normcase(os.path.abspath(path))


def _texture_files(model_doc):
    """The image files of the document's texture appearances (absolute
    paths, sorted), read from ``GetRenderMaterials2``; best-effort: a COM
    failure gives none."""
    try:
        ext = as_iface(model_doc, "IModelDoc2").Extension
        mats = as_iface(ext, "IModelDocExtension").GetRenderMaterials2(1, None)
    except Exception as e:
        read_failures.record(read_failures.APPEARANCE,
                             safe_prop(model_doc, "GetPathName"), e,
                             "its textures could not be read")
        return []
    out = set()
    for mat in mats or ():
        try:
            name = getattr(mat, "TextureFilename", None)
        except Exception as e:
            read_failures.record(read_failures.APPEARANCE,
                                 safe_prop(model_doc, "GetPathName"), e,
                                 "a texture could not be read")
            name = None
        if name:
            out.add(os.path.abspath(str(name)))
    return sorted(out)


def _mtimes(paths):
    out = {}
    for p in paths:
        try:
            out[p] = os.path.getmtime(p)
        except OSError:
            out[p] = None
    return out


def _manifest_record(meshes_dir, mesh_path, source_path, config, textures=None):
    """Remember that ``mesh_path`` holds ``source_path`` @ ``config``, and the
    texture images it was made with (``textures``, or those
    :func:`_save_3dxml` noted for it) with their mtimes."""
    if not meshes_dir:
        return
    if textures is None:
        textures = _TEXTURES_OF.pop(_texture_key(mesh_path), [])
    entry = {"source": str(source_path), "config": config or None,
             "textures": _mtimes(textures)}

    def write(tmp):
        # read under the manifest's lock, so a parallel record is not lost
        man = _manifest_load(meshes_dir)
        man[os.path.basename(mesh_path)] = entry
        with open_lf(tmp) as f:
            json.dump(man, f, ensure_ascii=False, indent=1, sort_keys=True)

    try:
        replace_file(os.path.join(meshes_dir, _CACHE_MANIFEST), write)
    except OSError as e:
        print(f"    could not update the mesh cache manifest: {e!r}")


def _cache_holds_config(meshes_dir, cand, config):
    """Whether the cached ``cand`` is known to hold ``config``'s geometry.

    A mesh with no manifest entry is of UNKNOWN configuration (written by an
    older version, or by hand), so it is refused rather than trusted -- one
    slower extract beats silently mixing two configurations."""
    if not meshes_dir:
        return False
    rec = _manifest_load(meshes_dir).get(os.path.basename(cand))
    if not isinstance(rec, dict):
        return False
    return (rec.get("config") or None) == (config or None)


def _cache_textures_unchanged(meshes_dir, cand):
    """Whether the texture images the cached ``cand`` was made with are all
    still as they were (same mtime).  A record without them (an older
    sw2robot's) is refused, as an unrecorded configuration is."""
    if not meshes_dir:
        return False
    rec = _manifest_load(meshes_dir).get(os.path.basename(cand))
    if not isinstance(rec, dict) or not isinstance(rec.get("textures"), dict):
        return False
    return _mtimes(rec["textures"]) == rec["textures"]


def _cache_holds_source(meshes_dir, cand, source_path):
    """Whether the manifest records the cached ``cand`` as made from the file
    ``source_path``.

    The cache is keyed on the link name, and a part swapped for ANOTHER file of
    the same name (``vendor_b/servo.SLDPRT`` for ``vendor_a/servo.SLDPRT``)
    keeps the link name; if that other file is older than the mesh the mtime
    gate passes too.  So the recorded source must name the same file.  Paths
    are compared as Windows compares them (:func:`~.swcom._win_path_key`:
    case and either slash); a CAD folder moved or copied elsewhere therefore
    no longer matches and its meshes are exported again -- slower, never
    wrong.

    A record without ``source`` is refused.  Every sw2robot that writes
    ``textures`` also writes ``source``, and a record without ``textures`` is
    already refused by :func:`_cache_textures_unchanged`, so this throws away
    no mesh that was reused before; only a record written by hand loses it."""
    if not meshes_dir:
        return False
    rec = _manifest_load(meshes_dir).get(os.path.basename(cand))
    if not isinstance(rec, dict) or not rec.get("source") or not source_path:
        return False
    return _win_path_key(str(rec["source"])) == _win_path_key(str(source_path))


def _cache_reusable(meshes_dir, cand, source_path, config, sources=None):
    """THE rule for reusing a cached mesh of a part file in an extraction:
    ``cand`` may stand for ``source_path`` @ ``config`` when it is real
    geometry as new as its CAD (:func:`_cache_is_fresh`), made from that very
    file (:func:`_cache_holds_source`), on that configuration
    (:func:`_cache_holds_config`), with the same texture images
    (:func:`_cache_textures_unchanged`).  Every exporter of part meshes asks
    this, and nothing else."""
    return (_cache_is_fresh(cand, source_path, sources)
            and _cache_holds_source(meshes_dir, cand, source_path)
            and _cache_holds_config(meshes_dir, cand, config)
            and _cache_textures_unchanged(meshes_dir, cand))


def _refresh_mass_with_config(app, comp):
    """Re-read material/density/mass properties on the instance's OWN
    configuration.  The values captured during the graph walk came from the
    shared doc's ACTIVE config -- wrong for the other variants of a
    length-configured part."""
    md = _open_doc(app, comp.part_path)
    if md is None:
        return
    try:
        _show_config(md, getattr(comp, "configuration", None))
        from .model import _read_part_props
        material, density, sw, appearance = _read_part_props(md)
        if material:
            comp.material = material
        if appearance:
            comp.appearance = appearance
        if density:
            comp.density = density
        sw = sw or {}
        if sw.get("mass"):
            comp.sw_mass = sw["mass"]
            comp.sw_com = sw.get("com")
            comp.sw_inertia = sw.get("inertia")
    finally:
        try:
            app.CloseDoc(safe_prop(md, "GetTitle"))
        except Exception:
            pass


def export_meshes(app, doc, comps, meshes_dir, progress=None, by_path=None,
                  sources=None):
    """Fill ``component.mesh_file`` for every component; return mesh count.

    ``progress(done, total, name)`` -- if given -- is called as each unique part
    is about to be exported, so a UI can show "mesh 7/34: <link>".  ``total`` is
    the number of distinct part files (instances share geometry, so it is < the
    component count).  ``by_path`` (part_path -> relative mesh file) may be
    shared with :func:`export_subgraph_meshes` so a part used both at the top
    level and inside a sub-assembly is exported once.  ``sources`` (a
    :class:`CadSources`) says which files a cached mesh must be as new as."""
    os.makedirs(meshes_dir, exist_ok=True)

    # map component Name2 -> live typed IComponent2 (for GetModelDoc2)
    live = {}
    for c in list(safe_call(doc, "GetComponents", True) or []):
        ct = as_iface(c, "IComponent2")
        live[safe_prop(ct, "Name2")] = ct

    total = len({c.part_path for c in comps if c.part_path})
    if by_path is None:
        by_path = {}   # (part_path, configuration) -> relative mesh file
    # part files whose instances reference DIFFERENT configurations carry
    # per-instance geometry (a length-configured tube): the shared in-session
    # doc shows only ONE config, so export those instances standalone, each on
    # its own configuration, and re-read their mass properties the same way
    cfgs_of = {}
    for c in comps:
        if c.part_path:
            cfgs_of.setdefault(c.part_path, set()).add(
                getattr(c, "configuration", None))
    divergent = {pth for pth, cc in cfgs_of.items() if len(cc) > 1}
    if divergent:
        print(f"      {len(divergent)} part file(s) used with differing "
              f"configurations -> per-instance meshes")
    n = 0
    for comp in comps:
        why = []
        path = comp.part_path
        cfg = getattr(comp, "configuration", None)
        key = _mkey(path, cfg)
        if not path:
            print(f"  WARN: no part path for {comp.name}; skipping mesh")
            continue
        if key in by_path:
            comp.mesh_file = by_path[key]
            if path in divergent and not instances_subassembly(comp):
                _refresh_mass_with_config(app, comp)
            continue
        if progress:
            progress(len(by_path) + 1, total, comp.link_name)
        out = mesh_out_path(meshes_dir, comp.link_name)
        reused = False
        # a cached file cannot say WHICH configuration it holds -- the
        # manifest can, so reuse only a mesh recorded as THIS config's
        for cand in (out, mesh_out_path(meshes_dir, comp.link_name, ".glb")):
            if _cache_reusable(meshes_dir, cand, path, cfg, sources):
                rel = posixpath.join("meshes", os.path.basename(cand))
                by_path[key] = rel
                comp.mesh_file = rel
                n += 1
                reused = True
                break  # reuse existing mesh (fast re-runs, unless CAD is newer)
        if reused:
            if path in divergent and not instances_subassembly(comp):
                _refresh_mass_with_config(app, comp)
            continue
        ok = False
        ct = live.get(comp.name)
        md = safe_call(ct, "GetModelDoc2") if ct else None
        if md is not None and path not in divergent:
            # in-session doc first -- for SUB-ASSEMBLIES this is the copy the
            # parent already fully resolved, so it exports real geometry where
            # a standalone OpenDoc6 of the same file comes up hollow
            try:
                # ... but the shared doc opens on the file's SAVED-ACTIVE
                # configuration, which need NOT be the one this instance
                # references (a part saved on 'variant_b' but assembled as
                # 'Default').  Exporting it as-is tessellates the wrong
                # variant, so switch first -- as _export_by_opening and
                # _compose_from_parts already do.
                _show_config(md, cfg)
                ok = _save_3dxml(md, out)
                if not ok:
                    why.append(_why_empty(md, path))
            except Exception as e:
                export_failed(e, "mesh export", path, out)
                why.append((read_failures.MESH_EXPORT, repr(e)))
                print(f"  {comp.name}: in-session export failed ({e!r}); "
                      f"opening file")
        if not ok:
            ok = _export_by_opening(app, path, out, config=cfg, why=why)
        if not ok and instances_subassembly(comp):
            # 3DXML of a sub-assembly doc reliably comes out EMPTY however it
            # is opened; compose the mesh from its child PARTS instead (parts
            # always export) into a single .glb in sub-assembly coordinates
            out = mesh_out_path(meshes_dir, comp.link_name, ".glb")
            print(f"  composing {comp.link_name}.glb from child parts ...")
            ok = _compose_from_parts(app, md, path, out,
                                     meshes_dir=meshes_dir, by_path=by_path)
            if not ok:
                why.append(_COMPOSED_NOTHING)
        if ok:
            rel = posixpath.join("meshes", os.path.basename(out))
            by_path[key] = rel
            comp.mesh_file = rel
            n += 1
            _manifest_record(meshes_dir, out, path, cfg)
            print(f"  mesh: {comp.link_name} <- {os.path.basename(path)} "
                  f"({os.path.getsize(out)} B)")
            if path in divergent and not instances_subassembly(comp):
                _refresh_mass_with_config(app, comp)
        else:
            st = safe_call(ct, "GetSuppression") if ct else "no-live-comp"
            print(f"  FAILED mesh for {comp.name} ({os.path.basename(path)}) "
                  f"[suppr={st} in-session-md="
                  f"{'OK' if md is not None else 'None'}]")
            _no_mesh(path, why)
    return n


def export_part_mesh(md, comp, meshes_dir):
    """Export a single PART doc's geometry to ``meshes/<link>.3dxml`` and set
    ``comp.mesh_file``; return 1 on success, 0 otherwise.

    ``md`` is the already-open ``IModelDoc2`` of the ``.SLDPRT`` (part-local
    frame, the same frame its inertial is in), so no re-open is needed.  A fresh
    cache of real geometry is reused when present (see :func:`_cache_is_fresh`)."""
    os.makedirs(meshes_dir, exist_ok=True)
    out = mesh_out_path(meshes_dir, comp.link_name)
    # the part may have been re-saved on another configuration since; the
    # manifest is what tells the cached mesh's config apart (see _CACHE_MANIFEST)
    cfg = getattr(comp, "configuration", None) or active_config(md)
    if _cache_reusable(meshes_dir, out, comp.part_path, cfg):
        comp.mesh_file = posixpath.join("meshes", os.path.basename(out))
        return 1
    ok = False
    why = []
    try:
        ok = _save_3dxml(md, out)
        if not ok:
            why.append(_why_empty(md, comp.part_path))
    except Exception as e:
        export_failed(e, "mesh export", comp.part_path, out)
        why.append((read_failures.MESH_EXPORT, repr(e)))
        print(f"  part mesh in-session export failed ({e!r})")
    if ok:
        comp.mesh_file = posixpath.join("meshes", os.path.basename(out))
        _manifest_record(meshes_dir, out, comp.part_path, cfg)
        print(f"  mesh: {comp.link_name} <- {os.path.basename(comp.part_path)} "
              f"({os.path.getsize(out)} B)")
        return 1
    print(f"  FAILED part mesh for {comp.name} "
          f"({os.path.basename(comp.part_path)})")
    _no_mesh(comp.part_path, why)
    return 0


def export_subgraph_meshes(app, subgraphs, meshes_dir, by_path=None,
                           used=None, settled=(), sources=None, progress=None):
    """Meshes for every sub-assembly-internal component, so a build-time
    expansion has per-child visuals.  ``subgraphs`` is
    ``{key: (comps, adjacency, ground)}``, a key being the file's path, or
    the path and another configuration of it
    (:func:`~.instance_tree.subgraph_key`); fills each child's
    ``mesh_file``.  Mesh names are unique per (key, child).
    Unique part files shared with the top level (via
    ``by_path``) are not exported twice.

    For a call per configuration, ``used`` carries the mesh name prefixes
    taken so far, and ``settled`` holds the :func:`_mkey` of the files whose
    record is not to be read again.  ``sources``: as for
    :func:`export_meshes`; made from ``subgraphs`` when not given.

    ``progress(done, total, name)`` -- as for :func:`export_meshes` -- is
    called before each child with a part file, shared or cached ones
    included, so the count ends at ``total``.  An exception it raises (a
    cancel) ends the export before the next part is opened."""
    os.makedirs(meshes_dir, exist_ok=True)
    if by_path is None:
        by_path = {}
    if sources is None:
        sources = CadSources(subgraphs)
    # per-instance configs: see export_meshes -- same rule for sub-children
    cfgs_of = {}
    for _pth, (scs, _a, _g) in (subgraphs or {}).items():
        for sc in scs:
            if sc.part_path:
                cfgs_of.setdefault(sc.part_path, set()).add(
                    getattr(sc, "configuration", None))
    divergent = {pth for pth, cc in cfgs_of.items() if len(cc) > 1}
    from .model import safe_name, unique_name

    n = 0
    if used is None:
        used = set()
    total = sum(1 for scs, _a, _g in (subgraphs or {}).values()
                for sc in scs if sc.part_path)
    done = 0

    def order(key):
        # a file's other configurations last, so that they never change the
        # names the files themselves get
        path, config = split_subgraph_key(key)
        return (config is not None, os.path.normcase(os.path.abspath(path)),
                path, config or "")

    for sub_key in sorted(subgraphs or {}, key=order):
        scomps, _adj, _ground = subgraphs[sub_key]
        path, config = split_subgraph_key(sub_key)
        stem = os.path.splitext(os.path.basename(path))[0]
        if config is not None:
            stem = f"{stem}_{config}"
        # case-folded: the prefix names mesh files, and Windows file names
        # ignore case, so `Arm` and `arm` would overwrite each other
        prefix = unique_name(safe_name(stem), used, case_sensitive=False)
        for sc in scomps:
            p = sc.part_path
            cfg = getattr(sc, "configuration", None)
            key = _mkey(p, cfg)
            if not p:
                continue
            done += 1
            if progress:
                progress(done, total, sc.link_name)
            if key in by_path:
                sc.mesh_file = by_path[key]
                if (p in divergent and key not in settled
                        and not instances_subassembly(sc)):
                    _refresh_mass_with_config(app, sc)
                n += 1
                continue
            base = f"{prefix}__{sc.link_name}"
            out = mesh_out_path(meshes_dir, base)
            ok = False
            reused = False
            why = []
            # only a mesh the manifest records as THIS config may be reused
            for cand in (out, mesh_out_path(meshes_dir, base, ".glb")):
                # the source check matters here too: collision suffixes can
                # shift when the set of sub-assemblies changes
                if _cache_reusable(meshes_dir, cand, p, cfg, sources):
                    out, ok, reused = cand, True, True
                    break
            if not ok:
                ok = _export_by_opening(app, p, out, config=cfg, why=why)
            if not ok and p.lower().endswith(".sldasm"):
                out = mesh_out_path(meshes_dir, base, ".glb")
                print(f"  composing {base}.glb from child parts ...")
                ok = _compose_from_parts(app, None, p, out,
                                         meshes_dir=meshes_dir, by_path=by_path)
                if not ok:
                    why.append(_COMPOSED_NOTHING)
            if ok:
                rel = posixpath.join("meshes", os.path.basename(out))
                by_path[key] = rel
                sc.mesh_file = rel
                n += 1
                if not reused:
                    _manifest_record(meshes_dir, out, p, cfg)
                if p in divergent and not instances_subassembly(sc):
                    _refresh_mass_with_config(app, sc)
                print(f"  sub-mesh: {base} <- {os.path.basename(p)} "
                      f"({os.path.getsize(out)} B)")
            else:
                print(f"  FAILED sub-mesh for {sc.name} "
                      f"({os.path.basename(p)})")
                _no_mesh(p, why)
    return n


def _compose_from_parts(app, md, path, out_glb, meshes_dir=None, by_path=None):
    """Merge a sub-assembly's child PART meshes into one .glb (sub-assembly
    local coordinates, metres).  Used when the sub-assembly's own 3DXML
    export is empty.  ``md`` may be None -- then ``path`` is opened.

    When ``meshes_dir``/``by_path`` are given, each child PART is ALSO persisted
    as its own part-local ``.glb`` and registered in ``by_path`` (keyed by its
    :func:`~.swcom.component_identity` under ``path``).  A standalone cold open of these parts reliably comes up empty,
    so this in-session walk is the only place their geometry exports -- saving
    it here gives a build-time sub-assembly expansion real per-child visuals
    (otherwise every expanded leaf link is mesh-less and vanishes)."""
    import tempfile

    import numpy as np
    import trimesh

    from .model import component_appearance_color, safe_name

    opened = None
    if md is None:
        md = _open_doc(app, path)
        opened = md
        if md is None:
            return False
    tmpd = tempfile.mkdtemp(prefix="sw2urdf_sub_")
    meshes = []

    def _persist_part(cpath, ccfg, m_local):
        """Save a part-local trimesh as its own meshes/<name>.glb (once per
        (file, configuration) -- config variants carry different geometry)."""
        key = _mkey(cpath, ccfg)
        if meshes_dir is None or by_path is None or key in by_path:
            return
        stem = safe_name(os.path.splitext(os.path.basename(cpath))[0])
        dst = mesh_out_path(meshes_dir, stem, ".glb")
        # different part files (or config variants of one file) may sanitize
        # to the same stem -- never clobber
        i = 1
        while dst in _persisted and _persisted[dst] != key:
            i += 1
            dst = mesh_out_path(meshes_dir, f"{stem}_{i}", ".glb")
        try:
            replace_file(dst, _keep_if_big(
                lambda tmp: mesh_to_glb(m_local, tmp), 500))
            _persisted[dst] = key
            by_path[key] = posixpath.join("meshes", os.path.basename(dst))
            _manifest_record(meshes_dir, dst, cpath, ccfg)
        except _Rejected:
            pass
        except Exception as e:
            export_failed(e, "composing a part mesh", cpath, dst)
            print(f"    compose: could not persist part mesh "
                  f"{os.path.basename(cpath)}: {e!r}")

    def walk(doc_md, T_parent, owner, outer_color=None):
        # ``owner`` is the identity of ``doc_md``: its children are named
        # as extract_components names them, so a part met here and in
        # export_meshes / export_subgraph_meshes has one key in ``by_path``
        for c in list(safe_call(doc_md, "GetComponents", True) or []):
            ct = as_iface(c, "IComponent2")
            if safe_call(ct, "GetSuppression") == 0:
                continue
            cpath = component_identity(safe_prop(ct, "GetPathName"), owner)
            if not cpath:
                continue
            # an appearance set on a component (in the assembly it sits in)
            # is not in the part's own mesh; one set further out wins
            color = outer_color or component_appearance_color(ct)
            T = T_parent
            world = read_failures.component_world(ct, cpath)
            if world is not None:   # else recorded; kept at the parent's
                T = T_parent @ world
            cmd = safe_call(ct, "GetModelDoc2")
            if cpath.lower().endswith(".sldasm"):
                if cmd is not None:
                    walk(cmd, T, cpath, color)
                else:
                    # nested sub-assembly not in memory: open it ourselves,
                    # otherwise its whole branch (motors etc.) silently
                    # disappears from the composed mesh
                    sub = _open_doc(app, cpath)
                    if sub is not None:
                        try:
                            walk(sub, T, cpath, color)
                        finally:
                            try:
                                app.CloseDoc(safe_prop(sub, "GetTitle"))
                            except Exception:
                                pass
                    else:
                        print(f"    compose: could NOT open nested "
                              f"sub-assembly {os.path.basename(cpath)} -- "
                              f"branch missing from mesh")
                continue
            f = os.path.join(tmpd, f"p{len(meshes)}.3dxml")
            ccfg = safe_prop(ct, "ReferencedConfiguration")
            ok = False
            if cmd is not None:
                try:
                    # the shared doc shows ONE active config; switch to this
                    # instance's referenced one (length variants differ)
                    _show_config(cmd, ccfg)
                    ok = _save_3dxml(cmd, f)
                except Exception as e:
                    export_failed(e, "composing a sub-assembly mesh", cpath, f)
            if not ok:
                ok = _export_by_opening(app, cpath, f, config=ccfg)
            if not ok:
                print(f"    compose: part export failed: "
                      f"{os.path.basename(cpath)}")
                continue
            try:
                m = trimesh.load(f)
                if isinstance(m, trimesh.Scene):
                    m = m.to_mesh() if hasattr(m, "to_mesh") \
                        else m.dump(concatenate=True)
                m.apply_scale(0.001)        # 3DXML tessellation is mm
                # the 'mm' units tag survives apply_scale; left as-is it
                # makes unit-aware loaders (skrobot) shrink the mesh 1000x
                m.units = "meter"
                # persist the part-local mesh (pre-transform) for reuse as an
                # expanded child's own visual, THEN place it for the merge
                _persist_part(cpath, ccfg, m)
                m = m.copy()
                if color is not None:
                    _paint(m, color)
                m.apply_transform(T)
                meshes.append(m)
            except Exception as e:
                print(f"    compose: mesh load failed "
                      f"{os.path.basename(cpath)}: {e!r}")

    try:
        walk(md, np.eye(4), path)
    finally:
        if opened is not None:
            try:
                app.CloseDoc(safe_prop(opened, "GetTitle"))
            except Exception:
                pass
    if not meshes:
        return False
    print(f"    compose: merged {len(meshes)} part meshes")
    merged = trimesh.util.concatenate(meshes)
    merged.units = "meter"
    os.makedirs(os.path.dirname(out_glb), exist_ok=True)
    try:
        replace_file(out_glb, _keep_if_big(
            lambda tmp: mesh_to_glb(merged, tmp), 500))
    except _Rejected:
        return False
    except OSError as e:
        export_failed(e, "composing a sub-assembly mesh", path, out_glb)
        raise
    return True


def _paint(mesh, color):
    """Give every face of ``mesh`` the RGBA ``color`` (0..1 floats)."""
    import numpy as np
    import trimesh

    rgba = np.clip(np.round(np.asarray(color, float) * 255), 0, 255)
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh, face_colors=np.tile(rgba.astype(np.uint8),
                                       (len(mesh.faces), 1)))


def _mkey(path, cfg):
    """Mesh-dedup key: one mesh per (part file, referenced configuration).
    Two instances of one file can reference configs with DIFFERENT geometry
    (a length-configured tube), so the file path alone under-keys the cache."""
    return (path, cfg or None)


def active_config(md):
    """Name of the configuration ``md`` currently shows, or None."""
    try:
        return str(as_iface(md, "IModelDoc2")
                   .ConfigurationManager.ActiveConfiguration.Name)
    except Exception as e:
        # None is "not known": _show_config then switches all the same
        raise_if_dead(e, "reading the active configuration",
                      safe_prop(md, "GetPathName"))
        return None


def _show_config(md, config):
    """Activate ``config`` on ``md`` (no-op when already active / None).

    The already-active check is not just an optimisation: ShowConfiguration2
    forces a rebuild, and this runs once per component."""
    if not config:
        return
    if active_config(md) == str(config):
        return
    try:
        show_configuration(as_iface(md, "IModelDoc2"), config)
    except Exception as e:
        raise_if_dead(e, f"switching to configuration {config!r}",
                      safe_prop(md, "GetPathName"))
        print(f"    could not switch to configuration {config!r}: {e!r}")


def export_failed(exc, step, source, out):
    """What a failed mesh export means, for every place that catches one:
    a SolidWorks that died (:func:`raise_if_dead`) or a file that could not
    be written (:func:`raise_if_not_written`) stops the run; anything else
    returns, and the caller goes on without that mesh (no geometry)."""
    raise_if_dead(exc, step, source)
    raise_if_not_written(exc, step, out)


#: why a sub-assembly composed from its parts has no mesh
_COMPOSED_NOTHING = (read_failures.MESH_EXPORT,
                     "composing it from its parts gave no mesh")


def _why_empty(md, path):
    """Why the export of the open ``md`` (of ``path``) wrote no usable mesh,
    as ``(reason, detail)`` for :func:`_no_mesh`: a part without a solid
    body is an ordinary part, any other is a failed export."""
    if doc_type_for(path) == SW_DOC_PART:
        try:
            bodies = as_iface(md, "IPartDoc").GetBodies2(0, False)
        except Exception as e:      # COM errors of any kind
            raise_if_dead(e, "reading the solid bodies", path)
            return (read_failures.MESH_EXPORT,
                    f"wrote nothing; its bodies could not be read ({e!r})")
        if not bodies:
            return read_failures.NO_SOLID, "no solid body"
    return read_failures.MESH_EXPORT, "SolidWorks wrote nothing usable"


def _no_mesh(path, why):
    """Record (:mod:`.read_failures`) why the part file ``path`` got no mesh:
    the reason the last try gave (``why``, ``[(reason, detail)]``)."""
    reason, detail = why[-1]
    read_failures.record(reason, path, detail=detail)


def _export_by_opening(app, path, out, config=None, why=None):
    """Open ``path`` (a component's identity), switch it to ``config`` and
    save its 3DXML to ``out``; whether that was done.  When it was not, the
    reason is added to ``why`` (see :func:`_no_mesh`)."""
    if why is None:
        why = []
    if not os.path.exists(session_path(path)):
        print(f"  part file missing: {session_path(path)}")
        # named as the user knows it, not by the session's copy
        why.append((read_failures.PART_FILE, f"{os.path.basename(path)} "
                    "was not found"))
        return False
    # 0x80 inside _open_doc = swOpenDocOptions_OverrideDefaultLoadLightweight:
    # force a fully resolved load even when the system default is lightweight
    md = _open_doc(app, path)
    if md is None:
        why.append((read_failures.PART_OPEN,
                    "SolidWorks could not open it (the log says why)"))
        return False
    try:
        # a sub-assembly opened silent may come up LIGHTWEIGHT; saving it
        # then yields an empty (~850 B) 3DXML envelope -- and children SAVED
        # lightweight stay hollow even after the bulk resolve (which needs an
        # ACTIVE document, a silent no-op here), leaving HOLES in the
        # whole-sub-assembly mesh (missing joint stops, motor internals).
        # Resolve in bulk, then per component.
        from .swcom import SW_DOC_ASSEMBLY, resolve_lightweight_components
        if doc_type_for(path) == SW_DOC_ASSEMBLY:
            try:
                # WarnUser=True opens a modal confirmation that blocks unattended runs.
                as_iface(md, "IAssemblyDoc") \
                    .ResolveAllLightWeightComponents(False)
            except Exception as e:
                # often a no-op here anyway: the per-component resolve below
                # does the work and reports what it could not resolve
                raise_if_dead(e, "resolving lightweight components", path)
            n_lw = resolve_lightweight_components(md, deep=True)
            if n_lw:
                print(f"    resolved {n_lw} lightweight child(ren) in "
                      f"{os.path.basename(path)}")
        # the file opens on its SAVED active configuration; the instance may
        # reference a different one (length variants) -- switch before saving
        _show_config(md, config)
        if _save_3dxml(md, out):
            return True
        why.append(_why_empty(md, path))
        return False
    except Exception as e:
        if is_dead_com_error(e):
            _crash_suspects.update(_recent_opens)
            print(f"  SolidWorks DIED exporting "
                  f"{os.path.basename(path)}; blacklisted for the retry")
        export_failed(e, "mesh export", path, out)
        why.append((read_failures.MESH_EXPORT, repr(e)))
        print(f"  export raised for {os.path.basename(path)}: {e!r}")
        return False
    finally:
        try:
            app.CloseDoc(safe_prop(md, "GetTitle"))
        except Exception:
            pass
