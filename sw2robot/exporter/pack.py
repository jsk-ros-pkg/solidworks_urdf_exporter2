"""Copy an assembly and every file it references into one flat folder.

A SolidWorks assembly stores each reference as an absolute path.  Copy the
folder as it sits and the copy still points at the originals, so opening
it reads -- and a later save could write -- the source files.  ``pack``
makes a copy that refers only to itself, for exporting from a shared or
synced drive without touching it, or for handing a robot to another PC.

How, and why this way:

- ``ISldWorks::CopyDocument`` copies a document and rewrites the
  references inside it; it only reads the sources.  ``GetPackAndGo``, the
  built-in answer, is not used: through pywin32 it raises "parameter is
  not optional", and through the vtable it saved the open source assembly
  in place at the end of every ``SavePackAndGo`` (measured in
  solidworks-mcp's ``portable.py``, 2026-11-28, SolidWorks 2024).
- One ``CopyDocument`` call on the top document, given the whole
  old-to-new path map, copies every file and rewrites every level of the
  tree to point into the new folder.
- Everything lands flat in one folder.  SolidWorks looks for a reference
  at its stored path and then in the referencing document's own folder;
  a flat folder keeps the second look working after the folder moves.
- The two path lists must be ``VT_ARRAY | VT_BSTR`` VARIANTs, like every
  array argument of this API, or the call quietly does the wrong thing.

A stored path is not always where the file is now.  Google Drive for
desktop names its top folders in the user's language, so an assembly
saved on a Japanese desktop stores ``G:\\共有ドライブ\\...`` and the same
file is ``G:\\Shared drives\\...`` on an English one (both forms seen on
one lab PC, 2026-12-05).  ``pack`` tries those swaps, and any ``aliases``
given, before it calls a reference missing.  Then, as SolidWorks does, it
looks for the file's name in the referencing document's own folder:
assemblies downloaded from a parts supplier store paths on the supplier's
build machine (``p:/temp/worker_.../format_0\\x.sldprt``) and ship the
parts beside the assembly, which opens fine in SolidWorks.  The
dependency listing leaves such references out altogether, so ``pack``
also opens the source read-only and reads where its components load from
(:func:`component_references`).

``pack`` refuses rather than guesses: a missing reference (unless
``allow_missing``: assemblies often point at another user's temp folder,
which the source cannot load either), two different files with one name
(a flat folder holds only one), a non-empty target folder, or documents
already open in the SolidWorks doing the copy (it would have to close
them, and closing discards unsaved edits).
"""
from __future__ import annotations

import argparse
import datetime
import filecmp
import json
import ntpath
import os
import re
import shutil
import sys

from sw2robot._text_io import open_lf

from .swcom import (
    PACK_MARKER,
    SW_DOC_ASSEMBLY,
    doc_type_for,
    resolve_lightweight_components,
    safe_call,
    safe_prop,
)

#: ``swMoveCopyOptions_e``: 0 is no options.  The target folder is new and
#: checked empty, so nothing there needs overwriting.
COPY_PLAIN = 0

#: ``swSearchFolderTypes_e.swDocumentType``: the "Referenced Documents"
#: folders of Tools > Options > File Locations.
SEARCH_REFERENCED_DOCUMENTS = 0

#: Google Drive for desktop's top folders, English and Japanese.
DRIVE_FOLDER_NAMES = (
    ("\\Shared drives\\", "\\共有ドライブ\\"),
    ("\\My Drive\\", "\\マイドライブ\\"),
)


#: A component kept INSIDE its parent assembly (a STEP imported into the
#: assembly, a virtual component) is stored as a path in a temporary folder,
#: ``...\Temp\swx<pid>\IC~~\`` or ``VC~~``.  SolidWorks writes it out to a
#: fresh such folder named after its own process each time the parent
#: opens: MEVIUS stored ``swx8964`` and, opened by SolidWorks pid 6156,
#: loaded those components fully from ``swx6156`` (sw-asus, 2026-12-05).
#: So the stored path never exists, and nothing has to be copied.
EMBEDDED = re.compile(r"(?i)\\swx\d+\\[iv]c~~\\")


#: A Toolbox part: SolidWorks' standard-part library, under its data
#: folder's ``browser`` (``C:\\SOLIDWORKS Data 2024\\browser\\jis\\...`` on
#: sw-asus, 2026-12-05).  The assembly does not list it as a reference and
#: SolidWorks loads it from the library on any PC with Toolbox installed.
TOOLBOX = re.compile(r"(?i)\\solidworks data[^\\]*\\browser\\")


def is_embedded(path):
    """True for a component that travels inside its parent assembly."""
    return bool(EMBEDDED.search(path or ""))


class PackError(RuntimeError):
    """The copy was refused or did not come out self-contained."""


# SolidWorks paths are Windows paths wherever this module is read (the
# tests run on Linux), so they are split and compared with ntpath
def _norm(path):
    return ntpath.normcase(ntpath.normpath(path))


def _inside(path, folder):
    return _norm(ntpath.dirname(path)) == _norm(folder)


def path_variants(path, aliases=()):
    """``path`` and the forms it may have on this PC, ``path`` first.

    Parameters
    ----------
    path : str
        A reference as the assembly stores it.
    aliases : sequence of (str, str)
        Extra prefix pairs; each is tried in both directions.

    Returns
    -------
    list of str
        Distinct candidates, in the order to try them.
    """
    out = [path]
    for a, b in list(DRIVE_FOLDER_NAMES) + [tuple(x) for x in aliases]:
        for old, new in ((a, b), (b, a)):
            at = path.lower().find(old.lower())
            if at < 0:
                continue
            cand = path[:at] + new + path[at + len(old):]
            if cand not in out:
                out.append(cand)
    return out


def resolve(path, aliases=(), exists=os.path.exists, beside=(),
            join=os.path.join):
    """Where ``path`` is on this PC, or None.

    Parameters
    ----------
    path : str
        A reference as the assembly stores it.
    aliases : sequence of (str, str)
        See :func:`path_variants`.
    exists, join : callable
        File check and the join for ``beside`` candidates.
    beside : sequence of str
        Folders of the documents that reference ``path``.  When no form of
        the stored path exists, its file name is looked for in each, as
        SolidWorks does after the stored path.

    Returns
    -------
    str or None
        The first form of ``path`` that exists, else the first file of its
        name in ``beside``.
    """
    for cand in path_variants(path, aliases):
        if exists(cand):
            return cand
    name = ntpath.basename(path)
    for folder in beside:
        cand = join(folder, name)
        if exists(cand):
            return cand
    return None


def _referrer_folders(stored, referrers, fallback, aliases=()):
    """Folders of the documents that reference ``stored``; ``fallback``
    (the top document's folder) when none is known."""
    folders = []
    for form in path_variants(stored, aliases):
        for doc in referrers.get(_norm(form), ()):
            folder = ntpath.dirname(doc)
            if folder not in folders:
                folders.append(folder)
    return folders or [fallback]


def plan(document, references, out_dir, aliases=(), exists=os.path.exists,
         same_file=None, join=ntpath.join, referrers=None, loaded=None,
         held=None):
    """Work out what to copy where, without touching anything.

    Parameters
    ----------
    document : str
        The top document.
    references : sequence of str
        Its references as stored (``GetDocumentDependencies2``).
    out_dir : str
        The flat target folder.
    aliases : sequence of (str, str)
        See :func:`path_variants`.
    exists, same_file, join : callable
        File checks and the join for target and candidate paths,
        replaceable in tests.  ``same_file(a, b)`` is True when two
        sources hold the same bytes.
    referrers : dict, optional
        ``{_norm(stored): [documents referencing it]}`` from
        :func:`references`.  A reference whose stored path is on no path of
        this PC is looked for by name in its referrers' folders, or in the
        top document's folder when none is known.
    loaded : sequence of str, optional
        Where the open source loads its components from
        (:func:`component_references`).  Given, different files sharing a
        name are settled by it: SolidWorks holds one open document per
        file name, so it loads one of them for every component of that
        name, and the copy keeps that one.  The others are stood in for:
        not copied, and every form of them is mapped to the kept file's
        target, so their referrers are rewritten into the folder
        (``stood_in_stored`` lists those paths).  When none
        of them is loaded, the first by normalised path is kept.  When the
        open source loads more than one of them, or ``loaded`` is not
        given, they clash.
    held : dict, optional
        ``{file name (lower case): path}`` of the documents SolidWorks held
        open while the source was open (:func:`component_references`).  It
        holds one per name, so for different files sharing a name the one
        held is kept, whatever the components report; ``loaded`` decides
        only when no document of that name was held.

    Returns
    -------
    dict
        ``copies``: ``[(source, target, stored)]`` for every distinct file,
        the top document last; ``old``/``new``: the path map to hand to
        ``CopyDocument`` (every stored form of a reference -> its copy);
        ``missing``: stored references found nowhere; ``clashes``:
        ``{name: [sources]}`` for different files sharing one name that
        one flat folder cannot settle; ``stood_in``: ``{source: kept
        source}`` for namesakes left out in favour of the one kept;
        ``unloaded_pick``: kept namesakes that no component loads;
        ``below_stood_in``: stored references that only stood-in files
        refer to, copied all the same; ``embedded``: references kept inside their
        parent (:data:`EMBEDDED`), which need no copy; ``beside``: stored
        references found by name beside their referrer rather than at any
        stored form.
    """
    if same_file is None:
        def same_file(a, b):
            return filecmp.cmp(a, b, shallow=False)
    if referrers is None:
        referrers = {}
    by_name = {}
    missing = []
    old, new = [], []
    embedded = []
    beside_found = []
    mapped = []
    top = resolve(document, aliases, exists) or document
    top_folder = ntpath.dirname(top)
    for stored in references:
        if is_embedded(stored):
            embedded.append(stored)
            continue
        name = ntpath.basename(stored)
        target = join(out_dir, name)
        beside = _referrer_folders(stored, referrers, top_folder, aliases)
        source = resolve(stored, aliases, exists, beside, join)
        if source is None:
            # left as stored: mapping it would point the copy at a file
            # that is not there either
            missing.append(stored)
            continue
        forms = path_variants(stored, aliases)
        if source not in forms:
            beside_found.append(stored)
        # where the file is now, in its forms too: a reference learnt from
        # a component, or found beside its referrer, may be stored in the
        # referencing document under a form we never see (another drive
        # letter, the other Drive folder name), and CopyDocument may know
        # the child by the path it opened it from
        forms += [f for f in path_variants(source, aliases)
                  if f not in forms]
        # a supplier's path may mix / and \; map the plain form too
        forms += [ntpath.normpath(f) for f in forms]
        mapped.append((source, stored, forms, target))
        by_name.setdefault(name.lower(), []).append((source, target, stored))
    # components may report a file under another form than the one it was
    # resolved to (``G:\\共有ドライブ\\...`` for ``G:\\Shared drives\\...``
    # on a 2,000-component assembly, SolidWorks 2024, 2026-12-11), so a
    # loaded file is matched in every form
    loaded_at = None if loaded is None else {
        _norm(f) for p in loaded for f in path_variants(p, aliases)}
    clashes = {}
    stood_in = {}
    unloaded_pick = []
    copies = []
    for name, entries in by_name.items():
        distinct = {}
        for src, _, _ in entries:
            distinct.setdefault(_norm(src), src)
        srcs = list(distinct.values())
        differ = [s for s in srcs[1:] if not same_file(srcs[0], s)]
        if not differ:
            copies.append(entries[0])
            continue
        if loaded_at is None:
            clashes[name] = [srcs[0], *differ]
            copies.append(entries[0])
            continue
        # SolidWorks holds one open document per file name, so the open
        # source loads ONE of them for every component of that name; the
        # copy keeps that one, as the designer sees it.  Components report
        # the file they refer to, so the document held open decides first.
        keep = _held_source(srcs, (held or {}).get(name), aliases)
        if keep is not None:
            for s in srcs:
                if _norm(s) != _norm(keep) and not same_file(keep, s):
                    stood_in[s] = keep
            copies.append(next(e for e in entries
                               if _norm(e[0]) == _norm(keep)))
            continue
        used = []
        for s in srcs:
            if _norm(s) in loaded_at and not any(same_file(u, s)
                                                 for u in used):
                used.append(s)
        if len(used) > 1:
            clashes[name] = used
            copies.append(entries[0])
            continue
        if used:
            keep = used[0]
        else:
            keep = min(srcs, key=_norm)
            unloaded_pick.append(keep)
        for s in srcs:
            if _norm(s) != _norm(keep) and not same_file(keep, s):
                stood_in[s] = keep
        copies.append(next(e for e in entries
                           if _norm(e[0]) == _norm(keep)))
    below = _below_stood_in(by_name, copies, stood_in, referrers,
                            loaded_at, aliases)
    # every form of every file goes in the map, stood-in ones too, to the
    # one target of their name: left out, a copied document that refers
    # to a stood-in path kept it, and the copy pointed outside the folder
    # (11 references of a robot, SolidWorks 2024, 2026-12-11).  Which of
    # the namesakes CopyDocument then writes is not up to us (it wrote the
    # stood-in one for 2 of 4 parts), so pack puts the kept one back
    # afterwards (:func:`_keep_the_loaded_namesakes`).
    gone = {_norm(s) for s in stood_in}
    stood_in_stored = []
    for source, stored, forms, target in mapped:
        if _norm(source) in gone:
            stood_in_stored.append(stored)
        for form in forms:
            if form not in old:
                old.append(form)
                new.append(target)
    # then the same forms on the other drive letters in use, after every
    # real form, so a guess never takes the place of a stored path
    drives = _drive_letters([document, *references])
    for _source, _stored, forms, target in mapped:
        for form in _on_each_drive(forms, drives):
            if form not in old:
                old.append(form)
                new.append(target)
    top_name = ntpath.basename(document)
    # an assembly cannot reference itself, so a reference with its name is
    # another file that the copy of the top would overwrite
    if top_name.lower() in by_name:
        clashes[top_name.lower()] = [top] + [
            s for s, _, _ in by_name[top_name.lower()]]
    copies.append((top, join(out_dir, top_name), document))
    return {"copies": copies, "old": old, "new": new, "missing": missing,
            "clashes": clashes, "embedded": embedded, "beside": beside_found,
            "stood_in": stood_in, "unloaded_pick": unloaded_pick,
            "stood_in_stored": stood_in_stored, "below_stood_in": below}


def _held_source(srcs, held_path, aliases=()):
    """The one of ``srcs`` that ``held_path`` names in any form, or None."""
    if not held_path:
        return None
    forms = {_norm(f) for f in path_variants(held_path, aliases)}
    hits = [s for s in srcs
            if forms & {_norm(f) for f in path_variants(s, aliases)}]
    return hits[0] if len(hits) == 1 else None


def _drive_letters(paths):
    """The drive letters (``"E:"``) the paths are stored on."""
    out = []
    for path in paths:
        drive = ntpath.splitdrive(path)[0]
        if len(drive) == 2 and drive[1] == ":" and drive.upper() not in out:
            out.append(drive.upper())
    return out


def _on_each_drive(forms, drives):
    """``forms`` and each of them on every drive in ``drives``.

    A shared drive is mounted under different letters on different PCs, so
    one assembly stores ``E:\\共有ドライブ\\...`` and another
    ``G:\\共有ドライブ\\...`` for the same file (both on one robot,
    2026-12-11); only letters the references already use are added.
    """
    out = list(forms)
    for form in forms:
        drive = ntpath.splitdrive(form)[0]
        if len(drive) != 2 or drive[1] != ":":
            continue
        for other in drives:
            cand = other + form[2:]
            if other != drive.upper() and cand not in out:
                out.append(cand)
    return out


def _below_stood_in(by_name, copies, stood_in, referrers, loaded_at,
                    aliases=()):
    """Stored references that only stood-in files refer to.

    No document the open source loads refers to these.  They are still
    copied: a kept document may refer to a file of the same name under a
    form the listing never showed, which SolidWorks then finds by name in
    the flat folder.  CopyDocument may not write them (nothing it copies
    refers to them), so :func:`pack` copies them itself.
    """
    if not stood_in or loaded_at is None:
        return []
    gone = {_norm(s) for s in stood_in}
    below = []
    changed = True
    while changed:
        changed = False
        for src, _target, stored in copies:
            if stored in below or _norm(src) in gone:
                continue
            name = ntpath.basename(stored).lower()
            entries = by_name.get(name, ())
            if any(_norm(s) in loaded_at for s, _, _ in entries):
                continue
            by = [r for _s, _t, st in entries
                  for f in path_variants(st, aliases)
                  for r in referrers.get(_norm(f), ())]
            if by and all(_norm(r) in gone for r in by):
                gone.add(_norm(src))
                below.append(stored)
                changed = True
    return below


def _bstr_array(values):
    import pythoncom
    from win32com.client import VARIANT
    return VARIANT(pythoncom.VT_ARRAY | pythoncom.VT_BSTR, list(values))


def _dependencies(app, document, traverse):
    flat = safe_call(app, "GetDocumentDependencies2", document, traverse,
                     True, False) or ()
    return [str(flat[i]) for i in range(1, len(flat), 2)]


def references(app, document, aliases=(), exists=os.path.exists,
               referrers=None):
    """Every file ``document`` references, deepest levels too.

    The search flag is on: a reference stored under a path this PC does not
    have (another user's Drive folder name) is reported where SolidWorks
    finds it, and the files below it are listed too.  With it off, MEVIUS
    listed 14 of its 56 files, the sub-assemblies' own parts left out
    (sw-asus, 2026-12-05).  A reference found nowhere comes back as stored.

    The traversed listing keeps one entry per file NAME: a part referenced
    as ``a\\x.SLDPRT`` from one sub-assembly and ``b\\x.SLDPRT`` from
    another came back as the first alone, though the second was the only
    one on the PC; a non-traversed listing of the second sub-assembly
    did name it (2026-12-11).  So each assembly of the tree is also listed
    on its own level, one call per assembly, and the union is returned,
    one entry per file (a stored path and its :func:`path_variants` are one
    file).  Parts are not walked: a mirrored part lists the assembly it was
    made in, which would come back as a reference of its own parent.

    A sub-assembly whose stored path is on no path of this PC is walked
    from the file of its name beside the assembly that references it, where
    SolidWorks looks next (:func:`resolve`).  ``referrers``, when given, is
    filled with ``{_norm(stored): [assemblies referencing it]}`` for
    :func:`plan`.
    """
    if referrers is None:
        referrers = {}
    out = []
    seen = set()

    def add(path):
        forms = {_norm(f) for f in path_variants(path, aliases)}
        if not forms & seen:
            seen.update(forms)
            out.append(path)

    for path in _dependencies(app, document, True):
        add(path)
    # walk from the top, not from the listing above, which may have
    # dropped a sub-assembly that shares its name with another
    seen_asm = {_norm(document)}
    todo = [document]
    while todo:
        asm = todo.pop(0)
        for path in _dependencies(app, asm, False):
            add(path)
            by = referrers.setdefault(_norm(path), [])
            if asm not in by:
                by.append(asm)
            if doc_type_for(path) != SW_DOC_ASSEMBLY or is_embedded(path):
                continue
            found = resolve(path, aliases, exists,
                            beside=[ntpath.dirname(asm)])
            if found is None or _norm(found) in seen_asm:
                continue
            seen_asm.add(_norm(found))
            todo.append(found)
    return out


#: How :func:`_open_documents` names an open document that has neither a
#: path nor a title (see :func:`_close_unnamed`).
UNNAMED = "(unnamed document)"


def _open_documents(app):
    docs = safe_call(app, "GetDocuments") or ()
    return [safe_prop(d, "GetPathName") or safe_prop(d, "GetTitle")
            or UNNAMED for d in docs]


def _close_unnamed(app, before):
    """Close the open documents with no path, unless one was open before.

    Opening a supplier assembly from Google Drive, one of its parts
    suppressed under the supplier's ``p:/temp/...`` path, left a hidden
    part document with an empty path and an empty title open after the
    assembly was closed.  ``CloseAllDocuments`` did not close it, and while
    it stayed open every ``CopyDocument`` of that SolidWorks returned 2
    (``swMoveCopyErrorFail``), local sources too; ``CloseDoc("")`` closed
    it and the next ``CopyDocument`` returned 0 (SolidWorks 2024,
    2026-12-12).  Such a document cannot be told from another one, so
    none is closed when one was already open in ``before``.
    """
    if _norm(UNNAMED) in before:
        return
    for doc in safe_call(app, "GetDocuments") or ():
        if not (safe_prop(doc, "GetPathName") or ""):
            safe_call(app, "CloseDoc", safe_prop(doc, "GetTitle") or "")


def _close_all_if_ours(app, before):
    """Close every open document when none was open ``before``.

    ``CloseDoc`` takes a title, and a title hides the extension: an
    assembly and a part of one name are both ``unit``.  Closing
    by that title left the assembly open, and with it 43 documents it had
    brought in, so ``pack`` refused to copy; ``CloseAllDocuments`` closed
    them all (two sources, SolidWorks 2024, 2026-12-12).  With nothing open
    before, every open document is one this call opened read-only or the
    copy it checks, so closing all of them, unsaved changes included,
    loses nothing.

    Returns
    -------
    bool
        True if it closed them, False if documents were open before.
    """
    if before:
        return False
    safe_call(app, "CloseAllDocuments", True)
    return True


def _close_left_open(app, folder, before):
    """Close documents in ``folder`` that the open check left open.

    Closing the copied assembly does not close every document it brought
    in: after dynleg's check two parts of the copy stayed open, and the
    next ``pack`` in that SolidWorks refused to run (sw-asus, 2026-12-05).
    Only documents of the copy that were not open before are closed, and
    the unnamed ones it left (:func:`_close_unnamed`); all of them when
    none was open before (:func:`_close_all_if_ours`).
    """
    if _close_all_if_ours(app, before):
        _close_unnamed(app, before)
        return
    for doc in safe_call(app, "GetDocuments") or ():
        path = safe_prop(doc, "GetPathName") or ""
        if path and _inside(path, folder) and _norm(path) not in before:
            safe_call(app, "CloseDoc", safe_prop(doc, "GetTitle"))
    _close_unnamed(app, before)


def _search_folders(app):
    return safe_call(app, "GetSearchFolders", SEARCH_REFERENCED_DOCUMENTS)


def _known(path, missing):
    """True if ``path`` is one of ``missing``, in any of its forms."""
    forms = {_norm(f) for m in missing for f in path_variants(m)}
    return _norm(path) in forms


def _open_editable(app, document):
    """Open ``document`` silently, never in Large Design Review.

    ``OpenDoc6`` lets SolidWorks open an assembly above the Large Design
    Review threshold (5000 components on sw-asus) view-only, ``[Viewing]``
    in the title; there, resolving components one by one hung SolidWorks
    for an hour on a 1841-component robot.  ``OpenDoc7`` with ``ViewOnly``
    off opened the same copy normally in 13 s (sw-asus, 2026-12-05).
    https://help.solidworks.com/2026/English/api/sldworksapi/SolidWorks.Interop.sldworks~SolidWorks.Interop.sldworks.ISldWorks~OpenDoc7.html
    """
    spec = app.GetOpenDocSpec(document)
    spec.Silent = True
    spec.ViewOnly = False
    doc = app.OpenDoc7(spec)
    if doc is None:
        raise PackError(f"the copy at {document} would not open "
                        f"(error {spec.Error})")
    if safe_call(doc, "IsOpenedViewOnly"):
        safe_call(app, "CloseDoc", safe_prop(doc, "GetTitle"))
        raise PackError(f"the copy at {document} opened view-only (Large "
                        f"Design Review), where its components cannot be "
                        f"checked")
    return doc


def component_references(app, document, referrers=None, held=None,
                         loaded=None):
    """The files the open ``document`` loads its components from.

    ``GetDocumentDependencies2`` leaves out a reference stored on a drive
    that does not exist on this PC, search flag or not: two supplier
    assemblies storing ``p:/temp/...`` paths listed 0 references, though
    SolidWorks opened them with every part loaded from beside the
    assembly (SolidWorks 2024, 2026-12-11).  The open assembly's
    components do name those files, so the source is opened read-only,
    every component's path is read, and the documents it brought in are
    closed without saving.  Toolbox parts load from the library and are
    left out, as in :func:`open_check`.

    Parameters
    ----------
    referrers : dict, optional
        Filled like :func:`references` fills it: each component's path ->
        the path of its parent assembly, or ``document`` at the top.
    held : dict, optional
        Filled with ``{file name (lower case): path}`` of the documents
        SolidWorks holds open while the source is open.  It holds one
        document per file name, but a component's ``GetPathName`` names
        the file it refers to: components of one robot reported
        ``G:\\共有ドライブ\\...`` paths, which do not exist on that PC, so
        no file was loaded from them, and two components of one name
        reported two different files (SolidWorks 2024, 2026-12-11).  The
        open document of that name is the one in memory.
    loaded : list, optional
        Filled with the paths of the components that load their file: not
        suppressed (``GetSuppression2`` lightweight or resolved), or with
        a model.  A suppressed component reports its stored path and loads
        nothing; every component of three names on one assembly was
        suppressed, ``GetModelDoc2`` None, and no document of those names
        was open (SolidWorks 2024, 2026-12-11).  Its path is still listed
        in the result, since the file is still referenced and copied.

    Returns
    -------
    list of str
        Distinct component paths: the file each refers to (its stored
        path when it did not load).
    """
    if referrers is None:
        referrers = {}
    if held is None:
        held = {}
    if loaded is None:
        loaded = []
    before = {_norm(d) for d in _open_documents(app) if d}
    spec = app.GetOpenDocSpec(document)
    spec.Silent = True
    spec.ReadOnly = True
    spec.ViewOnly = False
    doc = app.OpenDoc7(spec)
    if doc is None:
        raise PackError(f"the source {document} would not open read-only "
                        f"to list its components (error {spec.Error})")
    out = []
    try:
        for comp in safe_call(doc, "GetComponents", False) or ():
            path = safe_prop(comp, "GetPathName") or ""
            if not path or TOOLBOX.search(path):
                continue
            parent = safe_prop(comp, "GetParent")
            referrer = (safe_prop(parent, "GetPathName")
                        if parent is not None else None) or document
            by = referrers.setdefault(_norm(path), [])
            if referrer not in by:
                by.append(referrer)
            if path not in out:
                out.append(path)
            if _loads_its_file(comp) and path not in loaded:
                loaded.append(path)
        _held_documents(app, out, held)
    finally:
        if not _close_all_if_ours(app, before):
            safe_call(app, "CloseDoc", safe_prop(doc, "GetTitle"))
            for left in safe_call(app, "GetDocuments") or ():
                path = safe_prop(left, "GetPathName") or ""
                if path and _norm(path) not in before:
                    safe_call(app, "CloseDoc", safe_prop(left, "GetTitle"))
        # without a path the loop above cannot tell it was ours, and left
        # open it makes the copy fail
        _close_unnamed(app, before)
    return out


def _loads_its_file(comp):
    """True for a component that loads its file: not suppressed.

    ``swComponentSuppressionState_e``: 0 suppressed, 1 lightweight, 2 fully
    resolved, 3 resolved, 4 fully lightweight.  A component whose state
    cannot be read counts as loading when it has a model.
    """
    state = safe_call(comp, "GetSuppression2")
    if state is None:
        state = safe_call(comp, "GetSuppression")
    if state in (1, 2, 3, 4):
        return True
    if state == 0:
        return False
    return safe_call(comp, "GetModelDoc2") is not None


def _held_documents(app, paths, held):
    """Fill ``held`` with the open document of each name in ``paths``.

    ``GetDocuments`` lists every open document; a name it does not list
    but that ``paths`` gives under more than one path is asked for with
    ``GetOpenDocumentByName``.  A name with two open documents is left
    out: it cannot say which file the components load.  A name with no open document (a part only
    ever suppressed or lightweight) stays out of ``held``.
    """
    open_by_name = {}
    for doc in safe_call(app, "GetDocuments") or ():
        path = safe_prop(doc, "GetPathName") or ""
        if path:
            open_by_name.setdefault(ntpath.basename(path).lower(),
                                    {})[_norm(path)] = path
    # two open documents of one name would leave it undecided
    for name, by in open_by_name.items():
        if len(by) == 1:
            held[name] = next(iter(by.values()))
    forms = {}
    for path in paths:
        forms.setdefault(ntpath.basename(path).lower(), set()).add(
            _norm(path))
    for name, seen in forms.items():
        if len(seen) < 2 or name in open_by_name:
            continue
        doc = safe_call(app, "GetOpenDocumentByName", name)
        path = safe_prop(doc, "GetPathName") if doc is not None else None
        if path:
            held[name] = path


def open_check(app, document, folder, missing=()):
    """Open the copy and require each component to load from ``folder``.

    The referenced-document search folders are emptied meanwhile:
    SolidWorks looks there BEFORE the document's own folder, so with the
    original project folders listed the copy opens the originals and the
    check proves nothing (299 of 299 components came from G: once, through
    folders an earlier run had left there; solidworks-mcp, 2026-11-28).
    The setting is shared by every SolidWorks of the user, so it is put
    back in ``finally`` and the restore is checked.

    Parameters
    ----------
    missing : sequence of str
        References the source could not find either; a component that
        points at one is counted under ``missing``, not ``unresolved``.

    Returns
    -------
    dict
        ``components``, ``suppressed``, ``missing``, ``embedded``,
        ``lightweight`` and ``unknown_state`` (counts: a component whose
        state SolidWorks does not report but whose document was loaded
        from ``folder``), ``toolbox`` (the Toolbox files used) and
        ``unresolved`` (a list of ``{"name", "path", "suppression"}``).
    """
    saved = _search_folders(app)
    before = {_norm(d) for d in _open_documents(app) if d}
    app.SetSearchFolders(SEARCH_REFERENCED_DOCUMENTS, "")
    try:
        doc = _open_editable(app, document)
        try:
            if doc_type_for(document) != SW_DOC_ASSEMBLY:
                return {"components": 0, "suppressed": 0, "missing": 0,
                        "embedded": 0, "lightweight": 0, "toolbox": [],
                        "unresolved": []}
            safe_call(doc, "ResolveAllLightWeightComponents", False)
            # that call is a silent no-op on a document that is not active
            # (see resolve_lightweight_components): tnasu_v7 kept 1653
            # components lightweight after it; resolve them one by one
            resolve_lightweight_components(doc)
            comps = safe_call(doc, "GetComponents", False) or ()
            unresolved = []
            suppressed = 0
            absent = 0
            embedded = 0
            lightweight = 0
            unknown = 0
            toolbox = []
            for comp in comps:
                path = safe_prop(comp, "GetPathName") or ""
                state = safe_prop(comp, "GetSuppression")
                if _known(path, missing):
                    absent += 1
                    continue
                if is_embedded(path):
                    # loaded from the copied parent, through a temp folder
                    embedded += 1
                    continue
                if TOOLBOX.search(path):
                    # from the Toolbox library, as the source loads it
                    toolbox.append(path)
                    continue
                # swComponentSuppressionState_e: 0 suppressed, 1 lightweight,
                # 2 fully resolved, 3 resolved, 4 fully lightweight.
                if state == 0:
                    # never loaded, so it reports its STORED path: what
                    # matters is that its file came along
                    suppressed += 1
                    if os.path.exists(os.path.join(folder,
                                                   os.path.basename(path))):
                        continue
                elif state in (2, 3) and _inside(path, folder):
                    continue
                elif state in (1, 4) and _inside(path, folder) \
                        and os.path.exists(path):
                    # read lightweight from its file in the folder (the
                    # search folders are empty, so from nowhere else); one
                    # tnasu_v7 part stayed lightweight however resolved
                    lightweight += 1
                    continue
                elif state not in (0, 1, 2, 3, 4) \
                        and _model_in(comp, folder):
                    # GetSuppression -1, GetParent None: 51 components of
                    # one assembly read so in the source as in its copy,
                    # resolved or not, each with its document loaded
                    # (SolidWorks 2024, 2026-12-12); what counts is where
                    # that document came from
                    unknown += 1
                    continue
                unresolved.append({"name": safe_prop(comp, "Name2"),
                                   "path": path, "suppression": state})
            return {"components": len(comps), "suppressed": suppressed,
                    "missing": absent, "embedded": embedded,
                    "lightweight": lightweight,
                    "unknown_state": unknown,
                    "toolbox": sorted(set(toolbox)),
                    "unresolved": unresolved}
        finally:
            safe_call(app, "CloseDoc", safe_prop(doc, "GetTitle"))
            _close_left_open(app, folder, before)
    finally:
        app.SetSearchFolders(SEARCH_REFERENCED_DOCUMENTS, saved or "")
        if (_search_folders(app) or "") != (saved or ""):
            raise PackError("could not restore the referenced-document "
                            f"search folders; they were: {saved!r}")


def _model_in(comp, folder):
    """True if ``comp``'s loaded document is a file in ``folder``."""
    model = safe_call(comp, "GetModelDoc2")
    path = (safe_prop(model, "GetPathName") if model is not None else None) \
        or ""
    return bool(path) and _inside(path, folder) and os.path.exists(path)


def pack(app, document, out_dir, aliases=(), check=True,
         allow_missing=False, progress=print):
    """Copy ``document`` and its references into the empty ``out_dir``.

    Parameters
    ----------
    app : ISldWorks
        A SolidWorks with no documents open (see the module docstring).
    document : str
        The .SLDASM or .SLDPRT.
    out_dir : str
        Created if missing; must be empty.
    aliases : sequence of (str, str)
        Prefix pairs for references stored under another path.
    check : bool
        Open the copy afterwards and require every component to load from
        ``out_dir`` (:func:`open_check`).
    allow_missing : bool
        Go on when some references are on no path of this PC.  The source
        cannot load them either, so the copy opens as complete as the
        source does; they are listed in ``missing`` and are the only
        references the copy may still hold outside ``out_dir``.
    progress : callable
        Receives one line per step.

    Returns
    -------
    dict
        ``document`` (the copy), ``files``, ``references``, ``missing``
        (the stored paths), ``stood_in`` (``{namesake left out: the file
        of its name that was copied}``, see :func:`plan`),
        ``below_stood_in``, ``marker`` (the path of :data:`PACK_MARKER`,
        written last: :func:`write_marker`) and, with ``check``, the
        :func:`open_check` result (its ``missing`` becomes
        ``missing_components``).
    """
    out_dir = os.path.abspath(out_dir)
    source = resolve(document, aliases)
    if source is None:
        raise PackError(f"no such document: {document}")
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        raise PackError(f"{out_dir} is not empty; pack writes only into an "
                        f"empty folder")
    if os.path.exists(out_dir) and not os.path.isdir(out_dir):
        raise PackError(f"{out_dir} is a file, not a folder")
    opened = [d for d in _open_documents(app) if d]
    if opened:
        raise PackError(
            f"{len(opened)} document(s) are open in this SolidWorks "
            f"({opened[:3]}); CopyDocument needs them closed, and pack "
            f"will not close them for you")

    referrers = {}
    refs = references(app, source, aliases, referrers=referrers)
    progress(f"[pack] {os.path.basename(source)}: {len(refs)} references")
    extra = []
    loaded = None
    held = None
    if doc_type_for(source) == SW_DOC_ASSEMBLY:
        listed = {_norm(f) for r in refs for f in path_variants(r, aliases)}
        held = {}
        loaded = []
        components = component_references(app, source, referrers, held,
                                           loaded)
        extra = [c for c in components
                 if _norm(c) not in listed and not is_embedded(c)]
        if extra:
            progress(f"[pack] {len(extra)} more file(s) that the dependency "
                     f"listing left out are loaded by the open source's "
                     f"components: {extra[:3]}")
        left = [d for d in _open_documents(app) if d]
        if left:
            raise PackError(
                f"listing the source's components left {len(left)} "
                f"document(s) open ({left[:3]}); CopyDocument needs them "
                f"closed")
        refs = refs + extra
    p_embedded = sum(1 for r in refs if is_embedded(r))
    if p_embedded:
        progress(f"[pack] {p_embedded} of them are kept inside their parent "
                 f"assembly (imported or virtual) and travel with it")
    p = plan(source, refs, out_dir, aliases, join=os.path.join,
             referrers=referrers, loaded=loaded, held=held)
    if p["below_stood_in"]:
        progress(f"[pack] {len(p['below_stood_in'])} file(s) only a stood-in "
                 f"file refers to are copied all the same: "
                 f"{p['below_stood_in'][:3]}")
    if p["beside"]:
        progress(f"[pack] {len(p['beside'])} reference(s) are not at their "
                 f"stored path but beside the document that references "
                 f"them, where SolidWorks looks next: {p['beside'][:3]}")
    if p["missing"] and not allow_missing:
        raise PackError(
            f"{len(p['missing'])} reference(s) are not on this PC, so the "
            f"copy would be incomplete: {p['missing'][:5]} -- if the source "
            f"cannot load them either, --allow-missing copies the rest")
    for path in p["missing"]:
        progress(f"[pack] missing (left as stored): {path}")
    if p["clashes"]:
        raise PackError(
            "different files share a name, and one flat folder cannot hold "
            "both (components of the open source refer to each and no open "
            "document of that name tells which one SolidWorks holds, or one "
            f"is named like the top): {dict(list(p['clashes'].items())[:5])}")

    for _src, dst, _stored in p["copies"]:
        if not _inside(dst, out_dir):
            raise PackError(f"refusing to write outside {out_dir}: {dst}")
    os.makedirs(out_dir, exist_ok=True)
    top_src, copy, _stored = p["copies"][-1]
    progress(f"[pack] copying {len(p['copies'])} file(s)")
    # ONE call on the top: CopyDocument copies every child named in the map
    # and rewrites the references at every level.  Calling it per assembly
    # instead copied each sub-assembly's whole subtree again: MEVIUS took
    # 90 s that way and 9 s in one call, the same 53 files and the same
    # open check (sw-asus, 2026-12-05); a 65-assembly leg ran for hours.
    # The return code is swMoveCopyError_e: 0 none, 1 source does not
    # exist, 2 fail.  1 came back for every successful copy of twelve robots
    # (sw-asus, 2026-12-05), probably because the map names forms of each
    # reference that do not exist on this PC; so only other codes fail
    # here, and the checks below decide.
    # https://help.solidworks.com/2023/english/api/swconst/SOLIDWORKS.Interop.swconst~SOLIDWORKS.Interop.swconst.swMoveCopyError_e.html
    code = app.CopyDocument(top_src, copy, _bstr_array(p["old"]),
                            _bstr_array(p["new"]), COPY_PLAIN)
    if code not in (0, 1):
        # it fails while any document is open (:func:`_close_unnamed`)
        still = _open_documents(app)
        raise PackError(f"CopyDocument returned {code!r} for {top_src}"
                        + (f" with {len(still)} document(s) open: "
                           f"{still[:3]}" if still else ""))
    swapped = _keep_the_loaded_namesakes(app, p["stood_in"], out_dir,
                                         p["old"], p["new"], progress,
                                         arbitrary=p["unloaded_pick"])
    p["stood_in"] = _restand(p["stood_in"], swapped)
    p["unloaded_pick"] = [swapped.get(k, k) for k in p["unloaded_pick"]]
    for gone, kept in p["stood_in"].items():
        if kept in swapped.values():
            why = ("no component loads any file of that name; kept the one "
                   "CopyDocument wrote")
        elif kept in p["unloaded_pick"]:
            why = ("no component loads any file of that name; kept the "
                   "first by path")
        else:
            why = ("the open source loads or holds that one for every "
                   "component of the name")
        progress(f"[pack] warning: {gone} is stood in for by {kept} ({why})")
    # a file found only beside its referrer is not under any path the
    # source stores, so the map may not name it in the form CopyDocument
    # looks for; copied by pack, its reference keeps the stored path, which
    # exists nowhere, and SolidWorks finds the file beside the copy (the
    # open check confirms it).  A file only stood-in files refer to may
    # not be reached by CopyDocument at all.  Every other file must come
    # from the copy.
    by_beside = {ntpath.basename(s).lower()
                 for s in extra + p["beside"] + p["below_stood_in"]}
    unwritten = []
    by_hand = []
    for src, dst, _stored in p["copies"]:
        if os.path.exists(dst):
            continue
        if ntpath.basename(dst).lower() not in by_beside:
            unwritten.append(dst)
        elif doc_type_for(src) == SW_DOC_ASSEMBLY:
            # an assembly copied byte for byte would keep its own stored
            # references, which point at the originals; CopyDocument on
            # it alone, with the same map, rewrites them
            code = app.CopyDocument(src, dst, _bstr_array(p["old"]),
                                    _bstr_array(p["new"]), COPY_PLAIN)
            if code not in (0, 1) or not os.path.exists(dst):
                unwritten.append(dst)
            else:
                by_hand.append(dst)
        else:
            shutil.copy2(src, dst)
            by_hand.append(dst)
    if by_hand:
        progress(f"[pack] copied {len(by_hand)} file(s) found beside their "
                 f"referrer, or only under a stood-in file, that "
                 f"CopyDocument left out: "
                 f"{[os.path.basename(d) for d in by_hand[:3]]}")
    if unwritten:
        raise PackError(f"CopyDocument did not write {len(unwritten)} of "
                        f"{len(p['copies'])} file(s): {unwritten[:5]}")

    now, fetched_pairs = _fetch_unplanned(app, copy, out_dir, p, aliases)
    fetched = [src for src, _dst, _ref in fetched_pairs]
    if fetched:
        progress(f"[pack] copied {len(fetched)} more file(s) the copy "
                 f"refers to under a path that does not exist here, found "
                 f"in another form of it: {fetched[:3]}")
        _rewrite_fetched(app, out_dir, fetched_pairs, aliases, progress)
        now = references(app, copy, aliases)
    # SolidWorks loads a reference from its stored path, else from the
    # referencing document's folder: the flat folder.  A reference
    # CopyDocument left as stored loads from the copy when its stored path
    # does not exist and its file sits in the folder; the open check below
    # confirms it.  Toolbox parts load from the library on every PC.
    outside = [r for r in now
               if not _inside(_where_the_copy_loads(r, out_dir) or r,
                              out_dir)
               and not _known(r, p["missing"])
               and not is_embedded(r) and not TOOLBOX.search(r)]
    if outside:
        found = _found_for_missing(outside, _stored_references(app, out_dir),
                                   p["missing"], out_dir, aliases)
        if found:
            progress(f"[pack] {len(found)} file(s) the copy's listing "
                     f"names outside the folder are missing references "
                     f"found by name in a folder this SolidWorks opened the "
                     f"source from, or files below them that no copied "
                     f"document names; the copy stores the missing paths as "
                     f"the source does: {found[:3]}")
        outside = [r for r in outside if r not in found]
    if outside:
        raise PackError(f"the copy still references {len(outside)} file(s) "
                        f"outside {out_dir}: {outside[:5]}")
    # and no stored path may name a file outside the folder in any of its
    # forms: one that does not exist here may exist on another PC, which
    # would open the original before the folder copy
    leaks, unloaded = _stored_leaks(app, out_dir, p["missing"],
                                    _drive_letters([source, *refs]), aliases)
    if unloaded:
        shown = [f"{os.path.basename(d)} -> {r}" for d, r in unloaded[:5]]
        progress(f"[pack] {len(unloaded)} stored reference(s) of the copy "
                 f"are not loaded when it opens (import sources, a part's "
                 f"in-context assembly) and still point at the original "
                 f"location: {shown}")
    if leaks:
        raise PackError(
            f"{len(leaks)} stored reference(s) of the copy name a file "
            f"outside {out_dir} in some form of their path, which a PC "
            f"with that path would open instead of the copy: {leaks[:5]}")
    beside = {_norm(dst): ntpath.dirname(src) for src, dst, _ in p["copies"]}
    beside.update({_norm(dst): ntpath.dirname(src)
                   for src, dst, _ in fetched_pairs})
    linked = _copy_linked_files(app, out_dir, beside, aliases, progress)
    report = {"document": copy,
              "files": len(p["copies"]) + len(fetched) + len(linked),
              "references": len(now), "missing": p["missing"],
              "fetched": fetched, "linked": linked,
              "external_unloaded": unloaded,
              "stood_in": p["stood_in"],
              "below_stood_in": p["below_stood_in"]}
    progress(f"[pack] {len(now)} reference(s): all inside {out_dir}"
             + (f", except the {len(p['missing'])} missing" if p["missing"]
                else ""))
    if check:
        result = open_check(app, copy, out_dir, p["missing"])
        result["missing_components"] = result.pop("missing")
        report.update(result)
        if report["unresolved"]:
            raise PackError(
                f"the copy opened but {len(report['unresolved'])} "
                f"component(s) did not load from {out_dir}: "
                f"{report['unresolved'][:5]}")
        progress(f"[pack] opened the copy: {report['components']} "
                 f"component(s) load from the folder "
                 f"({report['suppressed']} suppressed, {report['embedded']} "
                 f"inside their parent, {report['missing_components']} "
                 f"missing as in the source, {report['lightweight']} "
                 f"lightweight, {report['unknown_state']} of no reported "
                 f"state)")
        if report["toolbox"]:
            progress(f"[pack] {len(report['toolbox'])} Toolbox part(s) load "
                     f"from the SolidWorks library, as in the source; a PC "
                     f"that opens the copy needs Toolbox: "
                     f"{report['toolbox'][:3]}")
    report["marker"] = write_marker(out_dir, source, report, check)
    return report


def write_marker(out_dir, source, report, checked):
    """Write :data:`PACK_MARKER` into ``out_dir`` and return its path.

    Written last, once the copy passed every check, so a refused pack has
    none.  An extract of a document in a folder with the marker searches
    that folder alone for references (``swcom.has_pack_marker``); the
    marker moves with the folder, where the stored paths do not.  It holds
    a summary of the pack report, for people: its presence is the signal.

    Parameters
    ----------
    out_dir : str
        The packed folder.
    source : str
        The document that was packed.
    report : dict
        :func:`pack`'s report so far.
    checked : bool
        Whether the copy was opened and checked (:func:`open_check`).

    Returns
    -------
    str
        The marker's path.
    """
    summary = {
        "tool": "sw2robot-pack",
        "source": source,
        "document": os.path.basename(report["document"]),
        "packed_at": datetime.datetime.now(
            datetime.UTC).isoformat(timespec="seconds"),
        "files": report["files"],
        "references": report["references"],
        "missing": len(report["missing"]),
        "fetched": len(report["fetched"]),
        "stood_in": len(report["stood_in"]),
        "checked": bool(checked),
    }
    if checked:
        summary["components"] = report["components"]
    path = os.path.join(out_dir, PACK_MARKER)
    with open_lf(path) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return path


#: Rounds of :func:`_fetch_unplanned`: a fetched file may refer to more.
FETCH_ROUNDS = 10


def _where_the_copy_loads(ref, out_dir, exists=os.path.exists):
    """Where SolidWorks opens ``ref`` from in the flat copy, or None.

    Its stored path when that exists, else the file of its name in the
    referencing document's folder, which for every copy is ``out_dir``.
    The Drive folder names and aliases of :func:`path_variants` are pack's
    own: SolidWorks does not try them.
    """
    if exists(ref):
        return ref
    here = os.path.join(out_dir, ntpath.basename(ref))
    return here if exists(here) else None


def _fetch_unplanned(app, copy, out_dir, p, aliases=()):
    """Copy the files the copy refers to that the plan never saw.

    A part's own external reference (a derived or inserted part) is not a
    component, and the dependency listing leaves out a reference stored at
    a path that does not exist on this PC (``G:\\共有ドライブ\\...`` where
    the drive is ``G:\\Shared drives\\...``): two copied parts of a robot
    still referred to two such key parts, which were in no list before the
    copy (SolidWorks 2024, 2026-12-11).  Listed from the copy, such a
    reference has no file at its stored path nor in the folder, but one of
    its :func:`path_variants` exists: that file is copied into the folder,
    where SolidWorks looks after the stored path.  An assembly is copied
    with CopyDocument and the plan's map, so its own references are
    rewritten.  Repeated until a listing finds nothing new.

    Returns
    -------
    tuple
        The copy's references as last listed, and the files copied.
    """
    fetched = []
    referrers = {}

    def loaded(ref):
        # a part reference loads from any referrer; an assembly only from
        # an assembly.  A reference only the traversed listing gave has no
        # recorded referrer: an assembly's components are all walked, so
        # it is a part's
        by = [asm for f in path_variants(ref, aliases)
              for asm in referrers.get(_norm(f), ())]
        if not by:
            return ntpath.splitext(ref)[1].lower() == ".sldprt"
        return any(_loaded_on_open(asm, ref) for asm in by)

    now = references(app, copy, aliases, referrers=referrers)
    for _round in range(FETCH_ROUNDS):
        todo = {}
        # a file no copied document names is not loaded by the copy: it is
        # listed below a file outside the folder (:func:`_found_for_missing`)
        named = _stored_names(_stored_references(app, out_dir), out_dir)
        for ref in now:
            if (is_embedded(ref) or TOOLBOX.search(ref) or not loaded(ref)
                    or ntpath.basename(ref).lower() not in named
                    or _known(ref, p["missing"])
                    or _where_the_copy_loads(ref, out_dir) is not None):
                continue
            src = resolve(ref, aliases)
            if src is None:
                continue
            todo.setdefault(ntpath.basename(ref).lower(),
                            (src, os.path.join(out_dir,
                                               ntpath.basename(ref)), ref))
        if not todo:
            break
        for src, dst, ref in todo.values():
            if doc_type_for(src) == SW_DOC_ASSEMBLY:
                code = app.CopyDocument(src, dst, _bstr_array(p["old"]),
                                        _bstr_array(p["new"]), COPY_PLAIN)
                if code not in (0, 1) or not os.path.exists(dst):
                    raise PackError(f"CopyDocument did not write {dst} "
                                    f"from {src}")
            else:
                shutil.copy2(src, dst)
            fetched.append((src, dst, ref))
        referrers.clear()
        now = references(app, copy, aliases, referrers=referrers)
    return now, fetched


def _found_for_missing(refs, stored, missing, out_dir, aliases=()):
    """The ones of ``refs`` that are a missing reference found by name.

    With the search on, SolidWorks reports a reference whose stored path
    exists nowhere where it finds a file of its name, and it looks in every
    folder it has opened a document from in this session.  Packing opens
    the source, so the copy's listing then names files in the source's
    folders for references :func:`plan` found nowhere: a suppressed part
    stored under the other Drive folder name, or under another user's
    Desktop or a network share, came back as the file of its name in a
    folder of the source (SolidWorks 2024, 2026-12-12).  The source does
    not load it (it is suppressed), and the copy stores the missing path
    as the source does, as ``allow_missing`` promises.

    The listing goes on below such a found file: the parts of a found
    sub-assembly came back too, named by no copied document, or only as the
    file of that name in the folder (2026-12-12).
    SolidWorks looks for a reference by its stored path and then by its
    name, so the copy cannot load a file whose name it does not store; such
    a file is reached only through another file outside the folder, which
    is either excused here or refused.

    Parameters
    ----------
    refs : sequence of str
        References of the copy as listed with the search on.
    stored : dict
        ``{document: [references as stored]}`` for the copy
        (:func:`_stored_references`).
    missing : sequence of str
        The references :func:`plan` found nowhere.
    out_dir : str
        The folder of the copy.

    Returns
    -------
    list of str
        The ones of ``refs`` that no copied document stores in any form,
        named like a missing reference that a copied document stores, or
        named by no copied document but as a file in the folder.
    """
    held = set()
    names = set()
    for doc_refs in stored.values():
        for ref in doc_refs:
            held.update(_norm(f) for f in path_variants(ref, aliases))
            if _known(ref, missing):
                names.add(ntpath.basename(ref).lower())
    named = _stored_names(stored, out_dir)
    return [r for r in refs
            if _norm(r) not in held
            and (ntpath.basename(r).lower() in names
                 or ntpath.basename(r).lower() not in named)]


def _stored_names(stored, out_dir):
    """The file names, lower case, that the documents of ``stored``
    (``{document: [references as stored]}``) refer to outside ``out_dir``.

    A name stored only as a file in the folder is loaded from there; a
    file of that name elsewhere is not the copy's."""
    return {ntpath.basename(ref).lower()
            for doc_refs in stored.values() for ref in doc_refs
            if not _inside(ref, out_dir)}


def _equation_link(doc):
    """The file ``doc``'s equations are linked to, as stored, or None."""
    eq = safe_call(doc, "GetEquationMgr")
    if eq is None or not safe_prop(eq, "LinkToFile"):
        return None
    return safe_prop(eq, "FilePath") or None


def _equation_links(app, out_dir):
    """``{document: linked file as stored}`` for the documents in
    ``out_dir`` whose equations are linked to an external file.

    The dependency listing does not name such a file.  Each document is
    opened read-only on its own, except those an assembly opened before
    already brought in as open documents, and closed again.
    """
    links = {}
    seen = set()
    before = {_norm(d) for d in _open_documents(app) if d}
    names = sorted(n for n in os.listdir(out_dir)
                   if not n.startswith("~$")
                   and n.lower().endswith((".sldprt", ".sldasm")))
    # assemblies first: their sub-assemblies come in with them
    names.sort(key=lambda n: not n.lower().endswith(".sldasm"))
    for name in names:
        path = os.path.join(out_dir, name)
        if _norm(path) in seen:
            continue
        spec = app.GetOpenDocSpec(path)
        spec.Silent = True
        spec.ReadOnly = True
        spec.LightWeight = True
        if app.OpenDoc7(spec) is None:
            continue
        try:
            for doc in safe_call(app, "GetDocuments") or ():
                at = safe_prop(doc, "GetPathName") or ""
                if not at or not _inside(at, out_dir) or _norm(at) in seen:
                    continue
                seen.add(_norm(at))
                link = _equation_link(doc)
                if link:
                    links[at] = link
        finally:
            if before:
                for doc in safe_call(app, "GetDocuments") or ():
                    at = safe_prop(doc, "GetPathName") or ""
                    if at and _norm(at) not in before:
                        safe_call(app, "CloseDoc", safe_prop(doc, "GetTitle"))
            else:
                safe_call(app, "CloseAllDocuments", True)
    return links


def _copy_linked_files(app, out_dir, beside, aliases, progress):
    """Copy the files the copy's equations are linked to into ``out_dir``.

    Parts of one robot linked their equations to
    ``G:\\共有ドライブ\\...\\params.txt``, a path that does not
    exist on a PC whose Drive says ``Shared drives``.  Resolving such a part
    in the copy (``ResolveAllLightWeightComponents``, or ``SetSuppression2``
    per component) opened a modal *Open* dialog for ``*.txt`` that nobody
    answers: the open check, and the export after it, waited for hours.
    With the file in the folder of the opened assembly, SolidWorks found it
    there and resolved every component (SolidWorks 2024, 2026-12-12).  The
    stored link is left as it is; the folder copy is where SolidWorks finds
    the file when that path does not exist.

    Parameters
    ----------
    beside : dict
        ``{_norm(copied document): folder of its source}``: a linked file
        found nowhere under its stored path is looked for there, as for a
        reference (:func:`resolve`).

    Returns
    -------
    list of str
        The source files copied.

    Raises
    ------
    PackError
        A linked file is on no path of this PC, or two different files of
        one name are linked: resolving would stop at the dialog.
    """
    links = _equation_links(app, out_dir)
    copied = []
    for doc, link in sorted(links.items()):
        folders = [beside[_norm(doc)]] if _norm(doc) in beside else []
        src = resolve(link, aliases, beside=folders)
        if src is None:
            raise PackError(
                f"the equations of {os.path.basename(doc)} are linked to "
                f"{link}, which is on no path of this PC; resolving it in "
                f"the copy would stop at a file dialog asking for it")
        dst = os.path.join(out_dir, ntpath.basename(link))
        if os.path.exists(dst):
            if filecmp.cmp(src, dst, shallow=False):
                continue
            raise PackError(
                f"the equations of {os.path.basename(doc)} are linked to "
                f"{src}, and another file of that name is already in "
                f"{out_dir}; one flat folder cannot hold both")
        shutil.copy2(src, dst)
        copied.append(src)
    if copied:
        progress(f"[pack] copied {len(copied)} file(s) the equations of "
                 f"{len(links)} document(s) are linked to: "
                 f"{[os.path.basename(c) for c in copied[:3]]}")
    return copied


def _stored_references(app, out_dir):
    """``{document: [references as stored]}`` for every document in the
    folder, one level each, with the search off: with it on, a reference
    whose stored path does not exist is reported where SolidWorks finds it
    (the folder), which hides the stored path a PC with that path would
    open."""
    out = {}
    for name in sorted(os.listdir(out_dir)):
        if name.startswith("~$") or not name.lower().endswith(
                (".sldprt", ".sldasm")):
            continue
        doc = os.path.join(out_dir, name)
        out[doc] = _stored_references_of(app, doc)
    return out


def _rewrite_fetched(app, out_dir, fetched, aliases, progress):
    """Point every copy that refers to a fetched file at its folder copy.

    A fetched file was not in the map, so its referrer keeps the stored
    path.  That path does not exist here, so SolidWorks finds the file in
    the folder; but ``G:\\共有ドライブ\\...`` exists on a PC whose Drive
    shows Japanese folder names, and there the copy would open the
    original.  ``ReplaceReferencedDocument`` rewrites the reference in the
    closed copy; the referrer is listed again to see that it took.
    https://help.solidworks.com/2025/english/api/sldworksapi/SolidWorks.Interop.sldworks~SolidWorks.Interop.sldworks.ISldWorks~ReplaceReferencedDocument.html
    """
    if not fetched:
        return
    listing = _stored_references(app, out_dir)
    for _src, dst, ref in fetched:
        forms = {_norm(f) for f in path_variants(ref, aliases)}
        by = []
        for doc, stored in listing.items():
            for old in stored:
                if (_norm(old) not in forms or _inside(old, out_dir)
                        or not _loaded_on_open(doc, old)):
                    continue
                safe_call(app, "ReplaceReferencedDocument", doc, old, dst)
                after = _stored_references_of(app, doc)
                if any(_norm(a) == _norm(old) for a in after) or not any(
                        _norm(a) == _norm(dst) for a in after):
                    raise PackError(
                        f"could not point {doc} at {dst}: it still refers "
                        f"to {old}, which a PC with that path would open")
                by.append(doc)
        if not by:
            raise PackError(
                f"fetched {dst}, but no copied document refers to it by "
                f"{ref} as stored, so its referrer could not be rewritten")
        kinds = []
        for d in by:
            kind = ("assembly" if doc_type_for(d) == SW_DOC_ASSEMBLY
                    else "part")
            kinds.append(f"{os.path.basename(d)} ({kind})")
        progress(f"[pack] {os.path.basename(dst)} is referred to by "
                 f"{', '.join(kinds)}; pointed at the folder copy")


def _stored_references_of(app, doc):
    flat = safe_call(app, "GetDocumentDependencies2", doc, False, False,
                     False) or ()
    return [str(flat[i]) for i in range(1, len(flat), 2)]


def _loaded_on_open(referrer, ref):
    """True if SolidWorks loads ``ref`` to open ``referrer``.

    An assembly loads its components (parts and sub-assemblies); a part
    loads the part it is derived from, mirrors or inserts.  A part's
    reference to an assembly is in-context (made while editing the part in
    that assembly) and an import source (``.par``, ``.step``, ...) only
    gave the geometry stored in the part: neither is opened with it
    (SolidWorks 2024, 2026-12-11).  The referrer's type is told by its
    file extension.
    """
    ext = ntpath.splitext(ref)[1].lower()
    if ext == ".sldprt":
        return True
    if ext == ".sldasm":
        return doc_type_for(referrer) == SW_DOC_ASSEMBLY
    return False


def _stored_leaks(app, out_dir, missing, drives, aliases=()):
    """Stored paths of the copy that would open a file outside the folder
    on some PC, and those that point outside but are not loaded.

    A stored path that exists is opened before the folder.  Here, or on a
    PC where another form of it exists: the other Drive folder name, an
    alias, or the same path on another drive letter in use.  Embedded,
    Toolbox and known-missing references are left alone; references not
    loaded on open (:func:`_loaded_on_open`) are not leaks but are listed.

    Returns
    -------
    tuple of list
        ``[(document, stored path)]`` leaks, and ``[(document, stored
        path)]`` outside the folder that opening the copy does not load.
    """
    leaks = []
    unloaded = []
    for doc, stored in _stored_references(app, out_dir).items():
        for ref in stored:
            if (is_embedded(ref) or TOOLBOX.search(ref)
                    or _known(ref, missing) or _inside(ref, out_dir)):
                continue
            if not _loaded_on_open(doc, ref):
                unloaded.append((doc, ref))
                continue
            for form in _on_each_drive(path_variants(ref, aliases), drives):
                if os.path.exists(form) and not _inside(form, out_dir):
                    leaks.append((doc, ref))
                    break
    return leaks, unloaded


def _keep_the_loaded_namesakes(app, stood_in, out_dir, old, new, progress,
                               arbitrary=()):
    """Make sure each kept namesake is the file in ``out_dir``.

    Every namesake is mapped to one target, and CopyDocument writes
    whichever it meets (the stood-in one for 2 of 4 parts of a robot,
    SolidWorks 2024, 2026-12-11).  A part is copied byte for byte, so which
    file it wrote shows in its bytes.  An assembly's copy has its
    references rewritten, so its bytes say nothing; its own references
    (one level, by name) are compared instead.

    A group the open source decided (a loaded component, or the document
    held open) must keep that file: a part written from a stood-in file is
    replaced by the kept one, and an assembly is deleted and written again
    by CopyDocument on the kept one with the same map, which also writes
    and rewrites its children.  If the copy still does not match, pack
    stops.  A group in ``arbitrary`` (kept first by path because nothing
    loads any of them) has no right answer, so whichever file CopyDocument
    wrote is taken as the kept one.

    Returns
    -------
    dict
        ``{kept before: kept now}`` for arbitrary groups where
        CopyDocument wrote another member.
    """
    def names(doc):
        return sorted(ntpath.basename(r).lower()
                      for r in _dependencies(app, doc, False))

    arbitrary = {_norm(a) for a in arbitrary}
    by_kept = {}
    for gone, kept in stood_in.items():
        by_kept.setdefault(kept, []).append(gone)
    swapped = {}
    for kept, gone in by_kept.items():
        dst = os.path.join(out_dir, ntpath.basename(kept))
        if not os.path.exists(dst):
            continue
        part = doc_type_for(kept) != SW_DOC_ASSEMBLY
        if part:
            if filecmp.cmp(dst, kept, shallow=False):
                continue
            wrong = [g for g in gone if filecmp.cmp(dst, g, shallow=False)]
        else:
            mine = names(dst)
            if mine == names(kept):
                continue
            wrong = [g for g in gone if names(g) == mine]
        if not wrong:
            continue
        if _norm(kept) in arbitrary:
            swapped[kept] = wrong[0]
            progress(f"[pack] CopyDocument wrote {wrong[0]} as "
                     f"{os.path.basename(dst)}; no component loads any file "
                     f"of that name, so that one is kept")
            continue
        if part:
            shutil.copy2(kept, dst)
            progress(f"[pack] CopyDocument wrote a stood-in file as "
                     f"{os.path.basename(dst)}; copied {kept}, the one the "
                     f"open source loads, over it")
            continue
        os.remove(dst)
        code = app.CopyDocument(kept, dst, _bstr_array(old),
                                _bstr_array(new), COPY_PLAIN)
        if code in (0, 1) and os.path.exists(dst) \
                and names(dst) == names(kept):
            progress(f"[pack] CopyDocument wrote a stood-in assembly as "
                     f"{os.path.basename(dst)}; copied {kept}, the one the "
                     f"open source loads, in its place")
            continue
        # CopyDocument on the kept assembly alone wrote the stood-in one
        # again, its references not even rewritten: SolidWorks reads a
        # document of that name from memory, whichever file it came from
        # (SolidWorks 2024, 2026-12-12).  A byte copy of the kept file
        # carries its own references, which are then pointed into the
        # folder one by one.
        if os.path.exists(dst):
            os.remove(dst)
        shutil.copy2(kept, dst)
        _point_into_folder(app, dst, old, new)
        if names(dst) != names(kept):
            raise PackError(
                f"CopyDocument wrote {wrong[0]} as {dst}, not {kept}, the "
                f"one the open source loads, and neither copying {kept} on "
                f"its own nor a byte copy of it put it right")
        progress(f"[pack] CopyDocument wrote a stood-in assembly as "
                 f"{os.path.basename(dst)}, also when asked for {kept} "
                 f"alone; copied that file byte for byte and pointed its "
                 f"references into the folder")
    return swapped


def _point_into_folder(app, doc, old, new):
    """Rewrite each stored reference of the closed ``doc`` that the map
    names to its target, and check that each took.

    Raises
    ------
    PackError
        A reference the map names is still stored after the rewrite.
    """
    target = {_norm(o): n for o, n in zip(old, new)}
    for ref in _stored_references_of(app, doc):
        to = target.get(_norm(ref))
        if to is not None and _norm(to) != _norm(ref):
            safe_call(app, "ReplaceReferencedDocument", doc, ref, to)
    left = [r for r in _stored_references_of(app, doc)
            if _norm(r) in target and _norm(target[_norm(r)]) != _norm(r)]
    if left:
        raise PackError(f"could not point {doc} into its folder: it still "
                        f"refers to {left[:3]}")


def _restand(stood_in, swapped):
    """``stood_in`` with each swapped group pointing at its new kept file."""
    out = {}
    for gone, kept in stood_in.items():
        now = swapped.get(kept, kept)
        if gone != now:
            out[gone] = now
    for before, now in swapped.items():
        out[before] = now
    return out


def _alias(text):
    if "=" not in text:
        raise argparse.ArgumentTypeError("an alias is OLD=NEW")
    a, b = text.split("=", 1)
    return a, b


def main(argv=None):
    from sw2robot._log import configure_cli_logging

    configure_cli_logging()

    ap = argparse.ArgumentParser(
        prog="sw2robot-pack",
        description="Copy an assembly and every file it references into "
                    "one empty folder that refers only to itself.")
    ap.add_argument("document", help=".SLDASM or .SLDPRT to copy")
    ap.add_argument("-o", "--out", required=True,
                    help="target folder (created; must be empty)")
    ap.add_argument("--alias", action="append", type=_alias, default=[],
                    metavar="OLD=NEW",
                    help="also look for references stored under OLD at NEW "
                         "(and the other way round); repeatable")
    ap.add_argument("--no-check", action="store_true",
                    help="skip opening the copy to confirm it loads from "
                         "the folder")
    ap.add_argument("--allow-missing", action="store_true",
                    help="copy the rest when some references are on no path "
                         "of this PC (the source cannot load them either)")
    ap.add_argument("--visible", action="store_true")
    args = ap.parse_args(argv)

    from .swcom import SolidWorks
    with SolidWorks(visible=args.visible) as sw:
        try:
            report = pack(sw.app, args.document, args.out, args.alias,
                          check=not args.no_check,
                          allow_missing=args.allow_missing)
        except PackError as e:
            print(f"[pack] refused: {e}", file=sys.stderr)
            return 1
    print(f"[pack] done: {report['document']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
