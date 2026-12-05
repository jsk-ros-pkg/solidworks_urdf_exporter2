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
- Parts are copied as files; each assembly, sub-assemblies first, goes
  through ``CopyDocument`` with the whole old-to-new path map, so every
  level of the tree points into the new folder.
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
given, before it calls a reference missing.

``pack`` refuses rather than guesses: a missing reference (unless
``allow_missing``: assemblies often point at another user's temp folder,
which the source cannot load either), two different files with one name
(a flat folder holds only one), a non-empty target folder, or documents
already open in the SolidWorks doing the copy (it would have to close
them, and closing discards unsaved edits).
"""
from __future__ import annotations

import argparse
import filecmp
import ntpath
import os
import re
import shutil
import sys

from .swcom import (
    SW_DOC_ASSEMBLY,
    SW_OPEN_SILENT,
    doc_type_for,
    open_doc6,
    safe_call,
    safe_prop,
)

#: ``swMoveCopyOptions_e.swMoveCopyOptionsOverwriteExistingDocs``.  The
#: target folder is new and checked empty, so the only files it can
#: overwrite are the part copies this module wrote a moment earlier.
COPY_OVERWRITE = 1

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


def resolve(path, aliases=(), exists=os.path.exists):
    """The first form of ``path`` that exists, or None."""
    for cand in path_variants(path, aliases):
        if exists(cand):
            return cand
    return None


def plan(document, references, out_dir, aliases=(), exists=os.path.exists,
         same_file=None, join=ntpath.join):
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
        File checks and the join for target paths, replaceable in tests.
        ``same_file(a, b)`` is True when two sources hold the same bytes.

    Returns
    -------
    dict
        ``copies``: ``[(source, target, stored)]`` for every distinct file,
        the top document last; ``old``/``new``: the path map to hand to
        ``CopyDocument`` (every stored form of a reference -> its copy);
        ``missing``: stored references found nowhere; ``clashes``:
        ``{name: [sources]}`` for different files sharing one name;
        ``embedded``: references kept inside their parent (:data:`EMBEDDED`),
        which need no copy.
    """
    if same_file is None:
        def same_file(a, b):
            return filecmp.cmp(a, b, shallow=False)
    by_name = {}
    missing = []
    old, new = [], []
    embedded = []
    for stored in references:
        if is_embedded(stored):
            embedded.append(stored)
            continue
        name = ntpath.basename(stored)
        target = join(out_dir, name)
        for form in path_variants(stored, aliases):
            if form not in old:
                old.append(form)
                new.append(target)
        source = resolve(stored, aliases, exists)
        if source is None:
            missing.append(stored)
            continue
        by_name.setdefault(name.lower(), []).append((source, target, stored))
    clashes = {}
    copies = []
    for name, entries in by_name.items():
        first = entries[0]
        others = {}
        for src, _, _ in entries[1:]:
            if _norm(src) != _norm(first[0]):
                others.setdefault(_norm(src), src)
        differ = [s for s in others.values() if not same_file(first[0], s)]
        if differ:
            clashes[name] = [first[0], *differ]
        copies.append(first)
    top = resolve(document, aliases, exists) or document
    top_name = ntpath.basename(document)
    # an assembly cannot reference itself, so a reference with its name is
    # another file that the copy of the top would overwrite
    if top_name.lower() in by_name:
        clashes[top_name.lower()] = [top] + [
            s for s, _, _ in by_name[top_name.lower()]]
    copies.append((top, join(out_dir, top_name), document))
    return {"copies": copies, "old": old, "new": new, "missing": missing,
            "clashes": clashes, "embedded": embedded}


def _bstr_array(values):
    import pythoncom
    from win32com.client import VARIANT
    return VARIANT(pythoncom.VT_ARRAY | pythoncom.VT_BSTR, list(values))


def references(app, document):
    """Every file ``document`` references, deepest levels too.

    The search flag is on: a reference stored under a path this PC does not
    have (another user's Drive folder name) is reported where SolidWorks
    finds it, and the files below it are listed too.  With it off, MEVIUS
    listed 14 of its 56 files, the sub-assemblies' own parts left out
    (sw-asus, 2026-12-05).  A reference found nowhere comes back as stored.
    """
    flat = safe_call(app, "GetDocumentDependencies2", document, True, True,
                     False) or ()
    return [str(flat[i]) for i in range(1, len(flat), 2)]


def _open_documents(app):
    docs = safe_call(app, "GetDocuments") or ()
    return [safe_prop(d, "GetPathName") or safe_prop(d, "GetTitle")
            for d in docs]


def _search_folders(app):
    return safe_call(app, "GetSearchFolders", SEARCH_REFERENCED_DOCUMENTS)


def _known(path, missing):
    """True if ``path`` is one of ``missing``, in any of its forms."""
    forms = {_norm(f) for m in missing for f in path_variants(m)}
    return _norm(path) in forms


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
        ``components``, ``suppressed``, ``missing`` and ``embedded``
        (counts) and ``unresolved`` (a list of ``{"name", "path", "suppression"}``).
    """
    saved = _search_folders(app)
    app.SetSearchFolders(SEARCH_REFERENCED_DOCUMENTS, "")
    try:
        doc, err, _warn = open_doc6(app, document, doc_type_for(document),
                                    SW_OPEN_SILENT)
        if doc is None:
            raise PackError(f"the copy at {document} would not open "
                            f"(error {err})")
        try:
            if doc_type_for(document) != SW_DOC_ASSEMBLY:
                return {"components": 0, "suppressed": 0, "missing": 0,
                        "embedded": 0, "unresolved": []}
            safe_call(doc, "ResolveAllLightWeightComponents", False)
            comps = safe_call(doc, "GetComponents", False) or ()
            unresolved = []
            suppressed = 0
            absent = 0
            embedded = 0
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
                # swComponentSuppressionState_e: 0 suppressed, 1 lightweight,
                # 2 fully resolved, 3 resolved, 4 fully lightweight.  Only a
                # resolved component has really been loaded from a file.
                if state == 0:
                    # never loaded, so it reports its STORED path: what
                    # matters is that its file came along
                    suppressed += 1
                    if os.path.exists(os.path.join(folder,
                                                   os.path.basename(path))):
                        continue
                elif state in (2, 3) and _inside(path, folder):
                    continue
                unresolved.append({"name": safe_prop(comp, "Name2"),
                                   "path": path, "suppression": state})
            return {"components": len(comps), "suppressed": suppressed,
                    "missing": absent, "embedded": embedded,
                    "unresolved": unresolved}
        finally:
            safe_call(app, "CloseDoc", safe_prop(doc, "GetTitle"))
    finally:
        app.SetSearchFolders(SEARCH_REFERENCED_DOCUMENTS, saved or "")
        if (_search_folders(app) or "") != (saved or ""):
            raise PackError("could not restore the referenced-document "
                            f"search folders; they were: {saved!r}")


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
        (the stored paths) and, with ``check``, the :func:`open_check`
        result (its ``missing`` becomes ``missing_components``).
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

    refs = references(app, source)
    progress(f"[pack] {os.path.basename(source)}: {len(refs)} references")
    p_embedded = sum(1 for r in refs if is_embedded(r))
    if p_embedded:
        progress(f"[pack] {p_embedded} of them are kept inside their parent "
                 f"assembly (imported or virtual) and travel with it")
    p = plan(source, refs, out_dir, aliases, join=os.path.join)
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
            f"both: {dict(list(p['clashes'].items())[:5])}")

    os.makedirs(out_dir, exist_ok=True)
    asms = []
    for src, dst, _stored in p["copies"]:
        if not _inside(dst, out_dir):
            raise PackError(f"refusing to write outside {out_dir}: {dst}")
        if doc_type_for(src) == SW_DOC_ASSEMBLY:
            asms.append((src, dst))
        else:
            shutil.copy2(src, dst)
    progress(f"[pack] copied {len(p['copies']) - len(asms)} part file(s); "
             f"rewriting {len(asms)} assembly file(s)")
    old, new = _bstr_array(p["old"]), _bstr_array(p["new"])
    # sub-assemblies before the top, which plan() put last.  The return
    # code is swMoveCopyError_e: 0 none, 1 source does not exist, 2 fail.
    # 1 came back for every assembly of eleven robots whose copies were
    # written and fully rewritten (sw-asus, 2026-12-05); probably because
    # the path map names forms of each reference that do not exist on this
    # PC.  So only 2 is taken as failure here, and the check below decides.
    # https://help.solidworks.com/2023/english/api/swconst/SOLIDWORKS.Interop.swconst~SOLIDWORKS.Interop.swconst.swMoveCopyError_e.html
    for src, dst in asms:
        code = app.CopyDocument(src, dst, old, new, COPY_OVERWRITE)
        if code not in (0, 1) or not os.path.exists(dst):
            raise PackError(f"CopyDocument returned {code!r} for {src}")

    copy = p["copies"][-1][1]
    now = references(app, copy)
    outside = [r for r in now
               if not _inside(r, out_dir) and not _known(r, p["missing"])
               and not is_embedded(r)]
    if outside:
        raise PackError(f"the copy still references {len(outside)} file(s) "
                        f"outside {out_dir}: {outside[:5]}")
    report = {"document": copy, "files": len(p["copies"]),
              "references": len(now), "missing": p["missing"]}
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
                 f"missing as in the source)")
    return report


def _alias(text):
    if "=" not in text:
        raise argparse.ArgumentTypeError("an alias is OLD=NEW")
    a, b = text.split("=", 1)
    return a, b


def main(argv=None):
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
