"""Components SolidWorks returned as suppressed: on purpose, missing or broken.

SolidWorks gives a component whose file is missing or cannot be read back
as *suppressed* (``GetSuppression == 0``), exactly like one the user
suppressed on purpose; no member of the component tells them apart.  What
does (measured on a real SolidWorks):

- the error value of ``OpenDoc6`` for the top assembly holds
  ``swFileNotFoundError`` (2) when a referenced file is missing, at any
  depth, and does not when a component is only suppressed;
- whether the component's file can be found where SolidWorks looks: the
  path it was saved with, beside the assembly, and the search folders
  :meth:`~.swcom.SolidWorks.open_copy` registers;
- for a file that is found, its first 512 bytes (:func:`head_problem`).

What is told is a *file*, not an instance: a sub-assembly used twice with
one part file missing is one missing file, named once with both of its
instances.  Two saved paths are the same file when Windows takes them for
one (:func:`~.swcom._win_path_key`: case and slash direction do not
matter).

What the head can tell, and what it cannot
------------------------------------------
Sound SolidWorks files of one laboratory (796 of them) all were 512 bytes
or longer and all had at least one of these marks: the head of a
compound-file container (the format before SolidWorks 2015), the bytes
``00 00 00 04`` at offset 4, the bytes ``14 00 06 00 08 00`` within the
first 512 bytes.  Another SolidWorks version may differ, and a sound part
told as broken is worse than a broken one missed, so a file is told as
broken only when

- it cannot be read, is empty or shorter than 512 bytes (cut off), or
- its head holds only zero bytes, or none of the three marks.

A file whose head is sound but whose body is damaged (cut in half, zeroed
after its first few kilobytes) is NOT told: it looks like a part
suppressed on purpose, and nothing common marks the end of such a file.
Opening each suppressed part alone would tell, but costs 0.3 s per part
and an assembly can have hundreds, so it is not done.

:func:`dropped_components` decides which suppressed components are missing
or broken, :func:`report_dropped` records them (:mod:`.read_failures`), so
they are told with the other failed reads: in the closing summary, in
``graph.json`` and in every build report.  The robot is still written
without them.
"""
from __future__ import annotations

import collections
import os

from . import read_failures
from .swcom import _win_path_key, as_iface, safe_call, safe_prop

#: swFileLoadError_e.swFileNotFoundError
FILE_NOT_FOUND = 2

#: bytes read from the head of a file; no sound SolidWorks file is shorter
_HEAD = 512
#: the head of a compound-file container (SolidWorks before 2015)
_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
#: the bytes at offset 4 of the later container
_MARK_AT_4 = b"\x00\x00\x00\x04"
#: bytes found within the first 512 bytes of the later container
_MARK_IN_HEAD = b"\x14\x00\x06\x00\x08\x00"


def _file_name(path):
    return str(path or "").replace("\\", "/").rsplit("/", 1)[-1]


def suppressed_components(doc):
    """``[(instance name, saved path)]`` of the components of ``doc``, at
    every depth, that SolidWorks returned as suppressed."""
    out = []
    for c in list(safe_call(doc, "GetComponents", False) or []):
        ct = as_iface(c, "IComponent2")
        name = safe_prop(ct, "Name2")
        if name and safe_call(ct, "GetSuppression") == 0:
            out.append((str(name), str(safe_prop(ct, "GetPathName") or "")))
    return out


def locate(saved, folders):
    """Where SolidWorks would find the file saved as ``saved``: that path,
    else a file of its name in one of ``folders``; None when nowhere."""
    if saved and os.path.isfile(saved):
        return saved
    name = _file_name(saved)
    if not name:
        return None
    for d in folders:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return None


def head_problem(path):
    """Why the head of ``path`` shows it is not a readable SolidWorks file,
    or None when the head cannot tell (which is not proof that it is
    sound; see the module text for what it can tell)."""
    try:
        with open(path, "rb") as f:
            head = f.read(_HEAD)
    except OSError as e:
        return f"it cannot be read ({e!r})"
    if not head:
        return "it is empty"
    if len(head) < _HEAD:
        return f"it is cut off: it has only {len(head)} bytes"
    if not head.strip(b"\0"):
        return "its head holds only zero bytes"
    if not (head.startswith(_OLE_MAGIC) or head[4:8] == _MARK_AT_4
            or _MARK_IN_HEAD in head):
        return "it is not a SolidWorks file: its head has none of the marks " \
               "of one"
    return None


def _by_file(suppressed):
    """``suppressed`` grouped by the file each was saved with, as Windows
    compares paths: ``[(saved path, [instance names])]``, in order."""
    files = collections.OrderedDict()
    for name, saved in suppressed:
        files.setdefault(_win_path_key(saved), (saved, []))[1].append(name)
    return list(files.values())


def _instances(names):
    """The instances of one file for a reason: the name of one, or how many
    and the first few."""
    if len(names) == 1:
        return names[0]
    return f"{len(names)} instances ({read_failures._shown(names)})"


def dropped_components(suppressed, open_error, folders):
    """Which of the files of the ``suppressed`` components are missing or
    broken, one entry per file (:func:`_by_file`).

    Parameters
    ----------
    suppressed : list of (str, str)
        ``(instance name, saved path)`` (:func:`suppressed_components`).
    open_error : int or None
        The error value ``OpenDoc6`` gave for the top assembly; None when
        sw2robot did not open it (an assembly open in the user's own
        SolidWorks): a component whose file is found nowhere is then not
        told, since nothing shows it was not suppressed on purpose.
    folders : list of str
        Where SolidWorks looks for a file besides its saved path: the
        assembly's folder first, then the registered search folders.

    Returns
    -------
    list of (kind, str, str)
        ``(read_failures kind, file name as saved, why)``.
    """
    missing, out, heads = [], [], {}
    for saved, names in _by_file(suppressed):
        found = locate(saved, folders)
        if found is None:
            if open_error is not None and open_error & FILE_NOT_FOUND:
                missing.append((saved, names))
            continue            # suppressed on purpose, its file gone
        key = _win_path_key(os.path.abspath(found))
        if key not in heads:
            heads[key] = head_problem(found)
        if heads[key]:
            out.append((read_failures.BROKEN_FILE, _file_name(saved),
                        f"{_instances(names)}: {heads[key]}"))
    for saved, names in missing:
        why = f"{_instances(names)}: its file was not found: " \
              f"{_file_name(saved)}"
        if len(missing) > 1:
            every = ", ".join(_file_name(s) for s, _ in missing)
            why += (f"; SolidWorks reported a missing file and none of "
                    f"these {len(missing)} files of suppressed components "
                    f"is found ({every}), so at least one of them is "
                    f"missing (the others may be suppressed on purpose)")
        out.append((read_failures.MISSING_FILE, _file_name(saved), why))
    return out


def report_dropped(doc, open_error, folders):
    """Record (:func:`read_failures.record`) the files of the components of
    ``doc`` that are missing or broken (:func:`dropped_components`)."""
    for kind, part, why in dropped_components(
            suppressed_components(doc), open_error, folders):
        read_failures.record(kind, part, detail=why)
