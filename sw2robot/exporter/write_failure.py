"""What a failed write of an output file means: the run stops.

An export step can fail for two different reasons.  SolidWorks may have no
geometry for a part (an empty or suppressed part); the run goes on without
that mesh.  Or the file could not be written (the folder refuses it, the disk
is full); then whatever the run would write next lacks that file, so the run
stops with :class:`OutputNotWritten`, naming the path and the reason.

Every place that catches a failed export asks :func:`raise_if_not_written`
(as it asks :func:`~sw2robot.exporter.swcom.raise_if_dead` about a SolidWorks
that died), and every place where SolidWorks' SaveAs reports a failure without
an exception asks :func:`raise_if_save_refused`.
"""
from __future__ import annotations

import functools
import os
import sys
from contextlib import contextmanager

from sw2robot._cached_file import remove_folder, temp_path

# The longest path Windows' file functions take without long paths: MAX_PATH
# (260) less the closing NUL.  Mesh names are cut to it (mesh.mesh_out_path)
# on every system except Windows with long paths on for this process, where
# they are cut to LONG_MAX_PATH (see longest_path); so only there may a long
# name differ from the one the same package gets elsewhere.
CLASSIC_MAX_PATH = 259
# With long paths on, Windows takes paths of up to 32767 characters
# (including the closing NUL).
LONG_MAX_PATH = 32766


@functools.cache
def _long_paths_enabled():
    """Whether Windows long paths are on for THIS process: asks
    ``RtlAreLongPathsEnabled``, which is true only when both the system
    setting (LongPathsEnabled) and the program's manifest (python.exe is
    longPathAware) allow them.  False on other systems and on Windows
    versions without the function (before Windows 10 1607)."""
    if sys.platform != "win32":
        return False
    import ctypes
    try:
        enabled = ctypes.WinDLL("ntdll").RtlAreLongPathsEnabled
    except AttributeError:
        return False
    enabled.restype = ctypes.c_ubyte
    enabled.argtypes = []
    return bool(enabled())


def longest_path():
    """The longest absolute path this process can write a file at: Windows'
    limit (:data:`LONG_MAX_PATH` when long paths are on for this process,
    otherwise :data:`CLASSIC_MAX_PATH`), or the system's own ``PATH_MAX``
    elsewhere, so a folder that is too long only for Windows is not refused
    on another system."""
    if sys.platform != "win32":
        return os.pathconf("/", "PC_PATH_MAX") - 1      # less the closing NUL
    return LONG_MAX_PATH if _long_paths_enabled() else CLASSIC_MAX_PATH


def longest_mesh_path():
    """The path length mesh names are cut to (:func:`~.mesh.mesh_out_path`):
    :func:`longest_path`, but never more than :data:`CLASSIC_MAX_PATH`
    without Windows long paths, so the names are the same on every such
    system."""
    if _long_paths_enabled():
        return longest_path()
    return min(longest_path(), CLASSIC_MAX_PATH)


def write_room(path):
    """How long a path writing the file ``path`` uses: the longer of its
    absolute path and that of the temporary file it is written through first
    (:func:`sw2robot._cached_file.temp_path`, in the same folder), whose
    name may be longer than a short final name."""
    path = os.path.abspath(path)
    return max(len(path), len(temp_path(path)))


def _too_long_hint(paths):
    """The advice for a write that failed because one of ``paths`` (the
    target, and the file the ``OSError`` names, such as its temporary file)
    is longer than this process can write; "" when none is."""
    limit = longest_path()
    longest = max(len(os.path.abspath(p)) for p in paths)
    if longest <= limit:
        return ""
    return (f"; the path is {longest} characters, longer than the {limit} "
            f"this process can write: choose a shorter output folder, or "
            f"turn on Windows' LongPathsEnabled setting")


class OutputNotWritten(Exception):
    """An output file could not be written; the run stops before it writes
    anything that would lack the file.

    Parameters
    ----------
    step : str
        What was being written (``"mesh export"``).
    path : str
        The file that could not be written.
    reason : BaseException or str
        Why: the ``OSError`` caught, or a description.
    """

    def __init__(self, step, path, reason):
        self.step = step
        self.path = str(path)
        self.reason = reason
        why = (f"{type(reason).__name__}: {reason}"
               if isinstance(reason, BaseException) else str(reason))
        hint = ""
        if isinstance(reason, OSError):
            # the path that failed: the target, or what the error names (the
            # temporary file beside it is longer than a short target)
            hint = _too_long_hint(
                [self.path] + [os.fsdecode(f) for f in
                               (reason.filename, reason.filename2)
                               if isinstance(f, (str, bytes))])
        super().__init__(
            f"{step}: could not write {self.path} ({why}){hint}; the run was "
            f"stopped so that no package is written without this file")


class OutputFolderTooLong(OutputNotWritten):
    """The output folder is too long for the files a run writes there; the
    run stops before it writes any (see :func:`check_room`).

    Parameters
    ----------
    step : str
        What the run was about to do (``"extraction"``).
    folder : str
        The output folder.
    path : str
        The longest file the run would write (or whose temporary file is).
    room : int
        How long a path writing ``path`` uses (:func:`write_room`).
    limit : int
        The longest path this process can write (:func:`longest_path`).
    """

    def __init__(self, step, folder, path, room, limit):
        self.folder = str(folder)
        self.over = room - limit
        reason = (f"the output folder {self.folder} is {self.over} "
                  f"character(s) too long for the files this run writes "
                  f"there: writing {path} takes a path of {room} characters, "
                  f"and this process can write {limit}; choose an output "
                  f"folder at least {self.over} character(s) shorter, or "
                  f"turn on Windows' LongPathsEnabled setting")
        Exception.__init__(self, f"{step}: {reason}; nothing was written")
        self.step, self.path, self.reason = step, str(path), reason


def check_room(folder, paths, step):
    """Raise :class:`OutputFolderTooLong` unless every file of ``paths`` (and
    the temporary file each is written through) fits in the longest path
    this process can write.  The one rule for how long an output folder may
    be: asked once, before a run writes anything (see
    :func:`sw2robot.exporter.output_room.check_run_fits`), and by a writer
    that only knows its names later, before it writes the first of them.

    Parameters
    ----------
    folder : str
        The output folder ``paths`` are in, for the message.
    paths : iterable of str
        The files the run will write.
    step : str
        What the run is about to do, for the message.
    """
    limit = longest_path()
    rooms = [(write_room(p), p) for p in paths]
    if not rooms:
        return
    room, path = max(rooms)
    if room > limit:
        raise OutputFolderTooLong(step, folder, path, room, limit)


def raise_if_not_written(exc, step, path):
    """Re-raise ``exc`` as :class:`OutputNotWritten` when it is a failure to
    write ``path`` (an ``OSError``); return quietly otherwise, so the
    caller's handling of a part without geometry goes on.

    Parameters
    ----------
    exc : BaseException
        The exception a per-item ``except`` caught.
    step : str
        What was being written, for the message.
    path : str
        The file being written.
    """
    if isinstance(exc, OutputNotWritten):
        raise exc
    if isinstance(exc, OSError):
        raise OutputNotWritten(step, path, exc) from exc


# The probe writes this much, not only a name: on a full disk an empty file
# can still be made, while a SaveAs of a mesh fails.
_PROBE_BYTES = 8192


def _unlikely_name(prefix, suffix):
    return f"{prefix}{os.urandom(8).hex()}{suffix}"


def create_file(folder, prefix="", suffix=""):
    """Create a new file in ``folder`` under an unlikely name, in one try,
    and return ``(fd, path)``; raise the ``OSError`` when it cannot be made.

    Use this, not ``tempfile.mkstemp(dir=...)``, for a folder the user chose
    (a package): on Windows ``mkstemp`` takes a ``PermissionError`` for a name
    already in use and tries the next name, up to ``TMP_MAX`` times, whenever
    ``os.access`` says the folder is writable -- which it does for a folder
    whose ACL denies writes, so the run never ends."""
    flags = (os.O_CREAT | os.O_EXCL | os.O_WRONLY
             | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOINHERIT", 0))
    path = os.path.join(folder, _unlikely_name(prefix, suffix))
    return os.open(path, flags, 0o600), path


@contextmanager
def temporary_folder(folder, prefix=""):
    """A new folder in ``folder`` (made in one try, see :func:`create_file`),
    removed with what it holds at the end (by :func:`remove_folder`, which
    never changes the result of the work done in it); for
    ``TemporaryDirectory(dir=...)`` in a folder the user chose."""
    path = os.path.join(folder, _unlikely_name(prefix, ""))
    os.mkdir(path, 0o700)
    try:
        yield path
    finally:
        remove_folder(path)


def folder_write_error(folder):
    """The ``OSError`` met when a small file is written in ``folder``, or
    None when it can be written (tried, not guessed from permission bits,
    which an ACL or a read-only share does not show)."""
    try:
        fd, probe = create_file(folder, prefix=".sw2robot_probe_")
    except OSError as e:
        return e
    try:
        with open(fd, "wb") as f:
            f.write(b"\0" * _PROBE_BYTES)
            f.flush()
            os.fsync(f.fileno())
    except OSError as e:
        return e
    finally:
        try:
            os.remove(probe)
        except OSError:
            pass
    return None


def raise_if_save_refused(path, step, saved_at):
    """For a SaveAs that reported failure (returned False or left no file)
    without an exception: raise :class:`OutputNotWritten` for ``path`` when
    the folder of ``saved_at`` (the path SaveAs was given) cannot be written,
    which tells a refused write apart from a part without geometry.  Ask once
    per such SaveAs, only when it left no file."""
    error = folder_write_error(os.path.dirname(os.path.abspath(saved_at)))
    if error is not None:
        raise OutputNotWritten(step, path, error)
