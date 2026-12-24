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

import os
import shutil
from contextlib import contextmanager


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
        super().__init__(
            f"{step}: could not write {self.path} ({why}); the run was "
            f"stopped so that no package is written without this file")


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
    removed with what it holds at the end; for ``TemporaryDirectory(dir=...)``
    in a folder the user chose."""
    path = os.path.join(folder, _unlikely_name(prefix, ""))
    os.mkdir(path, 0o700)
    try:
        yield path
    finally:
        shutil.rmtree(path)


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


def raise_if_save_refused(path, step):
    """For a SaveAs that reported failure (returned False or left no file)
    without an exception: raise :class:`OutputNotWritten` when ``path``'s
    folder cannot be written, which tells a refused write apart from a part
    without geometry.  Ask once per such SaveAs, only when it left no file."""
    error = folder_write_error(os.path.dirname(os.path.abspath(path)))
    if error is not None:
        raise OutputNotWritten(step, path, error)
