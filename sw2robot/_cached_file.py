"""Make a file once, keep it as a cache, and never show a half-written one."""
import os
import threading

_locks = {}
_locks_guard = threading.Lock()


def _lock_for(path):
    key = os.path.normcase(os.path.abspath(path))
    with _locks_guard:
        lock = _locks.get(key)
        if lock is None:
            lock = _locks[key] = threading.Lock()
        return lock


def temp_path(path):
    """A temporary name for writing ``path``: in the same folder (so
    ``os.replace`` stays atomic), unique per process and thread, starting with
    ``.`` and ending in ``.tmp`` so nothing that looks for the real files picks
    it up."""
    directory, name = os.path.split(path)
    return os.path.join(
        directory, f".{name}.{os.getpid()}.{threading.get_ident()}.tmp")


def make_once(path, write, fresh=os.path.exists):
    """Return ``path``, made by ``write`` unless ``fresh(path)`` says it is
    already good.

    Within one process only one thread makes a given ``path``; the others wait
    for it and then use its file.  ``fresh`` is asked again once a thread holds
    the lock, so a waiter takes the file the maker just put in place.  When the
    maker fails, the next waiter makes the file itself rather than getting the
    maker's error.  Different paths are made at the same time.

    ``write(tmp)`` writes the whole file to ``tmp`` (see :func:`temp_path`; its
    name carries no format, so pass the format explicitly).  Only a complete
    file is put in place, with ``os.replace``, so a reader sees the old file or
    the new one.  Two processes may both make it; each ends with a whole file.
    ``tmp`` is removed on any failure.

    Parameters
    ----------
    path : str
        The file to make.
    write : callable
        ``write(tmp)`` writes the content to the file ``tmp``.
    fresh : callable
        ``fresh(path)`` is true when the existing ``path`` can be used as it
        is.  Default: it exists.

    Returns
    -------
    str
        ``path``.

    Raises
    ------
    Exception
        Whatever ``write`` raised; or the ``PermissionError`` of a replace that
        Windows refused (another process has ``path`` open) while ``path`` is
        still not fresh.
    """
    if fresh(path):
        return path
    with _lock_for(path):
        if fresh(path):
            return path
        tmp = temp_path(path)
        try:
            write(tmp)
            try:
                os.replace(tmp, path)
            except PermissionError:
                # Windows: another process has the target open, most likely
                # one that has just made it -- use its file
                if not (os.path.exists(path) and fresh(path)):
                    raise
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    return path
