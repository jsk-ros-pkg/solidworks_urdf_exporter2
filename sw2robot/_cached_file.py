"""Make a file once, keep it as a cache, and never show a half-written one."""
import contextlib
import hashlib
import logging
import os
import shutil
import threading
import time

from sw2robot._text_io import open_lf

logger = logging.getLogger(__name__)

# How often, and how long apart, a replace or removal that Windows refuses is
# tried: ``os.replace`` raises PermissionError there while a reader has the
# target open (Python opens files without delete sharing), where writing in
# place worked; the editor reads package files while a rebuild rewrites them.
# Removing a file another program still holds (a virus scanner, the search
# indexer, SolidWorks) is refused the same way (WinError 32).  POSIX never
# refuses.  Read at call time, so it is the one default of every function
# here.
REPLACE_ATTEMPTS = 40
REPLACE_WAIT_S = 0.05

_locks = {}
_locks_guard = threading.Lock()


def _lock_for(path):
    # re-entrant: a writer may rewrite its own temporary file through
    # replace_file (the 3DXML part-name fix inside a SaveAs write)
    key = os.path.normcase(os.path.abspath(path))
    with _locks_guard:
        lock = _locks.get(key)
        if lock is None:
            lock = _locks[key] = threading.RLock()
        return lock


def temp_path(path):
    """A temporary name for writing ``path``: in the same folder (so
    ``os.replace`` stays atomic), unique per process and thread, starting with
    ``.`` and ending in ``.tmp`` so nothing that looks for the real files picks
    it up.

    The name is a short hash of the target's name, the process and the thread,
    13 characters whatever the target's length: a mesh name shortened so its
    path is exactly Windows' MAX_PATH (see ``mesh.mesh_out_path``, at least 14
    characters) gets a temporary path no longer than itself."""
    directory, name = os.path.split(path)
    key = f"{name}\0{os.getpid()}\0{threading.get_ident()}"
    digest = hashlib.md5(key.encode("utf-8", "surrogatepass")).hexdigest()
    return os.path.join(directory, f".{digest[:8]}.tmp")


def _remove(tmp):
    """Remove the temporary file ``tmp``, quietly."""
    try:
        if os.path.exists(tmp):
            os.remove(tmp)
    except OSError:
        pass


def _retry_refused(action, attempts=None, wait=None, use_other=None):
    """Run ``action()``, trying again when Windows refuses it with a
    ``PermissionError`` (another program has the file open): ``attempts``
    tries (default :data:`REPLACE_ATTEMPTS`), ``wait`` seconds apart (default
    :data:`REPLACE_WAIT_S`), unless ``use_other()`` says what is there now
    will do.  Raises the last ``PermissionError``; any other exception at
    once."""
    attempts = REPLACE_ATTEMPTS if attempts is None else attempts
    wait = REPLACE_WAIT_S if wait is None else wait
    for attempt in range(attempts):
        try:
            action()
            return
        except PermissionError:
            if use_other is not None and use_other():
                return
            if attempt == attempts - 1:
                raise
            time.sleep(wait)


def remove_folder(path, attempts=None, wait=None):
    """Remove the temporary folder ``path`` with what it holds, as cleanup
    that never changes the caller's result.

    A removal Windows refuses (another program still holds a file in it) is
    tried like a refused replace (see :data:`REPLACE_ATTEMPTS`).  A folder
    that still cannot be removed is reported once, as a warning naming it,
    and left; nothing is raised, so a ``finally`` that calls this hands on
    the caller's own return value or exception.

    Returns
    -------
    bool
        Whether ``path`` is gone.
    """
    try:
        _retry_refused(lambda: shutil.rmtree(path), attempts, wait)
        return True
    except OSError as e:
        if not os.path.lexists(path):
            return True
        # Going on is right: the folder only held a copy of work that is
        # either in place already or failed for a reason the caller reports;
        # a folder left behind costs disk space, not a wrong result.
        logger.warning(f"could not remove the temporary folder {path} "
                       f"({e!r}); it was left there and may be deleted "
                       f"by hand")
        return False


def _write_and_replace(path, write, tmp_name, attempts, wait, use_other):
    """Write ``path`` through a temporary file and put it in place.  The
    caller holds ``path``'s lock.

    ``tmp_name`` given: the temporary file is ``tmp_name`` directly in
    ``path``'s folder (for a writer that decides by the file name, such as
    SolidWorks' ``SaveAs``), held under its own lock while in use, since every
    target in the folder shares it.  A replace Windows refuses is tried
    ``attempts`` times (default :data:`REPLACE_ATTEMPTS`), ``wait`` seconds
    apart (default :data:`REPLACE_WAIT_S`), unless ``use_other()`` says the
    file now there can be used.  The temporary file is removed on any
    failure."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    if tmp_name is None:
        tmp, held = temp_path(path), contextlib.nullcontext()
    else:
        tmp = os.path.join(directory, tmp_name)
        held = _lock_for(tmp)
    with held:
        try:
            write(tmp)
            # Windows: another process may have the target open
            _retry_refused(lambda: os.replace(tmp, path), attempts, wait,
                           use_other)
        finally:
            _remove(tmp)


def replace_file(path, write, attempts=None, wait=None, tmp_name=None):
    """Replace ``path`` with what ``write`` writes, never showing a
    half-written file.

    ``write(tmp)`` runs while this process holds ``path``'s lock (the one
    :func:`make_once` takes), so it may read the current ``path`` to build the
    new content: a read-modify-write by two threads loses neither update.  A
    reader sees the old file or the new one.  The temporary file is removed on
    any failure, and ``path`` is then left as it was.

    Parameters
    ----------
    path : str
        The file to write; its folder is made when missing.
    write : callable
        ``write(tmp)`` writes the whole new content to the file ``tmp``.
    attempts : int or None
        How often a replace Windows refuses (a reader has ``path`` open) is
        tried; ``None``: :data:`REPLACE_ATTEMPTS`.
    wait : float or None
        Seconds between those tries; ``None``: :data:`REPLACE_WAIT_S`.
    tmp_name : str or None
        A fixed file name for ``tmp``, directly in ``path``'s folder and held
        under its own lock while in use; ``None``: :func:`temp_path`.

    Raises
    ------
    Exception
        Whatever ``write`` raised; or the ``PermissionError`` of a replace
        Windows still refused after ``attempts`` tries.
    """
    with _lock_for(path):
        _write_and_replace(path, write, tmp_name, attempts, wait,
                           lambda: False)


def write_bytes(tmp, data):
    """Write ``data`` to the file ``tmp`` (a ``write`` for the functions
    here)."""
    with open(tmp, "wb") as f:
        f.write(data)


def write_text(tmp, text):
    """Write ``text`` to the file ``tmp`` as UTF-8 with LF line ends (a
    ``write`` for the functions here)."""
    with open_lf(tmp) as f:
        f.write(text)


def replace_text(path, text):
    """Write ``text`` to ``path`` so a concurrent reader sees the old file or
    the new one, never a truncated one.

    Opening the target with ``"w"`` empties it before the new text lands; a
    reader in that window (the editor's page, collision fit or auto-limits
    reading a package file while a save rebuilds it) parses an empty file.
    The text goes to a temporary file in the same directory instead, then
    ``os.replace`` swaps it in.  The temporary name starts with ``.`` and
    ends in ``.tmp``, so nothing that looks for the package's files picks it
    up.

    Parameters
    ----------
    path : str
        The file to write.
    text : str
        Its new content.

    Raises
    ------
    PermissionError
        Windows still refused the replace after
        :data:`sw2robot._cached_file.REPLACE_ATTEMPTS` tries, because a
        reader kept the file open; the target is unchanged.
    """
    replace_file(path, lambda tmp: write_text(tmp, text))


def replace_bytes(path, data, attempts=None, wait=None):
    """:func:`replace_file` with the bytes ``data``."""
    replace_file(path, lambda tmp: write_bytes(tmp, data),
                 attempts=attempts, wait=wait)


def make_once(path, write, fresh=os.path.exists, tmp_name=None):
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
    A replace Windows refuses uses the other process's file at once when it
    is fresh, and is otherwise retried like :func:`replace_file`.  ``tmp`` is
    removed on any failure.

    Parameters
    ----------
    path : str
        The file to make.
    write : callable
        ``write(tmp)`` writes the content to the file ``tmp``.
    fresh : callable
        ``fresh(path)`` is true when the existing ``path`` can be used as it
        is.  Default: it exists.
    tmp_name : str or None
        See :func:`replace_file`.

    Returns
    -------
    str
        ``path``.

    Raises
    ------
    Exception
        Whatever ``write`` raised; or the ``PermissionError`` of a replace that
        Windows still refused after :data:`REPLACE_ATTEMPTS` tries (another
        process has ``path`` open) while ``path`` is still not fresh.
    """
    if fresh(path):
        return path
    with _lock_for(path):
        if fresh(path):
            return path
        _write_and_replace(
            path, write, tmp_name, None, None,
            lambda: os.path.exists(path) and fresh(path))
    return path


# ------------------------------------------------ what a generated file holds
# THE rule for reusing a generated file: it may be used again only when
# everything that decides its content is the same -- each source file's
# content (not its time), the configuration, plane or pose, the options, and
# the version of the code that writes it.  Callers give those inputs; the
# functions below decide the name (:func:`input_key`) or the freshness
# (:func:`make_keyed`).  Nothing else compares a file's time with another's.

_digests = {}
_digests_guard = threading.Lock()


def _stat_key(path):
    """What tells, without reading it, that ``path`` may hold other bytes:
    size, modification time, and -- since a file put back with an earlier
    time keeps size and that time -- the inode and the change time, which
    POSIX sets on every write and every ``utime``.  (Windows gives its
    creation time there: a file rewritten in place with the same size and
    its old time set back is not seen there.)"""
    st = os.stat(path)
    return st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns


def file_digest(path):
    """The SHA-256 of the bytes of ``path`` (``bytes``).

    Read at most once per process while the file's :func:`_stat_key` stays
    the same; any change (also a time that goes backwards, a file replaced
    by an older one) reads it again.  Raises
    ``OSError`` when the file cannot be read."""
    key = os.path.normcase(os.path.abspath(path))
    stat = _stat_key(path)
    with _digests_guard:
        known = _digests.get(key)
    if known is not None and known[0] == stat:
        return known[1]
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").digest()
    with _digests_guard:
        _digests[key] = (stat, digest)
    return digest


class Source:
    """An input of :func:`input_key` that is a file: its content counts."""

    __slots__ = ("path",)

    def __init__(self, path):
        self.path = path


def input_key(*inputs):
    """A ``hashlib`` SHA-256 object of everything that decides a generated
    file's content, in order: a :class:`Source` adds its file's
    :func:`file_digest`, ``bytes`` are added as they are, a ``str`` as UTF-8.
    Put (part of) its hex digest in the file's name and two different
    contents never share a name.  Raises ``OSError`` when a source cannot be
    read."""
    key = hashlib.sha256()
    for item in inputs:
        if isinstance(item, Source):
            key.update(file_digest(item.path))
        elif isinstance(item, str):
            key.update(item.encode("utf-8"))
        else:
            key.update(bytes(item))
    return key


def key_path(path):
    """The hidden file next to ``path`` that :func:`make_keyed` records its
    inputs in."""
    directory, name = os.path.split(path)
    return os.path.join(directory, f".{name}.key")


def _read_record(path):
    import json
    try:
        with open(key_path(path), encoding="utf-8") as f:
            record = json.load(f)
    except (OSError, ValueError):
        return None                 # none yet, or from an earlier version
    return record if isinstance(record, dict) else None


def _record_of(sources, values, known=None):
    """``{"sources": [[*stat_key, digest], ...], "key": hex}`` of the
    inputs now.  A source whose size and time are those in ``known`` keeps
    its recorded digest, so an unchanged large mesh is not read again."""
    seen = (known or {}).get("sources") or []
    stats = []
    key = hashlib.sha256()
    for i, src in enumerate(sources):
        stat = _stat_key(src)
        old = seen[i] if i < len(seen) else None
        if isinstance(old, list) and len(old) == len(stat) + 1 \
                and tuple(old[:-1]) == stat:
            digest = old[-1]
        else:
            digest = file_digest(src).hex()
        stats.append([*stat, digest])
        key.update(digest.encode("ascii"))
    key.update(repr(list(values)).encode("utf-8"))
    return {"sources": stats, "key": key.hexdigest()}


def keyed_fresh(path, sources=(), values=()):
    """Whether :func:`make_keyed` would use ``path`` as it is for these
    inputs.  Raises ``OSError`` when a source cannot be read."""
    if not os.path.exists(path):
        return False
    known = _read_record(path)
    return known is not None and known.get("key") == _record_of(
        list(sources), list(values), known)["key"]


def make_keyed(path, write, sources=(), values=()):
    """:func:`make_once` for a file whose name cannot hold its inputs (a name
    the page or a user already knows): ``path`` is fresh only when it exists
    and its recorded inputs (:func:`key_path`) are the ``sources`` (files,
    by content) and ``values`` (plain data: options, version) given now.

    A file of an earlier version, without a record, is made again; the
    record is replaced with the file, so nothing piles up.  Raises
    ``OSError`` when a source cannot be read, and what ``write`` raises."""
    sources = list(sources)
    values = list(values)

    def fresh(p):
        return keyed_fresh(p, sources, values)

    if fresh(path):
        return path
    with _lock_for(path):
        if fresh(path):
            return path
        import json
        record = _record_of(sources, values)
        # the old record no longer tells what the file holds: a write that
        # fails below leaves a file without one, which is not fresh
        _remove(key_path(path))
        _write_and_replace(path, write, None, None, None, lambda: False)
        replace_file(key_path(path),
                     lambda t: write_text(t, json.dumps(record)))
    return path
