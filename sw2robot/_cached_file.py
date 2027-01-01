"""Make a file once, keep it as a cache, and never show a half-written one."""
import contextlib
import hashlib
import itertools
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


def temp_path(path, taken=()):
    """A temporary name for writing ``path``: in the same folder (so
    ``os.replace`` stays atomic), unique per process and thread, starting with
    ``.`` and ending in ``.tmp`` so nothing that looks for the real files picks
    it up.

    The name is a short hash of the target's name, the process and the thread,
    13 characters whatever the target's length: a mesh name shortened so its
    path is exactly Windows' MAX_PATH (see ``mesh.mesh_out_path``, at least 14
    characters) gets a temporary path no longer than itself.

    ``taken`` holds the temporary paths this thread has in use already.  Eight
    digits are enough for one file at a time, but among the thousands of
    meshes of one package two targets do get the same ones; the result is
    never in ``taken``."""
    directory, name = os.path.split(path)
    key = f"{name}\0{os.getpid()}\0{threading.get_ident()}"
    for again in itertools.count():
        digest = hashlib.md5((key + "\0" * again).encode(
            "utf-8", "surrogatepass")).hexdigest()
        tmp = os.path.join(directory, f".{digest[:8]}.tmp")
        if tmp not in taken:
            return tmp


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


def replace_files(items, attempts=None, wait=None):
    """Replace several files together: every new file is written first, and
    only when all of them are complete are they put in place, one
    ``os.replace`` each.

    A write that fails (a full disk, a mesh that cannot be converted) leaves
    every target as it was and removes every temporary file, so a package
    that was there before a failed build is still that package.  Each file
    is replaced on its own, not the folder: a folder other programs link to
    (a colcon ``--symlink-install`` workspace links file by file) stays, and
    files a user added next to the written ones are kept.  The temporary
    files sit next to their targets (see :func:`temp_path`), so the space
    taken while writing is at most that of the new files.

    Parameters
    ----------
    items : iterable of (str, callable)
        ``(path, write)``: ``write(tmp)`` writes the whole new content of
        ``path`` to the file ``tmp`` (it may also set ``tmp``'s mode).  Each
        path appears once; missing folders are made.
    attempts, wait
        See :func:`replace_file`.

    Raises
    ------
    ValueError
        When a path is given twice.
    Exception
        Whatever a ``write`` raised (no target changed); or the
        ``PermissionError`` of a replace Windows still refused, when the
        files before it in ``items`` are already replaced.
    """
    items = list(items)
    keys = [os.path.normcase(os.path.abspath(path)) for path, _ in items]
    if len(set(keys)) != len(keys):
        raise ValueError("replace_files: a file is given twice")
    tmps = {}                   # an ordered set of the files being written
    with contextlib.ExitStack() as held:
        # one order for every caller, so two callers never wait on each other
        for path in sorted(keys):
            held.enter_context(_lock_for(path))
        try:
            for path, write in items:
                directory = os.path.dirname(path)
                if directory:
                    os.makedirs(directory, exist_ok=True)
                tmp = temp_path(path, tmps)
                tmps[tmp] = None
                write(tmp)
            for (path, _), tmp in zip(items, tmps):
                _retry_refused(lambda t=tmp, p=path: os.replace(t, p),
                               attempts, wait)
        finally:
            for tmp in tmps:
                _remove(tmp)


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

def file_digest(path):
    """The SHA-256 of the bytes of ``path`` (``bytes``).

    Read every time: a size and a time do not tell that a file holds the
    same bytes.  Windows shows nothing at all when a file is rewritten with
    the same size and its old time is set back, as putting the mesh of
    another saved configuration in place does.  Reading is cheap next to
    making what is kept (about 0.1 s for 100 MB).  Raises ``OSError`` when
    the file cannot be read."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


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
    try:
        with open(key_path(path), encoding="utf-8") as f:
            return f.read().strip()
    except (OSError, ValueError):
        return None                 # none yet, or it cannot be read


def _record_of(sources, values):
    """The hex key of the inputs now: ``sources`` by content, ``values`` as
    they print."""
    return input_key(*(Source(src) for src in sources),
                     repr(list(values))).hexdigest()


def keyed_fresh(path, sources=(), values=()):
    """Whether :func:`make_keyed` would use ``path`` as it is for these
    inputs.  Raises ``OSError`` when a source cannot be read."""
    if not os.path.exists(path):
        return False
    return _read_record(path) == _record_of(sources, values)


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
        record = _record_of(sources, values)
        # the old record no longer tells what the file holds: a write that
        # fails below leaves a file without one, which is not fresh
        _remove(key_path(path))
        _write_and_replace(path, write, None, None, None, lambda: False)
        replace_file(key_path(path),
                     lambda t: write_text(t, record + "\n"))
    return path


# -------------------------------------------- a kept file is a complete file
# THE rule for reading a kept file back: it is used only when it is the whole
# file its maker wrote.  The maker records the size and SHA-256 next to it
# (:func:`whole_path`); a file emptied, cut in the middle or changed since
# does not match and is made again.  Checking costs one read of bytes the
# caller reads anyway.

def whole_path(path):
    """The hidden file next to ``path`` that :func:`make_whole` records its
    size and digest in."""
    directory, name = os.path.split(path)
    # not hidden: it is kept for as long as the file, not a leftover
    return os.path.join(directory, f"{name}.sum")


def _whole_record(data):
    return f"{len(data)} {hashlib.sha256(data).hexdigest()}"


def read_whole(path):
    """The bytes of ``path`` when they are the complete file
    :func:`make_whole` wrote, else ``None`` (missing, no record, or not what
    was recorded: emptied, cut, changed)."""
    try:
        with open(whole_path(path), encoding="utf-8") as f:
            record = f.read().strip()
        with open(path, "rb") as f:
            data = f.read()
    except (OSError, ValueError):
        return None                 # not made yet, or its record is gone
    return data if _whole_record(data) == record else None


def make_whole(path, write):
    """:func:`make_once` for a kept file that is read back with
    :func:`read_whole`: ``path`` is used as it is only when it is the whole
    file written before, and is otherwise made again by ``write``.  Returns
    ``path``; raises what ``write`` raises."""
    def fresh(p):
        return read_whole(p) is not None

    if fresh(path):
        return path
    with _lock_for(path):
        if fresh(path):
            return path
        # the old record no longer tells what the file holds
        _remove(whole_path(path))
        _write_and_replace(path, write, None, None, None, lambda: False)
        with open(path, "rb") as f:
            record = _whole_record(f.read())
        replace_file(whole_path(path),
                     lambda t: write_text(t, record + "\n"))
    return path
