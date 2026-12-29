"""One lock per package: every change of a package runs alone.

An edit of a package reads its settings, changes the text, writes it,
rebuilds, and on a refusal writes the old text back, with the undo history
beside it.  The editor serves each request on its own thread, so two of those
running at once lose one of them, or a refused one puts its old text back over
an accepted one.  Every request that changes a package, or the server's memory
of it (undo history, URDF-mode overlay), holds :func:`package_lock` of that
package from its first read to its answer.

Requests that only read never take it, so they never wait for a build; they
see each file before or after an edit because the package's files are put in
place whole (:func:`sw2robot._cached_file.replace_file`).  The long jobs
(extraction, export, collision preview) do not hold it while they run: an
edit would wait minutes for them, and one made during a preview drops its late
parts.  An export or a preview takes everything it reads but the mesh files
under the lock when it starts (:func:`.export._export_snapshot`,
:func:`.collision._preview_urdf_text`), in the request that starts it and
before its thread exists, then works on that copy: an edit made meanwhile is
kept and is not in the job, and no job writes the package's own files.

The lock is re-entrant: a handler that calls another handler takes it again
without waiting for itself.  Nothing that holds it waits for another thread that
needs it.
"""
import contextlib
import os
import threading

_locks = {}
_guard = threading.Lock()


def _key(pkg_dir):
    return os.path.normcase(os.path.abspath(pkg_dir)) if pkg_dir else ""


#: The request header in which the page names the package it shows (the
#: ``package`` of ``/api/info``, percent-encoded); sent by every page request
#: (web/api-fetch.js) and checked by :func:`shown_package_refusal`.
PACKAGE_HEADER = "X-Sw2robot-Package"


def package_id(pkg_dir, urdf_rel):
    """The identity of the open package: its folder (as :func:`package_lock`
    keys it) and the URDF in it; ``""`` when none is open."""
    if not pkg_dir:
        return ""
    return _key(pkg_dir) + "|" + (urdf_rel or "")


def shown_package_refusal(header_value, pkg_dir, urdf_rel):
    """The message refusing a request whose page shows another package than
    the open one, or None when it may go on.

    ``header_value`` is the request's :data:`PACKAGE_HEADER` (None when not
    sent: a script or an older page, which go on as before)."""
    if header_value is None:
        return None
    import urllib.parse

    shown = urllib.parse.unquote(header_value)
    if shown == package_id(pkg_dir, urdf_rel):
        return None
    now = os.path.splitext(os.path.basename(urdf_rel))[0] if urdf_rel else None
    return ("this page shows another robot than the one the server has open "
            f"now ({now or 'none'}): it was opened in another tab, or the "
            "server was restarted. Nothing was saved; load the robot again.")


def package_lock(pkg_dir):
    """The re-entrant lock of the package ``pkg_dir`` (one per folder; ``None``
    when no package is open has its own)."""
    key = _key(pkg_dir)
    with _guard:
        lock = _locks.get(key)
        if lock is None:
            lock = _locks[key] = threading.RLock()
        return lock


@contextlib.contextmanager
def holding_open_package(get_pkg_dir):
    """Hold the lock of the package ``get_pkg_dir()`` names, the one that is
    open when the lock is got: when another request opened a different
    package while this one waited, wait for that one's lock instead."""
    while True:
        pkg = get_pkg_dir()
        lock = package_lock(pkg)
        lock.acquire()
        if _key(get_pkg_dir()) == _key(pkg):
            break
        lock.release()
    try:
        yield pkg
    finally:
        lock.release()
