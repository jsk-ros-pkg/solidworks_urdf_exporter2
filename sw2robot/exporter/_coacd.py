"""The one way sw2robot reaches the native CoACD library.

CoACD's native code creates its spdlog logger the first time it is used in a
process.  When two threads are that first user at the same moment, the second
creation throws in C++ (``logger with name 'CoACD' already exists``) and aborts
the whole process -- no ``except`` can catch it.  sw2robot runs decompositions
from thread pools (the export warm-up and the editor's collision preview), so
the library is prepared here once, by one thread, under a lock, before any
decomposition runs.

``coacd`` stays optional: nothing here imports it until a decomposition is
asked for, and without it scikit-robot's clear error is raised unchanged.
"""

import importlib
import importlib.util
import threading

# the module, not the function skrobot.utils re-exports under the same name
_skrobot_cd = importlib.import_module("skrobot.utils.convex_decomposition")

_lock = threading.Lock()
_prepared = False

# scikit-robot sets this level on every call; preparing with the same level
# keeps what the user sees in the log unchanged
_LOG_LEVEL = "error"


def prepare_coacd():
    """Initialise the native CoACD library once per process (thread-safe).

    Returns False, doing nothing, when the optional ``coacd`` package is not
    installed (the caller's decomposition then raises the usual clear error)."""
    global _prepared
    if _prepared:
        return True
    with _lock:
        if _prepared:
            return True
        if importlib.util.find_spec("coacd") is None:
            return False
        import coacd
        # the first call into the native library creates its logger
        coacd.set_log_level(_LOG_LEVEL)
        _prepared = True
        return True


def convex_decomposition(mesh, quality="balanced", **params):
    """scikit-robot's ``convex_decomposition``, after :func:`prepare_coacd`."""
    prepare_coacd()
    return _skrobot_cd.convex_decomposition(mesh, quality, **params)
