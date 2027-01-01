"""The one place that makes a process pool for sw2robot.

A spawned pool worker blocks on a queue whose write end its sister workers
also hold, so when the parent dies without closing the pool -- SIGTERM,
SIGKILL, "End task" on Windows -- no worker ever sees end of file and they all
stay, holding memory and the parent's stdout.  Every pool made here starts
each worker with a watcher thread that waits on the parent's process handle
(``multiprocessing.parent_process().sentinel``) and ends the worker as soon as
it fires.  No signal handlers: the sentinel fires however the parent ended.

``tests/test_process_pool.py`` checks that no other module makes a pool.
"""
from __future__ import annotations

import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor


def _watch_parent(sentinel):
    from multiprocessing.connection import wait
    wait([sentinel])
    # the parent is gone; nobody will read what this worker computes, and
    # interpreter shutdown could block on the very queue that keeps it alive
    os._exit(1)


def _start_parent_watch():
    parent = multiprocessing.parent_process()
    if parent is None:      # not a multiprocessing child: nothing to watch
        return
    threading.Thread(target=_watch_parent, args=(parent.sentinel,),
                     name="sw2robot-parent-watch", daemon=True).start()


def process_pool(max_workers, mp_context=None):
    """A ``ProcessPoolExecutor`` whose workers end soon after the parent does.

    ``mp_context`` is passed through unchanged (None keeps the platform
    default), so a pool behaves and performs as a plain one while the parent
    lives.
    """
    return ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_context,
                               initializer=_start_parent_watch)
