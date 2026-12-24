"""The SolidWorks process that the editor starts and reaps."""
import logging
import os
import sys
import time

from .jobs import (
    _job,
)
from .paths import (
    _DATA_DIR,
)

logger = logging.getLogger(__name__)

# warm SolidWorks session kept across extractions: starting SolidWorks is
# by far the slowest stage (~1-2 min), so pay it once per server lifetime
_sw = {"sess": None}


# We prefer to ATTACH to the user's running SolidWorks (no new process). When we
# can't (no attachable instance) we spawn a private one -- and that one can leak
# if the server is hard-killed (atexit never runs).  Record each PID we spawn so
# the NEXT startup (and a clean shutdown) can reap exactly our own orphans,
# never the user's interactive SolidWorks.
#
# The record is ONE FILE PER EDITOR PROCESS (`_sw_spawned_pids.<editor pid>.txt`):
# every instance shares _DATA_DIR, and a single shared file let a second editor
# taskkill the SolidWorks a first, still-running editor was extracting in -- on
# its startup and again on its exit.  An editor now reaps only its own file, plus
# the files of editors that are no longer running.
_SW_PID_PREFIX = "_sw_spawned_pids."


_SW_PID_SUFFIX = ".txt"


_SW_PID_FILE = os.path.join(
    _DATA_DIR, f"{_SW_PID_PREFIX}{os.getpid()}{_SW_PID_SUFFIX}")


# the shared, ownerless record written up to 0.4.13; reaped at startup as
# those versions always did
_SW_PID_FILE_LEGACY = os.path.join(_DATA_DIR, "_sw_spawned_pids.txt")


def _sldworks_pids():
    """Set of PIDs of every running SLDWORKS.exe (empty on failure/non-Windows)."""
    from sw2robot.exporter.swcom import sldworks_pids
    return sldworks_pids() or set()


def _process_alive(pid):
    """Whether process ``pid`` is running.  Unknown counts as alive: wrongly
    "dead" would kill another editor's SolidWorks, wrongly "alive" only leaves
    an orphan for a later startup.

    Never ``os.kill(pid, 0)`` on Windows -- there it calls TerminateProcess."""
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True        # exists but not ours to signal (EPERM)
        return True
    import ctypes
    from ctypes import wintypes
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    ERROR_ACCESS_DENIED = 5
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL,
                                     wintypes.DWORD)
    kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE,
                                            ctypes.POINTER(wintypes.DWORD))
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        # access denied means the process exists; anything else
        # (ERROR_INVALID_PARAMETER) means there is no such process
        return ctypes.get_last_error() == ERROR_ACCESS_DENIED
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return True
        return code.value == STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def _record_spawned_pid(pid):
    try:
        with open(_SW_PID_FILE, "a", encoding="utf-8") as f:
            f.write(f"{pid}\n")
    except OSError as e:
        logger.warning(f"[sw2robot.web] could not record spawned SW pid: {e!r}")


def _reap_pid_file(path):
    """Kill every SLDWORKS.exe recorded in ``path`` that is still a live
    SLDWORKS.exe (PID-reuse safe), then delete the record."""
    try:
        with open(path, encoding="utf-8") as f:
            recorded = {int(x) for x in f.read().split() if x.strip().isdigit()}
    except OSError:
        return
    import subprocess
    for pid in recorded & _sldworks_pids():
        try:
            subprocess.run(["taskkill", "/PID", str(pid), "/F", "/T"],
                           capture_output=True, timeout=10)
            print(f"[sw2robot.web] reaped leftover spawned SolidWorks (pid {pid})")
        except (OSError, subprocess.SubprocessError):
            pass    # no taskkill, or it hung: the next start reaps it again
    try:
        os.remove(path)
    except OSError:
        pass


def _reap_spawned_sw():
    """Kill the SLDWORKS.exe THIS editor spawned (its own record only).  Never
    touches the user's interactive SolidWorks or another editor's instance."""
    _reap_pid_file(_SW_PID_FILE)


def _orphaned_pid_files():
    """Records whose editor is no longer running: other editors' files whose
    owner PID is dead, the legacy shared file, and our own file (at startup it
    can only be left by a dead editor that had the same PID)."""
    try:
        names = os.listdir(_DATA_DIR)
    except OSError:
        return []
    out = []
    for name in sorted(names):
        path = os.path.join(_DATA_DIR, name)
        if path == _SW_PID_FILE_LEGACY or path == _SW_PID_FILE:
            out.append(path)
            continue
        if not (name.startswith(_SW_PID_PREFIX)
                and name.endswith(_SW_PID_SUFFIX)):
            continue
        owner = name[len(_SW_PID_PREFIX):-len(_SW_PID_SUFFIX)]
        if owner.isdigit() and not _process_alive(int(owner)):
            out.append(path)
    return out


def _reap_orphaned_sw():
    """Startup clean-up: reap SolidWorks instances left by editors that were
    hard-killed before their atexit ran.  A live editor's instance is kept."""
    for path in _orphaned_pid_files():
        _reap_pid_file(path)


def _warm_sw(progress):
    sess = _sw["sess"]
    if sess is not None:
        progress("checking the warm SolidWorks session (an idle session "
                 "can take a moment to respond) ...")
        t0 = time.time()
        for attempt in (1, 2, 3):    # transient RPC-busy is not death
            # _responds() makes a REAL call, so it catches a disconnected proxy
            # (CO_E_OBJNOTCONNECTED) -- e.g. a session whose creating thread has
            # ended -- which a bare Visible read can miss.  A dead one is dropped
            # and the caller starts a fresh instance on the current thread.
            alive = sess.app is not None and sess._responds()
            if alive:
                progress(f"warm session is alive ✓ (responded in "
                         f"{time.time() - t0:.1f}s)")
                return sess
            if attempt < 3:
                time.sleep(3)
        progress("previous SolidWorks session died; starting a new one ...")
        try:
            sess.shutdown()          # avoid leaving a zombie behind
        except Exception:
            pass
        _sw["sess"] = None
    return None


def _keepalive_loop():
    """Ping the warm session once a minute while idle, so Windows doesn't
    page it out and the next extraction starts instantly.

    A single failed COM call does NOT mean the session is dead -- a busy
    RPC rejects transiently, and discarding a LIVE session both forces a
    full relaunch on the next extraction (~20 s) and leaves the old
    process behind as a zombie.  Declare death only after 3 consecutive
    failures, and then try to shut the process down for real."""
    fails = 0
    while True:
        time.sleep(60)
        sess = _sw.get("sess")
        if sess is None or _job["running"]:
            fails = 0
            continue
        from sw2robot.exporter.swcom import SolidWorksBusy, solidworks_job_lock
        alive = False
        try:
            # another process may be driving this very SolidWorks (Dispatch
            # shares it); stay out of its way and ping on a later tick
            with solidworks_job_lock(timeout=0):
                alive = sess.app is not None and sess._responds()
        except SolidWorksBusy:
            fails = 0
            continue
        except Exception:
            alive = False
        if alive:
            fails = 0
            continue
        fails += 1
        if fails < 3:
            print(f"[sw2robot.web] warm session ping failed "
                  f"({fails}/3) -- retrying before declaring it dead")
            continue
        print("[sw2robot.web] warm SolidWorks session died while idle; "
              "next extraction starts a fresh one")
        try:
            sess.shutdown()          # avoid leaving a zombie behind
        except Exception:
            pass
        _sw["sess"] = None
        fails = 0


def _shutdown_sw():
    sess = _sw.get("sess")
    if sess is not None:
        try:
            sess.shutdown()        # attach mode leaves the user's SW alone
        except Exception:
            pass
        _sw["sess"] = None
    _reap_spawned_sw()             # belt-and-suspenders: kill any we spawned


def _acquire_sw(progress):
    """The SolidWorks session to work in: the warm one, else the user's
    running instance, else a private one -- cached in ``_sw['sess']``.

    Split out of :func:`_run_extract` because listing an assembly's
    configurations needs the same session (and warms it for the extract that
    usually follows)."""
    sw = _warm_sw(progress)
    if sw is not None:
        return sw
    from sw2robot.exporter.swcom import SolidWorks
    # Reuse the user's ALREADY-RUNNING SolidWorks if we can attach to it
    # (same login session): no new process to start (instant, no ~1 min
    # cold start) and nothing to leak.  The throwaway copy is opened in
    # that instance and closed afterwards; the user's own documents are
    # never modified.
    try:
        progress("attaching to the running SolidWorks ...")
        sw = SolidWorks(attach=True)
        progress("attached to the running SolidWorks ✓ (reusing it)")
    except Exception:
        progress("no attachable SolidWorks; starting a private instance "
                 "(this can take a minute; later extractions reuse it) ...")
        # Create the COM object in THIS thread.  SolidWorks is STA-bound:
        # an instance built on another thread (e.g. a timeout worker)
        # loses its apartment when that thread ends, so OpenDoc6 then
        # fails with CO_E_OBJNOTCONNECTED ("object not connected").
        before = _sldworks_pids()
        sw = SolidWorks(visible=False)
        for pid in _sldworks_pids() - before:   # the one(s) we just spawned
            _record_spawned_pid(pid)
    _sw["sess"] = sw
    return sw


def _configurations_of(cad_path):
    """(names, source) -- the configurations ``cad_path`` offers, read WITHOUT
    loading the document (ISldWorks::GetConfigurationNames on the closed file).

    Uses the warm session when there is one, else the user's running
    SolidWorks.  It deliberately does NOT start a private instance: a picker
    must not cost the user a minute of cold start, and a COM object created on
    this short-lived request thread could not be cached anyway (see
    :func:`_acquire_sw`).  With no session reachable, returns
    ``([], "unavailable")`` and the caller falls back to the file's
    saved-active configuration.  While another job (this editor's or another
    process's) holds SolidWorks it returns ``([], "busy")`` at once instead of
    holding the request for a multi-minute extract."""
    from sw2robot.exporter.swcom import SolidWorksBusy, solidworks_job_lock

    try:
        with solidworks_job_lock(timeout=0):
            return _configurations_of_locked(cad_path)
    except SolidWorksBusy:
        return [], "busy"


def _configurations_of_locked(cad_path):
    from sw2robot.exporter.export import configuration_names
    from sw2robot.exporter.swcom import SolidWorks

    sess = _sw.get("sess")
    if sess is not None:
        try:
            if sess.app is not None and sess._responds():
                return configuration_names(cad_path, sw=sess), "warm"
        except Exception:
            pass
    try:
        own = SolidWorks(attach=True)
    except Exception:
        return [], "unavailable"
    try:
        return configuration_names(cad_path, sw=own), "attached"
    except Exception as e:
        logger.warning(f"[sw2robot.web] configuration list failed: {e!r}")
        return [], "unavailable"
    finally:
        own.shutdown()           # attach mode leaves the user's SolidWorks alone
