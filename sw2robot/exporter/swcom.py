"""SolidWorks COM connection helpers.

KEY FACTS about this machine (discovered empirically):

* Whether a SolidWorks is in the COM Running Object Table depends on how it
  was STARTED (measured on SolidWorks 2024, 2026-11).  One launched as a plain
  ``SLDWORKS.exe`` registers ``SolidWorks_PID_<pid>`` and the
  ``SldWorks.Application`` class moniker within ~25 s, so
  ``GetActiveObject`` (``attach=True``) reaches it -- and each such process
  can be addressed separately through its PID moniker.  One started by COM
  (``Dispatch``) registers NOTHING, so ``GetActiveObject`` fails with
  ``MK_E_UNAVAILABLE`` while only COM-started instances are running.  The ROT
  is also per login session, so a service-like shell cannot see the user's
  instance either (see ``editor.core.sw_session_status``).
* ``Dispatch("SldWorks.Application")`` spawns a *new* SolidWorks process only
  when none is running; this module then OWNS it and shuts it down
  (``ExitApp``) so it never leaks empty instances.  While ANY SolidWorks runs
  -- started by the user from the Start menu or by another tool over COM --
  Dispatch hands back THAT process (measured on SolidWorks 2024).  Ownership is
  therefore decided by process id: a session that got an already-running
  process works inside it like an attached one and never closes its
  documents, hides it or quits it (see ``SolidWorks.__init__``).
* We open the target file **read-only** and **never save** it, so the user's
  open document is never at risk.
* The COM client must be an **x64** Python to match SolidWorks (the project is
  pinned to a uv-managed x64 interpreter via ``.python-version``).
"""

from __future__ import annotations

import contextlib
import ntpath
import os
import re
import shutil
import sys
import tempfile
import threading

from . import read_failures
from .sw_user_prefs import COM_ERRORS, SearchPrefs, join_folders, split_folders

# pywin32 is Windows-only and only needed for the SolidWorks `extract` phase.
# Guard the imports so the SW-free `build` path (model/urdf_writer/editor.core)
# imports on any OS / a PC without pywin32 -- the COM calls below only run when
# `SolidWorks()`/`as_iface()` are actually used (i.e. during extract).
try:
    import pythoncom
    import win32com.client
    from win32com.client import gencache
    _HAVE_WIN32 = True
except ImportError:  # pragma: no cover - non-Windows / no pywin32
    pythoncom = win32com = gencache = None
    _HAVE_WIN32 = False

# SolidWorks type libraries (stable LIBIDs; generated via makepy).  Loading
# them is what makes Dispatch return *typed* objects so methods with [out]
# parameters (GetRemainingDOFs) and overloads (SaveAs4) marshal correctly --
# plain dynamic dispatch cannot call those.
#
# The typelib VERSION (major.minor) differs per SolidWorks release -- major ==
# release year - 1992 (2024 -> 32, 2025 -> 33, ...) -- so it is DETECTED at
# runtime from the registry (with a year-range fallback) instead of pinned to
# one release.  Development/CI is on SolidWorks 2024; if the installed version's
# typelib cannot be loaded, we raise a clear error pointing at the maintainer.
_TYPELIBS = {
    "sldworks":    "{83A33D31-27C5-11CE-BFD4-00400513BB57}",
    "swconst":     "{4687F359-55D0-4CD3-B6CF-2EB42C11F989}",
    "swpublished": "{C71C31CD-898C-11D4-AEF6-00C04F603FAF}",
}
_TESTED_MAJOR = 32                  # SolidWorks 2024 (year - 1992); the verified one
_ISSUES_URL = "https://github.com/iory/sw2robot/issues"
_sld_module = None


def _win_path_key(path):
    """``path`` normalised for comparing SolidWorks document paths: Windows
    paths are case-insensitive and accept either separator.  ``ntpath`` so the
    comparison is the same when this module is imported off Windows."""
    return ntpath.normcase(ntpath.normpath(path))


def _local_file(folder, name):
    """Path of the file ``name`` in ``folder`` or one of its direct
    sub-folders (case-insensitive), or None."""
    want = name.lower()
    try:
        entries = sorted(os.listdir(folder))
    except OSError:
        return None
    subdirs = []
    for e in entries:
        p = os.path.join(folder, e)
        if e.lower() == want and os.path.isfile(p):
            return p
        if os.path.isdir(p):
            subdirs.append(p)
    for d in subdirs:
        try:
            for e in sorted(os.listdir(d)):
                p = os.path.join(d, e)
                if e.lower() == want and os.path.isfile(p):
                    return p
        except OSError:
            continue
    return None


def is_packed_folder(folder, references, exists=os.path.exists):
    """True if ``folder`` holds its document's references the way a pack
    does (``sw2robot.exporter.pack``): flat, beside the document.

    Parameters
    ----------
    folder : str
        The folder of the document.
    references : sequence of str
        The document's STORED reference paths (dependency records).
    exists : callable
        ``os.path.exists`` (injectable for tests).

    Returns
    -------
    bool
        At least one reference is stored directly in ``folder`` and every
        reference stored there exists.  A reference stored elsewhere may be
        anything: pack keeps a reference that was missing in the source as
        stored, and leaves Toolbox parts, components kept inside their
        parent and references the copy does not load (a mirrored part's
        source assembly) pointing at the original location.

    Notes
    -----
    A project tree that was moved or copied as a whole stores every path
    at its old location, so none is stored in ``folder`` and the tree is
    not taken for a pack.  A project whose references stored beside the
    document are gone (moved into ``../parts``) is not one either.  A pack
    moved after packing stores the old folder, so this test misses it;
    :func:`has_pack_marker` is the signal that travels with the folder.
    """
    key = _win_path_key(folder)
    beside = [r for r in references
              if _win_path_key(ntpath.dirname(r)) == key]
    return bool(beside) and all(exists(r) for r in beside)


#: The file ``sw2robot.exporter.pack`` writes into every folder it packs,
#: last, after the copy passed its checks.  A dot-file with a .json
#: extension: no CAD tool or pack's own listings (which keep .sldprt and
#: .sldasm) take it for a document.
PACK_MARKER = ".sw2robot-pack.json"


def has_pack_marker(folder, isfile=os.path.isfile):
    """True if ``folder`` holds :data:`PACK_MARKER`: pack made it.

    Parameters
    ----------
    folder : str
        The folder of the document.
    isfile : callable
        ``os.path.isfile`` (injectable for tests).

    Returns
    -------
    bool
        The marker is there.  Its content (the pack report summary) is
        not read: the folder was packed whatever it says, and the marker
        moves with the folder, so a pack moved or copied after packing is
        still recognised.  Packs made before the marker existed have none;
        :func:`is_packed_folder` still recognises those that sit where
        they were packed.
    """
    return bool(isfile(os.path.join(folder, PACK_MARKER)))


def sldworks_pids():
    """PIDs of every running SLDWORKS.exe, or None when they cannot be listed
    (non-Windows, tasklist failure) -- unknown, which is not the same as none."""
    import subprocess
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq SLDWORKS.exe", "/FO", "CSV",
             "/NH"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None             # no tasklist here, or it hung: unknown
    pids = set()
    for line in out.splitlines():
        parts = [p.strip().strip('"') for p in line.split('","')]
        if len(parts) >= 2 and parts[0].lower().startswith("sldworks"):
            try:
                pids.add(int(parts[1]))
            except ValueError:
                pass
    return pids


def process_alive(pid):
    """Whether process ``pid`` is running.  Unknown counts as alive: a
    caller that acts on "dead" (reaps a SolidWorks, closes a copy) must never
    act on a process that may still be there.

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


#: :meth:`SolidWorks.open_copy` puts its copies in ``sw2urdf_<pid>_<random>``
#: directly in the temporary folder; ``<pid>`` is the process that made it.
#: A copy keeps the name of its file (a virtual part is named after the
#: document that holds it, so the copy's title ends up in stored names): the
#: folder is what makes it unique, and what tells it is ours.
COPY_PREFIX = "sw2urdf_"
_COPY_FOLDER = re.compile(r"(?i)^sw2urdf_(?:(\d+)_)?[a-z0-9_]+$")


def _copy_folder(owner_pid):
    """A new folder for :meth:`SolidWorks.open_copy` to put copies in."""
    return tempfile.mkdtemp(prefix=f"{COPY_PREFIX}{owner_pid}_")


def copy_owner(path):
    """Who made the copy at ``path`` (a path SolidWorks reports).

    ``(True, pid)`` for a file in a folder :func:`_copy_folder` made,
    ``(True, None)`` for one in a folder an older sw2robot made (no owner in
    its name), ``(False, None)`` for every other file."""
    folder = ntpath.dirname(str(path or ""))
    match = _COPY_FOLDER.match(ntpath.basename(folder))
    if match is None or (_win_path_key(ntpath.dirname(folder))
                         != _win_path_key(tempfile.gettempdir())):
        return False, None
    return True, int(match.group(1)) if match.group(1) else None


# One SolidWorks job at a time PER SOLIDWORKS PROCESS -- not per PC.
# Without ``$SOLIDWORKS_PID`` (:data:`SW_PID_ENV`), ``Dispatch`` hands every
# client the SAME SLDWORKS.exe (see the module docstring), so two concurrent
# jobs -- two editors, an editor and the CLI, a gallery batch -- would share
# one process: both could decide they spawned it (and quit it under the
# other), and the search folders / CommandInProgress each saves and restores
# would interleave.  Those jobs take this one mutex and queue; "Local\"
# scopes it to the login session, which is exactly the scope Dispatch shares
# a process in.  A job pinned to its own SolidWorks with ``$SOLIDWORKS_PID``
# takes a mutex named after that pid instead (:func:`solidworks_job_lock`),
# so jobs in different SolidWorks processes run in parallel; only starting
# them is serialised (:data:`SW_STARTUP_MUTEX_NAME`).
SW_JOB_MUTEX_NAME = r"Local\sw2robot-solidworks-job"

# Only one SLDWORKS.exe may be STARTING at a time.  Measured on SolidWorks
# 2024: three launched at the same moment left one running -- the other two
# exited before registering in the ROT -- while three launched one after
# another (each waited until it registered) all ran.  See launch_solidworks.
SW_STARTUP_MUTEX_NAME = r"Local\sw2robot-solidworks-startup"

# A process id here pins every SolidWorks session in this process to THAT
# SLDWORKS.exe (reached through its ROT moniker) instead of whatever Dispatch
# hands back.  It is how several agents/runners on one PC each get their own
# SolidWorks: start one per runner with ``sw2robot-solidworks start`` and
# export its pid under this name.  Tool-neutral on purpose, so other
# SolidWorks clients (MCP servers) can honour the same variable.
SW_PID_ENV = "SOLIDWORKS_PID"


class SolidWorksBusy(RuntimeError):
    """Another sw2robot job holds SolidWorks and the wait timed out."""


def dedicated_pid():
    """The SolidWorks process id pinned by ``$SOLIDWORKS_PID``, or None.

    None only when the variable is unset.  Raises :class:`SolidWorksPinError`
    for a value that is not a process id -- including an empty or blank one,
    which is what ``export SOLIDWORKS_PID=$(sw2robot-solidworks start)`` leaves
    when ``start`` fails: silently ignoring it would send the job to whatever
    SolidWorks Dispatch returns -- possibly another runner's.

    This is the one place that reads the variable; everything that decides
    from it (job lock, session, attach, readiness checks) asks here."""
    raw = os.environ.get(SW_PID_ENV)
    if raw is None:
        return None
    pid = raw.strip()
    if not pid:
        raise SolidWorksPinError(
            f"${SW_PID_ENV} is set but empty -- 'sw2robot-solidworks start' "
            f"probably failed; unset {SW_PID_ENV} if no pin is wanted")
    if not pid.isdigit():
        raise SolidWorksPinError(f"${SW_PID_ENV}={raw!r} is not a process id")
    return int(pid)


@contextlib.contextmanager
def _named_mutex(name, what, progress=None, timeout=None, check=None,
                 poll_s=1.0, notify_s=10.0):
    """Hold the Win32 named mutex ``name`` for the ``with`` block.

    Parameters
    ----------
    name : str
        Mutex name (``Local\\...`` = this login session).
    what : str
        What the holder is doing, for the waiting / busy messages.
    progress : callable or None
        Receives a "waiting for ..." message when the mutex is busy, then
        again every ``notify_s`` seconds while still waiting.
    timeout : float or None
        Seconds to wait; None waits for as long as it takes, 0 tries once.
        Raises :class:`SolidWorksBusy` when it expires.
    check : callable or None
        Called every ``poll_s`` seconds while waiting; raise from it to give up
        (the editor's cancel button).
    poll_s, notify_s : float
        Wait-slice and message interval, in seconds.

    Re-entrant on the same thread (a Win32 mutex counts recursive
    acquisitions).  A holder that dies releases it as *abandoned*, which
    counts as acquired here: what it guarded is over.  Without pywin32 there
    is no SolidWorks to guard and the block runs unlocked.
    """
    if not _HAVE_WIN32:
        yield
        return
    import time

    import win32api
    import win32event
    acquired = (win32event.WAIT_OBJECT_0, win32event.WAIT_ABANDONED)
    handle = win32event.CreateMutex(None, False, name)
    try:
        rc = win32event.WaitForSingleObject(handle, 0)
        t0 = time.monotonic()
        next_note = t0
        while rc not in acquired:
            now = time.monotonic()
            if timeout is not None and now - t0 >= timeout:
                raise SolidWorksBusy(
                    f"{what} is in progress; try again when it has finished")
            if progress is not None and now >= next_note:
                progress(f"waiting: {what} ({int(now - t0)}s) ...")
                next_note = now + notify_s
            if check is not None:
                check()
            rc = win32event.WaitForSingleObject(handle, int(poll_s * 1000))
        try:
            yield
        finally:
            win32event.ReleaseMutex(handle)
    finally:
        win32api.CloseHandle(handle)


def solidworks_job_lock(progress=None, timeout=None, check=None,
                        poll_s=1.0, notify_s=10.0):
    """Hold the SolidWorks job lock for the ``with`` block (one job at a time).

    Scoped to the SolidWorks the job will run in: with ``$SOLIDWORKS_PID``
    set the lock is per that process, so runners with their own SolidWorks do
    not queue behind each other; otherwise it is the one session-wide lock
    that every Dispatch-shared job contends for.  Parameters as
    :func:`_named_mutex`; re-entrant, so ``extract()`` can take it inside a
    caller that already holds it.
    """
    pid = dedicated_pid()
    name = SW_JOB_MUTEX_NAME if pid is None else f"{SW_JOB_MUTEX_NAME}-{pid}"
    what = ("another sw2robot job is using SolidWorks" if pid is None else
            f"another sw2robot job is using SolidWorks pid {pid}")
    return _named_mutex(name, what, progress=progress, timeout=timeout,
                        check=check, poll_s=poll_s, notify_s=notify_s)


def solidworks_startup_lock(progress=None, timeout=None, check=None,
                            poll_s=1.0, notify_s=10.0):
    """Hold the lock that lets only one SLDWORKS.exe start at a time."""
    return _named_mutex(
        SW_STARTUP_MUTEX_NAME, "another SolidWorks is still starting",
        progress=progress, timeout=timeout, check=check, poll_s=poll_s,
        notify_s=notify_s)


def solidworks_exe():
    """Path of the SLDWORKS.exe registered as the SldWorks.Application COM
    server -- the same one Dispatch would start, so every launch path agrees
    on the version (several releases can be installed side by side)."""
    import winreg
    clsid = winreg.QueryValue(winreg.HKEY_CLASSES_ROOT,
                              r"SldWorks.Application\CLSID")
    raw = winreg.QueryValue(winreg.HKEY_CLASSES_ROOT,
                            rf"CLSID\{clsid}\LocalServer32")
    raw = raw.strip()
    if raw.startswith('"'):
        return raw[1:raw.index('"', 1)]
    return raw.split(" /")[0]


def rot_solidworks(pid):
    """The SolidWorks application object of process ``pid`` from the Running
    Object Table (moniker ``SolidWorks_PID_<pid>``), or None if it is not
    registered (not started yet, gone, or started by COM -- see the module
    docstring)."""
    ctx = pythoncom.CreateBindCtx(0)
    rot = pythoncom.GetRunningObjectTable()
    suffix = f"SolidWorks_PID_{pid}"
    for moniker in rot.EnumRunning():
        try:
            name = moniker.GetDisplayName(ctx, None)
        except Exception:
            continue
        if name.endswith(suffix):
            unk = rot.GetObject(moniker)
            return win32com.client.Dispatch(
                unk.QueryInterface(pythoncom.IID_IDispatch))
    return None


def _owns_new_process(pid, before):
    """Whether Dispatch started a NEW SolidWorks: its ``pid`` was not running
    ``before``.  Unknowns decide for "shared", since wrongly owning means
    closing someone's documents unsaved and quitting their SolidWorks."""
    if before is None:
        return False
    if pid is None:
        return not before          # nothing was running, so it must be ours
    return pid not in before


def _com_pid(app):
    """Process id of the SolidWorks behind ``app`` (ISldWorks.GetProcessID),
    or None."""
    try:
        return int(safe_call(app, "GetProcessID"))
    except (TypeError, ValueError):
        return None


def _registered_typelib_versions(libid):
    """(major, minor) versions registered for ``libid``, newest first.

    The TypeLib registry stores version components in HEX (the COM convention),
    which is exactly what ``EnsureModule`` wants as integers, so e.g. the key
    ``20.0`` parses to ``(32, 0)`` = SolidWorks 2024."""
    out = []
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT,
                            rf"TypeLib\{libid}") as k:
            i = 0
            while True:
                try:
                    sub = winreg.EnumKey(k, i)
                except OSError:
                    break
                i += 1
                try:
                    maj, _, minr = sub.partition(".")
                    out.append((int(maj, 16), int(minr or "0", 16)))
                except ValueError:
                    pass
    except (ImportError, OSError):
        pass                    # no registry, or the type library is not registered
    out.sort(reverse=True)
    return out


def _prepare_gencache():
    """Make win32com able to GENERATE makepy wrappers at runtime.

    In a PyInstaller-frozen exe the default gen_py output dir is the read-only
    bundle (_MEIPASS) and ``gencache.is_readonly`` defaults True, so
    ``EnsureDispatch`` silently falls back to a LATE-bound object that cannot
    reach typelib-only methods such as ``OpenDoc6`` (the "AttributeError:
    SldWorks.Application.OpenDoc6" seen only in the frozen build).  Redirect
    gen_py to a writable temp dir and allow generation.  Idempotent; safe on a
    normal (non-frozen) run where it is essentially a no-op."""
    if gencache is None:
        return
    try:
        import win32com
        if getattr(sys, "frozen", False):
            gen = os.path.join(tempfile.gettempdir(), "sw2robot_gen_py")
            os.makedirs(gen, exist_ok=True)
            win32com.__gen_path__ = gen
            win32com.__build_path__ = gen
            try:        # repoint the package too, whatever the import order was
                import win32com.gen_py as _gp
                _gp.__path__ = [gen]
            except ImportError:
                pass            # no gen_py package yet: gencache makes it there
        gencache.is_readonly = False
        gencache.GetGeneratePath()      # creates the package + __init__ if absent
    except Exception as e:
        print(f"  [swcom] gencache prep warning: {e!r}")


def ensure_typelibs():
    """Load the makepy-generated SolidWorks typelibs; return the sldworks module.

    The sldworks module is what we use to wrap any object that still comes back
    as a dynamic ``CDispatch`` (many SW methods are typed ``LPDISPATCH`` so
    win32com cannot auto-wrap their return value)."""
    global _sld_module
    if _sld_module is not None:
        return _sld_module
    _prepare_gencache()
    mod = _load_modules()
    if mod is None:
        # First run on this machine: generate the wrappers from the .tlb files.
        _makepy_solidworks()
        mod = _load_modules()
    if mod is not None:
        wrap_without_asking(mod, win32com.client)
    _sld_module = mod
    return mod


def wrap_without_asking(mod, client):
    """Make the objects SolidWorks returns be wrapped without calls back to it.

    pywin32 asks SolidWorks up to three questions about every object a call
    returns, and each is a round trip to another process.  On an assembly of
    235 components they took 37 % of the extraction:

    - ``GetTypeInfo``, twice, for an object whose interface the type library
      does not say.  SolidWorks has no answer (none for 26,000 objects);
    - ``QueryInterface`` for the interface the object is wrapped as.  pywin32
      keeps the object it has when the answer is no, and the interfaces of one
      SolidWorks object (``IModelDoc2`` / ``IPartDoc`` / ``IAssemblyDoc``,
      ``IFeature`` / ``IEntity``, ``IFace2`` / ``IEntity``) share one set of
      dispatch ids, so its one ``IDispatch`` answers for all of them.

    Whether an object HAS an interface is asked by :func:`query_iface`, whose
    question is its own.  Only the classes of ``mod`` are changed: objects of
    other programs are wrapped as before.

    Parameters
    ----------
    mod : module
        The module makepy generated for ``sldworks.tlb``.
    client : module
        ``win32com.client``.
    """
    raw_type = client._PyIDispatchType

    class Untyped(client.CDispatch):
        """An object whose interface the type library does not say."""

        def _wrap_dispatch_(self, ob, userName=None, returnCLSID=None):
            return wrap(ob, userName, returnCLSID)

    def wrap(obj, userName=None, resultCLSID=None, *args, **kwargs):
        if not isinstance(obj, raw_type):
            return client.Dispatch(obj, userName, resultCLSID, *args, **kwargs)
        cls = (None if resultCLSID is None
               else client.gencache.GetClassForCLSID(resultCLSID))
        if cls is not None:
            return cls(obj)
        return client.dynamic.DumbDispatch(obj, userName, Untyped)

    def good_object(self, obj, obUserName=None, resultCLSID=None):
        if isinstance(obj, tuple):
            return tuple(good_object(self, o, obUserName, resultCLSID)
                         for o in obj)
        return (wrap(obj, obUserName, resultCLSID)
                if isinstance(obj, raw_type) else obj)

    asking_init = client.DispatchBaseClass.__init__

    def init(self, oobj=None):
        if isinstance(oobj, raw_type):
            self.__dict__["_oleobj_"] = oobj
        else:
            asking_init(self, oobj)

    # the generated methods wrap what they return with the module's Dispatch,
    # the generated properties with _get_good_object_
    mod.Dispatch = wrap
    for cls in list(vars(mod).values()):
        if (isinstance(cls, type) and cls is not client.DispatchBaseClass
                and issubclass(cls, client.DispatchBaseClass)):
            cls.__init__ = init
            cls._get_good_object_ = good_object


def _version_candidates(libid):
    """Versions to try for ``libid``, in order:

    1. the VERIFIED major (SolidWorks 2024) if it is registered -- so the
       tested dev/CI machine keeps using the proven typelib;
    2. the remaining registered versions, newest first (other environments);
    3. a year-range fallback (major == year - 1992) if the registry read came
       up empty or in an unexpected encoding."""
    registered = _registered_typelib_versions(libid)
    ordered = [v for v in registered if v[0] == _TESTED_MAJOR]   # (1)
    for v in registered:                                         # (2)
        if v not in ordered:
            ordered.append(v)
    for y in range(2030, 2019, -1):                              # (3) 2030..2020
        v = (y - 1992, 0)
        if v not in ordered:
            ordered.append(v)
    return ordered


def _load_modules():
    """Load the makepy wrappers for whatever SolidWorks version is installed,
    auto-detecting each typelib's version.  Returns the sldworks module, or
    None if it could not be loaded for any candidate version."""
    if gencache is None:
        return None
    mod = None
    for name, libid in _TYPELIBS.items():
        for major, minor in _version_candidates(libid):
            try:
                m = gencache.EnsureModule(libid, 0, major, minor)
            except Exception:
                continue                      # not this version -- try the next
            if m is not None:
                if name == "sldworks":
                    mod = m
                break                         # this typelib loaded; next typelib
    return mod


def _makepy_solidworks():
    """Locate sldworks.tlb (+swconst/swpublished) and run makepy on them."""
    import glob

    from win32com.client import makepy
    roots = [r"C:\Program Files\SOLIDWORKS Corp",
             r"C:\Program Files (x86)\SOLIDWORKS Corp"]
    for tlbname in ("sldworks.tlb", "swconst.tlb", "swpublished.tlb"):
        hit = None
        for root in roots:
            matches = glob.glob(os.path.join(root, "**", tlbname),
                                recursive=True)
            if matches:
                hit = matches[0]
                break
        if hit:
            try:
                makepy.GenerateFromTypeLibSpec(hit)
                print(f"  generated typelib wrapper for {tlbname}")
            except Exception as e:
                print(f"  makepy failed for {tlbname}: {e!r}")


def iface_class(iface_name):
    """The early-bound class the installed SolidWorks type library gives the
    interface ``iface_name`` (its readable properties in
    ``_prop_map_get_``), or None when there is no type library or it has no
    such interface."""
    mod = ensure_typelibs()
    return getattr(mod, iface_name, None) if mod is not None else None


#: ``IID_IDispatch``, the second argument of :func:`query_iface`'s
#: ``QueryInterface`` (its text form where pywin32 is not installed)
IID_IDISPATCH = (pythoncom.IID_IDispatch if pythoncom is not None
                 else "{00020400-0000-0000-C000-000000000046}")

#: the HRESULT ``QueryInterface`` answers for an interface the object has not
E_NOINTERFACE = -2147467262     # 0x80004002


def query_iface(obj, iface_name):
    """``obj`` as the early-bound ``iface_name`` when it is such an object
    (it supports that interface), else None: the one question "is this
    object an X".  :func:`as_iface` does not ask; it wraps whatever it is
    given.

    pywin32's one-argument ``QueryInterface(iid)`` raises TypeError when
    the object DOES support the interface but pythoncom has no wrapper
    registered for that IID (true for every SolidWorks interface), so the
    question is asked for the interface's IDispatch:
    ``QueryInterface(iid, IID_IDispatch)`` answers it, and raises
    E_NOINTERFACE when the object has not the interface.

    None too when there is no type library, or it has no such interface.

    Raises
    ------
    pywintypes.com_error
        Any other failure of the call (a dead SolidWorks among them).
    """
    if obj is None:
        return None
    cls = iface_class(iface_name)
    if cls is None:
        return None
    if isinstance(obj, cls):
        return obj
    raw = getattr(obj, "_oleobj_", None)
    if raw is None:
        return None
    try:
        raw = raw.QueryInterface(cls.CLSID, IID_IDISPATCH)
    except COM_ERRORS as e:
        if com_hresult(e) == E_NOINTERFACE:
            return None
        raise
    return cls(raw)


def as_iface(obj, iface_name):
    """Wrap a (possibly dynamic) COM object as a typed SolidWorks interface.

    Returns the typed wrapper so methods with [out] params work, or ``obj``
    unchanged if wrapping is not possible.  ``IComponent2``, ``IModelDoc2``,
    ``IAssemblyDoc``, ``IModelDocExtension``, ``IMate2``, ``IMateEntity2``,
    ``IFeature``, ``IMathTransform`` are the ones we need."""
    if obj is None:
        return None
    cls = iface_class(iface_name)
    if cls is None:
        return obj
    # The generated DispatchBaseClass wants a raw pythoncom PyIDispatch, NOT a
    # win32com CDispatch wrapper.  SolidWorks dual interfaces expose every
    # method's dispid through the one IDispatch, so no QueryInterface is needed
    # (nor made: see wrap_without_asking).
    if isinstance(obj, cls):
        # already wrapped as this interface where it was obtained
        return obj
    raw = getattr(obj, "_oleobj_", obj)
    try:
        return cls(raw)
    except Exception:
        return obj

#: The temporary folder ``...\\Temp\\swx<pid>`` in which SolidWorks puts
#: a component kept INSIDE its parent assembly (an imported STEP under
#: ``IC~~``, a virtual component under ``VC~~``).  It is named after the
#: SolidWorks process, so it changes at every start of SolidWorks.
_SESSION_FOLDER = re.compile(r"(?i)^.*\\swx\d+(?=\\[iv]c~~\\)")

#: A component kept inside its parent, as ``GetPathName`` gives it
#: (``...\\swx<pid>\\IC~~\\...``, also what older graph.json files hold) or
#: as :func:`component_identity` gives it (``<parent>.SLDASM\\IC~~\\...``).
EMBEDDED = re.compile(r"(?i)\\(?:swx\d+|[^\\]+\.sldasm)\\[iv]c~~\\")

#: ``component_identity(...).lower() -> GetPathName`` in this SolidWorks
#: session, so a document can still be opened by its identity.
_SESSION_PATHS = {}


def component_identity(path, owner):
    """What names the component file ``path`` in graph.json and the caches.

    ``path`` is the component's ``GetPathName``; ``owner`` the identity of
    the assembly that holds it.  A component kept inside its parent lives in
    ``...\\Temp\\swx<pid>``, which changes with every SolidWorks process: its
    identity puts the owner in place of that folder
    (``C:\\robot\\top.SLDASM\\VC~~\\plate^top.SLDPRT``), so it is the same
    from run to run, and two of one name in different parents stay two.
    Every other path is its own identity."""
    match = _SESSION_FOLDER.match(path or "")
    if match is None or not owner:
        return path
    identity = str(owner) + path[match.end():]
    _SESSION_PATHS[identity.lower()] = path
    return identity


def session_path(path):
    """Which file on disk holds the component ``path`` now.

    ``path`` names a component as graph.json and the caches do (a
    :func:`component_identity`): every place that looks at the file, opens it
    or hands it to SolidWorks asks here.  For a component kept inside its
    parent that is where this SolidWorks session wrote it out; it is not
    known before the session met the component, and then ``path`` itself
    comes back (no such file).  Any other path is itself."""
    return _SESSION_PATHS.get(str(path).lower(), path) if path else path


def is_embedded(path):
    """True for a component kept inside its parent assembly (:data:`EMBEDDED`),
    named by its identity or by the session's temporary file."""
    return bool(EMBEDDED.search(path or ""))


#: The nearest parent of an embedded component's identity that is a real
#: file: the part in front of the first ``<assembly>.SLDASM\\IC~~\\`` or
#: ``...\\VC~~\\`` (what follows can only be more embedded components).
_SAVED_IN = re.compile(r"(?i)^(.*?\.sldasm)(?=\\[iv]c~~\\)")


def saved_in(path):
    """The file on disk whose change says the component ``path`` changed.

    A component kept inside its parent is saved in that parent: its
    session's temporary file is written anew at every start of SolidWorks,
    so its age says nothing.  For its identity that is the nearest parent
    that is a real file; for a temporary path of the session (no parent
    known -- an older graph.json, or a component met without its owner) it is
    None: the file that holds it cannot be found.  Any other path is itself.
    """
    if not is_embedded(path):
        return path
    match = _SAVED_IN.match(path)
    return match.group(1) if match else None


#: What :func:`per_document` keeps for the extraction running on this
#: thread: ``{(path, configuration, what): value}``, or no attribute outside
#: :func:`extraction_scope`.
_SCOPE = threading.local()


@contextlib.contextmanager
def extraction_scope():
    """Keep what :func:`per_document` reads until the extraction ends.

    Nested scopes share the outermost one.  :meth:`SolidWorks.close_doc`
    drops a closed document's entries, so no wrapped object outlives its
    document."""
    outer = getattr(_SCOPE, "cache", None)
    if outer is None:
        _SCOPE.cache = {}
    try:
        yield
    finally:
        if outer is None:
            del _SCOPE.cache


def _document_key(doc):
    """``(path, configuration)`` that names what ``doc`` shows, or None for
    a document without a path (it cannot be told from another)."""
    path = safe_prop(doc, "GetPathName")
    if not path:
        return None
    config = safe_call(as_iface(doc, "IModelDoc2"), "GetActiveConfiguration")
    return (str(path).lower(), safe_prop(config, "Name"))


def _doc_key(doc):
    """What tells the open document ``doc`` from the others in its session:
    its path (:func:`_win_path_key`), or its title when it has none."""
    path = safe_prop(doc, "GetPathName")
    if path:
        return _win_path_key(str(path))
    return "title:" + str(safe_prop(doc, "GetTitle") or "").lower()


def _same_title(doc, path):
    """Whether the open document ``doc`` has the title a document of the file
    ``path`` gets (SolidWorks shows it with or without the extension)."""
    title = str(safe_prop(doc, "GetTitle") or "")
    stem = os.path.splitext(ntpath.basename(str(path)))[0]
    return bool(title) and os.path.splitext(title)[0].lower() == stem.lower()


def per_document(doc, what, read):
    """``read(doc)``, read once per document and shown configuration inside
    :func:`extraction_scope`; read every time outside one."""
    cache = getattr(_SCOPE, "cache", None)
    key = _document_key(doc) if cache is not None else None
    if key is None:
        return read(doc)
    key = (*key, what)
    if key not in cache:
        cache[key] = read(doc)
    return cache[key]


def forget_document(doc):
    """Drop what :func:`per_document` keeps for ``doc`` (it is closing, or
    shows another configuration)."""
    cache = getattr(_SCOPE, "cache", None)
    path = safe_prop(doc, "GetPathName") if cache else None
    if path:
        for key in [k for k in cache if k[0] == str(path).lower()]:
            del cache[key]


def show_configuration(doc, name):
    """``doc.ShowConfiguration2(name)`` on ``doc``, an ``IModelDoc2``: what
    it returns, or what it raises.

    What :func:`per_document` kept for ``doc`` is dropped first, in every
    configuration: showing another configuration rebuilds the document, and
    the COM objects read before (mate features) may then point at what is
    gone -- also once the first configuration is shown again."""
    forget_document(doc)
    return doc.ShowConfiguration2(name)


# swDocumentTypes_e
SW_DOC_PART = 1
SW_DOC_ASSEMBLY = 2
SW_DOC_DRAWING = 3

# swOpenDocOptions_e
SW_OPEN_SILENT = 1

# swSaveAsOptions_e
SW_SAVEAS_SILENT = 1
SW_SAVEAS_COPY = 2  # save a copy without making it the active/dirty document


def is_com(val):
    return hasattr(val, "_oleobj_")


def read_prop(obj, name):
    """Read ``obj.name`` whether it is a property or a no-arg method.

    A bound method is truthy, so a member that is a method in one type
    library and a property in another is called here, not returned.

    Raises
    ------
    AttributeError
        ``obj`` has no member ``name`` (this SolidWorks version lacks it).
    Exception
        Whatever reading or calling the member raised.
    """
    val = getattr(obj, name)
    if is_com(val) or not callable(val):
        return val
    return val()


def safe_prop(obj, name):
    """Read ``obj.name`` whether it is a property or a no-arg method; None on fail."""
    try:
        return read_prop(obj, name)
    except Exception:
        return None


def safe_call(obj, name, *args):
    try:
        attr = getattr(obj, name)
        if callable(attr) and not is_com(attr):
            return attr(*args)
        return attr
    except Exception:
        return None


def byref_long(initial=0):
    """A VT_I4|VT_BYREF VARIANT for SolidWorks [out] long parameters."""
    return win32com.client.VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, initial)


def open_doc6(app, path, dtype, options=SW_OPEN_SILENT):
    """``IModelDoc2.OpenDoc6`` -> ``(doc, error_code, warning_code)``, tolerant of
    the way win32com marshals its two ``[out]`` long params across versions.
    ``path`` may be a :func:`component_identity`.

    The historical approach passes ``VARIANT(VT_BYREF|VT_I4)`` objects; pywin32
    >= ~311 then raises ``TypeError: int() argument ... not 'VARIANT'`` while
    coercing them inside ``InvokeTypes``.  Fall back to passing plain ints -- the
    gen_py wrapper builds the byref itself and returns the updated values
    alongside the document.  (A real COM failure -- e.g. an RPC disconnect when
    SolidWorks dies -- is NOT a TypeError, so it propagates to the caller.)"""
    path = session_path(path)
    try:
        errors, warnings = byref_long(), byref_long()
        doc = app.OpenDoc6(path, dtype, options, "", errors, warnings)
        return doc, errors.value, warnings.value
    except TypeError:
        res = app.OpenDoc6(path, dtype, options, "", 0, 0)
        if isinstance(res, (tuple, list)):
            vals = [*res, 0, 0, 0]
            return vals[0], vals[1], vals[2]
        return res, 0, 0


def doc_type_for(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".sldasm":
        return SW_DOC_ASSEMBLY
    if ext == ".slddrw":
        return SW_DOC_DRAWING
    return SW_DOC_PART


class SolidWorksUnavailable(RuntimeError):
    """SolidWorks could not be reached/started -- not installed, no running
    instance to attach to, or (most often) it launched but cannot check out a
    license because the license server is unreachable.  Raised instead of
    caching a dead instance that would never recover even once the license is
    restored."""


#: Why SolidWorks cannot be driven on this machine at all.
NO_COM = ("this command needs Windows with SolidWorks installed (it drives "
          "SolidWorks over COM through pywin32, which is not available here: "
          f"{sys.platform}); the build/editor steps work on any OS")


def com_init():
    """Set up COM on the calling thread.  The one place that decides whether
    SolidWorks can be driven here at all: every path into SolidWorks calls it
    first.

    Raises
    ------
    SolidWorksUnavailable
        No pywin32 (not Windows), so there is no COM to drive SolidWorks with.
    """
    if pythoncom is None:
        raise SolidWorksUnavailable(NO_COM)
    try:
        pythoncom.CoInitialize()
    except pythoncom.com_error:
        pass    # this thread's apartment is set up already


class SolidWorksPinError(SolidWorksUnavailable, ValueError):
    """``$SOLIDWORKS_PID`` is set but is not a process id (see
    :func:`dedicated_pid`).  A SolidWorksUnavailable, so every command reports
    it as one ``error:`` line before any SolidWorks is touched."""


# HRESULTs a COM call returns once the SolidWorks process behind the proxy is
# gone (crashed, killed, or exited).  None of them is something one part did:
# after any of them EVERY later call fails the same way, so a per-part
# "log it and carry on" turns a dead SolidWorks into an extract that writes an
# empty package and exits 0.
RPC_E_DISCONNECTED = -2147417848          # 0x80010108 object disconnected
RPC_E_SERVERFAULT = -2147417851           # 0x80010105 server threw
RPC_S_SERVER_UNAVAILABLE = -2147023174    # 0x800706BA RPC server unavailable
RPC_S_CALL_FAILED = -2147023170           # 0x800706BE remote procedure call failed
DEAD_COM_HRESULTS = frozenset((RPC_E_DISCONNECTED, RPC_E_SERVERFAULT,
                               RPC_S_SERVER_UNAVAILABLE, RPC_S_CALL_FAILED))


def com_hresult(exc):
    """The HRESULT a ``pywintypes.com_error`` carries, or None.

    pywin32 exposes it as ``exc.hresult`` and as ``exc.args[0]``; either is
    read, so a stand-in exception with the same shape works on any OS."""
    hr = getattr(exc, "hresult", None)
    if hr is None:
        args = getattr(exc, "args", ())
        hr = args[0] if args else None
    return hr if isinstance(hr, int) else None


def is_dead_com_error(exc):
    """Whether ``exc`` means the SolidWorks process is gone, not that one call
    on one document failed (see :data:`DEAD_COM_HRESULTS`)."""
    if isinstance(exc, SolidWorksDied):
        return True
    return com_hresult(exc) in DEAD_COM_HRESULTS


class SolidWorksDied(SolidWorksUnavailable):
    """SolidWorks stopped answering in the middle of a job: its process exited
    or COM reports it disconnected.  Nothing read after that point is real, so
    the job stops instead of writing what it has."""

    def __init__(self, step, part=None, cause=None):
        self.step = step
        self.part = part
        where = f"{step} of {part}" if part else step
        msg = (f"SolidWorks stopped responding during {where}"
               + (f" ({cause!r})" if cause is not None else "")
               + "; the extract was stopped because nothing read after this "
               "point would be real.  Restart SolidWorks and run the extract "
               "again.")
        super().__init__(msg)


def raise_if_dead(exc, step, part=None):
    """Re-raise ``exc`` as :class:`SolidWorksDied` when it means SolidWorks is
    gone; return quietly otherwise, so the caller's ordinary per-part handling
    (log and skip) goes on.

    Parameters
    ----------
    exc : BaseException
        The exception a per-item ``except`` caught.
    step : str
        What was being done, for the message (``"mirror check"``).
    part : str or None
        The part or file it was being done to.
    """
    if isinstance(exc, SolidWorksDied):
        raise exc
    if is_dead_com_error(exc):
        name = os.path.basename(str(part)) if part else None
        raise SolidWorksDied(step, name, exc) from exc


def ensure_alive(sw, step):
    """Raise :class:`SolidWorksDied` if the SolidWorks behind ``sw`` is gone.

    A checkpoint between extract stages.  Most per-part reads go through
    :func:`safe_call` / :func:`safe_prop`, which turn ANY failure into None, so
    a SolidWorks that died inside one of them leaves no exception behind --
    only parts that look empty.  This asks two things directly: whether the
    process ``sw`` was started or pinned to is still listed, and whether the
    application answers ``Visible``.

    Parameters
    ----------
    sw : SolidWorks
        The session the extract runs in.
    step : str
        The stage just finished, for the message.
    """
    pid = getattr(sw, "_dedicated_pid", None) or getattr(sw, "_pid", None)
    if pid is not None:
        running = sldworks_pids()
        if running is not None and pid not in running:
            raise SolidWorksDied(step, cause=RuntimeError(
                f"SLDWORKS.exe pid {pid} is no longer running"))
    try:
        _ = sw.app.Visible      # the COM round trip is the probe
    except Exception as e:
        raise_if_dead(e, step)


class NamesakeOpenError(RuntimeError):
    """The session already holds a file NAMED like one this assembly uses, but
    from another folder.  SolidWorks keeps one document per file name and
    resolves every reference to an in-memory match before looking on disk, so
    extracting here would silently read the other folder's geometry and mass,
    and no option of the session changes that.  ``conflicts`` is
    ``[(path open in the session, the assembly's own file), ...]``."""

    def __init__(self, conflicts):
        self.conflicts = list(conflicts)
        shown = "; ".join(f"{o} is open, the assembly uses {r}"
                          for o, r in self.conflicts[:3])
        more = len(self.conflicts) - 3
        copies = sorted({ntpath.dirname(o) for o, _r in self.conflicts
                         if copy_owner(o)[0]})
        super().__init__(
            "SolidWorks already has a same-named file from another folder "
            f"open ({shown}" + (f"; +{more} more" if more > 0 else "")
            + "). SolidWorks would use that file instead of the assembly's "
            "own. Close the document that holds it, or extract with "
            "SolidWorks closed, then retry."
            + (" The files in " + ", ".join(copies) + " are copies "
               "sw2robot made for an extraction (another run's, or one "
               "that stopped); unless another sw2robot run is still using "
               "them, they may be closed without saving." if copies else ""))


class SolidWorksTypelibError(SolidWorksUnavailable):
    """The SolidWorks API type library could not be loaded for the installed
    version.  The version is auto-detected, but this build is only verified
    against SolidWorks 2024 -- a different release may need support added."""


def _require_typelibs():
    """``ensure_typelibs()`` but raise a CLEAR, actionable error if the typelib
    for the installed SolidWorks version cannot be loaded (instead of letting a
    cryptic [out]-parameter / OpenDoc6 failure surface much later)."""
    mod = ensure_typelibs()
    if mod is None and _HAVE_WIN32:
        detected = _registered_typelib_versions(_TYPELIBS["sldworks"])
        if detected:
            maj = detected[0][0]
            ver = f"typelib major {maj} (~SolidWorks {maj + 1992})"
        else:
            ver = "an unknown version (no SolidWorks typelib found in the registry)"
        raise SolidWorksTypelibError(
            f"Could not load the SolidWorks API type library for {ver}. This "
            f"build is verified with SolidWorks {_TESTED_MAJOR + 1992} (typelib "
            f"major {_TESTED_MAJOR}); your installed version may need support "
            f"added. Please report your SolidWorks version to the repository "
            f"maintainer: {_ISSUES_URL}")
    return mod


def lightweight_count(doc):
    """How many components of the assembly ``doc`` are lightweight, asked
    once (``IAssemblyDoc.GetLightWeightComponentCount``); None when the
    answer is not to be had."""
    n = safe_call(as_iface(doc, "IAssemblyDoc"), "GetLightWeightComponentCount")
    return n if isinstance(n, int) and not isinstance(n, bool) else None


def suppression_state(ct, kind, part):
    """``IComponent2.GetSuppression`` of ``ct`` (swComponentSuppressionState_e:
    0 suppressed, 1 lightweight, 2 fully resolved, 3 resolved, 4 fully
    lightweight), or None after recording why it could not be read.

    :func:`safe_call` answers None both for a call that raised and for one
    that answered nothing, so a caller that skips on "not lightweight" would
    skip a failed read without a word.  Here a failure is recorded as
    ``kind`` (:func:`read_failures.record`, which stops the run when
    SolidWorks is gone) and a real answer is an int.  One COM call, as
    before."""
    try:
        attr = ct.GetSuppression
        state = attr() if callable(attr) and not is_com(attr) else attr
    except Exception as e:      # COM errors of any kind; record sorts dead out
        read_failures.record(kind, part, e)
        return None
    if not isinstance(state, int) or isinstance(state, bool):
        read_failures.record(kind, part, detail=(
            f"SolidWorks gave no suppression state ({state!r})"))
        return None
    return state


def resolve_lightweight_components(doc, deep=True):
    """Force-resolve LIGHTWEIGHT components one by one; return the count.

    ``ResolveAllLightWeightComponents`` needs an ACTIVE document, so in a
    hidden automation session it can be a silent no-op -- lightweight
    components then report ``GetModelDoc2 = None`` and vanish from mass
    properties and meshes (a whole-sub-assembly 3DXML writes them as HOLES).
    ``SetSuppression2`` works per component without activation.  ``deep``
    walks nested children too (GetComponents(False)).

    The assembly is asked first whether it has any lightweight component
    (:func:`lightweight_count`); the components are asked one by one only
    when it has, or when it cannot say."""
    comps = list(safe_call(doc, "GetComponents", not deep) or [])
    if not comps or lightweight_count(doc) == 0:
        return 0
    n = 0
    for c in comps:
        ct = as_iface(c, "IComponent2")
        state = suppression_state(ct, read_failures.RESOLVE,
                                  safe_prop(ct, "Name2"))
        if state != 1:          # not lightweight, or recorded as unreadable
            continue
        try:
            ct.SetSuppression2(2)                      # fully resolved
        except Exception as e:
            # the other components still resolve; this one exports as before,
            # without its geometry
            read_failures.record(read_failures.RESOLVE,
                                 safe_prop(ct, "Name2"), e)
            continue
        n += 1
    return n


def resolve_suppressed_components(doc, deep=True):
    """Force-resolve components SUPPRESSED by the saved-active configuration
    (``GetSuppression == 0``) so their geometry is included in the export.

    A component the active config suppresses is otherwise dropped entirely
    (``extract_components`` skips ``state == 0``), so parts that ARE present on
    disk but merely toggled off by the config -- e.g. an encoder board or a
    Misumi extrusion carried in a variant -- silently vanish from the URDF.
    ``SetSuppression2(2)`` brings them back; parts whose file cannot be found
    fail the call and stay suppressed.  Returns ``(count, [names])``.  Gated by
    the caller (opt-in) since a config MAY suppress parts on purpose."""
    n = 0
    names = []
    try:
        for c in list(safe_call(doc, "GetComponents", not deep) or []):
            ct = as_iface(c, "IComponent2")
            nm = safe_prop(ct, "Name2")
            if suppression_state(ct, read_failures.RESOLVE, nm) == 0:
                # config-suppressed (an unreadable state is recorded)
                try:
                    ct.SetSuppression2(2)                  # fully resolved
                    if safe_call(ct, "GetSuppression") != 0:
                        n += 1
                        names.append(nm)
                except Exception as e:
                    # most often its file cannot be found: it stays out
                    read_failures.record(read_failures.RESOLVE, nm, e)
    except Exception as e:
        read_failures.record(read_failures.RESOLVE,
                             safe_prop(doc, "GetPathName"), e,
                             "its components could not be walked")
    return n, names


def _settle_poses(doc, path):
    """Rebuild a freshly opened assembly so its parts stand where it shows them.

    OpenDoc6 can return parts at a stale pose, mostly inside a flexible
    sub-assembly.  Their mates are solved by the first later call that needs
    it, such as the mesh export, so poses read before that call disagreed with
    the exported assembly (by up to 50 mm).  ``EditRebuild3`` rebuilds only
    what needs it: 0.2-0.7 s on ten assemblies.

    ``SW2URDF_REBUILD=1`` asks for ``ForceRebuild3`` of every level instead.
    It is off by default: it took 662 s on a 6-part module on a shared drive.

    Parameters
    ----------
    doc : object
        The opened assembly document.
    path : str
        Its file, for the messages.
    """
    full = os.environ.get("SW2URDF_REBUILD") == "1"
    name = "ForceRebuild3" if full else "EditRebuild3"
    try:
        md = as_iface(doc, "IModelDoc2")
        done = md.ForceRebuild3(False) if full else md.EditRebuild3()
    except Exception as e:
        raise_if_dead(e, "rebuilding the assembly", path)
        print(f"      WARN: {name} failed ({e!r}); "
              f"component positions may be stale")
        return
    if not done:
        # also the answer when a feature or a mate has an error of its own
        print(f"      WARN: {name} reported errors in "
              f"{os.path.basename(path)}; component positions may be stale")


class SolidWorks:
    """Owns a private SolidWorks instance; opens docs read-only; never saves.

    Use as a context manager so the instance is always shut down::

        with SolidWorks(visible=False) as sw:
            doc = sw.open_readonly(path)
            ...
    """

    def __init__(self, visible=False, attach=False, pid=None):
        """``attach=True``: connect to the USER'S RUNNING SolidWorks via
        GetActiveObject instead of spawning a private instance.  In that mode
        shutdown() leaves the application and its documents untouched.

        ``pid`` -- or ``$SOLIDWORKS_PID`` when ``pid`` is None -- connects to
        THAT SolidWorks process through its ROT moniker and overrides both
        ``attach`` and spawning: a runner that was given its own SolidWorks
        must never land in someone else's.  It is treated like an attached
        session (the process belongs to whoever started it, so shutdown()
        closes only what this session opened and never quits it)."""
        if pid is None:
            pid = dedicated_pid()
        if pid is not None:
            self._connect_pid(pid)
            return
        self._attached = attach
        if attach:
            com_init()
            _require_typelibs()
            try:
                self.app = win32com.client.GetActiveObject(
                    "SldWorks.Application")
            except Exception as e:
                raise SolidWorksUnavailable(
                    "no running SolidWorks to attach to -- start SolidWorks "
                    "(and check its license) first.") from e
            self.visible = True
            self._tempdirs = []
            self._sibling_dirs = {}      # src dir -> temp dir holding its siblings
            self._reused_titles = set()  # titles of the docs borrowed now
            if not self._responds():     # attached app is the USER's: don't quit
                raise SolidWorksUnavailable(
                    "the running SolidWorks is not responding (license "
                    "issue?).")
            return
        # Each Dispatch creates a brand-new process that we own outright.
        # Use the makepy/gencache typelib wrappers so that methods with [out]
        # parameters (GetRemainingDOFs, Extension.SaveAs, ...) and overloads
        # are marshalled correctly -- plain dynamic Dispatch raises
        # DISP_E_PARAMNOTOPTIONAL / DISP_E_TYPEMISMATCH on those.
        # pythoncom normally CoInitializes the importing thread, but some
        # launch contexts (sandboxed shells) reach here uninitialized --
        # calling it again is harmless (returns S_FALSE).
        com_init()
        _require_typelibs()  # load typelibs first so Dispatch returns typed
        before = sldworks_pids()
        try:
            self.app = win32com.client.gencache.EnsureDispatch(
                "SldWorks.Application")
        except Exception:
            # benign here: with the typelib loaded (ensure_typelibs) the dynamic
            # object still resolves OpenDoc6 et al.  Only the frozen build, where
            # makepy can't generate, ends up genuinely late-bound -- handled next.
            self.app = win32com.client.Dispatch("SldWorks.Application")
        # A LATE-bound object that lacks OpenDoc6 cannot reach typelib-only
        # methods (the frozen-exe failure).  Force-generate the wrapper now that
        # gencache is writable and upgrade the live object to early binding.
        if not hasattr(self.app, "OpenDoc6"):
            print("  [swcom] dispatch is late-bound (no OpenDoc6); generating "
                  "the typelib wrapper ...")
            try:
                _prepare_gencache()
                self.app = win32com.client.gencache.EnsureDispatch(self.app)
            except Exception as e:
                print(f"  [swcom] could not upgrade to early binding: {e!r}")
            if not hasattr(self.app, "OpenDoc6"):
                print("  [swcom] WARNING: OpenDoc6 still unavailable -- makepy "
                      "could not generate the typelib wrapper (frozen build "
                      "with no writable gen_py?)")
        pid = _com_pid(self.app)
        self._pid = pid
        self._shared = not _owns_new_process(pid, before)
        if self._shared:
            # someone else's SolidWorks: work in it like an attached session --
            # keep its window as it is, and never close its documents or quit
            print(f"  [swcom] SolidWorks handed back an already-running "
                  f"process (pid {pid if pid is not None else 'unknown'}) "
                  f"instead of a new one; working in it without closing its "
                  f"documents or quitting it")
            visible = bool(safe_prop(self.app, "Visible"))
        else:
            try:
                self.app.Visible = visible
            except Exception:
                pass
        self.visible = visible
        self._tempdirs = []
        self._sibling_dirs = {}          # src dir -> temp dir holding its siblings
        self._reused_titles = set()      # titles of the docs borrowed now
        # A SolidWorks that launched but can't acquire a license comes back as
        # a COM object that fails every real call.  Catch a wholly unresponsive
        # instance here -- with a clear license warning -- and tear it down, so
        # a dead/zombie process is never cached and handed to the next job.
        if not self._responds():
            try:
                self.shutdown()
            except Exception:
                pass
            raise SolidWorksUnavailable(
                "SolidWorks launched but is not responding -- it most likely "
                "cannot check out a license (is the license server "
                "reachable?). Fix the license and retry; nothing was cached.")

    def _connect_pid(self, pid):
        """Attach to SolidWorks process ``pid`` via its ROT moniker (see
        __init__).  No fallback to Dispatch: that could hand back another
        runner's SolidWorks."""
        com_init()
        _require_typelibs()
        app = rot_solidworks(pid)
        if app is None:
            running = pid in (sldworks_pids() or set())
            raise SolidWorksUnavailable(
                f"SolidWorks pid {pid} ({SW_PID_ENV}) is "
                + ("running but not in the Running Object Table -- it was "
                   "probably started by COM; start it with "
                   "'sw2robot-solidworks start' instead" if running else
                   "not running -- start one with 'sw2robot-solidworks "
                   "start' and set " + SW_PID_ENV + " to the pid it prints"))
        try:
            app = win32com.client.gencache.EnsureDispatch(app)
        except Exception:
            pass        # dynamic dispatch still reaches OpenDoc6 with typelibs
        self.app = app
        self._attached = True
        self._shared = False
        self._dedicated_pid = pid
        self.visible = bool(safe_prop(app, "Visible"))
        self._tempdirs = []
        self._sibling_dirs = {}
        self._reused_titles = set()
        if not self._responds():
            self.app = None
            raise SolidWorksUnavailable(
                f"SolidWorks pid {pid} is not responding (license issue?)")
        print(f"  [swcom] using SolidWorks pid {pid} ({SW_PID_ENV})")

    def _responds(self):
        """True if the app answers a trivial, license-free call.  Lenient on
        purpose: a healthy instance always answers ``Visible`` (or, failing
        that, ``RevisionNumber``); only a wholly dead/zombie object fails both,
        so this never false-rejects a working SolidWorks."""
        if self.app is None:
            return False
        if safe_prop(self.app, "Visible") is not None:
            return True
        return safe_call(self.app, "RevisionNumber") not in (None, "")

    # -- document handling ------------------------------------------------
    def open_copy(self, path):
        """Copy ``path`` to a temp dir and open the COPY full (read-write).

        We never open or modify the user's original file.  Crucially we do NOT
        use the read-only open flag: opening an assembly read-only makes
        SolidWorks load it in a degraded graphics-only mode (feature tree of
        size 1, no mates, GetModelDoc2 returns the assembly).  Opening the
        throw-away copy read-write loads it fully (mates, per-part docs, DOFs).
        Nothing is ever saved -- ``shutdown`` discards all changes and deletes
        the temp copy.

        External part references (absolute paths, e.g. on a shared drive) still
        resolve from the copy.  Returns the opened ModelDoc2.
        """
        path = os.path.abspath(session_path(path))
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        if os.path.isdir(path):
            # e.g. a package dir passed where a CAD file belongs -- fail here
            # with the real reason instead of a PermissionError from copy2
            raise IsADirectoryError(
                f"{path} is a directory, not a .SLDASM/.SLDPRT file")
        import time as _time
        t0 = _time.time()
        doc = None
        # A file this session already holds -- the user's open document in an
        # attached session, or a sub-assembly that a copy we opened loaded --
        # is used as it is: it is resolved already, and opening a second copy
        # of the same name fails (swFileWithSameTitleAlreadyOpen, 65536).
        existing = self._find_open_doc(path)
        if existing is not None:
            print("      reusing the document already open in SolidWorks "
                  "(references already resolved)")
            doc = existing
            self._hold(doc, opened=False)
            # not opened by us: no error value (see open_error)
            self._open_errors()[os.path.normcase(path)] = None
        t1 = t0
        if doc is None:
            self._close_leftover_copies()
        if doc is None and doc_type_for(path) == SW_DOC_ASSEMBLY:
            conflicts = self._namesake_conflicts(path)
            if conflicts:
                raise NamesakeOpenError(conflicts)
        if doc is None:
            # A temp copy loses SolidWorks' "same folder as the assembly"
            # reference-resolution rule; assemblies whose STORED part paths are
            # stale then open with almost everything unresolved (home_drone came
            # up as a single component).  Register the original's folder family
            # as document search paths so rule (2) replaces rule (4).
            self._register_search_folders(path)
            # Reuse ONE temp dir per source folder: assemblies that share a folder
            # (the common case -- a module's sub-assemblies all sit beside it)
            # then co-locate their sibling CAD files ONCE instead of re-copying
            # the whole folder (38 files here) on every open_copy.
            src_dir = os.path.dirname(path)
            tmpdir = self._sibling_dirs.get(src_dir)
            first_for_dir = tmpdir is None
            if first_for_dir:
                tmpdir = _copy_folder(os.getpid())
                self._tempdirs.append(tmpdir)
                self._sibling_dirs[src_dir] = tmpdir
            # The copy keeps the file's own name: SolidWorks names a virtual
            # part after the document that holds it (``plate^robot``), and
            # that name is stored (graph.json, links, meshes, joints.yaml).
            # The folder is what is unique (one per source folder, see
            # :data:`COPY_PREFIX`); the file names in it are the source
            # folder's, so a sibling co-located below IS this copy when a
            # sub-assembly of the same folder is opened.
            tmp = os.path.join(tmpdir, os.path.basename(path))
            if not os.path.exists(tmp):
                shutil.copy2(path, tmp)
            self._copied(tmp, path)
            # Co-locate the source folder's sibling CAD files in the SAME temp dir
            # so SolidWorks' "same folder as the assembly" rule resolves them by
            # name -- ONCE per folder (the folder's other sub-assemblies reuse
            # this same temp dir).  The search-folder registration above does NOT
            # always override the absolute paths a downloaded (Pack-and-Go)
            # assembly bakes in -- those then open with every component unresolved
            # even though the parts sit right next to the .SLDASM.  A flat copy
            # fixes that; deep sub-folder layouts fall back to the search folders.
            if first_for_dir and doc_type_for(path) == SW_DOC_ASSEMBLY:
                try:
                    siblings = os.listdir(src_dir)
                except OSError:
                    siblings = []
                n_sib = 0
                for fn in siblings:
                    if fn.startswith("~$") or not fn.lower().endswith(
                            (".sldprt", ".sldasm", ".slddrw")):
                        continue                # lock files / non-CAD
                    s = os.path.join(src_dir, fn)
                    d = os.path.join(tmpdir, fn)
                    if os.path.isfile(s) and not os.path.exists(d):
                        try:
                            shutil.copy2(s, d)
                            self._copied(d, s)
                            n_sib += 1
                        except OSError:
                            pass
                if n_sib:
                    print(f"      co-located {n_sib} sibling CAD file(s) for "
                          f"reference resolution")
            t1 = _time.time()
            # 0x80 = swOpenDocOptions_OverrideDefaultLoadLightweight: force a
            # FULLY RESOLVED load even when the machine's system option says
            # "load components lightweight".  Lightweight components report
            # GetModelDoc2 = None, so every top-level part loses its SolidWorks
            # mass properties AND its mesh (the in-session export has no doc,
            # and a standalone OpenDoc6 of a file the assembly already holds
            # lightweight returns that same hollow stub -> empty 3DXML).
            # ResolveAllLightWeightComponents below is kept as a second chance
            # but on some installs it returns instantly without resolving.
            try:
                doc, ecode, wcode = open_doc6(
                    self.app, tmp, doc_type_for(tmp), SW_OPEN_SILENT | 0x80)
            except Exception as e:
                # a SolidWorks that died while opening is told as such
                raise_if_dead(e, "opening the assembly", path)
                raise
            if doc is None:
                # 65536 = swFileWithSameTitleAlreadyOpen: a document of this
                # name from another folder is open (the copy keeps the
                # file's name; one of this file is reused above)
                if ecode == 65536:
                    holders = [(str(safe_prop(d, "GetPathName")), path)
                               for d in self._session_docs()
                               if _same_title(d, path)]
                    if holders:
                        raise NamesakeOpenError(holders)
                    raise RuntimeError(
                        "SolidWorks refused to open the assembly because a "
                        "document with the same name is already open in your "
                        "running SolidWorks (error 65536). Close that document "
                        "in SolidWorks (or close SolidWorks entirely so sw2robot "
                        "opens it in a clean hidden instance), then retry.")
                raise RuntimeError(
                    f"OpenDoc6 failed for {tmp} "
                    f"(errors={ecode}, warnings={wcode})")
            self._hold(doc, opened=True)
            # kept: a file SolidWorks did not find comes back as a
            # suppressed component, told apart by this (see .dropped)
            self._open_errors()[os.path.normcase(path)] = ecode
        t2 = _time.time()
        t3 = t2
        if doc_type_for(path) == SW_DOC_ASSEMBLY:
            asm = as_iface(doc, "IAssemblyDoc")
            try:
                # WarnUser=True opens a modal confirmation that blocks unattended runs.
                asm.ResolveAllLightWeightComponents(False)
            except Exception as e:
                # often a no-op here anyway: the per-component resolve below
                # does the work and reports what it could not resolve
                raise_if_dead(e, "resolving lightweight components", path)
            # Components SAVED lightweight survive both the 0x80 open flag
            # and the bulk resolve above -- resolve them one by one (see
            # resolve_lightweight_components).
            n_lw = resolve_lightweight_components(doc, deep=True)
            if n_lw:
                print(f"      resolved {n_lw} lightweight component(s) "
                      f"individually")
            # Opt-in: bring back parts the saved-active CONFIGURATION suppresses
            # (they are present on disk but toggled off -- encoder boards, Misumi
            # extrusions in a variant, ...).  Off by default since a config may
            # suppress parts on purpose (e.g. a 'without_hand' variant).
            if os.environ.get("SW2URDF_RESOLVE_SUPPRESSED") == "1":
                n_sp, sp_names = resolve_suppressed_components(doc, deep=True)
                if n_sp:
                    print(f"      resolved {n_sp} config-suppressed component(s): "
                          f"{', '.join(sp_names[:8])}"
                          f"{' ...' if len(sp_names) > 8 else ''}")
            t3 = _time.time()
            if existing is None:
                # not a borrowed document: a rebuild would mark the user's
                # open file as changed, and it is live already
                _settle_poses(doc, path)
        t4 = _time.time()
        print(f"      open timing: copy {t1 - t0:.1f}s | OpenDoc6 "
              f"{t2 - t1:.1f}s | resolve {t3 - t2:.1f}s | rebuild "
              f"{t4 - t3:.1f}s")
        # the reads above answer None once SolidWorks is gone, which would
        # look like an assembly with no components (see ensure_alive)
        ensure_alive(self, "opening the assembly")
        return doc

    def _open_errors(self):
        errors = getattr(self, "_open_error_of", None)
        if errors is None:
            errors = self._open_error_of = {}
        return errors

    def open_error(self, path):
        """The error value ``OpenDoc6`` gave when :meth:`open_copy` opened
        ``path``; None when the document was reused (the user's own, or one
        the session held) or not opened here: there is none then."""
        key = os.path.normcase(os.path.abspath(session_path(path)))
        return self._open_errors().get(key)

    def search_folders(self, path):
        """Where SolidWorks looks for a file that ``path`` references,
        besides its saved path: the folder of ``path``, then the search
        folders :meth:`_register_search_folders` set."""
        here = os.path.dirname(os.path.abspath(session_path(path)))
        return list(dict.fromkeys(
            [here, *getattr(self, "_search_folder_list", ())]))

    def _reference_paths(self, src_path):
        """The stored path of every file this assembly references, read from
        SolidWorks' own dependency records (``GetDocumentDependencies2`` --
        from the file, no open required, search folders not consulted).
        Empty when the records cannot be read."""
        try:
            # (document, Traverseflag=whole tree, SearchSubfolders=off, AddReadOnlyInfo=off)
            deps = self.app.GetDocumentDependencies2(src_path, True, False, False)
        except Exception as e:
            print(f"      WARN: GetDocumentDependencies2 failed ({e!r}); "
                  f"distant part references may not resolve")
            return []
        if not deps:
            return []
        # returns a flat [name, path, name, path, ...] sequence
        return [str(p) for p in list(deps)[1::2]]

    def _reference_dirs(self, src_path, paths=None):
        """Every folder that actually holds a file this assembly references
        (``paths``: :meth:`_reference_paths`, read when not given).

        The parent + parent's-subfolders scan below only reaches parts that sit
        near the .SLDASM.  Assemblies that reference a SHARED library in a distant
        folder (e.g. ``.../common_parts/servo/Dynamixel/XL430`` while the assembly
        is under ``.../beetle/asm/subasm``) then open with every component
        unresolved -- the "no usable components" / widespread "FAILED mesh"
        failures on the hand and aerial trees.  Feeding those real folders into
        the search paths lets SolidWorks resolve them by name."""
        if paths is None:
            paths = self._reference_paths(src_path)
        dirs = []
        seen = set()
        for p in paths:
            try:
                d = os.path.dirname(os.path.abspath(str(p)))
            except (TypeError, ValueError):
                continue        # not a path (an embedded NUL, no text form)
            key = os.path.normcase(d)
            if d and key not in seen and os.path.isdir(d):
                seen.add(key)
                dirs.append(d)
        return dirs

    def _register_search_folders(self, src_path):
        """Add the source assembly's folder, its parent, the parent's sub-folders
        (parts/, commercial/, ...) AND every folder that actually holds a
        referenced part (from the assembly's dependency records) to the reference
        search paths of this SolidWorks session.  A packed folder (one with
        :data:`PACK_MARKER`, or one laid out like a pack:
        :func:`is_packed_folder`) gets its own folder alone.

        The previous user settings are captured ONCE and restored in
        shutdown() -- SolidWorks persists these preferences to the registry
        on exit, so leaving ours behind would poison the user's own
        interactive sessions (same-named parts from another project could
        silently resolve through our folders)."""
        try:
            from win32com.client import constants
            prefs = getattr(self, "_search_prefs", None)
            if prefs is None or prefs.app is not self.app:
                prefs = self._search_prefs = SearchPrefs(
                    self.app, constants.swDocumentType,
                    constants.swUseFolderSearchRules)
            # swUserPreferenceToggle_e.swUseFolderSearchRules -- with the
            # "s".  The name without it does not exist, so this capture
            # used to fail every time: the user's folders were then
            # REPLACED by ours, never restored, and written to the
            # registry by ExitApp.  If the capture fails, change nothing:
            # a setting that cannot be put back must not be touched.
            # (Read once per session; anew only when a later run took
            # this session's change back: SearchPrefs.capture.)
            try:
                prefs.capture()
            except Exception as e:
                print(f"      WARN: could not read the current search "
                      f"folders ({e!r}); leaving them unchanged, so "
                      f"stale part references may not resolve")
                return
            src_dir = os.path.dirname(src_path)
            # The marker first: pack wrote it, and it holds when the
            # dependency records give nothing usable (none listed, or a
            # pack moved after packing, whose stored paths name the old
            # folder).  The layout test second, for packs made before the
            # marker existed; it needs the records, the marker does not.
            marked = has_pack_marker(src_dir)
            ref_paths = [] if marked else self._reference_paths(src_path)
            if marked or is_packed_folder(src_dir, ref_paths):
                # A folder made by ``sw2robot.exporter.pack`` (or laid out
                # like one) already holds every reference SolidWorks can
                # load: pack's open check loads it with NO search folders.
                # Its parent is then typically a container of independent
                # packs (a sweep: thousands of them), and every sibling or
                # original-project folder added here would let a part the
                # pack lacks resolve to an unrelated same-named file --
                # and, after a crash, be written to the user's registry.
                # A part not in the pack stays missing, as in the source.
                cand = [src_dir]
                ref_dirs = []
                why = (f"{PACK_MARKER} found" if marked
                       else "references stored beside it")
                print(f"      packed folder ({why}): no parent, sibling or "
                      f"reference folders added to the search folders")
            else:
                parent = os.path.dirname(src_dir)
                cand = [src_dir, parent]
                try:
                    for d in sorted(os.listdir(parent)):
                        p = os.path.join(parent, d)
                        if os.path.isdir(p) and p != src_dir:
                            cand.append(p)
                except OSError:
                    pass        # an unreadable parent adds no siblings
                # the real folders of every referenced part, wherever they
                # live -- this is what lets a DISTANT shared library resolve
                # (parent-subfolder scan above only reaches parts near the
                # .SLDASM)
                ref_dirs = self._reference_dirs(src_path, ref_paths)
                for d in ref_dirs:
                    if d not in cand:
                        cand.append(d)
            # KEEP the user's existing referenced-document search paths and only
            # ADD ours -- SolidWorks resolves this assembly's parts through those
            # configured paths interactively, so replacing them (the old
            # behaviour) made everything open unresolved when the .SLDASM sits
            # somewhere its parts are not (e.g. a lone copy in Downloads).
            prev_list = split_folders(prefs.saved[0])
            folders = join_folders(cand + prev_list)
            self._search_folder_list = split_folders(folders)
            prefs.set(folders, True)
            print(f"      reference search folders set ({len(cand)} dirs "
                  f"around {os.path.basename(src_dir)}, "
                  f"{len(ref_dirs)} from dependency records + "
                  f"{len(prev_list)} existing)")
        except Exception as e:
            print(f"      WARN: could not set search folders ({e!r}); "
                  f"stale part references may not resolve")

    def _restore_search_folders(self):
        """Put the user's reference-search preferences back (see
        _register_search_folders)."""
        prefs = getattr(self, "_search_prefs", None)
        if prefs is None or prefs.saved is None or self.app is None:
            return
        try:
            prefs.restore()
        except Exception as e:
            print(f"      WARN: could not restore the reference search "
                  f"folders ({e!r}); the next sw2robot run takes them back")

    def _find_open_doc(self, path):
        """The ModelDoc2 open in this session that is the file at ``path``,
        or None: the file itself (the user's resolved document in an attached
        session), or a copy this session made of it (a sub-assembly that the
        copy of its parent loaded).  :meth:`open_copy` asks here, in every
        session: SolidWorks holds one document per name, so a second copy of
        a file it holds cannot be opened.

        Matched on the document's full path: two folders often hold an
        assembly of the same name (a Pack and Go, a variant, a backup), and a
        title match would extract the OTHER one.  The title is compared only
        when SolidWorks reports no path for a document."""
        want = self._source_of(path)
        for d in self._session_docs():
            doc_path = safe_prop(d, "GetPathName")
            if doc_path:
                if self._source_of(str(doc_path)) == want:
                    return d
                continue
            if _same_title(d, path):
                return d
        return None

    def _copied(self, copy, source):
        """Remember that the file ``copy`` is this session's copy of
        ``source`` (see :meth:`_source_of`)."""
        self.__dict__.setdefault("_copies", {})[_win_path_key(copy)] = \
            _win_path_key(source)

    def _source_of(self, path):
        """The file that ``path``, a file this session holds, stands for
        (normalised by :func:`_win_path_key`): the source of a copy this
        session made, else ``path`` itself."""
        key = _win_path_key(path)
        return self.__dict__.get("_copies", {}).get(key, key)

    def _hold(self, doc, opened):
        """Count one more user of ``doc``, which :meth:`open_copy` hands out;
        :meth:`close_doc` gives it back.  ``opened``: this session opened it,
        and closes it when its last user is done.  Otherwise it is borrowed
        (the user's document, or one a copy we opened holds): whoever opened
        it closes it, so it is left open."""
        uses = self.__dict__.setdefault("_uses", {})
        key = _doc_key(doc)
        use = uses.get(key)
        if use is None:
            use = uses[key] = {"doc": doc, "users": 0, "opened": opened}
            if not opened:
                self.__dict__.setdefault("_reused_titles", set()).add(
                    str(safe_prop(doc, "GetTitle")))
        use["users"] += 1

    def _close_leftover_copies(self):
        """Close the copies a sw2robot run that stopped left open in this
        SolidWorks: they hold the names a new copy needs.

        Only in a SolidWorks that outlives our runs (attached, or shared).  A
        document is closed only when it is surely such a leftover: a file in a
        folder :func:`_copy_folder` made whose owner process is gone, and with
        no unsaved changes.  Another live run's copies (another process, or
        the warm session the editor keeps in this one), copies of an older
        sw2robot (no owner in the folder name) and the user's documents are
        left; :class:`NamesakeOpenError` then names them."""
        if not (getattr(self, "_attached", False)
                or getattr(self, "_shared", False)):
            return
        for d in self._session_docs():
            ours, pid = copy_owner(safe_prop(d, "GetPathName"))
            if (not ours or pid is None or pid == os.getpid()
                    or process_alive(pid)):
                continue
            if safe_call(as_iface(d, "IModelDoc2"), "GetSaveFlag") is not False:
                continue            # unsaved changes, or cannot tell
            print(f"      closing {safe_prop(d, 'GetPathName')}: a copy left "
                  f"open by a sw2robot run (pid {pid}) that is no longer "
                  f"running")
            self._close(d)

    def _session_docs(self):
        """Every ModelDoc2 open in this SolidWorks session."""
        docs = safe_call(self.app, "GetDocuments")
        if docs is None:
            # fall back to the linked-list walk on versions without GetDocuments
            docs = []
            d = safe_call(self.app, "GetFirstDocument")
            seen = 0
            while d is not None and seen < 1000:
                docs.append(d)
                d = safe_call(d, "GetNext")
                seen += 1
        return list(docs or [])

    def _session_files(self):
        """``{file name (lower): {path, ...}}`` of every file this session
        holds in memory: the open documents AND every component of the open
        assemblies.  A component loaded lightweight has no document of its
        own (GetDocuments omits it), yet SolidWorks still resolves a
        same-named reference to it."""
        out = {}

        def add(p):
            if p:
                out.setdefault(ntpath.basename(str(p)).lower(),
                               set()).add(str(p))

        for d in self._session_docs():
            add(safe_prop(d, "GetPathName"))
            # a part has no components: GetComponents fails -> None -> []
            asm = as_iface(d, "IAssemblyDoc")
            for c in list(safe_call(asm, "GetComponents", False) or []):
                add(safe_prop(as_iface(c, "IComponent2"), "GetPathName"))
        return out

    def _namesake_conflicts(self, path):
        """``[(path in the session, the assembly's own file), ...]`` for files
        this session holds (see :meth:`_session_files`) that share a name with
        a file the assembly at ``path`` uses but are not that file.

        The assembly's own file is the same-named file in its folder (or a
        direct sub-folder), else the path its dependency records give.  Those
        records alone cannot decide: once a namesake is in memory,
        ``GetDocumentDependencies2`` reports the in-memory path."""
        held = self._session_files()
        if not held:
            return []
        try:
            deps = list(self.app.GetDocumentDependencies2(
                path, True, False, False) or [])
        except Exception as e:
            print(f"      WARN: GetDocumentDependencies2 failed ({e!r}); "
                  f"cannot check for same-named files already open")
            return []
        out = []
        for ref in dict.fromkeys(str(r) for r in deps[1::2] if r):
            name = ntpath.basename(ref)
            open_paths = held.get(name.lower())
            if not open_paths:
                continue
            own = _local_file(ntpath.dirname(path), name)
            if own is None and os.path.isfile(ref):
                own = ref
            if own is None:
                continue                  # nothing on disk to compare with
            for o in sorted(open_paths):
                if self._source_of(o) != _win_path_key(own):
                    out.append((o, own))
        return out

    def close_doc(self, doc):
        """Give back ``doc``, which :meth:`open_copy` handed out: closed when
        this session opened it and no other caller still uses it; a borrowed
        document (see :meth:`_hold`) is left open."""
        uses = self.__dict__.get("_uses", {})
        key = _doc_key(doc)
        use = uses.get(key)
        if use is not None:
            use["users"] -= 1
            if use["users"] > 0:
                return
            del uses[key]
            if not use["opened"]:
                # closing it would change the user's session, or pull a
                # sub-assembly out from under the copy that holds it
                title = str(safe_prop(doc, "GetTitle"))
                self.__dict__.get("_reused_titles", set()).discard(title)
                print(f"      leaving {title} open (opened by whoever holds "
                      f"it, not by this extraction)")
                return
        self._close(doc)

    def _close(self, doc):
        """Close ``doc`` without saving."""
        title = safe_prop(doc, "GetTitle")
        if not title:
            return
        forget_document(doc)
        try:
            self.app.CloseDoc(title)
        except Exception as e:
            # going on is right: this runs at the end of a use, also from
            # shutdown while another error is on its way out, which must not
            # be masked.  A copy left open only keeps its temp file; a later
            # open reuses it, and a dead SolidWorks fails the next real call.
            print(f"      WARN: could not close {title}: {e!r}")

    # -- the copies of one extraction ---------------------------------------
    def _discard_copies(self):
        """End the copies :meth:`open_copy` made: they belong to ONE extraction.

        A warm session outlives its jobs (the editor keeps one), while the
        CAD files may be saved anew between two of them; a copy kept from an
        earlier job would be read as if it were the file on disk.  So every
        document of a copy is closed (a document borrowed from the user's
        session is not: see :meth:`_hold`), and the temp
        folders are removed and forgotten.  :meth:`api_batch` calls this
        when a job starts and when it ends, also a failed one."""
        if self.app is not None:
            # whoever still uses them: the job is over
            for use in list(self.__dict__.get("_uses", {}).values()):
                if use["opened"]:
                    self._close(use["doc"])
            # what a copy pulled in by itself (a sub-assembly, a part) is
            # listed by the session, not in _uses
            dirs = [_win_path_key(d) + "\\"
                    for d in getattr(self, "_tempdirs", [])]
            if dirs:
                for doc in self._session_docs():
                    path = _win_path_key(str(safe_prop(doc, "GetPathName") or ""))
                    if path and path.startswith(tuple(dirs)):
                        self._close(doc)
        self._uses = {}
        self._reused_titles = set()
        self._remove_copies()

    def _remove_copies(self):
        """Remove the temp folders of the copies and forget them, so the next
        :meth:`open_copy` copies the files as they are on disk then.  A folder
        SolidWorks still locks a file in is kept on the list to be removed
        later, but it is never handed out again."""
        from .._cached_file import remove_folder
        # one try: a folder SolidWorks still locks is tried again after the
        # next job instead of holding this one up
        left = [d for d in getattr(self, "_tempdirs", [])
                if not remove_folder(d, attempts=1)]
        self._tempdirs = left
        self._sibling_dirs = {}
        self._copies = {}

    # -- lifecycle --------------------------------------------------------
    def shutdown(self):
        """Close all docs WITHOUT saving and terminate OUR instance only.

        In attach mode, or when Dispatch handed back an already-running
        process, the application belongs to someone else: close only the
        copies we opened, never their documents, and do not exit."""
        self._end_api_batch()
        self._restore_search_folders()
        uses = self.__dict__.pop("_uses", {})
        self._reused_titles = set()
        if getattr(self, "_attached", False) or getattr(self, "_shared", False):
            # only what this session opened, whoever still uses it
            for use in uses.values():
                if use["opened"]:
                    self._close(use["doc"])
        else:
            try:
                # True == include unsaved; we opened read-only so nothing is
                # dirty, but this guarantees no save prompt blocks the run.
                self.app.CloseAllDocuments(True)
            except Exception:
                pass
            try:
                self.app.ExitApp()
            except Exception:
                pass
        self.app = None
        self._remove_copies()

    def _begin_api_batch(self):
        """Tell SolidWorks an API command is running, for the whole extraction.

        This is the single biggest speed-up available to an out-of-process
        client.  MEASURED on this machine, reading one trivial property
        (``IComponent2::Name2``) across an open assembly::

            baseline                     3.478 ms/call
            CommandInProgress=True       0.184 ms/call   ->  18.9x
            UserControl=False            4.003 ms/call   ->   0.9x  (no help)
            EnableFeatureTree=False      3.390 ms/call   ->   1.0x  (no help)

        and the cost comes straight back on restore (3.950 ms), so the flag is
        the cause and not drift.  Between API calls an otherwise-idle SolidWorks
        does per-call UI/idle work on its message loop; this flag suppresses it.
        Only ``CommandInProgress`` matters -- notably NOT ``UserControl``, which
        would lock the user out of their own SolidWorks for no gain.

        Restored by :meth:`_end_api_batch`, which ``shutdown`` also calls: in
        attach mode the application belongs to the USER and must not be left
        flagged busy."""
        if self.app is None or getattr(self, "_api_batch_saved", None) is not None:
            return
        try:
            self._api_batch_saved = bool(self.app.CommandInProgress)
            self.app.CommandInProgress = True
        except Exception:
            self._api_batch_saved = None    # not settable here: just go slow

    def _end_api_batch(self):
        saved = getattr(self, "_api_batch_saved", None)
        if saved is None or self.app is None:
            return
        try:
            self.app.CommandInProgress = saved
        except Exception:
            pass
        finally:
            self._api_batch_saved = None

    @contextlib.contextmanager
    def api_batch(self):
        """Scope the ``CommandInProgress`` flag to a block, always restoring it.

        The reference search folders that ``open_copy`` adds are put back here
        too, not only at ``shutdown``: a warm session outlives the job (the
        editor keeps one for its whole lifetime), and the next job -- possibly
        another process handed the same SolidWorks by Dispatch -- must see the
        user's settings as its "original", not this job's additions."""
        self._discard_copies()
        self._begin_api_batch()
        try:
            yield self
        finally:
            self._end_api_batch()
            self._restore_search_folders()
            self._discard_copies()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.shutdown()
        return False
