"""The SolidWorks user settings sw2robot changes for the time of a run, and
how they are put back even when the run is killed.

SolidWorks keeps its user preferences (the "Referenced Documents" search
folders and the "use folder search rules" switch) in the registry and
writes them there on exit.  A run that changes them and is killed before it
puts them back -- or whose SolidWorks somebody else closes first -- would
leave its folders there for good, and the next run would read them as the
user's own.

Every change of these settings goes through :class:`SearchPrefs`.  Before it
changes anything it writes a record (a small JSON file in :func:`data_dir`)
naming the old values and the values it sets; the record is removed after
the restore.  The next :meth:`SearchPrefs.capture`, before it reads the old
values, undoes what a dead run's record names (:func:`recover_leftovers`):
it takes away exactly the folders that run added and the user did not have
before, keeps anything the user added since, and puts the switch back only
when it still has the value that run set.  A record whose run still lives is
left alone; a record that cannot be read is reported and left as it is.
"""
from __future__ import annotations

import json
import ntpath
import os
import sys
import time

from .._cached_file import replace_text

try:
    import pythoncom
    #: What a failed call into SolidWorks raises.
    COM_ERRORS = (pythoncom.com_error,)
except ImportError:  # pragma: no cover - non-Windows / no pywin32
    COM_ERRORS = ()

#: Overrides :func:`data_dir`.
DATA_DIR_ENV = "SW2ROBOT_DATA_DIR"

#: ``swSearchFolderTypes_e.swDocumentType``: the referenced-document folders.
SEARCH_REFERENCED_DOCUMENTS = 0

_RECORD_DIR = "solidworks-prefs"
_RECORD_SUFFIX = ".json"


def data_dir():
    """The folder for sw2robot's own per-user data: ``$SW2ROBOT_DATA_DIR``
    when set, else ``%LOCALAPPDATA%\\sw2robot`` on Windows and
    ``$XDG_DATA_HOME/sw2robot`` (``~/.local/share/sw2robot``) elsewhere."""
    override = os.environ.get(DATA_DIR_ENV)
    if override:
        return override
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(
            os.path.expanduser("~"), "AppData", "Local")
    else:
        base = os.environ.get("XDG_DATA_HOME") or os.path.join(
            os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "sw2robot")


def record_dir():
    """Where the records of :class:`SearchPrefs` are."""
    return os.path.join(data_dir(), _RECORD_DIR)


def process_start_time(pid):
    """A number that tells process ``pid`` from a later process given the
    same id (its creation time), or None when it cannot be read."""
    if pid is None:
        return None
    if sys.platform != "win32":
        try:
            with open(f"/proc/{int(pid)}/stat", encoding="ascii") as f:
                stat = f.read()
        except (OSError, ValueError):
            return None         # no /proc here, or no such process
        # the name (field 2) is in parentheses and may hold spaces
        fields = stat.rsplit(")", 1)[-1].split()
        try:
            return int(fields[19])      # field 22: starttime
        except (IndexError, ValueError):
            return None
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL,
                                     wintypes.DWORD)
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel32.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return None
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel32.GetProcessTimes(handle,
                                        *[ctypes.byref(t) for t in times]):
            return None
        return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
    finally:
        kernel32.CloseHandle(handle)


def _this_process():
    """``(pid, start time)`` of this sw2robot process."""
    pid = os.getpid()
    return pid, process_start_time(pid)


def _lives(pid, start):
    """Whether the process ``pid`` that started at ``start`` still runs.
    Unknown counts as alive: nothing is removed on a guess."""
    from .swcom import process_alive
    if pid is None:
        return True
    if not process_alive(pid):
        return False
    now = process_start_time(pid)
    if start is None or now is None:
        return True
    return now == start        # else the id was given to another process


def _key(folder):
    """A folder as SolidWorks compares it: case and slashes do not count."""
    return ntpath.normcase(ntpath.normpath(folder.strip()))


def split_folders(value):
    """The folders of a search-folder string, in order."""
    return [p for p in str(value or "").split(";") if p.strip()]


def join_folders(folders):
    """The search-folder string of ``folders``: the first of each folder
    (compared by :func:`_key`) in order.  A folder whose path holds ``;``
    cannot be told apart in that string; it is left out and said so."""
    out, seen = [], set()
    for f in folders:
        if ";" in f:
            print(f"      WARN: folder {f!r} holds ';', which SolidWorks "
                  f"reads as two folders; not added to the search folders")
            continue
        k = _key(f)
        if k not in seen:
            seen.add(k)
            out.append(f)
    return ";".join(out)


def undo_folders(current, old, ours):
    """The search folders after taking back a change from ``old`` to
    ``ours`` while they are ``current`` now: the folders ``ours`` added
    are taken away unless the user had them in ``old``, the folders ``ours``
    took away come back, and what the user added since stays."""
    cur, before, set_ = (split_folders(v) for v in (current, old, ours))
    if [_key(f) for f in cur] == [_key(f) for f in set_]:
        return old or ""
    before_keys = {_key(f) for f in before}
    set_keys = {_key(f) for f in set_}
    added = set_keys - before_keys
    kept = [f for f in cur if _key(f) not in added]
    kept_keys = {_key(f) for f in kept}
    back = [f for f in before
            if _key(f) not in set_keys and _key(f) not in kept_keys]
    return ";".join(kept + back)


def _sw_process(app):
    from .swcom import _com_pid
    pid = _com_pid(app)
    return pid, process_start_time(pid)


def _read_record(path):
    with open(path, encoding="utf-8") as f:
        rec = json.load(f)
    if not isinstance(rec, dict) or not isinstance(rec.get("changes"), list):
        raise ValueError("not a sw2robot settings record")
    for c in rec["changes"]:
        if not isinstance(c, dict) or "old_folders" not in c \
                or "set_folders" not in c:
            raise ValueError("a change without its folders")
    return rec


def _undo_change(app, change):
    """Take back one recorded change in ``app`` (folders first, then the
    switch, as :meth:`SearchPrefs.restore` does)."""
    kind = change.get("kind", SEARCH_REFERENCED_DOCUMENTS)
    current = app.GetSearchFolders(kind)
    app.SetSearchFolders(kind, undo_folders(current, change["old_folders"],
                                            change["set_folders"]))
    toggle = change.get("toggle")
    if toggle is not None and change.get("set_toggle") is not None:
        if bool(app.GetUserPreferenceToggle(toggle)) \
                == bool(change["set_toggle"]):
            app.SetUserPreferenceToggle(toggle, bool(change["old_toggle"]))


def _may_take_back(rec, sw_pid, sw_start):
    """Whether the record ``rec`` may be taken back now through the
    SolidWorks ``(sw_pid, sw_start)``.  What decides is the SolidWorks that
    holds the change, then the run that made it:

    - that SolidWorks is gone: nobody can put the settings back through it
      any more, so yes, whether the run that made the change lives or not;
    - it lives and is the one we have now: only when that run is dead
      (a living run puts its change back itself);
    - it lives and is another one: no -- it still holds the change and
      writes it on exit; a later run takes it back.

    A SolidWorks the record does not name counts as the one we have now.
    Unknown counts as alive: nothing is taken back on a guess."""
    owner_dead = not _lives(rec.get("owner_pid"), rec.get("owner_start"))
    rec_sw, rec_start = rec.get("sw_pid"), rec.get("sw_start")
    if rec_sw is None:
        return owner_dead
    if not _lives(rec_sw, rec_start):
        return True
    same_sw = rec_sw == sw_pid and (
        rec_start is None or sw_start is None or rec_start == sw_start)
    return same_sw and owner_dead


def recover_leftovers(app):
    """Undo in ``app`` what the records of dead runs, or of SolidWorks
    processes that are gone, name, newest change first, and remove those
    records (which records: :func:`_may_take_back`).  Returns how many
    records were undone.  A record that cannot be read or removed is
    reported and left."""
    folder = record_dir()
    try:
        names = sorted(n for n in os.listdir(folder)
                       if n.endswith(_RECORD_SUFFIX))
    except FileNotFoundError:
        return 0
    except OSError as e:
        print(f"      WARN: could not list the settings records in "
              f"{folder} ({e!r}); search folders a killed run left are "
              f"not taken away")
        return 0
    sw_pid, sw_start = _sw_process(app)
    undone = 0
    for name in names:
        path = os.path.join(folder, name)
        try:
            rec = _read_record(path)
        except (OSError, ValueError) as e:
            print(f"      WARN: could not read the settings record {path} "
                  f"({e!r}); left as it is, nothing taken away")
            continue
        if not _may_take_back(rec, sw_pid, sw_start):
            continue
        for change in reversed(rec["changes"]):
            _undo_change(app, change)
        # a session of this process that still holds these changes must
        # not put its old values back over what is there by then, nor
        # write the record again (see SearchPrefs._taken_back)
        _STACKS.pop(path, None)
        try:
            os.remove(path)
        except OSError as e:
            print(f"      WARN: took back the settings of a killed run but "
                  f"could not remove its record {path} ({e!r})")
        undone += 1
    if undone:
        print(f"      took back the search folders of {undone} killed "
              f"sw2robot run(s) or closed SolidWorks session(s)")
    return undone


#: record path -> the changes this process made in it, oldest first
_STACKS = {}


class SearchPrefs:
    """The one place that changes the search-folder settings of ``app``
    for a run, and puts them back.

    ``kind`` is the search-folder type, ``toggle`` the id of the "use folder
    search rules" preference (None when the switch is not touched).
    :meth:`capture` reads the old values once (after
    :func:`recover_leftovers`); :meth:`set` records, then changes;
    :meth:`restore` puts the old values back and removes the record.
    Changes made while another :class:`SearchPrefs` of the same run holds
    its own are stacked in the same record and taken back newest first."""

    def __init__(self, app, kind=SEARCH_REFERENCED_DOCUMENTS, toggle=None):
        self.app = app
        self.kind = kind
        self.toggle = toggle
        self.saved = None       # (folders, toggle value), once captured
        self._change = None
        self._path = None
        self._written = False   # the record of this change is on disk

    def capture(self):
        """Read the current values as the ones to put back, after taking
        back what killed runs left.  COM errors go to the caller: a setting
        that cannot be read must not be changed.

        Once read, the same values are given again -- unless a later run
        took this session's change back (its SolidWorks was gone): what is
        set now is then the user's again, and is read anew."""
        if self.saved is not None:
            if self._change is None or not self._taken_back():
                return self.saved
            self._forget()
            self.saved = None
        recover_leftovers(self.app)
        folders = self.app.GetSearchFolders(self.kind)
        value = (None if self.toggle is None else
                 bool(self.app.GetUserPreferenceToggle(self.toggle)))
        gone = [f for f in split_folders(folders) if not os.path.isdir(f)]
        if gone:
            print(f"      WARN: {len(gone)} of the reference search folders "
                  f"do not exist; kept as they are (an older sw2robot may "
                  f"have left them)")
        self.saved = (folders, value)
        return self.saved

    def _record(self, set_folders, set_toggle):
        """Write the record of this change before it is made.  A record
        that cannot be written is said and the run goes on: the restore at
        the end of a run that is not killed does not need it."""
        if self._path is None:
            owner_pid, owner_start = _this_process()
            sw_pid, sw_start = _sw_process(self.app)
            self._path = os.path.join(
                record_dir(), f"{sw_pid}-{owner_pid}{_RECORD_SUFFIX}")
            self._head = {"owner_pid": owner_pid,
                          "owner_start": owner_start,
                          "sw_pid": sw_pid, "sw_start": sw_start}
            stack = _STACKS.setdefault(self._path, [])
            self._change = {"kind": self.kind, "toggle": self.toggle,
                            "old_folders": self.saved[0],
                            "old_toggle": self.saved[1],
                            "set_folders": set_folders,
                            "set_toggle": set_toggle, "time": time.time()}
            stack.append(self._change)
        else:
            self._change["set_folders"] = set_folders
            self._change["set_toggle"] = set_toggle
        self._write()

    def _write(self):
        stack = _STACKS.get(self._path) or []
        try:
            if stack:
                replace_text(self._path, json.dumps(
                    dict(self._head, changes=stack), indent=1))
                self._written = True
            else:
                _STACKS.pop(self._path, None)
                if os.path.exists(self._path):
                    os.remove(self._path)
        except OSError as e:
            print(f"      WARN: could not write the settings record "
                  f"{self._path} ({e!r}); if this run is killed, the next "
                  f"one cannot take its search folders away")

    def set(self, folders, toggle=None):
        """Set the search folders to ``folders`` (and the switch to
        ``toggle`` unless None), switch first.  :meth:`capture` must have
        run."""
        if self.saved is None:
            raise RuntimeError("SearchPrefs.set before capture")
        self.capture()      # anew if this change was taken back meanwhile
        self._record(folders, toggle)
        if toggle is not None and self.toggle is not None:
            try:
                self.app.SetUserPreferenceToggle(self.toggle, toggle)
            except COM_ERRORS as e:
                # The folders are set all the same, as before the record
                # existed: without them the parts do not resolve, and the
                # record names the switch only to put back a value that is
                # still the one we set.
                print(f"      WARN: could not switch the folder search rules "
                      f"({e!r}); the search folders are set all the same")
        self.app.SetSearchFolders(self.kind, folders)

    def _taken_back(self):
        """Whether another run took this session's change back already
        (:func:`recover_leftovers`, after its SolidWorks was gone): this
        process no longer holds it, or its record was written and is gone."""
        stack = _STACKS.get(self._path)
        if stack is None or not any(c is self._change for c in stack):
            return True
        if self._written and not os.path.exists(self._path):
            _STACKS.pop(self._path, None)
            return True
        return False

    def _forget(self):
        self._change = None
        self._path = None
        self._written = False

    def restore(self):
        """Put the captured values back (folders, then the switch) and
        remove the record.  COM errors go to the caller, and the record
        stays for the next run."""
        if self.saved is None:
            return
        folders, value = self.saved
        if self._change is not None and self._taken_back():
            # Putting the old values back now would write over what the
            # user (or a later run) set since, and writing the record would
            # bring back a change that is no longer there.
            print("      the search folders of this run were taken back "
                  "already (its SolidWorks was gone); left as they are")
        elif self._change is not None:
            self.app.SetSearchFolders(self.kind, folders or "")
            if self.toggle is not None and value is not None:
                self.app.SetUserPreferenceToggle(self.toggle, value)
            stack = _STACKS.get(self._path, [])
            if self._change in stack:
                stack.remove(self._change)
            self._write()
        self.saved = None
        self._forget()
