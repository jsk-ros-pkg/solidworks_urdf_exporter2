"""Search folders a killed extraction added are taken away by the next run.

SolidWorks keeps the referenced-document search folders and the "use folder
search rules" switch in the user's settings.  A run records what it is about
to change before it changes it; the next run takes back what a dead run's
record names, and nothing the user set.  Driven with a stand-in SolidWorks
whose settings outlive each "run" -- no COM."""
import json
import os
import subprocess
import sys
import types

import pytest

from sw2robot.exporter import sw_user_prefs
from sw2robot.exporter.swcom import SolidWorks

_DOCUMENT_TYPE = 0
_FOLDER_RULES = 7


class _Settings:
    """What SolidWorks keeps between runs (the registry)."""

    def __init__(self, folders, toggle=False):
        self.folders = folders
        self.toggle = toggle
        self.calls = []


class _App:
    def __init__(self, settings, pid=None):
        self.s = settings
        self.pid = pid

    def GetProcessID(self):
        return self.pid

    def GetSearchFolders(self, kind):
        assert kind == _DOCUMENT_TYPE
        return self.s.folders

    def SetSearchFolders(self, kind, folders):
        assert kind == _DOCUMENT_TYPE
        self.s.calls.append(("folders", folders))
        self.s.folders = folders

    def GetUserPreferenceToggle(self, pref):
        assert pref == _FOLDER_RULES
        return self.s.toggle

    def SetUserPreferenceToggle(self, pref, value):
        assert pref == _FOLDER_RULES
        self.s.calls.append(("toggle", value))
        self.s.toggle = value

    def GetDocumentDependencies2(self, *args):
        return []


@pytest.fixture(autouse=True)
def _fake_constants(monkeypatch):
    client = types.ModuleType("win32com.client")
    client.constants = types.SimpleNamespace(
        swDocumentType=_DOCUMENT_TYPE, swUseFolderSearchRules=_FOLDER_RULES)
    package = types.ModuleType("win32com")
    package.client = client
    monkeypatch.setitem(sys.modules, "win32com", package)
    monkeypatch.setitem(sys.modules, "win32com.client", client)
    sw_user_prefs._STACKS.clear()


def _dead_pid():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


@pytest.fixture
def project(tmp_path):
    top = tmp_path / "robot" / "asm" / "base.SLDASM"
    top.parent.mkdir(parents=True)
    top.write_bytes(b"")
    (tmp_path / "robot" / "parts").mkdir()
    (tmp_path / "robot" / "parts" / "arm.SLDPRT").write_bytes(b"")
    user = tmp_path / "user_lib"
    user.mkdir()
    return str(top), str(user)


def _session(settings, pid=None):
    sw = SolidWorks.__new__(SolidWorks)      # skip __init__ (needs live COM)
    sw.app = _App(settings, pid)
    return sw


def _killed_run(settings, top, monkeypatch, sw_pid=None):
    """A run that registers its folders and is killed before it restores
    them: its process is gone, its record stays."""
    owner = _dead_pid()
    with monkeypatch.context() as m:
        m.setattr(sw_user_prefs, "_this_process", lambda: (owner, 1))
        sw = _session(settings, sw_pid)
        sw._register_search_folders(top)
    sw_user_prefs._STACKS.clear()   # the process is gone
    return sw


def _records():
    folder = sw_user_prefs.record_dir()
    return sorted(os.listdir(folder)) if os.path.isdir(folder) else []


def test_normal_run_writes_the_same_preferences_and_leaves_no_record(project):
    top, user = project
    settings = _Settings(user)
    sw = _session(settings, pid=4242)
    sw._register_search_folders(top)
    assert len(_records()) == 1
    ours = settings.folders
    assert ours.endswith(";" + user)
    sw._restore_search_folders()
    assert settings.calls == [("toggle", True), ("folders", ours),
                              ("folders", user), ("toggle", False)]
    assert _records() == []


def test_killed_run_is_taken_back_by_the_next_run(project, monkeypatch):
    top, user = project
    settings = _Settings(user)
    _killed_run(settings, top, monkeypatch)
    assert settings.folders != user and settings.toggle is True
    nxt = _session(settings)
    nxt._register_search_folders(top)
    assert nxt._search_prefs.saved == (user, False)
    nxt._restore_search_folders()
    assert (settings.folders, settings.toggle) == (user, False)
    assert _records() == []


def test_users_own_folder_in_the_record_stays(project, monkeypatch):
    top, _ = project
    robot = os.path.dirname(os.path.dirname(top))
    # the user had the project's own folder in the list already
    settings = _Settings(robot, toggle=True)
    _killed_run(settings, top, monkeypatch)
    sw_user_prefs.recover_leftovers(_App(settings))
    assert (settings.folders, settings.toggle) == (robot, True)


def test_folder_the_user_added_in_between_stays(project, monkeypatch):
    top, user = project
    settings = _Settings(user)
    _killed_run(settings, top, monkeypatch)
    # the user adds a folder (another case, other slashes for one of ours)
    added = os.path.join(os.path.dirname(user), "plate_lib")
    settings.folders = added + ";" + settings.folders.upper()
    settings.toggle = False     # and switches the rules off themselves
    sw_user_prefs.recover_leftovers(_App(settings))
    assert settings.folders.split(";") == [added, user.upper()]
    assert settings.toggle is False


def test_record_of_a_living_run_is_left_alone(project):
    top, user = project
    settings = _Settings(user)
    # this process: alive, and so is its SolidWorks (stood in by this
    # process too), the one the next session has as well
    living = _session(settings, pid=os.getpid())
    living._register_search_folders(top)
    sw_user_prefs._STACKS.clear()
    ours = settings.folders
    assert sw_user_prefs.recover_leftovers(
        _App(settings, pid=os.getpid())) == 0
    assert settings.folders == ours
    assert len(_records()) == 1


def test_unreadable_record_changes_nothing_and_says_so(project, monkeypatch,
                                                       capsys):
    top, user = project
    settings = _Settings(user)
    _killed_run(settings, top, monkeypatch)
    (path,) = _records()
    full = os.path.join(sw_user_prefs.record_dir(), path)
    with open(full, "w", newline="\n") as f:
        f.write("{not json")
    ours = settings.folders
    assert sw_user_prefs.recover_leftovers(_App(settings)) == 0
    assert settings.folders == ours
    assert os.path.exists(full)
    assert "could not read the settings record" in capsys.readouterr().out


def test_dead_run_on_another_living_solidworks_is_left_alone(project,
                                                             monkeypatch):
    top, user = project
    settings = _Settings(user)
    # the other SolidWorks is this test's own process: alive, not ours
    _killed_run(settings, top, monkeypatch, sw_pid=os.getpid())
    ours = settings.folders
    assert sw_user_prefs.recover_leftovers(_App(settings, pid=4242)) == 0
    assert settings.folders == ours
    # its pid given to another process later: the record is taken back
    rec_path = os.path.join(sw_user_prefs.record_dir(), _records()[0])
    with open(rec_path, encoding="utf-8") as f:
        rec = json.load(f)
    rec["sw_start"] = -1
    with open(rec_path, "w", newline="\n") as f:
        json.dump(rec, f)
    if sw_user_prefs.process_start_time(os.getpid()) is None:
        pytest.skip("process start times cannot be read here")
    assert sw_user_prefs.recover_leftovers(_App(settings, pid=4242)) == 1
    assert settings.folders == user


def test_solidworks_died_and_was_started_again_in_one_process(project):
    top, user = project
    s = _Settings(user)
    a = _session(s, _dead_pid())
    a._register_search_folders(top)          # its SolidWorks is gone
    b = _session(s, os.getpid())             # the same sw2robot, a new SolidWorks
    b._register_search_folders(top)
    assert b._search_prefs.saved == (user, False)
    b._restore_search_folders()
    assert s.folders == user
    assert _records() == []
    assert sw_user_prefs._STACKS == {}


def test_old_session_restored_after_its_change_was_taken_back(project):
    top, user = project
    s = _Settings(user)
    a = _session(s, _dead_pid())
    a._register_search_folders(top)
    b = _session(s, os.getpid())
    b._register_search_folders(top)
    b._restore_search_folders()
    # the user adds a folder and switches the rules on
    mine = user + ";" + os.path.join(os.path.dirname(user), "plate_lib")
    s.folders, s.toggle = mine, True
    s.calls.clear()
    a._restore_search_folders()              # late, through the dead app
    assert (s.folders, s.toggle) == (mine, True)
    assert s.calls == []
    assert _records() == []


def test_session_set_again_after_its_change_was_taken_back(project):
    top, user = project
    s = _Settings(user)
    a = _session(s, os.getpid())
    a._register_search_folders(top)
    sw_user_prefs.recover_leftovers(_App(s, pid=os.getpid()))
    assert len(_records()) == 1              # owner and SolidWorks live
    # taken back as if its SolidWorks were gone, by another run
    path = os.path.join(sw_user_prefs.record_dir(), _records()[0])
    with open(path, encoding="utf-8") as f:
        rec = json.load(f)
    rec["sw_pid"] = _dead_pid()
    with open(path, "w", newline="\n") as f:
        json.dump(rec, f)
    held = dict(sw_user_prefs._STACKS)       # that other run's process
    assert sw_user_prefs.recover_leftovers(_App(s, pid=os.getpid())) == 1
    sw_user_prefs._STACKS.update(held)       # ... is not this one
    assert s.folders == user
    a._register_search_folders(top)          # the same session goes on
    assert a._search_prefs.saved == (user, False)
    assert len(_records()) == 1
    a._restore_search_folders()
    assert (s.folders, s.toggle) == (user, False)
    assert _records() == []


def test_record_of_a_gone_solidworks_is_taken_back_while_its_owner_lives(
        project, monkeypatch):
    top, user = project
    s = _Settings(user)
    # the owner: another sw2robot that still runs (this test's parent)
    other = os.getppid()
    with monkeypatch.context() as m:
        m.setattr(sw_user_prefs, "_this_process",
                  lambda: (other, sw_user_prefs.process_start_time(other)))
        _session(s, _dead_pid())._register_search_folders(top)
    sw_user_prefs._STACKS.clear()            # held by that other process
    assert sw_user_prefs.recover_leftovers(_App(s, pid=os.getpid())) == 1
    assert (s.folders, s.toggle) == (user, False)
    assert _records() == []


def test_record_of_our_solidworks_is_taken_back_when_its_owner_died(
        project, monkeypatch):
    top, user = project
    s = _Settings(user)
    _killed_run(s, top, monkeypatch, sw_pid=os.getpid())
    assert sw_user_prefs.recover_leftovers(_App(s, pid=os.getpid())) == 1
    assert (s.folders, s.toggle) == (user, False)
    assert _records() == []


class _ComError(Exception):
    """Stands in for ``pywintypes.com_error``."""


def test_folders_are_set_when_the_switch_fails(project, monkeypatch, capsys):
    top, user = project
    s = _Settings(user)

    class NoSwitch(_App):
        def SetUserPreferenceToggle(self, pref, value):
            raise _ComError(-2147352567, "Exception occurred.")

    monkeypatch.setattr(sw_user_prefs, "COM_ERRORS", (_ComError,))
    sw = SolidWorks.__new__(SolidWorks)
    sw.app = NoSwitch(s, os.getpid())
    sw._register_search_folders(top)
    assert s.folders.endswith(";" + user) and s.folders != user
    assert "could not switch the folder search rules" in capsys.readouterr().out
    assert s.toggle is False
    sw._restore_search_folders()
    assert (s.folders, s.toggle) == (user, False)


def test_folder_with_semicolon_is_not_added(capsys):
    assert sw_user_prefs.join_folders(["C:\\a", "C:\\b;c", "c:/A"]) == "C:\\a"
    assert "holds ';'" in capsys.readouterr().out


def test_data_dir_follows_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(sw_user_prefs.DATA_DIR_ENV, str(tmp_path))
    assert sw_user_prefs.data_dir() == str(tmp_path)
    monkeypatch.delenv(sw_user_prefs.DATA_DIR_ENV)
    if sys.platform == "win32":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    else:
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert sw_user_prefs.data_dir() == os.path.join(str(tmp_path), "sw2robot")
