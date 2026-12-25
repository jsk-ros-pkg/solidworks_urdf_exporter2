"""One SolidWorks per runner: $SOLIDWORKS_PID pinning and the serialized start.

Real SolidWorks is not needed: the pin is pure environment parsing plus lock
naming, and the launcher is driven with a stand-in executable that exits at
once -- the "another SLDWORKS.exe started at the same moment" failure."""
import sys
import threading

import pytest

from sw2robot.exporter import swcom

win32_only = pytest.mark.skipif(
    sys.platform != "win32" or not swcom._HAVE_WIN32,
    reason="named mutexes / SLDWORKS.exe are Win32 only")


@pytest.fixture(autouse=True)
def private_names(monkeypatch):
    tag = id(object())
    monkeypatch.setattr(swcom, "SW_JOB_MUTEX_NAME", f"Local\\sw2robot-tj-{tag}")
    monkeypatch.setattr(swcom, "SW_STARTUP_MUTEX_NAME",
                        f"Local\\sw2robot-ts-{tag}")
    monkeypatch.delenv(swcom.SW_PID_ENV, raising=False)


def test_dedicated_pid_parsing(monkeypatch):
    assert swcom.dedicated_pid() is None
    monkeypatch.setenv(swcom.SW_PID_ENV, " 4242 ")
    assert swcom.dedicated_pid() == 4242
    monkeypatch.setenv(swcom.SW_PID_ENV, "abc")
    with pytest.raises(ValueError):
        swcom.dedicated_pid()


@win32_only
def test_runners_with_their_own_solidworks_do_not_queue(monkeypatch):
    """The job lock is per pinned pid: runner A busy must not block runner B."""
    monkeypatch.setenv(swcom.SW_PID_ENV, "1111")
    held, release = threading.Event(), threading.Event()

    def runner_a():
        with swcom.solidworks_job_lock():
            held.set()
            release.wait(10)

    t = threading.Thread(target=runner_a)
    t.start()
    try:
        assert held.wait(10)
        monkeypatch.setenv(swcom.SW_PID_ENV, "2222")
        with swcom.solidworks_job_lock(timeout=0):
            pass                                   # B got in at once
        monkeypatch.setenv(swcom.SW_PID_ENV, "1111")
        with pytest.raises(swcom.SolidWorksBusy):  # but A's own is busy
            with swcom.solidworks_job_lock(timeout=0):
                pass
    finally:
        release.set()
        t.join(10)


@win32_only
def test_launch_reports_a_process_that_exits_while_starting(monkeypatch):
    from sw2robot.exporter import swinstance
    # sys.executable with stdin at DEVNULL exits immediately, like an
    # SLDWORKS.exe that lost the start-up race
    monkeypatch.setattr(swinstance, "solidworks_exe", lambda: sys.executable)
    monkeypatch.setattr(swinstance, "_require_typelibs", lambda: None)
    monkeypatch.setattr(swinstance, "rot_solidworks", lambda pid: None)
    monkeypatch.setattr(swinstance, "_own_session", lambda: 1)  # e.g. over SSH
    msgs = []
    with pytest.raises(swcom.SolidWorksUnavailable, match="exited"):
        swinstance.launch_solidworks(progress=msgs.append, timeout=30)
    assert any("starting SolidWorks pid" in m for m in msgs)


@win32_only
def test_launch_waits_while_another_start_is_in_progress(monkeypatch):
    from sw2robot.exporter import swinstance
    monkeypatch.setattr(swinstance, "NOTE_S", 0.05)
    held, release = threading.Event(), threading.Event()

    def other_start():
        with swcom.solidworks_startup_lock():
            held.set()
            release.wait(10)

    t = threading.Thread(target=other_start)
    t.start()
    try:
        assert held.wait(10)
        msgs = []
        with pytest.raises(swcom.SolidWorksBusy):
            with swcom.solidworks_startup_lock(progress=msgs.append,
                                               timeout=0.3, poll_s=0.05):
                pass
        assert msgs and "another SolidWorks is still starting" in msgs[0]
    finally:
        release.set()
        t.join(10)


def test_launch_refuses_at_once_in_session_0(monkeypatch):
    """Over SSH (session 0) a started SLDWORKS.exe never reaches the ROT, so
    start used to wait out the whole timeout and blame a licence dialog."""
    from sw2robot.exporter import swinstance
    monkeypatch.setattr(swinstance, "_own_session", lambda: 0)

    def no_popen(*a, **k):
        raise AssertionError("must not launch SolidWorks in session 0")

    monkeypatch.setattr(swinstance.subprocess, "Popen", no_popen)
    with pytest.raises(swcom.SolidWorksUnavailable, match="session 0"):
        swinstance.launch_solidworks(timeout=30)


def _fake_processes(monkeypatch, swinstance, own, sessions, in_rot):
    monkeypatch.setattr(swinstance, "_com_init", lambda: None)
    monkeypatch.setattr(swinstance, "sldworks_pids", lambda: set(sessions))
    monkeypatch.setattr(swinstance, "rot_solidworks",
                        lambda pid: object() if pid in in_rot else None)
    monkeypatch.setattr(swinstance, "_own_session", lambda: own)
    monkeypatch.setattr(swinstance, "_session_of", lambda pid: sessions[pid])


def test_list_tells_another_session_from_com_started(monkeypatch):
    """The ROT is per session: from session 0 a desktop SolidWorks is not in
    it, which is not the same as having been started by COM."""
    from sw2robot.exporter import swinstance
    _fake_processes(monkeypatch, swinstance, own=0,
                    sessions={10: 0, 20: 1, 30: 0}, in_rot={10})
    assert swinstance.list_solidworks() == [
        (10, "rot"), (20, "session-1"), (30, "com-started")]


def test_stop_explains_a_solidworks_in_another_session(monkeypatch):
    from sw2robot.exporter import swinstance
    _fake_processes(monkeypatch, swinstance, own=0,
                    sessions={20: 1}, in_rot=set())
    with pytest.raises(swcom.SolidWorksUnavailable,
                       match="session 1 and this command in session 0"):
        swinstance.stop_solidworks(20)


# -- a SET but empty/blank pin is refused (what a failed `start` leaves) -------

@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_empty_pin_is_refused_not_ignored(monkeypatch, value):
    monkeypatch.setenv(swcom.SW_PID_ENV, value)
    with pytest.raises(swcom.SolidWorksPinError, match="set but empty"):
        swcom.dedicated_pid()


@pytest.mark.parametrize("value", ["abc", "-5", "12x"])
def test_non_numeric_pin_is_refused(monkeypatch, value):
    monkeypatch.setenv(swcom.SW_PID_ENV, value)
    with pytest.raises(swcom.SolidWorksPinError, match="not a process id"):
        swcom.dedicated_pid()


def test_unset_and_good_pin(monkeypatch):
    assert swcom.dedicated_pid() is None
    monkeypatch.setenv(swcom.SW_PID_ENV, "4242")
    assert swcom.dedicated_pid() == 4242


def test_pin_error_is_reported_like_an_unreachable_solidworks():
    # the commands' main() turns SolidWorksUnavailable into one `error:` line
    assert issubclass(swcom.SolidWorksPinError, swcom.SolidWorksUnavailable)


def test_job_lock_refuses_an_empty_pin_before_any_solidworks(monkeypatch):
    monkeypatch.setenv(swcom.SW_PID_ENV, "")
    with pytest.raises(swcom.SolidWorksPinError):
        with swcom.solidworks_job_lock(timeout=0):
            pytest.fail("the job ran without its pin")


def test_session_refuses_an_empty_pin_before_connecting(monkeypatch):
    monkeypatch.setenv(swcom.SW_PID_ENV, " ")
    touched = []
    monkeypatch.setattr(swcom.SolidWorks, "_connect_pid",
                        lambda self, pid: touched.append(pid))
    with pytest.raises(swcom.SolidWorksPinError):
        swcom.SolidWorks(attach=True)
    assert touched == []


def test_extract_command_stops_with_one_error_line(monkeypatch, tmp_path,
                                                   capsys):
    from sw2robot.exporter import export, extract
    asm = tmp_path / "base.SLDASM"
    asm.write_bytes(b"")
    monkeypatch.setenv(swcom.SW_PID_ENV, "")

    def no_solidworks(*a, **k):
        pytest.fail("SolidWorks was touched with an empty pin")

    monkeypatch.setattr(export, "SolidWorks", no_solidworks)
    monkeypatch.setattr(sys, "argv", ["sw2urdf-extract", str(asm),
                                      "-o", str(tmp_path / "out")])
    assert extract.main() == 1
    err = capsys.readouterr().err.strip().splitlines()
    errors = [line for line in err if line.startswith("error:")]
    assert len(errors) == 1
    assert "set but empty" in errors[0] and "unset" in errors[0]
    assert "Traceback" not in "\n".join(err)


def test_editor_status_reports_the_empty_pin(monkeypatch):
    import subprocess

    from sw2robot.editor import core
    monkeypatch.setenv(swcom.SW_PID_ENV, "")

    class Ran:
        stdout = '"SLDWORKS.exe","1234"\n'

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Ran())
    monkeypatch.setattr(swcom, "SolidWorks", lambda *a, **k: pytest.fail(
        "attached to a SolidWorks with an empty pin"))
    st = core.sw_session_status()
    assert "set but empty" in st["pin_error"]
    assert st["attachable"] is False


@pytest.mark.parametrize("value", ["", "  ", "abc"])
def test_editor_status_reports_a_bad_pin_with_no_solidworks_running(
        monkeypatch, value):
    import subprocess

    from sw2robot.editor import core
    monkeypatch.setenv(swcom.SW_PID_ENV, value)

    class Ran:
        stdout = "INFO: No tasks are running which match the criteria.\n"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Ran())
    st = core.sw_session_status()
    assert st["running"] is False
    with pytest.raises(swcom.SolidWorksPinError) as refused:
        swcom.dedicated_pid()
    # the same line an extraction refuses with
    assert st["pin_error"] == str(refused.value)


@pytest.mark.parametrize("value", [None, "4242"])
def test_editor_status_has_no_pin_error_for_an_unset_or_good_pin(
        monkeypatch, value):
    import subprocess

    from sw2robot.editor import core
    if value is not None:
        monkeypatch.setenv(swcom.SW_PID_ENV, value)

    class Ran:
        stdout = "INFO: No tasks are running which match the criteria.\n"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Ran())
    st = core.sw_session_status()
    assert st["pin_error"] is None
    assert st["running"] is False


def test_start_prints_nothing_on_stdout_when_it_fails(monkeypatch, capsys):
    from sw2robot.exporter import swinstance

    def fail(**k):
        raise swcom.SolidWorksUnavailable("no licence")

    monkeypatch.setattr(swinstance, "launch_solidworks", fail)
    assert swinstance.main(["start"]) != 0
    out = capsys.readouterr()
    assert out.out == ""
    assert "error: no licence" in out.err
