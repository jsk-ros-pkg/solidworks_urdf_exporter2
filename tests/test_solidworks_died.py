"""A SolidWorks that dies mid-extract must stop the extract.

Seen on a real run: SolidWorks crashed inside the mirror mass check, the
check logged ``mirror check of <part> failed: com_error(-2147023170, 'The
remote procedure call failed.')`` and moved on, every later COM call failed
with "RPC server unavailable", and the extract still exited 0 with no meshes.
These pin the split: the HRESULTs that mean the process is gone stop the run
with a ``SolidWorksUnavailable``; any other COM error on one part is still
logged and skipped.

pywin32 is not installed off Windows, so :class:`FakeComError` stands in for
``pywintypes.com_error`` with the same shape: ``args == (hresult, text,
excepinfo, argerror)`` and an ``hresult`` attribute.
"""

import sys

import numpy as np
import pytest

from sw2robot.exporter import mirror
from sw2robot.exporter.swcom import SolidWorksUnavailable

RPC_S_CALL_FAILED = -2147023170           # what the real crash logged first
RPC_S_SERVER_UNAVAILABLE = -2147023174    # what every call after it got
DEAD = (RPC_S_CALL_FAILED, RPC_S_SERVER_UNAVAILABLE,
        -2147417848,                      # RPC_E_DISCONNECTED
        -2147417851)                      # RPC_E_SERVERFAULT
E_FAIL = -2147467259                      # an ordinary failed call


class FakeComError(Exception):
    """``pywintypes.com_error`` as pywin32 builds it."""

    def __init__(self, hresult, text="COM error"):
        super().__init__(hresult, text, None, None)
        self.hresult = hresult


def _component(link, path):
    from sw2robot.exporter.model import Component
    return Component(
        name=link + "-1", link_name=link, part_path=path,
        is_subassembly=False, world=np.eye(4), fixed=False, dof=None,
        sw_mass=1.0, sw_com=[0.0, 0.0, 0.0],
        sw_inertia=[0.1, 0.0, 0.0, 0.1, 0.0, 0.1])


class _App:
    """ISldWorks whose file-reference read raises ``error`` for every part."""

    def __init__(self, error=None):
        self.error = error

    def GetDocuments(self):
        return []

    def GetDocumentDependencies2(self, path, *_flags):
        if self.error is not None:
            raise self.error
        return None


# ------------------------------------------------------------- mirror pass

@pytest.mark.parametrize("hresult", DEAD)
def test_a_dead_solidworks_stops_the_mirror_check(monkeypatch, hresult):
    """The planner raising a dead-COM error ends the pass, naming the step
    and the part, instead of being logged and skipped."""
    def dies(app, path, doc_of):
        raise FakeComError(hresult, "The remote procedure call failed.")

    monkeypatch.setattr(mirror, "_plan_for_part", dies)
    comps = [_component("arm", "/cad/arm_mirror.SLDPRT"),
             _component("leg", "/cad/leg.SLDPRT")]
    with pytest.raises(SolidWorksUnavailable) as info:
        mirror.apply_mirror_mass_inheritance(_App(), comps)
    assert "mirror check" in str(info.value)
    assert "arm_mirror.SLDPRT" in str(info.value)


def test_a_dead_solidworks_is_not_mistaken_for_a_part_with_no_source():
    """The file-reference read swallowed every exception as "no mirror
    source", so after the crash each part quietly looked like an ordinary
    one.  A dead-COM error there must stop the pass too."""
    comps = [_component("arm", "/cad/arm_mirror.SLDPRT")]
    app = _App(FakeComError(RPC_S_SERVER_UNAVAILABLE,
                            "The RPC server is unavailable."))
    with pytest.raises(SolidWorksUnavailable):
        mirror.apply_mirror_mass_inheritance(app, comps)


def test_an_ordinary_com_error_on_one_part_is_still_skipped(monkeypatch,
                                                           capsys):
    """One part failing to open is that part's problem: log it, carry on,
    and still fix the next part."""
    plan = {"source": "/cad/src.SLDPRT", "reason": "no material on the copy",
            "wrong": {"mass": 38.0, "com": [0.0, 0.0, 0.0],
                      "inertia": (1.0, 0.0, 0.0, 1.0, 0.0, 1.0)},
            "mass": 0.25, "com": [0.0, 0.0, 0.0],
            "inertia": (0.01, 0.0, 0.0, 0.01, 0.0, 0.01)}

    def planner(app, path, doc_of):
        if path.endswith("broken.SLDPRT"):
            raise FakeComError(E_FAIL, "Unspecified error")
        return plan

    monkeypatch.setattr(mirror, "_plan_for_part", planner)
    broken = _component("broken", "/cad/broken.SLDPRT")
    good = _component("good", "/cad/good.SLDPRT")
    reports = mirror.apply_mirror_mass_inheritance(_App(), [broken, good])

    assert "mirror check of broken.SLDPRT failed" in capsys.readouterr().out
    assert [r["link"] for r in reports] == ["good"]
    assert good.sw_mass == pytest.approx(0.25)
    assert broken.sw_mass == pytest.approx(1.0)


def test_an_ordinary_error_reading_references_still_means_no_source():
    app = _App(FakeComError(E_FAIL, "Unspecified error"))
    comps = [_component("arm", "/cad/arm.SLDPRT")]
    assert mirror.apply_mirror_mass_inheritance(app, comps) == []


# ------------------------------------------------------------------- CLI

def _run_extract_cli(monkeypatch, fake_extract):
    from sw2robot.exporter import extract as extract_cli
    monkeypatch.setattr(extract_cli, "extract", fake_extract)
    monkeypatch.setattr(sys, "argv", ["sw2urdf-extract", "/cad/robot.SLDASM"])
    return extract_cli.main()


def test_extract_cli_exits_non_zero_when_solidworks_dies(monkeypatch,
                                                         capsys):
    """The real failure: the mirror pass hits a dead SolidWorks inside
    extract.  The CLI must return a failing status and say why."""
    def extract_that_hits_a_crash(*_args, **_kwargs):
        app = _App(FakeComError(RPC_S_CALL_FAILED,
                                "The remote procedure call failed."))
        mirror.apply_mirror_mass_inheritance(
            app, [_component("arm", "/cad/arm_mirror.SLDPRT")])
        return "/out/robot"

    status = _run_extract_cli(monkeypatch, extract_that_hits_a_crash)
    assert status == 1
    err = capsys.readouterr().err
    assert "SolidWorks stopped responding" in err
    assert "arm_mirror.SLDPRT" in err


def test_extract_cli_exits_zero_on_success(monkeypatch):
    assert _run_extract_cli(monkeypatch, lambda *a, **k: "/out/robot") == 0


# ------------------------------------------------------- shared predicate

def test_is_dead_com_error_reads_the_hresult_either_way():
    from sw2robot.exporter.swcom import is_dead_com_error

    for hresult in DEAD:
        assert is_dead_com_error(FakeComError(hresult))
        # a com_error rebuilt without the attribute still carries args[0]
        assert is_dead_com_error(Exception(hresult, "text", None, None))
    assert not is_dead_com_error(FakeComError(E_FAIL))
    assert not is_dead_com_error(RuntimeError("rpc unavailable"))
    assert not is_dead_com_error(ValueError())


class _Session:
    def __init__(self, app, pid=None):
        self.app = app
        self._pid = pid


class _LiveApp:
    Visible = False


class _DeadApp:
    @property
    def Visible(self):
        raise FakeComError(RPC_S_SERVER_UNAVAILABLE)


def test_checkpoint_stops_when_the_application_no_longer_answers(
        monkeypatch):
    """safe_call turns a dead call into None, so a crash inside one leaves
    no exception -- the stage checkpoint is what notices."""
    from sw2robot.exporter import swcom
    monkeypatch.setattr(swcom, "sldworks_pids", lambda: None)
    swcom.ensure_alive(_Session(_LiveApp()), "mesh export")
    with pytest.raises(swcom.SolidWorksDied, match="mesh export"):
        swcom.ensure_alive(_Session(_DeadApp()), "mesh export")


def test_checkpoint_stops_when_the_process_is_gone(monkeypatch):
    from sw2robot.exporter import swcom
    monkeypatch.setattr(swcom, "sldworks_pids", lambda: {111})
    swcom.ensure_alive(_Session(_LiveApp(), pid=111), "mirror check")
    with pytest.raises(swcom.SolidWorksDied, match="pid 222"):
        swcom.ensure_alive(_Session(_LiveApp(), pid=222), "mirror check")


# ------------------------------------------------------------- mesh export

def test_mesh_open_stops_on_a_dead_solidworks_and_skips_an_ordinary_error(
        monkeypatch, capsys):
    """Before, only RPC_E_DISCONNECTED was re-raised; "RPC server
    unavailable" -- what every call got after the real crash -- was logged as
    one part failing to open, for every part."""
    from sw2robot.exporter import mesh
    monkeypatch.setattr(mesh, "_crash_suspects", set())
    monkeypatch.setattr(mesh, "_recent_opens", [])

    def open_fails(error):
        def _open(*_args, **_kwargs):
            raise error
        return _open

    monkeypatch.setattr(mesh, "open_doc6",
                        open_fails(FakeComError(E_FAIL, "Unspecified error")))
    assert mesh._open_doc(object(), "/cad/odd.SLDPRT") is None
    assert "open failed for odd.SLDPRT" in capsys.readouterr().out

    monkeypatch.setattr(mesh, "open_doc6",
                        open_fails(FakeComError(RPC_S_SERVER_UNAVAILABLE)))
    with pytest.raises(SolidWorksUnavailable, match=r"leg\.SLDPRT"):
        mesh._open_doc(object(), "/cad/leg.SLDPRT")
