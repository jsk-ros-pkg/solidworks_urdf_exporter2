"""Without pywin32 every SolidWorks command refuses with the reason, not a traceback."""
import pytest

from sw2robot.exporter import pack, swcom, swinstance
from sw2robot.exporter.swcom import NO_COM, SolidWorks, SolidWorksUnavailable


@pytest.fixture
def no_com(monkeypatch):
    monkeypatch.setattr(swcom, "_HAVE_WIN32", False)
    monkeypatch.setattr(swcom, "pythoncom", None)
    monkeypatch.setattr(swcom, "win32com", None)
    monkeypatch.delenv(swcom.SW_PID_ENV, raising=False)


@pytest.mark.parametrize("kw", [{}, {"attach": True}, {"pid": 1234}])
def test_solidworks_refuses_without_com(no_com, kw):
    with pytest.raises(SolidWorksUnavailable, match="needs Windows"):
        SolidWorks(**kw)


@pytest.mark.parametrize("argv", [["list"], ["start"], ["stop", "1234"]])
def test_swinstance_refuses_without_com(no_com, capsys, argv):
    assert swinstance.main(argv) == 1
    assert NO_COM in capsys.readouterr().err


def test_pack_refuses_without_com(no_com, tmp_path, capsys):
    doc = tmp_path / "base.SLDASM"
    doc.write_bytes(b"")
    assert pack.main([str(doc), "-o", str(tmp_path / "out")]) == 1
    assert NO_COM in capsys.readouterr().err
