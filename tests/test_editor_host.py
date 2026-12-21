"""Editor bind policy and launch URLs, without exposing a workstation."""
import errno
import sys
import webbrowser
from unittest.mock import Mock

import pytest

from sw2robot.editor import update, webserver


@pytest.mark.parametrize("args, address, browser", [
    ([], "127.0.0.1", "127.0.0.1"),
    (["--host", "0.0.0.0", "--port", "8090"], "0.0.0.0", "127.0.0.1"),
    (["--host=192.0.2.1", "--reclaim-port"], "192.0.2.1", "192.0.2.1"),
])
def test_positive_cli_bind_and_open(monkeypatch, capsys, args, address, browser):
    # Capture the request before socketserver or a local bind policy changes it.
    server = Mock()
    threads = Mock()
    monkeypatch.setattr(webserver, "_EditorServer", server)
    monkeypatch.setattr(webserver.threading, "Thread", threads)
    monkeypatch.setattr(webserver, "_preload_modules", Mock())
    monkeypatch.setattr(webserver, "_reap_orphaned_sw", Mock())
    monkeypatch.setattr(update, "reap_leftovers", Mock())
    monkeypatch.setattr(webserver, "BOUND_PORT", None)
    monkeypatch.setattr(webserver._Handler, "root_dir", None, raising=False)
    monkeypatch.setattr(sys, "argv", ["sw2robot-web", *args])
    import atexit
    import signal
    monkeypatch.setattr(signal, "signal", Mock())
    monkeypatch.setattr(atexit, "register", Mock())
    webserver.main()
    server.assert_called_once_with((address, 8090), webserver._Handler)
    url = f"http://{browser}:8090"
    assert f"open {url}" in capsys.readouterr().out
    threads.assert_called_with(target=webbrowser.open, args=(url,), daemon=True)


def test_negative_walk_keeps_requested_host(monkeypatch):
    server = Mock(side_effect=[OSError(errno.EADDRINUSE, "busy"), Mock()])
    monkeypatch.setattr(webserver, "_EditorServer", server)
    _, port = webserver._bind(webserver._Handler, 8090, False, False, host="192.0.2.1")
    assert port == 8091
    assert [c.args[0] for c in server.call_args_list] == [("192.0.2.1", p) for p in (8090, 8091)]


@pytest.mark.parametrize("host", ["", "bad host", "::1", "999.999.999.999"])
def test_abnormal_host(monkeypatch, host):
    server = Mock()
    monkeypatch.setattr(webserver, "_EditorServer", server)
    monkeypatch.setattr(sys, "argv", ["sw2robot-web", "--host", host, "--no-browser"])
    with pytest.raises(SystemExit, match="host") as error:
        webserver.main()
    assert error.value.code
    server.assert_not_called()


@pytest.mark.parametrize("explicit", [True, False])
def test_abnormal_unavailable_address_is_not_busy(monkeypatch, explicit):
    server = Mock(side_effect=OSError(errno.EADDRNOTAVAIL, "unavailable"))
    monkeypatch.setattr(webserver, "_EditorServer", server)
    with pytest.raises(ValueError, match=r"host.*192\.0\.2\.1"):
        webserver._bind(webserver._Handler, 8090, explicit, False, host="192.0.2.1")
    assert server.call_count == 1


def test_update_preserves_host(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["editor", "--host", "0.0.0.0", "--port=8090"])
    monkeypatch.setattr(webserver, "BOUND_PORT", 8091)
    assert update._relaunch_argv("editor") == [
        "editor", "--host", "0.0.0.0", "--no-browser", "--reclaim-port", "--port", "8091"]


@pytest.mark.skipif(sys.platform != "linux", reason="real wildcard listener on Linux only")
def test_linux_wildcard_listener():
    with webserver._bind_free_port(webserver._Handler, 0, host="0.0.0.0")[0] as server:
        assert server.socket.getsockname()[0] == "0.0.0.0"
