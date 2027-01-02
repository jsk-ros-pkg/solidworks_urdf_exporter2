"""Editor bind policy and launch URLs, without exposing a workstation."""
import atexit
import errno
import http.client
import os
import signal
import sys
import webbrowser
import zipfile
from unittest.mock import Mock

import pytest

from sw2robot.editor import update, webserver


@pytest.mark.parametrize("args, address, browser", [
    ([], "127.0.0.1", "localhost"),
    (["--host", "localhost"], "127.0.0.1", "localhost"),
    (["--host", "LOCALHOST"], "127.0.0.1", "localhost"),
    (["--host", "0.0.0.0", "--port", "8090"], "0.0.0.0", "localhost"),
    (["--host=192.0.2.1", "--reclaim-port"], "192.0.2.1", "192.0.2.1"),
])
@pytest.mark.parametrize("by_environment", [False, True])
def test_positive_cli_bind_and_open(monkeypatch, capsys, args, address, browser,
                                    by_environment):
    monkeypatch.delenv(webserver.HOST_ENV, raising=False)
    if by_environment:
        # the option wins; without one the environment says where to listen
        monkeypatch.setenv(webserver.HOST_ENV, "192.0.2.7")
        if not args:
            address = browser = "192.0.2.7"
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
    monkeypatch.setattr(signal, "signal", Mock())
    monkeypatch.setattr(atexit, "register", Mock())
    webserver.main()
    server.assert_called_once_with((address, 8090), webserver._Handler)
    url = f"http://{browser}:8090"
    output = capsys.readouterr().out
    assert f"open {url}" in output
    assert (f"listening on {address}:8090" in output) == (address != "127.0.0.1")
    threads.assert_called_with(target=webbrowser.open, args=(url,), daemon=True)


def test_launch_script_without_host_uses_listener_address(monkeypatch, tmp_path):
    monkeypatch.setattr(webserver._Handler, "pkg_dir", str(tmp_path))
    monkeypatch.setattr(webserver._Handler, "robot_name", "boxbot")
    with webserver._bind_free_port(webserver._Handler, 0)[0] as server:
        ip, port = server.socket.getsockname()
        assert ip == "127.0.0.1"
        client = http.client.HTTPConnection(ip, port, timeout=5)
        try:
            client.putrequest("GET", "/api/launch_it.sh", skip_host=True)
            client.endheaders()
            server.handle_request()
            response = client.getresponse()
            assert response.status == 200
            assert f'ZIP_URL="http://{ip}:{port}/api/export/zip?' in response.read().decode()
        finally:
            client.close()


def test_negative_walk_keeps_requested_host(monkeypatch):
    server = Mock(side_effect=[OSError(errno.EADDRINUSE, "busy"), Mock()])
    monkeypatch.setattr(webserver, "_EditorServer", server)
    _, port = webserver._bind(webserver._Handler, 8090, False, False, host="192.0.2.1")
    assert port == 8091
    assert [c.args[0] for c in server.call_args_list] == [("192.0.2.1", p) for p in (8090, 8091)]


@pytest.mark.parametrize("host", ["", "bad host", "::1", "999.999.999.999",
                                  "224.0.0.1", "255.255.255.255"])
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


@pytest.mark.parametrize("args, passed", [
    ([], ["--host", "0.0.0.0"]),
    (["--host=192.0.2.1"], ["--host=192.0.2.1"]),
])
def test_update_passes_the_host_of_the_environment(monkeypatch, args, passed):
    monkeypatch.setenv(webserver.HOST_ENV, "0.0.0.0")
    monkeypatch.setattr(sys, "argv", ["editor", *args])
    monkeypatch.setattr(webserver, "BOUND_PORT", 8091)
    assert update._relaunch_argv("editor") == [
        "editor", *passed, "--no-browser", "--reclaim-port", "--port", "8091"]


def test_an_address_of_its_own_does_not_ask_localhost(monkeypatch):
    # 127.0.0.1 stands for a network address: a listener on localhost does
    # not take its port, so it must not be asked
    asked = Mock()
    monkeypatch.setattr(webserver, "LOCALHOST_HOSTS", ())
    monkeypatch.setattr(webserver._EditorServer, "_refuse_if_taken", asked)
    with webserver._EditorServer(("127.0.0.1", 0), webserver._Handler) as server:
        port = server.server_address[1]
    webserver._EditorServer(("127.0.0.1", port), webserver._Handler).server_close()
    asked.assert_not_called()


def test_update_preserves_host(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["editor", "--host", "0.0.0.0", "--port=8090"])
    monkeypatch.setattr(webserver, "BOUND_PORT", 8091)
    assert update._relaunch_argv("editor") == [
        "editor", "--host", "0.0.0.0", "--no-browser", "--reclaim-port", "--port", "8091"]


def test_mac_relaunch_passes_host_to_open(tmp_path, monkeypatch):
    bundle = tmp_path / "Editor.app"
    bundle.mkdir()
    archive = tmp_path / "new.zip"
    with zipfile.ZipFile(archive, "w") as package:
        package.writestr("Editor.app/Contents/Info.plist", "example")
    launch = Mock()
    monkeypatch.setattr(update, "_popen_detached", launch)
    monkeypatch.setattr(sys, "argv", ["editor", "--host=192.0.2.1"])
    monkeypatch.setattr(webserver, "BOUND_PORT", 8092)
    update._swap_app_and_relaunch(archive, str(bundle))
    launch.assert_called_once_with(["open", "-n", str(bundle), "--args", "--host=192.0.2.1",
                                    "--no-browser", "--reclaim-port", "--port", "8092"])


@pytest.mark.skipif(sys.platform != "linux" or not os.getenv("CI"),
                    reason="real wildcard listener only in Linux CI")
def test_linux_wildcard_listener():
    with webserver._bind_free_port(webserver._Handler, 0, host="0.0.0.0")[0] as server:
        assert server.socket.getsockname()[0] == "0.0.0.0"
