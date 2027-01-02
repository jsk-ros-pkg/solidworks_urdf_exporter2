"""Closing the editor leaves its port free for the next one at once.

The page holds keep-alive connections; the server closes them on exit, and
the system keeps each closed connection in TIME_WAIT for 30-60 s.  The next
editor on that port must still bind it -- while a port another socket really
listens on is still refused when named and skipped when not.
"""

import os
import socket
import socketserver
import sys

import pytest

from sw2robot.editor import webserver


def _server_with_time_wait_connections(n=6):
    """Bind an editor server, accept ``n`` connections and close them from
    the server side first (as the editor does on exit), then close the
    server.  Returns the port, now with connections in TIME_WAIT."""
    httpd, port = webserver._bind(webserver._Handler, 0, explicit=True,
                                  reclaim_port=False)
    port = httpd.server_address[1]
    clients = []
    try:
        for _ in range(n):
            c = socket.create_connection(("127.0.0.1", port))
            clients.append(c)
            conn, _addr = httpd.socket.accept()
            conn.close()            # server closes first -> its TIME_WAIT
        for c in clients:
            c.recv(1)               # see the FIN, so the close completes
    finally:
        httpd.server_close()
        for c in clients:
            c.close()
    return port


@pytest.mark.skipif(os.name == "nt",
                    reason="SO_REUSEADDR stays off on Windows; it binds a "
                           "port in TIME_WAIT without it")
def test_named_port_is_bound_again_right_after_close():
    port = _server_with_time_wait_connections()
    httpd, bound = webserver._bind(webserver._Handler, port, explicit=True,
                                   reclaim_port=False)
    httpd.server_close()
    assert bound == port


@pytest.mark.skipif(os.name == "nt", reason="see above")
def test_unnamed_port_does_not_drift_after_close():
    port = _server_with_time_wait_connections()
    httpd, bound = webserver._bind(webserver._Handler, port, explicit=False,
                                   reclaim_port=False)
    httpd.server_close()
    assert bound == port


# Where another program may listen.  ``localhost`` leads to 127.0.0.1 and
# ::1; the wildcards take every address; 127.0.0.2 is another loopback
# address (Linux and Windows have all of 127.0.0.0/8, macOS only 127.0.0.1 by
# default).
_LISTEN_ON = [
    (socket.AF_INET, "", None),
    (socket.AF_INET, "127.0.0.1", None),
    (socket.AF_INET, "127.0.0.2", None),
    (socket.AF_INET6, "::1", None),
    (socket.AF_INET6, "::", 1),         # IPv6 only: takes ::1, not 127.0.0.1
]


def _listener(family, host, v6only, reuse):
    """A live listener of another program on ``host``, or a skip when the
    system has no such address."""
    if host == "127.0.0.2" and not sys.platform.startswith("linux"):
        pytest.skip("on macOS and Windows a wildcard socket may be bound "
                    "beside a listener on a loopback address localhost does "
                    "not lead to; only those it leads to are asked")
    try:
        s = socket.socket(family, socket.SOCK_STREAM)
    except OSError as e:
        pytest.skip(f"no {family!r} sockets here: {e!r}")
    try:
        if reuse:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if v6only is not None:
            s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, v6only)
        s.bind((host, 0))
    except OSError as e:
        s.close()
        pytest.skip(f"cannot listen on {host!r} here: {e!r}")
    s.listen(1)
    return s, s.getsockname()[1]


_listeners = pytest.mark.parametrize(
    "family,host,v6only", _LISTEN_ON,
    ids=[repr(h) for _f, h, _v in _LISTEN_ON])
_reuse = pytest.mark.parametrize("reuse", [False, True],
                                 ids=["plain", "SO_REUSEADDR"])


@_listeners
@_reuse
def test_live_listener_still_refused_when_named(family, host, v6only, reuse):
    held, port = _listener(family, host, v6only, reuse)
    try:
        with pytest.raises(webserver.PortInUse):
            httpd, _ = webserver._bind(webserver._Handler, port,
                                       explicit=True, reclaim_port=False)
            httpd.server_close()
    finally:
        held.close()


@_listeners
@_reuse
def test_live_listener_still_skipped_when_unnamed(family, host, v6only,
                                                  reuse):
    held, port = _listener(family, host, v6only, reuse)
    try:
        httpd, bound = webserver._bind(webserver._Handler, port,
                                       explicit=False, reclaim_port=False)
        httpd.server_close()
    finally:
        held.close()
    assert bound != port


@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0"])
def test_localhost_addresses_are_asked_before_the_bind(monkeypatch, host):
    """Every address localhost leads to, and the wildcards that take them,
    are asked, with the port, before the server's own bind."""
    asked = []
    ask = webserver._EditorServer._refuse_if_taken
    bind = socketserver.TCPServer.server_bind

    def record(self, family, host, port):
        asked.append((family, host, port))
        return ask(self, family, host, port)

    def own_bind(self):
        asked.append(("own", self.server_address))
        bind(self)

    monkeypatch.setattr(webserver._EditorServer, "_refuse_if_taken", record)
    monkeypatch.setattr(socketserver.TCPServer, "server_bind", own_bind)
    port = _server_with_time_wait_connections(n=0)
    asked.clear()
    try:
        httpd, _ = webserver._bind(webserver._Handler, port, explicit=True,
                                   reclaim_port=False, host=host)
    except webserver.PortInUse:
        pytest.skip("another program took the port just freed")
    httpd.server_close()
    assert asked == [
        (socket.AF_INET, "127.0.0.1", port),
        (socket.AF_INET, "0.0.0.0", port),
        (socket.AF_INET6, "::1", port),
        (socket.AF_INET6, "::", port),
        ("own", (host, port)),
    ]


def test_loopback_listener_refused_where_the_wildcard_bind_passes(
        monkeypatch):
    """macOS (BSD rules) binds the wildcard beside another program's
    listener on 127.0.0.1 when SO_REUSEADDR is set.  The editor must still
    refuse that port: localhost would answer from the other program.  The
    wildcard bind is made to pass here as it does there."""
    def bsd_wildcard_bind(self):
        pass                    # as on macOS: the wildcard bind passes

    held, port = _listener(socket.AF_INET, "127.0.0.1", None, reuse=False)
    monkeypatch.setattr(socketserver.TCPServer, "server_bind",
                        bsd_wildcard_bind)
    try:
        with pytest.raises(webserver.PortInUse, match=r"127\.0\.0\.1"):
            httpd, _ = webserver._bind(webserver._Handler, port,
                                       explicit=True, reclaim_port=False)
            httpd.server_close()
    finally:
        held.close()
