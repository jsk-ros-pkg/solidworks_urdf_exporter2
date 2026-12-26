"""Every request's body is read from the connection before it is answered.

The editor's server keeps connections alive (HTTP/1.1).  A body left unread
would be taken as the start of the next request on the same connection, so
the body is read in one place, before any route answers (``_take_body``),
and the routes ask it for the bytes.
"""
import http.client
import json
import re
import socket
import threading
from pathlib import Path
from unittest import mock

import pytest

from sw2robot.editor import update, webserver

EDITOR = Path(webserver.__file__).parent


@pytest.fixture()
def port(tmp_path):
    with socket.socket() as s:
        s.bind(("", 0))
        free = s.getsockname()[1]
    httpd, free = webserver._bind_free_port(webserver._Handler, free)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    webserver._Handler.pkg_dir = None
    with mock.patch.object(webserver, "_DATA_DIR", str(tmp_path)), \
            mock.patch.object(update, "start_update", lambda: {"started": False}):
        yield free
    httpd.shutdown()
    httpd.server_close()
    webserver._Handler.pkg_dir = None


def _history(conn):
    conn.request("GET", "/api/history")
    r = conn.getresponse()
    return r.status, r.read()


POSTS = sorted({*webserver.POST_CHANGES, *webserver.POST_READS,
                "/api/no_such_route"})


@pytest.mark.parametrize("path", POSTS)
def test_the_next_request_on_the_connection_is_answered(port, path):
    fresh = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    expected = _history(fresh)
    fresh.close()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        conn.request("POST", path, body=b"{}",
                     headers={"Content-Type": "application/json"})
        conn.getresponse().read()
        assert _history(conn) == expected
    finally:
        conn.close()


def test_a_get_with_a_body_leaves_the_connection_clean(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        conn.request("GET", "/api/history", body=b'{"a": 1}')
        first = conn.getresponse()
        first.read()
        assert _history(conn)[0] == first.status
    finally:
        conn.close()


def _raw(port, head):
    with socket.create_connection(("127.0.0.1", port), timeout=20) as s:
        s.sendall(head)
        data = b""
        while chunk := s.recv(65536):
            data += chunk
    return data


@pytest.mark.parametrize("length", ["-1", "abc", str(10 ** 12)])
def test_a_bad_content_length_is_refused_and_closed(port, length):
    data = _raw(port, (f"POST /api/undo HTTP/1.1\r\nHost: x\r\n"
                       f"Content-Length: {length}\r\n\r\n{{}}").encode())
    status = int(data.split()[1])
    assert status in (400, 413)
    assert b"Connection: close" in data
    assert "error" in json.loads(data.split(b"\r\n\r\n", 1)[1])


def test_a_chunked_body_is_refused_and_closed(port):
    data = _raw(port, b"POST /api/undo HTTP/1.1\r\nHost: x\r\n"
                      b"Transfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n")
    assert int(data.split()[1]) == 411
    assert b"Connection: close" in data


def test_only_the_one_place_reads_the_connection():
    readers = []
    for f in EDITOR.rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        for m in re.finditer(r"\brfile\b|[\"']Content-Length[\"']\s*,\s*0", text):
            readers.append(f"{f.name}:{text.count(chr(10), 0, m.start()) + 1}")
    assert len(readers) == 1 and readers[0].startswith("webserver.py:"), readers
