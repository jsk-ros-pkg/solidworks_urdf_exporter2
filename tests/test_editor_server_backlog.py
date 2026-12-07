"""The editor server queues the connections a page opens at once.

The editor page fetches about a hundred scripts together.  With
socketserver's default listen backlog of 5, Windows refuses every
connection past the fifth while the accept thread is busy, so on a loaded
machine a script such as i18n.js fails to load and the page comes up
without it.
"""

import socket

from sw2robot.editor import webserver


def test_server_queues_a_burst_of_connections_before_accepting():
    httpd, _ = webserver._bind_free_port(webserver._Handler, 0)
    port = httpd.server_address[1]
    clients = []
    try:
        # nothing accepts yet: every connection has to wait in the backlog
        for _ in range(64):
            c = socket.create_connection(("127.0.0.1", port), timeout=5)
            clients.append(c)
        assert len(clients) == 64
    finally:
        for c in clients:
            c.close()
        httpd.server_close()
