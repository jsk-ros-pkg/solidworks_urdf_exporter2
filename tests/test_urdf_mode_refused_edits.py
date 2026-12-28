"""A plain URDF says which edits it refuses before they are tried.

The server's edit table decides which edits URDF-input mode takes
(``edit_front.plain_urdf_refusal``); ``/api/info`` hands the refused ones to
the page as ``refused_edits`` so it greys their controls out with the reason.
Each listed edit must then be refused by its route with that same reason, and
an edit the overlay takes must not be listed.
"""

import json
import threading
import urllib.error
import urllib.request

import pytest

_URDF = """<robot name="two">
  <link name="base"><visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual></link>
  <link name="arm"><visual><geometry><box size="0.2 0.03 0.03"/></geometry></visual></link>
  <link name="plate"><visual><geometry><box size="0.05 0.05 0.01"/></geometry></visual></link>
  <joint name="shoulder" type="revolute"><parent link="base"/><child link="arm"/>
    <origin xyz="0 0 0.1"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="5" velocity="4"/></joint>
  <joint name="mount" type="fixed"><parent link="arm"/><child link="plate"/>
    <origin xyz="0.2 0 0"/></joint>
</robot>
"""

#: a valid request of each edit the issue lists as failing on a plain URDF
_BODIES = {
    "set_base": {"link": "arm"},
    "set_root_pose": {"rpy": [1.5707963, 0, 0]},
    "add_port": {"link": "arm", "name": "tool", "xyz": [0.2, 0, 0],
                 "rpy": [0, 0, 0]},
    "remove_port": {"name": "tool"},
    "set_exclude": {"names": ["plate"], "on": True},
    "set_material": {"link": "arm", "density": 2700},
}


def _free_port():
    import socket
    s = socket.socket()
    s.bind(("", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _get_json(base, path):
    with urllib.request.urlopen(base + path) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


@pytest.fixture
def server(tmp_path):
    from sw2robot.editor import webserver

    urdf = tmp_path / "two.urdf"
    urdf.write_text(_URDF, encoding="utf-8", newline="\n")
    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        _get_json(base, f"/api/open?path={urdf}")
        yield base
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


def test_info_lists_the_edits_a_plain_urdf_refuses(server):
    info = _get_json(server, "/api/info")
    assert info["mode"] == "urdf"
    refused = info["refused_edits"]
    assert set(_BODIES) <= set(refused)
    # edits the overlay takes stay usable
    for route in ("set_limits", "set_types", "set_mimic", "set_axis",
                  "set_physics", "set_color", "set_inertial", "rename",
                  "reset_names"):
        assert route not in refused


@pytest.mark.parametrize("route", sorted(_BODIES))
def test_a_listed_edit_is_refused_with_the_listed_reason(server, route):
    reason = _get_json(server, "/api/info")["refused_edits"][route]
    status, reply = _post(server, "/api/" + route, _BODIES[route])
    assert status == 400
    assert reply["error"] == reason

