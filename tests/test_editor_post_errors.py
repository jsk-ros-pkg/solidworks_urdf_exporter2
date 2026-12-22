"""Every POST the editor's page can send gets an answer, also when it cannot be
done: a handler that raises on its way to the answer closes the connection, and
the page can only say "Failed to fetch"."""
import inspect
import json
import re
import shutil
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "fingertip"
# starts an update of the installed package
NOT_SENT = {"/api/update/apply"}
JOINT = "fingertip_back_1"


def _post_paths():
    from sw2robot.editor import webserver

    src = inspect.getsource(webserver._Handler.do_POST)
    return sorted((set(re.findall(r'"(/api/[a-z0-9_/]+)"', src))
                   | set(webserver.VARIANT_POSTS)) - NOT_SENT)


@pytest.fixture
def server(tmp_path):
    from sw2robot.editor import webserver
    from sw2robot.exporter.export import build

    pkg = tmp_path / "fingertip"
    shutil.copytree(EXAMPLE, pkg)
    yml = pkg / "fingertip.joints.yaml"
    build(str(pkg), config_path=str(yml), check_geometry=False)
    webserver._Handler.pkg_dir = str(pkg)
    webserver._Handler.urdf_rel = "urdf/fingertip.urdf"
    webserver._Handler.robot_name = "fingertip"
    webserver._Handler.root_dir = str(tmp_path)
    httpd, _ = webserver._bind_free_port(webserver._Handler, 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}", yml
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None
        webserver._history.pop(str(pkg), None)


def _post(base, path, data):
    """(status, body).  A connection closed without an answer raises."""
    req = urllib.request.Request(base + path, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_the_paths_are_found():
    paths = _post_paths()
    assert len(paths) > 30
    assert {"/api/set_limits", "/api/undo", "/api/configuration"} <= set(paths)


@pytest.mark.parametrize("data", [b"{}", b"{not json"], ids=["empty", "not json"])
def test_every_post_answers_a_body_it_cannot_use(server, data):
    base, _yml = server
    for path in _post_paths():
        status, _body = _post(base, path, data)
        assert status in (200, 400, 404, 409, 500), path


@pytest.mark.parametrize("path, body", [
    ("/api/set_limits", {"limits": [{"joint": JOINT, "lower": -0.1, "upper": 0.1}]}),
    ("/api/set_types", {"changes": [{"joint": JOINT, "type": "fixed"}]}),
    ("/api/set_physics", {"physics": [{"joint": JOINT, "effort": 1.0}]}),
])
def test_an_edit_refused_by_joints_yaml_says_why(server, path, body):
    base, yml = server
    held = yml.read_text(encoding="utf-8") + "masses:\n  no_such_link: 0.02\n"
    yml.write_text(held, encoding="utf-8")
    status, said = _post(base, path, json.dumps(body).encode())
    assert status == 400, said
    assert "no_such_link" in json.loads(said)["error"]
    assert yml.read_text(encoding="utf-8") == held
