"""Every edit request answers, writes and records undo steps as recorded.

The edit handlers of the editor share one front (server/edit_front.py): it
reads the body, refuses without a package or joints.yaml, saves through
edit_package and turns the result into the reply.  Moving the handlers onto
it was to change nothing, so this test replays, for each handler and for a
CAD package and a plain URDF, a good edit, a request without a package,
without joints.yaml, with an unknown name, with a malformed body and an edit
the build refuses, and compares the status, the reply, the bytes of
joints.yaml and of the URDF-mode sidecar, and the undo depth with what the
code answered before the move (tests/golden/edit_front_replies.json).

Set SW2ROBOT_RECORD_EDIT_FRONT=1 to record the file again.
"""
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import mate_graphs as mg
import pytest

from sw2robot.editor import webserver
from sw2robot.editor.server import commit

GOLDEN = Path(__file__).parent / "golden" / "edit_front_replies.json"
RECORD = bool(os.environ.get("SW2ROBOT_RECORD_EDIT_FRONT"))
K = "{K}"        # a lever's link
K2 = "{K2}"      # the other lever's link
J = "{J}"        # the joint of K
J2 = "{J2}"      # the joint of K2

GOOD = {
    "set_limits": {"limits": [{"child": K, "lower": -0.5, "upper": 0.5}]},
    "set_physics": {"physics": [{"child": K, "effort": 3.0}]},
    "set_axis": {"joints": [J]},
    "set_types": {"changes": [{"child": K, "name": J, "type": "fixed"}]},
    "set_mimic": {"changes": [{"child": K2, "master": J,
                               "multiplier": 1.0, "offset": 0.0}]},
    "redetect_couplings": {},
    "set_joint_reviewed": {"link": K},
    "set_exclude": {"name": K},
    "set_material": {"link": K, "density": 2000},
    "set_masses": {"link": K, "mass": 0.5},
    "set_link_inertial": {"link": K, "inertial": {"mass": 0.5}},
    "set_mass_reviewed": {"link": K},
    "set_mass_only": {"link": K},
    "set_frame_only": {"link": K},
    "set_mirror_limb": {"link": K, "prefix": "m_"},
    "set_color": {"link": K, "color": "#ff0000"},
    "set_inertial": {"link": K, "mass": 0.5},
    "set_base": {"link": K},
    "set_root_pose": {"xyz": [0, 0, 0.1], "zdir": [0, 0, 1]},
    "set_sw2urdf_mode": {"mode": "off"},
    "rename": {"kind": "link", "old": K, "new": "arm_renamed"},
    "add_port": {"link": K, "xyz": [0, 0, 0.01], "zdir": [0, 0, 1],
                 "name": "tip"},
    "remove_port": {"name": "tip"},
    "reset_names": {},
    "set_collision": {"link": K, "entry": {"mode": "none"}},
}
# done before each case of an edit (the port remove_port drops, the name
# reset_names resets); "_bare" in a body of OWN leaves it out
SETUP = {
    "remove_port": ("add_port", GOOD["add_port"]),
    "reset_names": ("rename", {"kind": "joint", "old": J,
                               "new": "joint_renamed"}),
}
# the refusals (and answers) of an edit's own, beside CASES
OWN = {
    "set_root_pose": {
        "absolute": {"absolute": {"rpy": [0, 0, 1.0], "xyz": [0, 0, 0.2]}},
        "rpy": {"rpy": [0, 0, 1.5707963]},
    },
    "set_sw2urdf_mode": {
        "bad_mode": {"mode": "bogus"},
        "compat_without_payload": {"mode": "sw2urdf_compat"},
    },
    "rename": {
        "bad_kind": {"kind": "plate", "old": K, "new": "a"},
        "no_old": {"kind": "link", "new": "a"},
        "invalid_name": {"kind": "link", "old": K, "new": "1bad"},
        "taken_name": {"kind": "link", "old": K, "new": K2},
        "same_name": {"kind": "link", "old": K, "new": K},
        "reset": {"kind": "link", "old": K, "new": ""},
        "joint": {"kind": "joint", "old": J, "new": "joint_renamed"},
    },
    "add_port": {
        "bad_xyz": {"link": K, "xyz": [0, "a", 0]},
        "bad_rpy": {"link": K, "rpy": [0, 0]},
        "bad_zdir": {"link": K, "zdir": [0, 0, "inf"]},
        "bad_name": {"link": K, "name": "1tip"},
        "bad_joint_name": {"link": K, "joint_name": "a b"},
        "rpy": {"link": K, "rpy": [0, 0, 1.0]},
    },
    "remove_port": {"absent": {"name": "nope"}},
    "reset_names": {"nothing_to_reset": {"_bare": True}},
    "set_collision": {
        "bad_entry": {"link": K, "entry": {"mode": "bogus"}},
        "unchanged": {"link": K, "entry": None},
        "labelled": {"link": K, "entry": {"mode": "none"},
                     "label": "my label"},
    },
    "set_base": {"no_link": {}},
}
CASES = ("good", "no_package", "no_yaml", "unknown", "malformed", "refused")


def _fill(obj, names):
    if isinstance(obj, dict):
        return {k: _fill(v, names) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_fill(v, names) for v in obj]
    if isinstance(obj, str):
        return names.get(obj, obj)
    return obj


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The levers package built from its joints.yaml, and a plain URDF copy."""
    root = tmp_path_factory.mktemp("front")
    cad = root / "levers"
    with contextlib.redirect_stdout(io.StringIO()):
        mg.build(mg.levers(), str(cad))
        commit._rebuild(str(cad), str(cad / "levers.joints.yaml"))
    urdf = root / "plain"
    (urdf / "urdf").mkdir(parents=True)
    shutil.copy2(cad / "urdf" / "levers.urdf", urdf / "urdf" / "levers.urdf")
    shutil.copytree(cad / "meshes", urdf / "meshes")
    return {"cad": cad, "urdf": urdf}


@pytest.fixture(scope="module")
def base():
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    httpd, port = webserver._bind_free_port(webserver._Handler, port)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    with mock.patch.object(webserver, "_preconvert_meshes", lambda _p: None):
        yield f"http://127.0.0.1:{port}"
    httpd.shutdown()
    httpd.server_close()
    webserver._um["state"] = None
    webserver._Handler.pkg_dir = None


def _get(base, path):
    with urllib.request.urlopen(base + path) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(base, path, data):
    req = urllib.request.Request(base + path, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


def _digest(paths, pkg):
    """A short hash of each file's bytes, the package's own path left out
    (the sidecar names the URDF it overlays, below it with the separators of
    the system)."""
    out = {}
    for p in sorted(paths):
        data = p.read_bytes()
        for where in {str(pkg), str(pkg).replace(os.sep, "/"),
                      json.dumps(str(pkg))[1:-1]}:
            data = data.replace(where.encode("utf-8"), b"<pkg>")
        data = re.sub(rb'<pkg>[^"]*', lambda m: m.group(0).replace(
            b"\\\\", b"/"), data)
        out[p.name] = hashlib.sha256(data).hexdigest()[:16]
    return out


def _names(pkg):
    root = ET.parse(pkg / "urdf" / "levers.urdf").getroot()
    joints = [j for j in root.findall("joint") if j.get("type") == "revolute"]
    return {K: joints[0].find("child").get("link"), J: joints[0].get("name"),
            K2: joints[1].find("child").get("link"), J2: joints[1].get("name")}


def _refusing_build(yml):
    """The editor's rebuild, refusing any joints.yaml but the one it starts
    with."""
    real = commit._rebuild
    first = Path(yml).read_bytes() if Path(yml).exists() else None

    def rebuild(pkg_dir, path):
        if Path(path).read_bytes() != first:
            raise ValueError("the build refuses this joints.yaml")
        return real(pkg_dir, path)
    return rebuild


def _run(base, built, tmp_path, mode, handler, case):
    own = OWN.get(handler, {}).get(case)
    pkg = tmp_path / f"{mode}_{case}"
    shutil.copytree(built[mode], pkg)
    yml = pkg / "levers.joints.yaml"
    if case == "no_yaml" and yml.exists():
        yml.unlink()
    webserver._history.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        _get(base, "/api/open?path="
             + urllib.parse.quote(str(pkg / "urdf" / "levers.urdf")))
    names = _names(pkg)
    if handler in SETUP and not (own or {}).get("_bare"):
        path, setup = SETUP[handler]
        with contextlib.redirect_stdout(io.StringIO()):
            _post(base, f"/api/{path}", json.dumps(_fill(setup, names))
                  .encode())
    body = _fill(GOOD[handler] if own is None else own, names)
    body.pop("_bare", None)
    if case == "unknown":
        body = _fill(GOOD[handler], dict.fromkeys(names, "nothing"))
    data = b"{not json" if case == "malformed" else json.dumps(body).encode()
    if case == "no_package":
        webserver._Handler.pkg_dir = None
    patch = (mock.patch.object(commit, "_rebuild", _refusing_build(yml))
             if case == "refused" else contextlib.nullcontext())
    with patch, contextlib.redirect_stdout(io.StringIO()):
        status, text = _post(base, f"/api/{handler}", data)
    try:
        reply = json.loads(text.replace(str(pkg), "<pkg>"))
    except ValueError:
        reply = text
    webserver._Handler.pkg_dir = str(pkg)
    undo = len(_get(base, "/api/history")["undo"])
    return {"status": status, "reply": reply,
            "joints_yaml": _digest([yml] if yml.exists() else [], pkg),
            "sidecar": _digest(pkg.rglob("*.sw2robot.json"), pkg),
            "undo": undo}


@pytest.mark.parametrize("mode", ["cad", "urdf"])
@pytest.mark.parametrize("handler", sorted(GOOD))
def test_an_edit_answers_as_recorded(base, built, tmp_path, mode, handler):
    cases = (*CASES, *OWN.get(handler, ()))
    got = {case: _run(base, built, tmp_path, mode, handler, case)
           for case in cases}
    key = f"{mode} {handler}"
    golden = json.loads(GOLDEN.read_text("utf-8")) if GOLDEN.exists() else {}
    if RECORD:
        golden[key] = got
        GOLDEN.parent.mkdir(exist_ok=True)
        with open(GOLDEN, "w", encoding="utf-8", newline="\n") as f:
            json.dump(dict(sorted(golden.items())), f, indent=1,
                      sort_keys=True, ensure_ascii=False)
            f.write("\n")
        return
    assert key in golden, f"{key} was not recorded"
    assert set(got) == set(golden[key]), key
    for case in cases:
        assert got[case] == golden[key][case], (key, case)


def _run_steps(base, built, tmp_path, mode, steps):
    """The parity cases of test_joint_edit_parity.py, replayed on one kind
    of package: each step's status and reply, then the bytes of joints.yaml
    and the sidecar and the undo depth."""
    import test_joint_edit_parity as parity
    pkg = tmp_path / mode
    shutil.copytree(built[mode], pkg)
    yml = pkg / "levers.joints.yaml"
    webserver._history.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        _get(base, "/api/open?path="
             + urllib.parse.quote(str(pkg / "urdf" / "levers.urdf")))
    root = ET.parse(pkg / "urdf" / "levers.urdf").getroot()
    js = [j for j in root.findall("joint") if j.get("type") == "revolute"]
    names = {parity.A: js[0].find("child").get("link"),
             parity.JA: js[0].get("name"),
             parity.B: js[1].find("child").get("link"),
             parity.JB: js[1].get("name")}
    back = {v: k for k, v in names.items()}
    replies = []
    for route, body in steps:
        with contextlib.redirect_stdout(io.StringIO()):
            status, text = _post(base, f"/api/{route}",
                                 json.dumps(_fill(body, names)).encode())
        reply = json.loads(text.replace(str(pkg), "<pkg>"))
        replies.append([status, _fill(reply, back)])
    return {"replies": replies,
            "joints_yaml": _digest([yml] if yml.exists() else [], pkg),
            "sidecar": _digest(pkg.rglob("*.sw2robot.json"), pkg),
            "undo": len(_get(base, "/api/history")["undo"])}


def _parity_cases():
    import test_joint_edit_parity as parity
    return sorted(parity.CASES)


@pytest.mark.parametrize("mode", ["cad", "urdf"])
@pytest.mark.parametrize("case", _parity_cases())
def test_a_joint_edit_sequence_answers_as_recorded(base, built, tmp_path,
                                                   mode, case):
    import test_joint_edit_parity as parity
    got = _run_steps(base, built, tmp_path, mode, parity.CASES[case])
    key = f"{mode} steps: {case}"
    golden = json.loads(GOLDEN.read_text("utf-8")) if GOLDEN.exists() else {}
    if RECORD:
        golden[key] = got
        with open(GOLDEN, "w", encoding="utf-8", newline="\n") as f:
            json.dump(dict(sorted(golden.items())), f, indent=1,
                      sort_keys=True, ensure_ascii=False)
            f.write("\n")
        return
    assert key in golden, f"{key} was not recorded"
    assert got == golden[key], key
