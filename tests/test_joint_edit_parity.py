"""A joint edit means the same on a CAD package and on its plain URDF.

The five joint edits that both kinds of package take (set_limits,
set_physics, set_types, set_mimic, set_axis) are saved two ways: to
joints.yaml and a rebuild, or to the overlay of a plain URDF.  What a request
means -- which joint an item names, what a field not sent keeps, which type
a range gives, which item is missed or refused -- is decided once
(server/joint_edits.py).  This test sends the same requests to a CAD package
and to its built URDF opened as a plain URDF, and compares the robots they
then serve and what the replies call applied and missed.

Where the two still differ, the case is in :data:`DIFFERS` with what each
side does; the test fails when a listed case no longer differs, so a fix
must take it off the list.
"""
import contextlib
import io
import json
import shutil
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from unittest import mock

import mate_graphs as mg
import pytest

from sw2robot.editor import webserver
from sw2robot.editor.server import commit

A, B = "{A}", "{B}"        # the two lever links (children of the joints)
JA, JB = "{JA}", "{JB}"    # their joints

TYPES = ("revolute", "continuous", "prismatic", "fixed", "planar",
         "floating", "mass_only")


def _types(t, child=A):
    return ("set_types", {"changes": [{"child": child, "name": JA,
                                       "type": t}]})


#: name -> the requests, in order; the robot after the last and the replies
#: of every request are compared.
CASES = {
    "limits good": [("set_limits", {"limits": [
        {"child": A, "lower": -0.5, "upper": 0.25}]})],
    "limits one unknown": [("set_limits", {"limits": [
        {"child": A, "lower": -0.5, "upper": 0.5},
        {"child": "nothing", "lower": -1, "upper": 1}]})],
    "limits lower not sent": [("set_limits", {"limits": [
        {"child": A, "upper": 0.3}]})],
    "limits continuous and back": [
        ("set_limits", {"limits": [{"child": A, "continuous": True}]}),
        ("set_limits", {"limits": [{"child": A, "lower": -1, "upper": 1}]})],
    "limits sweep on continuous": [
        ("set_limits", {"limits": [{"child": A, "continuous": True}]}),
        ("set_limits", {"sweep": True, "limits": [
            {"child": A, "lower": -1, "upper": 1}]})],
    "limits on fixed": [_types("fixed"), ("set_limits", {"limits": [
        {"child": A, "lower": -1, "upper": 1}]})],
    "physics good": [("set_physics", {"physics": [
        {"child": A, "effort": 3.0, "velocity": 2.0, "damping": 0.1,
         "friction": 0.2, "soft_lower_limit": -0.4, "soft_upper_limit": 0.4,
         "k_position": 1.0, "k_velocity": 2.0, "cal_rising": 0.1}]})],
    "physics one unknown": [("set_physics", {"physics": [
        {"child": A, "damping": 0.3}, {"child": "nothing", "damping": 1}]})],
    "physics field not sent and cleared": [
        ("set_physics", {"physics": [{"child": A, "damping": 0.1,
                                      "friction": 0.2}]}),
        ("set_physics", {"physics": [{"child": A, "damping": None}]})],
    "physics on fixed": [_types("fixed"), ("set_physics", {"physics": [
        {"child": A, "damping": 0.1}]})],
    **{f"types {t}": [_types(t)] for t in TYPES},
    "types one unknown": [("set_types", {"changes": [
        {"child": A, "name": JA, "type": "prismatic"},
        {"child": "nothing", "name": "nothing", "type": "fixed"}]})],
    "types not an editor type": [_types("weld")],
    "types back to revolute": [_types("fixed"), _types("revolute")],
    "mimic good": [("set_mimic", {"changes": [
        {"child": B, "master": JA, "multiplier": 2.0, "offset": 0.1}]})],
    "mimic multiplier not sent": [("set_mimic", {"changes": [
        {"child": B, "master": JA}]})],
    "mimic one unknown": [("set_mimic", {"changes": [
        {"child": B, "master": JA},
        {"child": "nothing", "master": JA}]})],
    "mimic cleared": [
        ("set_mimic", {"changes": [{"child": B, "master": JA}]}),
        ("set_mimic", {"changes": [{"child": B, "clear": True}]})],
    "mimic ring": [
        ("set_mimic", {"changes": [{"child": B, "master": JA}]}),
        ("set_mimic", {"changes": [{"child": A, "master": JB}]})],
    "mimic of a fixed master": [_types("fixed"), ("set_mimic", {
        "changes": [{"child": B, "master": JA}]})],
    "mimic on a fixed follower": [_types("fixed"), ("set_mimic", {
        "changes": [{"child": A, "master": JB}]})],
    "mimic of a floating master": [_types("floating"), ("set_mimic", {
        "changes": [{"child": B, "master": JA}]})],
    "axis good": [("set_axis", {"joints": [JA]})],
    "axis twice": [("set_axis", {"joints": [JA]}),
                   ("set_axis", {"joints": [JA]})],
    "axis one unknown": [("set_axis", {"joints": [JA, "nothing"]})],
    "axis of a follower and its master": [
        ("set_limits", {"limits": [{"child": A, "lower": -0.5,
                                    "upper": 0.25}]}),
        ("set_mimic", {"changes": [{"child": B, "master": JA,
                                    "multiplier": 2.0, "offset": 0.1}]}),
        ("set_axis", {"joints": [JA, JB]})],
    "axis of fixed": [_types("fixed"), ("set_axis", {"joints": [JA]})],
    "axis of planar": [_types("planar"), ("set_axis", {"joints": [JA]})],
}

#: name -> a mimic set and flips of its joints; each must leave the
#: follower's real turn as it was, on both kinds of package.
FLIPS = {f"axis of the {what} of a mimic": [
        ("set_mimic", {"changes": [{"child": B, "master": JA,
                                    "multiplier": 0.5, "offset": 0.1}]}),
        *[("set_axis", {"joints": js}) for js in flips]]
       for what, flips in (("master", [[JA]]), ("follower", [[JB]]),
                           ("master twice", [[JA], [JA]]),
                           ("master then follower", [[JA], [JB]]),
                           ("follower then master", [[JB], [JA]]),
                           ("follower and master", [[JB, JA]]))}

#: case -> where the two kinds of package differ today: ``replies`` (each
#: side's ``[status, applied, missed]`` per step) and, per joint (by its
#: child), ``field: [CAD, plain URDF]``.  A strict list: a case that differs
#: otherwise, or no longer, fails the test.
#:
#: - set_types answers by joint name on a CAD package and by child link on
#:   a plain URDF (the page reads both).
#: - a fixed joint keeps its ``<axis>`` in the CAD build; the overlay's
#:   writer drops it (a writer difference, not one of the edit).
DIFFERS = {'axis of fixed': {'replies': {'cad': [[200, ['{JA}'], []],
                                       [200, [], ['{JA}']]],
                               'urdf': [[200, ['{A}'], []],
                                        [200, [], ['{JA}']]]},
                   '{A}': {'axis': [{'xyz': [0.0, 0.0, 1.0]}, None]}},
 'axis of planar': {'replies': {'cad': [[200, ['{JA}'], []],
                                        [200, ['{JA}'], []]],
                                'urdf': [[200, ['{A}'], []],
                                         [200, ['{JA}'], []]]}},
 'limits on fixed': {'replies': {'cad': [[200, ['{JA}'], []],
                                         [409, [], []]],
                                 'urdf': [[200, ['{A}'], []],
                                          [409, [], []]]},
                     '{A}': {'axis': [{'xyz': [0.0, 0.0, 1.0]}, None]}},
 'mimic of a fixed master': {'replies': {'cad': [[200, ['{JA}'], []],
                                                 [200, [], ['{B}']]],
                                         'urdf': [[200, ['{A}'], []],
                                                  [200, [], ['{B}']]]},
                             '{A}': {'axis': [{'xyz': [0.0, 0.0, 1.0]},
                                              None]}},
 'mimic of a floating master': {'replies': {'cad': [[200, ['{JA}'], []],
                                                    [200, [], ['{B}']]],
                                            'urdf': [[200, ['{A}'], []],
                                                     [200, [], ['{B}']]]}},
 'mimic on a fixed follower': {'replies': {'cad': [[200, ['{JA}'], []],
                                                   [200, [], ['{A}']]],
                                           'urdf': [[200, ['{A}'], []],
                                                    [200, [], ['{A}']]]},
                               '{A}': {'axis': [{'xyz': [0.0, 0.0, 1.0]},
                                                None]}},
 'physics on fixed': {'replies': {'cad': [[200, ['{JA}'], []],
                                          [409, [], []]],
                                  'urdf': [[200, ['{A}'], []],
                                           [409, [], []]]},
                      '{A}': {'axis': [{'xyz': [0.0, 0.0, 1.0]}, None]}},
 'types back to revolute': {'replies': {'cad': [[200, ['{JA}'], []],
                                                [200, ['{JA}'], []]],
                                        'urdf': [[200, ['{A}'], []],
                                                 [200, ['{A}'], []]]}},
 'types continuous': {'replies': {'cad': [[200, ['{JA}'], []]],
                                  'urdf': [[200, ['{A}'], []]]}},
 'types fixed': {'replies': {'cad': [[200, ['{JA}'], []]],
                             'urdf': [[200, ['{A}'], []]]},
                 '{A}': {'axis': [{'xyz': [0.0, 0.0, 1.0]}, None]}},
 'types floating': {'replies': {'cad': [[200, ['{JA}'], []]],
                                'urdf': [[200, ['{A}'], []]]}},
 'types mass_only': {'replies': {'cad': [[200, ['{JA}'], []]],
                                 'urdf': [[200, ['{A}'], []]]},
                     '{A}': {'axis': [{'xyz': [0.0, 0.0, 1.0]}, None]}},
 'types not an editor type': {'replies': {'cad': [[200, [], ['{JA}']]],
                                          'urdf': [[200, [], ['{A}']]]}},
 'types one unknown': {'replies': {'cad': [[200, ['{JA}'], ['nothing']]],
                                   'urdf': [[200, ['{A}'], ['nothing']]]}},
 'types planar': {'replies': {'cad': [[200, ['{JA}'], []]],
                              'urdf': [[200, ['{A}'], []]]}},
 'types prismatic': {'replies': {'cad': [[200, ['{JA}'], []]],
                                 'urdf': [[200, ['{A}'], []]]}},
 'types revolute': {'replies': {'cad': [[200, ['{JA}'], []]],
                                'urdf': [[200, ['{A}'], []]]}}}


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
    root = tmp_path_factory.mktemp("parity")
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


def _post(base, path, body):
    req = urllib.request.Request(base + path, method="POST",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _joints(pkg):
    """``{child link: what the served joint is}``."""
    path, _rel = webserver._um_live_urdf(str(pkg), "urdf/levers.urdf")
    root = ET.parse(path).getroot()
    out = {}
    for j in root.findall("joint"):
        row = {"type": j.get("type")}
        for tag in ("limit", "dynamics", "safety_controller", "calibration",
                    "axis"):
            el = j.find(tag)
            row[tag] = None if el is None else {
                k: [round(float(x), 5) for x in v.split()]
                for k, v in sorted(el.attrib.items())}
        m = j.find("mimic")
        row["mimic"] = None if m is None else {
            "joint": m.get("joint"),
            "multiplier": round(float(m.get("multiplier", "1")), 5),
            "offset": round(float(m.get("offset", "0")), 5)}
        out[j.find("child").get("link")] = row
    return out


def _names(pkg):
    root = ET.parse(pkg / "urdf" / "levers.urdf").getroot()
    js = [j for j in root.findall("joint") if j.get("type") == "revolute"]
    return {A: js[0].find("child").get("link"), JA: js[0].get("name"),
            B: js[1].find("child").get("link"), JB: js[1].get("name")}


def _children(items, names):
    """What a reply calls applied / missed, as the children of the request
    (set_types answers by joint name, set_axis by joint name)."""
    back = {v: k for k, v in names.items()}
    out = []
    for it in items or []:
        it = it.get("child") if isinstance(it, dict) else it
        out.append(back.get(it, it))
    return out


def _run(base, built, tmp_path, mode, steps):
    pkg = tmp_path / mode
    shutil.copytree(built[mode], pkg)
    webserver._history.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        with urllib.request.urlopen(
                base + "/api/open?path="
                + urllib.parse.quote(str(pkg / "urdf" / "levers.urdf"))):
            pass
    names = _names(pkg)
    replies = []
    for route, body in steps:
        with contextlib.redirect_stdout(io.StringIO()):
            status, reply = _post(base, f"/api/{route}", _fill(body, names))
        replies.append((status, _children(reply.get("applied"), names),
                        _children(reply.get("missed"), names)))
    back = {v: k for k, v in names.items()}
    joints = {back.get(c, c): {**row, "mimic": row["mimic"] and {
        **row["mimic"], "joint": back.get(row["mimic"]["joint"],
                                          row["mimic"]["joint"])}}
              for c, row in _joints(pkg).items()}
    return {"replies": replies, "joints": joints}


@pytest.mark.parametrize("case", sorted(CASES) + sorted(FLIPS))
def test_both_kinds_of_package_mean_the_same(base, built, tmp_path, case):
    got = {mode: _run(base, built, tmp_path, mode, {**CASES, **FLIPS}[case])
           for mode in ("cad", "urdf")}
    assert _difference(got["cad"], got["urdf"]) == DIFFERS.get(case, {}), \
        case


def _difference(cad, urdf):
    """Where ``cad`` and ``urdf`` (as :func:`_run` returns) differ, in the
    form of :data:`DIFFERS` (JSON-like: lists, not tuples)."""
    out = {}
    if cad["replies"] != urdf["replies"]:
        out["replies"] = {"cad": cad["replies"], "urdf": urdf["replies"]}
    for c in sorted(set(cad["joints"]) | set(urdf["joints"])):
        a, b = cad["joints"].get(c) or {}, urdf["joints"].get(c) or {}
        row = {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b))
               if a.get(k) != b.get(k)}
        if row:
            out[c] = row
    return json.loads(json.dumps(out))


def _follower_turn(joints, axes, master_turn=0.4):
    """The turn of B about its axis ``axes[B]`` when A turns by
    ``master_turn`` about ``axes[A]``, from the served ``<axis>`` and
    ``<mimic>``."""
    sign = {c: sum(a * b for a, b in zip(joints[c]["axis"]["xyz"], axes[c]))
            for c in (A, B)}
    m = joints[B]["mimic"]
    return round(sign[B] * (m["multiplier"] * sign[A] * master_turn
                            + m["offset"]), 9)


@pytest.mark.parametrize("case", sorted(FLIPS))
@pytest.mark.parametrize("mode", ["cad", "urdf"])
def test_flip_keeps_the_mimic_coupling(base, built, tmp_path, case, mode):
    first, *flips = FLIPS[case]
    was = _run(base, built, tmp_path / "before", mode, [first])["joints"]
    axes = {c: was[c]["axis"]["xyz"] for c in (A, B)}
    assert _follower_turn(was, axes) == 0.3
    got = _run(base, built, tmp_path / "after", mode, [first, *flips])
    assert all(r[0] == 200 for r in got["replies"]), got["replies"]
    assert _follower_turn(got["joints"], axes) == 0.3
