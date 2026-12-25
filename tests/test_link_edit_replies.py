"""The link and name edits answer, write and record undo steps as recorded.

set_color, set_inertial, rename, reset_names, set_mass_only and the
mass-only part of set_types each had a CAD writer and a plain-URDF writer
that decided on their own what a request means.  Moving that decision into
server/link_edits.py was to change nothing, so this test replays, on a CAD
package and on a plain URDF, good, unknown, empty, null, malformed and
duplicate items, and compares the status and the reply of every step, the
bytes of joints.yaml and of the URDF-mode sidecar, the served URDF and the
undo depth with what the code answered before the move
(tests/golden/link_edit_replies.json).

Set SW2ROBOT_RECORD_LINK_EDITS=1 to record the file again.
"""
import contextlib
import io
import json
import os
import shutil
import urllib.parse
from pathlib import Path

import pytest
import test_edit_front_replies as front
from test_edit_front_replies import J2, K2, J, K, _digest, _fill, _get, _names, _post

from sw2robot.editor import webserver

GOLDEN = Path(__file__).parent / "golden" / "link_edit_replies.json"
RECORD = bool(os.environ.get("SW2ROBOT_RECORD_LINK_EDITS"))
# the levers package and the editor of test_edit_front_replies.py
built = front.built
base = front.base
BAD = b"{not json"


def _color(**b):
    return ("set_color", b)


def _inertial(**b):
    return ("set_inertial", b)


def _rename(**b):
    return ("rename", b)


def _mass_only(**b):
    return ("set_mass_only", b)


def _types(*changes):
    return ("set_types", {"changes": list(changes)})


#: name -> the requests, in order (a bytes body is sent as it is)
CASES = {
    "color good": [_color(link=K, color="#ff0000")],
    "color no hash upper": [_color(link=K, color="ABCDEF")],
    "color padded": [_color(link=K, color=" #00ff00 ")],
    "color unknown link": [_color(link="nothing", color="#ff0000")],
    "color empty link": [_color(link="", color="#ff0000")],
    "color null link": [_color(link=None, color="#ff0000")],
    "color number link": [_color(link=5, color="#ff0000")],
    "color list link": [_color(link=[K], color="#ff0000")],
    "color null clears": [_color(link=K, color="#ff0000"),
                          _color(link=K, color=None)],
    "color empty clears": [_color(link=K, color="#ff0000"),
                           _color(link=K, color="")],
    "color not sent": [_color(link=K)],
    "color clear without one": [_color(link=K, color=None)],
    "color malformed": [_color(link=K, color="red")],
    "color short": [_color(link=K, color="#fff")],
    "color number": [_color(link=K, color=3)],
    "color same twice": [_color(link=K, color="#ff0000"),
                         _color(link=K, color="#FF0000")],
    "color malformed body": [("set_color", BAD)],
    "color list body": [("set_color", b"[1]")],
    "inertial mass": [_inertial(link=K, mass=0.5)],
    "inertial all": [_inertial(link=K, mass=0.5, com=[0, 0, 0.01],
                               inertia=[0.01, 0, 0, 0.01, 0, 0.01])],
    "inertial com only": [_inertial(link=K, com=[0.1, 0, 0])],
    "inertial nothing sent": [_inertial(link=K)],
    "inertial nulls": [_inertial(link=K, mass=None, com=None,
                                 inertia=None)],
    "inertial unknown link": [_inertial(link="nothing", mass=0.5)],
    "inertial empty link": [_inertial(link="", mass=0.5)],
    "inertial null link": [_inertial(link=None, mass=0.5)],
    "inertial no link": [_inertial(mass=0.5)],
    "inertial negative mass": [_inertial(link=K, mass=-1)],
    "inertial text mass": [_inertial(link=K, mass="x")],
    "inertial nan mass": [_inertial(link=K, mass="nan")],
    "inertial short com": [_inertial(link=K, com=[0, 0])],
    "inertial null in com": [_inertial(link=K, com=[0, None, 0])],
    "inertial bad tensor": [_inertial(link=K, inertia=[1, 0, 0, 1, 0, -1])],
    "inertial short tensor": [_inertial(link=K, inertia=[1, 2])],
    "inertial bad tensor keeps mass": [_inertial(
        link=K, mass=0.5, inertia=[1, 0, 0, 1, 0, -1])],
    "inertial malformed body": [("set_inertial", BAD)],
    "rename joint": [_rename(kind="joint", old=J, new="joint_x")],
    "rename joint padded": [_rename(kind="joint", old=" " + J,
                                    new=" joint_x ")],
    "rename joint taken": [_rename(kind="joint", old=J, new=J2)],
    "rename joint unchanged": [_rename(kind="joint", old=J, new=J)],
    "rename joint unknown": [_rename(kind="joint", old="nothing",
                                     new="joint_x")],
    "rename joint reset": [_rename(kind="joint", old=J, new="joint_x"),
                           _rename(kind="joint", old="joint_x", new="")],
    "rename joint reset unrenamed": [_rename(kind="joint", old=J, new="")],
    "rename joint null new": [_rename(kind="joint", old=J, new=None)],
    "rename joint no new": [_rename(kind="joint", old=J)],
    "rename joint invalid": [_rename(kind="joint", old=J, new="x y")],
    "rename joint digit": [_rename(kind="joint", old=J, new="1x")],
    "rename joint to a link's name": [_rename(kind="joint", old=J, new=K)],
    "rename joint twice": [_rename(kind="joint", old=J, new="joint_x"),
                           _rename(kind="joint", old="joint_x",
                                   new="joint_y")],
    "rename joint old name after": [
        _rename(kind="joint", old=J, new="joint_x"),
        _rename(kind="joint", old=J, new="joint_y")],
    "rename joint swap": [_rename(kind="joint", old=J, new="joint_x"),
                          _rename(kind="joint", old=J2, new=J)],
    "rename link": [_rename(kind="link", old=K, new="arm_x")],
    "rename link taken": [_rename(kind="link", old=K, new=K2)],
    "rename link reset": [_rename(kind="link", old=K, new="arm_x"),
                          _rename(kind="link", old="arm_x", new="")],
    "rename link unknown": [_rename(kind="link", old="nothing",
                                    new="arm_x")],
    "rename null kind": [_rename(kind=None, old=J, new="joint_x")],
    "rename no kind": [_rename(old=J, new="joint_x")],
    "rename null old": [_rename(kind="joint", old=None, new="joint_x")],
    "rename empty old": [_rename(kind="joint", old="", new="joint_x")],
    "rename number new": [_rename(kind="joint", old=J, new=7)],
    "rename malformed body": [("rename", BAD)],
    "rename list body": [("rename", b"[1]")],
    "reset names after joint": [_rename(kind="joint", old=J, new="joint_x"),
                                ("reset_names", {})],
    "reset names after two": [_rename(kind="joint", old=J, new="joint_x"),
                              _rename(kind="joint", old=J2, new="joint_y"),
                              ("reset_names", {})],
    "reset names after link": [_rename(kind="link", old=K, new="arm_x"),
                               ("reset_names", {})],
    "reset names nothing": [("reset_names", {})],
    "reset names twice": [_rename(kind="joint", old=J, new="joint_x"),
                          ("reset_names", {}), ("reset_names", {})],
    "reset names malformed body": [("reset_names", BAD)],
    "mass only on": [_mass_only(link=K)],
    "mass only off": [_mass_only(link=K, on=False)],
    "mass only on and off": [_mass_only(link=K, on=True),
                             _mass_only(link=K, on=False)],
    "mass only null on": [_mass_only(link=K, on=None)],
    "mass only text on": [_mass_only(link=K, on="no")],
    "mass only unknown": [_mass_only(link="nothing")],
    "mass only empty link": [_mass_only(link="")],
    "mass only null link": [_mass_only(link=None)],
    "mass only number link": [_mass_only(link=5)],
    "mass only malformed body": [("set_mass_only", BAD)],
    "types mass only": [_types({"child": K, "name": J,
                                "type": "mass_only"})],
    "types mass only and back": [
        _types({"child": K, "type": "mass_only"}),
        _types({"child": K, "type": "revolute"})],
    "types mass only duplicate": [_types(
        {"child": K, "type": "mass_only"}, {"child": K, "type": "mass_only"})],
    "types mass only then fixed": [_types(
        {"child": K, "type": "mass_only"}, {"child": K, "type": "fixed"})],
    "types mass only unknown": [_types(
        {"child": "nothing", "type": "mass_only"},
        {"child": K2, "type": "mass_only"})],
    "types mass only null child": [_types(
        {"child": None, "type": "mass_only"})],
    "types null type": [_types({"child": K, "type": None})],
    "types empty": [_types()],
}


def _run(base, built, tmp_path, mode, steps):
    pkg = tmp_path / mode
    shutil.copytree(built[mode], pkg)
    yml = pkg / "levers.joints.yaml"
    webserver._history.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        _get(base, "/api/open?path="
             + urllib.parse.quote(str(pkg / "urdf" / "levers.urdf")))
    names = _names(pkg)
    back = {v: k for k, v in names.items()}
    replies = []
    for route, body in steps:
        data = body if isinstance(body, bytes) else json.dumps(
            _fill(body, names)).encode()
        with contextlib.redirect_stdout(io.StringIO()):
            status, text = _post(base, f"/api/{route}", data)
        try:
            reply = _fill(json.loads(text.replace(str(pkg), "<pkg>")), back)
        except ValueError:
            reply = text
        replies.append([status, reply])
    with contextlib.redirect_stdout(io.StringIO()):
        live, _rel = webserver._um_live_urdf(str(pkg), "urdf/levers.urdf")
    return {"replies": replies,
            "joints_yaml": _digest([yml] if yml.exists() else [], pkg),
            "sidecar": _digest(pkg.rglob("*.sw2robot.json"), pkg),
            "urdf": _digest([Path(live)], pkg),
            "undo": len(_get(base, "/api/history")["undo"])}


@pytest.mark.parametrize("mode", ["cad", "urdf"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_a_link_edit_answers_as_recorded(base, built, tmp_path, mode, case):
    got = _run(base, built, tmp_path, mode, CASES[case])
    key = f"{mode} {case}"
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
