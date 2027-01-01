"""A value of the wrong type in an edit request is refused, the field named.

What an edit request may hold is decided once (server/joint_edits.py,
server/link_edits.py) and checked before anything is looked up, built or
changed, the same on a CAD package and on a plain URDF.  This test sends,
to every edit route and for each of its fields, values of the wrong type
(a list or an object for a name, a string, true / false, NaN or infinity
for a number, null for a number that has no meaning for null, ...) and wants a 400 whose text names the field, with
joints.yaml, the URDF-mode overlay, the undo steps and the served URDF as
they were.  The table of fields below is written out here on its own, so
a field the shared check forgets fails.
"""
import contextlib
import io
import json
import shutil
import urllib.parse
from pathlib import Path

import pytest
import test_edit_front_replies as front
from test_edit_front_replies import K2, J, K, _digest, _fill, _get, _names, _post

from sw2robot.editor import webserver
from sw2robot.editor.server.edit_front import SAME_AS_CAD
from sw2robot.editor.server.routes_collision import COLLISION_EDITS
from sw2robot.editor.server.routes_joints import JOINT_EDITS
from sw2robot.editor.server.routes_links import LINK_EDITS
from sw2robot.editor.server.routes_robot import ROBOT_EDITS

built = front.built
base = front.base

NAN, INF = float("nan"), float("inf")
WRONG = {
    "text": [5, ["x"], {"a": "b"}, True],
    "number": ["x", True, False, [1.0], {"v": 1}, NAN, INF, -INF,
               10**400],
    "number, not null": [None, "x", True, [1.0], NAN, INF],
    "flag": ["no", 1, [True], {"on": True}],
    "texts": [5, "x", [5], [["x"]], {"a": "b"}],
    "vec3": [5, "x", [0, 0], [0, "a", 0], [0, True, 0], [0, 0, NAN],
             [0, INF, 0], {"x": 0}],
    "vec6": [5, [1, 2], [1, 0, 0, 1, 0, "x"], [1, 0, 0, 1, 0, NAN]],
    "object": [5, "x", [1], True],
    "items": [5, "x", {"a": 1}, [5], [["x"]]],
}

#: route -> {field: kind}; a list of items is ``("items", {field: kind})``,
#: an object of known fields ``("object", {field: kind})``
FIELDS = {
    "set_limits": {"sweep": "flag", "limits": ("items", {
        "child": "text", "lower": "number", "upper": "number",
        "continuous": "flag"})},
    "set_physics": {"physics": ("items", {
        "child": "text", "effort": "number", "velocity": "number",
        "damping": "number", "friction": "number",
        "soft_lower_limit": "number", "soft_upper_limit": "number",
        "k_position": "number", "k_velocity": "number",
        "cal_rising": "number", "cal_falling": "number"})},
    "set_axis": {"joints": "texts"},
    "set_types": {"changes": ("items", {
        "child": "text", "type": "text", "name": "text"})},
    "set_mimic": {"changes": ("items", {
        "child": "text", "master": "text",
        "multiplier": "number, not null", "offset": "number, not null",
        "clear": "flag"})},
    "set_joint_reviewed": {"link": "text", "reviewed": "flag"},
    "set_exclude": {"name": "text", "names": "texts", "on": "flag",
                    "clear": "flag"},
    "set_material": {"link": "text", "links": "texts", "density": "number"},
    "set_masses": {"link": "text", "mass": "number"},
    "set_link_inertial": {"link": "text", "inertial": "object"},
    "set_mass_reviewed": {"link": "text", "links": "texts",
                          "reviewed": "flag"},
    "set_mass_only": {"link": "text", "on": "flag"},
    "set_frame_only": {"link": "text", "on": "flag"},
    "set_mirror_limb": {"link": "text", "on": "flag", "plane": "text",
                        "rename_from": "text", "rename_to": "text",
                        "prefix": "text", "attach_to": "text"},
    "set_color": {"link": "text", "color": "text"},
    "set_inertial": {"link": "text", "mass": "number", "com": "vec3",
                     "inertia": "vec6"},
    "set_collision": {"link": "text", "entry": "object", "key": "text",
                      "label": "text"},
    "set_base": {"link": "text"},
    "set_root_pose": {"xyz": "vec3", "zdir": "vec3", "rpy": "vec3",
                      "absolute": ("object", {"xyz": "vec3",
                                              "rpy": "vec3"})},
    "rename": {"kind": "text", "old": "text", "new": "text"},
    "add_port": {"link": "text", "name": "text", "joint_name": "text",
                 "xyz": "vec3", "rpy": "vec3", "zdir": "vec3"},
    "remove_port": {"name": "text"},
}
EDITS = {**JOINT_EDITS, **LINK_EDITS, **ROBOT_EDITS, **COLLISION_EDITS}
#: the base request of a route: the good one of test_edit_front_replies
GOOD = {**front.GOOD,
        "set_root_pose": {"absolute": {"xyz": [0, 0, 0.1],
                                       "rpy": [0, 0, 0]}}}


def _bodies(route):
    """``(field path, body)`` of each wrong value of each field."""
    good = GOOD[route]
    for name, kind in FIELDS[route].items():
        if isinstance(kind, tuple):
            outer, inner = kind
            for v in WRONG[outer]:
                yield name, {**good, name: v}
            for sub, sk in inner.items():
                for v in WRONG[sk]:
                    if outer == "items":
                        item = {**(good.get(name) or [{}])[0], sub: v}
                        yield f"{name}[0].{sub}", {**good, name: [item]}
                    else:
                        yield f"{name}.{sub}", {**good, name: {
                            **(good.get(name) or {}), sub: v}}
        else:
            for v in WRONG[kind]:
                yield name, {**good, name: v}
    yield "the request", [good]


def _state(base, pkg):
    with contextlib.redirect_stdout(io.StringIO()):
        live, _rel = webserver._um_live_urdf(str(pkg), "urdf/levers.urdf")
    return {"joints_yaml": _digest(pkg.glob("*.joints.yaml"), pkg),
            "sidecar": _digest(pkg.rglob("*.sw2robot.json"), pkg),
            "urdf": _digest([Path(live)], pkg),
            "undo": len(_get(base, "/api/history")["undo"])}


def _open(base, built, tmp_path, mode):
    pkg = tmp_path / mode
    shutil.copytree(built[mode], pkg)
    webserver._history.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        _get(base, "/api/open?path="
             + urllib.parse.quote(str(pkg / "urdf" / "levers.urdf")))
    return pkg, _names(pkg)


def test_every_edit_route_has_its_fields_listed():
    assert set(FIELDS) == {r for r, e in EDITS.items() if e.reads_body}
    assert all(e.fields is not None for e in EDITS.values())


@pytest.mark.parametrize("mode", ["cad", "urdf"])
@pytest.mark.parametrize("route", sorted(FIELDS))
def test_a_wrong_type_is_refused_naming_the_field(base, built, tmp_path,
                                                 mode, route):
    pkg, names = _open(base, built, tmp_path, mode)
    before = _state(base, pkg)
    way = EDITS[route].cad if mode == "cad" else EDITS[route].urdf
    if way == SAME_AS_CAD:
        way = EDITS[route].cad
    for path, body in _bodies(route):
        data = json.dumps(_fill(body, names)).encode()
        with contextlib.redirect_stdout(io.StringIO()):
            status, text = _post(base, f"/api/{route}", data)
        error = json.loads(text).get("error", "")
        assert status == 400, (route, path, body, text)
        if isinstance(way, str):        # the side does not take the edit
            assert error == way, (route, path, text)
        else:
            assert (f"'{path}'" in error if path != "the request"
                    else error.startswith(path)), (route, path, text)
        assert _state(base, pkg) == before, (route, path, body)


@pytest.mark.parametrize("mode", ["cad", "urdf"])
@pytest.mark.parametrize("route, body", [
    ("set_limits", {"limits": [{"child": K, "lower": -0.4, "upper": 0.4},
                               {"child": K2, "lower": [0], "upper": 1}]}),
    ("set_mimic", {"changes": [{"child": K2, "master": J},
                               {"child": K, "master": J,
                                "multiplier": "2"}]}),
    ("set_types", {"changes": [{"child": K, "type": "fixed"},
                               {"child": [K2], "type": "fixed"}]}),
    ("set_physics", {"physics": [{"child": K, "effort": 3.0},
                                 {"child": K2, "damping": True}]}),
])
def test_no_good_item_of_a_refused_request_is_applied(base, built, tmp_path,
                                                      mode, route, body):
    pkg, names = _open(base, built, tmp_path, mode)
    before = _state(base, pkg)
    with contextlib.redirect_stdout(io.StringIO()):
        status, text = _post(base, f"/api/{route}",
                              json.dumps(_fill(body, names)).encode())
    assert status == 400, text
    assert "[1]" in json.loads(text)["error"], text
    assert _state(base, pkg) == before
