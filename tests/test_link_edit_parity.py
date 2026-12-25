"""A link or name edit means the same on a CAD package and on its plain URDF.

set_color, set_inertial, rename, reset_names and mass-only are saved two
ways: to joints.yaml and a rebuild, or to the overlay of a plain URDF.  What
a request means is decided once (server/link_edits.py).  This test sends the
same requests to a CAD package and to its built URDF opened as a plain URDF,
and compares the links' colour, mass, centre of mass and inertia, the names
of the links and joints, and the replies.

Where the two still differ, the case is in :data:`DIFFERS` with what each
side does; the test fails when a listed case no longer differs (or differs
otherwise), so a fix must change the list.
"""
import contextlib
import io
import json
import shutil
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import pytest
import test_joint_edit_parity as joint_parity
from test_joint_edit_parity import JA, JB, A, _fill, _names, _post

from sw2robot.editor import webserver

# the levers package and the editor of test_joint_edit_parity.py
built = joint_parity.built
base = joint_parity.base


def _color(link, color):
    return ("set_color", {"link": link, "color": color})


def _inertial(**b):
    return ("set_inertial", b)


def _rename(kind, old, new):
    return ("rename", {"kind": kind, "old": old, "new": new})


def _mass_only_type(child):
    return ("set_types", {"changes": [{"child": child, "type": "mass_only"}]})


#: name -> the requests, in order; the robot after the last and the replies
#: of every request are compared.
CASES = {
    "color good": [_color(A, "#ff0000")],
    "color upper case without hash": [_color(A, "ABCDEF")],
    "color cleared": [_color(A, "#ff0000"), _color(A, None)],
    "color malformed": [_color(A, "red")],
    "color unknown link": [_color("nothing", "#ff0000")],
    "color unknown link and malformed": [_color("nothing", "red")],
    "inertial mass": [_inertial(link=A, mass=0.5)],
    "inertial all": [_inertial(link=A, mass=0.5, com=[0, 0, 0.01],
                               inertia=[0.01, 0, 0, 0.01, 0, 0.01])],
    "inertial refused": [_inertial(link=A, mass=-1)],
    "inertial unknown link": [_inertial(link="nothing", mass=0.5)],
    "rename joint": [_rename("joint", JA, "joint_x")],
    "rename joint taken": [_rename("joint", JA, JB)],
    "rename joint unchanged": [_rename("joint", JA, JA)],
    "rename joint unknown": [_rename("joint", "nothing", "joint_x")],
    "rename joint invalid": [_rename("joint", JA, "1x")],
    "rename joint and reset": [_rename("joint", JA, "joint_x"),
                               _rename("joint", "joint_x", "")],
    "rename link": [_rename("link", A, "arm_x")],
    "rename link unknown": [_rename("link", "nothing", "arm_x")],
    "reset names": [_rename("joint", JA, "joint_x"),
                    _rename("joint", JB, "joint_y"), ("reset_names", {})],
    "reset names with none": [("reset_names", {})],
    "mass only by type": [_mass_only_type(A)],
    "mass only by its own request": [("set_mass_only", {"link": A})],
}


def _r(v):
    return None if v is None else [round(float(x), 6) for x in v.split()]


def _robot(base, pkg):
    """Each served link's colour, mass, centre of mass and inertia, and the
    served joints' names (by child link)."""
    with contextlib.redirect_stdout(io.StringIO()):
        path, _rel = webserver._um_live_urdf(str(pkg), "urdf/levers.urdf")
        with urllib.request.urlopen(base + "/api/components") as r:
            colors = json.loads(r.read().decode("utf-8")).get("colors") or {}
    root = ET.parse(path).getroot()
    links = {}
    for ln in root.findall("link"):
        i = ln.find("inertial")
        m = None if i is None else i.find("mass")
        o = None if i is None else i.find("origin")
        t = None if i is None else i.find("inertia")
        links[ln.get("name")] = {
            "color": colors.get(ln.get("name")),
            "mass": None if m is None else round(float(m.get("value")), 6),
            "com": None if o is None else _r(o.get("xyz")),
            "inertia": None if t is None else [
                round(float(t.get(k)), 9) for k in
                ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")]}
    joints = {j.find("child").get("link"): j.get("name")
              for j in root.findall("joint")}
    return links, joints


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
    back = {v: k for k, v in names.items()}
    replies = []
    for route, body in steps:
        with contextlib.redirect_stdout(io.StringIO()):
            status, reply = _post(base, f"/api/{route}", _fill(body, names))
        # set_types answers with the joints' XML, compared as the robot
        reply.pop("joints", None)
        reply.pop("frames", None)
        replies.append([status, _fill(reply, back)])
    links, joints = _robot(base, pkg)
    return {"replies": replies,
            "links": {back.get(k, k): v for k, v in links.items()},
            "joints": {back.get(k, k): back.get(v, v)
                       for k, v in joints.items()}}


def _difference(cad, urdf):
    out = {}
    if cad["replies"] != urdf["replies"]:
        out["replies"] = {"cad": cad["replies"], "urdf": urdf["replies"]}
    for what in ("links", "joints"):
        a, b = cad[what], urdf[what]
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                av, bv = a.get(k), b.get(k)
                if isinstance(av, dict) and isinstance(bv, dict):
                    row = {f: [av.get(f), bv.get(f)] for f in sorted(av)
                           if av.get(f) != bv.get(f)}
                else:
                    row = [av, bv]
                out.setdefault(what, {})[k] = row
    return json.loads(json.dumps(out))


#: case -> where the two sides differ (cad first, then urdf)
DIFFERS = {'color unknown link': {'replies': {'cad': [[409,
                                             {'error': 'the edit would '
                                                       'leave joints.yaml '
                                                       'broken, so it was '
                                                       'not saved: colors: '
                                                       "'nothing' names no "
                                                       'link and no part '
                                                       'of the assembly -- '
                                                       'fix or remove the '
                                                       'entry',
                                              'problems': ['colors: '
                                                           "'nothing' "
                                                           'names no link '
                                                           'and no part of '
                                                           'the assembly '
                                                           '-- fix or '
                                                           'remove the '
                                                           'entry']}]],
                                    'urdf': [[400,
                                              {'error': 'no such link: '
                                                        'nothing'}]]}},
 'color unknown link and malformed': {'replies': {'cad': [[400,
                                                           {'error': 'invalid '
                                                                     'color '
                                                                     "'red': "
                                                                     'want '
                                                                     '#RRGGBB'}]],
                                                  'urdf': [[400,
                                                            {'error': 'no '
                                                                      'such '
                                                                      'link: '
                                                                      'nothing'}]]}},
 'inertial all': {'links': {'{A}': {'com': [[0.03, 0.0, 0.0025],
                                            [0.0, 0.0, 0.01]],
                                    'inertia': [[2.83e-07,
                                                 0.0,
                                                 0.0,
                                                 4.283e-06,
                                                 0.0,
                                                 4.533e-06],
                                                [0.01,
                                                 0.0,
                                                 0.0,
                                                 0.01,
                                                 0.0,
                                                 0.01]],
                                    'mass': [0.008, 0.5]}},
                  'replies': {'cad': [[400,
                                       {'error': 'inertial editing is only '
                                                 'available in URDF-input '
                                                 'mode'}]],
                              'urdf': [[200,
                                        {'com': [0.0, 0.0, 0.01],
                                         'inertia': [0.01,
                                                     0.0,
                                                     0.0,
                                                     0.01,
                                                     0.0,
                                                     0.01],
                                         'link': '{A}',
                                         'mass': 0.5}]]}},
 'inertial mass': {'links': {'{A}': {'mass': [0.008, 0.5]}},
                   'replies': {'cad': [[400,
                                        {'error': 'inertial editing is '
                                                  'only available in '
                                                  'URDF-input mode'}]],
                               'urdf': [[200,
                                         {'com': None,
                                          'inertia': None,
                                          'link': '{A}',
                                          'mass': 0.5}]]}},
 'inertial refused': {'replies': {'cad': [[400,
                                           {'error': 'inertial editing is '
                                                     'only available in '
                                                     'URDF-input mode'}]],
                                  'urdf': [[400,
                                            {'error': 'mass must be a '
                                                      'finite number > 0 '
                                                      '(got -1.0)'}]]}},
 'inertial unknown link': {'replies': {'cad': [[400,
                                                {'error': 'inertial '
                                                          'editing is only '
                                                          'available in '
                                                          'URDF-input '
                                                          'mode'}]],
                                       'urdf': [[400,
                                                 {'error': 'no such link: '
                                                           'nothing'}]]}},
 'mass only by its own request': {'replies': {'cad': [[200,
                                                       {'applied': False,
                                                        'link': '{A}',
                                                        'on': True}]],
                                              'urdf': [[400,
                                                        {'error': 'mass-only '
                                                                  'is '
                                                                  'edited '
                                                                  'via '
                                                                  'set_types '
                                                                  'in '
                                                                  'URDF-input '
                                                                  'mode'}]]}},
 'mass only by type': {'links': {'{A}': {'com': [[0.03, 0.0, 0.0],
                                                 [0.03, 0.0, 0.0025]]}},
                       'replies': {'cad': [[200,
                                            {'applied': [None],
                                             'missed': [],
                                             'origins': {'Plate_1__Lever_1': {'axis': '0 '
                                                                                      '0 '
                                                                                      '1',
                                                                              'rpy': '0 '
                                                                                     '0 '
                                                                                     '0',
                                                                              'xyz': '0 '
                                                                                     '0 '
                                                                                     '0.0075'},
                                                         'Plate_1__Lever_2': {'axis': '0 '
                                                                                      '0 '
                                                                                      '-1',
                                                                              'rpy': '0 '
                                                                                     '0 '
                                                                                     '0',
                                                                              'xyz': '0.3 '
                                                                                     '0 '
                                                                                     '0.005'}}}]],
                                   'urdf': [[200,
                                             {'applied': ['{A}'],
                                              'missed': [],
                                              'origins': {'Plate_1__Lever_1': {'axis': None,
                                                                               'rpy': '0 '
                                                                                      '0 '
                                                                                      '0',
                                                                               'xyz': '0 '
                                                                                      '0 '
                                                                                      '0.005'},
                                                          'Plate_1__Lever_2': {'axis': '0 '
                                                                                       '0 '
                                                                                       '-1',
                                                                               'rpy': '0 '
                                                                                      '0 '
                                                                                      '0',
                                                                               'xyz': '0.3 '
                                                                                      '0 '
                                                                                      '0.005'}}}]]}},
 'rename joint': {'replies': {'cad': [[200,
                                       {'kind': 'joint',
                                        'new': 'joint_x',
                                        'ok': True,
                                        'old': '{JA}'}]],
                              'urdf': [[200,
                                        {'kind': 'joint',
                                         'new': 'joint_x',
                                         'old': '{JA}'}]]}},
 'rename joint and reset': {'replies': {'cad': [[200,
                                                 {'kind': 'joint',
                                                  'new': 'joint_x',
                                                  'ok': True,
                                                  'old': '{JA}'}],
                                                [200,
                                                 {'kind': 'joint',
                                                  'new': '',
                                                  'ok': True,
                                                  'old': 'joint_x'}]],
                                        'urdf': [[200,
                                                  {'kind': 'joint',
                                                   'new': 'joint_x',
                                                   'old': '{JA}'}],
                                                 [200,
                                                  {'kind': 'joint',
                                                   'new': '',
                                                   'old': 'joint_x'}]]}},
 'rename joint taken': {'replies': {'cad': [[400,
                                             {'error': "'Plate_1__Lever_2' "
                                                       'already names '
                                                       'another joint'}]],
                                    'urdf': [[400,
                                              {'error': 'name '
                                                        "'Plate_1__Lever_2' "
                                                        'already used by '
                                                        "'Plate_1__Lever_2'"}]]}},
 'rename joint unchanged': {'replies': {'cad': [[200,
                                                 {'kind': 'joint',
                                                  'new': '{JA}',
                                                  'ok': True,
                                                  'old': '{JA}'}]],
                                        'urdf': [[200,
                                                  {'kind': 'joint',
                                                   'new': '{JA}',
                                                   'old': '{JA}'}]]}},
 'rename joint unknown': {'replies': {'cad': [[400,
                                               {'error': 'no joint '
                                                         "'nothing'"}]],
                                      'urdf': [[400,
                                                {'error': 'no such joint: '
                                                          'nothing'}]]}},
 'rename link': {'joints': {'arm_x': ['{JA}', None], '{A}': [None, '{JA}']},
                 'links': {'arm_x': [{'color': None,
                                      'com': [0.03, 0.0, 0.0025],
                                      'inertia': [2.83e-07,
                                                  0.0,
                                                  0.0,
                                                  4.283e-06,
                                                  0.0,
                                                  4.533e-06],
                                      'mass': 0.008},
                                     None],
                           '{A}': [None,
                                   {'color': None,
                                    'com': [0.03, 0.0, 0.0025],
                                    'inertia': [2.83e-07,
                                                0.0,
                                                0.0,
                                                4.283e-06,
                                                0.0,
                                                4.533e-06],
                                    'mass': 0.008}]},
                 'replies': {'cad': [[200,
                                      {'kind': 'link',
                                       'new': 'arm_x',
                                       'ok': True,
                                       'old': '{A}'}]],
                             'urdf': [[400,
                                       {'error': 'link rename is not yet '
                                                 'supported in URDF-input '
                                                 'mode'}]]}},
 'rename link unknown': {'replies': {'cad': [[400,
                                              {'error': 'no link '
                                                        "'nothing'"}]],
                                     'urdf': [[400,
                                               {'error': 'link rename is '
                                                         'not yet '
                                                         'supported in '
                                                         'URDF-input '
                                                         'mode'}]]}},
 'reset names': {'replies': {'cad': [[200,
                                      {'kind': 'joint',
                                       'new': 'joint_x',
                                       'ok': True,
                                       'old': '{JA}'}],
                                     [200,
                                      {'kind': 'joint',
                                       'new': 'joint_y',
                                       'ok': True,
                                       'old': '{JB}'}],
                                     [200, {'ok': True}]],
                             'urdf': [[200,
                                       {'kind': 'joint',
                                        'new': 'joint_x',
                                        'old': '{JA}'}],
                                      [200,
                                       {'kind': 'joint',
                                        'new': 'joint_y',
                                        'old': '{JB}'}],
                                      [200, {'ok': True, 'reset': 2}]]}}}


@pytest.mark.parametrize("case", sorted(CASES))
def test_both_kinds_of_package_mean_the_same(base, built, tmp_path, case):
    got = {mode: _run(base, built, tmp_path, mode, CASES[case])
           for mode in ("cad", "urdf")}
    assert _difference(got["cad"], got["urdf"]) == DIFFERS.get(case, {}), \
        case


def test_every_listed_difference_is_a_case():
    assert set(DIFFERS) <= set(CASES)
