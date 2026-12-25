"""In a CAD package (one with graph.json) only the robot graph.json names
opens by its ``.urdf`` path; a build variant's URDF or any other ``.urdf``
in it is refused with a message saying how to open it, on every way in."""
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

import pytest
from test_expand import _server, make_coordinate_frame_graph
from test_variant_editor_export import CONFIG

from sw2robot.editor import webserver
from sw2robot.editor.server.package import _resolve_package


def _variant_urdf(pkg):
    p = pkg / "urdf" / "t_servo.urdf"
    p.write_text('<robot name="t_servo"><link name="base_link"/></robot>',
                 encoding="utf-8")
    return p


def _open(base, path):
    url = f"{base}/api/open?path={urllib.parse.quote(str(path))}"
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_a_variant_urdf_is_refused_with_the_command(tmp_path):
    srv = _server(tmp_path, make_coordinate_frame_graph(), CONFIG)
    variant = _variant_urdf(srv.pkg)
    with pytest.raises(ValueError) as caught:
        _resolve_package(str(variant))
    msg = str(caught.value)
    assert "build variant 'servo'" in msg
    assert f'sw2robot-web "{srv.pkg}" --variant servo' in msg
    assert "choose variant 'servo'" in msg


def test_an_unknown_urdf_is_refused_naming_the_robot(tmp_path):
    srv = _server(tmp_path, make_coordinate_frame_graph(), CONFIG)
    other = srv.pkg / "urdf" / "arm.urdf"
    other.write_text('<robot name="arm"><link name="arm"/></robot>',
                     encoding="utf-8")
    with pytest.raises(ValueError, match=r"holds robot 't'.*urdf/t\.urdf"):
        _resolve_package(str(other))
    # a name only a variant of another robot would carry is not a variant
    stray = srv.pkg / "urdf" / "base_servo.urdf"
    stray.write_text("<robot name='x'/>", encoding="utf-8")
    with pytest.raises(ValueError, match="is not the robot of its package"):
        _resolve_package(str(stray))


def test_the_base_urdf_opens_built_or_not(tmp_path):
    srv = _server(tmp_path, make_coordinate_frame_graph(), CONFIG)
    base = srv.pkg / "urdf" / "t.urdf"
    assert _resolve_package(str(base)) == (str(srv.pkg), "urdf/t.urdf")
    base.unlink()
    _variant_urdf(srv.pkg)
    assert _resolve_package(str(base)) == (str(srv.pkg), "urdf/t.urdf")
    assert _resolve_package(str(srv.pkg)) == (str(srv.pkg), "urdf/t.urdf")


def test_case_only_differences_follow_the_file_system(tmp_path, monkeypatch):
    srv = _server(tmp_path, make_coordinate_frame_graph(), CONFIG)
    upper = srv.pkg / "urdf" / "T.URDF"
    variant = srv.pkg / "urdf" / "T_SERVO.urdf"
    variant.write_text("<robot name='t_servo'/>", encoding="utf-8")
    if os.path.normcase("A") == "A":       # case-sensitive here
        with pytest.raises(ValueError, match="not the robot"):
            _resolve_package(str(variant))
    # as on Windows, where T.URDF is t.urdf
    monkeypatch.setattr(os.path, "normcase", lambda p: p.lower())
    assert _resolve_package(str(upper)) == (str(srv.pkg), "urdf/t.urdf")
    with pytest.raises(ValueError, match="build variant 'servo'"):
        _resolve_package(str(variant))


def test_a_plain_urdf_package_opens_any_of_its_files(tmp_path):
    pkg = tmp_path / "plain"
    (pkg / "urdf").mkdir(parents=True)
    for name in ("base", "arm"):
        (pkg / "urdf" / f"{name}.urdf").write_text(
            f'<robot name="{name}"><link name="{name}"/></robot>',
            encoding="utf-8")
    assert _resolve_package(str(pkg)) == (str(pkg), "urdf/arm.urdf")
    assert _resolve_package(str(pkg / "urdf" / "base.urdf")) == (
        str(pkg), "urdf/base.urdf")
    with pytest.raises(ValueError, match="not a package dir"):
        _resolve_package(str(pkg / "urdf" / "plate.urdf"))


def test_open_in_the_editor_refuses_and_keeps_the_robot(tmp_path):
    """Open, recent files and the API all call /api/open."""
    with _server(tmp_path, make_coordinate_frame_graph(), CONFIG) as (base,
                                                                      yml):
        variant = _variant_urdf(yml.parent)
        code, reply = _open(base, variant)
        assert code == 400
        assert "--variant servo" in reply["error"]
        assert webserver._Handler.urdf_rel == "urdf/t.urdf"
        with urllib.request.urlopen(base + "/api/info") as r:
            assert json.loads(r.read())["name"] == "t"


def test_the_command_line_refuses_a_variant_urdf(tmp_path, monkeypatch):
    """The command line, which the .urdf file association runs too."""
    srv = _server(tmp_path, make_coordinate_frame_graph(), CONFIG)
    variant = _variant_urdf(srv.pkg)
    monkeypatch.setattr(webserver, "_reap_orphaned_sw",
                        lambda: pytest.fail("served a refused file"))
    monkeypatch.setattr(sys, "argv", ["sw2robot-web", str(variant),
                                      "--no-browser"])
    with pytest.raises(SystemExit) as caught:
        webserver.main()
    assert "--variant servo" in str(caught.value.code)
    assert (srv.pkg / "urdf" / "t.urdf").is_file()
