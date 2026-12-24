"""Root edits act on the robot's base under a ``world_link:`` root.

With ``world_link:`` the URDF's root is a bare link (``world``, or the name
of a coordinate system such as ``base_footprint``) fixed to the base.  Make
root, a move of the root frame and a rename of the base mean that base,
not the link above it; the world link's own name is ``world_link:``'s, and
a rename of it is refused with that reason.
"""
import contextlib
import io
import xml.etree.ElementTree as ET

import mate_graphs as mg
import pytest
from test_config_invariants import _build, _ok, _post, _serve

from sw2robot.exporter.state import CoordinateSystemState


def _urdf(pkg):
    return ET.parse(pkg / "urdf" / "levers.urdf").getroot()


def _base(root):
    """The link fixed to the URDF's root, and the root's name."""
    kids = {j.find("child").get("link") for j in root.findall("joint")}
    top = next(lk.get("name") for lk in root.findall("link")
               if lk.get("name") not in kids)
    hang = [j for j in root.findall("joint")
            if j.find("parent").get("link") == top]
    assert len(hang) == 1 and hang[0].get("type") == "fixed"
    return top, hang[0].find("child").get("link")


@pytest.fixture(params=[True, "base_footprint"], ids=["world", "footprint"])
def pkg(request, tmp_path):
    """A plate with two levers, built under a ``world_link:`` root."""
    gen = mg.levers()
    gen.graph.coordinate_systems = [CoordinateSystemState(
        name="base_footprint",
        document_from_frame=[1.0, 0, 0, 0, 0, 1.0, 0, 0,
                             0, 0, 1.0, -0.02, 0, 0, 0, 1.0])]
    pkg = tmp_path / "levers"
    with contextlib.redirect_stdout(io.StringIO()):
        mg.build(gen, str(pkg))
    yml = pkg / "levers.joints.yaml"
    value = "true" if request.param is True else request.param
    yml.write_text(yml.read_text(encoding="utf-8")
                   + f"\nworld_link: {value}\n", encoding="utf-8",
                   newline="\n")
    _build(pkg)
    return pkg, ("world" if request.param is True else request.param)


def test_make_root_under_a_world_link(pkg):
    pkg, world = pkg
    top, _base_link = _base(_urdf(pkg))
    assert top == world
    lever = next(j.find("child").get("link") for j in _urdf(pkg).findall(
        "joint") if j.get("type") == "revolute")
    with _serve(pkg) as url:
        _ok(url, "/api/set_base", {"link": lever})
    top, new_base = _base(_urdf(pkg))
    edges = {(j.find("parent").get("link"), j.find("child").get("link"))
             for j in _urdf(pkg).findall("joint")}
    # the lever is the base now, under the same world link, and the plate
    # hangs from it
    assert top == world
    assert lever not in {lk.get("name") for lk in _urdf(pkg).findall("link")}
    assert (new_base, "Plate_1") in edges
    assert ("Plate_1", "Lever_2") in edges


def test_root_pose_under_a_world_link(pkg):
    pkg, _world = pkg
    with _serve(pkg) as url:
        _ok(url, "/api/set_root_pose", {
            "absolute": {"rpy": [0, 0, 0.5], "xyz": [0.1, 0, 0]}})


def test_rename_base_and_world_link(pkg):
    pkg, world = pkg
    _top, base = _base(_urdf(pkg))
    with _serve(pkg) as url:
        _ok(url, "/api/rename", {"kind": "link", "old": base,
                                 "new": "plate"})
        assert _base(_urdf(pkg)) == (world, "plate")
        reply = _post(url, "/api/rename", {"kind": "link", "old": world,
                                           "new": "zz_link"})
    assert "world_link" in str(reply)
    assert _base(_urdf(pkg)) == (world, "plate")
