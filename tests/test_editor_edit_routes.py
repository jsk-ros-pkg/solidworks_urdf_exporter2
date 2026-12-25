"""Every editor route that edits a CAD package refuses a text change that
lands on another link or joint, and leaves joints.yaml, the built files and
the undo history as they were.

For each route the text the handler saves is swapped for the text the same
kind of edit makes for another link or joint (or, where the edit names
none, another edit altogether): the handler's own checks
(:class:`sw2robot.editor.server.commit.Want`) must see that the rebuilt
robot is not what was asked.  The routes are found in the code, so a route
added without a case here fails.

The package is the small ``rig`` assembly of
:mod:`test_editor_name_invariants_generated` (``base`` holds ``arm``,
``leg``, ``plate`` and a ``rack``; ``arm`` turns a ``grip``).
"""
import ast
import shutil
from pathlib import Path

import pytest
import test_editor_name_invariants_generated as rigmod
from test_config_invariants import _post, _serve

from sw2robot.editor.server import commit

SERVER = Path(__file__).resolve().parent.parent / "sw2robot" / "editor" / \
    "server"

ARC = {"name": "arc_0", "type": "cylinder", "xyz": [0, 0.01, 0],
       "rpy": [0, 0, 0], "radius": 0.005, "length": 0.02}
LIMITS = ("/api/set_limits", {"limits": [
    {"child": "arm_1", "lower": -0.3, "upper": 0.8}]})

# route method -> (setup requests, the request, the request whose text is
# saved instead)
CASES = {
    "_post_set_limits": ([], LIMITS, ("/api/set_limits", {"limits": [
        {"child": "leg_1", "lower": -0.3, "upper": 0.8}]})),
    "_post_set_physics": ([], ("/api/set_physics", {"physics": [
        {"child": "arm_1", "effort": 7.5, "velocity": 2.5}]}),
        ("/api/set_physics", {"physics": [
            {"child": "leg_1", "effort": 7.5, "velocity": 2.5}]})),
    "_post_set_axis": ([], ("/api/set_axis", {"joints": ["base_1__arm_1"]}),
                       ("/api/set_axis", {"joints": ["base_1__leg_1"]})),
    "_post_set_types": ([], ("/api/set_types", {"changes": [
        {"child": "arm_1", "type": "fixed"}]}),
        ("/api/set_types", {"changes": [
            {"child": "leg_1", "type": "fixed"}]})),
    "_post_set_mimic": ([], ("/api/set_mimic", {"changes": [
        {"child": "leg_1", "master": "base_1__arm_1", "multiplier": 0.5,
         "offset": 0.1}]}),
        ("/api/set_mimic", {"changes": [
            {"child": "grip_1__finger_1", "master": "base_1__arm_1",
             "multiplier": 0.5, "offset": 0.1}]})),
    "_post_set_joint_reviewed": ([], ("/api/set_joint_reviewed",
                                      {"link": "arm_1"}),
                                 ("/api/set_joint_reviewed",
                                  {"link": "leg_1"})),
    "_post_set_exclude": ([], ("/api/set_exclude", {"name": "leg_1"}),
                          ("/api/set_exclude", {"name": "plate_1"})),
    "_post_set_material": ([], ("/api/set_material",
                                {"link": "arm_1", "density": 2700}),
                           ("/api/set_material",
                            {"link": "leg_1", "density": 2700})),
    "_post_set_masses": ([], ("/api/set_masses",
                              {"link": "arm_1", "mass": 0.5}),
                         ("/api/set_masses", {"link": "leg_1", "mass": 0.5})),
    "_post_set_link_inertial": ([], ("/api/set_link_inertial",
                                     {"link": "arm_1",
                                      "inertial": {"mass": 0.5}}),
                                ("/api/set_link_inertial",
                                 {"link": "leg_1",
                                  "inertial": {"mass": 0.5}})),
    "_post_set_mass_reviewed": ([], ("/api/set_mass_reviewed",
                                     {"link": "arm_1"}),
                                ("/api/set_mass_reviewed",
                                 {"link": "leg_1"})),
    "_post_set_mass_only": ([], ("/api/set_mass_only", {"link": "plate_1"}),
                            ("/api/set_mass_only", {"link": "rack_1"})),
    "_post_set_frame_only": ([], ("/api/set_frame_only",
                                  {"link": "plate_1"}),
                             ("/api/set_frame_only", {"link": "rack_1"})),
    "_post_set_mirror_limb": ([], ("/api/set_mirror_limb",
                                   {"link": "leg_1", "prefix": "m_"}),
                              ("/api/set_mirror_limb",
                               {"link": "arm_1", "prefix": "m_"})),
    "_post_set_color": ([], ("/api/set_color",
                             {"link": "arm_1", "color": "#ff0000"}),
                        ("/api/set_color",
                         {"link": "leg_1", "color": "#ff0000"})),
    "_post_set_collision": ([], ("/api/set_collision",
                                 {"link": "arm_1", "entry": {"primitives": [ARC]}}),
                            ("/api/set_collision",
                             {"link": "leg_1", "entry": {"primitives": [ARC]}})),
    "_post_set_base": ([], ("/api/set_base", {"link": "arm_1"}),
                       ("/api/set_base", {"link": "leg_1"})),
    # the root's frame names no link: the text of a joint edit instead
    "_post_set_root_pose": ([], ("/api/set_root_pose", {"xyz": [0.01, 0, 0]}),
                            LIMITS),
    "_post_rename": ([], ("/api/rename", {"kind": "link", "old": "arm_1",
                                          "new": "upper"}),
                     ("/api/rename", {"kind": "link", "old": "leg_1",
                                      "new": "upper"})),
    "_post_add_port": ([], ("/api/add_port", {"link": "arm_1", "name": "p"}),
                       ("/api/add_port", {"link": "leg_1", "name": "p"})),
    "_post_remove_port": ([("/api/add_port", {"link": "arm_1", "name": "p1"}),
                           ("/api/add_port", {"link": "leg_1", "name": "p2"})],
                          ("/api/remove_port", {"name": "p1"}),
                          ("/api/remove_port", {"name": "p2"})),
    "_post_reset_names": ([("/api/rename", {"kind": "link", "old": "arm_1",
                                            "new": "upper"})],
                          ("/api/reset_names", {}), LIMITS),
}

# routes this small assembly cannot take, with the test that covers them
ELSEWHERE = {
    # the rig has no closed loop to detect; its items are joint Wants
    # (want_joint), refused as in test_editor_edit_entry
    "_post_redetect_couplings": "no closed loop in the rig",
    # the SW2URDF add-in's configuration may change the whole robot
    # (EDIT_KINDS["sw2urdf"]); the rig is not add-in configured
    "_post_set_sw2urdf_mode": "kind sw2urdf owns the whole robot",
    # saved without a rebuild: test_a_variant_edit_may_not_change_the_build
    "_variant_post": "kind variant, refused when it changes a built section",
}


def _routes():
    """The route methods that save through ``edit_package``, by themselves
    or through the edit front (server/edit_front.py)."""
    out = set()
    for path in SERVER.glob("routes_*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef) and any(
                    isinstance(c, ast.Call)
                    and getattr(c.func, "id", None) == "edit_package"
                    for c in ast.walk(node)):
                out.add(node.name)
    out |= _front_routes()
    return out


def _front_routes():
    """The route methods of the edits on the edit front whose CAD function
    saves (an entry whose CAD way is a refusal saves nothing)."""
    from sw2robot.editor.server import (
        routes_collision,
        routes_joints,
        routes_links,
        routes_robot,
    )

    return {f"_post_{key}"
            for table in (routes_joints.JOINT_EDITS, routes_links.LINK_EDITS,
                          routes_robot.ROBOT_EDITS,
                          routes_collision.COLLISION_EDITS)
            for key, edit in table.items() if callable(edit.cad)}


def test_every_route_has_a_case():
    assert _routes() == set(CASES) | set(ELSEWHERE)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return rigmod._package(tmp_path_factory.mktemp("rig"), {})


def _state(pkg):
    h = commit._hist(str(pkg))
    files = {p.relative_to(pkg): p.read_bytes()
             for p in sorted(pkg.rglob("*")) if p.is_file()
             and p.parent.name != "meshes"}
    return files, list(h["undo"]), list(h["redo"])


class _Captured(Exception):
    pass


@pytest.mark.parametrize("route", sorted(CASES))
def test_a_text_that_lands_elsewhere_is_refused(route, built, tmp_path,
                                                monkeypatch):
    from sw2robot.editor.server import (
        edit_front,
        routes_collision,
        routes_robot,
    )

    # the modules that call edit_package: the edit front saves for the
    # handlers moved onto it
    mods = [m for m in (edit_front, routes_collision, routes_robot)
            if hasattr(m, "edit_package")]
    real = commit.edit_package
    pkg = tmp_path / built.name
    shutil.copytree(built, pkg)
    setup, (path, body), (opath, obody) = CASES[route]
    texts = []

    def capture(pkg_dir, yml, new_text, *a, **k):
        texts.append(new_text)
        raise _Captured()

    def swapped(pkg_dir, yml, new_text, *a, **k):
        return real(pkg_dir, yml, texts[-1], *a, **k)

    with _serve(pkg) as base:
        for p, b in setup:
            code, reply = _post(base, p, b)
            assert code == 200, (p, reply)
        # the request as asked is kept
        before = _state(pkg)
        code, reply = _post(base, path, body)
        assert code == 200, reply
        code, reply = _post(base, "/api/undo", {})
        assert code == 200 and _state(pkg)[0] == before[0]
        # the text of the other request, saved for this one, is not
        for m in mods:
            monkeypatch.setattr(m, "edit_package", capture)
        try:
            _post(base, opath, obody)
        except ValueError:      # the server's answer to _Captured
            pass
        assert texts, "the other request saved nothing"
        for m in mods:
            monkeypatch.setattr(m, "edit_package", swapped)
        before = _state(pkg)
        code, reply = _post(base, path, body)
        assert code == 409, reply
        assert _state(pkg) == before


# ------------------------------------------- edits that follow an earlier one
def _joint_to(pkg, child):
    import xml.etree.ElementTree as ET

    root = ET.parse(rigmod._urdf(pkg)).getroot()
    return next((j for j in root.findall("joint")
                 if j.find("child").get("link") == child), None), root


def test_a_port_whose_name_is_taken_is_numbered_as_the_build_numbers_it(
        built, tmp_path):
    """A second port asked as ``p1`` is built as ``p1_2``; the entry takes
    the name the build gives, and still checks the link it hangs from."""
    pkg = tmp_path / built.name
    shutil.copytree(built, pkg)
    with _serve(pkg) as base:
        for link in ("arm_1", "leg_1"):
            code, reply = _post(base, "/api/add_port",
                                {"link": link, "name": "p1",
                                 "xyz": [0, 0, 0.01]})
            assert code == 200, reply
    joint, _ = _joint_to(pkg, "p1_2")
    assert joint is not None and joint.find("parent").get("link") == "leg_1"


def test_a_range_edit_that_makes_a_mass_only_child_move_is_kept(
        built, tmp_path):
    """A continuous range on the fixed joint of a mass-only link changes
    its type: the build gives the link its shape back, which the edit owns
    as a type edit would."""
    pkg = tmp_path / built.name
    shutil.copytree(built, pkg)
    with _serve(pkg) as base:
        code, reply = _post(base, "/api/set_types", {"changes": [
            {"child": "leg_1", "type": "mass_only"}]})
        assert code == 200, reply
        _, root = _joint_to(pkg, "leg_1")
        leg = root.find("link[@name='leg_1']")
        assert leg.find("visual") is None
        code, reply = _post(base, "/api/set_limits", {"limits": [
            {"child": "leg_1", "continuous": True}]})
        assert code == 200, reply
        assert reply["applied"] == ["leg_1"]
    joint, root = _joint_to(pkg, "leg_1")
    assert joint.get("type") == "continuous"
    assert root.find("link[@name='leg_1']/visual") is not None


def test_a_density_edit_is_judged_by_the_density_the_build_weighs_with(
        built, tmp_path):
    """The edit is kept when the build weighs the link with the density
    asked (its stamp says so), whatever mass the build makes of it."""
    import trimesh

    from sw2robot.exporter.names import link_stamps

    pkg = tmp_path / built.name
    shutil.copytree(built, pkg)
    trimesh.creation.box((0.01, 0.02, 0.03)).export(pkg / "meshes" / "arm.stl")
    rigmod._build(pkg)
    with _serve(pkg) as base:
        code, reply = _post(base, "/api/set_material",
                            {"link": "arm_1", "density": 1000})
        assert code == 200, reply
    assert link_stamps(str(rigmod._urdf(pkg)))["arm_1"]["density"] == "1000"
