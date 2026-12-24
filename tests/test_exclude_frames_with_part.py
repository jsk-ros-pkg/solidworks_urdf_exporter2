"""A frame goes with its part when a request deletes both.

Delete on a subtree (and the Delete button for ticked links) sends every
link below the picked one, the frames on those parts included.  A frame is
not a part, so ``exclude:`` cannot name it -- but its part is in the same
request, and excluding the part takes the frame with it.  A frame whose part
is not in the request is still refused, naming it, with nothing saved.
"""

from types import SimpleNamespace

from test_config_invariants import (
    ROOT,
    _build,
    _copy_example,
    _ok,
    _post,
    _serve,
    _served,
    _urdf_path,
)

from sw2robot.editor.server.joint_rows import frames_riding_on

EXAMPLE = ROOT / "examples" / "hook_robot"


def _with_port(tmp_path, parent):
    pkg = tmp_path / EXAMPLE.name
    _copy_example(EXAMPLE, pkg)
    yml = pkg / f"{pkg.name}.joints.yaml"
    yml.write_text(yml.read_text(encoding="utf-8")
                   + f"ports:\n- parent: {parent}\n", encoding="utf-8", newline="\n")
    _build(pkg)
    return pkg, yml


def test_delete_a_part_with_its_port_and_undo(tmp_path):
    pkg, yml = _with_port(tmp_path, "hook_1")
    names = set(_served(pkg).names.values())
    assert {"hook_1", "dummy_link"} <= names
    text = yml.read_bytes()
    with _serve(pkg) as base:
        _ok(base, "/api/set_exclude",
            {"names": ["hook_1", "dummy_link"], "on": True})
        after = set(_served(pkg).names.values())
        assert after == names - {"hook_1", "dummy_link"}
        # the port's entry stays, so restoring brings it back
        assert "ports:" in yml.read_text(encoding="utf-8")
        _ok(base, "/api/undo", {})
        assert yml.read_bytes() == text
        assert set(_served(pkg).names.values()) == names
        _ok(base, "/api/set_exclude",
            {"names": ["hook_1", "dummy_link"], "on": True})
        _ok(base, "/api/set_exclude", {"clear": True})
        assert set(_served(pkg).names.values()) == names


def test_a_frame_of_another_part_is_still_refused(tmp_path):
    pkg, yml = _with_port(tmp_path, "hook_1")
    text, urdf = yml.read_bytes(), _urdf_path(pkg).read_bytes()
    with _serve(pkg) as base:
        for body, refused in (
                ({"names": ["arm_1", "dummy_link"], "on": True},
                 "dummy_link"),
                ({"name": "dummy_link"}, "dummy_link"),
                ({"names": ["hook_1", "no_such_link"], "on": True},
                 "no_such_link")):
            code, reply = _post(base, "/api/set_exclude", body)
            assert code == 400, (body, reply)
            assert "not a part" in reply["error"]
            assert reply["error"].endswith(": " + refused), reply
            assert yml.read_bytes() == text
            assert _urdf_path(pkg).read_bytes() == urdf


def _model(ports):
    comps = [SimpleNamespace(name=n, link_name=n + "_link")
             for n in ("base", "arm", "plate")]
    return SimpleNamespace(components=comps, ports=[
        SimpleNamespace(name=f, parent_link=p) for f, p in ports])


def test_a_frame_on_a_frame_rides_on_the_part():
    model = _model([("tool", "plate_link"), ("tip", "tool"),
                    ("cam", "arm_link")])
    assert frames_riding_on(model, ["plate"]) == {"tool", "tip"}
    assert frames_riding_on(model, ["plate_link", "arm"]) == {
        "tool", "tip", "cam"}
    assert frames_riding_on(model, ["base", "tool"]) == set()


QUADRUPED = ROOT / "examples" / "quadruped"


def _quadruped(tmp_path, port=False, frame=False):
    import json

    pkg = tmp_path / QUADRUPED.name
    _copy_example(QUADRUPED, pkg)
    yml = pkg / f"{pkg.name}.joints.yaml"
    if port:
        yml.write_text(yml.read_text(encoding="utf-8")
                       + "ports:\n- parent: shin_1\n", encoding="utf-8", newline="\n")
    if frame:
        graph = json.loads((pkg / "graph.json").read_text(encoding="utf-8"))
        shin = next(c for c in graph["components"]
                    if c["link_name"] == "shin_1")
        eye = [1.0 if i % 5 == 0 else 0.0 for i in range(16)]
        graph["part_coordinate_systems"] = {shin["part_path"]: [
            {"name": "tip", "document_from_frame": eye}]}
        (pkg / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    _build(pkg)
    return pkg, yml


def _subtree(model, top):
    """URDF link names of ``top`` and every link below it."""
    kids = {}
    for j in model.joints.values():
        kids.setdefault(model.names[j.parent], []).append(
            model.names[j.child])
    out, todo = [], [top]
    while todo:
        n = todo.pop()
        out.append(n)
        todo += kids.get(n, [])
    return out


def test_delete_a_thigh_with_a_port_on_its_shin(tmp_path):
    pkg, yml = _quadruped(tmp_path, port=True)
    model = _served(pkg)
    names = set(model.names.values())
    assert len(names) == 10
    sub = _subtree(model, "front_left_thigh")
    assert set(sub) == {"front_left_thigh", "front_left_shin", "dummy_link"}
    text = yml.read_bytes()
    with _serve(pkg) as base:
        _ok(base, "/api/set_exclude", {"names": sub, "on": True})
        assert len(_served(pkg).names) == 7
        _ok(base, "/api/undo", {})
        assert yml.read_bytes() == text
        assert set(_served(pkg).names.values()) == names


def test_delete_a_shin_with_a_cad_coordinate_system(tmp_path):
    pkg, yml = _quadruped(tmp_path, frame=True)
    model = _served(pkg)
    names = set(model.names.values())
    sub = _subtree(model, "front_left_shin")
    assert len(sub) == 2, sub        # the shin and its frame
    with _serve(pkg) as base:
        _ok(base, "/api/set_exclude", {"names": sub, "on": True})
        assert set(_served(pkg).names.values()) == names - set(sub)
        _ok(base, "/api/set_exclude", {"clear": True})
        assert set(_served(pkg).names.values()) == names
