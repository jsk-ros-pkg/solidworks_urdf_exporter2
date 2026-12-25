"""URDF-input mode: the .sw2robot.json sidecar depends only on the edits it
holds, not on the order edits, undos and redos reached them.

A tiny plain URDF (base -> arm -> plate -> tip) made here; the history is
driven the way the editor does it (snapshot with ``_um_overlay_json``,
restore with ``_um_restore``, which saves through ``core.save_state``).
"""

import random

import pytest

from sw2robot.editor import core
from sw2robot.editor.server import urdf_mode as um

URDF = """<?xml version="1.0"?>
<robot name="toy">
  <link name="base"/><link name="arm"/><link name="plate"/><link name="tip"/>
  <joint name="travel" type="prismatic">
    <parent link="base"/><child link="arm"/><axis xyz="1 0 0"/>
    <limit lower="0" upper="1" effort="1" velocity="1"/>
  </joint>
  <joint name="offset_travel" type="revolute">
    <parent link="arm"/><child link="plate"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
  <joint name="plate_tip" type="revolute">
    <parent link="plate"/><child link="tip"/><axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
</robot>
"""

JOINTS = ("travel", "offset_travel", "plate_tip")
LINKS = ("base", "arm", "plate", "tip")
EDITS = (
    [lambda s, j=j, t=t: core.set_joint_type(s, j, t)
     for j in JOINTS for t in ("fixed", "floating", "revolute")]
    + [lambda s, link=link, c=c: core.set_color(s, link, c)
       for link in LINKS for c in ("#ff0000", "#00ff00")])


@pytest.fixture
def state(tmp_path):
    (tmp_path / "urdf").mkdir()
    (tmp_path / "urdf" / "toy.urdf").write_text(URDF, encoding="utf-8")
    st = um._um_load(str(tmp_path), "urdf/toy.urdf")
    yield st
    um._um_close()


def _bytes(st):
    um._um_save(st)
    return core.state_path(st).read_bytes()


def _edit(st, fn):
    snap = um._um_overlay_json(st)
    fn(st)
    um._um_save(st)
    um._um["undo"].append(snap)
    um._um["redo"].clear()


def _undo(st):
    um._um["redo"].append(um._um_overlay_json(st))
    um._um_restore(um._um["undo"].pop())


def _redo(st):
    um._um["undo"].append(um._um_overlay_json(st))
    um._um_restore(um._um["redo"].pop())


def test_undo_redo_gives_back_the_same_bytes(state):
    rng = random.Random(7)
    for _ in range(60):
        r = rng.random()
        if r < 0.2 and um._um["undo"]:
            _undo(state)
        elif r < 0.35 and um._um["redo"]:
            _redo(state)
        else:
            _edit(state, rng.choice(EDITS))
            after = _bytes(state)
            _undo(state)
            _redo(state)
            assert _bytes(state) == after


def test_two_ways_to_the_same_edits_give_the_same_bytes(state):
    a = [EDITS[1], EDITS[3], EDITS[len(EDITS) - 1]]
    for fn in a:
        _edit(state, fn)
    first = _bytes(state)
    for _ in a:
        _undo(state)
    for fn in reversed(a):
        _edit(state, fn)
    assert _bytes(state) == first


def test_old_unsorted_sidecar_loads_and_resaves_without_loss(state):
    import json
    core.set_joint_type(state, "travel", "floating")
    core.set_joint_type(state, "offset_travel", "fixed")
    data = json.loads(state.model_dump_json())
    # an older version wrote the overlay in insertion order
    data["edits"] = {k: data["edits"][k] for k in ("travel", "offset_travel")}
    p = core.state_path(state)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8", newline="\n")
    loaded = core.load_state(p)
    assert loaded.edits == state.edits
    core.save_state(loaded, p)
    again = json.loads(p.read_text(encoding="utf-8"))
    assert again["edits"] == data["edits"]
    assert list(again["edits"]) == ["offset_travel", "travel"]


def test_an_entry_with_nothing_set_is_written_as_no_entry(state):
    core.set_joint_type(state, "travel", "floating")
    first = _bytes(state)
    snap = um._um_overlay_json(state)
    state.edit_for("plate_tip")
    state.link_edit_for("tip").mass_only = False
    assert _bytes(state) == first
    assert um._um_overlay_json(state) == snap

# --- through the editor's own routes ----------------------------------------
# Every URDF-mode edit goes through _um_reply, the one place that keeps or
# drops it; undo and redo through /api/undo and /api/redo.

SERVED = """<?xml version="1.0"?>
<robot name="toy">
  <material name="red"><color rgba="1 0 0 1"/></material>
  <link name="base"/>
  <link name="arm"/>
  <link name="plate">
    <visual><geometry><box size="0.1 0.1 0.01"/></geometry>
      <material name="red"/></visual>
  </link>
  <link name="tip">
    <inertial><origin xyz="0.01 0 0.02" rpy="0 0 0"/><mass value="0.3"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.0025"/>
    </inertial>
  </link>
  <joint name="travel" type="prismatic">
    <parent link="base"/><child link="arm"/><axis xyz="1 0 0"/>
    <limit lower="0" upper="1" effort="1" velocity="1"/>
  </joint>
  <joint name="offset_travel" type="revolute">
    <parent link="arm"/><child link="plate"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
  <joint name="plate_tip" type="revolute">
    <parent link="plate"/><child link="tip"/><axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
</robot>
"""

TIP_INERTIAL = {"link": "tip", "mass": 0.3, "com": [0.01, 0, 0.02],
                "inertia": [0.001, 0, 0, 0.002, 0, 0.0025]}

# one request per kind of URDF-mode edit, each asking for what the robot
# already has
NO_OPS = {
    "limits": ("/api/set_limits",
               {"limits": [{"child": "arm", "lower": 0, "upper": 1}]}),
    "physics": ("/api/set_physics",
                {"physics": [{"child": "plate", "effort": 1,
                              "velocity": 1}]}),
    "type": ("/api/set_types",
             {"changes": [{"child": "arm", "type": "prismatic"}]}),
    "mimic": ("/api/set_mimic",
              {"changes": [{"child": "tip", "clear": True}]}),
    "axis": ("/api/set_axis", {"joints": ["plate_tip", "plate_tip"]}),
    "color": ("/api/set_color", {"link": "plate", "color": "#ff0000"}),
    "color_reset": ("/api/set_color", {"link": "arm", "color": None}),
    "inertial": ("/api/set_inertial", TIP_INERTIAL),
    "rename": ("/api/rename",
               {"kind": "joint", "old": "travel", "new": "travel"}),
    "rename_reset": ("/api/rename",
                     {"kind": "joint", "old": "travel", "new": ""}),
    "reset_names": ("/api/reset_names", {}),
}

# (edit, its opposite) per kind
OPPOSITES = {
    "limits": (("/api/set_limits",
                {"limits": [{"child": "plate", "lower": -0.5, "upper": 1}]}),
               ("/api/set_limits",
                {"limits": [{"child": "plate", "lower": -1, "upper": 1}]})),
    "physics": (("/api/set_physics",
                 {"physics": [{"child": "plate", "damping": 0.1}]}),
                ("/api/set_physics",
                 {"physics": [{"child": "plate", "damping": None}]})),
    "type": (("/api/set_types",
              {"changes": [{"child": "arm", "type": "fixed"}]}),
             ("/api/set_types",
              {"changes": [{"child": "arm", "type": "prismatic"}]})),
    "axis": (("/api/set_axis", {"joints": ["plate_tip"]}),
             ("/api/set_axis", {"joints": ["plate_tip"]})),
    "inertial": (("/api/set_inertial", {**TIP_INERTIAL, "mass": 0.5}),
                 ("/api/set_inertial", TIP_INERTIAL)),
    "color": (("/api/set_color", {"link": "arm", "color": "#00ff00"}),
              ("/api/set_color", {"link": "arm", "color": None})),
    "mass_only": (("/api/set_types",
                   {"changes": [{"child": "tip", "type": "mass_only"}]}),
                  ("/api/set_types",
                   {"changes": [{"child": "tip", "type": "revolute"}]})),
    "rename": (("/api/rename",
                {"kind": "joint", "old": "travel", "new": "slide"}),
               ("/api/rename",
                {"kind": "joint", "old": "slide", "new": ""})),
    "reset_names": (("/api/rename",
                     {"kind": "joint", "old": "travel", "new": "slide"}),
                    ("/api/reset_names", {})),
    "mimic": (("/api/set_mimic",
               {"changes": [{"child": "tip", "master": "offset_travel",
                             "multiplier": 1.0, "offset": 0.0}]}),
              ("/api/set_mimic",
               {"changes": [{"child": "tip", "clear": True}]})),
}

# edits that change the robot, of every kind, for the random walk
CHANGES = [
    *(("/api/set_types", {"changes": [{"child": c, "type": t}]})
      for c in ("arm", "plate", "tip")
      for t in ("fixed", "floating", "revolute", "mass_only")),
    *(("/api/set_color", {"link": n, "color": c})
      for n in ("arm", "plate", "tip") for c in ("#00ff00", None)),
    *(("/api/set_limits", {"limits": [{"child": c, "lower": lo,
                                       "upper": 0.5}]})
      for c in ("plate", "tip") for lo in (-0.5, -1)),
    *(("/api/set_physics", {"physics": [{"child": c, "damping": d}]})
      for c in ("plate", "tip") for d in (0.1, None)),
    ("/api/set_axis", {"joints": ["offset_travel"]}),
    ("/api/set_mimic", {"changes": [{"child": "tip",
                                     "master": "offset_travel"}]}),
    ("/api/set_mimic", {"changes": [{"child": "tip", "clear": True}]}),
    ("/api/set_inertial", {**TIP_INERTIAL, "mass": 0.5}),
    ("/api/set_inertial", TIP_INERTIAL),
    ("/api/rename", {"kind": "joint", "old": "travel", "new": "slide"}),
    ("/api/reset_names", {}),
]


@pytest.fixture
def served(tmp_path):
    """A running editor on a plain URDF package; yields (post, sidecar)."""
    import json
    import socket
    import threading
    import urllib.error
    import urllib.request

    from sw2robot.editor import webserver

    (tmp_path / "urdf").mkdir()
    (tmp_path / "urdf" / "toy.urdf").write_text(SERVED, encoding="utf-8",
                                                newline="\n")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free = s.getsockname()[1]
    httpd, port = webserver._bind_free_port(webserver._Handler, free)
    threading.Thread(target=httpd.serve_forever,
                     kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    def call(path, body=None):
        req = urllib.request.Request(
            base + path, method="GET" if body is None else "POST",
            data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        code, _ = call(f"/api/open?path={tmp_path}")
        assert code == 200 and webserver._um["state"] is not None
        yield call, tmp_path / "toy.sw2robot.json"
    finally:
        httpd.shutdown()
        httpd.server_close()
        um._um_close()


def _file(sidecar):
    """The sidecar's bytes, None when there is none."""
    return sidecar.read_bytes() if sidecar.exists() else None


def _steps():
    return len(um._um["undo"]), len(um._um["redo"])


@pytest.mark.parametrize("kind", sorted(NO_OPS))
def test_edit_to_the_value_already_there_writes_nothing(served, kind):
    call, sidecar = served
    path, body = NO_OPS[kind]
    code, _ = call(path, body)
    assert code == 200
    assert not sidecar.exists() and _steps() == (0, 0)

    # with edits saved and a redo step waiting
    for change in (("/api/set_color", {"link": "tip", "color": "#0000ff"}),
                   ("/api/set_types",
                    {"changes": [{"child": "plate", "type": "fixed"}]})):
        assert call(*change)[0] == 200
    assert call("/api/undo", {})[0] == 200
    before, steps = _file(sidecar), _steps()
    assert before is not None and steps == (1, 1)
    code, _ = call(path, body)
    assert code == 200
    assert _file(sidecar) == before and _steps() == steps


def test_reply_to_an_edit_that_changes_nothing_is_what_is_kept(served):
    call, sidecar = served
    code, r = call("/api/set_color", {"link": "plate", "color": "#FF0000"})
    assert code == 200 and r == {"link": "plate", "color": None}
    code, r = call("/api/set_inertial", TIP_INERTIAL)
    assert code == 200
    assert r == {"link": "tip", "mass": None, "com": None, "inertia": None}
    assert not um._um["state"].link_edits
    # an edit that does change the robot answers with what it set
    code, r = call("/api/set_color", {"link": "plate", "color": "#00FF00"})
    assert code == 200 and r == {"link": "plate", "color": "#00ff00"}
    code, r = call("/api/set_inertial", {**TIP_INERTIAL, "mass": 0.5})
    assert code == 200 and r["mass"] == 0.5


@pytest.mark.parametrize("kind", sorted(OPPOSITES))
def test_an_edit_and_its_opposite_give_back_the_bytes(served, kind):
    call, sidecar = served
    assert call("/api/set_color", {"link": "tip", "color": "#0000ff"})[0] \
        == 200
    before = _file(sidecar)
    edit, opposite = OPPOSITES[kind]
    assert call(*edit)[0] == 200
    assert _file(sidecar) != before
    assert call(*opposite)[0] == 200
    assert _file(sidecar) == before


def test_random_edits_undo_and_redo_give_back_the_bytes(served):
    call, sidecar = served
    rng = random.Random(11)
    for _ in range(80):
        r = rng.random()
        if r < 0.15 and um._um["undo"]:
            assert call("/api/undo", {})[0] == 200
            continue
        if r < 0.25 and um._um["redo"]:
            assert call("/api/redo", {})[0] == 200
            continue
        before, steps = _file(sidecar), _steps()
        # refused (a ring of mimics, a type that takes no mimic) or not
        assert call(*rng.choice(CHANGES))[0] in (200, 400, 409)
        after = _file(sidecar)
        if _steps() == steps:            # changed nothing: nothing written
            assert after == before
            continue
        assert call("/api/undo", {})[0] == 200
        if before is not None:
            assert _file(sidecar) == before
        assert call("/api/redo", {})[0] == 200
        assert _file(sidecar) == after


def test_two_ways_to_the_same_edits_through_the_editor(served):
    call, sidecar = served
    plate_fixed = ("/api/set_types",
                   {"changes": [{"child": "plate", "type": "fixed"}]})
    # a detour through mass-only and a colour set and taken back
    for edit in (("/api/set_types",
                  {"changes": [{"child": "tip", "type": "mass_only"}]}),
                 ("/api/set_color", {"link": "arm", "color": "#00ff00"}),
                 plate_fixed,
                 ("/api/set_color", {"link": "arm", "color": None}),
                 ("/api/set_types",
                  {"changes": [{"child": "tip", "type": "revolute"}]})):
        assert call(*edit)[0] == 200
    detour = _file(sidecar)
    while um._um["undo"]:
        assert call("/api/undo", {})[0] == 200
    for edit in (("/api/set_types",
                  {"changes": [{"child": "tip", "type": "revolute"}]}),
                 plate_fixed):
        assert call(*edit)[0] == 200
    assert _file(sidecar) == detour
