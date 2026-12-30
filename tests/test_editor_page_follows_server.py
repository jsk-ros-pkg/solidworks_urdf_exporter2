"""The editor page reads what the server holds in one place each.

* The undo / redo buttons are read by ``loadRobot`` for every robot it loads,
  so a reload, another package or a fresh page shows them right; an edit
  that reloads does not ask again.
* A link's settings (mass, material, frame-only) are edited through
  ``applyLinkEdit``, which shows the server's value again when the edit is
  refused, so no control keeps a value the server did not take.
* The drawn robot moves without a reload in ``seatRobot`` alone, which tells
  the views derived from it (``ROBOT_REPOSED``).
* The frame a link's URDF numbers are written in is asked of ``urdfFrameOf``
  (root-frame.js): after an in-place root pose the drawn root link keeps its
  load-time frame, and no other module reads that offset itself.
* A view that takes the rebuilt URDF in place reads it through
  ``fetchServedUrdf`` (load.js), the file a reload loads.

The browser test ``tests/e2e/verify_page_follows_server.mjs`` shows the
behaviour; these checks make a new copy of one of the rules fail.
"""
import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "sw2robot" / "editor" / "web"

# the link settings whose controls applyLinkEdit puts back after a refusal
_LINK_SETTINGS = ("/api/set_masses", "/api/set_material", "/api/set_frame_only",
                  "/api/set_mass_only", "/api/set_mass_reviewed",
                  "/api/set_link_inertial")


def _sources():
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(WEB.glob("*.js"))}


def _function_body(src, name):
    start = re.search(rf"export (async )?function {name}\(", src).start()
    end = src.find("\n}\n", start)
    return src[start:end]


def _reload_then_history(text):
    # `await loadRobot(...)` and, on the next line, refreshHistory()
    return re.findall(r"await loadRobot\([^\n]*\n\s*refreshHistory\(\)", text)


def test_load_robot_reads_the_history():
    body = _function_body(_sources()["load.js"], "loadRobot")
    assert "refreshHistory()" in body


def test_no_edit_reads_the_history_again_after_a_reload():
    found = [name for name, text in _sources().items() if _reload_then_history(text)]
    assert found == []


def test_the_check_sees_a_reload_followed_by_a_history_read():
    text = ("      await loadRobot(packageState.currentInfo, { keepPose: true });\n"
            "      refreshHistory();\n")
    assert _reload_then_history(text)


# sends a link setting on its own; mass-editor.js hands its routes to
# applyLinkEdit as `apply(post(...))`, where `post` only builds the arguments
_OWN_SEND = r"await\s+post\(\s*'{}'"
# the material of a whole box selection, one link after another: not a
# control that shows one link's value (only gets shorter)
_LEFT = {"batch-look.js"}


def test_link_settings_are_posted_through_apply_link_edit_only():
    found = []
    for name, text in _sources().items():
        if name in _LEFT:
            continue
        for route in _LINK_SETTINGS:
            for m in re.finditer(_OWN_SEND.format(re.escape(route)), text):
                found.append(f"{name}:{text[:m.start()].count(chr(10)) + 1} {route}")
    assert found == []


def test_a_refused_link_edit_shows_the_server_value_again():
    body = _function_body(_sources()["mass-editor.js"], "applyLinkEdit")
    catch = body[body.index("catch"):]
    assert "showServerLinkState()" in catch[:catch.index("return false")]


def test_only_seat_robot_moves_the_drawn_robot_in_place():
    moves = re.compile(r"\.decompose\(\s*viewer\.robot\.position")
    found = [name for name, text in _sources().items() if moves.search(text)]
    assert found == ["root-frame.js"]
    body = _function_body(_sources()["root-frame.js"], "seatRobot")
    assert "ROBOT_REPOSED" in body


def test_only_root_frame_knows_the_in_place_root_offset():
    found = [name for name, text in _sources().items()
             if re.search(r"\brootDelta\b", text) and name != "root-frame.js"]
    assert found == []
    assert not re.search(r"export\s+let\s+rootDelta", _sources()["root-frame.js"])


def test_the_served_urdf_is_read_through_one_function():
    found = [name for name, text in _sources().items()
             if re.search(r"fetch\(\s*servedUrdfUrl\(", text)]
    assert found == ["load.js"]
    body = _function_body(_sources()["load.js"], "fetchServedUrdf")
    assert "servedUrdfUrl(" in body


def test_an_in_place_root_pose_takes_the_rebuilt_urdf():
    body = _function_body(_sources()["root-frame.js"], "rootPoseApplied")
    assert "fetchServedUrdf(" in body
    assert "refreshCompMeta()" in body
