"""View orientation menu on the space bar and a navigation gizmo (#574).

Space over the viewer opens a menu of the standard views, and a small axis
widget in a viewer corner snaps the camera to an axis when clicked.  Both must
share the view-direction table in ``camera-reroot.js``.

These checks read the web files as text, so they run without node or a
browser; ``tests/e2e/verify_shortcuts.mjs`` drives the real page.
"""
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import ClassVar

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "sw2robot" / "editor" / "web"

VIEW_NAMES = {"iso", "front", "back", "left", "right", "top", "bottom"}
AXIS_VIEWS = {
    "+x": ("front", [1, 0, 0]), "-x": ("back", [-1, 0, 0]),
    "+y": ("right", [0, 1, 0]), "-y": ("left", [0, -1, 0]),
    "+z": ("top", [0, 0, 1]), "-z": ("bottom", [0, 0, -1]),
}
TRIAD_HEX = ("0xe53935", "0x43a047", "0x1e88e5")


def _read(name):
    path = WEB / name
    exists = path.is_file()
    assert exists, f"web/{name} does not exist"
    return path.read_text(encoding="utf-8")


def _block(src, opener):
    """Text between the brace that ends ``opener`` and its matching brace."""
    start = src.index(opener) + len(opener) - 1
    depth = 0
    for i in range(start, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[start + 1:i]
    raise AssertionError(f"unbalanced braces after {opener!r}")


def _views():
    body = _block(_read("camera-reroot.js"), "const VIEWS = {")
    body = re.sub(r"//[^\n]*", "", body)
    return {name: [int(n) for n in vec.split(",")]
            for name, vec in re.findall(r"(\w+):\s*\[([-\d,\s]+)\]", body)}


def _gizmo_axes():
    src = _read("view-nav.js")
    assert "GIZMO_AXES" in src, "view-nav.js has no GIZMO_AXES table"
    body = _block(src, src[src.index("GIZMO_AXES"):].split("{", 1)[0] + "{")
    return dict(re.findall(r"'([+-][xyz])':\s*'(\w+)'", body))


class _Tree(HTMLParser):
    """Each element's attributes plus the ids of the elements around it."""
    VOID: ClassVar[frozenset[str]] = frozenset({
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "source", "track", "wbr",
    })

    def __init__(self):
        super().__init__()
        self.stack = []
        self.elems = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.elems.append((tag, a, [x.get("id") for x in self.stack]))
        if tag not in self.VOID:
            self.stack.append(a)

    def handle_endtag(self, tag):
        if tag not in self.VOID and self.stack:
            self.stack.pop()


def _html():
    tree = _Tree()
    tree.feed(_read("index.html"))
    return tree.elems


def _by_id(elems, eid):
    found = [e for e in elems if e[1].get("id") == eid]
    assert found, f"index.html has no #{eid}"
    return found[0]


def test_view_table_is_single_source():
    views = _views()
    assert set(views) == VIEW_NAMES
    for f in sorted(WEB.glob("*.js")):
        if f.name == "camera-reroot.js":
            continue
        src = f.read_text(encoding="utf-8")
        assert "VIEWS = {" not in src, f"{f.name} keeps its own view table"
        assert not re.search(r"\[\s*1,\s*1,\s*1\s*\]", src), \
            f"{f.name} repeats the iso direction"
    nav = _read("view-nav.js")
    assert re.search(r"import\s*\{[^}]*\bsetView\b[^}]*\}\s*from\s*"
                     r"'\./camera-reroot\.js'", nav), \
        "view-nav.js does not import setView from camera-reroot.js"


def test_gizmo_axes_map_to_matching_views():
    views = _views()
    axes = _gizmo_axes()
    assert set(axes) == set(AXIS_VIEWS), f"gizmo axes: {sorted(axes)}"
    for axis, (name, vec) in AXIS_VIEWS.items():
        assert axes[axis] == name, f"{axis} opens {axes[axis]}, not {name}"
        assert views[name] == vec, f"VIEWS.{name} is {views[name]}, not {vec}"


def test_menu_lists_every_view():
    elems = _html()
    _tag, menu, parents = _by_id(elems, "viewmenu")
    assert "viewwrap" in parents, "#viewmenu is not inside #viewwrap"
    assert "hidden" in menu, "#viewmenu is not hidden at load"
    items = [a["data-v"] for _t, a, p in elems
             if "viewmenu" in p and "data-v" in a]
    assert items.count("normal") == 1, f"menu items: {items}"
    buttons = {a["data-v"] for t, a, p in elems
               if t == "button" and "views" in p and "data-v" in a}
    assert set(items) - {"normal"} == set(_views())
    assert buttons == {"iso"}


def test_gizmo_element_present():
    elems = _html()
    _tag, _a, parents = _by_id(elems, "navgizmo")
    assert "viewwrap" in parents, "#navgizmo is not inside #viewwrap"
    css = _read("style.css")
    rule = re.search(r"#navgizmo\s*\{([^}]*)\}", css)
    assert rule, "style.css has no #navgizmo rule"
    assert "position" in rule.group(1) and re.search(
        r"\btop\s*:", rule.group(1)) and re.search(
        r"\bright\s*:", rule.group(1)), "#navgizmo is not corner-placed"
    assert re.search(r"#viewmenu\s*\{", css), "style.css has no #viewmenu rule"
    assert "import './view-nav.js';" in _read("main.js")


def test_space_handler_guarded():
    nav = _read("view-nav.js")
    assert "keydown" in nav
    assert "ev.code === 'Space'" in nav or "ev.key === ' '" in nav
    guard = re.search(r"/INPUT\|SELECT\|TEXTAREA/", _read("batch-look.js"))
    assert guard, "batch-look.js lost its focused-field guard"
    assert "/INPUT|SELECT|TEXTAREA/" in nav and "isContentEditable" in nav, \
        "Space is not ignored while a field has focus"
    for mod in ("ctrlKey", "metaKey", "altKey"):
        assert mod in nav, f"Space handler ignores {mod}"
    assert "'Escape'" in nav, "Esc does not close the menu"
    assert "pointerdown" in nav, "an outside click does not close the menu"


def test_gizmo_uses_triad_colours():
    frames = _read("frames.js")
    m = re.search(r"export\s+const\s+TRIAD_COLORS\s*=\s*([^;]+);", frames)
    assert m, "frames.js does not export TRIAD_COLORS"
    assert all(h in m.group(1).lower() for h in TRIAD_HEX)
    nav = _read("view-nav.js")
    assert re.search(r"import\s*\{[^}]*\bTRIAD_COLORS\b[^}]*\}\s*from\s*"
                     r"'\./frames\.js'", nav), \
        "view-nav.js does not import TRIAD_COLORS from frames.js"
    assert not any(h in nav.lower() for h in TRIAD_HEX), \
        "view-nav.js repeats the triad colours"


def test_gizmo_drag_uses_world_y():
    nav = _read("view-nav.js")
    drag = _block(nav, "gizmo.addEventListener('pointermove', ev => {")
    assert "if (!gesture.dragging) { camera.up.set(0, 1, 0); }" in drag
    assert "spherical.setFromVector3(offset);" in drag
    assert "spherical.makeSafe();" in drag
    assert "applyQuaternion" not in drag


def test_gizmo_respects_prevented_keys():
    nav = _read("view-nav.js")
    keydown = _block(nav, "gizmo.addEventListener('keydown', ev => {")
    assert keydown.index("if (ev.defaultPrevented) { return; }") < keydown.index("setView(")


def test_face_normal_keeps_camera_side():
    nav = _read("view-nav.js")
    assert "viewer.camera.position.clone().sub(viewer.controls.target)" in nav
    assert "if (dir.dot(cameraSide) < 0) { dir.negate(); }" in nav


def test_heat_legend_has_its_own_corner():
    elems = _html()
    assert "viewwrap" in _by_id(elems, "navcorner")[2]
    assert "navcorner" not in _by_id(elems, "navgizmo")[2]
    assert "getElementById('navcorner').appendChild(el)" in _read("mass-heatmap.js")
    css = _read("style.css")
    corner = _block(css, "#navcorner {")
    assert "flex-direction: column;" in corner
    assert "pointer-events: auto;" in _block(css, "#navgizmo {")
    assert "pointer-events: auto;" in _block(css, "#heatlegend {")


def test_view_menu_is_ignored_while_an_overlay_is_visible():
    nav = _read("view-nav.js")
    elems = _html()
    keydown = _block(nav, "window.addEventListener('keydown', ev => {")
    guard = _block(_read("dom.js"), "function hasVisibleOverlay() {")
    for overlay in ("fsmodal", "cfgmodal", "exclpop", "loadbackdrop"):
        _by_id(elems, overlay)
        assert f"#{overlay}" in guard
    assert keydown.index("hasVisibleOverlay()") < keydown.index("openMenu(pointer)")
    assert "el.getClientRects().length" in guard
    for module in ("batch-look.js", "root-frame.js"):
        handler = _block(_read(module), "window.addEventListener('keydown', ev => {")
        assert "hasVisibleOverlay()" in handler


def _extra_langs():
    src = _read("i18n.js")
    block = src[src.index("const LANGS = ["):]
    block = block[:block.index("];")]
    return [c for c in re.findall(r"code: '([^']+)'", block)
            if c not in ("en", "ja")]


def test_new_i18n_keys_in_every_language():
    src = _read("i18n.js")
    pattern = r"^\s*'(vm\.[\w.]+|t\.(?:gizmo|iso))':"
    keys = set(re.findall(pattern, src, re.M))
    assert keys == {f"vm.{name}" for name in VIEW_NAMES | {"title", "normal"}} | {"t.gizmo", "t.iso"}
    for key in keys:
        entry = _block(src, f"'{key}': {{")
        assert re.search(r"\ben:", entry) and re.search(r"\bja:", entry), \
            f"{key} lacks en or ja"
    for code in _extra_langs():
        other = _read(f"i18n.{code}.js")
        assert set(re.findall(pattern, other, re.M)) == keys, \
            f"i18n.{code}.js has different view navigation keys"


def test_readme_lists_space():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    has_row = re.search(r"^\|\s*`Space`", readme, re.M) is not None
    assert has_row, "README keyboard table has no Space row"
