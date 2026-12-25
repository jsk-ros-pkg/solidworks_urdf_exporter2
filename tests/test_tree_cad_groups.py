"""The editor's link tree groups rows by CAD sub-assembly (issue #596).

The side panel used to nest rows only by kinematic parent.  On a model whose
parts are mostly fixed to the base, nearly every row then sits flat under the
root and there is nothing to fold.  The "subassembly" tree mode shows one
collapsible header row per sub-assembly instance, nested as in the
FeatureManager tree, with the link rows inside.  It changes only the view.

The fixture is the bundled ``examples/jefy`` package, which has nested
sub-assemblies (``body_servo_krs-1/KRS3300-1/...``, ``leg_left_krs-1/
foot_left_krs-1/...``).  It is built into a temporary copy, opened in the real
web editor and driven in headless Chromium.

The test needs a Chromium build (CHROME_PATH, or Chrome/Edge/Chromium found on
the machine) and the ``websockets`` package; it is skipped without either.
"""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _chromium():
    cands = [os.environ.get("CHROME_PATH")]
    for name in ("google-chrome", "google-chrome-stable", "chromium",
                 "chromium-browser", "chrome", "msedge"):
        cands.append(shutil.which(name))
    cands += [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    for c in cands:
        if c and Path(c).is_file():
            return c
    return None


def _free_port():
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class _Cdp:
    def __init__(self, ws):
        self.ws, self.n = ws, 0

    async def call(self, method, **params):
        self.n += 1
        await self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == self.n:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg["result"]

    async def eval(self, expr):
        r = await self.call("Runtime.evaluate", expression=expr,
                            awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"])
        return r["result"].get("value")

    async def until(self, expr, tries=120, delay=0.25):
        for _ in range(tries):
            if await self.eval(expr):
                return True
            await asyncio.sleep(delay)
        return False


# the rows the panel shows right now, in order
_ROWS_JS = r"""
[...document.querySelectorAll('#joints > *')]
  .filter(e => e.offsetParent !== null)
  .map(e => ({
    group: e.classList.contains('cadgroup'),
    root: e.classList.contains('root'),
    key: e.dataset.groupKey ?? null,
    depth: e.dataset.depth != null ? Number(e.dataset.depth) : null,
    in: e.dataset.group ?? null,
    open: e.dataset.open === '1',
    link: e.dataset.link ?? null,
    label: e.querySelector('.jname')?.textContent ?? null,
  }))
"""

_WAIT_LOADED = ("[...document.querySelectorAll('#log div')]"
                ".some(d => d.textContent.includes('camera fitted'))")
_CAD_OPTION_ENABLED = """!!document.querySelector('#treemode option[value="subassembly"]:enabled')"""


async def _load(cdp, base):
    await cdp.call("Page.navigate", url=base + "/?lang=en")
    await asyncio.sleep(0.5)
    assert await cdp.until(_WAIT_LOADED, tries=240, delay=0.5), \
        "the viewer never finished loading the package"
    # Camera fit and joint rows can precede the independent components request.
    # Wait for CAD mode to become available so the caller can check which mode
    # was restored without accepting the provisional expanded tree.
    assert await cdp.until(_CAD_OPTION_ENABLED), "CAD groups never became available"


async def _set_mode(cdp, mode):
    ok = await cdp.eval(
        "(() => { const s = document.getElementById('treemode');"
        f" if (![...s.options].some(o => o.value === {json.dumps(mode)})) return false;"
        f" s.value = {json.dumps(mode)}; s.dispatchEvent(new Event('change'));"
        " return true; })()")
    await asyncio.sleep(0.5)
    return ok


async def _click(cdp, selector):
    return await cdp.eval(
        f"(() => {{ const e = document.querySelector({json.dumps(selector)});"
        " if (!e) return false; e.click(); return true; })()")


async def _drive(base, browser):
    import websockets

    port = _free_port()
    profile = tempfile.mkdtemp(prefix="sw2robot-tree-")
    args = [browser, "--headless=new", f"--remote-debugging-port={port}",
            f"--user-data-dir={profile}", "--remote-allow-origins=*",
            "--no-first-run", "--window-size=1400,900", "--disable-gpu",
            "--enable-unsafe-swiftshader", "--use-gl=angle",
            "--use-angle=swiftshader", "about:blank"]
    if os.name != "nt":
        args[1:1] = ["--no-sandbox", "--disable-setuid-sandbox"]
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out = {}
    try:
        page = None
        for _ in range(100):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json") as r:
                    page = next(t for t in json.load(r) if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.2)
        assert page, "browser did not start"
        async with websockets.connect(page["webSocketDebuggerUrl"], max_size=2**26) as ws:
            cdp = _Cdp(ws)
            await cdp.call("Page.enable")
            await cdp.call("Runtime.enable")
            await _load(cdp, base)
            out["urdf_before"] = await cdp.eval(
                "(async () => { const i = await (await fetch('/api/info')).json();"
                " return await (await fetch(i.urdf)).text(); })()")
            out["cad_paths"] = await cdp.eval(
                "(async () => { const r = await (await fetch('/api/components')).json();"
                " return Object.fromEntries(Object.entries(r.links)"
                ".map(([k, v]) => [k, v.cad_path ?? null])); })()")

            # the tree opens as it always did; the user picks the grouped mode
            out["initial_mode"] = await cdp.eval(
                "document.getElementById('treemode').value")
            out["initial"] = await cdp.eval(_ROWS_JS)

            out["mode_ok"] = await _set_mode(cdp, "subassembly")
            out["first_grouped"] = await cdp.eval(_ROWS_JS)
            await _click(cdp, "#treeexpandall")
            await asyncio.sleep(0.3)
            out["expanded"] = await cdp.eval(_ROWS_JS)

            await _click(cdp, "#treecollapseall")
            await asyncio.sleep(0.3)
            out["collapsed"] = await cdp.eval(_ROWS_JS)

            # open one top-level group, then reload: the fold state and the
            # tree mode come back
            out["opened_key"] = await cdp.eval(
                "(() => { const g = [...document.querySelectorAll('#joints .cadgroup')]"
                ".find(e => e.dataset.groupKey === 'leg_left_krs-1');"
                " if (!g) return null; g.querySelector('.caret').click();"
                " return g.dataset.groupKey; })()")
            await asyncio.sleep(0.3)
            out["one_open"] = await cdp.eval(_ROWS_JS)
            await _load(cdp, base)
            out["after_reload_mode"] = await cdp.eval(
                "document.getElementById('treemode').value")
            out["after_reload"] = await cdp.eval(_ROWS_JS)

            # select (as a 3D click does) a link deep inside a closed group:
            # its groups open and its row scrolls into view
            deep = sorted(k for k, v in out["cad_paths"].items()
                          if v and len(v) >= 3 and v[0] == "body_servo_krs-1")
            out["deep_link"] = deep[0] if deep else None
            if deep:
                await cdp.eval(
                    f"import('./link-info.js').then(m => m.selectLink({json.dumps(deep[0])}))")
                await asyncio.sleep(0.6)
                out["reveal"] = await cdp.eval(
                    "(() => { const name = " + json.dumps(deep[0]) + ";"
                    " const row = [...document.querySelectorAll('#joints .joint')]"
                    ".find(e => e.dataset.link === name);"
                    " if (!row || row.offsetParent === null) return { shown: false };"
                    " const box = document.getElementById('joints');"
                    " let sc = box; while (sc && sc.scrollHeight <= sc.clientHeight)"
                    " { sc = sc.parentElement; }"
                    " const a = row.getBoundingClientRect();"
                    " const b = (sc || document.documentElement).getBoundingClientRect();"
                    " return { shown: true, inView: a.top >= b.top - 1"
                    " && a.bottom <= b.bottom + 1,"
                    " selected: row.classList.contains('selected') }; })()")
                await cdp.eval("import('./link-info.js').then(m => m.selectLink(null))")

            # a group header click selects every link inside it
            out["group_pick"] = await cdp.eval(
                "(async () => { const g = [...document.querySelectorAll('#joints .cadgroup')]"
                ".find(e => e.dataset.groupKey === 'leg_right_krs-1');"
                " if (!g) return null; g.querySelector('.gname').click();"
                " await new Promise(r => setTimeout(r, 200));"
                " const m = await import('./box-select.js');"
                " const picked = [...m.boxSelected].sort();"
                " m.clearBoxSelection(); return picked; })()")

            # the filter box auto-expands the groups holding a match
            await _click(cdp, "#treecollapseall")
            await cdp.eval(
                "(() => { const f = document.getElementById('jfilter');"
                " f.value = 'small_diameter_hornB'; f.dispatchEvent(new Event('input')); })()")
            await asyncio.sleep(0.4)
            out["filtered"] = await cdp.eval(_ROWS_JS)
            await cdp.eval(
                "(() => { const f = document.getElementById('jfilter');"
                " f.value = ''; f.dispatchEvent(new Event('input')); })()")

            await _click(cdp, "#treeexpandall")
            await asyncio.sleep(0.3)
            out["expanded_again"] = await cdp.eval(_ROWS_JS)

            out["urdf_after"] = await cdp.eval(
                "(async () => { const i = await (await fetch('/api/info')).json();"
                " return await (await fetch(i.urdf)).text(); })()")
            out["mode_back"] = await _set_mode(cdp, "expanded")
            out["kinematic"] = await cdp.eval(_ROWS_JS)
            return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    browser = _chromium()
    if not browser:
        pytest.skip("no Chrome/Chromium/Edge found (set CHROME_PATH)")
    pytest.importorskip("websockets")

    from sw2robot.editor import webserver

    pkg = tmp_path_factory.mktemp("jefy") / "jefy"
    shutil.copytree(REPO / "examples" / "jefy", pkg)
    subprocess.run([sys.executable, "-m", "sw2robot.exporter.build", str(pkg),
                    "--config", str(pkg / "jefy.joints.yaml")],
                   check=True, capture_output=True)
    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/open?path={pkg}") as r:
            assert json.load(r).get("name")
        # warm up: the first requests import heavy modules; the page fires
        # several at once and a cold import can race on the server
        for api in ("/api/info", "/api/components"):
            with urllib.request.urlopen(base + api) as r:
                r.read()
        return asyncio.run(_drive(base, browser))
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_components_carry_the_cad_path(tree):
    paths = tree["cad_paths"]
    assert paths, "no links in /api/components"
    nested = {k: v for k, v in paths.items() if v and len(v) >= 3}
    assert nested, f"no link reports a nested CAD path: {paths}"
    assert any(v[:2] == ["body_servo_krs-1", "KRS3300-1"] for v in nested.values())


def test_the_tree_opens_expanded(tree):
    assert tree["initial_mode"] == "expanded"
    assert not any(r["group"] for r in tree["initial"])


def test_rows_of_a_group_can_be_told_apart(tree):
    labels = {}
    for r in tree["expanded"]:
        if r["in"]:
            labels.setdefault(r["in"], []).append(r["label"])
    assert labels
    for key, names in labels.items():
        assert len(set(names)) == len(names), (key, names)
    assert "small_diameter_hornB_1" in labels["body_servo_krs-1/KRS3300-1"]


def test_a_large_model_starts_with_its_groups_folded(tree):
    assert len(tree["cad_paths"]) > 50
    groups = [r for r in tree["first_grouped"] if r["group"]]
    assert groups and all(not r["open"] and r["depth"] == 0 for r in groups), groups


def test_group_rows_are_present_and_nested(tree):
    assert tree["mode_ok"], "the tree mode select has no 'subassembly' option"
    groups = [r for r in tree["expanded"] if r["group"]]
    keys = {r["key"] for r in groups}
    assert {"body_servo_krs-1", "leg_left_krs-1", "leg_right_krs-1"} <= keys, keys
    assert "body_servo_krs-1/KRS3300-1" in keys, keys
    assert any(r["depth"] == 1 for r in groups), groups
    # link rows keep their controls and say which group holds them
    links = [r for r in tree["expanded"] if not r["group"] and not r["root"]]
    assert links and all(r["in"] is not None for r in links)
    assert any(r["in"] == "body_servo_krs-1/KRS3300-1" for r in links)


def test_collapse_all_leaves_only_top_level_rows(tree):
    rows = tree["collapsed"]
    assert rows, "the panel is empty after collapse all"
    assert all(r["depth"] in (None, 0) for r in rows if r["group"]), rows
    assert all(not r["open"] for r in rows if r["group"]), rows
    assert all(r["in"] in (None, "") for r in rows if not r["group"]), rows
    assert len(rows) < len(tree["expanded"])


def test_fold_state_survives_a_reload(tree):
    assert tree["opened_key"] == "leg_left_krs-1"
    assert tree["after_reload_mode"] == "subassembly"
    rows = tree["after_reload"]
    state = {r["key"]: r["open"] for r in rows if r["group"]}
    assert state.get("leg_left_krs-1") is True, state
    assert state.get("body_servo_krs-1") is False, state
    assert any(r["in"] == "leg_left_krs-1" for r in rows if not r["group"])


def test_selecting_a_link_reveals_its_row(tree):
    assert tree["deep_link"], "no link three levels deep under body_servo_krs-1"
    assert tree["reveal"] == {"shown": True, "inView": True, "selected": True}


def test_group_header_selects_its_links(tree):
    inside = sorted(k for k, v in tree["cad_paths"].items()
                    if v and v[0] == "leg_right_krs-1")
    assert inside
    assert tree["group_pick"] == inside


def test_filter_expands_the_groups_with_matches(tree):
    rows = tree["filtered"]
    hits = [r for r in rows if not r["group"] and r["link"]
            and "small_diameter_hornB" in r["link"]]
    assert hits, rows
    for r in hits:
        assert r["in"], r
    assert all(r["open"] for r in rows if r["group"]), rows


def test_expand_all_opens_every_group(tree):
    rows = tree["expanded_again"]
    assert all(r["open"] for r in rows if r["group"])
    assert len(rows) == len(tree["expanded"])


def test_grouping_changes_only_the_view(tree):
    assert tree["urdf_after"] == tree["urdf_before"]
    assert tree["mode_back"]
    assert not any(r["group"] for r in tree["kinematic"])
