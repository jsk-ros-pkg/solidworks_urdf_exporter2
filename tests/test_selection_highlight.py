"""The selected link is visibly marked in the web editor (#592).

The bundled fingertip example is built, served by
``sw2robot.editor.webserver`` and opened in headless Chromium (software
WebGL).  The tests check what a user sees:

* clicking a link's name in the side list marks exactly that row
  ``selected``, moves the mark when another link is picked and clears it on
  deselect;
* the selected link's pixels change clearly against its unselected render,
  outside the panels the selection opens,
  on a white, a light grey and a saturated cyan part.  The old selection tint was a dark
  cyan emissive add, which barely moves a light or saturated colour.

Like ``test_zh_tw_editor.py`` it needs a Chromium build (CHROME_PATH, or
Chrome/Edge/Chromium on the machine) that starts headless, plus
``websockets`` and Pillow, and is skipped when any is missing.
"""

import asyncio
import base64
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from tests.test_zh_tw_editor import _Cdp, _chromium, _free_port

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "fingertip"

# pixels of the link whose colour moves by more than this (0-255, any
# channel) count as visibly changed
VISIBLE_STEP = 40

# base colours the selected link is painted in: light ones, on which the old
# dark cyan glow was lost, and a saturated colour close to that glow's hue
COLOURS = {"white": 0xFFFFFF, "light grey": 0xB0B0B0, "cyan": 0x00C8FF}
# the same, baked into the mesh as vertex colours (a CAD GLB's colours), with
# the material itself white
VERTEX_COLOURS = {"cyan vertex colours": 0x00C8FF,
                  "blue vertex colours": 0x0050FF}

_ROWS_JS = r"""
(() => [...document.querySelectorAll('.joint')]
  .filter(r => r.querySelector('.jname') && !r.classList.contains('root'))
  .map(r => r.querySelector('.jname').textContent.trim()))()
"""

_CLICK_ROW_JS = r"""
((i) => {
  const rs = [...document.querySelectorAll('.joint')]
    .filter(r => r.querySelector('.jname') && !r.classList.contains('root'));
  rs[i].querySelector('.jname').click();
  return [...document.querySelectorAll('.joint')]
    .map((r, k) => r.classList.contains('selected')
                   ? (rs.indexOf(r) >= 0 ? rs.indexOf(r) : 'other') : null)
    .filter(v => v !== null);
})(%d)
"""

# the side list rebuilt (a fold, an edit) while a link stays selected
_REBUILD_JS = r"""
(async () => {
  const { buildJointRows } = await import('/tree.js');
  const { viewer } = await import('/dom.js');
  buildJointRows(viewer.robot);
  const rs = [...document.querySelectorAll('.joint')]
    .filter(r => r.querySelector('.jname') && !r.classList.contains('root'));
  return rs.map((r, i) => r.classList.contains('selected') ? i : null)
    .filter(v => v !== null);
})()
"""

_MARKED_JS = r"""
[...document.querySelectorAll('.joint.selected')].length
"""

# The link selected in the pixel test: the first in the side list.  Its own
# meshes get one plain colour; selectLink comes from the page's own module
# instance (same URL, so the same module).
_PAINT_JS = r"""
(async (hex, vertex) => {
  const li = await import('/link-info.js');
  const { THREE } = await import('/three-setup.js');
  const fr = await import('/frames.js');
  const { viewer } = await import('/dom.js');
  li.selectLink(null);
  const name = window.__selTestLink;
  const link = viewer.robot.links[name];
  (function walk(n) {
    for (const c of n.children) {
      if (c.isURDFJoint) { continue; }
      if (c.isMesh && !c.userData.sw2robotMarker && c.material) {
        const m = c.material.clone();
        m.map = null; m.vertexColors = vertex;
        m.color.setHex(vertex ? 0xffffff : hex);
        if (vertex) {       // the colour baked per vertex, as a CAD GLB has it
          const g = c.geometry.clone();
          const col = new THREE.Color(hex);
          const n = g.attributes.position.count;
          const a = new Float32Array(n * 3);
          for (let i = 0; i < n; i++) { a.set([col.r, col.g, col.b], i * 3); }
          g.setAttribute('color', new THREE.BufferAttribute(a, 3));
          c.geometry = g;
        }
        if ('emissive' in m) { m.emissive.setHex(0); }
        m.needsUpdate = true;
        c.material = m;
      }
      walk(c);
    }
  })(link);
  fr.tintClones.clear();
  viewer.redraw();
  return name;
})(%d, %s)
"""

_VISIBLE_JS = r"""
(async (on) => {
  const { viewer } = await import('/dom.js');
  const link = viewer.robot.links[window.__selTestLink];
  (function walk(n) {
    for (const c of n.children) {
      if (c.isURDFJoint) { continue; }
      if (c.isMesh && !c.userData.sw2robotMarker) { c.visible = on; }
      walk(c);
    }
  })(link);
  viewer.redraw();
})(%s)
"""

_SELECT_JS = r"""
(async () => {
  const li = await import('/link-info.js');
  li.selectLink(window.__selTestLink);
  (await import('/dom.js')).viewer.redraw();
})()
"""

# the panels the selection opens over the 3D view, relative to the canvas:
# what they cover is not the link's colour
_OVERLAYS_JS = r"""
(() => {
  const c = document.querySelector('#viewer canvas').getBoundingClientRect();
  return ['linkinfo', 'selbar'].map(id => document.getElementById(id))
    .filter(e => e && getComputedStyle(e).display !== 'none')
    .map(e => e.getBoundingClientRect())
    .map(r => [r.left - c.left, r.top - c.top, r.right - c.left,
               r.bottom - c.top]);
})()
"""

_CANVAS_RECT_JS = r"""
(() => {
  const c = document.querySelector('#viewer canvas');
  const r = c.getBoundingClientRect();
  return [r.left, r.top, r.width, r.height];
})()
"""


async def _shot(cdp, rect):
    await asyncio.sleep(0.6)            # let the redraw land
    from PIL import Image

    x, y, w, h = rect
    r = await cdp.call("Page.captureScreenshot", format="png",
                       clip={"x": x, "y": y, "width": w, "height": h,
                             "scale": 1})
    img = Image.open(io.BytesIO(base64.b64decode(r["data"])))
    return np.asarray(img.convert("RGB"), dtype=np.int16)


def _visible_change(plain, hidden, selected, overlays=()):
    """Of the link's own pixels (where hiding it changes the image) that no
    panel covers, the share whose colour moves by more than VISIBLE_STEP
    when selected."""
    own = np.abs(plain - hidden).max(axis=2) > 30
    for x0, y0, x1, y1 in overlays:
        own[max(int(y0), 0):max(int(y1) + 1, 0),
            max(int(x0), 0):max(int(x1) + 1, 0)] = False
    moved = np.abs(selected - plain).max(axis=2) > VISIBLE_STEP
    return int(own.sum()), float((moved & own).sum() / max(own.sum(), 1))


async def _session(base, browser, out_dir=None):
    import websockets

    port = _free_port()
    profile = tempfile.mkdtemp(prefix="sw2robot-sel-")
    args = [browser, "--headless=new", f"--remote-debugging-port={port}",
            f"--user-data-dir={profile}", "--remote-allow-origins=*",
            "--no-first-run", "--window-size=1200,800",
            "--enable-unsafe-swiftshader", "--use-gl=angle",
            "--use-angle=swiftshader", "about:blank"]
    if os.name != "nt":
        args[1:1] = ["--no-sandbox", "--disable-setuid-sandbox"]
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    try:
        page = None
        for _ in range(150):
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json") as r:
                    page = next(t for t in json.load(r) if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.2)
        if not page:
            pytest.skip(f"{browser} did not open DevTools")
        out = {}
        async with websockets.connect(page["webSocketDebuggerUrl"],
                                      max_size=2**27) as ws:
            cdp = _Cdp(ws)
            await cdp.call("Page.enable")
            await cdp.call("Page.navigate", url=base + "/?lang=en")
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                try:
                    if await cdp.eval(
                            "[...document.querySelectorAll('#log div')]"
                            ".some(d => d.textContent.includes('camera fitted'))"):
                        break
                except RuntimeError:
                    pass
                await asyncio.sleep(0.2)
            else:
                raise AssertionError("the editor never fitted the camera")
            await asyncio.sleep(1.0)

            names = await cdp.eval(_ROWS_JS)
            assert len(names) >= 2, names
            out["rows"] = names
            out["after_first"] = await cdp.eval(_CLICK_ROW_JS % 0)
            out["after_second"] = await cdp.eval(_CLICK_ROW_JS % 1)
            out["after_rebuild"] = await cdp.eval(_REBUILD_JS)
            await cdp.eval("(async () => (await import('/link-info.js'))"
                           ".selectLink(null))()")
            out["after_deselect"] = await cdp.eval(_MARKED_JS)

            await cdp.eval(f"window.__selTestLink = {json.dumps(names[0])}")
            rect = await cdp.eval(_CANVAS_RECT_JS)
            out["pixels"] = {}
            paints = [(label, hexcol, "false")
                      for label, hexcol in COLOURS.items()]
            paints += [(label, hexcol, "true")
                       for label, hexcol in VERTEX_COLOURS.items()]
            for label, hexcol, vertex in paints:
                await cdp.eval(_PAINT_JS % (hexcol, vertex))
                plain = await _shot(cdp, rect)
                await cdp.eval(_VISIBLE_JS % "false")
                hidden = await _shot(cdp, rect)
                await cdp.eval(_VISIBLE_JS % "true")
                await cdp.eval(_SELECT_JS)
                selected = await _shot(cdp, rect)
                overlays = await cdp.eval(_OVERLAYS_JS)
                out.setdefault("swatch", {})[label] = await cdp.eval(
                    "document.getElementById('li_color')?.value ?? null")
                out["pixels"][label] = _visible_change(plain, hidden, selected,
                                                       overlays)
                if out_dir:
                    from PIL import Image
                    stem = label.replace(" ", "-")
                    for tag, arr in (("plain", plain), ("selected", selected)):
                        Image.fromarray(arr.astype(np.uint8)).save(
                            Path(out_dir) / f"{stem}-{tag}.png")
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)


def serve_fingertip(tmp):
    """Build a copy of the fingertip example in ``tmp`` and serve it; returns
    ``(base url, stop)``."""
    from sw2robot.editor import core, webserver
    from sw2robot.exporter.export import build

    pkg = Path(tmp) / "fingertip"
    shutil.copytree(EXAMPLE, pkg)
    build(str(pkg), config_path=str(pkg / "fingertip.joints.yaml"),
          check_geometry=False)
    saved = {k: getattr(webserver._Handler, k, None)
             for k in ("root_dir", "pkg_dir", "urdf_rel", "robot_name",
                       "default_variant")}
    p, rel = webserver._resolve_package(str(pkg))
    webserver._Handler.root_dir = str(tmp)
    webserver._Handler.pkg_dir, webserver._Handler.urdf_rel = p, rel
    webserver._Handler.robot_name = os.path.splitext(os.path.basename(rel))[0]
    webserver._Handler.default_variant = None
    # the page asks which SolidWorks document is open; the example needs no
    # SolidWorks, and a document open on the test machine is none of its
    # business
    status = core.sw_session_status
    core.sw_session_status = lambda: {"running": False}
    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def stop():
        core.sw_session_status = status
        httpd.shutdown()
        httpd.server_close()
        for k, v in saved.items():
            setattr(webserver._Handler, k, v)
    return f"http://127.0.0.1:{port}", stop


@pytest.fixture(scope="module")
def seen(tmp_path_factory):
    browser = _chromium()
    if not browser:
        pytest.skip("no Chrome/Chromium/Edge found (set CHROME_PATH)")
    pytest.importorskip("websockets")
    pytest.importorskip("PIL")
    pytest.importorskip("trimesh")
    base, stop = serve_fingertip(tmp_path_factory.mktemp("sel"))
    try:
        return asyncio.run(_session(base, browser,
                                    os.environ.get("SW2_SEL_SHOTS")))
    finally:
        stop()


def test_the_selected_row_is_marked(seen):
    assert seen["after_first"] == [0], seen
    assert seen["after_second"] == [1], seen
    assert seen["after_rebuild"] == [1], seen
    assert seen["after_deselect"] == 0, seen


@pytest.mark.parametrize("colour", [*COLOURS, *VERTEX_COLOURS])
def test_the_selected_link_stands_out(seen, colour):
    own, share = seen["pixels"][colour]
    assert own > 200, f"the link covers only {own} pixels"
    assert share >= 0.5, (
        f"only {share:.0%} of the selected {colour} link's pixels changed "
        f"visibly")


@pytest.mark.parametrize("colour", list(COLOURS))
def test_the_panel_shows_the_links_own_colour(seen, colour):
    """The highlight must not leak into the colour the panel reports."""
    assert seen["swatch"][colour] == f"#{COLOURS[colour]:06x}"
