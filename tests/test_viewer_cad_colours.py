"""The web viewer must show a CAD colour as that colour (issue #55).

A synthetic URDF package (four 10 cm boxes, no CAD fixture) is opened in the
real web editor, rendered in headless Chromium (SwiftShader, as in CI), and the
pixel in the middle of a face that looks straight at the camera is read back.

Two ways the exporter carries a SolidWorks colour into a GLB are covered: a
vertex colour (``COLOR_0``) and a material ``baseColorFactor``.  Both are
written by trimesh, which stores the 8-bit SolidWorks values as they are.

Tolerance: the face is lit head-on by the camera headlight, so normal diffuse
shading is at its brightest there and the target is the source colour itself.
``TOL`` = 6 levels per 8-bit channel covers sRGB encode rounding and
SwiftShader/GPU precision; the sample is taken away from edges, so no
antialiasing reaches it.  It is far below what the issue shows (a 0 channel
rising to about 80) and below any visible tint or specular wash.  A second
check keeps the shading readable: a face turned 60 degrees from the camera
must be clearly darker than the head-on face, and not black.

The test needs a Chromium build (CHROME_PATH, or Chrome/Edge/Chromium found on
the machine) and the ``websockets`` package; it is skipped when either is
missing.  three.js comes from the vendored ``sw2robot/editor/web/vendor/``
(filled by the package build); missing files fail the test, not skip it.
"""

import asyncio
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

TOL = 6

# (link, mesh file, rgb, how the colour is stored)
BOXES = [
    ("blue_vc", (0, 78, 252), "vertex"),
    ("orange_vc", (255, 61, 0), "vertex"),
    ("blue_mat", (0, 78, 252), "material"),
    ("orange_mat", (255, 61, 0), "material"),
]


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


def _write_package(root):
    import trimesh

    from sw2robot.exporter import pbr

    (root / "urdf").mkdir(parents=True)
    (root / "meshes").mkdir()
    links, joints = [], []
    for i, (name, rgb, kind) in enumerate(BOXES):
        box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
        if kind == "vertex":
            box.visual = trimesh.visual.ColorVisuals(
                box, vertex_colors=np.tile([*rgb, 255], (len(box.vertices), 1)))
            data = box.export(file_type="glb")
        else:
            box.visual = trimesh.visual.ColorVisuals(
                box, face_colors=np.tile([*rgb, 255], (len(box.faces), 1)))
            data = pbr.glb_with_materials(box, 0.0, 0.5, name=name)
        (root / "meshes" / f"{name}.glb").write_bytes(data)
        links.append(
            f'<link name="{name}"><visual><geometry>'
            f'<mesh filename="../meshes/{name}.glb"/></geometry></visual></link>')
        if i:
            joints.append(
                f'<joint name="j{i}" type="fixed"><parent link="{BOXES[0][0]}"/>'
                f'<child link="{name}"/><origin xyz="0 {0.2 * i} 0"/></joint>')
    (root / "urdf" / "colours.urdf").write_text(
        '<?xml version="1.0"?>\n<robot name="colours">'
        + "".join(links) + "".join(joints) + "</robot>\n", encoding="utf-8")


# Look at one link's box along a world direction that makes `angle` degrees
# with the box face normal (box local +X), render, and read the pixel in the
# middle of that face.  Helper visuals (grid, axes) are hidden so they cannot
# cover the sample.
_SAMPLE_JS = r"""
(async ({ link, angle }) => {
  const THREE = await import('three');
  const v = document.getElementById('viewer');
  v.scene.traverse(o => { if (o.userData && o.userData.sw2robotMarker) o.visible = false; });
  const l = v.robot.links[link];
  let mesh = null; l.traverse(o => { if (!mesh && o.isMesh) mesh = o; });
  mesh.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(mesh);
  const centre = box.getCenter(new THREE.Vector3());
  const q = mesh.getWorldQuaternion(new THREE.Quaternion());
  const n = new THREE.Vector3(1, 0, 0).applyQuaternion(q).normalize();
  const up = new THREE.Vector3(0, 0, 1).applyQuaternion(q).normalize();
  const face = centre.clone().addScaledVector(n, 0.05);
  const dir = n.clone().applyAxisAngle(up, angle * Math.PI / 180);
  const cam = v.camera;
  cam.up.copy(up);
  cam.position.copy(face).addScaledVector(dir, 0.6);
  v.controls.target.copy(face);
  cam.lookAt(face); cam.updateMatrixWorld();
  v.controls.update();
  v.controls.dispatchEvent({ type: 'change' });
  // sample a point on the face a little off its centre line
  const p = face.clone().addScaledVector(up, 0.02).project(cam);
  v.renderer.render(v.scene, cam);
  const gl = v.renderer.getContext();
  const x = Math.round((p.x + 1) / 2 * gl.drawingBufferWidth);
  const y = Math.round((p.y + 1) / 2 * gl.drawingBufferHeight);
  const px = new Uint8Array(4);
  gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
  return Array.from(px.slice(0, 3));
})
"""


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


# How long Chrome may take to open its DevTools endpoint.  It is a deadline,
# not a pause: a healthy start takes about a second, but under `pytest -n auto`
# every worker starts its own Chrome next to the rest of the suite.
STARTUP_S = 60


def _devtools_page(proc, profile, log):
    """Wait for the DevTools target of Chrome's first page.

    Chrome is started with ``--remote-debugging-port=0``: it binds a free port
    itself and writes it to ``DevToolsActivePort`` in its profile, so no port
    is picked here and released before Chrome can take it.

    Parameters
    ----------
    proc : subprocess.Popen
        The Chrome process.
    profile : str
        Its ``--user-data-dir``.
    log : file object
        The file Chrome's stderr goes to.

    Returns
    -------
    dict
        The ``/json`` entry of the page, with its ``webSocketDebuggerUrl``.
    """
    active = Path(profile) / "DevToolsActivePort"
    start = time.monotonic()
    while time.monotonic() - start < STARTUP_S and proc.poll() is None:
        try:
            port = int(active.read_text().split()[0])
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=5) as r:
                return next(t for t in json.load(r) if t["type"] == "page")
        except (OSError, ValueError, IndexError, StopIteration):
            # no port file yet, a half-written one, the endpoint not
            # answering yet, or no page target yet
            time.sleep(0.2)
    log.seek(0)
    stderr = log.read().decode("utf-8", "replace").strip()[-2000:]
    raise AssertionError(
        f"browser did not start: no DevTools page after"
        f" {time.monotonic() - start:.0f} s (limit {STARTUP_S} s,"
        f" exit code {proc.poll()}); its stderr:\n{stderr}")


async def _render(base, browser):
    import websockets

    profile = tempfile.mkdtemp(prefix="sw2robot-colour-")
    args = [browser, "--headless=new", "--remote-debugging-port=0",
            f"--user-data-dir={profile}", "--remote-allow-origins=*",
            "--no-first-run", "--window-size=1000,700", "--disable-gpu",
            "--enable-unsafe-swiftshader", "--use-gl=angle",
            "--use-angle=swiftshader", "about:blank"]
    if os.name != "nt":
        args[1:1] = ["--no-sandbox", "--disable-setuid-sandbox"]
    log = tempfile.TemporaryFile()
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=log)
    try:
        page = _devtools_page(proc, profile, log)
        async with websockets.connect(page["webSocketDebuggerUrl"], max_size=2**26) as ws:
            cdp = _Cdp(ws)
            await cdp.call("Page.enable")
            await cdp.call("Page.navigate", url=base + "/?lang=en")
            fitted = False
            for _ in range(240):
                fitted = await cdp.eval(
                    "[...document.querySelectorAll('#log div')]"
                    ".some(d => d.textContent.includes('camera fitted'))")
                if fitted:
                    break
                await asyncio.sleep(0.5)
            assert fitted, "the viewer never finished loading the package"
            await asyncio.sleep(1.0)
            out = {}
            for name, _rgb, _kind in BOXES:
                out[name] = {a: await cdp.eval(f"{_SAMPLE_JS}({json.dumps({'link': name, 'angle': a})})")
                             for a in (0, 60)}
            return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        shutil.rmtree(profile, ignore_errors=True)


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    browser = _chromium()
    if not browser:
        pytest.skip("no Chrome/Chromium/Edge found (set CHROME_PATH)")
    pytest.importorskip("websockets")

    from sw2robot.editor import vendor_fetch, webserver

    missing = vendor_fetch.missing_files()
    assert not missing, (f"vendored web libraries missing ({missing[:3]} ...): "
                         f"{vendor_fetch.FETCH_HINT}")

    pkg = tmp_path_factory.mktemp("colours") / "colours"
    _write_package(pkg)
    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/open?path={pkg}") as r:
            assert json.load(r).get("name") == "colours"
        return asyncio.run(_render(base, browser))
    finally:
        httpd.shutdown()
        httpd.server_close()
        webserver._um["state"] = None


@pytest.mark.parametrize("name,rgb,kind", BOXES, ids=[b[0] for b in BOXES])
def test_head_on_face_shows_the_cad_colour(rendered, name, rgb, kind):
    got = rendered[name][0]
    diff = [abs(g - s) for g, s in zip(got, rgb)]
    assert max(diff) <= TOL, (
        f"{kind} colour {rgb} rendered as {tuple(got)} (off by {diff}, tolerance {TOL})")


@pytest.mark.parametrize("name,rgb,kind", BOXES, ids=[b[0] for b in BOXES])
def test_turned_face_is_shaded(rendered, name, rgb, kind):
    head_on, turned = (np.array(rendered[name][a], float) for a in (0, 60))
    # the face keeps reading as shaded geometry: clearly darker than head-on,
    # but still lit
    assert turned.sum() < 0.85 * head_on.sum(), (head_on, turned)
    assert turned.sum() > 0.3 * head_on.sum(), (head_on, turned)
