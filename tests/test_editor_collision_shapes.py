"""After a collision edit the 3D scene holds the collision shapes of the built URDF.

A collision edit (add, fit, change or delete a primitive) rebuilds the URDF
without loading the robot again, so the selected primitive and its gizmo stay.
The scene's collision shapes (urdf-loader's colliders) used to stay those of
the load: after a primitive replaced a link's mesh the scene still held the
mesh, after a delete the primitive, and a fresh load drew something else.  Now
one function (``takeBuiltColliders`` in ``editor/web/colliders.js``) sets each
link's colliders against its ``<collision>`` elements in the built URDF and
makes again those of the links that differ; the collision editor's refresh,
which runs on every load and after every collision save, calls it.

The browser test serves a small assembly made in code (``base``, ``arm``,
``plate``) in headless Chromium and is skipped when no Chromium or
``websockets`` is there.  The static test fails when colliders are made or
styled anywhere but in that one module.
"""

import asyncio
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import yaml

from tests.test_zh_tw_editor import _Cdp, _chromium, _free_port

WEB = Path(__file__).resolve().parents[1] / "sw2robot" / "editor" / "web"


# ---------------------------------------------------------------- static rule

def _function_bodies(src):
    """``{name: body}`` of the top-level ``function``s of a JS module."""
    out, starts = {}, list(re.finditer(
        r"^(?:export )?(?:async )?function (\w+)\(", src, re.M))
    for i, m in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(src)
        out[m.group(1)] = src[m.start():end]
    return out


def _where(pattern):
    """``[(file, function)]`` of every top-level function matching ``pattern``."""
    hits = []
    for path in sorted(WEB.glob("*.js")):
        if path.name.startswith("i18n"):
            continue
        for fn, body in _function_bodies(path.read_text(encoding="utf-8")).items():
            if re.search(pattern, body):
                hits.append((path.name, fn))
    return sorted(hits)


def test_colliders_are_made_in_one_place():
    # colliders are made from URDF <collision> elements by colliders.js only
    # (the viewer's own load aside), styled as the viewer styles them there
    # only, and the collision editor's refresh hands the built URDF to it
    assert _where(r"parseCollision\s*=\s*true") == [("colliders.js", "buildColliders")]
    assert _where(r"_updateCollisionVisibility\(") == [
        ("colliders.js", "takeBuiltColliders")]
    callers = r"(?<!function )\b{}\("
    assert _where(callers.format("takeBuiltColliders")) == [
        ("collision-edit.js", "refreshCollisionConfig")]
    assert _where(callers.format("buildColliders")) == [
        ("colliders.js", "takeBuiltColliders")]
    # a collision save reads the URDF it built again (a load has it already)
    edit = _function_bodies((WEB / "collision-edit.js").read_text(encoding="utf-8"))
    assert "refreshCollisionConfig(true)" in edit["save"]


# ------------------------------------------------------------- in the browser

def _serve(tmp):
    """Build ``base`` + ``arm`` + ``plate`` and serve the package; returns
    ``(base url, stop)``."""
    from sw2robot.editor import core, webserver
    from sw2robot.exporter.export import build
    from sw2robot.exporter.state import ComponentState, GraphState

    pkg = Path(tmp) / "pkg"
    pkg.mkdir()

    def state(name, mass, y):
        world = np.eye(4)
        world[1, 3] = y
        return ComponentState(name=name, link_name=name,
                              world=world.flatten().tolist(),
                              material="ABS", density=1040.0, sw_mass=mass,
                              sw_com=[0.0, 0.0, 0.0],
                              sw_inertia=[1e-4, 0, 0, 1e-4, 0, 1e-4])

    GraphState(robot_name="demo", source_assembly="x.SLDASM", components=[
        state("base", 5.0, 0.0), state("arm", 1.0, 0.1),
        state("plate", 0.5, 0.2)]).save(str(pkg / "graph.json"))
    cfg = pkg / "demo.joints.yaml"
    cfg.write_text(yaml.safe_dump({"base": "base", "joints": [
        {"parent": "base", "child": "arm", "type": "revolute",
         "axis_dir": [0, 0, 1]},
        {"parent": "arm", "child": "plate", "type": "revolute",
         "axis_dir": [1, 0, 0]}]}), encoding="utf-8", newline="\n")
    build(str(pkg), config_path=str(cfg))

    saved = {k: getattr(webserver._Handler, k, None)
             for k in ("root_dir", "pkg_dir", "urdf_rel", "robot_name",
                       "default_variant")}
    status = core.sw_session_status
    core.sw_session_status = lambda: {"running": False}
    httpd, port = webserver._bind_free_port(webserver._Handler, _free_port())
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}"

    def stop():
        core.sw_session_status = status
        httpd.shutdown()
        httpd.server_close()
        for k, v in saved.items():
            setattr(webserver._Handler, k, v)
        webserver._um["state"] = None

    try:
        with urllib.request.urlopen(f"{url}/api/open?path={pkg}") as r:
            assert json.load(r)["mode"] == "cad"
    except BaseException:
        stop()
        raise
    return url, stop


# the collision shapes of `arm`: in the scene (their geometry kinds) and in
# the served URDF; the robot object, the selected primitive and its gizmo
_SHAPES_JS = r"""
(async () => {
  const { viewer } = await import('/dom.js');
  const { packageState } = await import('/state.js');
  const { collState } = await import('/collision-edit.js');
  const lo = viewer.robot.links.arm;
  const scene = lo.children.filter(c => c.isURDFCollider)
    .map(c => c.children.map(m => m.geometry?.type ?? m.type).join('+'));
  const txt = await (await fetch(packageState.currentInfo.urdf + '?v=' + Date.now())).text();
  const doc = new DOMParser().parseFromString(txt, 'application/xml');
  const el = [...doc.documentElement.children]
    .find(e => e.tagName === 'link' && e.getAttribute('name') === 'arm');
  const urdf = [...el.children].filter(e => e.tagName === 'collision')
    .map(c => c.querySelector('geometry > *').tagName);
  let o = collState.tc?.object, held = false;
  while (o) { if (o === lo) { held = true; } o = o.parent; }
  return { scene, urdf, sel: collState.sel, gizmo: held,
           robot: viewer.robot === window.__robot };
})()
"""

# select `arm` (its panel mounts the collision editor) and click a control of
# that panel; wait until the save and the page's refresh are done
_CLICK_JS = r"""
(async () => {
  const { selectLink } = await import('/link-info.js');
  const eq = await import('/edit-queue.js');
  window.__robot ??= window.viewer.robot;
  selectLink('arm');
  let btn = null;
  for (let i = 0; i < 100 && !btn; i += 1) {
    btn = document.querySelector(%s);
    if (!btn) { await new Promise(r => setTimeout(r, 100)); }
  }
  if (!btn) { return 'no control'; }
  btn.click();
  await new Promise(r => setTimeout(r, 50));
  let chain;
  do { chain = eq.editsSettled(); await chain; } while (chain !== eq.editsSettled());
  return 'ok';
})()
"""


async def _session(base, browser):
    import websockets

    port = _free_port()
    profile = tempfile.mkdtemp(prefix="sw2robot-coll-")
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
            except OSError:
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
                    if await cdp.eval("!!window.viewer?.robot?.visible"
                                      " && !!window.viewer.robot.links.plate"):
                        break
                except RuntimeError:
                    pass
                await asyncio.sleep(0.2)
            else:
                raise AssertionError("the editor never showed the robot")
            await asyncio.sleep(0.5)
            for step, sel in (("add box", '.cl-add[data-type="box"]'),
                              ("add sphere", '.cl-add[data-type="sphere"]'),
                              ("delete", '.cl-del[data-i="0"]')):
                assert await cdp.eval(_CLICK_JS % json.dumps(sel)) == "ok", step
                out[step] = await cdp.eval(_SHAPES_JS)
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)


@pytest.fixture(scope="module")
def seen(tmp_path_factory):
    browser = _chromium()
    if not browser:
        pytest.skip("no Chrome/Chromium/Edge found (set CHROME_PATH)")
    pytest.importorskip("websockets")
    base, stop = _serve(tmp_path_factory.mktemp("collshapes"))
    try:
        return asyncio.run(_session(base, browser))
    finally:
        stop()


def test_collision_edits_show_the_built_shapes(seen):
    # the built URDF gets the primitives; the scene holds the same shapes
    assert seen["add box"]["urdf"] == ["box"]
    assert seen["add box"]["scene"] == ["BoxGeometry"]
    assert seen["add sphere"]["urdf"] == ["box", "sphere"]
    assert seen["add sphere"]["scene"] == ["BoxGeometry", "SphereGeometry"]
    assert seen["delete"]["urdf"] == ["sphere"]
    assert seen["delete"]["scene"] == ["SphereGeometry"]


def test_collision_edits_keep_the_robot_and_the_gizmo(seen):
    # no reload: the same robot object; the added primitive stays selected
    # with its gizmo on the link
    for step in ("add box", "add sphere", "delete"):
        assert seen[step]["robot"], step
    assert seen["add box"]["sel"] == 0 and seen["add box"]["gizmo"]
    assert seen["add sphere"]["sel"] == 1 and seen["add sphere"]["gizmo"]
