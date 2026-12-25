"""After a joint-type change the editor page shows the URDF that was built.

A type change is applied to the edited joint at once and saved in the
background.  The rebuild can change more than that joint: the copy of a
mirrored limb follows its source.  The page used to take over only the
joints that were edited, so the copy kept its old type (and slider) until the
robot was loaded again.  Now one function (``syncWithBuiltUrdf`` in
``editor/web/joint-type.js``) compares every joint of the page with the
served URDF after a save, takes in place what it can and loads the robot
again otherwise.

The browser test serves a small assembly made in code (``base``, a
``left_arm`` carrying a ``left_plate``, the arm mirrored to the right side)
in headless Chromium, and is skipped when no Chromium or ``websockets`` is
there.  The static test fails when a joint of the page is changed in place
anywhere but through that one function.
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


def test_joints_are_taken_from_the_build_in_one_place():
    # the helpers that change a joint of the page in place are called by the
    # one function that sets the page against the served URDF, and the save
    # of a type change goes through it
    src = (WEB / "joint-type.js").read_text(encoding="utf-8")
    bodies = _function_bodies(src)
    for helper in ("moveChildFrame", "takeRebuiltJoint"):
        callers = sorted(n for n, b in bodies.items()
                         if n != helper and re.search(rf"\b{helper}\(", b))
        assert callers == ["takeBuiltJoint"], (helper, callers)
    assert re.search(r"\btakeBuiltJoint\(", bodies["syncWithBuiltUrdf"])
    assert re.search(r"\bsyncWithBuiltUrdf\(", bodies["persistTypeChanges"])
    for path in WEB.glob("*.js"):
        if path.name == "joint-type.js":
            continue
        text = path.read_text(encoding="utf-8")
        for helper in ("moveChildFrame", "takeRebuiltJoint", "takeBuiltJoint"):
            assert not re.search(rf"\b{helper}\(", text), (path.name, helper)


def test_type_saves_are_queued_in_one_place():
    # every type change is saved through queueTypeSave, which alone extends
    # the save queue; the save that syncs the page is its persistTypeChanges
    src = (WEB / "joint-type.js").read_text(encoding="utf-8")
    bodies = _function_bodies(src)
    # the page's one line of edits (edit-queue.js); a type save is queued there
    extends = sorted(n for n, b in bodies.items() if re.search(r"\bqueueEdit\(", b))
    assert "queueTypeSave" in extends, extends
    callers = sorted(n for n, b in bodies.items() if n != "persistTypeChanges"
                     and re.search(r"\bpersistTypeChanges\(", b))
    assert callers == ["queueTypeSave"], callers
    post = re.compile(r"(?:fetch|post)\(\s*['\"]/api/set_types")
    savers = sorted(n for n, b in bodies.items() if post.search(b))
    assert savers == ["saveTypeChanges"], savers
    for path in WEB.glob("*.js"):
        if path.name != "joint-type.js":
            text = path.read_text(encoding="utf-8")
            assert not post.search(text), path.name


# ------------------------------------------------------------- in the browser

def _serve_mirrored(tmp):
    """Build ``base`` + ``left_arm`` + ``left_plate``, mirror the arm to the
    right side and serve the package; returns ``(base url, stop)``."""
    from sw2robot.editor import core, webserver
    from sw2robot.exporter.export import build
    from sw2robot.exporter.state import ComponentState, GraphState

    pkg = Path(tmp) / "pkg"
    pkg.mkdir()

    def state(name, mass, y):
        world = np.eye(4)
        world[1, 3] = y
        world = world.flatten().tolist()
        return ComponentState(name=name, link_name=name, world=world,
                              material="ABS", density=1040.0, sw_mass=mass,
                              sw_com=[0.0, 0.0, 0.0],
                              sw_inertia=[1e-4, 0, 0, 1e-4, 0, 1e-4])

    GraphState(robot_name="demo", source_assembly="x.SLDASM", components=[
        state("base", 5.0, 0.0), state("left_arm", 1.0, 0.1),
        state("left_plate", 0.5, 0.2), state("top", 0.5, -0.1)]).save(str(pkg / "graph.json"))
    cfg = pkg / "demo.joints.yaml"
    cfg.write_text(yaml.safe_dump({"base": "base", "joints": [
        {"parent": "base", "child": "left_arm", "type": "revolute",
         "axis_dir": [0, 0, 1]},
        {"parent": "left_arm", "child": "left_plate", "type": "revolute",
         "axis_dir": [1, 0, 0]},
        {"parent": "base", "child": "top", "type": "revolute",
         "axis_dir": [0, 1, 0]}]}))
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
        req = urllib.request.Request(
            f"{url}/api/set_mirror_limb", method="POST",
            headers={"Content-Type": "application/json"},
            data=json.dumps({"link": "left_arm", "on": True, "plane": "xz",
                             "rename_from": "left",
                             "rename_to": "right"}).encode())
        with urllib.request.urlopen(req) as r:
            assert json.load(r).get("ok"), "the mirrored limb was not built"
    except BaseException:
        stop()
        raise
    return url, stop


# every joint of the page against the served URDF: what differs
_DIFF_JS = r"""
(async () => {
  const { viewer } = await import('/dom.js');
  const { packageState } = await import('/state.js');
  const txt = await (await fetch(packageState.currentInfo.urdf + '?v=' + Date.now())).text();
  const doc = new DOMParser().parseFromString(txt, 'application/xml');
  const out = [];
  const built = [...doc.documentElement.children].filter(e => e.tagName === 'joint');
  for (const el of built) {
    const n = el.getAttribute('name'), j = viewer.robot.joints[n];
    if (!j) { out.push(n + ': missing'); continue; }
    if (j.jointType !== el.getAttribute('type')) {
      out.push(`${n}: ${j.jointType} != ${el.getAttribute('type')}`);
    }
  }
  if (built.length !== Object.keys(viewer.robot.joints).length) { out.push('joint count'); }
  return out;
})()
"""

# change the type of the joint above `child` the way the page does
_SET_TYPE_JS = r"""
(async () => {
  const { viewer } = await import('/dom.js');
  const jt = await import('/joint-type.js');
  const j = Object.values(viewer.robot.joints)
    .find(j => j.children.some(c => c.isURDFLink && c.name === %s));
  const link = tag => [...j.urdfNode.children].find(e => e.tagName === tag)
    .getAttribute('link');
  window.__before = viewer.robot;
  jt.applyTypeChanges([{ name: j.name, parent: link('parent'),
                         child: link('child'), type: %s }]);
  await (await import('/edit-queue.js')).editsSettled();
  // a reload the save asked for: wait until the new robot is shown
  const { loadState } = await import('/state.js');
  for (let i = 0; i < 300; i += 1) {
    if (viewer.robot?.visible && !loadState.loadCover
        && !loadState.pendingRestore) { break; }
    await new Promise(r => setTimeout(r, 100));
  }
  return { kept: viewer.robot === window.__before };
})()
"""


# three type changes 5 ms apart, without waiting for their saves; the types
# of the changed joints are recorded right after each change, then every 5 ms
# until the queue is saved (a timer, not the page's frames: a machine that
# draws rarely would record almost nothing), and once more at the end.
# `refuse`: the child the middle change names, so the server matches none
_RAPID_JS = r"""
(async () => {
  const { viewer } = await import('/dom.js');
  const jt = await import('/joint-type.js');
  const { loadState } = await import('/state.js');
  const steps = %s, refuse = %s;
  const jointOf = child => Object.values(viewer.robot.joints)
    .find(j => j.children.some(c => c.isURDFLink && c.name === child));
  const names = steps.map(([child]) => jointOf(child).name);
  const seen = [];
  const look = () => seen.push(names.map(n => viewer.robot?.joints[n]?.jointType ?? null));
  look();
  const timer = setInterval(look, 5);
  for (const [i, [child, type]] of steps.entries()) {
    const j = jointOf(child);
    const link = tag => [...j.urdfNode.children].find(e => e.tagName === tag)
      .getAttribute('link');
    jt.applyTypeChanges([{ name: j.name, parent: link('parent'),
                           child: i === 1 && refuse ? refuse : link('child'),
                           type }]);
    look();
    await new Promise(r => setTimeout(r, 5));
  }
  let chain;
  const eq = await import('/edit-queue.js');
  do { chain = eq.editsSettled(); await chain; } while (chain !== eq.editsSettled());
  for (let i = 0; i < 300; i += 1) {
    if (viewer.robot?.visible && !loadState.loadCover
        && !loadState.pendingRestore) { break; }
    await new Promise(r => setTimeout(r, 100));
  }
  await new Promise(r => setTimeout(r, 300));
  clearInterval(timer);
  look();
  return { names, seen };
})()
"""


async def _session(base, browser):
    import websockets

    port = _free_port()
    profile = tempfile.mkdtemp(prefix="sw2robot-tsync-")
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
                            "!!window.viewer?.robot?.visible && "
                            "!!window.viewer.robot.links.right_plate"):
                        break
                except RuntimeError:
                    pass
                await asyncio.sleep(0.2)
            else:
                raise AssertionError("the editor never showed the robot")
            await asyncio.sleep(0.5)
            out["at_load"] = await cdp.eval(_DIFF_JS)
            steps = [("left_plate", "fixed"), ("left_plate", "continuous"),
                     ("left_plate", "prismatic"), ("left_plate", "revolute")]
            for child, typ in steps:
                r = await cdp.eval(_SET_TYPE_JS % (json.dumps(child),
                                                   json.dumps(typ)))
                out[(child, typ)] = {"kept": r["kept"],
                                     "diff": await cdp.eval(_DIFF_JS)}
            rapid = [["left_arm", "fixed"], ["left_plate", "fixed"],
                     ["top", "fixed"]]
            r = await cdp.eval(_RAPID_JS % (json.dumps(rapid), "null"))
            out["rapid"] = {**r, "diff": await cdp.eval(_DIFF_JS)}
            back = [[c, "revolute"] for c, _ in rapid]
            r = await cdp.eval(_RAPID_JS % (json.dumps(back),
                                            json.dumps("no_such_link")))
            out["refused"] = {**r, "diff": await cdp.eval(_DIFF_JS)}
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
    base, stop = _serve_mirrored(tmp_path_factory.mktemp("tsync"))
    try:
        return asyncio.run(_session(base, browser))
    finally:
        stop()


def test_the_page_starts_as_the_served_urdf(seen):
    assert seen["at_load"] == []


@pytest.mark.parametrize("typ", ["fixed", "continuous", "prismatic",
                                 "revolute"])
def test_the_mirrored_copy_follows_a_type_change_on_the_page(seen, typ):
    # the copy's joint (right_plate) changes with its source in the build;
    # the page shows it so without a reload
    assert seen[("left_plate", typ)]["diff"] == []


@pytest.mark.parametrize("typ", ["fixed", "continuous", "prismatic",
                                 "revolute"])
def test_a_type_change_keeps_the_robot_loaded(seen, typ):
    assert seen[("left_plate", typ)]["kept"]


def _went_back(seen, old, new):
    """The changed joints whose type was shown as ``new`` and later again
    as ``old``, by index."""
    out = set()
    for i in range(len(seen[0])):
        shown = [types[i] for types in seen]
        if new[i] in shown and old[i] in shown[shown.index(new[i]):]:
            out.add(i)
    return out


def test_rapid_type_changes_never_show_an_old_type_again(seen):
    # each change is shown at once; a save that ends while a later change
    # still waits must not put that change back
    r = seen["rapid"]
    assert r["seen"][-1] == ["fixed"] * 3
    assert _went_back(r["seen"], ["revolute"] * 3, ["fixed"] * 3) == set()
    assert r["diff"] == []


def test_a_refused_change_in_the_queue_leaves_the_others_shown(seen):
    # the server matches nothing for the middle change: once the queue is
    # saved, that joint shows the built type again, the other two never
    # went back
    r = seen["refused"]
    assert r["seen"][-1] == ["revolute", "fixed", "revolute"]
    went = _went_back(r["seen"], ["fixed"] * 3, ["revolute"] * 3)
    assert went == {1}
    assert r["diff"] == []
