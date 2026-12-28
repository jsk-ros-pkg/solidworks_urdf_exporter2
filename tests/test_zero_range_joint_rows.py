"""A revolute joint whose URDF limits are both 0 shows that range everywhere.

The viewer clamps a revolute value to ``lower … upper``, so a joint with
``lower="0" upper="0"`` does not move.  The side-list row used to widen its
slider to ±3.14 and the joint panel to ±180°, so the slider number changed
while the link stayed put, and nothing told the user that a range was
missing.  Now the row slider, the panel's range fields and the robot all
follow the one range ``_jointLimits`` reads from the URDF, and the row and
the panel say that a range is needed.

The fingertip example is served; in the page one of its joints is made a
revolute ``0 … 0`` joint (as a configuration can hold) and the rows rebuilt.
Needs a Chromium build and ``websockets``, like
``test_selection_highlight.py``.
"""

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request

import pytest

from tests.test_selection_highlight import serve_fingertip
from tests.test_zh_tw_editor import _Cdp, _chromium, _free_port

# make the first (movable, else fixed) joint revolute 0 … 0 and a second one revolute
# -1 … 1, rebuild the rows, drag both row sliders, open the panel of the first
_PROBE_JS = r"""
(async () => {
  const { viewer } = await import('/dom.js');
  const { buildJointRows } = await import('/tree.js');
  const { jointLinkOf } = await import('/joint-rows.js');
  const { selectLink } = await import('/link-info.js');
  const js = Object.values(viewer.robot.joints)
    .filter(j => ['revolute', 'continuous', 'prismatic', 'fixed'].includes(j.jointType)
                 && !j.mimicJoint)
    .sort((a, b) => (a.jointType === 'fixed') - (b.jointType === 'fixed'));
  if (js.length < 2) { return { error: 'need two movable joints' }; }
  const [zero, ok] = js;
  zero.jointType = 'revolute'; zero.limit = { lower: 0, upper: 0 };
  ok.jointType = 'revolute'; ok.limit = { lower: -1, upper: 1 };
  zero.setJointValue(0); ok.setJointValue(0);
  buildJointRows(viewer.robot);
  const out = {};
  for (const [tag, j] of [['zero', zero], ['ok', ok]]) {
    const child = jointLinkOf(j, 'child');
    const row = document.querySelector(`.joint[data-link="${CSS.escape(child)}"]`);
    const s = row.querySelector('input[type=range]');
    s.value = '0.9';
    s.dispatchEvent(new Event('input'));
    out[tag] = { min: Number(s.min), max: Number(s.max), slider: Number(s.value),
                 angle: Number(j.angle), tag: !!row.querySelector('.norangetag'),
                 child };
  }
  selectLink(out.zero.child);
  await new Promise(r => setTimeout(r, 300));
  const lo = document.querySelector('.jp-lo'), hi = document.querySelector('.jp-hi');
  out.panel = { lo: lo && Number(lo.value), hi: hi && Number(hi.value),
                hint: !!document.querySelector('.jp-norange') };
  return out;
})()
"""


async def _session(base, browser):
    import websockets

    port = _free_port()
    profile = tempfile.mkdtemp(prefix="sw2robot-zero-")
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
            except (OSError, ValueError, StopIteration):
                time.sleep(0.2)
        if not page:
            pytest.skip(f"{browser} did not open DevTools")
        async with websockets.connect(page["webSocketDebuggerUrl"],
                                      max_size=2**26) as ws:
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
                    pass            # context replaced mid-navigation
                await asyncio.sleep(0.2)
            else:
                raise AssertionError("the editor never fitted the camera")
            await asyncio.sleep(0.5)
            return await cdp.eval(_PROBE_JS)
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
    base, stop = serve_fingertip(tmp_path_factory.mktemp("zero"))
    try:
        return asyncio.run(_session(base, browser))
    finally:
        stop()


def test_zero_range_row_slider_is_the_urdf_range(seen):
    z = seen["zero"]
    assert (z["min"], z["max"]) == (0, 0), seen
    # the row and the robot agree: neither moved
    assert z["slider"] == 0 and z["angle"] == 0, seen
    assert z["tag"], "the row does not say that a range is needed"


def test_zero_range_panel_shows_the_urdf_range(seen):
    p = seen["panel"]
    assert (p["lo"], p["hi"]) == (0, 0), seen
    assert p["hint"], "the panel does not say that a range is needed"


def test_a_joint_with_a_range_still_follows_its_slider(seen):
    o = seen["ok"]
    assert (o["min"], o["max"]) == (-1, 1), seen
    # the row may snap to a round angle; the robot follows what it shows
    assert o["angle"] > 0.5 and abs(o["angle"] - o["slider"]) < 1e-9, seen
    assert not o["tag"], seen
