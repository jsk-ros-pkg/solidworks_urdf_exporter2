// Net for the bare-key shortcut handler registered on window by the web editor.
//
// The handler matches BARE ev.key and returns early only for a focused field,
// so with focus on <body> every browser/OS chord whose letter it knows fires an
// editor command as a side effect: Ctrl+C reset the camera, Ctrl+V re-centred
// the pan, Ctrl+F flipped a joint axis (a MODEL EDIT).  The sibling keydown
// handler on window (undo/redo) already guards on (ctrlKey || metaKey).
//
// Both directions are checked for every key, because a "fix" that simply kills
// the shortcut also makes the bug go away:
//   * bare <key>   STILL runs the command   (the feature must survive)
//   * Ctrl+<key>   does NOT run the command (the bug must be gone)
//
// Observables, all language-independent:
//   c -> resetView()            : viewer.camera.position
//   v -> recenterPan()          : viewer.controls.target
//   f -> flipTargetJointAxis()  : the POST to /api/set_axis, seen on the wire
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://localhost:8090';
const URL = BASE + (BASE.includes('?') ? '&' : '?') + 'lang=ja';
const CHROME = process.env.CHROME_PATH
  ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const EXTRA = (process.env.CHROME_ARGS ?? '').split(',').map(s => s.trim()).filter(Boolean);
const sleep = ms => new Promise(r => setTimeout(r, ms));
let failures = 0;
const check = (n, ok, d = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${n}${d ? '  -- ' + d : ''}`);
  if (!ok) failures++;
};

const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new', args: ['--disable-gpu', ...EXTRA] });
const page = await browser.newPage();
await page.setViewport({ width: 1500, height: 900 });
const errs = [];
page.on('pageerror', e => errs.push(e.message.split('\n')[0]));
// Exercise the toolbar with the update banner visible, regardless of release state.
await page.setRequestInterception(true);
const versionURL = new globalThis.URL('/api/version', BASE).href;
page.on('request', request => {
  if (request.url() === versionURL) {
    return request.respond({ contentType: 'application/json', body: JSON.stringify({
      current: '0.0.0', latest: '0.0.1', update_available: true, frozen: false,
    }) });
  }
  return request.continue();
});
// 'f' mutates the served URDF through this POST -- watch the wire, so the check
// does not depend on the reload that follows finishing in time.
let axisPosts = 0;
page.on('request', r => {
  if (r.method() === 'POST' && r.url().includes('/api/set_axis')) { axisPosts++; }
});

await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
await page.waitForFunction(() => window.sw2robot && window.viewer?.robot,
                           { timeout: 60000 });
await sleep(1500);

// The handler returns early for INPUT/SELECT/TEXTAREA/contentEditable.  With
// focus in a field we would be testing that early return, not the missing
// modifier guard -- so pin focus on <body> and assert it.
await page.evaluate(() => { document.activeElement?.blur?.(); });
const active = await page.evaluate(() => document.activeElement?.tagName ?? null);
check('setup: focus is on <body>, not a field', active === 'BODY', `activeElement=${active}`);

const cam = () => page.evaluate(() => window.viewer.camera.position.toArray());
const tgt = () => page.evaluate(() => window.viewer.controls.target.toArray());
const far = (a, b) => a.some((v, i) => Math.abs(v - b[i]) > 1e-3);
const bare = async k => { await page.keyboard.press(k); await sleep(1200); };
const withMod = async (mod, k) => {
  await page.keyboard.down(mod);
  await page.keyboard.press(k);
  await page.keyboard.up(mod);
  await sleep(1200);
};
const ctrl = k => withMod('Control', k);
const shift = k => withMod('Shift', k);

// ---- c: resetView() -------------------------------------------------------
await bare('c');                       // land on the reset ("home") framing
const camHome = await cam();
const nudge = () => page.evaluate(() => {
  window.viewer.camera.position.x += 0.05;
  window.viewer.camera.position.y += 0.05;
  window.viewer.camera.position.z += 0.05;
  window.viewer.controls.update();
  window.viewer.redraw();
});
await nudge();
const camMoved = await cam();
check('setup: nudging the camera is observable', far(camHome, camMoved),
      JSON.stringify(camMoved.map(v => +v.toFixed(4))));

await ctrl('c');                       // Ctrl+C is COPY, not "reset the view"
const camAfterCtrl = await cam();
check('Ctrl+C does not reset the view', far(camAfterCtrl, camHome),
      `cam=${JSON.stringify(camAfterCtrl.map(v => +v.toFixed(4)))} `
      + `home=${JSON.stringify(camHome.map(v => +v.toFixed(4)))}`);

await bare('c');                       // ...but the bare shortcut still works
const camAfterBare = await cam();
check('bare c still resets the view', !far(camAfterBare, camHome),
      JSON.stringify(camAfterBare.map(v => +v.toFixed(4))));

// Shift is deliberately NOT part of the guard: the handler matches uppercase on
// purpose ('t' || 'T', 'c' || 'C'), so Shift+<letter> is real input, and
// Shift+drag is box-select.  Pin that down, or "guard shiftKey too" looks free.
await nudge();
const camShiftMoved = await cam();
await shift('c');
const camAfterShift = await cam();
check('Shift+C still resets the view', far(camShiftMoved, camAfterShift)
      && !far(camAfterShift, camHome),
      JSON.stringify(camAfterShift.map(v => +v.toFixed(4))));

// ---- v: recenterPan() -----------------------------------------------------
await bare('v');                       // land on the re-centred orbit target
const tgtHome = await tgt();
const pan = () => page.evaluate(() => {
  window.viewer.controls.target.x += 0.02;
  window.viewer.controls.target.y += 0.02;
  window.viewer.controls.target.z += 0.02;
  window.viewer.controls.update();
  window.viewer.redraw();
});
await pan();
const tgtMoved = await tgt();
check('setup: panning the orbit target is observable', far(tgtHome, tgtMoved),
      JSON.stringify(tgtMoved.map(v => +v.toFixed(4))));

await ctrl('v');                       // Ctrl+V is PASTE, not "re-centre"
const tgtAfterCtrl = await tgt();
check('Ctrl+V does not recentre the orbit pan', far(tgtAfterCtrl, tgtHome),
      `tgt=${JSON.stringify(tgtAfterCtrl.map(v => +v.toFixed(4)))} `
      + `home=${JSON.stringify(tgtHome.map(v => +v.toFixed(4)))}`);

await bare('v');
const tgtAfterBare = await tgt();
check('bare v still recentres the orbit pan', !far(tgtAfterBare, tgtHome),
      JSON.stringify(tgtAfterBare.map(v => +v.toFixed(4))));

// ---- Escape is exempt from the guard, on purpose --------------------------
// Every Escape branch in the handler only cancels/dismisses, and the overlay
// branch at the top of the handler already runs Escape under any modifier, so
// Ctrl+Escape keeps meaning "cancel" rather than becoming a no-op.
const firstLink = await page.evaluate(() => {
  const n = Object.keys(window.viewer.robot.links)[0];
  window.sw2robot.select(n);
  return n;
});
await sleep(600);
await page.evaluate(() => { document.activeElement?.blur?.(); });
const selBefore = await page.evaluate(() => window.sw2robot.dump().selected);
check('setup: a link is selected before the Escape check', selBefore === firstLink,
      `selected=${selBefore}`);
await ctrl('Escape');
const selAfter = await page.evaluate(() => window.sw2robot.dump().selected);
check('Ctrl+Escape still clears the selection (Escape is exempt)',
      selAfter === null, `selected=${selAfter}`);

// ---- Space: view orientation menu and navigation gizmo -------------------
const menuVisible = () => page.$eval('#viewmenu',
  el => el.getClientRects().length > 0 && getComputedStyle(el).visibility === 'visible');
const viewCenter = () => page.$eval('#viewwrap', el => {
  const { left, top, width, height } = el.getBoundingClientRect();
  return { x: left + width / 2, y: top + height / 2 };
});
const openViewMenu = async () => {
  const { x, y } = await viewCenter();
  await page.mouse.move(x, y);
  await page.keyboard.press('Space');
};
const pose = () => page.evaluate(() => new Promise(resolve => {
  // Wait for viewer updates and the gizmo's projection before sampling.
  requestAnimationFrame(() => requestAnimationFrame(() => {
    const { camera, controls } = window.viewer;
    resolve([...camera.position.toArray(), ...controls.target.toArray()]);
  }));
}));
const clickPose = async selector => {
  const hit = await page.$eval(selector, el => {
    const { left, top, width, height } = el.getBoundingClientRect();
    const x = left + width / 2;
    const y = top + height / 2;
    const target = document.elementFromPoint(x, y);
    return {
      x, y, reachable: width > 0 && height > 0 && el.contains(target),
      target: target?.outerHTML.split('>')[0] ?? null,
    };
  });
  if (hit.reachable) await page.mouse.click(hit.x, hit.y);
  return { pose: await pose(), clicked: hit.reachable, hit: hit.target };
};
const compareView = (label, button, before, actual) => {
  check(label, button.clicked && before.clicked && actual.clicked
        && far(before.pose, actual.pose) && !far(button.pose, actual.pose),
        JSON.stringify({ button, before, actual }));
};

await page.waitForSelector('#updateBar', { visible: true });
const readLayout = () => page.evaluate(() => {
  const rect = id => document.getElementById(id).getBoundingClientRect();
  const view = rect('viewwrap');
  const gizmo = rect('navgizmo');
  return {
    top: gizmo.top - view.top,
    right: view.right - gizmo.right,
    toolbarGap: gizmo.left - rect('views').right,
    viewButtons: document.querySelectorAll('#views button[data-v]').length,
    legendGap: document.getElementById('heatlegend')
      ? rect('heatlegend').top - gizmo.bottom : null,
  };
});
const layout = await readLayout();
check('gizmo sits at the top right of the viewer clear of the toolbar',
      layout.top >= 0 && layout.top <= 16 && layout.right >= 0 && layout.right <= 16
      && layout.toolbarGap >= 0, JSON.stringify(layout));
check('toolbar has only one orientation button', layout.viewButtons === 1);
await page.evaluate(() => document.activeElement?.blur?.());
await openViewMenu();
check('Space over the viewer opens the view menu', await menuVisible());
await page.keyboard.press('Escape');
check('Escape closes the view menu', !(await menuVisible()));

await openViewMenu();
const openBeforeOutsideClick = await menuVisible();
await page.click('#title');
check('clicking outside closes the view menu',
      openBeforeOutsideClick && !(await menuVisible()));

const pickMenuView = async name => {
  // Space on a focused gizmo axis activates that axis instead.
  await page.evaluate(() => document.activeElement?.blur());
  await openViewMenu();
  if (!(await menuVisible())) return { pose: await pose(), clicked: false };
  return clickPose(`#viewmenu button[data-v="${name}"]`);
};
const menuFront = await pickMenuView('front');
check('selecting Front closes the Space menu',
      menuFront.clicked && !(await menuVisible()));

const { x, y } = await viewCenter();
const beforeClick = await pose();
await page.mouse.click(x, y, { button: 'right' });
check('stationary right-click opens no view menu and leaves the camera in place',
      !(await menuVisible()) && !far(beforeClick, await pose()));
if (await menuVisible()) await page.keyboard.press('Escape');

await page.evaluate(() => {
  const dialog = document.createElement('div');
  dialog.id = 'orientation-test-dialog';
  dialog.setAttribute('role', 'dialog');
  dialog.style.cssText = 'position: fixed; left: 0; top: 0; width: 20px; height: 20px;';
  document.body.append(dialog);
});
await openViewMenu();
check('Space leaves the view menu closed while a dialog is visible', !(await menuVisible()));
await page.$eval('#orientation-test-dialog', el => el.remove());

const beforePan = await pose();
await page.mouse.move(x, y);
await page.mouse.down({ button: 'right' });
await page.mouse.move(x + 40, y + 20, { steps: 4 });
await page.mouse.up({ button: 'right' });
const afterPan = await pose();
const offset = p => p.slice(0, 3).map((v, i) => v - p[i + 3]);
const direction = p => {
  const delta = offset(p);
  return delta.map(v => v / Math.hypot(...delta));
};
check('right-drag pans without opening the view menu',
      far(beforePan.slice(3), afterPan.slice(3)) && !far(offset(beforePan), offset(afterPan))
      && !(await menuVisible()), JSON.stringify({ beforePan, afterPan }));

const iso = await pickMenuView('iso');
const isoOffset = iso.pose.slice(0, 3).map((v, i) => v - iso.pose[i + 3]);
const diagonal = Math.hypot(...isoOffset) / Math.sqrt(3);
check('Space menu restores the isometric direction',
      iso.clicked && diagonal > 0 && !far(isoOffset, [diagonal, diagonal, -diagonal]));

const isoSelector = '#views button[data-v="iso"]';
const hasIso = !!await page.$(isoSelector);
check('Iso is available directly in the toolbar', hasIso);
if (hasIso) {
  check('Iso matches the upstream label and localized tooltip',
        await page.$eval(isoSelector, el => el.textContent.trim() === '◇ Iso'
          && el.dataset.i18nTitle === 't.iso' && el.title === '等角投影'));
  // Orbit over empty canvas. Dispatch a second activation while the mouse
  // is captured so the click cannot end the original gesture.
  await page.mouse.move(x, y / 2);
  await page.mouse.down();
  await page.mouse.move(x + 65, y / 2 + 25, { steps: 5 });
  const orbit = await pose();
  await page.$eval(isoSelector, el => el.click());
  const during = await pose();
  await page.mouse.up();
  check('Iso does not interrupt an active orbit', far(iso.pose, orbit) && !far(orbit, during));
  const direct = await clickPose(isoSelector);
  check('toolbar Iso matches the isometric menu direction after release',
        direct.clicked && !far(offset(direct.pose), isoOffset), JSON.stringify(offset(direct.pose)));
}

const inputFocused = await page.evaluate(() => {
  const input = document.createElement('input');
  input.id = 'shortcut-test-input';
  document.getElementById('panel').append(input);
  input.focus({ preventScroll: true });
  return document.activeElement === input;
});
await openViewMenu();
check('Space in a focused input leaves the view menu closed',
      inputFocused && !(await menuVisible()) &&
      await page.$eval('#shortcut-test-input', el => el.value === ' '));
await page.$eval('#shortcut-test-input', el => el.remove());
// Clear any unexpected open menu so the axis checks can still run.
if (await menuVisible()) { await page.keyboard.press('Escape'); }

for (const [axis, view] of Object.entries({
  '+x': 'front', '-x': 'back', '+y': 'right', '-y': 'left',
  '+z': 'top', '-z': 'bottom',
})) {
  const button = await pickMenuView(view);
  // Reproject from iso so every axis is separated and the pose must change.
  const before = await pickMenuView('iso');
  const actual = await clickPose(`#navgizmo [data-axis="${axis}"] circle`);
  compareView(`gizmo ${axis} matches the ${view} menu view`, button, before, actual);
}

// A real click, with no blur() in between: the axis must not keep the focus.
await pickMenuView('iso');
await page.click('#navgizmo [data-axis="+x"] circle');
await page.hover('#viewer');
await page.keyboard.press('Space');
check('Space opens the view menu right after a click on a gizmo axis', await menuVisible());
await page.keyboard.press('Escape');

for (const [button, card] of [['#renamelistbtn', '#renamelist'], ['#masslistbtn', '#masslist']]) {
  await page.click(button);
  await page.waitForSelector(`${card} .card`, { visible: true });
  const gap = await page.evaluate(c => document.querySelector(c).getBoundingClientRect().top
    - document.getElementById('navgizmo').getBoundingClientRect().bottom, card);
  check(`${card} leaves the whole gizmo free`, gap >= 0, `gap=${gap}`);
  await page.click(button);
  await page.evaluate(c => document.querySelector(c)?.remove(), card);
}

for (const key of ['Enter', 'Space']) {
  const beforeKeyboard = await pickMenuView('iso');
  await page.$eval('#navgizmo [data-axis="+x"]', el => el.focus());
  await page.keyboard.press(key);
  const afterKeyboard = await pose();
  check(`${key} on a focused gizmo axis snaps to that view`,
        beforeKeyboard.clicked && far(beforeKeyboard.pose, afterKeyboard)
        && !far(menuFront.pose, afterKeyboard) && !(await menuVisible()));
}

await page.setViewport({ width: 950, height: 360 });
if (hasIso) {
  const compactIso = await clickPose(isoSelector);
  check('Iso stays reachable after narrowing the window',
        compactIso.clicked && !far(direction(compactIso.pose), direction(iso.pose)),
        JSON.stringify(compactIso));
}
await page.click('#massheat');
await page.waitForSelector('#heatlegend', { visible: true });
const compactLayout = await readLayout();
check('gizmo clears the wrapped toolbar and heat legend in a compact viewer',
      compactLayout.toolbarGap >= 0 && compactLayout.legendGap >= 0,
      JSON.stringify(compactLayout));
await page.click('#massheat');
await page.setViewport({ width: 1500, height: 900 });

// ---- f: flipTargetJointAxis() -- run last because it reloads the robot ----
const plan = await page.evaluate(() => {
  const j = Object.values(window.viewer.robot.joints)
    .find(x => x.jointType !== 'fixed' && !x.mimicJoint);
  const child = j && Object.values(window.viewer.robot.links)
    .find(l => l.parent === j);
  return { joint: j?.name ?? null, link: child?.name ?? null };
});
check('setup: a movable joint and its child link exist',
      !!plan.joint && !!plan.link, JSON.stringify(plan));
await page.evaluate(l => window.sw2robot.select(l), plan.link);
await sleep(600);
await page.evaluate(() => { document.activeElement?.blur?.(); });

axisPosts = 0;
await ctrl('f');                       // Ctrl+F is FIND, not "flip the axis"
check('Ctrl+F does not flip the joint axis', axisPosts === 0,
      `POST /api/set_axis x${axisPosts}`);

await bare('f');
await sleep(1500);
check('bare f still flips the joint axis', axisPosts === 1,
      `POST /api/set_axis x${axisPosts}`);

// /api/set_axis is self-inverse, so an EVEN number of flips is already back
// where we started: only an odd count needs one more to restore the fixture for
// a re-run (and for any script that follows this one).
if (axisPosts % 2 === 1) {
  await page.evaluate(j => fetch('/api/set_axis', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ joints: [j] }) }).then(r => r.json()), plan.joint);
  await sleep(800);
}

check('no page errors', errs.length === 0, errs.join(' | '));

await browser.close();
console.log(failures ? `\n${failures} FAILURE(S)` : '\nALL PASS');
process.exit(failures ? 1 : 0);
