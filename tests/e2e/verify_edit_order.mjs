// Two edits made close together are applied in the order the user made them,
// each to the state it was made for, whichever answer comes first.
//  1. type a yaw into the root-frame box (no Enter), then click a row's
//     "make this link the root": the field's change sends /api/set_root_pose,
//     the click /api/set_base.  Each of the two requests is delayed in turn;
//     after things settle the link poses and joints.yaml equal what a reload
//     of the page shows, and the same for both delays.
//  2. an edit the server refuses, then a good one: the good one is applied.
//  3. a single edit writes joints.yaml as the same request sent directly does.
//  4. however the reload after a re-root ends -- its URDF answers 404, its URDF
//     request is never answered, no animation frame comes (a hidden tab), a
//     mesh answers 404, a URDF without meshes, a second load at the same time
//     -- a yaw typed 2.5 s later still reaches the server, after the re-root,
//     and once the view catches up it equals a reload.  A failed load is told
//     in the log; a load that does not end is waited for a bounded time, and
//     the log says so.
// usage: node verify_edit_order.mjs <url> <served joints.yaml>
// joints.yaml is put back as it was at the end.
import { readFileSync, writeFileSync } from 'node:fs';
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://localhost:8090';
const YAML = process.argv[3] ?? '../../examples/fingertip/fingertip.joints.yaml';
const URL = BASE + (BASE.includes('?') ? '&' : '?') + 'lang=ja';
const CHROME = process.env.CHROME_PATH
  ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const EXTRA = (process.env.CHROME_ARGS ?? '').split(',').map(s => s.trim()).filter(Boolean);
const SHOT = process.env.E2E_SHOT;          // optional screenshot path
let fail = 0;
const check = (n, ok, d = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${n}${d ? '  -- ' + d : ''}`); if (!ok) { fail++; } };

const ORIG = readFileSync(YAML, 'utf8');
const post = async (path, body) => (await fetch(BASE + path, {
  method: 'POST', headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body) })).json();
const origBase = (await (await fetch(BASE + '/api/root_pose')).json()).base;
// the package as it was: the file back, and a rebuild from it
const restore = async () => {
  writeFileSync(YAML, ORIG, { encoding: 'utf8' });
  await post('/api/set_base', { link: origBase });
  writeFileSync(YAML, ORIG, { encoding: 'utf8' });
  await post('/api/set_root_pose', { absolute: { rpy: [0, 0, 0], xyz: [0, 0, 0] } });
  writeFileSync(YAML, ORIG, { encoding: 'utf8' });
};

const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new', args: ['--disable-gpu', ...EXTRA] });
const page = await browser.newPage();
await page.setViewport({ width: 1400, height: 900 });
const errs = []; page.on('pageerror', e => errs.push(e.message.split('\n')[0]));

let delayed = null;              // the edit route whose request waits 400 ms
let urdfMode = null;             // what the next URDF request gets (part 4)
let meshMode = false;            // every mesh request answers 404 (part 4)
const sent = [];                 // the edit requests the page sent, in order
const MESH = /\.(glb|stl|dae|obj)(\?|$)/i;
await page.setRequestInterception(true);
page.on('request', req => {
  const url = req.url();
  const path = new globalThis.URL(url).pathname;
  if (req.method() === 'POST' && /^\/api\/set_(base|root_pose)$/.test(path)) {
    sent.push(path);
  }
  if (urdfMode && req.method() === 'GET' && path.endsWith('.urdf')) {
    const mode = urdfMode;
    urdfMode = null;
    if (mode === '404') {
      req.respond({ status: 404, contentType: 'text/plain', body: 'gone' });
    } else if (mode === 'nomesh') {
      fetch(url).then(r => r.text()).then(x => req.respond({
        status: 200, contentType: 'application/xml',
        body: x.replace(/<(visual|collision)\b[\s\S]*?<\/\1>/g, '') }));
    }
    return;                      // 'hang': never answered
  }
  if (meshMode && req.method() === 'GET' && MESH.test(path)) {
    req.respond({ status: 404, contentType: 'text/plain', body: 'gone' });
  } else if (delayed && req.method() === 'POST' && url.includes(delayed)) {
    setTimeout(() => req.continue(), 400);
  } else {
    req.continue();
  }
});

const open = async () => {
  await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForFunction(
    () => [...document.querySelectorAll('#log div')]
      .some(d => d.textContent.includes('カメラを調整しました')), { timeout: 60000 });
};

// every queued edit answered and shown, no reload half done
const settle = () => page.evaluate(async () => {
  const eq = await import('/edit-queue.js');
  const { loadState } = await import('/state.js');
  const v = document.getElementById('viewer');
  let chain;
  do { chain = eq.editsSettled(); await chain; } while (chain !== eq.editsSettled());
  for (let i = 0; i < 600; i += 1) {
    if (v.robot?.visible && !loadState.loadCover && !loadState.pendingRestore) { break; }
    await new Promise(r => setTimeout(r, 50));
  }
  await new Promise(r => setTimeout(r, 300));
});

// every link's world matrix, as drawn
const poses = () => page.evaluate(() => {
  const v = document.getElementById('viewer');
  v.robot.updateMatrixWorld(true);
  return Object.fromEntries(Object.entries(v.robot.links)
    .map(([n, l]) => [n, l.matrixWorld.elements.slice()]));
});
const maxDiff = (a, b) => {
  const names = Object.keys(a);
  if (names.length !== Object.keys(b).length) { return Infinity; }
  let m = 0;
  for (const n of names) {
    if (!b[n]) { return Infinity; }
    a[n].forEach((x, i) => { m = Math.max(m, Math.abs(x - b[n][i])); });
  }
  return m;
};

// the field first, then the button -- as a user does it
const yawThenReroot = () => page.evaluate(async () => {
  const f = document.getElementById('r_y');
  f.focus();
  f.value = '90';
  // the row of a link that is not the root's component now
  const { rows } = await import('/joint-rows.js');
  const { packageState } = await import('/state.js');
  const rec = [...rows.values()].find(r => r.child !== packageState.rootBaseName
    && r.row?.querySelector('.mkroot'));
  const btn = rec.row.querySelector('.mkroot');
  // a click moves the focus first: the field's change, then the click
  f.dispatchEvent(new Event('change', { bubbles: true }));
  f.blur();
  btn.click();
  return rec.child;
});

try {
  await restore();
  const results = {};
  let target = null;
  for (const late of ['/api/set_root_pose', '/api/set_base']) {
    await restore();
    await open();
    delayed = late;
    target = await yawThenReroot();
    await settle();
    delayed = null;
    const drawn = await poses();
    const yaml = readFileSync(YAML, 'utf8');
    await open();
    const reloaded = await poses();
    const d = maxDiff(drawn, reloaded);
    check(`${late} answered last: the drawn link poses equal a reload`, d < 1e-4,
          `max diff ${d}`);
    results[late] = yaml;
  }
  // what the two requests write when sent one after the other, field first
  await restore();
  await post('/api/set_root_pose',
             { absolute: { rpy: [0, 0, Math.PI / 2], xyz: [0, 0, 0] } });
  await post('/api/set_base', { link: target });
  const inOrder = readFileSync(YAML, 'utf8');
  const keys = y => y.split('\n').filter(l => /^(base|root)/.test(l)).join(' / ');
  for (const late of Object.keys(results)) {
    check(`${late} answered last: joints.yaml is what the field, then the button write`,
          results[late] === inOrder && inOrder !== ORIG,
          `${keys(results[late])}  vs  ${keys(inOrder)}`);
  }

  // ---- 2) a refused edit does not stop the next one ---------------------
  await restore();
  await open();
  const after = await page.evaluate(async () => {
    const eq = await import('/edit-queue.js');
    const bad = eq.queueEdit(post => post('/api/set_base', { link: '__no_such_link__' }));
    const { reRoot } = await import('/camera-reroot.js');
    const v = document.getElementById('viewer');
    // a link that is not the root now
    const target = Object.values(v.robot.links).find(l => l.parent?.isURDFJoint).name;
    const good = reRoot(target);
    await bad; await good;
    return { target, base: (await (await fetch('/api/root_pose')).json()).base };
  });
  await settle();
  check('a refused edit, then a good one: the good one is applied',
        after.base !== origBase && !!after.base, JSON.stringify(after));

  // ---- 3) a single edit writes what the request alone writes ------------
  await restore();
  await open();
  await page.evaluate(() => {
    const f = document.getElementById('r_y');
    f.value = '90';
    f.dispatchEvent(new Event('change', { bubbles: true }));
  });
  await settle();
  const viaPage = readFileSync(YAML, 'utf8');
  await restore();
  await post('/api/set_root_pose',
             { absolute: { rpy: [0, 0, Math.PI / 2], xyz: [0, 0, 0] } });
  const direct = readFileSync(YAML, 'utf8');
  check('a single root-pose edit writes joints.yaml as the request alone does',
        viaPage === direct, viaPage.slice(0, 300));

  // ---- 4) however the reload ends, the next edit is sent ----------------
  const logHas = text => page.evaluate(x => [...document.querySelectorAll('#log div')]
    .some(d => d.textContent.includes(x)), text);
  // what the two requests write when sent one after the other, button first
  await restore();
  await post('/api/set_base', { link: target });
  await post('/api/set_root_pose',
             { absolute: { rpy: [0, 0, Math.PI / 2], xyz: [0, 0, 0] } });
  const rerootThenYaw = readFileSync(YAML, 'utf8');
  for (const row of ['urdf404', 'urdfHang', 'noFrame', 'mesh404', 'noMeshes', 'twoLoads']) {
    await restore();
    await open();
    const said = await page.evaluate(() => ({
      failed: t('urdf.error', { detail: '' }).trim(),
      stalled: t('load.stalled', { s: '#' }).split('#')[0] }));
    sent.length = 0;
    urdfMode = { urdf404: '404', urdfHang: 'hang', noMeshes: 'nomesh' }[row] ?? null;
    meshMode = row === 'mesh404';
    await page.evaluate(async (row, target) => {
      if (row === 'noFrame') {
        // a hidden tab: frames are held back until it is shown again
        window.__frames = [];
        window.__raf = window.requestAnimationFrame;
        window.requestAnimationFrame = cb => { window.__frames.push(cb); return 0; };
      }
      const { rows } = await import('/joint-rows.js');
      const rec = [...rows.values()].find(r => r.child === target);
      rec.row.querySelector('.mkroot').click();
      if (row === 'twoLoads') {
        // a load outside the line (as the collision preview starts one)
        const { loadRobot } = await import('/load.js');
        const { packageState } = await import('/state.js');
        loadRobot(packageState.currentInfo, { keepPose: true });
      }
    }, row, target);
    await new Promise(r => setTimeout(r, 2500));
    await page.evaluate(() => {
      const f = document.getElementById('r_y');
      f.value = '90';
      f.dispatchEvent(new Event('change', { bubbles: true }));
    });
    const t0 = Date.now();
    while (!sent.includes('/api/set_root_pose') && Date.now() - t0 < 40000) {
      await new Promise(r => setTimeout(r, 200));
    }
    check(`${row}: both edits reach the server, in order`,
          sent.join(',') === '/api/set_base,/api/set_root_pose', sent.join(','));
    const stalled = await logHas(said.stalled);
    const bounded = row === 'urdfHang' || row === 'noFrame';
    check(`${row}: ${bounded ? 'the bounded wait is said in the log' : 'the load ended, no bounded wait'}`,
          stalled === bounded);
    if (row === 'urdf404') {
      check(`${row}: the failed reload is told in the log`, await logHas(said.failed));
    }
    urdfMode = null;
    meshMode = false;
    await page.evaluate(() => {
      if (!window.__raf) { return; }
      window.requestAnimationFrame = window.__raf;
      window.__raf = null;
      const held = window.__frames.splice(0);
      requestAnimationFrame(ts => held.forEach(cb => cb(ts)));
    });
    await settle();
    const drawn = await poses();
    const yaml = readFileSync(YAML, 'utf8');
    await open();
    // the yaw comes last here and is applied in place, which moves the robot
    // object -- the frame-only base_link -- instead of rebuilding it; every
    // other link is drawn where a reload draws it
    const reloaded = await poses();
    delete drawn.base_link;
    delete reloaded.base_link;
    const d = maxDiff(drawn, reloaded);
    check(`${row}: once the view catches up, the drawn link poses equal a reload`,
          d < 1e-4, `max diff ${d}`);
    check(`${row}: joints.yaml is what the button, then the field write`,
          yaml === rerootThenYaw && yaml !== ORIG, keys(yaml));
  }
  if (SHOT) { await page.screenshot({ path: SHOT }); }
} finally {
  await restore();
  await browser.close();
}
check('no page errors', errs.length === 0, errs.join(' | '));
console.log(fail ? `\n${fail} FAILED` : '\nALL PASS');
process.exit(fail ? 1 : 0);
