// Browser E2E: the page shows what the server holds, without a reload.
//   1. a refused edit (a negative target mass) puts the control back to the
//      server's value, in the link window and in the mass popup;
//   2. turning the root frame redraws the open link window (its bounding box
//      is the one a fresh page shows for the new orientation);
//   3. after a reload the undo button is enabled when the server has an undo;
//   4. turning the root frame with the root link selected (and the mass list
//      open) shows the root link's centre of mass, inertia, frame triad and
//      centre-of-mass marker as a fresh page does: its <inertial> is written
//      in the root frame, so the rebuilt URDF has another one.
//
// Prereqs (a CAD package, e.g. a copy of examples/fingertip, built once):
//   uv run python -m sw2robot.exporter.build <pkg> --config <pkg>/fingertip.joints.yaml
//   uv run python -m sw2robot.editor.webserver <pkg> --port 8090
//   cd tests/e2e && npm i
// Run:
//   node tests/e2e/verify_page_follows_server.mjs [url]
//
// Takes back every edit it made (POST /api/undo) before exiting.
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://127.0.0.1:8090';
const URL = BASE + (BASE.includes('?') ? '&' : '?') + 'lang=en';
const CHROME = process.env.CHROME_PATH
  ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const sleep = ms => new Promise(r => setTimeout(r, ms));
let fails = 0;
const check = (n, ok, d = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${n}${d ? '  -- ' + d : ''}`);
  if (!ok) { fails += 1; }
};
const waitFor = async (fn, ms = 25000) => {
  for (let i = 0; i * 250 < ms; i++) {
    if (await fn()) { return true; }
    await sleep(250);
  }
  return false;
};

const EXTRA_ARGS = (process.env.CHROME_ARGS ?? '')
  .split(',').map(s => s.trim()).filter(Boolean);
const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new',
  args: ['--no-sandbox', ...EXTRA_ARGS] });
const page = await browser.newPage();
await page.setViewport({ width: 1500, height: 900 });
page.on('pageerror', e => {
  console.log('PAGEERROR', e.stack ?? e.message);
  fails += 1;
});

const history = () => page.evaluate(async () =>
  (await fetch('/api/history')).json());
const open = async () => {
  await page.goto(URL, { waitUntil: 'networkidle2', timeout: 60000 });
  await page.waitForSelector('.joint:not(.root) .jname', { timeout: 30000 });
  // the tree is drawn before the scene is set up; let the load finish
  await sleep(1500);
};
const linkNames = () => page.$$eval('.joint:not(.root) .jname',
  els => els.map(e => e.textContent));
const select = async name => {
  await page.evaluate(n => [...document.querySelectorAll('.joint .jname')]
    .find(e => e.textContent === n).click(), name);
  await page.waitForFunction(n =>
    document.getElementById('linkinfo').style.display === 'block'
    && document.getElementById('selname')?.textContent.includes(n),
  { timeout: 15000 }, name);
};
// the bounding-box size the open link window shows, as [x, y, z] mm
const bbox = () => page.evaluate(() => {
  const m = document.getElementById('linkinfo').innerText
    .match(/(-?[\d.]+) × (-?[\d.]+) × (-?[\d.]+) mm/);
  return m ? m.slice(1).map(Number) : null;
});
const logHas = s => page.evaluate(x =>
  document.getElementById('log').innerText.includes(x), s);
const rootFields = () => page.$$eval('#rootbox .rnum', els => els.map(e => e.value));
// the centre of mass and inertia rows of the open link window, as one string
const inertialShown = () => page.evaluate(() => {
  const s = document.getElementById('linkinfo').innerText;
  const com = s.match(/\((-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\) mm/);
  const ii = s.match(/ixx=\S+ iyy=\S+ izz=\S+/);
  return `${com ? com[0] : '-'} ${ii ? ii[0] : '-'}`;
});
// where the selected link's frame triad and centre-of-mass marker are drawn
const selectionVisuals = () => page.evaluate(() => window.sw2robot.selectionVisuals());
// the centre of mass the mass list shows as the built one for `link`
const massListCom = link => page.evaluate(l => {
  const row = document.querySelector(`#masslist tr[data-link="${l}"]`);
  const detail = row?.nextElementSibling;
  if (!detail?.classList.contains('ie-row')) { return null; }
  return [...detail.querySelectorAll('input')].map(e => e.placeholder).join(' ');
}, link);
const near = (a, b, tol = 1e-6) => a.length === b.length
  && a.every((v, i) => Math.abs(v - b[i]) < tol);

try {
  await open();
  const startUndo = (await history()).undo.length;

  // ---- 2. the open link window follows a root turn --------------------------
  // a link whose box is not as tall as it is deep, so a turn about X shows
  let target = null;
  let before = null;
  for (const n of await linkNames()) {
    await select(n);
    const b = await bbox();
    if (b && Math.abs(b[1] - b[2]) > 0.5) { target = n; before = b; break; }
  }
  check('a link with an uneven bounding box', target !== null);
  const fields = await rootFields();
  await page.evaluate(() =>
    document.querySelector('#rootbox .rot[data-ax="0"][data-s="1"]').click());
  await waitFor(async () => JSON.stringify(await rootFields()) !== JSON.stringify(fields));
  const turned = await waitFor(async () => {
    const b = await bbox();
    return b && Math.abs(b[1] - before[2]) < 0.2 && Math.abs(b[2] - before[1]) < 0.2;
  }, 10000);
  const after = await bbox();
  check('the open link window shows the box of the turned robot', turned,
        `before ${before}, after ${after}`);
  check('the undo button follows the in-place edit',
        await page.$eval('#undo', b => !b.disabled));

  // ---- 3. undo / redo after a reload ----------------------------------------
  await open();
  const h = await history();
  const undo = await page.$eval('#undo', b => ({ disabled: b.disabled, title: b.title }));
  check('the server has an undo', h.undo.length > 0, JSON.stringify(h));
  await waitFor(async () => !(await page.$eval('#undo', b => b.disabled)), 5000);
  const undo2 = await page.$eval('#undo', b => ({ disabled: b.disabled, title: b.title }));
  check('after a reload the undo button is enabled', !undo2.disabled, JSON.stringify(undo));
  check('its title names the last edit',
        undo2.title.includes(h.undo[h.undo.length - 1]), undo2.title);
  await select(target);
  const fresh = await bbox();
  check('a fresh page shows the same box as the window did', after && fresh
        && fresh.every((v, i) => Math.abs(v - after[i]) < 0.2),
        `window ${after}, fresh ${fresh}`);

  // ---- 1. a refused value is not left in the control ------------------------
  await page.evaluate(() => document.querySelector('#linkinfo #li_bm').click());
  await page.waitForSelector('#linkinfo #li_masst', { timeout: 30000 });
  await page.waitForFunction(() =>
    document.querySelector('#linkinfo #li_masst')?.value !== '', { timeout: 30000 });
  const kept = await page.$eval('#linkinfo #li_masst', e => e.value);
  await page.evaluate(() => {
    const e = document.querySelector('#linkinfo #li_masst');
    e.value = '-5';
    e.dispatchEvent(new Event('change'));
  });
  await waitFor(() => logHas('mass must be positive'), 10000);
  const shown = await waitFor(async () =>
    (await page.$eval('#linkinfo #li_masst', e => e.value)) === kept, 10000);
  check('link window: the refused mass is replaced by the server\'s', shown,
        await page.$eval('#linkinfo #li_masst', e => e.value));

  await page.evaluate(() => document.getElementById('masslistbtn').click());
  const row = `#masslist tr[data-link="${target}"] .mt`;
  await page.waitForSelector(row, { timeout: 15000 });
  const popKept = await page.$eval(row, e => e.value);
  await page.evaluate(sel => {
    const e = document.querySelector(sel);
    e.value = '-7';
    e.dispatchEvent(new Event('change'));
  }, row);
  const popShown = await waitFor(async () =>
    (await page.$eval(row, e => e.value)) === popKept, 10000);
  check('mass popup: the refused mass is replaced by the server\'s', popShown,
        await page.$eval(row, e => e.value));

  // ---- 4. the root link's own data follow a root turn ------------------------
  // The root link's frame IS the root frame: its <inertial> in the rebuilt
  // URDF is written in the turned frame, and its frame triad and centre-of-
  // mass marker sit where a fresh page draws them.  With the mass list open,
  // as a user would have it.
  await open();
  const root = await page.$eval('.joint.root', e => e.dataset.link);
  await select(root);
  await page.evaluate(() => document.getElementById('masslistbtn').click());
  await page.waitForSelector('#masslist', { timeout: 15000 });
  const rootBefore = await rootFields();
  const inertBefore = await inertialShown();
  await page.evaluate(() =>
    document.querySelector('#rootbox .rot[data-ax="2"][data-s="-1"]').click());
  await waitFor(async () =>
    JSON.stringify(await rootFields()) !== JSON.stringify(rootBefore));
  await waitFor(async () => (await inertialShown()) !== inertBefore, 10000);
  const inertTurned = await inertialShown();
  const visTurned = await selectionVisuals();
  const listTurned = await massListCom(root);
  await open();
  await select(root);
  const inertFresh = await inertialShown();
  const visFresh = await selectionVisuals();
  await page.evaluate(() => document.getElementById('masslistbtn').click());
  await page.waitForSelector(`#masslist tr[data-link="${root}"]`, { timeout: 15000 });
  const listFresh = await massListCom(root);
  check('root link: the turn changes the centre of mass / inertia shown',
        inertTurned !== inertBefore, inertTurned);
  check('root link: centre of mass and inertia are the fresh page\'s',
        inertTurned === inertFresh, `turned ${inertTurned}, fresh ${inertFresh}`);
  check('root link: frame triad where a fresh page draws it',
        visTurned && visFresh && near(visTurned.frame, visFresh.frame),
        `turned ${visTurned?.frame}, fresh ${visFresh?.frame}`);
  check('root link: centre-of-mass marker where a fresh page draws it',
        visTurned?.com && visFresh?.com && near(visTurned.com, visFresh.com),
        `turned ${visTurned?.com}, fresh ${visFresh?.com}`);
  check('root link: the open mass list shows the rebuilt inertial',
        listTurned === listFresh, `turned ${listTurned}, fresh ${listFresh}`);

  // take this script's edits back
  for (let i = 0; i < 10 && (await history()).undo.length > startUndo; i++) {
    await page.evaluate(() => fetch('/api/undo', { method: 'POST' }));
  }
} catch (e) {
  console.log('ERROR', e.stack ?? e);
  fails += 1;
} finally {
  await browser.close();
}
console.log(fails ? `${fails} check(s) failed` : 'all checks passed');
process.exit(fails ? 1 : 0);
