// Browser E2E for the link panel's collision section (joints.yaml
// `collision:`): add a primitive, move it with the numeric fields, copy it
// along a line, fit spheres to the link, and check that every change was
// saved, rebuilt into the URDF and drawn in the 3D view.  Then switch the
// link's collision source and clear it again.
//
// Prereqs (needs a CAD package, i.e. one with a graph.json):
//   1. build once:  cp -r examples/fingertip <pkg> && \
//                   uv run python -m sw2robot.exporter.build <pkg>
//   2. server:      uv run python -m sw2robot.editor.webserver <pkg> --port 8092
//   3. once:        cd tests/e2e && npm i
// Run:
//   node tests/e2e/verify_collision.mjs [url] [screenshot dir]
//
// Clears the link's collision entry before exiting.
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://127.0.0.1:8092';
const SHOTS = process.argv[3] ?? null;
const URL = BASE + (BASE.includes('?') ? '&' : '?') + 'lang=en';
const CHROME = process.env.CHROME_PATH
  ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const LINK = process.env.E2E_LINK ?? 'fingertip_back_1';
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
// the package each edit names (X-Sw2robot-Package), and the one /api/info gives
const sentPackage = [];
page.on('request', r => {
  if (r.method() === 'POST' && r.url().includes('/api/set_collision')) {
    sentPackage.push(r.headers()['x-sw2robot-package'] ?? '(none)');
  }
});
await page.goto(URL, { waitUntil: 'networkidle2', timeout: 60000 });
await page.waitForSelector('.joint .jname', { timeout: 30000 });
const shownPackage = encodeURIComponent(await page.evaluate(async () =>
  (await (await fetch('/api/info')).json()).package));

const entry = () => page.evaluate(async l =>
  (await (await fetch('/api/collision_config')).json()).links[l]?.entry ?? null,
LINK);
const linkXml = async () => {
  const urdf = await page.evaluate(async () => {
    const i = await (await fetch('/api/info')).json();
    return await (await fetch(i.urdf, { cache: 'no-store' })).text();
  });
  return urdf.split(/<link /).find(s => s.startsWith(`name="${LINK}"`)) ?? '';
};
// what the 3D view draws under the link: the primitives' names
const drawn = () => page.evaluate(l => {
  const lo = document.getElementById('viewer').robot?.links?.[l];
  const grp = lo?.children.find(c => c.name === `collision-primitives:${l}`);
  return grp ? { names: grp.children.map(c => c.userData.collPrim),
                 visible: grp.visible } : null;
}, LINK);
const shot = async name => {
  if (!SHOTS) { return; }
  // the collision section sits at the bottom of the (scrolling) link panel
  await page.evaluate(() => document.querySelector('#li_coll')
    ?.scrollIntoView({ block: 'end' }));
  await page.screenshot({ path: `${SHOTS}/${name}.png` });
};
const click = sel => page.evaluate(s => document.querySelector(s).click(), sel);
const setValue = (sel, v) => page.evaluate((s, val) => {
  const el = document.querySelector(s);
  el.value = String(val);
  el.dispatchEvent(new Event('change', { bubbles: true }));
}, sel, v);

try {
  // --- open the link panel: the collision section is there ---------------
  await page.evaluate(l => [...document.querySelectorAll('.joint .jname')]
    .find(e => e.textContent === l).click(), LINK);
  await page.waitForSelector('#li_coll .cl-add', { timeout: 15000 });
  check('link panel has the collision section',
        await page.$eval('#linkinfo', e => e.innerText.includes('Collision')));
  const modes = await page.$$eval('#li_coll .cl-mode option', os => os.map(o => o.value));
  check('collision source selector offers every mode',
        modes.join() === 'mesh,hull,coacd,file,none', modes.join());

  // --- add a primitive ----------------------------------------------------
  await click('#li_coll .cl-add[data-type="cylinder"]');
  check('cylinder saved to joints.yaml', await waitFor(async () =>
    (await entry())?.primitives?.[0]?.type === 'cylinder'));
  check('cylinder drawn under its link', await waitFor(async () =>
    (await drawn())?.names?.join() === 'cylinder_0'));

  // --- move it with the numeric fields ------------------------------------
  await page.waitForSelector('#li_coll .cl-xyz0', { timeout: 10000 });
  await setValue('#li_coll .cl-xyz0', 12);       // mm
  await setValue('#li_coll .cl-rpy1', 90);       // deg
  await setValue('#li_coll .cl-radius', 4);
  const moved = await waitFor(async () => {
    const p = (await entry())?.primitives?.[0];
    return p && Math.abs(p.xyz[0] - 0.012) < 1e-9
      && Math.abs(p.rpy[1] - Math.PI / 2) < 1e-6 && Math.abs(p.radius - 0.004) < 1e-9;
  });
  check('numeric fields move / turn / resize it (mm, deg -> m, rad)', moved,
        JSON.stringify((await entry())?.primitives?.[0]));
  const gizmo = await page.evaluate(() =>
    !!document.getElementById('viewer').scene.children
      .find(c => c.isTransformControls || c.type === 'TransformControls'
                 || c.constructor?.name === 'TransformControls'));
  check('the selected primitive has a gizmo', gizmo);
  // a drag, as TransformControls reports it: the object moves, then the
  // drag ends -- the field follows and the pose is saved
  await page.evaluate(() => {
    const tc = document.getElementById('viewer').scene.children
      .find(c => c.constructor?.name === 'TransformControls' || c.isTransformControls);
    tc.dispatchEvent({ type: 'dragging-changed', value: true });
    tc.object.position.z += 0.003;
    tc.dispatchEvent({ type: 'objectChange' });
    tc.dispatchEvent({ type: 'dragging-changed', value: false });
  });
  check('a gizmo drag moves the field and saves the pose', await waitFor(async () => {
    const p = (await entry())?.primitives?.[0];
    const field = await page.$eval('#li_coll .cl-xyz2', e => Number(e.value));
    return p && Math.abs(p.xyz[2] - 0.003) < 1e-9 && Math.abs(field - 3) < 1e-6;
  }), JSON.stringify((await entry())?.primitives?.[0]?.xyz));
  await setValue('#li_coll .cl-xyz2', 0);
  check('the field puts it back', await waitFor(async () =>
    (await entry())?.primitives?.[0]?.xyz?.[2] === 0));
  await shot('01_primitive_selected');

  // --- the rebuilt URDF carries it -----------------------------------------
  // joints.yaml is saved first and the URDF is rebuilt after it, so the URDF
  // read right after the save can still be the drag's; wait for the rebuild
  // to land, and judge the URDF it leaves
  const cylinder = s => s.match(/<collision name="cylinder_0">[\s\S]*?<\/collision>/)?.[0] ?? '';
  let xml = '';
  await waitFor(async () => {
    xml = await linkXml();
    return /<origin xyz="0.012 0 0" /.test(cylinder(xml));
  });
  const col = cylinder(xml);
  check('URDF: collision is the cylinder, not the CAD mesh',
        /<cylinder radius="0.004" length="0.02"/.test(col)
        && !/<collision>[\s\S]*?<mesh/.test(xml), col.replace(/\s+/g, ' '));
  check('URDF: at the edited pose', /<origin xyz="0.012 0 0" rpy="0 1.570796327 0"/.test(col),
        col.replace(/\s+/g, ' '));

  // --- copy it along a line -------------------------------------------------
  await setValue('#li_coll .cl-acount', 3);
  await setValue('#li_coll .cl-aoff1', 10);
  // a save or rebuild landing now rebuilds the panel; deselecting and
  // reselecting does the same on demand: the typed values must survive it
  await click('#li_coll .cl-pick');
  await click('#li_coll .cl-pick');
  await page.waitForSelector('#li_coll .cl-acount', { timeout: 10000 });
  const kept = await page.evaluate(() => ['.cl-acount', '.cl-aoff1']
    .map(c => document.querySelector('#li_coll ' + c).value));
  check('array fields survive a panel rebuild', kept.join() === '3,10', kept.join());
  await click('#li_coll .cl-amake');
  check('line array adds two copies', await waitFor(async () =>
    (await entry())?.primitives?.length === 3));
  const ys = ((await entry())?.primitives ?? []).map(p => Number(p.xyz[1].toFixed(6)));
  check('copies spread evenly to the end offset', ys.join() === '0,0.005,0.01', ys.join());

  // --- fit spheres to the link and add them --------------------------------
  await setValue('#li_coll .cl-fval', 6);
  await click('#li_coll .cl-fgo');
  check('sphere fit adds spheres', await waitFor(async () =>
    ((await entry())?.primitives ?? []).filter(p => p.type === 'sphere').length >= 1,
  60000));
  check('everything drawn', await waitFor(async () =>
    (await drawn())?.names?.length === (await entry())?.primitives?.length));
  await click('#collprims');
  await shot('02_fit_spheres');

  // --- add to a hull instead of replacing the mesh -------------------------
  // setValue, not page.select: page.select finds the <select> and fires its
  // `change` in two round trips, and when the previous save lands in between
  // the panel is drawn anew -- the change then reaches the detached old
  // <select>, edits a draft that is no longer the panel's, and is never saved.
  // Setting the value and firing `change` in one page-side step cannot miss.
  await setValue('#li_coll .cl-combine', 'add');
  // the source selector is enabled as soon as the panel redraws; wait for the
  // server to hold `combine: add` as well, so the source edit builds on it
  check('combine add saved, source selector enabled', await waitFor(async () =>
    (await entry())?.combine === 'add'
    && await page.$eval('#li_coll .cl-mode', e => !e.disabled)),
  JSON.stringify(await entry()));
  await setValue('#li_coll .cl-mode', 'hull');
  check('combine add + hull source saved', await waitFor(async () => {
    const e = await entry();
    return e?.mode === 'hull' && e?.combine === 'add';
  }));
  check('URDF: the hull mesh plus the primitives', await waitFor(async () =>
    /collision\/fingertip_back_1_hull\.stl/.test(await linkXml())
    && /<collision name="cylinder_0">/.test(await linkXml())));
  const hullDrawn = await waitFor(() => page.evaluate(l => {
    const lo = document.getElementById('viewer').robot?.links?.[l];
    const src = lo?.children.find(c => c.name === `collision-source:${l}`);
    let meshes = 0;
    src?.traverse(o => { if (o.isMesh) { meshes += 1; } });
    return meshes > 0;
  }, LINK));
  check('the hull mesh is drawn as the collision source', hullDrawn);
  await shot('03_hull_plus_primitives');

  // --- delete one -----------------------------------------------------------
  const before = (await entry()).primitives.length;
  await click('#li_coll .cl-del[data-i="0"]');
  check('delete removes it', await waitFor(async () =>
    (await entry())?.primitives?.length === before - 1));

  // --- every edit names the package the page shows (api-fetch.js) ----------
  check('edits carry the page\'s package', sentPackage.length > 0
        && sentPackage.every(h => h === shownPackage), sentPackage.slice(0, 3).join());

  // --- a save made on an older entry drops nothing -------------------------
  // another tab (here: a request this panel does not see) adds a box; this
  // panel's draft still lacks it, so its next save is refused and re-read,
  // and the save made then keeps the box
  const other = { name: 'other_0', type: 'box', xyz: [0, 0, 0], rpy: [0, 0, 0],
                  size: [0.004, 0.004, 0.004] };
  const was = await entry();
  const elsewhere = await page.evaluate(async (l, e) => (await fetch('/api/set_collision', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ link: l, entry: e }) })).status,
  LINK, { ...was, primitives: [...was.primitives, other] });
  check('another tab adds a box', elsewhere === 200, String(elsewhere));
  const n = was.primitives.length;
  await click('#li_coll .cl-add[data-type="sphere"]');
  await sleep(1500);
  const afterStale = (await entry())?.primitives?.map(p => p.name) ?? [];
  check('the stale save is refused and keeps the other tab\'s box',
        afterStale.includes('other_0') && afterStale.length === n + 1,
        afterStale.join());
  check('the panel shows the saved entry again', await waitFor(async () =>
    (await page.$$('#li_coll .cl-del')).length === n + 1));
  await page.waitForSelector('#li_coll .cl-add[data-type="sphere"]', { timeout: 10000 });
  await click('#li_coll .cl-add[data-type="sphere"]');
  check('the change made again keeps the box', await waitFor(async () => {
    const names = (await entry())?.primitives?.map(p => p.name) ?? [];
    return names.includes('other_0') && names.length === n + 2;
  }), JSON.stringify((await entry())?.primitives?.map(p => p.name)));
  await shot('04_stale_save_refused');
} finally {
  const cleared = await page.evaluate(async l => (await fetch('/api/set_collision', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ link: l, entry: null }) })).status, LINK);
  check('collision entry cleared', cleared === 200, String(cleared));
}
await browser.close();
console.log(fails ? `\n${fails} FAILURE(S)` : '\nall checks passed');
process.exit(fails ? 1 : 0);
