// A joint locked in an earlier session and unlocked now: the panel, the
// sliders and the 3D limits show the range and physics the rebuilt URDF
// holds, never values the page made up, and an edit of one field leaves the
// others as the file has them.
//  1. give a revolute joint a range and physics, lock it (fixed), reload
//  2. unlock it: until the rebuild answers the panel offers no range or
//     physics; then it shows the file's
//  3. apply damping alone -> effort and velocity stay
//  4. set the upper end alone -> the lower end stays
// The joint's type, range and physics are put back at the end.
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://localhost:8090';
const URL = BASE + (BASE.includes('?') ? '&' : '?') + 'lang=ja';
const CHROME = process.env.CHROME_PATH
  ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const EXTRA = (process.env.CHROME_ARGS ?? '').split(',').map(s => s.trim()).filter(Boolean);
const SHOT = process.env.E2E_SHOT;          // optional screenshot path
let fail = 0;
const check = (n, ok, d = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${n}${d ? '  -- ' + d : ''}`); if (!ok) fail++; };
const near = (a, b) => Math.abs(Number(a) - Number(b)) < 1e-4;

const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new', args: ['--disable-gpu', ...EXTRA] });
const page = await browser.newPage();
await page.setViewport({ width: 1400, height: 900 });
const errs = []; page.on('pageerror', e => errs.push(e.message.split('\n')[0]));

const open = async () => {
  await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForFunction(
    () => [...document.querySelectorAll('#log div')]
      .some(d => d.textContent.includes('カメラを調整しました')), { timeout: 60000 });
};

// the served URDF's <joint name=...>: type, range, effort/velocity, damping
const served = name => page.evaluate(async name => {
  const jt = await import('/joint-type.js');
  const { packageState } = await import('/state.js');
  let chain;
  const eq = await import('/edit-queue.js');
  do { chain = eq.editsSettled(); await chain; } while (chain !== eq.editsSettled());
  const urdf = await fetch(packageState.currentInfo.urdf + '?v=' + Date.now())
    .then(r => r.text());
  const doc = new DOMParser().parseFromString(urdf, 'application/xml');
  const j = [...doc.querySelectorAll('robot > joint')]
    .find(e => e.getAttribute('name') === name);
  const at = (tag, a) => j?.querySelector(tag)?.getAttribute(a) ?? null;
  return { type: j?.getAttribute('type'), lower: at('limit', 'lower'),
           upper: at('limit', 'upper'), effort: at('limit', 'effort'),
           velocity: at('limit', 'velocity'), damping: at('dynamics', 'damping'),
           friction: at('dynamics', 'friction') };
}, name);

const post = (path, body) => page.evaluate(async (path, body) => {
  const r = await fetch(path, { method: 'POST',
    headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  return r.json();
}, path, body);

// select `child` and press `t`; returns the panel right after the keypress
const toggle = child => page.evaluate(async child => {
  const { selectLink } = await import('/link-info.js');
  const { toggleJointFixed } = await import('/joint-type.js');
  selectLink(child);
  toggleJointFixed();
  const lo = document.querySelector('.jpanel .jp-lo');
  const eff = document.querySelector('.jpanel .jp-phys[data-key="effort"]');
  return { lo: lo?.value ?? null, loDisabled: lo?.disabled ?? null,
           effort: eff?.value ?? null, effDisabled: eff?.disabled ?? null };
}, child);

// the open panel and the live joint, once the background persist is done
const panel = name => page.evaluate(async name => {
  const jt = await import('/joint-type.js');
  let chain;
  const eq = await import('/edit-queue.js');
  do { chain = eq.editsSettled(); await chain; } while (chain !== eq.editsSettled());
  const v = id => document.querySelector(`.jpanel ${id}`)?.value ?? null;
  const j = document.getElementById('viewer').robot.joints[name];
  return { lo: v('.jp-lo'), hi: v('.jp-hi'), effort: v('.jp-phys[data-key="effort"]'),
           velocity: v('.jp-phys[data-key="velocity"]'),
           damping: v('.jp-phys[data-key="damping"]'),
           limit: [j.limit.lower, j.limit.upper], type: j.jointType };
}, name);

// type `value` into panel field `sel`, press its group's button, wait for the
// reload that follows and the panel reopened on `child`
const edit = (child, sel, value, button) => page.evaluate(
  async (child, sel, value, button) => {
    const v = document.getElementById('viewer');
    const before = v.robot;
    const inp = document.querySelector(`.jpanel ${sel}`);
    inp.value = String(value);
    document.querySelector(`.jpanel ${button}`).click();
    const t0 = Date.now();
    while (Date.now() - t0 < 60000) {
      await new Promise(r => setTimeout(r, 100));
      const { selectionState } = await import('/state.js');
      if (v.robot !== before && selectionState.selectedLink === child
          && document.querySelector('.jpanel .jp-lo')) { return true; }
    }
    return false;
  }, child, sel, value, button);

await open();
const pick = await page.evaluate(() => {
  const j = Object.values(document.getElementById('viewer').robot.joints)
    .find(x => x.jointType === 'revolute' && !x.mimicJoint);
  return j && { name: j.name, child: j.children.find(c => c.isURDFLink)?.name };
});
check('the model has a revolute joint', !!pick, JSON.stringify(pick));
if (!pick) { await browser.close(); process.exit(1); }
const orig = await served(pick.name);

// ---- 1) a range and physics, then locked --------------------------------
const r1 = await post('/api/set_limits', { limits: [
  { child: pick.child, lower: -1.0, upper: 1.2, continuous: false }] });
const r2 = await post('/api/set_physics', { physics: [
  { child: pick.child, effort: 1.3, velocity: 2, damping: 0.02 }] });
check('setup: range and physics saved',
  r1.applied?.length === 1 && r2.applied?.length === 1, JSON.stringify([r1, r2]));
await open();
await toggle(pick.child);
const locked = await served(pick.name);
check('the joint is saved fixed', locked.type === 'fixed', JSON.stringify(locked));

// ---- 2) a new session: unlock -------------------------------------------
await open();
const now = await toggle(pick.child);
check('while the rebuild runs the panel offers no range or physics',
  now.loDisabled === true && now.lo === '' && now.effDisabled === true
  && now.effort === '', JSON.stringify(now));
const p = await panel(pick.name);
const file = await served(pick.name);
check('the rebuilt file has the range and physics back',
  file.type === 'revolute' && near(file.lower, -1) && near(file.upper, 1.2)
  && near(file.effort, 1.3) && near(file.velocity, 2) && near(file.damping, 0.02),
  JSON.stringify(file));
check('the panel shows the file\'s range',
  p.lo === (-1 * 180 / Math.PI).toFixed(0) && p.hi === (1.2 * 180 / Math.PI).toFixed(0),
  JSON.stringify(p));
check('the panel shows the file\'s physics',
  near(p.effort, 1.3) && near(p.velocity, 2) && near(p.damping, 0.02), JSON.stringify(p));
check('the live joint (sliders, 3D limits) has the file\'s range',
  near(p.limit[0], -1) && near(p.limit[1], 1.2), JSON.stringify(p.limit));
if (SHOT) { await page.screenshot({ path: SHOT }); }

// ---- 3) damping alone ---------------------------------------------------
check('apply physics reloads the robot',
  await edit(pick.child, '.jp-phys[data-key="damping"]', 0.1, '.jp-phys-apply'));
const f3 = await served(pick.name);
check('damping applied, effort and velocity kept',
  near(f3.damping, 0.1) && near(f3.effort, 1.3) && near(f3.velocity, 2),
  JSON.stringify(f3));

// ---- 4) the upper end alone ---------------------------------------------
check('set limits reloads the robot',
  await edit(pick.child, '.jp-hi', 45, '.jp-lim-apply'));
const f4 = await served(pick.name);
check('upper end set, lower end kept',
  near(f4.upper, Math.PI / 4) && near(f4.lower, -1), JSON.stringify(f4));

// ---- restore ------------------------------------------------------------
const num = v => (v == null ? null : Number(v));
if (orig.lower != null && orig.upper != null) {
  await post('/api/set_limits', { limits: [{ child: pick.child,
    lower: num(orig.lower), upper: num(orig.upper), continuous: false }] });
}
await post('/api/set_physics', { physics: [{ child: pick.child,
  effort: num(orig.effort), velocity: num(orig.velocity),
  damping: num(orig.damping), friction: num(orig.friction) }] });
const back = await served(pick.name);
check('the joint is put back as it was served',
  back.type === orig.type && back.damping === orig.damping
  && near(back.lower ?? 0, orig.lower ?? 0) && near(back.upper ?? 0, orig.upper ?? 0),
  `${JSON.stringify(orig)} -> ${JSON.stringify(back)}`);

check('no page errors', errs.length === 0, errs.join(' | '));
await browser.close();
console.log(`\n${fail === 0 ? 'ALL PASSED' : fail + ' FAILED'}`);
process.exit(fail === 0 ? 0 : 1);
