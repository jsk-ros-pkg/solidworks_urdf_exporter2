// Verify MULTI-SELECT joint-type changes take the optimistic path: every
// picked joint flips in the live model at once, with no robot reload, and the
// whole batch is persisted in the background.
//  A) sidebar checkboxes + #bulkset  -> applyTypeChanges
//  B) 3D box-select + bulkType()     -> bulkSetType -> applyTypeChanges
//
// Works on any model with two or more joints, whatever their types: A first
// sets the picked joints to fixed and then all of them to revolute, so the
// second step flips every picked joint.  The original types are put back at
// the end, so the served package is left as it was found.
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://localhost:8090';
const URL = BASE + (BASE.includes('?') ? '&' : '?') + 'lang=ja';
const CHROME = process.env.CHROME_PATH
  ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const EXTRA = (process.env.CHROME_ARGS ?? '').split(',').map(s => s.trim()).filter(Boolean);
const MAX_PICKED = 3;
let fail = 0;
const check = (n, ok, d = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${n}${d ? '  -- ' + d : ''}`); if (!ok) fail++; };

const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new', args: ['--disable-gpu', ...EXTRA] });
const page = await browser.newPage();
const errs = []; page.on('pageerror', e => errs.push(e.message.split('\n')[0]));
await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
await page.waitForFunction(
  () => [...document.querySelectorAll('#log div')]
    .some(d => d.textContent.includes('カメラを調整しました')), { timeout: 60000 });

// joint name -> type, as the live model has it
const liveTypes = () => page.evaluate(() => Object.fromEntries(
  Object.values(document.getElementById('viewer').robot.joints)
    .map(j => [j.name, j.jointType])));

// wait for every queued background persist, then read the URDF the server
// now serves: joint name -> type
const persistedTypes = () => page.evaluate(async () => {
  const jt = await import('/joint-type.js');
  const { packageState } = await import('/state.js');
  // a persist queued while we waited extends the chain: settle until it stops
  let chain;
  const eq = await import('/edit-queue.js');
  do { chain = eq.editsSettled(); await chain; } while (chain !== eq.editsSettled());
  const urdf = await fetch(packageState.currentInfo.urdf + '?v=' + Date.now())
    .then(r => r.text());
  const doc = new DOMParser().parseFromString(urdf, 'application/xml');
  return Object.fromEntries([...doc.querySelectorAll('robot > joint')]
    .map(j => [j.getAttribute('name'), j.getAttribute('type')]));
});

// tick the sidebar checkbox of each joint in `names`, set them all to `type`
// through #bulkset, and report the live model right after the (synchronous)
// click handler returns
const checkboxBulk = (names, type) => page.evaluate(async (names, type) => {
  const { rows } = await import('/joint-rows.js');
  const v = document.getElementById('viewer');
  const robotBefore = v.robot;
  rows.forEach(r => { r.pick.checked = names.includes(r.joint.name); });
  document.getElementById('bulktype').value = type;
  document.getElementById('bulkset').click();
  return { types: names.map(n => v.robot.joints[n]?.jointType),
           same: v.robot === robotBefore };
}, names, type);

const original = await liveTypes();
const picked = Object.keys(original).slice(0, MAX_PICKED);
check('the model has at least 2 joints to multi-select', picked.length >= 2,
  JSON.stringify(original));

// ---- A) checkbox multi-select (optimistic path) -----------------------------
const a1 = await checkboxBulk(picked, 'fixed');
check('checkbox bulk->fixed: every picked joint is fixed at once',
  a1.types.every(t => t === 'fixed'), JSON.stringify(a1));
const a2 = await checkboxBulk(picked, 'revolute');
check('checkbox bulk->revolute: every picked joint flips at once',
  a2.types.every(t => t === 'revolute'), JSON.stringify(a2));
check('checkbox bulk: NO full robot reload (same object)',
  a1.same && a2.same, `same=${a1.same},${a2.same}`);
const savedA = await persistedTypes();
check('checkbox bulk: the server saved every picked joint as revolute',
  picked.every(n => savedA[n] === 'revolute'), JSON.stringify(savedA));

// ---- B) 3D box-select everything -> bulkType('fixed') -----------------------
const bsel = await page.evaluate(() => {
  const v = document.getElementById('viewer');
  const robotBefore = v.robot;
  const mv = () => Object.values(v.robot.joints)
    .filter(j => j.jointType !== 'fixed' && !j.mimicJoint).length;
  const movBefore = mv();
  window.sw2robot.boxSelect();
  window.sw2robot.bulkType('fixed');
  return { movBefore, movAfter: mv(), same: v.robot === robotBefore };
});
check('box-select bulk->fixed: flips synchronously to 0 movable',
  bsel.movBefore >= picked.length && bsel.movAfter === 0, JSON.stringify(bsel));
check('box-select bulk->fixed: NO full robot reload (same object)',
  bsel.same === true, `same=${bsel.same}`);
const savedB = await persistedTypes();
check('box-select bulk: the server saved every joint as fixed',
  Object.values(savedB).every(t => t === 'fixed'), JSON.stringify(savedB));

// ---- C) pose mode: change the type of the joint under the pointer ----------
// The drag hover keeps each lit mesh's material in __origMaterial and puts it
// back on unhover.  The type change remakes the joint's axis rod and glyph
// (addAxisMarkers) while the joint is hovered; moving away must not leave any
// mesh below the robot with material undefined, and the view must still draw.
await checkboxBulk(picked, 'revolute');
await persistedTypes();
await page.evaluate(() => document.getElementById('posedrag').click());
// find a pixel whose hover lights one of the picked joints, with the real pointer
const box = await page.evaluate(() => {
  const r = document.getElementById('viewer').getBoundingClientRect();
  return { x: r.left, y: r.top, w: r.width, h: r.height };
});
let hoverAt = null, hoveredName = null;
for (let gy = 1; gy < 16 && !hoverAt; gy++) {
  for (let gx = 1; gx < 16 && !hoverAt; gx++) {
    const x = box.x + box.w * gx / 16, y = box.y + box.h * gy / 16;
    await page.mouse.move(x, y);
    const name = await page.evaluate(() =>
      document.getElementById('viewer').dragControls.hovered?.name ?? null);
    if (name && picked.includes(name)) { hoverAt = { x, y }; hoveredName = name; }
  }
}
check('pose mode: the pointer hovers a picked joint', !!hoverAt, String(hoveredName));
const awayAt = { x: box.x + 2, y: box.y + 2 };
const brokenMaterials = () => page.evaluate(() => {
  const bad = [];
  document.getElementById('viewer').robot.traverse(c => {
    if (c.isMesh && !c.material) { bad.push(c.name || c.type); }
  });
  return bad;
});
const frameDrawn = () => page.evaluate(() => new Promise(res => {
  const v = document.getElementById('viewer');
  const before = v.renderer.info.render.frame;
  v.redraw();
  setTimeout(() => res(v.renderer.info.render.frame > before), 500);
}));
if (hoverAt) {
  const errsBefore = errs.length;
  await page.mouse.move(hoverAt.x + 1, hoverAt.y);       // still on the joint
  await checkboxBulk([hoveredName], 'prismatic');         // remakes its markers
  await persistedTypes();
  await page.mouse.move(awayAt.x, awayAt.y);
  const badAway = await brokenMaterials();
  await page.mouse.move(hoverAt.x, hoverAt.y);
  await page.mouse.move(awayAt.x, awayAt.y);
  const badBack = await brokenMaterials();
  check('pose hover across a type change: every mesh keeps a material',
    badAway.length === 0 && badBack.length === 0,
    JSON.stringify({ badAway, badBack }));
  check('pose hover across a type change: the view is still drawn', await frameDrawn());
  check('pose hover across a type change: no page errors',
    errs.length === errsBefore, errs.slice(errsBefore).join(' | '));
}
await page.evaluate(() => document.getElementById('posedrag').click());

// ---- restore the types the package was served with ------------------------
// C left the hovered joint prismatic, so every type is put back
for (const type of new Set(Object.values(original))) {
  await checkboxBulk(Object.keys(original).filter(n => original[n] === type), type);
}
const restored = await persistedTypes();
check('the original joint types are restored',
  Object.keys(original).every(n => restored[n] === original[n]),
  `${JSON.stringify(original)} -> ${JSON.stringify(restored)}`);

check('no page errors during bulk type changes', errs.length === 0, errs.join(' | '));
await browser.close();
console.log(`\n${fail === 0 ? 'ALL PASSED' : fail + ' FAILED'}`);
process.exit(fail === 0 ? 0 : 1);
