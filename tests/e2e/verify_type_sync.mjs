// Browser E2E: after a joint-type change, the page shows the URDF that was
// built -- for EVERY joint, not only the one that was edited.
//
// A type change is applied to the edited joint at once and saved in the
// background; the rebuild can change more than that joint (the copy of a
// mirrored limb follows its source, links are hung elsewhere below a joint
// that turned fixed, a mimic follower changes with its master).  After each
// change this script compares every joint of the page (type, parent, child,
// rest frame, axis, limit, mimic) with the served URDF.  A plain type change
// must still come without a reload of the robot.
//
// Prereqs: a built CAD package served by the editor, `npm i` here once.
// Run:
//   node verify_type_sync.mjs <url> [--mirror LINK] [--joint JOINT]... [--mimic]
//     --mirror LINK  generate the mirrored limb of LINK first, then change
//                    the type of every joint below LINK
//     --joint JOINT  change the type of JOINT (or of the joint above the
//                    link JOINT) as well
//     --mimic        couple two movable joints by a mimic first, then change
//                    the type of the master and the follower
// The first plain revolute joint must change without a reload.  Every
// type is put back at the end, the mimic and the mirrored limb are removed.
import puppeteer from 'puppeteer-core';

const argv = process.argv.slice(2);
const BASE = argv.find(a => !a.startsWith('--') && /^https?:/.test(a))
  ?? 'http://127.0.0.1:8090';
const opt = name => argv.flatMap((a, i) => (a === name ? [argv[i + 1]] : []));
const MIRROR = opt('--mirror')[0] ?? null;
const JOINTS = opt('--joint');
const MIMIC = argv.includes('--mimic');
const URL = BASE + (BASE.includes('?') ? '&' : '?') + 'lang=en';
const CHROME = process.env.CHROME_PATH
  ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const EXTRA_ARGS = (process.env.CHROME_ARGS ?? '')
  .split(',').map(s => s.trim()).filter(Boolean);
let fails = 0;
const check = (n, ok, d = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${n}${d ? '  -- ' + d : ''}`);
  if (!ok) { fails += 1; }
};

const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new', args: ['--no-sandbox', ...EXTRA_ARGS] });
const page = await browser.newPage();
await page.setViewport({ width: 1500, height: 900 });
page.on('pageerror', e => { console.log('PAGEERROR', e.stack ?? e.message); fails += 1; });
await page.goto(URL, { waitUntil: 'networkidle2', timeout: 60000 });
await page.waitForFunction(() => window.viewer?.robot?.visible
  && Object.keys(window.viewer.robot.joints).length > 0, { timeout: 60000 });
await page.evaluate(async () => {
  window.__jt = await import('/joint-type.js');
  window.__st = await import('/state.js');
  window.__li = await import('/link-info.js');
});

// every joint of the page against the served URDF; [] when they agree
const mismatches = () => page.evaluate(async () => {
  const v = window.viewer, robot = v.robot;
  const info = window.__st.packageState.currentInfo;
  const txt = await (await fetch(info.urdf + '?v=' + Date.now())).text();
  const doc = new DOMParser().parseFromString(txt, 'application/xml');
  const kid = (el, tag) => [...el.children].find(e => e.tagName === tag);
  const nums = (s, n = 3) => {
    const a = String(s ?? '').trim().split(/\s+/).filter(Boolean).map(Number);
    return [...Array(n).keys()].map(i => a[i] ?? 0);
  };
  const T = window.THREE ?? (await import('/three-setup.js')).THREE;
  const out = [];
  const built = [...doc.documentElement.children].filter(e => e.tagName === 'joint');
  const live = robot.joints;
  if (built.length !== Object.keys(live).length) {
    out.push(`joint count page ${Object.keys(live).length} urdf ${built.length}`);
  }
  for (const el of built) {
    const n = el.getAttribute('name'), j = live[n];
    if (!j) { out.push(`${n}: not on the page`); continue; }
    const type = el.getAttribute('type');
    if (j.jointType !== type) { out.push(`${n}: type page ${j.jointType} urdf ${type}`); }
    // parent / child as the page's scene graph holds them
    const parentLink = j.parent?.isURDFLink ? j.parent.name : null;
    const childLink = j.children.find(c => c.isURDFLink)?.name ?? null;
    if (parentLink !== kid(el, 'parent')?.getAttribute('link')) {
      out.push(`${n}: parent page ${parentLink} urdf ${kid(el, 'parent')?.getAttribute('link')}`);
    }
    if (childLink !== kid(el, 'child')?.getAttribute('link')) {
      out.push(`${n}: child page ${childLink} urdf ${kid(el, 'child')?.getAttribute('link')}`);
    }
    // rest frame of the joint in its parent link
    const o = kid(el, 'origin');
    const [r, p, y] = nums(o?.getAttribute('rpy'));
    const want = new T.Matrix4().compose(new T.Vector3(...nums(o?.getAttribute('xyz'))),
      new T.Quaternion().setFromEuler(new T.Euler(r, p, y, 'ZYX')), new T.Vector3(1, 1, 1));
    const have = new T.Matrix4().compose(j.origPosition ?? j.position,
      j.origQuaternion ?? j.quaternion, new T.Vector3(1, 1, 1));
    if (have.elements.some((e, i) => Math.abs(e - want.elements[i]) > 1e-5)) {
      out.push(`${n}: origin differs`);
    }
    if (type !== 'fixed') {
      const ax = nums(kid(el, 'axis')?.getAttribute('xyz') ?? '1 0 0');
      const len = Math.hypot(...ax) || 1;
      if (!j.axis || j.axis.toArray().some((a, i) => Math.abs(a - ax[i] / len) > 1e-5)) {
        out.push(`${n}: axis page ${j.axis?.toArray()} urdf ${ax}`);
      }
    }
    if (type === 'revolute' || type === 'prismatic') {
      const lim = kid(el, 'limit');
      const lo = Number(lim?.getAttribute('lower') ?? 0), hi = Number(lim?.getAttribute('upper') ?? 0);
      if (Math.abs(Number(j.limit?.lower) - lo) > 1e-9 || Math.abs(Number(j.limit?.upper) - hi) > 1e-9) {
        out.push(`${n}: limit page ${j.limit?.lower}..${j.limit?.upper} urdf ${lo}..${hi}`);
      }
    }
    const mim = kid(el, 'mimic');
    if ((mim?.getAttribute('joint') ?? null) !== (j.mimicJoint ?? null)) {
      out.push(`${n}: mimic page ${j.mimicJoint} urdf ${mim?.getAttribute('joint')}`);
    } else if (mim && (Math.abs(j.multiplier - Number(mim.getAttribute('multiplier') ?? 1)) > 1e-9
        || Math.abs(j.offset - Number(mim.getAttribute('offset') ?? 0)) > 1e-9)) {
      out.push(`${n}: mimic factors differ`);
    }
    // the sidebar row reads the same type
    const row = window.__jr?.rows?.get?.(n);
    if (row && row.joint !== j) { out.push(`${n}: sidebar row holds another joint`); }
  }
  return out;
});

// the page settled after an edit: the save chain ran out, no reload pending
const settle = () => page.evaluate(async () => {
  window.__jr ??= await import('/joint-rows.js');
  const ld = await import('/state.js');
  for (let i = 0; i < 600; i += 1) {
    await (await import('/edit-queue.js')).editsSettled();
    const r = window.viewer.robot;
    const busy = !r || !r.visible || ld.loadState?.loadCover || ld.loadState?.pendingRestore;
    if (!busy) {
      await new Promise(res => setTimeout(res, 300));
      if (window.viewer.robot === r && r.visible && !ld.loadState?.loadCover) { return; }
    }
    await new Promise(res => setTimeout(res, 100));
  }
});

// set joint `name` to `type` through the page's own type change
const setType = (name, type) => page.evaluate((name, type) => {
  const v = window.viewer, j = v.robot.joints[name];
  const kidLink = (tag) => [...j.urdfNode.children].find(e => e.tagName === tag)
    ?.getAttribute('link');
  window.__before = v.robot;
  window.__jt.applyTypeChanges([{ name, parent: kidLink('parent'),
                                  child: kidLink('child'), type }]);
}, name, type);
const sameRobot = () => page.evaluate(() => window.viewer.robot === window.__before);
const typeOf = name => page.evaluate(n => window.viewer.robot.joints[n]?.jointType, name);

async function cycle(given, label) {
  // a joint, or the child link of one
  const name = await page.evaluate(g => (window.viewer.robot.joints[g] ? g
    : Object.values(window.viewer.robot.joints)
      .find(j => j.children.some(c => c.isURDFLink && c.name === g))?.name), given);
  const orig = await typeOf(name);
  if (!orig) { check(`${label}: joint ${name} exists`, false); return; }
  for (const type of ['fixed', 'continuous', 'prismatic', 'revolute', orig]) {
    if (type === await typeOf(name)) { continue; }
    await setType(name, type);
    await settle();
    const bad = await mismatches();
    check(`${label}: ${name} -> ${type}: every joint of the page is the served URDF's`,
      bad.length === 0, bad.slice(0, 6).join('; '));
  }
}

await settle();
check('at load, the page is the served URDF', (await mismatches()).length === 0,
  (await mismatches()).slice(0, 6).join('; '));

// an ordinary type change keeps the robot object: the page reloads only when
// the built robot hangs its links otherwise, or holds other joints
const topology = () => page.evaluate(async () => {
  const info = window.__st.packageState.currentInfo;
  const txt = await (await fetch(info.urdf + '?v=' + Date.now())).text();
  const doc = new DOMParser().parseFromString(txt, 'application/xml');
  return [...doc.documentElement.children].filter(e => e.tagName === 'joint')
    .map(e => [...e.children].filter(c => c.tagName === 'parent' || c.tagName === 'child')
      .map(c => c.getAttribute('link')).join('>') + ':' + e.getAttribute('name')).sort().join(',');
});
const plainCands = await page.evaluate(() => Object.values(window.viewer.robot.joints)
  .filter(j => j.jointType === 'revolute' && !j.mimicJoint && !(j.mimicJoints ?? []).length)
  .map(j => j.name));
let kept = 0;
for (const name of plainCands.slice(0, 4)) {
  for (const type of ['fixed', 'revolute']) {
    const topo = await topology();
    await setType(name, type);
    await settle();
    const same = await sameRobot();
    const moved = topo !== await topology();
    check(`plain change ${name} -> ${type}: reloads only when the tree changed`,
      same === !moved, `reloaded=${!same} treeChanged=${moved}`);
    if (same) { kept += 1; }
  }
}
console.log(`      ${kept} plain change(s) came without a reload`);

// three type changes 5 ms apart, without waiting for the saves.  Types are
// saved one after another; a save that ends while a later change still waits
// must not put that change back on the page.  `refuse`: the server answers
// the middle save with an error.  `massOnly`: the middle change is a
// mass-only toggle, saved on the reload path.  Returns the joint names, the
// types meant and the types shown until the page settled: right after each
// change, then every 5 ms (a timer, not the page's frames: a machine that
// draws rarely would record almost nothing), and once more at the end.
const rapid = (names, types, { refuse = false, massOnly = false } = {}) =>
  page.evaluate(async (names, types, refuse, massOnly) => {
    const v = window.viewer, jt = window.__jt;
    const realFetch = window.fetch;
    let posts = 0;
    if (refuse) {
      window.fetch = (url, opts) => {
        if (String(url).includes('/api/set_types') && ++posts === 2) {
          return Promise.resolve(new Response(JSON.stringify({ error: 'refused' }),
            { status: 500, headers: { 'Content-Type': 'application/json' } }));
        }
        return realFetch(url, opts);
      };
    }
    const seen = [];
    const look = () => seen.push(names.map(n => v.robot?.joints[n]?.jointType ?? null));
    look();
    const timer = setInterval(look, 5);
    for (const [i, name] of names.entries()) {
      const j = v.robot.joints[name];
      const link = tag => [...j.urdfNode.children].find(e => e.tagName === tag)
        ?.getAttribute('link');
      const type = massOnly && i === 1 ? 'mass_only' : types[i];
      jt.applyTypeChanges([{ name, parent: link('parent'), child: link('child'), type }]);
      look();
      await new Promise(r => setTimeout(r, 5));
    }
    let chain;
    const eq = await import('/edit-queue.js');
    do { chain = eq.editsSettled(); await chain; } while (chain !== eq.editsSettled());
    window.fetch = realFetch;
    window.__stopLook = () => { clearInterval(timer); look(); return seen; };
  }, names, types, refuse, massOnly);
const stopLook = () => page.evaluate(() => window.__stopLook());

// joints that went back to their old type after showing the new one
function wentBack(seen, from, to, skip = new Set()) {
  const out = [];
  for (let i = 0; i < from.length; i += 1) {
    if (skip.has(i)) { continue; }
    const shown = seen.map(s => s[i]);
    const at = shown.indexOf(to[i]);
    if (at >= 0 && shown.slice(at).includes(from[i])) { out.push(i); }
  }
  return out;
}

async function rapidCase(label, opts = {}) {
  const names = plainCands.slice(0, 3);
  if (names.length < 3) { check(`${label}: three plain revolute joints`, false); return; }
  const from = await page.evaluate(ns => ns.map(n => window.viewer.robot.joints[n].jointType), names);
  const to = from.map(t => (t === 'fixed' ? 'revolute' : 'fixed'));
  await rapid(names, to, opts);
  await settle();
  const seen = await stopLook();
  const end = seen[seen.length - 1];
  // a refused or mass-only middle change is not a type the page keeps
  const skip = new Set(opts.refuse || opts.massOnly ? [1] : []);
  const back = wentBack(seen, from, to, skip);
  check(`${label}: no changed joint went back to its old type`, back.length === 0,
    back.map(i => `${names[i]} ${seen.map(s => s[i]).filter((t, k, a) => t !== a[k - 1]).join('>')}`).join('; '));
  const want = to.map((t, i) => (skip.has(i) ? end[i] : t));
  check(`${label}: the page ends with the types sent`, end.every((t, i) => t === want[i]),
    `${end} vs ${want}`);
  if (opts.refuse) {
    check(`${label}: the refused joint shows its old type`, end[1] === from[1], `${end[1]}`);
  }
  const bad = await mismatches();
  check(`${label}: every joint of the page is the served URDF's`, bad.length === 0,
    bad.slice(0, 6).join('; '));
  // put the types back, one at a time
  for (const [i, n] of names.entries()) {
    const cur = await typeOf(n);
    if (cur !== from[i] || (opts.massOnly && i === 1)) {
      await setType(n, from[i]);
      await settle();
    }
  }
}
await rapidCase('three changes without waiting');
await rapidCase('three changes, the middle one refused', { refuse: true });
await rapidCase('three changes, the middle one mass-only', { massOnly: true });

for (const j of JOINTS) { await cycle(j, 'joint'); }

if (MIRROR) {
  const before = await page.evaluate(() => Object.keys(window.viewer.robot.joints).length);
  await page.evaluate(l => window.__li.selectLink(l), MIRROR);
  await page.waitForSelector('#li_mirgo', { timeout: 10000 });
  await page.evaluate(() => {
    window.__before = window.viewer.robot;
    document.querySelector('#li_mirgo').click();
  });
  await page.waitForFunction(() => window.viewer.robot !== window.__before, { timeout: 120000 });
  await settle();
  const after = await page.evaluate(() => Object.keys(window.viewer.robot.joints).length);
  check('the mirrored limb was generated', after > before, `${before} -> ${after}`);
  // every joint below the mirrored link
  const below = await page.evaluate(l => {
    const out = [];
    window.viewer.robot.links[l].traverse(c => { if (c.isURDFJoint) { out.push(c.name); } });
    return out;
  }, MIRROR);
  for (const j of below) { await cycle(j, 'mirrored limb'); }
  // drop the limb again, as the panel's undo does
  await page.evaluate(async l => {
    window.__before = window.viewer.robot;
    const r = await fetch('/api/set_mirror_limb', { method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ link: l, on: false }) });
    if (!r.ok) { throw new Error('set_mirror_limb ' + r.status); }
    (await import('/load.js')).loadRobot(window.__st.packageState.currentInfo,
                                        { keepPose: true });
  }, MIRROR);
  await page.waitForFunction(() => window.viewer.robot !== window.__before, { timeout: 120000 });
  await settle();
}

if (MIMIC) {
  // two movable joints that are not each other's ancestor, the second follows
  const pair = await page.evaluate(() => {
    const js = Object.values(window.viewer.robot.joints)
      .filter(j => j.jointType === 'revolute' && !j.mimicJoint);
    const child = j => j.children.find(c => c.isURDFLink)?.name;
    for (const a of js) {
      for (const b of js) {
        let up = false;
        for (let p = b.parent; p; p = p.parent) { if (p === a) { up = true; } }
        for (let p = a.parent; p; p = p.parent) { if (p === b) { up = true; } }
        if (a !== b && !up) { return [a.name, b.name, child(a), child(b)]; }
      }
    }
    return null;
  });
  check('two independent movable joints for a mimic', !!pair);
  if (pair) {
    const [master, follower, , fChild] = pair;
    await page.evaluate(async (fChild, master) => {
      window.__before = window.viewer.robot;
      const r = await fetch('/api/set_mimic', { method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ changes: [{ child: fChild, master,
                                           multiplier: 1, offset: 0 }] }) });
      if (!r.ok) { throw new Error('set_mimic ' + r.status); }
      (await import('/load.js')).loadRobot(window.__st.packageState.currentInfo,
                                          { keepPose: true });
    }, fChild, master);
    await page.waitForFunction(() => window.viewer.robot !== window.__before, { timeout: 120000 });
    await settle();
    check('the follower carries the mimic',
      await page.evaluate(f => !!window.viewer.robot.joints[f]?.mimicJoint, follower));
    await cycle(master, 'mimic master');
    await cycle(follower, 'mimic follower');
    await page.evaluate(async fChild => {
      window.__before = window.viewer.robot;
      await fetch('/api/set_mimic', { method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ changes: [{ child: fChild, clear: true }] }) });
      (await import('/load.js')).loadRobot(window.__st.packageState.currentInfo,
                                          { keepPose: true });
    }, fChild);
    await page.waitForFunction(() => window.viewer.robot !== window.__before, { timeout: 120000 });
    await settle();
  }
}

if (process.env.E2E_SHOT) { await page.screenshot({ path: process.env.E2E_SHOT }); }
await browser.close();
console.log(fails ? `\n${fails} FAILED` : '\nALL PASS');
process.exit(fails ? 1 : 0);
