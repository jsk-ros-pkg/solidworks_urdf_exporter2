// The boxes the editor opens at the viewer's top left (end-coords panel, mimic
// bar, selection bar, link information) must not cover a control the user can
// still use.  With the end-coords panel open, and with the mimic bar open, every
// visible button of #selbar, #linkinfo and the view buttons (#views) must be
// what document.elementFromPoint gives at its centre (and the orientation
// gizmo at its centre and left edge), in a wide and in a narrow
// window.
//
// From the repository root, with the editor's UI dependencies installed:
//   python -m sw2robot.editor.webserver examples/fingertip --port 8090 --no-browser
// then, from tests/e2e after npm install (CHROME_PATH / CHROME_ARGS as for the
// other scripts):
//   node verify_overlay_column.mjs http://localhost:8090 [screenshot-prefix]
import puppeteer from 'puppeteer-core';

const base = process.argv[2] ?? 'http://localhost:8090';
const shotPrefix = process.argv[3];
const chrome = process.env.CHROME_PATH;
if (!chrome) {
  throw new Error('Set CHROME_PATH to the Chrome or Chromium executable before running this test.');
}
const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: true,
  args: ['--disable-gpu', ...(process.env.CHROME_ARGS ?? '').split(',').map(s => s.trim()).filter(Boolean)],
});
let failures = 0;
const check = (label, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? '  -- ' + detail : ''}`);
  if (!ok) { failures += 1; }
};

// every visible, enabled control of the selection bar, the link information
// and the view buttons whose centre is inside the viewer: the ones covered at
// their centre by something that is not themselves
const coveredControls = page => page.evaluate(() => {
  const wrap = document.getElementById('viewwrap').getBoundingClientRect();
  const sel = '#selbar button, #linkinfo button, #linkinfo input, #linkinfo select,'
    + ' #views button, #navgizmo';
  const name = e => e.tagName.toLowerCase() + (e.id ? '#' + e.id : '')
    + (e.className && typeof e.className === 'string'
      ? '.' + e.className.trim().split(/\s+/).join('.') : '');
  const out = [];
  let seen = 0;
  for (const el of document.querySelectorAll(sel)) {
    if (el.disabled || el.type === 'hidden') { continue; }
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height || getComputedStyle(el).visibility === 'hidden') { continue; }
    const x = r.left + r.width / 2, y = r.top + r.height / 2;
    if (x < wrap.left || x > wrap.right || y < wrap.top || y > wrap.bottom) { continue; }
    // a control scrolled out of its own scroll box is reached by scrolling it
    let clipped = false;
    for (let p = el.parentElement; p; p = p.parentElement) {
      const cs = getComputedStyle(p);
      if (/(auto|scroll|hidden)/.test(cs.overflowY + cs.overflowX)) {
        const pr = p.getBoundingClientRect();
        if (x < pr.left || x > pr.right || y < pr.top || y > pr.bottom) { clipped = true; break; }
      }
    }
    if (clipped) { continue; }
    seen += 1;
    const hit = document.elementFromPoint(x, y);
    // the gizmo is round: check its edge nearest the column too
    const hitL = el.id === 'navgizmo'
      ? document.elementFromPoint(r.left + 3, y) : el;
    if ((hit !== el && !el.contains(hit)) || (hitL !== el && !el.contains(hitL))) {
      out.push(`${name(el)} covered by ${hit ? name(hit) : 'nothing'}`);
    }
  }
  return { seen, covered: out };
});

const visible = (page, id) => page.evaluate(id => {
  const e = document.getElementById(id);
  return !!e && getComputedStyle(e).display !== 'none' && e.getBoundingClientRect().height > 0;
}, id);

try {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.setViewport({ width: 1440, height: 900 });
  await page.goto(base + '/?lang=en', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(async () => {
    const { rows } = await import('./joint-rows.js');
    return [...rows.values()].some(r => r.joint.jointType !== 'fixed');
  }, { timeout: 60000 });

  // a moving link: it is both a mimic master and a link with a face to click
  const link = await page.evaluate(async () => {
    const { rows } = await import('./joint-rows.js');
    const { selectLink } = await import('./link-info.js');
    const rec = [...rows.values()].find(r => r.joint.jointType !== 'fixed');
    selectLink(rec.child);
    return rec.child;
  });
  await page.waitForSelector('#selroot', { visible: true });

  // a screen point (CSS px) where a ray hits a mesh of the selected link
  const facePoint = () => page.evaluate(async link => {
    const { viewer } = await import('./dom.js');
    const { THREE } = await import('./three-setup.js');
    const lo = viewer.robot.links[link];
    const canvas = viewer.renderer?.domElement || viewer.querySelector('canvas');
    const r = canvas.getBoundingClientRect();
    const meshes = [];
    lo.traverse(o => { if (o.isMesh && !o.userData.sw2robotMarker) { meshes.push(o); } });
    const ray = new THREE.Raycaster();
    // prefer the right half: the top-left column is not where we click
    for (let fy = 0.5; fy < 0.95; fy += 0.02) {
      for (let fx = 0.95; fx > 0.05; fx -= 0.02) {
        for (const sy of [1, -1]) {
          const ny = 0.5 + sy * (fy - 0.5);
          ray.setFromCamera(new THREE.Vector2(fx * 2 - 1, -(ny * 2 - 1)), viewer.camera);
          const hit = ray.intersectObjects(meshes, false)[0];
          const x = r.left + fx * r.width, y = r.top + ny * r.height;
          const top = document.elementFromPoint(x, y);
          if (hit && (top === canvas || canvas.contains(top))) { return { x, y }; }
        }
      }
    }
    return null;
  }, link);

  for (const vp of [{ width: 1440, height: 900, tag: 'wide' },
    { width: 900, height: 560, tag: 'narrow' }]) {
    await page.setViewport({ width: vp.width, height: vp.height });
    await new Promise(r => setTimeout(r, 300));
    await page.evaluate(async () => (await import('./dom.js')).viewer.redraw?.());

    // ---- end-coords panel: "⊕ port", then click a face of the link -------
    await page.click('#portmode');
    const pt = await facePoint();
    check(`${vp.tag}: found a face of ${link} to click`, !!pt);
    if (pt) {
      await page.mouse.click(pt.x, pt.y);
      await page.waitForSelector('#ecpanel', { visible: true, timeout: 5000 });
      check(`${vp.tag}: end-coords panel open`, await visible(page, 'ecpanel'));
      check(`${vp.tag}: selection bar shown with the panel`, await visible(page, 'selbar'));
      const res = await coveredControls(page);
      check(`${vp.tag}: with the end-coords panel open no control is covered`,
        res.seen > 5 && res.covered.length === 0,
        `${res.seen} checked; ${res.covered.join('; ')}`);
      if (shotPrefix) { await page.screenshot({ path: `${shotPrefix}-${vp.tag}-ecpanel.png` }); }
      await page.click('#ecpanel .ec-cancel');
    }
    await page.evaluate(() => {
      const b = document.getElementById('portmode');
      if (b.classList.contains('active')) { b.click(); }
    });

    // ---- mimic bar: start mimic linking from the selected moving link -----
    await page.evaluate(async link => {
      const { selectLink } = await import('./link-info.js');
      const { enterMimicMode } = await import('./mimic.js');
      selectLink(link);
      enterMimicMode();
    }, link);
    check(`${vp.tag}: mimic bar open`, await visible(page, 'mimicbar'));
    const res = await coveredControls(page);
    check(`${vp.tag}: with the mimic bar open no control is covered`,
      res.seen > 5 && res.covered.length === 0,
      `${res.seen} checked; ${res.covered.join('; ')}`);
    const barFree = await page.evaluate(() => {
      const b = document.getElementById('mimicbar');
      return [...b.querySelectorAll('button')].every(el => {
        const r = el.getBoundingClientRect();
        const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
        return hit === el || el.contains(hit);
      });
    });
    check(`${vp.tag}: the mimic bar's own buttons are not covered`, barFree);
    if (shotPrefix) { await page.screenshot({ path: `${shotPrefix}-${vp.tag}-mimic.png` }); }
    await page.click('#mimiccancel');
  }
  check('no page errors', errors.length === 0, errors.join(' | '));
} finally {
  await browser.close();
}
if (failures) {
  console.error(`${failures} check(s) failed`);
  process.exit(1);
}
console.log('all overlay-column checks passed');
