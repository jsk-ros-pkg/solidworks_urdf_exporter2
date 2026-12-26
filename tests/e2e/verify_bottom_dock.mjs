// What the editor shows at the viewer's bottom at the same time -- the bar for
// the selected links (#bulkbar), the heat map's legend (#heatlegend in
// #navcorner) and the keystroke overlay (#keyoverlay) -- must not lie over
// each other.  With all three shown, at several window widths and in every
// display language, the centre of every visible button, select and input of
// the bar and of the legend must be hit by that control
// (document.elementFromPoint), and no two of the three boxes may overlap.
//
// From the repository root, with the editor's UI dependencies installed:
//   python -m sw2robot.editor.webserver examples/fingertip --port 8090 --no-browser
// then, from tests/e2e after npm install (CHROME_PATH / CHROME_ARGS as for the
// other scripts):
//   node verify_bottom_dock.mjs http://localhost:8090 [screenshot-prefix]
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

const inspect = page => page.evaluate(() => {
  const name = e => e.tagName.toLowerCase() + (e.id ? '#' + e.id : '')
    + [...e.attributes].filter(a => a.name === 'metric' || a.name === 'data-bt')
      .map(a => `[${a.name}=${a.value}]`).join('');
  const covered = [];
  let seen = 0;
  for (const el of document.querySelectorAll(
    '#bulkbar button, #bulkbar select, #bulkbar input, #heatlegend button')) {
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) { continue; }
    const x = r.left + r.width / 2, y = r.top + r.height / 2;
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
    if (hit !== el && !el.contains(hit)) {
      covered.push(`${name(el)} covered by ${hit ? name(hit) : 'nothing'}`);
    }
  }
  // the keystroke overlay by its keycaps: a keycap may stick out of its box
  const boxes = [
    ...['bulkbar', 'heatlegend'].map(id => ({ id, e: document.getElementById(id) })),
    ...[...document.querySelectorAll('#keyoverlay .keycap')].map(e => ({ id: 'keycap', e })),
  ].map(({ id, e }) => {
    const r = e?.getBoundingClientRect();
    return { id, r, shown: !!r && r.width > 0 && r.height > 0 };
  }).filter(b => b.shown);
  const overlaps = [];
  for (let i = 0; i < boxes.length; i++) {
    for (let j = i + 1; j < boxes.length; j++) {
      const a = boxes[i].r, b = boxes[j].r;
      if (a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom) {
        overlaps.push(`${boxes[i].id} / ${boxes[j].id}`);
      }
    }
  }
  return { seen, covered, overlaps, shown: [...new Set(boxes.map(b => b.id))] };
});

try {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  for (const lang of ['en', 'ja', 'zh-TW', 'zh-CN']) {
    await page.setViewport({ width: 1500, height: 900 });
    await page.goto(`${base}/?lang=${lang}`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(async () => {
      const { viewer } = await import('./dom.js');
      return !!viewer.robot && Object.keys(viewer.robot.links).length > 1;
    }, { timeout: 60000 });
    await page.click('#massheat');
    await page.waitForSelector('#heatlegend', { visible: true, timeout: 10000 });
    await page.evaluate(async () => {
      const { viewer } = await import('./dom.js');
      const { selectLinksByName } = await import('./box-select.js');
      selectLinksByName(Object.keys(viewer.robot.links).slice(0, 2));
    });
    await page.waitForSelector('#bulkbar', { visible: true, timeout: 5000 });
    for (const width of [1100, 1300, 1500, 1700, 1900]) {
      await page.setViewport({ width, height: 900 });
      // the keystroke overlay at the bottom left, with a few keycaps
      await page.evaluate(() => {
        const b = document.getElementById('keycast');
        if (!b.classList.contains('active')) { b.click(); }
      });
      await page.mouse.move(width / 2, 300);
      for (const k of ['KeyA', 'KeyS', 'KeyD', 'KeyF', 'KeyG']) {
        await page.keyboard.down('Shift');
        await page.keyboard.press(k);
        await page.keyboard.up('Shift');
      }
      await new Promise(r => setTimeout(r, 150));
      const res = await inspect(page);
      const tag = `${lang} ${width}px`;
      check(`${tag}: bar, legend and keycaps shown`,
        ['bulkbar', 'heatlegend', 'keycap'].every(id => res.shown.includes(id)),
        res.shown.join(', '));
      check(`${tag}: no control of the bar or the legend is covered`,
        res.seen > 10 && res.covered.length === 0,
        `${res.seen} checked; ${res.covered.join('; ')}`);
      check(`${tag}: the bottom boxes do not overlap`, res.overlaps.length === 0,
        res.overlaps.join('; '));
      if (shotPrefix) { await page.screenshot({ path: `${shotPrefix}-${lang}-${width}.png` }); }
    }
  }
  check('no page errors', errors.length === 0, errors.join(' | '));
} finally {
  await browser.close();
}
if (failures) {
  console.error(`${failures} check(s) failed`);
  process.exit(1);
}
console.log('all bottom-dock checks passed');
