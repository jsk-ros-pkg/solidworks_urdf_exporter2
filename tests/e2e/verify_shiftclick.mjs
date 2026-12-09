// Verify Shift+click accumulates link selection into the same set + bulkbar as
// a Shift+drag region box-select, and that Shift+clicking a selected link takes
// it back out.
//
// The click targets come from the editor's own picking (pickAxis, then
// pickLink -- exactly what the Shift+click handler in box-select.js calls), so
// each probe lands on a pixel where that link is the one a user would hit.  A
// link's projected centroid is not such a pixel: it can sit behind another
// link's mesh, and on a small model several links share the same front mesh.
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://localhost:8090';
const URL = BASE + (BASE.includes('?') ? '&' : '?') + 'lang=ja';
const CHROME = process.env.CHROME_PATH
  ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const EXTRA = (process.env.CHROME_ARGS ?? '').split(',').map(s => s.trim()).filter(Boolean);
// how far (px) every neighbour of a probe must still pick the same link, so a
// probe never sits on the edge between two links
const MARGIN_PX = 6;
const GRID_PX = 8;          // spacing of the scan over the viewer
const MAX_PROBES = 3;
let fail = 0;
const check = (n, ok, d = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${n}${d ? '  -- ' + d : ''}`); if (!ok) fail++; };

const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new', args: ['--disable-gpu', ...EXTRA] });
const page = await browser.newPage();
const errs = []; page.on('pageerror', e => errs.push(e.message.split('\n')[0]));
await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
// the first load has fitted the camera (geometry-loaded ran) and its axis
// markers -- which Shift+click picks before meshes -- are in place
await page.waitForFunction(
  () => [...document.querySelectorAll('#log div')]
    .some(d => d.textContent.includes('カメラを調整しました')), { timeout: 60000 });

const boxSel = () => page.evaluate(() => window.sw2robot.boxSelected());
const bulkbarShown = () => page.evaluate(() =>
  getComputedStyle(document.getElementById('bulkbar')).display !== 'none');

const probes = await page.evaluate(async (margin, grid, maxProbes) => {
  const { pickAxis, pickLink } = await import('/camera-reroot.js');
  const pick = (x, y) => {
    const ev = { clientX: x, clientY: y };
    const ax = pickAxis(ev);
    return ax ? ax.child : pickLink(ev);
  };
  const r = document.getElementById('viewer').getBoundingClientRect();
  const found = new Map();                      // link -> {x, y}
  for (let y = r.top + margin; y <= r.bottom - margin; y += grid) {
    for (let x = r.left + margin; x <= r.right - margin; x += grid) {
      const name = pick(x, y);
      if (!name || found.has(name)) { continue; }
      const around = [[-margin, 0], [margin, 0], [0, -margin], [0, margin]];
      if (around.every(([dx, dy]) => pick(x + dx, y + dy) === name)) {
        found.set(name, { name, x, y });
      }
    }
  }
  return [...found.values()].slice(0, maxProbes);
}, MARGIN_PX, GRID_PX, MAX_PROBES);
check('found at least 2 links a click can hit', probes.length >= 2,
  JSON.stringify(probes.map(p => p.name)));
if (probes.length < 2) {
  await browser.close();
  console.log(`\n${fail} FAILED`);
  process.exit(1);
}

const click = async p => {
  await page.mouse.move(p.x, p.y);
  await page.mouse.down();
  await page.mouse.up();
};

await page.keyboard.down('Shift');
const sizes = [];
for (const [i, p] of probes.entries()) {
  await click(p);
  await page.waitForFunction(n => window.sw2robot.boxSelected().length === n,
    { timeout: 5000 }, i + 1).catch(() => {});
  sizes.push((await boxSel()).length);
}
const picked = await boxSel();
check('shift+click accumulates selection (one more link per click)',
  sizes.every((n, i) => n === i + 1), `sizes=${JSON.stringify(sizes)}`);
check('the selection is exactly the clicked links',
  picked.length === probes.length && probes.every(p => picked.includes(p.name)),
  `picked=${JSON.stringify(picked)}`);
check('bulkbar appears once links are shift-selected', await bulkbarShown(), '');

// re-click the LAST probe point -> toggles that link back off (count drops)
const last = probes[probes.length - 1];
await click(last);
await page.waitForFunction(n => window.sw2robot.boxSelected().length === n,
  { timeout: 5000 }, probes.length - 1).catch(() => {});
const afterToggle = await boxSel();
check('shift+click again toggles that link OFF',
  afterToggle.length === probes.length - 1 && !afterToggle.includes(last.name),
  `${picked.length} -> ${JSON.stringify(afterToggle)}`);
await page.keyboard.up('Shift');

check('no page errors during shift-click selection', errs.length === 0, errs.join(' | '));
await browser.close();
console.log(`\n${fail === 0 ? 'ALL PASSED' : fail + ' FAILED'}`);
process.exit(fail === 0 ? 0 : 1);
