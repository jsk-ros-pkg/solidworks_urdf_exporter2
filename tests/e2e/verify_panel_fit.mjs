// The editor page itself never scrolls, whatever panel is open: a panel that
// is taller than the room it has scrolls inside itself.  The docked list
// cards (mass list, rename list, sub-assembly cards) once took 100% of their
// dock PLUS their padding and border, so the card ended below the window, the
// document scrolled and the view toolbar slid under the update banner.
// Each panel is opened in a normal and in a low window, with and without the
// update banner, scrolled to its end, and its last control must be clickable.
import assert from 'node:assert/strict';
import puppeteer from 'puppeteer-core';

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  args: (process.env.CHROME_ARGS ?? '').split(',').filter(Boolean),
});
const base = process.argv[2] ?? 'http://localhost:8093';
const failures = [];

function check(label, fn) {
  try {
    fn();
    console.log('PASS', label);
  } catch (error) {
    failures.push(label);
    console.error('FAIL', label, error.message);
  }
}

// each panel: the button that opens it, the element that scrolls, and the
// panel's last control
const PANELS = [
  { name: 'mass list', open: '#masslistbtn', ready: '#masslist .card',
    scroller: '#masslist .card', last: '#masslist .card button:last-of-type' },
  { name: 'rename list', open: '#renamelistbtn', ready: '#renamelist .card',
    scroller: '#renamelist .card', last: '#renamelist .card button:last-of-type' },
  { name: 'sub-assembly card', open: '#subassemblybtn',
    ready: '#renamelist .subasm-card', scroller: '#renamelist .card',
    last: '#renamelist .card button:last-of-type' },
  { name: 'side panel', open: null, ready: '#panel', scroller: '#panel',
    last: '#panel button:last-of-type' },
];

function measure(p) {
  const scroller = document.querySelector(p.scroller);
  scroller.scrollTop = scroller.scrollHeight;
  const buttons = [...document.querySelectorAll(p.last.replace(':last-of-type', ''))]
    .filter(b => b.offsetWidth && b.offsetHeight);
  const last = buttons.at(-1);
  last?.scrollIntoView({ block: 'nearest' });
  const r = last?.getBoundingClientRect();
  const hit = r && document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
  const el = document.documentElement;
  return {
    overflow: el.scrollHeight - window.innerHeight,
    scrollTop: el.scrollTop || document.body.scrollTop,
    lastOk: !!last && last.contains(hit),
    lastText: last?.textContent.trim(), hit: hit?.id || hit?.tagName,
  };
}

try {
  for (const banner of [true, false]) {
    for (const [w, h] of [[1500, 950], [1100, 520]]) {
      const page = await browser.newPage();
      await page.setViewport({ width: w, height: h });
      await page.setRequestInterception(true);
      page.on('request', req => {
        if (new URL(req.url()).pathname === '/api/version') {
          req.respond({
            status: 200, contentType: 'application/json',
            body: JSON.stringify({
              current: '0.0.1', latest: banner ? '999.0.0' : '0.0.1',
              update_available: banner, frozen: false, html_url: `${base}/notes`,
              asset: null, platform: 'linux-x64', error: null,
            }),
          });
        } else {
          req.continue();
        }
      });
      await page.goto(`${base}/?lang=en`, { waitUntil: 'domcontentloaded' });
      await page.waitForFunction(
        () => document.querySelector('#log')?.textContent.includes('camera fitted'),
        { timeout: 60000 });
      if (banner) {
        await page.waitForFunction(
          () => document.getElementById('updateBar').offsetHeight > 0, { timeout: 10000 });
      }
      for (const p of PANELS) {
        const tag = `${p.name}, ${w}x${h}, banner ${banner ? 'on' : 'off'}`;
        if (p.open) {
          await page.click(p.open);
          await page.waitForSelector(p.ready, { visible: true, timeout: 15000 });
        }
        await new Promise(r => setTimeout(r, 300));
        const m = await page.evaluate(measure, p);
        check(`${tag}: the page does not scroll`, () => {
          assert.equal(m.overflow, 0, `document is ${m.overflow}px taller than the window`);
          assert.equal(m.scrollTop, 0, `document scrolled by ${m.scrollTop}px`);
        });
        check(`${tag}: the last control can be clicked`, () =>
          assert.ok(m.lastOk, `"${m.lastText}" is covered by ${m.hit}`));
        await page.evaluate(() => {
          document.getElementById('masslist')?.remove();
          document.getElementById('renamelist')?.remove();
        });
      }
      await page.close();
    }
  }
} finally {
  await browser.close();
}
if (failures.length) {
  console.error(`${failures.length} check(s) failed`);
  process.exit(1);
}
console.log('all panel-fit checks passed');
