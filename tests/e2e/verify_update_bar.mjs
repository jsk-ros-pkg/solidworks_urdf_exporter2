// The update banner must not cover the editor.  It is fixed to the top of the
// window; when it sat over the view toolbar, a mouse click on a toolbar button
// (the heat-map toggle, for one) landed on the banner's release-notes link
// instead, opened a new tab and left the editor tab hidden, where no
// animation frame runs.  The server's /api/version is answered here as one
// that sees a newer release, so the banner shows on any checkout.
import assert from 'node:assert/strict';
import puppeteer from 'puppeteer-core';

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  args: (process.env.CHROME_ARGS ?? '').split(',').filter(Boolean),
});
const base = process.argv[2] ?? 'http://localhost:8090';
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

// every view-toolbar control whose centre is not the control itself, and the
// banner's and the toolbar's vertical extent
function layout() {
  const bar = document.getElementById('updateBar').getBoundingClientRect();
  const covered = [];
  let toolbarTop = Infinity;
  for (const el of document.querySelectorAll('#views button, #views select')) {
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) { continue; }
    toolbarTop = Math.min(toolbarTop, r.top);
    const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    if (!el.contains(hit)) {
      covered.push(`${el.id || el.textContent.trim()} -> ${hit?.id || hit?.tagName}`);
    }
  }
  return { barBottom: bar.bottom, barShown: bar.height > 0, toolbarTop, covered,
           overflow: document.documentElement.scrollHeight - window.innerHeight };
}

try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1400, height: 900 });
  const opened = [];
  browser.on('targetcreated', target => opened.push(target.url()));
  await page.setRequestInterception(true);
  page.on('request', req => {
    if (new URL(req.url()).pathname === '/api/version') {
      req.respond({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          current: '0.0.1', latest: '999.0.0', update_available: true,
          frozen: false, html_url: `${base}/release-notes`, asset: null,
          platform: 'linux-x64', error: null,
        }),
      });
    } else {
      req.continue();
    }
  });
  await page.goto(`${base}/?lang=en`, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => document.querySelector('#log')?.textContent.includes('camera fitted'),
    { timeout: 60000 },
  );
  await page.waitForFunction(
    () => document.getElementById('updateBar').offsetHeight > 0, { timeout: 10000 });

  const shown = await page.evaluate(layout);
  check('banner shown', () => assert.ok(shown.barShown));
  check('toolbar starts below the banner', () =>
    assert.ok(shown.toolbarTop >= shown.barBottom,
      `toolbar top ${shown.toolbarTop}px, banner bottom ${shown.barBottom}px`));
  check('no toolbar control is covered', () => assert.deepEqual(shown.covered, []));
  check('the page does not grow a scrollbar', () => assert.equal(shown.overflow, 0));

  // a real mouse click, as a user makes it: the toggle turns on and nothing
  // else opens
  await page.click('#massheat');
  await page.waitForFunction(() => document.getElementById('heatlegend'),
    { timeout: 10000, polling: 100 }).catch(() => {});
  const heat = await page.evaluate(() => ({
    active: document.getElementById('massheat').classList.contains('active'),
    legend: Boolean(document.getElementById('heatlegend')),
    visibility: document.visibilityState,
  }));
  check('mouse click turns the heat map on', () =>
    assert.deepEqual(heat, { active: true, legend: true, visibility: 'visible' }));
  check('the click opened no other tab', () => assert.deepEqual(opened, []));
  // a hidden tab runs no animation frame, and puppeteer's clicks wait for
  // one: after a click that left the editor hidden, stop here rather than
  // hang on the next click
  if (heat.visibility !== 'visible') {
    failures.push('editor tab hidden');
    console.error('FAIL the editor tab is hidden; the remaining checks were skipped');
  } else {
    await page.click('#massheat');
    // dismissed: the editor takes the whole window again
    await page.click('#updateLater');
    await page.waitForFunction(
      () => document.getElementById('updateBar').offsetHeight === 0,
      { timeout: 10000, polling: 100 });
    // the editor follows the banner's size on the next frame at the latest
    await page.evaluate(() => new Promise(r =>
      requestAnimationFrame(() => requestAnimationFrame(r))));
    const hidden = await page.evaluate(() => ({
      pad: getComputedStyle(document.getElementById('app')).paddingTop,
      appHeight: document.getElementById('app').getBoundingClientRect().height,
      viewport: window.innerHeight,
    }));
    check('dismissing the banner gives the space back', () => assert.deepEqual(
      hidden, { pad: '0px', appHeight: hidden.viewport, viewport: hidden.viewport }));
  }
} finally {
  await browser.close();
}

if (failures.length) {
  console.error(`${failures.length} check(s) failed: ${failures.join(', ')}`);
  process.exit(1);
}
console.log('all update-banner checks passed');
