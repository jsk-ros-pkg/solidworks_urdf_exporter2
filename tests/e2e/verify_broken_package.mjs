// A package whose joints.yaml cannot be read still opens, and the page says
// why its link data (masses, colours, excluded, mass-only and frame-only
// marks) is missing: the server's error, naming the file, goes to the log
// panel as an error, once per distinct message, and the mass editor shows it
// too instead of "open a package first".
//
// An unusable $SOLIDWORKS_PID is the same kind of server message: the
// SolidWorks status line shows /api/swstatus's pin_error, ahead of "not
// running" / "not visible from this server" (answered here, so no SolidWorks
// and no pin are needed).
//
// Serve a package whose <robot>.joints.yaml has a line that is not YAML, e.g.
//   echo 'joints: [ {bad' >> PKG/ROBOT.joints.yaml
//   python -m sw2robot.editor.webserver PKG --port 8096
//   node verify_broken_package.mjs http://localhost:8096
import assert from 'node:assert/strict';
import path from 'node:path';
import puppeteer from 'puppeteer-core';

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  args: (process.env.CHROME_ARGS ?? '').split(',').filter(Boolean),
});
const base = process.argv[2] ?? 'http://localhost:8096';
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

// the log panel's error lines that report the link data
const errors = () => [...document.querySelectorAll('#log span.err')]
  .map(s => s.textContent)
  .filter(s => s.includes("cannot show the package's link data"));

try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1400, height: 900 });
  await page.goto(`${base}/?lang=en`, { waitUntil: 'domcontentloaded' });
  // the robot still loads: the user can see it and repair the file
  await page.waitForFunction(
    () => document.querySelector('#log')?.textContent.includes('camera fitted'),
    { timeout: 60000 },
  );
  await page.waitForFunction(errors, { timeout: 20000, polling: 100 })
    .catch(() => {});
  const first = await page.evaluate(errors);
  check('the log names the file that cannot be read', () => {
    assert.equal(first.length, 1, JSON.stringify(first));
    assert.match(first[0], /joints\.yaml/);
  });

  // every edit refreshes the link data: the same failure is not repeated
  await page.evaluate(async () => {
    const m = await import('./capture-progress.js');
    await m.refreshCompMeta();
    await m.refreshCompMeta();
  });
  const again = await page.evaluate(errors);
  check('a refresh does not log the same failure again', () =>
    assert.equal(again.length, 1, JSON.stringify(again)));

  // the mass editor asks for the same data: it says why it has none
  const log = await page.evaluate(async () => {
    const before = document.querySelectorAll('#log > div').length;
    const m = await import('./mass-editor.js');
    await m.openMassList();
    return [...document.querySelectorAll('#log > div')].slice(before)
      .map(d => ({ cls: d.lastChild.className, text: d.lastChild.textContent }));
  });
  check('the mass editor shows the error, not "open a package first"', () => {
    assert.ok(log.some(l => l.cls === 'err' && /joints\.yaml/.test(l.text)),
      JSON.stringify(log));
    assert.ok(!log.some(l => l.text.includes('open a package first')),
      JSON.stringify(log));
  });

  const pinError = '$SOLIDWORKS_PID is set but empty -- ' +
    "'sw2robot-solidworks start' probably failed; unset SOLIDWORKS_PID if " +
    'no pin is wanted';
  for (const running of [false, true]) {
    const pinned = await browser.newPage();
    await pinned.setRequestInterception(true);
    pinned.on('request', req => {
      if (new URL(req.url()).pathname === '/api/swstatus') {
        req.respond({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify({
            running, instances: running ? 1 : 0, attachable: false,
            active_doc: null, active_assembly: null, dirty: null,
            pin_error: pinError,
          }),
        });
      } else {
        req.continue();
      }
    });
    await pinned.goto(`${base}/?lang=en`, { waitUntil: 'domcontentloaded' });
    await pinned.waitForFunction(
      () => document.getElementById('swstat')?.textContent,
      { timeout: 20000, polling: 100 }).catch(() => {});
    const shown = await pinned.evaluate(() => ({
      text: document.getElementById('swstat').textContent,
      useactive: getComputedStyle(document.getElementById('useactive')).display,
    }));
    check(`the SolidWorks status shows the pin error (running: ${running})`, () =>
      assert.deepEqual(shown, { text: pinError, useactive: 'none' }));
    if (process.env.E2E_DIAG_DIR || process.env.E2E_SHOT) {
      await pinned.screenshot({
        path: path.join(process.env.E2E_DIAG_DIR
          ?? path.dirname(process.env.E2E_SHOT), `pin_error_${running}.png`),
      });
    }
    await pinned.close();
  }

  if (process.env.E2E_DIAG_DIR || process.env.E2E_SHOT) {
    await page.screenshot({
      path: process.env.E2E_SHOT
        ?? path.join(process.env.E2E_DIAG_DIR, 'broken_package.png'),
    });
  }
} finally {
  await browser.close();
}

if (failures.length) {
  console.error(`${failures.length} check(s) failed`);
  process.exit(1);
}
console.log('all checks passed');
