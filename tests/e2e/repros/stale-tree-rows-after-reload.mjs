// The fuzzer's persist oracle found the tree drawing stale per-link state
// right after a page load: the rows are built when the meshes finish, and
// /api/components (frame-only, mass-only, review flags) is not waited for
// and redraws nothing when it answers later.  Whether it shows depends on
// which answer comes first, so this replay holds /api/components back to
// make the order deterministic.
//
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/stale-tree-rows-after-reload.mjs
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import puppeteer from 'puppeteer-core';
import { allExamples, startEditor, startOracle } from '../fuzz.mjs';

const DELAY_MS = 2500;
const example = allExamples().find(e => e.name === 'fingertip');
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'sw2robot-repro-'));
const oracle = startOracle();
const editor = await startEditor(example, work, oracle);
let code = 1;
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome',
  headless: 'new',
  args: (process.env.CHROME_ARGS ?? '--no-sandbox,--enable-unsafe-swiftshader,'
    + '--use-gl=angle,--use-angle=swiftshader').split(',').filter(Boolean),
});
try {
  // the first non-root link of the tree, made frame-only in the file
  const page = await browser.newPage();
  await page.goto(`${editor.url}/?lang=en`, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.querySelectorAll('#joints .joint:not(.root)').length);
  const link = await page.evaluate(() =>
    document.querySelector('#joints .joint:not(.root) .jname').textContent);
  const geo = () => page.evaluate(l => [...document.querySelectorAll('#joints .joint')]
    .find(r => r.querySelector('.jname')?.textContent === l)?.querySelector('.geo')?.checked, link);
  await page.evaluate(async l => {
    await fetch('/api/set_frame_only', { method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ link: l, on: true }) });
  }, link);
  // reload with /api/components answering after the meshes are in
  await page.setRequestInterception(true);
  // the requests still open, named if the network never goes idle below
  const open = new Map();
  page.on('request', r => open.set(r, Date.now()));
  page.on('requestfinished', r => open.delete(r));
  page.on('requestfailed', r => open.delete(r));
  page.on('request', r => {
    if (r.url().includes('/api/components')) {
      setTimeout(() => r.continue(), DELAY_MS);
    } else { r.continue(); }
  });
  const componentsAnswered = page.waitForResponse(r => r.url().includes('/api/components'),
                                                  { timeout: 60000 });
  await page.reload({ waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.querySelectorAll('#joints .joint').length);
  await componentsAnswered;
  // the page has the answer now; give it until no request is open for
  // IDLE_MS to draw.  The count is this script's own: puppeteer's
  // waitForNetworkIdle miscounts open requests once one is continued late
  // through interception, and can then time out with nothing open.
  const IDLE_MS = 500;
  const LIMIT_MS = 30000;
  const start = Date.now();
  let quietSince = open.size ? null : Date.now();
  for (;;) {
    const now = Date.now();
    if (open.size) { quietSince = null; } else { quietSince ??= now; }
    if (quietSince !== null && now - quietSince >= IDLE_MS) { break; }
    if (now - start > LIMIT_MS) {
      throw new Error(`no ${IDLE_MS} ms without an open request within ${LIMIT_MS} ms`
        + ' after /api/components answered; open requests: '
        + JSON.stringify([...open].map(([r, t]) => `${r.method()} ${r.url()} (${now - t} ms)`)));
    }
    await new Promise(r => setTimeout(r, 50));
  }
  const shown = await geo();
  console.log(`frame-only link ${link}: "export shape" checkbox is ${shown ? 'CHECKED (stale)' : 'unchecked'}`);
  code = shown === false ? 0 : 1;
} finally {
  await browser.close();
  await editor.stop();
  oracle.close();
}
process.exit(code);
