// The fuzzer's http oracle noted that a URDF opened directly asked the
// server for /api/collision_config on every load and got a 400 nobody saw
// (`collision:` lives in a CAD package's joints.yaml).  This opens such a
// URDF, selects every link in turn and fails on any 4xx/5xx.
//
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/urdf-input-no-hidden-4xx.mjs
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import puppeteer from 'puppeteer-core';
import { allExamples, startEditor, startOracle } from '../fuzz.mjs';

const example = allExamples().find(e => !e.cad);
if (!example) { throw new Error('no URDF-input fixture found'); }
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
  const page = await browser.newPage();
  const bad = [];
  page.on('response', r => {
    // the browser's own favicon probe is not the editor's request
    if (r.status() >= 400 && !r.url().endsWith('/favicon.ico')) { bad.push(`${r.status()} ${r.request().method()} ${new URL(r.url()).pathname}`); }
  });
  await page.goto(`${editor.url}/?lang=en`, { waitUntil: 'networkidle0' });
  await page.waitForFunction(() => document.querySelectorAll('#joints .joint:not(.root)').length);
  const n = await page.evaluate(() => document.querySelectorAll('#joints .joint').length);
  for (let i = 0; i < n; i += 1) {
    await page.evaluate(k => document.querySelectorAll('#joints .joint')[k]?.click(), i);
    await page.waitForNetworkIdle({ idleTime: 300 });
  }
  console.log(`${example.name}: selected ${n} rows; error responses: ${bad.length ? bad.join(', ') : 'none'}`);
  code = bad.length ? 1 : 0;
} finally {
  await browser.close();
  await editor.stop();
  oracle.close();
}
process.exit(code);
