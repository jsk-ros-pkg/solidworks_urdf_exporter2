// Usage: node verify_obj_export.mjs <editor-url> [before|after]
// 'before' captures the defaults before asserting that OBJ is available.
// 'after' (default) captures the OBJ selection. SHOT_DIR overrides the temp directory.
import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import puppeteer from 'puppeteer-core';

const base = process.argv[2];
const phase = process.argv[3] ?? 'after';
const shotDir = process.env.SHOT_DIR || tmpdir();
await mkdir(shotDir, { recursive: true });
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  headless: true,
  args: ['--no-sandbox', ...(process.env.CHROME_ARGS ?? '').split(',').filter(Boolean)],
});
try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1500, height: 950 });
  page.on('dialog', dialog => dialog.accept());
  await page.goto(base + '?lang=en', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.querySelector('urdf-manipulator')?.robot,
    { timeout: 60000 });
  const formats = await page.evaluate(() => ['expvisfmt', 'expcolfmt'].map(id => {
    const select = document.getElementById(id);
    return { current: select.value, choices: [...select.options].map(option => option.value) };
  }));
  assert.deepEqual(formats.map(f => f.current), ['dae', 'stl']);
  if (phase === 'before') {
    await (await page.$('#exportbox')).screenshot({ path: join(shotDir, 'obj-options-before.png') });
  }
  assert.ok(formats.every(f => f.choices.includes('obj')), 'Both menus must offer OBJ');
  await page.select('#expvisfmt', 'obj');
  await page.select('#expcolfmt', 'obj');
  await (await page.$('#exportbox')).screenshot({ path: join(shotDir, 'obj-options-after.png') });

  const start = page.waitForRequest(request => {
    const url = new URL(request.url());
    return url.pathname === '/api/export/zip/start'
      && url.searchParams.get('meshes') === 'obj'
      && url.searchParams.get('colfmt') === 'obj';
  });
  const downloaded = page.waitForResponse(response =>
    new URL(response.url()).pathname === '/api/export/zip/download', { timeout: 90000 });
  await page.$eval('#expros2', link => link.click());
  await start;
  const response = await downloaded;
  assert.equal(response.status(), 200);
  assert.match(response.headers()['content-type'], /zip/);
  console.log('Verified DAE/STL defaults and an OBJ/OBJ ROS 2 ZIP download.');
} finally {
  await browser.close();
}
