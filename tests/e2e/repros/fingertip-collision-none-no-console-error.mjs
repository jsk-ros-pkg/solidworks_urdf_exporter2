// Setting a link's collision source to "none" left the rebuilt URDF without
// a <collision> for it, and the page then called three.js add() with no
// argument, which logs "THREE.Object3D.add: object not an instance of
// THREE.Object3D.".  This sets it, then checks the console, that the link has
// no collider left, and that undo brings them back.
//
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/fingertip-collision-none-no-console-error.mjs
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import puppeteer from 'puppeteer-core';
import { allExamples, startEditor, startOracle } from '../fuzz.mjs';

const spec = JSON.parse(fs.readFileSync(
  new URL('./fingertip-collision-none-no-console-error.json', import.meta.url), 'utf8'));
const example = allExamples().find(e => e.name === spec.example);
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
  const errors = [];
  // the browser's own favicon probe is not the editor's error
  page.on('console', m => {
    if (m.type() === 'error' && !m.location()?.url?.endsWith('/favicon.ico')) { errors.push(m.text()); }
  });
  page.on('pageerror', e => errors.push(String(e.message ?? e)));
  await page.goto(`${editor.url}/?lang=en`, { waitUntil: 'networkidle0' });
  await page.waitForFunction(() => document.getElementById('viewer').robot
    && document.querySelectorAll('#joints .joint:not(.root)').length);
  const colliders = l => page.evaluate(n => {
    let k = 0;
    document.getElementById('viewer').robot.links[n]
      ?.traverse(c => { if (c.isURDFCollider && c.parent?.isURDFLink && c.parent.urdfName === n) { k += 1; } });
    return k;
  }, l);
  const link = await page.evaluate(() => Object.entries(document.getElementById('viewer').robot.links)
    .find(([, lo]) => lo.children.some(c => c.isURDFCollider))?.[0]);
  if (!link) { throw new Error('no link with collision shapes'); }
  const before = await colliders(link);
  await page.evaluate(n => window.sw2robot.select(n), link);
  await page.waitForSelector('#linkinfo select.cl-mode', { timeout: 20000 });
  await page.select('#linkinfo select.cl-mode', 'none');
  await page.waitForFunction(n => !document.getElementById('viewer').robot.links[n]
    .children.some(c => c.isURDFCollider), { timeout: 30000 }, link);
  await page.waitForNetworkIdle({ idleTime: 500 });
  const after = await colliders(link);
  await page.evaluate(() => window.sw2robot.undo());
  await page.waitForFunction(n => document.getElementById('viewer').robot.links[n]
    ?.children.some(c => c.isURDFCollider), { timeout: 30000 }, link)
    .catch(() => null);
  await page.waitForNetworkIdle({ idleTime: 500 });
  const undone = await colliders(link);
  console.log(`${link}: colliders ${before} -> ${after} (none) -> ${undone} (undo); `
    + `console errors: ${errors.length ? errors.join(' | ') : 'none'}`);
  code = !errors.length && before > 0 && after === 0 && undone === before ? 0 : 1;
} finally {
  await browser.close();
  await editor.stop();
  oracle.close();
}
process.exit(code);
