// The link panel's size row measured the link's box along the world axes at
// the current pose, so a turned link read larger (and a fresh load read
// otherwise).  This turns the joint of `tip`, changes its colour (which
// redraws the panel), and compares the size row with the one before the turn
// and the one after a reload.
//
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/boxbot-link-size-ignores-joint-angle.mjs
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import puppeteer from 'puppeteer-core';
import { allExamples, startEditor, startOracle } from '../fuzz.mjs';

const LINK = 'tip';
const spec = JSON.parse(fs.readFileSync(
  new URL('./boxbot-link-size-ignores-joint-angle.json', import.meta.url), 'utf8'));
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
  const open = async () => {
    await page.goto(`${editor.url}/?lang=en`, { waitUntil: 'networkidle0' });
    await page.waitForFunction(() => document.getElementById('viewer').robot
      && document.querySelectorAll('#joints .joint:not(.root)').length);
    await page.evaluate(n => window.sw2robot.select(n), LINK);
    await page.waitForSelector('#li_color');
  };
  // the panel's size row: the one that ends in "mm" with three numbers
  const sizeRow = () => page.evaluate(() => [...document.querySelectorAll('#linkinfo tr')]
    .map(r => r.children[1]?.textContent ?? '')
    .find(v => /^[\d.]+ × [\d.]+ × [\d.]+ mm$/.test(v.trim())) ?? null);
  await open();
  const first = await sizeRow();
  await page.evaluate(n => {
    const s = [...document.querySelectorAll('#joints .joint')]
      .find(r => r.dataset.link === n)?.querySelector('input[type=range]');
    s.value = '0.255';
    s.dispatchEvent(new Event('input', { bubbles: true }));
    s.dispatchEvent(new Event('change', { bubbles: true }));
  }, LINK);
  const angle = await page.evaluate(n => document.getElementById('viewer').robot.links[n].parent.angle, LINK);
  if (Math.abs(angle - 0.255) > 1e-6) { throw new Error(`the slider did not turn the joint (angle ${angle})`); }
  await page.evaluate(() => {
    const c = document.getElementById('li_color');
    c.value = '#3366cc';
    c.dispatchEvent(new Event('input', { bubbles: true }));
    c.dispatchEvent(new Event('change', { bubbles: true }));
  });
  await page.waitForNetworkIdle({ idleTime: 800 });
  // the panel filled again at the turned pose
  await page.evaluate(n => window.sw2robot.select(n), LINK);
  await page.waitForSelector('#li_color');
  const turned = await sizeRow();
  await open();
  const reloaded = await sizeRow();
  console.log(`${LINK} size: before ${first}, turned + coloured ${turned}, reloaded ${reloaded}`);
  code = first && first === turned && turned === reloaded ? 0 : 1;
} finally {
  await browser.close();
  await editor.stop();
  oracle.close();
}
process.exit(code);
