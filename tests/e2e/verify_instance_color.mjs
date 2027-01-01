// INSTANCE_COLOR_SCREENSHOT=preview.png node tests/e2e/verify_instance_color.mjs [baseUrl]
// The runner's base URL (argv[2]) serves an unmodified fixture. This check
// needs its own editor to rebuild hook_robot with an instance override.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import puppeteer from 'puppeteer-core';
import { allExamples, startEditor, startOracle } from './fuzz.mjs';

const example = allExamples().find(e => e.name === 'hook_robot');
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'instance-color-'));
const src = path.join(work, 'input');
const expected = [44, 97, 185];
// Linux runners provide Python dependencies but may only have a source checkout.
// The oracle runs from the repo root and fuzz.mjs clears inherited PYTHONPATH.
if (process.platform === 'linux') process.env.FUZZ_PYTHON ??= 'env PYTHONPATH=. python';
const oracle = startOracle();
let editor, browser;
try {
  fs.cpSync(example.src, src, { recursive: true });
  const file = path.join(src, 'graph.json');
  const graph = JSON.parse(fs.readFileSync(file, 'utf8'));
  graph.components.find(c => c.name === 'arm-1').color = [...expected.map(v => v / 255), 1];
  fs.writeFileSync(file, JSON.stringify(graph), 'utf8');
  editor = await startEditor({ ...example, src }, work, oracle);
  browser = await puppeteer.launch({
    executablePath: process.env.CHROME_PATH ?? '/usr/bin/chromium',
    args: (process.env.CHROME_ARGS ?? '--no-sandbox').split(','),
  });
  const page = await browser.newPage();
  await page.setViewport({ width: 1500, height: 900 });
  await page.goto(editor.url + '?lang=en', { waitUntil: 'networkidle0' });
  await page.waitForFunction(() => document.getElementById('viewer').robot?.links.arm_2 &&
    document.getElementById('loadbackdrop').style.display === 'none');
  const colors = await page.evaluate(() => {
    const { links } = document.getElementById('viewer').robot;
    return ['arm_1', 'arm_2'].map(name => {
      const result = [];
      links[name].children.find(o => o.isURDFVisual).traverse(o => {
        if (o.isMesh) for (const m of [o.material].flat()) result.push(m.color.getHexString());
      });
      return result;
    });
  });
  const screenshot = process.env.INSTANCE_COLOR_SCREENSHOT;
  if (screenshot) await page.screenshot({ path: screenshot });
  console.log('arm_1, arm_2 sRGB', colors);
  const [override, embedded] = colors;
  assert.ok(override.length && embedded.length);
  // the other arm keeps the colours of its own mesh (per vertex, so its
  // material is white)
  assert.deepEqual([...new Set(embedded)], ['ffffff']);
  for (const hex of override) {
    const rgb = hex.match(/../g).map(v => parseInt(v, 16));
    assert.ok(expected.every((v, i) => Math.abs(rgb[i] - v) <= 1), 'sRGB ' + rgb);
  }
} finally {
  await browser?.close();
  await editor?.stop();
  oracle.close();
  fs.rmSync(work, { recursive: true, force: true });
}
