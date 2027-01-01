// Run against the official jefy example in a fresh editor session.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import puppeteer from 'puppeteer-core';

const base = process.argv[2] ?? 'http://localhost:8090';
const screenshot = process.argv[3];
const symbolFont = process.argv[4]; // optional TTF for minimal screenshot containers
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  args: (process.env.CHROME_ARGS ?? '').split(',').filter(Boolean),
});
try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1440, height: 900 });
  await page.goto(base + '?lang=en', { waitUntil: 'domcontentloaded' });
  const waitForModel = () => page.waitForFunction(() =>
    document.querySelector('#viewer').robot?.visible &&
    document.querySelector('#status').textContent.includes('meshes') &&
    !document.querySelector('#status').textContent.includes('failed'),
  { timeout: 60000 });
  await waitForModel();
  await page.waitForSelector('#treemode option[value="subassembly"]:enabled');
  await page.select('#treemode', 'subassembly');
  await page.waitForFunction(() => [...document.querySelectorAll('span.gname')]
    .some(el => el.textContent.trim() === 'leg_right_krs-2'));
  await page.evaluate(() => [...document.querySelectorAll('span.gname')]
    .find(el => el.textContent.trim() === 'leg_right_krs-2').click());
  assert.match(await page.$eval('#bulkcount', el => el.textContent), /\b8\b/);

  const history = async () => (await fetch(base + '/api/history')).json();
  const initial = (await history()).undo.length;
  const edits = [];
  page.on('response', response => {
    if (new URL(response.url()).pathname === '/api/set_material') {
      edits.push(response);
    }
  });
  await page.select('#bulk_mat', '1850');
  await page.waitForFunction(() => !document.querySelector('#bulk_mat').disabled
    && !document.querySelector('#undo').disabled);
  const added = (await history()).undo.length - initial;
  await waitForModel();
  const undoResponse = page.waitForResponse(r => new URL(r.url()).pathname === '/api/undo');
  await page.click('#undo');
  assert.ok((await undoResponse).ok());
  await page.waitForFunction(() => !document.querySelector('#redo').disabled);
  await waitForModel();
  const { undo, redo } = await history();
  const remaining = undo.length - initial;
  assert.equal(await page.$eval('#undo', el => el.disabled), undo.length === 0);
  if (screenshot) {
    await page.mouse.move(0, 0);
    if (symbolFont) {
      const font = await readFile(symbolFont);
      await page.evaluate(async bytes => {
        const face = new FontFace('Symbols', new Uint8Array(bytes));
        document.fonts.add(await face.load());
      }, [...font]);
      await page.addStyleTag({ content: '#undo, #redo, #status { font-family: Symbols }' });
    }
    // Annotate the capture with the live history and button state, without
    // replacing the editor controls or changing the model.
    await page.evaluate(({ undo, redo }) => {
      const note = document.createElement('aside');
      note.style.cssText = 'position:fixed;bottom:36px;left:50%;transform:translateX(-50%);' +
        'z-index:99999;background:#102339;color:white;padding:16px 24px;' +
        'font: bold 20px/1.6 sans-serif;border:2px solid #97d9ff;border-radius:10px;white-space:pre';
      const state = document.querySelector('#undo').disabled ? 'disabled' : 'enabled';
      note.textContent = 'History after one Undo\n' +
        `Undo: ${undo.length} (${state})     Redo: ${redo.length}`;
      document.body.append(note);
    }, { undo, redo });
    await page.screenshot({ path: screenshot });
  }
  console.log(`8 selected links, ${edits.length} material requests, ${added} Undo entries, ${remaining} remaining after Undo`);
  assert.equal(edits.length, 1);
  assert.ok(edits[0].ok());
  const result = await edits[0].json();
  assert.equal(new Set(result.links).size, 8);
  assert.equal(result.density, 1850);
  assert.equal(added, 1);
  assert.equal(remaining, 0);
} finally {
  await browser.close();
}
