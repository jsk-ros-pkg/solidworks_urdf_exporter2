// Run against the official jefy example in a fresh editor session.
import assert from 'node:assert/strict';
import puppeteer from 'puppeteer-core';

const base = process.argv[2] ?? 'http://localhost:8090';
const screenshot = process.argv[3];
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  args: (process.env.CHROME_ARGS ?? '').split(',').filter(Boolean),
});
try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1440, height: 900 });
  await page.goto(base + '?lang=en', { waitUntil: 'domcontentloaded' });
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
  const undoResponse = page.waitForResponse(r => new URL(r.url()).pathname === '/api/undo');
  await page.click('#undo');
  assert.ok((await undoResponse).ok());
  await page.waitForFunction(() => !document.querySelector('#redo').disabled);
  if (screenshot) { await page.screenshot({ path: screenshot }); }
  const remaining = (await history()).undo.length - initial;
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
