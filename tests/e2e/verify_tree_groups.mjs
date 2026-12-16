import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import puppeteer from 'puppeteer-core';

const [base, yaml, screenshot] = process.argv.slice(2);
const before = yaml && await readFile(yaml);
// open `url` and wait until `predicate` holds in the page
const waitForEditor = async (page, url, predicate) => {
  await page.goto(url, {waitUntil: 'domcontentloaded'});
  await page.waitForFunction(predicate, {timeout: 60000});
};
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  args: ['--no-sandbox', ...(process.env.CHROME_ARGS ?? '').split(',').filter(Boolean)],
  defaultViewport: {width: 1600, height: 1000},
});
try {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const url = base + '/?lang=en';
  const legacy = () => page.evaluate(async () => {
    const info = await (await fetch('/api/info')).json();
    const key = 'sw2robot.tree.' + info.name + '|' + info.urdf;
    localStorage.setItem(key, JSON.stringify({mode: 'cad', open: {'leg_left_krs-1': true}}));
  });
  if (!yaml) {
    // Fingertip has no sub-assemblies.
    await page.goto(url, {waitUntil: 'domcontentloaded'});
    await legacy();
    await waitForEditor(page, url, () =>
      document.querySelector('#log')?.textContent.includes('camera fitted')
      && document.querySelector('#joints .jtypesel'));
    assert.equal(await page.$eval('#treemode', el => el.value), 'expanded');
    assert.equal(await page.$eval('#cadtools', el => el.offsetParent), null);
    assert.deepEqual(errors, []);
    console.log('PASS ungrouped fallback');
  } else {
    const load = () => waitForEditor(page, url, () =>
      !window.sw2robot?.dump().coverPresent && document.querySelector('#joints .cadgroup'));
    await load();
    const mode = () => page.$eval('#treemode', el => el.value);
    const count = () => page.$$eval('#joints > .joint', rows => rows.filter(r => r.offsetParent).length);
    if (screenshot) await page.screenshot({path: screenshot});
    assert.deepEqual(await page.$$eval('#treemode option', opts => opts.map(o => o.value)),
      ['expanded', 'subassembly']);
    assert.equal(await mode(), 'subassembly');
    await page.select('#treemode', 'expanded');
    assert.equal(await page.$('#joints .cadgroup'), null);
    await page.select('#treemode', 'subassembly');
    await page.click('#treecollapseall');
    const caret = '#joints .cadgroup .caret';
    assert.equal(await page.$$eval('#joints .cadgroup', rows => rows.length), 5);
    const folded = await count();
    await page.hover(caret);
    await page.click(caret);
    const opened = await count();
    await page.click(caret);
    const counts = [folded, opened, await count()];
    console.log('jefy rows', counts);
    assert.deepEqual(counts, [18, 26, 18]);
    await page.type('#jfilter', 'small_diameter_hornB');
    await page.waitForSelector('#joints .joint[data-group*="/"]', {visible: true});
    await legacy();
    await load();
    assert.equal(await mode(), 'subassembly');
    assert.ok(await page.$('.cadgroup[data-group-key="leg_left_krs-1"][data-open="1"]'));
    assert.equal(await page.evaluate(async () => {
      const info = await (await fetch('/api/info')).json();
      return JSON.parse(localStorage.getItem('sw2robot.tree.' + info.name + '|' + info.urdf)).mode;
    }), 'subassembly');
    assert.deepEqual(await readFile(yaml), before);
    assert.deepEqual(errors, []);
    console.log('PASS legacy preference, nested filter and unchanged YAML', before.length);
  }
} finally {
  await browser.close();
}
