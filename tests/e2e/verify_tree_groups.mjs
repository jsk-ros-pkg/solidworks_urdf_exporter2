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
  if (!yaml) {
    // Fingertip has no sub-assemblies.
    await waitForEditor(page, url, () =>
      document.querySelector('#log')?.textContent.includes('camera fitted')
      && document.querySelector('#joints .jtypesel'));
    assert.equal(await page.$eval('#treemode', el => el.value), 'expanded');
    assert.equal(await page.$eval('#cadtools', el => el.offsetParent), null);
    assert.deepEqual(errors, []);
    console.log('PASS ungrouped fallback');
  } else {
    const load = async () => {
      await waitForEditor(page, url, () => !window.sw2robot?.dump().coverPresent
        && document.querySelector('#treemode option[value="subassembly"]:enabled')
        && document.querySelector('#joints .joint'));
    };
    const mode = () => page.$eval('#treemode', el => el.value);
    const depth = () => page.$eval('#treedepth', el => el.selectedOptions[0].textContent);
    const picks = () => page.$eval('#pickcount', el => el.textContent);
    const count = () => page.$$eval('#joints > .joint', rows => rows.filter(r => r.offsetParent).length);
    const group = key => `#joints .cadgroup[data-group-key="${key}"]`;
    // click() scrolls: rows move under a pointer that stays where it was
    const click = async selector => { await page.hover(selector); await page.click(selector); };
    await load();
    assert.deepEqual(await page.$$eval('#treemode option', opts => opts.map(o => o.value)),
      ['expanded', 'subassembly']);
    assert.equal(await mode(), 'expanded');
    assert.equal(await page.$('#joints .cadgroup'), null);
    assert.equal(await page.$eval('#cadtools', el => el.offsetParent), null);

    await page.select('#treemode', 'subassembly');
    assert.equal(await page.$$eval('#joints .cadgroup', rows => rows.length), 5);
    if (screenshot) await page.screenshot({path: screenshot});
    const caret = group('leg_left_krs-1') + ' .caret';
    const folded = await count();
    await click(caret);
    const opened = await count();
    await click(caret);
    assert.deepEqual([folded, opened, await count()], [18, 26, 18]);

    // the depth menu says what is shown, and "–" once a group is folded by hand
    await click('#treeexpandall');
    assert.equal(await depth(), 'depth: all');
    await page.select('#treedepth', '1');
    assert.equal(await depth(), 'depth: 1');
    await click(caret);
    assert.equal(await depth(), 'depth: –');
    await click('#treecollapseall');
    assert.equal(await depth(), 'depth: 0');

    // folding a group away keeps its ticks, and Set reaches the hidden rows
    const link = await page.evaluate(() => document.querySelector('#joints .joint[data-group=""]').dataset.link);
    await click(`#joints .joint[data-link="${link}"] .pick`);
    await click(caret);
    const inside = await page.$eval('#joints .joint[data-group="leg_left_krs-1"]', el => el.dataset.link);
    await click(`#joints .joint[data-link="${inside}"] .pick`);
    assert.equal(await picks(), '(2)');
    await click(caret);
    assert.equal(await page.$(`#joints .joint[data-link="${inside}"]`), null);
    assert.equal(await picks(), '(2)');
    // the request itself, not its rebuild: joints.yaml must stay as it was
    const sent = await page.evaluate(async () => {
      const real = window.fetch, bodies = [];
      window.fetch = (input, init) => (init?.method === 'POST'
        ? (bodies.push(init.body), Promise.resolve(new Response('{"error": "not sent"}', {status: 400})))
        : real(input, init));
      document.getElementById('bulktype').value = 'revolute';
      document.getElementById('bulkset').click();
      await new Promise(done => setTimeout(done, 300));
      window.fetch = real;
      return bodies.join();
    });
    assert.ok(sent.includes(link) && sent.includes(inside), sent);
    await load();                       // the refused edit reloads the robot by itself
    await page.waitForSelector(caret);
    await click(caret);

    // a search unfolds by itself, so the fold controls rest
    await page.type('#jfilter', 'small_diameter_hornB');
    await page.waitForSelector('#joints .joint[data-group*="/"]', {visible: true});
    assert.ok(await page.$$eval('#cadtools > *', els => els.every(el => el.disabled)));

    // the mode and the open group are remembered
    await load();
    await page.waitForSelector('#joints .cadgroup');
    assert.equal(await mode(), 'subassembly');
    assert.ok(await page.$(group('leg_left_krs-1') + '[data-open="1"]'));
    assert.deepEqual(await readFile(yaml), before);
    assert.deepEqual(errors, []);
    console.log('PASS groups, depth, kept ticks, search, remembered mode and unchanged YAML', before.length);
  }
} finally {
  await browser.close();
}
