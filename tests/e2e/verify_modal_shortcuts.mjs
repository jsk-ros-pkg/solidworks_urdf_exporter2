// Run against the official examples/hook_robot editor.
import assert from 'node:assert/strict';
import puppeteer from 'puppeteer-core';

const [url = 'http://localhost:8090', screenshot] = process.argv.slice(2);
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  args: (process.env.CHROME_ARGS ?? '').split(',').filter(Boolean),
  defaultViewport: { width: 1500, height: 900 },
});
try {
  const page = await browser.newPage();
  const excludePosts = [];
  page.on('request', request => {
    if (request.method() === 'POST' && new URL(request.url()).pathname === '/api/set_exclude') {
      excludePosts.push(request.postData());
    }
  });
  await page.goto(url + '?lang=en');
  await page.waitForFunction(() => window.sw2robot && window.viewer?.robot?.links.arm_1);
  const links = async () => {
    const info = await (await fetch(url + '/api/info')).json();
    const urdf = await (await fetch(new URL(info.urdf, url))).text();
    return [...urdf.matchAll(/<link name="([^"]+)"/g)].map(match => match[1]).sort();
  };
  const before = await links();
  assert.equal(before.length, 4);
  await page.evaluate(() => window.sw2robot.select('arm_1'));
  assert.equal(await page.evaluate(() => window.sw2robot.dump().selected), 'arm_1');
  await page.click('#joint-config-button');
  await page.waitForSelector('#joint-config-dialog:modal #joint-config-save:enabled');
  await page.$eval('#joint-config-dialog', dialog => {
    dialog.querySelector('summary').focus();
  });
  assert.equal(await page.evaluate(() => document.activeElement.tagName), 'SUMMARY');

  const matchesExclude = r => r.request().method() === 'POST'
    && new URL(r.url()).pathname === '/api/set_exclude';
  const abort = new AbortController();
  const unexpected = page.waitForResponse(matchesExclude, { signal: abort.signal })
    .catch(error => { if (!abort.signal.aborted) throw error; });
  for (const key of ['Delete', 'Backspace']) {
    await page.keyboard.press(key);
  }
  if (excludePosts.length) {
    assert.equal((await unexpected).status(), 200);
  }
  abort.abort();
  const after = await links();
  if (screenshot) await page.screenshot({ path: screenshot });
  console.log(`Modal open: ${before.length} -> ${after.length} links, ${excludePosts.length} exclusion POSTs`);
  assert.deepEqual(excludePosts, []);
  assert.deepEqual(after, before);
  assert.equal(await page.evaluate(() => window.sw2robot.dump().selected), 'arm_1');

  await page.keyboard.press('Escape');
  await page.waitForSelector('#joint-config-dialog:modal', { hidden: true });
  assert.equal(await page.evaluate(() => window.sw2robot.dump().selected), 'arm_1');
  const response = page.waitForResponse(matchesExclude);
  await page.keyboard.press('Delete');
  assert.equal((await response).status(), 200);
  assert.equal(excludePosts.length, 1);
  const afterClose = await links();
  assert.deepEqual(afterClose, before.filter(link => link !== 'arm_1'));
  console.log(`Modal closed: ${before.length} -> ${afterClose.length} links, 1 exclusion POST`);
} finally {
  await browser.close();
}
