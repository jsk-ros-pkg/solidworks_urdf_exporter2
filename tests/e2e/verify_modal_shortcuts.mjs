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
  const matchesExclude = r => r.request().method() === 'POST'
    && new URL(r.url()).pathname === '/api/set_exclude';
  // Keep the host's directories and recent files out of the test and screenshots.
  await page.setRequestInterception(true);
  page.on('request', request => {
    const path = new URL(request.url()).pathname;
    if (path === '/api/fs') {
      return request.respond({ contentType: 'application/json', body: JSON.stringify({
        path: 'examples', dirs: [{ name: 'hook_robot', package: true }], files: [],
      }) });
    }
    return request.continue();
  });
  const open = async () => {
    await page.click('#fsbrowse');
    await page.waitForSelector('#fsclose', { visible: true });
    await page.focus('#fsclose');
    assert.equal(await page.evaluate(() => document.activeElement.id), 'fsclose');
  };
  const escape = async selector => {
    await page.keyboard.press('Escape');
    await page.waitForSelector(selector, { hidden: true });
    assert.equal(await page.evaluate(() => window.sw2robot.dump().selected), 'arm_1');
  };
  await open();
  const unexpected = page.waitForResponse(matchesExclude, { timeout: 2000 })
    .catch(error => { if (error.name !== 'TimeoutError') throw error; });
  await page.keyboard.press('Delete');
  const leaked = await unexpected;
  if (leaked) {
    assert.equal(leaked.status(), 200);
    await page.waitForFunction(() => window.viewer.robot && !window.viewer.robot.links.arm_1);
  }
  const after = await links();
  if (screenshot) await page.screenshot({ path: screenshot });
  console.log(`Open: ${before.length} -> ${after.length} links, ${excludePosts.length} exclusion POSTs`);
  assert.deepEqual(excludePosts, []);
  assert.deepEqual(after, before);

  const edits = [];
  page.on('request', request => {
    if (request.method() === 'POST') edits.push(new URL(request.url()).pathname);
  });
  const checkKeys = async selector => {
    for (const key of ['Delete', 'Backspace', 't', 'f', 'm', 'r', 'Control+z', 'Control+y']) {
      if (key.startsWith('Control+')) {
        await page.keyboard.down('Control');
        await page.keyboard.press(key.at(-1));
        await page.keyboard.up('Control');
      } else {
        await page.keyboard.press(key);
      }
    }
    await page.waitForSelector(selector, { visible: true });
    assert.equal(await page.evaluate(() => window.sw2robot.dump().selected), 'arm_1', selector);
    assert.deepEqual(edits, [], selector);
    assert.deepEqual(await links(), before, selector);
  };
  await checkKeys('#fsmodal');
  await page.type('#fsfilter', 'abc');
  await page.keyboard.press('Home');
  await page.keyboard.press('Delete');
  assert.equal(await page.$eval('#fsfilter', el => el.value), 'bc');
  await escape('#fsmodal');

  await page.click('#joint-config-button');
  await page.waitForSelector('#joint-config-dialog:modal #joint-config-save:enabled');
  await page.focus('#joint-config-dialog summary');
  assert.equal(await page.evaluate(() => document.activeElement.tagName), 'SUMMARY');
  await checkKeys('#joint-config-dialog:modal');
  await escape('#joint-config-dialog');

  // Exercise the existing overlays without starting a CAD job or deleting a link.
  for (const selector of ['#cfgmodal', '#exclpop', '#loadbackdrop']) {
    await page.$eval(selector, el => {
      el.style.display = 'flex';
      el.tabIndex = -1;
      el.focus();
    });
    await checkKeys(selector);
    await page.$eval(selector, el => { el.style.display = 'none'; });
  }
  for (const selector of ['#renamelist', '#masslist']) {
    await page.click(selector + 'btn');
    await page.waitForSelector(selector + ' .card', { visible: true });
    await checkKeys(selector);
    await escape(selector);
  }
  for (let i = 0; i < 3; ++i) {
    await open();
    await page.keyboard.press('Delete');
    await escape('#fsmodal');
  }
  assert.deepEqual(excludePosts, []);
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
