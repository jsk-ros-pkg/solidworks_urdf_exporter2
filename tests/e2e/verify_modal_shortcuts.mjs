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
    if (path === '/api/configurations') {
      return request.respond({ contentType: 'application/json',
        body: JSON.stringify({ configurations: ['Default', 'Alternate'] }) });
    }
    if (path.startsWith('/api/extract')) return request.abort();
    return request.continue();
  });
  const open = async () => {
    await page.click('#fsbrowse');
    await page.waitForSelector('#fsclose', { visible: true });
    // The picker schedules its own focus move after opening.
    // If the listing took over 50 ms, the timer may have fired while hidden.
    await page.evaluate(async () => {
      if (document.activeElement.id !== 'fspath') {
        await new Promise(resolve => setTimeout(resolve, 100));
      }
    });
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
    // Posing the arm triggers a read-only collision query.
    const path = new URL(request.url()).pathname;
    if (request.method() === 'POST' && path !== '/api/collision') edits.push(path);
  });
  const checkKeys = async (selector, selected = 'arm_1') => {
    await page.waitForSelector(selector, { visible: true });
    const original = await links();
    const count = edits.length;
    // Use a non-button focus target so Space cannot activate a dialog action.
    const [name, target] = await page.$eval(selector, el => {
      el.tabIndex = -1;
      el.focus();
      const joint = window.viewer.robot.links[window.sw2robot.dump().selected].parent;
      window.viewer.setJointValue(joint.name, 0.35);
      window.viewer.controls.target.x += 0.005;
      return [joint.name, window.viewer.controls.target.x];
    });
    for (const key of ['Delete', 'Backspace', 't', 'f', 'm', 'r', '0', 'Home', 'c', 'v', 'Space',
                       'Control+z', 'Control+y', 'Control+Shift+z']) {
      const parts = key.split('+');
      const letter = parts.pop();
      for (const mod of parts) await page.keyboard.down(mod);
      await page.keyboard.press(letter);
      for (const mod of parts.reverse()) await page.keyboard.up(mod);
    }
    await page.waitForSelector(selector, { visible: true });
    assert.equal(await page.evaluate(() => window.sw2robot.dump().selected), selected, selector);
    assert.equal(await page.evaluate(n => window.viewer.robot.joints[n].angle, name), 0.35, selector);
    assert.ok(Math.abs(await page.evaluate(() => window.viewer.controls.target.x) - target) < 1e-8, selector);
    assert.equal(await page.$eval('#viewmenu', el => el.hidden), true, selector);
    assert.deepEqual(await links(), original, selector);
    assert.deepEqual(edits.slice(count), [], selector);
  };
  await checkKeys('#fsmodal');
  await page.type('#fsfilter', 'abc');
  await page.keyboard.press('Home');
  await page.keyboard.press('Delete');
  assert.equal(await page.$eval('#fsfilter', el => el.value), 'bc');
  await escape('#fsmodal');

  await page.click('#joint-config-button');
  await page.waitForSelector('#joint-config-dialog:modal #joint-config-save:enabled');
  await checkKeys('#joint-config-dialog:modal');
  await escape('#joint-config-dialog');

  await open();
  await page.$eval('#fspath', el => { el.value = 'example.SLDASM'; });
  await page.focus('#fspath');
  await page.keyboard.press('Enter');
  await checkKeys('#cfgmodal');
  await page.click('#cfgcancel');

  // No editor action currently shows the legacy backdrop. Stand in for it
  // with a visible element, leaving the real backdrop's inline style alone.
  await page.evaluate(() => {
    const backdrop = document.getElementById('loadbackdrop');
    backdrop.id = 'inactive-backdrop';
    const stub = document.createElement('div');
    stub.id = 'loadbackdrop';
    stub.textContent = 'Loading';
    backdrop.after(stub);
  });
  await checkKeys('#loadbackdrop');
  await page.evaluate(() => {
    document.getElementById('loadbackdrop').remove();
    document.getElementById('inactive-backdrop').id = 'loadbackdrop';
    const role = document.createElement('div');
    role.id = 'test-dialog';
    role.setAttribute('role', 'dialog');
    role.textContent = 'Dialog';
    document.body.append(role);
  });
  await page.hover('#viewer');
  await checkKeys('#test-dialog');
  await page.$eval('#test-dialog', el => { el.hidden = true; });
  assert.equal(await page.$eval('#joint-config-dialog', el => el.open), false);
  await page.keyboard.press('Space');
  await page.waitForSelector('#viewmenu', { visible: true });
  await page.keyboard.press('Escape');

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
  await page.waitForFunction(() => window.viewer.robot && !window.viewer.robot.links.arm_1);
  // Component metadata refreshes separately from the viewer's URDF reload.
  await page.waitForSelector('#exclchip', { visible: true });
  await page.evaluate(() => window.sw2robot.select('arm_2'));
  await page.click('#exclchip');
  await checkKeys('#exclpop', 'arm_2');
  await page.keyboard.press('Escape');
  assert.equal(await page.$eval('#exclpop', el => el.getClientRects().length), 0, 'Escape closes exclusions');
  assert.equal(await page.evaluate(() => window.sw2robot.dump().selected), 'arm_2');

  // A non-modal native dialog and docked lists leave the viewer usable.
  await page.evaluate(() => {
    const dialog = document.createElement('dialog');
    dialog.textContent = 'Modeless';
    document.body.append(dialog);
    dialog.show();
  });
  const focusViewer = async () => {
    await page.$eval('#viewer', el => { el.tabIndex = -1; el.focus(); });
    assert.equal(await page.evaluate(() => document.activeElement.id), 'viewer');
  };
  await focusViewer();
  await page.hover('#viewer');
  await page.keyboard.press('Space');
  assert.equal(await page.$eval('#viewmenu', el => el.hidden), false, 'modeless dialog');
  await page.keyboard.press('Escape');
  await page.$eval('dialog[open]', el => el.remove());

  for (const [panel, link] of [['#renamelist', 'arm_2'], ['#masslist', 'hook_1']]) {
    await page.evaluate(name => window.sw2robot.select(name), link);
    await page.click(panel + 'btn');
    await page.waitForSelector(panel + ' .card', { visible: true });
    await focusViewer();
    const saved = page.waitForResponse(r => new URL(r.url()).pathname === '/api/set_types');
    await page.keyboard.press('t');
    const result = await saved;
    assert.equal(result.status(), 200);
    const change = JSON.parse(result.request().postData()).changes[0];
    assert.equal(change.child, link);
    assert.equal(change.type, link === 'arm_2' ? 'fixed' : 'revolute');
    assert.equal((await result.json()).applied.length, 1);
    await page.waitForSelector(panel, { visible: true });
    await focusViewer();
    const previous = await links();
    const removed = page.waitForResponse(matchesExclude);
    await page.keyboard.press('Delete');
    assert.equal((await removed).status(), 200);
    assert.deepEqual(await links(), previous.filter(name => name !== link));
    await page.waitForFunction(name => window.viewer.robot && !window.viewer.robot.links[name], {}, link);
    console.log(panel, 'T and Delete applied to', link);
    if (await page.$(panel)) await page.keyboard.press('Escape');
  }
} finally {
  await browser.close();
}
