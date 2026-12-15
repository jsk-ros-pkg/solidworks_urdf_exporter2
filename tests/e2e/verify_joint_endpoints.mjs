// From the repository root, with the editor's UI dependencies installed:
//   python -m sw2robot.editor.webserver tests/e2e/fixtures/joint_endpoints --port 8090 --no-browser
// In another shell, run from tests/e2e after npm install. Set CHROME_PATH to
// the Chrome or Chromium executable and CHROME_ARGS to any comma-separated
// flags required by the environment, such as --no-sandbox in CI.
//   node verify_joint_endpoints.mjs http://localhost:8090 [screenshot.png]
// For the ROS control, prepare an urdf_tutorial package with package.xml,
// meshes/, and only urdf/07-physics.urdf from ros/urdf_tutorial (ros2).
// Serve that package in place of joint_endpoints, then run:
//   node verify_joint_endpoints.mjs http://localhost:8090 '' ros
import assert from 'node:assert/strict';
import puppeteer from 'puppeteer-core';

const base = process.argv[2] ?? 'http://localhost:8090';
const screenshot = process.argv[3];
const ros = process.argv[4] === 'ros';
const name = ros ? 'gripper_extension' : 'travel';
const chrome = process.env.CHROME_PATH;
if (!chrome) {
  throw new Error('Set CHROME_PATH to the Chrome or Chromium executable before running this test.');
}
const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: true,
  args: ['--disable-gpu', ...(process.env.CHROME_ARGS ?? '').split(',').map(s => s.trim()).filter(Boolean)],
});
let failures = 0;
function check(label, actual, expected) {
  try {
    assert.deepEqual(actual, expected);
    console.log('PASS', label);
  } catch {
    failures += 1;
    console.error('FAIL', label, 'actual', JSON.stringify(actual), 'expected', JSON.stringify(expected));
  }
}

try {
  const page = await browser.newPage();
  await page.setViewport({width: 1440, height: 900});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(base + '/?lang=en', {waitUntil: 'domcontentloaded'});
  await page.waitForFunction(async name => {
    const {rows} = await import('./joint-rows.js');
    return !!rows.get(name)?.slider;
  }, {timeout: 60000}, name);

  await page.evaluate(async name => {
    const {rows} = await import('./joint-rows.js');
    const {selectLink} = await import('./link-info.js');
    const row = rows.get(name);
    row.slider.id = 'endpoint-tree';
    selectLink(row.child);
  }, name);
  await page.waitForSelector('.jp-slider', {visible: true});
  const tree = '#endpoint-tree';
  const panel = '.jp-slider';
  const panelNumber = '.jp-slider + .jp-num';

  const state = joint => page.evaluate(async joint => {
    const {rows, playRows} = await import('./joint-rows.js');
    const row = rows.get(joint);
    const play = playRows.get(joint);
    return {
      position: Number(row.joint.angle),
      transform: row.joint.position.toArray(),
      tree: Number(row.slider.value),
      treeText: row.val.textContent,
      panel: Number(document.querySelector('.jp-slider')?.value),
      panelText: document.querySelector('.jp-slider + .jp-num')?.value,
      play: play ? Number(play.slider.value) : null,
      playText: play?.val.value,
    };
  }, joint);
  const key = async (selector, key) => {
    await page.focus(selector);
    await page.keyboard.press(key);
  };
  const enter = async (selector, value) => {
    await page.click(selector, {clickCount: 3});
    await page.keyboard.press('Backspace');
    await page.keyboard.type(String(value));
    await page.keyboard.press('Tab');
  };
  const initial = await state(name);
  const lower = ros ? -0.38 : -1.237008376;
  const exact = async (label, selector, field, scale, lo, hi, joint = name) => {
    await key(selector, 'Home');
    const home = await state(joint);
    check(label + ' Home joint', home.position, lo);
    // Converting metres to millimetres can differ by one floating-point digit.
    const homeSlider = scale === 1 ? home[field] : Number(home[field].toPrecision(15));
    const lowerSlider = scale === 1 ? lo : Number((lo * scale).toPrecision(15));
    check(label + ' Home slider', homeSlider, lowerSlider);
    await key(selector, 'End');
    const end = await state(joint);
    check(label + ' End joint', end.position, hi);
    check(label + ' End slider', end[field], hi * scale);
    if (hi === 0) {
      check(label + ' zero readout', end[field + 'Text'], field === 'tree' ? '0.0mm' : '0.0');
    }
  };
  const zeroPose = (label, actual) => {
    check(label + ' joint', actual.position, 0);
    check(label + ' rest transform', actual.transform, initial.transform);
    check(label + ' tree slider', actual.tree, 0);
  };

  await exact('tree', tree, 'tree', 1, lower, 0);
  await exact('joint panel', panel, 'panel', 1000, lower, 0);
  for (const [label, action] of [
    ['panel numeric zero', () => enter(panelNumber, '0.0')],
    ['panel zero snap', () => page.click('.jp-snaps [data-v="0"]')],
  ]) {
    await key(panel, 'Home');
    await action();
    const actual = await state(name);
    zeroPose(label, actual);
    check(label + ' panel slider', actual.panel, 0);
    check(label + ' panel readout', actual.panelText, '0.0');
  }

  // The tree row nudges a prismatic joint by 0.5 mm, like the collapsed preview.
  await key(tree, 'ArrowLeft');
  check('tree arrow nudge from zero', (await state(name)).position, -0.0005);

  await page.click('#playmode');
  await page.evaluate(async name => {
    const {playRows} = await import('./joint-rows.js');
    playRows.get(name).row.id = 'endpoint-play';
    if (playRows.has('offset_travel')) playRows.get('offset_travel').row.id = 'offset-play';
  }, name);
  const play = '#endpoint-play input[type=range]';
  const playNumber = '#endpoint-play .pval';
  await exact('play', play, 'play', 1, lower, 0);
  if (screenshot) await page.screenshot({path: screenshot});

  for (const modifier of ['altKey', 'ctrlKey', 'metaKey']) {
    const allowed = await page.$eval(play, (slider, modifier) =>
      slider.dispatchEvent(new KeyboardEvent('keydown', {
        key: 'ArrowLeft', [modifier]: true, bubbles: true, cancelable: true,
      })), modifier);
    check(modifier + ' arrow default allowed', allowed, true);
    check(modifier + ' arrow leaves joint at zero', (await state(name)).position, 0);
  }

  for (const [label, action] of [
    ['play numeric zero', () => enter(playNumber, '0.0')],
    ['play row reset', () => page.click('#endpoint-play .preset')],
    ['play global reset', () => page.click('#playhome')],
  ]) {
    await key(play, 'Home');
    await action();
    const actual = await state(name);
    zeroPose(label, actual);
    check(label + ' play slider', actual.play, 0);
    check(label + ' play readout', actual.playText, '0.0');
  }

  await key(play, 'ArrowLeft');
  check('play arrow nudge from zero', (await state(name)).position, -0.005);
  await enter(playNumber, '1000');
  check('play numeric clamps above upper bound', (await state(name)).position, 0);
  await enter(playNumber, '-9999');
  check('play numeric clamps below lower bound', (await state(name)).position, lower);

  if (!ros) {
    const offset = 'offset_travel';
    await exact('play nonzero upper limit', '#offset-play input[type=range]',
      'play', 1, -1.003, 0.4, offset);
    await page.click('#playmode');
    await page.evaluate(async name => {
      const {rows} = await import('./joint-rows.js');
      const {selectLink} = await import('./link-info.js');
      const row = rows.get(name);
      row.slider.id = 'offset-tree';
      selectLink(row.child);
    }, offset);
    await exact('tree nonzero upper limit', '#offset-tree', 'tree', 1, -1.003, 0.4, offset);
    await exact('panel nonzero upper limit', panel, 'panel', 1000, -1.003, 0.4, offset);
  }
  check('uncaught page errors', errors, []);
} finally {
  await browser.close();
}
process.exitCode = failures ? 1 : 0;
