import assert from 'node:assert/strict';
import puppeteer from 'puppeteer-core';

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  args: ['--disable-gpu', ...(process.env.CHROME_ARGS ?? '').split(',').filter(Boolean)],
});
try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1500, height: 900 });
  await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.getElementById('viewer').robot?.joints.rear_left_knee &&
    [...document.querySelectorAll('.joint .jname')].some(el => el.textContent.trim() === 'rear_left_shin'));

  const result = await page.evaluate(() => {
    const viewer = document.getElementById('viewer');
    const robot = viewer.robot;
    const joint = robot.joints.rear_left_knee;
    const link = robot.links.rear_left_shin;
    const row = [...document.querySelectorAll('.joint')]
      .find(el => el.querySelector('.jname')?.textContent.trim() === 'rear_left_shin');
    const matrix = () => {
      link.updateWorldMatrix(true, false);
      return link.matrixWorld.toArray();
    };
    const delta = (a, b) => Math.max(...a.map((value, i) => Math.abs(value - b[i])));
    const rest = matrix();
    const slider = row.querySelector('input[type=range]');
    slider.value = '-2.3511869413778186';
    slider.dispatchEvent(new Event('input', { bubbles: true }));
    const posed = matrix();
    const types = row.querySelector('.jtypesel');
    types.value = 'prismatic';
    types.dispatchEvent(new Event('change', { bubbles: true }));
    return {
      type: joint.jointType, value: joint.angle, sameRobot: viewer.robot === robot,
      moved: delta(rest, posed), residual: delta(rest, matrix()),
    };
  });
  console.log(JSON.stringify(result));
  if (process.env.TYPE_CHANGE_SCREENSHOT) {
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    await page.screenshot({ path: process.env.TYPE_CHANGE_SCREENSHOT });
  }
  assert.equal(result.type, 'prismatic');
  assert.equal(result.value, 0);
  assert.ok(result.sameRobot, 'type change should remain optimistic');
  assert.ok(result.moved > 0.5, 'the slider must move the shin first');
  assert.ok(result.residual < 1e-9, 'the shin must return to zero pose immediately');
} finally {
  await browser.close();
}
