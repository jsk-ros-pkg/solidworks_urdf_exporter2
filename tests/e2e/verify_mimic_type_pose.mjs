import assert from 'node:assert/strict';
import puppeteer from 'puppeteer-core';

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  args: ['--disable-gpu', ...(process.env.CHROME_ARGS ?? '').split(',').filter(Boolean)],
});
try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1600, height: 1100 });
  const url = process.argv[2];
  await page.goto(url, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.getElementById('viewer').robot?.visible);
  const response = await page.evaluate(async () => {
    const res = await fetch('/api/set_mimic', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ changes: [
        { child: 'front_left_shin', master: 'rear_left_knee', multiplier: 1, offset: 0 },
      ] }),
    });
    return res.ok;
  });
  assert.ok(response);
  await page.reload({ waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => {
    const robot = document.getElementById('viewer').robot;
    return robot?.visible && robot.joints.front_left_knee.mimicJoint &&
      [...document.querySelectorAll('.joint .jname')].some(el => el.textContent.trim() === 'front_left_shin');
  });
  const saved = page.waitForResponse(r => r.url().endsWith('/api/set_types'));
  const [posed, changed] = await page.evaluate(() => {
    const viewer = document.getElementById('viewer');
    window.originalRobot = viewer.robot;
    window.rowFor = name => [...document.querySelectorAll('.joint')]
      .find(el => el.querySelector('.jname')?.textContent.trim() === name);
    window.pose = () => {
      const joints = viewer.robot.joints;
      const j = joints.front_left_knee;
      return { leader: joints.rear_left_knee.angle, type: j.jointType, value: j.angle,
        rotation: j.quaternion.angleTo(j.origQuaternion ?? j.quaternion) };
    };
    const slider = rowFor('rear_left_shin').querySelector('input[type=range]');
    slider.value = '-1.8';
    slider.dispatchEvent(new Event('input', { bubbles: true }));
    const before = pose();
    const select = rowFor('front_left_shin').querySelector('.jtypesel');
    select.value = 'continuous';
    select.dispatchEvent(new Event('change', { bubbles: true }));
    return [before, pose()];
  });
  assert.ok((await (await saved).json()).applied?.length);
  if (process.env.MIMIC_SCREENSHOT) {
    await page.evaluate(() => rowFor('front_left_shin').scrollIntoView({ block: 'center' }));
    await page.screenshot({ path: process.env.MIMIC_SCREENSHOT });
  }
  await page.evaluate(() => rowFor('rear_right_thigh').querySelector('input.geo').click());
  await page.waitForFunction(() => {
    const robot = document.getElementById('viewer').robot;
    return robot?.visible && robot !== originalRobot && robot.joints.rear_left_knee.angle === -1.8;
  });
  const rebuilt = await page.evaluate(() => pose());
  console.log(JSON.stringify({ posed, changed, rebuilt }));
  assert.equal(posed.type, 'revolute');
  assert.equal(changed.type, 'continuous');
  assert.equal(rebuilt.type, 'continuous');
  for (const state of [posed, changed, rebuilt]) {
    assert.equal(state.leader, -1.8);
    assert.equal(state.value, state.leader);
    assert.ok(Math.abs(state.rotation - 1.8) < 1e-9, 'the follower must stay posed');
  }
} finally {
  await browser.close();
}
