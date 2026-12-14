// Browser E2E for the collision preview overlay: the parts appear without the
// camera having to move, and stay on the robot after a reload.
// Run (needs a built CAD package): node verify_collision_preview.mjs [url] [screenshot]
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://127.0.0.1:8092';
const SHOT = process.argv[3] ?? null;
const CHROME = process.env.CHROME_PATH
  ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const EXTRA_ARGS = (process.env.CHROME_ARGS ?? '')
  .split(',').map(s => s.trim()).filter(Boolean);
const sleep = ms => new Promise(r => setTimeout(r, ms));
let fails = 0;
const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  -- ' + detail : ''}`);
  if (!ok) { fails += 1; }
};

const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new', args: ['--no-sandbox', ...EXTRA_ARGS] });
try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1500, height: 900 });
  await page.goto(BASE + '?lang=en', { waitUntil: 'networkidle2', timeout: 60000 });
  await page.waitForSelector('.joint .jname', { timeout: 30000 });
  await sleep(3000);
  const overlays = () => page.evaluate(() => {
    let attached = 0;
    document.getElementById('viewer').robot?.traverse(o => {
      if (o.userData?.sw2robotCollPreview) { attached += 1; }
    });
    return attached;
  });
  const shot = async () => Buffer.from(
    await page.screenshot({ clip: { x: 300, y: 100, width: 800, height: 600 } }));
  const redraw = () => page.evaluate(() => document.getElementById('viewer').redraw());

  await page.evaluate(() => {
    const mode = document.getElementById('collmode');
    mode.value = 'hull';
    mode.dispatchEvent(new Event('change'));
    document.getElementById('coacdgen').click();
  });
  await page.waitForFunction(
    () => !document.getElementById('coacdgen').disabled, { timeout: 120000 });
  await sleep(4000);                       // the overlay GLBs load asynchronously
  const loaded = await overlays();
  check('overlay parts are attached', loaded > 0, `${loaded}`);
  const before = await shot();
  await redraw();
  await sleep(1000);
  const after = await shot();
  check('overlay is on screen without moving the camera', before.equals(after));

  await page.evaluate(async () => {
    const { loadRobot } = await import('./load.js');
    const { packageState } = await import('./state.js');
    loadRobot(packageState.currentInfo, { keepPose: true });
  });
  await sleep(8000);
  const kept = await overlays();
  check('overlay parts stay on the reloaded robot', kept === loaded, `${kept} of ${loaded}`);
  if (SHOT) { await page.screenshot({ path: SHOT }); }
} finally {
  await browser.close();
}
process.exit(fails ? 1 : 0);
