// Browser E2E for switching saved configurations without SolidWorks: the
// picker beside the package name rebuilds the package from a saved snapshot,
// and the robot follows (one leg less, then back), with no extraction.
//
// Prereqs:
//   1. package: uv run python tests/e2e/configuration_fixture.py <pkg>
//   2. server:  uv run python -m sw2robot.editor.webserver <pkg> --port 8094
//   3. once:    cd tests/e2e && npm i
// Run:
//   node tests/e2e/verify_configuration.mjs [url]
// SCREEN_DIR=<dir> saves a screenshot per step.
//
// Ends on the configuration it started on.
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://127.0.0.1:8094';
const URL = BASE + (BASE.includes('?') ? '&' : '?') + 'lang=en';
const CHROME = process.env.CHROME_PATH
  ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
let fails = 0;
const check = (n, ok, d = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${n}${d ? '  -- ' + d : ''}`);
  if (!ok) { fails += 1; }
};

const EXTRA_ARGS = (process.env.CHROME_ARGS ?? '')
  .split(',').map(s => s.trim()).filter(Boolean);
const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new',
  args: ['--no-sandbox', ...EXTRA_ARGS] });
try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1500, height: 900 });
  page.on('pageerror', e => {
    console.log('PAGEERROR', e.stack ?? e.message);
    fails += 1;
  });
  const extractions = [];
  page.on('request', req => {
    if (/\/api\/(extract|configurations)\b/.test(req.url())) { extractions.push(req.url()); }
  });
  await page.goto(URL, { waitUntil: 'networkidle2', timeout: 60000 });
  const picker = '#offline-config';
  await page.waitForSelector(picker, { visible: true, timeout: 30000 });
  const options = await page.$$eval(`${picker} option`, els => els.map(e => e.value));
  check('picker lists the saved configurations', options.length === 2, options.join(', '));
  const [full, reduced] = options;
  const counts = () => page.evaluate(() => {
    const robot = document.querySelector('#viewer').robot;
    return {
      links: Object.keys(robot.links).length,
      movable: Object.values(robot.joints).filter(j => j.jointType !== 'fixed').length,
    };
  });
  const settle = async name => {
    await page.waitForFunction(expected => {
      const select = document.querySelector('#offline-config');
      const robot = document.querySelector('#viewer').robot;
      return !select.disabled && select.value === expected && robot;
    }, { timeout: 60000 }, name);
    await page.waitForNetworkIdle({ idleTime: 500, timeout: 60000 });
  };
  await settle(full);
  const before = await counts();
  const seen = [];
  for (const [step, name] of [['before', full], ['after', reduced], ['restored', full]]) {
    if (step !== 'before') {
      await page.select(picker, name);
      await page.waitForFunction(n => {
        const robot = document.querySelector('#viewer').robot;
        return robot && Object.values(robot.joints)
          .filter(j => j.jointType !== 'fixed').length === n;
      }, { timeout: 60000 }, name === reduced ? before.movable - 2 : before.movable);
      await settle(name);
    }
    const now = await counts();
    seen.push(`${name}: ${now.links} links / ${now.movable} movable`);
    if (process.env.SCREEN_DIR) {
      await page.screenshot({ path: `${process.env.SCREEN_DIR}/${step}.png` });
    }
  }
  console.log(seen.join('\n'));
  const after = seen[1];
  check('switching drops the suppressed leg',
        after.endsWith(`${before.links - 2} links / ${before.movable - 2} movable`), after);
  check('switching back restores it',
        seen[2] === seen[0], seen[2]);
  check('no extraction request', extractions.length === 0, extractions.join(' '));
} finally {
  await browser.close();
}
if (fails) {
  console.log(`${fails} failure(s)`);
  process.exit(1);
}
console.log('ALL PASS');
