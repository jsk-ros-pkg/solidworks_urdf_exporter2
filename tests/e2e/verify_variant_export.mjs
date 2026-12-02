// Browser E2E for exporting a build variant from the editor's export box.
// The script defines a variant through the editor's own API (a package with
// no CAD sub-assemblies gets a variant that is the same robot), picks it in
// the export box's robot selector, runs the ROS 2 export, and checks that the
// package is named after the variant.  The joints.yaml change is undone
// before exiting.
//
// Prereqs (needs a CAD package, i.e. one with a graph.json):
//   1. build once:  cp -r examples/fingertip <pkg> && \
//                   uv run python -m sw2robot.exporter.build <pkg>
//   2. server:      uv run python -m sw2robot.editor.webserver <pkg> --port 8092
//   3. once:        cd tests/e2e && npm i
// Run:
//   node tests/e2e/verify_variant_export.mjs [url]
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://127.0.0.1:8092';
const URL = BASE + (BASE.includes('?') ? '&' : '?') + 'lang=en';
const CHROME = process.env.CHROME_PATH
  ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const VARIANT = 'e2e_variant';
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
const page = await browser.newPage();
// the default-mass gate asks before exporting a package whose links still
// carry a guessed SolidWorks mass; this check is about the variant, so go on
page.on('dialog', d => d.accept());
page.on('pageerror', e => {
  console.log('PAGEERROR', e.stack ?? e.message);
  fails += 1;
});
await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
await page.waitForFunction(
  () => [...document.querySelectorAll('#log div')]
    .some(d => d.textContent.includes('camera')), { timeout: 60000 })
  .catch(() => {});

const created = await page.evaluate(async v => {
  const r = await fetch('/api/set_collapsed_preview_choices', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ variant: v }) });
  return { status: r.status, body: await r.json() };
}, VARIANT);
check('variant saved through the editor API',
      created.status === 200 && created.body.changed === true,
      JSON.stringify(created.body.error ?? ''));

try {
  // opening the selector re-reads the config's variants
  await page.focus('#expvariant');
  await page.waitForFunction(v => [...document.querySelectorAll(
    '#expvariant option')].some(o => o.value === v), { timeout: 10000 },
  VARIANT).catch(() => {});
  const options = await page.evaluate(() =>
    [...document.querySelectorAll('#expvariant option')].map(o => o.value));
  check('export box offers the normal robot and the variant',
        options[0] === '' && options.includes(VARIANT), options.join(','));
  await page.select('#expvariant', VARIANT);
  const placeholder = await page.$eval('#exppkg', e => e.placeholder);
  check('package name follows the variant',
        placeholder.includes(VARIANT), placeholder);

  await page.evaluate(() => document.getElementById('expros2').click());
  await page.waitForFunction(() => [...document.querySelectorAll('#log div')]
    .some(d => /exported .*\.zip|export failed/.test(d.textContent)),
  { timeout: 120000 }).catch(() => {});
  const lines = await page.evaluate(() =>
    [...document.querySelectorAll('#log div')].map(d => d.textContent)
      .filter(t => /export/.test(t)));
  check('ROS 2 export of the variant is named after it',
        lines.some(t => t.includes(`exported fingertip_${VARIANT}_description.zip`)
                   || new RegExp(`exported \\w*_${VARIANT}_description\\.zip`).test(t)),
        lines.slice(-3).join(' | '));

  // back on the normal robot, the export is the normal package again
  await page.select('#expvariant', '');
  const normal = await page.$eval('#exppkg', e => e.placeholder);
  check('normal robot selected again', !normal.includes(VARIANT), normal);
} finally {
  const undo = await page.evaluate(async () =>
    (await fetch('/api/undo', { method: 'POST' })).status);
  check('variant change undone', undo === 200, String(undo));
  const after = await page.evaluate(async () =>
    (await (await fetch('/api/subassemblies')).json()).variants || []);
  check('joints.yaml back to no variant', !after.includes(VARIANT),
        after.join(','));
}
await browser.close();
console.log(fails ? `${fails} FAILED` : 'ALL PASS');
process.exit(fails ? 1 : 0);
