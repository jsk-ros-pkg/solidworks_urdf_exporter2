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
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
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

  // names typed into the export box belong to the robot they were typed for:
  // reloading the same package keeps them, opening another one clears them
  const FIELDS = ['#exppkg', '#expurdf', '#exprobot', '#expmeshdir'];
  const values = () => page.evaluate(fs =>
    fs.map(f => document.querySelector(f).value), FIELDS);
  // open a folder through the editor (the Open dialog's path) and wait until
  // the page shows it
  const open = dir => page.evaluate(async d => {
    const { openServerPath } = await import('./export-box.js');
    const { packageState } = await import('./state.js');
    const before = packageState.currentInfo;
    await openServerPath(d);
    for (let i = 0; i < 600 && packageState.currentInfo === before; i += 1) {
      await new Promise(r => setTimeout(r, 100));
    }
    return packageState.currentInfo;
  }, dir);
  const shown = await page.evaluate(async () =>
    (await import('./state.js')).packageState.currentInfo);
  // `package` is "<folder>|<urdf>"; two copies of that folder in two places
  // are two packages whose URDF has the same name
  const origDir = shown.package.slice(0, shown.package.lastIndexOf('|'));
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'sw2robot-variant-'));
  const dirA = path.join(tmp, 'a', 'plate');
  const dirB = path.join(tmp, 'b', 'plate');
  try {
    for (const d of [dirA, dirB]) { fs.cpSync(origDir, d, { recursive: true }); }
    const infoA = await open(dirA);
    for (const f of FIELDS) { await page.type(f, 'typed_name'); }
    // a reload of the same package keeps the typed names
    await page.evaluate(async () => {
      (await import('./export-names.js')).refreshExportName();
    });
    const kept = await values();
    check('typed export names kept when the same robot reloads',
          kept.every(v => v === 'typed_name'), kept.join(','));
    const infoB = await open(dirB);
    check('both copies have the same URDF path',
          infoA?.urdf === infoB?.urdf && infoA?.package !== infoB?.package,
          `${infoA?.urdf} ${infoB?.urdf}`);
    const cleared = await values();
    check('typed export names cleared when another package with the same URDF name opens',
          cleared.every(v => v === ''), cleared.join(','));
  } finally {
    await open(origDir);
    fs.rmSync(tmp, { recursive: true, force: true });
  }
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
